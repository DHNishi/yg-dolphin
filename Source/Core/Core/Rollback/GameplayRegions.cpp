// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/Rollback/GameplayRegions.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <picojson.h>
#include <xxh3.h>

#include "Common/FileUtil.h"
#include "Common/Logging/Log.h"
#include "Common/Swap.h"
#include "Core/HW/Memmap.h"
#include "Core/System.h"

namespace Rollback
{
namespace
{
constexpr u32 MEM1_START = 0x80000000u;
constexpr u32 MEM1_END = 0x81800000u;
constexpr u32 MEM2_START = 0x90000000u;
constexpr u32 MEM2_END = 0x94000000u;
constexpr u32 MEM2_PHYS = 0x10000000u;

namespace Addr
{
constexpr u32 SCENE_MANAGER_PTR = 0x805A0060u;
constexpr u32 HEAP_INFOS = 0x80494958u;
constexpr u32 HEAP_INFO_COUNT = 0x48u;
constexpr u32 OS_MODULE_LIST_HEAD = 0x800030C8u;
constexpr u32 SND_SYSTEM_PTR = 0x805A01D0u;
constexpr u32 SND_HEAP_SYS = 0x2D0u;
constexpr u32 SND_ARCHIVE_PLAYER = 0x18Cu;
constexpr u32 SAP_GROUP_TABLE = 0x14u;
constexpr u32 GAME_FRAME = 0x901812A0u;
constexpr u32 GAME_GLOBAL_PTR = 0x805A00E0u;
constexpr u32 GG_MODE_MELEE = 0x08u;
constexpr u32 MTRAND_DEFAULT_SEED = 0x805A00BCu;
constexpr u32 MTRAND_OTHER_SEED = 0x805A0424u;
constexpr u32 LIBC_RAND_NEXT = 0x8059FF58u;
constexpr u32 FT_ENTRY_MANAGER_PTR = 0x80624780u;
}  // namespace Addr

bool IsMemAddr(u32 addr, u32 size = 1)
{
  const u64 end = static_cast<u64>(addr) + size;
  return (addr >= MEM1_START && end <= MEM1_END) || (addr >= MEM2_START && end <= MEM2_END);
}

u32 VirtToPhys(u32 addr)
{
  return addr >= MEM2_START ? MEM2_PHYS + (addr - MEM2_START) : (addr - MEM1_START);
}

class GuestReader
{
public:
  explicit GuestReader(Memory::MemoryManager& mem) : m_mem(mem) {}

  const u8* Ptr(u32 addr, u32 size) const
  {
    if (!IsMemAddr(addr, size))
      return nullptr;
    if (addr >= MEM2_START)
    {
      const u8* exram = m_mem.GetEXRAM();
      const u32 off = addr - MEM2_START;
      if (!exram || static_cast<u64>(off) + size > m_mem.GetExRamSize())
        return nullptr;
      return exram + off;
    }
    const u8* ram = m_mem.GetRAM();
    const u32 off = addr - MEM1_START;
    if (!ram || static_cast<u64>(off) + size > m_mem.GetRamSize())
      return nullptr;
    return ram + off;
  }

  std::optional<u32> U32(u32 addr) const
  {
    const u8* p = Ptr(addr, 4);
    if (!p)
      return std::nullopt;
    u32 v;
    std::memcpy(&v, p, 4);
    return Common::swap32(v);
  }

  std::optional<u32> Ptr32(u32 addr) const
  {
    const auto v = U32(addr);
    if (!v || !IsMemAddr(*v))
      return std::nullopt;
    return v;
  }

  bool EqualsCStr(u32 addr, const char* expected, u32 len) const
  {
    const u8* p = Ptr(addr, len + 1);
    return p && p[len] == 0 && std::memcmp(p, expected, len) == 0;
  }

  std::optional<std::string> CStr(u32 addr, u32 max_len = 64) const
  {
    std::string out;
    for (u32 i = 0; i < max_len; ++i)
    {
      const u8* p = Ptr(addr + i, 1);
      if (!p)
        return std::nullopt;
      if (*p == 0)
        return out;
      out.push_back(static_cast<char>(*p));
    }
    return std::nullopt;
  }

private:
  Memory::MemoryManager& m_mem;
};

struct VirtRange
{
  u32 addr = 0;
  u32 size = 0;
};

struct HeapInfo
{
  u32 index = 0;
  std::string name;
  u32 start = 0;
  u32 end = 0;
};

struct RegionSetSpec
{
  std::string name;
  std::vector<std::string> heaps;
  std::vector<std::string> remove_heaps;
  bool rel_data = false;
  bool sound_heaps = false;
  bool sound_group_table = false;
  std::vector<VirtRange> add;
  std::vector<VirtRange> remove;
  std::vector<VirtRange> exclude;
};

std::optional<u32> ParseJsonU32(const picojson::value& v)
{
  if (v.is<double>())
    return static_cast<u32>(v.get<double>());
  if (v.is<std::string>())
  {
    const std::string& s = v.get<std::string>();
    char* end = nullptr;
    const unsigned long val = std::strtoul(s.c_str(), &end, 0);
    if (end && end != s.c_str() && *end == '\0')
      return static_cast<u32>(val);
  }
  return std::nullopt;
}

bool ParseRangeArray(const picojson::value* v, std::vector<VirtRange>* out)
{
  if (!v || !v->is<picojson::array>())
    return true;
  for (const auto& e : v->get<picojson::array>())
  {
    std::optional<u32> addr, size;
    if (e.is<picojson::array>() && e.get<picojson::array>().size() >= 2)
    {
      const auto& a = e.get<picojson::array>();
      addr = ParseJsonU32(a[0]);
      size = ParseJsonU32(a[1]);
    }
    else if (e.is<picojson::object>())
    {
      const auto& o = e.get<picojson::object>();
      if (const auto ia = o.find("addr"); ia != o.end())
        addr = ParseJsonU32(ia->second);
      if (const auto is = o.find("size"); is != o.end())
        size = ParseJsonU32(is->second);
    }
    if (!addr || !size || *size == 0 || !IsMemAddr(*addr, *size))
      return false;
    out->push_back({*addr, *size});
  }
  return true;
}

std::optional<RegionSetSpec> LoadRegionSetSpec()
{
  static std::optional<RegionSetSpec> s_cached;
  static bool s_attempted = false;
  if (s_attempted)
    return s_cached;
  s_attempted = true;

  const char* env_path = std::getenv("YG_GAMEPLAY_REGIONS");
  std::string path =
      (env_path && *env_path) ? std::string(env_path) : std::string("brawl-gameplay");
  if (path.find('/') == std::string::npos && path.find('\\') == std::string::npos)
  {
    if (path.size() < 5 || path.substr(path.size() - 5) != ".json")
      path += ".json";
    path = File::GetSysDirectory() + "Rollback/" + path;
  }

  std::string json;
  if (!File::ReadFileToString(path, json))
  {
    ERROR_LOG_FMT(ROLLBACK, "GameplayRegions: cannot read {}", path);
    return std::nullopt;
  }

  picojson::value root;
  const std::string err = picojson::parse(root, json);
  if (!err.empty() || !root.is<picojson::object>())
  {
    ERROR_LOG_FMT(ROLLBACK, "GameplayRegions: invalid JSON in {}: {}", path, err);
    return std::nullopt;
  }

  const auto& obj = root.get<picojson::object>();
  auto get = [&](const char* key) -> const picojson::value* {
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  };

  RegionSetSpec spec;
  if (const auto* v = get("name"); v && v->is<std::string>())
    spec.name = v->get<std::string>();
  else
    spec.name = path;

  if (const auto* v = get("heaps"); v && v->is<picojson::array>())
  {
    for (const auto& h : v->get<picojson::array>())
      if (h.is<std::string>())
        spec.heaps.push_back(h.get<std::string>());
  }
  if (const auto* v = get("remove_heaps"); v && v->is<picojson::array>())
  {
    for (const auto& h : v->get<picojson::array>())
      if (h.is<std::string>())
        spec.remove_heaps.push_back(h.get<std::string>());
  }
  if (const auto* v = get("rel_data"); v && v->is<bool>())
    spec.rel_data = v->get<bool>();
  if (const auto* v = get("sound_heaps"); v && v->is<bool>())
    spec.sound_heaps = v->get<bool>();
  if (const auto* v = get("sound_group_table"); v && v->is<bool>())
    spec.sound_group_table = v->get<bool>();

  if (!ParseRangeArray(get("add"), &spec.add) || !ParseRangeArray(get("remove"), &spec.remove) ||
      !ParseRangeArray(get("exclude"), &spec.exclude))
  {
    ERROR_LOG_FMT(ROLLBACK, "GameplayRegions: invalid range entry in {}", path);
    return std::nullopt;
  }

  s_cached = std::move(spec);
  return s_cached;
}

std::vector<HeapInfo> ReadHeapTable(const GuestReader& g)
{
  std::vector<HeapInfo> out;
  for (u32 i = 1; i < Addr::HEAP_INFO_COUNT; ++i)
  {
    const u32 entry = Addr::HEAP_INFOS + 16 * i;
    const auto name_p = g.U32(entry);
    const auto pool = g.U32(entry + 4);
    const auto size = g.U32(entry + 8);
    if (!name_p || !pool || !size || *size == 0 || !IsMemAddr(*name_p) || !IsMemAddr(*pool, *size))
      continue;
    const auto name = g.CStr(*name_p, 40);
    if (!name || name->empty())
      continue;
    if (!std::all_of(name->begin(), name->end(), [](char c) { return c >= 0x20 && c < 0x7f; }))
      continue;
    out.push_back({i, *name, *pool, *pool + *size});
  }
  return out;
}

std::vector<VirtRange> ReadRelDataSections(const GuestReader& g)
{
  std::vector<VirtRange> out;
  std::vector<u32> seen;
  auto mod = g.Ptr32(Addr::OS_MODULE_LIST_HEAD);
  while (mod && seen.size() < 64 && std::find(seen.begin(), seen.end(), *mod) == seen.end())
  {
    seen.push_back(*mod);
    const u32 m = *mod;
    const auto id = g.U32(m);
    const auto next = g.U32(m + 4);
    const auto num_sections = g.U32(m + 0xC);
    const auto section_info = g.U32(m + 0x10);
    if (!id || !num_sections || !section_info || *num_sections > 64)
      break;
    for (u32 i = 0; i < *num_sections; ++i)
    {
      const auto off = g.U32(*section_info + 8 * i);
      const auto size = g.U32(*section_info + 8 * i + 4);
      if (!off || !size || *size == 0)
        continue;
      const bool exec = (*off & 1u) != 0;
      if (exec)
        continue;
      const u32 addr = *off & ~1u;
      if (IsMemAddr(addr, *size))
        out.push_back({addr, *size});
    }
    if (!next || *next == 0)
      break;
    mod = IsMemAddr(*next) ? std::optional<u32>(*next) : std::nullopt;
  }
  return out;
}

std::vector<VirtRange> ReadSoundHeaps(const GuestReader& g)
{
  std::vector<VirtRange> out;
  constexpr u32 HEAP_SYS_SIZE = 0x504, HEAPS = 0x258, HEAP_SIZE = 0x2C, HEAP_COUNT = 12;
  const auto snd = g.Ptr32(Addr::SND_SYSTEM_PTR);
  const auto hs = snd ? g.Ptr32(*snd + Addr::SND_HEAP_SYS) : std::nullopt;
  if (!hs || !IsMemAddr(*hs, HEAP_SYS_SIZE))
    return out;
  out.push_back({*hs, HEAPS});
  for (u32 i = 0; i < HEAP_COUNT; ++i)
    out.push_back({*hs + HEAPS + HEAP_SIZE * i + 0x1C, 0x10});
  const u32 arrays = HEAPS + HEAP_SIZE * HEAP_COUNT;
  out.push_back({*hs + arrays, HEAP_SYS_SIZE - arrays});
  for (u32 i = 0; i < HEAP_COUNT; ++i)
  {
    const auto base = g.U32(*hs + 0x474 + 4 * i);
    const auto size = g.U32(*hs + 0x4A4 + 4 * i);
    if (!base || !size || *base == 0 || *size == 0 || *size > 0x01000000 ||
        !IsMemAddr(*base, *size))
      continue;
    out.push_back({*base, *size});
  }
  return out;
}

std::vector<VirtRange> ReadSoundGroupTable(const GuestReader& g)
{
  std::vector<VirtRange> out;
  const auto snd = g.Ptr32(Addr::SND_SYSTEM_PTR);
  const auto table =
      snd ? g.Ptr32(*snd + Addr::SND_ARCHIVE_PLAYER + Addr::SAP_GROUP_TABLE) : std::nullopt;
  const auto count = table ? g.U32(*table) : std::nullopt;
  if (!count || *count == 0 || *count > 0x10000 || !IsMemAddr(*table, 4 + 8 * *count))
    return out;
  out.push_back({*table, 4 + 8 * *count});
  return out;
}

std::vector<PhysRange> SubtractHoles(std::vector<PhysRange> in,
                                     const std::vector<PhysRange>& holes)
{
  for (const PhysRange& h : holes)
  {
    std::vector<PhysRange> next;
    next.reserve(in.size() + 2);
    for (const PhysRange& r : in)
    {
      if (h.phys_end <= r.phys_start || h.phys_start >= r.phys_end)
      {
        next.push_back(r);
        continue;
      }
      if (h.phys_start > r.phys_start)
        next.push_back({r.phys_start, h.phys_start});
      if (h.phys_end < r.phys_end)
        next.push_back({h.phys_end, r.phys_end});
    }
    in = std::move(next);
  }
  return in;
}

void AppendPhysRange(std::vector<PhysRange>* out, const VirtRange& vr)
{
  if (vr.size == 0 || !IsMemAddr(vr.addr, vr.size))
    return;
  const u32 phys = VirtToPhys(vr.addr);
  out->push_back({phys, phys + vr.size});
}
}  // namespace

bool GameplayOnlyEnabled()
{
  static const bool enabled = [] {
    if (const char* v = std::getenv("YG_GAMEPLAY_ONLY"); v && v[0] == '1')
      return true;
    if (const char* p = std::getenv("YG_GAMEPLAY_REGIONS"); p && *p)
      return true;
    return false;
  }();
  return enabled;
}

u32 CurrentMeleeGameFrame(Core::System& system)
{
  const GuestReader g(system.GetMemory());
  return g.U32(Addr::GAME_FRAME + 4).value_or(0);
}

bool IsInMeleeGameplay(Core::System& system, u32 min_game_frame)
{
  const GuestReader g(system.GetMemory());
  const auto mgr = g.Ptr32(Addr::SCENE_MANAGER_PTR);
  const auto scene = mgr ? g.Ptr32(*mgr + 4) : std::nullopt;
  const auto name_ptr = scene ? g.Ptr32(*scene) : std::nullopt;
  if (!name_ptr || !g.EqualsCStr(*name_ptr, "scMelee", 7))
    return false;
  if (g.U32(Addr::GAME_FRAME + 4).value_or(0) < min_game_frame)
    return false;
  // Require at least Fighter1Instance and StageInstance heaps to be present (zero allocations).
  bool has_fighter = false;
  bool has_stage = false;
  for (u32 i = 1; i < Addr::HEAP_INFO_COUNT && !(has_fighter && has_stage); ++i)
  {
    const u32 entry = Addr::HEAP_INFOS + 16 * i;
    const auto np = g.U32(entry);
    const auto pool = g.U32(entry + 4);
    const auto size = g.U32(entry + 8);
    if (!np || !pool || !size || *size == 0 || !IsMemAddr(*np) || !IsMemAddr(*pool, *size))
      continue;
    if (!has_fighter && g.EqualsCStr(*np, "Fighter1Instance", 16))
      has_fighter = true;
    else if (!has_stage && g.EqualsCStr(*np, "StageInstance", 13))
      has_stage = true;
  }
  return has_fighter && has_stage;
}

std::optional<ResolvedGameplayRegions> ResolveGameplayRegions(Core::System& system)
{
  const auto spec = LoadRegionSetSpec();
  if (!spec)
    return std::nullopt;

  const GuestReader g(system.GetMemory());
  const auto heaps = ReadHeapTable(g);

  std::vector<PhysRange> include;
  for (const auto& h : heaps)
  {
    if (std::find(spec->heaps.begin(), spec->heaps.end(), h.name) != spec->heaps.end())
      AppendPhysRange(&include, {h.start, h.end - h.start});
  }
  if (spec->rel_data)
  {
    for (const auto& r : ReadRelDataSections(g))
      AppendPhysRange(&include, r);
  }
  if (spec->sound_heaps)
  {
    for (const auto& r : ReadSoundHeaps(g))
      AppendPhysRange(&include, r);
  }
  if (spec->sound_group_table)
  {
    for (const auto& r : ReadSoundGroupTable(g))
      AppendPhysRange(&include, r);
  }
  for (const auto& r : spec->add)
    AppendPhysRange(&include, r);

  std::vector<PhysRange> holes;
  for (const auto& r : spec->remove)
    AppendPhysRange(&holes, r);
  for (const auto& r : spec->exclude)
    AppendPhysRange(&holes, r);
  for (const auto& h : heaps)
  {
    if (std::find(spec->remove_heaps.begin(), spec->remove_heaps.end(), h.name) !=
        spec->remove_heaps.end())
    {
      AppendPhysRange(&holes, {h.start, h.end - h.start});
    }
  }

  include = SubtractHoles(std::move(include), holes);
  std::sort(include.begin(), include.end(),
            [](const PhysRange& a, const PhysRange& b) { return a.phys_start < b.phys_start; });

  std::vector<PhysRange> merged;
  u64 total_bytes = 0;
  for (const PhysRange& r : include)
  {
    if (r.phys_start >= r.phys_end)
      continue;
    if (!merged.empty() && merged.back().phys_end >= r.phys_start)
    {
      merged.back().phys_end = std::max(merged.back().phys_end, r.phys_end);
      continue;
    }
    merged.push_back(r);
  }
  for (const PhysRange& r : merged)
    total_bytes += r.phys_end - r.phys_start;

  if (merged.empty())
    return std::nullopt;

  ResolvedGameplayRegions out;
  out.name = spec->name;
  out.include = std::move(merged);
  out.total_bytes = total_bytes;
  return out;
}

u64 GameplayStateHash(Core::System& system)
{
  const GuestReader g(system.GetMemory());
  u32 words[4 + 4 * 5]{};
  words[0] = g.U32(Addr::GAME_FRAME + 4).value_or(0);
  words[1] = g.U32(Addr::MTRAND_DEFAULT_SEED).value_or(0);
  words[2] = g.U32(Addr::MTRAND_OTHER_SEED).value_or(0);
  words[3] = g.U32(Addr::LIBC_RAND_NEXT).value_or(0);

  if (const auto entries = g.Ptr32(Addr::FT_ENTRY_MANAGER_PTR))
  {
    for (u32 slot = 0; slot < 4; ++slot)
    {
      const u32 e = *entries + slot * 0x244u;
      const auto entry_id = g.U32(e);
      if (!entry_id || *entry_id == 0xFFFFFFFFu)
        continue;
      const auto owner = g.Ptr32(e + 0x28u);
      const auto odata = owner ? g.Ptr32(*owner) : std::nullopt;
      const u32 damage = odata ? g.U32(*odata + 0x24u).value_or(0) : 0;
      const u32 stocks = odata ? g.U32(*odata + 0x34u).value_or(0) : 0;
      const u8* active_p = g.Ptr(e + 0x0Au, 1);
      const u32 active = active_p ? *active_p : 0;
      const auto fighter = g.Ptr32(e + 0x34u + 8u * (active < 2 ? active : 0));
      const auto acc = fighter ? g.Ptr32(*fighter + 0x60u) : std::nullopt;
      const auto enm = acc ? g.Ptr32(*acc + 0xD8u) : std::nullopt;
      const auto posture = enm ? g.Ptr32(*enm + 0x0Cu) : std::nullopt;
      const auto status = acc ? g.Ptr32(*acc + 0x70u) : std::nullopt;
      const u32 px = posture ? g.U32(*posture + 0x0Cu).value_or(0) : 0;
      const u32 py = posture ? g.U32(*posture + 0x10u).value_or(0) : 0;
      const u32 st = status ? g.U32(*status + 0x34u).value_or(0) : 0;
      const u32 base = 4 + slot * 5;
      words[base + 0] = damage;
      words[base + 1] = stocks;
      words[base + 2] = px;
      words[base + 3] = py;
      words[base + 4] = st;
    }
  }
  return XXH3_64bits(words, sizeof(words));
}

namespace GuestRenderSkip
{
namespace
{
constexpr u32 SCENE_ROOT = 0x8059FF80u;  // g_gfSceneRoot (.sbss)
constexpr u32 LAYER_FLAGS = 0x399u;
constexpr u32 LAYER_STRIDE = 0x18u;
constexpr int LAYERS = 9;
constexpr u8 LAYER_DRAW = 0x80u;
constexpr u32 ROOT_SHADOW = 0x464u;
constexpr u8 SHADOW_ON = 0x40u;
constexpr u32 LAYER_COPY = 0x4F8u;  // per layer {u8 on, s8 gfCopyEFBMgr slot}
constexpr u8 NO_COPY = 0xFFu;

struct Cleared
{
  u32 addr = 0;
  u8 before = 0;
  u8 written = 0;
};

Cleared s_cleared[2 * LAYERS + 1]{};
int s_count = 0;
u64 s_passes = 0;

u8* WritablePtr(Memory::MemoryManager& mem, u32 addr)
{
  if (!IsMemAddr(addr, 1))
    return nullptr;
  if (addr >= MEM2_START)
  {
    u8* base = mem.GetRollbackAlias(true);
    if (!base)
      base = mem.GetEXRAM();
    const u32 off = addr - MEM2_START;
    return (base && off < mem.GetExRamSize()) ? base + off : nullptr;
  }
  u8* base = mem.GetRollbackAlias(false);
  if (!base)
    base = mem.GetRAM();
  const u32 off = addr - MEM1_START;
  return (base && off < mem.GetRamSize()) ? base + off : nullptr;
}
}  // namespace

int Mode()
{
  static const int mode = [] {
    const char* v = std::getenv("YG_SKIP_GUEST_RENDER");
    return (v && *v) ? std::atoi(v) : 0;
  }();
  return mode;
}

void Restore(Core::System& system)
{
  if (s_count == 0)
    return;
  auto& mem = system.GetMemory();
  for (int n = 0; n < s_count; ++n)
  {
    const Cleared& c = s_cleared[n];
    if (u8* p = WritablePtr(mem, c.addr); p && *p == c.written)
      *p = c.before;
  }
  s_count = 0;
}

void Suppress(Core::System& system)
{
  if (s_count != 0)
    Restore(system);
  auto& mem = system.GetMemory();
  const GuestReader g(mem);
  const auto root_opt = g.Ptr32(SCENE_ROOT);
  if (!root_opt)
    return;
  const u32 root = *root_opt;
  if (!IsMemAddr(root + LAYER_FLAGS, LAYER_STRIDE * LAYERS) || !IsMemAddr(root + ROOT_SHADOW, 1) ||
      !IsMemAddr(root + LAYER_COPY, 2 * LAYERS))
    return;

  const auto clear_bit = [&](u32 addr, u8 bit) {
    u8* p = WritablePtr(mem, addr);
    if (!p || !(*p & bit))
      return;
    const u8 before = *p;
    const u8 after = static_cast<u8>(before & ~bit);
    s_cleared[s_count++] = {addr, before, after};
    *p = after;
  };

  for (int k = 0; k < LAYERS; ++k)
  {
    clear_bit(root + LAYER_FLAGS + LAYER_STRIDE * k, LAYER_DRAW);
    const u32 copy = root + LAYER_COPY + 2 * k;
    const u8* on_p = WritablePtr(mem, copy);
    u8* slot_p = WritablePtr(mem, copy + 1);
    if (on_p && slot_p && *on_p != 0 && static_cast<s8>(*slot_p) >= 0)
    {
      const u8 before = *slot_p;
      s_cleared[s_count++] = {copy + 1, before, NO_COPY};
      *slot_p = NO_COPY;
    }
  }
  clear_bit(root + ROOT_SHADOW, SHADOW_ON);
  ++s_passes;
}

u64 SkippedPasses()
{
  return s_passes;
}
}  // namespace GuestRenderSkip

namespace DirectPads
{
namespace
{
constexpr u32 PAD_SYSTEM_PTR = 0x805A0040u;  // gfPadSystem* (0x805BACC0)
constexpr u32 PAD_STATUS = 0x805BAD00u;      // gfPadStatus[8], stride 0x40
constexpr u32 PAD_STRIDE = 0x40u;
constexpr u32 WII_PADS = 4u;
constexpr u32 PAD_ERROR_OFF = 0x38u;
constexpr u32 PAD_TYPE_OFF = 0x3Fu;
constexpr u32 PAD_CONFIG = 0x805B7480u;
constexpr u8 PAD_ACTION_SHIELD = 3u;
constexpr u8 LIGHT_PRESS_THRESHOLD = 45u;

bool s_active = false;
std::array<u8, 4 * PAD_STRIDE> s_slots{};
u64 s_injected = 0;

s8 ClampS8(s8 var, s8 org)
{
  if (org > 0)
  {
    const s8 min = static_cast<s8>(-128 + org);
    if (var < min)
      var = min;
  }
  else if (org < 0)
  {
    const s8 max = static_cast<s8>(127 + org);
    if (var > max)
      var = max;
  }
  return static_cast<s8>(var - org);
}

u8 ClampU8(u8 var, u8 org)
{
  if (var < org)
    var = org;
  return static_cast<u8>(var - org);
}

u16 LightPressesForPort(const Memory::MemoryManager& mem, int port)
{
  constexpr u32 HOOK_L = 0x80029700u;
  constexpr u32 HOOK_R = 0x80029708u;
  const GuestReader g(const_cast<Memory::MemoryManager&>(mem));
  const u8* layout = g.Ptr(PAD_CONFIG + static_cast<u32>(port) * 0xCu, 2);
  if (!layout)
    return 0;
  const auto hooked = [&g](u32 at) {
    const auto op = g.U32(at);
    return op && (*op >> 26) == 18u;
  };
  u16 light = 0;
  if (layout[0] != PAD_ACTION_SHIELD && hooked(HOOK_L))
    light |= PAD_TRIGGER_L;
  if (layout[1] != PAD_ACTION_SHIELD && hooked(HOOK_R))
    light |= PAD_TRIGGER_R;
  return light;
}

void WriteAllSlots(Memory::MemoryManager& mem)
{
  static const std::array<u8, PAD_STRIDE> empty_wii = [] {
    std::array<u8, PAD_STRIDE> pad{};
    pad[PAD_ERROR_OFF] = 0xFFu;
    pad[PAD_TYPE_OFF] = 2u;
    return pad;
  }();
  for (u32 port = 0; port < 4; ++port)
  {
    const u32 gc_addr = PAD_STATUS + port * PAD_STRIDE;
    const u32 wii_addr = PAD_STATUS + (WII_PADS + port) * PAD_STRIDE;
    mem.CopyToEmu(gc_addr, s_slots.data() + port * PAD_STRIDE, PAD_STRIDE);
    mem.CopyToEmu(wii_addr, empty_wii.data(), PAD_STRIDE);
  }
}
}  // namespace

bool Enabled()
{
  static const bool on = [] {
    const char* v = std::getenv("YG_DIRECT_PADS");
    return v && v[0] == '1';
  }();
  return on;
}

void HostDecodePadSlot(const GCPadStatus& st, u16 light, u8* pad)
{
  std::memset(pad, 0, PAD_STRIDE);
  const u16 buttons = st.button & 0x1F7Fu;
  pad[2] = static_cast<u8>(buttons >> 8);
  pad[3] = static_cast<u8>(buttons);
  pad[6] = pad[2];
  pad[7] = pad[3];
  pad[0x30] = static_cast<u8>(ClampS8(static_cast<s8>(st.stickX - 128), 0));
  pad[0x31] = static_cast<u8>(ClampS8(static_cast<s8>(st.stickY - 128), 0));
  pad[0x32] = static_cast<u8>(ClampS8(static_cast<s8>(st.substickX - 128), 0));
  pad[0x33] = static_cast<u8>(ClampS8(static_cast<s8>(st.substickY - 128), 0));
  pad[0x34] = ClampU8(st.triggerLeft, 0);
  pad[0x35] = ClampU8(st.triggerRight, 0);
  if (st.isConnected)
  {
    if ((light & PAD_TRIGGER_L) && pad[0x34] >= LIGHT_PRESS_THRESHOLD)
      pad[3] |= PAD_TRIGGER_L;
    if ((light & PAD_TRIGGER_R) && pad[0x35] >= LIGHT_PRESS_THRESHOLD)
      pad[3] |= PAD_TRIGGER_R;
    pad[7] = pad[3];
  }
  pad[PAD_ERROR_OFF] = st.isConnected ? 0u : 0xFFu;
}

void ApplyAtLoopTop(Core::System& system, const std::array<GCPadStatus, 4>& pads)
{
  auto& mem = system.GetMemory();
  for (int port = 0; port < 4; ++port)
  {
    const u16 light = LightPressesForPort(mem, port);
    HostDecodePadSlot(pads[port], light, s_slots.data() + port * PAD_STRIDE);
  }
  s_active = true;
  WriteAllSlots(mem);
  const GuestReader g(mem);
  if (const auto pad_sys = g.Ptr32(PAD_SYSTEM_PTR))
  {
    if (const u8* f = g.Ptr(*pad_sys + 0x34u, 1); f && (*f & 0x08u))
    {
      const u8 cleared = static_cast<u8>(*f & ~0x08u);
      mem.CopyToEmu(*pad_sys + 0x34u, &cleared, 1);
    }
  }
  ++s_injected;
}

void OnPadThreadUpdated(Core::System& system)
{
  if (!s_active)
    return;
  WriteAllSlots(system.GetMemory());
}

void Clear()
{
  s_active = false;
}

u64 InjectedFrames()
{
  return s_injected;
}
}  // namespace DirectPads
}  // namespace Rollback
