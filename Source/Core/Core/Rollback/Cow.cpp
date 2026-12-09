// Copyright 2026 YouGame
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/Rollback/Cow.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include <xxh3.h>

#if defined(_M_X86_64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(_M_ARM_64)
#include <arm_neon.h>
#endif

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "Common/CPUDetect.h"
#include "Common/Logging/Log.h"
#include "Core/Core.h"
#include "Core/HW/Memmap.h"
#include "Core/MemTools.h"
#include "Core/Rollback/Rollback.h"
#include "Core/Rollback/UndoLog.h"
#include "Core/System.h"

namespace Rollback::Cow
{
namespace
{
constexpr u32 MEM2_PHYSICAL = 0x10000000u;
constexpr std::size_t MAX_VIEWS = 64;
constexpr std::size_t MAX_PARTS = 9;  // 1 caller + up to 8 helper threads
constexpr std::size_t GRANULE = UndoLog::GRANULE;
static_assert(GRANULE == 64, "SIMD granule kernels assume 64-byte granules");
// The widest single host store (AVX-512, arm64 DC ZVA).
constexpr std::size_t MAX_ACCESS = 64;
// Spare page buffers kept ready at each snapshot so a fault rarely allocates.
constexpr std::size_t RESERVE_PAGES = 512;
// A worker checksum holds the lock for this much RAM at a time: a fault on the CPU thread waits
// at most one batch's hashing (a few tens of microseconds), not the whole of RAM's.
constexpr std::size_t CHECKSUM_BATCH_BYTES = 128 * 1024;

// Hot pages. A fault costs far more than a page diff, and games write mostly the same pages every
// frame. So a recently written page stays writable with a dense aligned shadow copy; each snapshot
// runs a fused SIMD pass over hot pages to log only changed 64-byte granules and update shadows.
int EnvHeat(const char* name, int fallback)
{
  const char* value = std::getenv(name);
  return value && *value ? std::clamp(std::atoi(value), 0, 255) : fallback;
}
const bool PER_FRAME_SAVES = [] {
  const char* value = std::getenv("YG_CONFIRMED_SAVE_EVERY");
  return !(value && value[0] == '0');
}();
const u8 HEAT_AFTER_FAULT = static_cast<u8>(EnvHeat("YG_COW_FAULT_HEAT", 64));
const u8 HEAT_WHILE_CHANGING = static_cast<u8>(EnvHeat("YG_COW_HEAT", PER_FRAME_SAVES ? 64 : 255));

// Granule saves (default on). YG_COW_GRANULES=0 falls back to whole-page copies.
bool GRANULE_SAVES = [] {
  const char* value = std::getenv("YG_COW_GRANULES");
  return !(value && value[0] == '0');
}();

// Parallel fused shadow scan (YG_COW_DIFF_THREADS=<n>, 0-8): caller + n helpers.
const int DIFF_THREADS = [] {
  const char* value = std::getenv("YG_COW_DIFF_THREADS");
  if (value && *value)
    return std::clamp(std::atoi(value), 0, 8);
  return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) - 3, 0, 3);
}();
// Below this many hot pages the hand-off costs more than it saves. Tests lower it.
std::size_t s_min_parallel_pages = 128;

// ---- Portable aligned allocation & CPU SIMD detection ----

u8* AlignedAlloc64(std::size_t bytes)
{
  const std::size_t padded = (bytes + 63) & ~std::size_t{63};
#ifdef _WIN32
  return static_cast<u8*>(_aligned_malloc(padded, 64));
#else
  return static_cast<u8*>(std::aligned_alloc(64, padded));
#endif
}

void AlignedFree64(u8* ptr)
{
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct AlignedDeleter
{
  void operator()(u8* p) const { AlignedFree64(p); }
};
using AlignedPtr = std::unique_ptr<u8, AlignedDeleter>;

inline void CpuPause()
{
#if defined(_M_X86_64)
  _mm_pause();
#elif defined(_M_ARM_64)
  asm volatile("yield" ::: "memory");
#endif
}

#if defined(_M_X86_64)
bool HasAVX2()
{
  static const bool avx2 = [] {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") != 0;
#elif defined(_MSC_VER)
    int info[4]{};
    __cpuidex(info, 7, 0);
    return cpu_info.bAVX && (info[1] & (1 << 5)) != 0;
#else
    return false;
#endif
  }();
  return avx2;
}
#endif

// ---- Low-latency atomic thread pool (brief spin, then C++20 atomic::wait) ----

class DiffPool
{
public:
  explicit DiffPool(int helpers) : m_helpers(helpers)
  {
    m_threads.reserve(static_cast<std::size_t>(helpers));
    for (int i = 0; i < helpers; ++i)
      m_threads.emplace_back([this, i] { Run(i + 1); });
  }
  int Parts() const { return m_helpers + 1; }
  void RunParts(const std::function<void(int)>& job)
  {
    if (m_helpers == 0)
    {
      job(0);
      return;
    }
    m_job = &job;
    m_pending.store(m_helpers, std::memory_order_release);
    m_generation.fetch_add(1, std::memory_order_release);
    m_generation.notify_all();
    job(0);
    while (m_pending.load(std::memory_order_acquire) != 0)
      CpuPause();
    m_job = nullptr;
  }

private:
  void Run(int part)
  {
    u64 seen = 0;
    for (;;)
    {
      int spins = 0;
      while (m_generation.load(std::memory_order_acquire) == seen)
      {
        if (++spins < 1500)
        {
          CpuPause();
          continue;
        }
        m_generation.wait(seen, std::memory_order_acquire);
      }
      seen = m_generation.load(std::memory_order_acquire);
      (*m_job)(part);
      m_pending.fetch_sub(1, std::memory_order_release);
    }
  }

  int m_helpers = 0;
  std::atomic<u64> m_generation{0};
  std::atomic<int> m_pending{0};
  const std::function<void(int)>* m_job = nullptr;
  std::vector<std::thread> m_threads;
};

// Never destroyed, like the tracker: its threads wait for work until the process ends.
DiffPool& Pool()
{
  static DiffPool* const pool = new DiffPool(DIFF_THREADS);
  return *pool;
}

// ---- Compact recycled delta arenas ----

struct RawArena
{
  u8* buf = nullptr;
  std::size_t size = 0;
  std::size_t cap = 0;

  RawArena() = default;
  RawArena(const RawArena&) = delete;
  RawArena& operator=(const RawArena&) = delete;
  RawArena(RawArena&& o) noexcept : buf(o.buf), size(o.size), cap(o.cap)
  {
    o.buf = nullptr;
    o.size = 0;
    o.cap = 0;
  }
  RawArena& operator=(RawArena&& o) noexcept
  {
    if (this != &o)
    {
      AlignedFree64(buf);
      buf = o.buf;
      size = o.size;
      cap = o.cap;
      o.buf = nullptr;
      o.size = 0;
      o.cap = 0;
    }
    return *this;
  }
  ~RawArena() { AlignedFree64(buf); }

  void Reserve(std::size_t needed)
  {
    if (needed <= cap)
      return;
    std::size_t new_cap = std::max(cap * 2, needed);
    new_cap = (new_cap + 4095) & ~std::size_t{4095};
    u8* next = AlignedAlloc64(new_cap);
    if (buf && size > 0)
      std::memcpy(next, buf, size);
    AlignedFree64(buf);
    buf = next;
    cap = new_cap;
  }

  u8* EnsureTail(std::size_t extra)
  {
    if (size + extra > cap)
      Reserve(size + extra);
    return buf + size;
  }

  void Clear() { size = 0; }
};

struct DeltaHeader
{
  u32 page;
  u32 offset;
  UndoLog::Granules mask;
};

struct PartSlice
{
  std::vector<DeltaHeader> headers;
  RawArena payload;

  void Reset()
  {
    headers.clear();
    payload.Clear();
  }
};

struct FaultEntry
{
  u32 page;
  u8* data;  // page_size bytes from Tracker::fault_free (signal-safe, no malloc in HandleFault)
};

// One snapshot's undo log. Recycled across snapshots via Tracker::free_logs (zero per-frame heap
// allocations). Non-oldest drops attach the newer SnapLog onto `merged_after` in O(1), so reverse
// chronological application always leaves the oldest pre-image in place.
struct SnapLog
{
  u64 id = 0;
  std::vector<FaultEntry> fault_entries;
  std::array<PartSlice, MAX_PARTS> parts;
  u32 active_parts = 0;
  std::vector<std::unique_ptr<SnapLog>> merged_after;

  void Reset(u64 new_id)
  {
    id = new_id;
    fault_entries.clear();
    for (u32 i = 0; i < active_parts; ++i)
      parts[i].Reset();
    active_parts = 0;
    merged_after.clear();
  }
};

struct ViewInfo
{
  u8* base;
  u8* end;
  std::size_t first_page;
};

// Flat hot-page entry kept sorted by `page` for hardware-prefetcher friendly streaming scans.
struct HotPage
{
  u8* live;
  u8* shadow;
  u32 page;
  u32 physical;
  u8 heat;
  u8 full_granules;  // 1 if every byte of the page is tracked
  u16 has_partial;   // 1 if any granule in the page has a partial byte mask
};

// Precomputed 64-byte mask for one partial granule (0xFF = tracked byte, 0x00 = untracked byte).
struct PartialGranule
{
  u16 granule;
  alignas(64) u8 byte_mask[64];
};

// The tracker's lock: worker checksums yield whenever the CPU thread or a fault is waiting.
class TrackerLock
{
public:
  void lock()
  {
    m_waiting.fetch_add(1, std::memory_order_relaxed);
    m_mutex.lock();
    m_waiting.fetch_sub(1, std::memory_order_relaxed);
  }
  void unlock() { m_mutex.unlock(); }
  void LockBehindOthers()
  {
    while (true)
    {
      while (m_waiting.load(std::memory_order_acquire) > 0)
        std::this_thread::yield();
      m_mutex.lock();
      if (m_waiting.load(std::memory_order_acquire) == 0)
        return;
      m_mutex.unlock();
    }
  }

private:
  std::mutex m_mutex;
  std::atomic<int> m_waiting{0};
};

struct Tracker
{
  TrackerLock lock;
  const void* owner = nullptr;
  std::size_t page_size = 0;
  std::size_t page_count = 0;
  std::size_t granules_per_page = 0;
  UndoLog::Granules all_granules{};
  std::vector<Area> areas;
  std::vector<std::size_t> area_first_page;
  std::vector<ViewInfo> views;

  // Compact undo log ring + recycled SnapLog pool + signal-safe whole-page fault buffer pool.
  std::deque<std::unique_ptr<SnapLog>> logs;
  std::vector<std::unique_ptr<SnapLog>> free_logs;
  std::vector<AlignedPtr> fault_blocks;
  std::vector<u8*> fault_free;
  // Per page: id of newest SnapLog that recorded a whole-page fault_entry for it, and its pointer.
  std::vector<u64> fault_recorded_in;
  std::vector<const u8*> fault_recorded_ptr;

  // Per page: bit v set when writable in views[v].
  std::vector<u64> open_in;
  // Hot shadowed pages (sorted by `page`) and newly-opened unshadowed pages.
  std::vector<HotPage> hot_pages;
  std::vector<u32> open_unshadowed;
  std::vector<u8> heat;
  std::vector<u8> fault_recorded;
  std::vector<u8*> shadow;
  std::vector<AlignedPtr> shadow_blocks;
  std::vector<u8*> shadow_free;

  // Reusable scratch buffers (zero per-frame heap allocations).
  std::vector<u32> cold_scratch;
  std::vector<u32> report_mark;
  u32 report_gen = 0;
  std::vector<u32> report_pages;
  std::vector<u32> report_slot;
  std::vector<u8> report_targets;
  bool dirty_since_snapshot = true;

  // Gameplay-only region filter (SetTrackedRegions): flat mask tables, zero unordered_map.
  bool region_filtered = false;
  std::vector<u8> page_tracked;
  std::vector<u8> page_full_granules;
  std::vector<u8> page_partial;
  std::vector<UndoLog::Granules> page_granules;
  std::vector<u32> page_partial_begin;
  std::vector<u32> page_partial_end;
  std::vector<PartialGranule> partial_granules;

  Counters counters;
  u64 next_id = 1;

  // Worker checksum state.
  u64 job_id = 0;
  bool job_drop_pending = false;
  u64 done_id = 0;
  bool done_ok = false;
  ChecksumResult done;
  std::size_t test_batch_pages = 0;
  std::function<void()> test_between_batches;
};

Tracker& T()
{
  static Tracker* const tracker = new Tracker;
  return *tracker;
}

std::atomic<bool> s_armed{false};

std::size_t HostPageSize()
{
#ifdef _WIN32
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwPageSize;
#else
  return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
}

bool Protect(u8* address, std::size_t size, bool writable)
{
#ifdef _WIN32
  DWORD old_protect;
  if (VirtualProtect(address, size, writable ? PAGE_READWRITE : PAGE_READONLY, &old_protect))
    return true;
#else
  if (mprotect(address, size, writable ? (PROT_READ | PROT_WRITE) : PROT_READ) == 0)
    return true;
#endif
  ERROR_LOG_FMT(MEMMAP, "Rollback COW: could not make {} bytes at {} {}", size, fmt::ptr(address),
                writable ? "writable" : "read-only");
  return false;
}

u8* AliasOf(const Tracker& t, std::size_t page)
{
  // Fast 2-area path (MEM1 + MEM2), with generic fallback for tests/extra areas.
  if (t.areas.size() == 2)
  {
    const std::size_t a = page >= t.area_first_page[1] ? 1 : 0;
    return t.areas[a].alias + (page - t.area_first_page[a]) * t.page_size;
  }
  const std::size_t area = static_cast<std::size_t>(
      std::upper_bound(t.area_first_page.begin(), t.area_first_page.end(), page) -
      t.area_first_page.begin() - 1);
  return t.areas[area].alias + (page - t.area_first_page[area]) * t.page_size;
}

u32 PhysicalOf(const Tracker& t, std::size_t page)
{
  if (t.areas.size() == 2)
  {
    const std::size_t a = page >= t.area_first_page[1] ? 1 : 0;
    return t.areas[a].physical_address +
           static_cast<u32>((page - t.area_first_page[a]) * t.page_size);
  }
  const std::size_t area = static_cast<std::size_t>(
      std::upper_bound(t.area_first_page.begin(), t.area_first_page.end(), page) -
      t.area_first_page.begin() - 1);
  return t.areas[area].physical_address +
         static_cast<u32>((page - t.area_first_page[area]) * t.page_size);
}

const u8* PartialMaskOf(const Tracker& t, std::size_t page, std::size_t g)
{
  if (!t.region_filtered || !t.page_partial[page])
    return nullptr;
  const u32 lo = t.page_partial_begin[page];
  const u32 hi = t.page_partial_end[page];
  for (u32 i = lo; i < hi; ++i)
  {
    if (t.partial_granules[i].granule == g)
      return t.partial_granules[i].byte_mask;
  }
  return nullptr;
}

// ---- SIMD 64-byte granule & 4 KB sub-page kernels ----

inline bool GranuleDiffers64(const u8* a, const u8* b, const u8* mask64)
{
  if (!mask64)
  {
#if defined(_M_X86_64)
    const __m128i d0 =
        _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
    const __m128i d1 =
        _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16)),
                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16)));
    const __m128i d2 =
        _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 32)),
                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 32)));
    const __m128i d3 =
        _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 48)),
                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 48)));
    const __m128i any = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
    return _mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF;
#elif defined(_M_ARM_64)
    const uint8x16_t d0 = veorq_u8(vld1q_u8(a), vld1q_u8(b));
    const uint8x16_t d1 = veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16));
    const uint8x16_t d2 = veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32));
    const uint8x16_t d3 = veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48));
    const uint8x16_t any = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
    return vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0;
#else
    return std::memcmp(a, b, 64) != 0;
#endif
  }
#if defined(_M_X86_64)
  const __m128i d0 = _mm_and_si128(
      _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b))),
      _mm_load_si128(reinterpret_cast<const __m128i*>(mask64)));
  const __m128i d1 = _mm_and_si128(
      _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 16))),
      _mm_load_si128(reinterpret_cast<const __m128i*>(mask64 + 16)));
  const __m128i d2 = _mm_and_si128(
      _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 32)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 32))),
      _mm_load_si128(reinterpret_cast<const __m128i*>(mask64 + 32)));
  const __m128i d3 = _mm_and_si128(
      _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 48)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 48))),
      _mm_load_si128(reinterpret_cast<const __m128i*>(mask64 + 48)));
  const __m128i any = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
  return _mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF;
#elif defined(_M_ARM_64)
  const uint8x16_t d0 = vandq_u8(veorq_u8(vld1q_u8(a), vld1q_u8(b)), vld1q_u8(mask64));
  const uint8x16_t d1 = vandq_u8(veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16)), vld1q_u8(mask64 + 16));
  const uint8x16_t d2 = vandq_u8(veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32)), vld1q_u8(mask64 + 32));
  const uint8x16_t d3 = vandq_u8(veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48)), vld1q_u8(mask64 + 48));
  const uint8x16_t any = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
  return vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0;
#else
  for (std::size_t i = 0; i < 64; ++i)
    if ((a[i] ^ b[i]) & mask64[i])
      return true;
  return false;
#endif
}

inline void ApplyMasked64(u8* __restrict dst, const u8* __restrict src,
                          const u8* __restrict mask64)
{
  if (!mask64)
  {
    std::memcpy(dst, src, 64);
    return;
  }
#if defined(_M_X86_64)
  for (std::size_t k = 0; k < 64; k += 16)
  {
    const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + k));
    const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
    const __m128i m = _mm_load_si128(reinterpret_cast<const __m128i*>(mask64 + k));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k),
                     _mm_or_si128(_mm_andnot_si128(m, d), _mm_and_si128(m, s)));
  }
#elif defined(_M_ARM_64)
  for (std::size_t k = 0; k < 64; k += 16)
    vst1q_u8(dst + k, vbslq_u8(vld1q_u8(mask64 + k), vld1q_u8(src + k), vld1q_u8(dst + k)));
#else
  for (std::size_t k = 0; k < 64; ++k)
    dst[k] = static_cast<u8>((dst[k] & ~mask64[k]) | (src[k] & mask64[k]));
#endif
}

#if defined(_M_X86_64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
u64 FusedDiffBlock4K_AVX2(const u8* __restrict live, u8* __restrict shadow, u8* __restrict out,
                          std::size_t* out_bytes)
{
  u64 mask = 0;
  std::size_t written = 0;
  for (std::size_t g = 0; g < 64; g += 4)
  {
    const std::size_t base = g * 64;
    __m256i acc = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + base)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + base)));
    for (std::size_t k = 32; k < 256; k += 32)
    {
      acc = _mm256_or_si256(
          acc, _mm256_xor_si256(
                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + base + k)),
                   _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + base + k))));
    }
    if (_mm256_testz_si256(acc, acc)) [[likely]]
      continue;
    for (std::size_t j = 0; j < 4; ++j)
    {
      const std::size_t off = base + j * 64;
      const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + off));
      const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + off));
      const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + off + 32));
      const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + off + 32));
      const __m256i diff = _mm256_or_si256(_mm256_xor_si256(l0, s0), _mm256_xor_si256(l1, s1));
      if (!_mm256_testz_si256(diff, diff))
      {
        mask |= u64{1} << (g + j);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + written), s0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + written + 32), s1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(shadow + off), l0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(shadow + off + 32), l1);
        written += 64;
      }
    }
  }
  *out_bytes = written;
  return mask;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void SyncBlock4K_AVX2(u8* __restrict live, const u8* __restrict shadow)
{
  for (std::size_t base = 0; base < 4096; base += 256)
  {
    __m256i acc = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + base)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + base)));
    for (std::size_t k = 32; k < 256; k += 32)
    {
      acc = _mm256_or_si256(
          acc, _mm256_xor_si256(
                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + base + k)),
                   _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + base + k))));
    }
    if (_mm256_testz_si256(acc, acc)) [[likely]]
      continue;
    for (std::size_t j = 0; j < 256; j += 64)
    {
      const std::size_t off = base + j;
      const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + off));
      const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + off));
      const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(live + off + 32));
      const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(shadow + off + 32));
      const __m256i diff = _mm256_or_si256(_mm256_xor_si256(l0, s0), _mm256_xor_si256(l1, s1));
      if (!_mm256_testz_si256(diff, diff))
      {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(live + off), s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(live + off + 32), s1);
      }
    }
  }
}

u64 FusedDiffBlock4K_SSE2(const u8* __restrict live, u8* __restrict shadow, u8* __restrict out,
                          std::size_t* out_bytes)
{
  const __m128i zero = _mm_setzero_si128();
  u64 mask = 0;
  std::size_t written = 0;
  for (std::size_t g = 0; g < 64; g += 4)
  {
    const std::size_t base = g * 64;
    __m128i acc = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(live + base)),
                                _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + base)));
    for (std::size_t k = 16; k < 256; k += 16)
    {
      acc = _mm_or_si128(
          acc, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(live + base + k)),
                             _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + base + k))));
    }
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) == 0xFFFF) [[likely]]
      continue;
    for (std::size_t j = 0; j < 4; ++j)
    {
      const std::size_t off = base + j * 64;
      const __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(live + off));
      const __m128i s0 = _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + off));
      const __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(live + off + 16));
      const __m128i s1 = _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + off + 16));
      const __m128i l2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(live + off + 32));
      const __m128i s2 = _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + off + 32));
      const __m128i l3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(live + off + 48));
      const __m128i s3 = _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + off + 48));
      const __m128i diff = _mm_or_si128(_mm_or_si128(_mm_xor_si128(l0, s0), _mm_xor_si128(l1, s1)),
                                        _mm_or_si128(_mm_xor_si128(l2, s2), _mm_xor_si128(l3, s3)));
      if (_mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) != 0xFFFF)
      {
        mask |= u64{1} << (g + j);
        _mm_store_si128(reinterpret_cast<__m128i*>(out + written), s0);
        _mm_store_si128(reinterpret_cast<__m128i*>(out + written + 16), s1);
        _mm_store_si128(reinterpret_cast<__m128i*>(out + written + 32), s2);
        _mm_store_si128(reinterpret_cast<__m128i*>(out + written + 48), s3);
        _mm_store_si128(reinterpret_cast<__m128i*>(shadow + off), l0);
        _mm_store_si128(reinterpret_cast<__m128i*>(shadow + off + 16), l1);
        _mm_store_si128(reinterpret_cast<__m128i*>(shadow + off + 32), l2);
        _mm_store_si128(reinterpret_cast<__m128i*>(shadow + off + 48), l3);
        written += 64;
      }
    }
  }
  *out_bytes = written;
  return mask;
}

void SyncBlock4K_SSE2(u8* __restrict live, const u8* __restrict shadow)
{
  const __m128i zero = _mm_setzero_si128();
  for (std::size_t base = 0; base < 4096; base += 256)
  {
    __m128i acc = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(live + base)),
                                _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + base)));
    for (std::size_t k = 16; k < 256; k += 16)
    {
      acc = _mm_or_si128(
          acc, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(live + base + k)),
                             _mm_load_si128(reinterpret_cast<const __m128i*>(shadow + base + k))));
    }
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) == 0xFFFF) [[likely]]
      continue;
    for (std::size_t j = 0; j < 256; j += 64)
    {
      const std::size_t off = base + j;
      if (GranuleDiffers64(live + off, shadow + off, nullptr))
        std::memcpy(live + off, shadow + off, 64);
    }
  }
}
#elif defined(_M_ARM_64)
u64 FusedDiffBlock4K_NEON(const u8* __restrict live, u8* __restrict shadow, u8* __restrict out,
                          std::size_t* out_bytes)
{
  u64 mask = 0;
  std::size_t written = 0;
  for (std::size_t g = 0; g < 64; g += 4)
  {
    const std::size_t base = g * 64;
    uint8x16_t acc = veorq_u8(vld1q_u8(live + base), vld1q_u8(shadow + base));
    for (std::size_t k = 16; k < 256; k += 16)
      acc = vorrq_u8(acc, veorq_u8(vld1q_u8(live + base + k), vld1q_u8(shadow + base + k)));
    if (vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0) [[likely]]
      continue;
    for (std::size_t j = 0; j < 4; ++j)
    {
      const std::size_t off = base + j * 64;
      const uint8x16_t l0 = vld1q_u8(live + off);
      const uint8x16_t s0 = vld1q_u8(shadow + off);
      const uint8x16_t l1 = vld1q_u8(live + off + 16);
      const uint8x16_t s1 = vld1q_u8(shadow + off + 16);
      const uint8x16_t l2 = vld1q_u8(live + off + 32);
      const uint8x16_t s2 = vld1q_u8(shadow + off + 32);
      const uint8x16_t l3 = vld1q_u8(live + off + 48);
      const uint8x16_t s3 = vld1q_u8(shadow + off + 48);
      const uint8x16_t diff = vorrq_u8(vorrq_u8(veorq_u8(l0, s0), veorq_u8(l1, s1)),
                                       vorrq_u8(veorq_u8(l2, s2), veorq_u8(l3, s3)));
      if (vmaxvq_u32(vreinterpretq_u32_u8(diff)) != 0)
      {
        mask |= u64{1} << (g + j);
        vst1q_u8(out + written, s0);
        vst1q_u8(out + written + 16, s1);
        vst1q_u8(out + written + 32, s2);
        vst1q_u8(out + written + 48, s3);
        vst1q_u8(shadow + off, l0);
        vst1q_u8(shadow + off + 16, l1);
        vst1q_u8(shadow + off + 32, l2);
        vst1q_u8(shadow + off + 48, l3);
        written += 64;
      }
    }
  }
  *out_bytes = written;
  return mask;
}

void SyncBlock4K_NEON(u8* __restrict live, const u8* __restrict shadow)
{
  for (std::size_t base = 0; base < 4096; base += 256)
  {
    uint8x16_t acc = veorq_u8(vld1q_u8(live + base), vld1q_u8(shadow + base));
    for (std::size_t k = 16; k < 256; k += 16)
      acc = vorrq_u8(acc, veorq_u8(vld1q_u8(live + base + k), vld1q_u8(shadow + base + k)));
    if (vmaxvq_u32(vreinterpretq_u32_u8(acc)) == 0) [[likely]]
      continue;
    for (std::size_t j = 0; j < 256; j += 64)
    {
      const std::size_t off = base + j;
      if (GranuleDiffers64(live + off, shadow + off, nullptr))
        std::memcpy(live + off, shadow + off, 64);
    }
  }
}
#endif

UndoLog::Granules FusedDiffFullPage(const u8* live, u8* shadow, std::size_t page_size, u8* out,
                                    std::size_t* out_bytes)
{
  UndoLog::Granules mask;
  std::size_t total_written = 0;
  const std::size_t blocks = page_size / 4096;
  if (blocks > 0 && page_size % 4096 == 0)
  {
#if defined(_M_X86_64)
    const bool avx2 = HasAVX2();
    for (std::size_t b = 0; b < blocks; ++b)
    {
      std::size_t written = 0;
      const std::size_t off = b * 4096;
      mask.words[b] =
          avx2 ? FusedDiffBlock4K_AVX2(live + off, shadow + off, out + total_written, &written) :
                 FusedDiffBlock4K_SSE2(live + off, shadow + off, out + total_written, &written);
      total_written += written;
    }
#elif defined(_M_ARM_64)
    for (std::size_t b = 0; b < blocks; ++b)
    {
      std::size_t written = 0;
      const std::size_t off = b * 4096;
      mask.words[b] =
          FusedDiffBlock4K_NEON(live + off, shadow + off, out + total_written, &written);
      total_written += written;
    }
#else
    const std::size_t count = page_size / GRANULE;
    for (std::size_t g = 0; g < count; ++g)
    {
      const std::size_t off = g * GRANULE;
      if (std::memcmp(live + off, shadow + off, GRANULE) != 0)
      {
        mask.Add(g);
        std::memcpy(out + total_written, shadow + off, GRANULE);
        std::memcpy(shadow + off, live + off, GRANULE);
        total_written += GRANULE;
      }
    }
#endif
    *out_bytes = total_written;
    return mask;
  }
  const std::size_t step = std::min(GRANULE, page_size);
  const std::size_t count = std::max<std::size_t>(1, page_size / step);
  for (std::size_t g = 0; g < count; ++g)
  {
    const std::size_t off = g * step;
    if (std::memcmp(live + off, shadow + off, step) != 0)
    {
      mask.Add(g);
      std::memcpy(out + total_written, shadow + off, step);
      std::memcpy(shadow + off, live + off, step);
      total_written += step;
    }
  }
  *out_bytes = total_written;
  return mask;
}

UndoLog::Granules FusedDiffFilteredPage(const Tracker& t, const HotPage& hp, u8* out,
                                        std::size_t* out_bytes)
{
  UndoLog::Granules mask;
  std::size_t written = 0;
  const u8* const live = hp.live;
  u8* const shadow = hp.shadow;
  t.page_granules[hp.page].ForEach([&](std::size_t g) {
    const std::size_t off = g * GRANULE;
    const u8* const pmask = hp.has_partial ? PartialMaskOf(t, hp.page, g) : nullptr;
    if (GranuleDiffers64(live + off, shadow + off, pmask))
    {
      mask.Add(g);
      std::memcpy(out + written, shadow + off, GRANULE);
      std::memcpy(shadow + off, live + off, GRANULE);
      written += GRANULE;
    }
  });
  *out_bytes = written;
  return mask;
}

void SyncShadowToLiveFullPage(u8* live, const u8* shadow, std::size_t page_size)
{
  const std::size_t blocks = page_size / 4096;
  if (blocks > 0 && page_size % 4096 == 0)
  {
#if defined(_M_X86_64)
    const bool avx2 = HasAVX2();
    for (std::size_t b = 0; b < blocks; ++b)
    {
      if (avx2)
        SyncBlock4K_AVX2(live + b * 4096, shadow + b * 4096);
      else
        SyncBlock4K_SSE2(live + b * 4096, shadow + b * 4096);
    }
#elif defined(_M_ARM_64)
    for (std::size_t b = 0; b < blocks; ++b)
      SyncBlock4K_NEON(live + b * 4096, shadow + b * 4096);
#else
    if (std::memcmp(live, shadow, page_size) != 0)
      std::memcpy(live, shadow, page_size);
#endif
    return;
  }
  if (std::memcmp(live, shadow, page_size) != 0)
    std::memcpy(live, shadow, page_size);
}

void SyncShadowToLiveFilteredPage(const Tracker& t, const HotPage& hp)
{
  u8* const live = hp.live;
  const u8* const shadow = hp.shadow;
  t.page_granules[hp.page].ForEach([&](std::size_t g) {
    const std::size_t off = g * GRANULE;
    const u8* const pmask = hp.has_partial ? PartialMaskOf(t, hp.page, g) : nullptr;
    if (GranuleDiffers64(live + off, shadow + off, pmask))
      ApplyMasked64(live + off, shadow + off, pmask);
  });
}

// ---- Buffer pools & SnapLog helpers ----

void ReserveFaultBuffers(Tracker& t, std::size_t pages)
{
  constexpr std::size_t BLOCK = 64;
  while (t.fault_free.size() < pages)
  {
    t.fault_blocks.emplace_back(AlignedAlloc64(BLOCK * t.page_size));
    u8* const block = t.fault_blocks.back().get();
    for (std::size_t i = 0; i < BLOCK; ++i)
      t.fault_free.push_back(block + i * t.page_size);
  }
}

u8* TakeFaultBuffer(Tracker& t)
{
  if (t.fault_free.empty())
    ReserveFaultBuffers(t, 1);
  u8* const buf = t.fault_free.back();
  t.fault_free.pop_back();
  return buf;
}

u8* TakeShadow(Tracker& t)
{
  if (t.shadow_free.empty())
  {
    constexpr std::size_t BLOCK = 64;
    t.shadow_blocks.emplace_back(AlignedAlloc64(BLOCK * t.page_size));
    u8* const block = t.shadow_blocks.back().get();
    for (std::size_t i = 0; i < BLOCK; ++i)
      t.shadow_free.push_back(block + i * t.page_size);
  }
  u8* const buffer = t.shadow_free.back();
  t.shadow_free.pop_back();
  return buffer;
}

void ReleaseFaultEntries(Tracker& t, SnapLog& log)
{
  for (auto& sub : log.merged_after)
    ReleaseFaultEntries(t, *sub);
  for (const FaultEntry& fe : log.fault_entries)
    t.fault_free.push_back(fe.data);
  log.fault_entries.clear();
}

void RecycleLog(Tracker& t, std::unique_ptr<SnapLog> log)
{
  if (!log)
    return;
  for (auto& sub : log->merged_after)
    RecycleLog(t, std::move(sub));
  log->merged_after.clear();
  for (const FaultEntry& fe : log->fault_entries)
    t.fault_free.push_back(fe.data);
  log->Reset(0);
  t.free_logs.push_back(std::move(log));
}

std::unique_ptr<SnapLog> TakeLog(Tracker& t, u64 id)
{
  std::unique_ptr<SnapLog> log;
  if (!t.free_logs.empty())
  {
    log = std::move(t.free_logs.back());
    t.free_logs.pop_back();
  }
  else
  {
    log = std::make_unique<SnapLog>();
    log->fault_entries.reserve(1024);
    for (auto& part : log->parts)
    {
      part.headers.reserve(256);
      part.payload.Reserve(64 * 1024);
    }
  }
  log->Reset(id);
  return log;
}

std::deque<std::unique_ptr<SnapLog>>::iterator FindLog(Tracker& t, u64 id)
{
  return std::find_if(t.logs.begin(), t.logs.end(),
                      [id](const std::unique_ptr<SnapLog>& l) { return l->id == id; });
}

std::deque<std::unique_ptr<SnapLog>>::const_iterator FindLog(const Tracker& t, u64 id)
{
  return std::find_if(t.logs.begin(), t.logs.end(),
                      [id](const std::unique_ptr<SnapLog>& l) { return l->id == id; });
}

bool HasLog(const Tracker& t, u64 id)
{
  return id != 0 && FindLog(t, id) != t.logs.end();
}

bool LoggedWholeInNewest(const Tracker& t, std::size_t page)
{
  return !t.logs.empty() && t.fault_recorded_in[page] == t.logs.back()->id;
}

const u8* NewestFaultPreImage(const Tracker& t, std::size_t page)
{
  return LoggedWholeInNewest(t, page) ? t.fault_recorded_ptr[page] : nullptr;
}

bool RecordWholePageInNewest(Tracker& t, std::size_t page, const u8* contents)
{
  if (t.logs.empty() || LoggedWholeInNewest(t, page))
    return false;
  u8* const buf = TakeFaultBuffer(t);
  std::memcpy(buf, contents, t.page_size);
  SnapLog& newest = *t.logs.back();
  newest.fault_entries.push_back(FaultEntry{static_cast<u32>(page), buf});
  t.fault_recorded_in[page] = newest.id;
  t.fault_recorded_ptr[page] = buf;
  return true;
}

void MarkFaultEntriesRecordedIn(Tracker& t, const SnapLog& log, u64 id)
{
  // Oldest first so the earliest pre-image wins if a page appears twice across merged logs.
  for (const FaultEntry& fe : log.fault_entries)
  {
    if (t.fault_recorded_in[fe.page] != id)
    {
      t.fault_recorded_in[fe.page] = id;
      t.fault_recorded_ptr[fe.page] = fe.data;
    }
  }
  for (const auto& sub : log.merged_after)
    MarkFaultEntriesRecordedIn(t, *sub, id);
}

void ClearFaultRecordedMarks(Tracker& t, const SnapLog& log)
{
  for (const FaultEntry& fe : log.fault_entries)
  {
    t.fault_recorded_in[fe.page] = 0;
    t.fault_recorded_ptr[fe.page] = nullptr;
  }
  for (const auto& sub : log.merged_after)
    ClearFaultRecordedMarks(t, *sub);
}

// Visits every entry in `log` in strict reverse chronological order (newest -> oldest).
// Calls on_whole(page, data) for whole-page fault entries and on_delta(page, mask, packed_data)
// for packed granule delta entries.
template <typename OnWhole, typename OnDelta>
void ForEachLogEntryReverse(const SnapLog& log, OnWhole&& on_whole, OnDelta&& on_delta)
{
  for (std::size_t i = log.merged_after.size(); i-- > 0;)
    ForEachLogEntryReverse(*log.merged_after[i], on_whole, on_delta);
  for (std::size_t i = log.fault_entries.size(); i-- > 0;)
    on_whole(log.fault_entries[i].page, log.fault_entries[i].data);
  for (u32 p = log.active_parts; p-- > 0;)
  {
    const PartSlice& slice = log.parts[p];
    const u8* const base = slice.payload.buf;
    for (std::size_t i = slice.headers.size(); i-- > 0;)
    {
      const DeltaHeader& h = slice.headers[i];
      on_delta(h.page, h.mask, base + h.offset);
    }
  }
}

// ---- View construction & protection ----

bool BuildViews(const Tracker& t, const std::vector<View>& views, std::vector<ViewInfo>* out)
{
  out->clear();
  for (const View& view : views)
  {
    if (!view.writeable || !view.base)
      continue;
    for (std::size_t a = 0; a < t.areas.size(); ++a)
    {
      const Area& area = t.areas[a];
      const u64 start = std::max<u64>(view.physical_address, area.physical_address);
      const u64 end = std::min<u64>(u64{view.physical_address} + view.size,
                                    u64{area.physical_address} + area.size);
      if (start >= end)
        continue;
      u8* const base = view.base + (start - view.physical_address);
      if ((start - area.physical_address) % t.page_size != 0 ||
          (end - start) % t.page_size != 0 || reinterpret_cast<uintptr_t>(base) % t.page_size != 0)
      {
        ERROR_LOG_FMT(MEMMAP, "Rollback COW: a view of {:08x}..{:08x} is not page-aligned", start,
                      end);
        return false;
      }
      out->push_back(ViewInfo{base, base + (end - start),
                              t.area_first_page[a] + (start - area.physical_address) / t.page_size});
    }
  }
  if (out->size() > MAX_VIEWS)
  {
    ERROR_LOG_FMT(MEMMAP, "Rollback COW: {} views of guest RAM, at most {} supported", out->size(),
                  MAX_VIEWS);
    return false;
  }
  return true;
}

bool ProtectAll(Tracker& t)
{
  bool ok = true;
  if (!t.region_filtered)
  {
    for (const ViewInfo& view : t.views)
      ok &= Protect(view.base, static_cast<std::size_t>(view.end - view.base), false);
  }
  else
  {
    for (const ViewInfo& view : t.views)
    {
      const std::size_t view_pages = static_cast<std::size_t>(view.end - view.base) / t.page_size;
      ok &= Protect(view.base, static_cast<std::size_t>(view.end - view.base), true);
      std::size_t i = 0;
      while (i < view_pages)
      {
        if (!t.page_tracked[view.first_page + i])
        {
          ++i;
          continue;
        }
        const std::size_t first = i;
        while (i < view_pages && t.page_tracked[view.first_page + i])
          ++i;
        ok &= Protect(view.base + first * t.page_size, (i - first) * t.page_size, false);
      }
    }
  }
  std::fill(t.open_in.begin(), t.open_in.end(), 0);
  t.hot_pages.clear();
  t.open_unshadowed.clear();
  return ok;
}

void Reprotect(Tracker& t, const std::vector<u32>& pages)
{
  if (pages.empty())
    return;
  for (std::size_t v = 0; v < t.views.size(); ++v)
  {
    const u64 bit = u64{1} << v;
    const ViewInfo& view = t.views[v];
    std::size_t i = 0;
    while (i < pages.size())
    {
      if (!(t.open_in[pages[i]] & bit))
      {
        ++i;
        continue;
      }
      const std::size_t first = pages[i];
      std::size_t last = first;
      ++i;
      while (i < pages.size() && pages[i] == last + 1 && (t.open_in[pages[i]] & bit))
      {
        last = pages[i];
        ++i;
      }
      Protect(view.base + (first - view.first_page) * t.page_size,
              (last - first + 1) * t.page_size, false);
    }
  }
  for (const u32 page : pages)
    t.open_in[page] = 0;
  t.counters.pages_reprotected += pages.size();
}

void DropShadows(Tracker& t)
{
  for (const HotPage& hp : t.hot_pages)
  {
    t.shadow_free.push_back(hp.shadow);
    t.shadow[hp.page] = nullptr;
  }
  t.hot_pages.clear();
}

// Single-pass parallel fused SIMD diff + delta-arena log + shadow update + heat update.
void FinalizeHotPages(Tracker& t, bool update_heat)
{
  if (t.hot_pages.empty())
    return;
  if (t.logs.empty())
  {
    // No snapshot log open yet: just sync shadows if needed.
    return;
  }
  SnapLog& newest = *t.logs.back();
  const std::size_t n = t.hot_pages.size();
  const bool parallel = DIFF_THREADS > 0 && n >= s_min_parallel_pages;
  const std::size_t parts =
      parallel ? std::min<std::size_t>(static_cast<std::size_t>(Pool().Parts()), MAX_PARTS) : 1;
  newest.active_parts = std::max<u32>(newest.active_parts, static_cast<u32>(parts));
  const std::size_t page_size = t.page_size;
  std::array<u64, MAX_PARTS> part_granules{};

  const auto run_part = [&](int part_idx) {
    const std::size_t p = static_cast<std::size_t>(part_idx);
    if (p >= parts)
      return;
    const std::size_t lo = n * p / parts;
    const std::size_t hi = n * (p + 1) / parts;
    PartSlice& slice = newest.parts[p];
    u64 logged_granules = 0;
    for (std::size_t i = lo; i < hi; ++i)
    {
      HotPage& hp = t.hot_pages[i];
      u8* const dst = slice.payload.EnsureTail(page_size);
      std::size_t written = 0;
      const UndoLog::Granules mask =
          hp.full_granules ? FusedDiffFullPage(hp.live, hp.shadow, page_size, dst, &written) :
                             FusedDiffFilteredPage(t, hp, dst, &written);
      if (written > 0)
      {
        slice.headers.push_back(
            DeltaHeader{hp.page, static_cast<u32>(slice.payload.size), mask});
        slice.payload.size += written;
        logged_granules += mask.Count();
        if (update_heat)
          hp.heat = HEAT_WHILE_CHANGING;
      }
      else if (update_heat && hp.heat > 0)
      {
        --hp.heat;
      }
    }
    part_granules[p] = logged_granules;
  };

  if (parallel)
    Pool().RunParts(run_part);
  else
    run_part(0);

  t.counters.pages_diffed += n;
  for (std::size_t p = 0; p < parts; ++p)
    t.counters.granules_logged += part_granules[p];
}

// Compacts cooled pages out of hot_pages and open_unshadowed and re-protects them (zero allocs).
void SettleAndReprotect(Tracker& t, bool measure_unshadowed)
{
  t.cold_scratch.clear();

  // 1. Compact hot_pages in place (already sorted by page!).
  std::size_t write = 0;
  for (std::size_t i = 0; i < t.hot_pages.size(); ++i)
  {
    const HotPage& hp = t.hot_pages[i];
    if (hp.heat > 0)
    {
      if (write != i)
        t.hot_pages[write] = hp;
      ++write;
    }
    else
    {
      t.shadow_free.push_back(hp.shadow);
      t.shadow[hp.page] = nullptr;
      t.heat[hp.page] = 0;
      t.cold_scratch.push_back(hp.page);
    }
  }
  t.hot_pages.resize(write);

  // 2. Compact open_unshadowed in place.
  std::size_t uwrite = 0;
  for (std::size_t i = 0; i < t.open_unshadowed.size(); ++i)
  {
    const u32 page = t.open_unshadowed[i];
    if (measure_unshadowed && !t.fault_recorded[page])
    {
      const u8* const pre = NewestFaultPreImage(t, page);
      const bool changed = pre && std::memcmp(pre, AliasOf(t, page), t.page_size) != 0;
      t.heat[page] =
          changed ? HEAT_WHILE_CHANGING : static_cast<u8>(t.heat[page] > 0 ? t.heat[page] - 1 : 0);
    }
    t.fault_recorded[page] = 0;
    if (t.heat[page] > 0)
    {
      t.open_unshadowed[uwrite++] = page;
    }
    else
    {
      t.cold_scratch.push_back(page);
    }
  }
  t.open_unshadowed.resize(uwrite);

  if (!t.cold_scratch.empty())
  {
    std::sort(t.cold_scratch.begin(), t.cold_scratch.end());
    Reprotect(t, t.cold_scratch);
  }
}

void PromoteOpenPages(Tracker& t)
{
  if (t.open_unshadowed.empty())
    return;
  if (!GRANULE_SAVES)
  {
    for (const u32 page : t.open_unshadowed)
    {
      if (RecordWholePageInNewest(t, page, AliasOf(t, page)))
        ++t.counters.pages_copied;
    }
    return;
  }
  for (const u32 page : t.open_unshadowed)
  {
    u8* const live = AliasOf(t, page);
    u8* const shad = TakeShadow(t);
    std::memcpy(shad, live, t.page_size);
    t.shadow[page] = shad;
    const u8 full = (!t.region_filtered || t.page_full_granules[page]) ? 1 : 0;
    const u16 partial = (t.region_filtered && t.page_partial[page]) ? 1 : 0;
    t.hot_pages.push_back(
        HotPage{live, shad, page, PhysicalOf(t, page), t.heat[page], full, partial});
    ++t.counters.pages_copied;
  }
  t.open_unshadowed.clear();
  std::sort(t.hot_pages.begin(), t.hot_pages.end(),
            [](const HotPage& a, const HotPage& b) { return a.page < b.page; });
}

const u8* BaseOf(const Tracker& t, std::size_t page)
{
  return t.shadow[page] ? t.shadow[page] : AliasOf(t, page);
}

// Reconstructs pages [first, end) as they were at snapshot `id` for Checksum / StartChecksum.
void PagesAt(const Tracker& t, u64 id, std::size_t first, std::size_t end,
             std::vector<const u8*>* out, std::vector<u8>* scratch)
{
  out->resize(end - first);
  for (std::size_t p = first; p < end; ++p)
    (*out)[p - first] = BaseOf(t, p);

  const auto first_it = FindLog(t, id);
  if (first_it == t.logs.end())
    return;

  struct Op
  {
    u32 page;
    bool whole;
    UndoLog::Granules mask;
    const u8* data;
  };
  std::vector<Op> ops;
  std::vector<std::size_t> slot(end - first, SIZE_MAX);
  std::size_t built = 0;

  const std::size_t start_idx = static_cast<std::size_t>(first_it - t.logs.begin());
  for (std::size_t li = t.logs.size(); li-- > start_idx;)
  {
    ForEachLogEntryReverse(
        *t.logs[li],
        [&](u32 page, const u8* data) {
          if (page < first || page >= end)
            return;
          if (slot[page - first] == SIZE_MAX)
            slot[page - first] = built++;
          ops.push_back(Op{page, true, {}, data});
        },
        [&](u32 page, const UndoLog::Granules& mask, const u8* packed) {
          if (page < first || page >= end)
            return;
          if (slot[page - first] == SIZE_MAX)
            slot[page - first] = built++;
          ops.push_back(Op{page, false, mask, packed});
        });
  }
  if (built == 0)
    return;

  scratch->resize(built * t.page_size);
  for (std::size_t p = first; p < end; ++p)
  {
    const std::size_t s = slot[p - first];
    if (s != SIZE_MAX)
    {
      u8* const dst = scratch->data() + s * t.page_size;
      std::memcpy(dst, BaseOf(t, p), t.page_size);
      (*out)[p - first] = dst;
    }
  }
  const std::size_t step = std::min(GRANULE, t.page_size);
  for (const Op& op : ops)
  {
    u8* const dst = scratch->data() + slot[op.page - first] * t.page_size;
    if (op.whole)
    {
      std::memcpy(dst, op.data, t.page_size);
    }
    else
    {
      const u8* src = op.data;
      op.mask.ForEach([&](std::size_t g) {
        std::memcpy(dst + g * step, src, step);
        src += step;
      });
    }
  }
}

// Applies a whole-page pre-image to `dst` respecting region_filtered/partial masks.
void ApplyWholePreImage(const Tracker& t, u32 page, u8* dst, const u8* src)
{
  if (!t.region_filtered || t.page_full_granules[page])
  {
    std::memcpy(dst, src, t.page_size);
    return;
  }
  t.page_granules[page].ForEach([&](std::size_t g) {
    const std::size_t off = g * GRANULE;
    const u8* const pmask = PartialMaskOf(t, page, g);
    ApplyMasked64(dst + off, src + off, pmask);
  });
}

// Applies packed granules `mask` from `packed` to `dst` (and optionally `dst2`) respecting masks.
void ApplyPackedDelta(const Tracker& t, u32 page, const UndoLog::Granules& mask, const u8* packed,
                      u8* dst, u8* dst2)
{
  const std::size_t step = std::min(GRANULE, t.page_size);
  const bool check_partial = t.region_filtered && t.page_partial[page];
  const u8* src = packed;
  mask.ForEach([&](std::size_t g) {
    const std::size_t off = g * step;
    const u8* const pmask = check_partial ? PartialMaskOf(t, page, g) : nullptr;
    if (!pmask)
    {
      std::memcpy(dst + off, src, step);
      if (dst2)
        std::memcpy(dst2 + off, src, step);
    }
    else
    {
      ApplyMasked64(dst + off, src, pmask);
      if (dst2)
        ApplyMasked64(dst2 + off, src, pmask);
    }
    src += step;
  });
}

bool OpenPage(Tracker& t, std::size_t v, std::size_t page)
{
  if (t.region_filtered && !t.page_tracked[page])
    return false;
  const u64 bit = u64{1} << v;
  if (t.open_in[page] & bit)
    return false;
  if (!t.shadow[page] && RecordWholePageInNewest(t, page, AliasOf(t, page)))
  {
    ++t.counters.pages_recorded;
    t.fault_recorded[page] = 1;
    t.heat[page] = std::max(t.heat[page], HEAT_AFTER_FAULT);
  }
  const ViewInfo& view = t.views[v];
  if (!Protect(view.base + (page - view.first_page) * t.page_size, t.page_size, true))
    return false;
  if (t.open_in[page] == 0 && !t.shadow[page])
    t.open_unshadowed.push_back(static_cast<u32>(page));
  t.dirty_since_snapshot = true;
  std::atomic_ref(t.open_in[page]).store(t.open_in[page] | bit, std::memory_order_release);
  return true;
}

void UnprotectAll(Tracker& t)
{
  for (const ViewInfo& view : t.views)
    Protect(view.base, static_cast<std::size_t>(view.end - view.base), true);
}

void ClearLogs(Tracker& t)
{
  while (!t.logs.empty())
  {
    RecycleLog(t, std::move(t.logs.back()));
    t.logs.pop_back();
  }
  std::fill(t.fault_recorded_in.begin(), t.fault_recorded_in.end(), 0);
  std::fill(t.fault_recorded_ptr.begin(), t.fault_recorded_ptr.end(), nullptr);
}

void ResetLocked(Tracker& t)
{
  s_armed.store(false, std::memory_order_release);
  ClearLogs(t);
  t.owner = nullptr;
  t.page_count = 0;
  t.views.clear();
  t.areas.clear();
  t.area_first_page.clear();
  t.free_logs.clear();
  t.fault_free.clear();
  t.fault_blocks.clear();
  t.fault_recorded_in.clear();
  t.fault_recorded_ptr.clear();
  t.open_in.clear();
  t.hot_pages.clear();
  t.open_unshadowed.clear();
  t.heat.clear();
  t.fault_recorded.clear();
  t.shadow.clear();
  t.shadow_free.clear();
  t.shadow_blocks.clear();
  t.cold_scratch.clear();
  t.report_mark.clear();
  t.report_pages.clear();
  t.report_slot.clear();
  t.report_targets.clear();
  t.dirty_since_snapshot = true;
  t.region_filtered = false;
  t.page_tracked.clear();
  t.page_full_granules.clear();
  t.page_partial.clear();
  t.page_granules.clear();
  t.page_partial_begin.clear();
  t.page_partial_end.clear();
  t.partial_granules.clear();
}
}  // namespace

std::size_t PageSize()
{
  static const std::size_t page_size = HostPageSize();
  return page_size;
}

bool Arm(const void* owner, const std::vector<Area>& areas, const std::vector<View>& views)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (t.owner)
    return t.owner == owner;
  if (!EMM::IsExceptionHandlerSupported() || areas.empty())
    return false;

  t.page_size = PageSize();
  std::size_t pages = 0;
  for (const Area& area : areas)
  {
    if (!area.alias || area.size % t.page_size != 0 || area.physical_address % t.page_size != 0)
    {
      ResetLocked(t);
      return false;
    }
    t.area_first_page.push_back(pages);
    pages += area.size / t.page_size;
  }
  t.page_count = pages;
  t.granules_per_page = std::max<std::size_t>(1, t.page_size / GRANULE);
  t.all_granules = UndoLog::Granules::First(t.granules_per_page);
  t.areas = areas;
  if (!BuildViews(t, views, &t.views))
  {
    ResetLocked(t);
    return false;
  }
  ReserveFaultBuffers(t, RESERVE_PAGES);
  t.fault_recorded_in.assign(pages, 0);
  t.fault_recorded_ptr.assign(pages, nullptr);
  t.open_in.assign(pages, 0);
  t.hot_pages.reserve(pages / 8);
  t.open_unshadowed.reserve(512);
  t.cold_scratch.reserve(512);
  t.heat.assign(pages, 0);
  t.fault_recorded.assign(pages, 0);
  t.shadow.assign(pages, nullptr);
  t.report_mark.assign(pages, 0);
  t.report_slot.assign(pages, 0);
  t.dirty_since_snapshot = true;
  t.owner = owner;
  EMM::InstallCowFallbackHandler();
  s_armed.store(true, std::memory_order_release);
  if (!ProtectAll(t))
  {
    UnprotectAll(t);
    ResetLocked(t);
    return false;
  }
  NOTICE_LOG_FMT(ROLLBACK, "Rollback: copy-on-write snapshots over {} KB pages, {} views",
                 t.page_size / 1024, t.views.size());
  return true;
}

bool ArmForSystem(Core::System& system, const void* owner)
{
  auto& memory = system.GetMemory();
  std::vector<Area> areas;
  if (u8* alias = memory.GetRollbackAlias(false))
    areas.push_back(Area{alias, 0, memory.GetRamSize()});
  else
    return false;
  if (memory.HasPageTableMappings())
    return false;
  if (memory.GetEXRAM())
  {
    u8* alias = memory.GetRollbackAlias(true);
    if (!alias)
      return false;
    areas.push_back(Area{alias, MEM2_PHYSICAL, memory.GetExRamSize()});
  }
  std::vector<View> views;
  for (const auto& view : memory.GetGuestRamViews())
    views.push_back(View{view.base, view.physical_address, view.size, view.writeable});
  return Arm(owner, areas, views);
}

void Disarm(const void* owner)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner || t.owner != owner)
    return;
  UnprotectAll(t);
  ResetLocked(t);
}

bool IsArmedFor(const void* owner)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  return t.owner && t.owner == owner;
}

bool HasTrackedRegions()
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  return t.owner && t.region_filtered;
}

bool SetTrackedRegions(const void* owner, const std::vector<PhysRange>& include)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner || t.owner != owner)
    return false;

  UnprotectAll(t);
  DropShadows(t);
  ClearLogs(t);
  const std::size_t pages = t.page_count;
  t.open_in.assign(pages, 0);
  t.hot_pages.clear();
  t.open_unshadowed.clear();
  t.heat.assign(pages, 0);
  t.fault_recorded.assign(pages, 0);
  t.dirty_since_snapshot = true;

  t.page_tracked.clear();
  t.page_full_granules.clear();
  t.page_partial.clear();
  t.page_granules.clear();
  t.page_partial_begin.clear();
  t.page_partial_end.clear();
  t.partial_granules.clear();

  if (include.empty())
  {
    t.region_filtered = false;
    return ProtectAll(t);
  }

  const std::size_t granule = std::min(GRANULE, t.page_size);
  t.page_tracked.assign(pages, 0);
  t.page_full_granules.assign(pages, 0);
  t.page_partial.assign(pages, 0);
  t.page_granules.assign(pages, UndoLog::Granules{});
  t.page_partial_begin.assign(pages, 0);
  t.page_partial_end.assign(pages, 0);

  // Build temporary (page, granule) -> 64-bit byte mask list, then flatten into contiguous
  // 64-byte SIMD masks sorted by (page, granule).
  struct RawPartial
  {
    u32 page;
    u16 granule;
    u64 bits;
  };
  std::vector<RawPartial> raw_partials;

  u64 total_bytes = 0;
  for (std::size_t a = 0; a < t.areas.size(); ++a)
  {
    const u32 area_start = t.areas[a].physical_address;
    const u32 area_end = area_start + t.areas[a].size;
    const std::size_t first_page = t.area_first_page[a];
    for (const PhysRange& r : include)
    {
      const u32 s = std::max(r.phys_start, area_start);
      const u32 e = std::min(r.phys_end, area_end);
      if (s >= e)
        continue;
      total_bytes += e - s;
      u32 cur = s;
      while (cur < e)
      {
        const u32 off = cur - area_start;
        const std::size_t page = first_page + off / t.page_size;
        const std::size_t in_page = off % t.page_size;
        const std::size_t g = in_page / granule;
        const std::size_t lo = in_page % granule;
        const std::size_t step = std::min<std::size_t>(e - cur, granule - lo);
        const std::size_t hi = lo + step;

        t.page_tracked[page] = 1;
        t.page_granules[page].Add(g);

        const u64 bits = (lo == 0 && hi == granule) ? ~u64{0} :
                         (step == 64)               ? ~u64{0} :
                                                      (((u64{1} << step) - 1) << lo);
        raw_partials.push_back(RawPartial{static_cast<u32>(page), static_cast<u16>(g), bits});
        cur += static_cast<u32>(step);
      }
    }
  }

  std::sort(raw_partials.begin(), raw_partials.end(), [](const RawPartial& a, const RawPartial& b) {
    return a.page != b.page ? a.page < b.page : a.granule < b.granule;
  });

  // Merge duplicate (page, granule) entries; keep only truly partial ones (bits != ~0).
  std::size_t i = 0;
  while (i < raw_partials.size())
  {
    const u32 page = raw_partials[i].page;
    const u16 g = raw_partials[i].granule;
    u64 merged = raw_partials[i].bits;
    ++i;
    while (i < raw_partials.size() && raw_partials[i].page == page && raw_partials[i].granule == g)
    {
      merged |= raw_partials[i].bits;
      ++i;
    }
    if (merged == ~u64{0})
      continue;
    if (!t.page_partial[page])
    {
      t.page_partial[page] = 1;
      t.page_partial_begin[page] = static_cast<u32>(t.partial_granules.size());
    }
    PartialGranule pg{};
    pg.granule = g;
    for (unsigned b = 0; b < 64; ++b)
      pg.byte_mask[b] = ((merged >> b) & 1u) ? 0xFFu : 0x00u;
    t.partial_granules.push_back(pg);
    t.page_partial_end[page] = static_cast<u32>(t.partial_granules.size());
  }

  std::size_t tracked_pages = 0;
  for (std::size_t p = 0; p < pages; ++p)
  {
    if (!t.page_tracked[p])
      continue;
    ++tracked_pages;
    if (!t.page_partial[p] && t.page_granules[p] == t.all_granules)
      t.page_full_granules[p] = 1;
  }

  t.region_filtered = true;
  const bool ok = ProtectAll(t);
  NOTICE_LOG_FMT(ROLLBACK,
                 "Rollback COW: gameplay-only mask active — {} of {} pages tracked ({:.2f} MiB, "
                 "{} partial granules)",
                 tracked_pages, pages, static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                 t.partial_granules.size());
  return ok;
}

u64 Snapshot()
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner)
    return 0;
  ReserveFaultBuffers(t, t.open_unshadowed.size() + RESERVE_PAGES);
  FinalizeHotPages(t, true);
  SettleAndReprotect(t, true);
  const u64 id = t.next_id++;
  t.logs.push_back(TakeLog(t, id));
  PromoteOpenPages(t);
  t.dirty_since_snapshot = false;
  return id;
}

bool Has(u64 id)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  return t.owner && HasLog(t, id);
}

bool Restore(u64 id, const ChangedBlock& changed, const std::function<void()>& alongside,
             const ReportPageFilter& report_page, bool live_unchanged_since_snapshot)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  const auto first_it = FindLog(t, id);
  if (!t.owner || first_it == t.logs.end())
  {
    if (alongside)
      alongside();
    return false;
  }

  const std::size_t start_idx = static_cast<std::size_t>(first_it - t.logs.begin());
  const bool live_clean =
      live_unchanged_since_snapshot && !t.dirty_since_snapshot && t.open_unshadowed.empty();
  const bool has_changed = static_cast<bool>(changed);
  bool alongside_ran = false;

  if (!has_changed)
  {
    // Fastest path (e.g. gameplay-only mode): zero per-granule callback overhead.
    if (live_clean)
    {
      for (std::size_t li = t.logs.size(); li-- > start_idx;)
      {
        ForEachLogEntryReverse(
            *t.logs[li],
            [&](u32 page, const u8* data) {
              if (t.region_filtered && !t.page_tracked[page])
                return;
              u8* const live = AliasOf(t, page);
              ApplyWholePreImage(t, page, live, data);
              if (u8* const shad = t.shadow[page])
                ApplyWholePreImage(t, page, shad, data);
            },
            [&](u32 page, const UndoLog::Granules& mask, const u8* packed) {
              if (t.region_filtered && !t.page_tracked[page])
                return;
              ApplyPackedDelta(t, page, mask, packed, AliasOf(t, page), t.shadow[page]);
            });
      }
    }
    else
    {
      // Rewind shadow (for hot pages) and live (for unshadowed faulted pages), then sync shadows.
      for (std::size_t li = t.logs.size(); li-- > start_idx;)
      {
        ForEachLogEntryReverse(
            *t.logs[li],
            [&](u32 page, const u8* data) {
              if (t.region_filtered && !t.page_tracked[page])
                return;
              u8* const dst = t.shadow[page] ? t.shadow[page] : AliasOf(t, page);
              ApplyWholePreImage(t, page, dst, data);
            },
            [&](u32 page, const UndoLog::Granules& mask, const u8* packed) {
              if (t.region_filtered && !t.page_tracked[page])
                return;
              u8* const dst = t.shadow[page] ? t.shadow[page] : AliasOf(t, page);
              ApplyPackedDelta(t, page, mask, packed, dst, nullptr);
            });
      }
      const std::size_t n = t.hot_pages.size();
      const bool parallel = DIFF_THREADS > 0 && n >= s_min_parallel_pages;
      const auto sync_range = [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i)
        {
          const HotPage& hp = t.hot_pages[i];
          if (hp.full_granules)
            SyncShadowToLiveFullPage(hp.live, hp.shadow, t.page_size);
          else
            SyncShadowToLiveFilteredPage(t, hp);
        }
      };
      if (parallel)
      {
        DiffPool& pool = Pool();
        const std::size_t parts = static_cast<std::size_t>(pool.Parts());
        pool.RunParts([&](int part) {
          const std::size_t p = static_cast<std::size_t>(part);
          if (alongside && p == parts - 1)
            alongside();
          sync_range(n * p / parts, n * (p + 1) / parts);
        });
        alongside_ran = true;
      }
      else
      {
        sync_range(0, n);
      }
      t.counters.pages_diffed += n;
    }
  }
  else
  {
    // Reported path: pages excluded by `report_page` take the zero-callback fast path; pages that
    // need reporting have their target image built in `report_targets` so `changed` is called once
    // per differing granule right before `live` is overwritten.
    if (++t.report_gen == 0)
    {
      std::fill(t.report_mark.begin(), t.report_mark.end(), 0);
      t.report_gen = 1;
    }
    const u32 mark = t.report_gen;
    t.report_pages.clear();

    const auto want_report = [&](u32 page) -> bool {
      return !report_page || report_page(PhysicalOf(t, page));
    };

    const auto ensure_reported = [&](u32 page) -> u8* {
      if (t.report_mark[page] != mark)
      {
        t.report_mark[page] = mark;
        const std::size_t slot = t.report_pages.size();
        t.report_slot[page] = static_cast<u32>(slot);
        t.report_pages.push_back(page);
        const std::size_t off = slot * t.page_size;
        if (t.report_targets.size() < off + t.page_size)
          t.report_targets.resize(off + t.page_size);
        std::memcpy(t.report_targets.data() + off, BaseOf(t, page), t.page_size);
      }
      return t.report_targets.data() + static_cast<std::size_t>(t.report_slot[page]) * t.page_size;
    };

    // Pass 1: Walk logs newest -> id. Non-reported pages apply directly; reported pages apply into
    // `report_targets`.
    for (std::size_t li = t.logs.size(); li-- > start_idx;)
    {
      ForEachLogEntryReverse(
          *t.logs[li],
          [&](u32 page, const u8* data) {
            if (t.region_filtered && !t.page_tracked[page])
              return;
            if (want_report(page))
            {
              u8* const target = ensure_reported(page);
              ApplyWholePreImage(t, page, target, data);
            }
            else if (live_clean)
            {
              ApplyWholePreImage(t, page, AliasOf(t, page), data);
              if (u8* const shad = t.shadow[page])
                ApplyWholePreImage(t, page, shad, data);
            }
            else
            {
              u8* const dst = t.shadow[page] ? t.shadow[page] : AliasOf(t, page);
              ApplyWholePreImage(t, page, dst, data);
            }
          },
          [&](u32 page, const UndoLog::Granules& mask, const u8* packed) {
            if (t.region_filtered && !t.page_tracked[page])
              return;
            if (want_report(page))
            {
              u8* const target = ensure_reported(page);
              ApplyPackedDelta(t, page, mask, packed, target, nullptr);
            }
            else if (live_clean)
            {
              ApplyPackedDelta(t, page, mask, packed, AliasOf(t, page), t.shadow[page]);
            }
            else
            {
              u8* const dst = t.shadow[page] ? t.shadow[page] : AliasOf(t, page);
              ApplyPackedDelta(t, page, mask, packed, dst, nullptr);
            }
          });
    }

    // Pass 2: For dirty loads, sync non-reported hot pages in parallel and detect reported hot
    // pages whose live bytes moved since the newest snapshot.
    if (!live_clean && !t.hot_pages.empty())
    {
      const std::size_t n = t.hot_pages.size();
      if (report_page)
      {
        // Fast filtered path: almost all hot pages are non-reported, so sync them in parallel.
        const bool parallel = DIFF_THREADS > 0 && n >= s_min_parallel_pages;
        const auto sync_non_reported = [&](std::size_t lo, std::size_t hi) {
          for (std::size_t i = lo; i < hi; ++i)
          {
            const HotPage& hp = t.hot_pages[i];
            if (report_page(hp.physical))
              continue;
            if (hp.full_granules)
              SyncShadowToLiveFullPage(hp.live, hp.shadow, t.page_size);
            else
              SyncShadowToLiveFilteredPage(t, hp);
          }
        };
        if (parallel)
        {
          DiffPool& pool = Pool();
          const std::size_t parts = static_cast<std::size_t>(pool.Parts());
          pool.RunParts([&](int part) {
            const std::size_t p = static_cast<std::size_t>(part);
            if (alongside && p == parts - 1)
              alongside();
            sync_non_reported(n * p / parts, n * (p + 1) / parts);
          });
          alongside_ran = true;
        }
        else
        {
          sync_non_reported(0, n);
        }
        for (const HotPage& hp : t.hot_pages)
        {
          if (t.report_mark[hp.page] == mark || !report_page(hp.physical))
            continue;
          if (std::memcmp(hp.live, hp.shadow, t.page_size) != 0)
            ensure_reported(hp.page);
        }
      }
      else
      {
        // Unfiltered callback (e.g., CowTest): check every shadowed page not already in report_pages.
        std::vector<u8> dirty(n, 0);
        const bool parallel = DIFF_THREADS > 0 && n >= s_min_parallel_pages;
        const auto scan_range = [&](std::size_t lo, std::size_t hi) {
          for (std::size_t i = lo; i < hi; ++i)
          {
            const HotPage& hp = t.hot_pages[i];
            if (t.report_mark[hp.page] == mark)
              continue;
            if (std::memcmp(hp.live, hp.shadow, t.page_size) != 0)
              dirty[i] = 1;
          }
        };
        if (parallel)
        {
          DiffPool& pool = Pool();
          const std::size_t parts = static_cast<std::size_t>(pool.Parts());
          pool.RunParts([&](int part) {
            const std::size_t p = static_cast<std::size_t>(part);
            if (alongside && p == parts - 1)
              alongside();
            scan_range(n * p / parts, n * (p + 1) / parts);
          });
          alongside_ran = true;
        }
        else
        {
          scan_range(0, n);
        }
        for (std::size_t i = 0; i < n; ++i)
        {
          if (dirty[i])
            ensure_reported(t.hot_pages[i].page);
        }
      }
      t.counters.pages_diffed += n;
    }

    // Pass 3: Report differing granules on reported pages just before overwriting live & shadow.
    const std::size_t step = std::min(GRANULE, t.page_size);
    for (std::size_t idx = 0; idx < t.report_pages.size(); ++idx)
    {
      const u32 page = t.report_pages[idx];
      u8* const live = AliasOf(t, page);
      u8* const shad = t.shadow[page];
      u8* const target = t.report_targets.data() + idx * t.page_size;
      const u32 physical = PhysicalOf(t, page);
      const bool full = !t.region_filtered || t.page_full_granules[page];
      const auto emit_granule = [&](std::size_t g) {
        const std::size_t off = g * step;
        const u8* const pmask = full ? nullptr : PartialMaskOf(t, page, g);
        if (!pmask)
        {
          if (step == 64 ? GranuleDiffers64(live + off, target + off, nullptr) :
                           std::memcmp(live + off, target + off, step) != 0)
          {
            changed(physical + static_cast<u32>(off), static_cast<u32>(step), live + off,
                    target + off);
            std::memcpy(live + off, target + off, step);
          }
          if (shad)
            std::memcpy(shad + off, target + off, step);
        }
        else
        {
          if (GranuleDiffers64(live + off, target + off, pmask))
          {
            alignas(64) u8 merged[64];
            std::memcpy(merged, live + off, 64);
            ApplyMasked64(merged, target + off, pmask);
            changed(physical + static_cast<u32>(off), 64, live + off, merged);
            std::memcpy(live + off, merged, 64);
          }
          if (shad)
            ApplyMasked64(shad + off, target + off, pmask);
        }
      };
      if (full)
      {
        for (std::size_t g = 0; g < t.granules_per_page; ++g)
          emit_granule(g);
      }
      else
      {
        t.page_granules[page].ForEach(emit_granule);
      }
    }
  }

  if (alongside && !alongside_ran)
    alongside();

  // Rewind logs to `id` (recycling dropped SnapLogs).
  while (t.logs.back()->id != id)
  {
    ClearFaultRecordedMarks(t, *t.logs.back());
    RecycleLog(t, std::move(t.logs.back()));
    t.logs.pop_back();
  }
  ClearFaultRecordedMarks(t, *t.logs.back());
  ReleaseFaultEntries(t, *t.logs.back());
  for (auto& sub : t.logs.back()->merged_after)
    RecycleLog(t, std::move(sub));
  t.logs.back()->Reset(id);

  // Only settle/promote if there are unshadowed pages (all hot pages already have heat > 0).
  if (!t.open_unshadowed.empty())
  {
    SettleAndReprotect(t, false);
    PromoteOpenPages(t);
  }
  t.dirty_since_snapshot = false;
  return true;
}

void Drop(u64 id)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (id != 0 && id == t.job_id)
  {
    t.job_drop_pending = true;
    return;
  }
  const auto it = FindLog(t, id);
  if (it == t.logs.end())
    return;
  if (it == t.logs.begin())
  {
    // O(1) FIFO ring eviction: recycle the oldest SnapLog without touching anything else.
    if (t.logs.size() == 1)
      ClearFaultRecordedMarks(t, **it);
    RecycleLog(t, std::move(*it));
    t.logs.pop_front();
    return;
  }
  // Non-oldest drop: O(1) attach onto the older SnapLog's `merged_after` chain.
  const bool was_newest = std::next(it) == t.logs.end();
  auto older = std::prev(it);
  (*older)->merged_after.push_back(std::move(*it));
  t.logs.erase(it);
  if (was_newest)
    MarkFaultEntriesRecordedIn(t, **older, (*older)->id);
}

std::optional<u64> Checksum(u64 id, std::vector<u16>* blocks)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner || !HasLog(t, id))
    return std::nullopt;
  std::vector<const u8*> pages;
  std::vector<u8> scratch;
  PagesAt(t, id, 0, t.page_count, &pages, &scratch);

  XXH3_state_t* const state = XXH3_createState();
  XXH3_64bits_reset(state);
  if (blocks)
  {
    blocks->clear();
    XXH3_state_t* const block_state = XXH3_createState();
    const std::size_t pages_per_block = std::max<std::size_t>(1, RAM_BLOCK_SIZE / t.page_size);
    for (std::size_t a = 0; a < t.areas.size(); ++a)
    {
      const std::size_t first = t.area_first_page[a];
      const std::size_t count = t.areas[a].size / t.page_size;
      for (std::size_t i = 0; i < count; ++i)
      {
        const u8* const data = pages[first + i];
        if (i % pages_per_block == 0)
          XXH3_64bits_reset(block_state);
        XXH3_64bits_update(state, data, t.page_size);
        XXH3_64bits_update(block_state, data, t.page_size);
        if (i % pages_per_block == pages_per_block - 1 || i == count - 1)
          blocks->push_back(static_cast<u16>(XXH3_64bits_digest(block_state)));
      }
    }
    XXH3_freeState(block_state);
    const u64 hash = XXH3_64bits_digest(state);
    XXH3_freeState(state);
    return hash;
  }
  for (std::size_t a = 0; a < t.areas.size(); ++a)
  {
    const std::size_t first = t.area_first_page[a];
    const std::size_t count = t.areas[a].size / t.page_size;
    std::size_t run = 0;
    for (std::size_t i = 0; i <= count; ++i)
    {
      const u8* const live = i < count ? t.areas[a].alias + i * t.page_size : nullptr;
      const u8* const data = i < count ? pages[first + i] : nullptr;
      if (i < count && data == live)
      {
        ++run;
        continue;
      }
      if (run > 0)
      {
        XXH3_64bits_update(state, t.areas[a].alias + (i - run) * t.page_size, run * t.page_size);
        run = 0;
      }
      if (data)
        XXH3_64bits_update(state, data, t.page_size);
    }
  }
  const u64 hash = XXH3_64bits_digest(state);
  XXH3_freeState(state);
  return hash;
}

namespace
{
bool HashBatch(Tracker& t, u64 id, std::size_t* area, std::size_t* page, XXH3_state_t* state,
               XXH3_state_t* block_state, std::vector<u16>* blocks, bool* finished)
{
  if (!t.owner || !HasLog(t, id))
    return false;
  if (*area >= t.areas.size())
  {
    *finished = true;
    return true;
  }
  const std::size_t batch = t.test_batch_pages > 0 ?
                                t.test_batch_pages :
                                std::max<std::size_t>(1, CHECKSUM_BATCH_BYTES / t.page_size);
  const std::size_t first = t.area_first_page[*area];
  const std::size_t count = t.areas[*area].size / t.page_size;
  const std::size_t begin = *page;
  const std::size_t end = std::min(count, begin + batch);
  std::vector<const u8*> pages;
  std::vector<u8> scratch;
  PagesAt(t, id, first + begin, first + end, &pages, &scratch);
  const std::size_t pages_per_block = std::max<std::size_t>(1, RAM_BLOCK_SIZE / t.page_size);
  for (std::size_t i = begin; i < end; ++i)
  {
    const u8* const data = pages[i - begin];
    if (i % pages_per_block == 0)
      XXH3_64bits_reset(block_state);
    XXH3_64bits_update(state, data, t.page_size);
    XXH3_64bits_update(block_state, data, t.page_size);
    if (i % pages_per_block == pages_per_block - 1 || i == count - 1)
      blocks->push_back(static_cast<u16>(XXH3_64bits_digest(block_state)));
  }
  *page = end;
  if (end == count)
  {
    ++*area;
    *page = 0;
  }
  return true;
}

void ChecksumWorker(u64 id)
{
  Tracker& t = T();
  XXH3_state_t* const state = XXH3_createState();
  XXH3_state_t* const block_state = XXH3_createState();
  XXH3_64bits_reset(state);
  std::vector<u16> blocks;
  std::size_t area = 0;
  std::size_t page = 0;
  bool ok = true;
  bool finished = false;
  std::function<void()> between;
  while (ok && !finished)
  {
    {
      t.lock.LockBehindOthers();
      std::lock_guard lock(t.lock, std::adopt_lock);
      ok = HashBatch(t, id, &area, &page, state, block_state, &blocks, &finished);
      between = t.test_between_batches;
    }
    if (between && ok && !finished)
      between();
  }
  const u64 hash = XXH3_64bits_digest(state);
  XXH3_freeState(block_state);
  XXH3_freeState(state);

  t.lock.LockBehindOthers();
  std::lock_guard lock(t.lock, std::adopt_lock);
  if (t.job_drop_pending && t.owner && HasLog(t, id))
  {
    const auto it = FindLog(t, id);
    if (it == t.logs.begin())
    {
      if (t.logs.size() == 1)
        ClearFaultRecordedMarks(t, **it);
      RecycleLog(t, std::move(*it));
      t.logs.pop_front();
    }
    else
    {
      const bool was_newest = std::next(it) == t.logs.end();
      auto older = std::prev(it);
      (*older)->merged_after.push_back(std::move(*it));
      t.logs.erase(it);
      if (was_newest)
        MarkFaultEntriesRecordedIn(t, **older, (*older)->id);
    }
  }
  t.job_id = 0;
  t.job_drop_pending = false;
  t.done_id = id;
  t.done_ok = ok;
  t.done.hash = ok ? hash : 0;
  t.done.blocks = ok ? std::move(blocks) : std::vector<u16>{};
}
}  // namespace

bool StartChecksum(u64 id)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (id == 0 || t.job_id != 0 || !t.owner || !HasLog(t, id))
    return false;
  t.job_id = id;
  t.job_drop_pending = false;
  if (t.done_id == id)
    t.done_id = 0;
  std::thread(ChecksumWorker, id).detach();
  return true;
}

ChecksumProgress TakeChecksum(u64 id, ChecksumResult* result)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (id != 0 && t.job_id == id)
    return ChecksumProgress::Running;
  if (id == 0 || t.done_id != id)
    return ChecksumProgress::None;
  t.done_id = 0;
  if (!t.done_ok)
    return ChecksumProgress::Abandoned;
  *result = std::move(t.done);
  t.done = {};
  return ChecksumProgress::Done;
}

void SetGranuleSavesForTest(bool on)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner)
    GRANULE_SAVES = on;
}

void SetParallelDiffPagesForTest(std::size_t pages)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  s_min_parallel_pages = pages == 0 ? 128 : pages;
}

void SetChecksumBatchForTest(std::size_t pages, std::function<void()> between_batches)
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  t.test_batch_pages = pages;
  t.test_between_batches = std::move(between_batches);
}

bool HandleFault(uintptr_t address)
{
  if (!s_armed.load(std::memory_order_acquire))
    return false;
  const auto fault_start = std::chrono::steady_clock::now();
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner)
    return true;
  u8* const at = reinterpret_cast<u8*>(address);
  for (std::size_t v = 0; v < t.views.size(); ++v)
  {
    const ViewInfo& view = t.views[v];
    if (at < view.base || at >= view.end)
      continue;
    const std::size_t offset = static_cast<std::size_t>(at - view.base);
    const std::size_t index = offset / t.page_size;
    const std::size_t in_page = offset % t.page_size;
    const std::size_t last = static_cast<std::size_t>(view.end - view.base) / t.page_size - 1;
    if (OpenPage(t, v, view.first_page + index) ||
        (in_page >= t.page_size - MAX_ACCESS && index < last &&
         OpenPage(t, v, view.first_page + index + 1)) ||
        (in_page < MAX_ACCESS && index > 0 && OpenPage(t, v, view.first_page + index - 1)))
    {
      ++t.counters.faults;
      t.counters.fault_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now() - fault_start)
                                                  .count());
      return true;
    }
    return (t.open_in[view.first_page + index] & (u64{1} << v)) && offset >= MAX_ACCESS &&
           offset + MAX_ACCESS <= static_cast<std::size_t>(view.end - view.base);
  }
  return false;
}

namespace
{
bool AlreadyOpen(Tracker& t, const u8* start, std::size_t size)
{
  for (std::size_t v = 0; v < t.views.size(); ++v)
  {
    const ViewInfo& view = t.views[v];
    if (start < view.base || start >= view.end)
      continue;
    const u8* const end = std::min<const u8*>(start + size, view.end);
    const std::size_t first = static_cast<std::size_t>(start - view.base) / t.page_size;
    const std::size_t last = static_cast<std::size_t>(end - 1 - view.base) / t.page_size;
    for (std::size_t page = first; page <= last; ++page)
    {
      if (t.region_filtered && !t.page_tracked[view.first_page + page])
        continue;
      const u64 open =
          std::atomic_ref(t.open_in[view.first_page + page]).load(std::memory_order_acquire);
      if (!(open & (u64{1} << v)))
        return false;
    }
    return true;
  }
  return false;
}
}  // namespace

void PrepareHostWrite(const void* ptr, std::size_t size)
{
  if (!s_armed.load(std::memory_order_acquire) || size == 0)
    return;
  Tracker& t = T();
  if (Core::IsCPUThread() && AlreadyOpen(t, static_cast<const u8*>(ptr), size))
  {
    t.dirty_since_snapshot = true;
    return;
  }
  std::lock_guard lock(t.lock);
  if (!t.owner)
    return;
  const u8* const start = static_cast<const u8*>(ptr);
  for (std::size_t v = 0; v < t.views.size(); ++v)
  {
    const ViewInfo& view = t.views[v];
    if (start < view.base || start >= view.end)
      continue;
    const u8* const end = std::min<const u8*>(start + size, view.end);
    const std::size_t first = static_cast<std::size_t>(start - view.base) / t.page_size;
    const std::size_t last = static_cast<std::size_t>(end - 1 - view.base) / t.page_size;
    for (std::size_t page = first; page <= last; ++page)
      OpenPage(t, v, view.first_page + page);
    return;
  }
}

void OnMappingsChanged(Core::System& system)
{
  if (!s_armed.load(std::memory_order_acquire))
    return;
  std::vector<View> views;
  for (const auto& view : system.GetMemory().GetGuestRamViews())
    views.push_back(View{view.base, view.physical_address, view.size, view.writeable});
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  if (!t.owner)
    return;
  std::vector<ViewInfo> rebuilt;
  const bool built = BuildViews(t, views, &rebuilt);
  const auto same = [](const ViewInfo& a, const ViewInfo& b) {
    return a.base == b.base && a.end == b.end && a.first_page == b.first_page;
  };
  if (built && std::equal(rebuilt.begin(), rebuilt.end(), t.views.begin(), t.views.end(), same))
    return;
  ++t.counters.remaps;
  t.views = std::move(rebuilt);
  FinalizeHotPages(t, false);
  DropShadows(t);
  t.dirty_since_snapshot = true;
  if (!built || !ProtectAll(t))
  {
    ERROR_LOG_FMT(ROLLBACK, "Rollback: guest RAM mappings changed beyond what copy-on-write "
                            "snapshots track; every snapshot is dropped");
    for (const View& view : views)
    {
      if (view.writeable && view.base)
        Protect(view.base, view.size, true);
    }
    ResetLocked(t);
  }
}

void StopTracking()
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  UnprotectAll(t);
  ResetLocked(t);
}

Counters GetCounters()
{
  Tracker& t = T();
  std::lock_guard lock(t.lock);
  return t.counters;
}
}  // namespace Rollback::Cow
