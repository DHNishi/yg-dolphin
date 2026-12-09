// SPDX-License-Identifier: GPL-2.0-or-later

// Gameplay-only rollback region resolution for Brawl / Project+. Resolves named Brawl heaps,
// REL module data/bss sections, sound heaps/tables, and explicit include/remove/exclude byte
// ranges into disjoint physical memory intervals.

#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "Common/CommonTypes.h"
#include "InputCommon/GCPadStatus.h"

namespace Core
{
class System;
}

namespace Rollback
{
struct PhysRange
{
  u32 phys_start = 0;
  u32 phys_end = 0;
};

struct ResolvedGameplayRegions
{
  std::string name;
  // Sorted, disjoint, byte-exact physical intervals (MEM1: 0x00000000.., MEM2: 0x10000000..)
  // with both "remove" and "exclude" ranges already subtracted.
  std::vector<PhysRange> include;
  u64 total_bytes = 0;
};

// True when YG_GAMEPLAY_ONLY=1 (or YG_GAMEPLAY_REGIONS is set).
bool GameplayOnlyEnabled();

// True when Brawl/P+ is in scMelee with match heaps allocated and gameplay frame >= min_frame.
bool IsInMeleeGameplay(Core::System& system, u32 min_game_frame = 10);

// Current Brawl/P+ in-match frame counter (GAME_FRAME + 4), or 0 if unavailable.
u32 CurrentMeleeGameFrame(Core::System& system);

// Resolves the configured gameplay region set (default "brawl-gameplay") against live guest RAM.
// Returns std::nullopt if the JSON cannot be loaded or match heaps are missing.
std::optional<ResolvedGameplayRegions> ResolveGameplayRegions(Core::System& system);

// Deterministic hash of key Brawl/P+ gameplay state (game frame, RNG seeds, fighter damage/stocks/
// positions/action states) for verifying zero-desync equivalence between rollback and reference.
u64 GameplayStateHash(Core::System& system);
void FlushGameplayTrace();

// Guest-side scene draw skipping for rollback re-runs.
// Clears g_gfSceneRoot's layer draw bits, shadow bit, and EFB copy slots before skipped re-run
// passes, leaving nw4r::ef updates intact, and restores them at the next loop top before any
// save or load observes them.
// YG_SKIP_GUEST_RENDER: 0 = off (default), 1 = intermediate re-runs only, 2 = all re-run passes.
namespace GuestRenderSkip
{
int Mode();
void Suppress(Core::System& system);
void Restore(Core::System& system);
u64 SkippedPasses();
}  // namespace GuestRenderSkip

// Direct host-decoded gfPadStatus injection into Brawl/P+ RAM (0x805BAD00) at the loop top,
// bypassing the 1-frame guest pad-thread queue (gfPadSystem+0x34 bit 0x08).
// Gated behind YG_DIRECT_PADS=1.
namespace DirectPads
{
bool Enabled();
void HostDecodePadSlot(const GCPadStatus& st, u16 light, u8* pad);
void ApplyAtLoopTop(Core::System& system, const std::array<GCPadStatus, 4>& pads);
void OnPadThreadUpdated(Core::System& system);
void Clear();
u64 InjectedFrames();
}  // namespace DirectPads
}  // namespace Rollback
