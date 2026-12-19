// [legendia] Random encounters on/off with Select, as in the later Tales remasters (only the random ones: story
// battles and bosses do not go through this counter).
//
// The game's random encounters (docs/journal/game.md): per party/area slot the struct at 0x4A7E00 + 0x12D8 *
// (gp - 0x7844) holds a float countdown at +0x14. FUN_002D4410 (called every field frame from FUN_002088D0 and
// FUN_00167600, also when standing still; gp - 0x7638 is 0 in an area without random encounters) lowers it by the
// distance walked, scaled by a bottle's effect (+0x1C steps left, +0x24 its kind: x4 or x0.5); FUN_002D4660 says
// "encounter" once it is <= 0, and the battle starts. FUN_002D4130 sets the countdown from the area's table. With
// encounters off, FUN_002D4410 returns at once: the countdown (and a bottle's steps) stand still and go on from there
// when they are switched on again, so switching them on never starts a battle at once.
//
// Select, because the field gives it no use (tested 2026-12-11 against a replay: the frames after a press were
// identical; R3 opens the Locations map, L3 changes how the character moves). It is read where the game reads its
// buttons: the pad driver's table at 0x496AC0 (0x1C0 bytes per port; +8 the held buttons, as FUN_00152FF0 returns
// them; Select = 0x1, R3 = 0x4), in the hook, so the switch happens at the same game frame in a replay as when played.
// It switches only in a field with random encounters (the hook runs there) and the game still gets the button. The
// icon (gs_parallel_backend.cpp, present) shows while encounters are off in such a field.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug; // EeScheduler.cpp: the EE's vblank count

namespace
{
constexpr uint32_t kPadHeld = 0x496AC8u;     // port 0's held buttons (the pad driver's table)
constexpr uint32_t kPadSelect = 0x0001u;
constexpr uint64_t kFieldVblanks = 8u;       // FUN_002D4410 ran within this many vblanks: a field with encounters

// legendia.ini [gameplay] qol = 1 (PC Settings > Quality of Life, off by default): Select switches. Read at the first
// call: main.cpp sets PS2X_QOL from legendia.ini after the static initialisers have run.
bool qolOn()
{
    static const bool s_on = std::getenv("PS2X_QOL") != nullptr;
    return s_on;
}

std::atomic<bool> s_off{std::getenv("PS2X_ENCOUNTERS_OFF") != nullptr}; // PS2X_ENCOUNTERS_OFF: start with them off
std::atomic<uint64_t> s_fieldVblank{0};      // the last vblank FUN_002D4410 ran in an area with random encounters, + 1
bool s_selectDown = true; // Select at the hook's previous run (true: a press must start in the field)

uint32_t rd32(const uint8_t *rdram, uint32_t address)
{
    uint32_t value = 0;
    std::memcpy(&value, rdram + (address & (PS2_RAM_SIZE - 4u)), 4);
    return value;
}
} // namespace

// The present thread: the icon shows.
bool legendiaEncounterIconVisible()
{
    const uint64_t seen = s_fieldVblank.load(std::memory_order_relaxed);
    return s_off.load(std::memory_order_relaxed) && seen != 0u &&
           g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) + 1u - seen <= kFieldVblanks;
}

// Function hook (bit 31) on FUN_002D4410(_, mode): the field frame's encounter countdown.
bool legendiaEncounterHook(uint32_t address, uint8_t *rdram, R5900Context *ctx)
{
    if (address != 0x802D4410u)
        return false;
    if (rd32(rdram, GPR_U32(ctx, 28) - 0x7638u) != 0u) // its first test: an area with random encounters
    {
        const uint64_t vblank = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        s_fieldVblank.store(vblank + 1u, std::memory_order_relaxed);
        const bool down = (rd32(rdram, kPadHeld) & kPadSelect) != 0u;
        if (down && !s_selectDown && qolOn())
        {
            const bool off = !s_off.load(std::memory_order_relaxed);
            s_off.store(off, std::memory_order_relaxed);
            std::fprintf(stderr, "[encounters] random encounters %s (vblank %llu)\n", off ? "off" : "on",
                         static_cast<unsigned long long>(vblank));
        }
        s_selectDown = down;
        // Debug: PS2X_ENCOUNTER_LOG=1 prints each call: the amount passed in (f12), the kind (a1) and the countdown
        // before it.
        static const bool s_log = std::getenv("PS2X_ENCOUNTER_LOG") != nullptr;
        if (s_log)
        {
            const uint32_t slot = 0x4A7E00u + 0x12D8u * rd32(rdram, GPR_U32(ctx, 28) - 0x7844u);
            float left = 0.0f;
            const uint32_t bits = rd32(rdram, slot + 0x14u);
            std::memcpy(&left, &bits, 4);
            std::fprintf(stderr, "[encounter] v%llu amount %.4f kind %u countdown %.3f ra %08x (object %08x, its +0x38 %08x)\n",
                         static_cast<unsigned long long>(vblank), ctx->f[12], GPR_U32(ctx, 5), left, GPR_U32(ctx, 31), GPR_U32(ctx, 20),
                         rd32(rdram, GPR_U32(ctx, 20) + 0x38u));
        }
    }
    if (s_off.load(std::memory_order_relaxed))
    {
        ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
    // Above 30 fps: the amount the game passes (f12; 0.25 while the player runs, from the field's update FUN_00167600
    // at 0x167E1C) is per game frame, not per distance, so the battle came four times as soon at 120 as at 30 (the
    // user, rounds 2026-12-14_144126 and _144220 from one save: 72 calls from 18.0 to 0 in both, over 37 vblanks at
    // 120 and 144 at 30). It is scaled by the frame's length, and a bottle's steps left (+0x1C, -1 per call while
    // not 0) are counted on the frames with a 30 Hz tick only.
    // Only the field's call (return address 0x167E64) is scaled. The world map's (FUN_002088D0, return address 0x208A4C) passes the distance
    // moved this frame, which already follows the frame's length (0.215 a frame at 30, 0.054 at 120); scaled again
    // it took four times as far to meet a battle at 120 (the user, rounds 2026-12-14_162415 and _162658).
    extern float legendiaFrameStep();
    extern uint32_t legendiaFrameTicks();
    const float step = legendiaFrameStep();
    if (step != 1.0f && rd32(rdram, 0x3DB5B8u) != 0u)
    {
        if (GPR_U32(ctx, 31) == 0x167E64u)
            ctx->f[12] = FPU_MUL_S(ctx->f[12], step);
        const uint32_t kind = GPR_U32(ctx, 5); // a1 (a0 is the area's table entry)
        const bool counts = kind <= 1u || ((kind == 2u || kind == 3u) && rd32(rdram, 0x3DB5C0u) != 0u);
        const uint32_t stepsAt = 0x4A7E00u + 0x12D8u * rd32(rdram, 0x3DB3ACu) + 0x1Cu;
        const uint32_t steps = rd32(rdram, stepsAt);
        if (counts && steps != 0u && legendiaFrameTicks() == 0u)
        {
            const uint32_t more = steps + 1u; // the call takes it back
            std::memcpy(rdram + stepsAt, &more, 4);
        }
    }
    return true;
}
