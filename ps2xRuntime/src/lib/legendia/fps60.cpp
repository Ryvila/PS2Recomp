// [legendia] 60 fps game logic (legendia.ini [graphics] fps = 60, PS2X_FPS60).
//
// Tales of Legendia runs its logic at 30 Hz: FUN_00139310 (the end of every frame) waits for the vblank and, when the
// field parity does not match, for one more, so each frame lasts two vblanks. The frame time it measures (60 / fields
// as frames per second, at $gp-0x7B54) is written but never read: the game logic has no time step. Every update
// advances by a fixed amount per frame (an animation speed of 1.0, constants of 1/30, counters +1).
//
// 60 fps therefore needs (1) the second wait removed and (2) every per-frame step that the second wait used to halve
// in real time halved. Each step found is listed here with what it drives; legendiaFps60Hook adjusts the result of
// the instruction at that address (recomp game_hooks, called after the instruction).
//
// Starting point: the community "60 fps" pnach for SLUS-21201 (0x43AB7214): its frame-lock nop. Its four halved
// constants are not time steps in this model: 0x1D0528 and 0x1BADA0 are animation speeds (rates the step is
// multiplied by), 0x358410 the battle characters' speed fields, 0x381E60 one of the steps of the battle results screen,
// fixed with the others there (see docs/journal/game.md
// "60 frames/s in the game's logic").
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <utility>
#include <unordered_map>
#include <vector>
#include <string>

#include "ps2_runtime.h"
#include "ps2x/iop/host_pad.h"
#include <chrono>
#include "ps2_runtime_macros.h"

// Debug (measuring): PS2X_FPS60_FROM=<vblank> runs the 30 fps logic up to that vblank and the 60 fps logic from the
// first frame end after it, so a 30 and a 60 fps run of a pad recording share the game state up to there (the
// recording, made at one rate, drifts at the other: menus and battles see the presses on other frames).
static bool s_fps60Active = false;

bool legendiaFps60()
{
    return s_fps60Active;
}

// The 30 Hz ticks of the frame that is running (1 every frame when the game runs at its own 30).
uint32_t legendiaFrameTicks();

// [legendia] The frame clock (PS2X_FPS=<n>, 61..480, with PS2X_FPS60): the game's frame end waits for the next tick
// of an n Hz clock in guest time instead of the next vblank. Everything counted per vblank (the vblank interrupt and
// its handlers, IOP, sound, timers, the pad) stays at 60 Hz; only the game's frames and the presentation follow the
// frame clock. The time step is the frame ticks since the previous frame end * 30 / n (0.25 at 120). legendia.ini
// offers fps = 120 (main.cpp sets PS2X_FPS); other rates are for trials only (165 was measured: the GS worker does not
// hold it in battles, docs/journal/game.md).
// g_legendiaFrameWait is set at the entry of the frame end's sceGsSyncV (hook 0x1392D4) and cleared after it
// (0x1393F8): in between, INTC_STAT's VBLANK_START bit as the game reads it is "a frame tick has passed"
// (PS2Runtime::Load32), and the kernel's vsync flag is written at the tick (EeScheduler, FrameTick).
bool g_legendiaFrameWait = false;
uint64_t g_legendiaFrameTicks = 0;    // frame ticks fired so far (EE thread)
uint64_t g_legendiaFrameWaitFrom = 0; // g_legendiaFrameTicks when the wait began
uint32_t legendiaFrameClockConfigured()
{
    static const uint32_t s_hz = []() -> uint32_t
    {
        const char *v = std::getenv("PS2X_FPS");
        const int n = v ? std::atoi(v) : 0;
        return n > 60 && n <= 480 ? static_cast<uint32_t>(n) : 0u;
    }();
    return s_hz;
}
uint32_t legendiaFrameClockHz()
{
    return s_fps60Active ? legendiaFrameClockConfigured() : 0u;
}

static void updateFps60Active(uint64_t vblank)
{
    static const bool s_on = []()
    {
        const char *v = std::getenv("PS2X_FPS60");
        return v && v[0] != '0';
    }();
    static const uint64_t s_from = []()
    {
        const char *v = std::getenv("PS2X_FPS60_FROM");
        return v ? std::strtoull(v, nullptr, 10) : 0ull;
    }();
    // PS2X_FPS60_UNTIL=<vblank>: the 60 fps logic only up to there, the 30 fps logic after (a recording made at 60
    // reaches the same game state in a 30 and a 60 fps run; from there the two show whether the 60 keeps the pace).
    static const uint64_t s_until = []()
    {
        const char *v = std::getenv("PS2X_FPS60_UNTIL");
        return v ? std::strtoull(v, nullptr, 10) : 0ull;
    }();
    const bool active = s_on && vblank >= s_from && (s_until == 0u || vblank < s_until);
    if (active != s_fps60Active)
    {
        extern uint32_t g_legendiaEeClockEpoch; // [legendia] the EE clock factor's cache (EeScheduler::eeClockScaled)
        ps2EeCpSync(); // (the checkpoint's room depends on the factor: the cycles before the switch at the old one)
        ++g_legendiaEeClockEpoch;
    }
    s_fps60Active = active;
}



// Debug (measuring which per-frame steps still run at the 30 Hz rate): PS2X_FRAME_DUMP=<vblank>,<frames> writes EE RAM
// at the end of each of that many game frames from that vblank on (frame_NNN.bin), and with PS2X_WRITER_MAP the
// writers at the last one (frame_writers.bin). scripts/fps60/frame_steps.py compares a 30 and a 60 fps run.
static void frameDump(const uint8_t *rdram)
{
    static const std::pair<uint64_t, uint32_t> s_cfg = []()
    {
        unsigned long long at = 0;
        unsigned count = 0;
        if (const char *v = std::getenv("PS2X_FRAME_DUMP"))
            std::sscanf(v, "%llu,%u", &at, &count);
        return std::pair<uint64_t, uint32_t>{at, count};
    }();
    static uint32_t s_done = 0;
    if (s_cfg.second == 0u || s_done >= s_cfg.second)
        return;
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    if (g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) < s_cfg.first)
        return;
    char name[64];
    std::snprintf(name, sizeof(name), "frame_%03u.bin", s_done);
    if (std::FILE *f = std::fopen(name, "wb"))
    {
        std::fwrite(rdram, 1, PS2_RAM_SIZE, f);
        std::fclose(f);
    }
    if (++s_done == s_cfg.second)
    {
        extern void legendiaWriterMapDump(const char *path);
        legendiaWriterMapDump("frame_writers.bin");
    }
}

// The game's time step, in 30 Hz frames: 1.0 per frame as the game was written. At 60 fps it is the real duration
// of the last frame, (vblanks since the previous frame end) / 2: 0.5 at full speed, 1.0 when a heavy frame took two
// vblanks, so the game keeps its speed when the frame rate dips. Without PS2X_FPS60 it stays 1.0 (the original).
static float s_step = 1.0f;
static uint64_t s_lastFrameVblank = 0;
// Integer counters the game advances by 1 per frame (frame timers, blink phases, script frame counts) advance by the
// whole 30 Hz ticks that have passed instead: the step accumulated, its integer part taken. 1 every frame at 30 fps,
// at 60 fps 1 every other frame, so they keep their speed in real time.
static float s_tickAccum = 0.0f;
static uint32_t s_ticks = 1u;
static const bool s_ringGate = std::getenv("PS2X_FPS60_RING_GATE") != nullptr; // debug: the ring as before 2026-12-18

uint32_t legendiaFrameTicks()
{
    return s_fps60Active ? s_ticks : 1u;
}
// The frame's length in 30 Hz frames (1.0 at 30 fps, 0.25 at 120): for per-frame amounts scaled outside this file.
float legendiaFrameStep()
{
    return s_fps60Active ? s_step : 1.0f;
}
static uint64_t s_tickTotal = 0;     // the 30 Hz ticks so far
// The menus (the camp menu's pages, the shop's lists, the save screen) are 2D pages whose code runs once per 30 Hz
// tick, and they are the heaviest pictures the renderer gets: about 2400 sprites, one per letter, and 53 texture
// uploads per frame (journal/performance.md, "The menus at 120"). Above 60 frames per second only the 3D scene needs
// the high rate (the user, 2026-12-13), so while a menu reads its buttons (FUN_002ED0E0, once per tick) the frames
// are 60 a second: legendiaFrameHalfRate is asked at the frame ticks (Kernel/EeSchedulerEvents.cpp).
static bool s_menuSeen = false;
static uint64_t s_menuSeenTick = 0;
void legendiaMenuFrameSeen()
{
    s_menuSeen = true;
    s_menuSeenTick = s_tickTotal;
}
bool legendiaFrameHalfRate()
{
    static const bool s_off = std::getenv("PS2X_FPS_MENU_FULL") != nullptr; // debug: the menus at the full rate
    return !s_off && s_menuSeen && s_tickTotal - s_menuSeenTick <= 1u;
}
static uint32_t s_choiceArrived = 0; // the choice box whose cursor slide last ended (see 0x2805B4)
static uint64_t s_choiceArrivedTick = 0;
// Depth of coroutine group 6 runs (FUN_00151E90 with group 6: the event scripts) on the call stack, see 0x151E9C.
static int s_scriptGroupDepth = 0;
static std::vector<uint32_t> s_coHeld; // coroutines moved out of group 6 for one run (see 0x151E9C)
static std::vector<uint32_t> s_coContinue; // coroutines of group 6 that froze the screen (see 0x1C0B0C)
static std::vector<uint32_t> s_animDoneSeen; // characters whose "animation ended" bit was set since the scripts last ran (see 0x1BC074)
// The pad's edges for the event scripts (see 0x151E9C): FUN_00152B70 writes, per port (0x4969C0 + 0x1C0 * port), the
// buttons pressed (+0x110) and released (+0x114) since the last read and FUN_00152AA0 the presses with key repeat
// (+0x118, +0x11C), for one frame. The scripts (the menus among them) run on tick frames only, so at 60 fps a press
// whose edge fell on a frame without a tick was never seen (every other press in the menus, user 2026-12-08_235218).
// The scripts get the edges of every frame since their last run, as at 30 fps, where a frame read the pad once per
// two vblanks; the other code keeps this frame's.
static constexpr uint32_t kPadEdgeBase = 0x4969C0u, kPadPortStride = 0x1C0u, kPadEdgeOffset = 0x110u;
static uint32_t s_padEdgesPending[2][4] = {};
static uint32_t s_padEdgesFrame[2][4] = {};
static uint32_t s_padEdgesGiven[2][4] = {};
static bool s_padEdgesSwapped = false;
// A battle character's controller (see 0x802A0A60).
struct BattleControl
{
    uint64_t frame = 0; // the frame of its last run
    uint32_t buttons = 0, slot = 0;
    uint8_t events[3] = {}; // the events of kBattleEvents since its last run
};
static std::unordered_map<uint32_t, BattleControl> s_battleControl;
// A battle character's flags that are set for one frame and that its controller reads (measured: every field of the
// character the controllers read, how long it stays set): +0x1198 it touches another body, +0x11E0 it was hit,
// +0x10E0 the period of a state (with +0x44) came round.
static constexpr uint32_t kBattleEvents[3] = {0x1198u, 0x11E0u, 0x10E0u};
static uint8_t s_controlEvents[3] = {}; // this frame's own values, put back after the controller
static uint64_t s_frameSerial = 1;
static uint64_t s_controlEdgeFrame = 0;      // the frame whose presses s_controlPressed already holds
static uint64_t s_controlGivenFrame = 0;     // the last frame the controllers ran in
static uint32_t s_controlPressed[2][4] = {}; // the presses since the controllers last ran
static uint32_t s_controlFrame[2][4] = {};
static bool s_controlSwapped = false;
static bool s_randRestore = false;   // rand from per-frame noise without a tick: the state goes back (0x10A3E0)
static uint64_t s_randState = 0;
static uint32_t s_inputRec = 0;      // FUN_00331440's input record (0x331440 .. 0x36774C)
static uint8_t s_inputSaved[19] = {};

static void updateStep()
{
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    const uint64_t now = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
    updateFps60Active(now);
    if (s_lastFrameVblank != 0u && now > s_lastFrameVblank)
    {
        const uint64_t vblanks = std::min<uint64_t>(now - s_lastFrameVblank, 4u);
        if (legendiaFps60())
            s_step = static_cast<float>(vblanks) * 0.5f;
        // Debug: PS2X_FPS60_LOG=1 prints, every 120 vblanks, how many frames took 1, 2, 3 and 4+ vblanks (in the
        // 30 fps logic too: the frame end runs this hook in both).
        static const bool s_log = std::getenv("PS2X_FPS60_LOG") != nullptr;
        if (s_log)
        {
            static uint32_t s_hist[4] = {};
            static uint64_t s_since = now;
            ++s_hist[vblanks - 1u];
            if (now - s_since >= 120u)
            {
                std::fprintf(stderr, "[fps60] vblank %llu: frames of 1/2/3/4+ vblanks %u %u %u %u\n",
                             static_cast<unsigned long long>(now), s_hist[0], s_hist[1], s_hist[2], s_hist[3]);
                std::memset(s_hist, 0, sizeof(s_hist));
                s_since = now;
            }
        }
    }
    s_lastFrameVblank = now;
    {
        // [legendia] The frame clock: the step from the frame ticks since the previous frame end.
        static uint64_t s_lastFrameTicks = 0;
        if (const uint32_t hz = legendiaFrameClockHz())
        {
            const uint64_t ticks = std::max<uint64_t>(1u, g_legendiaFrameTicks - s_lastFrameTicks);
            s_step = std::min(2.0f, static_cast<float>(ticks) * 30.0f / static_cast<float>(hz));
            static const bool s_log = std::getenv("PS2X_FPS60_LOG") != nullptr;
            if (s_log)
            {
                static uint32_t s_hist[4] = {};
                static uint64_t s_since = 0;
                ++s_hist[std::min<uint64_t>(ticks, 4u) - 1u];
                if (now - s_since >= 120u)
                {
                    std::fprintf(stderr, "[fps] vblank %llu: frames of 1/2/3/4+ frame ticks %u %u %u %u\n",
                                 static_cast<unsigned long long>(now), s_hist[0], s_hist[1], s_hist[2], s_hist[3]);
                    std::memset(s_hist, 0, sizeof(s_hist));
                    s_since = now;
                }
            }
        }
        s_lastFrameTicks = g_legendiaFrameTicks;
    }
    s_tickAccum += s_step;
    s_ticks = static_cast<uint32_t>(s_tickAccum);
    s_tickAccum -= static_cast<float>(s_ticks);
    s_tickTotal += s_ticks;
    ++s_frameSerial;
}

// A float constant the game loads with lui as a per-frame step, scaled by the time step.
static void scaleStepConstant(R5900Context *ctx, int reg, uint32_t bits)
{
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    f *= s_step;
    uint32_t out;
    std::memcpy(&out, &f, sizeof(out));
    SET_GPR_U32(ctx, reg, out);
}

// A counter the instruction just advanced by 1 (in reg) advances by the 30 Hz ticks of this frame instead.
static void tickCounter(R5900Context *ctx, int reg)
{
    if (legendiaFps60())
        SET_GPR_U32(ctx, reg, GPR_U32(ctx, reg) - 1u + s_ticks);
}

// Returns whether the address is one of the 60 fps hooks (handled or not, it is not another patch's).
bool legendiaFps60Hook(uint32_t address, uint8_t *rdram, R5900Context *ctx)
{
    (void)rdram;
    // Debug (finding which fix breaks something): PS2X_FPS60_SKIP=<hex>,<hex>-<hex>,... leaves those hooks out.
    static const std::vector<std::pair<uint32_t, uint32_t>> s_skip = []()
    {
        std::vector<std::pair<uint32_t, uint32_t>> out;
        if (const char *v = std::getenv("PS2X_FPS60_SKIP"))
        {
            const char *p = v;
            while (*p)
            {
                char *end = nullptr;
                const uint32_t lo = static_cast<uint32_t>(std::strtoul(p, &end, 16));
                uint32_t hi = lo;
                if (*end == '-')
                    hi = static_cast<uint32_t>(std::strtoul(end + 1, &end, 16));
                out.emplace_back(lo, hi);
                p = (*end == ',') ? end + 1 : end;
                if (end == p && *p == 0)
                    break;
            }
        }
        return out;
    }();
    // PS2X_FPS60_SKIP_UNTIL=<vblank>: the skipped hooks only before that vblank (a recording made before a fix
    // reaches the same state, then the fix runs: e.g. PS2X_FPS60_SKIP=1d94d8-1d94d8 PS2X_FPS60_SKIP_UNTIL=9000).
    static const uint64_t s_skipUntil = []() { const char *v = std::getenv("PS2X_FPS60_SKIP_UNTIL"); return v ? std::strtoull(v, nullptr, 10) : ~0ull; }();
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    // PS2X_FPS60_SKIP_FROM=<vblank>: the skipped hooks only from that vblank on (which hook a scene needs).
    static const uint64_t s_skipFrom = []() { const char *v = std::getenv("PS2X_FPS60_SKIP_FROM"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
    if (address != 0x1393F8u && g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) < s_skipUntil &&
        g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) >= s_skipFrom)
        for (const auto &r : s_skip)
            if (address >= r.first && address <= r.second)
                return true;
    // Debug: PS2X_FPS60_LOG=1 also names each hook that runs inside the event scripts' coroutines (group 6, which
    // only runs on frames with a 30 Hz tick): a per-frame step scaled there would be scaled twice.
    if (s_scriptGroupDepth > 0)
    {
        static const bool s_log = std::getenv("PS2X_FPS60_LOG") != nullptr;
        static std::vector<uint32_t> s_seen;
        if (s_log && address != 0x151F04u && std::find(s_seen.begin(), s_seen.end(), address) == s_seen.end())
        {
            s_seen.push_back(address);
            std::fprintf(stderr, "[fps60] hook 0x%X runs inside the event scripts (group 6)\n", address);
        }
    }
    switch (address)
    {
    // The frame lock. FUN_00139310 after lbu v0,-0x7B70($gp) (the field the next frame should start on): bne v1,v0
    // follows (v1 = the field sceGsSyncV returned) and waits one more vblank when they differ. v0 = v1 never waits
    // (the pnach writes a nop over the bne, 0x1393FC).
    case 0x1393F8u:
        frameDump(rdram);
        {
            // Debug (measuring): PS2X_SAMPLE16=<hex addr>[,<hex addr>...] prints a 16-bit RAM value with the vblank
            // whenever it changed at a game frame end (e.g. a character's HP in a battle: when the hits land).
            static const std::vector<uint32_t> s_addrs = []()
            {
                std::vector<uint32_t> out;
                if (const char *v = std::getenv("PS2X_SAMPLE16"))
                    for (const char *p = v; *p;)
                    {
                        char *end = nullptr;
                        out.push_back(static_cast<uint32_t>(std::strtoul(p, &end, 16)));
                        p = (*end == ',') ? end + 1 : end;
                        if (end == p && *p != 0)
                            break;
                    }
                return out;
            }();
            extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
            static std::vector<uint32_t> s_last(s_addrs.size(), 0xFFFFFFFFu);
            for (size_t i = 0; i < s_addrs.size(); ++i)
            {
                uint16_t v16;
                std::memcpy(&v16, rdram + (s_addrs[i] & 0x1FFFFFFu), 2);
                if (v16 != s_last[i])
                {
                    std::fprintf(stderr, "[sample] vb=%llu %06x=%u\n", static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)), s_addrs[i], v16);
                    s_last[i] = v16;
                }
            }
        }
        g_legendiaFrameWait = false; // the frame end's wait is over (the frame clock)
        updateStep();
        if (legendiaFps60())
            SET_GPR_U32(ctx, 2, GPR_U32(ctx, 3));
        return true;
    // [legendia] FUN_001392D0 (sceGsSyncV and the field it returns), its second instruction: called from the frame
    // end (FUN_00139310, return address 0x1393F4; both of its paths reach that call) the wait is the frame end's.
    // With the frame clock it ends at the next frame tick instead of the next vblank. The function's other callers
    // (loading loops) keep the vblank.
    case 0x1392D4u:
        if (legendiaFrameClockHz() != 0u && GPR_U32(ctx, 31) == 0x1393F4u)
        {
            g_legendiaFrameWait = true;
            g_legendiaFrameWaitFrom = g_legendiaFrameTicks;
        }
        return true;

    // Time steps found by measuring (scripts/fps60/frame_steps.py) and following the call chain to the constant.
    case 0x2349C4u: // FUN_00234800 (field characters): lui v0,0x3F80, the step (f12) to FUN_001CD7C0, the character
                    // update (animation time in FUN_001F3000, components in FUN_001C3EF0)
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    case 0x164D74u: // FUN_00164D40, the main loop's scene update: f12 (1.0, or the scene time scale at
                    // *($gp-0x78D4)+0x24 while its flag +0x28 is set) and f13 (1.0) are the steps FUN_001C0090 hands to
                    // every object list (9 x 4) and so to every scene object's update (noise, effects, timers, ...)
        if (legendiaFps60())
        {
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
            ctx->f[13] = FPU_MUL_S(ctx->f[13], s_step);
        }
        return true;
    // The scene's time controller (class with vtable 0x3D4000, at *($gp-0x78D4); FUN_001EA8F0 sets its time scale
    // +0x24 to 1.0). Its update FUN_001EA9D0 (vtable+8, from FUN_00168F00 every frame) and FUN_001EAA70 (vtable+0xC)
    // load the scale into f12 as the step for each subsystem they run (camera, effects, the field's noise and timers via
    // FUN_001EACD0 -> FUN_002328B0 -> FUN_001E9080, ...). Most loads are in the delay slot of the call (jalr/jal).
    case 0x1EAA00u:
    case 0x1EAA14u:
    case 0x1EAA28u:
    case 0x1EAA3Cu:
    case 0x1EAA44u:
    case 0x1EAA94u:
    case 0x1EAAA8u:
    case 0x1EAABCu:
    case 0x1EAAD0u:
    case 0x1EAAE4u:
    case 0x1EAAF8u:
    case 0x1EAB00u:
        if (legendiaFps60())
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
        return true;
    case 0x23459Cu: // FUN_00234800 (field characters): lui/ori v0,0x42055555 (33.33 ms), the step (f12) to FUN_001EF6F0
                    // (the character's timer, FUN_001EF620 subtracts it)
    case 0x1EFE48u: // FUN_001EFBE0: lui/ori v0,0x42055555 (33.33, the ms of a 30 Hz frame) added to a timer at +8
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x42055555u);
        return true;
    case 0x1C4034u: // FUN_001C3EF0 (character components): lui/ori v1,0x3C888889 (1/60) subtracted from a countdown at
                    // +0x54 every frame
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3C888889u);
        return true;
    case 0x168864u: // FUN_00168810 (the event scene's frame, the counterpart of FUN_00168F00): lui v0,0x3F80, the step
                    // (0 while paused) to FUN_00167600 and from there to the event's characters and scripts
                    // (FUN_001B8520 -> FUN_001BA5A0 -> FUN_001CD7C0, FUN_001F0590, ...)
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    case 0x236688u: // FUN_00236xxx (field objects, from FUN_0020CF20 via 0x237C4C): lui v0,0x3F80, the step (f12) to
                    // each object's update (vtable+0x10 of its component, e.g. FUN_0035BE90 -> FUN_001CD7C0)
    case 0x35C374u: // FUN_0035C340: lui v0,0x3F80, the step to its model's update (vtable+0x10, FUN_001C3EF0)
    case 0x35C39Cu: // FUN_0035C340, the other branch
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    // The battle clock, FUN_002E3490 on *($gp-0x75EC), called by the battle update FUN_00336080 with f12 = 1.0
    // (lui v0,0x3F80 at 0x3360B8): everything in a battle derives its time from it (+0x7C = step * the global
    // speed +0x68; the hit-stop countdown +0xCC -= step; +0x88 and +0x8C the steps of the battle and its characters,
    // FUN_00336F70 -> ... -> FUN_001C3EF0; the battle time +0x90 += +0x88).
    case 0x3360B8u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    // FUN_00336080 then copies the battle step +0x88 to the scene controller's time scale +0x24 (lwc1 f0,0x88(v1)),
    // which the controller's hooks above treat as a rate and scale by the time step: store the rate (step / time step).
    case 0x3360D0u:
        if (legendiaFps60())
            ctx->f[0] = FPU_DIV_S(ctx->f[0], s_step);
        return true;
    // FUN_0016BCB0 advances a curve or tween: t (+0) += speed (+4) * f12, clamped to [0, 1]. These callers pass f12 = 1.0
    // (one frame): event characters moving along their paths (FUN_001BA5A0; also how the player walks in towns),
    // FUN_001F12A0, FUN_00228DE0, FUN_0022C8xx, FUN_002966xx. In a delay slot (mov.s f12,f20 with f20 = 1.0) or the
    // mtc1 before the call. (90000 / 99999, "jump to the end", stay.)
    case 0x1BA6BCu:
    case 0x1BAA94u:
    case 0x1BAE44u:
    case 0x228F18u:
    case 0x1BAEF0u:
    case 0x1BB0C0u:
    case 0x1F12F4u:
    case 0x1F1328u:
    case 0x1F135Cu:
    case 0x1F1390u:
    case 0x22C908u:
    case 0x29676Cu:
        if (legendiaFps60())
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
        return true;
    // FUN_00381E00, the battle results screen (the pnach's "win pose"): lui v0,0x3F80, the step (f12) to each part it
    // runs (camera FUN_00298E80 / FUN_00298F10, FUN_002B56F0 / FUN_002B5790, FUN_003812E0, FUN_00381F60, FUN_0037E7D0,
    // FUN_0037DC60), as FUN_00336080 passes the battle's step to the same functions during the battle.
    case 0x381E40u:
    case 0x381E50u:
    case 0x381E60u:
    case 0x381E70u:
    case 0x381E80u:
    case 0x381EA4u:
    case 0x381ED4u:
    case 0x381EE4u:
    // FUN_00298E80 / FUN_00298F10, the battle's effects: the step they are given only decides whether time runs
    // (step * +0x7F0 > 0); then lui v0,0x3F80 (one frame) is the step for every effect (FUN_00299E80 -> FUN_0029D0D0 ...).
    case 0x298EB0u:
    case 0x298F40u:
    // FUN_0027E1xx: lui v0,0x3F80, the step (one frame) to the timer FUN_001EF620.
    case 0x27E15Cu:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    // The character timer FUN_001EF6F0 / FUN_001EF620 subtracts the step it is given from +0xC: callers pass a frame in
    // their own unit. 1.0 (FUN_001BA5A0 for event characters: mtc1 at 0x1BB954; FUN_00228DE0: mov.s f12,f20 = 1.0).
    case 0x1BB954u:
    case 0x228F98u:
        if (legendiaFps60())
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
        return true;
    // 33.33 ms (lui/ori v0,0x42055555): FUN_0035B0xx (field NPCs), FUN_00208760.
    case 0x35B104u:
    case 0x208778u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x42055555u);
        return true;
    case 0x1EE074u: // FUN_001EE0xx: lui v0,0x4204 (33.0 ms)
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x42040000u);
        return true;
    // The field camera's turning (L1/R1, the right stick). Its speed +0x70 is a rate in radians per 30 Hz frame, clamped
    // to +-2 degrees (0x3D0EFA35) by FUN_0020CCD0, which then adds it to the angle +0x6C every frame (0x20CE14). Per
    // frame the game also changes the speed: L1/R1 accelerate by 0.2 degrees (0x3B64C388, FUN_0020A150 at 0x20A970 and
    // 0x20A9A4), the stick by 0.2 degrees x its deflection (0x20A9E0, msub.s at 0x20A9F8), with no input it brakes by
    // 0.2 degrees (0x20AA6C, and FUN_0020CCD0's own brake at 0x20CD7C; the same constant is the snap-to-zero
    // threshold), and past the stick's target speed it closes 0.2 of the gap (0x3E4CCCCD at 0x20AA14 and 0x20AA44).
    // At 60 fps the camera turned twice as fast: the angle now advances by speed x step, the accelerations and brakes
    // by their amount x step, and the 0.2 approach becomes 1 - 0.8^step.
    case 0x20A970u:
    case 0x20A9A4u:
    case 0x20A9E0u:
    case 0x20AA6Cu:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3B64C388u);
        return true;
    case 0x20CD7Cu:
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3B64C388u);
        return true;
    case 0x20AA14u:
    case 0x20AA44u:
        if (legendiaFps60())
        {
            const float k = 1.0f - std::pow(0.8f, s_step);
            uint32_t bits;
            std::memcpy(&bits, &k, sizeof(bits));
            SET_GPR_U32(ctx, 2, bits);
        }
        return true;
    case 0x20CE10u: // f1 = the speed +0x70 (lwc1 at 0x20CE0C), added to the angle at 0x20CE14
        if (legendiaFps60())
            ctx->f[1] = FPU_MUL_S(ctx->f[1], s_step);
        return true;
    case 0x20A5F4u: // FUN_0020A150, the player on the field: f21 = the distance per frame (stick: walk or run, x +0x58),
                    // added to the position +0x40/+0x48 just after (all paths meet here)
        if (legendiaFps60())
            ctx->f[21] = FPU_MUL_S(ctx->f[21], s_step);
        return true;
    // FUN_001BA5A0, an event character walking its path: f21 = the distance moved this frame (mtc1 at 0x1BAA74). The
    // game uses it per 30 Hz frame: idle/walk/run thresholds (0.14, 0.15), the animation speed (f21 / 0.25, 2 f21 /
    // 0.125: the feet follow the ground; the animation's own step is scaled already) and the path's step
    // f21 / (f21 + rest). In a 60 fps frame the character moves by step x that, so f21 is taken back to a 30 Hz frame,
    // and the path step computed from it (div.s f12 at 0x1BAB0C) scaled again. Without this the animation slowed down
    // by half every frame and the scripts waiting for it to finish stopped (the opening on the ship).
    case 0x1BAA74u:
        if (legendiaFps60())
            ctx->f[21] = FPU_DIV_S(ctx->f[21], s_step);
        return true;
    case 0x1BAB0Cu:
        if (legendiaFps60())
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
        return true;
    // FUN_001CD7C0 (character update): when the animation would pass its last loop, its speed +0x64 becomes the
    // remaining time (loops x length - (time + 1), sub.s f20 here, stored in the delay slot), so that the next frame,
    // which advances by step x speed, ends exactly on the last frame. The game assumes the next step is 1: with a step
    // of 0.5 the remainder halved every frame, the animation never ended and the scripts waiting for it stopped (the
    // opening on the ship). The remainder is divided by the step.
    // The same store also runs on the paths that jump straight to it (no loop target +0x80, or the last loop not
    // reached: beqz/bnez at 0x1CD9F0/0x1CD9F8 to 0x1CDA8C) with f20 still the step x speed from 0x1CD8F0: speed =
    // step x speed, unchanged with a step of 1, halved every frame with 0.5. In those branches' delay slots f20 is
    // taken back to the speed (on the path that does not jump it is overwritten at 0x1CDA40).
    case 0x1CD9F4u:
    case 0x1CD9FCu:
        if (legendiaFps60())
            ctx->f[20] = FPU_DIV_S(ctx->f[20], s_step);
        return true;
    case 0x1CDA88u:
        if (legendiaFps60())
            ctx->f[20] = FPU_DIV_S(ctx->f[20], s_step);
        return true;
    // FUN_001D1330, an event object's script step: its wait in frames +0x24 (-1 per frame while non-zero) and the
    // 7-bit count in +0x4E (-1 per frame while positive). They count down by the 30 Hz ticks, never below 0.
    case 0x1D13A0u:
        if (legendiaFps60())
        {
            const int32_t v = static_cast<int32_t>(GPR_U32(ctx, 2)) + 1 - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, 2, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    case 0x1D1550u: // addiu v1,v1,0xFF on the 7-bit count (andi 0x7F follows)
        if (legendiaFps60())
        {
            const int32_t before = static_cast<int32_t>((GPR_U32(ctx, 3) - 0xFFu) & 0x7Fu);
            const int32_t v = before - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, 3, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    case 0x27DA30u: // FUN_0027D0F0, the text printer: one character per call when FUN_001F6350 (its wait) returns 0;
                    // s0 = 1 is "nothing this time, still printing". On a frame without a 30 Hz tick it waits.
        if (legendiaFps60() && s_ticks == 0u && GPR_U32(ctx, 16) == 0u)
            SET_GPR_U32(ctx, 16, 1u);
        return true;
    // FUN_001F6350, the text printer's wait: a pause the text asks for (flag bit 3 of +0xC) is a count of frames in
    // +4, -1 per call (v1 = count - 1 here, stored by the delay slot that follows). The pause after a voiced line is
    // this count: at 60 it ran out in half the time and at 120 in a quarter, the box closed and the event stopped the
    // voice before the line was said (the user, 2026-12-14: the bridge in the Misty Mountains). It counts 30 Hz ticks,
    // never below 0.
    case 0x1F63E8u:
        if (legendiaFps60())
        {
            const int32_t v = static_cast<int32_t>(GPR_U32(ctx, 3)) + 1 - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, 3, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    // The text box's other counts of frames (2026-12-14, read after the pause above):
    // FUN_0027D0F0 holds three 3-bit countdowns, -1 per call while positive, each a wait of up to 7 frames between the
    // box's states: +0x3D bits 3-5 (0x27D180: addiu a0,a0,0xFF), +0x3C bits 14-16 (0x27D4C0: addiu a0,a0,-1) and
    // +0x3E bits 1-3 (0x27D9B8: addiu a0,v1,0xFF). They count 30 Hz ticks, never below 0.
    case 0x27D180u:
    case 0x27D4C0u:
    case 0x27D9B8u:
        if (legendiaFps60())
        {
            const int32_t before = address == 0x27D180u ? static_cast<int32_t>((GPR_U32(ctx, 4) - 0xFFu) & 7u)
                                 : address == 0x27D4C0u ? static_cast<int32_t>(GPR_U32(ctx, 4) + 1u)
                                                        : static_cast<int32_t>(GPR_U32(ctx, 3) & 7u);
            const int32_t v = before - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, 4, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    // FUN_0027E6D0, the box that moves on by itself: while it waits for the button (+0x3C bit 4 set, bit 2 clear, the
    // 0x40 button not held) a 9-bit count in +0x3E bits 7-15 goes +1 per frame, and at 151 the game presses the
    // button for the player (FUN_001530C0(0, 0x10000, 1)): 5 s at 30. Per frame it was 2.5 s at 60 and 1.3 s at 120.
    case 0x27E9A0u:
        tickCounter(ctx, 4);
        return true;
    // The battle's start (FUN_002E6B50, a coroutine): FUN_002E7420 yields a frame and counts it in +0x14, and the
    // last loop waits until 151 frames have passed in all (s0 +1, +0x14 -1 and the yield's +1 per iteration): the
    // white screen and fade before a battle. All three count 30 Hz ticks.
    case 0x2E7424u:
    case 0x2E6BC0u:
        tickCounter(ctx, address == 0x2E7424u ? 2 : 16);
        return true;
    case 0x2E6BC4u: // addiu v0,v0,-1
        if (legendiaFps60())
            SET_GPR_U32(ctx, 2, GPR_U32(ctx, 2) + 1u - s_ticks);
        return true;
    // The battle's end (FUN_003645xx, a state machine on s1, from FUN_00336080): two countdowns in frames (+0x12
    // before the next state; +0x14, which also drives a fade by 1/30 x the count), the step 1.0 to FUN_00348E60, and
    // the slow motion of the last hit: the battle speed +4 (copied to the clock's +0x68) moves by the velocity +8,
    // which moves by the acceleration +0xC, once per frame.
    case 0x364668u:
    case 0x3646ECu:
        if (legendiaFps60())
            SET_GPR_U32(ctx, 2, GPR_U32(ctx, 2) + 1u - s_ticks);
        return true;
    case 0x36470Cu:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3F800000u);
        return true;
    case 0x364748u: // lwc1 f3,0xC(s1): the acceleration, per step
    case 0x364754u: // swc1 f3,8(s1): the new velocity is stored; the speed then moves by velocity x step
        if (legendiaFps60())
            ctx->f[3] = FPU_MUL_S(ctx->f[3], s_step);
        return true;
    // FUN_0016A4B0, the screen effects (fades and colour, 4 channels): each channel's progress is count / length
    // with the count +1 per frame (lhu/sh at s5); the global fade objects (0x497210, ...) step FUN_0016BCB0 with
    // f12 = f20 = 1.0 (one frame). Counts in 30 Hz ticks, steps scaled.
    case 0x16AA7Cu:
    case 0x16AD98u:
        tickCounter(ctx, 2);
        return true;
    case 0x16AB20u:
    case 0x16AB50u:
    case 0x16AB80u:
        if (legendiaFps60())
            ctx->f[12] = FPU_MUL_S(ctx->f[12], s_step);
        return true;
    // The same function's camera sway (4 channels at 0x497300: period in frames, 0x497310: size, 0x497320: flags;
    // FUN_0016B2A0 applies size x sin(phase / period)): the phase at 0x49720C grows by 2 pi a call, a frame's worth.
    // Nothing scaled it, so the sway (the ships rocking in the harbour and at sea) went twice as fast at 60 and
    // four times at 120 (the user, 2026-12-15). The step is 2 pi x the frame's length.
    // The battle figures' blink (FUN_00353660, called from the figure's face update at 0x29EB28 with the time step in
    // $f12; also on the results screen): a timer at +4 runs each stage of the blink (+9: 0 open and a wait count
    // chosen, 1 the wait, 2 half shut, 3 shut, 4 half shut, 5 open and a 1-in-4 roll for a second blink). A call
    // with the timer above 0 takes the step off it; a call with it at 0 or below sets it to 1.0 and moves the stage
    // (or the wait count +8, 30-44) on. So a stage is 1/step + 1 calls: 2 frames at 30 (4 vblanks), but 5 at 120
    // (2.5 vblanks) and 3 at 60 (3 vblanks): the blink and the waits between blinks ran 1.6 and 1.33 times too fast
    // (the user's question, round 2026-12-15_185611). The timer is set to 2 - step instead, which gives 8 calls at
    // 120 and 4 at 60: 4 vblanks. PS2X_FPS60_NO_BLINK_TIMER=1 (debug) leaves it.
    case 0x3536A8u: // after sw $v1, 4($s1): the timer set to 1.0
        if (legendiaFps60() && std::getenv("PS2X_FPS60_NO_BLINK_TIMER") == nullptr)
        {
            const float start = std::min(2.0f, std::max(1.0f, 2.0f - ctx->f[12]));
            uint32_t bits = 0;
            std::memcpy(&bits, &start, 4);
            Ps2FastWrite32(rdram, GPR_U32(ctx, 17) + 4u, bits);
        }
        return true;
    case 0x16A9DCu: // after mtc1 $v0, $f0: 2 pi, added to the phase next
        if (legendiaFps60() && std::getenv("PS2X_FPS60_NO_SWAY_STEP") == nullptr)
            ctx->f[0] = FPU_MUL_S(ctx->f[0], s_step);
        return true;
    // Integer frame counters (+1 per frame).
    case 0x1516D0u: // FUN_001516B0: the game's frame counter at $gp-0x7A6C (FUN_001516A0 reads it: pulsing colours
                    // (count % 30, % 20, % 60 as an angle), FUN_001F96C0 waits 30 counts)
        tickCounter(ctx, 3);
        return true;
    case 0x1699D8u: // FUN_00169920: the blink phase byte at $gp-0x79B8 (FUN_001CDDA0: (phase & 0x1F) for a highlight)
        tickCounter(ctx, 3);
        return true;
    case 0x16900Cu: // FUN_00168F00: the scene's frame count at +0x1C (an index into the table at *($gp-0x75B0))
        tickCounter(ctx, 2);
        return true;
    case 0x2097E0u: // FUN_00209350 (the field scene object): frame counts at +0x8C and +0x90 (shorts)
    case 0x2097F4u:
    case 0x209800u:
        tickCounter(ctx, 3);
        return true;
    // FUN_001E82D0, the scene's lights and environment (per frame): flicker phases and patterns (byte and word frame
    // counts, a per-frame random chance rand() % n, a pattern table read by a frame count), and fades given as a
    // length in frames (a count against the length, a delta added per frame, then the final value). The counts
    // advance by the 30 Hz ticks, the deltas are scaled by the step, the random roll only happens on a tick.
    case 0x1E8344u:
    case 0x1E8380u:
    case 0x1E83B0u:
    case 0x1E859Cu:
    case 0x1E8604u:
    case 0x1E8670u:
    case 0x1E8780u:
        tickCounter(ctx, 2);
        return true;
    case 0x1E8B74u:
        tickCounter(ctx, 3);
        return true;
    // The battle's thinking (FUN_002a4110, per character every frame): when the character is free (+0xB0 == 0) it
    // runs its decision tree (FUN_002a4370: conditions, weighted random choices FUN_002a4c20, commands FUN_002a62b0)
    // on every call, 30 times a second as written, 60 times at 60 fps: twice the decisions and commands per second
    // (measured over the same 5 s of a battle: 178 / 342 choices, 166 / 321 commands), so everything in a battle
    // happened faster. Its timers already take the step. After lw v0,0x28(s4) (the tree, after +0x11/+0x12 are
    // cleared): no tree without a tick.
    case 0x2A4244u:
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, 2, 0u);
        return true;
    // rand (newlib, state at *(0x3870F8) + 0xA8, shared by everything) from per-frame noise: the springs
    // (FUN_001c6160), particle jitter (FUN_001f3e00), animation curve noise (FUN_00163270), the frame-end offset
    // (FUN_00139470), the battle camera (FUN_002c9c10), the blink wait (FUN_00353660) and the light handler
    // (FUN_001e82d0) roll on every frame, twice as often at 60 fps; the extra rolls moved the sequence every other
    // roll in the game sees (the battles' choices differed from the original's). Without a tick such a call gets a
    // number but leaves the state as it was: the sequence advances as at 30 fps.
    case 0x10A398u: // after addiu sp: $ra is the caller's return address
    {
        s_randRestore = false;
        if (legendiaFps60() && s_ticks == 0u)
        {
            switch (GPR_U32(ctx, 31))
            {
            case 0x139480u:
            case 0x16343Cu:
            case 0x1C6234u:
            case 0x1C6244u:
            case 0x1C6254u:
            case 0x1E8398u:
            case 0x1F3E38u:
            case 0x1F3E54u:
            case 0x1F3E80u:
            case 0x2CA2A8u:
            case 0x353700u:
                s_randState = Ps2FastRead64(rdram, Ps2FastRead32(rdram, 0x3870F8u) + 0xA8u);
                s_randRestore = true;
                break;
            default:
                break;
            }
        }
        return true;
    }
    case 0x10A3E0u: // after sd v1,0xA8(s0): the new state is stored (v0, the result, is already computed)
        if (s_randRestore)
        {
            Ps2FastWrite64(rdram, Ps2FastRead32(rdram, 0x3870F8u) + 0xA8u, s_randState);
            s_randRestore = false;
        }
        return true;
    // The camera follower (FUN_002E2520(step, follower, eye, look), the battle camera): it rests until its target is
    // further away than the start radius (+0x30, squared: 0.55), then speeds up by +0x40 a call up to +0x3C and moves
    // speed x step towards the target, and stops (speed 0) once the target is within the stop radius (+0x34,
    // squared: 0.05). The stop test is made once a frame against the distance the target went in that frame: a
    // running figure goes 0.117 a 30 Hz frame, so at 30 the camera never stops while it runs. At 120 the figure
    // goes 0.03 a frame, inside the stop radius: the camera stopped, waited for 0.55 and caught up again, in a pulse
    // every 18 frames (the user, 2026-12-15; at 60 the same for a figure below 0.1 a 30 Hz frame). The stop test now
    // sees the target where it will be at the end of a whole 30 Hz frame at its present speed (the same distance
    // as at 30 for a camera that follows; the same as before when the step is 1), and the speed grows by +0x40 x
    // step.
    case 0x2E25CCu: // after lwc1 $f0, 0x34($s2): the stop radius, on the path with speed > 0
        if (legendiaFps60())
        {
            struct Seen { uint64_t frame; float x, y, z; };
            static std::unordered_map<uint32_t, Seen> s_seen;
            static const bool s_off = std::getenv("PS2X_FPS60_NO_CAMERA_FOLLOW") != nullptr;
            const uint32_t follower = GPR_U32(ctx, 18), target = GPR_U32(ctx, 17);
            auto rf = [&](uint32_t a)
            {
                float f;
                const uint32_t bits = Ps2FastRead32(rdram, a);
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            const float tx = rf(target), ty = rf(target + 4u), tz = rf(target + 8u);
            const auto it = s_seen.find(follower);
            if (!s_off && s_step > 0.0f && s_step < 1.0f && it != s_seen.end() && it->second.frame + 1u == s_frameSerial)
            {
                const float ahead = 1.0f / s_step - 1.0f;
                const float px = tx + (tx - it->second.x) * ahead - rf(follower + 0x10u);
                const float py = ty + (ty - it->second.y) * ahead - rf(follower + 0x14u);
                const float pz = tz + (tz - it->second.z) * ahead - rf(follower + 0x18u);
                // The game compares the distance now ($f3, kept: the move is worked out from it) with $f0.
                ctx->f[0] = (px * px + py * py + pz * pz <= ctx->f[0]) ? 3.0e38f : -1.0f;
            }
            if (s_seen.size() > 64u)
                s_seen.clear();
            s_seen[follower] = Seen{s_frameSerial, tx, ty, tz};
        }
        return true;
    case 0x2E2604u: // after lwc1 $f0, 0x3C($s2); $f2 = the speed-up, added to the speed next
        if (legendiaFps60() && s_step < 1.0f && std::getenv("PS2X_FPS60_NO_CAMERA_FOLLOW") == nullptr)
            ctx->f[2] = FPU_MUL_S(ctx->f[2], s_step);
        return true;
    // The Sorcerer's Ring in a puzzle booth (FUN_00229D20, once a frame from the player's control FUN_001D1330 with
    // the ring's record at control+0xC0; FUN_002299E0 starts a shot on R2): the whole course counts frames: 20
    // until the shot leaves (bits 10..19 of +4; the glow is made at 10, the shot at 0), 0.375 units a frame for the
    // shot (+0x100, +0x108), 80 frames of life (+6 >> 4), 17 and 18 for the hit and end effects (+8 .. +10), and
    // each effect is stepped by 1.0 a call. At 120 all of it ran four times as fast (the user, 2026-12-14).
    // It follows the time now: the function runs on every frame, the counts go by the 30 Hz ticks, and the shot and
    // the effects move by the frame's step (the hooks below). The shot's collision is tested at every frame's
    // place, so a hit is seen up to three quarters of a 30 Hz step sooner along its path.
    // Until 2026-12-18 the function ran on the frames with a tick only, so the shot moved in 30 Hz steps;
    // PS2X_FPS60_RING_GATE=1 is that, kept to compare with.
    case 0x80229D20u: // function hook: FUN_00229D20(ring, character, objects, count)
    {
        // Debug PS2X_FPS60_RING_LOG=1: the ring's record at every call (the 30 Hz ticks so far, the count until
        // the shot leaves, its life, its place and step, the effects' lives).
        static const bool s_log = std::getenv("PS2X_FPS60_RING_LOG") != nullptr;
        if (s_log)
        {
            static uint64_t s_calls = 0, s_tickSum = 0;
            const uint32_t ring = GPR_U32(ctx, 4);
            s_tickSum += legendiaFps60() ? s_ticks : 1u;
            ++s_calls;
            const uint32_t w4 = Ps2FastRead32(rdram, ring + 4u), posAt = Ps2FastRead32(rdram, ring + 0x34u);
            if (((w4 >> 4) & 3u) != 0u || Ps2FastRead32(rdram, ring + 0x14u) != 0u || Ps2FastRead32(rdram, ring + 0x18u) != 0u)
            {
                float p[3] = {0, 0, 0}, st[3] = {0, 0, 0};
                if (posAt >= 0x100000u && posAt < 0x2000000u)
                    std::memcpy(p, rdram + posAt, 12);
                std::memcpy(st, rdram + ring + 0x100u, 12);
                std::fprintf(stderr, "[ring] call %llu ticks %llu fps60 %d count %u life %u out %u refl %u pos %.4f %.4f %.4f step %.4f %.4f fx %u %u %u eff %08x %08x %08x %08x %08x hit %d\n",
                             static_cast<unsigned long long>(s_calls), static_cast<unsigned long long>(s_tickSum), legendiaFps60() ? 1 : 0, (w4 >> 10) & 0x3FFu,
                             static_cast<unsigned>(Ps2FastRead16(rdram, ring + 6u) >> 4), (w4 >> 4) & 3u, (w4 >> 8) & 3u, p[0], p[1], p[2], st[0], st[2],
                             Ps2FastRead8(rdram, ring + 8u), Ps2FastRead8(rdram, ring + 9u), Ps2FastRead8(rdram, ring + 10u), Ps2FastRead32(rdram, ring + 0xCu),
                             Ps2FastRead32(rdram, ring + 0x10u), Ps2FastRead32(rdram, ring + 0x14u), Ps2FastRead32(rdram, ring + 0x18u), Ps2FastRead32(rdram, ring + 0x1Cu),
                             static_cast<int32_t>(Ps2FastRead32(rdram, ring)));
            }
        }
        if (legendiaFps60() && s_ticks == 0u && s_ringGate)
        {
            const uint32_t ring = GPR_U32(ctx, 4);
            const bool out = ((Ps2FastRead8(rdram, ring + 4u) & 0x3Fu) >> 4) != 0u;
            SET_GPR_S32(ctx, 2, out ? static_cast<int32_t>(Ps2FastRead32(rdram, ring)) : -1);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    }
    case 0x229D70u: // mtc1 v0,f20: the 1.0 the glow and the shot's effect are stepped by
        if (legendiaFps60() && !s_ringGate)
            ctx->f[20] = s_step;
        return true;
    case 0x229D88u: // mtc1 v0,f12: the 1.0 a hit effect is stepped by
    case 0x229E08u: // ... and the end effect
        if (legendiaFps60() && !s_ringGate)
            ctx->f[12] = s_step;
        return true;
    case 0x229DB0u: // addiu v1,v1,-1: a hit effect's life (a byte, from 17)
    case 0x229E1Cu: // addiu v0,v0,-1: the end effect's life (from 18)
        if (legendiaFps60() && !s_ringGate)
        {
            const uint32_t reg = address == 0x229DB0u ? 3u : 2u;
            const int32_t v = static_cast<int32_t>(GPR_U32(ctx, reg)) + 1 - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, reg, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    // The count until the shot leaves (v0 = count - 1, count > 0 here): by the ticks, and never past 10 or 0, where
    // the glow and the shot are made. The code then compares the stored count with 10 (v0 at 0x22A01C) and with 0:
    // without a tick the count stands and nothing is made a second time.
    case 0x22A008u:
        if (legendiaFps60() && !s_ringGate)
        {
            const int32_t before = static_cast<int32_t>(GPR_U32(ctx, 2)) + 1;
            int32_t v = before - static_cast<int32_t>(s_ticks);
            v = std::max(v, before > 10 ? 10 : 0);
            SET_GPR_U32(ctx, 2, static_cast<uint32_t>(v));
        }
        return true;
    case 0x22A01Cu: // addiu v0,zero,10
        if (legendiaFps60() && !s_ringGate && s_ticks == 0u)
            SET_GPR_U32(ctx, 2, 0xFFFFu);
        return true;
    case 0x22A3B4u: // (delay slot) addiu v1,v0,-1: the shot's life, v0 > 0
        if (legendiaFps60() && !s_ringGate)
        {
            const int32_t v = static_cast<int32_t>(GPR_U32(ctx, 2)) - static_cast<int32_t>(s_ticks);
            SET_GPR_U32(ctx, 3, static_cast<uint32_t>(v < 0 ? 0 : v));
        }
        return true;
    case 0x22A48Cu: // lqc2 vf2,0x100(s4): the shot's step of one 30 Hz frame, added to its place
        if (legendiaFps60() && !s_ringGate && s_step < 1.0f)
            ctx->vu0_vf[2] = _mm_mul_ps(ctx->vu0_vf[2], _mm_setr_ps(s_step, s_step, s_step, 1.0f));
        return true;
    // The vibrations the game times in frames. It starts one (FUN_00152860) and stops it (FUN_00152940) itself, and
    // three places count the frames between: the field's (FUN_001D1BD0, a count per pad at +0x60: the ring's shot
    // hitting, 4, and the event scripts' command with a length, FUN_001DAD70), the poison's on the field
    // (FUN_00169920, 4 frames from the count at gp-0x79B0, which stops at 1 and counts down otherwise), and the
    // patterns' player (FUN_00370EF0: a list of strengths with a length each, the count at +8 a pad). At 120 they
    // ended after a quarter of their time: the ring's hit shook for 2 vblanks of 60, too short for a motor. They
    // count 30 Hz ticks. The event scripts' start and stop commands without a length follow the scripts' own waits.
    // The game's read of the pad (FUN_0012E968, its scePad2Read; FUN_00152B70 calls it once a frame for each port):
    // the player's input is looked at here and goes into the buffer the read is about to take (host_pad.h
    // padReadsByGame). At every frame rate: the state the game gets is the one of this moment, not the pad
    // driver's of the last vblank.
    case 0x12E968u:
    {
        ps2x::iop::PadReadNow now;
        if (ps2x::iop::padReadNow(now))
            std::memcpy(rdram + (now.eeAddress & PS2_RAM_MASK), now.bytes, now.size);
        static const bool s_lat = std::getenv("PS2X_PAD_LAT_LOG") != nullptr; // debug: host_pad.h setPadLatencyMark
        if (s_lat && GPR_U32(ctx, 4) == 0u)
        {
            // (The state the read takes: of port 0's two buffers the one with the higher count, the right stick's x.)
            const uint32_t c0 = Ps2FastRead32(rdram, kPadEdgeBase + 0x7Cu), c1 = Ps2FastRead32(rdram, kPadEdgeBase + 0x80u + 0x7Cu);
            const uint8_t rx = rdram[((c1 > c0 ? kPadEdgeBase + 0x80u : kPadEdgeBase) + 0x1Eu) & PS2_RAM_MASK];
            static uint8_t s_last = 0;
            static double s_sum = 0.0, s_max = 0.0;
            static uint32_t s_n = 0;
            if (rx != s_last)
            {
                s_last = rx;
                if (const int64_t due = ps2x::iop::padLatencyMark(rx))
                {
                    const double ms = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() - due) / 1e6;
                    s_sum += ms;
                    s_max = std::max(s_max, ms);
                    if (++s_n % 100u == 0u)
                    {
                        std::fprintf(stderr, "[pad lat] %u changes: the input was %.1f ms old on average when the game read it, %.1f at most\n", s_n, s_sum / 100.0, s_max);
                        s_sum = s_max = 0.0;
                    }
                }
            }
        }
        return true;
    }
    case 0x1D1BFCu: // addiu v1,v1,-1
    case 0x370F48u: // addiu v1,v1,-1
        if (legendiaFps60())
            SET_GPR_U32(ctx, 3, GPR_U32(ctx, 3) + 1u - s_ticks);
        return true;
    case 0x169924u: // lw v1,-0x79B0(gp): the count, compared with 1 to stop
    case 0x169960u: // lw v0,-0x79B0(gp): the count, less 1 if it is not 0
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, address == 0x169924u ? 3 : 2, 0u);
        return true;
    // A battle character's controller (FUN_002A0A60 from FUN_00367620, the only call; the player's is FUN_0037BC00,
    // the others' FUN_002A4110): it turns the pad or the behaviour tree into the buttons of this frame through a queue
    // of commands (FUN_002D19C0), each playing a key string like "Xe1*1" (FUN_002D2910). The times in the strings
    // follow the frame's length, but every step of the chain (a new command, the string's end, the next command)
    // takes one frame whatever its length, and the tree's waits lose a whole frame per call ((int)(n - step)). So at
    // 120 a pressed arte's queue was through after 5 vblanks instead of 7 or 8, and since the arte is queued again
    // when the queue is empty and the button is still down (FUN_0037C3C0 tests the held bits), one press of normal
    // length gave two artes (the user, 2026-12-14); the others' key strings repeated a third faster (three presses
    // of an arte where 30 fps gives two). The controller runs on the frames with a 30 Hz tick only, with the tick's
    // whole step; the frames between repeat its buttons. It sees the presses of every frame since its last run, and
    // the character's events (kBattleEvents) likewise: a hit's flag lasts one frame, so at 120 three hits of four went
    // unseen, and an enemy that breaks off its wait when it is hit stood through it (the wait, FUN_002CDF20, broken
    // off 66 times at 30 fps and once at 120 over the same three runs of a boss battle).
    case 0x802A0A60u: // function hook: FUN_002A0A60(control, ?, character, out)
    {
        static const bool s_off = std::getenv("PS2X_FPS60_NO_CONTROL_GATE") != nullptr; // debug: every frame as before
        // Debug: PS2X_FPS60_CONTROL_GATE_FROM=<vblank> runs it on every frame up to there (a recording made before
        // the gate then reaches the same state).
        static const char *const s_fromText = std::getenv("PS2X_FPS60_CONTROL_GATE_FROM");
        static const uint64_t s_from = s_fromText ? std::strtoull(s_fromText, nullptr, 10) : 0u;
        if (!legendiaFps60() || s_off || GPR_U32(ctx, 31) != 0x367724u ||
            g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) < s_from)
            return true;
        if (s_controlEdgeFrame != s_frameSerial)
        {
            if (s_controlGivenFrame != 0u && s_controlGivenFrame != s_frameSerial)
            {
                std::memset(s_controlPressed, 0, sizeof(s_controlPressed));
                s_controlGivenFrame = 0u;
            }
            s_controlEdgeFrame = s_frameSerial;
            for (uint32_t port = 0; port < 2u; ++port)
                for (uint32_t w = 0; w < 4u; ++w)
                {
                    s_controlFrame[port][w] =
                        Ps2FastRead32(rdram, kPadEdgeBase + port * kPadPortStride + kPadEdgeOffset + 4u * w);
                    s_controlPressed[port][w] |= s_controlFrame[port][w];
                }
        }
        const uint32_t character = GPR_U32(ctx, 6), out = GPR_U32(ctx, 7);
        const auto it = s_battleControl.find(character);
        const bool follows = it != s_battleControl.end() && it->second.frame + 1u == s_frameSerial;
        uint8_t events[3];
        for (uint32_t i = 0; i < 3u; ++i)
        {
            s_controlEvents[i] = Ps2FastRead8(rdram, character + kBattleEvents[i]);
            events[i] = s_controlEvents[i] | (follows ? it->second.events[i] : 0u);
        }
        if (s_ticks == 0u && follows)
        {
            std::memcpy(it->second.events, events, sizeof(events));
            it->second.frame = s_frameSerial;
            Ps2FastWrite32(rdram, out, it->second.buttons);
            Ps2FastWrite32(rdram, out + 4u, it->second.slot);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }
        if (s_ticks != 0u && s_step < 1.0f)
            ctx->f[12] = ctx->f[12] / s_step * static_cast<float>(s_ticks);
        for (uint32_t i = 0; i < 3u; ++i)
            Ps2FastWrite8(rdram, character + kBattleEvents[i], events[i]);
        s_controlGivenFrame = s_frameSerial;
        s_controlSwapped = true;
        for (uint32_t port = 0; port < 2u; ++port)
            for (uint32_t w = 0; w < 4u; ++w)
                Ps2FastWrite32(rdram, kPadEdgeBase + port * kPadPortStride + kPadEdgeOffset + 4u * w,
                               s_controlPressed[port][w]);
        return true;
    }
    case 0x367724u: // after the call: lbu v0,0x1237(s3); the character is in s3, the output at sp+0x68
    {
        if (s_controlSwapped)
        {
            s_controlSwapped = false;
            for (uint32_t port = 0; port < 2u; ++port)
                for (uint32_t w = 0; w < 4u; ++w)
                    Ps2FastWrite32(rdram, kPadEdgeBase + port * kPadPortStride + kPadEdgeOffset + 4u * w,
                                   s_controlFrame[port][w]);
            for (uint32_t i = 0; i < 3u; ++i)
                Ps2FastWrite8(rdram, GPR_U32(ctx, 19) + kBattleEvents[i], s_controlEvents[i]);
            BattleControl &c = s_battleControl[GPR_U32(ctx, 19)];
            std::memset(c.events, 0, sizeof(c.events));
            c.frame = s_frameSerial;
            c.buttons = Ps2FastRead32(rdram, GPR_U32(ctx, 29) + 0x68u);
            c.slot = Ps2FastRead32(rdram, GPR_U32(ctx, 29) + 0x6Cu);
            if (s_battleControl.size() > 64u) // characters of battles long over
                for (auto e = s_battleControl.begin(); e != s_battleControl.end();)
                    e = (e->second.frame + 1u < s_frameSerial) ? s_battleControl.erase(e) : std::next(e);
        }
        return true;
    }
    // The input record of a character (FUN_00331440 from FUN_00367620, the only call): the frames since the input
    // changed (+0x25) and each button's held frames (+0x27..+0x37), both capped at 255, count one per frame: at 60
    // fps the windows the battle measures with them (presses within 8 frames, charges, combo timing) were half as
    // long. Saved at the entry; after the call, without a tick, a count that only went up by one goes back.
    case 0x331440u:
    {
        s_inputRec = GPR_U32(ctx, 4);
        for (uint32_t i = 0; i < 19u; ++i)
            s_inputSaved[i] = Ps2FastRead8(rdram, s_inputRec + 0x25u + i);
        return true;
    }
    case 0x36774Cu:
    {
        // Debug: PS2X_INPUT_LOG=1 prints a character's record after the call when a button is down or an edge is set.
        static const bool s_log = std::getenv("PS2X_INPUT_LOG") != nullptr;
        if (s_log && s_inputRec != 0u)
        {
            const uint32_t r = s_inputRec;
            if (Ps2FastRead32(rdram, r + 8u) | Ps2FastRead32(rdram, r + 0xCu) | Ps2FastRead32(rdram, r + 0x1Cu) | Ps2FastRead32(rdram, r + 0x20u))
                std::fprintf(stderr, "[input] v%llu rec %08x ticks %u now %05x pressed %05x released %05x twice %05x +1c %05x +20 %05x flag %u\n",
                             static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)), r, s_ticks,
                             Ps2FastRead32(rdram, r + 8u), Ps2FastRead32(rdram, r + 0x10u), Ps2FastRead32(rdram, r + 0x14u),
                             Ps2FastRead32(rdram, r + 0x18u), Ps2FastRead32(rdram, r + 0x1Cu), Ps2FastRead32(rdram, r + 0x20u),
                             Ps2FastRead8(rdram, r + 0x26u));
        }
    }
        if (legendiaFps60() && s_ticks == 0u && s_inputRec != 0u)
            for (uint32_t i = 0; i < 19u; ++i)
            {
                if (i == 1u)
                    continue; // +0x26 is a flag, not a count
                const uint8_t now = Ps2FastRead8(rdram, s_inputRec + 0x25u + i);
                if (now == static_cast<uint8_t>(s_inputSaved[i] + 1u))
                    Ps2FastWrite8(rdram, s_inputRec + 0x25u + i, s_inputSaved[i]);
            }
        s_inputRec = 0u;
        return true;
    case 0x1E83A0u: // mfhi v0 (rand() % +0x92; 0 = advance): no roll without a tick
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, 2, 1u);
        return true;
    case 0x1E8690u: // lwc1 f1,0x6C / 0x70 / 0x3C / 0xF4: the fade deltas
    case 0x1E86A0u:
    case 0x1E86D8u:
    case 0x1E876Cu:
        if (legendiaFps60())
            ctx->f[1] = FPU_MUL_S(ctx->f[1], s_step);
        return true;
    case 0x2FD8F0u: // FUN_002FD8D0 (menu): a frame count at +0xB0, restarting at +0xB4 (an animation cycle)
        tickCounter(ctx, 2);
        return true;
    case 0x36512Cu: // FUN_00365040 (menu): lui v1,0x4170 (15.0) added to +0x78 every frame
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x41700000u);
        return true;
    // FUN_00204240, the boot logos (namco, Matrix, Sofdec), a coroutine where each yield (FUN_0015231C) is a frame:
    // fade in and out by 0.04 per yield (lui/ori v1,0x3D23D70A) and a wait of 90 yields (s0, skippable by a button).
    case 0x204344u:
    case 0x204550u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3D23D70Au);
        return true;
    // FUN_00204ED0, the title screen's update (called once a frame from the title's loops in FUN_002055B0): the logo
    // and "PRESS START BUTTON" fade in by 0.05 a frame (+0x4, state 0), the glow behind the row then pulses with a
    // phase (+0x8, state 1) that advances by pi/32 a frame and wraps at 2 pi (64 frames, 2.13 s), and both fade out
    // by 0.04 a frame (state 2). At 60 the glow pulsed twice as fast and at 120 four times (the user, 2026-12-13).
    case 0x204F14u: // ori v1,v0,0xCCCD
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3D4CCCCDu);
        return true;
    case 0x204F80u: // ori v1,v0,0xFDB
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3DC90FDBu);
        return true;
    case 0x2050C4u: // ori v0,v0,0xD70A
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x3D23D70Au);
        return true;
    // FUN_00228820, the screen fade of the field and the event scenes (the fade out and in at an area change, called
    // once a frame from FUN_00167600, FUN_00207C30, FUN_00207DE0 and FUN_0020CF20): the alpha byte +0xB moves by the
    // signed speed +0xC every frame (24 of 255 at an area change: 11 frames, 0.37 s) until it reaches 255 or 0.
    // Unscaled it took 11 frames at any rate: half the time at 60 and a quarter at 120 (the user, compared with
    // PCSX2, 2026-12-13). The speed the code adds (v1, after lbu v0 at 0x22884C) is the whole part of speed x step,
    // the fraction carried to the next frame per fade object.
    case 0x22884Cu:
        if (legendiaFps60())
        {
            struct FadeCarry { uint32_t obj; int32_t speed; float acc; };
            static FadeCarry s_fade[4] = {};
            static uint32_t s_fadeNext = 0;
            const uint32_t obj = GPR_U32(ctx, 16);
            const int32_t speed = GPR_S32(ctx, 3);
            if (speed != 0)
            {
                FadeCarry *c = nullptr;
                for (FadeCarry &e : s_fade)
                    if (e.obj == obj)
                        c = &e;
                if (!c)
                {
                    c = &s_fade[s_fadeNext++ & 3u];
                    *c = {obj, speed, 0.0f};
                }
                if (c->speed != speed)
                {
                    c->speed = speed;
                    c->acc = 0.0f;
                }
                c->acc += static_cast<float>(speed < 0 ? -speed : speed) * s_step;
                const int32_t whole = static_cast<int32_t>(c->acc);
                c->acc -= static_cast<float>(whole);
                SET_GPR_S32(ctx, 3, speed < 0 ? -whole : whole);
            }
        }
        return true;
    // FUN_00230D90, the sound update (once a frame): a fade time in milliseconds (+0x110 of each voice group) counts
    // down by 33.33 a frame (lui/ori v1,0x42055555), a frame of the original's 30. Scaled by the step.
    case 0x230FC8u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x42055555u);
        return true;
    // The rest of the sound's volume changes, in the same update:
    // - 0x230AA8: FUN_00231050(manager, 33.33), the music's fade back in after it was put aside (+0x2B4 ms left of +0x2B0).
    // - 0x230E28 (after lwc1 f2, 0x118(a1)): a change of volume over a time. FUN_00231C50 divides it over
    //   ms / 33.33 + 1 frames of the original's 30, and the update takes that share off every frame.
    case 0x230AA8u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 2, 0x42055555u);
        return true;
    case 0x230E28u:
        if (legendiaFps60())
            ctx->f[2] = FPU_MUL_S(ctx->f[2], s_step);
        return true;
    // The menus' windows and widgets (the class of FUN_00357DF0) fade in and out by a time left at +0x40 in
    // milliseconds, taken down by +0x48 (33.33) at every update FUN_00358100 (after lwc1 f0, 0x48(s0)). Most menus run
    // on tick frames only, where that is right; the title's menu runs on every frame, and its fade to black at New
    // Game took 14 frames whatever their length. By the 30 Hz ticks it is right in both. The same for a picture that
    // fades in over 300 ms, +33.0 a frame at +0x24 (0x30B2B8, after mtc1 v0, f0).
    case 0x358128u:
    case 0x30B2B8u:
        if (legendiaFps60())
            ctx->f[0] = FPU_MUL_S(ctx->f[0], static_cast<float>(s_ticks));
        return true;
    // The field's minimap and clock slide out of and into the picture when the button for them is pressed:
    // FUN_00295C10 / FUN_00214C30(object, a1 = 20 frames, x, y) set the frames left and the length (+0x24 and +0x26,
    // +0x2C and +0x2E), FUN_00294D90 / FUN_00214050 take one off per drawn frame and place it by (left / length)^2.
    // Only the ratio counts, so above 30 both are set in quarters of a 30 Hz frame and the count goes down by the
    // step: the original's time, with a new place in every drawn frame.
    case 0x295C10u: // (the functions' first instruction, lh t0, (a0))
    case 0x214C30u:
        if (legendiaFps60())
            SET_GPR_S32(ctx, 5, static_cast<int32_t>(GPR_U32(ctx, 5)) * 4);
        return true;
    case 0x294D9Cu: // lh v1, left(a0); addiu v1, v1, -1 follows
    case 0x21405Cu:
        if (legendiaFps60())
            SET_GPR_S32(ctx, 3, static_cast<int32_t>(GPR_U32(ctx, 3)) + 1 - static_cast<int32_t>(s_step * 4.0f + 0.5f));
        return true;
    // FUN_002854A0, the streamed sounds (voices), once a frame: 8 frames between the start of one and the next
    // (+0x1C, v0 = count - 1 here). By the 30 Hz ticks.
    case 0x2854D4u:
        if (legendiaFps60())
            SET_GPR_S32(ctx, 2, std::max(0, static_cast<int32_t>(GPR_U32(ctx, 2)) + 1 - static_cast<int32_t>(s_ticks)));
        return true;
    // Frame counts found by scripts/fps60/frame_counters.py in the user's recordings at 120 (2026-12-13), where they
    // stepped on every drawn frame. Each is counted down by 1 a frame (v0 just got count - 1) and now by the 30 Hz
    // ticks:
    // - FUN_00214A90 / FUN_00214B60 (the world map's state machine FUN_00214130) and FUN_002959D0 / FUN_00295AA0
    //   (the battle's FUN_00294E70): a tween in and out whose progress +0x30 / +0x28 is (length - left) / length,
    //   with the frames left at +0xC and the length at +0x8 (10 frames in the recording).
    // - FUN_00321970 (the menu code): a wait of 30 frames at +0x84.
    // - FUN_0020B840 (leaving the world map into a place): a wait of 30 frames at +0x8 while the screen fades to
    //   black (the fade itself follows time), counted down at two places. At 120 the place was loaded after a
    //   quarter of the fade: the picture cut to black and the clock stood alone for a frame (the user, rounds
    //   2026-12-14_171119 and _171227).
    case 0x20B960u:
    case 0x20B9C8u:
    case 0x214AD4u:
    case 0x214BA4u:
    case 0x295A14u:
    case 0x295AE4u:
    case 0x321E84u:
        if (legendiaFps60())
            SET_GPR_S32(ctx, 2, GPR_S32(ctx, 2) + 1 - static_cast<int32_t>(s_ticks));
        return true;
    case 0x2043F0u:
        tickCounter(ctx, 16);
        return true;
    // FUN_00152AA0, the pad's key repeat (once per frame for each port): a held button's count +0x128 (+1 per frame),
    // repeating from 11 counts on, at every odd count (and every 4th). The count advances by the 30 Hz ticks; on a
    // frame without one the repeat test sees 0 (lw a2 at 0x152B14: below 11, no repeat), or an odd count would repeat
    // on two frames.
    case 0x152B0Cu:
        tickCounter(ctx, 5);
        return true;
    case 0x152B14u:
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, 6, 0u);
        return true;
    // FUN_00280420, the choice box's cursor (a shop's Buy/Sell/Leave, the bakery's Bake/Instructions/Cancel, a
    // dialogue's choices), once per frame. A move slides the highlight bar to the next row in 3 frames (+0x3A bits 0-2,
    // -1 per frame), the frame after the slide ends the bar settles, and on the next one a held direction (s1 at
    // 0x280AE4: 0x10 up, 0x40 down) moves it again: a step every 5 frames. At 60 fps that was every 5 vblanks instead
    // of 10, the cursor ran through the rows at twice the speed (user's round 2026-12-11_212617, the bakery). The
    // slide, a delay at +0x3A bits 3-5 and the bird's bobbing phase (+0x44, 1/3 a frame) advance by the 30 Hz ticks,
    // and a move starts only on a frame with a tick, two ticks after the last slide ended, as at 30 fps.
    case 0x280474u: // addiu v1,v1,-1: the delay
        if (legendiaFps60())
            SET_GPR_U32(ctx, 3, GPR_U32(ctx, 3) + 1u - s_ticks);
        return true;
    case 0x2805B4u: // the slide: v1 = (+0x3A & ~7) | ((a0 - 1) & 7), stored next
        if (legendiaFps60())
        {
            if (s_ticks == 0u)
                SET_GPR_U32(ctx, 3, (GPR_U32(ctx, 3) & ~7u) | ((GPR_U32(ctx, 4) + 1u) & 7u));
            else if ((GPR_U32(ctx, 3) & 7u) == 0u)
            {
                s_choiceArrived = GPR_U32(ctx, 16);
                s_choiceArrivedTick = s_tickTotal;
            }
        }
        return true;
    case 0x280AE4u: // daddu s1,v0: the buttons held
        if (legendiaFps60() &&
            (s_ticks == 0u || (GPR_U32(ctx, 16) == s_choiceArrived && s_tickTotal - s_choiceArrivedTick < 2u)))
            SET_GPR_U32(ctx, 17, GPR_U32(ctx, 17) & ~0x50u);
        return true;
    case 0x2808F4u: // ori v1,v0,0xAAAB: the phase step 1/3
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3EAAAAABu);
        return true;
    // FUN_0027E6D0, the dialogue's update: the "next" mark under the text (the bird that bobs while the box waits
    // for a press, in skits too) moves by 3 * sin(phase) - 1.5; the phase +0x44 advances by 0.25 a frame (lui v1,0x3E80)
    // and wraps at 2 pi: a bob every 25 frames, 0.84 s. At 60 it bobbed twice as fast and at 120 four times (the user,
    // compared with PCSX2, 2026-12-13).
    case 0x27E920u:
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3E800000u);
        return true;
    // FUN_00285040 (the message box "Acquired Basket!", the object FUN_00284C70 builds for the field's event code
    // FUN_00220250 and FUN_0022C430) bobs its mark the same way (phase +0x20, +0.25 a call) and fades its window in
    // and out in its base class FUN_00283CB0, but it is called from the event code, which already runs on the 30 Hz
    // ticks (0x151E9C): its steps are right as they are. A hook here (0x2850F4, added by the pattern alone) scaled
    // the phase step once more, so the mark bobbed four times too slowly at 120 (measured in the user's round
    // 2026-12-14_133813: the phase advanced 4.69 in 150 vblanks, 18.75 at 30 fps); it is gone.
    // The same object is also made when a chest is opened ("Found 1 Syrup Bottle(s)!"), and there its update is
    // called on every frame: the mark bobbed four times too fast at 120 (the user, round 2026-12-14_172228). So the
    // steps follow the 30 Hz ticks whoever calls: on a frame without a tick the phase step is 0 and the time limit
    // (+0x24, -1 a call) is not counted; from the event code every call is on a tick and nothing changes.
    // PS2X_MSGBOX_LOG=1 (debug) prints each call's phase.
    case 0x2850F4u: // lui v1,0x3e80: the phase step 0.25
    {
        static const bool s_log = std::getenv("PS2X_MSGBOX_LOG") != nullptr;
        if (s_log)
        {
            float phase = 0.0f;
            const uint32_t bits = Ps2FastRead32(rdram, GPR_U32(ctx, 16) + 0x20u);
            std::memcpy(&phase, &bits, 4);
            std::fprintf(stderr, "[msgbox] v%llu phase %.2f ticks %u alpha %08x\n",
                         static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)),
                         phase, s_ticks, Ps2FastRead32(rdram, Ps2FastRead32(rdram, GPR_U32(ctx, 16)) + 0x5Cu));
        }
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, 3, 0u);
        return true;
    }
    case 0x285080u: // addiu v0,v0,-1: the time limit
        if (legendiaFps60())
            SET_GPR_U32(ctx, 2, GPR_U32(ctx, 2) + 1u - s_ticks);
        return true;
    // The boxes' base class FUN_00283CB0 fades the window in and out (states 1 and 3: +0xC steps left, the alpha
    // moved 1/(steps+1) of the way per call) and does nothing else: it runs on the frames with a tick only, for the
    // same reason (from the event code every call is on one). Only when called from the message box's update
    // (return address 0x285054): the other box classes call it on every frame too (the town round differed from its
    // first point with all of them gated), and their fades have not been measured against 30 fps.
    case 0x80283CB0u: // function hook: FUN_00283CB0(box)
        if (legendiaFps60() && s_ticks == 0u && GPR_U32(ctx, 31) == 0x285054u)
            ctx->pc = GPR_U32(ctx, 31);
        return true;
    // The ripple screen effect at a random encounter (FUN_00273900, drawn every frame with its progress +0x8828
    // from 0 to 1): the frozen field picture is drawn anew each frame with the ripples and the fade to white over
    // it, but while the progress is 0.3 .. 0.6 FUN_00274040 blurs the kept picture itself, once per frame: it is
    // halved in size, blurred twice with a one-texel offset, and blended back at half strength. Each pass also
    // pulls the texels beyond the half-size copy's right edge (black) one step in. At 30 fps that is 45 passes;
    // at 120 it was 180, and the black spread over the right half of the screen (the user, 2026-12-14; faintly at
    // 60). The blur pass runs on the frames with a 30 Hz tick only. PS2X_RIPPLE_LOG=1 (debug) prints each call.
    case 0x80274040u: // function hook: FUN_00274040(effect, strength)
    {
        static const bool s_log = std::getenv("PS2X_RIPPLE_LOG") != nullptr;
        if (s_log)
        {
            float progress = 0.0f;
            const uint32_t bits = Ps2FastRead32(rdram, GPR_U32(ctx, 4) + 0x8828u);
            std::memcpy(&progress, &bits, 4);
            std::fprintf(stderr, "[ripple] v%llu blur at progress %.4f ticks %u\n",
                         static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)),
                         progress, s_ticks);
        }
        if (legendiaFps60() && s_ticks == 0u)
            ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
    // The skit notice in the field's upper right (the place's name, "Skit!" and the face; object built by
    // FUN_00210D10): its update FUN_002111D0 counts calls: the fade in and out (+0xC steps left, the window's alpha
    // moved 1/(steps+1) of the way per call) and, while shown, a count at +0x28 that changes the face's picture
    // every fifth call (with a rand() at stage 3 to choose a blink). Called once per frame, so the face ran four
    // times as fast at 120 (the user, rounds 2026-12-14_164820 and _165010). The update runs on the frames with a
    // 30 Hz tick only, which also keeps the number of rand() calls per second what it is at 30.
    // PS2X_SKIT_LOG=1 (debug) prints each call.
    case 0x802111D0u: // function hook: FUN_002111D0(object)
    {
        static const bool s_log = std::getenv("PS2X_SKIT_LOG") != nullptr;
        if (s_log)
        {
            const uint32_t o = GPR_U32(ctx, 4);
            std::fprintf(stderr, "[skit] v%llu state %u count %u stage %u ticks %u ra %08x\n",
                         static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)),
                         Ps2FastRead32(rdram, o + 8u), Ps2FastRead32(rdram, o + 0x28u) & 0xFFFFu,
                         (Ps2FastRead32(rdram, o + 0x28u) >> 16) & 0xFFu, s_ticks, GPR_U32(ctx, 31));
        }
        if (legendiaFps60() && s_ticks == 0u)
            ctx->pc = GPR_U32(ctx, 31);
        return true;
    }
    // A duct on the world map (FUN_0020BA00, the teleport to another place): its states wait in frames: 30 while
    // the player turns to the duct, 15 (+0xC) before the player is drawn into it, 30 (+0x8) before the screen
    // fades to black, 30 more for the fade, then the move. At 120 the move came after a quarter of each: the new
    // place was shown, with the sky and the camera still on its way, before the screen had faded (the user, rounds
    // 2026-12-14_180852 at 120 and _180749 at 30). The five count-downs follow the 30 Hz ticks.
    case 0x20BB98u: // addiu v0,v0,-1 (+0xC)
    case 0x20BCE8u: // addiu v0,v0,-1 (+0x8, while a sound loads)
    case 0x20BC14u: // addiu v0,v1,-1 (+0x8; the branch tests v1, the count before)
    case 0x20BD14u: // addiu v0,v1,-1 (+0x8)
        if (legendiaFps60())
            SET_GPR_S32(ctx, 2, GPR_S32(ctx, 2) + 1 - static_cast<int32_t>(s_ticks));
        return true;
    case 0x20BBCCu: // addiu v1,v1,-1 (+0xC, the same wait entered from the state before)
        if (legendiaFps60())
            SET_GPR_S32(ctx, 3, GPR_S32(ctx, 3) + 1 - static_cast<int32_t>(s_ticks));
        return true;
    // The player drawn into the duct (FUN_0035BC60, state 1 at +0x44): a frame count n at +0x4C sets the model's
    // scale (the object at +0x5C: x and z 1 - 0.0016 (n-1)^2, y 1 + 0.004 (n-1)^2), starts an effect at n = 13 and
    // hides the model at n = 38. The count follows the 30 Hz ticks: on a frame without one the function does not
    // run, and the scale is set here from the count plus the part of a tick that has passed, so the squeeze moves
    // on every frame at 60 and 120.
    case 0x8035BC60u: // function hook: FUN_0035BC60(action)
        if (legendiaFps60() && s_ticks == 0u)
        {
            const uint32_t action = GPR_U32(ctx, 4);
            if (Ps2FastRead32(rdram, action + 0x44u) == 1u)
            {
                const int32_t count = static_cast<int32_t>(Ps2FastRead32(rdram, action + 0x4Cu));
                const uint32_t model = Ps2FastRead32(rdram, action + 0x5Cu);
                if (count >= 2 && count < 0x26 && model != 0u)
                {
                    const float n = static_cast<float>(count - 1) + s_tickAccum;
                    const float xz = std::max(1.0f - n * n * 0.0016f, 0.0001f);
                    const float y = n * n * 0.004f + 1.0f;
                    std::memcpy(rdram + ((model + 0x20u) & PS2_RAM_MASK), &xz, 4);
                    std::memcpy(rdram + ((model + 0x24u) & PS2_RAM_MASK), &y, 4);
                    std::memcpy(rdram + ((model + 0x28u) & PS2_RAM_MASK), &xz, 4);
                }
                SET_GPR_U32(ctx, 2, 0u);
                ctx->pc = GPR_U32(ctx, 31);
            }
        }
        return true;
    // A block pulled or pushed in a puzzle booth (FUN_001CE400, run while the player holds a block): a move sends
    // the player and the block along a path of 16 frames (FUN_0016C4F0 with 1/16, which follows time) and counts
    // 16 frames at +0x4C; when the count ends, the block is put on the nearest square of the grid. At 120 the count
    // ended with the block a quarter of the way, and it was put back on the square it came from: the blocks could
    // not be moved (the user, rounds 2026-12-14_185822 at 120 and _185614 at 30). The count follows the 30 Hz
    // ticks; the step at count 14 (FUN_001EF350, FUN_001EF7E0) is taken on the tick's frame only.
    case 0x1CE528u: // addiu v0,v0,-1
        if (legendiaFps60())
            SET_GPR_S32(ctx, 2, GPR_S32(ctx, 2) + 1 - static_cast<int32_t>(s_ticks));
        return true;
    case 0x1CE80Cu: // addiu v0,zero,0xe: compared with the count next
        if (legendiaFps60() && s_ticks == 0u)
            SET_GPR_U32(ctx, 2, 0x7FFFu);
        return true;
    case 0x20D164u: // FUN_0020CF20: a frame count at +0x88
        tickCounter(ctx, 3);
        return true;
    case 0x1B772Cu: // FUN_001B7688: the run count of a callback list (0x3B7330 + 4 * list, also script variables). The
                    // vblank lists (0-4) already run per vblank; list 5 runs once per game frame (FUN_0019A080)
        if (GPR_U32(ctx, 4) == 0x3B7344u)
            tickCounter(ctx, 3);
        return true;
    case 0x2412B8u: // FUN_00241080: a countdown at +0x24 (-1 per frame; at 0 a random roll, rand() % 100)
        if (legendiaFps60())
            SET_GPR_U32(ctx, 2, GPR_U32(ctx, 2) + 1u - s_ticks);
        return true;
    case 0x20D1F4u: // FUN_0020CF20: lui v1,0x3F80 (1.0) added to a time in frames at +0x11C
        if (legendiaFps60())
            scaleStepConstant(ctx, 3, 0x3F800000u);
        return true;
    // Coroutine frame loops: scripts and sequences run as coroutines that end each game frame with a yield
    // (FUN_0015231C) and count the frames they wait with +1 per yield. At 60 fps those waits took half the time:
    // the town square's song (Bantam Bouncers) is timed with the script's "wait N frames" (FUN_001D91F0, command 0),
    // its lyric boxes changed twice as fast and the scene ended 11 s before the song (user's round 2026-12-04_071617).
    // Each count below advances by the 30 Hz ticks instead (found by scripts/fps60 frame dumps, then every loop
    // around the yield in the executable with a +1/-1 frame count; the condition-only waits need nothing).
    case 0x1D94D8u: // FUN_001D91F0 (script wait), command 0: wait s0 frames, s2 the count
    case 0x1D9654u: // the same in its second form (s1 against s0)
        tickCounter(ctx, address == 0x1D94D8u ? 18 : 17);
        return true;
    case 0x1DAAB8u: // a script fade (FUN_00218C60 with the alpha each frame): add.s f22,f22,f21, the alpha step per
                    // frame, now per 30 Hz tick (the scripts run on tick frames, see 0x151E9C); its frame count below
        if (legendiaFps60())
            ctx->f[22] = FPU_ADD_S(FPU_SUB_S(ctx->f[22], ctx->f[21]), FPU_MUL_S(ctx->f[21], static_cast<float>(s_ticks)));
        return true;
    case 0x1DAAE8u:
        tickCounter(ctx, 17);
        return true;
    case 0x205584u: // sequences that run the scene controller (update and draw) for a number of frames: 25, 20
    case 0x205D6Cu:
    case 0x21DC68u: // waits of 6 to 45 frames that a button can cut short
    case 0x21E1B4u:
    case 0x21EDF4u:
    case 0x21EF3Cu:
    case 0x21EFE8u: // a 30-frame fade (value from the count)
    case 0x2208E4u: // a 900-frame wait (button skips)
    case 0x22C99Cu: // 40 frames of the controller (its step, 0x22C908, is scaled)
    case 0x233840u: // retries, at most 4 frames, while a resource is busy
    case 0x233DD0u:
    case 0x234078u:
        tickCounter(ctx, 16);
        return true;
    case 0x211DECu: // a 10-frame fade in (0.1 x count)
    case 0x21D6ECu: // waits of 15 frames that a button can cut short
    case 0x21D820u:
    case 0x21D958u:
        tickCounter(ctx, 18);
        return true;
    case 0x21DF08u: // a 6-frame wait
        tickCounter(ctx, 19);
        return true;
    case 0x205800u: // a wait of at most 901 frames (a button ends it)
    case 0x205A50u: // frame counts in delay slots of the yield (a call after 21 frames)
    case 0x205A64u:
    case 0x21DAECu: // a 2-frame step of a sequence
        tickCounter(ctx, 20);
        return true;
    case 0x2122D4u: // a 10-frame fade out, counting down (-1 per frame)
        if (legendiaFps60())
            SET_GPR_U32(ctx, 16, GPR_U32(ctx, 16) + 1u - s_ticks);
        return true;
    // The coroutine runner FUN_00151E90(group): every frame it resumes the coroutines of a group until they yield
    // (FUN_0015231C). Group 6 holds the event scripts: the event VM (0x16CE80) and its commands (FUN_001D91F0 and
    // the rest). A script takes at least one frame per command that waits on something, and many commands follow one
    // another a frame apart: at 60 fps those ran twice as fast, and the town square's lyric boxes drifted ahead of the
    // song by ~3.7 % (~110 vblanks over 45 s) after the frame counts were fixed. The scripts were written for 30 Hz
    // frames, so group 6 now runs on frames with a tick only (move s1,a0: s1 is the group the loop runs; 0xFF runs
    // none). Counts in there advance by s_ticks (1 on those frames), so the hooks above stay right.
    case 0x151E9Cu:
        if (GPR_U32(ctx, 4) == 6u)
        {
            static const bool s_noGate = std::getenv("PS2X_FPS60_NO_SCRIPT_GATE") != nullptr; // debug
            const bool gated = legendiaFps60() && s_ticks == 0u && !s_noGate;
            // A coroutine of group 6 that froze the screen on its last run continues on the next frame, tick or not
            // (s_coContinue, see 0x1C0B0C): the others are moved out of group 6 for this run (+0x1F1 = 0xFE, back to
            // 6 at the exit; resume point at +0x1B4, the list at $gp-0x7A5C, next at +0x1FC). PS2X_FPS60_COFREE=
            // <hex>-<hex>,... also frees the coroutines whose resume point is in those ranges (debug).
            std::vector<uint32_t> cont;
            if (s_scriptGroupDepth == 0)
                cont.swap(s_coContinue);
            static const std::vector<std::pair<uint32_t, uint32_t>> s_coFree = []()
            {
                std::vector<std::pair<uint32_t, uint32_t>> out;
                if (const char *v = std::getenv("PS2X_FPS60_COFREE"))
                    for (const char *p = v; *p;)
                    {
                        char *end = nullptr;
                        const uint32_t lo = static_cast<uint32_t>(std::strtoul(p, &end, 16));
                        uint32_t hi = lo;
                        if (*end == '-')
                            hi = static_cast<uint32_t>(std::strtoul(end + 1, &end, 16));
                        out.emplace_back(lo, hi);
                        if (*end != ',')
                            break;
                        p = end + 1;
                    }
                return out;
            }();
            // Debug PS2X_FPS60_COLOG=<from>,<to> (vblank): the coroutines at each run of group 6 (group, resume point).
            static const std::pair<uint64_t, uint64_t> s_colog = []() { unsigned long long a = 0, c = 0; if (const char *v = std::getenv("PS2X_FPS60_COLOG")) std::sscanf(v, "%llu,%llu", &a, &c); return std::pair<uint64_t, uint64_t>{a, c}; }();
            if (s_colog.second && s_scriptGroupDepth == 0)
            {
                extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                if (vb >= s_colog.first && vb <= s_colog.second)
                {
                    std::string line;
                    char buf[64];
                    const uint32_t head = Ps2FastRead32(rdram, GPR_U32(ctx, 28) - 0x7A5Cu);
                    for (uint32_t co = head, guard = 0; co && guard < 1024u; ++guard, co = Ps2FastRead32(rdram, co + 0x1FCu))
                    {
                        std::snprintf(buf, sizeof(buf), " %x:g%x:%x", co, (Ps2FastRead32(rdram, co + 0x1F0u) >> 8) & 0xFFu, Ps2FastRead32(rdram, co + 0x1B4u));
                        line += buf;
                    }
                    std::fprintf(stderr, "[colog] vb=%llu gated=%d%s\n", static_cast<unsigned long long>(vb), gated ? 1 : 0, line.c_str());
                }
            }
            if (!gated && s_scriptGroupDepth == 0)
                s_animDoneSeen.clear(); // the scripts see the bits as they are now (0x1BC074)
            if (gated)
            {
                const auto isFree = [&](uint32_t co)
                {
                    if (std::find(cont.begin(), cont.end(), co) != cont.end())
                        return true;
                    const uint32_t pc = Ps2FastRead32(rdram, co + 0x1B4u);
                    for (const auto &r : s_coFree)
                        if (pc >= r.first && pc <= r.second)
                            return true;
                    return false;
                };
                const uint32_t head = Ps2FastRead32(rdram, GPR_U32(ctx, 28) - 0x7A5Cu);
                bool anyFree = false;
                for (uint32_t co = head, guard = 0; co && guard < 1024u && !anyFree; ++guard, co = Ps2FastRead32(rdram, co + 0x1FCu))
                    anyFree = ((Ps2FastRead32(rdram, co + 0x1F0u) >> 8) & 0xFFu) == 6u && isFree(co);
                if (anyFree && s_scriptGroupDepth == 0)
                {
                    for (uint32_t co = head, guard = 0; co && guard < 1024u; ++guard, co = Ps2FastRead32(rdram, co + 0x1FCu))
                    {
                        const uint32_t w = Ps2FastRead32(rdram, co + 0x1F0u);
                        if (((w >> 8) & 0xFFu) == 6u && !isFree(co))
                        {
                            Ps2FastWrite32(rdram, co + 0x1F0u, (w & ~0xFF00u) | 0xFE00u);
                            s_coHeld.push_back(co);
                        }
                    }
                }
                else
                    SET_GPR_U32(ctx, 17, 0xFFu);
            }
            static const bool s_noPadEdges = std::getenv("PS2X_FPS60_NO_PAD_EDGES") != nullptr; // debug
            if (legendiaFps60() && s_scriptGroupDepth == 0 && !s_noPadEdges)
            {
                for (uint32_t port = 0; port < 2u; ++port)
                    for (uint32_t w = 0; w < 4u; ++w)
                    {
                        const uint32_t addr = kPadEdgeBase + port * kPadPortStride + kPadEdgeOffset + 4u * w;
                        s_padEdgesFrame[port][w] = Ps2FastRead32(rdram, addr);
                        s_padEdgesPending[port][w] |= s_padEdgesFrame[port][w];
                        if (!gated)
                        {
                            s_padEdgesGiven[port][w] = s_padEdgesPending[port][w];
                            Ps2FastWrite32(rdram, addr, s_padEdgesPending[port][w]);
                            s_padEdgesPending[port][w] = 0u;
                        }
                    }
                s_padEdgesSwapped = !gated;
            }
            ++s_scriptGroupDepth;
        }
        return true;
    // FUN_001C0B00(1) freezes the screen ($gp-0x7930 = 1; the frame end FUN_00139310 then leaves the buffers as they
    // are) for a command that goes on drawing from that frame on the next one. The battle start commands FUN_001DA2D0
    // and FUN_001DA510 freeze, yield once and on the next frame set up the transition (FUN_002E5A90: the white flash
    // and the stars over the last image of the field, drawn from the frozen buffers). With group 6 only on frames with
    // a tick, that next run came a frame later, and on the frame between the field drew one more image over the
    // frozen buffers (the scene's frame end copies 224 -> 0 -> 336): the transition then drew from those, and its
    // feedback (224 -> 0 -> 336 -> 224) kept stale tiles at the top over a green and brown pattern (fbp 112 read as
    // 8-bit) instead of the stars (the intro's battle on the boat, 2026-12-10). At 30 fps the command always goes on
    // the very next frame; here the coroutine that froze goes on the next frame too (s_coContinue, 0x151E9C), the
    // rest of group 6 keeps the 30 Hz ticks. The runner keeps the running coroutine at 0x48F590 + 0x1D0 x depth
    // ($gp-0x7A50) + 0x1C0. After daddu s0,a0 (a0 = 1: freeze).
    case 0x1BC074u: // FUN_001BA5A0 (field character update), after its animation step: v0 = the character's state
        // (s3+4). Bit 3 of +0x24 is set by the step for the update in which the animation reached its end, and only for
        // that one (FUN_001CD7C0's result, 0x1BC03C). The scripts wait for it (FUN_001BD780, e.g. the event at
        // 0x1D946C: Senel on the cliff waits for Will's animation). They run on the 30 Hz ticks only, so at 60 a bit set
        // by the half step between two ticks was cleared by the next before any script saw it, and every 96 vblanks
        // fell on the same parity: the scene stood still. The bit the scripts see is now the OR over the steps since
        // they last ran (cleared at 0x151E9C), the same as the one full step at 30.
        if (legendiaFps60())
        {
            const uint32_t st = GPR_U32(ctx, 2);
            const uint32_t w = Ps2FastRead32(rdram, st + 0x24u);
            const auto it = std::find(s_animDoneSeen.begin(), s_animDoneSeen.end(), st);
            if (w & 8u)
            {
                if (it == s_animDoneSeen.end())
                    s_animDoneSeen.push_back(st);
            }
            else if (it != s_animDoneSeen.end())
                Ps2FastWrite32(rdram, st + 0x24u, w | 8u);
        }
        return true;
    case 0x1C0B0Cu:
        static const bool s_off = std::getenv("PS2X_FPS60_NO_FREEZE_CONTINUE") != nullptr; // debug: the gate as before
        if (legendiaFps60() && s_scriptGroupDepth > 0 && GPR_U32(ctx, 4) != 0u && !s_off)
        {
            const uint32_t depth = Ps2FastRead32(rdram, GPR_U32(ctx, 28) - 0x7A50u);
            const uint32_t co = Ps2FastRead32(rdram, 0x48F590u + 0x1D0u * depth + 0x1C0u);
            if (co && std::find(s_coContinue.begin(), s_coContinue.end(), co) == s_coContinue.end())
                s_coContinue.push_back(co);
        }
        return true;
    case 0x151F04u: // the runner's exit (the group is still in s1)
        if (GPR_U32(ctx, 17) == 6u || GPR_U32(ctx, 17) == 0xFFu)
        {
            --s_scriptGroupDepth;
            if (s_scriptGroupDepth == 0)
            {
                for (const uint32_t co : s_coHeld) // back in group 6
                {
                    const uint32_t w = Ps2FastRead32(rdram, co + 0x1F0u);
                    if (((w >> 8) & 0xFFu) == 0xFEu)
                        Ps2FastWrite32(rdram, co + 0x1F0u, (w & ~0xFF00u) | 0x0600u);
                }
                s_coHeld.clear();
            }
            // Back to this frame's edges, without any the scripts cleared.
            if (s_scriptGroupDepth == 0 && s_padEdgesSwapped)
            {
                s_padEdgesSwapped = false;
                for (uint32_t port = 0; port < 2u; ++port)
                    for (uint32_t w = 0; w < 4u; ++w)
                    {
                        const uint32_t addr = kPadEdgeBase + port * kPadPortStride + kPadEdgeOffset + 4u * w;
                        const uint32_t now = Ps2FastRead32(rdram, addr);
                        Ps2FastWrite32(rdram, addr, s_padEdgesFrame[port][w] & (now | ~s_padEdgesGiven[port][w]));
                    }
            }
        }
        return true;
    // FUN_001BA5A0 (event characters): the idle time at +0x26 (+1 per frame while standing; at 901 frames, 30 s,
    // the character does its idle motion). In ticks, so 30 s at 60 fps too.
    case 0x1BB150u:
        tickCounter(ctx, 2);
        return true;
    default:
        return false;
    }
}
