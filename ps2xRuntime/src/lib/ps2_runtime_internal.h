// [legendia] What the files PS2Runtime is written in share (the list stands at the top of ps2_runtime.cpp): the
// declarations of things defined in one of them or elsewhere, the frame and window sizes, the guest heap's limits.
#pragma once

#include <atomic>
#include <cstdint>

extern std::atomic<uint64_t> g_legendiaPresentedFrames; // ps2_runtime.cpp
extern uint8_t *g_legendiaRdramForDebug;                // ps2_runtime_setup.cpp
namespace texrep { void noteDiscRead(unsigned lsn, unsigned sectors); } // [legendia] gs/pc/texpack/preload.h
uint32_t legendiaVu1StatusObservableMask(); // [legendia] vu/ps2_vu1_compiled.cpp

namespace ps2_stubs
{
    void resetSifState();
}

static constexpr int FB_WIDTH = 640;
static constexpr int FB_HEIGHT = 512;
static constexpr int DEFAULT_DISPLAY_HEIGHT = 448;
static constexpr uint32_t DEFAULT_FB_SIZE = FB_WIDTH * FB_HEIGHT * 4;
static constexpr uint32_t DEFAULT_FB_ADDR = (PS2_RAM_SIZE - DEFAULT_FB_SIZE - 0x10000u);
#if defined(PLATFORM_VITA)
static constexpr int HOST_WINDOW_WIDTH = 960;
static constexpr int HOST_WINDOW_HEIGHT = 544;
#else
static constexpr int HOST_WINDOW_WIDTH = FB_WIDTH;
static constexpr int HOST_WINDOW_HEIGHT = DEFAULT_DISPLAY_HEIGHT;
#endif

namespace
{
    constexpr uint32_t kGuestHeapDefaultBase = 0x00100000u;
    constexpr uint32_t kGuestHeapDefaultAlignment = 16u;
    constexpr uint32_t kGuestHeapSafetyPad = 0x1000u;
    constexpr uint32_t kGuestHeapHardLimit = 0x01F00000u;
}
