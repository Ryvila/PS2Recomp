// [legendia] PS2Runtime: loads and stores by guest address for the code that does not go straight to RAM, and a GIF
// chain kicked by a register write. Moved out of ps2_runtime.cpp unchanged.

#include "ps2_runtime.h"
#include "runtime/ps2_vu1.h"
#include "vu/ps2_vu1_detail.h"
#include <atomic>
extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug; // [legendia] EeScheduler.cpp
#include <cfenv>
#include <xmmintrin.h>
#include "ps2_log.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_cpu_backend.h"
#if PS2X_HAS_PARALLEL_GS
#include "runtime/gs/gs_parallel_backend.h"
#endif
#if PS2X_HOST_SDL3
#include "runtime/host/host_sdl3.h"
#endif
#include "runtime/ee_scheduler.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "ThreadNaming.h"
#include "Kernel/Stubs/Audio.h"
#include "Kernel/Stubs/GS.h"
#include "Kernel/Stubs/MPEG.h"
#include "ps2_host_backend.h"
#include "rlgl.h" // [legendia] screenshot capture
#include "ps2x/iop/host_pad.h"
#include "ps2x/iop/host_clock.h"
#include "ps2_iop_host.h"
#include "ps2_audio_stream.h"
#include "ps2x/iop/iop_subsystem.h"

#include <iostream>
#include <stdexcept>
#include <fstream>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <immintrin.h>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include "ps2_runtime_internal.h"

uint8_t PS2Runtime::Load8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read8(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint16_t PS2Runtime::Load16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read16(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint32_t PS2Runtime::Load32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        uint32_t value = m_memory.read32(vaddr);
        {
            // [legendia] The frame clock (legendia/fps60.cpp): in the frame end's wait VBLANK_START reads as "a
            // frame tick has passed since the wait began". Only for the wait loops' own reads (the lw of sceGsSyncV's
            // two loops, FUN_00114B70 at 0x114BB0 and FUN_00114C00 at 0x114C50): an interrupt handler or another
            // thread that runs during the wait reads the register as it is.
            extern bool g_legendiaFrameWait;
            extern uint64_t g_legendiaFrameTicks, g_legendiaFrameWaitFrom;
            if (g_legendiaFrameWait && (vaddr & 0x1FFFFFFFu) == 0x1000F000u && (ctx->pc == 0x114BB0u || ctx->pc == 0x114C50u))
                value = (value & ~4u) | (g_legendiaFrameTicks > g_legendiaFrameWaitFrom ? 4u : 0u);
        }
        // [legendia] INTC_STAT spin detection, as PCSX2's default speedhack (Speedhacks.IntcStat): a loop that only
        // polls INTC_STAT (e.g. sceGsSyncV at 0x114C00 waiting for VBLANK_START) sees nothing change until the next
        // scheduled event, so its EE time jumps there instead of spinning. The loop's observable behaviour is the
        // same; it just costs the host one read per event instead of one per few guest cycles.
        if ((vaddr & 0x1FFFFFFFu) == 0x1000F000u && m_eeScheduler)
        {
            constexpr uint64_t kSpinWindowCycles = 256u;
            const uint64_t now = m_eeScheduler->guestCycle() + m_eeBlockCycles;
            if (ctx->pc == m_intcSpinPc && value == m_intcSpinValue && now - m_intcSpinCycle <= kSpinWindowCycles)
            {
                m_eeBlockCycles += m_eeScheduler->rawCyclesToNextDeadline(m_eeBlockCycles);
            }
            m_intcSpinPc = ctx->pc;
            m_intcSpinValue = value;
            m_intcSpinCycle = m_eeScheduler->guestCycle() + m_eeBlockCycles;
        }
        return value;
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint64_t PS2Runtime::Load64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read64(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

__m128i PS2Runtime::Load128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read128(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return _mm_setzero_si128();
    }
}

void PS2Runtime::Store8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint8_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 1u, value, 0u, "WRITE8", ctx);
    try
    {
        m_memory.write8(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint16_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 2u, value, 0u, "WRITE16", ctx);
    try
    {
        m_memory.write16(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint32_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 4u, value, 0u, "WRITE32", ctx);
    try
    {
        m_memory.write32(vaddr, value);
        drainCompletedDmacHandlers(rdram);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint64_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 8u, value, 0u, "WRITE64", ctx);
    try
    {
        m_memory.write64(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, __m128i value)
{
    alignas(16) uint64_t _parts[2];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(_parts), value);
    ps2TraceGuestWrite(rdram, vaddr, 16u, _parts[0], _parts[1], "WRITE128", ctx);
    try
    {
        m_memory.write128(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::kickGifDmaChainFromMMIO(uint8_t *rdram,
                                         R5900Context *ctx,
                                         uint32_t dPcrValue,
                                         uint32_t dStatValue,
                                         uint32_t tadr,
                                         uint32_t chcr)
{
    constexpr uint32_t D_PCR = 0x1000E020u;
    constexpr uint32_t D_STAT = 0x1000E010u;
    constexpr uint32_t GIF_TADR = 0x1000A030u;
    constexpr uint32_t GIF_CHCR = 0x1000A000u;

    ps2TraceGuestWrite(rdram, D_PCR, 4u, dPcrValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_PCR, dPcrValue);
    ps2TraceGuestWrite(rdram, D_STAT, 4u, dStatValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_STAT, dStatValue);
    ps2TraceGuestWrite(rdram, GIF_TADR, 4u, tadr, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(GIF_TADR, tadr);
    ps2TraceGuestWrite(rdram, GIF_CHCR, 4u, chcr, 0u, "WRITE32", ctx);
    if (m_memory.tryProcessNativeGifImageUploadChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    if (m_memory.tryProcessNativeGifPackedChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    m_memory.writeIORegister(GIF_CHCR, chcr);
    m_memory.processPendingTransfers();
    drainCompletedDmacHandlers(rdram);
}
