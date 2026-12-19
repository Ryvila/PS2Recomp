// [legendia] PS2Runtime: debug aids. Who wrote an address last (the writer map) and PS2X_WATCH. Moved out of ps2_runtime.cpp unchanged.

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

struct LegendiaWriterMap
{
    uint32_t start = 0, end = 0;
    std::vector<uint32_t> pcs, ras;
};
static LegendiaWriterMap &legendiaWriterMap()
{
    static LegendiaWriterMap m = []()
    {
        LegendiaWriterMap r;
        if (const char *v = std::getenv("PS2X_WRITER_MAP"))
        {
            unsigned long a = 0, b = 0;
            if (std::sscanf(v, "%lx,%lx", &a, &b) == 2 && b > a)
            {
                r.start = static_cast<uint32_t>(a) & ~3u;
                r.end = static_cast<uint32_t>(b);
                r.pcs.assign((r.end - r.start) / 4u + 1u, 0u);
                r.ras.assign(r.pcs.size(), 0u);
            }
        }
        return r;
    }();
    return m;
}
// Writes the writer map (u32 start, u32 end, then u32 pc and u32 ra per word); nothing without PS2X_WRITER_MAP.
void legendiaWriterMapDump(const char *path)
{
    auto &m = legendiaWriterMap();
    if (m.pcs.empty())
        return;
    if (std::FILE *f = std::fopen(path, "wb"))
    {
        const uint32_t hdr[2] = {m.start, m.end};
        std::fwrite(hdr, 4, 2, f);
        for (size_t i = 0; i < m.pcs.size(); ++i)
        {
            const uint32_t w[2] = {m.pcs[i], m.ras[i]};
            std::fwrite(w, 4, 2, f);
        }
        std::fclose(f);
    }
}

// Returns the pc (and ra) of the last store to that word, 0 when untracked.
uint32_t legendiaWriterOf(uint32_t addr, uint32_t *ra)
{
    auto &m = legendiaWriterMap();
    const uint32_t p = addr & PS2_RAM_MASK;
    if (m.pcs.empty() || p < m.start || p >= m.end)
    {
        if (ra)
            *ra = 0;
        return 0;
    }
    if (ra)
        *ra = m.ras[(p - m.start) >> 2];
    return m.pcs[(p - m.start) >> 2];
}

// [legendia] PS2X_WATCH, read once; the generated code's stores test it inline (ps2_runtime_macros.h).
bool g_ps2WatchEnabled = std::getenv("PS2X_WATCH") != nullptr;
bool legendiaWatchHit(uint32_t guestAddr, uint32_t size, uint64_t valueLo, uint64_t valueHi, const char *op, uint32_t pc, uint32_t ra);
void ps2WatchWrite(uint32_t addr, uint32_t size, uint64_t lo, uint64_t hi, const char *op, uint32_t pc, const R5900Context *ctx)
{
    const bool hit = legendiaWatchHit(addr, size, lo, hi, op, pc, ctx ? static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31])) : 0u);
    // [legendia] debug: PS2X_WATCH_STACK=<hex address> (with PS2X_WATCH covering it): at a store to exactly that address,
    // also the words on the guest stack that look like return addresses (code range, word aligned), nearest first: who
    // called the function that stores. From PS2X_WATCH_FROM on.
    static const uint32_t s_stackAddr = []() { const char *v = std::getenv("PS2X_WATCH_STACK"); return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : 0u; }();
    extern uint8_t *g_legendiaRdramForDebug;
    if (hit && s_stackAddr && (addr & 0x1FFFFFFFu) == s_stackAddr && ctx && g_legendiaRdramForDebug)
    {
        static const long long s_from = []() { const char *v = std::getenv("PS2X_WATCH_FROM"); return v ? std::atoll(v) : 0LL; }();
        if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) >= s_from)
        {
            const uint32_t sp = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[29])) & 0x1FFFFFFFu;
            std::cerr << "[watch]   stack from 0x" << std::hex << sp << ":";
            int shown = 0;
            for (uint32_t a = sp & ~3u; a + 4u <= PS2_RAM_SIZE && a < sp + 0x800u && shown < 40; a += 4u)
            {
                uint32_t w;
                std::memcpy(&w, g_legendiaRdramForDebug + a, 4);
                if (w >= 0x100000u && w < 0x3A0000u && (w & 3u) == 0u)
                {
                    std::cerr << " +0x" << (a - sp) << "=0x" << w;
                    ++shown;
                }
            }
            std::cerr << std::dec << std::endl;
        }
    }
}

// [legendia] debug: guest store watchpoints (see ps2TraceGuestWrite)
bool legendiaWatchHit(uint32_t guestAddr, uint32_t size, uint64_t valueLo, uint64_t valueHi, const char *op, uint32_t pc, uint32_t ra)
{
    static std::vector<uint32_t> s_addrs = []()
    {
        std::vector<uint32_t> out;
        const char *v = std::getenv("PS2X_WATCH");
        std::string str = v ? v : "";
        size_t start = 0;
        while (start < str.size())
        {
            size_t comma = str.find(',', start);
            out.push_back(static_cast<uint32_t>(std::strtoul(str.substr(start, comma - start).c_str(), nullptr, 16)));
            if (comma == std::string::npos)
                break;
            start = comma + 1;
        }
        return out;
    }();
    // [legendia] debug: PS2X_WRITER_MAP=<start hex>,<end hex> (with PS2X_WATCH set, e.g. to 0): remembers which
    // instruction (pc, ra) last stored each word of that RAM range; legendiaWriterOf reads it (VIF1 tag dump).
    {
        auto &m = legendiaWriterMap();
        if (!m.pcs.empty())
        {
            const uint32_t p = guestAddr & PS2_RAM_MASK;
            for (uint32_t a = p & ~3u; a < p + size; a += 4u)
                if (a >= m.start && a < m.end)
                {
                    m.pcs[(a - m.start) >> 2] = pc;
                    m.ras[(a - m.start) >> 2] = ra;
                }
        }
    }
    static std::atomic<int> s_hits{0};
    auto norm = [](uint32_t x) -> uint32_t
    {
        const uint32_t p = x & 0x1FFFFFFFu;
        if ((x & 0xF0000000u) == 0x70000000u || (p >= 0x10000000u && p < 0x10004000u && (x & 0xF0000000u) == 0x70000000u))
            return 0x70000000u | (x & 0x3FFFu); // scratchpad
        return x & PS2_RAM_MASK;
    };
    const uint32_t a = norm(guestAddr);
    for (uint32_t base : s_addrs)
    {
        const uint32_t b = norm(base);
        if (a + size > b && a < b + 0xE0u)
        {
            // PS2X_WATCH_FROM=<vblank> starts logging later, PS2X_WATCH_MAX=<n> raises the 400 hit cap.
            static const long long s_watchFrom = []() { const char *v = std::getenv("PS2X_WATCH_FROM"); return v ? std::atoll(v) : 0LL; }();
            static const int s_watchMax = []() { const char *v = std::getenv("PS2X_WATCH_MAX"); return v ? std::atoi(v) : 400; }();
            extern std::atomic<uint64_t> g_legendiaPresentedFrames;
            if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) < s_watchFrom)
                return true;
            if (s_hits.fetch_add(1) < s_watchMax)
                std::cerr << "[watch] vb=" << g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) << " pc=0x" << std::hex << pc << " ra=0x" << ra << " " << op << " addr=0x" << guestAddr << " (+0x" << (a - b)
                          << ") lo=0x" << valueLo << " hi=0x" << valueHi << std::dec << std::endl;
            return true;
        }
    }
    return false;
}
