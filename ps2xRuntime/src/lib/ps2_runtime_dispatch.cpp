// [legendia] PS2Runtime: the table of translated functions and a guest branch's way to its target (lookup, a
// replaced or missing function, the call debug hooks). Moved out of ps2_runtime.cpp unchanged.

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

namespace
{
    struct DispatchHistory
    {
        std::array<uint32_t, 64> pcs{};
        uint32_t next = 0u;
        bool wrapped = false;
    };

    // [legendia] Not thread_local: only the EE thread dispatches (generated code, the scheduler), and a thread_local
    // cost a TLS lookup on every inter-function call (pushDispatchPc). It is diagnostics only (missing functions).
    DispatchHistory g_dispatchHistory;

    void pushDispatchPc(uint32_t pc)
    {
        DispatchHistory &h = g_dispatchHistory;
        h.pcs[h.next] = pc;
        h.next = (h.next + 1u) % static_cast<uint32_t>(h.pcs.size());
        if (h.next == 0u)
        {
            h.wrapped = true;
        }
    }

    std::string formatDispatchHistory()
    {
        const DispatchHistory &h = g_dispatchHistory;
        const uint32_t count = h.wrapped ? static_cast<uint32_t>(h.pcs.size()) : h.next;
        if (count == 0u)
        {
            return "(empty)";
        }

        std::ostringstream oss;
        bool first = true;
        for (uint32_t i = 0u; i < count; ++i)
        {
            const uint32_t idx = (h.next + h.pcs.size() - count + i) % static_cast<uint32_t>(h.pcs.size());
            if (!first)
            {
                oss << " -> ";
            }
            first = false;
            oss << "0x" << std::hex << h.pcs[idx];
        }
        return oss.str();
    }

    std::string readGuestPrintableString(const uint8_t *rdram, uint32_t addr, size_t maxLen)
    {
        std::string out;
        if (!rdram || maxLen == 0)
        {
            return out;
        }

        out.reserve(std::min<size_t>(maxLen, 64));
        for (size_t i = 0; i < maxLen; ++i)
        {
            const char ch = static_cast<char>(rdram[(addr + static_cast<uint32_t>(i)) & PS2_RAM_MASK]);
            if (ch == '\0')
            {
                break;
            }
            if (ch >= 0x20 && ch < 0x7F)
            {
                out.push_back(ch);
            }
            else
            {
                out.push_back('.');
            }
        }
        return out;
    }
}

namespace
{
    bool generatedFunctionTableSlot(uint32_t address, uint32_t &slot)
    {
        if ((address & 3u) != 0u || g_ps2RecompiledFunctionTableSlotCount == 0u)
        {
            return false;
        }

        if (address < g_ps2RecompiledFunctionTableBase || address >= g_ps2RecompiledFunctionTableEnd)
        {
            return false;
        }

        const uint32_t offset = address - g_ps2RecompiledFunctionTableBase;
        slot = offset >> 2;
        return slot < g_ps2RecompiledFunctionTableSlotCount;
    }
}

extern bool g_ps2FunctionReplaced;
bool PS2Runtime::replaceFunction(uint32_t address, RecompiledFunction func)
{
    uint32_t slot = 0u;
    if (!generatedFunctionTableSlot(address, slot))
    {
        std::cerr << "[function-table] cannot replace guest PC 0x" << std::hex << address
                  << ": outside generated dense table [0x" << g_ps2RecompiledFunctionTableBase
                  << ", 0x" << g_ps2RecompiledFunctionTableEnd << ")"
                  << std::dec << std::endl;
        return false;
    }

    g_ps2RecompiledFunctionTable[slot] = func;
    g_ps2DirectCallsOff = true; // [legendia] see callDirect
    g_ps2FunctionReplaced = true; // [legendia] see eeTransferCheck
    return true;
}

// [legendia] A native function at a guest address the generated code has no entry for: where a thread goes on after
// a checkpoint inside a function taken over as PC code (legendia/model_draw.cpp). Unlike replaceFunction it changes
// no entry of the game's, so the direct calls stay.
bool PS2Runtime::addNativeEntry(uint32_t address, RecompiledFunction func)
{
    uint32_t slot = 0u;
    if (!generatedFunctionTableSlot(address, slot) || g_ps2RecompiledFunctionTable[slot] != nullptr)
        return false;
    g_ps2RecompiledFunctionTable[slot] = func;
    return true;
}

bool PS2Runtime::registerFunction(uint32_t address, RecompiledFunction func)
{
    return replaceFunction(address, func);
}

bool PS2Runtime::hasFunction(uint32_t address) const
{
    uint32_t slot = 0u;
    return generatedFunctionTableSlot(address, slot) && g_ps2RecompiledFunctionTable[slot] != nullptr;
}

const char *describeGuestBranchKind(PS2Runtime::GuestBranchKind kind)
{
    switch (kind)
    {
    case PS2Runtime::GuestBranchKind::DirectJump:
        return "DirectJump";
    case PS2Runtime::GuestBranchKind::DirectCall:
        return "DirectCall";
    case PS2Runtime::GuestBranchKind::IndirectJump:
        return "IndirectJump";
    case PS2Runtime::GuestBranchKind::IndirectCall:
        return "IndirectCall";
    case PS2Runtime::GuestBranchKind::Return:
        return "Return";
    default:
        return "Unknown";
    }
}

PS2Runtime::RecompiledFunction PS2Runtime::lookupFunction(uint32_t address)
{
    pushDispatchPc(address);

    uint32_t slot = 0u;
    if (generatedFunctionTableSlot(address, slot))
    {
        RecompiledFunction fn = g_ps2RecompiledFunctionTable[slot];
        if (fn != nullptr)
        {
            return fn;
        }
    }

    std::cerr << "Error: No exact recompiled function for guest PC 0x" << std::hex << address
              << " tableBase=0x" << g_ps2RecompiledFunctionTableBase
              << " tableEnd=0x" << g_ps2RecompiledFunctionTableEnd
              << " codeRegion=" << (m_memory.isCodeAddress(address) ? "yes" : "no")
              << " trace=" << formatDispatchHistory()
              << std::dec << std::endl;

    static RecompiledFunction missingFunction = [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t badPc = ctx->pc;
        runtime->reportMissingFunction(rdram,
                                       ctx,
                                       badPc,
                                       0u,
                                       PS2Runtime::GuestBranchKind::IndirectJump,
                                       "dispatch");
    };

    return missingFunction;
}

void PS2Runtime::setMissingFunctionPolicy(MissingFunctionPolicy policy)
{
    m_missingFunctionPolicy.store(static_cast<uint32_t>(policy), std::memory_order_release);
}

PS2Runtime::MissingFunctionPolicy PS2Runtime::missingFunctionPolicy() const
{
    return static_cast<MissingFunctionPolicy>(m_missingFunctionPolicy.load(std::memory_order_acquire));
}

void PS2Runtime::resetMissingFunctionReportOnce()
{
    m_missingFunctionReports.store(0u, std::memory_order_release);
}

void PS2Runtime::reportMissingFunction(uint8_t *rdram,
                                       R5900Context *ctx,
                                       uint32_t targetPc,
                                       uint32_t sourcePc,
                                       GuestBranchKind kind,
                                       const char *debugName)
{
    const MissingFunctionPolicy policy = missingFunctionPolicy();
    // One line per distinct failure is what a play log needs; a game that keeps hitting missing
    // targets after the first would otherwise hide every later one, so report the first few.
    constexpr uint32_t kMaxMissingFunctionReports = 16u;
    const uint32_t reportIndex = m_missingFunctionReports.fetch_add(1u, std::memory_order_acq_rel);
    const bool firstReport = reportIndex < kMaxMissingFunctionReports;
    const bool breakOnce = reportIndex == 0u;

    const uint32_t pc = ctx->pc;
    const uint32_t ra = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0));
    const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0));
    const uint32_t gp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[28], 0));
    const uint32_t a0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0));
    const uint32_t a1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0));
    const uint32_t a2 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0));
    const uint32_t a3 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0));
    const uint32_t s0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[16], 0));
    const uint32_t s1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[17], 0));
    const uint32_t v0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0));
    const uint32_t v1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0));

    auto readGuestU32At = [rdram](uint32_t addr, uint32_t &out) -> bool
    {
        // TODO this !rdram exist only because of test fix those test later
        if (!rdram || addr > PS2_RAM_SIZE - sizeof(uint32_t))
        {
            out = 0u;
            return false;
        }

        std::memcpy(&out, rdram + addr, sizeof(uint32_t));
        return true;
    };

    auto readGuestU32Offset = [&readGuestU32At](uint32_t base, uint32_t offset, uint32_t &out) -> bool
    {
        if (base > PS2_RAM_SIZE - sizeof(uint32_t) || offset > PS2_RAM_SIZE - sizeof(uint32_t) - base)
        {
            out = 0u;
            return false;
        }

        return readGuestU32At(base + offset, out);
    };

    uint32_t a0Word0 = 0u;
    uint32_t a0Word4 = 0u;
    uint32_t a0Word8 = 0u;
    uint32_t a0WordC = 0u;
    const bool a0Readable =
        readGuestU32Offset(a0, 0x00u, a0Word0) &&
        readGuestU32Offset(a0, 0x04u, a0Word4) &&
        readGuestU32Offset(a0, 0x08u, a0Word8) &&
        readGuestU32Offset(a0, 0x0cu, a0WordC);

    uint32_t s0Word0 = 0u;
    uint32_t s0Word4 = 0u;
    uint32_t s0Word8 = 0u;
    uint32_t s0WordC = 0u;
    const bool s0Readable =
        readGuestU32Offset(s0, 0x00u, s0Word0) &&
        readGuestU32Offset(s0, 0x04u, s0Word4) &&
        readGuestU32Offset(s0, 0x08u, s0Word8) &&
        readGuestU32Offset(s0, 0x0cu, s0WordC);

    uint32_t recordWord0 = 0u;
    uint32_t recordWord4 = 0u;
    uint32_t recordWord8 = 0u;
    uint32_t recordWordC = 0u;
    const bool recordReadable =
        s0Readable && s0Word4 != 0u &&
        readGuestU32Offset(s0Word4, 0x00u, recordWord0) &&
        readGuestU32Offset(s0Word4, 0x04u, recordWord4) &&
        readGuestU32Offset(s0Word4, 0x08u, recordWord8) &&
        readGuestU32Offset(s0Word4, 0x0cu, recordWordC);

    uint32_t vtableSlot0 = 0u;
    uint32_t vtableSlot4 = 0u;
    uint32_t vtableSlot8 = 0u;
    uint32_t vtableSlotC = 0u;
    const bool vtableReadable =
        a0Readable && a0Word0 != 0u &&
        readGuestU32Offset(a0Word0, 0x00u, vtableSlot0) &&
        readGuestU32Offset(a0Word0, 0x04u, vtableSlot4) &&
        readGuestU32Offset(a0Word0, 0x08u, vtableSlot8) &&
        readGuestU32Offset(a0Word0, 0x0cu, vtableSlotC);

    if (firstReport)
    {
        std::ostringstream oss;
        oss << "[guest-branch:missing-target] kind=" << describeGuestBranchKind(kind)
            << " op=" << (debugName ? debugName : "<unknown>")
            << " source=0x" << std::hex << sourcePc
            << " target=0x" << targetPc
            << " pc=0x" << pc
            << " ra=0x" << ra
            << " sp=0x" << sp
            << " gp=0x" << gp
            << " a0=0x" << a0
            << " a1=0x" << a1
            << " a2=0x" << a2
            << " a3=0x" << a3
            << " s0=0x" << s0
            << " s1=0x" << s1
            << " v0=0x" << v0
            << " v1=0x" << v1
            << " a0Readable=" << (a0Readable ? "yes" : "no")
            << " a0[0]=0x" << a0Word0
            << " a0[4]=0x" << a0Word4
            << " a0[8]=0x" << a0Word8
            << " a0[c]=0x" << a0WordC
            << " s0Readable=" << (s0Readable ? "yes" : "no")
            << " s0[0]=0x" << s0Word0
            << " s0[4]=0x" << s0Word4
            << " s0[8]=0x" << s0Word8
            << " s0[c]=0x" << s0WordC
            << " recordReadable=" << (recordReadable ? "yes" : "no")
            << " record[0]=0x" << recordWord0
            << " record[4]=0x" << recordWord4
            << " record[8]=0x" << recordWord8
            << " record[c]=0x" << recordWordC
            << " vtableReadable=" << (vtableReadable ? "yes" : "no")
            << " vtbl[0]=0x" << vtableSlot0
            << " vtbl[4]=0x" << vtableSlot4
            << " vtbl[8]=0x" << vtableSlot8
            << " vtbl[c]=0x" << vtableSlotC
            << " codeRegion=" << (m_memory.isCodeAddress(targetPc) ? "yes" : "no")
            << " policy=" << static_cast<uint32_t>(policy)
            << " trace=" << formatDispatchHistory()
            << std::dec;

        static std::mutex s_missingFunctionLogMutex;
        {
            std::lock_guard<std::mutex> lock(s_missingFunctionLogMutex);
            std::cerr << oss.str() << std::endl;
        }
    }

    if (breakOnce && policy == MissingFunctionPolicy::BreakOnce)
    {
#if defined(_MSC_VER)
        __debugbreak();
#endif // TODO others breakpoints
    }

    if (ctx)
    {
        ctx->pc = targetPc;
    }

    if (policy == MissingFunctionPolicy::Stop)
    {
        requestStop();
    }
}

// [legendia] Any of the call debug hooks set (read once at startup).
bool g_legendiaBranchDebug = std::getenv("PS2X_FUNC_HIST") || std::getenv("PS2X_FUNC_NEW_FROM") ||
                             std::getenv("PS2X_FUNC_HITS") || std::getenv("PS2X_CALL_LOG");
// [legendia] PS2Runtime::callDirect goes through dispatchGuestBranch when a debug hook is on (they live there) or a
// table entry was replaced (replaceFunction: the generated code's direct call would miss the replacement).
bool g_ps2DirectCallsOff = g_legendiaBranchDebug;
bool g_ps2FunctionReplaced = false;

void PS2Runtime::dispatchGuestBranchDebug(uint8_t *rdram, R5900Context *ctx, uint32_t targetPc, uint32_t sourcePc, bool isCall)

    {
    {
        // [legendia] debug: PS2X_FUNC_HIST=<from vblank>,<to vblank> counts calls per function (and the caller of each)
        // in that window and prints the 60 most called when it ends: what the game does while it waits.
        static const std::pair<uint64_t, uint64_t> s_hist = []()
        {
            unsigned long long a = 0, b = 0;
            const char *v = std::getenv("PS2X_FUNC_HIST");
            if (v && std::sscanf(v, "%llu,%llu", &a, &b) == 2)
                return std::pair<uint64_t, uint64_t>{a, b};
            return std::pair<uint64_t, uint64_t>{0, 0};
        }();
        // [legendia] debug: PS2X_FUNC_NEW_FROM=<vblank> logs every function called for the first time after that vblank
        // (target, caller, a0-a3): the code a stuck event would have started.
        static const long long s_newFrom = []() { const char *v = std::getenv("PS2X_FUNC_NEW_FROM"); return v ? std::atoll(v) : -1LL; }();
        if (s_newFrom >= 0 && isCall && m_eeScheduler)
        {
            static std::unordered_set<uint32_t> s_seen;
            if (s_seen.insert(targetPc).second && static_cast<long long>(m_eeScheduler->currentVSyncTick()) >= s_newFrom)
                std::fprintf(stderr, "[func new] v=%llu %08x from %08x a0=%08x a1=%08x a2=%08x a3=%08x\n",
                             static_cast<unsigned long long>(m_eeScheduler->currentVSyncTick()), targetPc, sourcePc,
                             static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0)), static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0)),
                             static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0)), static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0)));
        }
        if (s_hist.second > s_hist.first && isCall && m_eeScheduler)
        {
            static std::unordered_map<uint64_t, uint64_t> s_counts;
            static bool s_printed = false;
            const uint64_t tick = m_eeScheduler->currentVSyncTick();
            if (tick >= s_hist.first && tick < s_hist.second)
                ++s_counts[(static_cast<uint64_t>(targetPc) << 32) | sourcePc];
            else if (tick >= s_hist.second && !s_printed)
            {
                s_printed = true;
                std::vector<std::pair<uint64_t, uint64_t>> v(s_counts.begin(), s_counts.end());
                std::sort(v.begin(), v.end(), [](const auto &x, const auto &y) { return x.second > y.second; });
                std::fprintf(stderr, "[func hist] vblank %llu..%llu: %zu call sites\n", static_cast<unsigned long long>(s_hist.first),
                             static_cast<unsigned long long>(s_hist.second), v.size());
                for (size_t i = 0; i < v.size(); ++i)
                    std::fprintf(stderr, "[func hist] %08x from %08x n=%llu\n", static_cast<uint32_t>(v[i].first >> 32),
                                 static_cast<uint32_t>(v[i].first), static_cast<unsigned long long>(v[i].second));
            }
        }
    }
    // [legendia] debug: PS2X_FUNC_HITS=<from vblank>,<to vblank> counts the calls to each function in that range and
    // writes func_hits.txt (target, count) at the end (comparing which code runs in two runs).
    {
        static const std::pair<uint64_t, uint64_t> s_hitRange = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_FUNC_HITS"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        if (s_hitRange.second != 0u && isCall)
        {
            static std::unordered_map<uint32_t, uint64_t> s_hits;
            static bool s_written = false;
            const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
            if (vb >= s_hitRange.first && vb < s_hitRange.second)
                ++s_hits[targetPc];
            else if (vb >= s_hitRange.second && !s_written)
            {
                s_written = true;
                if (std::FILE *f = std::fopen("func_hits.txt", "w"))
                {
                    for (const auto &kv : s_hits)
                        std::fprintf(f, "%06x %llu\n", kv.first, static_cast<unsigned long long>(kv.second));
                    std::fclose(f);
                }
            }
        }
    }
    {
        // [legendia] debug: PS2X_CALL_LOG=<hex addr>,... logs a0-a3/sp and the call site of calls to those functions
        // (from vblank PS2X_CALL_LOG_FROM on, at most PS2X_CALL_LOG_MAX lines, default 2000).
        static const std::vector<uint32_t> s_callLog = []()
        {
            std::vector<uint32_t> out;
            const char *v = std::getenv("PS2X_CALL_LOG");
            for (const char *p = v; p && *p;)
            {
                char *end = nullptr;
                const unsigned long a = std::strtoul(p, &end, 16);
                if (end == p)
                    break;
                out.push_back(static_cast<uint32_t>(a));
                p = (*end == ',') ? end + 1 : end;
            }
            return out;
        }();
        if (!s_callLog.empty() && isCall &&
            std::find(s_callLog.begin(), s_callLog.end(), targetPc) != s_callLog.end())
        {
            static const long long s_from = []() { const char *v = std::getenv("PS2X_CALL_LOG_FROM"); return v ? std::atoll(v) : 0LL; }();
            static const int s_max = []() { const char *v = std::getenv("PS2X_CALL_LOG_MAX"); return v ? std::atoi(v) : 2000; }();
            static std::atomic<int> s_lines{0};
            if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) >= s_from && s_lines.fetch_add(1) < s_max)
                std::cerr << "[call] v=" << (m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0) << " vb=" << g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) << " 0x" << std::hex << targetPc << " from 0x" << sourcePc << " a0=0x" << static_cast<uint64_t>(_mm_extract_epi64(ctx->r[4], 0))
                          << " a1=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0)) << " a2=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0)) << " a3=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0))
                          << " v0=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0)) << " sp=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)) << std::dec
                          << " f0=" << ctx->f[0] << " f12=" << ctx->f[12] << " f13=" << ctx->f[13] << " f14=" << ctx->f[14] << " f15=" << ctx->f[15]
                          << " f16=" << ctx->f[16] << " f20=" << ctx->f[20] << " f21=" << ctx->f[21] << std::endl;
            // PS2X_CALL_LOG_VEC: also print the four words at a0-a3 (when they point into RAM), as hex and as float.
            static const bool s_vec = std::getenv("PS2X_CALL_LOG_VEC") != nullptr;
            if (s_vec && s_lines.load() <= s_max)
                for (int r = 4; r <= 7; ++r)
                {
                    const uint32_t addr = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[r], 0)) & 0x1FFFFFFCu;
                    if (addr + 16u > PS2_RAM_SIZE)
                        continue;
                    uint32_t w[4];
                    std::memcpy(w, rdram + addr, sizeof(w));
                    char line[192];
                    std::snprintf(line, sizeof(line), "[call]   a%d -> %08x %08x %08x %08x (%g %g %g %g)\n", r - 4, w[0], w[1], w[2], w[3],
                                  std::bit_cast<float>(w[0]), std::bit_cast<float>(w[1]), std::bit_cast<float>(w[2]), std::bit_cast<float>(w[3]));
                    std::cerr << line;
                }
            // [legendia] PS2X_CALL_LOG_STACK=<n>: a guest backtrace, the first n words on the stack (from sp, 2 KB up)
            // that look like return addresses: in the game's code, right after a jal or jalr (+8: the delay slot).
            // Finds the callers through function pointers, which static call graphs cannot see.
            static const int s_stack = []() { const char *v = std::getenv("PS2X_CALL_LOG_STACK"); return v ? std::atoi(v) : 0; }();
            if (s_stack > 0 && s_lines.load() <= s_max)
            {
                const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)) & 0x1FFFFFF0u;
                std::string out = "[call]   stack:";
                int found = 0;
                for (uint32_t a = sp; a + 4u <= PS2_RAM_SIZE && a < sp + 2048u && found < s_stack; a += 4u)
                {
                    uint32_t v;
                    std::memcpy(&v, rdram + a, sizeof(v));
                    if (v < 0x100008u || v >= 0x400000u || (v & 3u) != 0u)
                        continue;
                    uint32_t w;
                    std::memcpy(&w, rdram + (v - 8u), sizeof(w));
                    const bool jal = (w >> 26) == 3u;
                    const bool jalr = (w >> 26) == 0u && (w & 63u) == 9u;
                    if (!jal && !jalr)
                        continue;
                    char item[32];
                    std::snprintf(item, sizeof(item), " 0x%x", v - 8u);
                    out += item;
                    ++found;
                }
                std::cerr << out << std::endl;
            }
        }
    }

    }

    // Every inter-function transfer is also a deterministic EE safe point.
    // Backward edges inside generated functions use eeCheckpointDue(), while
    // this charge bounds straight-line call chains that have no local loop.

void PS2Runtime::dispatchGuestBranchDebugReturn(R5900Context *ctx, uint32_t targetPc, uint32_t fallthroughPc)
{
    {
        // [legendia] debug: PS2X_CALL_LOG_RET=1 also logs v0 when a logged function returns normally.
        static const bool s_logRet = std::getenv("PS2X_CALL_LOG_RET") != nullptr;
        static const char *s_list = std::getenv("PS2X_CALL_LOG");
        if (s_logRet && s_list && !g_legendiaEeYield && ctx->pc == fallthroughPc)
        {
            char key[16];
            std::snprintf(key, sizeof(key), "%x", targetPc);
            const char *hit = std::strstr(s_list, key);
            if (hit && (hit == s_list || hit[-1] == ',') && (hit[std::strlen(key)] == ',' || hit[std::strlen(key)] == '\0'))
                std::cerr << "[ret] 0x" << std::hex << targetPc << " v0=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0)) << std::dec
                          << " f0=" << ctx->f[0] << " f16=" << ctx->f[16] << " f20=" << ctx->f[20] << std::endl;
        }
    }

}

// [legendia] See the declaration (ps2_runtime.h): a jump to another function, run as a tail call by the caller.
PS2Runtime::RecompiledFunction PS2Runtime::eeTransferTarget(uint8_t *rdram, R5900Context *ctx, uint32_t targetPc,
                                                            uint32_t sourcePc)
{
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebug(rdram, ctx, targetPc, sourcePc, false);
    if (!m_eeScheduler) // (a replaced function needs no detour: the target is looked up in the table below)
    {
        (void)dispatchGuestBranch(rdram, ctx, targetPc, sourcePc, 0u, GuestBranchKind::IndirectJump, "JR");
        return nullptr;
    }
    ctx->pc = targetPc;
    if (eeCheckpointDue(0u)) // (sets g_legendiaEeYield when due)
        return nullptr;
    RecompiledFunction fn = nullptr;
    uint32_t slot = 0u;
    if (generatedFunctionTableSlot(targetPc, slot))
        fn = g_ps2RecompiledFunctionTable[slot];
    if (fn == nullptr)
    {
        // (As dispatchGuestBranch: reported, and the loop decides.)
        reportMissingFunction(rdram, ctx, targetPc, sourcePc, GuestBranchKind::IndirectJump, "JR");
        g_legendiaEeYield = true;
    }
    return fn;
}

bool PS2Runtime::dispatchGuestBranch(uint8_t *rdram,
                                     R5900Context *ctx,
                                     uint32_t targetPc,
                                     uint32_t sourcePc,
                                     uint32_t fallthroughPc,
                                     GuestBranchKind kind,
                                     const char *debugName)
{
    ctx->pc = targetPc;
    const bool isCall = (kind == GuestBranchKind::DirectCall || kind == GuestBranchKind::IndirectCall);
    // [legendia] The debug hooks (call histograms, call logs) live in dispatchGuestBranchDebug: here only a flag read
    // once at startup. Their function-local statics made this hot function check guard variables and set up an
    // exception frame on every inter-function transfer.
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebug(rdram, ctx, targetPc, sourcePc, isCall);

    if (m_eeScheduler && eeCheckpointDue(0u)) // [legendia] (sets g_legendiaEeYield when due)
        return false;

    if (!isCall)
    {
        if (!hasFunction(targetPc))
        {
            reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);
        }

        ctx->pc = targetPc;
        // [legendia] A jump to another function is not a return: every caller unwinds to the scheduler, which goes on at
        // ctx->pc. Without the flag a caller whose callee started at the same address took ctx->pc == entryPc for "the
        // callee returned without setting pc" and went on at its own fall-through with the inner frame's registers:
        // the equipment menu's object tree (0x2e8e80 calls a child's method 0x3144c0, which tail-jumps to 0x2e8e80
        // for its own children) came back to 0x3053ac with s0/sp of the inner call and jumped to 0.
        g_legendiaEeYield = true;
        return false;
    }

    // [legendia] One table lookup for the call (it was hasFunction, then lookupFunction).
    RecompiledFunction targetFn = nullptr;
    {
        uint32_t slot = 0u;
        if (generatedFunctionTableSlot(targetPc, slot))
            targetFn = g_ps2RecompiledFunctionTable[slot];
    }
    if (targetFn == nullptr)
    {
        reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);

        const MissingFunctionPolicy policy = missingFunctionPolicy();

        if (policy == MissingFunctionPolicy::SkipCallDebug && isCall)
        {
            ctx->pc = fallthroughPc;
            return true;
        }

        if (policy == MissingFunctionPolicy::ContinueToTarget)
        {
            ctx->pc = targetPc;
            // if you need the app to keep open to open debug pannel change this to false
            return false;
        }

        return false;
    }

    pushDispatchPc(targetPc);
    const uint32_t entryPc = ctx->pc;
    try
    {
        targetFn(rdram, ctx, this);
    }
    catch (const EeDispatcherBlock &)
    {
        // [legendia] See EeDispatcherBlock: the callers return as from a checkpoint.
        g_legendiaEeYield = true;
        return false;
    }
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebugReturn(ctx, targetPc, fallthroughPc);

    if (isStopRequested() || ctx->pc == 0u)
    {
        return false;
    }

    if (g_legendiaEeYield)
    {
        // [legendia] The callee yielded; keep unwinding so the scheduler resumes it at ctx->pc.
        return false;
    }

    if (ctx->pc == entryPc)
    {
        ctx->pc = fallthroughPc;
    }

    return ctx->pc == fallthroughPc;
}
