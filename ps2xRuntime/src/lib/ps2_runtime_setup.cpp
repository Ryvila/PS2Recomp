// [legendia] PS2Runtime: setting up. initialize, the callbacks that tie the subsystems together (syncCoreSubsystems:
// VU1 programs started by VIF1, the GS, the IOP), pad recording and replay, the guest clock. Moved out of ps2_runtime.cpp unchanged.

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

// [legendia] PS2X_VU1_DEPS=<from vblank>,<to vblank>: per VU1 program in the window, what it reads before writing
// and what it writes (registers, VU1 data memory lanes), to vu1deps.bin (interpreter only; see ps2_vu1_detail.h).
namespace
{
#pragma pack(push, 1)
    struct Vu1DepsRecord
    {
        uint8_t kind;
        uint8_t clipW, clipRbw, pad;
        uint16_t startPc, endPc, top, itop;
        uint32_t vblank, cycles, kicks;
        uint16_t viW, viRbw;
        uint8_t accW, accRbw;
        uint8_t vfW[32], vfRbw[32];
        uint8_t memW[1024], memRbw[1024];
    };
#pragma pack(pop)
    Vu1DepsTracker g_vu1DepsStore;
    bool vu1DepsBegin()
    {
        static const char *s_env = std::getenv("PS2X_VU1_DEPS");
        if (!s_env)
            return false;
        static uint64_t s_from = 0, s_to = 0;
        static bool s_parsed = false;
        if (!s_parsed)
        {
            s_parsed = true;
            s_from = std::strtoull(s_env, nullptr, 10);
            const char *c = std::strchr(s_env, ',');
            s_to = c ? std::strtoull(c + 1, nullptr, 10) : s_from + 60u;
        }
        const uint64_t v = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (v < s_from || v >= s_to)
            return false;
        std::memset(&g_vu1DepsStore, 0, sizeof(g_vu1DepsStore));
        g_vu1Deps = &g_vu1DepsStore;
        return true;
    }
    void vu1DepsEnd(uint8_t kind, uint32_t startPc, const VU1State &st, uint32_t top, uint32_t itop, uint64_t cycles)
    {
        static FILE *s_f = std::fopen("vu1deps.bin", "wb");
        g_vu1Deps = nullptr;
        if (!s_f)
            return;
        Vu1DepsRecord r{};
        const Vu1DepsTracker &t = g_vu1DepsStore;
        r.kind = kind;
        r.clipW = t.clipW;
        r.clipRbw = t.clipRbw;
        r.startPc = static_cast<uint16_t>(startPc);
        r.endPc = static_cast<uint16_t>(st.pc);
        r.top = static_cast<uint16_t>(top);
        r.itop = static_cast<uint16_t>(itop);
        r.vblank = static_cast<uint32_t>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed));
        r.cycles = static_cast<uint32_t>(cycles);
        r.kicks = t.kicks;
        r.viW = t.viW;
        r.viRbw = t.viRbw;
        r.accW = t.accW;
        r.accRbw = t.accRbw;
        std::memcpy(r.vfW, t.vfW, 32);
        std::memcpy(r.vfRbw, t.vfRbw, 32);
        std::memcpy(r.memW, t.memW, 1024);
        std::memcpy(r.memRbw, t.memRbw, 1024);
        std::fwrite(&r, sizeof(r), 1, s_f);
        std::fflush(s_f);
    }
}

// [legendia] PS2X_VU1_TIME=<from>,<to>: host time inside VU1 programs (MSCAL and MSCNT, with their XGKICKs into the GS
// frontend) between those vblanks, printed once <to> is reached. A replay runs the same programs every time, so this
// measures the VU1 code alone, steadier than vblanks/s.
namespace
{
    std::pair<uint64_t, uint64_t> vu1TimeRange()
    {
        static const std::pair<uint64_t, uint64_t> r = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_VU1_TIME"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        return r;
    }
    uint64_t s_vu1TimeNs = 0u, s_vu1TimePrograms = 0u;
    bool s_vu1TimePrinted = false;
    std::chrono::steady_clock::time_point vu1TimeBegin()
    {
        const auto r = vu1TimeRange();
        if (r.second == 0u)
            return {};
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (vb >= r.first && vb < r.second)
            return std::chrono::steady_clock::now();
        if (vb >= r.second && !s_vu1TimePrinted)
        {
            s_vu1TimePrinted = true;
            std::fprintf(stderr, "[vu1time] vblank %llu..%llu: %.1f ms in %llu programs\n", static_cast<unsigned long long>(r.first),
                         static_cast<unsigned long long>(r.second), static_cast<double>(s_vu1TimeNs) / 1e6,
                         static_cast<unsigned long long>(s_vu1TimePrograms));
        }
        return {};
    }
    void vu1TimeEnd(std::chrono::steady_clock::time_point t0)
    {
        if (t0 == std::chrono::steady_clock::time_point{})
            return;
        s_vu1TimeNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        ++s_vu1TimePrograms;
    }
}

uint8_t *g_legendiaRdramForDebug = nullptr; // [legendia] debug (PS2X_WATCH_STACK)
bool PS2Runtime::syncCoreSubsystems()
{
    uint8_t *const rdram = m_memory.getRDRAM();
    g_legendiaRdramForDebug = rdram;
    uint8_t *const gsVram = m_memory.getGSVRAM();
    if (!rdram || !gsVram)
    {
        return false;
    }

    if (m_boundRdram == rdram && m_boundGSVram == gsVram)
    {
        return true;
    }

    m_gs.init(gsVram, static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &m_memory.gs());
    legendia_shadow::start(m_gs, m_memory, m_memory.getVU1Code()); // [legendia] frame interpolation
    m_gifArbiter.setProcessPacketFn([this](const uint8_t *data, uint32_t size)
                                    {
                                        // [legendia] PS2X_RAM_HASH_EVERY also hashes the stream of GIF packets the GS gets (PATH1-3,
                                        // in arrival order), so runs can be compared on their graphics input too.
                                        extern uint64_t g_legendiaGsStreamHash;
                                        static const bool s_hash = std::getenv("PS2X_RAM_HASH_EVERY") != nullptr;
                                        if (s_hash && legendia_interp::target() != legendia_interp::Target::Shadow)
                                        {
                                            uint64_t h = g_legendiaGsStreamHash;
                                            for (uint32_t i = 0; i < size; ++i)
                                                h = (h ^ data[i]) * 1099511628211ull;
                                            g_legendiaGsStreamHash = h;
                                        }
                                        m_memory.checkFeedOwner("GS packet");
                                        m_gs.processGIFPacket(data, size); });
    m_memory.setGifArbiter(&m_gifArbiter);
    m_memory.setGifModelCallback([this](const uint8_t *data, uint32_t size, const uint8_t *packet, uint32_t packetBytes)
                                 {
                                     m_memory.checkFeedOwner("GS model packet");
                                     m_gs.processModelPacket(data, size, packet, packetBytes); });
    m_memory.setVu1ModelCallback([this](bool strips, const uint8_t *data, uint32_t n)
                                 { m_vu1.modelItem(strips, data, n, m_memory.getVU1Data(), &m_memory); });
    m_memory.setVu1WatchCallback([this](bool lights)
                                 { m_vu1.modelTouched(lights); });
    // [legendia] VU1 runs a microprogram until its E bit. The budget only guards against runaway programs;
    // 65536 cut off long ones (e.g. the battle's 4 KB program at 0x2088), losing the rest of their output.
    static constexpr uint32_t kVu1CycleBudget = 4u * 1024u * 1024u;
    m_memory.setVu1MscalCallback([this](uint32_t startPC, uint32_t top, uint32_t itop)
                                 {
                                     // [legendia] On the feed thread the EE context is not touched: FBRST comes from when the
                                     // job was queued, and the gate only queues jobs whose VPU_STAT effect is nil (D/T stops off,
                                     // D/T bits clear), so the write-back below is skipped there.
                                     const bool onFeed = m_memory.onFeedThread();
                                     R5900Context *cpuContext = nullptr;
                                     if (!onFeed)
                                     {
                                         cpuContext = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                                         if (!cpuContext)
                                             cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onFeed ? m_memory.feedJobFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     const uint64_t cyclesBefore = m_vu1.state().cycles;
                                     extern uint64_t g_legendiaVu1KickHash;
                                     // [legendia] PS2X_VU1_VERIFY=1: run the program first on copies (interpreter state and VU
                                     // data memory, XGKICK packets hashed instead of sent), then for real, and compare.
                                     // The candidate is the compiled path (stage 2 traces, handing over to the interpreter
                                     // with the timing graph); the reference is the plain interpreter.
                                     static const bool s_verify = std::getenv("PS2X_VU1_VERIFY") != nullptr;
                                     // [legendia] PS2X_VU1_COMPILED=0 runs every program in the interpreter.
                                     static const bool s_compiled = !(std::getenv("PS2X_VU1_COMPILED") && std::getenv("PS2X_VU1_COMPILED")[0] == '0');
                                     struct Vu1Result
                                     {
                                         VU1State state{};
                                         uint64_t cycles = 0u;
                                         uint64_t kick = 0u;
                                         std::vector<uint8_t> mem;
                                     };
                                     Vu1Result candidateResult;
                                     if (s_verify)
                                     {
                                         extern bool g_legendiaVu1SuppressKick;
                                         auto candidate = std::make_unique<VU1Interpreter>(m_vu1);
                                         candidate->setTimingMemo(true); // the candidate under test: compiled traces + timing graph
                                         candidate->setCompiled(s_compiled);
                                         candidateResult.mem.assign(m_memory.getVU1Data(), m_memory.getVU1Data() + PS2_VU1_DATA_SIZE);
                                         g_legendiaVu1KickHash = 0u;
                                         g_legendiaVu1SuppressKick = true;
                                         candidate->execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE, candidateResult.mem.data(), PS2_VU1_DATA_SIZE,
                                                            m_gs, &m_memory, startPC, top, itop, kVu1CycleBudget);
                                         g_legendiaVu1SuppressKick = false;
                                         candidateResult.state = candidate->state();
                                         candidateResult.cycles = candidate->state().cycles - cyclesBefore;
                                         candidateResult.kick = g_legendiaVu1KickHash;
                                     }
                                     g_legendiaVu1KickHash = 0u;
                                     // [legendia] PS2X_VU1_MEMO=0 turns the timing graph off (the verify reference always runs without it).
                                     static const bool s_memo = !(std::getenv("PS2X_VU1_MEMO") && std::getenv("PS2X_VU1_MEMO")[0] == '0');
                                     m_vu1.setTimingMemo(s_memo && !s_verify);
                                     const bool deps = vu1DepsBegin();
                                     m_vu1.setCompiled(s_compiled && !s_verify && !deps);
                                     const bool shadow = legendia_shadow::active() && !std::getenv("PS2X_INTERP_NOVU1");
                                     if (shadow && m_memory.consumeShadowResync())
                                         legendia_shadow::syncState(m_vu1.state()); // before this program
                                     {
                                         legendia_interp::ScopedTarget target(shadow ? legendia_interp::Target::Main
                                                                                     : legendia_interp::Target::Both);
                                         const auto t0 = vu1TimeBegin();
                                         const uint64_t depsCycles0 = m_vu1.state().cycles;
                                         m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                       m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                       m_gs, &m_memory, startPC, top, itop, kVu1CycleBudget);
                                         vu1TimeEnd(t0);
                                         if (deps)
                                             vu1DepsEnd(0u, startPC, m_vu1.state(), top, itop, m_vu1.state().cycles - depsCycles0);
                                     }
                                     if (shadow)
                                         runVu1Shadow(startPC, top, itop, false);
                                     if (s_verify)
                                     {
                                         static uint64_t s_checked = 0u, s_bad = 0u;
                                         const VU1State &r = m_vu1.state();
                                         const VU1State &c = candidateResult.state;
                                         const char *what = nullptr;
                                         if (std::memcmp(r.vf, c.vf, sizeof(r.vf)) != 0) what = "vf";
                                         else if (std::memcmp(r.vi, c.vi, sizeof(r.vi)) != 0) what = "vi";
                                         else if (std::memcmp(r.acc, c.acc, sizeof(r.acc)) != 0) what = "acc";
                                         else if (std::memcmp(&r.q, &c.q, 4) != 0 || std::memcmp(&r.p, &c.p, 4) != 0 || std::memcmp(&r.i, &c.i, 4) != 0) what = "q/p/i";
                                         else if (r.mac != c.mac || r.clip != c.clip || ((r.status ^ c.status) & legendiaVu1StatusObservableMask()) != 0u) what = "flags";
                                         else if (r.pc != c.pc) what = "end pc";
                                         else if (m_vu1.state().cycles - cyclesBefore != candidateResult.cycles) what = "cycles";
                                         else if (std::memcmp(m_memory.getVU1Data(), candidateResult.mem.data(), PS2_VU1_DATA_SIZE) != 0) what = "VU data memory";
                                         else if (g_legendiaVu1KickHash != candidateResult.kick) what = "XGKICK packets";
                                         ++s_checked;
                                         if (what && s_bad++ < 20)
                                             std::cerr << "[vu1 verify] MISMATCH (" << what << ") program #" << s_checked << " start=0x" << std::hex << startPC << std::dec << std::endl;
                                         if ((s_checked % 20000u) == 0u)
                                             std::cerr << "[vu1 verify] checked=" << s_checked << " mismatches=" << s_bad << std::endl;
                                     }
                                     {
                                         // [legendia] PS2X_VU1_TRACE=<n>: one line per VU1 program for the first n programs
                                         // (start, cycles, end pc, hashes of registers, VU data memory and XGKICK packets),
                                         // to compare interpreter changes and recompiled programs exactly.
                                         static const uint64_t s_traceMax = std::getenv("PS2X_VU1_TRACE") ? std::strtoull(std::getenv("PS2X_VU1_TRACE"), nullptr, 10) : 0u;
                                         static uint64_t s_traced = 0u;
                                         static FILE *s_trace = s_traceMax ? std::fopen("vu1trace.txt", "w") : nullptr;
                                         if (s_trace && s_traced < s_traceMax)
                                         {
                                             auto fnv = [](const void *data, size_t size, uint64_t h)
                                             {
                                                 const uint8_t *p = static_cast<const uint8_t *>(data);
                                                 for (size_t i = 0; i < size; ++i)
                                                     h = (h ^ p[i]) * 1099511628211ull;
                                                 return h;
                                             };
                                             const VU1State &st = m_vu1.state();
                                             uint64_t regs = 1469598103934665603ull;
                                             regs = fnv(st.vf, sizeof(st.vf), regs);
                                             regs = fnv(st.vi, sizeof(st.vi), regs);
                                             regs = fnv(st.acc, sizeof(st.acc), regs);
                                             regs = fnv(&st.q, sizeof(st.q), regs);
                                             regs = fnv(&st.p, sizeof(st.p), regs);
                                             regs = fnv(&st.i, sizeof(st.i), regs);
                                             regs = fnv(&st.mac, sizeof(st.mac), regs);
                                             regs = fnv(&st.clip, sizeof(st.clip), regs);
                                             regs = fnv(&st.status, sizeof(st.status), regs);
                                             const uint64_t mem = fnv(m_memory.getVU1Data(), PS2_VU1_DATA_SIZE, 1469598103934665603ull);
                                             std::fprintf(s_trace, "%llu start=%04x cycles=%llu end=%04x regs=%016llx mem=%016llx kick=%016llx\n",
                                                          static_cast<unsigned long long>(s_traced), startPC,
                                                          static_cast<unsigned long long>(st.cycles - cyclesBefore), st.pc,
                                                          static_cast<unsigned long long>(regs), static_cast<unsigned long long>(mem),
                                                          static_cast<unsigned long long>(g_legendiaVu1KickHash));
                                             if (++s_traced == s_traceMax)
                                                 std::fflush(s_trace);
                                         }
                                     }
                                     {
                                         static int s_vu1Log = 0; // [legendia] debug trace
                                         static const bool s_vu1LogOn = std::getenv("PS2X_VU1_LOG") != nullptr; // [legendia] not per program
                                         if (s_vu1LogOn && s_vu1Log++ < 64)
                                             std::cerr << "[vu1:mscal] start=0x" << std::hex << startPC << " top=0x" << top
                                                       << " itop=0x" << itop << " endPc=0x" << m_vu1.state().pc << std::dec
                                                       << " cycles=" << (m_vu1.state().cycles - cyclesBefore)
                                                       << " ebit=" << m_vu1.state().ebit << " D=" << m_vu1.state().stoppedByD
                                                       << " T=" << m_vu1.state().stoppedByT << std::endl;
                                     }
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                         (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                         (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                         (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    m_memory.setVu1MscntCallback([this](uint32_t top, uint32_t itop)
                                 {
                                     // [legendia] On the feed thread the EE context is not touched: FBRST comes from when the
                                     // job was queued, and the gate only queues jobs whose VPU_STAT effect is nil (D/T stops off,
                                     // D/T bits clear), so the write-back below is skipped there.
                                     const bool onFeed = m_memory.onFeedThread();
                                     R5900Context *cpuContext = nullptr;
                                     if (!onFeed)
                                     {
                                         cpuContext = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                                         if (!cpuContext)
                                             cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onFeed ? m_memory.feedJobFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     // [legendia] MSCNT continues the stopped program; it runs through the compiled traces
                                     // too (when the pipeline is empty) and PS2X_VU1_VERIFY checks it in lockstep like MSCAL.
                                     static const bool s_verify = std::getenv("PS2X_VU1_VERIFY") != nullptr;
                                     static const bool s_compiled = !(std::getenv("PS2X_VU1_COMPILED") && std::getenv("PS2X_VU1_COMPILED")[0] == '0');
                                     static const bool s_memo = !(std::getenv("PS2X_VU1_MEMO") && std::getenv("PS2X_VU1_MEMO")[0] == '0');
                                     extern uint64_t g_legendiaVu1KickHash;
                                     extern bool g_legendiaVu1SuppressKick;
                                     const uint64_t cyclesBefore = m_vu1.state().cycles;
                                     std::unique_ptr<VU1Interpreter> candidate;
                                     std::vector<uint8_t> candidateMem;
                                     uint64_t candidateKick = 0u;
                                     if (s_verify)
                                     {
                                         candidate = std::make_unique<VU1Interpreter>(m_vu1);
                                         candidate->setTimingMemo(true);
                                         candidate->setCompiled(s_compiled);
                                         candidateMem.assign(m_memory.getVU1Data(), m_memory.getVU1Data() + PS2_VU1_DATA_SIZE);
                                         g_legendiaVu1KickHash = 0u;
                                         g_legendiaVu1SuppressKick = true;
                                         candidate->resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE, candidateMem.data(), PS2_VU1_DATA_SIZE,
                                                           m_gs, &m_memory, top, itop, kVu1CycleBudget);
                                         g_legendiaVu1SuppressKick = false;
                                         candidateKick = g_legendiaVu1KickHash;
                                     }
                                     g_legendiaVu1KickHash = 0u;
                                     m_vu1.setTimingMemo(s_memo && !s_verify);
                                     const bool deps = vu1DepsBegin();
                                     m_vu1.setCompiled(s_compiled && !s_verify && !deps);
                                     const bool shadow = legendia_shadow::active() && !std::getenv("PS2X_INTERP_NOVU1");
                                     if (shadow && m_memory.consumeShadowResync())
                                         legendia_shadow::syncState(m_vu1.state());
                                     {
                                         legendia_interp::ScopedTarget target(shadow ? legendia_interp::Target::Main
                                                                                     : legendia_interp::Target::Both);
                                         const auto t0 = vu1TimeBegin();
                                         const uint64_t depsCycles0 = m_vu1.state().cycles;
                                         const uint32_t depsPc = m_vu1.state().pc;
                                         m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                      m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                      m_gs, &m_memory, top, itop, kVu1CycleBudget);
                                         vu1TimeEnd(t0);
                                         if (deps)
                                             vu1DepsEnd(1u, depsPc, m_vu1.state(), top, itop, m_vu1.state().cycles - depsCycles0);
                                     }
                                     if (shadow)
                                         runVu1Shadow(0u, top, itop, true);
                                     if (candidate)
                                     {
                                         static uint64_t s_checked = 0u, s_bad = 0u;
                                         const VU1State &r = m_vu1.state();
                                         const VU1State &c = candidate->state();
                                         const char *what = nullptr;
                                         if (std::memcmp(r.vf, c.vf, sizeof(r.vf)) != 0) what = "vf";
                                         else if (std::memcmp(r.vi, c.vi, sizeof(r.vi)) != 0) what = "vi";
                                         else if (std::memcmp(r.acc, c.acc, sizeof(r.acc)) != 0) what = "acc";
                                         else if (std::memcmp(&r.q, &c.q, 4) != 0 || std::memcmp(&r.p, &c.p, 4) != 0 || std::memcmp(&r.i, &c.i, 4) != 0) what = "q/p/i";
                                         else if (r.mac != c.mac || r.clip != c.clip || ((r.status ^ c.status) & legendiaVu1StatusObservableMask()) != 0u) what = "flags";
                                         else if (r.pc != c.pc || r.stoppedByD != c.stoppedByD || r.stoppedByT != c.stoppedByT) what = "end pc";
                                         else if (r.cycles - cyclesBefore != c.cycles - cyclesBefore) what = "cycles";
                                         else if (std::memcmp(m_memory.getVU1Data(), candidateMem.data(), PS2_VU1_DATA_SIZE) != 0) what = "VU data memory";
                                         else if (g_legendiaVu1KickHash != candidateKick) what = "XGKICK packets";
                                         ++s_checked;
                                         if (what && s_bad++ < 20)
                                             std::cerr << "[vu1 mscnt verify] MISMATCH (" << what << ") program #" << s_checked << " pc=0x" << std::hex << r.pc << std::dec << std::endl;
                                         if ((s_checked % 20000u) == 0u)
                                             std::cerr << "[vu1 mscnt verify] checked=" << s_checked << " mismatches=" << s_bad << std::endl;
                                     }
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                         (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                         (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                         (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    // [legendia] The VIF1/GIF feed (VIF1, VU1, PATH1-3 and the GS frontend) on its own thread, on unless
    // PS2X_VU1_THREAD=0 (PS2Memory::syncFeed). A job may run asynchronously only when its effect on the EE context is known in
    // advance: VU1 D/T stops disabled in FBRST and the D/T bits of VPU_STAT clear (then a program leaves them
    // clear). Off while PS2X_VU1_VERIFY runs (the verifier uses global hashes serially).
    m_memory.setFeedGate([this](uint32_t &fbrst)
                         {
                             R5900Context *ctx = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                             if (!ctx)
                                 ctx = &m_cpuContext;
                             fbrst = ctx->vu0_fbrst;
                             return (fbrst & 0x0C00u) == 0u && (ctx->vu0_vpu_stat & 0x0600u) == 0u; });
    {
        const char *v = std::getenv("PS2X_VU1_THREAD");
        if (!(v && v[0] == '0') && std::getenv("PS2X_VU1_VERIFY") == nullptr) // on unless PS2X_VU1_THREAD=0
            m_memory.startFeedThread();
    }
    resetIop();
    m_vu0.reset();
    m_vu1.reset();

    m_boundRdram = rdram;
    m_boundGSVram = gsVram;
    return true;
}

namespace
{
    // [legendia] Pad recording and replay, keyed by the guest vblank at which the game reads the pad, so a replay
    // feeds the game the same input at the same game time whatever the host speed.
    //   PS2X_PAD_RECORD=<file>  writes "<vblank> <buttons> <rx> <ry> <lx> <ly> [<poll>]" (hex) whenever what the game
    //                           reads changes (from boot; start from the same memory card to replay it). <poll> is the
    //                           pad read within that vblank (written when not 0): the IOP's pad driver can read more
    //                           than once per vblank, and a change between two reads must replay at the same read.
    //   PS2X_PAD_REPLAY=<file>  the game reads the recorded state instead of the host's until the recording's last
    //                           line, then the host's input (and PS2X_AUTOPAD/PADCTL) again.
    // A recording with the header line "# reads=game" was made with the pad looked at when the game reads it
    // (ps2x/iop/host_pad.h padReadsByGame), and plays back that way; one without it was made with one look a vblank
    // by the pad driver, and plays back that way. PS2X_PAD_READS=vblank|game (debug) chooses otherwise.
    PS2Runtime *g_padRecordRuntime = nullptr;
    std::mutex g_padRecordMutex;
    std::FILE *g_padRecordFile = nullptr;
    uint64_t g_padRecordLast = UINT64_MAX;
    struct PadReplayEntry
    {
        uint64_t vblank;
        uint32_t poll; // read within the vblank (older recordings: the entry's order within its vblank)
        ps2x::iop::HostPadState state;
    };
    std::vector<PadReplayEntry> g_padReplay;
    size_t g_padReplayIndex = 0;
    bool g_padReplayByGame = false; // the recording's header says so
    bool g_padReplayEnded = false;
    uint64_t g_padPollVblank = UINT64_MAX; // the vblank of the last pad read, and the reads within it
    uint32_t g_padPollIndex = 0;

    bool padEntryDue(const PadReplayEntry &e, uint64_t vblank, uint32_t poll)
    {
        return e.vblank < vblank || (e.vblank == vblank && e.poll <= poll);
    }

    uint64_t packPad(const ps2x::iop::HostPadState &s)
    {
        return s.buttons | (uint64_t(s.rx) << 16) | (uint64_t(s.ry) << 24) | (uint64_t(s.lx) << 32) | (uint64_t(s.ly) << 40);
    }

    void padRecordHook(ps2x::iop::HostPadState &state)
    {
        const uint64_t vblank = g_padRecordRuntime->iopViewVSyncTick(); // [legendia] the IOP's view (IOP thread)
        std::lock_guard<std::mutex> lock(g_padRecordMutex);
        if (vblank != g_padPollVblank)
        {
            g_padPollVblank = vblank;
            g_padPollIndex = 0u;
        }
        else
            ++g_padPollIndex;
        if (!g_padReplay.empty() && !g_padReplayEnded)
        {
            while (g_padReplayIndex + 1 < g_padReplay.size() && padEntryDue(g_padReplay[g_padReplayIndex + 1], vblank, g_padPollIndex))
                ++g_padReplayIndex;
            if (vblank >= g_padReplay.back().vblank)
            {
                g_padReplayEnded = true;
                std::fprintf(stderr, "[pad replay] vblank %llu: end of the recording, host input from here\n",
                             static_cast<unsigned long long>(vblank));
            }
            else if (padEntryDue(g_padReplay[g_padReplayIndex], vblank, g_padPollIndex))
                state = g_padReplay[g_padReplayIndex].state;
            else
                state = ps2x::iop::HostPadState{};
        }
        if (g_padRecordFile)
        {
            const uint64_t packed = packPad(state);
            if (packed != g_padRecordLast)
            {
                g_padRecordLast = packed;
                std::fprintf(g_padRecordFile, "%llu %04x %02x %02x %02x %02x", static_cast<unsigned long long>(vblank),
                             state.buttons, state.rx, state.ry, state.lx, state.ly);
                if (g_padPollIndex != 0u)
                    std::fprintf(g_padRecordFile, " %x", g_padPollIndex);
                std::fputc('\n', g_padRecordFile);
                std::fflush(g_padRecordFile);
            }
        }
    }

    // [legendia] Emulated RTC (ps2x/iop/host_clock.h): the start time plus guest vblanks at 60000/1001 Hz.
    std::time_t g_rtcStart = 0;
    std::time_t guestClock()
    {
        const uint64_t vblanks = g_padRecordRuntime ? g_padRecordRuntime->iopViewVSyncTick() : 0u;
        return g_rtcStart + static_cast<std::time_t>(vblanks * 1001u / 60000u);
    }

    void setupPadRecording(PS2Runtime *runtime)
    {
        g_padRecordRuntime = runtime;
        // The RTC's start: a replay's recorded one, else PS2X_RTC_START=<unix seconds>, else the host clock now.
        g_rtcStart = std::time(nullptr);
        if (const char *v = std::getenv("PS2X_RTC_START"); v && *v)
            g_rtcStart = static_cast<std::time_t>(std::strtoll(v, nullptr, 10));
        if (const char *path = std::getenv("PS2X_PAD_REPLAY"); path && path[0])
        {
            if (std::FILE *f = std::fopen(path, "r"))
            {
                char line[128];
                while (std::fgets(line, sizeof(line), f))
                {
                    long long rtc = 0;
                    if (std::strncmp(line, "# reads=game", 12) == 0)
                    {
                        g_padReplayByGame = true;
                        continue;
                    }
                    if (std::sscanf(line, "# rtc=%lld", &rtc) == 1)
                    {
                        g_rtcStart = static_cast<std::time_t>(rtc);
                        continue;
                    }
                    unsigned long long v = 0;
                    unsigned int b = 0, rx = 0, ry = 0, lx = 0, ly = 0, poll = 0;
                    const int fields = line[0] != '#' ? std::sscanf(line, "%llu %x %x %x %x %x %x", &v, &b, &rx, &ry, &lx, &ly, &poll) : 0;
                    if (fields >= 6)
                    {
                        // Without a poll field: the entry's order within its vblank (older recordings).
                        if (fields < 7)
                        {
                            poll = 0u;
                            for (auto it = g_padReplay.rbegin(); it != g_padReplay.rend() && it->vblank == v; ++it)
                                poll = std::max(poll, it->poll + 1u);
                        }
                        ps2x::iop::HostPadState st;
                        st.buttons = static_cast<uint16_t>(b);
                        st.rx = static_cast<uint8_t>(rx);
                        st.ry = static_cast<uint8_t>(ry);
                        st.lx = static_cast<uint8_t>(lx);
                        st.ly = static_cast<uint8_t>(ly);
                        g_padReplay.push_back({v, poll, st});
                    }
                }
                std::fclose(f);
            }
            std::fprintf(stderr, "[pad replay] %zu entries from %s, last at vblank %llu\n", g_padReplay.size(), path,
                         static_cast<unsigned long long>(g_padReplay.empty() ? 0 : g_padReplay.back().vblank));
        }
        bool byGame = g_padReplay.empty() || g_padReplayByGame;
        if (const char *v = std::getenv("PS2X_PAD_READS"); v && v[0])
            byGame = v[0] == 'g';
        ps2x::iop::setPadReadsByGame(byGame);
        std::fprintf(stderr, "[pad] the input is looked at %s\n", byGame ? "when the game reads it" : "once a vblank");
        if (const char *path = std::getenv("PS2X_PAD_RECORD"); path && path[0])
        {
            g_padRecordFile = std::fopen(path, "w");
            if (g_padRecordFile)
                std::fprintf(g_padRecordFile, "# legendia pad recording: vblank buttons rx ry lx ly\n# rtc=%lld\n%s",
                             static_cast<long long>(g_rtcStart), byGame ? "# reads=game\n" : "");
            std::fprintf(stderr, "[pad record] %s %s\n", g_padRecordFile ? "writing" : "cannot write", path);
        }
        if (g_padRecordFile || !g_padReplay.empty())
            ps2x::iop::setHostPadHook(&padRecordHook);
        ps2x::iop::setGuestClock(&guestClock);
        ps2x::iop::setDiscReadHook(&texrep::noteDiscRead); // [legendia] (gs/pc/texpack/preload.h)
        std::fprintf(stderr, "[rtc] start=%lld\n", static_cast<long long>(g_rtcStart));
    }
}

// [legendia] The EE pad stubs (Kernel/Stubs/Pad.cpp) read the host pad too; they go through the same recording.
void legendiaApplyPadHook(ps2x::iop::HostPadState &state)
{
    if (g_padRecordFile || !g_padReplay.empty())
        padRecordHook(state);
}

bool PS2Runtime::initialize(const char *title)
{
    try
    {
        setupPadRecording(this); // [legendia]
        if (!m_memory.initialize())
        {
            std::cerr << "Failed to initialize PS2 memory" << std::endl;
            return false;
        }

        if (!syncCoreSubsystems())
        {
            std::cerr << "Failed to bind runtime core subsystems" << std::endl;
            return false;
        }
#if defined(PLATFORM_VITA)
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title); // raylib vita does not support audio
#else
        // [legendia] PS2X_HEADLESS=1: hidden window and muted audio for automated test runs.
        const char *headlessEnv = std::getenv("PS2X_HEADLESS");
        const bool headless = headlessEnv && headlessEnv[0] != '\0' && headlessEnv[0] != '0';
#if PS2X_HOST_SDL3
        // [legendia] docs/plan.md 1c: the window and input are SDL3's (the GPU GS presents to its own swapchain on it);
        // raylib is only the audio device here.
        if (!host::init(title, HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, headless))
            return false;
#else
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | (headless ? FLAG_WINDOW_HIDDEN : 0));
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title);
        SetExitKey(KEY_NULL); // [legendia] Esc is mapped to Circle; don't let raylib close the window on it
#endif
        InitAudioDevice();
        if (headless)
            SetMasterVolume(0.0f);
        m_audioBackend.setAudioReady(IsAudioDeviceReady());
#endif
#if PS2X_HOST_SDL3
        // [legendia] The debug UI (rlImGui) draws into raylib's window, which the SDL3 host does not have; it is not
        // available here until it is moved to Dear ImGui's SDL3/Vulkan backends (docs/journal/graphics.md
        // "Phase 1c: own Vulkan swapchain, SDL3 host").
        if (m_debugUiInitCallback)
            std::fprintf(stderr, "[host] debug UI not available with the SDL3 host\n");
        if (false)
#else
        SetTargetFPS(60);
        if (m_debugUiInitCallback)
#endif
        {
            m_debugUiInitCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = true;
        }

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed to initialize PS2 runtime: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "Failed to initialize PS2 runtime: unknown exception" << std::endl;
    }

    return false;
}

// [legendia] Frame interpolation (legendia/frame_interpolation.h): the shadow VU1 runs the same program on the shadow data memory
// (the in-between transform blocks) after the real one; its XGKICK packets go only to the shadow GS. It never touches
// VPU_STAT or the EE.
void PS2Runtime::runVu1Shadow(uint32_t startPC, uint32_t top, uint32_t itop, bool resume)
{
    // On the shadow thread (legendia/shadow_pipeline.h), with the D/T bits the real program ran with.
    legendia_shadow::run(startPC, top, itop, resume, m_vu1.state().dBitEnabled, m_vu1.state().tBitEnabled);
}
