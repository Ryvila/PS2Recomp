// [legendia] VU1 recompiler, stage 2: precompiled traces.
//
// A VU1 program's timing depends only on the path it takes (each program starts with an empty pipeline), so the
// interpreter's scheduler can be run abstractly ahead of time. A trace is compiled for a (pc, abstract pipeline state)
// pair: the state holds every register's ready time relative to the current cycle (what calculatePairReadyCycle reads,
// as in timingKey) plus the list of queued commits (which register lanes, flags or stores land how many cycles ahead).
// From it the trace is a straight list of ops: stalls are constant tick counts, instruction fields are constants,
// results of delayed writes go to a small ring indexed by the cycle they land in and are copied to the registers by
// commit ops placed at exactly that cycle. Flags are computed per instruction with the same arithmetic as the
// interpreter; the flag pipeline, write queues, sequence numbers and shadow copies of run() are gone.
//
// Traces end where the path depends on data (conditional branch, JR, an XGKICK that may have to wait for the previous
// transfer) and are linked to their successors lazily. Anything a trace does not support (EFU, D/T bits, a branch in
// a delay slot, ...) hands the program over to the interpreter: the abstract state and the ring are materialized into
// the interpreter's own queues and run() continues, so a handover is always possible. Traces operate on the
// interpreter's VU1State, so the result is checked exactly against the interpreter with PS2X_VU1_VERIFY=1.
#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "ps2_softfloat.h"
#include "ps2_softfloat_simd.h"
#include "vu_host_float.h"
#include "../gs/pc/model/model_program_ref.h"
#include "../gs/pc/model/model_draw.h"

#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>


#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace
{
    constexpr uint8_t laneBit(uint32_t c) { return static_cast<uint8_t>(1u << (3u - c)); }

    // Same as vuFloatToInt in ps2_vu1_upper.cpp.
    int32_t vuFloatToIntC(float value, float scale)
    {
        const double scaled = static_cast<double>(value) * static_cast<double>(scale);
        if (scaled >= static_cast<double>(std::numeric_limits<int32_t>::max()))
            return std::numeric_limits<int32_t>::max();
        if (scaled <= static_cast<double>(std::numeric_limits<int32_t>::min()))
            return std::numeric_limits<int32_t>::min();
        return static_cast<int32_t>(scaled);
    }

    bool envFlag(const char *name, bool fallback)
    {
        const char *v = std::getenv(name);
        if (!v || !*v)
            return fallback;
        return v[0] != '0';
    }
    uint32_t envU32(const char *name, uint32_t fallback)
    {
        const char *v = std::getenv(name);
        return (v && *v) ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : fallback;
    }
}

struct Vu1Compiled
{
    using VU = VU1Interpreter;
    using Decoded = VU1Interpreter::DecodedInstructionPair;

    // ---------------------------------------------------------------- abstract pipeline state
    // Commit kinds in the order commitReadyPipelines applies them (the Q commit sits between FLAG and STORE).
    enum Kind : uint8_t
    {
        K_FLAG = 0,
        K_STORE = 1,
        K_VF = 2,
        K_VI = 3,
        K_ACC = 4
    };
    enum FlagWrite : uint8_t
    {
        W_MAC = 1,
        W_STATUS = 2,
        W_STICKY = 4,
        W_CLIP = 8
    };
    struct Pend
    {
        uint8_t land = 0;  // cycles until it lands (>= 1 at a pair's issue point)
        uint8_t kind = 0;
        uint8_t reg = 0;   // VF/VI register
        uint8_t lanes = 0; // VF/ACC: lanes still latest; VI: 1 while latest
        uint8_t sub = 0;   // VF: 0 upper / 1 lower ring slot; VI: 0 latency-1 / 1 latency-4 slot; FLAG: 1 = values in ring
        uint8_t wr = 0;    // FLAG: FlagWrite bits
        uint16_t seq = 0;  // issue order
        uint32_t imm = 0;  // FLAG constant (FSSET sticky bits, FCSET clip)
    };
    struct State
    {
        uint8_t vfReady[32][4]{};
        uint8_t viReady[16]{};
        uint8_t accReady[4]{};
        uint8_t fdivValid = 0, fdivReady = 0, efuRes = 0;
        uint8_t backupValid = 0, backupReg = 0;
        uint8_t ebit = 0;        // E bit seen: the program ends after the next pair
        uint8_t kickChecked = 0; // the XGKICK pair at this pc already waited for the previous transfer
        uint8_t dtEnabled = 0;   // bit 0: D bits halt (FBRST DE), bit 1: T bits halt (TE); pairs with an enabled bit hand over
        uint8_t inflight = 0;        // a branch whose delay slot is the pair at this pc (Branch kind)
        uint16_t inflightTarget = 0; // its static target (BR_ALWAYS/BR_COND; JR's is in Exec::target)
        uint16_t nextSeq = 0;
        std::vector<Pend> pend;
    };

    static std::string keyOf(uint32_t pc, State &s)
    {
        // Canonical form: entries in issue order, numbered from 0.
        std::sort(s.pend.begin(), s.pend.end(), [](const Pend &a, const Pend &b) { return a.seq < b.seq; });
        for (size_t i = 0; i < s.pend.size(); ++i)
            s.pend[i].seq = static_cast<uint16_t>(i);
        s.nextSeq = static_cast<uint16_t>(s.pend.size());
        std::string key;
        key.reserve(4 + 128 + 16 + 4 + 8 + s.pend.size() * 10);
        key.append(reinterpret_cast<const char *>(&pc), 4);
        key.append(reinterpret_cast<const char *>(s.vfReady), sizeof(s.vfReady));
        key.append(reinterpret_cast<const char *>(s.viReady), sizeof(s.viReady));
        key.append(reinterpret_cast<const char *>(s.accReady), sizeof(s.accReady));
        const uint8_t misc[8] = {s.fdivValid, s.fdivReady, s.efuRes, s.backupValid, s.backupReg, s.ebit, s.kickChecked, s.dtEnabled};
        key.append(reinterpret_cast<const char *>(misc), sizeof(misc));
        key.push_back(static_cast<char>(s.inflight));
        key.append(reinterpret_cast<const char *>(&s.inflightTarget), 2);
        for (const Pend &p : s.pend)
        {
            const uint8_t b[6] = {p.land, p.kind, p.reg, p.lanes, p.sub, p.wr};
            key.append(reinterpret_cast<const char *>(b), sizeof(b));
            key.append(reinterpret_cast<const char *>(&p.imm), 4);
        }
        return key;
    }

    // ---------------------------------------------------------------- runtime
    struct Cell
    {
        float vf[2][4];
        float acc[4];
        int32_t vi[2];
        uint32_t mac, status, sticky, clip;
        uint32_t stAddr;
        uint32_t stWords[4];
        uint8_t stMask;
    };
    struct Exec
    {
        VU &vu;
        VU1State &s;
        uint8_t *data;
        uint32_t dataSize;
        Cell ring[8]{};
        float q = 0.0f; // FDIV result in flight
        uint32_t qDi = 0u;
        int32_t backup = 0; // old value of the VI register a branch in the next pair reads (readBranchVi)
        bool taken = false;
        uint32_t target = 0;
        uint32_t pcMask = 0x3FFFu; // microAddressMask()
        float scratch[4]{};
        // [legendia] A generated self-loop trace runs its next iteration itself while run() would have chosen the same
        // trace again: the program's budget end, and selfLoop off when PS2X_VU1_CMAXTRACES counts traces.
        uint64_t budgetEnd = ~0ull;
        bool selfLoop = true;
        // [legendia] Set by a generated function that returns from another trace of its loop than the one it was
        // called for: the branch directions (next[k]) from that trace to the one whose exit run() handles, -1 ended.
        const int8_t *endPath = nullptr;
    };
    struct Op;
    using Fn = void (*)(Exec &, const Op &);
    struct Op
    {
        Fn fn = nullptr;
        uint8_t a = 0, b = 0, c = 0, d = 0, e = 0;
        uint8_t vfm = 0; // 1: VF result goes to the ring (0: discarded)
        uint8_t vim = 0; // VI result: 0 none, 1 ring slot 0 (latency 1), 2 ring slot 1 (latency 4)
        uint8_t bk = 0;  // save this VI register's committed value for the next pair's branch
        uint32_t imm = 0;
    };

    enum Exit : uint8_t
    {
        X_END,
        X_COND,
        X_JR,
        X_KICK,
        X_CONT,
        X_HANDOFF
    };
    enum Branch : uint8_t
    {
        BR_NONE,
        BR_ALWAYS,
        BR_COND,
        BR_JR
    };
    struct Trace
    {
        uint32_t pc = 0;
        State entry;
        std::vector<Op> ops;
        uint32_t cycles = 0; // static cycles of the trace (budget check)
        uint8_t exit = X_HANDOFF;
        uint32_t nextPc[2] = {0, 0};
        Trace *next[2] = {nullptr, nullptr};
        State exitState;
        // X_END / X_HANDOFF: a branch in flight (X_HANDOFF in a delay slot, X_END pending after the last pair);
        // X_END with endResolved: the last pair was a delay slot and br decides the end pc.
        uint8_t br = BR_NONE;
        uint32_t brTarget = 0;
        bool endResolved = false;
        std::vector<std::pair<uint32_t, Trace *>> jr;
        std::vector<Trace *> kick;
        uint32_t handoffWhy = 0;
        // [legendia] Stage 3: the same ops compiled into a C++ function (generated by PS2X_VU1_GEN, built in).
        void (*native)(Exec &) = nullptr;
    };

    // Traces per micro memory image: the game re-uploads the same microcode often (new generation, same bytes),
    // so images are told apart by a hash of their contents, computed when the generation changes.
    struct CodeCache
    {
        std::unordered_map<std::string, std::unique_ptr<Trace>> traces;
        Trace *startTrace[4][0x800] = {};
    };
    uint64_t generation = UINT64_MAX;
    std::unordered_map<uint64_t, std::unique_ptr<CodeCache>> caches;
    CodeCache *cur = nullptr;
    uint32_t maxPairs = 0;
    uint32_t codeBytes = 0x4000u, pcMask = 0x3FFFu; // per unit: VU1 16 KB / 0x3FFF, VU0 4 KB / 0x0FFF
    const char *unitName = "vu1";
    uint32_t maxTraces = 0; // PS2X_VU1_CMAXTRACES: hand over after this many traces per program (bisecting aid)
    bool configured = false;
    bool stats = false;
    // statistics
    uint64_t stPrograms = 0, stEnded = 0, stHandoffs = 0, stKickWaits = 0, stCompiled = 0, stCompileNs = 0;
    uint64_t stPairsCompiled = 0, stGenerations = 0;
    uint64_t stOpLoopRuns = 0; // [legendia] trace runs without a built-in C++ function (phase 2 target: 0)
    std::map<uint32_t, uint64_t> stHandoffAt; // (pc << 8 | reason) -> count

    uint64_t curHash = 0; // [legendia] FNV-1a of the current micro memory image (native trace lookup)
    void selectCode(const uint8_t *code, uint32_t size)
    {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < size; ++i)
            h = (h ^ code[i]) * 1099511628211ull;
        curHash = h;
        auto it = caches.find(h);
        if (it == caches.end())
        {
            if (caches.size() >= 64u)
                caches.clear();
            // [legendia] debug: PS2X_VU1_IMAGE_DIR=<dir> writes each new micro memory image as <unit>_<hash>.bin.
            if (const char *dir = std::getenv("PS2X_VU1_IMAGE_DIR"); dir && *dir)
            {
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/%s_%016llx.bin", dir, unitName, static_cast<unsigned long long>(h));
                if (std::FILE *f = std::fopen(path, "wb"))
                {
                    std::fwrite(code, 1, size, f);
                    std::fclose(f);
                }
            }
            it = caches.emplace(h, std::make_unique<CodeCache>()).first;
        }
        cur = it->second.get();
    }

    // ---------------------------------------------------------------- ops: timing and commits
    static void opTick(Exec &x, const Op &o)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
        {
            vu.m_cycle += o.imm;
            return;
        }
        for (uint32_t i = 0; i < o.imm; ++i)
        {
            ++vu.m_cycle;
            vu.progressXgkick();
        }
    }
    static void opTickEnter(Exec &x, const Op &o) // o.imm plain cycles, then the next cycle without its PATH1 step
    {
        opTick(x, o);
        ++x.vu.m_cycle;
    }
    static void opProgress(Exec &x, const Op &)
    {
        if (x.vu.m_xgkick.active)
            x.vu.progressXgkick();
    }
    static void opFlushKick(Exec &x, const Op &)
    {
        // [legendia] The rest of the transfer in one go, and the cycles it takes cycle by cycle.
        x.vu.m_cycle += x.vu.finishXgkickNow();
    }
    static Cell &now(Exec &x) { return x.ring[x.vu.m_cycle & 7u]; }
    // [legendia] Generated traces (stage 4): opTick's n plain cycles from cycle `at`, each with its PATH1 step while
    // an XGKICK runs (the counter itself is only written for the transfer), and opProgress' step at cycle `at`.
    static void vu1Ticks(Exec &x, uint64_t at, uint32_t n)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
            return;
        vu.m_cycle = at;
        for (uint32_t i = 0; i < n; ++i)
        {
            ++vu.m_cycle;
            vu.progressXgkick();
        }
    }
    // [legendia] Stage 5 traces: the PATH1 steps of `n` cycles ending at cycle `last`, run together where the trace
    // next writes VU data memory, kicks or ends (PATH1 only reads that memory, and nothing else in a trace sees how
    // far it has come), instead of a check and a call every cycle.
    static void vu1Kick(Exec &x, uint64_t last, uint32_t n)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = last;
            vu.m_xgkick.cycleCredit += n;
            if (vu.m_xgkick.cycleCredit >= 2u) // a qword per two cycles: below that there is nothing to copy
                vu.progressXgkickCycles(0u);
        }
    }
    // [legendia] At a trace's end: the PATH1 cycles are only counted. The next trace of the same program runs at once
    // and nothing else writes VU data memory in between; run() copies what is due (kickCatchUp) before anything else
    // could: the interpreter, a wait for PATH1, the program's end.
    static void vu1KickCount(Exec &x, uint64_t last, uint32_t n)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = last;
            vu.m_xgkick.cycleCredit += n;
        }
    }
    static void kickCatchUp(VU &vu)
    {
        if (vu.m_xgkick.active && vu.m_xgkick.cycleCredit >= 2u)
            vu.progressXgkickCycles(0u);
    }
    // [legendia] Before a store commits (cell `c`): the PATH1 cycles so far are only counted, and copied only when the
    // store lands on a qword PATH1 has the credit to have read by now (the next credit/2 qwords from where it is):
    // everywhere else the store cannot change what PATH1 reads, so the copy can wait for the next kick, end or such a
    // store. Most stores miss, so most of these cost an add and a compare instead of a call.
    static void vu1KickStore(Exec &x, uint64_t last, uint32_t n, const Cell &c)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
            return;
        vu.m_cycle = last;
        vu.m_xgkick.cycleCredit += n;
        const uint32_t pending = vu.m_xgkick.cycleCredit / 2u;
        if (pending == 0u || c.stAddr + 16u > x.dataSize)
            return;
        const uint32_t nq = x.dataSize / 16u; // 1024 (VU1) or 256 (VU0): a power of two
        const uint32_t q0 = ((vu.m_xgkick.sourceAddress + vu.m_xgkick.copiedBytes) / 16u) & (nq - 1u);
        const uint32_t d = (c.stAddr / 16u + nq - q0) & (nq - 1u);
        if (d < pending)
            vu.progressXgkickCycles(0u);
    }
    static void vu1Step(Exec &x, uint64_t at)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = at;
            vu.progressXgkick();
        }
    }
    // [legendia] Where an op's delayed results land and where a commit reads them. The op loop indexes the ring with
    // the current cycle; generated traces pass the cells resolved at translation time (locals inside a trace, the
    // ring only across trace boundaries), so no ring indexing or cycle counting is left in their code.
    struct RingA
    {
        Exec &x;
        Cell &now() const { return x.ring[x.vu.m_cycle & 7u]; }
        Cell &p1() const { return x.ring[(x.vu.m_cycle + 1u) & 7u]; }
        Cell &p4() const { return x.ring[(x.vu.m_cycle + 4u) & 7u]; }
        float *scratch() const { return x.scratch; }
    };
    struct FixA
    {
        Cell *n, *a1, *a4;
        float *sc;
        Cell &now() const { return *n; }
        Cell &p1() const { return *a1; }
        Cell &p4() const { return *a4; }
        float *scratch() const { return sc; }
    };
    template <class A>
    static void opCVf_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        float *dst = x.s.vf[o.a];
        const float *src = c.vf[o.c];
        if (o.b & 8u) dst[0] = src[0];
        if (o.b & 4u) dst[1] = src[1];
        if (o.b & 2u) dst[2] = src[2];
        if (o.b & 1u) dst[3] = src[3];
    }
    static void opCVf(Exec &x, const Op &o) { opCVf_(x, o, RingA{x}); }
    template <class A>
    static void opCVf4_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        std::memcpy(x.s.vf[o.a], a.now().vf[o.c], 16);
    }
    static void opCVf4(Exec &x, const Op &o) { opCVf4_(x, o, RingA{x}); }
    template <class A>
    static void opCVi_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.s.vi[o.a] = static_cast<int16_t>(a.now().vi[o.c]); }
    static void opCVi(Exec &x, const Op &o) { opCVi_(x, o, RingA{x}); }
    template <class A>
    static void opCAcc_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        if (o.b & 8u) x.s.acc[0] = c.acc[0];
        if (o.b & 4u) x.s.acc[1] = c.acc[1];
        if (o.b & 2u) x.s.acc[2] = c.acc[2];
        if (o.b & 1u) x.s.acc[3] = c.acc[3];
    }
    static void opCAcc(Exec &x, const Op &o) { opCAcc_(x, o, RingA{x}); }
    template <class A>
    static void opCFlagRing_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        VU1State &s = x.s;
        if (o.a & W_MAC)
            s.mac = c.mac;
        if (o.a & W_STATUS)
        {
            const uint32_t current = c.status & 0xFu;
            s.status = (s.status & 0xFF0u) | current | ((current | c.sticky) << 6);
        }
        if (o.a & W_CLIP)
            s.clip = c.clip;
    }
    static void opCFlagRing(Exec &x, const Op &o) { opCFlagRing_(x, o, RingA{x}); }
    template <class A>
    static void opCFlagConst_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        VU1State &s = x.s;
        if (o.a & W_STICKY)
            s.status = (s.status & 0x03Fu) | (o.imm & 0xFC0u);
        if (o.a & W_CLIP)
            s.clip = o.imm;
    }
    static void opCFlagConst(Exec &x, const Op &o) { opCFlagConst_(x, o, RingA{x}); }
    template <class A>
    static void opCQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        VU1State &s = x.s;
        s.q = x.q;
        const uint32_t currentDi = x.qDi & 0x30u;
        s.status = (s.status & 0xFCFu) | currentDi | (currentDi << 6);
    }
    static void opCQ(Exec &x, const Op &o) { opCQ_(x, o, RingA{x}); }
    template <class A>
    static void opCStore_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        if (c.stAddr + 16u <= x.dataSize)
        {
            uint32_t oldWords[4];
            std::memcpy(oldWords, x.data + c.stAddr, sizeof(oldWords));
            for (uint32_t k = 0; k < 4u; ++k)
                if (c.stMask & laneBit(k))
                    oldWords[k] = c.stWords[k];
            std::memcpy(x.data + c.stAddr, oldWords, sizeof(oldWords));
        }
    }
    static void opCStore(Exec &x, const Op &o) { opCStore_(x, o, RingA{x}); }

    // ---------------------------------------------------------------- ops: upper
    enum UF
    {
        F_ADD,
        F_SUB,
        F_MADD,
        F_MSUB,
        F_MUL,
        F_OPMSUB,
        F_OPMULA
    };
    enum UT
    {
        T_BC,
        T_Q,
        T_I,
        T_VEC
    };
    template <class A>
    static float *vfOut(Exec &, const Op &o, A a, uint32_t unit)
    {
        return o.vfm ? a.p4().vf[unit] : a.scratch();
    }

    // [legendia] SIMD helpers for the FMAC ops (bit c of a lane mask = lane c, i.e. x, y, z, w).
    static constexpr uint32_t kRev4[16] = {0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE, 0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF};
    static void vuStoreLanes(float *out, __m128 v, uint32_t laneMask) // write lanes in laneMask (bit c = lane c)
    {
        if (laneMask == 0xFu)
        {
            _mm_storeu_ps(out, v);
            return;
        }
        const __m128i m = _mm_setr_epi32((laneMask & 1u) ? -1 : 0, (laneMask & 2u) ? -1 : 0, (laneMask & 4u) ? -1 : 0, (laneMask & 8u) ? -1 : 0);
        _mm_storeu_ps(out, _mm_blendv_ps(_mm_loadu_ps(out), v, _mm_castsi128_ps(m)));
    }
    // [legendia] The exact model for the lanes the fast paths do not cover (slow: result and flags; slowSticky: the
    // product's sticky flags). Out of line, so that the compiled traces only carry the fast paths.
    template <int F>
    static __declspec(noinline) __m128 fmacSlowLanes(__m128 vs, __m128 t, __m128 accv, __m128 value, uint32_t slow, uint32_t slowSticky,
                                                     uint32_t &zf, uint32_t &sf, uint32_t &uf, uint32_t &of, uint32_t &stickyBits)
    {
        constexpr bool cross = F == F_OPMSUB || F == F_OPMULA;
        alignas(16) uint32_t ls[4], lt[4], la[4], lr[4];
        _mm_store_si128(reinterpret_cast<__m128i *>(ls), _mm_castps_si128(vs));
        _mm_store_si128(reinterpret_cast<__m128i *>(lt), _mm_castps_si128(t));
        _mm_store_si128(reinterpret_cast<__m128i *>(la), _mm_castps_si128(accv));
        _mm_store_si128(reinterpret_cast<__m128i *>(lr), _mm_castps_si128(value));
        constexpr int kind = F == F_ADD ? 0 : F == F_SUB ? 1 : (F == F_MUL || F == F_OPMULA) ? 2 : F == F_MADD ? 3 : 4;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            const uint32_t bit = 1u << c;
            if (((slow | slowSticky) & bit) == 0u)
                continue;
            uint8_t pf = 0u;
            ps2sf::Result lane = ps2sf::vuFmacLane(kind, la[c], ls[c], lt[c], pf);
            if (slowSticky & bit)
                stickyBits |= pf;
            if ((slow & bit) == 0u)
                continue;
            if (cross && c == 3u)
                lane = {0u, false, false};
            lr[c] = lane.bits;
            const uint8_t f = ps2sf::vuFlags(lane);
            zf = (zf & ~bit) | ((f & 1u) ? bit : 0u);
            sf = (sf & ~bit) | ((f & 2u) ? bit : 0u);
            uf |= (f & 4u) ? bit : 0u;
            of |= (f & 8u) ? bit : 0u;
        }
        return _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(lr)));
    }

    template <int F, int T, bool ToAcc, class A>
    static void opFmac_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const VU1State &s = x.s;
        Cell &fc = a.p4();
        float *out = ToAcc ? a.p1().acc : (o.vfm ? fc.vf[0] : a.scratch());
        const uint8_t dest = o.a, fs = o.b, ft = o.c;
        constexpr bool cross = F == F_OPMSUB || F == F_OPMULA;
        constexpr bool productSum = F == F_MADD || F == F_MSUB || F == F_OPMSUB;
        const bool needMac = (o.e & 1u) == 0u; // cleared by flagLiveness when no MAC read sees this result
        // [legendia] The PS2's FMAC arithmetic (ps2_softfloat.h), the same as VU1Interpreter::calculateFmacPs2Result:
        // raw operand words, the smaller addend cut below one guard bit, the Booth multiplier, truncation, overflow
        // to +-0x7FFFFFFF and underflow to +-0 with their flags. All four lanes go through the SIMD fast paths of
        // ps2_softfloat_simd.h (proven there); the lanes in dest they do not cover go through
        // the exact model one by one. Only lanes in dest are written and flagged.
        __m128 vs = _mm_loadu_ps(s.vf[fs]);
        __m128 t;
        if (T == T_VEC)
            t = _mm_loadu_ps(s.vf[ft]);
        else if (T == T_BC)
            t = _mm_set1_ps(s.vf[ft][o.d]);
        else if (T == T_Q)
            t = _mm_set1_ps(s.q);
        else
            t = _mm_set1_ps(s.i);
        if (cross)
        {
            vs = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1)); // lanes 1, 2, 0, 3
            t = _mm_shuffle_ps(t, t, _MM_SHUFFLE(3, 1, 0, 2));    // lanes 2, 0, 1, 3
        }
        const __m128 accv = _mm_loadu_ps(s.acc);
        const uint32_t laneMask = kRev4[dest & 0xFu]; // bit c = lane c
        if (!vuhf::exact())
        {
            // [legendia] PC arithmetic (vu_host_float.h): host SSE on four lanes, operands and results kept in the
            // PS2's range, flags from the result.
            vuhf::Flags rf, pf;
            const __m128 hs = vuhf::operand(vs), ht = vuhf::operand(t);
            __m128 value;
            uint32_t stickyBits = 0u;
            if (F == F_ADD)
                value = vuhf::add(hs, ht, rf);
            else if (F == F_SUB)
                value = vuhf::sub(hs, ht, rf);
            else if (F == F_MUL || F == F_OPMULA)
                value = vuhf::mul(hs, ht, rf);
            else
            {
                const __m128 prod = vuhf::mul(hs, ht, pf);
                const __m128 ha = vuhf::operand(accv);
                value = F == F_MADD ? vuhf::add(ha, prod, rf) : vuhf::sub(ha, prod, rf);
                stickyBits = ((pf.z & laneMask) ? 1u : 0u) | ((pf.s & laneMask) ? 2u : 0u) | ((pf.u & laneMask) ? 4u : 0u) |
                             ((pf.o & laneMask) ? 8u : 0u);
            }
            if (cross) // lane 3 of OPMSUB/OPMULA is an exact 0
            {
                value = _mm_blend_ps(value, _mm_setzero_ps(), 0x8);
                rf.z |= 0x8u;
                rf.s &= 0x7u;
                rf.u &= 0x7u;
                rf.o &= 0x7u;
            }
            vuStoreLanes(out, value, laneMask);
            const uint32_t zf = rf.z & laneMask, sf = rf.s & laneMask, uf = rf.u & laneMask, of = rf.o & laneMask;
            if (dest != 0u)
            {
                fc.mac = needMac ? (kRev4[zf] | (kRev4[sf] << 4) | (kRev4[uf] << 8) | (kRev4[of] << 12)) : 0u;
                fc.status = (zf ? 1u : 0u) | (sf ? 2u : 0u) | (uf ? 4u : 0u) | (of ? 8u : 0u);
                fc.sticky = stickyBits;
            }
            return;
        }
        uint32_t ok = 0u, prodOk = 0xFu;
        __m128 r, prod = _mm_setzero_ps();
        // Only the lanes in dest have to come out of the fast paths right.
        if (F == F_ADD)
            r = ps2sf::simd::add(vs, t, ok, laneMask);
        else if (F == F_SUB)
            r = ps2sf::simd::sub(vs, t, ok, laneMask);
        else if (F == F_MUL || F == F_OPMULA)
            r = ps2sf::simd::mul(vs, t, ok, laneMask);
        else
        {
            prod = ps2sf::simd::mul(vs, t, prodOk, laneMask);
            uint32_t sumOk = 0u;
            r = F == F_MADD ? ps2sf::simd::add(accv, prod, sumOk, laneMask) : ps2sf::simd::sub(accv, prod, sumOk, laneMask);
            ok = sumOk & prodOk;
        }
        // Lanes in ok carry the PS2 result without overflow or underflow: their flags are zero (magnitude 0) and sign,
        // and a product lane in prodOk adds only those to the sticky bits. The other lanes in dest go through the
        // exact model one by one.
        const uint32_t laneOk = productSum ? (ok & prodOk) : ok;
        __m128 value = cross ? _mm_blend_ps(r, _mm_setzero_ps(), 0x8) : r;
        const __m128i vi = _mm_castps_si128(value);
        uint32_t zf = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(vi, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()))));
        uint32_t sf = static_cast<uint32_t>(_mm_movemask_ps(value));
        uint32_t uf = 0u, of = 0u, stickyBits = 0u;
        if (productSum)
        {
            const __m128i pi = _mm_castps_si128(prod);
            const uint32_t pz = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(pi, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()))));
            const uint32_t ps = static_cast<uint32_t>(_mm_movemask_ps(prod));
            const uint32_t m = laneMask & prodOk;
            stickyBits = ((pz & m) ? 1u : 0u) | ((ps & m) ? 2u : 0u);
        }
        // Lane 3 of OPMSUB/OPMULA is the exact 0 whatever its product: ok for the result.
        const uint32_t fastLanes = laneOk | (cross ? 0x8u : 0u);
        const uint32_t slow = laneMask & ~fastLanes;
        const uint32_t slowSticky = productSum ? (laneMask & ~prodOk) : 0u; // product flags from the model
        if (slow | slowSticky)
            value = fmacSlowLanes<F>(vs, t, accv, value, slow, slowSticky, zf, sf, uf, of, stickyBits);
        zf &= laneMask;
        sf &= laneMask;
        vuStoreLanes(out, value, laneMask);
        uint32_t mac = 0u;
        if (needMac)
            mac = kRev4[zf] | (kRev4[sf] << 4) | (kRev4[uf] << 8) | (kRev4[of] << 12);
        const uint32_t status = (zf ? 1u : 0u) | (sf ? 2u : 0u) | (uf ? 4u : 0u) | (of ? 8u : 0u);
        const uint32_t sticky = stickyBits;
        if (dest != 0u)
        {
            fc.mac = mac;
            fc.status = status;
            fc.sticky = sticky;
        }
    }
    template <int F, int T, bool ToAcc>
    static void opFmac(Exec &x, const Op &o) { opFmac_<F, T, ToAcc>(x, o, RingA{x}); }

    template <bool IsMax, int T, class A>
    static void opMaxMin_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        // [legendia] The raw words compared as sign-magnitude integers; one operand is returned unchanged.
        const VU1State &s = x.s;
        float *out = vfOut(x, o, a, 0);
        const uint8_t dest = o.a, fs = o.b, ft = o.c;
        const __m128 vs = _mm_loadu_ps(s.vf[fs]);
        const __m128 t = T == T_VEC ? _mm_loadu_ps(s.vf[ft]) : _mm_set1_ps(T == T_BC ? s.vf[ft][o.d] : s.i);
        vuStoreLanes(out, IsMax ? ps2sf::simd::max(vs, t) : ps2sf::simd::min(vs, t), kRev4[dest & 0xFu]);
    }
    template <bool IsMax, int T>
    static void opMaxMin(Exec &x, const Op &o) { opMaxMin_<IsMax, T>(x, o, RingA{x}); }
    template <int Kind, class A> // Kind 0..3: ITOF0/4/12/15
    static void opItof_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((o.a & laneBit(c)) == 0u)
                continue;
            int32_t iv;
            std::memcpy(&iv, &x.s.vf[o.b][c], 4);
            if (Kind == 0)
                out[c] = static_cast<float>(iv);
            else if (Kind == 1)
                out[c] = static_cast<float>(iv) / 16.0f;
            else if (Kind == 2)
                out[c] = static_cast<float>(iv) / 4096.0f;
            else
                out[c] = static_cast<float>(iv) / 32768.0f;
        }
    }
    template <int Kind>
    static void opItof(Exec &x, const Op &o) { opItof_<Kind>(x, o, RingA{x}); }
    template <int Kind, class A> // Kind 0..3: FTOI0/4/12/15
    static void opFtoi_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        static constexpr float kScale[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((o.a & laneBit(c)) == 0u)
                continue;
            const int32_t iv = vuFloatToIntC(x.vu.normalizeOperand(x.s.vf[o.b][c]), kScale[Kind]);
            std::memcpy(&out[c], &iv, 4);
        }
    }
    template <int Kind>
    static void opFtoi(Exec &x, const Op &o) { opFtoi_<Kind>(x, o, RingA{x}); }
    template <class A>
    static void opAbs_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.a & laneBit(c))
            {
                uint32_t w; // [legendia] ABS clears the sign bit of the raw word
                std::memcpy(&w, &x.s.vf[o.b][c], 4);
                w &= 0x7FFFFFFFu;
                std::memcpy(&out[c], &w, 4);
            }
    }
    static void opAbs(Exec &x, const Op &o) { opAbs_(x, o, RingA{x}); }
    template <class A>
    static void opClip_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const VU1State &s = x.s;
        uint32_t wBits = 0u;
        std::memcpy(&wBits, &s.vf[o.c][3], sizeof(wBits));
        const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
        const auto exceeds = [limit](float value, uint32_t signMask)
        {
            uint32_t bits = 0u;
            std::memcpy(&bits, &value, sizeof(bits));
            bits ^= signMask;
            int32_t orderedBits = 0;
            std::memcpy(&orderedBits, &bits, sizeof(orderedBits));
            return orderedBits > limit;
        };
        const float *v = s.vf[o.b];
        uint32_t flags = 0u;
        if (exceeds(v[0], 0x00000000u)) flags |= 0x01u;
        if (exceeds(v[0], 0x80000000u)) flags |= 0x02u;
        if (exceeds(v[1], 0x00000000u)) flags |= 0x04u;
        if (exceeds(v[1], 0x80000000u)) flags |= 0x08u;
        if (exceeds(v[2], 0x00000000u)) flags |= 0x10u;
        if (exceeds(v[2], 0x80000000u)) flags |= 0x20u;
        VU &vu = x.vu;
        vu.m_workingClip = ((vu.m_workingClip << 6) | (flags & 0x3Fu)) & 0xFFFFFFu;
        a.p4().clip = vu.m_workingClip;
    }
    static void opClip(Exec &x, const Op &o) { opClip_(x, o, RingA{x}); }
    template <class A>
    static void opSetI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { std::memcpy(&x.s.i, &o.imm, 4); }
    static void opSetI(Exec &x, const Op &o) { opSetI_(x, o, RingA{x}); }

    // ---------------------------------------------------------------- ops: lower
    template <class A>
    static void viOut(Exec &x, const Op &o, A a, int32_t value)
    {
        if (o.vim == 1u)
            a.p1().vi[0] = value;
        else if (o.vim == 2u)
            a.p4().vi[1] = value;
        if (o.bk)
            x.backup = x.s.vi[o.bk];
    }
    static uint32_t laneComp(uint8_t dest)
    {
        if (dest & 0x8u) return 0u;
        if (dest & 0x4u) return 1u;
        if (dest & 0x2u) return 2u;
        return 3u;
    }
    template <class A>
    static void loadVf(Exec &x, const Op &o, A a, uint32_t addr)
    {
        float *out = vfOut(x, o, a, 1);
        if (addr + 16u <= x.dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, x.data + addr, 16);
            for (uint32_t c = 0; c < 4u; ++c)
                if (o.c & laneBit(c))
                    out[c] = tmp[c];
        }
        else
        {
            for (uint32_t c = 0; c < 4u; ++c)
                if (o.c & laneBit(c))
                    out[c] = x.s.vf[o.a][c];
        }
    }
    template <class A>
    static void store(Exec &x, A a, uint32_t addr, const uint32_t words[4], uint8_t mask)
    {
        Cell &c = a.p1();
        c.stAddr = addr + 16u <= x.dataSize ? addr : 0xFFFFFF00u;
        std::memcpy(c.stWords, words, 16);
        c.stMask = mask;
    }
    // LQ: a = vfT, b = viS, c = dest, imm = offset
    template <class A>
    static void opLQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
    }
    static void opLQ(Exec &x, const Op &o) { opLQ_(x, o, RingA{x}); }
    // SQ: b = vfS, a = viT, c = dest
    template <class A>
    static void opSQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.a] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
    }
    static void opSQ(Exec &x, const Op &o) { opSQ_(x, o, RingA{x}); }
    static int32_t loadViWord(Exec &x, uint32_t addr, uint8_t dest, int32_t old)
    {
        if (addr + 16u > x.dataSize)
            return old;
        uint32_t v;
        std::memcpy(&v, x.data + addr + laneComp(dest) * 4u, 4);
        return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
    }
    // ILW: a = viT, b = viS, c = dest
    template <class A>
    static void opILW_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        viOut(x, o, a, loadViWord(x, addr, o.c, x.s.vi[o.a]));
    }
    static void opILW(Exec &x, const Op &o) { opILW_(x, o, RingA{x}); }
    // ISW: a = viT, b = viS, c = dest
    template <class A>
    static void opISW_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.a] & 0xFFFF));
        const uint32_t words[4] = {val, val, val, val};
        store(x, a, addr, words, o.c);
    }
    static void opISW(Exec &x, const Op &o) { opISW_(x, o, RingA{x}); }
    template <class A>
    static void opIADDIU_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm))); }
    static void opIADDIU(Exec &x, const Op &o) { opIADDIU_(x, o, RingA{x}); }
    template <class A>
    static void opISUBIU_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] - static_cast<int16_t>(o.imm))); }
    static void opISUBIU(Exec &x, const Op &o) { opISUBIU_(x, o, RingA{x}); }
    template <class A>
    static void opFCEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip & 0xFFFFFFu) == o.imm) ? 1 : 0); }
    static void opFCEQ(Exec &x, const Op &o) { opFCEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFCAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip & o.imm) != 0u) ? 1 : 0); }
    static void opFCAND(Exec &x, const Op &o) { opFCAND_(x, o, RingA{x}); }
    template <class A>
    static void opFCOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip | o.imm) == 0xFFFFFFu) ? 1 : 0); }
    static void opFCOR(Exec &x, const Op &o) { opFCOR_(x, o, RingA{x}); }
    template <class A>
    static void opFCSET_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.vu.m_workingClip = o.imm & 0xFFFFFFu; }
    static void opFCSET(Exec &x, const Op &o) { opFCSET_(x, o, RingA{x}); }
    template <class A>
    static void opFSEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.status & 0xFFFu) == o.imm) ? 1 : 0); }
    static void opFSEQ(Exec &x, const Op &o) { opFSEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFSAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>((x.s.status & 0xFFFu) & o.imm)); }
    static void opFSAND(Exec &x, const Op &o) { opFSAND_(x, o, RingA{x}); }
    template <class A>
    static void opFSOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>((x.s.status & 0xFFFu) | o.imm)); }
    static void opFSOR(Exec &x, const Op &o) { opFSOR_(x, o, RingA{x}); }
    template <class A>
    static void opFMEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.mac & 0xFFFFu) == static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) ? 1 : 0); }
    static void opFMEQ(Exec &x, const Op &o) { opFMEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFMAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.mac & static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b])))); }
    static void opFMAND(Exec &x, const Op &o) { opFMAND_(x, o, RingA{x}); }
    template <class A>
    static void opFMOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.mac | static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b])))); }
    static void opFMOR(Exec &x, const Op &o) { opFMOR_(x, o, RingA{x}); }
    template <class A>
    static void opFCGET_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.clip & 0x0FFFu)); }
    static void opFCGET(Exec &x, const Op &o) { opFCGET_(x, o, RingA{x}); }
    template <class A>
    static void opViConst_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(o.imm)); } // BAL/JALR link
    static void opViConst(Exec &x, const Op &o) { opViConst_(x, o, RingA{x}); }
    static int32_t branchVi(const Exec &x, uint8_t mode, uint8_t reg)
    {
        return mode == 0u ? 0 : mode == 1u ? x.backup : x.s.vi[reg];
    }
    // JR/JALR: b = viS, d = read mode; JALR also links through vim/imm
    template <class A>
    static void opJR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        x.target = (static_cast<uint32_t>(static_cast<uint16_t>(branchVi(x, o.d, o.b))) * 8u) & x.pcMask;
        if (o.vim)
            viOut(x, o, a, static_cast<int32_t>(o.imm));
    }
    static void opJR(Exec &x, const Op &o) { opJR_(x, o, RingA{x}); }
    // IBxx: b = viS (mode d), a = viT (mode e), c = condition
    template <class A>
    static void opIB_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int16_t s = static_cast<int16_t>(branchVi(x, o.d, o.b));
        const int16_t t = static_cast<int16_t>(branchVi(x, o.e, o.a));
        bool taken = false;
        switch (o.c)
        {
        case 0x28: taken = s == t; break;
        case 0x29: taken = s != t; break;
        case 0x2C: taken = s < 0; break;
        case 0x2D: taken = s > 0; break;
        case 0x2E: taken = s <= 0; break;
        default: taken = s >= 0; break;
        }
        x.taken = taken;
    }
    static void opIB(Exec &x, const Op &o) { opIB_(x, o, RingA{x}); }
    // IADD/ISUB/IAND/IOR: b = viS, c = viT
    template <class A>
    static void opIADD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + x.s.vi[o.c])); }
    static void opIADD(Exec &x, const Op &o) { opIADD_(x, o, RingA{x}); }
    template <class A>
    static void opISUB_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] - x.s.vi[o.c])); }
    static void opISUB(Exec &x, const Op &o) { opISUB_(x, o, RingA{x}); }
    template <class A>
    static void opIAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, x.s.vi[o.b] & x.s.vi[o.c]); }
    static void opIAND(Exec &x, const Op &o) { opIAND_(x, o, RingA{x}); }
    template <class A>
    static void opIOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, x.s.vi[o.b] | x.s.vi[o.c]); }
    static void opIOR(Exec &x, const Op &o) { opIOR_(x, o, RingA{x}); }
    template <class A>
    static void opIADDI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm))); }
    static void opIADDI(Exec &x, const Op &o) { opIADDI_(x, o, RingA{x}); }
    // MOVE/MR32: a = vfT, b = vfS, c = dest
    template <class A>
    static void opMOVE_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = x.s.vf[o.b][c];
    }
    static void opMOVE(Exec &x, const Op &o) { opMOVE_(x, o, RingA{x}); }
    template <class A>
    static void opMR32_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        const float *v = x.s.vf[o.b];
        const float tmp[4] = {v[1], v[2], v[3], v[0]};
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = tmp[c];
    }
    static void opMR32(Exec &x, const Op &o) { opMR32_(x, o, RingA{x}); }
    // LQI/LQD: a = vfT, b = viS, c = dest
    template <class A>
    static void opLQI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int32_t base = x.s.vi[o.b];
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
        if (o.b != 0u)
            viOut(x, o, a, static_cast<int16_t>(base + 1));
    }
    static void opLQI(Exec &x, const Op &o) { opLQI_(x, o, RingA{x}); }
    template <class A>
    static void opLQD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        int32_t base = x.s.vi[o.b];
        if (o.b != 0u)
            base = static_cast<int16_t>(base - 1);
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
        if (o.b != 0u)
            viOut(x, o, a, base);
    }
    static void opLQD(Exec &x, const Op &o) { opLQD_(x, o, RingA{x}); }
    // SQI/SQD: b = vfS, a = viT, c = dest
    template <class A>
    static void opSQI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int32_t base = x.s.vi[o.a];
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
        if (o.a != 0u)
            viOut(x, o, a, static_cast<int16_t>(base + 1));
    }
    static void opSQI(Exec &x, const Op &o) { opSQI_(x, o, RingA{x}); }
    template <class A>
    static void opSQD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        int32_t base = x.s.vi[o.a];
        if (o.a != 0u)
            base = static_cast<int16_t>(base - 1);
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
        if (o.a != 0u)
            viOut(x, o, a, base);
    }
    static void opSQD(Exec &x, const Op &o) { opSQD_(x, o, RingA{x}); }
    static void queueQ(Exec &x, uint32_t bits, uint32_t statusDi)
    {
        std::memcpy(&x.q, &bits, 4);
        x.qDi = statusDi & 0x30u;
    }
    // DIV/SQRT/RSQRT: a = vfT, b = vfS, d = fsf, e = ftf. [legendia] The FDIV unit on the raw words (vu_host_float.h:
    // PC arithmetic, or ps2_softfloat.h with PS2X_VU1_EXACT=1), as VU1Interpreter: status I (0x10) for 0/0 and the root of a negative number, D (0x20) for x/0.
    static uint32_t word(float v)
    {
        uint32_t w;
        std::memcpy(&w, &v, 4);
        return w;
    }
    template <class A>
    static void opDIV_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::fdiv(word(x.s.vf[o.b][o.d]), word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, (d.invalid ? 0x10u : 0u) | (d.divByZero ? 0x20u : 0u));
    }
    static void opDIV(Exec &x, const Op &o) { opDIV_(x, o, RingA{x}); }
    template <class A>
    static void opSQRT_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::fsqrt(word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, d.invalid ? 0x10u : 0u);
    }
    static void opSQRT(Exec &x, const Op &o) { opSQRT_(x, o, RingA{x}); }
    template <class A>
    static void opRSQRT_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::frsqrt(word(x.s.vf[o.b][o.d]), word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, (d.invalid ? 0x10u : 0u) | (d.divByZero ? 0x20u : 0u));
    }
    static void opRSQRT(Exec &x, const Op &o) { opRSQRT_(x, o, RingA{x}); }
    // MTIR: a = viT, b = vfS, d = comp
    template <class A>
    static void opMTIR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t fval;
        std::memcpy(&fval, &x.s.vf[o.b][o.d], 4);
        viOut(x, o, a, static_cast<int32_t>(static_cast<int16_t>(fval & 0xFFFFu)));
    }
    static void opMTIR(Exec &x, const Op &o) { opMTIR_(x, o, RingA{x}); }
    // MFIR: a = vfT, b = viS, c = dest
    template <class A>
    static void opMFIR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        const int32_t val = static_cast<int32_t>(static_cast<int16_t>(x.s.vi[o.b] & 0xFFFF));
        float f;
        std::memcpy(&f, &val, 4);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = f;
    }
    static void opMFIR(Exec &x, const Op &o) { opMFIR_(x, o, RingA{x}); }
    // ILWR/ISWR: a = viT, b = viS, c = dest
    template <class A>
    static void opILWR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) * 16u;
        addr &= (x.dataSize - 1u);
        viOut(x, o, a, loadViWord(x, addr, o.c, x.s.vi[o.a]));
    }
    static void opILWR(Exec &x, const Op &o) { opILWR_(x, o, RingA{x}); }
    template <class A>
    static void opISWR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) * 16u;
        addr &= (x.dataSize - 1u);
        const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.a] & 0xFFFF));
        const uint32_t words[4] = {val, val, val, val};
        store(x, a, addr, words, o.c);
    }
    static void opISWR(Exec &x, const Op &o) { opISWR_(x, o, RingA{x}); }
    template <class A>
    static void opXTOP_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.top & 0x3FFu)); }
    static void opXTOP(Exec &x, const Op &o) { opXTOP_(x, o, RingA{x}); }
    template <class A>
    static void opXITOP_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.itop & 0x3FFu)); }
    static void opXITOP(Exec &x, const Op &o) { opXITOP_(x, o, RingA{x}); }
    template <class A>
    static void opXGKICK_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.vu.startXgkick(static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))); }
    static void opXGKICK(Exec &x, const Op &o) { opXGKICK_(x, o, RingA{x}); }

    // ---------------------------------------------------------------- compiler
    static uint8_t stallOf(const State &S, const Decoded &d)
    {
        uint32_t r = 0;
        const VU::InstructionUsage *usages[2] = {&d.upperUsage, &d.lowerUsage};
        for (const VU::InstructionUsage *u : usages)
        {
            for (uint32_t k = 0; k < u->vfReadCount; ++k)
            {
                const VU::VfAccess &a = u->vfRead[k];
                for (uint32_t c = 0; c < 4u; ++c)
                    if (a.lanes & laneBit(c))
                        r = std::max<uint32_t>(r, S.vfReady[a.reg][c]);
            }
            for (uint32_t bits = u->viRead & 0xFFFEu; bits != 0u; bits &= bits - 1u)
                r = std::max<uint32_t>(r, S.viReady[__builtin_ctz(bits)]);
            for (uint32_t c = 0; c < 4u; ++c)
                if (u->accRead & laneBit(c))
                    r = std::max<uint32_t>(r, S.accReady[c]);
        }
        if (d.lowerUsage.pipeline == VU::PipelineFdiv && S.fdivValid)
            r = std::max<uint32_t>(r, S.fdivReady);
        if (d.lowerUsage.pipeline == VU::PipelineEfu)
            r = std::max<uint32_t>(r, S.efuRes);
        if (d.lowerUsage.waitQ && S.fdivValid)
            r = std::max<uint32_t>(r, S.fdivReady);
        return static_cast<uint8_t>(r);
    }

    static void emit(std::vector<Op> &ops, Fn fn, Op o)
    {
        o.fn = fn;
        ops.push_back(o);
    }
    static void emit(std::vector<Op> &ops, Fn fn) { emit(ops, fn, Op()); }
    static void flushTicks(std::vector<Op> &ops, uint32_t &plain)
    {
        if (plain)
        {
            Op o;
            o.imm = plain;
            emit(ops, opTick, o);
            plain = 0;
        }
    }
    // One cycle boundary: commits landing there (in commitReadyPipelines' order), PATH1's step, then shift.
    static void step(State &S, std::vector<Op> &ops, uint32_t &plain)
    {
        std::vector<const Pend *> landing;
        for (const Pend &p : S.pend)
            if (p.land == 1u)
                landing.push_back(&p);
        std::sort(landing.begin(), landing.end(), [](const Pend *a, const Pend *b)
                  { return a->kind != b->kind ? a->kind < b->kind : a->seq < b->seq; });
        const bool qCommit = S.fdivValid && S.fdivReady <= 1u;
        std::vector<Op> commits;
        bool qDone = false;
        auto emitQ = [&]()
        {
            if (qCommit && !qDone)
            {
                emit(commits, opCQ);
                qDone = true;
            }
        };
        for (const Pend *p : landing)
        {
            if (p->kind != K_FLAG)
                emitQ();
            Op o;
            switch (p->kind)
            {
            case K_FLAG:
                if (p->sub)
                {
                    o.a = p->wr & (W_MAC | W_STATUS | W_CLIP);
                    if (o.a)
                        emit(commits, opCFlagRing, o);
                }
                else
                {
                    o.a = p->wr & (W_STICKY | W_CLIP);
                    o.imm = p->imm;
                    if (o.a)
                        emit(commits, opCFlagConst, o);
                }
                break;
            case K_STORE:
                emit(commits, opCStore);
                break;
            case K_VF:
                if (p->lanes)
                {
                    o.a = p->reg;
                    o.b = p->lanes;
                    o.c = p->sub;
                    emit(commits, p->lanes == 0xFu ? opCVf4 : opCVf, o);
                }
                break;
            case K_VI:
                if (p->lanes)
                {
                    o.a = p->reg;
                    o.c = p->sub;
                    emit(commits, opCVi, o);
                }
                break;
            case K_ACC:
                if (p->lanes)
                {
                    o.b = p->lanes;
                    emit(commits, opCAcc, o);
                }
                break;
            }
        }
        emitQ();
        if (commits.empty())
            ++plain;
        else
        {
            Op o;
            o.imm = plain;
            emit(ops, opTickEnter, o);
            plain = 0;
            ops.insert(ops.end(), commits.begin(), commits.end());
            emit(ops, opProgress);
        }
        // shift
        size_t w = 0;
        for (size_t r = 0; r < S.pend.size(); ++r)
        {
            if (S.pend[r].land <= 1u)
                continue;
            S.pend[w] = S.pend[r];
            --S.pend[w].land;
            ++w;
        }
        S.pend.resize(w);
        for (auto &reg : S.vfReady)
            for (uint8_t &v : reg)
                v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        for (uint8_t &v : S.viReady)
            v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        for (uint8_t &v : S.accReady)
            v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        if (S.fdivValid)
        {
            if (S.fdivReady <= 1u)
                S.fdivValid = S.fdivReady = 0u;
            else
                --S.fdivReady;
        }
        S.efuRes = S.efuRes ? static_cast<uint8_t>(S.efuRes - 1u) : 0u;
    }
    static void advance(State &S, std::vector<Op> &ops, uint32_t &plain, uint32_t n)
    {
        for (uint32_t i = 0; i < n; ++i)
            step(S, ops, plain);
    }
    static bool pending(const State &S) { return !S.pend.empty() || S.fdivValid; }

    static void addPend(State &S, Pend p)
    {
        p.seq = S.nextSeq++;
        S.pend.push_back(p);
    }
    static void addVf(State &S, uint8_t reg, uint8_t lanes, uint8_t unit)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_VF && p.reg == reg)
                p.lanes &= static_cast<uint8_t>(~lanes);
        Pend p;
        p.land = 4;
        p.kind = K_VF;
        p.reg = reg;
        p.lanes = lanes;
        p.sub = unit;
        addPend(S, p);
    }
    static void addVi(State &S, uint8_t reg, uint8_t land)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_VI && p.reg == reg)
                p.lanes = 0;
        Pend p;
        p.land = land;
        p.kind = K_VI;
        p.reg = reg;
        p.lanes = 1;
        p.sub = land == 1u ? 0u : 1u;
        addPend(S, p);
    }
    static void addAcc(State &S, uint8_t lanes)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_ACC)
                p.lanes &= static_cast<uint8_t>(~lanes);
        Pend p;
        p.land = 1;
        p.kind = K_ACC;
        p.lanes = lanes;
        addPend(S, p);
    }
    static void addFlag(State &S, uint8_t wr, bool fromRing, uint32_t imm)
    {
        Pend p;
        p.land = 4;
        p.kind = K_FLAG;
        p.wr = wr;
        p.sub = fromRing ? 1u : 0u;
        p.imm = imm;
        addPend(S, p);
    }
    static void addStore(State &S)
    {
        Pend p;
        p.land = 1;
        p.kind = K_STORE;
        addPend(S, p);
    }

    struct PairResult
    {
        uint8_t stall = 0;
        bool ended = false;
        uint8_t branch = BR_NONE;
        uint32_t target = 0;
    };

    // Upper instruction: op + abstract flag entry. Returns false when unsupported.
    static bool emitUpper(const Decoded &d, State &P, std::vector<Op> &ops)
    {
        const uint32_t u = d.upper;
        const uint8_t op = static_cast<uint8_t>(u & 0x3Fu);
        Op o;
        o.a = DEST(u);
        o.b = FS(u);
        o.c = FT(u);
        o.d = static_cast<uint8_t>(u & 3u);
        o.vfm = d.upperUsage.vfWrite.reg != 0u ? 1u : 0u;
        Fn fn = nullptr;
        bool fmacFlags = false;
        if (op < 0x30u)
        {
            static const Fn bcTable[7] = {
                opFmac<F_ADD, T_BC, false>, opFmac<F_SUB, T_BC, false>, opFmac<F_MADD, T_BC, false>,
                opFmac<F_MSUB, T_BC, false>, opMaxMin<true, T_BC>, opMaxMin<false, T_BC>, opFmac<F_MUL, T_BC, false>};
            if (op < 0x1Cu)
            {
                fn = bcTable[op >> 2];
                fmacFlags = (op >> 2) != 4u && (op >> 2) != 5u;
            }
            else
            {
                fmacFlags = true;
                switch (op)
                {
                case 0x1C: fn = opFmac<F_MUL, T_Q, false>; break;
                case 0x1D: fn = opMaxMin<true, T_I>; fmacFlags = false; break;
                case 0x1E: fn = opFmac<F_MUL, T_I, false>; break;
                case 0x1F: fn = opMaxMin<false, T_I>; fmacFlags = false; break;
                case 0x20: fn = opFmac<F_ADD, T_Q, false>; break;
                case 0x21: fn = opFmac<F_MADD, T_Q, false>; break;
                case 0x22: fn = opFmac<F_ADD, T_I, false>; break;
                case 0x23: fn = opFmac<F_MADD, T_I, false>; break;
                case 0x24: fn = opFmac<F_SUB, T_Q, false>; break;
                case 0x25: fn = opFmac<F_MSUB, T_Q, false>; break;
                case 0x26: fn = opFmac<F_SUB, T_I, false>; break;
                case 0x27: fn = opFmac<F_MSUB, T_I, false>; break;
                case 0x28: fn = opFmac<F_ADD, T_VEC, false>; break;
                case 0x29: fn = opFmac<F_MADD, T_VEC, false>; break;
                case 0x2A: fn = opFmac<F_MUL, T_VEC, false>; break;
                case 0x2B: fn = opMaxMin<true, T_VEC>; fmacFlags = false; break;
                case 0x2C: fn = opFmac<F_SUB, T_VEC, false>; break;
                case 0x2D: fn = opFmac<F_MSUB, T_VEC, false>; break;
                case 0x2E: fn = opFmac<F_OPMSUB, T_VEC, false>; break;
                case 0x2F: fn = opMaxMin<false, T_VEC>; fmacFlags = false; break;
                default: return false;
                }
            }
        }
        else if (op >= 0x3Cu)
        {
            const uint8_t sp = static_cast<uint8_t>((u & 3u) | ((u >> 4) & 0x7Cu));
            fmacFlags = true;
            if (sp <= 0x0Fu)
            {
                static const Fn accBc[4] = {opFmac<F_ADD, T_BC, true>, opFmac<F_SUB, T_BC, true>,
                                            opFmac<F_MADD, T_BC, true>, opFmac<F_MSUB, T_BC, true>};
                fn = accBc[sp >> 2];
            }
            else if (sp <= 0x13u)
            {
                static const Fn t[4] = {opItof<0>, opItof<1>, opItof<2>, opItof<3>};
                fn = t[sp & 3u];
                fmacFlags = false;
            }
            else if (sp <= 0x17u)
            {
                static const Fn t[4] = {opFtoi<0>, opFtoi<1>, opFtoi<2>, opFtoi<3>};
                fn = t[sp & 3u];
                fmacFlags = false;
            }
            else if (sp <= 0x1Bu)
                fn = opFmac<F_MUL, T_BC, true>;
            else
            {
                switch (sp)
                {
                case 0x1C: fn = opFmac<F_MUL, T_Q, true>; break;
                case 0x1D: fn = opAbs; fmacFlags = false; break;
                case 0x1E: fn = opFmac<F_MUL, T_I, true>; break;
                case 0x1F: fn = opClip; fmacFlags = false; break;
                case 0x20: fn = opFmac<F_ADD, T_Q, true>; break;
                case 0x21: fn = opFmac<F_MADD, T_Q, true>; break;
                case 0x22: fn = opFmac<F_ADD, T_I, true>; break;
                case 0x23: fn = opFmac<F_MADD, T_I, true>; break;
                case 0x24: fn = opFmac<F_SUB, T_Q, true>; break;
                case 0x25: fn = opFmac<F_MSUB, T_Q, true>; break;
                case 0x26: fn = opFmac<F_SUB, T_I, true>; break;
                case 0x27: fn = opFmac<F_MSUB, T_I, true>; break;
                case 0x28: fn = opFmac<F_ADD, T_VEC, true>; break;
                case 0x29: fn = opFmac<F_MADD, T_VEC, true>; break;
                case 0x2A: fn = opFmac<F_MUL, T_VEC, true>; break;
                case 0x2C: fn = opFmac<F_SUB, T_VEC, true>; break;
                case 0x2D: fn = opFmac<F_MSUB, T_VEC, true>; break;
                case 0x2E: fn = opFmac<F_OPMULA, T_VEC, true>; break;
                case 0x2F:
                case 0x30: return true; // NOP
                default: return false;
                }
            }
            if (fn == opClip)
            {
                emit(ops, fn, o);
                addFlag(P, W_CLIP, true, 0u);
                return true;
            }
        }
        else
            return false;
        emit(ops, fn, o);
        if (fmacFlags && o.a != 0u)
            addFlag(P, W_MAC | W_STATUS, true, 0u);
        return true;
    }

    static uint8_t branchMode(const State &P, uint8_t reg)
    {
        if (reg == 0u)
            return 0u;
        if (P.backupValid && P.backupReg == reg)
            return 1u;
        return 2u;
    }

    // Lower instruction: op + abstract side effects (stores, flag entries, FDIV). vim/bk/vfm come from the caller.
    static bool emitLower(const Decoded &d, uint32_t pc, State &P, std::vector<Op> &ops, PairResult &res,
                          bool delaySlot, Op base, uint32_t pcMask)
    {
        const uint32_t l = d.lower;
        if (l == 0u || l == 0x8000033Cu)
            return true;
        const uint8_t opHi = static_cast<uint8_t>((l >> 25) & 0x7Fu);
        Op o = base;
        const int16_t imm11 = IMM11(l);
        const uint32_t branchTarget = (pc + 8u + static_cast<uint32_t>(static_cast<int32_t>(imm11) * 8)) & pcMask;
        auto isBranch = [](uint8_t h) { return h == 0x20 || h == 0x21 || h == 0x24 || h == 0x25 || h == 0x28 || h == 0x29 || (h >= 0x2C && h <= 0x2F); };
        if (delaySlot && isBranch(opHi))
            return false;
        const uint16_t imm12 = static_cast<uint16_t>((((l >> 21) & 0x1u) << 11) | (l & 0x7FFu));
        switch (opHi)
        {
        case 0x00: o.a = FT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opLQ, o); return true;
        case 0x01: o.b = FS(l); o.a = VIT(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opSQ, o); addStore(P); return true;
        case 0x04: o.a = VIT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opILW, o); return true;
        case 0x05: o.a = VIT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opISW, o); addStore(P); return true;
        case 0x08:
        case 0x09:
        {
            const int16_t imm = static_cast<int16_t>((static_cast<int16_t>(l & 0x7FF)) | ((l >> 10) & 0x7800));
            o.a = VIT(l);
            o.b = VIS(l);
            o.imm = static_cast<uint16_t>(imm);
            emit(ops, opHi == 0x08 ? opIADDIU : opISUBIU, o);
            return true;
        }
        case 0x10: o.imm = l & 0xFFFFFFu; emit(ops, opFCEQ, o); return true;
        case 0x11:
            o.imm = l & 0xFFFFFFu;
            emit(ops, opFCSET, o);
            for (Pend &p : P.pend)
                if (p.kind == K_FLAG && p.land == 4u)
                    p.wr &= static_cast<uint8_t>(~W_CLIP);
            addFlag(P, W_CLIP, false, l & 0xFFFFFFu);
            return true;
        case 0x12: o.imm = l & 0xFFFFFFu; emit(ops, opFCAND, o); return true;
        case 0x13: o.imm = l & 0xFFFFFFu; emit(ops, opFCOR, o); return true;
        case 0x14: o.imm = imm12; emit(ops, opFSEQ, o); return true;
        case 0x15:
            for (Pend &p : P.pend)
                if (p.kind == K_FLAG && p.land == 4u)
                    p.wr &= static_cast<uint8_t>(~W_STATUS);
            addFlag(P, W_STICKY, false, imm12 & 0xFC0u);
            return true;
        case 0x16: o.imm = imm12; emit(ops, opFSAND, o); return true;
        case 0x17: o.imm = imm12; emit(ops, opFSOR, o); return true;
        case 0x18: o.b = VIS(l); emit(ops, opFMEQ, o); return true;
        case 0x1A: o.b = VIS(l); emit(ops, opFMAND, o); return true;
        case 0x1B: o.b = VIS(l); emit(ops, opFMOR, o); return true;
        case 0x1C: emit(ops, opFCGET, o); return true;
        case 0x20:
            res.branch = BR_ALWAYS;
            res.target = branchTarget;
            return true;
        case 0x21:
            o.imm = (pc + 16u) / 8u;
            if (o.vim || o.bk)
                emit(ops, opViConst, o);
            res.branch = BR_ALWAYS;
            res.target = branchTarget;
            return true;
        case 0x24:
        case 0x25:
            o.b = VIS(l);
            o.d = branchMode(P, VIS(l));
            o.imm = (pc + 16u) / 8u;
            if (opHi == 0x24)
                o.vim = 0;
            emit(ops, opJR, o);
            res.branch = BR_JR;
            return true;
        case 0x28:
        case 0x29:
        case 0x2C:
        case 0x2D:
        case 0x2E:
        case 0x2F:
            o.b = VIS(l);
            o.a = VIT(l);
            o.d = branchMode(P, VIS(l));
            o.e = branchMode(P, VIT(l));
            o.c = opHi;
            emit(ops, opIB, o);
            res.branch = BR_COND;
            res.target = branchTarget;
            return true;
        case 0x40:
            break;
        default:
            return false;
        }
        const uint8_t funct = static_cast<uint8_t>(l & 0x3Fu);
        switch (funct)
        {
        case 0x30: o.b = VIS(l); o.c = VIT(l); emit(ops, opIADD, o); return true;
        case 0x31: o.b = VIS(l); o.c = VIT(l); emit(ops, opISUB, o); return true;
        case 0x32:
            o.b = VIS(l);
            o.imm = static_cast<uint16_t>(static_cast<int16_t>(static_cast<int32_t>((l >> 6) & 0x1F) << 27 >> 27));
            emit(ops, opIADDI, o);
            return true;
        case 0x34: o.b = VIS(l); o.c = VIT(l); emit(ops, opIAND, o); return true;
        case 0x35: o.b = VIS(l); o.c = VIT(l); emit(ops, opIOR, o); return true;
        case 0x3C:
        case 0x3D:
        case 0x3E:
        case 0x3F:
            break;
        default:
            return false;
        }
        const uint8_t f2 = static_cast<uint8_t>((l & 0x3u) | ((l >> 4) & 0x7Cu));
        const uint8_t vfT = FT(l), vfS = FS(l), viT = VIT(l), viS = VIS(l), dest = DEST(l);
        switch (f2)
        {
        case 0x30: o.a = vfT; o.b = vfS; o.c = dest; emit(ops, opMOVE, o); return true;
        case 0x31: o.a = vfT; o.b = vfS; o.c = dest; emit(ops, opMR32, o); return true;
        case 0x34: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opLQI, o); return true;
        case 0x36: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opLQD, o); return true;
        case 0x35: o.b = vfS; o.a = viT; o.c = dest; emit(ops, opSQI, o); addStore(P); return true;
        case 0x37: o.b = vfS; o.a = viT; o.c = dest; emit(ops, opSQD, o); addStore(P); return true;
        case 0x38:
        case 0x39:
        case 0x3A:
            o.a = vfT;
            o.b = vfS;
            o.d = static_cast<uint8_t>((l >> 21) & 3u);
            o.e = static_cast<uint8_t>((l >> 23) & 3u);
            emit(ops, f2 == 0x38 ? opDIV : f2 == 0x39 ? opSQRT : opRSQRT, o);
            P.fdivValid = 1u;
            P.fdivReady = f2 == 0x3A ? 13u : 7u;
            return true;
        case 0x3B: return true; // WAITQ
        case 0x3C: o.a = viT; o.b = vfS; o.d = static_cast<uint8_t>((l >> 21) & 3u); emit(ops, opMTIR, o); return true;
        case 0x3D: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opMFIR, o); return true;
        case 0x3E: o.a = viT; o.b = viS; o.c = dest; emit(ops, opILWR, o); return true;
        case 0x3F: o.a = viT; o.b = viS; o.c = dest; emit(ops, opISWR, o); addStore(P); return true;
        case 0x68: emit(ops, opXTOP, o); return true;
        case 0x69: emit(ops, opXITOP, o); return true;
        case 0x6C: o.b = viS; emit(ops, opXGKICK, o); return true;
        default:
            return false;
        }
    }

    // One instruction pair, mirroring run(): stall, execute, queue the delayed writes, mark ready times, end/branch
    // bookkeeping, and the cycle after. Works on copies; returns false when the pair cannot be compiled.
    static bool compilePair(const Decoded &d, uint32_t pc, State &P, std::vector<Op> &ops, uint32_t &plain,
                            bool delaySlot, PairResult &res, float immediate, uint32_t pcMask)
    {
        if (d.upperUsage.reserved || d.lowerUsage.reserved || (d.dBit && (P.dtEnabled & 1u)) || (d.tBit && (P.dtEnabled & 2u)))
            return false;
        const VU::InstructionUsage &uu = d.upperUsage, &lu = d.lowerUsage;
        if (lu.pipeline == VU::PipelineEfu)
            return false;
        res.stall = stallOf(P, d);
        advance(P, ops, plain, res.stall);
        flushTicks(ops, plain);
        P.kickChecked = 0;

        // Writes this pair queues (run(): writtenVi, hasUpperWrite, hasDistinctLowerWrite).
        uint8_t writtenVi = 0u;
        for (uint32_t reg = 1; reg < 16u; ++reg)
            if (lu.viWrite & (1u << reg))
            {
                writtenVi = static_cast<uint8_t>(reg);
                break;
            }
        const VU::VfAccess uw = uu.vfWrite, lw = lu.vfWrite;
        const bool hasUpperWrite = uw.reg != 0u;
        const bool hasLowerWrite = lw.reg != 0u && d.suppressedLowerVf != lw.reg;
        const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lw.reg != uw.reg);
        const uint32_t upperVfLat = uu.vfLatency ? uu.vfLatency : uu.latency;
        const uint32_t lowerVfLat = lu.vfLatency ? lu.vfLatency : lu.latency;
        const uint32_t viLat = lu.viLatency ? lu.viLatency : lu.latency;
        if ((hasUpperWrite && upperVfLat != 4u) || (hasDistinctLowerWrite && lowerVfLat != 4u))
            return false;
        if (writtenVi && viLat != 1u && viLat != 4u)
            return false;

        if (!emitUpper(d, P, ops))
            return false;
        if (d.iBit)
        {
            Op o;
            std::memcpy(&o.imm, &immediate, 4);
            emit(ops, opSetI, o);
        }
        else
        {
            Op base;
            base.vfm = hasDistinctLowerWrite ? 1u : 0u;
            base.vim = writtenVi ? (viLat == 1u ? 1u : 2u) : 0u;
            base.bk = (writtenVi && lu.delaysNextBranchRead) ? writtenVi : 0u;
            if (!emitLower(d, pc, P, ops, res, delaySlot, base, pcMask))
                return false;
        }

        // queueVfWrite (upper, then lower), queueAccWrite, queueViWrite
        if (hasUpperWrite)
            addVf(P, uw.reg, uw.lanes, 0u);
        if (hasDistinctLowerWrite)
            addVf(P, lw.reg, lw.lanes, 1u);
        if (uu.accWrite)
            addAcc(P, uu.accWrite);
        if (writtenVi)
            addVi(P, writtenVi, static_cast<uint8_t>(viLat));
        // The interpreter's queues have fixed sizes; leave overflows to it.
        uint32_t count[5] = {};
        for (const Pend &p : P.pend)
            ++count[p.kind];
        if (count[K_FLAG] > VU::kMaxFlagEntries || count[K_STORE] > VU::kMaxPendingStores ||
            count[K_VF] > VU::kMaxPendingVfWrites || count[K_VI] > VU::kMaxPendingViWrites ||
            count[K_ACC] > VU::kMaxPendingAccWrites)
            return false;

        // markPairWrites
        if (lw.reg != 0u && d.suppressedLowerVf != lw.reg)
            for (uint32_t c = 0; c < 4u; ++c)
                if (lw.lanes & laneBit(c))
                    P.vfReady[lw.reg][c] = static_cast<uint8_t>(lowerVfLat);
        if (uw.reg != 0u)
            for (uint32_t c = 0; c < 4u; ++c)
                if (uw.lanes & laneBit(c))
                    P.vfReady[uw.reg][c] = static_cast<uint8_t>(upperVfLat);
        for (uint32_t reg = 1; reg < 16u; ++reg)
            if (lu.viWrite & (1u << reg))
                P.viReady[reg] = static_cast<uint8_t>(viLat);
        for (uint32_t c = 0; c < 4u; ++c)
            if (uu.accWrite & laneBit(c))
                P.accReady[c] = static_cast<uint8_t>(VU::kAccForwardLatency);
        P.backupValid = (writtenVi && lu.delaysNextBranchRead) ? 1u : 0u;
        P.backupReg = P.backupValid ? writtenVi : 0u;

        if (P.ebit)
            res.ended = true;
        else if (d.eBit)
            P.ebit = 1u;
        advance(P, ops, plain, 1u);
        return true;
    }

    // Flags only where they are read: a MAC or clip commit whose value is overwritten by a later commit before any
    // instruction reads that flag register (within the trace; a trace's last write stays) is dropped, and the FMAC op
    // that produced a dropped MAC value skips assembling it. Status commits stay: their sticky bits accumulate.
    static bool isMacRead(Fn fn) { return fn == opFMEQ || fn == opFMAND || fn == opFMOR; }
    static bool isClipRead(Fn fn) { return fn == opFCEQ || fn == opFCAND || fn == opFCOR || fn == opFCGET; }
    static bool isFmac(Fn fn)
    {
        static const Fn fmacs[] = {
            opFmac<F_ADD, T_BC, false>, opFmac<F_SUB, T_BC, false>, opFmac<F_MADD, T_BC, false>, opFmac<F_MSUB, T_BC, false>,
            opFmac<F_MUL, T_BC, false>, opFmac<F_MUL, T_Q, false>, opFmac<F_MUL, T_I, false>, opFmac<F_ADD, T_Q, false>,
            opFmac<F_MADD, T_Q, false>, opFmac<F_ADD, T_I, false>, opFmac<F_MADD, T_I, false>, opFmac<F_SUB, T_Q, false>,
            opFmac<F_MSUB, T_Q, false>, opFmac<F_SUB, T_I, false>, opFmac<F_MSUB, T_I, false>, opFmac<F_ADD, T_VEC, false>,
            opFmac<F_MADD, T_VEC, false>, opFmac<F_MUL, T_VEC, false>, opFmac<F_SUB, T_VEC, false>, opFmac<F_MSUB, T_VEC, false>,
            opFmac<F_OPMSUB, T_VEC, false>, opFmac<F_ADD, T_BC, true>, opFmac<F_SUB, T_BC, true>, opFmac<F_MADD, T_BC, true>,
            opFmac<F_MSUB, T_BC, true>, opFmac<F_MUL, T_BC, true>, opFmac<F_MUL, T_Q, true>, opFmac<F_MUL, T_I, true>,
            opFmac<F_ADD, T_Q, true>, opFmac<F_MADD, T_Q, true>, opFmac<F_ADD, T_I, true>, opFmac<F_MADD, T_I, true>,
            opFmac<F_SUB, T_Q, true>, opFmac<F_MSUB, T_Q, true>, opFmac<F_SUB, T_I, true>, opFmac<F_MSUB, T_I, true>,
            opFmac<F_ADD, T_VEC, true>, opFmac<F_MADD, T_VEC, true>, opFmac<F_MUL, T_VEC, true>, opFmac<F_SUB, T_VEC, true>,
            opFmac<F_MSUB, T_VEC, true>, opFmac<F_OPMULA, T_VEC, true>};
        for (Fn f : fmacs)
            if (f == fn)
                return true;
        return false;
    }
    static void flagLiveness(std::vector<Op> &ops)
    {
        // Cycle of every op relative to the trace start: the producer of a ring flag commit at cycle c is the
        // FMAC op issued at c - 4 (one upper instruction per cycle).
        std::vector<uint32_t> cyc(ops.size());
        std::unordered_map<uint32_t, size_t> fmacAt;
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
            if (isFmac(o.fn))
                fmacAt[c] = i;
        }
        bool macLive = true, clipLive = true;
        for (size_t i = ops.size(); i-- > 0;)
        {
            Op &o = ops[i];
            if (isMacRead(o.fn))
                macLive = true;
            else if (isClipRead(o.fn))
                clipLive = true;
            else if (o.fn == opCFlagConst && (o.a & W_CLIP))
                clipLive = false;
            else if (o.fn == opCFlagRing)
            {
                if (o.a & W_MAC)
                {
                    if (!macLive)
                    {
                        o.a &= static_cast<uint8_t>(~W_MAC);
                        auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                        if (it != fmacAt.end())
                            ops[it->second].e |= 1u;
                    }
                    macLive = false;
                }
                if (o.a & W_CLIP)
                {
                    if (!clipLive)
                        o.a &= static_cast<uint8_t>(~W_CLIP);
                    clipLive = false;
                }
            }
        }
        ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op &o)
                                 { return o.fn == opCFlagRing && o.a == 0u; }),
                  ops.end());
    }

    // [legendia] Status flag liveness. The status bits are 0-3 ZSUO of the last FMAC result committed, 4-5 I/D of the
    // last FDIV, 6-9 the sticky ORs of 0-3 and 10-11 those of 4-5. Only VU1 programs read them (FSEQ, FSAND, FSOR;
    // nothing outside the VU sees VU1's status here). Backward over a trace from the bits live at its end:
    //   - a ring flag commit with W_STATUS writes 0-3 and ORs into 6-9 (it matters when either is live);
    //   - FSSET (opCFlagConst W_STICKY) sets 6-11;
    //   - the Q commit writes 4-5 and ORs into 10-11;
    //   - FSAND reads its mask, FSOR the bits outside its constant, FSEQ all twelve.
    // With apply, a commit whose status nothing reads drops W_STATUS, and its FMAC (issued 4 cycles earlier in the same
    // trace) does not produce the status (Op::e bit 1). Returns the bits live at the trace's entry.
    // ringNeed (apply only, 5 entries, or null): per cycle 0..4, the status flags (Z/S/U/O, bits 0..3) a commit there
    // of an FMAC issued before the trace (a ring cell from the trace before) leaves live; 0x10 where that cycle's commit
    // belongs to this trace's own FMAC (cycle 4 with an FMAC at cycle 0), so the earlier one is not known.
    static uint32_t statusLiveness(std::vector<Op> &ops, uint32_t liveOut, bool apply, uint8_t *ringNeed = nullptr)
    {
        std::vector<uint32_t> cyc(ops.size());
        std::unordered_map<uint32_t, size_t> fmacAt;
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
            if (isFmac(o.fn))
                fmacAt[c] = i;
        }
        uint32_t live = liveOut & 0xFFFu;
        bool removed = false;
        for (size_t i = ops.size(); i-- > 0;)
        {
            Op &o = ops[i];
            if (o.fn == opFSEQ)
                live = 0xFFFu;
            else if (o.fn == opFSAND)
                live |= o.imm & 0xFFFu;
            else if (o.fn == opFSOR)
                live |= ~o.imm & 0xFFFu;
            else if (o.fn == opCFlagConst && (o.a & W_STICKY))
                live &= ~0xFC0u;
            else if (o.fn == opCQ)
                live &= ~0x030u;
            else if (o.fn == opCFlagRing && (o.a & W_STATUS))
            {
                if (ringNeed && cyc[i] <= 4u)
                {
                    const bool own = cyc[i] >= 4u && fmacAt.count(cyc[i] - 4u);
                    ringNeed[cyc[i]] |= own ? 0x10u : static_cast<uint8_t>((live & 0xFu) | ((live >> 6) & 0xFu));
                }
                if ((live & 0x3CFu) == 0u)
                {
                    if (apply)
                    {
                        o.a &= static_cast<uint8_t>(~W_STATUS);
                        removed = removed || o.a == 0u;
                        auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                        if (it != fmacAt.end())
                            ops[it->second].e |= 2u;
                    }
                }
                else if (apply)
                {
                    // [legendia] Per flag: Z/S/U/O (k = 0..3) is needed when status bit k or its sticky bit 6 + k is
                    // live. The FMAC's bits 2-5 of e mark the flags not needed (the generated code leaves them 0).
                    const uint32_t need = (live & 0xFu) | ((live >> 6) & 0xFu);
                    if (std::getenv("PS2X_VU1_LIVE_DEBUG"))
                        std::fprintf(stderr, "[live]   commit cyc=%u live=%03x fmac=%d\n", cyc[i], live, cyc[i] >= 4u && fmacAt.count(cyc[i] - 4u) ? 1 : 0);
                    auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                    if (it != fmacAt.end())
                        ops[it->second].e |= static_cast<uint8_t>((~need & 0xFu) << 2);
                }
                live &= ~0x00Fu;
            }
        }
        if (removed)
            ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op &o)
                                     { return o.fn == opCFlagRing && o.a == 0u; }),
                      ops.end());
        return live;
    }

    bool closureDone = false; // [legendia] the static closure of the current image ran: later compiles are misses
    Trace *compile(VU &vu, const uint8_t *code, uint32_t pc0, const State &S0)
    {
        if (closureDone)
            std::fprintf(stderr, "[%s static miss] image=%016llx pc=0x%04x pend=%zu inflight=%u kick=%u\n", unitName,
                         static_cast<unsigned long long>(curHash), pc0, S0.pend.size(), S0.inflight, S0.kickChecked);
        const auto t0 = std::chrono::steady_clock::now();
        auto owned = std::make_unique<Trace>();
        Trace *t = owned.get();
        t->pc = pc0;
        t->entry = S0;
        State S = S0;
        uint32_t plain = 0;
        uint64_t cycles = 0;
        uint32_t pc = pc0, pairs = 0;
        uint8_t br = S.inflight;
        uint32_t brTarget = S.inflightTarget;
        bool delaySlot = br != BR_NONE;
        S.inflight = 0;
        S.inflightTarget = 0;
        for (;;)
        {
            const Decoded d = vu.decodeInstructionPair(code, pc);
            const bool isKick = !d.iBit && d.lowerUsage.pipeline == VU::PipelineXgkick;
            bool stop = (pairs >= maxPairs && !delaySlot);
            uint32_t why = 1;
            if (!stop && isKick && !S.kickChecked)
            {
                const uint8_t st = stallOf(S, d);
                advance(S, t->ops, plain, st);
                flushTicks(t->ops, plain);
                cycles += st;
                S.kickChecked = 1u;
                S.inflight = delaySlot ? br : static_cast<uint8_t>(BR_NONE);
                S.inflightTarget = delaySlot ? static_cast<uint16_t>(brTarget) : 0u;
                t->exit = X_KICK;
                t->nextPc[0] = pc;
                t->exitState = S;
                break;
            }
            PairResult res;
            if (!stop)
            {
                State P = S;
                std::vector<Op> po;
                uint32_t pp = plain;
                float immediate = 0.0f;
                if (d.iBit)
                {
                    std::memcpy(&immediate, &d.lower, sizeof(immediate)); // [legendia] I holds the raw word
                }
                if (compilePair(d, pc, P, po, pp, delaySlot, res, immediate, pcMask))
                {
                    S = std::move(P);
                    t->ops.insert(t->ops.end(), po.begin(), po.end());
                    plain = pp;
                }
                else
                {
                    stop = true;
                    why = 3;
                }
            }
            if (stop)
            {
                flushTicks(t->ops, plain);
                t->exit = pairs >= maxPairs && why == 1 ? X_CONT : X_HANDOFF;
                t->nextPc[0] = pc;
                t->exitState = S;
                t->br = delaySlot ? br : BR_NONE;
                t->brTarget = brTarget;
                t->handoffWhy = why;
                break;
            }
            cycles += res.stall + 1u;
            ++pairs;
            const uint32_t next = pc + 8u >= codeBytes ? 0u : pc + 8u; // run(): wraps at the end of micro memory
            if (res.ended)
            {
                while (pending(S))
                {
                    step(S, t->ops, plain);
                    ++cycles;
                }
                flushTicks(t->ops, plain);
                emit(t->ops, opFlushKick);
                t->exit = X_END;
                t->exitState = S;
                if (delaySlot)
                {
                    t->endResolved = true;
                    t->br = br;
                    t->brTarget = brTarget;
                }
                else
                {
                    t->br = res.branch;
                    t->brTarget = res.target;
                }
                t->nextPc[0] = next;
                break;
            }
            if (delaySlot)
            {
                delaySlot = false;
                if (br == BR_ALWAYS)
                {
                    pc = brTarget;
                    br = BR_NONE;
                    continue;
                }
                flushTicks(t->ops, plain);
                t->exitState = S;
                if (br == BR_COND)
                {
                    t->exit = X_COND;
                    t->nextPc[0] = next;
                    t->nextPc[1] = brTarget;
                }
                else
                    t->exit = X_JR;
                break;
            }
            if (res.branch != BR_NONE)
            {
                br = res.branch;
                brTarget = res.target;
                delaySlot = true;
            }
            pc = next;
        }
        flushTicks(t->ops, plain);
        flagLiveness(t->ops);
        t->cycles = static_cast<uint32_t>(std::min<uint64_t>(cycles, 0x7FFFFFFFu));
        stPairsCompiled += pairs;
        ++stCompiled;
        stCompileNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        State keyState = S0;
        const std::string traceKey = keyOf(pc0, keyState);
        attachNative(*t, traceKey);
        cur->traces[traceKey] = std::move(owned);
        return t;
    }

    // ---------------------------------------------------------------- stage 3: traces as C++
    // [legendia] PS2X_VU1_GEN=<dir> writes every compiled trace as a C++ function that calls the same ops with the
    // same (now constant) fields, in the same order, with a compiler barrier between ops so values still pass through
    // memory as in the op loop (no fusing or reordering across ops under /fp:fast). Copied to src/lib/vu/generated/
    // and rebuilt, the functions replace the op loop for traces whose (image hash, key) match.
    // PS2X_VU1_NATIVE=0 ignores them.
    static const char *fnName(Fn f)
    {
        static const std::unordered_map<Fn, const char *> names = []()
        {
            std::unordered_map<Fn, const char *> m;
#define VU1N(fn) m[&fn] = #fn;
#define VU1N_F(F, T, A) m[&opFmac<F, T, A>] = "opFmac<" #F "," #T "," #A ">";
#define VU1N_FT(F) VU1N_F(F, T_BC, false) VU1N_F(F, T_Q, false) VU1N_F(F, T_I, false) VU1N_F(F, T_VEC, false) \
                   VU1N_F(F, T_BC, true) VU1N_F(F, T_Q, true) VU1N_F(F, T_I, true) VU1N_F(F, T_VEC, true)
            VU1N_FT(F_ADD) VU1N_FT(F_SUB) VU1N_FT(F_MADD) VU1N_FT(F_MSUB) VU1N_FT(F_MUL) VU1N_FT(F_OPMSUB) VU1N_FT(F_OPMULA)
            m[&opMaxMin<true, T_BC>] = "opMaxMin<true,T_BC>";
            m[&opMaxMin<false, T_BC>] = "opMaxMin<false,T_BC>";
            m[&opMaxMin<true, T_Q>] = "opMaxMin<true,T_Q>";
            m[&opMaxMin<false, T_Q>] = "opMaxMin<false,T_Q>";
            m[&opMaxMin<true, T_I>] = "opMaxMin<true,T_I>";
            m[&opMaxMin<false, T_I>] = "opMaxMin<false,T_I>";
            m[&opMaxMin<true, T_VEC>] = "opMaxMin<true,T_VEC>";
            m[&opMaxMin<false, T_VEC>] = "opMaxMin<false,T_VEC>";
            m[&opFtoi<0>] = "opFtoi<0>";
            m[&opFtoi<1>] = "opFtoi<1>";
            m[&opFtoi<2>] = "opFtoi<2>";
            m[&opFtoi<3>] = "opFtoi<3>";
            m[&opItof<0>] = "opItof<0>";
            m[&opItof<1>] = "opItof<1>";
            m[&opItof<2>] = "opItof<2>";
            m[&opItof<3>] = "opItof<3>";
            VU1N(opAbs) VU1N(opCAcc) VU1N(opCFlagConst) VU1N(opCFlagRing) VU1N(opCQ) VU1N(opCStore) VU1N(opCVf)
            VU1N(opCVf4) VU1N(opCVi) VU1N(opClip) VU1N(opDIV) VU1N(opFCAND) VU1N(opFCEQ) VU1N(opFCGET) VU1N(opFCOR)
            VU1N(opFCSET) VU1N(opFMAND) VU1N(opFMEQ) VU1N(opFMOR) VU1N(opFSAND) VU1N(opFSEQ) VU1N(opFSOR)
            VU1N(opFlushKick) VU1N(opIADD) VU1N(opIADDI) VU1N(opIADDIU) VU1N(opIAND) VU1N(opIB) VU1N(opILW)
            VU1N(opILWR) VU1N(opIOR) VU1N(opISUB) VU1N(opISUBIU) VU1N(opISW) VU1N(opISWR) VU1N(opJR) VU1N(opLQ)
            VU1N(opLQD) VU1N(opLQI) VU1N(opMFIR) VU1N(opMOVE) VU1N(opMR32) VU1N(opMTIR) VU1N(opProgress) VU1N(opRSQRT)
            VU1N(opSQ) VU1N(opSQD) VU1N(opSQI) VU1N(opSQRT) VU1N(opSetI) VU1N(opTick) VU1N(opTickEnter) VU1N(opViConst)
            VU1N(opXGKICK) VU1N(opXITOP) VU1N(opXTOP)
#undef VU1N_FT
#undef VU1N_F
#undef VU1N
            return m;
        }();
        const auto it = names.find(f);
        return it == names.end() ? nullptr : it->second;
    }

    static std::string hexKey(uint64_t hash, const std::string &key)
    {
        static const char *digits = "0123456789abcdef";
        std::string out;
        out.reserve(17 + key.size() * 2);
        for (int i = 60; i >= 0; i -= 4)
            out.push_back(digits[(hash >> i) & 15u]);
        out.push_back('_');
        for (unsigned char c : key)
        {
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 15u]);
        }
        return out;
    }

    using NativeFn = void (*)(Exec &);
    struct NativeEntry
    {
        const char *key;
        NativeFn fn;
    };
#include "ps2_vu1_native5.inc"
#if __has_include("generated/vu1_native.inc")
#define VU1_NATIVE_BUILT 1
#define VU1_BARRIER() // [legendia] no longer a compiler barrier: with /fp:precise and no contraction, values may stay in registers across ops
#include "generated/vu1_native.inc"
#undef VU1_BARRIER
#ifndef VU1_NATIVE_STATUS_LIVE
#define VU1_NATIVE_STATUS_LIVE 0xFFFu // [legendia] traces generated before the status liveness: all of it is computed
#endif
#else
#define VU1_NATIVE_BUILT 0
#endif

    void attachNative(Trace &t, const std::string &key)
    {
        // [legendia] The generated traces carry the PC arithmetic (stage 5); the exact model runs the op loop.
        static const bool useNative = !(std::getenv("PS2X_VU1_NATIVE") && std::getenv("PS2X_VU1_NATIVE")[0] == '0') && !vuhf::exact();
#if VU1_NATIVE_BUILT
        static const std::unordered_map<std::string, NativeFn> table = []()
        {
            std::unordered_map<std::string, NativeFn> m;
            for (const NativeEntry &e : kNativeTraces)
                m.emplace(e.key, e.fn);
            return m;
        }();
        if (useNative && codeBytes == 0x4000u) // generated code assumes VU1's 16 KB (ps2_vu1_native5.inc)
        {
            const auto it = table.find(hexKey(curHash, key));
            if (it != table.end())
                t.native = it->second;
            else if (unitName[2] == '1')
            {
                // [legendia] Always said: VU1 code outside the statically translated set (an image the game loads
                // later, or an entry not found statically) runs translated at run time. Once per image, so the log
                // shows it without anyone having to ask for it (PS2X_VU1_IMAGE_DIR keeps the image itself).
                static std::unordered_set<uint64_t> s_reported;
                if (s_reported.size() < 64u && s_reported.insert(curHash).second)
                    std::fprintf(stderr, "[vu1] code outside the static translation: image %016llx, first trace %s "
                                         "(translated at run time; PS2X_VU1_IMAGE_DIR=<dir> saves the image)\n",
                                 static_cast<unsigned long long>(curHash), key.c_str());
            }
        }
#else
        (void)useNative;
#endif
        static const char *genDir = std::getenv("PS2X_VU1_GEN");
        if (genDir && !t.native)
        {
            // [legendia] A static closure generates its traces at its end, after the status liveness over all of them.
            if (genDeferred)
                genPending.push_back({&t, hexKey(curHash, key)});
            else
                generate(t, hexKey(curHash, key), genDir);
        }
    }
    std::vector<std::pair<Trace *, std::string>> genPending; // traces of the running static closure, to generate
    uint32_t genStatusLive = 0u;                             // status bits live at any program entry (all closures)
    uint32_t genSelfLoops = 0u;                              // [legendia] generated traces that loop on themselves

    // Generated traces so far (this run plus the built-in ones are distinct keys), written out whole on each new one.
    std::vector<std::pair<std::string, std::string>> genFns; // key, body
    bool genDeferred = false;                                // a static closure writes once at its end
    // [legendia] Stage 4: the generated function is the trace's own code, not a replay of the op loop. Cycles are
    // constants (c0 + k): the cycle counter is only written where hardware outside the VU reads it (PATH1 steps of
    // a running XGKICK, starting one, the end of the trace). Delayed results inside the trace go to local cells chosen
    // here (an op issued at cycle k writes cell k+1 or k+4, a commit at cycle k reads cell k), so they stay in
    // registers; only cells that cross the trace boundary use the ring: results still in flight when the trace
    // starts (cycles 0..4 when the entry state has pending writes) and results landing after its last cycle.
    // Each op is called through its template with those cells (FixA), the same code the op loop runs (RingA).
    // One trace's code for a generated function: its ops on the register locals, delayed results in cells named
    // <pfx>L<k> (or the ring where they cross the trace boundary), fallback ops between @SPILL@ and @RELOAD@ (filled in
    // by the caller with the function's registers), and the cycle counter written after the last op (unless the
    // trace ends draining an XGKICK, which writes it). ok false: an op has no native form (the trace stays on the
    // op loop).
    struct GenBody
    {
        std::string text;
        std::set<int> vfUsed, viUsed, vfWritten, viWritten;
        std::set<uint32_t> locals;
        bool flushes = false;
        bool ok = false;
    };
    GenBody genBody(const Trace &t, const std::string &pfx)
    {
        GenBody g;
        // Static cycle of every op, the trace's last cycle, and whether it ends by draining an XGKICK.
        std::vector<uint32_t> at(t.ops.size());
        uint32_t k = 0;
        for (size_t i = 0; i < t.ops.size(); ++i)
        {
            const Op &o = t.ops[i];
            at[i] = k;
            if (o.fn == opTick)
                k += o.imm;
            else if (o.fn == opTickEnter)
                k += o.imm + 1u;
            else if (o.fn == opFlushKick)
                g.flushes = true;
        }
        const uint32_t kEnd = k;
        const bool entryPending = !t.entry.pend.empty();
        auto cell = [&](uint32_t c) -> std::string
        {
            char b[64];
            if ((entryPending && c <= 4u) || c > kEnd)
                std::snprintf(b, sizeof(b), "&x.ring[(c0 + %uu) & 7u]", c);
            else
            {
                g.locals.insert(c);
                std::snprintf(b, sizeof(b), "&%sL%u", pfx.c_str(), c);
            }
            return b;
        };
        // [legendia] Stage 5 (ps2_vu1_native5.inc): every op as its own code on register locals; an op emit5 does
        // not handle runs its template on the state spilled to VU1State (marked here, filled in by the caller).
        Emit5 e;
        std::string &body = e.out;
        char line[512];
        // PATH1 steps not yet emitted: how many, and the cycle of the last one.
        // kickDeferred: a vu1KickStore since the last vu1Kick may have left counted cycles uncopied.
        uint32_t kickSteps = 0, kickLast = 0;
        bool kickDeferred = false;
        auto flushKick = [&]()
        {
            if (!kickSteps && !kickDeferred)
                return;
            std::snprintf(line, sizeof(line), "    vu1Kick(x, c0 + %uu, %uu);\n", kickLast, kickSteps);
            body += line;
            kickSteps = 0;
            kickDeferred = false;
        };
        for (size_t i = 0; i < t.ops.size(); ++i)
        {
            const Op &o = t.ops[i];
            const uint32_t c = at[i];
            if (o.fn == opTick || o.fn == opTickEnter)
            {
                if (o.imm)
                {
                    kickSteps += o.imm; // as vu1Ticks: cycles c + 1 .. c + imm
                    kickLast = c + o.imm;
                }
                continue;
            }
            if (o.fn == opProgress)
            {
                ++kickSteps;
                kickLast = c;
                continue;
            }
            // Ops that write VU data memory, or start or finish a transfer, see PATH1 where the cycle-by-cycle steps
            // would have left it (an op without a native form, which runs the op loop, too: below).
            if (o.fn == opCStore && kickSteps)
            {
                std::snprintf(line, sizeof(line), "    vu1KickStore(x, c0 + %uu, %uu, %s);\n", kickLast, kickSteps, cellRef(cell(c)).c_str());
                body += line;
                kickSteps = 0;
                kickDeferred = true;
            }
            if (o.fn == opFlushKick || o.fn == opXGKICK)
                flushKick();
            if (o.fn == opFlushKick)
            {
                std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n    opFlushKick(x, Op{});\n", c);
                body += line;
                continue;
            }
            const char *name = fnName(o.fn);
            if (!name)
                return g; // an op without a name: this trace stays on the op loop
            if (o.fn == opXGKICK)
            {
                std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n", c);
                body += line;
            }
            const std::string n = cell(c), a1 = cell(c + 1u), a4 = cell(c + 4u);
            if (emit5(e, o, n, a1, a4))
                continue;
            std::string tmpl = name;
            const size_t lt = tmpl.find('<');
            tmpl.insert(lt == std::string::npos ? tmpl.size() : lt, "_");
            e.usesFallback = true;
            e.resetNrm(); // the op loop may write any register or cell
            flushKick();
            body += "@SPILL@\n";
            std::snprintf(line, sizeof(line), "    %s(x, Op{nullptr, %u, %u, %u, %u, %u, %u, %u, %u, %uu}, FixA{%s, %s, %s, SC});\n",
                          tmpl.c_str(), o.a, o.b, o.c, o.d, o.e, o.vfm, o.vim, o.bk, o.imm, n.c_str(), a1.c_str(), a4.c_str());
            body += line;
            body += "@RELOAD@\n";
        }
        if (kickSteps)
        {
            std::snprintf(line, sizeof(line), "    vu1KickCount(x, c0 + %uu, %uu);\n", kickLast, kickSteps);
            body += line;
        }
        // The cycle counter after the last op (opFlushKick wrote it already).
        if (!g.flushes)
        {
            std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n", kEnd);
            body += line;
        }
        g.text = std::move(body);
        g.vfUsed = e.vfUsed;
        g.viUsed = e.viUsed;
        g.vfWritten = e.vfWritten;
        g.viWritten = e.viWritten;
        g.ok = true;
        return g;
    }

    // [legendia] The trace a statically known exit continues in (X_COND direction k, X_CONT k = 0), from the image's
    // traces: the same lookup key run() uses (keyOf of the exit pc and the exit state). nullptr when not compiled.
    const Trace *genSuccessor(const Trace &t, int k) const
    {
        if (!cur || !(t.exit == X_COND || (t.exit == X_CONT && k == 0)))
            return nullptr;
        State s = t.exitState;
        const auto it = cur->traces.find(keyOf(t.nextPc[k], s));
        return it == cur->traces.end() ? nullptr : it->second.get();
    }

    // [legendia] Stage 6: a trace and the traces it loops through as one function. The members are the traces that
    // reach the trace and are reached from it through statically known exits (its strongly connected component in
    // the graph of X_COND/X_CONT successors; a self-loop is a component of one). Each member is a block; an exit into
    // another member jumps there (goto) as long as run() would have started that trace next (its own check: the
    // budget end and PS2X_VU1_CMAXTRACES), so the registers stay in locals and run()'s dispatch is gone for the loop.
    // Any other exit writes the registers back and returns; when it leaves from a member other than the entry,
    // x.endPath names the branch directions from the entry to that member, which run() follows (next[k], looked up
    // as usual) before it handles the exit. The ops of every block, their order and their cycles are those of the
    // separate traces; results crossing a block boundary go through the ring at c0 + k as between two calls.
    void generate(const Trace &t, const std::string &key, const char *dir)
    {
        auto &fns = genFns;
        char line[512];
        // Members: reachable from t (breadth first, bounded) and reaching t back.
        std::vector<const Trace *> members{&t};
        {
            auto succs = [&](const Trace &a)
            {
                std::vector<const Trace *> v;
                for (int k = 0; k < 2; ++k)
                    if (const Trace *s = genSuccessor(a, k))
                        v.push_back(s);
                return v;
            };
            auto reaches = [&](const Trace *from, const Trace *to)
            {
                std::vector<const Trace *> stack{from};
                std::set<const Trace *> seen{from};
                while (!stack.empty() && seen.size() < 256u)
                {
                    const Trace *a = stack.back();
                    stack.pop_back();
                    for (const Trace *s : succs(*a))
                    {
                        if (s == to)
                            return true;
                        if (seen.insert(s).second)
                            stack.push_back(s);
                    }
                }
                return false;
            };
            std::vector<const Trace *> order{&t};
            std::set<const Trace *> seen{&t};
            for (size_t i = 0; i < order.size() && order.size() < 64u; ++i)
                for (const Trace *s : succs(*order[i]))
                    if (seen.insert(s).second)
                        order.push_back(s);
            const bool selfEdge = [&]()
            {
                for (const Trace *s : succs(t))
                    if (s == &t)
                        return true;
                return false;
            }();
            for (size_t i = 1; i < order.size(); ++i)
                if (reaches(order[i], &t))
                    members.push_back(order[i]);
            if (members.size() == 1u && !selfEdge)
                members.clear(); // not in a loop: a plain trace
            if (members.empty())
                members.push_back(&t);
        }
        // Bodies; a member without a native form (or ending in an XGKICK drain) leaves the component.
        std::vector<GenBody> bodies;
        for (size_t i = 0; i < members.size();)
        {
            GenBody g = genBody(*members[i], i == 0 ? std::string() : "B" + std::to_string(i) + "_");
            if (i == 0 && !g.ok)
                return; // the trace itself stays on the op loop
            if (i > 0 && (!g.ok || g.flushes))
            {
                members.erase(members.begin() + static_cast<std::ptrdiff_t>(i));
                bodies.clear();
                i = 0; // block names follow the member index: emit again
                continue;
            }
            bodies.push_back(std::move(g));
            ++i;
        }
        const size_t nm = members.size();
        auto memberIndex = [&](const Trace *s) -> int
        {
            for (size_t i = 0; i < nm; ++i)
                if (members[i] == s)
                    return static_cast<int>(i);
            return -1;
        };
        // Edges inside the component (from block i in direction k to block j), and the entry's paths to each block.
        bool loops = false;
        std::vector<std::array<int, 2>> edge(nm, {-1, -1});
        for (size_t i = 0; i < nm; ++i)
        {
            if (bodies[i].flushes)
                continue;
            for (int k = 0; k < 2; ++k)
                if (const Trace *s = genSuccessor(*members[i], k))
                    if ((edge[i][k] = memberIndex(s)) >= 0)
                        loops = true;
        }
        std::vector<std::vector<int>> path(nm);
        {
            std::vector<bool> reached(nm, false);
            reached[0] = true;
            std::vector<size_t> queue{0};
            for (size_t qi = 0; qi < queue.size(); ++qi)
                for (int k = 0; k < 2; ++k)
                {
                    const int j = edge[queue[qi]][k];
                    if (j >= 0 && !reached[static_cast<size_t>(j)])
                    {
                        reached[static_cast<size_t>(j)] = true;
                        path[static_cast<size_t>(j)] = path[queue[qi]];
                        path[static_cast<size_t>(j)].push_back(k);
                        queue.push_back(static_cast<size_t>(j));
                    }
                }
        }
        // Registers of all blocks: loaded where the function starts, written back where it returns, around a
        // fallback op all of them.
        std::set<int> vfUsed, viUsed, vfWritten, viWritten;
        for (const GenBody &g : bodies)
        {
            vfUsed.insert(g.vfUsed.begin(), g.vfUsed.end());
            viUsed.insert(g.viUsed.begin(), g.viUsed.end());
            vfWritten.insert(g.vfWritten.begin(), g.vfWritten.end());
            viWritten.insert(g.viWritten.begin(), g.viWritten.end());
        }
        std::string load, spill, reload, writeBack;
        for (int r : vfUsed)
        {
            std::snprintf(line, sizeof(line), "    __m128 v%d = n5Get(x.s.vf[%d]);\n    __m128 nv%d = vuhf::operand(v%d);\n", r, r, r, r);
            load += line;
            std::snprintf(line, sizeof(line), "    n5Put(x.s.vf[%d], v%d);\n", r, r);
            spill += line;
            if (vfWritten.count(r))
                writeBack += line;
            std::snprintf(line, sizeof(line), "    v%d = n5Get(x.s.vf[%d]);\n    nv%d = vuhf::operand(v%d);\n", r, r, r, r);
            reload += line;
        }
        for (int r : viUsed)
        {
            std::snprintf(line, sizeof(line), "    int32_t i%d = x.s.vi[%d];\n", r, r);
            load += line;
            std::snprintf(line, sizeof(line), "    x.s.vi[%d] = i%d;\n", r, r);
            spill += line;
            if (viWritten.count(r))
                writeBack += line;
            std::snprintf(line, sizeof(line), "    i%d = x.s.vi[%d];\n", r, r);
            reload += line;
        }
        load += "    __m128 acc = n5Get(x.s.acc);\n    __m128 nacc = vuhf::operand(acc);\n    int32_t bk = x.backup;\n    float q = x.s.q, ii = x.s.i;\n    uint32_t mac = x.s.mac, status = x.s.status, clip = x.s.clip;\n";
        const char *scalarsOut = "    n5Put(x.s.acc, acc);\n    x.backup = bk;\n    x.s.q = q;\n    x.s.i = ii;\n    x.s.mac = mac;\n    x.s.status = status;\n    x.s.clip = clip;\n";
        const char *scalarsIn = "    acc = n5Get(x.s.acc);\n    nacc = vuhf::operand(acc);\n    bk = x.backup;\n    q = x.s.q;\n    ii = x.s.i;\n    mac = x.s.mac;\n    status = x.s.status;\n    clip = x.s.clip;\n";
        spill += scalarsOut;
        reload += scalarsIn;
        writeBack += scalarsOut;
        std::string body;
        for (size_t i = 0; i < nm; ++i)
        {
            std::string b = bodies[i].text;
            for (size_t pos; (pos = b.find("@SPILL@\n")) != std::string::npos;)
                b.replace(pos, 8, spill);
            for (size_t pos; (pos = b.find("@RELOAD@\n")) != std::string::npos;)
                b.replace(pos, 9, reload);
            if (loops)
            {
                std::snprintf(line, sizeof(line), "blk%zu:\n", i);
                body += line;
            }
            body += b;
            const Trace &m = *members[i];
            for (int k = 0; k < 2; ++k)
            {
                const int j = edge[i][k];
                if (j < 0)
                    continue;
                const char *cond = m.exit == X_CONT ? "" : k == 1 ? "x.taken && " : "!x.taken && ";
                std::snprintf(line, sizeof(line),
                              "    if (%sx.selfLoop && x.vu.m_cycle + %uu + 0x20000u < x.budgetEnd)\n    {\n"
                              "        c0 = x.vu.m_cycle;\n        goto blk%d;\n    }\n",
                              cond, members[static_cast<size_t>(j)]->cycles, j);
                body += line;
            }
            if (i > 0)
            {
                std::snprintf(line, sizeof(line), "    {\n        static constexpr int8_t kPath[] = {");
                body += line;
                for (int k : path[i])
                {
                    std::snprintf(line, sizeof(line), "%d, ", k);
                    body += line;
                }
                body += "-1};\n        x.endPath = kPath;\n    }\n";
            }
            if (loops && i + 1 < nm)
                body += "    goto out;\n";
        }
        if (loops)
            body += "out:\n";
        body += writeBack;
        if (loops)
            genSelfLoops += 1u;
        std::string decl = std::string(loops ? "    uint64_t c0 = x.vu.m_cycle;\n" : "    const uint64_t c0 = x.vu.m_cycle;\n") +
                           "    float SC[4];\n    (void)SC;\n";
        for (size_t i = 0; i < nm; ++i)
        {
            const std::string pfx = i == 0 ? std::string() : "B" + std::to_string(i) + "_";
            for (uint32_t c : bodies[i].locals)
            {
                std::snprintf(line, sizeof(line), "    Cell %sL%u;\n", pfx.c_str(), c);
                decl += line;
            }
        }
        fns.emplace_back(key, decl + load + body);
        if (!genDeferred)
            writeGenerated(dir);
    }
    void writeGenerated(const char *dir)
    {
        auto &fns = genFns;
        const std::string path = std::string(dir) + "/vu1_native.inc";
        std::FILE *f = std::fopen(path.c_str(), "wb");
        if (!f)
            return;
        std::fprintf(f, "// Generated by PS2X_VU1_GEN (Vu1Compiled::generate, stage 5: register locals, ps2_vu1_native5.inc): %zu traces. Included inside struct Vu1Compiled.\n", fns.size());
        for (size_t i = 0; i < fns.size(); ++i)
            std::fprintf(f, "__attribute__((flatten)) static void nativeTrace%zu(Exec &x)\n{\n%s}\n", i, fns[i].second.c_str());
        std::fprintf(f, "static constexpr NativeEntry kNativeTraces[] = {\n");
        for (size_t i = 0; i < fns.size(); ++i)
            std::fprintf(f, "    {\"%s\", &nativeTrace%zu},\n", fns[i].first.c_str(), i);
        std::fprintf(f, "};\n");
        // The status bits a program can read at its entry: the rest of the status at a program end is not computed.
        std::fprintf(f, "#define VU1_NATIVE_STATUS_LIVE 0x%03Xu\n", genStatusLive);
        std::fclose(f);
    }

    // ---------------------------------------------------------------- phase 2: static closure
    // [legendia] Every trace a micro memory image can reach, found without running it: from each program entry (pc 0
    // and the pair after every E-bit end, with an empty pipeline) the same compiler follows both directions of every
    // conditional branch, continuations, the XGKICK states for 0..64 waited cycles (the state that many cycles later
    // is the exit state stepped that often, as run() computes it), and for JR every return point (the pair after a
    // BAL/JALR delay slot) with the JR trace's static exit state. Traces that hand over to the interpreter are counted
    // by pc and reason: those are what is not statically translated. PS2X_VU1_STATIC=1 runs it when an image is first
    // selected (with PS2X_VU1_GEN: written as C++ in one go).
    void staticClosure(VU &vu, const uint8_t *code)
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> entries{0u};
        std::vector<uint32_t> returns;
        for (uint32_t pc = 0; pc < codeBytes; pc += 8u)
        {
            const Decoded d = vu.decodeInstructionPair(code, pc);
            if (d.eBit && pc + 16u < codeBytes)
                entries.push_back(pc + 16u);
            if (!d.iBit)
            {
                const uint32_t op = d.lower >> 25u;
                if ((op == 0x21u || op == 0x25u) && pc + 16u < codeBytes) // BAL, JALR: link = the pair after the delay slot
                    returns.push_back(pc + 16u);
            }
        }
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        std::sort(returns.begin(), returns.end());
        returns.erase(std::unique(returns.begin(), returns.end()), returns.end());

        std::vector<Trace *> work;
        std::set<Trace *> seen;
        std::vector<Trace *> entryTraces;
        auto push = [&](Trace *t)
        {
            if (t && seen.insert(t).second)
                work.push_back(t);
        };
        for (const uint32_t e : entries)
        {
            State s0;
            Trace *t = lookup(vu, code, e, s0);
            if (t)
                entryTraces.push_back(t);
            push(t);
        }
        std::map<uint32_t, uint64_t> handoffs; // (pc << 8 | why)
        uint64_t jrTraces = 0, kickTraces = 0, ends = 0;
        while (!work.empty())
        {
            Trace *t = work.back();
            work.pop_back();
            switch (t->exit)
            {
            case X_COND:
                for (uint32_t k = 0; k < 2u; ++k)
                {
                    if (!t->next[k])
                        t->next[k] = lookup(vu, code, t->nextPc[k], t->exitState);
                    push(t->next[k]);
                }
                break;
            case X_CONT:
                if (!t->next[0])
                    t->next[0] = lookup(vu, code, t->nextPc[0], t->exitState);
                push(t->next[0]);
                break;
            case X_KICK:
            {
                ++kickTraces;
                if (!t->next[0])
                    t->next[0] = lookup(vu, code, t->nextPc[0], t->exitState);
                push(t->next[0]);
                if (t->kick.size() < 65u)
                    t->kick.assign(65u, nullptr);
                State S = t->exitState;
                std::vector<Op> dummy;
                for (uint32_t idx = 1; idx <= 64u; ++idx)
                {
                    uint32_t plain = 0;
                    step(S, dummy, plain);
                    if (!t->kick[idx])
                        t->kick[idx] = lookup(vu, code, t->nextPc[0], S);
                    push(t->kick[idx]);
                }
                break;
            }
            case X_JR:
                ++jrTraces;
                for (const uint32_t r : returns)
                {
                    bool known = false;
                    for (const auto &e : t->jr)
                        known = known || e.first == r;
                    Trace *nt = lookup(vu, code, r, t->exitState);
                    if (!known)
                        t->jr.push_back({r, nt});
                    push(nt);
                }
                break;
            case X_END:
                ++ends;
                break;
            default:
                ++handoffs[(t->nextPc[0] << 8) | t->handoffWhy];
                break;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[%s static] image=%016llx entries=%zu returns=%zu traces=%zu (jr %llu, kick %llu, end %llu) handoffs=%zu in %.0f ms\n",
                     unitName, static_cast<unsigned long long>(curHash), entries.size(), returns.size(), seen.size(),
                     static_cast<unsigned long long>(jrTraces), static_cast<unsigned long long>(kickTraces),
                     static_cast<unsigned long long>(ends), handoffs.size(), ms);
        for (const auto &e : handoffs)
            std::fprintf(stderr, "[%s static]   handoff pc=0x%04x why=%u traces=%llu\n", unitName, e.first >> 8, e.first & 0xFFu,
                         static_cast<unsigned long long>(e.second));
        std::string list;
        for (const uint32_t e : entries)
        {
            char b[16];
            std::snprintf(b, sizeof(b), " %x", e);
            list += b;
        }
        std::fprintf(stderr, "[%s static]   entries:%s\n", unitName, list.c_str());
        if (genDeferred)
            generateClosure(seen, entryTraces);
    }

    // [legendia] The traces of a static closure as C++, after the status liveness over the closure's graph: the bits
    // live at a trace's end are those its successors can read before they write them (both sides of a branch, the
    // continuation, every XGKICK wait state, every JR return point; at a program end any program's entry, since the
    // status carries over; a handoff to the interpreter keeps all). A fixpoint, since the graph has loops.
    static std::vector<uint32_t> opCycles(const std::vector<Op> &ops)
    {
        std::vector<uint32_t> cyc(ops.size());
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
        }
        return cyc;
    }
    static uint32_t traceEndCycle(const std::vector<Op> &ops)
    {
        uint32_t c = 0;
        for (const Op &o : ops)
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
        return c;
    }
    void generateClosure(const std::set<Trace *> &seen, const std::vector<Trace *> &entryTraces)
    {
        std::unordered_map<Trace *, std::array<uint8_t, 5>> ringNeedOf;
        std::unordered_map<Trace *, uint32_t> liveIn;
        for (Trace *t : seen)
            liveIn[t] = 0u;
        auto liveOutOf = [&](Trace *t, uint32_t entryUnion) -> uint32_t
        {
            auto in = [&](Trace *n) -> uint32_t
            {
                if (!n)
                    return 0xFFFu; // a successor not in the closure: assume it reads everything
                const auto it = liveIn.find(n);
                return it == liveIn.end() ? 0xFFFu : it->second;
            };
            switch (t->exit)
            {
            case X_COND:
                return in(t->next[0]) | in(t->next[1]);
            case X_CONT:
                return in(t->next[0]);
            case X_KICK:
            {
                if (t->kick.size() < 65u)
                    return 0xFFFu;
                uint32_t out = in(t->next[0]);
                for (uint32_t k = 1; k <= 64u; ++k)
                    out |= in(t->kick[k]);
                return out;
            }
            case X_JR:
            {
                if (t->jr.empty())
                    return 0xFFFu;
                uint32_t out = 0u;
                for (const auto &e : t->jr)
                    out |= in(e.second);
                return out;
            }
            case X_END:
                return entryUnion;
            default:
                return 0xFFFu;
            }
        };
        uint32_t entryUnion = 0u;
        for (bool changed = true; changed;)
        {
            changed = false;
            entryUnion = 0u;
            for (Trace *e : entryTraces)
                entryUnion |= liveIn[e];
            for (Trace *t : seen)
            {
                std::vector<Op> copy = t->ops;
                const uint32_t in = statusLiveness(copy, liveOutOf(t, entryUnion), false);
                if ((in | liveIn[t]) != liveIn[t])
                {
                    liveIn[t] |= in;
                    changed = true;
                }
            }
        }
        size_t statusFree = 0, fmacs = 0;
        static const char *genDir = std::getenv("PS2X_VU1_GEN");
        for (auto &[t, key] : genPending)
        {
            if (seen.count(t))
            {
                if (std::getenv("PS2X_VU1_LIVE_DEBUG"))
                    std::fprintf(stderr, "[live] pc=%04x exit=%u out=%03x in=%03x\n", t->pc, static_cast<unsigned>(t->exit),
                                 liveOutOf(t, entryUnion), liveIn[t]);
                uint8_t need[5] = {};
                statusLiveness(t->ops, liveOutOf(t, entryUnion), true, need);
                // MAC: the ring commits flagLiveness (at compile) left with W_MAC are read; cycle 4 with the
                // trace's own FMAC at 0 is not known (0x10).
                const std::vector<uint32_t> cyc = opCycles(t->ops);
                std::set<uint32_t> fmacCycles;
                for (size_t i = 0; i < t->ops.size(); ++i)
                    if (isFmac(t->ops[i].fn))
                        fmacCycles.insert(cyc[i]);
                uint8_t mac[5] = {};
                for (size_t i = 0; i < t->ops.size(); ++i)
                    if (t->ops[i].fn == opCFlagRing && cyc[i] <= 4u)
                        mac[cyc[i]] |= (cyc[i] >= 4u && fmacCycles.count(0u)) ? 0x10u : ((t->ops[i].a & W_MAC) ? 1u : 0u);
                auto &rn = ringNeedOf[t];
                for (uint32_t k = 0; k < 5u; ++k)
                    rn[k] = static_cast<uint8_t>(need[k] | (mac[k] ? (mac[k] & 0x10u ? 0x10u : 0x20u) : 0u));
            }
        }
        // [legendia] FMACs whose result lands after their trace ends (in the ring, committed by the next trace): their
        // flags are needed only as far as every successor's commit at that cycle needs them (ringNeedOf: bits 0..3
        // status flags, 0x20 MAC, 0x10 not known). Unknown successors (a handoff, a program end, a missing trace)
        // keep all flags, as before.
        size_t ringFmacs = 0, ringFree = 0;
        for (auto &[t, key] : genPending)
        {
            if (!seen.count(t))
                continue;
            std::vector<Trace *> succ;
            bool known = true;
            switch (t->exit)
            {
            case X_COND:
                succ = {t->next[0], t->next[1]};
                break;
            case X_CONT:
                succ = {t->next[0]};
                break;
            case X_KICK:
                if (t->kick.size() < 65u)
                    known = false;
                else
                {
                    succ.push_back(t->next[0]);
                    for (uint32_t k = 1; k <= 64u; ++k)
                        succ.push_back(t->kick[k]);
                }
                break;
            case X_JR:
                if (t->jr.empty())
                    known = false;
                for (const auto &e : t->jr)
                    succ.push_back(e.second);
                break;
            default:
                known = false;
                break;
            }
            for (Trace *n : succ)
                if (!n || !ringNeedOf.count(n))
                    known = false;
            const std::vector<uint32_t> cyc = opCycles(t->ops);
            const uint32_t kEnd = traceEndCycle(t->ops);
            for (size_t i = 0; i < t->ops.size(); ++i)
            {
                Op &o = t->ops[i];
                if (!isFmac(o.fn) || cyc[i] + 4u <= kEnd)
                    continue;
                ++ringFmacs;
                const uint32_t k = cyc[i] + 4u - kEnd;
                if (!known || k > 4u)
                    continue;
                uint8_t n = 0;
                for (Trace *s : succ)
                    n |= ringNeedOf[s][k];
                if (n & 0x10u)
                    continue;
                ++ringFree;
                if (!(n & 0x20u))
                    o.e |= 1u;
                if ((n & 0xFu) == 0u)
                    o.e |= 2u;
                else
                    o.e |= static_cast<uint8_t>((~n & 0xFu) << 2);
            }
        }
        for (auto &[t, key] : genPending)
            if (seen.count(t))
                for (const Op &o : t->ops)
                    if (isFmac(o.fn))
                    {
                        ++fmacs;
                        statusFree += (o.e & 2u) ? 1u : 0u;
                    }
        // [legendia] Generation after the liveness of every trace: a function with loops takes in its successors'
        // ops, which must already carry their flags (generating in the same pass left later ones with all flags).
        for (auto &[t, key] : genPending)
            generate(*t, key, genDir);
        genPending.clear();
        genStatusLive |= entryUnion;
        std::fprintf(stderr, "[%s static gen] status live at program entries: 0x%03x; FMACs without status: %zu of %zu; "
                             "landing in the next trace: %zu, flags from the successors: %zu\n", unitName,
                     entryUnion, statusFree, fmacs, ringFmacs, ringFree);
    }

    // [legendia] Phase 2, generation without running the game's microcode: the micro memory images are rebuilt from
    // the ELF itself (chains of VIF MPG uploads stored in its data: an MPG code after a NOP, its pairs mostly NOP in
    // the upper half, consecutive MPGs within 16 bytes form one image over a zeroed 16 KB), each image's static
    // closure is compiled and every trace is written as C++ (PS2X_VU1_STATIC_GEN=<dir>, PS2X_VU1_STATIC_ELF=<elf>).
    void generateFromElf(VU &vu, const char *elfPath, const char *outDir)
    {
        std::vector<uint8_t> elf;
        if (std::FILE *f = std::fopen(elfPath, "rb"))
        {
            std::fseek(f, 0, SEEK_END);
            elf.resize(static_cast<size_t>(std::ftell(f)));
            std::fseek(f, 0, SEEK_SET);
            if (std::fread(elf.data(), 1, elf.size(), f) != elf.size())
                elf.clear();
            std::fclose(f);
        }
        auto word = [&](size_t off) -> uint32_t
        {
            uint32_t v = 0u;
            if (off + 4u <= elf.size())
                std::memcpy(&v, elf.data() + off, 4u);
            return v;
        };
        std::vector<std::vector<uint8_t>> images;
        size_t chainEnd = 0;
        for (size_t off = 4; off + 12u <= elf.size(); off += 8u)
        {
            const uint32_t code = word(off);
            if (((code >> 24u) & 0x7Fu) != 0x4Au || word(off - 4u) != 0u)
                continue;
            const uint32_t num = ((code >> 16u) & 0xFFu) ? ((code >> 16u) & 0xFFu) : 256u;
            const uint32_t addr = (code & 0xFFFFu) * 8u;
            const size_t data = off + 4u;
            if (addr + num * 8u > codeBytes || data + num * 8u > elf.size())
                continue;
            uint32_t nops = 0;
            for (uint32_t i = 0; i < num; ++i)
                nops += (word(data + i * 8u + 4u) & 0x7FFu) == 0x2FFu ? 1u : 0u;
            if (nops * 4u < num)
                continue;
            if (images.empty() || off > chainEnd + 16u)
                images.emplace_back(codeBytes, uint8_t{0});
            std::memcpy(images.back().data() + addr, elf.data() + data, num * 8u);
            chainEnd = data + num * 8u;
        }
        std::fprintf(stderr, "[%s static gen] %s: %zu microcode image(s)\n", unitName, elfPath, images.size());
        genDeferred = true;
        for (auto &image : images)
        {
            selectCode(image.data(), codeBytes);
            staticClosure(vu, image.data());
        }
        genDeferred = false;
        writeGenerated(outDir);
        std::fprintf(stderr, "[%s static gen] wrote %zu traces to %s/vu1_native.inc (%u with loops)\n", unitName, genFns.size(), outDir, genSelfLoops);
    }

    Trace *lookup(VU &vu, const uint8_t *code, uint32_t pc, const State &S)
    {
        State k = S;
        const std::string key = keyOf(pc, k);
        auto it = cur->traces.find(key);
        if (it != cur->traces.end())
            return it->second.get();
        return compile(vu, code, pc, S);
    }

    // ---------------------------------------------------------------- handover to the interpreter
    static void setBranch(Exec &x, uint8_t br, uint32_t target)
    {
        VU1State &s = x.s;
        const bool pend = br == BR_ALWAYS || br == BR_JR || (br == BR_COND && x.taken);
        s.branchPending = pend;
        if (pend)
        {
            s.branchTarget = br == BR_JR ? x.target : target;
            s.branchDelay = 0u;
        }
    }
    static void materialize(Exec &x, const State &S, uint32_t pc, uint8_t br, uint32_t brTarget)
    {
        VU &vu = x.vu;
        const uint64_t nowc = vu.m_cycle;
        for (uint32_t r = 0; r < 32u; ++r)
        {
            uint64_t mx = 0;
            for (uint32_t c = 0; c < 4u; ++c)
            {
                vu.m_vfReady[r][c] = nowc + S.vfReady[r][c];
                mx = std::max(mx, vu.m_vfReady[r][c]);
            }
            vu.m_vfReadyMax[r] = mx;
        }
        for (uint32_t r = 0; r < 16u; ++r)
            vu.m_viReady[r] = nowc + S.viReady[r];
        for (uint32_t c = 0; c < 4u; ++c)
            vu.m_accReady[c] = nowc + S.accReady[c];
        if (S.fdivValid)
        {
            vu.m_fdiv.valid = true;
            vu.m_fdiv.readyCycle = nowc + S.fdivReady;
            vu.m_fdiv.value = x.q;
            vu.m_fdiv.statusDi = x.qDi;
        }
        vu.m_efuResourceReady = nowc + S.efuRes;
        std::vector<Pend> order = S.pend;
        std::sort(order.begin(), order.end(), [](const Pend &a, const Pend &b) { return a.seq < b.seq; });
        for (const Pend &p : order)
        {
            const uint64_t ready = nowc + p.land;
            const Cell &cell = x.ring[ready & 7u];
            switch (p.kind)
            {
            case K_FLAG:
            {
                uint32_t i = 0;
                while (vu.m_flagValid & (1u << i))
                    ++i;
                VU::FlagPipelineEntry &e = vu.m_flagPipeline[i];
                e = {};
                e.valid = true;
                vu.m_flagValid |= 1u << i;
                e.readyCycle = ready;
                e.issueCycle = ready - VU::kFmacLatency;
                e.writesMac = (p.wr & W_MAC) != 0u;
                e.writesStatus = (p.wr & W_STATUS) != 0u;
                e.writesSticky = (p.wr & W_STICKY) != 0u;
                e.writesClip = (p.wr & W_CLIP) != 0u;
                if (p.sub)
                {
                    e.mac = cell.mac;
                    e.status = cell.status;
                    e.extraSticky = cell.sticky;
                    e.clip = cell.clip;
                }
                else
                {
                    e.status = p.imm; // FSSET: sticky bits
                    e.clip = p.imm;   // FCSET
                }
                break;
            }
            case K_STORE:
            {
                uint32_t i = 0;
                while (vu.m_storeValid & (1u << i))
                    ++i;
                VU::PendingStore &st = vu.m_storePipeline[i];
                st.valid = true;
                vu.m_storeValid |= 1u << i;
                st.readyCycle = ready;
                st.address = cell.stAddr;
                st.laneMask = cell.stMask;
                std::copy(cell.stWords, cell.stWords + 4, st.words.begin());
                break;
            }
            case K_VF:
            {
                uint32_t i = 0;
                while (vu.m_vfValid & (1u << i))
                    ++i;
                VU::PendingVfWrite &w = vu.m_vfWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_vfValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.reg = p.reg;
                w.laneMask = p.lanes;
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    w.value[c] = cell.vf[p.sub][c];
                    if (p.lanes & laneBit(c))
                        vu.m_vfLatestWrite[p.reg][c] = w.sequence;
                }
                break;
            }
            case K_VI:
            {
                uint32_t i = 0;
                while (vu.m_viValid & (1u << i))
                    ++i;
                VU::PendingViWrite &w = vu.m_viWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_viValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.reg = p.reg;
                w.value = cell.vi[p.sub];
                if (p.lanes)
                    vu.m_viLatestWrite[p.reg] = w.sequence;
                break;
            }
            case K_ACC:
            {
                uint32_t i = 0;
                while (vu.m_accValid & (1u << i))
                    ++i;
                VU::PendingAccWrite &w = vu.m_accWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_accValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.laneMask = p.lanes;
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    w.value[c] = cell.acc[c];
                    if (p.lanes & laneBit(c))
                        vu.m_accLatestWrite[c] = w.sequence;
                }
                break;
            }
            }
        }
        vu.m_commitHint = 0;
        vu.m_timingNode = VU::kNoTimingNode;
        vu.m_pendingTimingFrom = VU::kNoTimingNode;
        vu.m_viBranchBackupValid = S.backupValid != 0u;
        vu.m_viBranchBackupReg = S.backupReg;
        vu.m_viBranchBackupValue = x.backup;
        x.s.pc = pc;
        x.s.ebit = S.ebit != 0u;
        x.s.haltAfterDelaySlot = false;
        x.s.branchPending = false;
        setBranch(x, br, brTarget);
        x.s.cycles = vu.m_cycle;
    }

    // ---------------------------------------------------------------- driver
    // The traces start from an empty pipeline: nothing queued, every ready time reached, no branch or halt pending.
    static bool pipelineEmpty(const VU &vu)
    {
        const VU1State &s = vu.m_state;
        if (s.branchPending || s.haltAfterDelaySlot || (s.pc & 7u) || vu.pipelinesPending() || vu.m_stopRequested)
            return false;
        const uint64_t c = vu.m_cycle;
        for (uint32_t r = 0; r < 32u; ++r)
            if (vu.m_vfReadyMax[r] > c)
                for (uint32_t k = 0; k < 4u; ++k)
                    if (vu.m_vfReady[r][k] > c)
                        return false;
        for (uint64_t v : vu.m_viReady)
            if (v > c)
                return false;
        for (uint64_t v : vu.m_accReady)
            if (v > c)
                return false;
        return vu.m_efuResourceReady <= c;
    }

    bool run(VU &vu, uint8_t *vuCode, uint32_t codeSize, uint8_t *vuData, uint32_t dataSize, GS &gs,
             PS2Memory *memory, uint32_t maxCycles)
    {
        if (!configured)
        {
            configured = true;
            maxPairs = envU32("PS2X_VU1_CMAXPAIRS", 4096u);
            maxTraces = envU32("PS2X_VU1_CMAXTRACES", 0xFFFFFFFFu);
            stats = envFlag("PS2X_VU1_STATS", false);
        }
        const bool vu1 = vu.m_unit == VU::Unit::VU1;
        codeBytes = vu1 ? 0x4000u : 0x1000u;
        pcMask = vu.microAddressMask();
        unitName = vu1 ? "vu1" : "vu0";
        if (vu1)
        {
            static const char *genDir = std::getenv("PS2X_VU1_STATIC_GEN"); // read once: run() starts every program
            static const char *elfPath = std::getenv("PS2X_VU1_STATIC_ELF");
            if (genDir && *genDir && elfPath && *elfPath)
            {
                generateFromElf(vu, elfPath, genDir);
                std::fflush(stderr);
                std::_Exit(0);
            }
        }
        if (!memory || codeSize != codeBytes || dataSize != codeBytes ||
            vuCode != (vu1 ? memory->getVU1Code() : memory->getVU0Code()) || !pipelineEmpty(vu))
        {
            if (memory && vu1)
                memory->vu1MeshNeeded(2); // (step D, second part: the interpreter runs the program)
            return false;
        }
        const uint64_t gen = vu1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
        if (gen != generation || !cur)
        {
            const size_t imagesBefore = caches.size();
            selectCode(vuCode, codeSize);
            generation = gen;
            ++stGenerations;
            closureDone = false;
            static const bool s_static = envFlag("PS2X_VU1_STATIC", false);
            if (s_static && caches.size() != imagesBefore && cur->traces.empty())
            {
                static const char *genDir = std::getenv("PS2X_VU1_GEN");
                genDeferred = genDir != nullptr;
                staticClosure(vu, vuCode);
                genDeferred = false;
                closureDone = true;
                if (genDir)
                    writeGenerated(genDir);
            }
        }
        vu.m_activeVuData = vuData;
        vu.m_activeVuDataSize = dataSize;
        vu.m_activeGs = &gs;
        vu.m_activeMemory = memory;
        // (Round toward zero: runCompiled runs this in that MXCSR mode, the only one the traces' SSE arithmetic uses.
        // fegetround/fesetround per program cost ~4 % of the feed thread's own samples in the crowd.)

        Exec x{vu, vu.m_state, vuData, dataSize};
        x.pcMask = pcMask;
        const uint64_t budgetEnd = vu.m_cycle + maxCycles;
        x.budgetEnd = budgetEnd;
        x.selfLoop = maxTraces == 0xFFFFFFFFu;
        const uint32_t startPc = vu.m_state.pc & pcMask & ~7u;
        // [legendia] The GPU model path (gs/pc/model/model_draw.h): the model program starts on a block. Its command
        // is built from the block as it is now; the program's kick sends it in the packet's place (startXgkick,
        // finishXgkick). Step C (PS2X_PC_MODEL_SKIP=1): the program is then not run at all (modelSkipBlock).
        // (Only the game's one microcode image: the block layout and modelBeforeProgram's entry points are its own.)
        {
            extern std::atomic<uint32_t> g_legendiaModelPath;
            extern std::atomic<uint64_t> g_legendiaModelStats[8];
            extern bool g_legendiaVu1SuppressKick;
            const uint32_t handled = g_legendiaModelPath.load(std::memory_order_relaxed);
            if (handled != 0u && vu1 && startPc == 0x78u && dataSize == 0x4000u && !g_legendiaVu1SuppressKick && !vu.m_modelLate &&
                curHash == 0x7de5c0997848e37bull)
            {
                const uint32_t top = vu.m_state.top & 0x3FFu;
                if (top + 0x200u <= 0x400u)
                {
                    if (vu.m_modelCmd.size() < ps2x::model::kMaxCommandBytes)
                        vu.m_modelCmd.resize(ps2x::model::kMaxCommandBytes);
                    const auto *mem = reinterpret_cast<const uint32_t (*)[4]>(vuData);
                    // Step D: the mesh of a block whose mesh packet the VIF stage knew (PS2Memory::VifPacket) is that
                    // packet's own: not copied out of VU1 memory and not hashed again.
                    const uint32_t *meshKnown = nullptr;
                    uint64_t meshKnownHash = 0u;
                    bool meshPlain = false;
                    uint32_t *meshSlot = nullptr; // (the packet's note of its slot in the renderer's pool)
                    uint32_t meshKnownN = vu.m_activeMemory ? vu.m_activeMemory->vu1PacketMesh(top, meshKnown, meshKnownHash, meshPlain, meshSlot) : 0u;
                    // (A packet without bone weights under a variant that reads them: the mesh is VU1 memory's.)
                    if (meshKnownN != 0u && meshPlain && ps2x::model::blockSkinned(mem + top))
                        meshKnownN = 0u;
                    if (meshKnownN == 0u)
                        memory->vu1MeshNeeded(2); // (the command takes its mesh from VU1 memory)
                    // PS2X_VIF_MESH_CHECK=1 (debug): the packet's kept mesh against the block in VU1 memory, with the
                    // held meshes written first (so no mesh stays unwritten in this mode); a mesh without bone
                    // weights is compared in the words its packet writes.
                    static const bool s_meshCheck = std::getenv("PS2X_VIF_MESH_CHECK") != nullptr;
                    if (s_meshCheck && meshKnownN != 0u)
                    {
                        static uint64_t s_n = 0, s_plain = 0, s_bad = 0;
                        memory->vu1MeshNeeded(2);
                        uint32_t fresh[ps2x::model::kSlotWords];
                        const uint32_t bn = mem[top + 0x15Cu][0] & 0xFFFFu;
                        bool same = bn == meshKnownN;
                        if (same)
                        {
                            ps2x::model::meshWords(mem + top, bn, fresh);
                            for (uint32_t k = 0; k < bn && same; ++k)
                                same = std::memcmp(fresh + k * ps2x::model::kVertexWords, meshKnown + k * ps2x::model::kVertexWords, meshPlain ? 64u : 96u) == 0;
                        }
                        ++s_n;
                        s_plain += meshPlain ? 1u : 0u;
                        if (!same && s_bad++ < 20u)
                            std::fprintf(stderr, "[vif mesh check] MISMATCH top=0x%x n=%u/%u plain=%d\n", top, bn, meshKnownN, meshPlain);
                        if ((s_n % 500000u) == 0u)
                            std::fprintf(stderr, "[vif mesh check] checked=%llu (without bone weights %llu) mismatches=%llu\n", (unsigned long long)s_n,
                                         (unsigned long long)s_plain, (unsigned long long)s_bad);
                    }
                    vu.m_modelCmdBytes = ps2x::model::buildCommand(mem + top, mem, top, vu.m_state.vf, vu.m_state.vi, handled, vu.m_modelCmd.data(), meshKnownN);
                    const bool meshLeftOut = vu.m_modelCmdBytes != 0u && meshKnownN != 0u && meshKnownN == (mem[top + 0x15Cu][0] & 0xFFFFu);
                    // PS2X_VIF_PACKET_VERIFY=1: the packet's mesh against the block's in VU1 memory.
                    static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
                    if (s_verify && meshKnownN != 0u)
                    {
                        static uint64_t s_checked = 0, s_bad = 0;
                        uint32_t fresh[ps2x::model::kSlotWords];
                        const uint32_t bn = mem[top + 0x15Cu][0] & 0xFFFFu;
                        bool same = bn == meshKnownN;
                        if (same)
                        {
                            ps2x::model::meshWords(mem + top, bn, fresh);
                            if (meshPlain) // (the kept mesh has zeros for the weights and indices the packet does not write)
                                for (uint32_t k = 0; k < bn; ++k)
                                    std::memset(fresh + k * ps2x::model::kVertexWords + 16u, 0, 32u);
                            same = std::memcmp(fresh, meshKnown, bn * ps2x::model::kVertexWords * 4u) == 0 &&
                                   ps2x::model::meshHash(reinterpret_cast<const uint8_t *>(fresh), bn * ps2x::model::kVertexWords * 4u) == meshKnownHash;
                        }
                        ++s_checked;
                        if (!same && s_bad++ < 20u)
                        {
                            uint32_t w = 0;
                            while (bn == meshKnownN && w < bn * ps2x::model::kVertexWords && fresh[w] == meshKnown[w])
                                ++w;
                            std::fprintf(stderr, "[vif packet verify] MISMATCH top=0x%x n=%u/%u first word %u (%08x / %08x)\n", top, bn, meshKnownN, w,
                                         w < ps2x::model::kSlotWords ? fresh[w] : 0u, w < ps2x::model::kSlotWords ? meshKnown[w] : 0u);
                        }
                        if ((s_checked % 200000u) == 0u)
                            std::fprintf(stderr, "[vif packet verify] checked=%llu mismatches=%llu built=%d\n", (unsigned long long)s_checked, (unsigned long long)s_bad, vu.m_modelCmdBytes != 0u);
                    }
                    vu.m_modelCmdAddress = (top + 0x38u) * 16u;
                    vu.m_modelHeldTop = top;
                    // Step C: a block with its command is not run. Not while a GS dump is written (a dump keeps the
                    // packet beside the command; PS2X_PC_MODEL_SKIP_DUMP=1 skips anyway, for comparing), and not
                    // with the D or T bit stop on (the program has a D bit at 0xD0).
                    static const bool s_skip = envFlag("PS2X_PC_MODEL_SKIP", false) &&
                                               (!std::getenv("PS2X_GS_DUMP") || envFlag("PS2X_PC_MODEL_SKIP_DUMP", false));
                    if (s_skip && vu.m_modelCmdBytes != 0u && !vu.m_state.dBitEnabled && !vu.m_state.tBitEnabled && !vu.m_state.ebit &&
                        !vu.m_viBranchBackupValid && (meshLeftOut || (memory->vu1MeshNeeded(2), true)) &&
                        vu.modelSkipBlock(vuData, top, meshLeftOut ? meshKnown : nullptr, meshKnownHash, meshSlot))
                    {
                        // Step D, second part: the block's mesh, when its packet was known, is not written into VU1
                        // memory at all while nothing reads it (PS2Memory::vu1MeshKeep).
                        memory->vu1MeshKeep();
                        ++stPrograms;
                        return true;
                    }
                    if (meshLeftOut) // (the program runs: the command is held with its mesh)
                    {
                        ps2x::model::BlockHdr bh;
                        std::memcpy(&bh, vu.m_modelCmd.data(), sizeof(bh));
                        std::memcpy(vu.m_modelCmd.data() + bh.meshAt, meshKnown, bh.n * ps2x::model::kVertexWords * 4u);
                    }
                }
                if (vu.m_modelCmdBytes == 0u)
                {
                    g_legendiaModelStats[2].fetch_add(1u, std::memory_order_relaxed);
                    // PS2X_PC_MODEL_LOG=1: each kind of block that stays on the present path, once.
                    static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
                    if (s_log && top + 0x200u <= 0x400u)
                    {
                        static std::unordered_set<uint64_t> s_seen;
                        const auto *bm = reinterpret_cast<const uint32_t (*)[4]>(vuData) + top;
                        const uint32_t *hq = bm[0x1F1], *oq = bm[0x1F3];
                        const uint64_t key = (static_cast<uint64_t>(hq[0] & 0xFFu) << 0) | (static_cast<uint64_t>(hq[1] & 0xFFu) << 8) | (static_cast<uint64_t>(hq[2] & 0xFFu) << 16) |
                                             (static_cast<uint64_t>(hq[3] & 0xFFu) << 24) | (static_cast<uint64_t>(oq[0] & 0xFFFu) << 32) | (static_cast<uint64_t>(oq[1] & 0xFFFu) << 44);
                        if (s_seen.size() < 64u && s_seen.insert(key).second)
                            std::fprintf(stderr, "[pcmodel] not built: flags=%x h3=%x h5=%x h6=%x n=%u offsets %x %x %x\n", hq[1] & 0xFFFFu, hq[0] & 0xFFFFu, hq[2] & 0xFFFFu,
                                         hq[3] & 0xFFFFu, bm[0x15C][0] & 0xFFFFu, oq[0] & 0xFFFFu, oq[1] & 0xFFFFu, oq[2] & 0xFFFFu);
                        if (s_seen.size() <= 64u && s_seen.count(key) && std::getenv("PS2X_PC_MODEL_LOG")[0] == '2')
                        {
                            // (=2: the block's packet tag by tag, the patch list applied)
                            static uint32_t pk[0x200][4];
                            static uint64_t s_last = ~0ull;
                            if (s_last != key)
                            {
                                s_last = key;
                                std::memcpy(pk, bm, sizeof(pk));
                                for (uint32_t i = 0x120u; i < 0x200u; ++i)
                                {
                                    const uint32_t idx = bm[i][3] & 0xFFFFu;
                                    if (idx == 0x7FFFu || idx >= 0x200u)
                                        break;
                                    std::memcpy(pk[idx], bm[i], 16);
                                }
                                for (uint32_t i = 0x38u, tags = 0; i < 0x15Cu && tags < 16u; ++tags)
                                {
                                    const uint64_t lo = pk[i][0] | (static_cast<uint64_t>(pk[i][1]) << 32), hi = pk[i][2] | (static_cast<uint64_t>(pk[i][3]) << 32);
                                    const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu), nreg = static_cast<uint32_t>((lo >> 60) & 15u);
                                    std::fprintf(stderr, "[pcmodel]   tag@%x nloop=%u eop=%u pre=%u prim=%03x flg=%u nreg=%u regs=%llx", i, nloop, static_cast<unsigned>((lo >> 15) & 1u),
                                                 static_cast<unsigned>((lo >> 46) & 1u), static_cast<unsigned>((lo >> 47) & 0x7FFu), static_cast<unsigned>((lo >> 58) & 3u), nreg,
                                                 static_cast<unsigned long long>(hi));
                                    if (nreg == 1u && (hi & 15u) == 0xEu)
                                        for (uint32_t k = 0; k < nloop && k < 6u && i + 1u + k < 0x200u; ++k)
                                            std::fprintf(stderr, " %02x=%08x%08x", pk[i + 1u + k][2] & 0xFFu, pk[i + 1u + k][1], pk[i + 1u + k][0]);
                                    std::fprintf(stderr, "\n");
                                    i += 1u + nloop * (nreg ? nreg : 16u);
                                    if ((lo >> 15) & 1u)
                                        break;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Step D, second part: a program really runs from here on. A model block's mesh that was left out of VU1
        // memory is written first (the skipped block above returned already).
        // Not for the game's other four programs (the same microcode image as above), read from their code
        // (scripts/vu1/vu1dis.py): 0x0 loads qwords 0x3F0..0x3F3, 0x30 loads 0x3F9..0x3FF, 0x2048 kicks the packet
        // at vi7 (the block's qwords 0x38..0x15B, or the command in its place) and 0x2070 only branches; each ends
        // at its own E bit. None reads a block's vertex area (0x15D..0x1EC and 0x358..0x3E7).
        const bool readsNoMesh = vu1 && dataSize == 0x4000u && curHash == 0x7de5c0997848e37bull && !vu.m_modelLate && !vu.m_state.ebit &&
                                 !vu.m_state.branchPending && (startPc == 0x0u || startPc == 0x30u || startPc == 0x2048u || startPc == 0x2070u);
        if (vu1 && !readsNoMesh)
        {
            static const bool s_plog = std::getenv("PS2X_VIF_PACKET_LOG") != nullptr;
            if (s_plog)
                memory->vu1MeshNoteProgram(startPc | (vu.m_modelLate ? 0x80000000u : 0u));
            memory->vu1MeshNeeded(2);
        }
        // [legendia] PS2X_VU1_MODEL_STATS=1 (measuring): the model program (continues at 0x78) per 600 vblanks: how
        // many of its input blocks (vertices in model space) are the same bytes as in one of the two frames before,
        // and how many with the same matrices too. Sizes what a path that keeps the meshes on the GPU would save.
        {
            static const bool s_ms = std::getenv("PS2X_VU1_MODEL_STATS") != nullptr;
            if (s_ms && vu1 && startPc == 0x78u)
            {
                extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                struct MS { uint64_t progs, verts, meshPrev, areaPrev, meshEver, bothPrev, skinned, flag[64], empty; };
                static MS m = {};
                static std::unordered_set<uint64_t> cur[3], prev1[3], prev2[3], ever;
                static uint64_t s_tick = 0, s_vb = 0;
                const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                if (vb != s_tick)
                {
                    s_tick = vb;
                    if (!cur[0].empty())
                        for (int k = 0; k < 3; ++k) { prev2[k].swap(prev1[k]); prev1[k].swap(cur[k]); cur[k].clear(); }
                    if (vb / 600u != s_vb / 600u)
                    {
                        s_vb = vb;
                        std::fprintf(stderr, "[vu1model] vb=%llu progs=%llu verts=%llu meshPrev=%llu areaPrev=%llu meshEver=%llu bothPrev=%llu skinned=%llu distinct=%zu flags:",
                                     (unsigned long long)vb, (unsigned long long)m.progs, (unsigned long long)m.verts, (unsigned long long)m.meshPrev,
                                     (unsigned long long)m.areaPrev, (unsigned long long)m.meshEver, (unsigned long long)m.bothPrev, (unsigned long long)m.skinned, ever.size());
                        for (int f = 0; f < 64; ++f)
                            if (m.flag[f]) std::fprintf(stderr, " %02x=%llu", f, (unsigned long long)m.flag[f]);
                        std::fprintf(stderr, "\n");
                        m = MS{};
                    }
                }
                const uint32_t top = vu.m_state.top & 0x3FFu;
                auto qw = [&](uint32_t i) { return vuData + ((static_cast<size_t>(i) * 16u) & (dataSize - 1u)); };
                auto hashQ = [&](uint32_t from, uint32_t n) {
                    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
                    for (uint32_t i = 0; i < n; ++i)
                    {
                        uint64_t w[2];
                        std::memcpy(w, qw(from + i), 16);
                        h = (h ^ w[0]) * 0xFF51AFD7ED558CCDull; h ^= h >> 29;
                        h = (h ^ w[1]) * 0xC4CEB9FE1A85EC53ull; h ^= h >> 32;
                    }
                    return h;
                };
                uint32_t n, f3, f5;
                std::memcpy(&n, qw(top + 0x15Cu), 4);
                std::memcpy(&f3, qw(top + 0x1F1u), 4);
                std::memcpy(&f5, qw(top + 0x1F1u) + 4, 4);
                n &= 0xFFFFu;
                const bool skinned = (f3 & 1u) != 0u && (f5 & 0x3Eu) == 0u;
                const uint32_t stride = skinned ? 6u : 5u;
                const uint64_t hm = hashQ(top + 0x15Cu, std::min(1u + n * stride, 0x91u));
                const uint64_t ha = hashQ(top + 0x120u, 0xCDu) ^ (hashQ(top + 0x1F1u, 3u) * 131u); // (all but the matrices: the patch list with the GS state, the vertices, the constants, the flags)
                const uint64_t hb = hm ^ (hashQ(top + 0x1EDu, 14u) * 31u);
                ++m.progs; m.verts += n; m.skinned += skinned ? 1 : 0; ++m.flag[f5 & 0x3Fu];
                m.meshPrev += (prev1[0].count(hm) || prev2[0].count(hm)) ? 1 : 0;
                m.areaPrev += (prev1[1].count(ha) || prev2[1].count(ha)) ? 1 : 0;
                m.bothPrev += (prev1[2].count(hb) || prev2[2].count(hb)) ? 1 : 0;
                m.meshEver += ever.count(hm) ? 1 : 0;
                // PS2X_VU1_MODEL_VERIFY=1: the model program as plain PC code (gs/pc/model/model_program_ref.h) beside
                // VU1. At a start the reference computes what the program will leave; at the next start that is
                // compared, word by word over the packet area, with what VU1 left.
                {
                    static const bool s_verify = std::getenv("PS2X_VU1_MODEL_VERIFY") != nullptr;
                    struct MV { uint64_t blocks, unsupported, exact, wordsDiff, xyzOff1, stDiff, rgbaDiff, xyzDiff, adcDiff, otherDiff, maxXyz; };
                    static MV mv = {};
                    static std::vector<uint32_t> s_exp(0x200u * 4u), s_in(0x200u * 4u);
                    static int s_expVariant = ps2x::model::kRefUnsupported;
                    static uint32_t s_expTop = 0, s_expOff = 0, s_expOff2 = 0, s_expN = 0, s_printed = 0;
                    static uint64_t s_byVariant[8] = {}, s_exactByVariant[8] = {};
                    static bool s_have = false;
                    static uint64_t s_mvVb = 0;
                    if (s_verify)
                    {
                        if (s_have && s_expVariant != ps2x::model::kRefUnsupported && s_expTop != top)
                        {
                            ++mv.blocks;
                            bool same = true;
                            for (uint32_t i = 0x38u; i < (s_expVariant >= ps2x::model::kRefFull ? 0x15Cu : 0x120u); ++i)
                            {
                                uint32_t got[4];
                                std::memcpy(got, qw(s_expTop + i), 16);
                                const uint32_t *e = &s_exp[i * 4u];
                                const bool vert = i >= s_expOff && i < s_expOff + 3u * s_expN;
                                if (i >= s_expOff2 && i < s_expOff2 + 3u * s_expN && (i - s_expOff2) % 3u == 0u) { /* the light pass's ST */ }
                                const uint32_t kind = vert ? (i - s_expOff) % 3u : 3u;
                                for (uint32_t c = 0; c < 4u; ++c)
                                {
                                    if (got[c] == e[c])
                                        continue;
                                    same = false;
                                    ++mv.wordsDiff;
                                    const int64_t d = std::llabs(static_cast<int64_t>(static_cast<int32_t>(got[c])) - static_cast<int32_t>(e[c]));
                                    if (kind == 0u) ++mv.stDiff;
                                    else if (kind == 1u) ++mv.rgbaDiff;
                                    else if (kind == 2u && c < 3u) { ++mv.xyzDiff; mv.xyzOff1 += d <= 1 ? 1 : 0; mv.maxXyz = std::max<uint64_t>(mv.maxXyz, static_cast<uint64_t>(d)); }
                                    else if (kind == 2u) ++mv.adcDiff;
                                    else ++mv.otherDiff;
                                    static uint32_t s_printedKind[8][4] = {};
                                    if (s_printedKind[s_expVariant & 7][kind]++ < 10u)
                                    {
                                        ++s_printed;
                                        std::fprintf(stderr, "[vu1model verify] diff qw=0x%03x (vertex %u kind %u) lane %u: vu1 %08x ref %08x n=%u off=0x%x off2=0x%x variant=%d\n",
                                                     i, vert ? (i - s_expOff) / 3u : 0u, kind, c, got[c], e[c], s_expN, s_expOff, s_expOff2, s_expVariant);
                                    }
                                }
                            }
                            mv.exact += same ? 1 : 0;
                            ++s_byVariant[s_expVariant & 7]; s_exactByVariant[s_expVariant & 7] += same ? 1 : 0;
                        }
                        for (uint32_t i = 0; i < 0x200u; ++i)
                            std::memcpy(&s_in[i * 4u], qw(top + i), 16);
                        ps2x::model::RefRegs regs;
                        std::memcpy(regs.vf, vu.m_state.vf, sizeof(regs.vf));
                        std::memcpy(regs.vi, vu.m_state.vi, sizeof(regs.vi));
                        s_expVariant = ps2x::model::modelProgramRef(reinterpret_cast<const uint32_t (*)[4]>(s_in.data()), regs,
                                                                    reinterpret_cast<uint32_t (*)[4]>(s_exp.data()),
                                                                    reinterpret_cast<const uint32_t (*)[4]>(vuData), top);
                        mv.unsupported += s_expVariant == ps2x::model::kRefUnsupported ? 1 : 0;
                        s_expTop = top;
                        s_expOff = s_in[0x1F3u * 4u + 1u] & 0xFFFFu;
                        s_expN = n;
                        s_expOff2 = s_in[0x1F3u * 4u + 2u] & 0xFFFFu;
                        s_have = true;
                        if (vb / 600u != s_mvVb / 600u)
                        {
                            s_mvVb = vb;
                            std::fprintf(stderr, "[vu1model verify] vb=%llu compared=%llu exact=%llu unsupported=%llu wordsDiff=%llu st=%llu rgba=%llu xyz=%llu (off by 1: %llu, max %llu) adc=%llu other=%llu\n",
                                         (unsigned long long)vb, (unsigned long long)mv.blocks, (unsigned long long)mv.exact, (unsigned long long)mv.unsupported,
                                         (unsigned long long)mv.wordsDiff, (unsigned long long)mv.stDiff, (unsigned long long)mv.rgbaDiff, (unsigned long long)mv.xyzDiff,
                                         (unsigned long long)mv.xyzOff1, (unsigned long long)mv.maxXyz, (unsigned long long)mv.adcDiff, (unsigned long long)mv.otherDiff);
                            std::fprintf(stderr, "[vu1model verify]   by variant (compared/exact): unlit %llu/%llu skinned+light %llu/%llu light %llu/%llu skinned lit %llu/%llu lit %llu/%llu full %llu/%llu full skinned %llu/%llu\n",
                                         (unsigned long long)s_byVariant[0], (unsigned long long)s_exactByVariant[0], (unsigned long long)s_byVariant[1],
                                         (unsigned long long)s_exactByVariant[1], (unsigned long long)s_byVariant[2], (unsigned long long)s_exactByVariant[2],
                                         (unsigned long long)s_byVariant[3], (unsigned long long)s_exactByVariant[3], (unsigned long long)s_byVariant[4], (unsigned long long)s_exactByVariant[4],
                                         (unsigned long long)s_byVariant[5], (unsigned long long)s_exactByVariant[5], (unsigned long long)s_byVariant[6], (unsigned long long)s_exactByVariant[6]);
                            mv = MV{};
                        }
                    }
                }
                // PS2X_VU1_MODEL_DUMP=<dir> (with PS2X_VU1_MODEL_DUMP_FROM=<vblank>): the first 300 distinct blocks from
                // that vblank on, 0x200 qwords from XTOP at the program's start (blk_N_in.bin) and, at the next start,
                // the same qwords after the program ran (blk_N_out.bin).
                {
                    static const char *s_dir = std::getenv("PS2X_VU1_MODEL_DUMP");
                    static const uint64_t s_from = envU32("PS2X_VU1_MODEL_DUMP_FROM", 0u);
                    static std::unordered_set<uint64_t> s_dumped;
                    static int s_pending = -1;
                    static uint32_t s_pendingTop = 0;
                    auto writeBlk = [&](int id, const char *suffix, uint32_t t) {
                        char path[512];
                        std::snprintf(path, sizeof(path), "%s/blk_%03d_%s.bin", s_dir, id, suffix);
                        if (FILE *f = std::fopen(path, "wb"))
                        {
                            for (uint32_t i = 0; i < 0x200u; ++i)
                                std::fwrite(qw(t + i), 1, 16, f);
                            std::fwrite(&t, 4, 1, f);
                            std::fclose(f);
                        }
                    };
                    if (s_dir && s_pending >= 0)
                    {
                        writeBlk(s_pending, "out", s_pendingTop);
                        s_pending = -1;
                    }
                    if (s_dir && vb >= s_from && s_dumped.size() < 300u && s_dumped.insert(hm).second)
                    {
                        s_pending = static_cast<int>(s_dumped.size()) - 1;
                        s_pendingTop = top;
                        writeBlk(s_pending, "in", top);
                    }
                }
                cur[0].insert(hm); cur[1].insert(ha); cur[2].insert(hb); ever.insert(hm);
            }
        }
        ++stPrograms;
        const uint8_t dt = static_cast<uint8_t>((vu.m_state.dBitEnabled ? 1u : 0u) | (vu.m_state.tBitEnabled ? 2u : 0u));
        // A program starts (MSCAL) or continues (MSCNT) with nothing in flight; only the branch-read backup of the
        // last pair (and an E bit seen in it) can carry over.
        State s0;
        s0.dtEnabled = dt;
        s0.ebit = vu.m_state.ebit ? 1u : 0u;
        s0.backupValid = vu.m_viBranchBackupValid ? 1u : 0u;
        s0.backupReg = s0.backupValid ? vu.m_viBranchBackupReg : 0u;
        x.backup = vu.m_viBranchBackupValue;
        const bool plainStart = !s0.ebit && !s0.backupValid;
        {
            // [legendia] debug: PS2X_VU1_ENTRY_LOG=1 prints each (image, start pc, D/T, E bit, branch backup) the
            // first time a program starts there, to check the static entry analysis (phase 2).
            static const bool s_entryLog = envFlag("PS2X_VU1_ENTRY_LOG", false);
            static std::set<std::tuple<uint64_t, uint32_t, uint32_t>> s_seen;
            if (s_entryLog && s_seen.insert({curHash, startPc, (dt << 8) | (s0.ebit << 4) | s0.backupValid}).second)
                std::fprintf(stderr, "[%s entry] image=%016llx pc=0x%04x dt=%u ebit=%u backup=%u/%u\n", unitName,
                             static_cast<unsigned long long>(curHash), startPc, dt, s0.ebit, s0.backupValid, s0.backupReg);
        }
        Trace *t = plainStart ? cur->startTrace[dt][startPc / 8u] : nullptr;
        if (!t)
        {
            t = lookup(vu, vuCode, startPc, s0);
            if (plainStart)
                cur->startTrace[dt][startPc / 8u] = t;
        }
        uint32_t tracesRun = 0;
        for (;;)
        {
            if (vu.m_cycle + t->cycles + 0x20000u >= budgetEnd || tracesRun++ >= maxTraces)
            {
                kickCatchUp(vu);
                materialize(x, t->entry, t->pc, t->entry.inflight, t->entry.inflightTarget);
                ++stHandoffs;
                vu.run(vuCode, codeSize, vuData, dataSize, gs, memory, static_cast<uint32_t>(budgetEnd - vu.m_cycle));
                break;
            }
            if (t->native)
            {
                x.endPath = nullptr;
                t->native(x);
                if (x.endPath) [[unlikely]]
                    for (const int8_t *p = x.endPath; *p >= 0; ++p)
                    {
                        Trace *&n = t->next[*p];
                        if (!n)
                            n = lookup(vu, vuCode, t->nextPc[*p], t->exitState);
                        t = n;
                    }
            }
            else if (kickCatchUp(vu), ++stOpLoopRuns, true)
                for (const Op *op = t->ops.data(), *end = op + t->ops.size(); op != end; ++op)
                    op->fn(x, *op);
            Trace *nt = nullptr;
            switch (t->exit)
            {
            case X_COND:
            {
                const uint32_t k = x.taken ? 1u : 0u;
                nt = t->next[k];
                if (!nt)
                    nt = t->next[k] = lookup(vu, vuCode, t->nextPc[k], t->exitState);
                break;
            }
            case X_CONT:
                nt = t->next[0];
                if (!nt)
                    nt = t->next[0] = lookup(vu, vuCode, t->nextPc[0], t->exitState);
                break;
            case X_JR:
                for (const auto &e : t->jr)
                    if (e.first == x.target)
                    {
                        nt = e.second;
                        break;
                    }
                if (!nt)
                {
                    static const bool s_entryLog = envFlag("PS2X_VU1_ENTRY_LOG", false);
                    if (s_entryLog)
                        std::fprintf(stderr, "[%s jr] image=%016llx from=0x%04x target=0x%04x\n", unitName,
                                     static_cast<unsigned long long>(curHash), t->pc, x.target);
                    nt = lookup(vu, vuCode, x.target, t->exitState);
                    t->jr.push_back({x.target, nt});
                }
                break;
            case X_KICK:
            {
                kickCatchUp(vu); // whether the last transfer is still running depends on what is copied
                if (!vu.m_xgkick.active)
                {
                    nt = t->next[0];
                    if (!nt)
                        nt = t->next[0] = lookup(vu, vuCode, t->nextPc[0], t->exitState);
                    break;
                }
                // The previous transfer is still running: step cycles (with the commits landing in them) until
                // it ends, then continue from the state that many cycles later.
                ++stKickWaits;
                State S = t->exitState;
                std::vector<Op> ops;
                uint32_t waited = 0, plainWaited = 0, plain = 0;
                while (vu.m_xgkick.active)
                {
                    if (!pending(S))
                    {
                        // Nothing left to commit: plain cycles until PATH1 is done (in one go, counted).
                        const uint32_t k = vu.finishXgkickNow();
                        vu.m_cycle += k;
                        waited += k;
                        plainWaited += k;
                        break;
                    }
                    ops.clear();
                    plain = 0;
                    step(S, ops, plain);
                    flushTicks(ops, plain);
                    for (const Op &op : ops)
                        op.fn(x, op);
                    ++waited;
                }
                // The plain cycles still count the ready times down (64 is past every latency).
                {
                    std::vector<Op> dummy;
                    uint32_t p2 = 0;
                    for (uint32_t i = 0; i < 64u && i < plainWaited; ++i)
                        step(S, dummy, p2);
                }
                const uint32_t idx = std::min<uint32_t>(waited, 64u);
                if (t->kick.size() < 65u)
                    t->kick.assign(65u, nullptr);
                nt = t->kick[idx];
                if (!nt)
                    nt = t->kick[idx] = lookup(vu, vuCode, t->nextPc[0], S);
                break;
            }
            case X_END:
            {
                VU1State &s = x.s;
                if (t->endResolved)
                {
                    if (t->br == BR_ALWAYS)
                        s.pc = t->brTarget;
                    else if (t->br == BR_COND)
                        s.pc = x.taken ? t->brTarget : t->nextPc[0];
                    else
                        s.pc = x.target;
                    s.branchPending = false;
                }
                else
                {
                    s.pc = t->nextPc[0];
                    s.branchPending = false;
                    setBranch(x, t->br, t->brTarget);
                }
                s.ebit = false;
                s.haltAfterDelaySlot = false;
                vu.m_pendingHaltD = false;
                vu.m_pendingHaltT = false;
                vu.m_viBranchBackupValid = t->exitState.backupValid != 0u;
                vu.m_viBranchBackupReg = t->exitState.backupReg;
                vu.m_viBranchBackupValue = x.backup;
                s.cycles = vu.m_cycle;
                ++stEnded;
                break;
            }
            default: // X_HANDOFF
            {
                kickCatchUp(vu);
                materialize(x, t->exitState, t->nextPc[0], t->br, t->brTarget);
                ++stHandoffs;
                ++stHandoffAt[(static_cast<uint64_t>(t->nextPc[0]) << 8) | t->handoffWhy];
                vu.run(vuCode, codeSize, vuData, dataSize, gs, memory, static_cast<uint32_t>(budgetEnd - vu.m_cycle));
                break;
            }
            }
            {
                // [legendia] debug: PS2X_VU1_EDGE_LOG=1 counts trace -> trace transitions (native function addresses)
                // and prints the most frequent ones every 2^22 transitions.
                static const bool s_edgeLog = envFlag("PS2X_VU1_EDGE_LOG", false);
                if (s_edgeLog) [[unlikely]]
                {
                    static std::map<std::pair<const void *, const void *>, uint64_t> s_edges;
                    static uint64_t s_edgeCount = 0;
                    ++s_edges[{reinterpret_cast<const void *>(t->native), nt ? reinterpret_cast<const void *>(nt->native) : nullptr}];
                    if ((++s_edgeCount & ((1u << 22) - 1u)) == 0u)
                    {
                        std::vector<std::pair<uint64_t, std::pair<const void *, const void *>>> top;
                        for (const auto &[k, v] : s_edges)
                            top.push_back({v, k});
                        std::sort(top.rbegin(), top.rend());
                        for (size_t i = 0; i < top.size() && i < 24u; ++i)
                            std::fprintf(stderr, "[vu1 edge] %p -> %p %llu\n", top[i].second.first, top[i].second.second,
                                         static_cast<unsigned long long>(top[i].first));
                    }
                }
            }
            if (!nt)
                break;
            t = nt;
        }
        kickCatchUp(vu); // the program's end: VIF may write VU memory next
        // [legendia] The GPU model path: the model program ended without its kick (at 0x2038): the continuation at
        // 0x2048 kicks the block, and the command waits for that (modelBeforeProgram, startXgkick).
        if (vu.m_modelCmdBytes != 0u && !vu.m_modelSkip.active && vu1 && startPc == 0x78u && vu.m_state.pc == 0x2048u)
        {
            vu.m_modelHeld = true;
            vu.modelWatch();
        }
        if (stats && ((stPrograms % 5000u) == 0u || (stPrograms & (stPrograms - 1u)) == 0u))
        {
            std::cerr << "[" << unitName << " compiled] programs=" << stPrograms << " ended=" << stEnded << " handoffs=" << stHandoffs
                      << " kickWaits=" << stKickWaits << " traces=" << cur->traces.size() << " images=" << caches.size()
                      << " generations=" << stGenerations << " pairs=" << stPairsCompiled
                      << " compileMs=" << (stCompileNs / 1000000u) << " opLoopRuns=" << stOpLoopRuns << std::endl;
            int shown = 0;
            for (const auto &e : stHandoffAt)
                if (shown++ < 12)
                    std::cerr << "  handoff pc=0x" << std::hex << (e.first >> 8) << std::dec << " why=" << (e.first & 0xFFu)
                              << " n=" << e.second << std::endl;
        }
        return true;
    }
};

std::shared_ptr<Vu1Compiled> legendiaMakeVu1Compiled()
{
    return std::make_shared<Vu1Compiled>();
}

bool VU1Interpreter::runCompiled(uint8_t *vuCode, uint32_t codeSize, uint8_t *vuData, uint32_t dataSize,
                                 GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    // [legendia] The native traces compute FMAC results whose flags nobody reads with the bare SSE instruction
    // (n5Fmac): that equals vuhf::finish only under round toward zero with FTZ and DAZ, the mode of the EE and VU1
    // feed threads. Any other caller gets the mode for the run.
    const unsigned csr = _mm_getcsr();
    if ((csr & 0xE040u) != 0xE040u) [[unlikely]]
    {
        _mm_setcsr((csr & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
        const bool r = m_compiled->run(*this, vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
        _mm_setcsr(csr);
        return r;
    }
    return m_compiled->run(*this, vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

// [legendia] PS2X_VU1_VERIFY compares a program's end status with the interpreter on these bits only: the native traces
// do not compute the rest (nothing reads it, see Vu1Compiled::statusLiveness).
uint32_t legendiaVu1StatusObservableMask()
{
#if defined(VU1_NATIVE_STATUS_LIVE)
    return VU1_NATIVE_STATUS_LIVE;
#else
    return 0xFFFu;
#endif
}
