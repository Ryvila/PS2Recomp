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

    // [legendia] The rest of the struct, in the order it was written in this file:
    //   ps2_vu1_ops.inc        the ops a trace is made of
    //   ps2_vu1_compiler.inc   instruction pairs into a trace, the flags' liveness
    //   ps2_vu1_generator.inc  traces as C++, the native traces attached (ps2_vu1_native5.inc, generated/vu1_native.inc)
    //   ps2_vu1_driver.inc     the handover to the interpreter, the driver (run)
#include "ps2_vu1_ops.inc"
#include "ps2_vu1_compiler.inc"
#include "ps2_vu1_generator.inc"
#include "ps2_vu1_driver.inc"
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
