#pragma once

// [legendia] Statically recompiled IOP code (phase 3). ps2xRecomp/src/iop_tool/iop_recomp.cpp translates the code section of every IRX
// file on the disc into C++ that runs at any load address (relocations applied symbolically from the module base;
// generated/iop_native.inc, derived from the game: not in git). The unit is a region, about one function: one C++
// function whose basic blocks are labels, with the guest registers in local variables through the whole region.
// Branches inside it are gotos; into another region of the module a tail call; to a register target (JR/JALR) a
// lookup in the runtime's address table. Instructions and cycles are counted per block, and the caller's limit (the
// thread's slice budget, the next DMA interrupt) is checked where a block ends, as PCSX2's IOP recompiler tests its
// events after each block (so a slice may run up to one block past its budget). A region leaves to the runtime *before*
// any instruction that could raise an exception or use COP0/SYSCALL/BREAK, with the CPU state the interpreter would
// have there, and right after a hardware register access (made through the same IopMemory calls the interpreter
// uses; with the lockstep on it leaves before it: a hardware read cannot be repeated), so interrupt and DMA state
// cannot change inside a region. PS2X_IOP_NATIVE=0 turns it off; PS2X_IOP_NATIVE_VERIFY=1 runs every region entry in
// lockstep against the interpreter (registers, delay state and every RAM byte either side wrote).

#include "iop_cpu.h"
#include "iop_memory.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace ps2x::iop::detail
{
    struct IopNativeContext;

    // [legendia] Runs a region from its entry `e` (an instruction index from the region's start) until a block end past
    // the caller's limit, an exit to the runtime, or a hardware access; adds the instructions and cycles it ran to
    // c.n and c.cy. Returns 0 when `e` is no entry of the region (nothing ran).
    using IopNativeFn = uint32_t (*)(IopNativeContext &, uint32_t e);

    struct IopNativeContext
    {
        IopCpuState &cpu;
        IopMemory &mem;
        uint32_t base; // the module's load address
        bool mmio;     // hardware register accesses run here (then the region leaves); false: before them (lockstep)
        // [legendia] Regions. In: whether a region may continue into another one (a tail call), the cycle limit
        // (the slice budget and the next DMA interrupt, from the runtime's entry) and the runtime's address table.
        // In/out: instructions and cycles run since the runtime's entry. The runtime's counters before it, and the
        // counters themselves: a hardware access sees the time up to its own instruction, as in the interpreter.
        bool chainOn = false;
        uint64_t n = 0u, cy = 0u, lim = 0u;
        const void *const *table = nullptr;
        uint64_t baseI = 0u, baseC = 0u;
        uint64_t *totalInstructions = nullptr, *totalCycles = nullptr;
        // [legendia] A JAL to an import stub (iop_recomp.cpp importCall): the runtime runs the import from the
        // region, as its loop and step() would (IopEmulator importInline). Args: stub, return address, and the
        // region's n and cy at the stub. Returns 0: not run (the region leaves at the stub); 1: go on at the return
        // address; 2: go on at the entry xfn/xe (base set) the import jumped to; 3: leave after it. On 1 and 2, lim
        // is the limit from there. Null: the region leaves at the stub (the debug lockstep).
        uint32_t (*imp)(IopNativeContext &, uint32_t stub, uint32_t ret, uint64_t n, uint64_t cy) = nullptr;
        // [legendia] After a hardware access (iop_recomp.cpp afterIo): the runtime's checks between the region's exit
        // there and its entry at the next instruction (IopEmulator ioContinue). Args: that pc, n and cy as the exit
        // has them, the load it leaves pending (0: none). True: go on, with lim the limit from there; false: leave.
        bool (*io)(IopNativeContext &, uint32_t pc, uint64_t n, uint64_t cy, uint32_t pend) = nullptr;
        void *owner = nullptr;
        IopNativeFn xfn = nullptr;
        uint32_t xe = 0u;
    };

    // [legendia] The start of the runtime's entry for a registered entry point (what its address table holds), as a
    // region whose block ends at a register target (JR/JALR) looks it up to continue there.
    struct IopBlockHead
    {
        IopNativeFn fn;
        uint32_t address;           // base + offset, as executed
        uint32_t guard;             // the (relocated) word at address when the module was registered
        uint32_t base;              // the module's load address
        uint32_t start;             // the entry's index in its region
        uint32_t hazard;            // registers the first instruction reads or writes (a pending load into one: refused)
        uint32_t pend;              // the load the entry expects pending (a register; 0: none)
    };

    struct IopNativeBlock
    {
        uint32_t offset; // entry point, relative to the module base
        uint32_t start;  // the entry's index in its region
        uint32_t hazard; // see IopBlockHead
        uint32_t pend;   // see IopBlockHead
        IopNativeFn fn;
    };

    struct IopNativeModule
    {
        const char *name;
        uint64_t hash;     // FNV-1a 64 of the IRX file
        uint32_t textSize; // code section, from offset 0 of the module
        const IopNativeBlock *blocks;
        uint32_t blockCount;
    };

    [[nodiscard]] const IopNativeModule *iopNativeFindModule(uint64_t fileHash);
    [[nodiscard]] uint32_t iopNativeModuleCount();

    inline bool iopnRam(uint32_t address, uint32_t bytes)
    {
        return (address & 0x1FFFFFFFu) + bytes - 1u < IopMemory::RamSize;
    }
    // [legendia] RAM accesses the generated code checked (iopnRam, alignment): straight to the host copy of IOP RAM,
    // through a pointer the region holds (IOPR_PROLOGUE), without IopMemory's second check and its reload of the vector.
    // Stores go this way only without the debug store log (wram is null then).
    inline uint32_t iopnL8(const uint8_t *ram, uint32_t ea) { return ram[ea & 0x1FFFFFFFu]; }
    inline uint32_t iopnL16(const uint8_t *ram, uint32_t ea) { uint16_t v; std::memcpy(&v, ram + (ea & 0x1FFFFFFFu), 2); return v; }
    inline uint32_t iopnL32(const uint8_t *ram, uint32_t ea) { uint32_t v; std::memcpy(&v, ram + (ea & 0x1FFFFFFFu), 4); return v; }
    inline void iopnS8(uint8_t *ram, uint32_t ea, uint8_t v) { ram[ea & 0x1FFFFFFFu] = v; }
    inline void iopnS16(uint8_t *ram, uint32_t ea, uint16_t v) { std::memcpy(ram + (ea & 0x1FFFFFFFu), &v, 2); }
    inline void iopnS32(uint8_t *ram, uint32_t ea, uint32_t v) { std::memcpy(ram + (ea & 0x1FFFFFFFu), &v, 4); }
    inline bool iopnAddOverflows(uint32_t a, uint32_t b)
    {
        const int64_t r = static_cast<int64_t>(static_cast<int32_t>(a)) + static_cast<int32_t>(b);
        return r > std::numeric_limits<int32_t>::max() || r < std::numeric_limits<int32_t>::min();
    }
    inline bool iopnSubOverflows(uint32_t a, uint32_t b)
    {
        const int64_t r = static_cast<int64_t>(static_cast<int32_t>(a)) - static_cast<int32_t>(b);
        return r > std::numeric_limits<int32_t>::max() || r < std::numeric_limits<int32_t>::min();
    }
    inline void iopnDiv(IopCpuState &s, uint32_t a, uint32_t b)
    {
        const int32_t lhs = static_cast<int32_t>(a);
        const int32_t rhs = static_cast<int32_t>(b);
        if (rhs == 0)
        {
            s.lo = lhs >= 0 ? 0xFFFFFFFFu : 1u;
            s.hi = static_cast<uint32_t>(lhs);
        }
        else if (lhs == std::numeric_limits<int32_t>::min() && rhs == -1)
        {
            s.lo = static_cast<uint32_t>(lhs);
            s.hi = 0u;
        }
        else
        {
            s.lo = static_cast<uint32_t>(lhs / rhs);
            s.hi = static_cast<uint32_t>(lhs % rhs);
        }
    }
    inline void iopnDivu(IopCpuState &s, uint32_t a, uint32_t b)
    {
        if (b == 0u)
        {
            s.lo = 0xFFFFFFFFu;
            s.hi = a;
        }
        else
        {
            s.lo = a / b;
            s.hi = a % b;
        }
    }
    inline uint32_t iopnLwl(uint32_t old, uint32_t memory, uint32_t address)
    {
        static constexpr uint32_t masks[4] = {0x00FFFFFFu, 0x0000FFFFu, 0x000000FFu, 0x00000000u};
        static constexpr uint32_t shifts[4] = {24u, 16u, 8u, 0u};
        return (old & masks[address & 3u]) | (memory << shifts[address & 3u]);
    }
    inline uint32_t iopnLwr(uint32_t old, uint32_t memory, uint32_t address)
    {
        static constexpr uint32_t masks[4] = {0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
        static constexpr uint32_t shifts[4] = {0u, 8u, 16u, 24u};
        return (old & masks[address & 3u]) | (memory >> shifts[address & 3u]);
    }
    inline uint32_t iopnSwl(uint32_t old, uint32_t value, uint32_t address)
    {
        switch (address & 3u)
        {
        case 0u:
            return (old & 0xFFFFFF00u) | (value >> 24u);
        case 1u:
            return (old & 0xFFFF0000u) | (value >> 16u);
        case 2u:
            return (old & 0xFF000000u) | (value >> 8u);
        default:
            return value;
        }
    }
    inline uint32_t iopnSwr(uint32_t old, uint32_t value, uint32_t address)
    {
        switch (address & 3u)
        {
        case 0u:
            return value;
        case 1u:
            return (old & 0x000000FFu) | (value << 8u);
        case 2u:
            return (old & 0x0000FFFFu) | (value << 16u);
        default:
            return (old & 0x00FFFFFFu) | (value << 24u);
        }
    }
}

#define IOPR_PROLOGUE()                                                                     \
    const uint32_t B = c.base;                                                              \
    (void)B;                                                                                \
    ::ps2x::iop::detail::IopCpuState &s = c.cpu;                                            \
    ::ps2x::iop::detail::IopMemory &m = c.mem;                                                  uint8_t *const ram = m.ramData();                                                           uint8_t *const wram = m.storeLog ? nullptr : ram;                                           (void)ram;                                                                                  (void)wram;                                                                             \
    uint32_t *g = s.gpr.data();                                                             \
    uint64_t n = c.n, cy = c.cy;                                                            \
    uint64_t L = c.lim;                                                                     \
    uint32_t pv = 0u, lp = 0u, xj = 0u, xc = 0u;                                            \
    bool tk = false;                                                                        \
    uint32_t tg = 0u;                                                                       \
    (void)m;                                                                                \
    (void)pv;                                                                               \
    (void)tk;                                                                               \
    (void)tg
// The runtime's counters before a hardware access at block position k (kc cycles), as the interpreter has them there.
#define IOPR_TOTALS(k, kc)                                     \
    do                                                         \
    {                                                          \
        *c.totalInstructions = c.baseI + n + (k);              \
        *c.totalCycles = c.baseC + cy + (kc);                  \
    } while (0)
// Leave to the runtime (after the registers were stored): the load still pending (lp, value pv) and the counters.
#define IOPR_LEAVE()                                           \
    do                                                         \
    {                                                          \
        if (lp != 0u)                                          \
        {                                                      \
            s.pendingLoad = true;                              \
            s.pendingLoadReg = lp;                             \
            s.pendingLoadValue = pv;                           \
        }                                                      \
        else                                                   \
            s.pendingLoad = false;                             \
        s.exception = false;                                   \
        s.yielded = false;                                     \
        c.n = n + xj;                                          \
        c.cy = cy + xc;                                        \
        return 1u;                                             \
    } while (0)
// Continue in region xf at its entry xe (address xpc), after the registers were stored: a tail call, so the host stack
// does not grow. No load is pending there (a pending one was committed before, see iop_recomp.cpp).
#define IOPR_XFER()                                            \
    do                                                         \
    {                                                          \
        s.pendingLoad = false;                                 \
        s.pc = xpc;                                            \
        s.branchPending = false;                               \
        c.n = n;                                               \
        c.cy = cy;                                             \
        [[clang::musttail]] return xf(c, xe);                  \
    } while (0)
#define IOPN_STORE8(address, value) m.write8((address), (value))
#define IOPN_STORE16(address, value) m.write16((address), (value))
#define IOPN_STORE32(address, value) m.write32((address), (value))
