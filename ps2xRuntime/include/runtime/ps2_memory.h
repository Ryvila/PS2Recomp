#ifndef PS2_MEMORY_H
#define PS2_MEMORY_H

#include "ps2_log.h"
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <functional>
#include <vector>
#include <string>
#include <unordered_map>
#include <utility>
#include <atomic>
#include <limits>
#include <iostream>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>

#include "gs/ps2_gif_arbiter.h"
#include "ps2_dma_mirror.h"
#include "ps2_ipu.h"
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(USE_SSE2NEON)
#include "sse2neon.h"
#else
#include <immintrin.h> // For SSE/AVX instructions
#include <smmintrin.h> // For SSE4.1 instructions
#endif

class GS;
namespace ps2x::model
{
struct ItemMesh;
struct TransferEntry;
}

// [legendia] The checkpoint's room (EeScheduler::armCheckpointRoom, PS2Runtime::eeCheckpointDue). After a full
// checkpoint decision the scheduler works out how many raw cycles (before the EE clock factor) the generated code may
// charge at its checkpoints before any of them could decide anything but "go on" (g_eeCpLimit). Until then a checkpoint
// only adds its cycles to g_eeCpAcc: one compare, inline in the generated code, instead of the scheduler's clocks,
// timers and IOP batch at every call and backward branch. Every function that reads or changes what the decision
// depends on (the EE clock, the timers, the IOP batch, the deadlines, the time slice, the IPU, fromIPU's CHCR,
// GIF_STAT, pending events and interrupts) calls ps2EeCpSync first: it charges g_eeCpAcc exactly as the checkpoints
// would have one by one (the charges add up; with the factor 3 the remainder carries) and closes the room. Only on the
// EE thread; PS2X_EE_CP_ROOM=0 never opens it (the old way, for comparison).
extern uint64_t g_eeCpAcc;
extern uint64_t g_eeCpLimit;
void ps2EeCpSyncSlow() noexcept;
inline void ps2EeCpSync() noexcept
{
    if ((g_eeCpAcc | g_eeCpLimit) != 0u)
        ps2EeCpSyncSlow();
}

constexpr uint32_t PS2_RAM_SIZE = 32u * 1024u * 1024u; // 32MB
constexpr uint32_t PS2_RAM_MASK = PS2_RAM_SIZE - 1u;   // Mask for 32MB alignment
constexpr uint32_t PS2_RAM_BASE = 0x00000000;          // Physical base of RDRAM
constexpr uint32_t PS2_SCRATCHPAD_BASE = 0x70000000;
constexpr uint32_t PS2_SCRATCHPAD_ALIAS_BASE = 0xF0000000;
constexpr uint32_t PS2_SCRATCHPAD_SIZE = 16u * 1024u;  // 16KB
constexpr uint32_t PS2_IO_BASE = 0x10000000;           // Base for many I/O regs (Timers, DMAC, INTC)
constexpr uint32_t PS2_IO_SIZE = 0x10000;              // 64KB
constexpr uint32_t PS2_BIOS_BASE = 0x1FC00000;         // Or BFC00000 depending on KSEG
constexpr uint32_t PS2_BIOS_SIZE = 4u * 1024u * 1024u; // 4MB

constexpr uint32_t PS2_VU0_CODE_BASE = 0x11000000; // Base address as seen from EE
constexpr uint32_t PS2_VU0_DATA_BASE = 0x11004000;
constexpr uint32_t PS2_VU0_CODE_SIZE = 4u * 1024u; // 4KB Micro Memory
constexpr uint32_t PS2_VU0_DATA_SIZE = 4u * 1024u; // 4KB Data Memory (VU Mem)

constexpr uint32_t PS2_VU1_CODE_BASE = 0x11008000;
constexpr uint32_t PS2_VU1_DATA_BASE = 0x1100C000;
constexpr uint32_t PS2_VU1_MEM_BASE = PS2_VU1_CODE_BASE; // Alias used by older code paths
constexpr uint32_t PS2_VU1_CODE_SIZE = 16u * 1024u;      // 16KB Micro Memory
constexpr uint32_t PS2_VU1_DATA_SIZE = 16u * 1024u;      // 16KB Data Memory (VU Mem)

constexpr uint32_t PS2_GS_BASE = 0x12000000;
constexpr uint32_t PS2_GS_PRIV_REG_BASE = PS2_GS_BASE; // GS Privileged Registers
constexpr uint32_t PS2_GS_PRIV_REG_SIZE = 0x2000;
constexpr size_t PS2_GS_VRAM_SIZE = 4u * 1024u * 1024u; // 4MB GS VRAM

inline constexpr uint32_t PS2_FIO_O_RDONLY = 0x0001;
inline constexpr uint32_t PS2_FIO_O_WRONLY = 0x0002;
inline constexpr uint32_t PS2_FIO_O_RDWR = 0x0003;
inline constexpr uint32_t PS2_FIO_O_NBLOCK = 0x0010;
inline constexpr uint32_t PS2_FIO_O_APPEND = 0x0100;
inline constexpr uint32_t PS2_FIO_O_CREAT = 0x0200;
inline constexpr uint32_t PS2_FIO_O_TRUNC = 0x0400;
inline constexpr uint32_t PS2_FIO_O_EXCL = 0x0800;
inline constexpr uint32_t PS2_FIO_O_NOWAIT = 0x8000;

inline constexpr uint32_t PS2_FIO_SEEK_SET = 0;
inline constexpr uint32_t PS2_FIO_SEEK_CUR = 1;
inline constexpr uint32_t PS2_FIO_SEEK_END = 2;

inline constexpr uint32_t PS2_FIO_S_IFDIR = 0x1000;
inline constexpr uint32_t PS2_FIO_S_IFREG = 0x2000;

static_assert((PS2_RAM_SIZE & (PS2_RAM_SIZE - 1u)) == 0u, "PS2_RAM_SIZE must be a power of two");
static_assert(PS2_RAM_MASK == (PS2_RAM_SIZE - 1u), "PS2_RAM_MASK must match PS2_RAM_SIZE");

inline std::atomic<uint8_t *> &ps2ScratchpadHostPtrStorage()
{
    static std::atomic<uint8_t *> ptr{nullptr};
    return ptr;
}

inline void ps2SetScratchpadHostPtr(uint8_t *ptr)
{
    ps2ScratchpadHostPtrStorage().store(ptr, std::memory_order_relaxed);
}

inline uint8_t *ps2GetScratchpadHostPtr()
{
    return ps2ScratchpadHostPtrStorage().load(std::memory_order_relaxed);
}

inline bool ps2IsScratchpadAddress(uint32_t addr)
{
    if (addr >= PS2_SCRATCHPAD_BASE && addr < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE))
    {
        return true;
    }

    if ((addr & 0x80000000u) != 0u)
    {
        const uint32_t lower = addr & 0x7FFFFFFFu;
        return lower >= PS2_SCRATCHPAD_BASE &&
               lower < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE);
    }

    return false;
}

// DMAC addresses (MADR, TADR, ASR, DMAtag ADDR) select scratchpad with bit 31 and carry its offset in the low bits.
inline uint32_t ps2DmacAddressToEe(uint32_t addr)
{
    if ((addr & 0x80000000u) != 0u && (addr & 0x7FFFFFFFu) < PS2_SCRATCHPAD_SIZE)
    {
        return PS2_SCRATCHPAD_BASE + (addr & (PS2_SCRATCHPAD_SIZE - 1u));
    }
    return addr;
}

inline uint32_t ps2ScratchpadOffset(uint32_t addr)
{
    if (addr >= PS2_SCRATCHPAD_BASE && addr < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE))
    {
        return addr - PS2_SCRATCHPAD_BASE;
    }

    const uint32_t lower = addr & 0x7FFFFFFFu;
    return lower - PS2_SCRATCHPAD_BASE;
}

inline bool ps2ResolveGuestPointer(uint32_t addr, uint32_t &offset, bool &scratch)
{
    if (ps2IsScratchpadAddress(addr))
    {
        scratch = true;
        offset = ps2ScratchpadOffset(addr);
        return true;
    }

    uint32_t phys = 0;
    if (addr < 0x20000000u)
    {
        phys = addr;
    }
    else if ((addr >= 0x20000000u && addr < 0x40000000u) ||
             (addr >= 0x80000000u && addr < 0xC0000000u))
    {
        phys = addr & 0x1FFFFFFFu;
    }

    if (phys >= PS2_RAM_SIZE)
    {
        phys &= PS2_RAM_MASK;
    }

    scratch = false;
    offset = phys;
    return true;
}
inline uint8_t *getMemPtr(uint8_t *rdram, uint32_t addr)
{
    if (rdram == nullptr)
    {
        return nullptr;
    }

    uint32_t offset = 0;
    bool scratch = false;
    if (!ps2ResolveGuestPointer(addr, offset, scratch))
    {
        return nullptr;
    }

    if (scratch)
    {
        uint8_t *scratchpad = ps2GetScratchpadHostPtr();
        return scratchpad ? (scratchpad + offset) : nullptr;
    }
    return rdram + offset;
}

inline const uint8_t *getConstMemPtr(const uint8_t *rdram, uint32_t addr)
{
    if (rdram == nullptr)
    {
        return nullptr;
    }

    uint32_t offset = 0;
    bool scratch = false;
    if (!ps2ResolveGuestPointer(addr, offset, scratch))
    {
        return nullptr;
    }

    if (scratch)
    {
        const uint8_t *scratchpad = ps2GetScratchpadHostPtr();
        return scratchpad ? (scratchpad + offset) : nullptr;
    }
    return rdram + offset;
}

// PS2 GS (Graphics Synthesizer) registers
struct GSRegisters
{
    uint64_t pmode;    // Pixel mode
    uint64_t smode1;   // Sync mode 1
    uint64_t smode2;   // Sync mode 2
    uint64_t srfsh;    // Refresh control
    uint64_t synch1;   // Synchronization control 1
    uint64_t synch2;   // Synchronization control 2
    uint64_t syncv;    // Synchronization control V
    uint64_t dispfb1;  // Display buffer 1
    uint64_t display1; // Display area 1
    uint64_t dispfb2;  // Display buffer 2
    uint64_t display2; // Display area 2
    uint64_t extbuf;   // External buffer
    uint64_t extdata;  // External data
    uint64_t extwrite; // External write
    uint64_t bgcolor;  // Background color
    std::atomic<uint64_t> csr;
    std::atomic<uint64_t> vsyncTick;
    uint64_t imr;      // Interrupt mask
    uint64_t busdir;   // Bus direction
    uint64_t siglblid; // Signal label ID
};
static_assert(sizeof(GSRegisters) == (20u * sizeof(uint64_t)), "GSRegisters layout changed unexpectedly");
static_assert(alignof(GSRegisters) == alignof(uint64_t), "GSRegisters alignment must remain 64-bit");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "GS CSR atomic must be lock-free on all supported targets");

// PS2 VIF (VPU Interface) registers
// [legendia] Frame interpolation: an in-between transform qword at a byte offset of a VIF1 chain (legendia/frame_interpolation.h).
struct ShadowPatch
{
    uint32_t offset;
    std::array<uint8_t, 16> data;
};

struct VIFRegisters
{
    uint32_t stat;   // Status
    uint32_t fbrst;  // VIF Force Break
    uint32_t err;    // Error status
    uint32_t mark;   // Interrupt control
    uint32_t cycle;  // Transfer mode
    uint32_t mode;   // Mode control
    uint32_t num;    // Data amount counter
    uint32_t mask;   // Data mask
    uint32_t code;   // VIFcode
    uint32_t itops;  // ITOP save
    uint32_t base;   // Base address
    uint32_t ofst;   // Offset
    uint32_t tops;   // TOPS
    uint32_t itop;   // ITOP
    uint32_t top;    // TOP
    uint32_t row[4]; // Transfer row data
    uint32_t col[4]; // Transfer column data
};
static_assert(sizeof(VIFRegisters) == (23u * sizeof(uint32_t)), "VIFRegisters layout changed unexpectedly");

// PS2 DMA registers
struct DMARegisters
{
    uint32_t chcr; // Channel control
    uint32_t madr; // Memory address
    uint32_t qwc;  // Quadword count
    uint32_t tadr; // Tag address
    uint32_t asr0; // Address stack 0
    uint32_t asr1; // Address stack 1
    uint32_t sadr; // Source address
};
static_assert(sizeof(DMARegisters) == (7u * sizeof(uint32_t)), "DMARegisters layout changed unexpectedly");

struct JumpTable
{
    uint32_t address = 0;          // Base address of the jump table
    uint32_t baseRegister = 0;     // Register used for index
    std::vector<uint32_t> targets; // Jump targets
};

struct GsKeptPacket; // [legendia] gs/gs_kept_packet.h

class PS2Memory
{
public:
    PS2Memory();
    ~PS2Memory();

    PS2Memory(const PS2Memory &) = delete;
    PS2Memory &operator=(const PS2Memory &) = delete;
    PS2Memory(PS2Memory &&) = delete;
    PS2Memory &operator=(PS2Memory &&) = delete;

    // Initialize memory
    bool initialize(size_t ramSize = PS2_RAM_SIZE);

    // Memory access methods
    uint8_t *getRDRAM() { return m_rdram; }
    uint8_t *getScratchpad() { return m_scratchpad; }
    Ps2Ipu &ipu() { return m_ipu; }
    uint8_t *getIOPRAM() { return iop_ram; }
    uint64_t dmaStartCount() const { return m_dmaStartCount.load(std::memory_order_relaxed); }
    uint64_t gifCopyCount() const { return m_gifCopyCount.load(std::memory_order_relaxed); }
    uint64_t gsWriteCount() const { return m_gsWriteCount.load(std::memory_order_relaxed); }
    uint64_t vifWriteCount() const { return m_vifWriteCount.load(std::memory_order_relaxed); }
    uint64_t getVU0CodeGeneration() const { return m_vu0CodeGeneration.load(std::memory_order_relaxed); }
    uint64_t getVU1CodeGeneration() const { return m_vu1CodeGeneration.load(std::memory_order_relaxed); }

    // Read/write memory
    uint8_t read8(uint32_t address);
    uint16_t read16(uint32_t address);
    uint32_t read32(uint32_t address);
    uint64_t read64(uint32_t address);
    __m128i read128(uint32_t address);

    void write8(uint32_t address, uint8_t value);
    void write16(uint32_t address, uint16_t value);
    void write32(uint32_t address, uint32_t value);
    void write64(uint32_t address, uint64_t value);
    void write128(uint32_t address, __m128i value);

    // TLB handling
    uint32_t translateAddress(uint32_t virtualAddress);
    bool tlbRead(uint32_t index, uint32_t &vpn, uint32_t &pfn, uint32_t &mask, bool &valid) const;
    bool tlbWrite(uint32_t index, uint32_t vpn, uint32_t pfn, uint32_t mask, bool valid);
    int32_t tlbProbe(uint32_t vpn) const;
    size_t tlbEntryCount() const { return m_tlbEntries.size(); }

    // Hardware register interface
    bool writeIORegister(uint32_t address, uint32_t value);
    uint32_t readIORegister(uint32_t address);

    // EE timers advance from the scheduler's emulated EE-cycle clock. The
    // returned mask uses bits 0..3 for newly raised TIM0..TIM3 interrupts.
    uint32_t advanceEeTimers(uint64_t eeCycles) noexcept;
    // [legendia] advanceEeTimers at every scheduler checkpoint (millions a second): inline when the steps before the
    // timers would change nothing (the IPU releases nothing, fromIPU's DMA is off, GIF_STAT's FQC is clear and both
    // registers already exist), else the full call. The same state and the same result either way.
    uint32_t advanceEeTimersFast(uint64_t eeCycles) noexcept
    {
        if (eeCycles != 0u && m_ipu.advanceIsNoop())
        {
            const auto *chcr = m_ioRegisters.find(0x1000B000u);
            const auto *gifStat = m_ioRegisters.find(0x10003020u);
            if (chcr && (chcr->second & 0x100u) == 0u && (!gifStat || (gifStat->second & 0x1F000000u) == 0u))
            {
                m_eeTimerPendingCycles += eeCycles;
                if (m_eeTimerPendingCycles < m_eeTimerNextEventCycles)
                    return 0u;
                return applyEeTimerCycles();
            }
        }
        return advanceEeTimers(eeCycles);
    }
    // [legendia] EeScheduler::checkpointFast: advanceEeTimersFast's inline case when it raises no interrupt (true, the
    // cycles added to the pending ones); false, with nothing changed, when advanceEeTimersFast would do more.
#if defined(_MSC_VER)
    __forceinline
#else
    __attribute__((always_inline))
#endif
    bool tryAdvanceEeTimersQuiet(uint64_t eeCycles) noexcept
    {
        if (!m_ipu.advanceIsNoop() || m_eeTimerPendingCycles + eeCycles >= m_eeTimerNextEventCycles)
            return false;
        const auto *chcr = m_ioRegisters.find(0x1000B000u);
        const auto *gifStat = m_ioRegisters.find(0x10003020u);
        if (!chcr || (chcr->second & 0x100u) != 0u || (gifStat && (gifStat->second & 0x1F000000u) != 0u))
            return false;
        m_eeTimerPendingCycles += eeCycles;
        return true;
    }
    // [legendia] EeScheduler::armCheckpointRoom: whether tryAdvanceEeTimersQuiet would take eeCycles below `room`
    // (the cycles to the timers' next event); false when it would take none.
    bool eeTimersQuietRoom(uint64_t &room) noexcept
    {
        if (!m_ipu.advanceIsNoop() || m_eeTimerPendingCycles >= m_eeTimerNextEventCycles)
            return false;
        const auto *chcr = m_ioRegisters.find(0x1000B000u);
        const auto *gifStat = m_ioRegisters.find(0x10003020u);
        if (!chcr || (chcr->second & 0x100u) != 0u || (gifStat && (gifStat->second & 0x1F000000u) != 0u))
            return false;
        room = m_eeTimerNextEventCycles - m_eeTimerPendingCycles;
        return true;
    }
    [[nodiscard]] uint64_t cyclesUntilNextEeTimerInterrupt() const noexcept;
    void resetEeTimers() noexcept;

    using GifPacketCallback = std::function<void(const uint8_t *, uint32_t)>;
    void setGifPacketCallback(GifPacketCallback cb) { m_gifPacketCallback = std::move(cb); }
    // [legendia] The GPU model path: a model block's command goes to the GS where VU1's PATH1 packet would.
    // (packet: the GIF packet VU1 kicked for the block, for a GS dump)
    using GifModelCallback = std::function<void(const uint8_t *, uint32_t, const uint8_t *, uint32_t)>;
    void setGifModelCallback(GifModelCallback cb) { m_gifModelCallback = std::move(cb); }
    // [legendia] The GPU model path, step C: while a model block's program has not been run (or its command waits
    // for its kick), VU1 tells which block (its first qword). Before anything writes that block or the microcode,
    // or the EE touches VU1 memory, the callback runs (VU1Interpreter::modelTouched(false)): VU1 then runs the
    // program late, from the input it would have had. Before a write to the lights' qwords (1014..1020, which the
    // program reads too; the game sends new ones between objects): modelTouched(true), VU1 keeps the old ones for
    // a late run.
    void setVu1Watch(uint32_t top, bool lights)
    {
        m_vu1WatchTop = top;
        m_vu1WatchLights = lights;
    }
    void clearVu1Watch() { m_vu1WatchTop = kNoVu1Watch; }
    void setVu1WatchCallback(std::function<void(bool)> cb) { m_vu1WatchCallback = std::move(cb); }
    void vu1WatchWrite(uint32_t firstQword, uint32_t qwords)
    {
        if (m_vu1WatchTop != kNoVu1Watch)
            vu1WatchRange(firstQword, qwords);
    }
    void vu1WatchAll()
    {
        if (m_vu1WatchTop != kNoVu1Watch && m_vu1WatchCallback)
            m_vu1WatchCallback(false);
    }
    void submitGifModel(const uint8_t *data, uint32_t sizeBytes, const uint8_t *packet, uint32_t packetBytes);
    void setGifArbiter(GifArbiter *arbiter) { m_gifArbiter = arbiter; }

    using Vu1MscalCallback = std::function<void(uint32_t startPC, uint32_t top, uint32_t itop)>;
    // [legendia] Stage B: a template (strips false) or strips of it (gs/pc/model/model_item.h).
    using Vu1ModelCallback = std::function<void(bool strips, const uint8_t *data, uint32_t n)>;
    void setVu1ModelCallback(Vu1ModelCallback cb) { m_vu1ModelCallback = std::move(cb); }
    void setVu1MscalCallback(Vu1MscalCallback cb) { m_vu1MscalCallback = std::move(cb); }
    using Vu1MscntCallback = std::function<void(uint32_t top, uint32_t itop)>;
    void setVu1MscntCallback(Vu1MscntCallback cb) { m_vu1MscntCallback = std::move(cb); }

    uint8_t *getVU1Code() { return m_vu1Code; }
    const uint8_t *getVU1Code() const { return m_vu1Code; }
    uint8_t *getVU1Data() { return m_vu1Data; }
    // [legendia] Frame interpolation (legendia/frame_interpolation.h): the shadow VU1's data memory (nullptr when off), and
    // whether a VIF1 chain started since the last call (the shadow VU1 then takes the real VU1's state).
    uint8_t *getVU1DataShadow() { return m_vu1DataShadow; }
    bool consumeShadowResync() { return m_shadowResync.exchange(false, std::memory_order_acq_rel); }
    const uint8_t *getVU1Data() const { return m_vu1Data; }
    uint8_t *getVU0Code() { return m_vu0Code; }
    const uint8_t *getVU0Code() const { return m_vu0Code; }
    uint8_t *getVU0Data() { return m_vu0Data; }
    const uint8_t *getVU0Data() const { return m_vu0Data; }

    bool isPath3Masked() const { return m_path3Masked; }
    void flushMaskedPath3Packets(bool drainImmediately = true);

    void submitGifPacket(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool drainImmediately = true, bool path2DirectHl = false);
    void processGIFPacket(uint32_t srcPhysAddr, uint32_t qwCount);
    void processGIFPacket(const uint8_t *data, uint32_t sizeBytes);
    bool tryProcessNativeGifImageUploadChain(GS &gs, uint32_t tadr, uint32_t chcr);
    bool tryProcessNativeGifPackedChain(GS &gs, uint32_t tadr, uint32_t chcr);
    void processVIF0Data(uint32_t srcPhysAddr, uint32_t sizeBytes);
    void processVIF0Data(const uint8_t *data, uint32_t sizeBytes);
    void processVIF1Data(uint32_t srcPhysAddr, uint32_t sizeBytes);
    void processVIF1Data(const uint8_t *data, uint32_t sizeBytes);
    void processPendingTransfers();
    // [legendia] The DMAC causes completed since the last call, into out (cleared first; its capacity is reused).
    // Returns false at once, without a lock, when there are none (it is called after every Store32 and at every
    // scheduler checkpoint).
    bool consumeCompletedDmacCauses(std::vector<uint32_t> &out);
    bool hasCompletedDmacCauses() const noexcept { return m_completedDmacCount.load(std::memory_order_acquire) != 0u; }

    // [legendia] The VIF1/GIF feed (VIF1 commands, VU1 microprograms, XGKICK/PATH1, PATH2, PATH3 and the GS frontend)
    // on its own thread (on by default; PS2X_VU1_THREAD=0 turns it off). DMA kicks copy their data and queue it in issue order; the guest
    // sees the same results as with synchronous processing because every place where the EE can observe the
    // feed's state waits for the queue to drain first (syncFeed): GS privileged registers, VU1 memory, VIF1/GIF
    // register writes, EE-side GS access (PS2Runtime::gs()) and EE-side GIF submissions.
    // Programs whose effect on the EE context is not known in advance (VU1 D/T stops enabled in FBRST) run
    // synchronously. Work that only has to happen after everything queued so far (the vblank's scanout and CSR
    // FIELD, the display registers from sceGsPutDispEnv) goes into the queue as well (runInFeedOrder), so the EE
    // does not wait for it; the EE waits at a vblank only for the previous vblank's marker (one frame of overlap,
    // no growing backlog).
    // See docs/journal/vu1.md ("VU1 in its own thread: the VIF1/GIF feed in parallel with the game's code").
    enum class FeedSync : uint8_t
    {
        GsReg,
        Vu1Mem,
        VifGifReg,
        Gs,
        Vsync,
        GifSubmit,
        Sync,
        Count
    };
    void syncFeed(FeedSync reason);
    // Runs fn after everything queued so far: at once on the calling thread when the queue is empty (or the feed
    // is synchronous), else as a job on the feed thread. Returns the job's ticket (0 when it already ran).
    uint64_t runInFeedOrder(std::function<void()> fn);
    // Waits until the job with this ticket (from runInFeedOrder) has run.
    void waitFeedTicket(uint64_t ticket, FeedSync reason);
    // [legendia] whether the feed thread has finished the job with that ticket (0 = ran directly)
    bool feedTicketDone(uint64_t ticket) const { return ticket == 0u || m_feedDone.load(std::memory_order_acquire) >= ticket; }
    bool feedThreadEnabled() const { return m_feedEnabled; }
    bool onFeedThread() const
    {
        if (!m_feedEnabled)
            return false;
        const std::thread::id id = std::this_thread::get_id();
        return id == m_feedThreadId || (m_vifStageEnabled && id == m_vuThreadId);
    }
    // FBRST as it was when the running job was queued (read by the VU1 callbacks on the feed thread).
    uint32_t feedJobFbrst() const { return m_feedJobFbrst; }
    // Asked on the EE thread before queueing: may the work run asynchronously (fbrst out: FBRST to run it with)?
    using FeedGate = std::function<bool(uint32_t &fbrst)>;
    void setFeedGate(FeedGate gate) { m_feedGate = std::move(gate); }
    // Guard: work that belongs to the feed thread, done elsewhere while jobs are still queued, is a missing sync
    // point. Counted in the [feed] stats line and the first few logged.
    void checkFeedOwner(const char *what);
    void startFeedThread();
    void stopFeedThread();
    std::string feedStatsLine();

    int pollDmaRegisters();

    // [legendia] INTC_STAT (0x1000F000): an interrupt source sets its bit whether or not INTC_MASK enables it; the
    // kernel clears the bits of the causes it takes (EeScheduler::dispatchIrq); writing 1 clears a bit. Libgraph's
    // sceGsSyncV polls it.
    void raiseIntcStat(uint32_t cause) { if (cause < 32u) m_intcStat.fetch_or(1u << cause, std::memory_order_acq_rel); }
    void ackIntcStat(uint32_t cause) { if (cause < 32u) m_intcStat.fetch_and(~(1u << cause), std::memory_order_acq_rel); }
    uint32_t intcStat() const { return m_intcStat.load(std::memory_order_acquire); }
    // INTC_MASK (0x1000F010): 0 after reset; EnableIntc/DisableIntc set and clear a cause, a guest write of 1 toggles.
    uint32_t intcMask() const { return m_intcMask.load(std::memory_order_acquire); }
    void setIntcMaskBit(uint32_t cause, bool enabled)
    {
        if (cause < 32u)
        {
            if (enabled)
                m_intcMask.fetch_or(1u << cause, std::memory_order_acq_rel);
            else
                m_intcMask.fetch_and(~(1u << cause), std::memory_order_acq_rel);
        }
    }
    void resetIntc() { m_intcStat.store(0u); m_intcMask.store(0u); }

    // Track code modifications for self-modifying code
    void registerCodeRegion(uint32_t start, uint32_t end);
    bool isCodeAddress(uint32_t address) const;
    bool isCodeModified(uint32_t address, uint32_t size);
    void clearModifiedFlag(uint32_t address, uint32_t size);

    // GS register accessors
    GSRegisters &gs() { return gs_regs; }
    const GSRegisters &gs() const { return gs_regs; }
    uint8_t *getGSVRAM() { return m_gsVRAM; }
    const uint8_t *getGSVRAM() const { return m_gsVRAM; }
    bool hasSeenGifCopy() const { return m_seenGifCopy; }
    // Main RAM (32MB)
    uint8_t *m_rdram;

    // Scratchpad memory (16KB)
    uint8_t *m_scratchpad;

    // IOP RAM (2MB)
    uint8_t *iop_ram;

    bool m_seenGifCopy;
    std::atomic<uint64_t> m_dmaStartCount{0};
    std::atomic<uint64_t> m_gifCopyCount{0};
    std::atomic<uint64_t> m_gsWriteCount{0};
    std::atomic<uint64_t> m_vifWriteCount{0};
    std::atomic<uint64_t> m_vu0CodeGeneration{0};
    std::atomic<uint64_t> m_vu1CodeGeneration{0};
    // I/O registers
    // [legendia] The EE's register block 0x10000000-0x1000FFFF in a flat array instead of a hash map (looked up
    // thousands of times per frame by DMA/VIF/GIF code). Same semantics as the map it replaces: a register exists
    // once written or touched with [] (as map::operator[] inserts 0), find()/count() tell untouched ones apart.
    // Other addresses still go to a map.
    class IoRegisterFile
    {
    public:
        using Entry = std::pair<const uint32_t, uint32_t>;
        IoRegisterFile()
        {
            m_block.reserve(kWords);
            for (uint32_t i = 0; i < kWords; ++i)
                m_block.emplace_back(kBase + i * 4u, 0u);
            m_present.assign(kWords, 0u);
        }
        uint32_t &operator[](uint32_t address)
        {
            if (const uint32_t i = slot(address); i != kNone)
            {
                m_present[i] = 1u;
                return m_block[i].second;
            }
            return m_other[address];
        }
        Entry *find(uint32_t address)
        {
            if (const uint32_t i = slot(address); i != kNone)
                return m_present[i] ? &m_block[i] : nullptr;
            const auto it = m_other.find(address);
            return it == m_other.end() ? nullptr : &*it;
        }
        Entry *end() { return nullptr; }
        size_t count(uint32_t address) { return find(address) ? 1u : 0u; }
        void clear()
        {
            for (Entry &e : m_block)
                e.second = 0u;
            m_present.assign(kWords, 0u);
            m_other.clear();
        }

    private:
        static constexpr uint32_t kBase = 0x10000000u, kWords = 0x10000u / 4u, kNone = 0xFFFFFFFFu;
        static uint32_t slot(uint32_t address)
        {
            const uint32_t off = address - kBase;
            return (off < 0x10000u && (off & 3u) == 0u) ? off / 4u : kNone;
        }
        std::vector<Entry> m_block;      // heap: PS2Runtime (and this) can live on the stack
        std::vector<uint8_t> m_present;
        std::unordered_map<uint32_t, uint32_t> m_other;
    };
    IoRegisterFile m_ioRegisters;

    // Registers
    GSRegisters gs_regs;
    uint8_t *m_gsVRAM;
    VIFRegisters vif0_regs;
    VIFRegisters vif1_regs;
    DMARegisters dma_regs[10]; // 10 DMA channels

    // TLB entries
    struct TLBEntry
    {
        uint32_t vpn;
        uint32_t pfn;
        uint32_t mask;
        bool valid;
    };

    std::vector<TLBEntry> m_tlbEntries;

    GifPacketCallback m_gifPacketCallback;
    GifModelCallback m_gifModelCallback;
    Vu1ModelCallback m_vu1ModelCallback;
    static constexpr uint32_t kNoVu1Watch = 0xFFFFFFFFu;
    uint32_t m_vu1WatchTop = kNoVu1Watch;
    bool m_vu1WatchLights = false; // a write to the lights' qwords is still to be told
    std::function<void(bool)> m_vu1WatchCallback;
    void vu1WatchRange(uint32_t firstQword, uint32_t qwords);
    void vu1MemAccess(); // the EE reads or writes VU1 memory
    GifArbiter *m_gifArbiter = nullptr;
    Vu1MscalCallback m_vu1MscalCallback;
    Vu1MscntCallback m_vu1MscntCallback;

    uint8_t *m_vu0Code = nullptr;
    uint8_t *m_vu0Data = nullptr;
    uint8_t *m_vu1Code = nullptr;
    uint8_t *m_vu1Data = nullptr;
    uint8_t *m_vu1DataShadow = nullptr;      // [legendia] frame interpolation
    const std::vector<ShadowPatch> *m_vif1ShadowPatches = nullptr; // those of the VIF1 data being processed
    std::atomic<bool> m_shadowResync{false};
    void vif1ChainStartShadow();
    bool m_path3Masked = false;
    uint32_t m_vif1PendingPath2ImageQwc = 0u;
    bool m_vif1PendingPath2DirectHl = false;
    // [legendia] true when the pending IMAGE data continues raw in the next VIF1 transfer (a DIRECT was cut
    // short by the end of the DMA data); false when it arrives as the payload of the next DIRECT command.
    bool m_vif1PendingPath2ImageRaw = false;
    std::vector<std::vector<uint8_t>> m_path3MaskedFifo;

    // [legendia] The bytes of a DMA transfer on their way to the feed: a growable buffer whose append is a size check
    // and a memcpy, inline. A field frame gathers ~20,700 tags of 8-128 bytes each into its chains; std::vector's
    // insert (out of line, made for inserting anywhere) cost more than the copies themselves on the EE thread. Never
    // zero-filled (every byte is written before it is read).
    class DmaBytes
    {
    public:
        DmaBytes() = default;
        DmaBytes(const uint8_t *data, size_t size) { append(data, size); }
        DmaBytes(DmaBytes &&o) noexcept
            : m_data(std::move(o.m_data)), m_size(o.m_size), m_capacity(o.m_capacity), m_refs(std::move(o.m_refs)),
              m_refBytes(o.m_refBytes), m_spans(std::move(o.m_spans)), m_spanCount(o.m_spanCount), m_items(o.m_items), mirrorKick(o.mirrorKick)
        {
            o.m_items = 0u;
            o.m_spans.clear();
            o.m_spanCount = 0u;
            o.m_size = o.m_capacity = 0u;
            o.m_refs.clear();
            o.m_refBytes = 0u;
            o.mirrorKick = 0u;
        }
        DmaBytes &operator=(DmaBytes &&o) noexcept
        {
            m_data = std::move(o.m_data);
            m_size = o.m_size;
            m_capacity = o.m_capacity;
            m_refs = std::move(o.m_refs);
            m_refBytes = o.m_refBytes;
            m_spans = std::move(o.m_spans);
            m_spanCount = o.m_spanCount;
            m_items = o.m_items;
            o.m_items = 0u;
            o.m_spans.clear();
            o.m_spanCount = 0u;
            mirrorKick = o.mirrorKick;
            o.m_size = o.m_capacity = 0u;
            o.m_refs.clear();
            o.m_refBytes = 0u;
            o.mirrorKick = 0u;
            return *this;
        }
        // The bytes in one piece: only without references (hasRefs; else flatten).
        const uint8_t *data() const noexcept { return m_data.get(); }
        // The bytes of the transfer: the owned ones and the referenced ones (DmaMirror).
        size_t size() const noexcept { return m_size + m_refBytes; }
        size_t ownedSize() const noexcept { return m_size; }
        bool empty() const noexcept { return size() == 0u; }
        size_t capacity() const noexcept { return m_capacity; }
        void clear() noexcept
        {
            m_size = 0u;
            m_refs.clear();
            m_refBytes = 0u;
            m_spanCount = 0u;
            m_items = 0u;
            m_repeats.clear();
            mirrorKick = 0u;
        }
        // [legendia] The next n bytes of the transfer are one DMA tag's data from EE address `ea` (the VIF1 stage's
        // packet cache knows a packet by where the game keeps it).
        struct Span
        {
            uint32_t off, len, ea;
            uint32_t kind; // kSpanModelHead: a model block item's values (below), not a tag's data
            // The data is one reference (m_refs[ref]) to bytes with this version (DmaMirror::lookup): the same ea, len
            // and version are the same bytes. 0: copied, or in more than one piece. kSpanLeftOut: src instead of ref.
            uint64_t version;
            union
            {
                uint64_t ref;
                const uint8_t *src;
            };
        };
        // (Written field by field in place: a Span made beside the list and copied in as one piece waited for its own
        // four stores, a measurable part of the chain walk.)
        Span &addSpan()
        {
            if (m_spanCount == m_spans.size())
                m_spans.resize(std::max<size_t>(1024u, m_spans.size() * 2u));
            return m_spans[m_spanCount++];
        }
        void noteSpan(uint32_t ea, size_t n)
        {
            Span &s = addSpan();
            s.off = static_cast<uint32_t>(size());
            s.len = static_cast<uint32_t>(n);
            s.ea = ea;
            s.kind = 0u;
            s.version = 0u;
            s.ref = 0u;
        }
        // The span just noted is all of the reference about to be appended.
        void spanIsRef(uint64_t version)
        {
            Span &s = m_spans[m_spanCount - 1u];
            s.version = version;
            s.ref = m_refs.size();
        }
        // [legendia] A model block's head (journal/vu1.md "The block's head as one op"). The game's model draw
        // (FUN_001456F0 / FUN_001459C0) writes a block's own values as three tags in one piece, always in this
        // form: a REF to its six constant qwords (NOP, UNPACK V4-32 of six to 0x1ED), a CNT without data (UNPACK
        // V4-8 of one to 0x1F3 with the four packet offsets in the tag), and a REF to its mesh packet (UNPACK S-32
        // of one, the patch list's end mark, with its value in the tag).
        // The chain walk takes three tags of exactly that form in one step: the same VIF bytes go into the
        // transfer (what the other readers of the transfer take: an unstaged job, the extra frames' VU1, the
        // verify switches), with the first 120 noted as a span of this kind; the VIF1 stage takes such a span as
        // one op (kOpModelHead) without decoding it. Nothing in the game's memory is changed.
        static constexpr uint32_t kSpanModelHead = 1u;
        static constexpr uint32_t kModelHeadBytes = 120u; // 8 + 96 (the constants), 8 (the offsets), 8 (the end mark)
        void noteModelHead(uint32_t ea)
        {
            noteSpan(ea, kModelHeadBytes);
            m_spans[m_spanCount - 1u].kind = kSpanModelHead;
        }
        // [legendia] In the VIF1 stage's own span list (vifTransferBytes): a packet the stage knows, by its version. Its
        // bytes are not in the stage's copy of the transfer (off: where they belong); they are at src if needed.
        static constexpr uint32_t kSpanLeftOut = 2u;
        // [legendia] Model strips taken where the game draws them (gs/pc/model/model_item.h): no VIF bytes.
        static constexpr uint32_t kSpanModelItem = 3u;
        size_t noteModelItem()
        {
            noteSpan(0u, 0u);
            m_spans[m_spanCount - 1u].kind = kSpanModelItem;
            ++m_items;
            return m_spanCount - 1u;
        }
        void endModelItem(size_t span) { m_spans[span].len = static_cast<uint32_t>(size()) - m_spans[span].off; }
        uint32_t modelItems() const noexcept { return m_items; }
        uint8_t *ownedAt(size_t at) noexcept { return m_data.get() + at; }
        const Span *spans() const noexcept { return m_spans.data(); }
        size_t spanCount() const noexcept { return m_spanCount; }
        // [legendia] n bytes at src (DmaMirror's copy, which stays as it is until the chain has run) as the next
        // bytes of the transfer, without copying them.
        void appendRef(const uint8_t *src, size_t n)
        {
            Ref &r = m_refs.emplace_back(); // (field by field in place, as addSpan)
            r.at = m_size;
            r.len = static_cast<uint32_t>(n);
            r.src = src;
            m_refBytes += n;
        }
        bool hasRefs() const noexcept { return !m_refs.empty(); }
        size_t refCount() const noexcept { return m_refs.size(); }
        void resolveRepeats()
        {
            for (const auto &r : m_repeats)
                m_refs[r.first].src = m_data.get() + r.second;
            m_repeats.clear();
        }
        // [legendia] n own bytes from `at` (at offset `from` of the transfer, no reference among them) and the `count`
        // spans noted in them, from number `span` on, once more at the end: a reference to
        // them where they stand (the time of the chain walk goes to writing the transfer's bytes, not to its tags).
        // resolveRepeats makes it one like the others, once nothing more is appended (growing moves the bytes).
        void repeat(size_t at, uint32_t n, uint32_t from, uint32_t span, uint32_t count)
        {
            const uint32_t to = static_cast<uint32_t>(size());
            m_repeats.push_back({static_cast<uint32_t>(m_refs.size()), at});
            appendRef(nullptr, n);
            for (uint32_t k = 0; k < count; ++k)
            {
                const Span o = m_spans[span + k]; // (a copy: addSpan may move the list)
                Span &s = addSpan();
                s = o;
                s.off = to + (o.off - from);
            }
        }
        // The transfer in one piece: data() itself without references, else put together in scratch.
        const uint8_t *flat(DmaBytes &scratch) const
        {
            if (m_refs.empty())
                return m_data.get();
            scratch.clear();
            scratch.reserve(size());
            size_t own = 0u;
            for (const Ref &r : m_refs)
            {
                if (r.at > own)
                    scratch.append(m_data.get() + own, r.at - own);
                own = r.at;
                scratch.append(r.src, r.len);
            }
            if (m_size > own)
                scratch.append(m_data.get() + own, m_size - own);
            return scratch.data();
        }
        uint64_t mirrorKick = 0u; // the chain's number when it refers to DmaMirror's copy (else 0)
        struct Ref
        {
            size_t at;     // before the owned byte at this offset
            uint32_t len;
            const uint8_t *src;
        };
        const std::vector<Ref> &refs() const noexcept { return m_refs; }
        void reserve(size_t n)
        {
            if (n > m_capacity)
                grow(n);
        }
        void append(const uint8_t *src, size_t n)
        {
            if (m_size + n > m_capacity)
                grow(m_size + n);
            std::memcpy(m_data.get() + m_size, src, n);
            m_size += n;
        }
        // [legendia] Room for n more own bytes, written in place; then the bytes that count (took).
        uint8_t *room(size_t n)
        {
            if (m_size + n > m_capacity)
                grow(m_size + n);
            return m_data.get() + m_size;
        }
        void took(size_t n) noexcept { m_size += n; }

    private:
        void grow(size_t need)
        {
            const size_t cap = std::max(need, m_capacity + m_capacity / 2u + 4096u);
            std::unique_ptr<uint8_t[]> d(new uint8_t[cap]);
            if (m_size)
                std::memcpy(d.get(), m_data.get(), m_size);
            m_data = std::move(d);
            m_capacity = cap;
        }
        std::unique_ptr<uint8_t[]> m_data;
        size_t m_size = 0u, m_capacity = 0u;
        std::vector<Ref> m_refs;
        std::vector<std::pair<uint32_t, size_t>> m_repeats; // (reference, its place in the own bytes) until resolveRepeats
        size_t m_refBytes = 0u;
        std::vector<Span> m_spans; // (the first m_spanCount of them; the rest is room)
        size_t m_spanCount = 0u;
        uint32_t m_items = 0; // (spans of kind kSpanModelItem)
    };

    struct PendingTransfer
    {
        bool fromScratchpad = false;
        uint32_t srcAddr = 0;
        uint32_t qwc = 0;
        DmaBytes chainData;
        // [legendia] Frame interpolation: the in-between transform qwords of the chain (by offset, ascending), its
        // id, and whether a VIF1 chain starts here.
        std::vector<ShadowPatch> shadowPatches;
        uint64_t shadowId = 0;
        bool chainStart = false;
    };
    std::vector<PendingTransfer> m_pendingGifTransfers;
    std::vector<PendingTransfer> m_pendingVif0Transfers;
    std::vector<PendingTransfer> m_pendingVif1Transfers;
    std::mutex m_completedDmacMutex;
    std::vector<uint32_t> m_completedDmacCauses;
    std::atomic<uint32_t> m_completedDmacCount{0}; // [legendia] entries in m_completedDmacCauses (lock-free empty test)

    // [legendia] feed thread (see syncFeed)
    struct FeedSegment
    {
        uint8_t kind = 0; // 0: a PATH3 packet, 1: VIF1 data
        DmaBytes data;
        std::vector<ShadowPatch> shadowPatches; // [legendia] see PendingTransfer
        uint64_t shadowId = 0;
        bool chainStart = false;
    };
    struct FeedJob
    {
        std::vector<FeedSegment> segments;
        bool drain = true; // drain the GIF arbiter afterwards (DMA kicks; not VIF1 FIFO writes)
        uint32_t fbrst = 0;
        std::function<void()> fn; // runInFeedOrder work (after the segments)
    };
    // [legendia] DMA data buffers in circulation: a chain is gathered into one (EE thread), moved into a feed
    // segment, and the feed thread hands it back after running it. A 3D frame moves several MB through here; fresh
    // vectors meant a heap allocation (large blocks: new, zeroed pages, faulted in on first touch) and a second copy
    // into the job for every chain, on the EE thread, which is the one that limits the game's speed.
    class DmaBufferPool
    {
    public:
        DmaBytes acquire(size_t capacity);
        void release(DmaBytes &&buf);

    private:
        std::mutex m_mutex;
        std::vector<DmaBytes> m_free;
    };
    DmaBufferPool m_dmaBuffers;
    // [legendia] VIF1 chains refer to unchanged RAM pages' copy instead of copying them (ps2_dma_mirror.h;
    // PS2X_NO_DMA_MIRROR=1: copied as before). m_dmaMirrorKick numbers the chains.
    std::unique_ptr<DmaMirror> m_dmaMirror;
    uint64_t m_dmaMirrorKick = 0u;
    static constexpr uint32_t kMirrorMinBytes = 128u;
    // [legendia] A list a VIF1 chain CALLs, walked once per chain (ps2_vif1_chain.cpp). PS2X_DMA_CALL_LISTS=0:
    // each time it is called.
    struct CalledList
    {
        uint64_t chain = 0; // the chain it was walked in (0: none)
        size_t at = 0;      // its first own byte in the transfer
        uint32_t ea = 0, bytes = 0, from = 0, span = 0, spans = 0, tags = 0, lastTagUpper = 0;
    };
    static constexpr uint32_t kCalledLists = 1024u;
    std::vector<CalledList> m_calledLists;
    struct Vif1Walk
    {
        uint32_t tagAddr = 0, asr0 = 0, asr1 = 0, asp = 0, tags = 0, lastTagUpper = 0, maxTags = 0, repeated = 0;
        bool modelHead = false;
    };
    // The chain's plain tags from walk.tagAddr on into the transfer; stops before the first other tag.
    void walkVif1Chain(Vif1Walk &walk, DmaBytes &out, uint64_t kick);
    void takeModelItem(uint32_t tagAddr, DmaBytes &out, uint64_t kick);
    void dmaMirrorDone(const DmaBytes &d)
    {
        if (d.mirrorKick && m_dmaMirror)
            m_dmaMirror->done(d.mirrorKick);
    }
    // [legendia] The feed in two stages on two cores (PS2X_VIF_STAGE=0: one thread as before). The feed thread
    // (stage A, "legendia VIF1") takes the jobs in order, puts chains together, parses the VIF1 commands and decodes
    // the UNPACKs; what has to happen in VU1's order (the UNPACKs' writes into VU1 data memory, microprograms,
    // MPG, DIRECT/PATH2, MSKPATH3, PATH3 packets, the job's drain and fn) goes as a list of ops to stage B
    // ("legendia VU1/feed"), which runs it in the same order as before. VU1 data memory and code memory, the GIF
    // arbiter and the GS are touched only by B; the VIF1 registers and the parse state only by A. An UNPACK whose
    // result needs VU1 memory's old contents beyond write-protected fields (V3 with no next element, the VL=3 formats
    // on the reference path, PS2X_VIF_VERIFY) waits until B has run everything before it and writes directly.
    // Frame interpolation (legendia_shadow) keeps the one-thread order: its jobs go through A unparsed.
    // See docs/journal/vu1.md "The feed in two steps on two cores".
    // The ops of a job: a growable buffer that is never zero-filled (every byte is written before it is read).
    class VifOpBuf
    {
    public:
        uint8_t *extend(size_t n)
        {
            if (m_size + n > m_cap)
            {
                const size_t cap = std::max(m_size + n, m_cap * 2u + 65536u);
                std::unique_ptr<uint8_t[]> d(new uint8_t[cap]);
                if (m_size)
                    std::memcpy(d.get(), m_data.get(), m_size);
                m_data = std::move(d);
                m_cap = cap;
            }
            uint8_t *p = m_data.get() + m_size;
            m_size += n;
            return p;
        }
        const uint8_t *data() const noexcept { return m_data.get(); }
        size_t size() const noexcept { return m_size; }
        bool empty() const noexcept { return m_size == 0u; }
        void clear() noexcept { m_size = 0u; }

    private:
        std::unique_ptr<uint8_t[]> m_data;
        size_t m_size = 0u, m_cap = 0u;
    };
    struct StagedJob
    {
        FeedJob job;
        VifOpBuf ops;                // VifOp records (empty: none)
        std::vector<DmaBytes> flats; // chains with references put together (the ops point into them)
        uint32_t fbrst = 0;
        bool staged = false; // false: runFeedJob(job) as before
        bool final = true;   // false: a piece (the ops before a direct UNPACK); job, flats and done stay with the last
    };
    // One op: a 24-byte header, for Unpack followed by n 16-byte values, for Gif2Inline by n bytes (padded to 8).
    enum VifOpType : uint8_t
    {
        kOpPath3 = 1,   // ptr, n: a PATH3 packet
        kOpUnpack,      // a: first VU1 vector, b: write-protected lanes (4 bits per cycle position 0..3), c: CL | WL << 8, n: writes
        kOpMpg,         // ptr, b: byte address in VU1 code memory, n: bytes
        kOpMscal,       // b: start pc, c: TOP, n: ITOP
        kOpMscnt,       // c: TOP, n: ITOP
        kOpGif2,        // ptr, n, flag: DIRECTHL
        kOpGif2Inline,  // n, flag: DIRECTHL
        kOpMaskPath3,   // flag: masked
        kOpGif2Kept,    // ptr: a GsKeptPacket, flag: DIRECTHL
        kOpCached,      // ptr: a VifPacket whose ops are run in this op's place; b, c: the next such packet's address (0: none known),
                        // to fetch ahead; n: its opsHead follow, n bytes (0: not a mesh packet)
        kOpModelHead,   // a model block's head (DmaBytes::kSpanModelHead): a: TOPS, b: the packet offsets, c: the end mark's vector; then six
                        // constant qwords and the mark's value (8 bytes)
        kOpModelTemplate, // (gs/pc/model/model_item.h) n: bytes that follow: an ItemTemplate and its command
        kOpModelStrips,   // n: ItemStrips that follow, drawn with the last template
    };
    struct VifOp
    {
        uint8_t type = 0, flag = 0;
        uint16_t a = 0;
        uint32_t b = 0, c = 0, n = 0;
        const uint8_t *ptr = nullptr;
    };
    static_assert(sizeof(VifOp) == 24, "VifOp layout");
    // Appends an op (and room for extra bytes after it, returned).
    static uint8_t *emitVifOp(VifOpBuf &ops, const VifOp &op, size_t extra = 0u)
    {
        uint8_t *p = ops.extend(sizeof(VifOp) + ((extra + 7u) & ~size_t(7u)));
        std::memcpy(p, &op, sizeof(VifOp));
        return p + sizeof(VifOp);
    }
    // [legendia] The VIF1 stage's packet cache (GPU model path, step D). The game keeps a model's VIF packets (its
    // meshes) in its own memory and names them in the chain by reference, the same bytes frame after frame. A packet
    // is known by where it is (EE address, length); when its bytes and the VIF registers it reads are what they were,
    // stage A hands stage B the ops it made the first time (kOpCached) instead of decoding the packet again. Only
    // packets that become UNPACK ops and MSCAL / MSCNT; the result is what decoding gives, byte for byte.
    // PS2X_VIF_PACKET_CACHE=0: off. PS2X_VIF_PACKET_LOG=1: counts per 600 chains.
    struct VifPacket
    {
        uint32_t ea = 0, len = 0, extra = 0; // (extra: the bytes after it that were compared too: a V3 reads one element on)
        uint32_t align = 0;                  // its place in the transfer, modulo 16 (a V2's fourth word depends on it)
        uint32_t bytes = 0;                  // what it holds
        uint64_t usedSeq = 0, usedChain = 0; // stage A: the stage B item its last use is in, the transfer of that use
        VIFRegisters before{}, after{};
        bool needMask = false, needCycle = false; // the packet reads MASK / CYCLE before it sets them
        bool setMask = false, setCycle = false;   // it sets them
        bool usable = false;                      // false: not a packet the cache holds (as it is with these bytes)
        uint32_t extraWord = 0;                   // (those bytes)
        std::unique_ptr<uint8_t[]> src;
        // From here on what stage B reads (lines of their own: A writes the ones above for every use).
        alignas(64) std::unique_ptr<uint8_t[]> ops;
        uint32_t opsSize = 0;
        // A model block's mesh packet (it writes every word of the block's vertices and their count, then starts
        // the program on the block at meshTop): the mesh as the model command carries it (model_draw.h) and its
        // hash, worked out once. meshN 0: not one.
        uint32_t meshN = 0, meshTop = 0;
        // The packet writes no bone weights and indices (each vertex's qwords 4 and 5; a mesh of the scenery): the
        // kept mesh has zeros there and stands for the block only when its variant has no bones (they are read by
        // the skinned variants alone: model_program_ref.h, pc_model.comp).
        bool meshPlain = false;
        uint64_t meshHash = 0;
        std::unique_ptr<uint32_t[]> mesh;
        mutable uint32_t meshSlot = 0xFFFFFFFFu; // stage B: the slot it last had in the renderer's pool (checked there)
        // Step D, second part: such a packet's ops in two parts, when each of its unpacks lies wholly inside or
        // wholly outside the block's vertex area (qwords 0x15D..0x1EC): the ones inside (the mesh), which stage B
        // leaves out while nothing reads them (vu1MeshNeeded), and the rest with the program start at the end.
        // cover: the words of the vertex area the mesh ops write (4 bits a qword).
        std::unique_ptr<uint8_t[]> opsMesh, opsHead;
        uint32_t opsMeshSize = 0, opsHeadSize = 0;
        uint64_t cover[9] = {};
    };
    // Step D, second part (stage B's thread, or another thread while B is idle and synced). A model block's mesh
    // that was not written into VU1 memory is held per block (two blocks: the game's two buffers); it is written
    // after all (vu1MeshNeeded) before anything reads the vertex area or writes part of it: a VU1 program that
    // really runs, another unpack into the area, an unstaged job, the EE touching VU1 memory.
    bool vu1MeshHeldAny() const { return m_vu1MeshHeldCount != 0u || m_vu1MeshPending != nullptr; }
    void vu1MeshNeeded(int why)
    {
        if (vu1MeshHeldAny())
            vu1MeshWrite(why);
    }
    // (PS2X_VIF_PACKET_LOG) The start address of a program that makes held meshes be written.
    void vu1MeshNoteProgram(uint32_t pc)
    {
        if (vu1MeshHeldAny())
            ++m_vu1MeshPrograms[pc];
    }
    std::unordered_map<uint32_t, uint64_t> m_vu1MeshPrograms;
    // The program start of the pending mesh's block was a skipped model block: the mesh stays unwritten.
    void vu1MeshKeep();
    static constexpr uint32_t kMeshAreaFirst = 0x15Du, kMeshAreaQwords = 0x90u;
    // (stage B, inside a VU1 program start) The mesh of the block at `top` when the cached packet being run wrote
    // all of it: its vertex count (0: not known this way), words and hash.
    uint32_t vu1PacketMesh(uint32_t top, const uint32_t *&mesh, uint64_t &hash, bool &plain, uint32_t *&slot) const
    {
        const VifPacket *p = m_vu1Packet;
        if (!p || p->meshN == 0u || p->meshTop != top)
            return 0u;
        plain = p->meshPlain;
        mesh = p->mesh.get();
        hash = p->meshHash;
        slot = &p->meshSlot;
        return p->meshN;
    }
    struct VifPacketKey
    {
        std::vector<VifPacket *> variants;
        bool dead = false; // its bytes or the registers keep changing: not looked at again
    };
    std::unordered_map<uint64_t, VifPacketKey> m_vifPackets; // stage A's
    size_t m_vifPacketBytes = 0;
    static constexpr size_t kVifPacketCap = 160u << 20; // (the square with its crowd: 130 MB)
    struct VifLearn
    {
        bool active = false, sawMask = false, sawCycle = false, needMask = false, needCycle = false;
        uint32_t ea = 0, len = 0, end = 0, extra = 0, align = 0;
        size_t opsAt = 0;
        uint64_t gen = 0, version = 0;
        VIFRegisters before{};
        VifPacketKey *key = nullptr;
        const VifPacket *verify = nullptr; // PS2X_VIF_PACKET_VERIFY=1: the cached packet this decoding is compared with
    } m_vifLearn;
    // [legendia] A model's mesh by what it is, not by its bytes (journal/vu1.md "The mesh by its version"). DmaMirror
    // numbers its page copies, so a reference with the (address, length, version) of a packet the cache holds IS that
    // packet: stage A leaves its bytes out of the copy it decodes from and neither compares nor reads them.
    // One entry per such reference, with the packets its bytes made (one per TOPS: the game's two buffers).
    // PS2X_MODEL_BY_REF=0: every byte copied and compared as before. PS2X_MODEL_BY_REF_CHECK=1: the bytes of each one
    // left out are compared with the packet's all the same.
    struct VifKnown
    {
        uint32_t ea = 0, len : 24 = 0, misses : 8 = 0; // misses: times the bytes were needed after all
        uint64_t version = 0;                          // 0: empty
        const VifPacket *p[2] = {};
        GsKeptPacket *gif = nullptr; // an image packet (a DIRECT's whole data) instead of a mesh's: p are null
    };
    static constexpr uint32_t kVifKnownSets = 8192u; // (of two entries)
    std::vector<VifKnown> m_vifKnown;
    VifKnown *vifKnownAt(uint32_t ea, uint32_t len, uint64_t version);
    void vifKnownNote(const DmaBytes::Span &sp, const VifPacket *p);
    const uint8_t *vifTransferBytes(const DmaBytes &d, DmaBytes &out, uint32_t &sizeBytes);
    bool vifLeftOut(const uint8_t *data, uint32_t sizeBytes, uint32_t pos);
    void vifBringBack(const uint8_t *&data, uint32_t &sizeBytes, uint32_t &pos);
    void vifEmitCached(const VifPacket *hit);
    std::vector<DmaBytes::Span> m_vifSpanBuf; // the transfer's spans where vifTransferBytes left packets out
    struct VifLeft
    {
        uint32_t span;         // its place in m_vifSpanBuf
        const VifPacket *p[2]; // the packets its bytes made (VifKnown)
        GsKeptPacket *gif;     // or the image packet it is
    };
    // [legendia] Textures by their version (gs/gs_kept_packet.h, journal/pc-renderer.md): a DIRECT whose data is one
    // reference with a version and starts with an IMAGE tag. PS2X_TEX_BY_REF=0: its bytes go on as before.
    // PS2X_TEX_BY_REF_CHECK=1: the bytes and the word changes of each are compared all the same.
    std::unordered_map<uint64_t, std::vector<GsKeptPacket *>> m_gifKept; // by (address, length)
    size_t m_gifKeptBytes = 0;
    uint64_t m_gifKeptStats[3] = {}; // sent by address, their bytes, kept anew
    GsKeptPacket *gifKeptFor(const DmaBytes::Span &sp, const uint8_t *data);
    void gifKeptEmit(GsKeptPacket *p, bool directHl);
    void gifKeptSweep();
    VifKnown *vifKnownSlot(const DmaBytes::Span &sp);
    std::vector<VifLeft> m_vifLefts;
    size_t m_vifTransferLast = 0;             // the size of the last such copy
    size_t m_vifLeftAt = 0;                   // the first not reached yet
    uint32_t m_vifLeftOff = 0xFFFFFFFFu;      // its offset (none: the maximum)
    uint32_t m_vifLimit = 0xFFFFFFFFu;        // decoding stops here, and starts at m_vifStart (one packet alone, vifLeftOut)
    uint32_t m_vifStart = 0;
    std::vector<DmaBytes> *m_vifFlats = nullptr;
    size_t m_vifLastCached = ~size_t(0);      // the last kOpCached in the ops buffer (its successor's address goes into it)
    std::vector<uint8_t> m_vifOnePacket;
    uint64_t m_vifLeftStats[4] = {}; // left out, their bytes, decoded alone, brought back
    const DmaBytes::Span *m_vifSpans = nullptr;
    size_t m_vifSpanCount = 0, m_vifSpanAt = 0;
    uint64_t m_vifOpsGen = 0;   // stage A's ops buffer was handed on in the middle of a job (vifStageFlush)
    uint64_t m_vifPacketStats[4] = {}; // hits, learned, not usable, bytes of hits
    uint64_t m_vifModelHeadStats[2] = {}; // model block heads taken as one op, decoded as VIF after all
    bool vifModelHead(const uint8_t *data, uint32_t sizeBytes, uint32_t pos);
    uint64_t m_vifChain = 0;           // transfers stage A has decoded
    void vifPacketSweep();
    const VifPacket *vifPacketAt(const DmaBytes::Span &sp, const uint8_t *data, uint32_t sizeBytes, uint32_t pos);
    void vifPacketLearned(const uint8_t *data, uint32_t sizeBytes, uint32_t pos);
    const VifPacket *m_vu1Packet = nullptr; // stage B: the cached packet whose ops are being run
    // The held meshes of a block, oldest first: one that a later one covers is dropped, the others stay in their
    // order (written in it when needed).
    struct MeshHold
    {
        uint32_t top = 0, n = 0;
        const VifPacket *p[6] = {};
    } m_vu1MeshHold[2];
    const VifPacket *m_vu1MeshPending = nullptr;
    uint32_t m_vu1MeshHeldCount = 0;
    bool m_vu1MeshWriting = false;
    uint64_t m_vu1MeshStats[10] = {}; // held, replaced unwritten, written: by a program, an unpack, the same block's next mesh, an unstaged job, the EE, a flush, the watch, other
    void vu1MeshWrite(int why);
    void vu1MeshWriteOne(const VifPacket *p);
    void vu1MeshUnpackGuard(uint32_t first, uint32_t last);
    void vif1SubmitPath2(const uint8_t *data, uint32_t size, bool directHl, bool temporary);
    void vifStageJob(FeedJob &&job);
    void vifStagePush(StagedJob &&st);
    void vifStageFlush(); // on A: the ops so far to B, then wait until B has run everything
    void vuThreadMain();
    void runStagedJob(StagedJob &st);
    void applyVifOps(const uint8_t *ops, size_t size);
    static void storeUnpack(uint8_t *vu, const VifOp &op, const uint8_t *vals, uint32_t prefetch);
    // [legendia] Model items (gs/pc/model/model_item.h; ps2_model_items.cpp), stage A.
    void vifModelItem(const uint8_t *data, uint32_t len);
    void vifToImage(const uint8_t *bytes, uint32_t len);
    ps2x::model::ItemMesh *modelMesh(const ps2x::model::TransferEntry &t, const uint8_t *bytes);
    struct ModelMeshEntry
    {
        std::unique_ptr<ps2x::model::ItemMesh> mesh;
        std::unique_ptr<uint8_t[]> src;
        uint64_t version = 0;
    };
    // The mesh last found for a packet, one memory access away (m_modelMeshes behind it; emptied when a mesh goes).
    struct ModelMeshSlot
    {
        uint64_t version = 0;
        uint32_t ea = 0, len = 0;
        ps2x::model::ItemMesh *mesh = nullptr;
        uint64_t pad = 0;
    };
    static constexpr uint32_t kModelMeshSlots = 16384u;
    std::vector<ModelMeshSlot> m_modelMeshLast;
    std::unordered_map<uint64_t, std::vector<ModelMeshEntry>> m_modelMeshes;
    size_t m_modelMeshBytes = 0;
    void modelMeshSweep();
    std::vector<std::array<uint32_t, 4>> m_itemImage; // a block as VU1 memory would hold it, for a material's head
    VifOpBuf m_itemOps, m_itemDirect;
    std::vector<uint8_t> m_itemBytes;
    // The chain's matrices (EE thread): a number for each place a strip of the chain takes one from. The bytes are in
    // the transfer once, with the first strip that uses them.
    struct ItemMatrix
    {
        uint32_t ea = 0, chain = 0;
        uint16_t number = 0;
    };
    std::vector<ItemMatrix> m_itemMatrices; // (a hash table; `chain` tells a live entry)
    uint32_t m_itemMatrixChain = 0, m_itemMatrixCount = 0, m_itemMatrixFilled = 0;
    uint64_t m_itemMatrixKick = 0;
    uint16_t itemMatrix(uint32_t ea, DmaBytes &out, uint32_t &added);
    std::vector<const uint8_t *> m_vifMatrices; // stage A: the chain's table, for matrixAfter
    uint32_t m_vifItemOff = 0xFFFFFFFFu; // where the next item stands in the bytes being decoded
    size_t m_vifItemSpan = 0;
    const DmaBytes::Span *m_vifItemSpans = nullptr;
    size_t m_vifItemSpanCount = 0;
    void vifNextItem(size_t from);
    uint64_t m_itemStats[6] = {}; // items, strips, templates, meshes decoded, templates not built, strips without a slot
    VifOpBuf takeOpsBuffer();
    bool m_vifStageEnabled = false;
    std::thread m_vuThread;
    std::thread::id m_vuThreadId;
    std::mutex m_vuMutex;
    std::condition_variable m_vuWake;
    std::condition_variable m_vuIdle;
    std::deque<StagedJob> m_vuQueue;
    std::vector<VifOpBuf> m_opsFree;
    bool m_vuStop = false;
    uint64_t m_vuPushed = 0u;              // stage A
    std::atomic<uint64_t> m_vuRun{0};      // items stage B has finished
    VifOpBuf *m_vifOps = nullptr;          // stage A while it stages a job: where processVIF1Data's work goes
    uint32_t m_vifStageFbrst = 0u;
    std::atomic<uint64_t> m_vifStageBusyNs{0};
    std::atomic<uint64_t> m_vifStageDirect{0}; // UNPACKs written directly (vifStageFlush)
    void feedThreadMain();
    void runFeedJob(FeedJob &job);
    void enqueueFeedJob(FeedJob &&job);
    void waitFeedDone(uint64_t target);
    std::thread m_feedThread;
    std::mutex m_feedMutex;
    std::condition_variable m_feedWake;
    std::condition_variable m_feedIdle;
    std::deque<FeedJob> m_feedQueue;
    std::atomic<uint64_t> m_feedQueued{0};
    std::atomic<uint64_t> m_feedDone{0};
    bool m_feedStop = false;
    bool m_feedEnabled = false;
    std::thread::id m_feedThreadId;
    uint32_t m_feedJobFbrst = 0;
    FeedGate m_feedGate;
    std::atomic<uint64_t> m_feedSyncCount[static_cast<size_t>(FeedSync::Count)] = {};
    std::atomic<uint64_t> m_feedSyncWaited{0};
    std::atomic<uint64_t> m_feedSyncWaitNs{0};
    std::atomic<uint64_t> m_feedBusyNs{0};
    std::atomic<uint32_t> m_intcStat{0};
    std::atomic<uint32_t> m_intcMask{0};
    std::atomic<uint64_t> m_feedSyncJobs{0};
    std::atomic<uint64_t> m_feedOwnerViolations{0};

    struct CodeRegion
    {
        uint32_t start;
        uint32_t end;
        std::vector<bool> modified; // Bitmap of modified 4-byte blocks
    };
    std::vector<CodeRegion> m_codeRegions;

    bool isAddressInRegion(uint32_t address, const CodeRegion &region);
    void markModified(uint32_t address, uint32_t size);
    void markVU0CodeModified() { PS2_IF_AGRESSIVE_LOGS(m_vu0CodeGeneration.fetch_add(1, std::memory_order_relaxed)); } // [legendia] (nothing reads it otherwise)
    void markVU1CodeModified() { PS2_IF_AGRESSIVE_LOGS(m_vu1CodeGeneration.fetch_add(1, std::memory_order_relaxed)); }
    bool isScratchpad(uint32_t address) const;
    uint8_t *mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit);
    const uint8_t *mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit) const;
    struct EeTimer
    {
        uint32_t count = 0;
        uint32_t mode = 0;
        uint32_t compare = 0;
        uint32_t hold = 0;
        uint64_t clockRemainder = 0;
    };

    std::array<EeTimer, 4> m_eeTimers{};
    // [legendia] EE timers are brought up to date lazily: cycles accumulate here and are applied when they reach the
    // next possible timer interrupt (m_eeTimerNextEventCycles, from the timers' state at the last application) or
    // when the game reads or writes a timer register. Ticks and remainders carry exactly, so the counts, flags and
    // the checkpoint at which an interrupt is flagged are those of advancing at every checkpoint.
    uint64_t m_eeTimerPendingCycles = 0u;
    uint64_t m_eeTimerNextEventCycles = std::numeric_limits<uint64_t>::max();
    uint32_t applyEeTimerCycles() noexcept;
    void flushEeTimers() noexcept;
    [[nodiscard]] uint64_t cyclesUntilNextEeTimerEventFromState() const noexcept;
    bool tryProcessScratchpadDma(uint32_t channelBase, uint32_t chcr);
    bool tryStartIpuDma(uint32_t channelBase, uint32_t chcr);
    void serviceIpuDma();
    bool appendDmaSource(uint32_t address, uint32_t bytes, std::vector<uint8_t> &out) const;
    void completeDmacChannel(uint32_t channelBase, uint32_t cause);
    size_t pullToIpu(uint8_t *destination, size_t maxQuadwords);
    bool processToScratchpadChain(uint32_t chcr);
    // DMAC stall control (D_CTRL.STS/STD, D_STADR): sources advance D_STADR, drains park on REFS tags beyond it.
    static constexpr uint32_t kStallSourceFromSpr = 2u;
    static constexpr uint32_t kStallSourceFromIpu = 3u;
    bool dmaStallBlocks(uint32_t channelBase, uint32_t dataAddr, uint32_t qwc);
    void advanceDmaStallAddress(uint32_t sourceChannel, uint32_t physicalEnd);
    uint32_t m_stalledDrainChannel = 0u;
    Ps2Ipu m_ipu;
    bool m_toIpuLastTag = false;
    void queueCompletedDmacCause(uint32_t cause);
    // [legendia] SIF0 (DMA channel 5, IOP -> EE): STR in D5_CHCR shows whether the EE armed the channel
    // (sceSifSetDChain); a delivered command packet ends it and sets CIS5 in D_STAT.
    void setSif0Armed(bool armed);
    void raiseDStatChannel(uint32_t channel);
};

#endif // PS2_MEMORY_H
