#include <cfenv>
#include <chrono>
#include "runtime/ps2_memory.h"
#include "runtime/ps2_address.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_kept_packet.h"
#include "ps2_log.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "gs/pc/model/model_draw.h"
#include "gs/pc/model/model_item.h"

extern uint64_t g_legendiaVif1Kicks; // [legendia] ps2_model_items.cpp
#include <atomic>
#include <map>
#include <tuple>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <vector>

namespace
{
    inline void inRange(uint32_t offset, size_t bytes, size_t regionSize, const char *op, uint32_t address)
    {
        if (static_cast<uint64_t>(offset) + static_cast<uint64_t>(bytes) > static_cast<uint64_t>(regionSize))
        {
            throw std::runtime_error(std::string(op) + " out-of-bounds at address: 0x" + std::to_string(address));
        }
    }

    template <typename T>
    inline T loadScalar(const uint8_t *base, uint32_t offset, size_t regionSize, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        T value{};
        std::memcpy(&value, base + offset, sizeof(T));
        return value;
    }

    template <typename T>
    inline void storeScalar(uint8_t *base, uint32_t offset, size_t regionSize, T value, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        std::memcpy(base + offset, &value, sizeof(T));
    }

    inline bool isGsPrivReg(uint32_t addr)
    {
        return Ps2AddressInRange(addr, PS2_GS_PRIV_REG_BASE, PS2_GS_PRIV_REG_SIZE);
    }

    inline bool isIoRegister(uint32_t addr)
    {
        return Ps2AddressInRange(addr, PS2_IO_BASE, PS2_IO_SIZE);
    }

    inline uint64_t *gsRegPtr(GSRegisters &gs, uint32_t addr)
    {
        // Support both 64-bit base offsets and +4 dword aliases.
        uint32_t off = (addr - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        switch (off)
        {
        case 0x0000:
            return &gs.pmode;
        case 0x0010:
            return &gs.smode1;
        case 0x0020:
            return &gs.smode2;
        case 0x0030:
            return &gs.srfsh;
        case 0x0040:
            return &gs.synch1;
        case 0x0050:
            return &gs.synch2;
        case 0x0060:
            return &gs.syncv;
        case 0x0070:
            return &gs.dispfb1;
        case 0x0080:
            return &gs.display1;
        case 0x0090:
            return &gs.dispfb2;
        case 0x00A0:
            return &gs.display2;
        case 0x00B0:
            return &gs.extbuf;
        case 0x00C0:
            return &gs.extdata;
        case 0x00D0:
            return &gs.extwrite;
        case 0x00E0:
            return &gs.bgcolor;
        // CSR (offset 0x1000) is intentionally not handled here: it is
        // std::atomic<uint64_t> and no longer converts to uint64_t*. Callers must
        // check for offset 0x1000 themselves and go through writeCsrHalf/
        // writeCsrFull/gs.csr.load() instead of gsRegPtr().
        case 0x1010:
            return &gs.imr;
        case 0x1040:
            return &gs.busdir;
        case 0x1080:
            return &gs.siglblid;
        default:
            return nullptr;
        }
    }

    constexpr uint32_t kGsCsrRegOffset = 0x1000u;

    // Atomically apply a 32-bit write to one half (off=0 low dword, off=4 high
    // dword) of the GS CSR register. Bits 0..1 of the low dword (SIGNAL/FINISH) are
    // write-one-to-clear; everything else is a plain merge. Uses compare_exchange
    // so the whole read-modify-write is a single atomic step -- this register is
    // also touched by the vsync worker (FIELD bit) and the GIF (SIGNAL/FINISH) on
    // other threads, so a load-then-store here would race with them.
    inline void writeCsrHalf(std::atomic<uint64_t> &csr, uint32_t off, uint32_t value)
    {
        constexpr uint32_t kW1cMask = 0x3u;
        uint64_t expected = csr.load();
        uint64_t desired;
        do
        {
            if (off == 0u)
            {
                uint32_t oldLow = static_cast<uint32_t>(expected & 0xFFFFFFFFull);
                uint32_t mergedLow = (oldLow & kW1cMask) | (value & ~kW1cMask);
                desired = (expected & 0xFFFFFFFF00000000ull) | static_cast<uint64_t>(mergedLow);
                desired &= ~static_cast<uint64_t>(value & kW1cMask);
            }
            else
            {
                uint64_t mask = 0xFFFFFFFFull << (off * 8u);
                desired = (expected & ~mask) | (static_cast<uint64_t>(value) << (off * 8u));
            }
        } while (!csr.compare_exchange_weak(expected, desired));
    }

    // Same as writeCsrHalf but for a full 64-bit CSR write (bits 0..1 are still
    // write-one-to-clear against the current value).
    inline void writeCsrFull(std::atomic<uint64_t> &csr, uint64_t value)
    {
        constexpr uint64_t kW1cMask = 0x3ull;
        uint64_t expected = csr.load();
        uint64_t desired;
        do
        {
            desired = (expected & kW1cMask) | (value & ~kW1cMask);
            desired &= ~(value & kW1cMask);
        } while (!csr.compare_exchange_weak(expected, desired));
    }

    constexpr std::array<uint32_t, 4> kEeTimerBases = {
        0x10000000u,
        0x10000800u,
        0x10001000u,
        0x10001800u,
    };
    constexpr uint32_t kEeTimerCountOffset = 0x00u;
    constexpr uint32_t kEeTimerModeOffset = 0x10u;
    constexpr uint32_t kEeTimerCompareOffset = 0x20u;
    constexpr uint32_t kEeTimerHoldOffset = 0x30u;
    constexpr uint32_t kEeTimerModeClksMask = 0x3u;
    constexpr uint32_t kEeTimerModeConfigMask = 0x3FFu;
    constexpr uint32_t kEeTimerModeStatusMask = 0xC00u;
    constexpr uint32_t kEeTimerModeZret = 1u << 6;
    constexpr uint32_t kEeTimerModeCue = 1u << 7;
    constexpr uint32_t kEeTimerModeCmpe = 1u << 8;
    constexpr uint32_t kEeTimerModeOvfe = 1u << 9;
    constexpr uint32_t kEeTimerModeEquf = 1u << 10;
    constexpr uint32_t kEeTimerModeOvff = 1u << 11;
    constexpr uint64_t kEeClockHz = 294912000ull;
    constexpr std::array<uint64_t, 4> kEeTimerClockHz = {
        147456000ull,
        9216000ull,
        576000ull,
        15734ull,
    };

    inline bool decodeEeTimerRegister(uint32_t address, size_t &timerIndex, uint32_t &offset)
    {
        for (size_t index = 0; index < kEeTimerBases.size(); ++index)
        {
            const uint32_t candidateOffset = address - kEeTimerBases[index];
            if (candidateOffset == kEeTimerCountOffset ||
                candidateOffset == kEeTimerModeOffset ||
                candidateOffset == kEeTimerCompareOffset ||
                (index < 2u && candidateOffset == kEeTimerHoldOffset))
            {
                timerIndex = index;
                offset = candidateOffset;
                return true;
            }
        }
        return false;
    }

    constexpr uint64_t ticksUntilMatch(uint32_t count, uint32_t target)
    {
        const uint32_t distance = (target - count) & 0xFFFFu;
        return distance == 0u ? 0x10000ull : static_cast<uint64_t>(distance);
    }

    struct DmaTagView
    {
        uint16_t qwc = 0;
        uint8_t id = 0;
        bool irq = false;
        uint32_t addr = 0;
        uint32_t upper = 0;
    };

    inline DmaTagView decodeDmaTag(uint64_t tag)
    {
        DmaTagView out{};
        out.qwc = static_cast<uint16_t>(tag & 0xFFFFu);
        out.id = static_cast<uint8_t>((tag >> 28u) & 0x7u);
        out.irq = ((tag >> 31u) & 0x1ull) != 0ull;
        // Bit 31 is the scratchpad select; resolveContiguous maps it.
        out.addr = static_cast<uint32_t>(tag >> 32u);
        out.upper = static_cast<uint32_t>((tag >> 16u) & 0xFFFFu);
        return out;
    }

    inline uint32_t gifTagNloop(uint64_t tagLo)
    {
        return static_cast<uint32_t>(tagLo & 0x7FFFu);
    }

    inline uint8_t gifTagFlg(uint64_t tagLo)
    {
        return static_cast<uint8_t>((tagLo >> 58u) & 0x3u);
    }

    inline uint32_t gifTagNreg(uint64_t tagLo)
    {
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60u) & 0xFu);
        return nreg == 0u ? 16u : nreg;
    }

}

// Helpers for GS VRAM addressing (PSMCT32 path).
static inline uint32_t gs_vram_offset(uint32_t basePage, uint32_t x, uint32_t y, uint32_t fbw)
{
    // basePage is in 2048-byte units; fbw is in blocks of 64 pixels.
    uint32_t strideBytes = fbw * 64 * 4;
    return basePage * 2048 + y * strideBytes + x * 4;
}

PS2Memory::PS2Memory()
    : m_rdram(nullptr), m_scratchpad(nullptr), iop_ram(nullptr), m_seenGifCopy(false), m_gsVRAM(nullptr)
{
    ps2SetScratchpadHostPtr(nullptr);
    m_ipu.setInputSource([this](uint8_t *destination, size_t maxQuadwords)
                         { return pullToIpu(destination, maxQuadwords); });
}

PS2Memory::~PS2Memory()
{
    stopFeedThread();
    m_dmaMirror.reset(); // (RAM writable again, the fault handler gone)
    if (m_rdram)
    {
        ps2FreeGuestRam(m_rdram);
        m_rdram = nullptr;
    }

    if (m_scratchpad)
    {
        ps2SetScratchpadHostPtr(nullptr);
        delete[] m_scratchpad;
        m_scratchpad = nullptr;
    }

    if (m_gsVRAM)
    {
        delete[] m_gsVRAM;
        m_gsVRAM = nullptr;
    }

    if (m_vu1Code)
    {
        delete[] m_vu1Code;
        m_vu1Code = nullptr;
    }
    if (m_vu1Data)
    {
        delete[] m_vu1Data;
        m_vu1Data = nullptr;
    }
    if (m_vu0Code)
    {
        delete[] m_vu0Code;
        m_vu0Code = nullptr;
    }
    if (m_vu0Data)
    {
        delete[] m_vu0Data;
        m_vu0Data = nullptr;
    }

    if (iop_ram)
    {
        delete[] iop_ram;
        iop_ram = nullptr;
    }
}

bool PS2Memory::initialize(size_t ramSize)
{
    auto cleanup = [this]()
    {
        m_dmaMirror.reset();
        ps2FreeGuestRam(m_rdram);
        delete[] m_scratchpad;
        delete[] iop_ram;
        delete[] m_gsVRAM;
        delete[] m_vu0Code;
        delete[] m_vu0Data;
        delete[] m_vu1Code;
        delete[] m_vu1Data;
        m_rdram = nullptr;
        m_scratchpad = nullptr;
        ps2SetScratchpadHostPtr(nullptr);
        iop_ram = nullptr;
        m_gsVRAM = nullptr;
        m_vu0Code = nullptr;
        m_vu0Data = nullptr;
        m_vu1Code = nullptr;
        m_vu1Data = nullptr;
    };

    cleanup();
    m_seenGifCopy = false;
    m_dmaStartCount.store(0, std::memory_order_relaxed);
    m_gifCopyCount.store(0, std::memory_order_relaxed);
    m_gsWriteCount.store(0, std::memory_order_relaxed);
    m_vifWriteCount.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(m_completedDmacMutex);
        m_completedDmacCauses.clear();
        m_completedDmacCount.store(0u, std::memory_order_release);
    }
    m_codeRegions.clear();
    m_path3Masked = false;
    m_path3MaskedFifo.clear();
    m_vif1PendingPath2ImageQwc = 0u;
    m_vif1PendingPath2DirectHl = false;
    m_vif1PendingPath2ImageRaw = false;
    resetEeTimers();

    try
    {
        // Allocate main RAM
        // [legendia] Page aligned (DmaMirror protects its pages).
        m_rdram = ps2AllocGuestRam(ramSize);
        if (!m_rdram)
            throw std::bad_alloc();
        std::memset(m_rdram, 0, ramSize);
        m_dmaMirrorKick = 0u;
        if (!std::getenv("PS2X_NO_DMA_MIRROR"))
        {
            m_dmaMirror = std::make_unique<DmaMirror>();
            if (!m_dmaMirror->init(m_rdram, ramSize))
                m_dmaMirror.reset();
        }

        // Allocate scratchpad
        m_scratchpad = new uint8_t[PS2_SCRATCHPAD_SIZE];
        std::memset(m_scratchpad, 0, PS2_SCRATCHPAD_SIZE);
        ps2SetScratchpadHostPtr(m_scratchpad);

        // Initialize EE TLB entries (R5900 has 48 entries).
        m_tlbEntries.assign(48, TLBEntry{0, 0, 0, false});

        // Allocate IOP RAM
        iop_ram = new uint8_t[2 * 1024 * 1024]; // 2MB

        // Initialize IOP RAM with zeros
        std::memset(iop_ram, 0, 2 * 1024 * 1024);

        // Initialize I/O registers
        m_ioRegisters.clear();

        // Initialize GS registers
        memset(&gs_regs, 0, sizeof(gs_regs));
        // memset zero-fills std::atomic<uint64_t>::csr's bytes, which is not itself
        // a guaranteed-valid atomic store; make the zero-initialization explicit.
        gs_regs.csr.store(0);
        gs_regs.dispfb1 = (0ULL << 0) | (10ULL << 9) | (0ULL << 15) | (0ULL << 32) | (0ULL << 43);
        gs_regs.display1 = (0ULL << 0) | (0ULL << 12) | (0ULL << 23) | (0ULL << 27) | (639ULL << 32) | (447ULL << 44);
        gs_regs.dispfb2 = gs_regs.dispfb1;
        gs_regs.display2 = gs_regs.display1;

        // Allocate GS VRAM (4MB)
        m_gsVRAM = new uint8_t[PS2_GS_VRAM_SIZE];
        std::memset(m_gsVRAM, 0, PS2_GS_VRAM_SIZE);

        m_vu0Code = new uint8_t[PS2_VU0_CODE_SIZE];
        m_vu0Data = new uint8_t[PS2_VU0_DATA_SIZE];
        std::memset(m_vu0Code, 0, PS2_VU0_CODE_SIZE);
        std::memset(m_vu0Data, 0, PS2_VU0_DATA_SIZE);

        m_vu1Code = new uint8_t[PS2_VU1_CODE_SIZE];
        m_vu1Data = new uint8_t[PS2_VU1_DATA_SIZE];
        std::memset(m_vu1Code, 0, PS2_VU1_CODE_SIZE);
        std::memset(m_vu1Data, 0, PS2_VU1_DATA_SIZE);
        if (legendia_interp::enabled())
        {
            m_vu1DataShadow = new uint8_t[PS2_VU1_DATA_SIZE];
            std::memset(m_vu1DataShadow, 0, PS2_VU1_DATA_SIZE);
        }
        markVU0CodeModified();
        markVU1CodeModified();

        // Initialize VIF registers
        memset(&vif0_regs, 0, sizeof(vif0_regs));
        memset(&vif1_regs, 0, sizeof(vif1_regs));

        // Initialize DMA registers
        memset(dma_regs, 0, sizeof(dma_regs));

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error initializing PS2 memory: " << e.what() << std::endl;
        cleanup();
        return false;
    }
}

void PS2Memory::resetEeTimers() noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    m_eeTimers = {};
    m_eeTimerPendingCycles = 0u;
    m_eeTimerNextEventCycles = std::numeric_limits<uint64_t>::max();
}

void PS2Memory::flushEeTimers() noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    // Before a timer register is read or written: the pending cycles never reach an interrupt (they are applied as
    // soon as they do), so no interrupt is lost here.
    if (m_eeTimerPendingCycles != 0u)
        (void)applyEeTimerCycles();
}

uint32_t PS2Memory::advanceEeTimers(uint64_t eeCycles) noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (eeCycles == 0u)
    {
        return 0u;
    }
    try
    {
        m_ipu.advance(eeCycles);
        serviceIpuDma();
    }
    catch (...)
    {
    }

    constexpr uint32_t kGifStat = 0x10003020u;
    constexpr uint32_t kGifFqcMask = 0x1F000000u;
    auto gifStatIt = m_ioRegisters.find(kGifStat);
    if (gifStatIt != m_ioRegisters.end())
        gifStatIt->second &= ~kGifFqcMask;

    m_eeTimerPendingCycles += eeCycles;
    if (m_eeTimerPendingCycles < m_eeTimerNextEventCycles)
        return 0u;
    return applyEeTimerCycles();
}

uint32_t PS2Memory::applyEeTimerCycles() noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    const uint64_t eeCycles = m_eeTimerPendingCycles;
    m_eeTimerPendingCycles = 0u;
    uint32_t interruptMask = 0u;
    for (size_t index = 0; index < m_eeTimers.size(); ++index)
    {
        EeTimer &timer = m_eeTimers[index];
        if ((timer.mode & kEeTimerModeCue) == 0u)
        {
            continue;
        }

        const uint64_t clockHz = kEeTimerClockHz[timer.mode & kEeTimerModeClksMask];
        const uint64_t wholeSeconds = eeCycles / kEeClockHz;
        const uint64_t remainingCycles = eeCycles % kEeClockHz;
        const uint64_t scaled = remainingCycles * clockHz + timer.clockRemainder;
        const uint64_t ticks = wholeSeconds * clockHz + scaled / kEeClockHz;
        timer.clockRemainder = scaled % kEeClockHz;
        if (ticks == 0u)
        {
            continue;
        }

        const uint32_t oldCount = timer.count & 0xFFFFu;
        const uint32_t compare = timer.compare & 0xFFFFu;
        const uint64_t compareDistance = ticksUntilMatch(oldCount, compare);
        const uint64_t overflowDistance = 0x10000ull - oldCount;
        const bool zeroReturn = (timer.mode & kEeTimerModeZret) != 0u;
        const bool compareReached = ticks >= compareDistance;
        bool overflowReached = false;

        if (zeroReturn)
        {
            overflowReached = ticks >= overflowDistance && overflowDistance <= compareDistance;
            if (compareReached)
            {
                const uint64_t remaining = ticks - compareDistance;
                timer.count = compare == 0u
                                  ? static_cast<uint32_t>(remaining & 0xFFFFu)
                                  : static_cast<uint32_t>(remaining % compare);
            }
            else
            {
                timer.count = static_cast<uint32_t>((oldCount + ticks) & 0xFFFFu);
            }
        }
        else
        {
            overflowReached = ticks >= overflowDistance;
            timer.count = static_cast<uint32_t>((oldCount + ticks) & 0xFFFFu);
        }

        if (compareReached && (timer.mode & kEeTimerModeCmpe) != 0u && (timer.mode & kEeTimerModeEquf) == 0u)
        {
            timer.mode |= kEeTimerModeEquf;
            interruptMask |= 1u << index;
        }
        if (overflowReached && (timer.mode & kEeTimerModeOvfe) != 0u && (timer.mode & kEeTimerModeOvff) == 0u)
        {
            timer.mode |= kEeTimerModeOvff;
            interruptMask |= 1u << index;
        }
    }
    m_eeTimerNextEventCycles = cyclesUntilNextEeTimerEventFromState();
    return interruptMask;
}

uint64_t PS2Memory::cyclesUntilNextEeTimerInterrupt() const noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    const uint64_t next = m_eeTimerNextEventCycles;
    if (next == std::numeric_limits<uint64_t>::max())
        return next;
    return next > m_eeTimerPendingCycles ? next - m_eeTimerPendingCycles : 1u;
}

uint64_t PS2Memory::cyclesUntilNextEeTimerEventFromState() const noexcept
{
    uint64_t nearest = std::numeric_limits<uint64_t>::max();
    for (const EeTimer &timer : m_eeTimers)
    {
        if ((timer.mode & kEeTimerModeCue) == 0u)
        {
            continue;
        }

        const uint32_t count = timer.count & 0xFFFFu;
        const uint32_t compare = timer.compare & 0xFFFFu;
        const uint64_t compareDistance = ticksUntilMatch(count, compare);
        const uint64_t overflowDistance = 0x10000ull - count;
        uint64_t eventTicks = std::numeric_limits<uint64_t>::max();

        if ((timer.mode & kEeTimerModeCmpe) != 0u &&
            (timer.mode & kEeTimerModeEquf) == 0u)
        {
            eventTicks = compareDistance;
        }
        const bool overflowCanOccur = (timer.mode & kEeTimerModeZret) == 0u ||
                                      overflowDistance <= compareDistance;
        if (overflowCanOccur &&
            (timer.mode & kEeTimerModeOvfe) != 0u &&
            (timer.mode & kEeTimerModeOvff) == 0u)
        {
            eventTicks = std::min(eventTicks, overflowDistance);
        }
        if (eventTicks == std::numeric_limits<uint64_t>::max())
        {
            continue;
        }

        const uint64_t clockHz = kEeTimerClockHz[timer.mode & kEeTimerModeClksMask];
        const uint64_t numerator = eventTicks * kEeClockHz - timer.clockRemainder;
        const uint64_t cycles = (numerator + clockHz - 1u) / clockHz;
        nearest = std::min(nearest, std::max<uint64_t>(1u, cycles));
    }
    return nearest;
}

bool PS2Memory::isScratchpad(uint32_t address) const
{
    return ps2IsScratchpadAddress(address);
}

uint8_t *PS2Memory::mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit)
{
    return const_cast<uint8_t *>(static_cast<const PS2Memory *>(this)->mapVuMemory(physAddr, size, offset, limit));
}

const uint8_t *PS2Memory::mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit) const
{
    auto mapRange = [&](uint32_t base, uint32_t rangeSize, const uint8_t *ptr) -> const uint8_t *
    {
        if (!ptr || physAddr < base)
        {
            return nullptr;
        }
        const uint32_t local = physAddr - base;
        if (local >= rangeSize || size > (rangeSize - local))
        {
            return nullptr;
        }
        offset = local;
        limit = rangeSize;
        return ptr;
    };

    if (const uint8_t *ptr = mapRange(PS2_VU0_CODE_BASE, PS2_VU0_CODE_SIZE, m_vu0Code))
    {
        return ptr;
    }
    if (const uint8_t *ptr = mapRange(PS2_VU0_DATA_BASE, PS2_VU0_DATA_SIZE, m_vu0Data))
    {
        return ptr;
    }
    if (const uint8_t *ptr = mapRange(PS2_VU1_CODE_BASE, PS2_VU1_CODE_SIZE, m_vu1Code))
    {
        return ptr;
    }
    return mapRange(PS2_VU1_DATA_BASE, PS2_VU1_DATA_SIZE, m_vu1Data);
}

uint32_t PS2Memory::translateAddress(uint32_t virtualAddress)
{
    if (isScratchpad(virtualAddress))
    {
        return ps2ScratchpadOffset(virtualAddress);
    }

    // EE uncached aliases of main RAM (per PS2 memory map):
    //   0x20000000-0x3FFFFFFF -> 32MB mirror of RDRAM
    // This includes the accelerated window rooted at 0x30100000.
    if (Ps2IsUncachedRamMirrorAddress(virtualAddress))
    {
        return virtualAddress & PS2_RAM_MASK;
    }

    // KSEG0/KSEG1 direct-mapped window.
    if (Ps2IsKseg01Address(virtualAddress))
    {
        return Ps2DirectMappedPhysicalAddress(virtualAddress);
    }

    // In this runtime, low segments are treated as physical-style addresses already.
    if (virtualAddress < 0x80000000)
    {
        return virtualAddress;
    }

    // KSEG2/KSEG3 are TLB mapped.
    if (Ps2IsKseg23Address(virtualAddress))
    {
        for (const auto &entry : m_tlbEntries)
        {
            if (entry.valid)
            {
                // PageMask uses bits [24:13]. Build an address-level mask (plus 4KB base page bits).
                const uint32_t mask = entry.mask & 0x01FFE000u;
                const uint32_t compareMask = ~(mask | 0xFFFu);
                if ((virtualAddress & compareMask) == (entry.vpn & compareMask))
                {
                    // TLB hit
                    const uint32_t pageOffsetMask = mask | 0xFFFu;
                    const uint32_t physBase = entry.pfn << 12;
                    return physBase | (virtualAddress & pageOffsetMask);
                }
            }
        }
        throw std::runtime_error("TLB miss for address: 0x" + std::to_string(virtualAddress));
    }

    return virtualAddress;
}

bool PS2Memory::tlbRead(uint32_t index, uint32_t &vpn, uint32_t &pfn, uint32_t &mask, bool &valid) const
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    const TLBEntry &entry = m_tlbEntries[index];
    vpn = entry.vpn;
    pfn = entry.pfn;
    mask = entry.mask;
    valid = entry.valid;
    return true;
}

bool PS2Memory::tlbWrite(uint32_t index, uint32_t vpn, uint32_t pfn, uint32_t mask, bool valid)
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    TLBEntry &entry = m_tlbEntries[index];
    entry.vpn = vpn & 0xFFFFF000u;
    entry.pfn = pfn & 0x000FFFFFu;
    entry.mask = mask & 0x01FFE000u;
    entry.valid = valid;
    return true;
}

int32_t PS2Memory::tlbProbe(uint32_t vpn) const
{
    const uint32_t normalizedVpn = vpn & 0xFFFFF000u;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_tlbEntries.size()); ++i)
    {
        const TLBEntry &entry = m_tlbEntries[i];
        if (!entry.valid)
        {
            continue;
        }

        const uint32_t mask = entry.mask & 0x01FFE000u;
        const uint32_t compareMask = ~(mask | 0xFFFu);
        if ((normalizedVpn & compareMask) == (entry.vpn & compareMask))
        {
            return static_cast<int32_t>(i);
        }
    }

    return -1;
}

uint8_t PS2Memory::read8(uint32_t address)
{
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return m_scratchpad[physAddr];
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return m_rdram[physAddr];
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint8_t), vuOffset, vuLimit))
    {
        if (vuMem == m_vu1Code || vuMem == m_vu1Data)
            vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
        (void)vuLimit;
        return vuMem[vuOffset];
    }
    else if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 3) * 8;
        return static_cast<uint8_t>((value >> shift) & 0xFF);
    }

    return 0;
}

uint16_t PS2Memory::read16(uint32_t address)
{
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit read at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read16 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint16_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read16 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint16_t), vuOffset, vuLimit))
    {
        if (vuMem == m_vu1Code || vuMem == m_vu1Data)
            vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
        return loadScalar<uint16_t>(vuMem, vuOffset, vuLimit, "read16 vu", address);
    }
    else if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 2) * 8;
        return static_cast<uint16_t>((value >> shift) & 0xFFFF);
    }

    return 0;
}

uint32_t PS2Memory::read32(uint32_t address)
{
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        uint32_t off = address & 7;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            uint64_t val = gs_regs.csr.load();
            return (uint32_t)(val >> (off * 8));
        }
        uint64_t *reg = gsRegPtr(gs_regs, address);
        if (!reg)
            return 0;
        uint64_t val = *reg;
        return (uint32_t)(val >> (off * 8));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read32 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint32_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read32 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint32_t), vuOffset, vuLimit))
    {
        if (vuMem == m_vu1Code || vuMem == m_vu1Data)
            vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
        return loadScalar<uint32_t>(vuMem, vuOffset, vuLimit, "read32 vu", address);
    }
    else if (isIoRegister(physAddr))
    {
        return readIORegister(physAddr);
    }

    return 0;
}

uint64_t PS2Memory::read64(uint32_t address)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            return gs_regs.csr.load();
        }
        uint64_t *reg = gsRegPtr(gs_regs, address);
        return reg ? *reg : 0;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read64 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint64_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read64 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint64_t), vuOffset, vuLimit))
    {
        if (vuMem == m_vu1Code || vuMem == m_vu1Data)
            vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
        return loadScalar<uint64_t>(vuMem, vuOffset, vuLimit, "read64 vu", address);
    }

    // libmpeg polls IPU_CMD/IPU_TOP with ld: DATA in the low word, BUSY in bit 63.
    if (address >= Ps2Ipu::kRegCmd && address < Ps2Ipu::kRegTop + 0x10u)
    {
        serviceIpuDma();
        return static_cast<uint64_t>(m_ipu.readRegister(address)) |
               (static_cast<uint64_t>(m_ipu.readRegister(address + 4u)) << 32);
    }

    // 64-bit IO read: compose from the two adjacent 32-bit IO register slots
    // to avoid any side-effects from read32 handlers.
    if (isIoRegister(address))
    {
        uint32_t lo = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t hi = m_ioRegisters.count(address + 4) ? m_ioRegisters[address + 4] : 0u;
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
    return (uint64_t)read32(address) | ((uint64_t)read32(address + 4) << 32);
}

__m128i PS2Memory::read128(uint32_t address)
{
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit read at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (!scratch && physAddr == 0x10007000u) // IPU_out_FIFO
    {
        alignas(16) uint8_t fifoData[16];
        m_ipu.readOutputFifo(fifoData);
        serviceIpuDma();
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(fifoData));
    }

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "read128 scratchpad", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]));
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        inRange(physAddr, sizeof(__m128i), PS2_RAM_SIZE, "read128 rdram", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]));
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(__m128i), vuOffset, vuLimit))
    {
        if (vuMem == m_vu1Code || vuMem == m_vu1Data)
            vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
        inRange(vuOffset, sizeof(__m128i), vuLimit, "read128 vu", address);
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(vuMem + vuOffset));
    }

    // 128-bit reads are primarily for quad-word loads in the EE, which are only valid for RAM areas
    // Return zeroes for unsupported areas
    return _mm_setzero_si128();
}

void PS2Memory::write8(uint32_t address, uint8_t value)
{
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        m_scratchpad[physAddr] = value;
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        m_rdram[physAddr] = value;
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint8_t), vuOffset, vuLimit))
        {
            if (vuMem == m_vu1Code || vuMem == m_vu1Data)
                vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
            (void)vuLimit;
            vuMem[vuOffset] = value;
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        // IO registers - handle byte writes by modifying the appropriate byte in the word
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 3) * 8;
        uint32_t mask = ~(0xFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        writeIORegister(regAddr, newValue);
    }
}

void PS2Memory::write16(uint32_t address, uint16_t value)
{
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit write at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write16 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        storeScalar<uint16_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write16 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint16_t), vuOffset, vuLimit))
        {
            if (vuMem == m_vu1Code || vuMem == m_vu1Data)
                vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
            storeScalar<uint16_t>(vuMem, vuOffset, vuLimit, value, "write16 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 2) * 8;
        uint32_t mask = ~(0xFFFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        writeIORegister(regAddr, newValue);
    }
}

void PS2Memory::write32(uint32_t address, uint32_t value)
{
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        uint32_t off = address & 7;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff < kGsCsrRegOffset)
        {
            // [legendia] Display registers (PMODE..BGCOLOR): only the vblank marker reads them on the feed thread,
            // so the write goes in queue order instead of waiting for the queue (EE reads sync first).
            if (uint64_t *reg = gsRegPtr(gs_regs, address))
                runInFeedOrder([reg, off, value]
                               { const uint64_t mask = 0xFFFFFFFFULL << (off * 8);
                                 *reg = (*reg & ~mask) | ((uint64_t)value << (off * 8)); });
            return;
        }
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        if (regOff == kGsCsrRegOffset)
        {
            // CSR: bits 0..1 of the low dword are write-one-to-clear status bits.
            // Done as a single atomic RMW -- see writeCsrHalf's comment.
            writeCsrHalf(gs_regs.csr, off, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            uint64_t mask = 0xFFFFFFFFULL << (off * 8);
            uint64_t newVal = (*reg & ~mask) | ((uint64_t)value << (off * 8));
            *reg = newVal;
        }
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write32 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        // Check if this might be code modification
        markModified(address, 4);

        storeScalar<uint32_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write32 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint32_t), vuOffset, vuLimit))
        {
            if (vuMem == m_vu1Code || vuMem == m_vu1Data)
                vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
            storeScalar<uint32_t>(vuMem, vuOffset, vuLimit, value, "write32 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        writeIORegister(physAddr, value);
    }
}

void PS2Memory::write64(uint32_t address, uint64_t value)
{
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff < kGsCsrRegOffset)
        {
            // [legendia] Display registers in queue order (see write32).
            if (uint64_t *reg = gsRegPtr(gs_regs, address))
                runInFeedOrder([reg, value]
                               { *reg = value; });
            return;
        }
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        if (regOff == kGsCsrRegOffset)
        {
            // CSR: bits 0..1 are write-one-to-clear status bits. Done as a single
            // atomic RMW -- see writeCsrFull's comment.
            writeCsrFull(gs_regs.csr, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            *reg = value;
        }
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write64 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        markModified(address, 8);
        storeScalar<uint64_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write64 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint64_t), vuOffset, vuLimit))
        {
            if (vuMem == m_vu1Code || vuMem == m_vu1Data)
                vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
            storeScalar<uint64_t>(vuMem, vuOffset, vuLimit, value, "write64 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        write32(address, (uint32_t)value);
        write32(address + 4, (uint32_t)(value >> 32));
    }
}

void PS2Memory::write128(uint32_t address, __m128i value)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit write at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (!scratch && physAddr == 0x10004000u) // VIF0_FIFO
    {
        alignas(16) uint8_t fifoData[16];
        _mm_storeu_si128(reinterpret_cast<__m128i *>(fifoData), value);
        processVIF0Data(fifoData, sizeof(fifoData));
        return;
    }
    if (!scratch && physAddr == 0x10005000u) // VIF1_FIFO
    {
        alignas(16) uint8_t fifoData[16];
        _mm_storeu_si128(reinterpret_cast<__m128i *>(fifoData), value);
        uint32_t fbrst = 0;
        if (m_feedEnabled && !onFeedThread() && m_feedGate && m_feedGate(fbrst))
        {
            FeedJob job;
            job.drain = false;
            job.fbrst = fbrst;
            job.segments.push_back({1u, DmaBytes(fifoData, sizeof(fifoData))});
            enqueueFeedJob(std::move(job));
            return;
        }
        syncFeed(FeedSync::Sync);
        processVIF1Data(fifoData, sizeof(fifoData));
        return;
    }
    if (!scratch && physAddr == 0x10007010u) // IPU_in_FIFO
    {
        alignas(16) uint8_t fifoData[16];
        _mm_storeu_si128(reinterpret_cast<__m128i *>(fifoData), value);
        m_ipu.writeInputFifo(fifoData);
        return;
    }

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "write128 scratchpad", address);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]), value);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        markModified(address, 16);
        inRange(physAddr, sizeof(__m128i), PS2_RAM_SIZE, "write128 rdram", address);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]), value);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(__m128i), vuOffset, vuLimit))
        {
            if (vuMem == m_vu1Code || vuMem == m_vu1Data)
                vu1MemAccess(); // [legendia] VU1 memory belongs to the feed thread
            inRange(vuOffset, sizeof(__m128i), vuLimit, "write128 vu", address);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vuMem + vuOffset), value);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        // Non-RAM 128-bit stores are modeled as two 64-bit stores.
        uint64_t lo = _mm_extract_epi64(value, 0);
        uint64_t hi = _mm_extract_epi64(value, 1);

        write64(address, lo);
        write64(address + 8, hi);
    }
}

bool PS2Memory::writeIORegister(uint32_t address, uint32_t value)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (address == 0x1000F000u) // [legendia] INTC_STAT: write 1 to clear
    {
        m_intcStat.fetch_and(~value, std::memory_order_acq_rel);
        return true;
    }
    if (address == 0x1000F010u) // [legendia] INTC_MASK: write 1 to toggle
    {
        m_intcMask.fetch_xor(value & 0x7FFFu, std::memory_order_acq_rel);
        return true;
    }
    // [legendia] GIF (0x10003000-0x100037FF) and VIF1 (0x10003C00-0x10003FFF) registers belong to the feed thread.
    if ((address >= 0x10003000u && address < 0x10003800u) || (address >= 0x10003C00u && address < 0x10004000u))
        syncFeed(FeedSync::VifGifReg);
    size_t timerIndex = 0u;
    uint32_t timerOffset = 0u;
    if (decodeEeTimerRegister(address, timerIndex, timerOffset))
    {
        flushEeTimers();
        struct Refresh
        {
            PS2Memory &memory;
            ~Refresh() { memory.m_eeTimerNextEventCycles = memory.cyclesUntilNextEeTimerEventFromState(); }
        } refresh{*this};
        EeTimer &timer = m_eeTimers[timerIndex];
        switch (timerOffset)
        {
        case kEeTimerCountOffset:
            timer.count = value & 0xFFFFu;
            timer.clockRemainder = 0u;
            break;
        case kEeTimerModeOffset:
        {
            const uint32_t previousMode = timer.mode;
            const uint32_t status = (previousMode & kEeTimerModeStatusMask) & ~(value & kEeTimerModeStatusMask);
            timer.mode = (value & kEeTimerModeConfigMask) | status;
            if (((previousMode ^ timer.mode) & (kEeTimerModeClksMask | kEeTimerModeCue)) != 0u)
            {
                timer.clockRemainder = 0u;
            }
            break;
        }
        case kEeTimerCompareOffset:
            timer.compare = value & 0xFFFFu;
            break;
        case kEeTimerHoldOffset:
            timer.hold = value & 0xFFFFu;
            break;
        default:
            return false;
        }
        return true;
    }

    if (isGsPrivReg(address))
    {
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        // NB: unreachable from write8/16/32/64 today since those all funnel IO
        // register writes through addresses in PS2_IO_BASE's range, which is
        // disjoint from PS2_GS_PRIV_REG_BASE; kept correct for direct callers.
        m_ioRegisters[address] = value;
        const uint32_t off = address & 7u;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            writeCsrHalf(gs_regs.csr, off, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            const uint64_t mask = 0xFFFFFFFFull << (off * 8u);
            *reg = (*reg & ~mask) | (static_cast<uint64_t>(value) << (off * 8u));
        }
        PS2_IF_AGRESSIVE_LOGS(m_gsWriteCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
        return true;
    }

    if (address >= Ps2Ipu::kRegCmd && address < Ps2Ipu::kRegTop + 0x10u)
    {
        m_ipu.writeRegister(address, value);
        return true;
    }

    if (address == 0x1000E010u)
    {
        const uint32_t current = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t status = current & 0x3FFu;
        uint32_t mask = (current >> 16) & 0x3FFu;

        // D_STAT low bits are W1C status, high bits [16..25] toggle masks on write-one.
        status &= ~(value & 0x3FFu);
        mask ^= ((value >> 16) & 0x3FFu);

        uint32_t next = (current & ~((0x3FFu) | (0x3FFu << 16) | (1u << 31)));
        next |= status | (mask << 16);
        if ((status & mask) != 0u)
            next |= (1u << 31);
        m_ioRegisters[address] = next;
        return true;
    }

    m_ioRegisters[address] = value;

    if (address >= 0x10003C00u && address < 0x10003E00u)
    {
        PS2_IF_AGRESSIVE_LOGS(m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise

        switch (address)
        {
        case 0x10003C10u:     // VIF1_FBRST
            if (value & 0x1u) // RST
            {
                const bool wasPath3Masked = m_path3Masked;
                std::memset(&vif1_regs, 0, sizeof(vif1_regs));
                m_vif1PendingPath2ImageQwc = 0u;
                m_vif1PendingPath2DirectHl = false;
                m_vif1PendingPath2ImageRaw = false;
                m_path3Masked = false;
                if (wasPath3Masked)
                    flushMaskedPath3Packets();
            }
            if (value & 0x8u) // STC
            {
                vif1_regs.stat &= ~((1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13));
            }
            break;
        case 0x10003C30u:
            vif1_regs.mark = value & 0xFFFFu;
            vif1_regs.stat &= ~(1u << 6); // clear MRK flag on CPU write
            break;
        case 0x10003C40u:
            vif1_regs.cycle = value & 0xFFFFu;
            break;
        case 0x10003C50u:
            vif1_regs.mode = value & 0x3u;
            break;
        case 0x10003C60u:
            vif1_regs.num = value & 0xFFu;
            break;
        case 0x10003C70u:
            vif1_regs.mask = value;
            break;
        case 0x10003C80u:
            vif1_regs.code = value;
            break;
        case 0x10003C90u:
            vif1_regs.itops = value & 0x3FFu;
            break;
        case 0x10003CA0u:
            vif1_regs.base = value & 0x3FFu;
            break;
        case 0x10003CB0u:
            vif1_regs.ofst = value & 0x3FFu;
            break;
        case 0x10003CC0u:
            vif1_regs.tops = value & 0x3FFu;
            break;
        case 0x10003CD0u:
            vif1_regs.itop = value & 0x3FFu;
            break;
        case 0x10003CE0u:
            vif1_regs.top = value & 0x3FFu;
            break;
        default:
            break;
        }

        return true;
    }

    if (address >= 0x10003800u && address < 0x10003A00u)
    {
        PS2_IF_AGRESSIVE_LOGS(m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
        return true;
    }

    if (address >= 0x10008000 && address < 0x1000F000)
    {
        if ((address & 0xFF) == 0x00 && (value & 0x100))
        {
            const auto dctrlIt = m_ioRegisters.find(0x1000E000u);
            const bool dmacEnabled = (dctrlIt == m_ioRegisters.end()) || ((dctrlIt->second & 0x1u) != 0u);
            if (!dmacEnabled)
            {
                return true;
            }

            const uint32_t channelBase = address & 0xFFFFFF00;
            const uint32_t madr = ps2DmacAddressToEe(m_ioRegisters[channelBase + 0x10]);
            const uint32_t qwc = m_ioRegisters[channelBase + 0x20];
            PS2_IF_AGRESSIVE_LOGS(m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
            {
                extern void legendiaCountDmaStart(uint32_t channelBase, uint32_t chcr, uint32_t qwc);
                extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
                if (g_legendiaPrimStats)
                    legendiaCountDmaStart(channelBase, value, qwc);
            }

            if (tryProcessScratchpadDma(channelBase, value) || tryStartIpuDma(channelBase, value))
            {
                return true;
            }

            if ((channelBase == 0x1000A000u || channelBase == 0x10009000u || channelBase == 0x10008000u) && (m_gsVRAM || channelBase == 0x10008000u))
            {
                // [legendia] PS2X_DMA_WALK_STATS=1 (measuring): TSC cycles of a DMA start in its parts, the chains, tags
                // and bytes, per channel, every 600 vblanks.
                static const bool s_walkStats = std::getenv("PS2X_DMA_WALK_STATS") != nullptr;
                struct WalkStats { uint64_t starts, tags, lists, tagsById[8], bytesSmall, bytesBig, nSmall, nBig, cycSetup, cycWalk, cycAfter; };
                static WalkStats s_ws[3] = {};
                WalkStats &ws = s_ws[channelBase == 0x10009000u ? 0 : channelBase == 0x1000A000u ? 1 : 2];
                const uint64_t wsT0 = s_walkStats ? __rdtsc() : 0u;
                uint64_t wsT1 = wsT0, wsT2 = wsT0;
                auto enqueueTransfer = [&](uint32_t srcAddr, uint32_t qwCount)
                {
                    if (qwCount == 0)
                        return;
                    const bool scratch = isScratchpad(srcAddr);
                    PendingTransfer pt;
                    pt.fromScratchpad = scratch;
                    pt.srcAddr = srcAddr;
                    pt.qwc = qwCount;
                    if (channelBase == 0x1000A000u)
                        m_pendingGifTransfers.push_back(std::move(pt));
                    else if (channelBase == 0x10009000u)
                        m_pendingVif1Transfers.push_back(std::move(pt));
                    else if (channelBase == 0x10008000u)
                        m_pendingVif0Transfers.push_back(std::move(pt));
                };

                uint32_t chcr = value;
                uint32_t mode = (chcr >> 2) & 0x3;

                if (mode == 0 && qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }
                else if (mode == 1)
                {
                    uint32_t tagAddr = ps2DmacAddressToEe(m_ioRegisters[channelBase + 0x30]);
                    uint32_t asr0 = ps2DmacAddressToEe(m_ioRegisters[channelBase + 0x40]);
                    uint32_t asr1 = ps2DmacAddressToEe(m_ioRegisters[channelBase + 0x50]);
                    uint32_t asp = (chcr >> 4) & 0x3u;
                    const bool tieEnabled = (chcr & (1u << 7)) != 0u;
                    // [legendia] Hardware walks a chain until END/RET/REFE. Tales of Legendia sends ~20,700 tags per
                    // frame on the field; 4096 dropped everything after the map (characters, sky, sea, rain, fades,
                    // message windows). The cap only guards against corrupted, endlessly looping chains.
                    const int kMaxChainTags = 1 << 20;
                    // [legendia] Sized like the channel's previous chain (growing from empty reallocated and copied the
                    // ~MB VIF1 chains of a 3D frame a dozen times), from the buffers the feed thread hands back.
                    static thread_local size_t s_lastChainBytes[3] = {0u, 0u, 0u};
                    const int chainSlot = channelBase == 0x10009000u ? 0 : channelBase == 0x1000A000u ? 1 : 2;
                    DmaBytes chainBuf =
                        m_dmaBuffers.acquire(s_lastChainBytes[chainSlot] + s_lastChainBytes[chainSlot] / 8u);
                    // [legendia] Frame interpolation: in-between transform blocks found in this VIF1 chain (offset in
                    // chainBuf, data), applied to a copy of the chain for the shadow pipeline.
                    const bool shadowChain = channelBase == 0x10009000u && m_vu1DataShadow != nullptr;
                    std::vector<ShadowPatch> shadowPatches;
                    // [legendia] A VIF1 chain refers to RAM pages it reads unchanged (DmaMirror) instead of copying.
                    DmaMirror *const mirror = channelBase == 0x10009000u ? m_dmaMirror.get() : nullptr;
                    const uint64_t mirrorKick = mirror ? ++m_dmaMirrorKick : 0u;
                    if (channelBase == 0x10009000u)
                        ++g_legendiaVif1Kicks;
                    if (mirror)
                    {
                        // [legendia] PS2X_DMA_MIRROR_LOG=1: what the chains referred to and copied, every 600 vblanks.
                        static const bool s_mirrorLog = std::getenv("PS2X_DMA_MIRROR_LOG") != nullptr;
                        if (s_mirrorLog)
                        {
                            extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                            static uint64_t s_logVb = 0;
                            const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                            if (vb / 600u != s_logVb / 600u)
                            {
                                const DmaMirror::Stats st = mirror->takeStats();
                                std::fprintf(stderr, "[dmamirror] vb=%llu chains=%llu ref=%llu copy=%llu refreshes=%llu faults=%llu\n",
                                             static_cast<unsigned long long>(vb), static_cast<unsigned long long>(mirrorKick),
                                             static_cast<unsigned long long>(st.refBytes), static_cast<unsigned long long>(st.copyBytes),
                                             static_cast<unsigned long long>(st.refreshes), static_cast<unsigned long long>(st.faults));
                                s_logVb = vb;
                            }
                        }
                    }
                    if (shadowChain)
                        legendia_interp::onVif1ChainStart();

                    // [legendia] Frame interpolation: the patches of the RAM qwords [src, src + bytes) (src 16-aligned)
                    // that go into the chain at offset `at`.
                    auto scanPatches = [&](uint32_t src, uint32_t bytes, uint32_t at)
                    {
                        // The qwords with a patch bit only, 64 per bitmap word (the same patchFor calls in the same
                        // order as one per qword: patchFor refuses every qword whose bit is clear). One call per
                        // copied qword was ~14 million a second in the crowd.
                        std::array<uint8_t, 16> q;
                        const uint64_t *bits = legendia_interp::patchBits();
                        const uint32_t q0 = src >> 4, q1 = (src + bytes) >> 4; // whole qwords [q0, q1)
                        for (uint32_t w = q0 >> 6; w <= ((q1 - 1u) >> 6) && q1 > q0; ++w)
                        {
                            uint64_t m = bits[w];
                            if (m == 0u)
                                continue;
                            if (w == (q0 >> 6))
                                m &= ~0ull << (q0 & 63u);
                            if (w == ((q1 - 1u) >> 6) && (q1 & 63u) != 0u)
                                m &= ~0ull >> (64u - (q1 & 63u));
                            while (m != 0u)
                            {
                                const uint32_t o = ((w << 6) + static_cast<uint32_t>(__builtin_ctzll(m)) - q0) << 4;
                                m &= m - 1u;
                                if (legendia_interp::patchFor(src + o, m_rdram + src + o, q.data()))
                                    shadowPatches.push_back(ShadowPatch{at + o, q});
                            }
                        }
                    };
                    auto appendData = [&](uint32_t srcAddr, uint32_t qwCount, bool span = true)
                    {
                        const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
                        uint32_t bytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
                        // [legendia] Main RAM below 32 MB (nearly every payload) is its own physical address.
                        const bool scratch = srcAddr >= PS2_RAM_SIZE && isScratchpad(srcAddr);
                        uint32_t src = srcAddr < PS2_RAM_SIZE ? srcAddr : translateAddress(srcAddr);
                        const uint8_t *base2;
                        uint32_t maxSz2;
                        if (scratch)
                        {
                            base2 = m_scratchpad;
                            maxSz2 = PS2_SCRATCHPAD_SIZE;
                        }
                        else
                        {
                            base2 = m_rdram;
                            maxSz2 = PS2_RAM_SIZE;
                        }

                        const uint32_t whole = bytes;
                        const bool noted = span && channelBase == 0x10009000u && !scratch && bytes >= 64u;
                        if (noted)
                            chainBuf.noteSpan(src, bytes); // (the VIF1 stage's packet cache)
                        while (bytes > 0)
                        {
                            if (src >= maxSz2)
                                src = 0;
                            uint32_t chunk = bytes;
                            if (src + chunk > maxSz2)
                                chunk = maxSz2 - src;
                            if (chunk == 0)
                                break;
                            if (shadowChain && !scratch && (src & 15u) == 0u)
                                scanPatches(src, chunk, static_cast<uint32_t>(chainBuf.size()));
                            // (Short pieces are copied: a reference costs about as much as copying them.)
                            uint64_t version = 0u;
                            const uint8_t *ref = (mirror && !scratch && chunk >= kMirrorMinBytes) ? mirror->lookup(src, chunk, mirrorKick, version) : nullptr;
                            if (ref)
                            {
                                if (noted && chunk == whole)
                                    chainBuf.spanIsRef(version);
                                chainBuf.appendRef(ref, chunk);
                            }
                            else
                            {
                                chainBuf.append(base2 + src, chunk);
                                if (mirror)
                                    mirror->countCopy(chunk);
                            }
                            bytes -= chunk;
                            src += chunk;
                        }
                    };

                    auto appendVifTagData = [&](uint32_t localTagAddr)
                    {
                        const bool tagScratch = localTagAddr >= PS2_RAM_SIZE && isScratchpad(localTagAddr);
                        const uint32_t tagPhys = localTagAddr < PS2_RAM_SIZE ? localTagAddr : translateAddress(localTagAddr);

                        const uint8_t *localBase = tagScratch ? m_scratchpad : m_rdram;
                        const uint32_t localMax = tagScratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
                        if (tagPhys + 16u > localMax)
                            return;

                        // CHCR.TTE sends the DMAtag's upper 64 bits to the channel before
                        // the tag payload. VIF chains use those bytes for two VIFcodes.
                        chainBuf.append(localBase + tagPhys + 8u, 8u);
                    };

                    const bool isVifChannel =
                        channelBase == 0x10009000u || channelBase == 0x10008000u;
                    const bool transferTagData = isVifChannel && (chcr & 0x40u) != 0u;

                    {
                        // [legendia] debug: PS2X_VIF1_CHAIN_LOG=<n> logs the start TADR of the first n VIF1 source chains.
                        static long s_chainLog = []() { const char *v = std::getenv("PS2X_VIF1_CHAIN_LOG"); return v ? std::atol(v) : 0L; }();
                        if (channelBase == 0x10009000u && s_chainLog > 0)
                        {
                            --s_chainLog;
                            extern std::atomic<uint64_t> g_legendiaPresentedFrames;
                            std::cerr << "[vif1-chain] frame=" << g_legendiaPresentedFrames.load(std::memory_order_relaxed) << " tadr=0x" << std::hex << tagAddr
                                      << " chcr=0x" << chcr << std::dec << std::endl;
                        }
                    }
                    int tagsProcessed = 0;
                    uint32_t lastTagUpper = (chcr >> 16) & 0xFFFFu;
                    bool stalled = false;
                    // [legendia] The debug switches below, read once per chain: a function-local static with an
                    // initialiser is a thread-safe-init check (a TLS read) wherever it is named, which in the loop was
                    // three per tag (~1.2 million tags a second in the crowd).
                    static const long s_tagDumpChain = []() { const char *v = std::getenv("PS2X_VIF1_TAGDUMP"); return v ? std::atol(v) : -1L; }();
                    static const bool s_origin = std::getenv("PS2X_GS_ORIGIN") != nullptr;
                    static const uint64_t s_findTag = []()
                    {
                        const char *v = std::getenv("PS2X_FIND_GIFTAG");
                        return v ? std::strtoull(v, nullptr, 16) : 0ull;
                    }();
                    static long s_chainIndex = -1;
                    static FILE *s_tagDump = nullptr;
                    const bool chainDebug = s_tagDumpChain >= 0 || s_origin || s_findTag != 0ull;
                    if (m_stalledDrainChannel == channelBase)
                        m_stalledDrainChannel = 0u;

                    if (s_walkStats)
                        wsT1 = __rdtsc();
                    // [legendia] The plain tags of a VIF1 chain in a loop of their own (ps2_vif1_chain.cpp); this walk
                    // takes what that one stops at.
                    static const bool s_fastWalk = []()
                    {
                        const char *v = std::getenv("PS2X_VIF1_CHAIN_FAST");
                        return (!v || std::atoi(v) != 0) && !std::getenv("PS2X_VIF1_CHAIN_LOG");
                    }();
                    static const bool s_modelHeadFast = []() { const char *v = std::getenv("PS2X_MODEL_HEAD"); return !v || std::atoi(v) != 0; }();
                    const bool fastWalk = s_fastWalk && mirror && transferTagData && !shadowChain && !chainDebug;
                    while (tagsProcessed < kMaxChainTags)
                    {
                        if (fastWalk)
                        {
                            Vif1Walk w;
                            w.tagAddr = tagAddr;
                            w.asr0 = asr0;
                            w.asr1 = asr1;
                            w.asp = asp;
                            w.tags = static_cast<uint32_t>(tagsProcessed);
                            w.lastTagUpper = lastTagUpper;
                            w.maxTags = kMaxChainTags;
                            w.modelHead = s_modelHeadFast;
                            walkVif1Chain(w, chainBuf, mirrorKick);
                            tagAddr = w.tagAddr;
                            asr0 = w.asr0;
                            asr1 = w.asr1;
                            asp = w.asp;
                            tagsProcessed = static_cast<int>(w.tags);
                            lastTagUpper = w.lastTagUpper;
                            if (s_walkStats)
                                ws.lists += w.repeated;
                            if (tagsProcessed >= kMaxChainTags)
                                break;
                        }
                        const uint32_t currentTagAddr = tagAddr;
                        const bool tagInSPR = tagAddr >= PS2_RAM_SIZE && isScratchpad(tagAddr);
                        uint32_t physTag = tagAddr; // [legendia] main RAM below 32 MB: its own physical address
                        if (tagAddr >= PS2_RAM_SIZE)
                        {
                            try
                            {
                                physTag = translateAddress(tagAddr);
                            }
                            catch (...)
                            {
                                break;
                            }
                        }
                        const uint8_t *tagBase;
                        uint32_t tagMax;
                        if (tagInSPR)
                        {
                            tagBase = m_scratchpad;
                            tagMax = PS2_SCRATCHPAD_SIZE;
                        }
                        else
                        {
                            tagBase = m_rdram;
                            tagMax = PS2_RAM_SIZE;
                        }
                        if (physTag + 16 > tagMax)
                            break;

                        const uint8_t *tp = tagBase + physTag;
                        uint64_t tag = loadScalar<uint64_t>(tp, 0, 16, "dma chain tag", tagAddr);
                        uint16_t tagQwc = static_cast<uint16_t>(tag & 0xFFFF);
                        uint32_t id = static_cast<uint32_t>((tag >> 28) & 0x7);
                        const bool irq = ((tag >> 31) & 0x1ull) != 0ull;
                        const uint32_t rawAddr = static_cast<uint32_t>(tag >> 32);
                        uint32_t addr = ps2DmacAddressToEe(rawAddr);
                        if (addr == rawAddr)
                            addr &= 0x7FFFFFFFu;
                        lastTagUpper = static_cast<uint32_t>((tag >> 16) & 0xFFFFu);
                        ++tagsProcessed;

                        uint32_t dataAddr = 0;
                        bool hasPayload = (tagQwc > 0);
                        bool endChain = false;

                        switch (id)
                        {
                        case 0:
                            dataAddr = addr;
                            tagAddr = tagAddr + 16;
                            endChain = true;
                            break;
                        case 1:
                            dataAddr = tagAddr + 16;
                            tagAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
                            break;
                        case 2:
                            dataAddr = tagAddr + 16;
                            tagAddr = addr;
                            break;
                        case 3:
                        case 4:
                            dataAddr = addr;
                            tagAddr = tagAddr + 16;
                            break;
                        case 5:
                            dataAddr = tagAddr + 16;
                            {
                                const uint32_t retAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
                                if (asp == 0u)
                                {
                                    asr0 = retAddr;
                                    asp = 1u;
                                }
                                else if (asp == 1u)
                                {
                                    asr1 = retAddr;
                                    asp = 2u;
                                }
                            }
                            tagAddr = addr;
                            break;
                        case 6:
                            dataAddr = tagAddr + 16;
                            if (asp == 2u)
                            {
                                tagAddr = asr1;
                                asp = 1u;
                            }
                            else if (asp == 1u)
                            {
                                tagAddr = asr0;
                                asp = 0u;
                            }
                            else
                            {
                                endChain = true;
                            }
                            break;
                        case 7:
                            dataAddr = tagAddr + 16;
                            endChain = true;
                            break;
                        default:
                            hasPayload = false;
                            endChain = true;
                            break;
                        }

                        // [legendia] debug: PS2X_VIF1_TAGDUMP=<chain index>: writes every tag of that VIF1 chain and
                        // its payload to vif1_tags_<index>.bin (u32 tagAddr, dataAddr, qwc, id; tag qword; payload).
                        if (chainDebug && channelBase == 0x10009000u)
                        {
                            if (tagsProcessed == 1 && s_tagDumpChain >= 0)
                            {
                                ++s_chainIndex;
                                if (s_tagDump)
                                {
                                    std::fclose(s_tagDump);
                                    s_tagDump = nullptr;
                                }
                                if (s_chainIndex == s_tagDumpChain || s_chainIndex == s_tagDumpChain + 1)
                                {
                                    char name[64];
                                    std::snprintf(name, sizeof(name), "vif1_tags_%ld.bin", s_chainIndex);
                                    s_tagDump = std::fopen(name, "wb");
                                    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                                    std::fprintf(stderr, "[vif1 tagdump] %s at vblank %llu\n", name,
                                                 static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)));
                                }
                            }
                            if (s_tagDump)
                            {
                                const uint32_t hdr[4] = {currentTagAddr, dataAddr, tagQwc, id};
                                std::fwrite(hdr, 4, 4, s_tagDump);
                                std::fwrite(tp, 1, 16, s_tagDump);
                                std::vector<uint8_t> payload(static_cast<size_t>(tagQwc) * 16u, 0);
                                for (size_t i = 0; i < payload.size(); ++i)
                                {
                                    const uint32_t a = dataAddr + static_cast<uint32_t>(i);
                                    if (isScratchpad(a))
                                        payload[i] = m_scratchpad[a & (PS2_SCRATCHPAD_SIZE - 1u)];
                                    else
                                        payload[i] = m_rdram[translateAddress(a) & (PS2_RAM_SIZE - 1u)];
                                }
                                std::fwrite(payload.data(), 1, payload.size(), s_tagDump);
                                // Writer (pc, ra) of each payload qword (PS2X_WRITER_MAP), 0 when untracked.
                                extern uint32_t legendiaWriterOf(uint32_t addr, uint32_t *ra);
                                for (uint32_t q = 0; q < tagQwc; ++q)
                                {
                                    uint32_t w[2] = {0, 0};
                                    const uint32_t a = dataAddr + q * 16u;
                                    if (!isScratchpad(a))
                                        w[0] = legendiaWriterOf(a, &w[1]);
                                    std::fwrite(w, 4, 2, s_tagDump);
                                }
                                std::fflush(s_tagDump);
                            }
                        }
                        // [legendia] debug (R0, the renderer survey): PS2X_GS_ORIGIN=1 (with PS2X_WRITER_MAP and PS2X_WATCH)
                        // finds A+D writes of FRAME_1/FRAME_2 (a payload qword whose high half is 0x4C or 0x4D) in VIF1
                        // and GIF chains and counts them per (FRAME value, writer pc, ra) of that qword: the game
                        // function that built each render pass. Printed at the next vblank as [gsorigin] lines.
                        if (chainDebug && (channelBase == 0x10009000u || channelBase == 0x1000A000u) && hasPayload)
                        {
                            if (s_origin)
                            {
                                extern uint32_t legendiaWriterOf(uint32_t addr, uint32_t *ra);
                                extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                                static std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> s_counts;
                                static uint64_t s_vb = 0;
                                const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                                if (vb != s_vb)
                                {
                                    for (const auto &[k, n] : s_counts)
                                        std::fprintf(stderr, "[gsorigin] vb=%llu frame=%08x pc=%06x ra=%06x n=%u\n",
                                                     static_cast<unsigned long long>(s_vb), std::get<0>(k), std::get<1>(k), std::get<2>(k), n);
                                    s_counts.clear();
                                    s_vb = vb;
                                }
                                for (uint32_t q = 0; q < tagQwc; ++q)
                                {
                                    const uint32_t a = dataAddr + q * 16u;
                                    uint64_t lo = 0, hi = 0;
                                    if (isScratchpad(a))
                                    {
                                        std::memcpy(&lo, m_scratchpad + (a & (PS2_SCRATCHPAD_SIZE - 1u)), 8);
                                        std::memcpy(&hi, m_scratchpad + ((a + 8u) & (PS2_SCRATCHPAD_SIZE - 1u)), 8);
                                    }
                                    else
                                    {
                                        std::memcpy(&lo, m_rdram + (translateAddress(a) & (PS2_RAM_SIZE - 1u)), 8);
                                        std::memcpy(&hi, m_rdram + (translateAddress(a + 8u) & (PS2_RAM_SIZE - 1u)), 8);
                                    }
                                    if (hi != 0x4Cu && hi != 0x4Du)
                                        continue;
                                    uint32_t ra = 0;
                                    const uint32_t pc = isScratchpad(a) ? 0xFFFFFFu : legendiaWriterOf(a, &ra);
                                    ++s_counts[{static_cast<uint32_t>(lo), pc, ra}];
                                }
                            }
                        }
                        if (id == 4u && hasPayload && dmaStallBlocks(channelBase, dataAddr, tagQwc))
                        {
                            // REFS reads past what the stall source has written: park on this tag until D_STADR moves.
                            tagAddr = currentTagAddr;
                            stalled = true;
                            break;
                        }

                        // [legendia] Model strips (gs/pc/model/model_item.h), written by legendia/model_draw.cpp.
                        if (id == 1u && channelBase == 0x10009000u && transferTagData && !tagInSPR && !irq &&
                            loadScalar<uint32_t>(tp, 8, 16, "dma chain tag", physTag) == ps2x::model::kItemMark)
                        {
                            takeModelItem(physTag, chainBuf, mirror ? mirrorKick : 0u);
                            continue;
                        }
                        // [legendia] A model block's head (ps2_memory.h DmaBytes::kSpanModelHead): the REF to six
                        // constant qwords, the CNT with the offsets and the REF to the mesh packet with the end
                        // mark, in the game's exact form. The three go into the transfer in one step, as the bytes
                        // the three tags give one by one, with the first 120 noted as the head's.
                        // PS2X_MODEL_HEAD=0: tag by tag, as before.
                        static const bool s_modelHead = []() { const char *v = std::getenv("PS2X_MODEL_HEAD"); return !v || std::atoi(v) != 0; }();
                        if (id == 3u && tagQwc == 6u && s_modelHead && channelBase == 0x10009000u && transferTagData && !tagInSPR && !irq &&
                            physTag + 48u <= PS2_RAM_SIZE)
                        {
                            uint32_t w[12];
                            std::memcpy(w, tp, sizeof(w));
                            if (w[2] == 0u && w[3] == 0x6C0681EDu && w[4] == 0x10000000u && w[6] == 0x6E01C1F3u &&
                                (w[8] & 0xFFFF0000u) == 0x30000000u && (w[10] & 0xFFFF8000u) == 0x60018000u)
                            {
                                uint32_t meshAddr = ps2DmacAddressToEe(w[9]);
                                if (meshAddr == w[9])
                                    meshAddr &= 0x7FFFFFFFu;
                                if (s_walkStats)
                                {
                                    ws.tagsById[1] += 1u;
                                    ws.tagsById[3] += 1u;
                                }
                                chainBuf.noteModelHead(addr);
                                chainBuf.append(reinterpret_cast<const uint8_t *>(w + 2), 8u);
                                appendData(addr, 6u, false);
                                chainBuf.append(reinterpret_cast<const uint8_t *>(w + 6), 8u);
                                chainBuf.append(reinterpret_cast<const uint8_t *>(w + 10), 8u);
                                appendData(meshAddr, w[8] & 0xFFFFu);
                                tagAddr = currentTagAddr + 48u;
                                tagsProcessed += 2;
                                lastTagUpper = (w[8] >> 16) & 0xFFFFu;
                                continue;
                            }
                        }

                        // [legendia] A short payload right after its tag in RAM (CNT, NEXT, CALL, RET, END) goes in with
                        // the tag's upper half as one piece: the same bytes as the two appends (a piece this short is
                        // copied, not referred to), one call instead of two per tag (~1.2 million tags a second).
                        const uint32_t payloadBytes = static_cast<uint32_t>(tagQwc) * 16u;
                        if (s_walkStats)
                        {
                            ++ws.tagsById[id & 7u];
                            if (payloadBytes >= kMirrorMinBytes) { ws.bytesBig += payloadBytes; ++ws.nBig; }
                            else { ws.bytesSmall += payloadBytes; ++ws.nSmall; }
                        }
                        bool fused = false;
                        if (transferTagData && hasPayload && dataAddr == currentTagAddr + 16u && currentTagAddr < PS2_RAM_SIZE &&
                            dataAddr + payloadBytes <= PS2_RAM_SIZE && (!mirror || payloadBytes < kMirrorMinBytes))
                        {
                            if (shadowChain && (dataAddr & 15u) == 0u)
                                scanPatches(dataAddr, payloadBytes, static_cast<uint32_t>(chainBuf.size()) + 8u);
                            chainBuf.append(m_rdram + currentTagAddr + 8u, 8u + payloadBytes);
                            if (mirror)
                                mirror->countCopy(payloadBytes);
                            fused = true;
                        }
                        else if (transferTagData)
                            appendVifTagData(currentTagAddr);

                        if (chainDebug && hasPayload)
                            {
                                // [legendia] debug: PS2X_FIND_GIFTAG=<hex lo64> logs RAM addresses of a GIF tag in VIF1 payloads
                                static int s_found = 0;
                                if (s_findTag != 0ull && s_found < 16 && !isScratchpad(dataAddr))
                                {
                                    const uint32_t phys = translateAddress(dataAddr);
                                    for (uint32_t q = 0; q < tagQwc && phys + q * 16u + 8u <= PS2_RAM_SIZE; ++q)
                                    {
                                        uint64_t v = 0;
                                        std::memcpy(&v, m_rdram + phys + q * 16u, 8);
                                        if (v == s_findTag && s_found++ < 16)
                                            std::cerr << "[find-giftag] addr=0x" << std::hex << (dataAddr + q * 16u) << std::dec << std::endl;
                                    }
                                }
                            }
                        if (!fused)
                            appendData(dataAddr, tagQwc);
                        if (irq && tieEnabled)
                            endChain = true;
                        if (endChain)
                            break;
                    }

                    if (s_walkStats)
                    {
                        wsT2 = __rdtsc();
                        ws.tags += static_cast<uint64_t>(tagsProcessed);
                    }
                    if (stalled)
                        m_stalledDrainChannel = channelBase;
                    m_ioRegisters[channelBase + 0x30] = tagAddr;
                    m_ioRegisters[channelBase + 0x40] = asr0;
                    m_ioRegisters[channelBase + 0x50] = asr1;
                    chcr = (chcr & ~(0x3u << 4)) | ((asp & 0x3u) << 4);
                    chcr = (chcr & 0x0000FFFFu) | (lastTagUpper << 16);
                    m_ioRegisters[channelBase + 0x00] = chcr;

                    s_lastChainBytes[chainSlot] = chainBuf.ownedSize();
                    chainBuf.resolveRepeats();
                    if (chainBuf.hasRefs() || chainBuf.modelItems() != 0u)
                        chainBuf.mirrorKick = mirrorKick;
                    if (!chainBuf.empty())
                    {
                        PendingTransfer pt;
                        pt.fromScratchpad = false;
                        pt.srcAddr = 0;
                        pt.qwc = 0;
                        pt.chainData = std::move(chainBuf);
                        if (shadowChain)
                        {
                            pt.chainStart = true;
                            if (!shadowPatches.empty())
                            {
                                pt.shadowPatches = std::move(shadowPatches);
                                pt.shadowId = legendia_interp::noteShadowChain();
                            }
                        }
                        if (channelBase == 0x1000A000)
                        {
                            m_pendingGifTransfers.push_back(std::move(pt));
                        }
                        else if (channelBase == 0x10009000u)
                        {
                            m_pendingVif1Transfers.push_back(std::move(pt));
                        }
                        else if (channelBase == 0x10008000u)
                        {
                            m_pendingVif0Transfers.push_back(std::move(pt));
                        }
                    }
                    else
                        m_dmaBuffers.release(std::move(chainBuf));
                    // else if (channelBase == 0x10009000u)
                    // {

                    // }
                }
                else if (qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }

                const bool autoProcessTransfers =
                    (channelBase == 0x1000A000u) ? (m_gifPacketCallback || m_gifArbiter != nullptr) : true;
                if (autoProcessTransfers)
                {
                    processPendingTransfers();
                }
                if (s_walkStats)
                {
                    const uint64_t t3 = __rdtsc();
                    ++ws.starts;
                    ws.cycSetup += wsT1 - wsT0;
                    ws.cycWalk += wsT2 - wsT1;
                    ws.cycAfter += t3 - (wsT2 != wsT0 ? wsT2 : wsT0);
                    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                    static uint64_t s_wsVb = 0;
                    const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                    if (vb / 600u != s_wsVb / 600u)
                    {
                        s_wsVb = vb;
                        static const char *const names[3] = {"vif1", "gif", "vif0"};
                        for (int c = 0; c < 3; ++c)
                        {
                            const WalkStats &w = s_ws[c];
                            std::fprintf(stderr, "[dmawalk] vb=%llu %s starts=%llu tags=%llu lists repeated=%llu ids (the general walk's)=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu small=%llu/%llu big=%llu/%llu Mcyc setup=%.1f walk=%.1f after=%.1f\n",
                                         static_cast<unsigned long long>(vb), names[c], static_cast<unsigned long long>(w.starts), static_cast<unsigned long long>(w.tags), static_cast<unsigned long long>(w.lists),
                                         static_cast<unsigned long long>(w.tagsById[0]), static_cast<unsigned long long>(w.tagsById[1]), static_cast<unsigned long long>(w.tagsById[2]),
                                         static_cast<unsigned long long>(w.tagsById[3]), static_cast<unsigned long long>(w.tagsById[4]), static_cast<unsigned long long>(w.tagsById[5]),
                                         static_cast<unsigned long long>(w.tagsById[6]), static_cast<unsigned long long>(w.tagsById[7]), static_cast<unsigned long long>(w.nSmall),
                                         static_cast<unsigned long long>(w.bytesSmall), static_cast<unsigned long long>(w.nBig), static_cast<unsigned long long>(w.bytesBig),
                                         w.cycSetup / 1e6, w.cycWalk / 1e6, w.cycAfter / 1e6);
                            s_ws[c] = WalkStats{};
                        }
                    }
                }
            }
        }
        return true;
    }

    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10000200 && address < 0x10000300)
        {
            return true;
        }
        if (address >= 0x10000000 && address < 0x10000100)
        {
            return true;
        }
    }

    return false;
}

bool PS2Memory::tryProcessScratchpadDma(uint32_t channelBase, uint32_t chcr)
{
    static constexpr uint32_t kSprFromChannel = 0x1000D000u;
    static constexpr uint32_t kSprToChannel = 0x1000D400u;
    if (channelBase != kSprFromChannel && channelBase != kSprToChannel)
        return false;

    const uint32_t mode = (chcr >> 2u) & 0x3u;
    if (mode == 1u && channelBase == kSprToChannel)
        return processToScratchpadChain(chcr);
    if (mode != 0u)
        return false;

    const uint32_t qwc = m_ioRegisters[channelBase + 0x20u] & 0xFFFFu;
    const uint32_t byteCount = qwc * 16u;
    const uint32_t originalMadr = m_ioRegisters[channelBase + 0x10u] & 0x7FFFFFF0u;
    const uint32_t originalSadr = m_ioRegisters[channelBase + 0x80u] & 0x3FF0u;

    uint32_t mainOffset = 0u;
    try
    {
        mainOffset = translateAddress(originalMadr);
    }
    catch (const std::exception &)
    {
        return false;
    }

    if (mainOffset > PS2_RAM_SIZE || byteCount > PS2_RAM_SIZE - mainOffset)
        return false;

    const bool fromScratchpad = channelBase == kSprFromChannel;
    {
        static int s_sprLog = 0; // [legendia] debug: PS2X_SPR_LOG=1
        static const bool s_sprLogOn = std::getenv("PS2X_SPR_LOG") != nullptr;
        if (s_sprLogOn && s_sprLog++ < 200)
            std::cerr << "[spr-dma] " << (fromScratchpad ? "fromSPR" : "toSPR") << " madr=0x" << std::hex << originalMadr
                      << " sadr=0x" << originalSadr << " qwc=0x" << qwc << std::dec << std::endl;
    }
    uint32_t scratchOffset = originalSadr;
    uint32_t bytesLeft = byteCount;
    uint32_t copied = 0u;
    while (bytesLeft != 0u)
    {
        const uint32_t scratchChunk = PS2_SCRATCHPAD_SIZE - scratchOffset;
        const uint32_t chunk = std::min(bytesLeft, scratchChunk);
        if (fromScratchpad)
        {
            std::memcpy(m_rdram + mainOffset + copied, m_scratchpad + scratchOffset, chunk);
            markModified(mainOffset + copied, chunk);
        }
        else
        {
            std::memcpy(m_scratchpad + scratchOffset, m_rdram + mainOffset + copied, chunk);
        }

        copied += chunk;
        bytesLeft -= chunk;
        scratchOffset = (scratchOffset + chunk) & (PS2_SCRATCHPAD_SIZE - 1u);
    }

    m_ioRegisters[channelBase + 0x10u] = (originalMadr + byteCount) & 0x7FFFFFF0u;
    m_ioRegisters[channelBase + 0x20u] = 0u;
    m_ioRegisters[channelBase + 0x80u] = (originalSadr + byteCount) & 0x3FF0u;
    completeDmacChannel(channelBase, fromScratchpad ? 8u : 9u);
    if (fromScratchpad)
        advanceDmaStallAddress(kStallSourceFromSpr, mainOffset + byteCount);
    return true;
}

bool PS2Memory::dmaStallBlocks(uint32_t channelBase, uint32_t dataAddr, uint32_t qwc)
{
    // D_CTRL.STD names the drain channel that honours D_STADR; REFS tags on it wait for the source.
    static constexpr uint32_t kDCtrl = 0x1000E000u;
    static constexpr uint32_t kDStadr = 0x1000E020u;
    const uint32_t dctrl = m_ioRegisters.count(kDCtrl) ? m_ioRegisters[kDCtrl] : 0u;
    const uint32_t drain = (dctrl >> 6u) & 0x3u;
    const bool isDrain = (drain == 1u && channelBase == 0x10009000u) || (drain == 2u && channelBase == 0x1000A000u) ||
                         (drain == 3u && channelBase == 0x1000C400u);
    if (!isDrain || ((dctrl >> 4u) & 0x3u) == 0u || isScratchpad(dataAddr))
        return false;
    uint32_t phys = 0u;
    try
    {
        phys = translateAddress(dataAddr);
    }
    catch (const std::exception &)
    {
        return false;
    }
    const uint32_t stadr = (m_ioRegisters.count(kDStadr) ? m_ioRegisters[kDStadr] : 0u) & 0x7FFFFFF0u;
    return phys + qwc * 16u > stadr;
}

void PS2Memory::advanceDmaStallAddress(uint32_t sourceChannel, uint32_t physicalEnd)
{
    static constexpr uint32_t kDCtrl = 0x1000E000u;
    static constexpr uint32_t kDStadr = 0x1000E020u;
    const uint32_t dctrl = m_ioRegisters.count(kDCtrl) ? m_ioRegisters[kDCtrl] : 0u;
    if (((dctrl >> 4u) & 0x3u) != sourceChannel)
        return;
    m_ioRegisters[kDStadr] = physicalEnd & 0x7FFFFFF0u;
    if (m_stalledDrainChannel == 0u)
        return;
    // Re-issue the parked chain from its TADR; it picks up from the REFS tag it stopped on.
    const uint32_t channel = m_stalledDrainChannel;
    m_stalledDrainChannel = 0u;
    if ((m_ioRegisters[channel] & 0x100u) != 0u)
        writeIORegister(channel, m_ioRegisters[channel]);
}

bool PS2Memory::processToScratchpadChain(uint32_t chcr)
{
    // libmpeg gathers motion-compensation reference blocks with a toSPR source chain, one ref tag per row.
    static constexpr uint32_t kSprToChannel = 0x1000D400u;
    uint32_t tadr = m_ioRegisters[kSprToChannel + 0x30u];
    uint32_t madr = m_ioRegisters[kSprToChannel + 0x10u];
    uint32_t sadr = m_ioRegisters[kSprToChannel + 0x80u] & 0x3FF0u;
    uint32_t asr[2] = {m_ioRegisters[kSprToChannel + 0x40u], m_ioRegisters[kSprToChannel + 0x50u]};
    uint32_t asp = (chcr >> 4u) & 0x3u;
    const bool tagInterrupts = (chcr & (1u << 7)) != 0u;

    for (int tags = 0; tags < 65536; ++tags)
    {
        std::vector<uint8_t> tagBytes;
        if (!appendDmaSource(tadr, 16u, tagBytes))
            break;
        uint64_t tag = 0;
        std::memcpy(&tag, tagBytes.data(), sizeof(tag));
        const uint32_t tagQwc = static_cast<uint32_t>(tag & 0xFFFFu);
        const uint32_t id = static_cast<uint32_t>((tag >> 28u) & 0x7u);
        const uint32_t addr = static_cast<uint32_t>(tag >> 32u);
        bool end = false;
        switch (id)
        {
        case 0: // refe
            madr = addr;
            tadr += 16u;
            end = true;
            break;
        case 1: // cnt
            madr = tadr + 16u;
            tadr = madr + tagQwc * 16u;
            break;
        case 2: // next
            madr = tadr + 16u;
            tadr = addr;
            break;
        case 3: // ref
        case 4: // refs
            madr = addr;
            tadr += 16u;
            break;
        case 5: // call
            madr = tadr + 16u;
            if (asp < 2u)
                asr[asp++] = madr + tagQwc * 16u;
            tadr = addr;
            break;
        case 6: // ret
            madr = tadr + 16u;
            if (asp > 0u)
                tadr = asr[--asp];
            else
                end = true;
            break;
        default: // end
            madr = tadr + 16u;
            end = true;
            break;
        }

        std::vector<uint8_t> data;
        if (tagQwc != 0u && !appendDmaSource(madr, tagQwc * 16u, data))
            break;
        for (size_t offset = 0; offset < data.size(); offset += 16u)
        {
            std::memcpy(m_scratchpad + sadr, data.data() + offset, 16u);
            sadr = (sadr + 16u) & (PS2_SCRATCHPAD_SIZE - 1u);
        }
        madr += tagQwc * 16u;
        if (end || (tagInterrupts && ((tag >> 31u) & 1u) != 0u))
            break;
    }

    m_ioRegisters[kSprToChannel + 0x10u] = madr;
    m_ioRegisters[kSprToChannel + 0x20u] = 0u;
    m_ioRegisters[kSprToChannel + 0x30u] = tadr;
    m_ioRegisters[kSprToChannel + 0x40u] = asr[0];
    m_ioRegisters[kSprToChannel + 0x50u] = asr[1];
    m_ioRegisters[kSprToChannel + 0x80u] = sadr;
    m_ioRegisters[kSprToChannel] = (chcr & ~0x30u) | (asp << 4u);
    completeDmacChannel(kSprToChannel, 9u);
    return true;
}

bool PS2Memory::appendDmaSource(uint32_t address, uint32_t bytes, std::vector<uint8_t> &out) const
{
    const uint32_t eeAddress = ps2DmacAddressToEe(address);
    const bool scratch = isScratchpad(eeAddress);
    uint32_t offset = 0u;
    try
    {
        offset = const_cast<PS2Memory *>(this)->translateAddress(eeAddress);
    }
    catch (const std::exception &)
    {
        return false;
    }
    const uint8_t *base = scratch ? m_scratchpad : m_rdram;
    const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
    if (offset > limit || bytes > limit - offset)
        return false;
    out.insert(out.end(), base + offset, base + offset + bytes);
    return true;
}

bool PS2Memory::tryStartIpuDma(uint32_t channelBase, uint32_t chcr)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    static constexpr uint32_t kFromIpu = 0x1000B000u;
    static constexpr uint32_t kToIpu = 0x1000B400u;
    if (channelBase == kFromIpu)
    {
        // Real IPU output trails the CPU, so games re-arm fromIPU before any data moves; drain lazily.
        return true;
    }
    if (channelBase != kToIpu)
        return false;

    // The channel stays live: the IPU pulls quadwords as its FIFO drains (see pullToIpu).
    m_toIpuLastTag = false;
    m_ipu.inputAvailable();
    return true;
}

size_t PS2Memory::pullToIpu(uint8_t *destination, size_t maxQuadwords)
{
    static constexpr uint32_t kToIpu = 0x1000B400u;
    size_t moved = 0;
    // Same bounds rules as appendDmaSource, without a heap buffer per quadword.
    auto source = [this](uint32_t address) -> const uint8_t *
    {
        const uint32_t eeAddress = ps2DmacAddressToEe(address);
        const bool scratch = isScratchpad(eeAddress);
        uint32_t offset = 0u;
        try
        {
            offset = translateAddress(eeAddress);
        }
        catch (const std::exception &)
        {
            return nullptr;
        }
        const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
        if (offset > limit || 16u > limit - offset)
            return nullptr;
        return (scratch ? m_scratchpad : m_rdram) + offset;
    };
    for (int guard = 0; moved < maxQuadwords && guard < 4096; ++guard)
    {
        uint32_t &chcr = m_ioRegisters[kToIpu];
        if ((chcr & 0x100u) == 0u)
            break;
        uint32_t &madr = m_ioRegisters[kToIpu + 0x10u];
        uint32_t &qwc = m_ioRegisters[kToIpu + 0x20u];
        uint32_t &tadr = m_ioRegisters[kToIpu + 0x30u];
        const bool chain = ((chcr >> 2u) & 0x3u) == 1u;

        if ((qwc & 0xFFFFu) == 0u)
        {
            if (!chain || m_toIpuLastTag)
            {
                completeDmacChannel(kToIpu, 4u);
                break;
            }
            const uint8_t *tagBytes = source(tadr);
            if (!tagBytes)
            {
                completeDmacChannel(kToIpu, 4u);
                break;
            }
            uint64_t tag = 0;
            std::memcpy(&tag, tagBytes, sizeof(tag));
            const uint32_t tagQwc = static_cast<uint32_t>(tag & 0xFFFFu);
            const uint32_t id = static_cast<uint32_t>((tag >> 28u) & 0x7u);
            const uint32_t addr = static_cast<uint32_t>(tag >> 32u);
            uint32_t asp = (chcr >> 4u) & 0x3u;
            switch (id)
            {
            case 0: // refe
                madr = addr;
                tadr += 16u;
                m_toIpuLastTag = true;
                break;
            case 1: // cnt
                madr = tadr + 16u;
                tadr = madr + tagQwc * 16u;
                break;
            case 2: // next
                madr = tadr + 16u;
                tadr = addr;
                break;
            case 3: // ref
            case 4: // refs
                madr = addr;
                tadr += 16u;
                break;
            case 5: // call
                madr = tadr + 16u;
                if (asp < 2u)
                    m_ioRegisters[kToIpu + 0x40u + asp++ * 0x10u] = madr + tagQwc * 16u;
                tadr = addr;
                break;
            case 6: // ret
                madr = tadr + 16u;
                if (asp > 0u)
                    tadr = m_ioRegisters[kToIpu + 0x40u + --asp * 0x10u];
                else
                    m_toIpuLastTag = true;
                break;
            default: // end
                madr = tadr + 16u;
                m_toIpuLastTag = true;
                break;
            }
            // The tag's upper half lands in CHCR.TAG, as on hardware.
            chcr = (chcr & 0xFFCFu) | (asp << 4u) | (static_cast<uint32_t>(tag) & 0xFFFF0000u);
            if (((tag >> 31u) & 1u) != 0u && (chcr & (1u << 7)) != 0u)
                m_toIpuLastTag = true;
            qwc = (qwc & 0xFFFF0000u) | tagQwc;
            continue;
        }

        const uint8_t *quadword = source(madr);
        if (!quadword)
        {
            completeDmacChannel(kToIpu, 4u);
            break;
        }
        std::memcpy(destination + moved * 16u, quadword, 16u);
        ++moved;
        madr += 16u;
        qwc = (qwc & 0xFFFF0000u) | ((qwc & 0xFFFFu) - 1u);
    }
    return moved;
}

void PS2Memory::serviceIpuDma()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    static constexpr uint32_t kFromIpu = 0x1000B000u;
    uint32_t &chcr = m_ioRegisters[kFromIpu];
    if ((chcr & 0x100u) == 0u)
        return;
    uint32_t &madr = m_ioRegisters[kFromIpu + 0x10u];
    uint32_t &qwc = m_ioRegisters[kFromIpu + 0x20u];
    // fromIPU stays active until the decoder has produced the requested quadwords.
    uint32_t drainedTo = 0u;
    while ((qwc & 0xFFFFu) != 0u && m_ipu.outputBytes() >= 16u)
    {
        alignas(16) uint8_t quadword[16];
        m_ipu.takeOutput(quadword, sizeof(quadword));
        const uint32_t eeAddress = ps2DmacAddressToEe(madr);
        const bool scratch = isScratchpad(eeAddress);
        const uint32_t offset = translateAddress(eeAddress);
        uint8_t *base = scratch ? m_scratchpad : m_rdram;
        const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
        if (offset + 16u > limit)
            break;
        std::memcpy(base + offset, quadword, sizeof(quadword));
        if (!scratch)
            markModified(offset, sizeof(quadword));
        madr += 16u;
        qwc = (qwc & 0xFFFF0000u) | ((qwc & 0xFFFFu) - 1u);
        if (!scratch)
            drainedTo = offset + 16u;
    }
    if (drainedTo != 0u)
        advanceDmaStallAddress(kStallSourceFromIpu, drainedTo);
    if ((qwc & 0xFFFFu) == 0u)
        completeDmacChannel(kFromIpu, 3u);
}

void PS2Memory::completeDmacChannel(uint32_t channelBase, uint32_t cause)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    static constexpr uint32_t kDStat = 0x1000E010u;
    m_ioRegisters[channelBase] &= ~0x100u;

    uint32_t dstat = m_ioRegisters.count(kDStat) ? m_ioRegisters[kDStat] : 0u;
    dstat |= 1u << cause;
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16u) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= 1u << 31u;
    else
        dstat &= ~(1u << 31u);
    m_ioRegisters[kDStat] = dstat;
    queueCompletedDmacCause(cause);
}

void PS2Memory::processPendingTransfers()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    // [legendia] With the feed thread, the GIF (PATH3) and VIF1 parts become one queued job with copies of their
    // data, in the same order as below; VIF0 stays here. Otherwise (or when the gate says the job must run
    // synchronously) the feed is drained first and everything runs here as before.
    FeedJob feedJob;
    bool queueJob = false;
    if (m_feedEnabled && !onFeedThread() && (!m_pendingGifTransfers.empty() || !m_pendingVif1Transfers.empty()))
    {
        uint32_t fbrst = 0;
        queueJob = m_feedGate && m_feedGate(fbrst);
        feedJob.fbrst = fbrst;
        if (!queueJob)
            syncFeed(FeedSync::Sync);
    }
    // A gathered chain (PendingTransfer::chainData) is moved into the job as it is; data read in place (a normal
    // transfer) is copied into a buffer from the pool. Run here, a chain's buffer goes back to the pool afterwards.
    auto copyOf = [&](const uint8_t *data, uint32_t size)
    {
        DmaBytes buf = m_dmaBuffers.acquire(size);
        buf.append(data, size);
        return buf;
    };
    auto emitGif = [&](const uint8_t *data, uint32_t size)
    {
        if (queueJob)
            feedJob.segments.push_back({0u, copyOf(data, size)});
        else
            submitGifPacket(GifPathId::Path3, data, size, false);
    };
    auto emitGifChain = [&](PendingTransfer &p)
    {
        if (queueJob)
            feedJob.segments.push_back({0u, std::move(p.chainData)});
        else
        {
            submitGifPacket(GifPathId::Path3, p.chainData.data(), static_cast<uint32_t>(p.chainData.size()), false);
            m_dmaBuffers.release(std::move(p.chainData));
        }
    };
    auto emitVif1 = [&](const uint8_t *data, uint32_t size, const std::vector<ShadowPatch> *shadow = nullptr,
                        uint64_t shadowId = 0, bool chainStart = false)
    {
        if (queueJob)
        {
            FeedSegment seg;
            seg.kind = 1u;
            seg.data = copyOf(data, size);
            if (shadow)
                seg.shadowPatches = *shadow;
            seg.shadowId = shadowId;
            seg.chainStart = chainStart;
            feedJob.segments.push_back(std::move(seg));
        }
        else
        {
            if (chainStart)
                vif1ChainStartShadow();
            m_vif1ShadowPatches = shadow && !shadow->empty() ? shadow : nullptr;
            processVIF1Data(data, size);
            m_vif1ShadowPatches = nullptr;
            if (shadowId && legendia_shadow::active())
                legendia_shadow::chainEnd(shadowId);
            if (shadowId && legendia_shadow::active())
                legendia_interp::mainChainDone(shadowId);
        }
    };

    const bool hadGif = !m_pendingGifTransfers.empty();
    uint32_t observedGifQwc = 0u;
    for (const auto &transfer : m_pendingGifTransfers)
    {
        const uint64_t transferQwc = !transfer.chainData.empty()
                                         ? (transfer.chainData.size() / 16u)
                                         : transfer.qwc;
        observedGifQwc = static_cast<uint32_t>(std::min<uint64_t>(16u, static_cast<uint64_t>(observedGifQwc) + transferQwc));
    }
    if (observedGifQwc != 0u)
    {
        constexpr uint32_t kGifStat = 0x10003020u;
        constexpr uint32_t kGifFqcMask = 0x1F000000u;
        uint32_t &gifStat = m_ioRegisters[kGifStat];
        gifStat = (gifStat & ~kGifFqcMask) | (observedGifQwc << 24u);
    }

    for (size_t idx = 0; idx < m_pendingGifTransfers.size(); ++idx)
    {
        auto &p = m_pendingGifTransfers[idx];
        if (!p.chainData.empty())
        {
            m_seenGifCopy = true;
            PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
            emitGifChain(p);
        }
        else if (p.qwc > 0)
        {
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            uint32_t srcPhys = 0;
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft >= 16)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    m_seenGifCopy = true;
                    PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
                    emitGif(m_scratchpad + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft >= 16)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    m_seenGifCopy = true;
                    PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
                    emitGif(m_rdram + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingGifTransfers.clear();

    const bool hadVif0 = !m_pendingVif0Transfers.empty();
    for (auto &p : m_pendingVif0Transfers)
    {
        if (!p.chainData.empty())
        {
            processVIF0Data(p.chainData.data(), static_cast<uint32_t>(p.chainData.size()));
            m_dmaBuffers.release(std::move(p.chainData));
        }
        else if (p.qwc > 0)
        {
            uint32_t srcPhys = 0;
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF0Data(m_scratchpad + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF0Data(srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingVif0Transfers.clear();

    const bool hadVif1 = !m_pendingVif1Transfers.empty();
    for (auto &p : m_pendingVif1Transfers)
    {
        if (!p.chainData.empty())
        {
            if (queueJob)
            {
                FeedSegment seg;
                seg.kind = 1u;
                seg.data = std::move(p.chainData);
                seg.shadowPatches = std::move(p.shadowPatches);
                seg.shadowId = p.shadowId;
                seg.chainStart = p.chainStart;
                feedJob.segments.push_back(std::move(seg));
            }
            else
            {
                DmaBytes flat;
                m_vifItemSpans = p.chainData.modelItems() == 0u ? nullptr : p.chainData.spans();
                m_vifItemSpanCount = p.chainData.spanCount();
                vifNextItem(0u);
                emitVif1(p.chainData.flat(flat), static_cast<uint32_t>(p.chainData.size()), &p.shadowPatches, p.shadowId,
                         p.chainStart);
                m_vifItemSpans = nullptr;
                m_vifItemOff = 0xFFFFFFFFu;
                dmaMirrorDone(p.chainData);
                m_dmaBuffers.release(std::move(p.chainData));
            }
        }
        else if (p.qwc > 0)
        {
            uint32_t srcPhys = 0;
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    emitVif1(m_scratchpad + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    if (srcPhys < PS2_RAM_SIZE)
                        emitVif1(m_rdram + srcPhys, std::min<uint32_t>(chunk, PS2_RAM_SIZE - srcPhys));
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingVif1Transfers.clear();

    if (queueJob)
        enqueueFeedJob(std::move(feedJob));
    else
    {
        if (m_gifArbiter)
            m_gifArbiter->drain();
        if (legendia_shadow::active())
            legendia_shadow::flush();
    }

    static constexpr uint32_t GIF_CHANNEL = 0x1000A000;
    static constexpr uint32_t VIF0_CHANNEL = 0x10008000;
    static constexpr uint32_t VIF1_CHANNEL = 0x10009000;
    static constexpr uint32_t D_STAT = 0x1000E010u;

    auto raiseDStatChannel = [&](uint32_t channelBit)
    {
        uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
        dstat |= (1u << channelBit);

        const uint32_t status = dstat & 0x3FFu;
        const uint32_t mask = (dstat >> 16) & 0x3FFu;
        if ((status & mask) != 0u)
            dstat |= (1u << 31);
        else
            dstat &= ~(1u << 31);

        m_ioRegisters[D_STAT] = dstat;
    };

    if (hadGif && m_stalledDrainChannel != GIF_CHANNEL)
    {
        raiseDStatChannel(2u); // GIF channel
        queueCompletedDmacCause(2u);
        m_ioRegisters[GIF_CHANNEL + 0x00] &= ~0x100u;
        m_ioRegisters[GIF_CHANNEL + 0x20] = 0;
    }
    if (hadVif0)
    {
        raiseDStatChannel(0u); // VIF0 channel
        queueCompletedDmacCause(0u);
        m_ioRegisters[VIF0_CHANNEL + 0x00] &= ~0x100u;
        m_ioRegisters[VIF0_CHANNEL + 0x20] = 0;
    }
    if (hadVif1 && m_stalledDrainChannel != VIF1_CHANNEL)
    {
        raiseDStatChannel(1u); // VIF1 channel
        queueCompletedDmacCause(1u);
        m_ioRegisters[VIF1_CHANNEL + 0x00] &= ~0x100u;
        m_ioRegisters[VIF1_CHANNEL + 0x20] = 0;
    }
}

void PS2Memory::setSif0Armed(bool armed)
{
    uint32_t &chcr = m_ioRegisters[0x1000C000u];
    chcr = armed ? (chcr | 0x100u) : (chcr & ~0x100u);
}

void PS2Memory::raiseDStatChannel(uint32_t channel)
{
    uint32_t dstat = m_ioRegisters.count(0x1000E010u) ? m_ioRegisters[0x1000E010u] : 0u;
    dstat |= 1u << channel;
    if (((dstat & 0x3FFu) & ((dstat >> 16) & 0x3FFu)) != 0u)
        dstat |= 1u << 31;
    m_ioRegisters[0x1000E010u] = dstat;
}

void PS2Memory::queueCompletedDmacCause(uint32_t cause)
{
    std::lock_guard<std::mutex> lock(m_completedDmacMutex);
    m_completedDmacCauses.push_back(cause);
    m_completedDmacCount.store(static_cast<uint32_t>(m_completedDmacCauses.size()), std::memory_order_release);
}

bool PS2Memory::consumeCompletedDmacCauses(std::vector<uint32_t> &out)
{
    // [legendia] Most calls find nothing: test without the lock. The swap keeps both buffers' capacity, so the queue
    // does not allocate once it has grown (it reached thousands of causes per frame in crowded scenes).
    out.clear();
    if (m_completedDmacCount.load(std::memory_order_acquire) == 0u)
        return false;
    std::lock_guard<std::mutex> lock(m_completedDmacMutex);
    out.swap(m_completedDmacCauses);
    m_completedDmacCount.store(0u, std::memory_order_release);
    return !out.empty();
}

void PS2Memory::flushMaskedPath3Packets(bool drainImmediately)
{
    if (m_feedEnabled && !onFeedThread())
        syncFeed(FeedSync::GifSubmit);
    if (m_path3Masked || m_path3MaskedFifo.empty())
        return;

    auto emit = [&](const uint8_t *packetData, uint32_t packetSize)
    {
        if (m_gifArbiter)
            m_gifArbiter->submit(GifPathId::Path3, packetData, packetSize, false);
        else if (m_gifPacketCallback)
            m_gifPacketCallback(packetData, packetSize);
    };

    for (const auto &packet : m_path3MaskedFifo)
    {
        if (packet.size() >= 16u)
            emit(packet.data(), static_cast<uint32_t>(packet.size()));
    }
    m_path3MaskedFifo.clear();

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->drain();
}

// [legendia] A model block's command (gs/pc/model/model_draw.h), where VU1's PATH1 packet would go: PATH1 is drained at
// once and ahead of the other paths' waiting packets (submitGifPacket below), so the command goes straight to the GS
// and the arbiter is drained after it.
// [legendia] The GPU model path's watch (ps2_memory.h, setVu1Watch): qwords [first, first + n) of VU1 data memory
// (the address wraps at 0x400) are about to be written.
void PS2Memory::vu1WatchRange(uint32_t firstQword, uint32_t qwords)
{
    const uint32_t first = firstQword & 0x3FFu, end = first + qwords;
    auto hits = [&](uint32_t b0, uint32_t b1)
    {
        return (first < b1 && end > b0) || (end > 0x400u && end - 0x400u > b0);
    };
    // A block is 0x1FB qwords (its last, the normal matrix, at +0x1FA): the game's two buffers are 507 apart.
    if (qwords >= 0x400u || hits(m_vu1WatchTop, m_vu1WatchTop + 0x1FBu))
    {
        static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
        static uint32_t s_shown = 0;
        if (s_log && s_shown < 16u && ++s_shown)
            std::fprintf(stderr, "[pcmodel] write of qwords %u..%u while the block at %u was not run\n", first, end - 1u, m_vu1WatchTop);
        vu1WatchAll();
    }
    else if (m_vu1WatchLights && hits(1014u, 1021u) && m_vu1WatchCallback)
    {
        m_vu1WatchLights = false;
        m_vu1WatchCallback(true);
    }
}

std::atomic<uint64_t> g_legendiaVu1EeAccesses{0}; // PS2X_PC_MODEL_LOG prints it

void PS2Memory::vu1MemAccess()
{
    syncFeed(FeedSync::Vu1Mem); // VU1 memory belongs to the feed thread
    // What a model block that was not run would have left in VU1 memory can only be made up for while its block is
    // remembered (until the next program starts). The game's EE code is not seen touching VU1 memory at all; the
    // count is in the model path's log so that it shows if that ever changes.
    g_legendiaVu1EeAccesses.fetch_add(1u, std::memory_order_relaxed);
    vu1MeshNeeded(6);
    vu1WatchAll();
}

void PS2Memory::submitGifModel(const uint8_t *data, uint32_t sizeBytes, const uint8_t *packet, uint32_t packetBytes)
{
    if (m_feedEnabled && !onFeedThread())
        syncFeed(FeedSync::GifSubmit);
    if (m_gifModelCallback)
        m_gifModelCallback(data, sizeBytes, packet, packetBytes);
    if (m_gifArbiter)
        m_gifArbiter->drain();
}

void PS2Memory::submitGifPacket(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool drainImmediately, bool path2DirectHl)
{
    if (m_feedEnabled && !onFeedThread())
        syncFeed(FeedSync::GifSubmit);
    if (!data || sizeBytes < 16)
        return;

    if (pathId == GifPathId::Path3)
    {
        if (m_path3Masked)
        {
            m_path3MaskedFifo.emplace_back(data, data + sizeBytes);
            return;
        }
        flushMaskedPath3Packets(false);
    }

    if (m_gifArbiter && drainImmediately && m_gifArbiter->empty())
    {
        m_gifArbiter->processNow(pathId, data, sizeBytes); // [legendia] no copy through the queue
        return;
    }
    if (m_gifArbiter)
        m_gifArbiter->submit(pathId, data, sizeBytes, path2DirectHl);
    else if (m_gifPacketCallback)
        m_gifPacketCallback(data, sizeBytes);

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->drain();
}

void PS2Memory::processGIFPacket(uint32_t srcPhysAddr, uint32_t qwCount)
{
    if (!m_rdram || qwCount == 0)
        return;
    const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
    uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
    uint32_t bytesLeft = sizeBytes;
    while (bytesLeft >= 16)
    {
        if (srcPhysAddr >= PS2_RAM_SIZE)
            srcPhysAddr = 0;
        uint32_t chunk = bytesLeft;
        if (srcPhysAddr + chunk > PS2_RAM_SIZE)
            chunk = PS2_RAM_SIZE - srcPhysAddr;
        if (chunk == 0)
            break;

        m_seenGifCopy = true;
        PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
        submitGifPacket(GifPathId::Path3, m_rdram + srcPhysAddr, chunk);

        bytesLeft -= chunk;
        srcPhysAddr += chunk;
    }
}

void PS2Memory::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (m_gifArbiter)
        submitGifPacket(GifPathId::Path3, data, sizeBytes);
    else if (m_gifPacketCallback && data && sizeBytes >= 16)
        m_gifPacketCallback(data, sizeBytes);
}

bool PS2Memory::tryProcessNativeGifImageUploadChain(GS &gs, uint32_t tadr, uint32_t chcr)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    syncFeed(FeedSync::GifSubmit);
    static constexpr uint32_t GIF_CHANNEL = 0x1000A000u;
    static constexpr uint32_t D_STAT = 0x1000E010u;
    static constexpr uint32_t D_CTRL = 0x1000E000u;

    if (!m_rdram || !m_gsVRAM || m_path3Masked)
        return false;
    if (m_gifArbiter && !m_gifArbiter->empty())
        return false;
    if ((chcr & 0x100u) == 0u || ((chcr >> 2u) & 0x3u) != 1u)
        return false;
    if ((chcr & (1u << 7u)) != 0u || ((chcr >> 4u) & 0x3u) != 0u)
        return false;

    const auto dctrlIt = m_ioRegisters.find(D_CTRL);
    if (dctrlIt != m_ioRegisters.end() && ((dctrlIt->second & 0x1u) == 0u))
        return false;

    auto resolveContiguous = [&](uint32_t dmaAddr, uint32_t bytes, const uint8_t *&out) -> bool
    {
        try
        {
            // Tag addresses come straight from DMA tags, where bit 31 selects scratchpad.
            const uint32_t guestAddr = ps2DmacAddressToEe(dmaAddr);
            const bool scratch = isScratchpad(guestAddr);
            const uint32_t phys = translateAddress(guestAddr);
            const uint8_t *base = scratch ? m_scratchpad : m_rdram;
            const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
            if (!base || phys > limit || bytes > limit - phys)
                return false;
            out = base + phys;
            return true;
        }
        catch (const std::exception &)
        {
            return false;
        }
    };

    auto loadDmaTagAt = [&](uint32_t guestAddr, DmaTagView &out) -> bool
    {
        const uint8_t *ptr = nullptr;
        if (!resolveContiguous(guestAddr, 16u, ptr))
            return false;
        out = decodeDmaTag(loadScalar<uint64_t>(ptr, 0u, 16u, "native gif dma tag", guestAddr));
        return true;
    };

    auto decodeSetupPayload = [&](const uint8_t *payload, uint64_t (&regs)[4]) -> bool
    {
        const uint64_t tagLo = loadScalar<uint64_t>(payload, 0u, 80u, "native gif setup tag", 0u);
        const uint64_t tagHi = loadScalar<uint64_t>(payload, 8u, 80u, "native gif setup regs", 0u);
        if (gifTagNloop(tagLo) != 4u ||
            gifTagFlg(tagLo) != GIF_FMT_PACKED ||
            gifTagNreg(tagLo) != 1u ||
            (tagHi & 0xFull) != 0x0Eull)
        {
            return false;
        }

        static constexpr uint8_t kExpectedRegs[4] = {
            GS_REG_BITBLTBUF,
            GS_REG_TRXPOS,
            GS_REG_TRXREG,
            GS_REG_TRXDIR,
        };

        uint32_t offset = 16u;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            regs[i] = loadScalar<uint64_t>(payload, offset, 80u, "native gif setup value", 0u);
            const uint64_t reg = loadScalar<uint64_t>(payload, offset + 8u, 80u, "native gif setup register", 0u);
            if ((reg & 0xFFu) != kExpectedRegs[i])
                return false;
            offset += 16u;
        }

        const uint32_t trxdirMode = static_cast<uint32_t>(regs[3] & 0x3ull);
        const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
        const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
        return trxdirMode == 0u && rrw != 0u && rrh != 0u;
    };

    DmaTagView setupTag{};
    if (!loadDmaTagAt(tadr, setupTag) ||
        setupTag.id != 1u ||
        setupTag.qwc != 5u ||
        setupTag.irq)
    {
        return false;
    }

    const uint8_t *setupPayload = nullptr;
    const uint32_t setupPayloadAddr = tadr + 16u;
    if (!resolveContiguous(setupPayloadAddr, 5u * 16u, setupPayload))
        return false;

    uint64_t setupRegs[4] = {};
    if (!decodeSetupPayload(setupPayload, setupRegs))
        return false;

    uint32_t imageTagDmaAddr = setupPayloadAddr + 5u * 16u;
    DmaTagView imageTagDma{};
    if (!loadDmaTagAt(imageTagDmaAddr, imageTagDma) ||
        imageTagDma.id != 1u ||
        imageTagDma.qwc != 1u ||
        imageTagDma.irq)
    {
        return false;
    }

    const uint8_t *imageGifTag = nullptr;
    if (!resolveContiguous(imageTagDmaAddr + 16u, 16u, imageGifTag))
        return false;

    const uint64_t imageTagLo = loadScalar<uint64_t>(imageGifTag, 0u, 16u, "native gif image tag", imageTagDmaAddr + 16u);
    if (gifTagFlg(imageTagLo) != GIF_FMT_IMAGE)
        return false;

    const uint32_t imageQwc = gifTagNloop(imageTagLo);
    if (imageQwc == 0u)
        return false;

    const uint64_t imageBytes64 = static_cast<uint64_t>(imageQwc) * 16ull;
    if (imageBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t imageBytes = static_cast<uint32_t>(imageBytes64);

    const uint32_t payloadTagAddr = imageTagDmaAddr + 32u;
    DmaTagView payloadTag{};
    if (!loadDmaTagAt(payloadTagAddr, payloadTag) ||
        payloadTag.qwc != imageQwc ||
        payloadTag.irq)
    {
        return false;
    }

    uint32_t imageDataAddr = 0u;
    uint32_t finalTadr = payloadTagAddr;
    uint32_t lastTagUpper = payloadTag.upper;
    if (payloadTag.id == 4u && dmaStallBlocks(GIF_CHANNEL, ps2DmacAddressToEe(payloadTag.addr), payloadTag.qwc))
        return false; // let the general chain walker park on the stall
    if (payloadTag.id == 3u || payloadTag.id == 4u)
    {
        imageDataAddr = payloadTag.addr;
        const uint32_t terminalTagAddr = payloadTagAddr + 16u;
        DmaTagView terminalTag{};
        if (!loadDmaTagAt(terminalTagAddr, terminalTag) ||
            terminalTag.qwc != 0u ||
            terminalTag.irq ||
            (terminalTag.id != 0u && terminalTag.id != 7u))
        {
            return false;
        }
        finalTadr = (terminalTag.id == 0u) ? (terminalTagAddr + 16u) : terminalTagAddr;
        lastTagUpper = terminalTag.upper;
    }
    else if (payloadTag.id == 7u)
    {
        imageDataAddr = payloadTagAddr + 16u;
        finalTadr = payloadTagAddr;
    }
    else
    {
        return false;
    }

    const uint8_t *imageData = nullptr;
    if (!resolveContiguous(imageDataAddr, imageBytes, imageData))
        return false;

    PS2_IF_AGRESSIVE_LOGS(m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
    m_seenGifCopy = true;
    PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
    gs.uploadImageNative(setupRegs[0], setupRegs[1], setupRegs[2], setupRegs[3], imageData, imageBytes);

    m_ioRegisters[GIF_CHANNEL + 0x30u] = finalTadr;
    m_ioRegisters[GIF_CHANNEL + 0x40u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x50u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x00u] = ((chcr & 0x0000FFFFu) | (lastTagUpper << 16u)) & ~0x100u;
    m_ioRegisters[GIF_CHANNEL + 0x20u] = 0u;

    uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
    dstat |= (1u << 2u);
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16u) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= (1u << 31u);
    else
        dstat &= ~(1u << 31u);
    m_ioRegisters[D_STAT] = dstat;
    queueCompletedDmacCause(2u);
    return true;
}

bool PS2Memory::tryProcessNativeGifPackedChain(GS &gs, uint32_t tadr, uint32_t chcr)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    syncFeed(FeedSync::GifSubmit);
    static constexpr uint32_t GIF_CHANNEL = 0x1000A000u;
    static constexpr uint32_t D_STAT = 0x1000E010u;
    static constexpr uint32_t D_CTRL = 0x1000E000u;

    if (!m_rdram || !m_gsVRAM || m_path3Masked)
        return false;
    if (m_gifArbiter && !m_gifArbiter->empty())
        return false;
    if ((chcr & 0x100u) == 0u || ((chcr >> 2u) & 0x3u) != 1u)
        return false;
    if ((chcr & (1u << 7u)) != 0u || ((chcr >> 4u) & 0x3u) != 0u)
        return false;

    const auto dctrlIt = m_ioRegisters.find(D_CTRL);
    if (dctrlIt != m_ioRegisters.end() && ((dctrlIt->second & 0x1u) == 0u))
        return false;

    auto resolveContiguous = [&](uint32_t dmaAddr, uint32_t bytes, const uint8_t *&out) -> bool
    {
        try
        {
            // Tag addresses come straight from DMA tags, where bit 31 selects scratchpad.
            const uint32_t guestAddr = ps2DmacAddressToEe(dmaAddr);
            const bool scratch = isScratchpad(guestAddr);
            const uint32_t phys = translateAddress(guestAddr);
            const uint8_t *base = scratch ? m_scratchpad : m_rdram;
            const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
            if (!base || phys > limit || bytes > limit - phys)
                return false;
            out = base + phys;
            return true;
        }
        catch (const std::exception &)
        {
            return false;
        }
    };

    const uint8_t *tagPtr = nullptr;
    if (!resolveContiguous(tadr, 16u, tagPtr))
        return false;

    const DmaTagView tag = decodeDmaTag(loadScalar<uint64_t>(tagPtr, 0u, 16u, "native packed gif dma tag", tadr));
    if (tag.id != 7u || tag.qwc == 0u || tag.irq)
        return false;

    const uint64_t payloadBytes64 = static_cast<uint64_t>(tag.qwc) * 16ull;
    if (payloadBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);

    const uint8_t *payload = nullptr;
    if (!resolveContiguous(tadr + 16u, payloadBytes, payload))
        return false;
    if (!gs.processNativePackedGIFPacket(payload, payloadBytes))
        return false;

    PS2_IF_AGRESSIVE_LOGS(m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise
    m_seenGifCopy = true;
    PS2_IF_AGRESSIVE_LOGS(m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);); // [legendia] read only by those logs: a locked add on a line the threads share otherwise

    m_ioRegisters[GIF_CHANNEL + 0x30u] = tadr;
    m_ioRegisters[GIF_CHANNEL + 0x40u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x50u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x00u] = ((chcr & 0x0000FFFFu) | (tag.upper << 16u)) & ~0x100u;
    m_ioRegisters[GIF_CHANNEL + 0x20u] = 0u;

    uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
    dstat |= (1u << 2u);
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16u) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= (1u << 31u);
    else
        dstat &= ~(1u << 31u);
    m_ioRegisters[D_STAT] = dstat;
    queueCompletedDmacCause(2u);
    return true;
}

int PS2Memory::pollDmaRegisters()
{
    return 0;
}

uint32_t PS2Memory::readIORegister(uint32_t address)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (address == 0x1000F000u) // [legendia] INTC_STAT
        return m_intcStat.load(std::memory_order_acquire);
    if (address == 0x1000F010u) // [legendia] INTC_MASK
        return m_intcMask.load(std::memory_order_acquire);
    size_t timerIndex = 0u;
    uint32_t timerOffset = 0u;
    if (decodeEeTimerRegister(address, timerIndex, timerOffset))
    {
        flushEeTimers();
        const EeTimer &timer = m_eeTimers[timerIndex];
        switch (timerOffset)
        {
        case kEeTimerCountOffset:
            return timer.count & 0xFFFFu;
        case kEeTimerModeOffset:
            return timer.mode & (kEeTimerModeConfigMask | kEeTimerModeStatusMask);
        case kEeTimerCompareOffset:
            return timer.compare & 0xFFFFu;
        case kEeTimerHoldOffset:
            return timer.hold & 0xFFFFu;
        default:
            return 0u;
        }
    }

    if (isGsPrivReg(address))
    {
        syncFeed(FeedSync::GsReg); // [legendia] the feed thread may change GS registers (CSR, SIGLBLID)
        // NB: unreachable from read8/16/32/64 today, same reasoning as the write
        // path above; kept correct for direct callers.
        const uint32_t off = address & 7u;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            return static_cast<uint32_t>((gs_regs.csr.load() >> (off * 8u)) & 0xFFFFFFFFull);
        }
        if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            return static_cast<uint32_t>((*reg >> (off * 8u)) & 0xFFFFFFFFull);
        }
        return 0u;
    }

    if (address >= Ps2Ipu::kRegCmd && address < Ps2Ipu::kRegTop + 0x10u)
    {
        // Pollers wait for BUSY to clear, which needs fromIPU to keep draining output.
        serviceIpuDma();
        return m_ipu.readRegister(address);
    }

    if (address == 0x1000E010u || (address >= 0x1000B000u && address < 0x1000B040u))
    {
        serviceIpuDma();
    }

    if (address == 0x10003020u) // GIF_STAT
    {
        uint32_t stat = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        const uint32_t mode = m_ioRegisters.count(0x10003010u) ? m_ioRegisters[0x10003010u] : 0u;
        const uint32_t ctrl = m_ioRegisters.count(0x10003000u) ? m_ioRegisters[0x10003000u] : 0u;

        // M3R and IMT mirror GIF_MODE, PSE mirrors GIF_CTRL, and M3P is the
        // effective PATH3 mask controlled by the VIF1 MSKPATH3 command.
        stat = (stat & ~0xFu) |
               (mode & 0x1u) |
               (m_path3Masked ? 0x2u : 0u) |
               (mode & 0x4u) |
               (ctrl & 0x8u);
        return stat;
    }

    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10008000 && address < 0x1000F000)
        {
            // IPU channels finish only when the decoder has consumed or produced the data, so report STR as-is.
            if (address == 0x1000B000u || address == 0x1000B400u)
            {
                serviceIpuDma();
                return m_ioRegisters[address];
            }
            // A drain parked on DMAC stall control is genuinely still running.
            if (address == m_stalledDrainChannel)
                return m_ioRegisters[address];
            // [legendia] SIF0's STR is the EE's armed receive chain (setSif0Armed), not an instant transfer.
            if (address == 0x1000C000u)
                return m_ioRegisters[address];
            if ((address & 0xFF) == 0x00)
            {
                uint32_t channelStatus = m_ioRegisters[address] & ~0x100u;
                m_ioRegisters[address] = channelStatus;
                return channelStatus;
            }
        }

        if (address >= 0x10000200 && address < 0x10000300)
        {
            return 0;
        }

        if (address >= 0x1000F200 && address <= 0x1000F260)
        {
            if (address == 0x1000F230)
            {
                return 0x60000;
            }
            if (address == 0x1000F240)
            {
                return 0xF0000002;
            }
            return 0;
        }
    }

    auto it = m_ioRegisters.find(address);
    if (it != m_ioRegisters.end())
    {
        return it->second;
    }

    return 0;
}

void PS2Memory::registerCodeRegion(uint32_t start, uint32_t end)
{
    if (end <= start)
    {
        std::cerr << "Ignoring invalid code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    if ((end - start) > PS2_RAM_SIZE)
    {
        std::cerr << "Ignoring oversized code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    for (const auto &existing : m_codeRegions)
    {
        if (existing.start == start && existing.end == end)
        {
            return;
        }
    }

    CodeRegion region;
    region.start = start;
    region.end = end;

    size_t sizeInWords = (end - start + 3u) / 4u;
    region.modified.resize(sizeInWords, false);

    m_codeRegions.push_back(region);
    RUNTIME_LOG("Registered code region: " << std::hex << start << " - " << end << std::dec);
}

bool PS2Memory::isAddressInRegion(uint32_t address, const CodeRegion &region)
{
    return (address >= region.start && address < region.end);
}

bool PS2Memory::isCodeAddress(uint32_t address) const
{
    for (const auto &region : m_codeRegions)
    {
        if (address >= region.start && address < region.end)
        {
            return true;
        }
    }
    return false;
}

void PS2Memory::markModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = true;
                RUNTIME_LOG("Marked code at " << std::hex << addr << std::dec << " as modified");
            }
        }
    }
}

bool PS2Memory::isCodeModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return false;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (const auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size() && region.modified[bitIndex])
            {
                return true; // Found modified code
            }
        }
    }

    return false; // No modifications found
}

void PS2Memory::clearModifiedFlag(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = false;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [legendia] Feed thread (PS2X_VU1_THREAD=1). See the declaration in ps2_memory.h.

void PS2Memory::startFeedThread()
{
    if (m_feedEnabled)
        return;
    m_feedStop = false;
    m_feedEnabled = true;
    {
        const char *v = std::getenv("PS2X_VIF_STAGE");
        m_vifStageEnabled = !(v && v[0] == '0');
    }
    if (m_vifStageEnabled)
    {
        m_vuStop = false;
        m_vuThread = std::thread([this]
                                 { vuThreadMain(); });
        m_vuThreadId = m_vuThread.get_id();
    }
    m_feedThread = std::thread([this]
                               { feedThreadMain(); });
    m_feedThreadId = m_feedThread.get_id();
}

void PS2Memory::stopFeedThread()
{
    if (!m_feedEnabled)
        return;
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedStop = true;
    }
    m_feedWake.notify_all();
    if (m_feedThread.joinable())
        m_feedThread.join();
    if (m_vifStageEnabled)
    {
        {
            std::lock_guard<std::mutex> lock(m_vuMutex);
            m_vuStop = true;
        }
        m_vuWake.notify_all();
        if (m_vuThread.joinable())
            m_vuThread.join();
    }
    m_feedEnabled = false;
}

// [legendia] Frame interpolation: a VIF1 chain starts, so the shadow VU1 data memory takes the real one (the shadow
// VU1 copies the real VU1 at its next program). Divergence from blocks blended earlier never outlives a frame.
void PS2Memory::vif1ChainStartShadow()
{
    if (!m_vu1DataShadow || !legendia_shadow::active())
        return;
    legendia_shadow::chainStart(m_vu1Data);
    m_shadowResync.store(true, std::memory_order_release);
}

PS2Memory::DmaBytes PS2Memory::DmaBufferPool::acquire(size_t capacity)
{
    DmaBytes buf;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        // The smallest buffer that holds it, else the largest (it grows once and comes back bigger).
        size_t pick = m_free.size();
        for (size_t i = 0; i < m_free.size(); ++i)
        {
            const size_t c = m_free[i].capacity();
            if (pick == m_free.size())
                pick = i;
            else
            {
                const size_t pc = m_free[pick].capacity();
                const bool fits = c >= capacity, pickFits = pc >= capacity;
                if ((fits && (!pickFits || c < pc)) || (!fits && !pickFits && c > pc))
                    pick = i;
            }
        }
        if (pick != m_free.size())
        {
            buf = std::move(m_free[pick]);
            m_free[pick] = std::move(m_free.back());
            m_free.pop_back();
        }
    }
    buf.clear();
    buf.reserve(capacity);
    return buf;
}

void PS2Memory::DmaBufferPool::release(DmaBytes &&buf)
{
    // Enough for the chains and copies in flight in the feed queue; beyond that a buffer is freed.
    // Small ones (single FIFO qwords, short packets) are cheap to allocate and would only crowd the pool.
    constexpr size_t kMaxFree = 64u;
    constexpr size_t kMinPooled = 4096u;
    if (buf.capacity() < kMinPooled)
        return;
    DmaBytes drop;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_free.size() < kMaxFree)
        {
            m_free.push_back(std::move(buf));
            return;
        }
        drop = std::move(buf);
    }
}

void PS2Memory::enqueueFeedJob(FeedJob &&job)
{
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedQueue.push_back(std::move(job));
        m_feedQueued.fetch_add(1, std::memory_order_relaxed);
    }
    m_feedSyncJobs.fetch_add(1, std::memory_order_relaxed);
    m_feedWake.notify_one();
}

void PS2Memory::runFeedJob(FeedJob &job)
{
    m_feedJobFbrst = job.fbrst;
    for (const FeedSegment &seg : job.segments)
    {
        if (seg.kind == 0u)
            submitGifPacket(GifPathId::Path3, seg.data.data(), static_cast<uint32_t>(seg.data.size()), false);
        else
        {
            if (seg.chainStart)
                vif1ChainStartShadow();
            m_vif1ShadowPatches = seg.shadowPatches.empty() ? nullptr : &seg.shadowPatches;
            static thread_local DmaBytes s_flat; // (the feed thread's: a chain with references put together)
            m_vifItemSpans = seg.data.modelItems() == 0u ? nullptr : seg.data.spans();
            m_vifItemSpanCount = seg.data.spanCount();
            vifNextItem(0u);
            processVIF1Data(seg.data.flat(s_flat), static_cast<uint32_t>(seg.data.size()));
            m_vifItemSpans = nullptr;
            m_vifItemOff = 0xFFFFFFFFu;
            dmaMirrorDone(seg.data);
            m_vif1ShadowPatches = nullptr;
            if (seg.shadowId && legendia_shadow::active())
                legendia_shadow::chainEnd(seg.shadowId);
            if (seg.shadowId && legendia_shadow::active())
                legendia_interp::mainChainDone(seg.shadowId);
        }
    }
    if (job.drain && m_gifArbiter)
        m_gifArbiter->drain();
    if (legendia_shadow::active())
        legendia_shadow::flush(); // [legendia] frame interpolation: this job's shadow work to the shadow thread
    if (job.fn)
        job.fn();
}

uint64_t PS2Memory::runInFeedOrder(std::function<void()> fn)
{
    // The queue empty means the feed thread is idle and touches nothing until the EE queues again, so the work
    // can run here, exactly where it ran before the feed thread existed.
    if (!m_feedEnabled || onFeedThread() ||
        m_feedDone.load(std::memory_order_acquire) >= m_feedQueued.load(std::memory_order_relaxed))
    {
        fn();
        return 0;
    }
    FeedJob job;
    job.drain = false;
    job.fn = std::move(fn);
    uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedQueue.push_back(std::move(job));
        ticket = m_feedQueued.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    m_feedWake.notify_one();
    return ticket;
}

void PS2Memory::waitFeedTicket(uint64_t ticket, FeedSync reason)
{
    if (!m_feedEnabled || onFeedThread() || ticket == 0)
        return;
    m_feedSyncCount[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    waitFeedDone(ticket);
}

void PS2Memory::waitFeedDone(uint64_t target)
{
    if (m_feedDone.load(std::memory_order_acquire) >= target)
        return;
    m_feedSyncWaited.fetch_add(1, std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    // Spin briefly (jobs are short), then sleep on the condition variable.
    for (int i = 0; i < 2000 && m_feedDone.load(std::memory_order_acquire) < target; ++i)
        _mm_pause();
    if (m_feedDone.load(std::memory_order_acquire) < target)
    {
        std::unique_lock<std::mutex> lock(m_feedMutex);
        m_feedIdle.wait(lock, [&]
                        { return m_feedDone.load(std::memory_order_acquire) >= target; });
    }
    m_feedSyncWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                               std::memory_order_relaxed);
}

void PS2Memory::feedThreadMain()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(m_vifStageEnabled ? L"legendia VIF1" : L"legendia VU1/feed");
    }
    // The same floating-point mode as the EE game thread (round toward zero, denormals flushed/treated as zero).
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    std::fesetround(FE_TOWARDZERO);
    for (;;)
    {
        FeedJob job;
        {
            std::unique_lock<std::mutex> lock(m_feedMutex);
            m_feedWake.wait(lock, [this]
                            { return m_feedStop || !m_feedQueue.empty(); });
            if (m_feedQueue.empty())
                return; // stop requested and nothing left
            job = std::move(m_feedQueue.front());
            m_feedQueue.pop_front();
        }
        if (m_vifStageEnabled)
        {
            const auto t0 = std::chrono::steady_clock::now();
            vifStageJob(std::move(job)); // stage B finishes it (and counts it done)
            m_vifStageBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                       std::memory_order_relaxed);
            continue;
        }
        const auto busy0 = std::chrono::steady_clock::now();
        runFeedJob(job);
        m_feedBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busy0).count()),
                               std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(m_feedMutex);
            m_feedDone.fetch_add(1, std::memory_order_release);
        }
        m_feedIdle.notify_all();
        for (FeedSegment &seg : job.segments)
            m_dmaBuffers.release(std::move(seg.data));
    }
}

// [legendia] The feed's two stages (see StagedJob in ps2_memory.h).

PS2Memory::VifOpBuf PS2Memory::takeOpsBuffer()
{
    VifOpBuf buf;
    {
        std::lock_guard<std::mutex> lock(m_vuMutex);
        if (!m_opsFree.empty())
        {
            buf = std::move(m_opsFree.back());
            m_opsFree.pop_back();
        }
    }
    buf.clear();
    return buf;
}

void PS2Memory::vifStagePush(StagedJob &&st)
{
    {
        std::lock_guard<std::mutex> lock(m_vuMutex);
        m_vuQueue.push_back(std::move(st));
    }
    ++m_vuPushed;
    m_vuWake.notify_one();
}

// [legendia] The VIF1 stage's packet cache (ps2_memory.h VifPacket). The registers a packet's result depends on:
// all of them but CODE and NUM (set by every command before they are read), and MASK / CYCLE when the packet sets
// them before it reads them.
static bool vifRegsMatch(const VIFRegisters &a, const VIFRegisters &b, bool mask, bool cycle)
{
    return a.stat == b.stat && a.fbrst == b.fbrst && a.err == b.err && a.mark == b.mark && a.mode == b.mode && a.itops == b.itops &&
           a.base == b.base && a.ofst == b.ofst && a.tops == b.tops && a.itop == b.itop && a.top == b.top &&
           std::memcmp(a.row, b.row, sizeof(a.row)) == 0 && std::memcmp(a.col, b.col, sizeof(a.col)) == 0 && (!mask || a.mask == b.mask) &&
           (!cycle || a.cycle == b.cycle);
}

// Step D, second part (ps2_memory.h): the held meshes are written into VU1 memory after all.
void PS2Memory::vu1MeshWriteOne(const VifPacket *p)
{
    const bool was = m_vu1MeshWriting;
    m_vu1MeshWriting = true; // (no watch, no guard: the writes are the ones left out earlier)
    applyVifOps(p->opsMesh.get(), p->opsMeshSize);
    m_vu1MeshWriting = was;
}

void PS2Memory::vu1MeshWrite(int why)
{
    for (MeshHold &h : m_vu1MeshHold)
    {
        for (uint32_t i = 0; i < h.n; ++i)
        {
            ++m_vu1MeshStats[why];
            vu1MeshWriteOne(h.p[i]);
        }
        m_vu1MeshHeldCount -= h.n;
        h.n = 0u;
    }
    if (const VifPacket *p = m_vu1MeshPending)
    {
        m_vu1MeshPending = nullptr;
        ++m_vu1MeshStats[why];
        vu1MeshWriteOne(p);
    }
}

void PS2Memory::vu1MeshKeep()
{
    const VifPacket *p = m_vu1MeshPending;
    if (!p)
        return;
    m_vu1MeshPending = nullptr;
    MeshHold *h = nullptr;
    for (MeshHold &c : m_vu1MeshHold)
        if (c.n != 0u && c.top == p->meshTop)
            h = &c;
    if (!h)
        for (MeshHold &c : m_vu1MeshHold)
            if (c.n == 0u && !h)
                h = &c;
    if (!h)
    {
        // (Two other blocks hold meshes: the game has two buffers. Written, so that nothing is lost.)
        ++m_vu1MeshStats[9];
        vu1MeshWriteOne(p);
        return;
    }
    h->top = p->meshTop;
    // The held ones this one covers (it writes every word they would have) go unwritten.
    uint32_t kept = 0;
    for (uint32_t i = 0; i < h->n; ++i)
    {
        const VifPacket *old = h->p[i];
        bool covered = true;
        for (uint32_t k = 0; k < 9u; ++k)
            covered = covered && (old->cover[k] & ~p->cover[k]) == 0u;
        if (covered)
            ++m_vu1MeshStats[1];
        else
            h->p[kept++] = old;
    }
    m_vu1MeshHeldCount -= h->n - kept;
    h->n = kept;
    if (h->n == 6u) // (full: the oldest is written; the later ones go on top of it when their turn comes)
    {
        ++m_vu1MeshStats[4];
        vu1MeshWriteOne(h->p[0]);
        for (uint32_t i = 1; i < 6u; ++i)
            h->p[i - 1u] = h->p[i];
        --h->n;
        --m_vu1MeshHeldCount;
    }
    h->p[h->n++] = p;
    ++m_vu1MeshHeldCount;
    ++m_vu1MeshStats[0];
}

// An unpack is about to write qwords first..last: a held mesh whose vertex area it touches is written first.
void PS2Memory::vu1MeshUnpackGuard(uint32_t first, uint32_t last)
{
    auto touchesTop = [&](uint32_t top)
    {
        const uint32_t a0 = top + kMeshAreaFirst, a1 = a0 + kMeshAreaQwords;
        return last >= 0x400u || (first < a1 && last >= a0);
    };
    auto touches = [&](const VifPacket *p) { return touchesTop(p->meshTop); };
    for (MeshHold &h : m_vu1MeshHold)
        if (h.n != 0u && touchesTop(h.top))
        {
            for (uint32_t i = 0; i < h.n; ++i)
            {
                ++m_vu1MeshStats[3];
                vu1MeshWriteOne(h.p[i]);
            }
            m_vu1MeshHeldCount -= h.n;
            h.n = 0u;
        }
    if (const VifPacket *p = m_vu1MeshPending; p && touches(p))
    {
        m_vu1MeshPending = nullptr;
        ++m_vu1MeshStats[3];
        vu1MeshWriteOne(p);
    }
}

// The cache is over its size: the packets not used for a while go (the models of a place the player has left), once
// stage B has run every item that names them. Its keys' "dead" marks go with them.
void PS2Memory::vifPacketSweep()
{
    static uint64_t s_last = 0;
    if (m_vifChain < s_last + 120u) // (not again at once when little could be freed)
        return;
    s_last = m_vifChain;
    std::fill(m_vifKnown.begin(), m_vifKnown.end(), VifKnown{}); // (they name packets; known again at their next use)
    const uint64_t run = m_vuRun.load(std::memory_order_acquire);
    // A packet whose mesh is still held back (its vertex data not yet written to VU1 memory, see vu1MeshKeep) stays:
    // the hold keeps a pointer to it, however long ago the packet itself was last drawn. (A battle loading after
    // five minutes of play swept such a packet and the guard then wrote from freed memory: the user's crash,
    // 2026-12-14_151048.)
    auto held = [&](const VifPacket *v)
    {
        if (v == m_vu1MeshPending)
            return true;
        for (const MeshHold &h : m_vu1MeshHold)
            for (uint32_t k = 0; k < h.n; ++k)
                if (h.p[k] == v)
                    return true;
        return false;
    };
    for (auto it = m_vifPackets.begin(); it != m_vifPackets.end();)
    {
        auto &vars = it->second.variants;
        for (size_t i = 0; i < vars.size();)
        {
            VifPacket *v = vars[i];
            if (v->usedChain + 600u < m_vifChain && v->usedSeq <= run && !held(v))
            {
                m_vifPacketBytes -= v->bytes;
                delete v;
                vars[i] = vars.back();
                vars.pop_back();
            }
            else
                ++i;
        }
        it = vars.empty() ? m_vifPackets.erase(it) : std::next(it);
    }
}

// The packet at `pos` (the start of a tag's data, at a VIF command): the cached one when its bytes and registers are
// the same; else decoding goes on as usual and the packet is learned when it ends (vifPacketLearned).
const PS2Memory::VifPacket *PS2Memory::vifPacketAt(const DmaBytes::Span &sp, const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    if (sp.len < 64u || sp.len > 65536u || (sp.len & 3u) != 0u || pos + sp.len > sizeBytes)
        return nullptr;
    VifPacketKey &key = m_vifPackets[(static_cast<uint64_t>(sp.ea) << 32) | sp.len];
    if (key.dead)
        return nullptr;
    const uint32_t extra = std::min<uint32_t>(4u, sizeBytes - pos - sp.len);
    for (const VifPacket *v : key.variants)
        if (v->extra == extra && v->align == (pos & 15u) && vifRegsMatch(v->before, vif1_regs, v->needMask, v->needCycle) && std::memcmp(data + pos, v->src.get(), sp.len + extra) == 0)
        {
            if (!v->usable)
                return nullptr;
            // PS2X_VIF_PACKET_VERIFY=1: the packet is decoded all the same and the result compared with the cached.
            static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
            if (s_verify)
            {
                m_vifLearn = VifLearn{};
                m_vifLearn.active = true;
                m_vifLearn.end = pos + sp.len;
                m_vifLearn.len = sp.len;
                m_vifLearn.opsAt = m_vifOps->size();
                m_vifLearn.gen = m_vifOpsGen;
                m_vifLearn.before = vif1_regs;
                m_vifLearn.verify = v;
                return nullptr;
            }
            ++m_vifPacketStats[0];
            m_vifPacketStats[3] += sp.len;
            const_cast<VifPacket *>(v)->usedSeq = m_vuPushed + 1u; // (the ops being made now are the next item pushed)
            const_cast<VifPacket *>(v)->usedChain = m_vifChain;
            vifKnownNote(sp, v);
            return v;
        }
    if (key.variants.size() >= 8u)
    {
        key.dead = true;
        return nullptr;
    }
    // (PS2X_VIF_PACKET_CAP_MB: another size, for testing the sweep.)
    static const size_t s_cap = std::getenv("PS2X_VIF_PACKET_CAP_MB") ? static_cast<size_t>(std::atoi(std::getenv("PS2X_VIF_PACKET_CAP_MB"))) << 20 : kVifPacketCap;
    if (m_vifPacketBytes > s_cap)
    {
        // (The sweep may drop this key: nothing is learned here this time.)
        vifPacketSweep();
        return nullptr;
    }
    m_vifLearn = VifLearn{};
    m_vifLearn.active = true;
    m_vifLearn.ea = sp.ea;
    m_vifLearn.version = sp.version;
    m_vifLearn.len = sp.len;
    m_vifLearn.end = pos + sp.len;
    m_vifLearn.extra = extra;
    m_vifLearn.align = pos & 15u;
    m_vifLearn.opsAt = m_vifOps->size();
    m_vifLearn.gen = m_vifOpsGen;
    m_vifLearn.before = vif1_regs;
    m_vifLearn.key = &key;
    return nullptr;
}

// Decoding has passed the end of the packet being learned (or the data's end): it is kept when it ended at a VIF
// command with only UNPACK ops and MSCAL / MSCNT made for it, in one piece of the ops buffer.
void PS2Memory::vifPacketLearned(const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    VifLearn l = m_vifLearn;
    m_vifLearn.active = false;
    if (const VifPacket *v = l.verify)
    {
        static uint64_t s_checked = 0, s_bad = 0;
        ++s_checked;
        VIFRegisters want = v->after;
        if (!v->setMask)
            want.mask = l.before.mask;
        if (!v->setCycle)
            want.cycle = l.before.cycle;
        const bool whole = pos == l.end && l.gen == m_vifOpsGen;
        const size_t size = whole ? m_vifOps->size() - l.opsAt : 0u;
        const bool opsSame = whole && size == v->opsSize && std::memcmp(m_vifOps->data() + l.opsAt, v->ops.get(), size) == 0;
        const bool regsSame = std::memcmp(&want, &vif1_regs, sizeof(want)) == 0;
        if ((!opsSame || !regsSame) && s_bad++ < 20u)
        {
            size_t d = 0;
            while (whole && d < size && d < v->opsSize && m_vifOps->data()[l.opsAt + d] == v->ops[d])
                ++d;
            std::fprintf(stderr, "[vif packet verify] MISMATCH ea=0x%x len=%u whole=%d ops %zu/%u first diff %zu regs %d\n", v->ea, v->len, whole, size, v->opsSize, d, regsSame);
            for (size_t at = 0u; whole && at < size && at < v->opsSize;)
            {
                VifOp op;
                std::memcpy(&op, v->ops.get() + at, sizeof(VifOp));
                const size_t body = op.type == kOpUnpack ? static_cast<size_t>(op.n) * 16u : 0u;
                if (d < at + sizeof(VifOp) + body)
                {
                    const size_t in = d - at;
                    std::fprintf(stderr, "    op type %u at %zu: a=0x%x keep=0x%x cl/wl=0x%x n=%u; byte %zu of the op (vector %zu, byte %zu): now %02x cached %02x\n", op.type, at, op.a, op.b,
                                 op.c, op.n, in, in >= sizeof(VifOp) ? (in - sizeof(VifOp)) / 16u : 0u, in >= sizeof(VifOp) ? (in - sizeof(VifOp)) % 16u : 0u,
                                 m_vifOps->data()[l.opsAt + d], v->ops[d]);
                    break;
                }
                at += sizeof(VifOp) + body;
            }
        }
        if ((s_checked % 200000u) == 0u)
            std::fprintf(stderr, "[vif packet verify] packets checked=%llu mismatches=%llu\n", (unsigned long long)s_checked, (unsigned long long)s_bad);
        return;
    }
    auto *pk = new VifPacket; // (kept for good: stage B reads it whenever an op names it)
    pk->ea = l.ea;
    pk->len = l.len;
    pk->extra = l.extra;
    pk->align = l.align;
    pk->before = l.before;
    pk->after = vif1_regs;
    pk->needMask = l.needMask;
    pk->needCycle = l.needCycle;
    pk->setMask = l.sawMask;
    pk->setCycle = l.sawCycle;
    const uint32_t start = l.end - l.len;
    pk->src.reset(new uint8_t[l.len + l.extra]);
    std::memcpy(pk->src.get(), data + start, l.len + l.extra);
    std::memcpy(&pk->extraWord, pk->src.get() + l.len, l.extra);
    bool ok = pos == l.end && l.gen == m_vifOpsGen && m_vifOps && m_vifOps->size() >= l.opsAt && m_vif1PendingPath2ImageQwc == 0u;
    if (ok)
    {
        const uint8_t *ops = m_vifOps->data() + l.opsAt;
        const size_t size = m_vifOps->size() - l.opsAt;
        size_t at = 0u;
        while (ok && at < size)
        {
            VifOp op;
            std::memcpy(&op, ops + at, sizeof(VifOp));
            at += sizeof(VifOp);
            if (op.type == kOpUnpack)
                at += static_cast<size_t>(op.n) * 16u;
            else if (op.type != kOpMscal && op.type != kOpMscnt)
                ok = false;
        }
        if (ok && at == size && size != 0u)
        {
            pk->ops.reset(new uint8_t[size]);
            std::memcpy(pk->ops.get(), ops, size);
            pk->opsSize = static_cast<uint32_t>(size);
            pk->usable = true;
            // A model block's mesh packet: the ops end with the one program start, on the block at the entry's TOPS,
            // and write every word of the vertex count and the vertices. Then the mesh is the packet's own.
            const uint32_t top = l.before.tops & 0x3FFu;
            std::unique_ptr<uint32_t[]> blk(new uint32_t[0x200u * 4u]());
            uint8_t written[0x200] = {};
            bool model = top + 0x200u <= 0x400u;
            for (at = 0u; model && at < size;)
            {
                VifOp op;
                std::memcpy(&op, ops + at, sizeof(VifOp));
                at += sizeof(VifOp);
                if (op.type != kOpUnpack)
                {
                    model = at == size && op.c == top; // (the start: the last op)
                    continue;
                }
                const uint8_t *vals = ops + at;
                at += static_cast<size_t>(op.n) * 16u;
                model = at < size;
                // (as applyVifOps writes them)
                const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
                uint32_t cyclePos = 0u, block = 0u;
                for (uint32_t i = 0; i < op.n; ++i)
                {
                    const uint32_t cp = cyclePos;
                    const uint32_t destVec = cl >= wl ? ((op.a + block * cl + cp) & 0x3FFu) : ((op.a + i) & 0x3FFu);
                    if (++cyclePos == wl)
                    {
                        cyclePos = 0u;
                        ++block;
                    }
                    if (destVec < top || destVec >= top + 0x200u)
                        continue;
                    const uint32_t keep = (op.b >> ((cp > 3u ? 3u : cp) * 4u)) & 0xFu, rel = destVec - top;
                    for (uint32_t w = 0; w < 4u; ++w)
                        if (((keep >> w) & 1u) == 0u)
                        {
                            std::memcpy(&blk[rel * 4u + w], vals + i * 16u + w * 4u, 4);
                            written[rel] |= static_cast<uint8_t>(1u << w);
                        }
                }
            }
            const uint32_t n = blk[0x15Cu * 4u] & 0xFFFFu;
            model = model && (written[0x15C] & 1u) != 0u && n >= 3u && n <= ps2x::model::kMaxVerts;
            // Each vertex's qwords 0-3 (position, normal, colour, coordinates) whole; its qwords 4 and 5 (the bone
            // weights and indices) whole for every vertex, or written for none: a mesh without bones (meshPlain).
            uint32_t boneWhole = 0u, boneNone = 0u;
            for (uint32_t k = 0; model && k < 6u * n; ++k)
            {
                const uint8_t wr = written[0x15Du + k];
                if (k % 6u < 4u)
                    model = wr == 0xFu;
                else
                {
                    boneWhole += wr == 0xFu ? 1u : 0u;
                    boneNone += wr == 0u ? 1u : 0u;
                }
            }
            model = model && (boneWhole == 2u * n || boneNone == 2u * n);
            if (model)
            {
                pk->meshPlain = boneNone == 2u * n; // (its words there are zero: blk)
                pk->mesh.reset(new uint32_t[n * ps2x::model::kVertexWords]);
                ps2x::model::meshWords(reinterpret_cast<const uint32_t (*)[4]>(blk.get()), n, pk->mesh.get());
                pk->meshHash = ps2x::model::meshHash(reinterpret_cast<const uint8_t *>(pk->mesh.get()), n * ps2x::model::kVertexWords * 4u);
                pk->meshTop = top;
                pk->meshN = n;
                // The two parts (ps2_memory.h): every unpack wholly inside or wholly outside the vertex area.
                const uint32_t a0 = top + kMeshAreaFirst, a1 = a0 + kMeshAreaQwords;
                std::vector<uint8_t> part[2] = {std::vector<uint8_t>(size), std::vector<uint8_t>(size)};
                size_t partSize[2] = {0u, 0u};
                bool split = true;
                for (at = 0u; split && at < size;)
                {
                    VifOp op;
                    std::memcpy(&op, ops + at, sizeof(VifOp));
                    size_t bytes = sizeof(VifOp);
                    int to = 0; // the rest
                    if (op.type == kOpUnpack)
                    {
                        bytes += static_cast<size_t>(op.n) * 16u;
                        const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
                        const uint32_t first = op.a, last = op.n == 0u ? op.a : (cl >= wl ? op.a + ((op.n - 1u) / wl) * cl + (op.n - 1u) % wl : op.a + op.n - 1u);
                        if (last >= 0x400u)
                            split = false;
                        else if (first >= a0 && last < a1)
                            to = 1;
                        else if (!(last < a0 || first >= a1))
                            split = false;
                        if (to == 1)
                        {
                            uint32_t cyclePos = 0u, block = 0u;
                            for (uint32_t i = 0; i < op.n; ++i)
                            {
                                const uint32_t cp = cyclePos;
                                const uint32_t rel = (cl >= wl ? op.a + block * cl + cp : op.a + i) - a0;
                                if (++cyclePos == wl)
                                {
                                    cyclePos = 0u;
                                    ++block;
                                }
                                const uint64_t wr = ~static_cast<uint64_t>((op.b >> ((cp > 3u ? 3u : cp) * 4u)) & 0xFu) & 0xFu;
                                pk->cover[rel >> 4] |= wr << ((rel & 15u) * 4u);
                            }
                        }
                    }
                    std::memcpy(part[to].data() + partSize[to], ops + at, bytes);
                    partSize[to] += bytes;
                    at += bytes;
                }
                if (split && partSize[1] != 0u)
                {
                    pk->opsHead.reset(new uint8_t[partSize[0]]);
                    std::memcpy(pk->opsHead.get(), part[0].data(), partSize[0]);
                    pk->opsHeadSize = static_cast<uint32_t>(partSize[0]);
                    pk->opsMesh.reset(new uint8_t[partSize[1]]);
                    std::memcpy(pk->opsMesh.get(), part[1].data(), partSize[1]);
                    pk->opsMeshSize = static_cast<uint32_t>(partSize[1]);
                    // (The two parts are all of it, and write different qwords: not kept a second time.)
                    static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
                    if (!s_verify)
                    {
                        pk->ops.reset();
                        pk->opsSize = 0u;
                    }
                }
            }
        }
    }
    pk->bytes = static_cast<uint32_t>(l.len + l.extra + sizeof(VifPacket) + pk->opsSize + pk->opsHeadSize + pk->opsMeshSize + pk->meshN * ps2x::model::kVertexWords * 4u);
    pk->usedChain = m_vifChain;
    m_vifPacketBytes += pk->bytes;
    ++m_vifPacketStats[pk->usable ? 1 : 2];
    l.key->variants.push_back(pk);
    if (l.version != 0u)
    {
        DmaBytes::Span sp{};
        sp.ea = l.ea;
        sp.len = l.len;
        sp.version = l.version;
        vifKnownNote(sp, pk);
    }
}

thread_local GsKeptPacket *t_gsKeptPacket = nullptr;

// The entry of this reference, or nullptr.
PS2Memory::VifKnown *PS2Memory::vifKnownAt(uint32_t ea, uint32_t len, uint64_t version)
{
    if (m_vifKnown.empty())
        return nullptr;
    const uint64_t h = ((static_cast<uint64_t>(ea) << 24) ^ len) * 0x9E3779B97F4A7C15ull;
    VifKnown *set = &m_vifKnown[static_cast<size_t>(h >> 51) * 2u]; // (13 bits: kVifKnownSets)
    for (uint32_t w = 0; w < 2u; ++w)
        if (set[w].ea == ea && set[w].len == len && set[w].version == version)
            return &set[w];
    return nullptr;
}

// The reference `sp` has turned out to be packet p.
void PS2Memory::vifKnownNote(const DmaBytes::Span &sp, const VifPacket *p)
{
    static const bool s_on = []()
    { const char *v = std::getenv("PS2X_MODEL_BY_REF"); return (!v || std::atoi(v) != 0) && !std::getenv("PS2X_VIF_PACKET_VERIFY") && !std::getenv("PS2X_VIF_VERIFY") && !std::getenv("PS2X_VIF_HASH_LOG"); }();
    if (!s_on || sp.version == 0u || !p->usable)
        return;
    if (VifKnown *k = vifKnownAt(sp.ea, sp.len, sp.version))
    {
        if (k->gif)
            return; // (the same bytes as a DIRECT's data)
        if (k->p[0] != p && k->p[1] != p)
            k->p[k->p[0] ? 1 : 0] = p;
        return;
    }
    vifKnownSlot(sp)->p[0] = p;
}

// The table's entry for the reference `sp`, taken anew (its packets still to be set).
PS2Memory::VifKnown *PS2Memory::vifKnownSlot(const DmaBytes::Span &sp)
{
    if (m_vifKnown.empty())
        m_vifKnown.resize(kVifKnownSets * 2u);
    const uint64_t h = ((static_cast<uint64_t>(sp.ea) << 24) ^ sp.len) * 0x9E3779B97F4A7C15ull;
    VifKnown *set = &m_vifKnown[static_cast<size_t>(h >> 51) * 2u];
    // (The same packet with older bytes first, then an empty one, then the one whose pages were copied longest ago.)
    VifKnown *to = nullptr;
    for (uint32_t w = 0; w < 2u; ++w)
        if (set[w].version != 0u && set[w].ea == sp.ea && set[w].len == sp.len)
            to = &set[w];
    if (!to)
        to = set[0].version <= set[1].version ? &set[0] : &set[1];
    const uint32_t misses = to->ea == sp.ea && to->len == sp.len ? to->misses : 0u;
    *to = VifKnown{};
    to->ea = sp.ea;
    to->len = sp.len;
    to->misses = misses;
    to->version = sp.version;
    return to;
}

// The kept image packet of a DIRECT's data `data`, all of the reference `sp`; nullptr: not one to keep.
GsKeptPacket *PS2Memory::gifKeptFor(const DmaBytes::Span &sp, const uint8_t *data)
{
    static const bool s_on = []()
    { const char *v = std::getenv("PS2X_TEX_BY_REF"); return (!v || std::atoi(v) != 0) && !std::getenv("PS2X_VIF_VERIFY") && !std::getenv("PS2X_VIF_HASH_LOG"); }();
    if (!s_on || sp.version == 0u || sp.len < 64u || (sp.len & 15u) != 0u)
        return nullptr;
    // One IMAGE tag whose data is all the rest (what the texture files' lists hold).
    uint64_t tag;
    std::memcpy(&tag, data, 8);
    if (((tag >> 58) & 3u) < 2u || (tag & 0x7FFFu) * 16u + 16u != sp.len)
        return nullptr;
    if (const VifKnown *k = vifKnownAt(sp.ea, sp.len, sp.version))
        return k->gif;
    GsKeptPacket *p = nullptr;
    std::vector<GsKeptPacket *> &vars = m_gifKept[(static_cast<uint64_t>(sp.ea) << 32) | sp.len];
    for (GsKeptPacket *v : vars)
        if (std::memcmp(v->data.get(), data, sp.len) == 0)
            p = v;
    if (!p)
    {
        if (vars.size() >= 8u) // (a texture the game draws into: not kept over and over)
            return nullptr;
        p = new GsKeptPacket;
        p->data.reset(new uint8_t[sp.len]);
        std::memcpy(p->data.get(), data, sp.len);
        p->size = sp.len;
        vars.push_back(p);
        m_gifKeptBytes += 2u * sp.len; // (its word changes are about as much again)
        ++m_gifKeptStats[2];
    }
    p->usedChain = m_vifChain;
    vifKnownSlot(sp)->gif = p;
    return p;
}

// A kept image packet as stage B's next op.
void PS2Memory::gifKeptEmit(GsKeptPacket *p, bool directHl)
{
    p->usedChain = m_vifChain;
    p->hold(); // (applyVifOps releases it)
    ++m_gifKeptStats[0];
    m_gifKeptStats[1] += p->size;
    VifOp op;
    op.type = kOpGif2Kept;
    op.flag = directHl ? 1u : 0u;
    op.n = p->size;
    op.ptr = reinterpret_cast<const uint8_t *>(p);
    emitVifOp(*m_vifOps, op);
}

// Over its share of memory (a transfer begins, nothing left out yet): the image packets not sent for a while and
// standing in no queue go.
void PS2Memory::gifKeptSweep()
{
    static const size_t s_cap = []()
    { const char *v = std::getenv("PS2X_TEX_KEPT_CAP_MB"); return static_cast<size_t>(v ? std::atol(v) : 96) << 20; }();
    static uint64_t s_last = 0;
    if (m_gifKeptBytes <= s_cap || m_vifChain < s_last + 120u)
        return;
    s_last = m_vifChain;
    std::fill(m_vifKnown.begin(), m_vifKnown.end(), VifKnown{}); // (known again at their next use)
    for (auto it = m_gifKept.begin(); it != m_gifKept.end();)
    {
        auto &vars = it->second;
        for (size_t i = 0; i < vars.size();)
        {
            GsKeptPacket *v = vars[i];
            if (v->usedChain + 600u < m_vifChain && v->uses.load(std::memory_order_acquire) == 0u)
            {
                m_gifKeptBytes -= 2u * v->size;
                delete v;
                vars[i] = vars.back();
                vars.pop_back();
            }
            else
                ++i;
        }
        it = vars.empty() ? m_gifKept.erase(it) : std::next(it);
    }
}

// The transfer's bytes in one piece for stage A to decode, without those of the packets it knows by their version
// (their spans become kSpanLeftOut). Sets m_vifSpans. A packet is left out only with bytes of the tags on both sides
// of it, so that its place in the copy is its own.
const uint8_t *PS2Memory::vifTransferBytes(const DmaBytes &d, DmaBytes &out, uint32_t &sizeBytes)
{
    const std::vector<DmaBytes::Ref> &refs = d.refs();
    const size_t n = d.spanCount();
    if (m_vifSpanBuf.size() < n)
        m_vifSpanBuf.resize(n + n / 2u);
    static const bool s_check = std::getenv("PS2X_MODEL_BY_REF_CHECK") != nullptr || std::getenv("PS2X_TEX_BY_REF_CHECK") != nullptr;
    uint32_t removed = 0u;
    gifKeptSweep();
    for (size_t i = 0; i < n; ++i)
    {
        DmaBytes::Span &t = m_vifSpanBuf[i];
        t = d.spans()[i];
        t.off -= removed;
        if (t.version == 0u)
            continue;
        const size_t r = static_cast<size_t>(t.ref);
        const size_t before = r == 0u ? 0u : refs[r - 1u].at, after = r + 1u < refs.size() ? refs[r + 1u].at : d.ownedSize();
        if (refs[r].at <= before || after < refs[r].at + 4u)
            continue;
        const VifKnown *k = vifKnownAt(t.ea, t.len, t.version);
        if (!k || k->misses > 4u)
            continue;
        if (s_check)
        {
            static uint64_t s_n = 0, s_bad = 0;
            if (std::memcmp(refs[r].src, k->gif ? k->gif->data.get() : k->p[0]->src.get(), t.len) != 0 && s_bad++ < 20u)
                std::fprintf(stderr, "[model by ref] MISMATCH ea=0x%x len=%u version=%llu\n", t.ea, t.len, (unsigned long long)t.version);
            if ((++s_n % 500000u) == 0u)
                std::fprintf(stderr, "[model by ref] checked=%llu mismatches=%llu\n", (unsigned long long)s_n, (unsigned long long)s_bad);
        }
        t.kind = DmaBytes::kSpanLeftOut;
        t.src = refs[r].src;
        // (its packets stay while this transfer is decoded: vifPacketSweep)
        for (const VifPacket *p : k->p)
            if (p)
                const_cast<VifPacket *>(p)->usedChain = m_vifChain;
        removed += t.len;
        if (k->gif)
            k->gif->usedChain = m_vifChain;
        m_vifLefts.push_back(VifLeft{static_cast<uint32_t>(i), {k->p[0], k->p[1]}, k->gif});
        ++m_vifLeftStats[0];
        m_vifLeftStats[1] += t.len;
    }
    out.clear();
    out.reserve(d.size() - removed);
    size_t own = 0u, left = 0u;
    for (size_t r = 0; r < refs.size(); ++r)
    {
        if (left < m_vifLefts.size() && d.spans()[m_vifLefts[left].span].ref == r)
        {
            ++left;
            continue;
        }
        if (refs[r].at > own)
            out.append(d.data() + own, refs[r].at - own);
        own = refs[r].at;
        out.append(refs[r].src, refs[r].len);
    }
    if (d.ownedSize() > own)
        out.append(d.data() + own, d.ownedSize() - own);
    sizeBytes = static_cast<uint32_t>(out.size());
    m_vifTransferLast = out.size();
    if (!m_vifLefts.empty())
        m_vifLeftOff = m_vifSpanBuf[m_vifLefts[0].span].off;
    return out.data();
}

void PS2Memory::vifEmitCached(const VifPacket *hit)
{
    // The next packet's address into the op before it: stage B fetches its lines while it works on this one.
    if (m_vifLastCached != ~size_t(0))
    {
        const uint64_t at = reinterpret_cast<uintptr_t>(hit);
        std::memcpy(const_cast<uint8_t *>(m_vifOps->data()) + m_vifLastCached + offsetof(VifOp, b), &at, 8);
    }
    m_vifLastCached = m_vifOps->size();
    VifOp op;
    op.type = kOpCached;
    op.ptr = reinterpret_cast<const uint8_t *>(hit);
    op.n = hit->opsMesh ? hit->opsHeadSize : 0u;
    uint8_t *head = emitVifOp(*m_vifOps, op, op.n);
    if (op.n != 0u)
        std::memcpy(head, hit->opsHead.get(), op.n);
    const uint32_t mask = vif1_regs.mask, cycle = vif1_regs.cycle;
    vif1_regs = hit->after;
    if (!hit->setMask)
        vif1_regs.mask = mask;
    if (!hit->setCycle)
        vif1_regs.cycle = cycle;
}

// Decoding has come, at a command, to a packet that was left out. True: its ops are made. False: its bytes are needed
// in the transfer (vifBringBack).
bool PS2Memory::vifLeftOut(const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    const VifLeft known = m_vifLefts[m_vifLeftAt];
    const size_t at = known.span;
    const DmaBytes::Span sp = m_vifSpanBuf[at];
    uint32_t word = 0u;
    const uint32_t extra = std::min<uint32_t>(4u, sizeBytes - pos);
    std::memcpy(&word, data + pos, extra);
    auto next = [&]()
    {
        m_vifSpanAt = at + 1u;
        ++m_vifLeftAt;
        m_vifLeftOff = m_vifLeftAt < m_vifLefts.size() ? m_vifSpanBuf[m_vifLefts[m_vifLeftAt].span].off : 0xFFFFFFFFu;
    };
    bool whole = false; // a packet of these bytes whose commands had the lengths they have now
    for (const VifPacket *v : known.p)
    {
        if (!v)
            continue;
        if (v->extra == extra && v->extraWord == word && v->align == (pos & 15u) && vifRegsMatch(v->before, vif1_regs, v->needMask, v->needCycle))
        {
            ++m_vifPacketStats[0];
            m_vifPacketStats[3] += sp.len;
            const_cast<VifPacket *>(v)->usedSeq = m_vuPushed + 1u;
            const_cast<VifPacket *>(v)->usedChain = m_vifChain;
            vifEmitCached(v);
            next();
            return true;
        }
        whole = whole || !v->needCycle || v->before.cycle == vif1_regs.cycle;
    }
    if (!whole)
        return false;
    // Known bytes in another state of the registers (the game's other buffer): this packet alone is decoded, or found
    // by its bytes, as it would be in its place in the transfer.
    ++m_vifLeftStats[2];
    const uint32_t pad = pos & 15u;
    if (m_vifOnePacket.size() < pad + sp.len + 4u)
        m_vifOnePacket.resize(pad + sp.len + 4u);
    std::memcpy(m_vifOnePacket.data() + pad, sp.src, sp.len);
    std::memcpy(m_vifOnePacket.data() + pad + sp.len, &word, 4);
    DmaBytes::Span one = sp;
    one.off = pad;
    one.kind = 0u;
    const DmaBytes::Span *const spans = m_vifSpans;
    const size_t count = m_vifSpanCount;
    const uint64_t chain = m_vifChain;
    m_vifSpans = &one;
    m_vifSpanCount = 1u;
    m_vifSpanAt = 0u;
    m_vifLeftOff = 0xFFFFFFFFu;
    const uint32_t itemOff = m_vifItemOff;
    m_vifItemOff = 0xFFFFFFFFu;
    m_vifLimit = pad + sp.len;
    m_vifStart = pad;
    processVIF1Data(m_vifOnePacket.data(), pad + sp.len + extra);
    m_vifItemOff = itemOff;
    m_vifLimit = 0xFFFFFFFFu;
    m_vifStart = 0u;
    m_vifSpans = spans;
    m_vifSpanCount = count;
    m_vifChain = chain;
    next();
    return true;
}

// The next packet left out goes back into the bytes being decoded (from where decoding stands).
void PS2Memory::vifBringBack(const uint8_t *&data, uint32_t &sizeBytes, uint32_t &pos)
{
    const size_t at = m_vifLefts[m_vifLeftAt].span;
    DmaBytes::Span &l = m_vifSpanBuf[at];
    if (VifKnown *k = vifKnownAt(l.ea, l.len, l.version); k && k->misses < 255u)
        k->misses = k->misses + 1u;
    ++m_vifLeftStats[3];
    const uint32_t base = std::min(pos, m_vifLearn.active ? m_vifLearn.end - m_vifLearn.len : pos) & ~15u;
    DmaBytes b = m_dmaBuffers.acquire(sizeBytes - base + l.len);
    b.append(data + base, l.off - base);
    b.append(l.src, l.len);
    b.append(data + l.off, sizeBytes - l.off);
    for (size_t i = m_vifSpanAt; i < m_vifSpanCount; ++i)
        m_vifSpanBuf[i].off = m_vifSpanBuf[i].off - base + (i > at ? l.len : 0u);
    l.kind = 0u;
    if (m_vifLearn.active)
        m_vifLearn.end -= base;
    pos -= base;
    sizeBytes = static_cast<uint32_t>(b.size());
    data = b.data();
    m_vifFlats->push_back(std::move(b)); // (the ops may point into it)
    ++m_vifLeftAt;
    m_vifLeftOff = m_vifLeftAt < m_vifLefts.size() ? m_vifSpanBuf[m_vifLefts[m_vifLeftAt].span].off : 0xFFFFFFFFu;
    if (m_vifItemOff != 0xFFFFFFFFu)
        m_vifItemOff = m_vifItemSpans[m_vifItemSpan].off;
}

void PS2Memory::vifStageFlush()
{
    m_vifLastCached = ~size_t(0);
    m_vifStageDirect.fetch_add(1, std::memory_order_relaxed);
    ++m_vifOpsGen;
    if (m_vifOps && !m_vifOps->empty())
    {
        StagedJob piece;
        piece.staged = true;
        piece.final = false;
        piece.fbrst = m_vifStageFbrst;
        piece.ops = std::move(*m_vifOps);
        *m_vifOps = takeOpsBuffer();
        vifStagePush(std::move(piece));
    }
    // Stage B idle with everything before this point run: VU1 memory is A's until the next push.
    for (int i = 0; i < 4000 && m_vuRun.load(std::memory_order_acquire) < m_vuPushed; ++i)
        _mm_pause();
    if (m_vuRun.load(std::memory_order_acquire) < m_vuPushed)
    {
        std::unique_lock<std::mutex> lock(m_vuMutex);
        m_vuIdle.wait(lock, [&]
                      { return m_vuRun.load(std::memory_order_acquire) >= m_vuPushed; });
    }
    vu1MeshNeeded(7); // (stage A writes VU1 memory itself now; B is idle and the wait above synced with it)
}

void PS2Memory::vifStageJob(FeedJob &&job)
{
    StagedJob st;
    st.fbrst = job.fbrst;
    // Frame interpolation's shadow work follows the feed's order step by step: such jobs run on B as before.
    st.staged = !legendia_shadow::active();
    if (st.staged)
    {
        st.ops = takeOpsBuffer();
        m_vifOps = &st.ops;
        m_vifLastCached = ~size_t(0);
        m_vifStageFbrst = job.fbrst;
        for (const FeedSegment &seg : job.segments)
        {
            if (seg.kind == 0u)
            {
                VifOp op;
                op.type = kOpPath3;
                op.ptr = seg.data.data();
                op.n = static_cast<uint32_t>(seg.data.size());
                emitVifOp(*m_vifOps, op);
                continue;
            }
            const uint8_t *bytes = seg.data.data();
            uint32_t sizeBytes = static_cast<uint32_t>(seg.data.size());
            static const bool s_packetCache = []() { const char *v = std::getenv("PS2X_VIF_PACKET_CACHE"); return !v || std::atoi(v) != 0; }();
            m_vifSpans = s_packetCache && seg.data.spanCount() != 0u ? seg.data.spans() : nullptr;
            m_vifSpanCount = seg.data.spanCount();
            m_vifSpanAt = 0;
            m_vifLefts.clear();
            m_vifLeftAt = 0;
            m_vifLeftOff = 0xFFFFFFFFu;
            m_vifFlats = &st.flats;
            if (seg.data.hasRefs())
            {
                DmaBytes whole = m_dmaBuffers.acquire(m_vifTransferLast);
                if (m_vifSpans && m_vif1PendingPath2ImageQwc == 0u)
                {
                    bytes = vifTransferBytes(seg.data, whole, sizeBytes);
                    m_vifSpans = m_vifSpanBuf.data();
                }
                else
                    bytes = seg.data.flat(whole);
                st.flats.push_back(std::move(whole)); // (the ops point into it)
            }
            const bool mirrorRead = !m_vifLefts.empty() || seg.data.modelItems() != 0u;
            if (!mirrorRead)
                dmaMirrorDone(seg.data); // put together: the mirror's pages are free again
            m_vifItemSpans = seg.data.modelItems() == 0u ? nullptr : seg.data.hasRefs() && bytes != nullptr && m_vifSpans == m_vifSpanBuf.data() ? m_vifSpanBuf.data() : seg.data.spans();
            m_vifItemSpanCount = seg.data.spanCount();
            vifNextItem(0u);
            processVIF1Data(bytes, sizeBytes);
            m_vifSpans = nullptr;
            m_vifItemSpans = nullptr;
            m_vifItemOff = 0xFFFFFFFFu;
            m_vifFlats = nullptr;
            if (mirrorRead)
                dmaMirrorDone(seg.data); // (a packet left out may have been read there until now)
        }
        m_vifOps = nullptr;
    }
    st.job = std::move(job);
    vifStagePush(std::move(st));
}

// An UNPACK op's values into VU1 memory at vu (or a block image: ps2_model_items.cpp).
void PS2Memory::storeUnpack(uint8_t *vu, const VifOp &op, const uint8_t *vals, uint32_t prefetch)
{
    const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
    const bool clGeWl = cl >= wl;
    const uint32_t vuAddr = op.a;
    uint32_t cyclePos = 0u, block = 0u;
    if (op.b == 0u)
    {
        for (uint32_t i = 0; i < op.n; ++i)
        {
            const uint32_t destVec = clGeWl ? ((vuAddr + block * cl + cyclePos) & 0x3FFu) : ((vuAddr + i) & 0x3FFu);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                ++block;
            }
            if (prefetch && (i & 3u) == 0u)
                _mm_prefetch(reinterpret_cast<const char *>(vals + i * 16u + prefetch), _MM_HINT_T0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + destVec * 16u),
                             _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u)));
        }
    }
    else
    {
        // Write-protected fields keep VU1 memory's value.
        __m128i keep[4];
        for (uint32_t mc = 0; mc < 4u; ++mc)
        {
            const uint32_t k = (op.b >> (mc * 4u)) & 0xFu;
            keep[mc] = _mm_setr_epi32((k & 1u) ? -1 : 0, (k & 2u) ? -1 : 0, (k & 4u) ? -1 : 0, (k & 8u) ? -1 : 0);
        }
        for (uint32_t i = 0; i < op.n; ++i)
        {
            const uint32_t cp = cyclePos;
            const uint32_t destVec = clGeWl ? ((vuAddr + block * cl + cp) & 0x3FFu) : ((vuAddr + i) & 0x3FFu);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                ++block;
            }
            if (prefetch && (i & 3u) == 0u)
                _mm_prefetch(reinterpret_cast<const char *>(vals + i * 16u + prefetch), _MM_HINT_T0);
            __m128i *dst = reinterpret_cast<__m128i *>(vu + destVec * 16u);
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u));
            _mm_storeu_si128(dst, _mm_blendv_epi8(v, _mm_loadu_si128(dst), keep[cp > 3u ? 3u : cp]));
        }
    }
}

void PS2Memory::applyVifOps(const uint8_t *ops, size_t size)
{
    size_t at = 0u;
    while (at < size)
    {
        VifOp op;
        std::memcpy(&op, ops + at, sizeof(VifOp));
        at += sizeof(VifOp);
        switch (op.type)
        {
        case kOpUnpack:
        {
            const uint8_t *vals = ops + at;
            at += static_cast<size_t>(op.n) * 16u;
            uint8_t *const vu = m_vu1Data;
            // The values were written on stage A's core: fetch them ahead (the lines come from its cache).
            static const uint32_t s_pf = std::getenv("PS2X_VIF_APPLY_PF") ? static_cast<uint32_t>(std::atoi(std::getenv("PS2X_VIF_APPLY_PF"))) : 4096u; // 0: off
            const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
            const bool clGeWl = cl >= wl;
            const uint32_t vuAddr = op.a;
            if (op.n != 0u && !m_vu1MeshWriting) // (the GPU model path: a block whose program was not run may depend on these qwords)
            {
                const uint32_t span = clGeWl && wl != 0u ? ((op.n - 1u) / wl) * cl + wl : op.n;
                if (m_vu1MeshHeldCount != 0u || m_vu1MeshPending)
                    vu1MeshUnpackGuard(vuAddr, vuAddr + span - 1u);
                vu1WatchWrite(vuAddr, span);
            }
            storeUnpack(vu, op, vals, s_pf);
            break;
        }
        case kOpPath3:
            submitGifPacket(GifPathId::Path3, op.ptr, op.n, false);
            break;
        case kOpMpg:
            vu1WatchAll();
            std::memcpy(m_vu1Code + op.b, op.ptr, op.n);
            markVU1CodeModified();
            break;
        case kOpMscal:
            if (m_vu1MscalCallback)
                m_vu1MscalCallback(op.b, op.c, op.n);
            break;
        case kOpMscnt:
            if (m_vu1MscntCallback)
                m_vu1MscntCallback(op.c, op.n);
            break;
        case kOpGif2:
            submitGifPacket(GifPathId::Path2, op.ptr, op.n, true, op.flag != 0u);
            break;
        case kOpGif2Kept:
        {
            GsKeptPacket *const kept = reinterpret_cast<GsKeptPacket *>(const_cast<uint8_t *>(op.ptr));
            {
                const GsKeptScope scope(kept);
                submitGifPacket(GifPathId::Path2, kept->data.get(), kept->size, true, op.flag != 0u);
            }
            kept->release();
            break;
        }
        case kOpGif2Inline:
            submitGifPacket(GifPathId::Path2, ops + at, op.n, true, op.flag != 0u);
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            break;
        case kOpCached:
        {
            const VifPacket *pk = reinterpret_cast<const VifPacket *>(op.ptr);
            const uint8_t *const head = ops + at;
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            if (const uint64_t next = op.b | (static_cast<uint64_t>(op.c) << 32))
            {
                const char *p = reinterpret_cast<const char *>(static_cast<uintptr_t>(next));
                _mm_prefetch(p + offsetof(VifPacket, ops), _MM_HINT_T0);
                _mm_prefetch(p + offsetof(VifPacket, ops) + 64, _MM_HINT_T0);
                _mm_prefetch(p + offsetof(VifPacket, ops) + 128, _MM_HINT_T0);
            }
            const VifPacket *outer = m_vu1Packet;
            m_vu1Packet = pk;
            // Step D, second part: a model block's mesh is not written; it is held until something needs it
            // (the block's program, when it is not skipped after all, is the first that may: Vu1Compiled::run).
            // PS2X_VIF_MESH_DEFER=0: written as before. Not with PS2X_VIF_PACKET_VERIFY (it reads the block).
            extern std::atomic<uint32_t> g_legendiaModelPath;
            static const bool s_defer = []() { const char *v = std::getenv("PS2X_VIF_MESH_DEFER"); return !v || std::atoi(v) != 0; }() &&
                                        !std::getenv("PS2X_VIF_PACKET_VERIFY") && std::getenv("PS2X_PC_MODEL_SKIP") != nullptr &&
                                        std::atoi(std::getenv("PS2X_PC_MODEL_SKIP")) != 0;
            if (s_defer && pk->opsMesh && !m_vu1MeshWriting && g_legendiaModelPath.load(std::memory_order_relaxed) != 0u)
            {
                m_vu1MeshPending = pk;
                applyVifOps(head, op.n);
                if (m_vu1MeshPending == pk) // (nothing asked for it, and no skip took it: written now, as before)
                {
                    m_vu1MeshPending = nullptr;
                    ++m_vu1MeshStats[9];
                    vu1MeshWriteOne(pk);
                }
            }
            else if (pk->opsSize != 0u)
                applyVifOps(pk->ops.get(), pk->opsSize);
            else
            {
                applyVifOps(pk->opsMesh.get(), pk->opsMeshSize);
                applyVifOps(head, op.n);
            }
            m_vu1Packet = outer;
            break;
        }
        case kOpModelHead:
        {
            // A model block's head into the block: the six constants at 0x1ED, the packet offsets at 0x1F3
            // (bytes as integers), the patch list's end mark (its value in all four lanes).
            const uint8_t *vals = ops + at;
            at += 104u;
            uint8_t *const vu = m_vu1Data;
            const uint32_t first = (op.a + 0x1EDu) & 0x3FFu, mark = op.c & 0x3FFu;
            if (!m_vu1MeshWriting)
            {
                if (m_vu1MeshHeldCount != 0u || m_vu1MeshPending)
                {
                    vu1MeshUnpackGuard(first, first + 5u);
                    vu1MeshUnpackGuard((first + 6u) & 0x3FFu, (first + 6u) & 0x3FFu);
                    vu1MeshUnpackGuard(mark, mark);
                }
                vu1WatchWrite(first, 6u);
                vu1WatchWrite((first + 6u) & 0x3FFu, 1u);
                vu1WatchWrite(mark, 1u);
            }
            for (uint32_t i = 0; i < 6u; ++i)
                _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + ((first + i) & 0x3FFu) * 16u),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + ((first + 6u) & 0x3FFu) * 16u),
                             _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(op.b))));
            uint32_t value;
            std::memcpy(&value, vals + 96u, 4);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + mark * 16u), _mm_set1_epi32(static_cast<int>(value)));
            break;
        }
        case kOpModelTemplate:
            m_vu1ModelCallback(false, ops + at, op.n);
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            break;
        case kOpModelStrips:
            m_vu1ModelCallback(true, ops + at, op.n);
            at += static_cast<size_t>(op.n) * sizeof(ps2x::model::ItemStrip);
            break;
        case kOpMaskPath3:
        {
            const bool wasMasked = m_path3Masked;
            m_path3Masked = op.flag != 0u;
            if (wasMasked && !m_path3Masked)
                flushMaskedPath3Packets();
            break;
        }
        default:
            std::fprintf(stderr, "[vif stage] bad op %u\n", static_cast<unsigned>(op.type));
            return;
        }
    }
}

void PS2Memory::runStagedJob(StagedJob &st)
{
    if (!st.staged)
    {
        vu1MeshNeeded(5);
        runFeedJob(st.job);
        return;
    }
    m_feedJobFbrst = st.fbrst;
    applyVifOps(st.ops.data(), st.ops.size());
    if (!st.final)
        return;
    if (st.job.drain && m_gifArbiter)
        m_gifArbiter->drain();
    if (st.job.fn)
        st.job.fn();
}

void PS2Memory::vuThreadMain()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia VU1/feed");
    }
    // The same floating-point mode as the EE game thread (round toward zero, denormals flushed/treated as zero).
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    std::fesetround(FE_TOWARDZERO);
    for (;;)
    {
        StagedJob st;
        {
            std::unique_lock<std::mutex> lock(m_vuMutex);
            m_vuWake.wait(lock, [this]
                          { return m_vuStop || !m_vuQueue.empty(); });
            if (m_vuQueue.empty())
                return;
            st = std::move(m_vuQueue.front());
            m_vuQueue.pop_front();
        }
        const auto busy0 = std::chrono::steady_clock::now();
        runStagedJob(st);
        m_feedBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busy0).count()),
                               std::memory_order_relaxed);
        if (st.final)
        {
            {
                std::lock_guard<std::mutex> lock(m_feedMutex);
                m_feedDone.fetch_add(1, std::memory_order_release);
            }
            m_feedIdle.notify_all();
        }
        for (FeedSegment &seg : st.job.segments)
            m_dmaBuffers.release(std::move(seg.data));
        for (DmaBytes &f : st.flats)
            m_dmaBuffers.release(std::move(f));
        {
            std::lock_guard<std::mutex> lock(m_vuMutex);
            if (st.staged && m_opsFree.size() < 16u)
                m_opsFree.push_back(std::move(st.ops));
            m_vuRun.fetch_add(1, std::memory_order_release);
        }
        m_vuIdle.notify_all();
    }
}

void PS2Memory::syncFeed(FeedSync reason)
{
    if (!m_feedEnabled || onFeedThread())
        return;
    m_feedSyncCount[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    waitFeedDone(m_feedQueued.load(std::memory_order_relaxed));
}

void PS2Memory::checkFeedOwner(const char *what)
{
    if (!m_feedEnabled || onFeedThread())
        return;
    if (m_feedDone.load(std::memory_order_acquire) >= m_feedQueued.load(std::memory_order_relaxed))
        return;
    const uint64_t n = m_feedOwnerViolations.fetch_add(1, std::memory_order_relaxed);
    if (n < 8)
        std::fprintf(stderr, "[feed] VIOLATION: %s on the EE thread while feed jobs are queued\n", what);
}

std::string PS2Memory::feedStatsLine()
{
    static const char *names[] = {"gsreg", "vu1mem", "vifgifreg", "gs", "vsync", "gifsubmit", "sync"};
    std::string out = "jobs=" + std::to_string(m_feedSyncJobs.exchange(0));
    for (size_t i = 0; i < static_cast<size_t>(FeedSync::Count); ++i)
        out += std::string(" ") + names[i] + "=" + std::to_string(m_feedSyncCount[i].exchange(0));
    out += " waited=" + std::to_string(m_feedSyncWaited.exchange(0));
    out += " waitMs=" + std::to_string(m_feedSyncWaitNs.exchange(0) / 1000000ull);
    out += " busyMs=" + std::to_string(m_feedBusyNs.exchange(0) / 1000000ull);
    if (m_vifStageEnabled)
    {
        out += " vifBusyMs=" + std::to_string(m_vifStageBusyNs.exchange(0) / 1000000ull);
        out += " vifDirect=" + std::to_string(m_vifStageDirect.exchange(0));
    }
    out += " violations=" + std::to_string(m_feedOwnerViolations.load());
    return out;
}

