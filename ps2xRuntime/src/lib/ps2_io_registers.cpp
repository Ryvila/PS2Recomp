// [legendia] PS2Memory: the EE's I/O registers. A write is where a DMA channel starts, so writeIORegister holds the
// general DMA chain walk (every channel, the scratchpad, interrupts, stalls); the VIF1 chain's plain tags go through
// ps2_vif1_chain.cpp first. Moved out of ps2_memory.cpp unchanged.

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
#include "ps2_memory_internal.h"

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
