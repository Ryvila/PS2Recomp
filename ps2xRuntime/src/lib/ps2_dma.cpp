// [legendia] PS2Memory: the DMA controller around the chain walk: transfers to and from the scratchpad, the stall
// address, the IPU's channels, a channel's end and its interrupt cause, and the pending GIF and VIF1 transfers handed
// on (processPendingTransfers: to the feed thread as one job, or run here). Moved out of ps2_memory.cpp unchanged.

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
