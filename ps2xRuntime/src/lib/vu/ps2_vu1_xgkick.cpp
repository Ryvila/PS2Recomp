// [legendia] VU1Interpreter: XGKICK. The PATH1 transfer started, advanced with the cycles and finished (the packet
// to the GIF arbiter). Moved out of ps2_vu1_core.cpp unchanged.
#include "ps2_vu1_internal.h"

void VU1Interpreter::progressXgkickCycles(uint32_t n)
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    // One credit per cycle and a qword per two credits: after the packet ends, the leftover credit is never read
    // (startXgkick sets it again), so n cycles at once copy what n single steps copy.
    // VU1 data memory is 16 kB: positions wrap with a mask.
    m_xgkick.cycleCredit += n;
    while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
    {
        // [legendia] Inside a GIFtag's data: every qword the credit pays for, up to the tag's end, in one copy (the
        // same bytes the qword-by-qword loop below copies, as VU memory does not change during this call).
        if (m_xgkick.currentTagEnd != 0u && m_xgkick.copiedBytes + 16u < m_xgkick.currentTagEnd)
        {
            uint32_t q = std::min(m_xgkick.cycleCredit / 2u, (m_xgkick.currentTagEnd - m_xgkick.copiedBytes) / 16u - 1u);
            q = std::min(q, (XgkickPipeline::kBufferSize - m_xgkick.copiedBytes) / 16u);
            uint32_t done = 0u;
            while (done < q)
            {
                const uint32_t src = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) & (m_activeVuDataSize - 1u);
                const uint32_t run = std::min(q - done, (m_activeVuDataSize - src) / 16u);
                if (run == 0u)
                    break; // a qword across the end of VU memory: the loop below copies it byte by byte
                vu1DepsRead(src, run * 16u);
                std::memcpy(m_xgkick.packet.data() + m_xgkick.copiedBytes, m_activeVuData + src, run * 16u);
                m_xgkick.copiedBytes += run * 16u;
                m_xgkick.cycleCredit -= run * 2u;
                done += run;
            }
            if (m_xgkick.cycleCredit < 2u)
                break;
        }
        m_xgkick.cycleCredit -= 2u;
        if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const uint32_t qwordOffset = m_xgkick.copiedBytes;
        const uint32_t sourceStart = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) & (m_activeVuDataSize - 1u);
        if (sourceStart + 16u <= m_activeVuDataSize) // [legendia] one 16-byte copy unless the qword wraps
        {
            vu1DepsRead(sourceStart, 16u);
            std::memcpy(m_xgkick.packet.data() + m_xgkick.copiedBytes, m_activeVuData + sourceStart, 16u);
        }
        else
        {
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) & (m_activeVuDataSize - 1u);
                vu1DepsRead(source & ~15u, 16u);
                m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
            }
        }
        m_xgkick.copiedBytes += 16u;

        if (m_xgkick.currentTagEnd == 0u)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u || format == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                reportReservedInstruction(false, 0xFFFFFFF8u);
                m_xgkick.active = false;
                return;
            }

            if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

uint32_t VU1Interpreter::finishXgkickNow()
{
    if (!m_xgkick.active)
        return 0u;
    if (!m_activeVuData || m_activeVuDataSize == 0u)
    {
        // progressXgkick does nothing here: the loop would never end. Keep the old behaviour (one step).
        return 1u;
    }
    // A qword (or a failed attempt that ends it) takes two credits; the loop's k-th step has credit c0 + k.
    const uint32_t c0 = m_xgkick.cycleCredit;
    constexpr uint32_t kHuge = 1u << 30;
    m_xgkick.cycleCredit = c0 + kHuge;
    progressXgkickCycles(0u);
    const uint32_t qwords = (c0 + kHuge - m_xgkick.cycleCredit) / 2u;
    m_xgkick.cycleCredit = 0u;
    if (m_xgkick.active)
        return 1u; // cannot happen: the packet ends within the buffer
    const uint32_t need = 2u * qwords;
    return need > c0 ? need - c0 : 1u;
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    {
        // [legendia] PS2X_VU1_TRACE: fold every XGKICK packet into a running hash (see ps2_runtime_setup.cpp).
        // Only PS2X_VU1_VERIFY and PS2X_VU1_TRACE read the hash; hashing every packet byte by byte cost ~3 % of
        // the EE thread in the 3D scenes.
        static const bool s_hashKicks = std::getenv("PS2X_VU1_VERIFY") != nullptr || std::getenv("PS2X_VU1_TRACE") != nullptr;
        if (s_hashKicks)
        {
            extern uint64_t g_legendiaVu1KickHash;
            uint64_t h = g_legendiaVu1KickHash ^ (0x9E3779B97F4A7C15ull * (m_xgkick.totalBytes + 1u));
            for (uint32_t i = 0; i < m_xgkick.totalBytes; ++i)
                h = (h ^ m_xgkick.packet[i]) * 1099511628211ull;
            g_legendiaVu1KickHash = h;
        }
        extern bool g_legendiaVu1SuppressKick;
        if (g_legendiaVu1SuppressKick)
        {
            m_xgkick.active = false; // lockstep candidate run: hashed, not sent to the GS
            return;
        }
    }
    // [legendia] Frame interpolation: the shadow VU1 (its own thread) sends straight to the GS frontend, which passes
    // shadow packets to the shadow GS only; the GIF arbiter belongs to the feed thread.
    bool asModel = false;
    if (m_xgkick.model && m_activeMemory && legendia_interp::target() != legendia_interp::Target::Shadow)
    {
        // [legendia] The GPU model path: the block's command in the packet's place.
        if (modelSlot(m_modelKick.data()))
        {
            modelSend(m_modelKick.data(), m_xgkick.packet.data(), m_xgkick.totalBytes);
            asModel = true;
        }
        else
            g_legendiaModelStats[5].fetch_add(1u, std::memory_order_relaxed);
    }
    modelLog(m_unit == Unit::VU1);
    if (asModel)
        ;
    else if (legendia_interp::target() == legendia_interp::Target::Shadow)
    {
        extern void legendiaShadowRawPacket(const uint8_t *data, uint32_t sizeBytes);
        legendiaShadowRawPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    }
    else if (m_activeMemory)
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.totalBytes);
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
    {
        // [legendia] debug: when PS2X_GIF_FINDZ flagged this packet, dump VU1 data memory, registers and code.
        extern int g_legendiaFindzHits;
        static int s_dumped = 0;
        if (g_legendiaFindzHits > s_dumped && s_dumped < 4 && m_activeVuData)
        {
            ++s_dumped;
            extern uint32_t g_legendiaVu1ProgStart;
            char name[64];
            std::snprintf(name, sizeof(name), "vu1hit_%d.bin", s_dumped);
            if (FILE *f = std::fopen(name, "wb"))
            {
                const uint32_t hdr[4] = {g_legendiaVu1ProgStart, m_state.pc, m_activeVuDataSize, static_cast<uint32_t>(sizeof(m_state))};
                std::fwrite(hdr, sizeof(hdr), 1, f);
                std::fwrite(&m_state, sizeof(m_state), 1, f);
                std::fwrite(m_activeVuData, m_activeVuDataSize, 1, f);
                if (m_cachedVuCode)
                    std::fwrite(m_cachedVuCode, 16384, 1, f);
                std::fclose(f);
            }
            std::fprintf(stderr, "[vu1:hit] dumped %s prog=0x%x pc=0x%x\n", name, g_legendiaVu1ProgStart, m_state.pc);
        }
    }
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    {
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        extern uint32_t g_legendiaVu1ProgStart;
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 XGKICK prog", g_legendiaVu1ProgStart); // [legendia] debug stats
    }
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    resetXgkickFields(m_xgkick); // [legendia] was m_xgkick = {}
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
    // [legendia] The GPU model path: the model program's kick of the block its command was built from.
    if (m_modelCmdBytes != 0u)
    {
        if (sourceAddress == m_modelCmdAddress && m_modelSkip.active && !m_modelSkip.kickSent)
        {
            // The block's program was not run (modelSkipBlock): there is no packet in VU memory to transfer. The
            // command goes out now, where the packet would have started.
            modelSend(m_modelCmd.data(), nullptr, 0u);
            m_modelSkip.kickSent = true;
            m_modelCmdBytes = 0u;
            m_modelHeld = false;
            m_modelSlotSet = false;
            m_xgkick.active = false;
            return;
        }
        if (sourceAddress == m_modelCmdAddress)
        {
            m_modelKick.swap(m_modelCmd);
            m_modelKickBytes = m_modelCmdBytes;
            m_xgkick.model = true;
            m_modelCmdBytes = 0u;
            m_modelHeld = false;
        }
        else
        {
            g_legendiaModelStats[4].fetch_add(1u, std::memory_order_relaxed);
            modelDrop();
        }
        modelWatch();
    }
}
