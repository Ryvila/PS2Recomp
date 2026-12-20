// [legendia] GS (the frontend) is written in several files:
//   gs_frontend.cpp          made and reset, a GIF packet decoded: the registers, the vertex queue and the kick, image
//                            uploads, the draw state and the batch (the hot path, kept in one file) (this file)
//   gs_frontend_model.cpp    the GPU model path: model commands, groups, meshes, materials
//   gs_frontend_text.cpp     a text item's letters
//   gs_frontend_display.cpp  the display snapshot, the debug history, the frame latched for the host
//   gs_frontend_dump.cpp     the GS dump, the raw stream's hash
//   gs_frontend_internal.h   what they share
#include "gs_frontend_internal.h"

GS::GS()
    : m_backend(std::make_unique<GSCpuBackend>())
{
    reset();
}

void GS::init(uint8_t *vram, uint32_t vramSize, GSRegisters *privRegs)
{
    m_localMemoryStorage = vram;
    m_localMemorySize = vramSize;
    m_privRegs = privRegs;
    if (!m_backend)
        m_backend = std::make_unique<GSCpuBackend>();
    m_backend->Initialize(vram, vramSize);
    reset();
}

// [legendia] A distinct range of draw-state generations per GS instance (GS::m_drawStateGen).
uint64_t legendiaGsDrawStateGenBase()
{
    static std::atomic<uint64_t> s_instances{0};
    return ((s_instances.fetch_add(1, std::memory_order_relaxed) + 1u) << 48) | 1u;
}

void GS::reset()
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    settleMaterials();
    ++m_drawStateGen;
    std::memset(m_ctx, 0, sizeof(m_ctx));
    m_prim = {};
    m_primRegister = {};
    m_prmodeRegister = {};
    m_curRgba = 0x80808080u;
    m_curQ = 1.0f;
    m_curSt = 0u;
    m_curUv = 0u;
    m_curFog = 0;
    m_fogR = 0;
    m_fogG = 0;
    m_fogB = 0;
    m_prmodecont = true;
    m_pabe = false;
    m_scanmsk = 0u;
    m_dimx = 0u;
    m_dthe = 0u;
    m_colclamp = 0u;
    m_texa = {0u, false, 0u};
    m_texclut = {0u, 0u, 0u};
    m_bitbltbuf = {};
    m_trxpos = {};
    m_trxreg = {};
    m_trxdir = 3;
    m_vtxCount = 0;
    m_vtxIndex = 0;
    m_preferredDisplaySourceFrame = {};
    m_preferredDisplayDestFbp = 0;
    m_hasPreferredDisplaySource = false;
    if (m_backend)
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Reset);
        m_backend->Reset();
    }
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationDisplayFbp = 0u;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
    }

    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;

    for (int i = 0; i < 2; ++i)
    {
        m_ctx[i].frame.fbw = 10;
        m_ctx[i].scissor = {0, 639, 0, 447};
        m_ctx[i].xyoffset = {0, 0};
    }
}

void GS::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    const SeriesFlushGuard seriesGuard{*this};
    if (!data || sizeBytes < 16 || !m_backend)
        return;
    if (!m_noRawForward) // (a model command's register writes: the command itself went on, processModelPacket)
        dumpTransfer(data, sizeBytes);
    // [legendia] Frame interpolation: the shadow VU1's packets are for the shadow GS only; the frontend's own state
    // (registers, CSR events, transfers) follows the real stream.
    if (legendia_interp::target() == legendia_interp::Target::Shadow)
        return;
    if (leanStream())
    {
        observeGifPacketUnlocked(data, sizeBytes);
        return;
    }
    settleMaterials();

    if (tryProcessNativeImageUploadPacket(data, sizeBytes))
        return;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t packetIndex = s_debugGifPacketCount.fetch_add(1, std::memory_order_relaxed);
        if (packetIndex < 48u)
        {
            const uint64_t tagLo = loadLE64(data);
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;
            RUNTIME_LOG("[gs:gif] idx=" << packetIndex
                                        << " size=" << sizeBytes
                                        << " nloop=" << nloop
                                        << " flg=" << static_cast<uint32_t>(flg)
                                        << " nreg=" << nreg
                                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                                        << std::endl);
        }
    });

    uint32_t offset = 0;
    while (offset + 16 <= sizeBytes)
    {
        uint64_t tagLo = loadLE64(data + offset);
        uint64_t tagHi = loadLE64(data + offset + 8);
        offset += 16;
        flushHwreg();

        m_curQ = 1.0f;

        uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
        uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
        if (nreg == 0)
            nreg = 16;

        if (!m_debugHistoryPaused) // [legendia] the debug panel history, paused unless the panel runs it
            recordGifTagDebugEventUnlocked(sizeBytes, nloop, flg, nreg);

        // [legendia] PRE applies in PACKED mode only (the GIF ignores it in REGLIST and IMAGE mode, as PCSX2 and
        // paraLLEl-GS do): the game sends REGLIST sprites under a tag with PRE set and a line PRIM.
        bool pre = ((tagLo >> 46) & 1) != 0 && flg == GIF_FMT_PACKED;
        {
            extern void legendiaCountEvent(const char *kind, uint32_t value);
            extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
            if (g_legendiaPrimStats)
                legendiaCountEvent(pre ? "GIF tag(slow) PRE prim" : "GIF tag(slow) flg", pre ? static_cast<uint32_t>((tagLo >> 47) & 0x7FF) : flg);
        }
        if (pre)
        {
            writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FF);
            static const bool s_kickTrace = std::getenv("PS2X_GS_PRIM_STATS") != nullptr; // [legendia] not per tag
            if (((tagLo >> 47) & 0x7FF) == 0x156 && s_kickTrace)
                m_legendiaKickTrace = 8; // [legendia] debug
        }

        uint8_t regs[16];
        for (uint32_t i = 0; i < nreg; ++i)
            regs[i] = static_cast<uint8_t>((tagHi >> (i * 4)) & 0xF);

        const uint64_t packedBytes = static_cast<uint64_t>(nloop) * nreg * 16u;
        if (flg == GIF_FMT_PACKED && offset + packedBytes <= sizeBytes && packedVertexLoop(data + offset, nloop, nreg, regs))
            offset += static_cast<uint32_t>(packedBytes);
        else if (flg == GIF_FMT_PACKED)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 16 > sizeBytes)
                        return;
                    uint64_t lo = loadLE64(data + offset);
                    uint64_t hi = loadLE64(data + offset + 8);
                    offset += 16;
                    writeRegisterPacked(regs[r], lo, hi);
                }
            }
        }
        else if (flg == GIF_FMT_REGLIST && offset + static_cast<uint64_t>(nloop) * nreg * 8u <= sizeBytes &&
                 packedVertexLoop<true>(data + offset, nloop, nreg, regs))
        {
            // [legendia] A REGLIST tag of vertex data only, in one pass (as the PACKED ones above).
            offset += nloop * nreg * 8u;
            if ((nloop * nreg) & 1)
                offset += 8;
        }
        else if (flg == GIF_FMT_REGLIST)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 8 > sizeBytes)
                        return;
                    const uint64_t value = loadLE64(data + offset);
                    if (!writeVertexRegisterUnlocked(regs[r], value))
                        writeRegisterUnlocked(regs[r], value);
                    offset += 8;
                }
            }
            if ((nloop * nreg) & 1)
                offset += 8;
        }
        else if (flg == GIF_FMT_IMAGE || flg == GIF_FMT_DISABLED)
        {
            // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
            uint32_t imageBytes = nloop * 16;
            if (offset + imageBytes > sizeBytes)
                imageBytes = sizeBytes - offset;
            // [legendia] A run of the game's text (legendia/text_draw.cpp): letters, not picture data.
            if (tagHi == ps2x::text::kItemMark && flg == GIF_FMT_IMAGE)
                processTextItem(data + offset, imageBytes / 16u);
            else
                processImageData(data + offset, imageBytes);
            offset += imageBytes;
        }
    }
}

bool GS::processNativePackedGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    settleMaterials();
    const SeriesFlushGuard seriesGuard{*this};
    if (!data || sizeBytes < 16u || !m_backend)
        return false;

    if (!validatePackedGifPacket(data, sizeBytes))
    {
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        if (g_legendiaPrimStats)
            legendiaCountEvent("GIF native validate FAILED size", sizeBytes);
        return false;
    }

    const bool lean = leanStream();
    const bool processed = visitPackedGifPacket(data, sizeBytes, [&](const PackedGifPacketTag &tag)
                                                {
        flushHwreg();
        m_curQ = 1.0f;

        if (!m_debugHistoryPaused) // [legendia] the debug panel history, paused unless the panel runs it
            recordGifTagDebugEventUnlocked(sizeBytes, tag.nloop, GIF_FMT_PACKED, tag.nreg);

        const bool pre = ((tag.lo >> 46u) & 1u) != 0u;
        {
            extern void legendiaCountEvent(const char *kind, uint32_t value);
            extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
            if (g_legendiaPrimStats)
                legendiaCountEvent(pre ? "GIF tag(native) PRE prim" : "GIF tag(native) nopre", pre ? static_cast<uint32_t>((tag.lo >> 47u) & 0x7FFu) : 0u);
        }
        if (pre && !lean)
            writeRegisterUnlocked(GS_REG_PRIM, (tag.lo >> 47u) & 0x7FFu);

        uint32_t offset = tag.payloadOffset;
        if (lean)
        {
            // Only A+D can reach a register the game observes.
            for (uint32_t loop = 0u; loop < tag.nloop; ++loop)
                for (uint32_t r = 0u; r < tag.nreg; ++r, offset += 16u)
                    if (tag.regs[r] == 0x0Eu)
                        applyGameVisibleRegisterUnlocked(static_cast<uint8_t>(loadLE64(data + offset + 8u) & 0xFFu), loadLE64(data + offset));
            return true;
        }
        for (uint32_t loop = 0u; loop < tag.nloop; ++loop)
        {
            for (uint32_t r = 0u; r < tag.nreg; ++r)
            {
                const uint64_t lo = loadLE64(data + offset);
                const uint64_t hi = loadLE64(data + offset + 8u);
                offset += 16u;
                writeRegisterPacked(tag.regs[r], lo, hi);
            }
        }

        return true; });

    if (!processed)
        return false;
    dumpTransfer(data, sizeBytes);

    ++m_nativePackedGIFPacketCount;
    return true;
}

void GS::uploadImageNative(uint64_t bitbltbuf,
                           uint64_t trxpos,
                           uint64_t trxreg,
                           uint64_t trxdir,
                           const uint8_t *data,
                           uint32_t sizeBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    settleMaterials();
    if (rawActive() && data && sizeBytes && m_backend)
    {
        const uint8_t regs[4] = {GS_REG_BITBLTBUF, GS_REG_TRXPOS, GS_REG_TRXREG, GS_REG_TRXDIR};
        const uint64_t values[4] = {bitbltbuf, trxpos, trxreg, trxdir};
        dumpAdWrites(regs, values, 4u);
        dumpImage(data, sizeBytes);
    }
    if (leanStream())
    {
        // The upload reaches the renderer through the raw stream above; nothing in it is observable by the game.
        if (data && sizeBytes && m_backend)
            ++m_nativeImageUploadCount;
        return;
    }
    uploadImageNativeUnlocked(bitbltbuf, trxpos, trxreg, trxdir, data, sizeBytes);
}

void GS::uploadImageNativeUnlocked(uint64_t bitbltbuf,
                                   uint64_t trxpos,
                                   uint64_t trxreg,
                                   uint64_t trxdir,
                                   const uint8_t *data,
                                   uint32_t sizeBytes)
{
    if (!data || sizeBytes == 0 || !m_backend)
        return;

    writeRegisterUnlocked(GS_REG_BITBLTBUF, bitbltbuf);
    writeRegisterUnlocked(GS_REG_TRXPOS, trxpos);
    writeRegisterUnlocked(GS_REG_TRXREG, trxreg);
    writeRegisterUnlocked(GS_REG_TRXDIR, trxdir);
    processImageData(data, sizeBytes);
    ++m_nativeImageUploadCount;
}

bool GS::tryProcessNativeImageUploadPacket(const uint8_t *data, uint32_t sizeBytes)
{
    constexpr uint32_t kSetupRegisters = 4u;
    constexpr uint32_t kPackedAdPayloadBytes = kSetupRegisters * 16u;
    constexpr uint64_t kPackedAdDescriptor = 0x0Eull;

    if (!data || sizeBytes < 16u + kPackedAdPayloadBytes + 16u)
        return false;

    const uint64_t setupTagLo = loadLE64(data);
    const uint64_t setupTagHi = loadLE64(data + 8u);
    const uint32_t setupNloop = static_cast<uint32_t>(setupTagLo & 0x7FFFu);
    const uint8_t setupFlg = static_cast<uint8_t>((setupTagLo >> 58u) & 0x3u);
    uint32_t setupNreg = static_cast<uint32_t>((setupTagLo >> 60u) & 0xFu);
    if (setupNreg == 0u)
        setupNreg = 16u;

    if (setupNloop != kSetupRegisters ||
        setupFlg != GIF_FMT_PACKED ||
        setupNreg != 1u ||
        (setupTagHi & 0xFull) != kPackedAdDescriptor)
    {
        return false;
    }

    uint64_t regs[kSetupRegisters] = {};
    uint32_t offset = 16u;
    constexpr uint8_t expectedRegs[kSetupRegisters] = {
        GS_REG_BITBLTBUF,
        GS_REG_TRXPOS,
        GS_REG_TRXREG,
        GS_REG_TRXDIR,
    };

    for (uint32_t i = 0; i < kSetupRegisters; ++i)
    {
        regs[i] = loadLE64(data + offset);
        const uint64_t reg = loadLE64(data + offset + 8u);
        if ((reg & 0xFFu) != expectedRegs[i])
            return false;
        offset += 16u;
    }

    const uint32_t trxdirMode = static_cast<uint32_t>(regs[3] & 0x3ull);
    const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
    const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
    if (trxdirMode != 0u || rrw == 0u || rrh == 0u)
        return false;

    if (offset + 16u > sizeBytes)
        return false;

    const uint64_t imageTagLo = loadLE64(data + offset);
    const uint8_t imageFlg = static_cast<uint8_t>((imageTagLo >> 58u) & 0x3u);
    const uint32_t imageNloop = static_cast<uint32_t>(imageTagLo & 0x7FFFu);
    if (imageFlg != GIF_FMT_IMAGE || imageNloop == 0u)
        return false;

    offset += 16u;
    const uint64_t imageBytes64 = static_cast<uint64_t>(imageNloop) * 16ull;
    if (imageBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t imageBytes = static_cast<uint32_t>(imageBytes64);
    if (offset + imageBytes != sizeBytes)
        return false;

    uploadImageNativeUnlocked(regs[0], regs[1], regs[2], regs[3], data + offset, imageBytes);
    return true;
}

// [legendia] See the header. Per register as writeRegisterPacked (cases 0x01-0x05, 0x0A, 0x0C, 0x0D, 0x0F) and per
// vertex as vertexKick with the series on and the debug paths off (packedVertexLoop checks both).
// [legendia] Reglist: REGLIST values (writeVertexRegisterUnlocked's decoding: RGBAQ with Q, ST alone, UV, FOG in bits
// 56-63, XYZF/XYZ with z straight to double, XYZ2/XYZF2 drawing and XYZ3/XYZF3 not; 8 bytes per register).
template <int Type, bool Reglist>
void GS::packedVertexLoopT(const uint8_t *data, uint32_t nloop, uint32_t nreg, const uint8_t *regs)
{
    constexpr uint32_t kStep = Reglist ? 8u : 16u;
    const uint8_t *const data0 = data;
    constexpr int needed = Type == GS_PRIM_POINT ? 1 : (Type == GS_PRIM_LINE || Type == GS_PRIM_LINESTRIP || Type == GS_PRIM_SPRITE) ? 2 : 3;
    constexpr uint8_t per = static_cast<uint8_t>(needed);
    // Lists (each primitive its own vertices): a vertex is written straight to its place in the series, behind the
    // primitives already there; a primitive that is not drawn (ADK, XYZ3) is written over. Strips and fans keep the
    // queue (their primitives share vertices).
    constexpr bool kList = Type == GS_PRIM_POINT || Type == GS_PRIM_LINE || Type == GS_PRIM_TRIANGLE || Type == GS_PRIM_SPRITE;
    uint32_t rgba = m_curRgba, uv = m_curUv;
    uint64_t st = m_curSt;
    float q = m_curQ;
    uint8_t fog = m_curFog;
    int count = m_vtxCount, kicks = 0;
    bool seriesReady = false;
    auto readySeries = [&]
    {
        // (no register in the tag changes the draw state: as vertexKick does at the tag's first primitive. Done before
        // it for the lists: nothing reaches the backend between here and that primitive, or the packet's end.)
        if (m_seriesCount && (m_seriesPer != per || m_seriesGen != m_drawStateGen))
            flushSeries();
        if (!m_seriesCount)
        {
            m_seriesState = buildDrawState();
            m_seriesGen = m_drawStateGen;
            m_seriesPer = per;
        }
        seriesReady = true;
    };
    GSVertex *out = nullptr;
    if constexpr (kList)
    {
        uint32_t vertexRegs = 0;
        for (uint32_t r = 0; r < nreg; ++r)
            vertexRegs += regs[r] == 0x04 || regs[r] == 0x05 || regs[r] == 0x0C || regs[r] == 0x0D;
        readySeries();
        m_seriesVertices.reserve(m_seriesVertices.size + static_cast<size_t>(count) + static_cast<size_t>(nloop) * vertexRegs);
        out = m_seriesVertices.data() + m_seriesVertices.size;
        for (int i = 0; i < count; ++i)
            copyVertex(out[i], m_vtxQueue[i]);
    }
    for (uint32_t loop = 0; loop < nloop; ++loop)
    {
        for (uint32_t r = 0; r < nreg; ++r, data += kStep)
        {
            const uint64_t lo = loadLE64(data), hi = Reglist ? 0u : loadLE64(data + 8);
            double z;
            uint8_t f;
            bool drawing;
            if constexpr (Reglist)
            {
                switch (regs[r])
                {
                case 0x01:
                {
                    rgba = static_cast<uint32_t>(lo);
                    const uint32_t qBits = static_cast<uint32_t>(lo >> 32);
                    float qv;
                    std::memcpy(&qv, &qBits, 4);
                    q = qv == 0.0f ? 1.0f : qv;
                    continue;
                }
                case 0x02:
                    st = lo;
                    continue;
                case 0x03:
                    uv = static_cast<uint32_t>(lo & 0x3FFFu) | (static_cast<uint32_t>((lo >> 16) & 0x3FFFu) << 16);
                    continue;
                case 0x0A:
                    fog = static_cast<uint8_t>((lo >> 56) & 0xFFu);
                    continue;
                case 0x04:
                case 0x0C:
                    z = static_cast<double>((lo >> 32) & 0xFFFFFFu);
                    f = static_cast<uint8_t>((lo >> 56) & 0xFFu);
                    drawing = regs[r] == 0x04;
                    break;
                default: // 0x05, 0x0D
                    z = static_cast<double>((lo >> 32) & 0xFFFFFFFFu);
                    f = fog;
                    drawing = regs[r] == 0x05;
                    break;
                }
            }
            else
            switch (regs[r])
            {
            case 0x01:
                rgba = static_cast<uint32_t>(lo & 0xFFu) | (static_cast<uint32_t>((lo >> 32) & 0xFFu) << 8) |
                       (static_cast<uint32_t>(hi & 0xFFu) << 16) | (static_cast<uint32_t>((hi >> 32) & 0xFFu) << 24);
                continue;
            case 0x02:
            {
                st = lo;
                const uint32_t qBits = static_cast<uint32_t>(hi & 0xFFFFFFFFu);
                float qv;
                std::memcpy(&qv, &qBits, 4);
                q = qv == 0.0f ? 1.0f : qv;
                continue;
            }
            case 0x03:
                uv = static_cast<uint32_t>(lo & 0x3FFFu) | (static_cast<uint32_t>((lo >> 32) & 0x3FFFu) << 16);
                continue;
            case 0x0A:
                fog = static_cast<uint8_t>((hi >> 36) & 0xFFu);
                continue;
            case 0x04:
            case 0x0C:
                z = static_cast<double>(static_cast<float>(static_cast<uint32_t>((hi >> 4) & 0xFFFFFFu)));
                f = static_cast<uint8_t>((hi >> 36) & 0xFFu);
                drawing = regs[r] == 0x04 && ((hi >> 47) & 1u) == 0u;
                break;
            case 0x05:
            case 0x0D:
                z = static_cast<double>(static_cast<float>(static_cast<uint32_t>(hi & 0xFFFFFFFFu)));
                f = fog;
                drawing = regs[r] == 0x05 && ((hi >> 47) & 1u) == 0u;
                break;
            default: // 0x0F (NOP)
                continue;
            }
            const float x = static_cast<float>(static_cast<uint16_t>(lo & 0xFFFFu)) / 16.0f;
            const float y = static_cast<float>(static_cast<uint16_t>((lo >> (Reglist ? 16 : 32)) & 0xFFFFu)) / 16.0f;
            ++kicks;
            if constexpr (kList)
            {
                putVertex(out[count], x, y, z, rgba, q, st, uv, f);
                if (++count < needed)
                    continue;
                if (drawing)
                {
                    out += needed;
                    ++m_seriesCount;
                }
                count = 0;
            }
            else
            {
                putVertex(m_vtxQueue[count], x, y, z, rgba, q, st, uv, f);
                if (++count < needed)
                    continue;
                if (drawing)
                {
                    if (!seriesReady)
                        readySeries();
                    GSVertex *o = m_seriesVertices.append(per);
                    for (int i = 0; i < needed; ++i)
                        copyVertex(o[i], m_vtxQueue[i]);
                    ++m_seriesCount;
                }
                if constexpr (Type == GS_PRIM_LINESTRIP)
                {
                    copyVertex(m_vtxQueue[0], m_vtxQueue[1]);
                    count = 1;
                }
                else if constexpr (Type == GS_PRIM_TRISTRIP)
                {
                    copyVertex(m_vtxQueue[0], m_vtxQueue[1]);
                    copyVertex(m_vtxQueue[1], m_vtxQueue[2]);
                    count = 2;
                }
                else
                {
                    copyVertex(m_vtxQueue[1], m_vtxQueue[2]);
                    count = 2;
                }
            }
        }
    }
    if constexpr (kList)
    {
        // The primitives drawn stay in the series; the vertices of an unfinished one go back to the queue.
        for (int i = 0; i < count; ++i)
            copyVertex(m_vtxQueue[i], out[i]);
        m_seriesVertices.size = static_cast<size_t>(out - m_seriesVertices.data());
    }
    m_curRgba = rgba;
    m_curUv = uv;
    m_curSt = st;
    m_curQ = q;
    m_curFog = fog;
    m_vtxCount = count;
    m_vtxIndex += kicks;
    if constexpr (Reglist)
    {
        // Each register's last value (writeVertexRegisterUnlocked keeps them; the last loop writes every one).
        if (nloop != 0u)
            for (uint32_t r = 0; r < nreg; ++r)
                m_legendiaRawRegs[regs[r]] = loadLE64(data0 + (static_cast<size_t>(nloop - 1u) * nreg + r) * 8u);
    }
}

template <bool Reglist>
bool GS::packedVertexLoop(const uint8_t *data, uint32_t nloop, uint32_t nreg, const uint8_t *regs)
{
#if AGRESSIVE_LOGS
    (void)data;
    (void)nloop;
    (void)nreg;
    (void)regs;
    return false;
#else
    // PS2X_GS_NO_PACKED_LOOP=1: one register at a time (writeRegisterPacked), to compare against.
    static const bool s_off = std::getenv("PS2X_GS_NO_PACKED_LOOP") != nullptr;
    if (s_off || !m_backend || !m_series || !m_debugHistoryPaused || m_legendiaKickTrace > 0)
        return false;
    for (uint32_t r = 0; r < nreg; ++r)
        switch (regs[r])
        {
        case 0x01:
        case 0x02:
        case 0x03:
        case 0x04:
        case 0x05:
        case 0x0A:
        case 0x0C:
        case 0x0D:
            break;
        case 0x0F:
            if (Reglist) // (in REGLIST a register address, not the PACKED NOP: the slow path)
                return false;
            break;
        default:
            return false;
        }
    const int needed = m_prim.type == GS_PRIM_POINT ? 1
                       : (m_prim.type == GS_PRIM_LINE || m_prim.type == GS_PRIM_LINESTRIP || m_prim.type == GS_PRIM_SPRITE) ? 2
                       : (m_prim.type == GS_PRIM_TRIANGLE || m_prim.type == GS_PRIM_TRISTRIP || m_prim.type == GS_PRIM_TRIFAN) ? 3
                                                                                                                               : 0;
    if (needed == 0 || m_vtxCount < 0 || m_vtxCount >= needed)
        return false;
    switch (m_prim.type)
    {
    case GS_PRIM_POINT:
        packedVertexLoopT<GS_PRIM_POINT, Reglist>(data, nloop, nreg, regs);
        break;
    case GS_PRIM_LINE:
        packedVertexLoopT<GS_PRIM_LINE, Reglist>(data, nloop, nreg, regs);
        break;
    case GS_PRIM_LINESTRIP:
        packedVertexLoopT<GS_PRIM_LINESTRIP, Reglist>(data, nloop, nreg, regs);
        break;
    case GS_PRIM_TRIANGLE:
        packedVertexLoopT<GS_PRIM_TRIANGLE, Reglist>(data, nloop, nreg, regs);
        break;
    case GS_PRIM_TRISTRIP:
        packedVertexLoopT<GS_PRIM_TRISTRIP, Reglist>(data, nloop, nreg, regs);
        break;
    case GS_PRIM_TRIFAN:
        packedVertexLoopT<GS_PRIM_TRIFAN, Reglist>(data, nloop, nreg, regs);
        break;
    default:
        packedVertexLoopT<GS_PRIM_SPRITE, Reglist>(data, nloop, nreg, regs);
        break;
    }
    return true;
#endif
}
template bool GS::packedVertexLoop<false>(const uint8_t *, uint32_t, uint32_t, const uint8_t *);
template bool GS::packedVertexLoop<true>(const uint8_t *, uint32_t, uint32_t, const uint8_t *);

// [legendia] What writeRegisterUnlocked does for the vertex data, without its call and register-wide checks: these
// registers neither flush the series nor change the draw state; the raw copy and the debug history as there. With the
// aggressive logs built in, writeRegisterUnlocked's logging takes them (false here).
inline bool GS::writeVertexRegisterUnlocked(uint8_t regAddr, uint64_t value)
{
#if AGRESSIVE_LOGS
    (void)regAddr;
    (void)value;
    return false;
#else
    switch (regAddr)
    {
    case GS_REG_RGBAQ:
    {
        m_curRgba = static_cast<uint32_t>(value);
        const uint32_t qBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        float q;
        std::memcpy(&q, &qBits, 4);
        m_curQ = q == 0.0f ? 1.0f : q;
        break;
    }
    case GS_REG_ST:
        m_curSt = value;
        break;
    case GS_REG_UV:
        m_curUv = static_cast<uint32_t>(value & 0x3FFFu) | (static_cast<uint32_t>((value >> 16) & 0x3FFFu) << 16);
        break;
    case GS_REG_FOG:
        m_curFog = static_cast<uint8_t>((value >> 56) & 0xFF);
        break;
    case GS_REG_XYZF2:
    case GS_REG_XYZF3:
        m_legendiaRawRegs[regAddr] = value;
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(value & 0xFFFF) / 16.0f, static_cast<float>((value >> 16) & 0xFFFF) / 16.0f,
                  static_cast<double>((value >> 32) & 0xFFFFFF), m_curRgba, m_curQ, m_curSt, m_curUv, static_cast<uint8_t>((value >> 56) & 0xFF));
        vertexKick(regAddr == GS_REG_XYZF2);
        if (!m_debugHistoryPaused)
            recordRegisterDebugEventUnlocked(regAddr, value);
        return true;
    case GS_REG_XYZ2:
    case GS_REG_XYZ3:
        m_legendiaRawRegs[regAddr] = value;
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(value & 0xFFFF) / 16.0f, static_cast<float>((value >> 16) & 0xFFFF) / 16.0f,
                  static_cast<double>((value >> 32) & 0xFFFFFFFF), m_curRgba, m_curQ, m_curSt, m_curUv, m_curFog);
        vertexKick(regAddr == GS_REG_XYZ2);
        if (!m_debugHistoryPaused)
            recordRegisterDebugEventUnlocked(regAddr, value);
        return true;
    default:
        return false;
    }
    m_legendiaRawRegs[regAddr] = value;
    if (!m_debugHistoryPaused)
        recordRegisterDebugEventUnlocked(regAddr, value);
    return true;
#endif
}

void GS::writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi)
{
    if (regDesc != 0x0E && !m_hwreg.empty())
        flushHwreg();
    switch (regDesc)
    {
    case 0x00:
        writeRegisterUnlocked(GS_REG_PRIM, lo & 0x7FF);
        break;
    case 0x01:
        m_curRgba = static_cast<uint32_t>(lo & 0xFFu) | (static_cast<uint32_t>((lo >> 32) & 0xFFu) << 8) |
                    (static_cast<uint32_t>(hi & 0xFFu) << 16) | (static_cast<uint32_t>((hi >> 32) & 0xFFu) << 24);
        break;
    case 0x02:
    {
        m_curSt = lo;
        const uint32_t qBits = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        float q;
        std::memcpy(&q, &qBits, 4);
        m_curQ = q == 0.0f ? 1.0f : q;
        break;
    }
    case 0x03:
        m_curUv = static_cast<uint32_t>(lo & 0x3FFFu) | (static_cast<uint32_t>((lo >> 32) & 0x3FFFu) << 16);
        break;
    case 0x04:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>((hi >> 4) & 0xFFFFFF);
        uint8_t f = static_cast<uint8_t>((hi >> 36) & 0xFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf] idx=" << debugIndex
                                                    << " x=" << x
                                                    << " y=" << y
                                                    << " z=0x" << std::hex << z
                                                    << std::dec
                                                    << " fog=" << static_cast<uint32_t>(f)
                                                    << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(x) / 16.0f, static_cast<float>(y) / 16.0f, static_cast<double>(static_cast<float>(z)), m_curRgba, m_curQ, m_curSt, m_curUv, f);
        vertexKick(!adk);
        break;
    }
    case 0x05:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz] idx=" << debugIndex
                                                   << " x=" << x
                                                   << " y=" << y
                                                   << " z=0x" << std::hex << z
                                                   << std::dec
                                                   << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                   << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                   << std::endl);
            }
        });
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(x) / 16.0f, static_cast<float>(y) / 16.0f, static_cast<double>(static_cast<float>(z)), m_curRgba, m_curQ, m_curSt, m_curUv, m_curFog);
        vertexKick(!adk);
        break;
    }
    case 0x0A:
        m_curFog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        break;
    case 0x0C:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf3] idx=" << debugIndex
                                                     << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                     << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                     << " kick=0"
                                                     << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                     << std::endl);
            }
        });
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(lo & 0xFFFF) / 16.0f, static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f, static_cast<double>(static_cast<float>((hi >> 4) & 0xFFFFFF)), m_curRgba, m_curQ, m_curSt, m_curUv, static_cast<uint8_t>((hi >> 36) & 0xFF));
        vertexKick(false);
        break;
    }
    case 0x0D:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz3] idx=" << debugIndex
                                                    << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                    << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                    << " kick=0"
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(lo & 0xFFFF) / 16.0f, static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f, static_cast<double>(static_cast<float>(hi & 0xFFFFFFFF)), m_curRgba, m_curQ, m_curSt, m_curUv, m_curFog);
        vertexKick(false);
        break;
    }
    case 0x0E:
    {
        uint8_t addr = static_cast<uint8_t>(hi & 0xFF);
        writeRegisterUnlocked(addr, lo);
        break;
    }
    case 0x0F:
        break;
    default:
        writeRegisterUnlocked(regDesc, lo);
        break;
    }
}

void GS::writeRegister(uint8_t regAddr, uint64_t value)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    const SeriesFlushGuard seriesGuard{*this};
    if (rawActive())
        dumpAdWrites(&regAddr, &value, 1u);
    if (leanStream())
    {
        applyGameVisibleRegisterUnlocked(regAddr, value);
        return;
    }
    writeRegisterUnlocked(regAddr, value);
}

void GS::flushHwreg()
{
    if (m_hwreg.empty())
        return;
    if (m_seriesCount)
        flushSeries();
    if (m_backend)
        m_backend->UploadImage(m_hwreg.data(), static_cast<uint32_t>(m_hwreg.size()));
    m_hwreg.clear();
}

void GS::writeRegisterUnlocked(uint8_t regAddr, uint64_t value)
{
    settleMaterials();
    if (regAddr != GS_REG_HWREG && !m_hwreg.empty())
        flushHwreg();
    // [legendia] Everything but the vertex data can change the draw state (and the collected series goes first).
    if (regAddr != GS_REG_RGBAQ && regAddr != GS_REG_ST && regAddr != GS_REG_UV && regAddr != GS_REG_XYZ2 &&
        regAddr != GS_REG_XYZ3 && regAddr != GS_REG_XYZF2 && regAddr != GS_REG_XYZF3 && regAddr != GS_REG_FOG)
    {
        if (m_seriesCount)
            flushSeries();
        ++m_drawStateGen;
    }
    if (regAddr == GS_REG_TEX2_1 || regAddr == GS_REG_TEX2_2)
    {
        // TEX2 replaces TEX0's PSM and CLUT fields.
        const uint64_t mask = (0x3Full << 20) | (~0ull << 37);
        uint64_t &tex0 = m_legendiaRawRegs[regAddr - GS_REG_TEX2_1 + GS_REG_TEX0_1];
        tex0 = (tex0 & ~mask) | (value & mask);
    }
    m_legendiaRawRegs[regAddr] = value;
    const bool interestingReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_RGBAQ ||
        regAddr == GS_REG_ST ||
        regAddr == GS_REG_UV ||
        regAddr == GS_REG_XYZ2 ||
        regAddr == GS_REG_XYZ3 ||
        regAddr == GS_REG_XYZF2 ||
        regAddr == GS_REG_XYZF3 ||
        regAddr == GS_REG_TEX0_1 ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX2_1 ||
        regAddr == GS_REG_TEX2_2 ||
        regAddr == GS_REG_TEXCLUT ||
        regAddr == GS_REG_TEXA ||
        regAddr == GS_REG_XYOFFSET_1 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_1 ||
        regAddr == GS_REG_SCISSOR_2 ||
        regAddr == GS_REG_FRAME_1 ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_ALPHA_1 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_1 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_BITBLTBUF ||
        regAddr == GS_REG_TRXPOS ||
        regAddr == GS_REG_TRXREG ||
        regAddr == GS_REG_TRXDIR;

    PS2_IF_AGRESSIVE_LOGS({
        if (interestingReg)
        {
            const uint32_t debugIndex = s_debugGsRegisterCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 128u)
            {
                RUNTIME_LOG("[gs:reg] idx=" << debugIndex
                                            << " reg=0x" << std::hex << static_cast<uint32_t>(regAddr)
                                            << " value=0x" << value
                                            << std::dec
                                            << std::endl);
            }
        }
    });

    const bool isCopyRelevantReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX1_2 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_PABE ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_2;
    PS2_IF_AGRESSIVE_LOGS({
        if (isCopyRelevantReg &&
            s_debugCopyRegCount.fetch_add(1u, std::memory_order_relaxed) < 64u)
        {
            RUNTIME_LOG("[gs:copy-reg] reg=0x"
                        << std::hex << static_cast<uint32_t>(regAddr)
                        << " value=0x" << value
                        << std::dec
                        << " primCtxt=" << static_cast<uint32_t>(m_prim.ctxt)
                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                        << std::endl);
        }
    });

    switch (regAddr)
    {
    case GS_REG_PRIM:
    {
        m_primRegister = decodePrimRegister(value);
        if (m_prmodecont)
        {
            m_prim = m_primRegister;
        }
        else
        {
            // PRIM always selects the primitive topology. With AC=0, all
            // rendering attributes remain sourced from PRMODE.
            m_prim.type = m_primRegister.type;
        }
        m_vtxCount = 0;
        m_vtxIndex = 0;
        break;
    }
    case GS_REG_RGBAQ:
    {
        m_curRgba = static_cast<uint32_t>(value);
        const uint32_t qBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        float q;
        std::memcpy(&q, &qBits, 4);
        m_curQ = q == 0.0f ? 1.0f : q;
        break;
    }
    case GS_REG_ST:
    {
        m_curSt = value;
        break;
    }
    case GS_REG_UV:
    {
        m_curUv = static_cast<uint32_t>(value & 0x3FFFu) | (static_cast<uint32_t>((value >> 16) & 0x3FFFu) << 16);
        break;
    }
    case GS_REG_XYZF2:
    case GS_REG_XYZF3:
    {
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(value & 0xFFFF) / 16.0f, static_cast<float>((value >> 16) & 0xFFFF) / 16.0f, static_cast<double>((value >> 32) & 0xFFFFFF), m_curRgba, m_curQ, m_curSt, m_curUv, static_cast<uint8_t>((value >> 56) & 0xFF));
        vertexKick(regAddr == GS_REG_XYZF2);
        break;
    }
    case GS_REG_XYZ2:
    case GS_REG_XYZ3:
    {
        putVertex(m_vtxQueue[m_vtxCount % kMaxVerts], static_cast<float>(value & 0xFFFF) / 16.0f, static_cast<float>((value >> 16) & 0xFFFF) / 16.0f, static_cast<double>((value >> 32) & 0xFFFFFFFF), m_curRgba, m_curQ, m_curSt, m_curUv, m_curFog);
        vertexKick(regAddr == GS_REG_XYZ2);
        break;
    }
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    {
        int ci = (regAddr == GS_REG_TEX0_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.tbp0 = static_cast<uint32_t>(value & 0x3FFF);
        t.tbw = static_cast<uint8_t>((value >> 14) & 0x3F);
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.tw = static_cast<uint8_t>((value >> 26) & 0xF);
        t.th = static_cast<uint8_t>((value >> 30) & 0xF);
        t.tcc = static_cast<uint8_t>((value >> 34) & 0x1);
        t.tfx = static_cast<uint8_t>((value >> 35) & 0x3);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        m_backend->LoadClut(t, m_texclut);
        if (m_matLearn)
        {
            GSModelMaterialOp &op = m_matLearn->emplace_back();
            std::memset(static_cast<void *>(&op), 0, sizeof(op));
            op.tex0 = t;
            op.texclut.cbw = m_texclut.cbw;
            op.texclut.cou = m_texclut.cou;
            op.texclut.cov = m_texclut.cov;
            op.kind = GSModelMaterialOp::kClut;
        }
        break;
    }
    case GS_REG_CLAMP_1:
    case GS_REG_CLAMP_2:
    {
        int ci = (regAddr == GS_REG_CLAMP_2) ? 1 : 0;
        m_ctx[ci].clamp = value;
        break;
    }
    case GS_REG_FOG:
        m_curFog = static_cast<uint8_t>((value >> 56) & 0xFF);
        break;
    case GS_REG_TEX1_1:
    case GS_REG_TEX1_2:
    {
        int ci = (regAddr == GS_REG_TEX1_2) ? 1 : 0;
        m_ctx[ci].tex1 = value;
        break;
    }
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    {
        int ci = (regAddr == GS_REG_TEX2_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        m_backend->LoadClut(t, m_texclut);
        if (m_matLearn)
        {
            GSModelMaterialOp &op = m_matLearn->emplace_back();
            std::memset(static_cast<void *>(&op), 0, sizeof(op));
            op.tex0 = t;
            op.texclut.cbw = m_texclut.cbw;
            op.texclut.cou = m_texclut.cou;
            op.texclut.cov = m_texclut.cov;
            op.kind = GSModelMaterialOp::kClut;
        }
        break;
    }
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    {
        int ci = (regAddr == GS_REG_XYOFFSET_2) ? 1 : 0;
        m_ctx[ci].xyoffset.ofx = static_cast<uint16_t>(value & 0xFFFF);
        m_ctx[ci].xyoffset.ofy = static_cast<uint16_t>((value >> 32) & 0xFFFF);
        break;
    }
    case GS_REG_PRMODECONT:
    {
        m_prmodecont = (value & 1) != 0;
        const GSPrimType type = m_primRegister.type;
        m_prim = m_prmodecont ? m_primRegister : m_prmodeRegister;
        m_prim.type = type;
        break;
    }
    case GS_REG_PRMODE:
    {
        m_prmodeRegister = decodePrimRegister(value);
        if (!m_prmodecont)
        {
            const GSPrimType type = m_primRegister.type;
            m_prim = m_prmodeRegister;
            m_prim.type = type;
        }
        break;
    }
    case GS_REG_TEXCLUT:
        m_texclut.cbw = static_cast<uint8_t>(value & 0x3Fu);
        m_texclut.cou = static_cast<uint8_t>((value >> 6) & 0x3Fu);
        m_texclut.cov = static_cast<uint16_t>((value >> 12) & 0x3FFu);
        break;
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    {
        int ci = (regAddr == GS_REG_SCISSOR_2) ? 1 : 0;
        m_ctx[ci].scissor.x0 = static_cast<uint16_t>(value & 0x7FF);
        m_ctx[ci].scissor.x1 = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_ctx[ci].scissor.y0 = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_ctx[ci].scissor.y1 = static_cast<uint16_t>((value >> 48) & 0x7FF);
        break;
    }
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    {
        int ci = (regAddr == GS_REG_ALPHA_2) ? 1 : 0;
        m_ctx[ci].alpha = value;
        break;
    }
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    {
        int ci = (regAddr == GS_REG_TEST_2) ? 1 : 0;
        m_ctx[ci].test = value;
        break;
    }
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    {
        int ci = (regAddr == GS_REG_FRAME_2) ? 1 : 0;
        m_ctx[ci].frame.fbp = static_cast<uint32_t>(value & 0x1FF);
        m_ctx[ci].frame.fbw = static_cast<uint32_t>((value >> 16) & 0x3F);
        m_ctx[ci].frame.psm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_ctx[ci].frame.fbmsk = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        break;
    }
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    {
        int ci = (regAddr == GS_REG_ZBUF_2) ? 1 : 0;
        m_ctx[ci].zbuf.zbp = value & 0x1FF;
        m_ctx[ci].zbuf.psm = ((value >> 24) & 0xF) | 0x30;
        m_ctx[ci].zbuf.zmask = (value >> 32) & 1;
        break;
    }
    case GS_REG_FBA_1:
    case GS_REG_FBA_2:
    {
        int ci = (regAddr == GS_REG_FBA_2) ? 1 : 0;
        m_ctx[ci].fba = value;
        break;
    }
    case GS_REG_BITBLTBUF:
    {
        m_bitbltbuf.sbp = static_cast<uint32_t>(value & 0x3FFF);
        m_bitbltbuf.sbw = static_cast<uint8_t>((value >> 16) & 0x3F);
        m_bitbltbuf.spsm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_bitbltbuf.dbp = static_cast<uint32_t>((value >> 32) & 0x3FFF);
        m_bitbltbuf.dbw = static_cast<uint8_t>((value >> 48) & 0x3F);
        m_bitbltbuf.dpsm = static_cast<uint8_t>((value >> 56) & 0x3F);
        break;
    }
    case GS_REG_TRXPOS:
    {
        m_trxpos.ssax = static_cast<uint16_t>(value & 0x7FF);
        m_trxpos.ssay = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_trxpos.dsax = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_trxpos.dsay = static_cast<uint16_t>((value >> 48) & 0x7FF);
        m_trxpos.dir = static_cast<uint8_t>((value >> 59) & 0x3);
        break;
    }
    case GS_REG_TRXREG:
    {
        m_trxreg.rrw = static_cast<uint16_t>(value & 0xFFF);
        m_trxreg.rrh = static_cast<uint16_t>((value >> 32) & 0xFFF);
        break;
    }
    case GS_REG_TRXDIR:
    {
        m_trxdir = static_cast<uint32_t>(value & 0x3);

        if (m_backend)
        {
            GSTransferCommand command{};
            command.bitbltbuf = m_bitbltbuf;
            command.trxpos = m_trxpos;
            command.trxreg = m_trxreg;
            command.direction = m_trxdir;
            m_backend->BeginTransfer(command);
        }
        recordTransferDebugEventUnlocked();
        break;
    }
    case GS_REG_HWREG:
    {
        // [legendia] Collected: the game sends its effect tables as 32 or 128 of these in a row, and they go on as one
        // piece of picture data (flushHwreg), which can be kept and named as any other.
        const size_t at = m_hwreg.size();
        m_hwreg.resize(at + 8u);
        std::memcpy(m_hwreg.data() + at, &value, 8);
        break;
    }
    case GS_REG_PABE:
        m_pabe = (value & 1u) != 0u;
        break;
    case GS_REG_FOGCOL:
        m_fogR = static_cast<uint8_t>(value & 0xFFu);
        m_fogG = static_cast<uint8_t>((value >> 8) & 0xFFu);
        m_fogB = static_cast<uint8_t>((value >> 16) & 0xFFu);
        break;
    case GS_REG_TEXFLUSH:
        if (m_backend)
        {
            m_backend->TextureFlush();
            if (m_matLearn)
            {
                GSModelMaterialOp &op = m_matLearn->emplace_back();
                std::memset(static_cast<void *>(&op), 0, sizeof(op));
                op.kind = GSModelMaterialOp::kTextureFlush;
            }
        }
        break;
    case 0x7F: // [legendia] native effect marker (legendia/native_effects.cpp); the GS has no register here
        if (m_backend)
            m_backend->NativeMarker(value);
        break;
    case GS_REG_SCANMSK:
        m_scanmsk = value;
        break;
    case GS_REG_DIMX:
        m_dimx = value;
        break;
    case GS_REG_DTHE:
        m_dthe = value;
        break;
    case GS_REG_COLCLAMP:
        m_colclamp = value;
        break;
    case GS_REG_MIPTBP1_1:
    case GS_REG_MIPTBP1_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP1_2) ? 1 : 0;
        m_ctx[ci].miptbp1 = value;
        break;
    }
    case GS_REG_MIPTBP2_1:
    case GS_REG_MIPTBP2_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP2_2) ? 1 : 0;
        m_ctx[ci].miptbp2 = value;
        break;
    }
    case GS_REG_TEXA:
    {
        m_texa.ta0 = static_cast<uint8_t>(value & 0xFFu);
        m_texa.aem = ((value >> 15) & 0x1u) != 0u;
        m_texa.ta1 = static_cast<uint8_t>((value >> 32) & 0xFFu);
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t texaIndex = s_debugTexaWriteCount.fetch_add(1u, std::memory_order_relaxed);
            if (texaIndex < 24u)
            {
                RUNTIME_LOG("[gs:texa] idx=" << texaIndex
                                             << " value=0x" << std::hex << value
                                             << " ta0=0x" << ((value >> 0) & 0xFFu)
                                             << " aem=" << ((value >> 15) & 0x1u)
                                             << " ta1=0x" << ((value >> 32) & 0xFFu)
                                             << std::dec
                                             << std::endl);
            }
        });
        break;
    }
    default:
        applyGameVisibleRegisterUnlocked(regAddr, value);
        break;
    }

    if (!m_debugHistoryPaused) // [legendia] the debug panel history, paused unless the panel runs it
        recordRegisterDebugEventUnlocked(regAddr, value);
}

void GS::applyGameVisibleRegisterUnlocked(uint8_t regAddr, uint64_t value)
{
    switch (regAddr)
    {
    case GS_REG_SIGNAL:
    {
        if (m_privRegs)
        {
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t lo = static_cast<uint32_t>(m_privRegs->siglblid & 0xFFFFFFFF);
            lo = (lo & ~mask) | (id & mask);
            m_privRegs->siglblid = (m_privRegs->siglblid & 0xFFFFFFFF00000000ULL) | lo;
            m_privRegs->csr.fetch_or(0x1);
        }
        break;
    }
    case GS_REG_FINISH:
    {
        if (m_backend)
        {
            m_backend->Flush();
            // [legendia] FINISH only tells the EE that earlier drawing is done. GS memory is not visible to
            // the EE except through local->host transfers, which sync on their own, and queued commands own
            // copies of their data, so reporting FINISH at once is indistinguishable for the guest. Waiting
            // here serialized EE and rasterizer every frame (title screen ran at ~41 of 60 vblanks/s).
        }
        if (m_privRegs)
            m_privRegs->csr.fetch_or(0x2);
        break;
    }
    case GS_REG_LABEL:
    {
        if (m_privRegs)
        {
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t hi = static_cast<uint32_t>(m_privRegs->siglblid >> 32);
            hi = (hi & ~mask) | (id & mask);
            m_privRegs->siglblid = (static_cast<uint64_t>(hi) << 32) | (m_privRegs->siglblid & 0xFFFFFFFF);
        }
        break;
    }
    case 0x59:
        if (m_privRegs)
            m_privRegs->dispfb1 = value;
        break;
    case 0x5a:
        if (m_privRegs)
            m_privRegs->display1 = value;
        break;
    case 0x5b:
        if (m_privRegs)
            m_privRegs->dispfb2 = value;
        break;
    case 0x5c:
        if (m_privRegs)
            m_privRegs->display2 = value;
        break;
    case 0x5f:
        if (m_privRegs)
            m_privRegs->bgcolor = value;
        break;
    default:
        break;
    }
}

// [legendia] processGIFPacket's walk over a packet (the same stops at a truncated packet), applying only what the game
// can observe: A+D writes in PACKED mode (REGLIST descriptors only reach PRIM..XYZ3, IMAGE data only VRAM).
void GS::observeGifPacketUnlocked(const uint8_t *data, uint32_t sizeBytes)
{
    uint32_t offset = 0;
    while (offset + 16 <= sizeBytes)
    {
        const uint64_t tagLo = loadLE64(data + offset);
        const uint64_t tagHi = loadLE64(data + offset + 8);
        offset += 16;
        const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
        const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
        if (nreg == 0)
            nreg = 16;
        if (flg == GIF_FMT_PACKED)
        {
            // [legendia] A tag without an A+D descriptor (the vertex data, nearly every tag) changes nothing the game sees:
            // skipped whole, with the same stop where the packet is cut.
            bool anyAd = false;
            for (uint32_t r = 0; r < nreg; ++r)
                anyAd |= ((tagHi >> (r * 4)) & 0xF) == 0xEu;
            if (!anyAd)
            {
                const uint64_t end = offset + static_cast<uint64_t>(nloop) * nreg * 16u;
                if (end > sizeBytes)
                    return;
                offset = static_cast<uint32_t>(end);
                continue;
            }
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 16 > sizeBytes)
                        return;
                    if (((tagHi >> (r * 4)) & 0xF) == 0xEu)
                        applyGameVisibleRegisterUnlocked(static_cast<uint8_t>(loadLE64(data + offset + 8) & 0xFFu), loadLE64(data + offset));
                    offset += 16;
                }
            }
        }
        else if (flg == GIF_FMT_REGLIST)
        {
            const uint64_t words = static_cast<uint64_t>(nloop) * nreg;
            const uint64_t end = offset + words * 8u;
            if (end > sizeBytes)
                return;
            offset = static_cast<uint32_t>(end);
            if (words & 1u)
                offset += 8;
        }
        else
        {
            uint32_t imageBytes = nloop * 16;
            if (offset + imageBytes > sizeBytes)
                imageBytes = sizeBytes - offset;
            offset += imageBytes;
        }
    }
}

void GS::vertexKick(bool drawing)
{
    ++m_vtxCount;
    ++m_vtxIndex;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t debugIndex = s_debugGsVertexKickCount.fetch_add(1, std::memory_order_relaxed);
        if (debugIndex < 96u)
        {
            RUNTIME_LOG("[gs:kick] idx=" << debugIndex
                                         << " drawing=" << static_cast<uint32_t>(drawing ? 1u : 0u)
                                         << " prim=" << static_cast<uint32_t>(m_prim.type)
                                         << " vtxCount=" << m_vtxCount
                                         << std::endl);
        }
    });

    if (m_legendiaKickTrace > 0)
    {
        --m_legendiaKickTrace; // [legendia] debug
        std::cerr << "[gs:kick156] drawing=" << drawing << " type=" << static_cast<int>(m_prim.type) << " tme=" << m_prim.tme
                  << " abe=" << m_prim.abe << " fst=" << m_prim.fst << " ctxt=" << m_prim.ctxt << " prmodecont=" << m_prmodecont
                  << " vtx=" << m_vtxCount << std::endl;
    }
    int needed = 0;
    switch (m_prim.type)
    {
    case GS_PRIM_POINT:
        needed = 1;
        break;
    case GS_PRIM_LINE:
        needed = 2;
        break;
    case GS_PRIM_LINESTRIP:
        needed = 2;
        break;
    case GS_PRIM_TRIANGLE:
        needed = 3;
        break;
    case GS_PRIM_TRISTRIP:
        needed = 3;
        break;
    case GS_PRIM_TRIFAN:
        needed = 3;
        break;
    case GS_PRIM_SPRITE:
        needed = 2;
        break;
    default:
        return;
    }

    if (m_vtxCount < needed)
        return;

    if (drawing && m_backend && m_series && m_debugHistoryPaused)
    {
        // [legendia] Collected for SubmitSeries (see flushSeries).
        const uint8_t per = static_cast<uint8_t>(std::min(needed, 3));
        if (m_seriesCount && (m_seriesPer != per || m_seriesGen != m_drawStateGen))
            flushSeries();
        if (!m_seriesCount)
        {
            m_seriesState = buildDrawState();
            m_seriesGen = m_drawStateGen;
            m_seriesPer = per;
        }
        GSVertex *out = m_seriesVertices.append(per);
        for (uint8_t i = 0; i < per; ++i)
            copyVertex(out[i], m_vtxQueue[i]);
        ++m_seriesCount;
    }
    else if (drawing && m_backend)
    {
        GSPrimitiveBatch batch = buildDrawBatch(needed);
        updatePreferredDisplaySourceForDraw(batch);
        m_backend->Submit(batch);
        if (!m_debugHistoryPaused) // [legendia] the debug panel history, paused unless the panel runs it
            recordDrawDebugEventUnlocked(needed);
    }

    switch (m_prim.type)
    {
    case GS_PRIM_LINE:
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_SPRITE:
    case GS_PRIM_POINT:
        m_vtxCount = 0;
        break;
    case GS_PRIM_LINESTRIP:
        copyVertex(m_vtxQueue[0], m_vtxQueue[1]);
        m_vtxCount = 1;
        break;
    case GS_PRIM_TRISTRIP:
        copyVertex(m_vtxQueue[0], m_vtxQueue[1]);
        copyVertex(m_vtxQueue[1], m_vtxQueue[2]);
        m_vtxCount = 2;
        break;
    case GS_PRIM_TRIFAN:
        copyVertex(m_vtxQueue[1], m_vtxQueue[2]);
        m_vtxCount = 2;
        break;
    default:
        m_vtxCount = 0;
        break;
    }
}

void GS::processImageData(const uint8_t *data, uint32_t sizeBytes)
{
    flushHwreg();
    if (m_seriesCount)
        flushSeries();
    if (m_backend)
        m_backend->UploadImage(data, sizeBytes);
}


bool GS::clearFramebufferContext(uint32_t contextIndex, uint32_t rgba)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    settleMaterials();
    if (gsDump().file)
        ++gsDump().clears;
    if (g_rawSink)
    {
        static bool s_warned = false;
        if (!s_warned)
            std::fprintf(stderr, "[gs] framebuffer clear outside the GIF stream is not passed to the raw-stream backend\n");
        s_warned = true;
    }
    return m_backend && m_backend->ClearFramebuffer(m_ctx[(contextIndex != 0u) ? 1 : 0], rgba);
}

bool GS::clearActiveFramebuffer(uint32_t rgba)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    settleMaterials();
    if (gsDump().file)
        ++gsDump().clears;
    if (g_rawSink)
    {
        static bool s_warned = false;
        if (!s_warned)
            std::fprintf(stderr, "[gs] framebuffer clear outside the GIF stream is not passed to the raw-stream backend\n");
        s_warned = true;
    }
    return m_backend && m_backend->ClearFramebuffer(activeContext(), rgba);
}

uint32_t GS::consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend ? m_backend->ConsumeLocalToHostBytes(dst, maxBytes) : 0u;
}

void GS::setRasterBackend(std::unique_ptr<GSRasterBackend> backend)
{
    if (!backend)
        backend = std::make_unique<GSCpuBackend>();

    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
    settleMaterials();
    m_mat.reset(); // (the new backend knows none of them)
    if (m_backend)
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Reset);

        // The external 4 MiB GS allocation is the backend hand-off format.
        // This keeps hot backend replacement deterministic even when a future
        // GPU backend keeps a private/mirrored local-memory representation.
        if (m_localMemoryStorage && m_localMemorySize != 0u)
        {
            std::vector<uint8_t> localMemory;
            m_backend->SnapshotVram(localMemory);
            const size_t bytes = std::min<size_t>(localMemory.size(), m_localMemorySize);
            if (bytes != 0u)
                std::memcpy(m_localMemoryStorage, localMemory.data(), bytes);
        }
    }

    m_backend = std::move(backend);
    m_backend->Initialize(m_localMemoryStorage, m_localMemorySize);
    g_rawSink = m_backend->WantsRawStream() ? m_backend.get() : nullptr;
    // [legendia] See m_leanStream. PS2X_GS_FULL_FRONTEND=1 keeps the full decode (to compare against it).
    m_leanStream = g_rawSink && !t_innerFrontend && !gsDump().configured && !std::getenv("PS2X_GS_FULL_FRONTEND");
    // [legendia] PS2X_GS_NO_SERIES=1: one Submit per primitive (to compare against).
    m_series = m_backend->WantsSeries() && !std::getenv("PS2X_GS_NO_SERIES");
}

uint32_t GS::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend ? m_backend->ReadVram(psm, base, bw, x, y) : 0u;
}

void GS::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (m_backend)
        m_backend->WriteVram(psm, base, bw, x, y, value);
}

GSPrimitiveBatch GS::buildDrawBatch(int vertexCount) const
{
    GSPrimitiveBatch batch{};
    batch.vertexCount = static_cast<uint8_t>(std::min(vertexCount, 3));
    for (int i = 0; i < batch.vertexCount; ++i)
        batch.vertices[static_cast<size_t>(i)] = m_vtxQueue[i];
    batch.state = buildDrawState();
    batch.stateGen = m_drawStateGen;
    return batch;
}

void GS::flushSeries()
{
    if (!m_seriesCount)
        return;
    const uint32_t count = m_seriesCount;
    m_seriesCount = 0;
    if (m_backend)
        m_backend->SubmitSeries(m_seriesState, m_seriesGen, m_seriesVertices.data(), count, m_seriesPer);
    m_seriesVertices.clear();
}

GSDrawState GS::buildDrawState() const
{
    GSPrimitiveBatch batch{};
    batch.state.context = m_ctx[m_prim.ctxt ? 1 : 0];
    batch.state.prim = m_prim;
    batch.state.texa = m_texa;
    batch.state.texclut = m_texclut;
    batch.state.pabe = m_pabe;
    batch.state.scanmsk = m_scanmsk;
    batch.state.dimx = m_dimx;
    batch.state.dthe = m_dthe;
    batch.state.colclamp = m_colclamp;
    batch.state.fogR = m_fogR;
    batch.state.fogG = m_fogG;
    batch.state.fogB = m_fogB;
    batch.state.textureWidth = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.tw, 10u));
    batch.state.textureHeight = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.th, 10u));
    const uint64_t tex1 = batch.state.context.tex1;
    const uint8_t mmag = static_cast<uint8_t>((tex1 >> 5u) & 0x1u);
    const uint8_t mmin = static_cast<uint8_t>((tex1 >> 6u) & 0x7u);
    batch.state.linearFilter = mmag != 0u || mmin == 1u || (mmin & 0x4u) != 0u;
    return batch.state;
}

void GS::updatePreferredDisplaySourceForDraw(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSContext &ctx = state.context;
    if (m_hasPreferredDisplaySource && ctx.frame.fbp == m_preferredDisplayDestFbp)
        m_hasPreferredDisplaySource = false;
    if (state.prim.type != GS_PRIM_SPRITE || batch.vertexCount < 2u)
        return;

    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    int x0 = static_cast<int>(v0.x) - (ctx.xyoffset.ofx >> 4);
    int y0 = static_cast<int>(v0.y) - (ctx.xyoffset.ofy >> 4);
    int x1 = static_cast<int>(v1.x) - (ctx.xyoffset.ofx >> 4);
    int y1 = static_cast<int>(v1.y) - (ctx.xyoffset.ofy >> 4);
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    const int xEnd = x0 + std::max(1, x1 - x0) - 1;
    const int yEnd = y0 + std::max(1, y1 - y0) - 1;
    const uint8_t alphaMode = static_cast<uint8_t>(ctx.alpha & 0xFFu);
    const uint8_t alphaFix = static_cast<uint8_t>((ctx.alpha >> 32u) & 0xFFu);
    const bool displayCopy = state.prim.tme && state.prim.abe && state.prim.fst && state.prim.ctxt &&
                             ctx.frame.fbp != ctx.tex0.tbp0 && alphaMode == 0x64u &&
                             (alphaFix == 0x60u || alphaFix == 0x80u) &&
                             x0 <= 0 && y0 <= 0 && xEnd >= 639 && yEnd >= 447;
    if (displayCopy)
    {
        m_preferredDisplaySourceFrame = {ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, 0u};
        m_preferredDisplayDestFbp = ctx.frame.fbp;
        m_hasPreferredDisplaySource = true;
    }
}
