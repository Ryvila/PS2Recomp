#include "pc/text/text_item.h"
#include <bitset>
#include "pc/model/model_group.h"
#include "pc/model/model_draw.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "ps2_log.h"
#include "runtime/ps2_memory.h"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <immintrin.h>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>
#include <iostream>
#include <sstream>

namespace
{
    static constexpr uint32_t kHostFrameWidth = 640u;

    GSPrimReg decodePrimRegister(uint64_t value)
    {
        GSPrimReg prim{};
        prim.type = static_cast<GSPrimType>(value & 0x7u);
        prim.iip = ((value >> 3) & 1u) != 0u;
        prim.tme = ((value >> 4) & 1u) != 0u;
        prim.fge = ((value >> 5) & 1u) != 0u;
        prim.abe = ((value >> 6) & 1u) != 0u;
        prim.aa1 = ((value >> 7) & 1u) != 0u;
        prim.fst = ((value >> 8) & 1u) != 0u;
        prim.ctxt = ((value >> 9) & 1u) != 0u;
        prim.fix = ((value >> 10) & 1u) != 0u;
        return prim;
    }

    static inline uint64_t loadLE64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }

    struct PackedGifPacketTag
    {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        uint32_t payloadOffset = 0u;
        uint32_t nloop = 0u;
        uint32_t nreg = 0u;
        uint8_t regs[16]{};
    };

    template <typename Visitor>
    bool visitPackedGifPacket(const uint8_t *data, uint32_t sizeBytes, Visitor &&visitor)
    {
        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            PackedGifPacketTag tag{};
            tag.lo = loadLE64(data + offset);
            tag.hi = loadLE64(data + offset + 8u);

            const uint8_t flg = static_cast<uint8_t>((tag.lo >> 58u) & 0x3u);
            if (flg != GIF_FMT_PACKED)
                return false;

            tag.nloop = static_cast<uint32_t>(tag.lo & 0x7FFFu);
            tag.nreg = static_cast<uint32_t>((tag.lo >> 60u) & 0xFu);
            if (tag.nreg == 0u)
                tag.nreg = 16u;

            const uint64_t payloadBytes64 =
                static_cast<uint64_t>(tag.nloop) * static_cast<uint64_t>(tag.nreg) * 16ull;
            if (payloadBytes64 > 0xFFFFFFFFull)
                return false;

            offset += 16u;
            const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);
            if (payloadBytes > sizeBytes - offset)
                return false;

            tag.payloadOffset = offset;
            for (uint32_t i = 0u; i < tag.nreg; ++i)
                tag.regs[i] = static_cast<uint8_t>((tag.hi >> (i * 4u)) & 0xFu);

            if (!visitor(tag))
                return false;

            offset += payloadBytes;
        }

        return offset == sizeBytes;
    }

    bool validatePackedGifPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        return visitPackedGifPacket(data, sizeBytes, [](const PackedGifPacketTag &)
                                    { return true; });
    }

    std::atomic<uint32_t> s_debugGifPacketCount{0};
    std::atomic<uint32_t> s_debugGsRegisterCount{0};
    std::atomic<uint32_t> s_debugGsPackedVertexCount{0};
    std::atomic<uint32_t> s_debugGsVertexKickCount{0};
    std::atomic<uint32_t> s_debugCopyRegCount{0};
    std::atomic<uint32_t> s_debugTexaWriteCount{0};
    std::atomic<uint32_t> s_debugCvFontUploadCount{0};
    std::atomic<uint32_t> s_debugLocalCopyCount{0};
}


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

GSContext &GS::activeContext()
{
    return m_ctx[m_prim.ctxt ? 1 : 0];
}

void GS::snapshotVRAM()
{
    // Presentation/debug snapshots run outside m_stateMutex so the EE can keep
    // feeding the GS while a backend performs host-side conversion. Keep the
    // selected backend alive and unswappable for the duration of the call.
    std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
    if (!m_backend)
        return;
    std::vector<uint8_t> snapshot;
    m_backend->Sync(GSSyncReason::DebugReadback);
    m_backend->SnapshotVram(snapshot);
    std::lock_guard<std::mutex> lock(m_snapshotMutex);
    m_displaySnapshot.swap(snapshot);
}

const uint8_t *GS::lockDisplaySnapshot(uint32_t &outSize)
{
    m_snapshotMutex.lock();
    if (m_displaySnapshot.empty())
    {
        outSize = 0;
        return nullptr;
    }

    outSize = static_cast<uint32_t>(m_displaySnapshot.size());
    return m_displaySnapshot.data();
}

GSDebugSnapshot GS::getDebugSnapshot() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    const_cast<GS *>(this)->settleMaterials();

    GSDebugSnapshot snapshot{};
    snapshot.ctx[0] = m_ctx[0];
    snapshot.ctx[1] = m_ctx[1];
    snapshot.prim = m_prim;
    snapshot.texa = m_texa;
    snapshot.texclut = m_texclut;
    snapshot.scanmsk = m_scanmsk;
    snapshot.dimx = m_dimx;
    snapshot.dthe = m_dthe;
    snapshot.colclamp = m_colclamp;
    snapshot.bitbltbuf = m_bitbltbuf;
    snapshot.trxpos = m_trxpos;
    snapshot.trxreg = m_trxreg;
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    snapshot.trxdir = transfer.direction;
    snapshot.transferX = transfer.x;
    snapshot.transferY = transfer.y;
    snapshot.transferTotalPixels = transfer.totalPixels;
    snapshot.transferCopiedPixels = transfer.copiedPixels;
    snapshot.lastDisplayBaseBytes = m_lastDisplayBaseBytes;
    snapshot.preferredDisplaySourceFrame = m_preferredDisplaySourceFrame;
    snapshot.preferredDisplayDestFbp = m_preferredDisplayDestFbp;
    snapshot.hasPreferredDisplaySource = m_hasPreferredDisplaySource;
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        snapshot.hostPresentationWidth = m_hostPresentationWidth;
        snapshot.hostPresentationHeight = m_hostPresentationHeight;
        snapshot.hostPresentationDisplayFbp = m_hostPresentationDisplayFbp;
        snapshot.hostPresentationSourceFbp = m_hostPresentationSourceFbp;
        snapshot.hostPresentationUsedPreferred = m_hostPresentationUsedPreferred;
        snapshot.hasHostPresentationFrame = m_hasHostPresentationFrame;
    }
    snapshot.localToHostPendingBytes = transfer.localToHostPendingBytes;
    return snapshot;
}

std::vector<GSDebugHistoryEntry> GS::getDebugHistory() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);

    std::vector<GSDebugHistoryEntry> out;
    out.reserve(m_debugHistoryCount);
    const size_t first = (m_debugHistoryWrite + kDebugHistoryCapacity - m_debugHistoryCount) % kDebugHistoryCapacity;
    for (size_t i = 0; i < m_debugHistoryCount; ++i)
    {
        out.push_back(m_debugHistory[(first + i) % kDebugHistoryCapacity]);
    }
    return out;
}

void GS::clearDebugHistory()
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;
}

bool GS::isDebugHistoryPaused() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_debugHistoryPaused;
}

void GS::setDebugHistoryPaused(bool paused)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryPaused = paused;
}

GSDebugHistoryEntry GS::makeDebugEventUnlocked(GSDebugEventKind kind) const
{
    GSDebugHistoryEntry entry{};
    entry.kind = kind;
    entry.prim = m_prim;
    const uint32_t ci = m_prim.ctxt ? 1u : 0u;
    entry.frame = m_ctx[ci].frame;
    entry.zbuf = m_ctx[ci].zbuf;
    entry.tex0 = m_ctx[ci].tex0;
    entry.scissor = m_ctx[ci].scissor;
    entry.test = m_ctx[ci].test;
    entry.alpha = m_ctx[ci].alpha;
    entry.bitbltbuf = m_bitbltbuf;
    entry.trxpos = m_trxpos;
    entry.trxreg = m_trxreg;
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    entry.trxdir = transfer.direction;
    entry.transferPixels = transfer.totalPixels;
    return entry;
}

void GS::recordDebugEventUnlocked(GSDebugHistoryEntry entry)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    const uint64_t tick = m_privRegs ? m_privRegs->vsyncTick.load(std::memory_order_acquire) : 0u;
    if (m_debugLastVsyncTick == UINT64_MAX)
    {
        m_debugLastVsyncTick = tick;
    }
    else if (tick != m_debugLastVsyncTick)
    {
        ++m_debugFrameIndex;
        m_debugLastVsyncTick = tick;
    }

    entry.seq = m_debugNextSeq++;
    entry.vsyncTick = tick;
    entry.frameIndex = m_debugFrameIndex;

    m_debugHistory[m_debugHistoryWrite] = entry;
    m_debugHistoryWrite = (m_debugHistoryWrite + 1u) % kDebugHistoryCapacity;
    if (m_debugHistoryCount < kDebugHistoryCapacity)
    {
        ++m_debugHistoryCount;
    }
}

void GS::recordGifTagDebugEventUnlocked(uint32_t sizeBytes, uint32_t nloop, uint8_t flg, uint32_t nreg)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::GifTag);
    entry.gifSizeBytes = sizeBytes;
    entry.gifNloop = nloop;
    entry.gifFlg = flg;
    entry.gifNreg = static_cast<uint8_t>(std::min<uint32_t>(nreg, 16u));
    recordDebugEventUnlocked(entry);
}

void GS::recordRegisterDebugEventUnlocked(uint8_t regAddr, uint64_t value)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    switch (regAddr)
    {
    case GS_REG_PRIM:
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    case GS_REG_TEXA:
    case GS_REG_TEXCLUT:
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    case GS_REG_BITBLTBUF:
    case GS_REG_TRXPOS:
    case GS_REG_TRXREG:
    case GS_REG_TRXDIR:
        break;
    default:
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Register);
    entry.reg = regAddr;
    entry.regValue = value;
    recordDebugEventUnlocked(entry);
}

void GS::recordDrawDebugEventUnlocked(int vertexCount)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    if (vertexCount <= 0)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Draw);
    entry.vertexCount = static_cast<uint32_t>(vertexCount);

    const int count = std::min(vertexCount, kMaxVerts);
    entry.xMin = entry.xMax = m_vtxQueue[0].x;
    entry.yMin = entry.yMax = m_vtxQueue[0].y;
    entry.zMin = entry.zMax = m_vtxQueue[0].z;
    entry.aMin = entry.aMax = m_vtxQueue[0].a;

    for (int i = 1; i < count; ++i)
    {
        const GSVertex &v = m_vtxQueue[i];
        entry.xMin = std::min(entry.xMin, v.x);
        entry.xMax = std::max(entry.xMax, v.x);
        entry.yMin = std::min(entry.yMin, v.y);
        entry.yMax = std::max(entry.yMax, v.y);
        entry.zMin = std::min(entry.zMin, v.z);
        entry.zMax = std::max(entry.zMax, v.z);
        entry.aMin = std::min(entry.aMin, v.a);
        entry.aMax = std::max(entry.aMax, v.a);
    }

    recordDebugEventUnlocked(entry);
}

void GS::recordTransferDebugEventUnlocked()
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Transfer);
    entry.transferPixels = m_backend ? m_backend->GetTransferSnapshot().totalPixels : 0u;
    recordDebugEventUnlocked(entry);
}

void GS::recordPresentDebugEventUnlocked(uint32_t displayFbp, uint32_t sourceFbp, uint32_t width, uint32_t height, bool usedPreferred)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Present);
    entry.displayFbp = displayFbp;
    entry.sourceFbp = sourceFbp;
    entry.width = width;
    entry.height = height;
    entry.usedPreferred = usedPreferred;
    recordDebugEventUnlocked(entry);
}

bool GS::getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_hasPreferredDisplaySource)
    {
        outSource = {};
        outDestFbp = 0u;
        return false;
    }

    outSource = m_preferredDisplaySourceFrame;
    outDestFbp = m_preferredDisplayDestFbp;
    return true;
}

void GS::unlockDisplaySnapshot()
{
    m_snapshotMutex.unlock();
}

uint32_t GS::getLastDisplayBaseBytes() const
{
    return m_lastDisplayBaseBytes;
}

void GS::refreshDisplaySnapshot()
{
    snapshotVRAM();
}

GSPresentationRequest GS::buildPresentationRequestUnlocked() const
{
    GSPresentationRequest request{};
    if (!m_privRegs)
        return request;
    request.pmode = m_privRegs->pmode;
    request.smode2 = m_privRegs->smode2;
    request.dispfb1 = m_privRegs->dispfb1;
    request.display1 = m_privRegs->display1;
    request.dispfb2 = m_privRegs->dispfb2;
    request.display2 = m_privRegs->display2;
    request.bgcolor = m_privRegs->bgcolor;
    request.vsyncTick = m_privRegs->vsyncTick.load(std::memory_order_acquire);
    request.contextFrames[0] = m_ctx[0].frame;
    request.contextFrames[1] = m_ctx[1].frame;
    request.preferredSource = m_preferredDisplaySourceFrame;
    request.preferredDestFbp = m_preferredDisplayDestFbp;
    request.hasPreferredSource = m_hasPreferredDisplaySource;
    return request;
}

void GS::latchHostPresentationFrame()
{
    GSPresentationRequest request{};
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        settleMaterials();
        if (!m_backend || !m_privRegs)
        {
            std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
            m_hostPresentationFrame.clear();
            m_hasHostPresentationFrame = false;
            m_hostPresentationWidth = m_hostPresentationHeight = 0u;
            return;
        }
        request = buildPresentationRequestUnlocked();
    }

    PresentationFrame frame{};
    {
        std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
        if (m_backend)
        {
            m_backend->Flush();
            m_backend->Sync(GSSyncReason::Presentation);
            frame = m_backend->Present(request);
        }
    }

    const bool hasFrame = static_cast<bool>(frame);
    const uint32_t displayFbp = frame.displayFbp;
    const uint32_t sourceFbp = frame.sourceFbp;
    const uint32_t width = frame.width;
    const uint32_t height = frame.height;
    const bool usedPreferred = frame.usedPreferred;
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame = std::move(frame.pixels);
        m_hostPresentationWidth = width;
        m_hostPresentationHeight = height;
        m_hostPresentationDisplayFbp = displayFbp;
        m_hostPresentationSourceFbp = sourceFbp;
        m_hostPresentationUsedPreferred = usedPreferred;
        m_hasHostPresentationFrame = hasFrame;
    }

    if (hasFrame)
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        recordPresentDebugEventUnlocked(displayFbp, sourceFbp, width, height, usedPreferred);
    }
}

bool GS::copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp,
                                          uint32_t *outSourceFbp,
                                          bool *outUsedPreferred) const
{
    std::lock_guard<std::mutex> lock(m_presentationMutex);
    if (!m_hasHostPresentationFrame || m_hostPresentationFrame.empty())
    {
        outPixels.clear();
        outWidth = 0u;
        outHeight = 0u;
        if (outDisplayFbp)
            *outDisplayFbp = 0u;
        if (outSourceFbp)
            *outSourceFbp = 0u;
        if (outUsedPreferred)
            *outUsedPreferred = false;
        return false;
    }

    outWidth = m_hostPresentationWidth;
    outHeight = m_hostPresentationHeight;
    if (outDisplayFbp)
        *outDisplayFbp = m_hostPresentationDisplayFbp;
    if (outSourceFbp)
        *outSourceFbp = m_hostPresentationSourceFbp;
    if (outUsedPreferred)
        *outUsedPreferred = m_hostPresentationUsedPreferred;

    const size_t packedRowBytes = static_cast<size_t>(outWidth) * 4u;
    outPixels.resize(packedRowBytes * static_cast<size_t>(outHeight));
    if (outWidth != 0u && outHeight != 0u)
    {
        // [legendia] A frame packed at its own width (the GPU backend's scanout, 1280 wide at double resolution) is
        // read at that pitch; only the CPU backend's frames are stored at the 640-pixel host width.
        const bool packed = m_hostPresentationFrame.size() == packedRowBytes * static_cast<size_t>(outHeight);
        const size_t sourceRowBytes = packed ? packedRowBytes : static_cast<size_t>(kHostFrameWidth) * 4u;
        for (uint32_t y = 0; y < outHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * sourceRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * packedRowBytes;
            if (srcOffset + packedRowBytes > m_hostPresentationFrame.size() ||
                dstOffset + packedRowBytes > outPixels.size())
            {
                outPixels.clear();
                outWidth = 0u;
                outHeight = 0u;
                if (outDisplayFbp)
                    *outDisplayFbp = 0u;
                if (outSourceFbp)
                    *outSourceFbp = 0u;
                if (outUsedPreferred)
                    *outUsedPreferred = false;
                return false;
            }

            std::memcpy(outPixels.data() + dstOffset,
                        m_hostPresentationFrame.data() + srcOffset,
                        packedRowBytes);
        }
    }
    return true;
}

// [legendia] PS2X_GS_DUMP (see gs_frontend.h). The dump records what the GS receives, as GIF packets: the packets
// themselves, and the few register writes and image uploads that reach it outside a packet, rebuilt as packets.
uint64_t g_legendiaRawStreamHash = 1469598103934665603ull; // [legendia] [rawhash] (EeSchedulerEvents.cpp): the stream the renderer receives
// Only with the hash log on (PS2X_RAM_HASH_EVERY, as [gshash]): hashing every packet costs the feed thread ~3 %.
static const bool g_legendiaRawHashOn = std::getenv("PS2X_RAM_HASH_EVERY") != nullptr;

namespace
{
    struct LegendiaGsDump
    {
        std::string dir;
        uint64_t first = 0, count = 0;
        uint64_t every = 0;  // [legendia] with every: a dump of count vblanks every `every` vblanks, in <base>/vNNNNNN
        std::string base;
        bool configured = false;
        std::FILE *file = nullptr;
        uint64_t frame = 0; // vblanks written since the start
        uint64_t clears = 0;
        std::vector<uint8_t> vram;
    };

    LegendiaGsDump &gsDump()
    {
        static LegendiaGsDump d = []()
        {
            LegendiaGsDump r;
            if (const char *v = std::getenv("PS2X_GS_DUMP"))
            {
                const std::string text(v);
                const size_t c1 = text.find(',');
                const size_t c2 = c1 == std::string::npos ? c1 : text.find(',', c1 + 1);
                if (c2 != std::string::npos)
                {
                    r.dir = text.substr(0, c1);
                    r.first = std::strtoull(text.c_str() + c1 + 1, nullptr, 10);
                    r.count = std::strtoull(text.c_str() + c2 + 1, nullptr, 10);
                    r.configured = r.count != 0u;
                    const size_t c3 = text.find(',', c2 + 1);
                    if (c3 != std::string::npos)
                    {
                        r.every = std::strtoull(text.c_str() + c3 + 1, nullptr, 10);
                        r.base = r.dir;
                        char sub[32];
                        std::snprintf(sub, sizeof(sub), "/v%06llu", static_cast<unsigned long long>(r.first));
                        r.dir = r.base + sub;
                    }
                }
            }
            return r;
        }();
        return d;
    }

    void dumpWrite(const void *data, size_t size)
    {
        if (gsDump().file)
            std::fwrite(data, 1, size, gsDump().file);
    }
    template <typename T>
    void dumpPut(T v)
    {
        dumpWrite(&v, sizeof(v));
    }

    GSRasterBackend *g_rawSink = nullptr; // [legendia] the backend when it WantsRawStream (set under the GS state mutex)

    bool rawActive()
    {
        return gsDump().file || g_rawSink;
    }

    // The frontend takes every packet as starting with a GIF tag and drops what a tag announces beyond the packet's
    // end (GifArbiter and the DMA paths hand over IMAGE transfers in slices, each with its own tag: e.g. the setup
    // chunk ends with an IMAGE tag for 1280 qwords and no data, and the next packet repeats the tag with the data).
    // A GS that keeps tag state across packets, as paraLLEl-GS and the hardware do, would read the next packet's tag
    // as image data. So the raw stream gets the same meaning: the last tag's NLOOP is cut to the loops the packet
    // holds. Returns the bytes to pass on (whole qwords).
    // [legendia] Write false: only finds out whether the packet needs a change (the return value is then 0 when it
    // does, else the size it keeps), so dumpTransfer copies only the rare packet whose last tag is cut.
    template <bool Write = true>
    uint32_t normalizeGifPacketT(std::conditional_t<Write, uint8_t *, const uint8_t *> data, uint32_t sizeBytes)
    {
        uint32_t off = 0;
        while (off + 16u <= sizeBytes)
        {
            uint64_t lo;
            std::memcpy(&lo, data + off, 8);
            const uint32_t tagAt = off;
            off += 16u;
            const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu);
            const uint32_t flg = static_cast<uint32_t>((lo >> 58) & 3u);
            uint32_t nreg = static_cast<uint32_t>((lo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;
            const uint32_t left = sizeBytes - off;
            uint32_t loops = nloop;
            uint32_t bytes;
            if (flg == 0u)
            {
                loops = std::min<uint32_t>(nloop, left / (nreg * 16u));
                bytes = loops * nreg * 16u;
            }
            else if (flg == 1u)
            {
                auto need = [&](uint32_t n) { return ((n * nreg + 1u) / 2u) * 16u; };
                while (loops > 0u && need(loops) > left)
                    --loops;
                bytes = need(loops);
            }
            else
            {
                loops = std::min<uint32_t>(nloop, left / 16u);
                bytes = loops * 16u;
            }
            if (loops != nloop)
            {
                if constexpr (!Write)
                    return 0u;
                else
                {
                    lo = (lo & ~0x7FFFull) | loops;
                    std::memcpy(data + tagAt, &lo, 8);
                    return off + bytes;
                }
            }
            off += bytes;
        }
        return off > sizeBytes ? sizeBytes & ~15u : off;
    }
    uint32_t normalizeGifPacket(uint8_t *data, uint32_t sizeBytes) { return normalizeGifPacketT<true>(data, sizeBytes); }

    // A GIF packet as the GS received it: to the dump (transfer packet on GIF path index 2, path 3; paraLLEl-GS keeps a
    // tag state per path index) and to a backend that renders from the raw stream.
    // [legendia] A frontend run inside a renderer's own thread (the PC renderer's, gs_parallel_worker.cpp) is not the
    // game's: it never forwards packets to the raw sink (that is the renderer itself) or writes the GS dump.
    thread_local bool t_innerFrontend = false;

    void dumpTransfer(const uint8_t *dataIn, uint32_t sizeBytes)
    {
        if (sizeBytes < 16u || t_innerFrontend || !rawActive())
            return;
        sizeBytes &= ~15u;
        // [legendia] Most packets are whole: passed on as they are; only a cut one is copied and its tag fixed.
        const uint8_t *data = dataIn;
        if (const uint32_t whole = normalizeGifPacketT<false>(dataIn, sizeBytes); whole != 0u)
            sizeBytes = whole;
        else
        {
            static thread_local std::vector<uint8_t> scratch;
            scratch.assign(dataIn, dataIn + sizeBytes);
            sizeBytes = normalizeGifPacket(scratch.data(), sizeBytes);
            data = scratch.data();
        }
        if (sizeBytes == 0u)
            return;
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
            {
                uint64_t h = g_legendiaRawStreamHash;
                for (uint32_t i = 0; i < sizeBytes; i += 8u)
                {
                    uint64_t w;
                    std::memcpy(&w, data + i, 8);
                    h = (h ^ w) * 1099511628211ull;
                }
                g_legendiaRawStreamHash = h;
            }
            g_rawSink->RawPacket(data, sizeBytes);
        }
        if (!gsDump().file)
            return;
        dumpPut<uint8_t>(0u);
        dumpPut<uint8_t>(2u);
        dumpPut<uint32_t>(sizeBytes);
        dumpWrite(data, sizeBytes);
    }

    void dumpAdWrites(const uint8_t *regs, const uint64_t *values, uint32_t n)
    {
        std::vector<uint64_t> q;
        q.reserve(2u + 2u * n);
        q.push_back(static_cast<uint64_t>(n) | (1ull << 15) | (1ull << 60)); // NLOOP n, EOP, PACKED, NREG 1
        q.push_back(0xEull);                                                  // A+D
        for (uint32_t i = 0; i < n; ++i)
        {
            q.push_back(values[i]);
            q.push_back(regs[i]);
        }
        dumpTransfer(reinterpret_cast<const uint8_t *>(q.data()), static_cast<uint32_t>(q.size() * 8u));
    }

    void dumpImage(const uint8_t *data, uint32_t sizeBytes)
    {
        std::vector<uint8_t> packet;
        uint32_t done = 0;
        while (done < sizeBytes)
        {
            const uint32_t qwords = std::min<uint32_t>((sizeBytes - done + 15u) / 16u, 0x7FFFu);
            const uint32_t bytes = std::min<uint32_t>(qwords * 16u, sizeBytes - done);
            const bool last = done + bytes >= sizeBytes;
            const uint64_t tag[2] = {static_cast<uint64_t>(qwords) | (last ? (1ull << 15) : 0ull) | (2ull << 58), 0ull};
            packet.assign(16u + qwords * 16u, 0u);
            std::memcpy(packet.data(), tag, 16u);
            std::memcpy(packet.data() + 16u, data + done, bytes);
            dumpTransfer(packet.data(), static_cast<uint32_t>(packet.size()));
            done += bytes;
        }
    }
}

void GS::legendiaSnapshotVram(std::vector<uint8_t> &out)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (m_backend)
        m_backend->SnapshotVram(out);
}

void GS::legendiaDumpVsync(uint64_t vsyncTick)
{
    settleMaterials();
    LegendiaGsDump &d = gsDump();
    if (!d.configured && !g_rawSink)
        return;
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_backend)
        return;

    // The 8 KB privileged register block as paraLLEl-GS lays it out (PrivRegisterState).
    auto privBlock = [&]()
    {
        std::vector<uint64_t> priv(0x400u, 0u);
        if (m_privRegs)
        {
            const GSRegisters &g = *m_privRegs;
            const uint64_t lo[15] = {g.pmode, g.smode1, g.smode2, g.srfsh, g.synch1, g.synch2, g.syncv, g.dispfb1,
                                     g.display1, g.dispfb2, g.display2, g.extbuf, g.extdata, g.extwrite, g.bgcolor};
            for (uint32_t i = 0; i < 15u; ++i)
                priv[i * 2u] = lo[i];
            priv[0x200u + 0u] = g.csr.load(std::memory_order_relaxed);
            priv[0x200u + 2u] = g.imr;
            priv[0x200u + 8u] = g.busdir;
            priv[0x200u + 16u] = g.siglblid;
        }
        return priv;
    };

    if (g_rawSink)
    {
        const std::vector<uint64_t> priv = privBlock();
        g_rawSink->RawVSync(priv.data(), static_cast<uint8_t>((priv[0x200u] >> 13) & 1u));
    }
    if (!d.configured)
        return;

    if (!d.file)
    {
        if (vsyncTick != d.first)
            return;
        std::error_code ec;
        std::filesystem::create_directories(d.dir, ec);
        d.file = std::fopen((d.dir + "/dump.gs").c_str(), "wb");
        {
            // [legendia] The GPU model path: a dump must hold every mesh its commands draw, so the VU1 side forgets which
            // slots are filled (as for a new pool) and sends each mesh again. (The slots are then refilled while draws
            // of the frames before may still read them: a frame of the game's own picture can be wrong while dumping.)
            extern std::atomic<uint32_t> g_legendiaModelPoolGen;
            g_legendiaModelPoolGen.fetch_add(1u, std::memory_order_relaxed);
        }
        if (!d.file)
        {
            std::fprintf(stderr, "[gs dump] cannot create %s/dump.gs\n", d.dir.c_str());
            d.configured = false;
            return;
        }
        m_backend->SnapshotVram(d.vram);
        d.vram.resize(m_localMemorySize);

        // Header as GSDumpGenerator::init writes it (state version 8 register layout).
        dumpPut<uint32_t>(UINT32_MAX);
        const uint32_t header[9] = {9u, static_cast<uint32_t>(m_localMemorySize + (18 + 12 * 2) * 8 + 7 * 4 + 4 * 5 * 4 + 4), 0, 0, 0, 0, 0, 0, 0};
        dumpPut<uint32_t>(sizeof(header));
        dumpWrite(header, sizeof(header));
        const uint64_t *r = m_legendiaRawRegs;
        dumpPut<uint32_t>(8u);
        // PRIM PRMODECONT TEXCLUT SCANMSK TEXA FOGCOL DIMX DTHE COLCLAMP PABE BITBLTBUF TRXDIR TRXPOS TRXREG
        const uint8_t general[14] = {0x00, 0x1a, 0x1c, 0x22, 0x3b, 0x3d, 0x44, 0x45, 0x46, 0x49, 0x50, 0x53, 0x51, 0x52};
        for (uint8_t a : general)
            dumpPut<uint64_t>(r[a]);
        dumpPut<uint64_t>(r[0x52]); // dummy
        // XYOFFSET TEX0 TEX1 CLAMP MIPTBP1 MIPTBP2 SCISSOR ALPHA TEST FBA FRAME ZBUF, context 1 then 2
        const uint8_t perContext[12] = {0x18, 0x06, 0x14, 0x08, 0x34, 0x36, 0x40, 0x42, 0x47, 0x4a, 0x4c, 0x4e};
        for (int ctx = 0; ctx < 2; ++ctx)
            for (uint8_t a : perContext)
                dumpPut<uint64_t>(r[a + ctx]);
        uint32_t qBits = 0;
        std::memcpy(&qBits, &m_curQ, 4);
        dumpPut<uint64_t>(static_cast<uint64_t>(m_curRgba) | (static_cast<uint64_t>(qBits) << 32));
        dumpPut<uint64_t>(m_curSt);
        dumpPut<uint32_t>(m_curUv);
        dumpPut<uint32_t>(0u); // FOG (the format keeps only its low word)
        dumpPut<uint64_t>(0u); // XYZ
        dumpPut<uint32_t>(UINT32_MAX);
        dumpPut<uint32_t>(UINT32_MAX);
        dumpPut<uint32_t>(0u);
        dumpPut<uint32_t>(0u);
        dumpWrite(d.vram.data(), m_localMemorySize);
        for (int i = 0; i < 4; ++i) // GIF paths: idle at a packet boundary
        {
            const uint64_t tag[2] = {0u, 0u};
            dumpWrite(tag, sizeof(tag));
            dumpPut<uint32_t>(0u);
        }
        dumpPut<float>(m_curQ);
        const std::vector<uint64_t> priv = privBlock();
        dumpWrite(priv.data(), priv.size() * 8u);
        d.frame = 0;
        std::fprintf(stderr, "[gs dump] started at vblank %llu -> %s\n", static_cast<unsigned long long>(vsyncTick), d.dir.c_str());
        return;
    }

    const std::vector<uint64_t> priv = privBlock();
    dumpPut<uint8_t>(3u);
    dumpWrite(priv.data(), priv.size() * 8u);
    dumpPut<uint8_t>(1u);
    dumpPut<uint8_t>(static_cast<uint8_t>((priv[0x200u] >> 13) & 1u));
    m_backend->SnapshotVram(d.vram);
    char name[64];
    std::snprintf(name, sizeof(name), "/ref_%05llu.bin", static_cast<unsigned long long>(d.frame));
    if (std::FILE *f = std::fopen((d.dir + name).c_str(), "wb"))
    {
        std::fwrite(d.vram.data(), 1, std::min<size_t>(d.vram.size(), m_localMemorySize), f);
        std::fclose(f);
    }
    if (++d.frame >= d.count)
    {
        std::fclose(d.file);
        d.file = nullptr;
        d.configured = false;
        std::fprintf(stderr, "[gs dump] done: %llu vblanks, %llu framebuffer clears outside the stream (not in the dump)\n",
                     static_cast<unsigned long long>(d.frame), static_cast<unsigned long long>(d.clears));
        if (d.every != 0u)
        {
            d.first += d.every;
            char sub[32];
            std::snprintf(sub, sizeof(sub), "/v%06llu", static_cast<unsigned long long>(d.first));
            d.dir = d.base + sub;
            d.clears = 0;
            d.configured = true;
        }
    }
}

// [legendia] Frame interpolation: a packet for the shadow GS from the shadow thread, straight to the raw backend
// (normalized like every raw packet), without the frontend's state or lock.
void legendiaShadowRawPacket(const uint8_t *dataIn, uint32_t sizeBytes)
{
    GSRasterBackend *sink = g_rawSink;
    if (!sink || sizeBytes < 16u)
        return;
    static thread_local std::vector<uint8_t> scratch;
    scratch.assign(dataIn, dataIn + (sizeBytes & ~15u));
    const uint32_t n = normalizeGifPacket(scratch.data(), static_cast<uint32_t>(scratch.size()));
    if (n != 0u)
        sink->RawPacket(scratch.data(), n);
}

// A model command in the [rawhash]: what it draws, not how it was made. Left out: the mesh's place in the renderer's pool
// (its words count instead), and what pc_model.comp does not read for the variant and its passes. Those fields hold
// whatever stood in the game's memory (old DMA tags among it), which depends on where its chain lies.
static uint64_t modelCommandHash(uint64_t hash, const uint8_t *data, const ps2x::model::BlockHdr &h)
{
    namespace model = ps2x::model;
    static std::vector<uint32_t> s_meshes;
    if (s_meshes.empty())
        s_meshes.resize(static_cast<size_t>(model::kMeshSlots) * model::kSlotWords);
    uint32_t *const mesh = s_meshes.data() + static_cast<size_t>(h.slot) * model::kSlotWords;
    if (h.define)
        std::memcpy(mesh, data + h.meshAt, h.n * model::kVertexWords * 4u);
    auto add = [&](uint32_t w) { hash = (hash ^ w) * 1099511628211ull; };
    auto word = [](const uint8_t *p)
    {
        uint32_t w;
        std::memcpy(&w, p, 4);
        return w;
    };
    const uint32_t at = static_cast<uint32_t>(sizeof(h)) + h.rows * 16u;
    uint32_t passes = 0u; // a bit per pass drawn
    for (uint32_t s = 0, p = at; s < h.sections; ++s)
    {
        const uint32_t w = word(data + p);
        p += 4u;
        add(w);
        if ((w >> 24) == model::kSectionDraw)
        {
            passes |= 1u << (w & 7u);
            add(word(data + p) & 0xFFFFu); // (the tag's bits 16..45 mean nothing)
            add(word(data + p + 4u) >> 14);
            p += 8u;
            continue;
        }
        for (uint32_t q = 0, regs = 0; q < (w & 0xFFFFFFu); ++q, p += 16u)
            if (regs == 0u) // a tag, its register writes after it
            {
                regs = word(data + p) & 0x7FFFu;
                add(word(data + p) & 0xFFFFu);
            }
            else
            {
                --regs;
                add(word(data + p));
                add(word(data + p + 4u));
                add(word(data + p + 8u) & 0xFFu);
            }
    }
    const bool skinned = h.rows == model::kRowsSkinned, normals = h.variant != model::kUnlit;
    const bool lit = h.variant >= model::kFull ? (h.flags & model::kHdrLit) != 0u : normals;
    add(h.n | (static_cast<uint32_t>(h.variant) << 8) | (static_cast<uint32_t>(h.sections) << 16) | (static_cast<uint32_t>(h.flags) << 24));
    if ((h.flags & model::kHdrBackFaces) != 0u)
        add(h.vi1);
    // The vertices: position and ADC bit, normal, colour, texture coordinates, weights and bones.
    uint64_t bones = 0u; // the rows the vertices name
    for (uint32_t k = 0; k < h.n; ++k)
    {
        const uint32_t *const v = mesh + k * model::kVertexWords;
        for (uint32_t i = 0; i < 24u; ++i)
            if (i < 3u || (i >= 8u && i < 14u) || (normals && i >= 4u && i < 7u) || (skinned && i >= 16u))
                add(v[i]);
        add(v[3] & 0x8000u);
        if (skinned)
            for (uint32_t b = 20u; b < 24u; ++b)
                if ((v[b] & 0xFFFFu) < 56u)
                    bones |= 0x7Full << (v[b] & 0xFFFFu);
    }
    const uint32_t light = 1u << model::kPassLight, fifth = 1u << model::kPassFifth, screen = 1u << model::kPassScreen;
    for (uint32_t r = 0; r < h.rows; ++r)
    {
        uint32_t lanes = 15u; // x, y, z, w
        if (r == 0u)
            lanes = (passes & (light | screen)) != 0u ? 11u : 8u;
        else if (r == 1u)
            lanes = (passes & (light | fifth)) != 0u ? 15u : 0u;
        else if (r == 2u || (r >= 16u && r < 20u))
            lanes = (passes & fifth) != 0u ? 15u : (passes & screen) != 0u && (r == 16u || (r == 2u && h.n == 24u)) ? 3u : 0u;
        else if (r == 3u)
            lanes = (passes & screen) != 0u ? 15u : 11u;
        else if (r == 4u || r == 6u)
            lanes = 0u;
        else if (r >= 7u && r < 11u)
            lanes = skinned ? 0u : 15u;
        else if (r >= 11u && r < 14u)
            lanes = skinned || !normals ? 0u : 7u;
        else if (r == model::kRowLimit)
            lanes = 7u;
        else if (r >= model::kRowLight && r < model::kRowConst)
            lanes = lit ? 7u : 0u;
        else if (r == model::kRowConst)
            lanes = (passes & ((1u << model::kPassXyz) | screen)) != 0u ? 15u : 0u;
        else if (r >= model::kRowBone)
            lanes = ((bones >> (r - model::kRowBone)) & 1u) != 0u ? ((r - model::kRowBone) % 7u < 4u ? 15u : 7u) : 0u;
        for (uint32_t i = 0; i < 4u; ++i)
            if ((lanes >> i) & 1u)
                add(word(data + sizeof(h) + r * 16u + i * 4u));
    }
    return hash;
}

// [legendia] The GPU model path (pc/model/model_draw.h): a model block's command, in the place of the GIF packet VU1
// kicks for it. The command's register writes go the way a packet's do; each primitive section becomes a model draw
// in the state the frontend has at that point. The vertices never pass through here: the frontend's vertex queue and
// its RGBAQ, ST and XYZ registers keep what the packets before left.
void GS::defineModelMesh(uint32_t slot, uint32_t n, const uint8_t *words)
{
    namespace model = ps2x::model;
    if (m_modelMesh.empty())
        m_modelMesh.resize(static_cast<size_t>(model::kMeshSlots) * model::kSlotWords);
    if (!m_modelExtents)
        m_modelExtents = std::shared_ptr<model::MeshExtents[]>(new model::MeshExtents[model::kMeshSlots]());
    if (n == 0u)
        return;
    uint32_t *mesh = m_modelMesh.data() + static_cast<size_t>(slot) * model::kSlotWords;
    std::memcpy(mesh, words, n * model::kVertexWords * 4u);
    model::meshExtents(n, mesh, m_modelExtents[slot]);
}

// PS2X_MODEL_EXTENTS_CHECK=1 (debug): a block's extents against the vertex by vertex form.
static bool modelExtentsChecked()
{
    static const bool s_check = std::getenv("PS2X_MODEL_EXTENTS_CHECK") != nullptr;
    return s_check;
}
static void checkModelExtents(const ps2x::model::BlockHdr &h, const uint32_t *rows, const uint32_t *mesh, const ps2x::model::Extents &e)
{
    namespace model = ps2x::model;
    if (!modelExtentsChecked())
        return;
    static uint64_t s_n = 0, s_skinned = 0, s_bad = 0;
    model::Extents r{};
    model::blockExtentsRef(h, rows, mesh, r);
    const bool same = r.minX == e.minX && r.minY == e.minY && r.maxX == e.maxX && r.maxY == e.maxY && r.aMin == e.aMin && r.aMax == e.aMax &&
                      r.uvMin[0] == e.uvMin[0] && r.uvMin[1] == e.uvMin[1] && r.uvMax[0] == e.uvMax[0] && r.uvMax[1] == e.uvMax[1];
    s_skinned += h.rows == model::kRowsSkinned ? 1u : 0u;
    if (!same && s_bad++ < 20u)
        std::fprintf(stderr, "[model extents] MISMATCH n=%u skinned=%d %d %d %d %d a %u %u / %d %d %d %d a %u %u\n", h.n, h.rows == model::kRowsSkinned, e.minX, e.minY, e.maxX,
                     e.maxY, e.aMin, e.aMax, r.minX, r.minY, r.maxX, r.maxY, r.aMin, r.aMax);
    if ((++s_n % 1000000u) == 0u)
        std::fprintf(stderr, "[model extents] checked=%llu (skinned %llu) mismatches=%llu\n", (unsigned long long)s_n, (unsigned long long)s_skinned, (unsigned long long)s_bad);
}

// A material's strips (pc/model/model_group.h). The register writes of the first strip are everyone's when the state
// each pass is drawn in does not depend on the strip before (every register written after a pass is also written before
// it); the renderer then gets the first strip's calls and repeats them for the others. PS2X_MODEL_GROUPS=0 (debug):
// always one command per strip.
// [legendia] Materials. A model group's register list (its command's sections) and the registers it leaves alone
// decide every call the group makes to the renderer: the palette loads and one draw state a pass. The first time a
// list is seen in a given surrounding it is run as before and those calls are kept, here and in the renderer
// (DefineModelMaterial). After that a group of it is one call (SubmitModelMaterial), and this frontend does not make
// the register writes at all: when something else needs its registers (settleMaterials) it takes what the groups
// left in them from the entries, which is the last one's surrounding and each one's own registers' last values.
// Between two known groups the surrounding is what the entry before left. The state generations are counted as if
// every write had been made, so the renderer gets the numbers it got before.
// PS2X_MODEL_MATERIALS=0: every group as before. PS2X_MODEL_MATERIALS_CHECK=1: a known group is run as before too and
// its calls compared with the kept ones.
struct GS::ModelMaterials
{
    // What a group's calls depend on beside its list.
    struct Ambient
    {
        GSContext ctx[2];
        GSPrimReg prim, primRegister, prmodeRegister;
        GSTexaReg texa;
        GSTexClutReg texclut;
        uint64_t scanmsk, dimx, dthe, colclamp;
        uint8_t prmodecont, pabe, fogR, fogG, fogB, curFog, pad[2];
    };
    struct Entry
    {
        uint64_t key = 0;
        bool used = false;
        uint32_t sections = 0, genSpan = 0;
        std::vector<uint8_t> bytes; // the sections
        Ambient before, after;
        uint64_t afterHash = 0;
        std::vector<GSModelMaterialOp> ops;
        // What the list leaves outside the surrounding: the registers it writes, as last written, and the vertex
        // registers' values.
        std::vector<std::pair<uint8_t, uint64_t>> raw;
        bool tag = false, prim = false, rgbaq = false, st = false, uv = false;
        uint32_t curRgba = 0, curUv = 0;
        uint64_t curSt = 0;
        float curQ = 1.0f;
    };
    static constexpr uint32_t kSlots = 4096u;
    std::vector<Entry> table = std::vector<Entry>(kSlots);
    std::vector<uint32_t> pending, settling;
    std::vector<GSModelMaterialOp> checkOps;
    uint64_t checked = 0, checkFailed = 0;

    static uint64_t hash(const void *data, size_t n, uint64_t h)
    {
        const uint8_t *b = static_cast<const uint8_t *>(data);
        for (; n >= 8u; b += 8, n -= 8u)
        {
            uint64_t w;
            std::memcpy(&w, b, 8);
            h = (h ^ w) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        if (n != 0u)
        {
            uint64_t w = 0;
            std::memcpy(&w, b, n);
            h = (h ^ w) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        return h;
    }
    static void capture(const GS &gs, Ambient &a)
    {
        std::memset(static_cast<void *>(&a), 0, sizeof(a));
        std::memcpy(static_cast<void *>(a.ctx), gs.m_ctx, sizeof(a.ctx));
        a.prim = gs.m_prim;
        a.primRegister = gs.m_primRegister;
        a.prmodeRegister = gs.m_prmodeRegister;
        a.texa.ta0 = gs.m_texa.ta0;
        a.texa.aem = gs.m_texa.aem;
        a.texa.ta1 = gs.m_texa.ta1;
        a.texclut.cbw = gs.m_texclut.cbw;
        a.texclut.cou = gs.m_texclut.cou;
        a.texclut.cov = gs.m_texclut.cov;
        a.scanmsk = gs.m_scanmsk;
        a.dimx = gs.m_dimx;
        a.dthe = gs.m_dthe;
        a.colclamp = gs.m_colclamp;
        a.prmodecont = gs.m_prmodecont;
        a.pabe = gs.m_pabe;
        a.fogR = gs.m_fogR;
        a.fogG = gs.m_fogG;
        a.fogB = gs.m_fogB;
        a.curFog = gs.m_curFog;
    }
    static void restore(GS &gs, const Ambient &a)
    {
        std::memcpy(static_cast<void *>(gs.m_ctx), a.ctx, sizeof(a.ctx));
        gs.m_prim = a.prim;
        gs.m_primRegister = a.primRegister;
        gs.m_prmodeRegister = a.prmodeRegister;
        gs.m_texa.ta0 = a.texa.ta0;
        gs.m_texa.aem = a.texa.aem;
        gs.m_texa.ta1 = a.texa.ta1;
        gs.m_texclut.cbw = a.texclut.cbw;
        gs.m_texclut.cou = a.texclut.cou;
        gs.m_texclut.cov = a.texclut.cov;
        gs.m_scanmsk = a.scanmsk;
        gs.m_dimx = a.dimx;
        gs.m_dthe = a.dthe;
        gs.m_colclamp = a.colclamp;
        gs.m_prmodecont = a.prmodecont != 0u;
        gs.m_pabe = a.pabe != 0u;
        gs.m_fogR = a.fogR;
        gs.m_fogG = a.fogG;
        gs.m_fogB = a.fogB;
        gs.m_curFog = a.curFog;
    }
    // The registers a list writes (a TEX2 is kept in its TEX0), and which of the vertex registers.
    static void written(Entry &e)
    {
        std::bitset<256> regs;
        e.tag = false;
        const uint8_t *p = e.bytes.data();
        for (uint32_t s = 0; s < e.sections; ++s)
        {
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            if ((w >> 24) != ps2x::model::kSectionState)
            {
                uint64_t tagLo;
                std::memcpy(&tagLo, p, 8);
                if ((tagLo >> 46) & 1u)
                    regs.set(GS_REG_PRIM);
                p += 8;
                continue;
            }
            for (uint32_t q = 0, value = w & 0xFFFFFFu; q < value; ++q)
            {
                uint64_t lo;
                std::memcpy(&lo, p, 8);
                p += 16;
                e.tag = true;
                if ((lo >> 46) & 1u)
                    regs.set(GS_REG_PRIM);
                for (uint32_t i = static_cast<uint32_t>(lo & 0x7FFFu); i != 0u; --i, ++q, p += 16)
                {
                    regs.set(p[8]);
                    if (p[8] == GS_REG_TEX2_1 || p[8] == GS_REG_TEX2_2)
                        regs.set(p[8] - GS_REG_TEX2_1 + GS_REG_TEX0_1);
                }
            }
        }
        e.prim = regs[GS_REG_PRIM];
        e.rgbaq = regs[GS_REG_RGBAQ];
        e.st = regs[GS_REG_ST];
        e.uv = regs[GS_REG_UV];
        e.raw.clear();
        for (uint32_t r = 0; r < 256u; ++r)
            if (regs[r])
                e.raw.emplace_back(static_cast<uint8_t>(r), 0u);
    }
    // The sections are register writes this path follows: A+D rows of the registers that set a draw's state. (A
    // vertex, a transfer or anything else that makes a call of its own: the group goes as before.)
    static bool plain(const uint8_t *p, const uint8_t *end, uint32_t sections)
    {
        static const std::bitset<256> s_ok = []()
        {
            std::bitset<256> b;
            for (const uint8_t r : {0x00, 0x01, 0x02, 0x03, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C,
                                    0x22, 0x34, 0x35, 0x36, 0x37, 0x3B, 0x3D, 0x3F, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
                                    0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F})
                b.set(r);
            return b;
        }();
        for (uint32_t s = 0; s < sections; ++s)
        {
            if (p + 4 > end)
                return false;
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            const uint32_t value = w & 0xFFFFFFu;
            if ((w >> 24) != ps2x::model::kSectionState)
            {
                p += 8;
                continue;
            }
            if (p + static_cast<size_t>(value) * 16u > end)
                return false;
            for (uint32_t q = 0; q < value;)
            {
                uint64_t lo, hi;
                std::memcpy(&lo, p + q * 16u, 8);
                std::memcpy(&hi, p + q * 16u + 8u, 8);
                const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu);
                if (((lo >> 58) & 3u) != 0u || ((lo >> 60) & 0xFu) != 1u || (hi & 0xFu) != 0xEu || q + 1u + nloop > value)
                    return false;
                for (uint32_t i = 1; i <= nloop; ++i)
                    if (!s_ok[p[(q + i) * 16u + 8u]])
                        return false;
                q += 1u + nloop;
            }
            p += value * 16u;
        }
        return p <= end;
    }
};

static const bool s_matLog = std::getenv("PS2X_MODEL_MATERIALS_LOG") != nullptr;
static thread_local uint64_t t_matTicks = 0, t_matGroups = 0, t_matChain = 0, t_matFresh = 0, t_matLearn = 0, t_matOther = 0, t_matSettle = 0;
static thread_local bool t_matInGroup = false;

// What the known groups that went on left in the registers, taken from their entries.
void GS::settleMaterialsNow()
{
    struct Time
    {
        const uint64_t t0 = s_matLog && !t_matInGroup ? __rdtsc() : 0u;
        ~Time()
        {
            if (t0 != 0u)
                t_matTicks += __rdtsc() - t0;
        }
    } time;
    ModelMaterials &m = *m_mat;
    m_matPending = false;
    ++t_matSettle;
    for (const uint32_t slot : m.pending)
    {
        const ModelMaterials::Entry &e = m.table[slot];
        for (const auto &[reg, value] : e.raw)
            m_legendiaRawRegs[reg] = value;
        if (e.tag)
            m_curQ = e.curQ;
        if (e.rgbaq)
            m_curRgba = e.curRgba;
        if (e.st)
            m_curSt = e.curSt;
        if (e.uv)
            m_curUv = e.curUv;
        if (e.prim)
            m_vtxCount = m_vtxIndex = 0;
    }
    ModelMaterials::restore(*this, m.table[m.pending.back()].after);
    m.pending.clear();
}

void GS::processModelGroup(const uint8_t *data, uint32_t sizeBytes)
{
    namespace model = ps2x::model;
    static const bool s_on = []() { const char *v = std::getenv("PS2X_MODEL_GROUPS"); return !v || std::atoi(v) != 0; }();
    model::GroupView g;
    if (!g.open(data, sizeBytes) || legendia_interp::target() == legendia_interp::Target::Shadow)
        return;
    const bool gameSide = !t_innerFrontend && rawActive();
    const uint8_t *const sectionsAt = g.command + sizeof(model::BlockHdr) + model::kRowsPlain * 16u;
    auto sections = [&](auto &&fn)
    {
        const uint8_t *p = sectionsAt, *const end = g.command + g.h.commandBytes;
        for (uint32_t s = 0; s < g.block.sections && p + 4 <= end; ++s)
        {
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            const uint32_t kind = w >> 24, value = w & 0xFFFFFFu, bytes = kind == model::kSectionState ? value * 16u : 8u;
            if (p + bytes > end)
                return;
            fn(kind, value, p);
            p += bytes;
        }
    };
    if (gameSide)
    {
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
                model::expandGroup(data, sizeBytes, m_modelMatrices, [&](const uint8_t *cmd, uint32_t)
                                   {
                                       model::BlockHdr h;
                                       std::memcpy(&h, cmd, sizeof(h));
                                       g_legendiaRawStreamHash = modelCommandHash(g_legendiaRawStreamHash, cmd, h); });
            g_rawSink->ModelPacket(data, sizeBytes);
        }
        if (leanStream())
        {
            if (g.h.strips != 0u)
                sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                         {
                             if (kind == model::kSectionState)
                                 observeGifPacketUnlocked(p, value * 16u); });
            return;
        }
        // (the whole frontend on the game's side: its registers follow, the draws are the renderer's)
        if (m_backend && g.h.strips != 0u)
            sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                     {
                         if (kind == model::kSectionState)
                         {
                             m_noRawForward = true;
                             processGIFPacket(p, value * 16u);
                             m_noRawForward = false;
                             return;
                         }
                         uint64_t tagLo;
                         std::memcpy(&tagLo, p, 8);
                         if ((tagLo >> 46) & 1u)
                             writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu); });
        return;
    }
    if (!m_backend)
        return;
    bool same = s_on;
    if (same && g.h.strips > 1u)
    {
        std::bitset<256> before, after;
        // (from the end: what is written after a pass has to be written before it)
        struct Section
        {
            bool draw;
            std::bitset<256> regs;
        };
        Section list[16];
        uint32_t count = 0u;
        bool whole = true;
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (count == 16u)
                     {
                         whole = false;
                         return;
                     }
                     Section &s = list[count++];
                     s = {};
                     s.draw = kind == model::kSectionDraw;
                     if (s.draw)
                         return;
                     for (uint32_t q = 0, regs = 0; q < value; ++q, p += 16)
                         if (regs == 0u)
                         {
                             uint32_t w;
                             std::memcpy(&w, p, 4);
                             regs = w & 0x7FFFu;
                         }
                         else
                         {
                             --regs;
                             s.regs.set(p[8]);
                         } });
        same = whole && count == g.block.sections;
        for (uint32_t i = 0; i < count && same; ++i)
            if (list[i].draw)
            {
                before.reset();
                after.reset();
                for (uint32_t k = 0; k < count; ++k)
                    (k < i ? before : after) |= list[k].regs;
                same = (after & ~before).none();
            }
    }
    if (!same)
    {
        // One command per strip.
        static std::atomic<uint64_t> s_split{0};
        if (s_on && s_split.fetch_add(1u, std::memory_order_relaxed) == 0u)
            std::fprintf(stderr, "[model groups] a material whose strips need their own register writes\n");
        settleMaterials();
        model::expandGroup(data, sizeBytes, m_modelMatrices, [&](const uint8_t *cmd, uint32_t bytes) { processModelPacket(cmd, bytes); });
        return;
    }
    g.take(m_modelMatrices);
    // For the renderer: GroupBlock, rows, strips with their extents, the new matrices, the new meshes.
    const uint32_t rowBytes = model::kRowsPlain * 16u, matrixBytes = g.h.matrices * model::kMatrixWords * 4u;
    const uint8_t *const end = data + g.h.bytes;
    const uint32_t meshBytes = static_cast<uint32_t>(end - g.meshes);
    const uint32_t stripsAt = static_cast<uint32_t>(sizeof(model::GroupBlock)) + rowBytes;
    const uint32_t blockBytes = stripsAt + g.h.strips * static_cast<uint32_t>(sizeof(model::GroupDraw)) + matrixBytes + meshBytes;
    m_modelBlock.resize((blockBytes + 3u) / 4u);
    uint8_t *const b = reinterpret_cast<uint8_t *>(m_modelBlock.data());
    if (g.h.strips != 0u)
        std::memcpy(b + sizeof(model::GroupBlock), g.command + sizeof(model::BlockHdr), rowBytes);
    const uint32_t *const rows = reinterpret_cast<const uint32_t *>(b + sizeof(model::GroupBlock));
    const uint8_t *mesh = g.meshes;
    uint32_t strips = 0u;
    static const float s_none[model::kMatrixWords] = {};
    for (uint32_t i = 0; i < g.h.strips; ++i)
    {
        model::GroupDraw d{};
        d.s = g.strip(i);
        const uint32_t bytes = d.s.n * model::kVertexWords * 4u;
        if (d.s.slot >= model::kMeshSlots || d.s.n > model::kMaxVerts || (d.s.define && mesh + bytes > end))
            return;
        if (d.s.define || m_modelMesh.empty())
            defineModelMesh(d.s.slot, d.s.define ? d.s.n : 0u, mesh);
        if (d.s.define)
            mesh += bytes;
        const float *mats[8];
        for (uint32_t k = 0; k < 8u; ++k)
        {
            const size_t at = static_cast<size_t>(d.s.matrix[k]) * model::kMatrixWords;
            mats[k] = k < std::max<uint32_t>(d.s.bones, 1u) && at + model::kMatrixWords <= m_modelMatrices.size() ? m_modelMatrices.data() + at : s_none;
        }
        model::BlockHdr h = g.block;
        h.n = d.s.n;
        const bool known = model::blockExtents(h, rows, mats, m_modelExtents[d.s.slot], d.e);
        if (!known || modelExtentsChecked())
        {
            // (the block with rows of its own)
            uint32_t all[model::kRowsSkinned * 4u];
            std::memcpy(all, rows, rowBytes);
            if (h.rows == model::kRowsSkinned)
                for (uint32_t k = 0; k < 8u; ++k)
                    std::memcpy(all + (model::kRowBone + 7u * k) * 4u, mats[k], model::kMatrixWords * 4u);
            else
                std::memcpy(all + (model::kRowBlock + 7u) * 4u, mats[0], model::kMatrixWords * 4u);
            const uint32_t *const words = m_modelMesh.data() + static_cast<size_t>(d.s.slot) * model::kSlotWords;
            if (!known)
                model::blockExtentsRef(h, all, words, d.e);
            checkModelExtents(h, all, words, d.e);
        }
        std::memcpy(b + stripsAt + strips++ * sizeof(d), &d, sizeof(d));
    }
    model::GroupBlock gb{};
    gb.hdr = g.block;
    gb.strips = strips;
    gb.matrixFirst = g.h.matrixFirst;
    gb.matrices = g.h.matrices;
    std::memcpy(b, &gb, sizeof(gb));
    uint8_t *const tail = b + stripsAt + strips * sizeof(model::GroupDraw);
    if (matrixBytes != 0u)
        std::memcpy(tail, g.matrices, matrixBytes);
    if (meshBytes != 0u)
        std::memcpy(tail + matrixBytes, g.meshes, meshBytes);
    flushSeries();
    // The material: known (one call), to be learned, or as before.
    static const int s_materials = []() { const char *v = std::getenv("PS2X_MODEL_MATERIALS"); return v ? std::atoi(v) : 1; }();
    static const bool s_check = std::getenv("PS2X_MODEL_MATERIALS_CHECK") != nullptr;
    using Materials = ModelMaterials;
    Materials::Entry *known = nullptr, *learn = nullptr;
    uint32_t slot = 0u;
    const uint32_t sectionBytes = static_cast<uint32_t>(g.command + g.h.commandBytes - sectionsAt);
    if (strips != 0u && s_materials != 0 && m_backend->WantsModelMaterials() && m_debugHistoryPaused && m_hwreg.empty() && !m_matLearn)
    {
        if (!m_mat)
            m_mat = std::make_shared<Materials>();
        Materials &m = *m_mat;
        const uint64_t listHash = Materials::hash(sectionsAt, sectionBytes, g.block.sections);
        auto find = [&](const Materials::Ambient &a, uint64_t aHash)
        {
            const uint64_t key = listHash ^ (aHash * 0xD6E8FEB86659FD93ull);
            slot = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ull) >> 52);
            Materials::Entry &e = m.table[slot];
            if (e.used && e.key == key && e.sections == g.block.sections && e.bytes.size() == sectionBytes &&
                std::memcmp(e.bytes.data(), sectionsAt, sectionBytes) == 0 && std::memcmp(&e.before, &a, sizeof(a)) == 0)
                return &e;
            return static_cast<Materials::Entry *>(nullptr);
        };
        if (m_matPending)
        {
            const Materials::Entry &last = m.table[m.pending.back()];
            known = find(last.after, last.afterHash);
            t_matChain += known != nullptr;
        }
        if (!known)
        {
            settleMaterials();
            Materials::Ambient a;
            Materials::capture(*this, a);
            const uint64_t aHash = Materials::hash(&a, sizeof(a), 1u);
            known = find(a, aHash);
            t_matFresh += known != nullptr;
            if (!known && Materials::plain(sectionsAt, sectionsAt + sectionBytes, g.block.sections))
            {
                ++t_matLearn;
                learn = &m.table[slot];
                learn->used = false;
                learn->key = listHash ^ (aHash * 0xD6E8FEB86659FD93ull);
                learn->sections = g.block.sections;
                learn->bytes.assign(sectionsAt, sectionsAt + sectionBytes);
                learn->before = a;
                learn->ops.clear();
            }
        }
        if (known && s_check)
        {
            // (as before, and compared)
            settleMaterials();
            m.checkOps.clear();
        }
        else if (known)
        {
            m_backend->SubmitModelMaterial(b, blockBytes, slot, m_drawStateGen);
            m_drawStateGen += known->genSpan;
            m.pending.push_back(slot);
            m_matPending = true;
            return;
        }
    }
    else
        settleMaterials();
    m_backend->SubmitModelGroup(b, blockBytes);
    if (strips == 0u)
        return;
    m_matGen0 = m_drawStateGen;
    m_matLearn = learn ? &learn->ops : known ? &m_mat->checkOps : nullptr;
    sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
             {
                 if (kind == model::kSectionState)
                 {
                     processGIFPacket(p, value * 16u);
                     return;
                 }
                 uint64_t tagLo;
                 std::memcpy(&tagLo, p, 8);
                 if ((tagLo >> 46) & 1u)
                     writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu);
                 flushSeries();
                 const uint32_t passAndFog = (value & 0xFFu) | (static_cast<uint32_t>(m_curFog) << 8);
                 if (!m_matLearn)
                 {
                     m_backend->SubmitModelDraw(buildDrawState(), m_drawStateGen, passAndFog);
                     return;
                 }
                 GSModelMaterialOp &op = m_matLearn->emplace_back();
                 std::memset(static_cast<void *>(&op), 0, sizeof(op));
                 op.state = buildDrawState();
                 op.kind = GSModelMaterialOp::kDraw;
                 op.gen = static_cast<uint32_t>(m_drawStateGen - m_matGen0);
                 op.passAndFog = passAndFog;
                 m_backend->SubmitModelDraw(op.state, m_drawStateGen, passAndFog); });
    m_matLearn = nullptr;
    m_backend->EndModelGroup();
    if (learn)
    {
        learn->genSpan = static_cast<uint32_t>(m_drawStateGen - m_matGen0);
        Materials::capture(*this, learn->after);
        learn->afterHash = Materials::hash(&learn->after, sizeof(learn->after), 1u);
        Materials::written(*learn);
        for (auto &[reg, value] : learn->raw)
            value = m_legendiaRawRegs[reg];
        learn->curRgba = m_curRgba;
        learn->curUv = m_curUv;
        learn->curSt = m_curSt;
        learn->curQ = m_curQ;
        m_backend->DefineModelMaterial(slot, learn->ops.data(), static_cast<uint32_t>(learn->ops.size() * sizeof(GSModelMaterialOp)));
        learn->used = true;
    }
    else if (known)
    {
        Materials &m = *m_mat;
        Materials::Ambient after;
        Materials::capture(*this, after);
        bool left = (!known->tag || std::memcmp(&m_curQ, &known->curQ, 4) == 0) && (!known->rgbaq || m_curRgba == known->curRgba) &&
                    (!known->st || m_curSt == known->curSt) && (!known->uv || m_curUv == known->curUv) && (!known->prim || (m_vtxCount == 0 && m_vtxIndex == 0));
        for (const auto &[reg, value] : known->raw)
            left = left && m_legendiaRawRegs[reg] == value;
        const bool same = left && m.checkOps.size() == known->ops.size() && known->genSpan == static_cast<uint32_t>(m_drawStateGen - m_matGen0) &&
                          std::memcmp(&after, &known->after, sizeof(after)) == 0 &&
                          (m.checkOps.empty() || std::memcmp(static_cast<const void *>(m.checkOps.data()), static_cast<const void *>(known->ops.data()), m.checkOps.size() * sizeof(GSModelMaterialOp)) == 0);
        ++m.checked;
        if (!same && m.checkFailed++ < 16u)
            std::fprintf(stderr, "[model materials] check: a known group's calls differ (slot %u, %zu against %zu calls)\n", slot, m.checkOps.size(), known->ops.size());
        if ((m.checked & 0xFFFFu) == 0u)
            std::fprintf(stderr, "[model materials] check: %llu known groups, %llu differ\n", static_cast<unsigned long long>(m.checked), static_cast<unsigned long long>(m.checkFailed));
    }
}

void GS::processModelPacket(const uint8_t *data, uint32_t sizeBytes, const uint8_t *packet, uint32_t packetBytes)
{
    namespace model = ps2x::model;
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    model::BlockHdr h;
    if (!data || sizeBytes < sizeof(h))
        return;
    if (model::isGroup(data, sizeBytes))
    {
        if (!s_matLog)
            return processModelGroup(data, sizeBytes);
        // (PS2X_MODEL_MATERIALS_LOG=1: the time a group takes here, what it leaves for settleMaterials included)
        t_matInGroup = true;
        const uint64_t t0 = __rdtsc();
        processModelGroup(data, sizeBytes);
        t_matTicks += __rdtsc() - t0;
        t_matInGroup = false;
        if ((++t_matGroups & 0xFFFFu) == 0u)
            std::fprintf(stderr, "[model materials] %s frontend: %llu groups, %.1f ticks a group; known after a known one %llu, after other writes %llu, learned %llu, settled %llu\n",
                         t_innerFrontend ? "inner" : "game", static_cast<unsigned long long>(t_matGroups), static_cast<double>(t_matTicks) / static_cast<double>(t_matGroups),
                         static_cast<unsigned long long>(t_matChain), static_cast<unsigned long long>(t_matFresh), static_cast<unsigned long long>(t_matLearn), static_cast<unsigned long long>(t_matSettle));
        return;
    }
    settleMaterials();
    std::memcpy(&h, data, sizeof(h));
    const uint32_t rowBytes = static_cast<uint32_t>(h.rows) * 16u, meshBytes = static_cast<uint32_t>(h.n) * model::kVertexWords * 4u;
    if (h.bytes > sizeBytes || sizeof(h) + rowBytes > h.bytes || h.slot >= model::kMeshSlots || h.n > model::kMaxVerts ||
        (h.define && static_cast<uint32_t>(h.meshAt) + meshBytes > sizeBytes))
        return;
    // The sections after the rows: fn(kind, value, the section's bytes).
    auto sections = [&](auto &&fn)
    {
        uint32_t at = static_cast<uint32_t>(sizeof(h)) + rowBytes;
        for (uint32_t s = 0; s < h.sections && at + 4u <= h.bytes; ++s)
        {
            uint32_t w;
            std::memcpy(&w, data + at, 4);
            at += 4u;
            const uint32_t kind = w >> 24, value = w & 0xFFFFFFu;
            const uint32_t bytes = kind == model::kSectionState ? value * 16u : 8u;
            if (at + bytes > h.bytes)
                return;
            fn(kind, value, data + at);
            at += bytes;
        }
    };
    if (legendia_interp::target() == legendia_interp::Target::Shadow)
        return;
    // The game's side (as dumpTransfer for a packet): the command goes on to the renderer's decode side, and into a
    // GS dump as a record of its own (type 0x4C; not a PCSX2 dump record): the command, then the packet it stands
    // for, so a replay can draw the block either way (scripts/graphics/gscompare, GSC_MODEL).
    const bool gameSide = !t_innerFrontend && rawActive();
    if (gameSide)
    {
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
            {
                g_legendiaRawStreamHash = modelCommandHash(g_legendiaRawStreamHash, data, h);
            }
            g_rawSink->ModelPacket(data, sizeBytes);
        }
        if (gsDump().file)
        {
            dumpPut<uint8_t>(0x4Cu);
            dumpPut<uint32_t>(sizeBytes);
            dumpWrite(data, sizeBytes);
            dumpPut<uint32_t>(packet ? packetBytes : 0u);
            if (packet && packetBytes)
                dumpWrite(packet, packetBytes);
        }
    }
    if (leanStream())
    {
        // Only what the game can see of the register writes.
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (kind == model::kSectionState)
                         observeGifPacketUnlocked(p, value * 16u); });
        return;
    }
    if (!m_backend)
        return;
    // (On the game's side with the whole frontend, a GS dump or the debug panel: the frontend's registers follow the
    // command, the draws are the renderer's.)
    if (gameSide)
    {
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (kind == model::kSectionState)
                     {
                         m_noRawForward = true;
                         processGIFPacket(p, value * 16u);
                         m_noRawForward = false;
                         return;
                     }
                     uint64_t tagLo;
                     std::memcpy(&tagLo, p, 8);
                     if ((tagLo >> 46) & 1u)
                         writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu); });
        return;
    }
    if (h.define || m_modelMesh.empty())
        defineModelMesh(h.slot, h.define ? h.n : 0u, data + h.meshAt);
    uint32_t *mesh = m_modelMesh.data() + static_cast<size_t>(h.slot) * model::kSlotWords;
    // The block for the backend: header, extents (kExtentsBytes), rows, the mesh when it is new to its slot.
    const uint32_t head = static_cast<uint32_t>(sizeof(h)) + model::kExtentsBytes;
    const uint32_t blockBytes = head + rowBytes + (h.define ? meshBytes : 0u);
    m_modelBlock.resize((blockBytes + 3u) / 4u);
    uint8_t *b = reinterpret_cast<uint8_t *>(m_modelBlock.data());
    std::memcpy(b, &h, sizeof(h));
    std::memcpy(b + head, data + sizeof(h), rowBytes);
    model::Extents e{};
    const uint32_t *const rows = reinterpret_cast<const uint32_t *>(b + head);
    const float *mats[8];
    model::blockMatrices(h, rows, mats);
    if (!model::blockExtents(h, rows, mats, m_modelExtents[h.slot], e))
        model::blockExtentsRef(h, rows, mesh, e);
    checkModelExtents(h, rows, mesh, e);
    std::memset(b + sizeof(h), 0, model::kExtentsBytes);
    std::memcpy(b + sizeof(h), &e, sizeof(e));
    if (h.define)
        std::memcpy(b + head + rowBytes, mesh, meshBytes);
    flushSeries();
    m_backend->SubmitModelBlock(b, blockBytes);
    sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
             {
                 if (kind == model::kSectionState)
                 {
                     processGIFPacket(p, value * 16u);
                     return;
                 }
                 uint64_t tagLo;
                 std::memcpy(&tagLo, p, 8);
                 if ((tagLo >> 46) & 1u)
                     writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu);
                 flushSeries();
                 m_backend->SubmitModelDraw(buildDrawState(), m_drawStateGen, (value & 0xFFu) | (static_cast<uint32_t>(m_curFog) << 8)); });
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

// [legendia] Writes a vertex in three stores (x y z | r g b a q s t | u v fog: 16 + 16 + 8 bytes), the pieces copyVertex
// reads: fields stored one by one and then read back as one vector stalled on store forwarding. The attributes come
// from words written whole (m_curRgba, m_curSt, m_curUv) for the same reason.
static inline void putVertex(GSVertex &vtx, float x, float y, double z, uint32_t rgba, float q, uint64_t st, uint32_t uv, uint8_t fog)
{
    static_assert(offsetof(GSVertex, y) == 4 && offsetof(GSVertex, z) == 8 && offsetof(GSVertex, r) == 16 &&
                      offsetof(GSVertex, g) == 17 && offsetof(GSVertex, b) == 18 && offsetof(GSVertex, a) == 19 &&
                      offsetof(GSVertex, q) == 20 && offsetof(GSVertex, s) == 24 && offsetof(GSVertex, t) == 28 &&
                      offsetof(GSVertex, u) == 32 && offsetof(GSVertex, v) == 34 && offsetof(GSVertex, fog) == 36 &&
                      sizeof(GSVertex) == 40,
                  "GSVertex layout");
    uint32_t xb, yb, qb;
    uint64_t zb;
    std::memcpy(&xb, &x, 4);
    std::memcpy(&yb, &y, 4);
    std::memcpy(&qb, &q, 4);
    std::memcpy(&zb, &z, 8);
    const __m128i a = _mm_set_epi64x(static_cast<long long>(zb), static_cast<long long>(xb | (static_cast<uint64_t>(yb) << 32)));
    const __m128i b = _mm_set_epi64x(static_cast<long long>(st), static_cast<long long>(rgba | (static_cast<uint64_t>(qb) << 32)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&vtx.x), a);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&vtx.r), b);
    const uint64_t c = uv | (static_cast<uint64_t>(fog) << 32);
    std::memcpy(&vtx.u, &c, 8);
}

// [legendia] A vertex copy in the pieces putVertex writes (16 + 16 + 8 bytes), so each load forwards from one store. The
// compiler barriers keep the loads apart: clang otherwise merges the two 16-byte loads into one 32-byte load (as it does
// for a plain struct copy), which cannot forward from two stores, while it splits a 32-byte unaligned store in two.
static inline void copyVertex(GSVertex &dst, const GSVertex &src)
{
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&src.x));
    __asm__ volatile("" ::: "memory");
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&src.r));
    __asm__ volatile("" ::: "memory");
    uint64_t c;
    std::memcpy(&c, &src.u, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&dst.x), a);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&dst.r), b);
    std::memcpy(&dst.u, &c, 8);
}

// [legendia] The letters of a text item (gs/pc/text/text_item.h) as sprites of the atlas, in the registers the game's
// text is drawn with (its run's start set them: FUN_0022E280), and with the registers left as the game's own letters
// leave them: PRIM, the colour, and TEST after a letter with an outline or a shadow.
void GS::processTextItem(const uint8_t *p, uint32_t qwords)
{
    namespace text = ps2x::text;
    settleMaterials();
    flushSeries();
    writeRegisterUnlocked(GS_REG_PRIM, 0x15Eu);
    const uint32_t known = text::g_glyphCount.load(std::memory_order_acquire);
    GSTex0Reg &tex0 = m_ctx[0].tex0;
    const GSTex0Reg game = tex0;
    tex0.tbp0 = text::kAtlasTexture;
    tex0.tbw = 16;
    tex0.psm = GS_PSM_CT32;
    tex0.tw = tex0.th = 10;
    ++m_drawStateGen;
    // A letter with an outline or a shadow is two states: the rectangles under it (no alpha test), then its own (alpha
    // test, a failing pixel written without its depth). The letters of a run go as two series, all the rectangles
    // under them and then all their own, as long as that gives every pixel the same draws in the same order with the
    // same depth before each: the letters have the same two depths, and no rectangle under a letter covers a pixel
    // of an earlier letter's own in the group (it would be tested against that letter's depth, and drawn over its faint
    // pixels). A letter that breaks this starts a new group. Letters without anything under them are drawn with the
    // state as it stands, in their place in the order.
    std::vector<GSVertex> &v = m_textVertices, &vUnder = m_textUnder, &vOwn = m_textOwn;
    std::vector<TextOwnRect> &ownRects = m_textOwnRects;
    // The GS pixels a rectangle covers, [first, end) each way: ceil of its corners, as a sprite's at every resolution
    // (pc/geometry/primitive_geometry.cpp pcPrimVertices).
    const int32_t ofx = static_cast<int32_t>(m_ctx[0].xyoffset.ofx), ofy = static_cast<int32_t>(m_ctx[0].xyoffset.ofy);
    auto pixels = [&](const text::Quad &r)
    {
        auto up = [](int32_t c) { return (c + 15) >> 4; };
        return std::array<int32_t, 4>{up(std::min<int32_t>(r.x0, r.x1) - ofx), up(std::min<int32_t>(r.y0, r.y1) - ofy), up(std::max<int32_t>(r.x0, r.x1) - ofx),
                                      up(std::max<int32_t>(r.y0, r.y1) - ofy)};
    };
    // Whether a letter's rectangle reads only clear texels (alpha 0 in the game's picture of the letter) at the GS
    // pixels [x0, x1) x [y0, y1) it covers. Only for a rectangle the letter's size (a texel a pixel, read at the texels'
    // middles, so every sub-pixel of a pixel reads that pixel's texel); a scaled one counts as not clear.
    auto clearIn = [&](const text::Quad &r, uint32_t glyph, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        const text::Glyph &g = text::g_glyphs[glyph];
        if (r.x1 - r.x0 != (static_cast<int32_t>(g.w) + 1) * 16 || r.y1 - r.y0 != (static_cast<int32_t>(g.h) + 1) * 16)
            return false;
        for (int32_t y = y0; y < y1; ++y)
            for (int32_t x = x0; x < x1; ++x)
            {
                // The texel at the pixel: 3.5 and 0.5 at the rectangle's corner, a texel a pixel.
                const int32_t tu = (x * 16 + ofx - r.x0 + 0x38) >> 4, tv = (y * 16 + ofy - r.y0 + 0x8) >> 4;
                if (tu < 0 || tv < 0 || (g.palette[g.index(static_cast<uint32_t>(tu), static_cast<uint32_t>(tv))] >> 24) != 0u)
                    return false;
            }
        return true;
    };
    v.clear();
    vUnder.clear();
    vOwn.clear();
    ownRects.clear();
    uint32_t groupZUnder = 0, groupZOwn = 0;
    auto hand = [&](std::vector<GSVertex> &list)
    {
        if (!list.empty() && m_backend)
            m_backend->SubmitSeries(buildDrawState(), m_drawStateGen, list.data(), static_cast<uint32_t>(list.size() / 2u), 2u);
        list.clear();
    };
    auto handGroup = [&]
    {
        if (vOwn.empty() && vUnder.empty())
            return;
        hand(vUnder);
        writeRegisterUnlocked(GS_REG_TEST_1, 0x5120Du);
        hand(vOwn);
        writeRegisterUnlocked(GS_REG_TEST_1, 0x50000u);
        ownRects.clear();
    };
    for (uint32_t at = 0; at + 2u <= qwords;)
    {
        text::Letter l;
        std::memcpy(&l, p + static_cast<size_t>(at) * 16u, sizeof(l));
        const uint32_t n = static_cast<uint32_t>(l.under) + l.own;
        if (l.qwords != text::letterQwords(n) || at + l.qwords > qwords || l.glyph >= known)
            break;
        const text::Quad *const quads = reinterpret_cast<const text::Quad *>(p + static_cast<size_t>(at) * 16u + sizeof(l));
        at += l.qwords;
        const text::Glyph &g = text::g_glyphs[l.glyph];
        // The texels the game's rectangles have, in the letter's cell: (3.5, 0.5) to (w + 4.5, h + 1.5).
        const uint32_t cx = (l.glyph % text::kCellsPerRow) * text::kCellW * 16u, cy = (l.glyph / text::kCellsPerRow) * text::kCellH * 16u;
        const uint32_t uv0 = (cx + 0x38u) | ((cy + 0x8u) << 16), uv1 = (cx + (g.w + 4u) * 16u + 8u) | ((cy + (g.h + 1u) * 16u + 8u) << 16);
        auto draw = [&](std::vector<GSVertex> &list, uint32_t from, uint32_t count, uint32_t z, uint64_t color)
        {
            m_curRgba = static_cast<uint32_t>(color);
            const uint32_t qBits = static_cast<uint32_t>(color >> 32);
            float q;
            std::memcpy(&q, &qBits, 4);
            m_curQ = q == 0.0f ? 1.0f : q;
            for (uint32_t i = from; i < from + count; ++i)
            {
                const text::Quad &r = quads[i];
                const size_t k = list.size();
                list.resize(k + 2u);
                putVertex(list[k], static_cast<float>(r.x0) / 16.0f, static_cast<float>(r.y0) / 16.0f, static_cast<double>(z), m_curRgba, m_curQ, m_curSt, uv0, m_curFog);
                putVertex(list[k + 1u], static_cast<float>(r.x1) / 16.0f, static_cast<float>(r.y1) / 16.0f, static_cast<double>(z), m_curRgba, m_curQ, m_curSt, uv1, m_curFog);
            }
        };
        if (l.under != 0u)
        {
            hand(v);
            bool apart = !ownRects.empty() && (l.zUnder != groupZUnder || l.zOwn != groupZOwn);
            for (uint32_t i = 0; i < l.under && !apart; ++i)
            {
                const std::array<int32_t, 4> u = pixels(quads[i]);
                for (const TextOwnRect &o : ownRects)
                {
                    const int32_t x0 = std::max(u[0], o.px[0]), y0 = std::max(u[1], o.px[1]), x1 = std::min(u[2], o.px[2]), y1 = std::min(u[3], o.px[3]);
                    if (x0 >= x1 || y0 >= y1)
                        continue;
                    // They share pixels. Where both are clear there (the margins of two letters side by side), neither
                    // draws a colour, both write alpha 0 and only the one under writes a depth: the order is free.
                    const text::Quad oq{o.q[0], o.q[1], o.q[2], o.q[3]};
                    if (!clearIn(quads[i], l.glyph, x0, y0, x1, y1) || !clearIn(oq, o.glyph, x0, y0, x1, y1))
                    {
                        apart = true;
                        break;
                    }
                }
            }
            if (apart)
                handGroup();
            groupZUnder = l.zUnder;
            groupZOwn = l.zOwn;
            draw(vUnder, 0u, l.under, l.zUnder, l.colorUnder);
            draw(vOwn, l.under, l.own, l.zOwn, l.colorOwn);
            for (uint32_t i = l.under; i < n; ++i)
            {
                ownRects.push_back(TextOwnRect{pixels(quads[i]), {quads[i].x0, quads[i].y0, quads[i].x1, quads[i].y1}, l.glyph});
            }
        }
        else
        {
            handGroup();
            draw(v, 0u, l.own, l.zOwn, l.colorOwn);
        }
        m_curUv = ((g.w + 4u) * 16u + 8u) | (((g.h + 1u) * 16u + 8u) << 16);
    }
    handGroup();
    hand(v);
    tex0 = game;
    ++m_drawStateGen;
    m_vtxCount = 0;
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

// [legendia] See t_innerFrontend.
void legendiaGsInnerFrontendThread() { t_innerFrontend = true; }
