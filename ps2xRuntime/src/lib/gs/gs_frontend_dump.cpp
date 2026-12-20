// [legendia] GS (the frontend): the GS dump written at a vsync (PS2X_GS_DUMP), the raw stream's hash, a packet
// straight to the raw backend for the shadow GS. Moved out of gs_frontend.cpp unchanged.
#include "gs_frontend_internal.h"

uint64_t g_legendiaRawStreamHash = 1469598103934665603ull; // [legendia] [rawhash] (EeSchedulerEvents.cpp): the stream the renderer receives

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

// [legendia] See t_innerFrontend.
void legendiaGsInnerFrontendThread() { t_innerFrontend = true; }
