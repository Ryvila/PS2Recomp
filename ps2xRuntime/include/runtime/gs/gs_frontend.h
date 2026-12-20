#ifndef PS2_GS_FRONTEND_H
#define PS2_GS_FRONTEND_H

#include <algorithm>
#include <cstring>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "runtime/gs/gs_backend.h"

namespace ps2x::model
{
struct MeshExtents;
}

struct GSDebugSnapshot
{
    GSContext ctx[2]{};
    GSPrimReg prim{};
    GSTexaReg texa{};
    GSTexClutReg texclut{};
    uint64_t scanmsk = 0;
    uint64_t dimx = 0;
    uint64_t dthe = 0;
    uint64_t colclamp = 0;
    GSBitBltBuf bitbltbuf{};
    GSTrxPos trxpos{};
    GSTrxReg trxreg{};
    uint32_t trxdir = 0;
    uint32_t transferX = 0;
    uint32_t transferY = 0;
    uint32_t transferTotalPixels = 0;
    uint32_t transferCopiedPixels = 0;
    uint32_t lastDisplayBaseBytes = 0;
    GSFrameReg preferredDisplaySourceFrame{};
    uint32_t preferredDisplayDestFbp = 0;
    bool hasPreferredDisplaySource = false;
    uint32_t hostPresentationWidth = 0;
    uint32_t hostPresentationHeight = 0;
    uint32_t hostPresentationDisplayFbp = 0;
    uint32_t hostPresentationSourceFbp = 0;
    bool hostPresentationUsedPreferred = false;
    bool hasHostPresentationFrame = false;
    size_t localToHostPendingBytes = 0;
};

enum class GSDebugEventKind : uint8_t
{
    GifTag = 0,
    Register = 1,
    Draw = 2,
    Transfer = 3,
    Present = 4,
};

struct GSDebugHistoryEntry
{
    uint64_t seq = 0;
    uint64_t vsyncTick = 0;
    uint32_t frameIndex = 0;
    GSDebugEventKind kind = GSDebugEventKind::Register;

    uint8_t reg = 0;
    uint64_t regValue = 0;

    uint32_t gifSizeBytes = 0;
    uint32_t gifNloop = 0;
    uint8_t gifFlg = 0;
    uint8_t gifNreg = 0;

    GSPrimReg prim{};
    GSFrameReg frame{};
    GSZbufReg zbuf{};
    GSTex0Reg tex0{};
    GSScissorReg scissor{};
    uint64_t test = 0;
    uint64_t alpha = 0;

    uint32_t vertexCount = 0;
    float xMin = 0.0f;
    float xMax = 0.0f;
    float yMin = 0.0f;
    float yMax = 0.0f;
    double zMin = 0.0;
    double zMax = 0.0;
    uint8_t aMin = 0;
    uint8_t aMax = 0;

    GSBitBltBuf bitbltbuf{};
    GSTrxPos trxpos{};
    GSTrxReg trxreg{};
    uint32_t trxdir = 0;
    uint32_t transferPixels = 0;

    uint32_t displayFbp = 0;
    uint32_t sourceFbp = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool usedPreferred = false;
};

uint64_t legendiaGsDrawStateGenBase(); // [legendia] gs_frontend.cpp

class GS
{
public:
    GS();
    ~GS() = default;

    void init(uint8_t *vram, uint32_t vramSize, struct GSRegisters *privRegs = nullptr);
    void reset();
    void setRasterBackend(std::unique_ptr<GSRasterBackend> backend);

    void processGIFPacket(const uint8_t *data, uint32_t sizeBytes);
    // [legendia] A model block's command (gs/pc/model/model_draw.h) in the place of the packet VU1 kicks for it.
    // (packet: the GIF packet itself when the caller has it, kept beside the command in a GS dump)
    void processModelPacket(const uint8_t *data, uint32_t sizeBytes, const uint8_t *packet = nullptr, uint32_t packetBytes = 0);
    void processTextItem(const uint8_t *letters, uint32_t qwords); // [legendia] gs/pc/text/text_item.h
    bool processNativePackedGIFPacket(const uint8_t *data, uint32_t sizeBytes);
    void uploadImageNative(uint64_t bitbltbuf,
                           uint64_t trxpos,
                           uint64_t trxreg,
                           uint64_t trxdir,
                           const uint8_t *data,
                           uint32_t sizeBytes);
    void writeRegister(uint8_t regAddr, uint64_t value);

    const uint8_t *lockDisplaySnapshot(uint32_t &outSize);
    void unlockDisplaySnapshot();
    uint32_t getLastDisplayBaseBytes() const;
    const GSFrameReg &getContextFrame(int index) const
    {
        return m_ctx[(index != 0) ? 1 : 0].frame;
    }
    GSDebugSnapshot getDebugSnapshot() const;
    std::vector<GSDebugHistoryEntry> getDebugHistory() const;
    void clearDebugHistory();
    bool isDebugHistoryPaused() const;
    void setDebugHistoryPaused(bool paused);
    bool getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const;
    void latchHostPresentationFrame();
    bool copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp = nullptr,
                                          uint32_t *outSourceFbp = nullptr,
                                          bool *outUsedPreferred = nullptr) const;
    bool clearFramebufferContext(uint32_t contextIndex, uint32_t rgba);
    bool clearActiveFramebuffer(uint32_t rgba);
    uint64_t nativeImageUploadCount() const { return m_nativeImageUploadCount; }
    uint64_t nativePackedGIFPacketCount() const { return m_nativePackedGIFPacketCount; }

    uint32_t consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes);

    void refreshDisplaySnapshot();

    // [legendia] PS2X_GS_DUMP=<dir>,<first vblank>,<vblanks>: records the GS input stream from that vblank on as a
    // PCSX2-format GS dump (<dir>/dump.gs, initial state from our software GS) plus our VRAM after every following
    // vblank (<dir>/ref_NNNNN.bin), for scripts/graphics/gscompare (docs/plan.md phase 1a). Called on every guest VBlankStart.
    void legendiaDumpVsync(uint64_t vsyncTick);
    // [legendia] VRAM after everything submitted so far is drawn (scripts/graphics/gscompare).
    void legendiaSnapshotVram(std::vector<uint8_t> &out);

    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;

private:
    void snapshotVRAM();
    void writeRegisterUnlocked(uint8_t regAddr, uint64_t value);
    // [legendia] writeRegisterUnlocked for the vertex data (RGBAQ ST UV FOG XYZ*) alone, inline; false: another register.
    bool writeVertexRegisterUnlocked(uint8_t regAddr, uint64_t value);
    // [legendia] The register writes the game can observe (SIGNAL, FINISH, LABEL and the privileged registers a GIF
    // packet can reach): CSR and SIGLBLID. Everything else only draws.
    void applyGameVisibleRegisterUnlocked(uint8_t regAddr, uint64_t value);
    // [legendia] With a renderer that draws from the raw stream (leanStream()), the game's GS keeps no drawing state:
    // a packet is only scanned for the writes above.
    void observeGifPacketUnlocked(const uint8_t *data, uint32_t sizeBytes);
    // [legendia] The GPU model path: the meshes by slot as the renderer's pool holds them (the decode side's copy, for
    // the blocks' extents), and the block command being put together for the backend.
    std::vector<uint32_t> m_modelMesh;
    std::shared_ptr<ps2x::model::MeshExtents[]> m_modelExtents; // (what blockExtents reads of each)
    std::vector<uint32_t> m_modelBlock;
    // A material's strips in one command (pc/model/model_group.h).
    void processModelGroup(const uint8_t *data, uint32_t sizeBytes);
    void defineModelMesh(uint32_t slot, uint32_t n, const uint8_t *words);
    std::vector<float> m_modelMatrices; // the chain's table, as this frontend has followed it
    bool m_noRawForward = false;
    // [legendia] A model group's material known by its register list (gs_frontend_model.cpp "Materials").
    struct ModelMaterials;
    std::shared_ptr<ModelMaterials> m_mat;
    std::vector<GSModelMaterialOp> *m_matLearn = nullptr; // the calls of the group being learned
    uint64_t m_matGen0 = 0;
    bool m_matPending = false; // known groups went on whose register writes this frontend has not made yet
    void settleMaterialsNow();
    void settleMaterials()
    {
        if (m_matPending)
            settleMaterialsNow();
    }
    // [legendia] The draw state buildDrawBatch takes (without the vertices).
    GSDrawState buildDrawState() const;
    // [legendia] Primitives collected for the backend's SubmitSeries (m_series): handed over before any register write
    // that is not vertex data, before image data and when a packet or register write call ends, so the backend sees
    // the same calls in the same order as with one Submit per primitive.
    void flushSeries();
    struct SeriesFlushGuard
    {
        GS &gs;
        ~SeriesFlushGuard()
        {
            gs.flushHwreg();
            gs.flushSeries();
        }
    };
    std::vector<uint8_t> m_hwreg; // [legendia] HWREG writes in a row, sent on as one piece (flushHwreg)
    void flushHwreg();
    bool leanStream() const { return m_leanStream && m_debugHistoryPaused; }
    void writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi);
    void uploadImageNativeUnlocked(uint64_t bitbltbuf,
                                   uint64_t trxpos,
                                   uint64_t trxreg,
                                   uint64_t trxdir,
                                   const uint8_t *data,
                                   uint32_t sizeBytes);
    void vertexKick(bool drawing);
    // [legendia] A PACKED tag whose registers are all vertex data (RGBAQ ST UV FOG XYZ*, NOP), the shape of nearly
    // every drawing tag: its nloop loops in one pass, with the attributes in locals, the series checks once and the
    // primitives written straight into the series. The same vertices, kicks and series as writeRegisterPacked one
    // register at a time. False (nothing done): not such a tag, or the debug paths are on.
    // Reglist: the same for a REGLIST tag (64-bit register values, as writeVertexRegisterUnlocked takes them).
    template <bool Reglist = false>
    bool packedVertexLoop(const uint8_t *data, uint32_t nloop, uint32_t nreg, const uint8_t *regs);
    template <int Type, bool Reglist>
    void packedVertexLoopT(const uint8_t *data, uint32_t nloop, uint32_t nreg, const uint8_t *regs);

    void recordDebugEventUnlocked(GSDebugHistoryEntry entry);
    GSDebugHistoryEntry makeDebugEventUnlocked(GSDebugEventKind kind) const;
    void recordGifTagDebugEventUnlocked(uint32_t sizeBytes, uint32_t nloop, uint8_t flg, uint32_t nreg);
    void recordRegisterDebugEventUnlocked(uint8_t regAddr, uint64_t value);
    void recordDrawDebugEventUnlocked(int vertexCount);
    void recordTransferDebugEventUnlocked();
    void recordPresentDebugEventUnlocked(uint32_t displayFbp, uint32_t sourceFbp, uint32_t width, uint32_t height, bool usedPreferred);

    void processImageData(const uint8_t *data, uint32_t sizeBytes);
    bool tryProcessNativeImageUploadPacket(const uint8_t *data, uint32_t sizeBytes);
    GSPrimitiveBatch buildDrawBatch(int vertexCount) const;
    void updatePreferredDisplaySourceForDraw(const GSPrimitiveBatch &batch);
    GSPresentationRequest buildPresentationRequestUnlocked() const;


    GSContext &activeContext();

    uint8_t *m_localMemoryStorage = nullptr;
    uint32_t m_localMemorySize = 0u;
    struct GSRegisters *m_privRegs = nullptr;
    mutable std::recursive_mutex m_stateMutex;
    mutable std::mutex m_backendLifetimeMutex;
    mutable std::mutex m_presentationMutex;

    GSContext m_ctx[2];
    GSPrimReg m_prim{};
    GSPrimReg m_primRegister{};
    GSPrimReg m_prmodeRegister{};

    // [legendia] The current vertex attributes, each register's fields as one word written with one store (a vertex
    // reads them as whole words: fields written in pieces and read back whole stalled on store forwarding). Kept in an
    // order where no two of them sit next to each other as they do in GSVertex, so reads are not merged across them.
    uint64_t m_curSt = 0;            // ST: S bits | T bits << 32
    uint32_t m_curRgba = 0x80808080u; // RGBAQ: R | G << 8 | B << 16 | A << 24
    uint32_t m_curUv = 0;            // UV: U | V << 16 (14 bits each)
    float m_curQ = 1.0f;
    uint8_t m_curFog = 0;
    uint8_t m_fogR = 0, m_fogG = 0, m_fogB = 0;

    bool m_prmodecont = true;
    int m_legendiaKickTrace = 0; // [legendia] debug
    bool m_pabe = false;
    uint64_t m_scanmsk = 0;
    uint64_t m_dimx = 0;
    uint64_t m_dthe = 0;
    uint64_t m_colclamp = 0;
    GSTexaReg m_texa{0u, false, 0u};
    GSTexClutReg m_texclut{0u, 0u, 0u};

    GSBitBltBuf m_bitbltbuf{};
    GSTrxPos m_trxpos{};
    GSTrxReg m_trxreg{};
    uint32_t m_trxdir = 3;


    static constexpr int kMaxVerts = 6;
    GSVertex m_vtxQueue[kMaxVerts];
    int m_vtxCount = 0;
    int m_vtxIndex = 0;

    std::vector<uint8_t> m_displaySnapshot;
    std::mutex m_snapshotMutex;
    uint32_t m_lastDisplayBaseBytes = 0;
    GSFrameReg m_preferredDisplaySourceFrame{};
    uint32_t m_preferredDisplayDestFbp = 0;
    bool m_hasPreferredDisplaySource = false;
    std::vector<uint8_t> m_hostPresentationFrame;
    // [legendia] Advanced by every write that can change the draw state (any register but the vertex data, and a
    // reset): a backend reuses what it derived from the state while this stays the same (GSPrimitiveBatch::stateGen).
    // Unique per GS instance (the instance number in the high bits), so two frontends never share a value.
    uint64_t m_drawStateGen = legendiaGsDrawStateGenBase();
    uint32_t m_hostPresentationWidth = 0;
    uint32_t m_hostPresentationHeight = 0;
    uint32_t m_hostPresentationDisplayFbp = 0;
    uint32_t m_hostPresentationSourceFbp = 0;
    bool m_hostPresentationUsedPreferred = false;
    bool m_hasHostPresentationFrame = false;
    uint64_t m_nativeImageUploadCount = 0;
    uint64_t m_nativePackedGIFPacketCount = 0;

    static constexpr size_t kDebugHistoryCapacity = 512;
    std::array<GSDebugHistoryEntry, kDebugHistoryCapacity> m_debugHistory{};
    size_t m_debugHistoryWrite = 0;
    size_t m_debugHistoryCount = 0;
    uint64_t m_debugNextSeq = 1;
    uint32_t m_debugFrameIndex = 0;
    uint64_t m_debugLastVsyncTick = UINT64_MAX;
    bool m_debugHistoryPaused = true;
    // [legendia] Set by setRasterBackend: the backend renders from the raw GIF stream (its own frontend on its own
    // thread decodes it), no GS dump is written and PS2X_GS_FULL_FRONTEND is not set. Then this frontend does not
    // decode vertices or build primitives nobody draws (see leanStream()).
    bool m_leanStream = false;
    bool m_series = false; // [legendia] the backend WantsSeries (set by setRasterBackend)
    // [legendia] The series' vertices: appended without being cleared first (every byte of a GSVertex is written by
    // putVertex or copyVertex).
    struct SeriesVertexBuffer
    {
        std::unique_ptr<GSVertex[]> buf;
        size_t size = 0, cap = 0;
        GSVertex *data() { return buf.get(); }
        void clear() { size = 0; }
        void reserve(size_t need)
        {
            if (need <= cap)
                return;
            const size_t n = std::max<size_t>({need, cap * 2u, 4096u});
            std::unique_ptr<GSVertex[]> next(new GSVertex[n]);
            if (size)
                std::memcpy(next.get(), buf.get(), size * sizeof(GSVertex));
            buf = std::move(next);
            cap = n;
        }
        GSVertex *append(size_t n)
        {
            reserve(size + n);
            GSVertex *p = buf.get() + size;
            size += n;
            return p;
        }
    };
    SeriesVertexBuffer m_seriesVertices;
    std::vector<GSVertex> m_textVertices; // [legendia] processTextItem's
    std::vector<GSVertex> m_textUnder, m_textOwn; // (a group's rectangles under its letters, and the letters' own)
    struct TextOwnRect // (a letter's own rectangle in the group: the GS pixels it covers, its corners, its picture)
    {
        std::array<int32_t, 4> px;
        std::array<uint16_t, 4> q;
        uint16_t glyph;
    };
    std::vector<TextOwnRect> m_textOwnRects;
    GSDrawState m_seriesState{};
    uint64_t m_seriesGen = 0;
    uint32_t m_seriesCount = 0;
    uint8_t m_seriesPer = 0;

    std::unique_ptr<GSRasterBackend> m_backend;
    uint64_t m_legendiaRawRegs[256] = {}; // [legendia] last value written to each GS register (TEX2 merged into TEX0)
};

#endif
