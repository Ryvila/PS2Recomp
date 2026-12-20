#pragma once

#include "runtime/gs/gs_kept_packet.h"
#include "runtime/gs/gs_types.h"

#include <cstdint>
#include <vector>

// [legendia] One call of a known material's group (GSRasterBackend::DefineModelMaterial).
struct GSModelMaterialOp
{
    enum : uint32_t { kClut = 0u, kDraw = 1u, kTextureFlush = 2u };
    GSDrawState state;    // kDraw
    GSTex0Reg tex0;       // kClut
    GSTexClutReg texclut; // kClut
    uint32_t kind;
    uint32_t gen;         // kDraw: the state's generation, counted from the group's first
    uint32_t passAndFog;  // kDraw
    uint32_t pad;
};

class GSRasterBackend
{
public:
    virtual ~GSRasterBackend() = default;

    virtual void Initialize(uint8_t *vram, uint32_t vramSize) = 0;
    virtual void Reset() = 0;

    virtual void Submit(const GSPrimitiveBatch &batch) = 0;
    // [legendia] A series of primitives drawn with one draw state (the frontend's state generation stateGen), in
    // order: `count` primitives of `verticesPer` vertices, vertices[i * verticesPer + k]. Exactly Submit for each in
    // turn; a backend that wants series (WantsSeries) takes the state once per series instead of a copy per primitive.
    virtual bool WantsSeries() const { return false; }
    virtual void SubmitSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer)
    {
        GSPrimitiveBatch b{};
        b.state = state;
        b.stateGen = stateGen;
        b.vertexCount = verticesPer;
        for (uint32_t i = 0; i < count; ++i)
        {
            for (uint32_t k = 0; k < verticesPer; ++k)
                b.vertices[k] = vertices[i * verticesPer + k];
            Submit(b);
        }
    }
    // [legendia] A series with each primitive's geometry worked out already (GSPrimGeom, one per primitive), for a
    // backend that asks for it (WantsSeriesGeometry): the decode thread computes it (SeriesGeometry, which reads only
    // its arguments and may run on another thread than the other calls), so the renderer's worker does not. Exactly
    // SubmitSeries otherwise.
    virtual bool WantsSeriesGeometry() const { return false; }
    virtual void SeriesGeometry(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, GSPrimGeom *out) const
    {
        (void)state, (void)vertices, (void)count, (void)verticesPer, (void)out;
    }
    // [legendia] The vertices the backend draws, worked out on the decode thread too (SeriesVertices, into
    // SeriesVertexBytes bytes, opaque here; same rules as SeriesGeometry), passed back with the series (vertexData).
    // 0 bytes: none.
    virtual size_t SeriesVertexBytes(const GSDrawState &state, uint32_t count, uint8_t verticesPer) const
    {
        (void)state, (void)count, (void)verticesPer;
        return 0;
    }
    // geometry: the series' GSPrimGeom (SeriesGeometry) or null; a primitive it gives an empty box draws nothing, and
    // its vertices need not be worked out.
    virtual void SeriesVertices(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, void *out,
                                const GSPrimGeom *geometry = nullptr) const
    {
        (void)state, (void)vertices, (void)count, (void)verticesPer, (void)out, (void)geometry;
    }
    virtual void SubmitSeriesGeometry(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer,
                                      const GSPrimGeom *geometry, const void *vertexData = nullptr)
    {
        (void)geometry, (void)vertexData;
        SubmitSeries(state, stateGen, vertices, count, verticesPer);
    }
    virtual void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) = 0;

    virtual void BeginTransfer(const GSTransferCommand &command) = 0;
    virtual void UploadImage(const uint8_t *data, uint32_t sizeBytes) = 0;
    // [legendia] The same with the chunk's word changes worked out already (gs_upload_patch.h; the decode thread does it
    // for the PC renderer, which asks for them with WantsUploadPatches).
    virtual bool WantsUploadPatches() const { return false; }
    virtual void UploadImagePatched(const uint8_t *data, uint32_t sizeBytes, const uint32_t *patch, uint32_t patchWords)
    {
        (void)patch;
        (void)patchWords;
        UploadImage(data, sizeBytes);
    }
    // [legendia] The same for image data inside a kept packet (gs_kept_packet.h): the packet and its word changes for
    // this place stay as they are until the callee releases the packet, which it does when it is done with them.
    virtual void UploadImageKept(const GsKeptPacket *packet, const GsKeptPacket::Patch *patch)
    {
        UploadImagePatched(packet->data.get() + patch->at, patch->bytes, patch->words.data(), static_cast<uint32_t>(patch->words.size()));
        packet->release();
    }

    virtual void Flush() = 0;
    virtual void TextureFlush() = 0;
    // [legendia] A write to GS register 0x7F: a native effect marker from the game hooks (legendia/native_effects.cpp).
    virtual void NativeMarker(uint64_t value) { (void)value; }
    // [legendia] True for a backend that draws a library run begun with marker kind 6 natively and does not want the
    // run's own draws (runtime/gs/native_fx_ops.h): the decode thread then does not record them.
    virtual bool DropsNativeFxDraws() const { return false; }
    virtual void Sync(GSSyncReason reason) = 0;
    virtual PresentationFrame Present(const GSPresentationRequest &request) = 0;

    virtual bool ClearFramebuffer(const GSContext &context, uint32_t rgba) = 0;
    virtual uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) = 0;

    virtual uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const = 0;
    virtual void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) = 0;
    virtual void SnapshotVram(std::vector<uint8_t> &out) const = 0;
    virtual GSTransferSnapshot GetTransferSnapshot() const = 0;

    // [legendia] A backend that renders from the GS input itself (paraLLEl-GS, docs/plan.md phase 1b) gets every GIF packet
    // as the GS received it (in order, rebuilt as packets where the input reached the GS outside one) and the 8 KB
    // privileged register block at each vblank. The frontend still decodes the stream for its own state (CSR events,
    // transfers); Submit and the other drawing calls then do nothing in such a backend.
    virtual bool WantsRawStream() const { return false; }
    virtual void RawPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        (void)data;
        (void)sizeBytes;
    }
    // [legendia] The GPU model path (gs/pc/model/model_draw.h). ModelPacket: a model block's command in the raw
    // stream, in the place of the GIF packet VU1 kicks for it. SubmitModelBlock: the block the next model draws belong
    // to (BlockHdr, Extents padded to 24 bytes, the instance rows, the mesh's words when it is new to its slot).
    // SubmitModelDraw: one of the block's passes in the frontend's state at that point (pass, fog << 8).
    virtual void ModelPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        (void)data;
        (void)sizeBytes;
    }
    virtual void SubmitModelBlock(const void *block, uint32_t sizeBytes)
    {
        (void)block;
        (void)sizeBytes;
    }
    virtual void SubmitModelDraw(const GSDrawState &state, uint64_t stateGen, uint32_t passAndFog)
    {
        (void)state;
        (void)stateGen;
        (void)passAndFog;
    }
    // A material's strips at once (gs/pc/model/model_group.h GroupBlock): the calls from here to EndModelGroup are the
    // first strip's, and EndModelGroup draws the other strips with the same ones.
    virtual void SubmitModelGroup(const void *block, uint32_t sizeBytes)
    {
        (void)block;
        (void)sizeBytes;
    }
    virtual void EndModelGroup() {}
    // A material the frontend knows (gs_frontend_model.cpp "Materials"): DefineModelMaterial gives the calls a group of it
    // makes between SubmitModelGroup and EndModelGroup (GSModelMaterialOp), and SubmitModelMaterial is a whole group
    // of it in one call: the group, those calls with the state generations counted from genBase, the end.
    virtual bool WantsModelMaterials() const { return false; }
    virtual void DefineModelMaterial(uint32_t id, const void *ops, uint32_t sizeBytes)
    {
        (void)id;
        (void)ops;
        (void)sizeBytes;
    }
    virtual void SubmitModelMaterial(const void *block, uint32_t sizeBytes, uint32_t id, uint64_t genBase)
    {
        (void)block;
        (void)sizeBytes;
        (void)id;
        (void)genBase;
    }
    virtual void RawVSync(const uint64_t *privRegs1024, uint8_t field)
    {
        (void)privRegs1024;
        (void)field;
    }
};
