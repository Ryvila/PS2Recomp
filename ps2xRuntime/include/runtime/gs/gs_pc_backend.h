#pragma once
// [legendia] The PC renderer (docs/plan.md phase 4): GS primitives as GPU draw calls into real render targets, instead of
// reproducing the GS's VRAM page by page (paraLLEl-GS) or pixel by pixel (the software GS).
//
// - Render targets: every FRAME/ZBUF the game draws to is a GPU image (colour RGBA8, depth D32), keyed by base page,
//   buffer width and format. A draw to another base page with the same width and format inside an existing target's
//   page grid is the same image at an offset (the game's page-by-page passes): no new target.
// - The GS VRAM lives on the GPU (a 4 MB storage buffer in the GS's own layout). Every write to it is a compute
//   dispatch (pc_vram.comp): uploads from a staging buffer, local copies, write-backs of targets, CLUT loads into a
//   ring of CLUT slots (batched). Page loads into targets read it the same way. Nothing waits for the GPU; the host's
//   4 MB copy is only brought up to date on request (WriteBackAll, SnapshotVram, ReadVram).
// - Textures are read in the shader from the VRAM through GSMem's address tables (gs_addr.h), with the CLUT slot of
//   the draw; a texture that is a target in the same format and layout samples the target image (a draw reading its
//   own target samples a copy taken at the first read, as the GS texture cache does until TEXFLUSH). Anything else
//   (another format or layout) writes the target's pages back into the VRAM first, on the GPU.
// - The game's page-by-page screen effects arrive between markers (legendia/native_effects.cpp) and run as one shader pass.
// - Blending maps the GS's (A - B) * C + D to Vulkan blend factors (two passes: colour with C in alpha, then alpha);
//   C = Ad and forms Vulkan cannot express blend in the shader with a copy of the target. Every approximation and
//   every slow path is counted (TakeStats).
//
// The backend is synchronous (the caller's thread records and submits) on Granite. It does not present yet (Present
// returns an empty frame); gs_compare reads its targets.

#include "runtime/gs/gs_backend.h"
#include "image.hpp" // Granite (Vulkan::ImageHandle)

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Vulkan
{
class Device;
class Image;
}

class GSPcBackend final : public GSRasterBackend
{
public:
    explicit GSPcBackend(Vulkan::Device &device);
    ~GSPcBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;
    void Submit(const GSPrimitiveBatch &batch) override;
    bool WantsSeries() const override { return true; }
    void SubmitSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer) override;
    bool WantsSeriesGeometry() const override; // (PS2X_PC_NO_SERIES_GEOMETRY=1, debug: worked out on the worker)
    void SeriesGeometry(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, GSPrimGeom *out) const override;
    size_t SeriesVertexBytes(const GSDrawState &state, uint32_t count, uint8_t verticesPer) const override; // (PS2X_PC_NO_SERIES_VERTICES=1, debug: on the worker)
    void SeriesVertices(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, void *out,
                        const GSPrimGeom *geometry = nullptr) const override;
    void SubmitSeriesGeometry(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer,
                              const GSPrimGeom *geometry, const void *vertexData = nullptr) override;
    void SubmitModelBlock(const void *block, uint32_t sizeBytes) override; // [legendia] the GPU model path
    void SubmitModelDraw(const GSDrawState &state, uint64_t stateGen, uint32_t passAndFog) override;
    void SubmitModelGroup(const void *block, uint32_t sizeBytes) override;
    void EndModelGroup() override;
    bool WantsModelMaterials() const override { return true; }
    void DefineModelMaterial(uint32_t id, const void *ops, uint32_t sizeBytes) override;
    void SubmitModelMaterial(const void *block, uint32_t sizeBytes, uint32_t id, uint64_t genBase) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;
    bool WantsUploadPatches() const override;
    void UploadImagePatched(const uint8_t *data, uint32_t sizeBytes, const uint32_t *patch, uint32_t patchWords) override;
    void UploadImageKept(const GsKeptPacket *packet, const GsKeptPacket::Patch *patch) override; // [legendia] textures/named.cpp
    void Flush() override;
    void TextureFlush() override;
    void NativeMarker(uint64_t value) override;
    bool DropsNativeFxDraws() const override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

    // The picture of this vblank (PMODE, DISPFB1/2, DISPLAY1/2 from the privileged registers): the displayed buffer's
    // rectangle copied out of its target (or loaded from the VRAM) into an RGBA8 image owned by the backend, valid
    // until the next call. The recording is submitted. Null when nothing is displayed.
    Vulkan::ImageHandle Scanout(uint64_t pmode, uint64_t dispfb1, uint64_t display1, uint64_t dispfb2, uint64_t display2);

    // Writes every GPU target back into the VRAM copy (GS layout), so the whole VRAM can be compared with another GS.
    void WriteBackAll();

    // Counters since the last call (draw calls, primitives, target write-backs, texture decodes, unsupported states).
    // [legendia] Keep the counters TakeStats reports (off in play unless PS2X_PC_STATS_LOG or PS2X_PC_DETAIL_STATS).
    static void SetCountStats(bool on);
    // [legendia] A Granite thread index (below the context's set_num_thread_indices) the texture pack's loader thread
    // creates its images with, so the renderer's thread only binds them. Unset: the loader thread stages the upload and
    // the renderer's thread creates the image.
    void SetLoaderThreadIndex(unsigned index);
    std::string TakeStats();

    // [legendia] The pipeline states the renderer has used (one line each, see Impl::pipeKey), for the list on disk,
    // and the warm-up: the given states' pipelines are compiled on background threads, so the GS thread never waits
    // for the driver to compile one in the middle of the game (a 237 ms compile on entering the ship's battle stopped
    // the EE for ~200 ms: a gap in the sound). States not seen before are compiled where they are first used, as
    // before, and added to the list.
    // A state with bits 32-63 set is a draw variant of it (pc_draw.frag SPEC; Impl::drawSpec).
    void WarmPipelines(const std::vector<uint64_t> &states);
    // On the renderer's thread (like everything here).
    std::vector<uint64_t> UsedPipelineStates();
    bool PipelineStatesChanged() const;
    // Waits for the warm-up to finish (before the pipeline cache is saved at exit).
    void FinishPipelineWarm();
    // The draw variants' pipelines (compiled into a pipeline cache of their own) into the device's pipeline cache,
    // before it is saved.
    void MergeVariantPipelines();
    // [legendia] The target images this machine's sessions have allocated (target_images.txt; Impl::targetImageList):
    // made at the first target and pooled, so a new scene does not allocate them in the middle of the game. An entry is
    // width | rows << 16 | depth << 32 | count << 40 (unscaled).
    void SetTargetImageList(const std::vector<uint64_t> &entries);
    std::vector<uint64_t> UsedTargetImages(); // the list merged with this session's (the most of each), for the file
    bool TargetImagesChanged() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
