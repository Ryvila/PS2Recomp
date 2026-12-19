// [legendia] Part of the PC renderer's state (renderer.h). Render targets and the open render pass.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// ------------------------------------------------------------------ targets
// What a depth-stencil image's stencil bit 0 holds: the alpha MSB of the colour target `owner` (its id) as it was
// at `epoch` of that target's alpha, with the colour target at (dx, dy) of the image. id 0: nothing.
struct StencilState
{
    uint64_t owner = 0, epoch = 0;
    int32_t dx = 0, dy = 0;
    // [legendia] The stencil follows the target's alpha of epoch `boxEpoch` everywhere but in this box (GS pixels of the
    // image): draws have written alpha there since. The next sync does the box alone. 0: no such box.
    uint64_t boxEpoch = 0;
    int32_t box[4] = {0, 0, 0, 0};
};

struct Target
{
    uint64_t id = 0;     // unique for the renderer's life (targets come and go; a pointer can be reused)
    uint32_t fbp = 0, fbw = 0, psm = 0;
    bool depth = false;
    uint32_t width = 0, height = 0;
    Vulkan::ImageHandle image;
    uint32_t imageRows = 0; // [legendia] the rows the image holds (>= height: a growing target grows in steps)
    PageSet gpuPages;    // written by the GPU, not yet in the VRAM copy
    PageSet loadedPages; // the image holds these pages' VRAM contents (or newer GPU writes)
    PageSet pages;       // every page of the image (cached for the height pagesHeight)
    // [legendia] A Z24 target: pages (of gpuPages) whose words' top byte is topValue in GS memory, not yet in the VRAM
    // copy (clearDepthHalves; written when the pages go back, or when something reads the byte: topBytes).
    PageSet topPending;
    uint32_t topValue = 0;
    uint32_t pagesHeight = UINT32_MAX;
    // Colour targets: advanced by every change of the image's alpha that no stencil followed (loads, new images,
    // draws without a stencil that kept up): a stencil synced at an older epoch is stale.
    uint64_t alphaEpoch = 1;
    // [legendia] Colour targets: at alpha epoch `uniformEpoch` every pixel's alpha MSB is `uniformMsb` (a clear of the
    // whole target was the last thing to write its alpha): a stencil that must follow it is cleared, not synced.
    uint64_t uniformEpoch = 0;
    uint32_t uniformMsb = 0;
    // Depth targets: their image's stencil. Colour targets: the stencil image of DATE draws without a depth target.
    StencilState stencil;
    Vulkan::ImageHandle ownStencil;
    StencilState ownStencilState;
};

struct TargetState
{

    std::vector<std::unique_ptr<Target>> targets;
    PageSet gpuAny; // [legendia] every target's gpuPages together, or more (renderer.h syncPagesToVram)

    uint64_t nextTargetId = 1;

    // ------------------------------------------------------------------ command recording
    Vulkan::CommandBufferHandle cmd;

    bool passOpen = false;
    // [legendia] The copy of the target a run of draws reads its alpha from (blending with C = Ad, writing no alpha:
    // the field's minimap through its round mask): made once, and good for the draws that follow in the same render
    // pass while none of them writes alpha (draw/batch.cpp flushBatch). `serial` is the pass it was made for.
    struct AdCopy
    {
        const Target *color = nullptr;
        uint64_t serial = 0;
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0; // image pixels
    } adCopy;
    uint64_t passSerial = 0;

    const Target *passColor = nullptr;

    const Target *passDepth = nullptr;

    const Vulkan::Image *passDs = nullptr;
 // the pass's depth-stencil image (a depth target's, or a colour target's own)
    bool passDirty = false;
    bool depthOverwritten = false; // (a batch in the open pass overwrote the depth: test ALWAYS, depth written)
                 // a draw of the open pass wrote its colour attachment
    Vulkan::Program *program = nullptr;

    Vulkan::Program *vramProg = nullptr;

    // ------------------------------------------------------------------ CLUT and transfers
    bool clut16 = false;
 // the CLUT buffer holds CT16 entries (the shader expands them with TEXA)
    GSTransferCommand transfer{};

    gsupload::TransferCursor cursor;
 // [legendia] where the transfer has got to (and a pixel split across calls)
    gsupload::PatchBuilder patchBuilder;

    std::vector<uint32_t> patchScratch;

    const uint32_t *givenPatch = nullptr;
 // the chunk's patch from the decode thread (or none; gs_upload_patch.h)
    uint32_t givenPatchCount = 0;

    // ------------------------------------------------------------------ texture cache
    std::unordered_map<uint64_t, Vulkan::ImageHandle> textures;
};
} // namespace ps2x::pc_renderer
