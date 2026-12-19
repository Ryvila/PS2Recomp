// [legendia] Part of the PC renderer's state (renderer.h). Loads of GS memory into targets and write-backs.
#pragma once

#include "../renderer_deps.h"
#include "../targets/target_state.h"

namespace ps2x::pc_renderer
{

// Fills the given pages of the target image from the GPU VRAM (pc_vram.comp mode 6 into a buffer, then copied
// page by page into the image), before the GPU draws over them or samples them.
// A page load is a draw of pc_load.frag into the target over the rows of the pages (the others discarded): the
// VRAM read in the fragment shader, the target written as a render target (its compression kept), no compute pass.
struct LoadPush
{
    int32_t a[4];
    int32_t b[4];
    uint32_t mask[16];
};

struct TargetIoState
{

    // Page loads of a draw's own colour and depth targets go with its batch: the pages are claimed when the draw
    // arrives (marked loaded, so the batch's later draws do not ask again) and flushBatch loads them as draws in the
    // batch's pass before the batch's draws — no pass or batch break of their own (a battle frame ended ~350 passes
    // and split batches for loads). The batch's earlier draws never touched these pages (they would have loaded
    // them), so loading them first gives the same pixels. When the batch reads its target before drawing (a DATE
    // stencil sync, a destination copy), flushBatch loads them before that, in a pass of their own.
    std::vector<std::pair<Target *, PageSet>> batchLoads;

    std::vector<std::pair<Target *, PageSet>> flushLoads;
};
} // namespace ps2x::pc_renderer
