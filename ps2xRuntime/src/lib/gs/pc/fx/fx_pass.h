// [legendia] Renderer::FxPass, shared by the effect files (the list stands at the top of native_fx.cpp).
#pragma once

#include "../renderer.h"

namespace ps2x::pc_renderer
{

// One effect pass over pages of a buffer (fxDrawPages): the source buffer bound (the target that holds it, else the
// VRAM) and one sprite per destination page through the normal draw path (targets, blending, FBMSK).
struct Renderer::FxPass
{
    std::shared_ptr<FxGpu> gpu;
    uint32_t srcBase = 0, dstBase = 0; // the buffers' first pages
    uint32_t fbw = 8;                  // both buffers' width in pages
    uint32_t first = 0, last = 0;      // the pages drawn (of the destination, in its order)
    uint32_t srcPages = 0;             // the source buffer's pages when they are not the pages drawn (0: first..last)
    bool usesSource = true, destSwap = false, abe = false;
    uint64_t alpha = 0x44u;
    uint32_t fbmsk = 0u;
    bool onePixel = false; // only the destination's pixel (0, 0) is drawn
    bool texels = false;   // the sprites carry the buffer's pixel positions as texture coordinates (the wobble)
};

} // namespace ps2x::pc_renderer
