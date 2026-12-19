// [legendia] Part of the PC renderer's state (renderer.h). Binding a draw's texture.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{
struct TextureBindState
{

    // The queued decodes (pc_vram.comp mode 10), outside a render pass, one barrier for all of them: first the ones
    // through their bind's table version, then (unless `versionedOnly`: a GPU write to the VRAM is about to be
    // recorded) the others, after the queued transfers (the VRAM as the draws after them read it).
    bool tcBound = false;
};
} // namespace ps2x::pc_renderer
