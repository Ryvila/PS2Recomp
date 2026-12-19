// [legendia] Part of the PC renderer's state (renderer.h). Shader programs made on first use.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{
struct ProgramState
{

    // [legendia] pc_draw_pair.vert + pc_draw.frag with PS2X_PAIR (a multitexture pair in one draw): drawProgram's layout,
    // two more vertex inputs (binding 1) and outputs, and the second pass' parameters (binding 10, PairUbo).
    Vulkan::Program *dualProg = nullptr; // [legendia] pc_draw with two-source blending (PS2X_DUAL)
    Vulkan::Program *pairProg = nullptr;
    Vulkan::Program *pairRecProg = nullptr; // ... and a multitexture pair per record (PS2X_REC, PS2X_PAIR)
    Vulkan::Program *recProg = nullptr; // [legendia] pc_draw with draw records (PS2X_REC)
    Vulkan::Program *modelProgs[3] = {}; // [legendia] pc_model.vert (the GPU model path): plain, with draw records, with records and pairs

    // pc_vram.comp: 0 the target image (sampled), 1 aux (storage), 2 the VRAM (storage), 4 the address tables.
    // pc_copy.vert + pc_load.frag: a target's pages from the VRAM by a draw into it (loadPages).
    Vulkan::Program *loadProg = nullptr;

    // pc_copy.vert + pc_stencil.frag: a depth-stencil image's stencil from a colour image's alpha (stencilSync).
    Vulkan::Program *stencilProg = nullptr;

    Vulkan::Program *depthCopyProg = nullptr;
};
} // namespace ps2x::pc_renderer
