// [legendia] Part of the PC renderer's state (renderer.h). The battle's depth save and restore.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{
struct DepthCopyState
{

    GSTex0Reg clutGpuTex0{};

    // The battle's depth copies (legendia/native_effects.cpp, pc_depthcopy.frag, docs/journal/pc-renderer.md
    // "The battle's graphics in the PC renderer"): pages srcBase + k to dstBase + k for
    // the pages k of a rectangle of the 512-wide (FBW 8) buffers at 0x70 (the depth buffer) and 0x150, through the work
    // page 0x1C0. As GS memory every pixel keeps its value at its own coordinates:
    //   save     0x70 -> 0x150: a colour target at 0x150 gets the depth's R, G, B and A = 0x80;
    //   restore  0x150 -> 0x70: the depth target gets the colour's R, G, B;
    //   in place 0x70 -> 0x70: the depth buffer's pages become a colour target with its R, G, B and A = 0x80.
    // One pass over the rectangle at the images' own resolution (every sub-pixel keeps its value). Otherwise (a mask,
    // no source target) the game's draws run as they are.
    uint32_t depthCopyPsm = GS_PSM_Z24;
 // the depth buffer's format, from the last copy that read it
    std::unordered_map<uint64_t, Vulkan::ImageHandle> depthCopyScratch;

    // ================================================================== scanout
    Vulkan::ImageHandle scanoutImage;
};
} // namespace ps2x::pc_renderer
