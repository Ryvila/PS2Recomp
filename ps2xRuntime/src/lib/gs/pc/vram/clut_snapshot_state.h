// [legendia] Part of the PC renderer's state (renderer.h). CLUTs on the GPU: the ring and snapshots taken from targets.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// CLUTs the GPU copies out of targets (loadClutGpu): 256 RGBA8 entries per slot, binding 6.
inline constexpr uint32_t kClutSlots = 8192;

inline constexpr int kClutSnapFlag = 4096; // texMode.z
// [legendia] With kClutSnapFlag: the position is the primitive's, in its vertices' fog ((x >> 3) | (y >> 3) << 8;
// clutPerVertex), so the draws of a run of loads from one image (the field's palette effect: a block drawn per
// load, ~200 a frame) are one batch and one draw call instead of one each.
inline constexpr int kClutVertexFlag = 32768;

struct ClutSnapshotState
{

    Vulkan::BufferHandle fxDummy;

    Vulkan::BufferHandle clutRing, auxDummy;

    uint32_t clutRingNext = 0;

    int32_t clutGpuSlot = -1;
 // the CLUT buffer is this slot (else the CPU array clut)
    // [legendia] A CLUT loaded from a CT32 target (clutFromTarget): the CLUT buffer is the 256 entries of a CSM1 16x16
    // load at (clutSnapX, clutSnapY) in the target copy snapImage (clutGpuSlot is stale while clutSnapActive). The draws
    // read them there, the first sub-pixel as the write-back does (pc_draw.frag, texMode.z 4096): no write-back, no
    // dispatch and no break in the render pass (the field's palette effect loads ~200 CLUTs a frame from its image).
    bool clutSnapActive = false;

    int32_t clutSnapX = 0, clutSnapY = 0;

    uint64_t clutSnapSerial = 0;
 // texMode.z
    // The copy: of target snapTargetId's image snapSrc as it was at one moment. snapDirtyBits marks the target's 8x8
    // blocks written since (draws, page loads); anything else that writes a target image drops it (snapDrop).
    Vulkan::ImageHandle snapImage;

    uint64_t snapTargetId = 0;

    const Vulkan::Image *snapSrc = nullptr;

    uint32_t snapBw = 0, snapBh = 0;

    std::vector<uint64_t> snapDirtyBits;

    PageSet snapPre;
                         // pages loaded into the copy from the VRAM (snapTake)
    std::array<uint64_t, kPages> snapPreStamp{};
 // their VRAM stamp then
    std::unordered_map<uint64_t, Vulkan::ImageHandle> snapScratch;
};
} // namespace ps2x::pc_renderer
