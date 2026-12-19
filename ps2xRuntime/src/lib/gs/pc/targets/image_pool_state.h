// [legendia] Part of the PC renderer's state (renderer.h). The pool of target images and the list of images made in earlier runs.
#pragma once

#include "../renderer_deps.h"
#include "target_state.h"

namespace ps2x::pc_renderer
{
struct ImagePoolState
{

    // The target (and offset) that stands for a buffer at (base page, width, format): an existing target with the same
    // width and format whose page grid holds that base page, else a new one. Targets of another layout over the pages
    // the draw will touch are written back and dropped.
    // A new image for the target, rows rounded up to whole pages; the old contents copied over when it grows.
    // Target images are pooled by size and format: the game drops and recreates aliased targets every frame.
    std::unordered_map<uint64_t, std::vector<Vulkan::ImageHandle>> imagePool;

    // [legendia] Target images known from earlier sessions (target_images.txt next to the pipeline cache): a new target
    // image is a large allocation (~29 MB at scale 4) that took ~3 ms each, several at once on entering a battle (a
    // frame shown twice). The sizes this machine's sessions have allocated, and how many of each, are made at the first
    // target and put in the pool, so the game takes them from there. Key: width | rows << 16 | depth << 32 (unscaled).
    std::map<uint64_t, uint32_t> targetImageList;
    // from the file: key -> images
    std::map<uint64_t, uint32_t> targetImageSession;
 // allocated in this session: key -> images
    bool targetImagesChanged = false, targetImagesMade = false;
};
} // namespace ps2x::pc_renderer
