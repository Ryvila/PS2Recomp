// [legendia] Part of the PC renderer's state (renderer.h). Which pages the GPU wrote, learning, texture feedback.
#pragma once

#include "../renderer_deps.h"
#include "page_pool_state.h"

namespace ps2x::pc_renderer
{
struct PageTrackingState
{

    std::vector<LearnCopy> learnCopies;

    uint64_t submitCount = 0;

    // The host copy's page into a fresh physical page (the GPU reads it from the next table version on). A page put
    // since the last table version was written is in a physical page nothing maps yet (freshSlot): that one is written
    // again, only the words of `patch` (the patch the host copy just got; null: all of it). Only writes reach the
    // pool (it is write-combined device memory: no reads).
    PageSet freshSlot;

    PageSet vramDirty;
 // pages the host copy changed since the last upload
    bool texCacheValid = false;
 // the texture of texCacheKey was synced since the last TEXFLUSH (or VRAM write)
    PageSet texCachePages;
      // the pages of it synced so far
    Vulkan::ImageHandle feedbackCopy, feedbackOf;
 // the copy a feedback draw samples, of that target image
    PageSet feedbackPages;
                        // the pages of it copied since the texture cache was last valid
    PageSet feedbackStale; // pages some target image got new contents for since the copy took them (a draw, a load, a
                           // carry, a native effect): they are copied again when the texture cache empties
    PageSet mapPages; // the pages of the texture bindTexture last bound by address ("rtt mapped"), for a read of the draw's own target
    std::unordered_map<uint64_t, Vulkan::ImageHandle> feedbackScratch;
};
} // namespace ps2x::pc_renderer
