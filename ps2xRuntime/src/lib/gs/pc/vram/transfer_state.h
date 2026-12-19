// [legendia] Part of the PC renderer's state (renderer.h). Host-to-GS transfers and uploads.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{
 // (debug PS2X_PC_OPTRACE)
// The queued transfers' rectangles: two transfers into the same buffer (base, width, format) at disjoint
// rectangles write disjoint words, so they need no order between them even in the same pages.
struct UploadRect
{
    uint64_t transfer;
    uint32_t dbp, dbw, dpsm;
    int x0, y0, x1, y1;
};

// A CLUT load (TEX0 CLD): the CLUT buffer is a slot of the GPU ring; the load copies the previous slot with the
// loaded entries read from the GPU VRAM into a new slot (pc_vram.comp mode 5), which later draws read.
// [legendia] A CSM1 CLUT's entries in the CLUT buffer's first page: entry k's pixel there (cbp << shift adds the
// buffer's start), for CT32 / CT16 / CT16S, 16 or 256 entries.
struct ClutPlaces
{
    uint32_t shift = 0, bits = 0;
    std::array<uint32_t, 256> at{};
};

struct TransferState
{

    uint64_t texCacheKey = 0;

    // Host -> local transfers are queued (upload) and written by one dispatch (pc_vram.comp mode 9) when anything
    // next uses the GPU VRAM: a burst of transfers before the next draw (a battle frame has ~450 chunks in ~145
    // bursts) is one dispatch, with no barrier between its chunks. The chunks of one transfer never overlap; a
    // transfer over pages a queued one writes waits for that one (flushUploads first). The CLUT loads queued before
    // read the VRAM as it was: they run first. Every reader and writer of the GPU VRAM calls flushUploads first
    // (dispatchVram, flushBatch, loadPages, the read-backs, uploadVram).
    uint64_t transferId = 0, uploadTransfer = 0;

    std::vector<uint8_t> uploadData;
                // the queued chunks' packed pixels (each 4-byte aligned)
    std::vector<std::array<int32_t, 12>> uploadDescs;
 // per chunk (pc_vram.comp mode 9)
    PageSet uploadPages;
    // [legendia] The VRAM pages the batch being recorded reads on the GPU: its textures' pages, a CLUT's when
    // the shader reads it from the VRAM (noteBatchRead), and the pages loaded into its targets with it
    // (addBatchLoad). flushBatch runs the queued transfers first only when one
    // of them writes such a page; the others stay queued for the next real use of their pages. batchReadsAll: a
    // draw whose pages are not known this way (an effect's set-up draws).
    PageSet batchReads;
    bool batchReadsAll = false;
    // (per queued chunk, beside uploadDescs: its transfer, and whether the chunk is the whole transfer)
    std::vector<std::pair<uint64_t, bool>> uploadDescInfo;

    PageSet opTraceUploadPages;

    std::vector<UploadRect> uploadRects;

    uint32_t uploadMaxPixels = 0;

    int32_t uploadChunkWord = 0;

    std::unordered_map<uint64_t, Vulkan::ImageHandle> destScratch;

};
} // namespace ps2x::pc_renderer
