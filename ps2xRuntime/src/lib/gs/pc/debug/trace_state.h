// [legendia] Part of the PC renderer's state (renderer.h). Debug tracing: target hashes and write-after-read checks.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

struct ThashBuf
{
    Vulkan::BufferHandle buf;
    std::string name;
    VkDeviceSize size;
};

struct ThashSet
{
    uint64_t scan = 0;
    std::vector<ThashBuf> bufs;
    uint64_t serial = 0; // the submission that holds the copies
};

struct TraceState
{

    bool fencedSinceScanout = false;

    std::deque<ThashSet> thashPending;

    std::deque<std::pair<uint64_t, Vulkan::Fence>> thashFences;

    // Debug PS2X_PC_TARGET_HASH=<first>,<last>: at the scanouts in that range (counted from 1), every target image and
    // the VRAM pool are copied to buffers in the scanout's own submission, after its full barrier (no barrier,
    // submission or wait of their own), and hashed once a later fence says the GPU is done ([thash] lines): where two
    // runs part, with as little change to the GPU's timing as possible.
    uint64_t thashScan = 0;
    uint64_t batchScanSeen = ~0ull; // (PS2X_PC_BARRIER_SEL: the batch index within the scanout)
    int batchInScan = 0;

    // Debug PS2X_PC_REGION_HASH=<fbp>,<x0>,<y0>,<x1>,<y1> (GS pixels; with PS2X_PC_TARGET_HASH for the scanout
    // range): after each batch into that target whose box meets the region, the region of the image is copied out
    // and hashed once the GPU is done ([rhash] lines, numbered within the scanout): which draw makes two runs part.
    uint32_t rhashBatch = 0;

    uint32_t warGen = 1u, warLast[20] = {}, lastDispatchWar = 0;

    Vulkan::BufferHandle warBuf;

    // Debug: PS2X_PC_TARGET_REF=<log of a good run>: a buffer whose hash differs from that run's [thash] line is written
    // to tdump_<scan>_<name>.bin (at most 8); PS2X_PC_TARGET_DUMP=<first>,<last> writes every buffer of those scans
    // whose name starts with PS2X_PC_TARGET_DUMP_NAME (default "224/"): the pixels to compare with a bad run's.
    std::map<std::pair<uint64_t, std::string>, uint32_t> thashRef;

    bool thashRefLoaded = false;

    uint32_t thashDumps = 0;
};
} // namespace ps2x::pc_renderer
