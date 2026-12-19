// [legendia] Part of the PC renderer's state (renderer.h). GS memory on the GPU: VRAM dispatches, CLUT loads, transient buffers.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// pc_vram.comp: one pixel per invocation; aux at binding 1 (staging, temporary or the CLUT ring), the image at 0.
struct VramPush
{
    int32_t a[4] = {}, b[4] = {}, c[4] = {};
    uint32_t mask[16] = {};
    uint32_t war[4] = {}; // (debug PS2X_PC_WAR_DEBUG: pushed only then, pc_vram.comp's Push.war)
};

// CLUT loads waiting for one dispatch (pc_vram.comp mode 7): they read the VRAM as it is now, so they run before
// anything writes it and before any draw that reads their slots.
inline constexpr size_t kMaxPendingCluts = 1024;

// The last CLUT load (for reading it straight from the VRAM while it is pending).
struct LastClut
{
    uint64_t serial = 0;
    uint32_t cbp = 0, cpsm = 0, csm = 0, base = 0, entries = 0;
    bool t4 = false;
    uint32_t tableVersion = 0; // [legendia] the page table version it reads through
};

// The last CLUT load as the game set it, and the VRAM write count then: a load with the same registers while
// the VRAM has not been written since reads the same entries into a slot that already holds them, so it is
// skipped (the game loads its CLUT before nearly every draw: each load ended the batch).
struct ClutLoadKey
{
    uint64_t tex0 = 0, texclut = 0, vramSerial = 0; // vramSerial 0: none
    bool operator==(const ClutLoadKey &o) const { return tex0 == o.tex0 && texclut == o.texclut && vramSerial == o.vramSerial; }
};

struct BufRef
{
    const Vulkan::Buffer *buf = nullptr;
    VkDeviceSize offset = 0, size = VK_WHOLE_SIZE;
};

struct VramState
{
 LastClut lastClut;

    uint64_t clutSerial = 0, clutFlushedSerial = 0;

    // Every write of the GPU VRAM (dispatches that write it, host pages copied up) counts here.
    uint64_t vramWriteSerial = 1;
 ClutLoadKey lastClutLoad;
    uint32_t clutCbpReg[2] = {0u, 0u}; // [legendia] the GS's CBP0 / CBP1 (TEX0 CLD 2-5; backend.cpp LoadClut)

    // [legendia] Three ivec4 per load (pc_vram.comp mode 7): the third holds the page table version current when the
    // load was queued, so a CPU transfer after it (new physical pages, a new version) leaves it queued.
    std::vector<std::array<int32_t, 12>> pendingCluts;

    uint32_t pendingClutFirstVersion = 0;

    int32_t pendingClutPrev = -1;

    Vulkan::BufferHandle clutDescs;

    std::vector<Vulkan::BufferHandle> transientKeep;
 // the blocks referenced until the command buffer is submitted
    // A device scratch buffer reused by page loads and local copies (dispatches are fenced by full barriers).
    Vulkan::BufferHandle scratchDev;

};
} // namespace ps2x::pc_renderer
