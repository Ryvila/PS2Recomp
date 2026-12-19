// [legendia] Part of the PC renderer's state (renderer.h). Linear images: decoded textures in a bindless table.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// ================================================================== linear images
// [legendia] A bilinear draw from the texture cache filtered by the GPU's sampler, as a PC game's textures are:
// the entry with its CLUT (or TEXA) applied, as an RGBA image (pc_texrgba.comp), sampled through the replacement
// path (pc_draw.frag replacementTexel, texMode.z 16384) instead of the GS's four texel reads and four CLUT reads
// per pixel. The weights are the GPU's (8 fractional bits on the GPUs this runs on) instead of the GS's 4: the colours
// can differ by a step where a texture is magnified. An image is made where the decodes run (outside a render
// pass); the draws until then read the entry as before. It is named by the entry (index and decode), the texels it
// holds, TEXA and the CLUT's entries, so it is as valid as the entry: a texture written again gives a new entry.
// Only a CLUT the CPU loaded (its entries known here); one the GPU loaded reads the entry as before.
inline constexpr uint64_t kLinBudget = 768ull << 20;

struct LinImage
{
    Vulkan::ImageHandle image;
    uint32_t entry = 0, gen = 0;     // the entry to make it from (an entry with the same content, when it is gone)
    uint32_t slot = ~0u;             // its place in the table (linTable), once made
    uint32_t group = 0;
    uint64_t content = 0;
    bool byContent = false;
    int x0 = 0, y0 = 0, w = 0, h = 0;
    uint32_t texa = 0;
    std::array<uint32_t, 256> pal{};
    uint64_t lastUse = 0;
    bool ready = false;
    int coverA = -1; // the lowest among those entries that is not clear (-1: none, or no CLUT)
    int minA = -1; // the lowest alpha among the CLUT entries its texels use: no texel of any level is lower (-1: no CLUT, not known)
};
 // let-go images by size (w | h << 16)
// The table: an image per slot (empty: free), written again as a new descriptor set whenever images are made (the
// sets before it stay as they are for the draws recorded with them; a pool that is full goes with the next
// submission and is freed when the GPU finished it, Retirement::pools).
inline constexpr uint32_t kLinMaxSlots = 16384u;

// An image's levels: with texFilter down to 4 texels on the shorter side (as texpack/mip_chain.cpp), otherwise one.
inline uint32_t linLevels(int w, int h)
{
    uint32_t n = 1;
    if (texFilter() != 0)
        for (int s = std::min(w, h); s >= 8; s >>= 1)
            ++n;
    return n;
}
inline uint64_t linImageBytes(int w, int h)
{
    const uint64_t b = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4u;
    return linLevels(w, h) > 1u ? b + b / 3u : b;
}

// Per CPU CLUT slot: the hash of its entries as the last draw read them (from CSA, 16 or 256), until it is written.
struct LinSlotMemo
{
    uint32_t base = 0, n = 0;
    uint64_t hash = 0;
    bool valid = false;
    uint64_t ver = 0;
};

struct LinLast
{
    bool valid = false;
    uint32_t entry = 0, gen = 0, csa = 0;
    uint64_t stamp = 0, pal = 0, epoch = 0;
    std::array<int32_t, 11> in{};
    LinImage *li = nullptr; // (null: the draw keeps the texture cache's entry)
};

// The content now of the blocks with the texels a draw can sample (false: a block neither on a page the CPU knows nor
// with every word written by a transfer since the GPU drew there, wordKnown), once per vramStampNow. Only those blocks:
// the texture cache's group can be wider than the texture, and then what stood beside it decided whether the draw got
// an image, which made single pixels differ from run to run.
struct LinTexelMemo
{
    std::vector<uint16_t> blocks;
    uint64_t stamp = ~0ull, content = 0;
    bool ok = false;
};

// [legendia] A texture pack's replacement image in the same table (trTableSlot): a draw names it by its slot, as a
// linear image, so a batch can hold primitives with different replacement images (draw records).
struct TrSlot
{
    uint32_t slot = 0;
    uint64_t lastUse = 0; // submitCount
};

struct LinearImageState
{
    std::unordered_map<const Vulkan::Image *, TrSlot> trSlots;
    bool linTableDirty = false; // a slot was given out since the table was written
    uint64_t trSlotsSwept = 0;

    std::unordered_map<uint64_t, LinImage> linImages;

    std::unordered_map<uint32_t, std::vector<Vulkan::ImageHandle>> linFree;

    std::vector<Vulkan::ImageHandle> linSlots;

    std::vector<uint32_t> linSlotsFree;

    Vulkan::BindlessDescriptorPoolHandle linPool;

    Vulkan::BindlessDescriptorSet linSet;

    uint32_t linSetGen = 0, linBoundGen = ~0u;

    uint64_t linBoundSubmit = ~0ull;

    const Vulkan::CommandBuffer *linBoundCmd = nullptr;

    bool linTableBroken = false;
 // (no bindless: the draws keep the texture cache's entries)
    std::vector<Vulkan::BindlessDescriptorPoolHandle> linPoolsRetire;

    uint64_t linFreeBytes = 0;

    std::vector<uint64_t> linPending;

    uint64_t linBytes = 0, linClock = 0;

    std::vector<LinSlotMemo> linSlotMemo;

    // Per texture cache entry: its last draw's inputs and what linBind made of them (a draw mostly repeats the one before
    // with the same texture: the same CLUT, nothing written since; draws alternate between textures, a multitextured
    // object's base and light map). Its CLUT by content (the game loads a CLUT before nearly every draw, the same few
    // over and over); linEpoch: an image let go.
    uint64_t linEpoch = 0;

    std::vector<LinLast> linLastBy;

    std::unordered_map<uint64_t, LinTexelMemo> linTexelMemo; // by group and rectangle

    std::array<uint64_t, 16> linBlockHash{};
 // trClut's blocks of 16 entries hashed, at trClutBlockVer
    std::array<uint32_t, 16> linBlockVer{};

    std::array<bool, 16> linBlockOk{};

    Vulkan::Program *texRgbaProg = nullptr;
    Vulkan::Program *texMipProg = nullptr; // the smaller levels (texFilter)
};
} // namespace ps2x::pc_renderer
