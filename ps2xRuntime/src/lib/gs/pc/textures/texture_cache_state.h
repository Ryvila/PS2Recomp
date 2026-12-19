// [legendia] Part of the PC renderer's state (renderer.h). The PC texture cache: texture groups, entries and decodes.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// ================================================================== PC texture cache
// [legendia] A texel read from the VRAM costs the draw shader the GS's addressing: the swizzle table, the page table
// and the VRAM word, three dependent loads for each of the four bilinear fetches at every pixel (sixteen pixels per
// GS pixel at scale 4). The cache keeps a texture's raw texel values (the indices of T4/T8, the 16/24/32-bit values
// otherwise) in row order in a buffer of its own (tcBuf, the draw shader's binding 3): one load per fetch. The CLUT
// and TEXA stay in the shader, so the colours are the ones the GS layout gives, bit for bit. An entry is valid while
// no page it was decoded from has been written since (every VRAM write stamps its pages: stampPages). A texture
// without a valid entry is read from the VRAM as before and its decode is queued; the decodes (pc_vram.comp mode
// 10) run where a render pass ends anyway (flushBatch), so they never end one.
inline constexpr uint32_t kTcWords = 16u << 20; // 64 MB, used as a ring
inline constexpr uint32_t kTcHeader = 3u; // x0 | y0 << 16, w | h << 16, the value's width in bits
inline constexpr int kTcFlag = 8192;

// A rectangle of one texture (TBP0, TBW, PSM): its entries hold that rectangle with different contents (a streamed
// area holds a different texture after each upload, and the same ones again each frame).
inline constexpr uint32_t kTcNone = 0xFFFFFFFFu;

struct TcGroup
{
    uint64_t key = 0;
    uint32_t tbp0 = 0, tbw = 0, psm = 0;
    int x0 = 0, y0 = 0, w = 0, h = 0;
    PageSet pages;                 // every page its texels can live in (tcPagesOf)
    std::vector<uint16_t> blocks;  // every 256-byte block they live in (tcBlocksOf)
    uint32_t current = kTcNone;    // the entry decoded or found valid last
    uint64_t memoStamp = ~0ull;    // the content at vramStampNow == memoStamp (tcGroupContent)
    uint64_t memoContent = 0;
    bool memoOk = false;
    std::unordered_map<uint64_t, uint32_t> byContent; // content -> entry
};

struct TcEntry
{
    uint32_t group = kTcNone;
    uint32_t word = 0, words = 0;    // where in tcBuf (header and values)
    uint64_t stamp = 0, checked = 0; // vramStampNow when decoded (or found to hold the pages' content), when last found valid
    uint64_t content = 0;            // the blocks' content when decoded, when `hashed`
    bool hashed = false;
    bool live = false;               // findable; a dropped entry keeps its words until the ring passes
    uint32_t gen = 0;                // which decode (an index is reused): the linear images made from it name it
};

// A queued decode. One of pages the CPU knows (`hashed`) reads them through the page table version of the bind
// (`version`): the CPU's writes since went into fresh physical pages (the page pool), so that version still holds
// what the draw saw, even when the streamed area holds the next texture by the time the decode runs. The GPU's own
// writes go into the pages in place: these decodes run before any of them (dispatchVram). Freed physical pages wait
// for them (freeReplaced). Others read the VRAM as it is when they run.
struct TcReq
{
    uint32_t group;
    uint32_t version;
    uint64_t stamp, content; // vramStampNow and the content at the bind
    bool hashed;
};

struct TextureCacheState
{
            // texMode.z: texels from the cache entry at texOffset.x
    uint64_t vramStampNow = 0;

    std::array<uint64_t, kPages> pageStamp{};

    std::array<const char *, kPages> pageStampWho{};
 // (debug PS2X_PC_DETAIL_STATS: who stamped it last)
    const char *stampWho = "other";

    uint32_t tcGenNext = 0;

    uint32_t tcUsedEntry = 0xFFFFFFFFu;
  // the entry tcUse gave the draw last (linBind)
    std::vector<TcGroup> tcGroups;

    std::unordered_map<uint64_t, std::vector<uint32_t>> tcGroupsByKey;

    std::vector<TcEntry> tcEntries;

    std::vector<uint32_t> tcFree;

    std::deque<uint32_t> tcRing;
 // entries in allocation order (the oldest first)
    uint32_t tcHead = 0;

    std::vector<TcReq> tcPending;

    Vulkan::BufferHandle tcBuf;

    // The content of a page the CPU knows (hostValid: the host copy is what the GPU holds), hashed once per stamp, per
    // 256-byte block. [legendia] The game streams textures through a few VRAM areas: a texture is uploaded, drawn
    // with, and the next one uploaded over it; the same textures come back every frame. Content hashes let an entry
    // stay valid when its blocks were written with what they held when it was decoded (pageStamp alone would decode
    // every texture again each time it is uploaded). Blocks, not pages: a small texture shares its page with others
    // uploaded in between (the font's 64 x 64 T4 at block 16 of the last page).
    std::vector<uint32_t> swzCpu;
 // the GPU's address tables (createGpuResources)
    std::array<std::array<uint64_t, 32>, kPages> blockHash{};

    std::array<uint64_t, kPages> pageHashStamp{};
};
} // namespace ps2x::pc_renderer
