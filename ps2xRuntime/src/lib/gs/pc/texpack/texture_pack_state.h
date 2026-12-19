// [legendia] Part of the PC renderer's state (renderer.h). Replacement textures from a PCSX2 texture pack.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// The VRAM path's texture (bindTexture): from a valid entry when there is one, else a decode queued.
// [legendia] Texture replacement packs made for PCSX2 (texpack/texture_pack.h). The texture's PCSX2 name is worked out
// from the host copy of the GS memory and the CPU's CLUT buffer, memoized while the pages and the CLUT stay the
// same. A name the pack has is loaded on the loader thread (texpack/texture_pack.h Loader) the first time it is seen; the
// draws sample the original until the image is on the GPU. The images stay loaded up to a budget of GPU memory
// (PS2X_TEX_REPLACE_BUDGET_MB, 4096); past it those used least recently are let go (loaded again when seen again).
inline constexpr int kTrFlag = 16384;

struct TrImage
{
    int state = 0; // 1 requested, 2 on the GPU, 3 failed
    bool ahead = false;     // requested ahead of any draw (texpack/preload.h), and no draw has waited for it
    uint64_t loadedUse = 0; // lastUse as it was set when the image came (a later value: a draw used it)
    Vulkan::ImageHandle image;
    uint64_t lastUse = 0;
    size_t bytes = 0;
    int origMinA = 0; // the original palette's lowest alpha (worked out with maxA; 0: not known)
    int origCoverA = -1; // [legendia] ... the lowest among those entries that is not clear (texrep::usedMinAlpha covered; -1: none or not known)
    int origUsedMinA = -1; // [legendia] ... the lowest alpha among the entries its texels use (texrep::usedMinAlpha; -1: not known)
    int maxA = -2; // the original's highest alpha (texrep::clutMaxAlpha; -1 none, -2 not worked out yet)
    int minA = 0;  // [legendia] no texel of the image has a lower alpha (texrep::imageMinAlpha)
};

// The answer per binding (TEX0's texture fields, CLAMP, TEXA): its name and image, valid while no page of the texels
// it hashed got a newer stamp (every write to the VRAM stamps its pages, as the texture cache relies on) and, for
// a palette, while the CLUT hashes the same (the game loads the CLUT a few hundred times a frame, mostly with the
// same colours). Most binds are answered here with a few compares.
struct TrBind
{
    uint64_t k1 = 0, k2 = 0, stamp = 0, clut = 0;
    std::array<uint16_t, 8> pages{};
    uint32_t npages = 0;
    TrImage *image = nullptr; // (unordered_map nodes stay put)
    bool valid = false;
};

// [legendia] On the loader thread (texrep::Loader::prepare): the image's levels copied into a host staging buffer
// in the layout Granite copies from, so the GS worker only records the transfer (create_image_from_staging_buffer)
// instead of copying up to megabytes per image on its own thread. Granite's buffer creation and mapping are
// thread-safe (its memory lock, thread-safe handle pools) and need no command buffer for host memory. Left to
// the GS worker (the old path) if the levels are not packed as Granite lays them out.
// With a thread index of its own (SetLoaderThreadIndex), the loader thread also creates the image: the GS worker
// then only takes the handle. Granite records and submits that transfer under its device lock, and the image's
// layout transition reaches the graphics queue as a semaphore its next submission waits for, as from any thread.
struct TrPrepared
{
    Vulkan::InitialImageBuffer staged;
    Vulkan::ImageHandle image;
};

// Per texture (address, size, rectangle): its name's hash, worked out again only when its blocks hold something
// else. Pages get a new stamp each time the game uploads into them, mostly with the texture they held (it streams
// the same textures through a few areas every frame); the raw blocks' XXH3 (fast) tells, and the row-by-row
// expansion PCSX2 hashes small and region textures with (slow, a texel at a time) is only done for new content.
struct TrMemo
{
    uint64_t key2 = 0, stamp = 0, blocks = 0, hash = 0;
    bool ok = false, valid = false;
};

// [legendia] The entries a load gave, by the load (CBP, CPSM, CSM, CSA, 4/8 bit, TEXCLUT) and the newest stamp of
// the pages it read (every VRAM write stamps its pages: stampPages): the game loads the same few CLUTs from
// unchanged pages over a thousand times a frame, and a repeat is a copy instead of a read through the layout.
// (Words the CPU learns later without a write stay unknown here until the next write: only less is known.)
struct TrClutLoadMemo
{
    uint64_t key = 0, stamp = 0;
    bool valid = false;
    std::array<uint32_t, 256> v{};
    std::array<bool, 256> ok{};
    std::array<uint64_t, 16> bh{}; // per block of 16 entries, as linBind hashes them (linPalBlockHash)
    uint64_t gen = 0;              // a new one at every fill
};

struct TexturePackState
{
    int trLastOrigMinA = 0; // (its TrImage::origMinA)
    int trLastOrigUsedMinA = -1; // (its TrImage::origUsedMinA)
    int trLastOrigCoverA = -1; // (its TrImage::origCoverA)
    int trLastMinA = 0; // (the image trLookup returned last: TrImage::minA)
 // texMode.z
    texrep::Pack trPack;

    texrep::Loader trLoader;

    uint64_t trUseClock = 0;

    std::unordered_map<uint64_t, TrBind> trBinds;

    std::unordered_map<texrep::Name, TrImage, texrep::NameHash> trImages;

    // The wait budget left in this frame (trWaitFirst; reset by scanout).
    double trWaitLeftMs = g_pcEnv_PS2X_TEX_REPLACE_WAIT_MS;
    // A frame drawn while an image asked for had not come (the wait's budget ran out): the original stood in its place,
    // and a pack's image may be laid out differently (a portrait of another width). Such a frame is not shown: the
    // picture before stays (Renderer::scanout) until the images are there, for at most PS2X_TEX_REPLACE_HOLD_MS, and
    // not again before a whole frame has been shown (a place that streams new images in shows them as they come).
    uint32_t trAsked = 0;    // images asked of the loader thread and not taken yet
    bool trShort = false;    // this frame is such a frame
    bool trHoldSpent = false; // the hold ran out, and no whole frame has been shown since
    bool trHolding = false;
    std::chrono::steady_clock::time_point trHeldSince{};

    std::vector<texrep::Loader::Done> trDone;
    std::vector<texrep::DiscRead> trReads;
    // Images asked for ahead (texpack/preload.h): what was learned, the disc's recent reads, and the reads that
    // asked, until it is known which of their images were drawn.
    texrep::AheadMap trAhead;
    struct TrAheadFire
    {
        uint64_t vb;
        uint32_t key;
        uint64_t useClock;
    };
    std::deque<std::pair<uint64_t, uint32_t>> trRunStarts; // (vblank, the read's first sector)
    std::deque<TrAheadFire> trAheadFires;
    std::array<uint32_t, 8> trReadEnds{}; // where the recent reads ended (a read that goes on from one is the same run)
    uint32_t trReadEndAt = 0;
    uint64_t trVb = 0, trAheadSavedVb = 0;
    bool trAheadDirty = false;
    std::string trAheadFile;

    uint64_t trBytes = 0;

    unsigned trThreadIndex = ~0u;

    bool trLoaded = false;

    std::FILE *trLog = nullptr;

    std::vector<uint8_t> trScratch;

    std::unordered_map<uint64_t, TrMemo> trTexMemo;

    // The row-by-row hashes by the raw blocks' hash (with the texture's address, size and rectangle): an area the game
    // uploads different textures into, frame after frame, has each of them hashed once.
    std::unordered_map<uint64_t, std::pair<uint64_t, bool>> trExpanded;

    // The CLUT's hashes for this version of trClut (trClutGen), per reading of it (CPSM, CSA, 4/8 bit, TEXA): a draw reads it
    // one or two ways, so a few slots.
    std::array<std::pair<uint64_t, uint64_t>, 4> trClutMemo{};

    uint32_t trClutMemoN = 0;

    uint64_t trClutGen = ~0ull;

    std::unordered_map<texrep::Name, bool, texrep::NameHash> trSeen;

    // Per 256-byte block of a page the CPU does not know (hostValid), the 64 words whose host copy is current: GPU
    // transfers write them there too (gpuTransferChunk). Only with a texture pack (its naming reads them).
    std::vector<uint64_t> wordKnown = std::vector<uint64_t>(static_cast<size_t>(kPages) * 32u, 0u);

    // [legendia] The CLUT buffer as the texture pack's naming sees it, apart from the renderer's: every load reads its
    // entries from the host copy where the CPU knows the words, whichever way the renderer loads it (on the CPU, on
    // the GPU, from a target copy). The renderer goes on with GPU loads after one from GPU-written pages until a full
    // 256-entry load; the menus load 16-entry palettes the whole time, so the renderer's CPU CLUT stays unknown there.
    std::array<uint32_t, 256> trClut{};

    std::array<bool, 256> trClutOk{};

    uint64_t trClutVer = 1;

    // (allKnown: every page the load reads is one the CPU knows, so no word needs checking.) Each block of 16 entries
    // gets a new version when it changes (trClutBlockVer: the linear images hash the CLUT per block).
    std::array<uint32_t, 16> trClutBlockVer{};

    // Per block of trClut: the memo fill (gen * 16 + its block) it holds, valid while its version is the one then (a
    // repeat of the same load leaves it as it is without comparing the entries).
    std::array<uint64_t, 16> trClutBlockSrc{};

    std::array<uint32_t, 16> trClutBlockSrcVer{};

    uint64_t trClutMemoGen = 0;

    std::vector<TrClutLoadMemo> trClutLoadMemo = std::vector<TrClutLoadMemo>(128);
};
} // namespace ps2x::pc_renderer
