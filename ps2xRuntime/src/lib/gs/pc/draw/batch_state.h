// [legendia] Part of the PC renderer's state (renderer.h). The draw batch being built and the multitexture pair held for it.
#pragma once

#include "../renderer_deps.h"
#include "../targets/target_state.h"

namespace ps2x::pc_renderer
{

// ------------------------------------------------------------------ batching
struct DrawKey
{
    Target *color = nullptr;
    Target *depth = nullptr;
    int32_t dx = 0, dy = 0;
    uint64_t stateHash = 0;
};

struct FxGpu;

// (The plain fields apart from the handles: DrawState's assignment copies them as they are.)
struct DrawStateFields
{
    PcPush push{};
    int texFlags = 0;          // added to texMode.z: 64 swap the page's quadrants, 128/256 a Z24/Z32 depth image
    bool replaced = false;        // [legendia] texture is a replacement image (texpack/texture_pack.h, texMode.z 16384)
    bool linear = false;          // [legendia] ... or a linear image (linBind: a texture cache entry as RGBA)
    bool named = false;           // [legendia] its texture by name (textures/named.cpp): reads neither the VRAM nor a texture cache entry
    int namedMinA = -1;          // [legendia] ... a linear image by name: its palette's lowest alpha (-1: not known)
    bool blend = false;
    VkBlendFactor srcColor = VK_BLEND_FACTOR_ONE, dstColor = VK_BLEND_FACTOR_ZERO;
    VkBlendOp colorOp = VK_BLEND_OP_ADD;
    uint32_t writeMask = 0xF;
    bool depthTest = false, depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    VkRect2D scissor{};
    int outMode = 1;         // the colour pass' shader output (pc_draw.frag, misc.w)
    bool mulDst = false;     // Cd * C: a second colour pass dst += dst * max(C - 1, 0)
    int coverA = -1;         // [legendia] the lowest alpha a texel of the game's texture has that is not clear (LinImage::coverA, TrImage::origCoverA; -1: not known)
    int linMinA = -1;        // [legendia] a linear image: the lowest alpha its texels have (LinImage::minA; -1: not known)
    int repOrigUsedMinA = -1; // [legendia] a texture pack image: the lowest alpha the original's texels have (TrImage::origUsedMinA; -1: not known)
    int repMinA = 0;         // [legendia] a texture pack image: no texel has a lower alpha (TrImage::minA)
    int repOrigMinA = 0;     // [legendia] ... the original texture's lowest alpha (TrImage::origMinA)
    bool mulOnce = false;    // [legendia] ... which this primitive does not need: its C cannot pass 1 (Submit, per primitive)
    uint32_t gsAlpha = 0;    // [legendia] blended: the GS's A | B << 2 | C << 4 | D << 6, FIX << 8, bit 31 (pairs)
    // Second pass for pixels failing the alpha test (AFAIL other than KEEP).
    bool failPass = false;
    uint32_t failWriteMask = 0xF;
    bool failDepthWrite = false;
    // DATE as a stencil test: 0 off, else DATM + 1 (push.dest.x is then 0; it is set for DATE from a copy).
    uint32_t stencilDate = 0;
    // The alpha MSB the draw writes (Submit, per primitive): -1 no alpha written, 0 or 1 the same everywhere, 2 it
    // varies (from the texture, or vertex alphas on both sides of 0x80).
    int alphaMsb = -1;
};

struct DrawState : DrawStateFields
{
    std::shared_ptr<FxGpu> fx; // a native effect (FxGpu, binding 5) instead of a texture
    Vulkan::ImageHandle texture; // the target image sampled directly (render to texture), else none (VRAM)
    Vulkan::ImageHandle clutSnap; // [legendia] the target copy the CLUT is read from (texMode.z 4096, uDest), else none

    DrawState() = default;
    DrawState(const DrawState &) = default;
    DrawState(DrawState &&) noexcept = default;
    DrawState &operator=(DrawState &&) noexcept = default;
    // [legendia] A state is copied for every change of state in a batch (batchState, the records), and most of the
    // time the image is the one already held: its counter (atomic, the handle is shared with other threads) is then
    // left alone. A fifth of a model pass' time was these counters with a texture pack (2026-12-18).
    DrawState &operator=(const DrawState &o)
    {
        static_cast<DrawStateFields &>(*this) = o;
        if (fx != o.fx)
            fx = o.fx;
        if (texture.get() != o.texture.get())
            texture = o.texture;
        if (clutSnap.get() != o.clutSnap.get())
            clutSnap = o.clutSnap;
        return *this;
    }
};

// [legendia] The second pass' DATE for pc_draw.frag pairBlend (aTex.w bits 2-3): 4 only over an alpha under 0x80, 12 from 0x80 up.
inline int32_t pairDate(const DrawState &a)
{
    const int32_t d = a.stencilDate != 0u ? static_cast<int32_t>(a.stencilDate) : a.push.dest[0]; // (DATM + 1)
    return d == 0 ? 0 : d == 2 ? 12 : 4;
}

// [legendia] Draw records: the states of a batch that holds more than one. A PC game draws many objects in one call
// with a material index per vertex; here the "material" is the GS state a primitive was sent with (its texture, CLUT,
// alpha test, blend, colour mask: everything in DrawState but the targets, the depth state and the scissor). The game
// changes that state every few primitives (a menu page: 1700 times a frame, a battle: 2000), and each change used to
// end the batch: a draw call, its push constants and its bookkeeping per change. Now the primitive joins the batch
// with a record of its own when both states can be drawn by the record program (recEligible) and share the pipeline's
// fixed state (recCompatible). The primitives keep their order inside the one draw call, as the GS drew them.
struct BatchRec
{
    DrawState ds{};
    uint64_t hash = 0;
    uint32_t version = 0xFFFFFFFFu; // the page table version it reads the VRAM through, once sealed (Renderer::sealBatch)
    // A multitexture pair fused into the record (Renderer::commitPair): the second pass' state; its vertices in
    // batchSecond, at the record's range.
    bool paired = false;
    // [legendia] The pair's base image can have holes that get no second pass either (Renderer::modelHolesUnlit, a
    // texture pack image's own holes): the one draw keeps the base pass' alpha test.
    bool pairHoles = false;
    DrawState pair{};
    uint64_t pairHash = 0; // (the second pass' state hash: a model block's pair takes the record of the block before it)
};

struct BatchState
{

    std::vector<BatchRec> batchRecs;                         // empty: the batch is one state (batchState), as before
    std::vector<std::pair<uint32_t, uint32_t>> batchRanges;  // first vertex, record: the vertices from there on
    std::vector<std::pair<uint32_t, uint32_t>> flushRanges;  // flushBatch: the ranges of the batch it draws
    static constexpr size_t kMsbRunsMax = 8;                 // flushBatch: the most runs of one alpha MSB a record draw is split into (without DATE)
    // [legendia] The batch's records hold a state with DATE as a stencil test (every record then keeps
    // Renderer::recDateStrict, none is a pair).
    bool batchRecDate = false;
    // [legendia] No primitive of the batch lies over an earlier one of it (by their boxes against the batch's box):
    // what a draw with DATE needs to read a copy of the target instead of the stencil (flushBatch).
    bool batchApart = true;
    // [legendia] The batch's first primitive writes every pixel of the target with one alpha MSB, untested (a clear;
    // flushBatch notes it in the target, Target::uniformEpoch).
    bool batchFirstCovers = false;
    // A record draw's run: the ranges in a row that share the pipeline's fixed state (the depth test and write, the
    // scissor, the stencil's mode). One draw call each, in the batch's order.
    struct StencilRun
    {
        uint32_t first, count, mode, ref, write;
        bool depthTest, depthWrite;
        VkCompareOp compare;
        VkRect2D scissor;
        uint32_t ad = 0; // 0x10 | its colour write mask: records blending with the target's alpha (Renderer::recAd)
    };
    std::vector<StencilRun> flushRuns; // flushBatch: a record draw's runs
    // [legendia] A batch with one state, sealed (sealBatch): its page table version. sealMix goes into the state hash
    // of the primitives after a seal, so they start a record of their own (with the version of their time).
    // The second pass' vertices of the records with a pair (the vertices before them: zeros), and where the base
    // primitives of the pair being recorded start in the batch (the start of its last range).
    std::vector<PcVertex> batchSecond, flushSecond;
    size_t pairFrom = 0;
    // The boxes of the batch's primitives with a failing-pixel pass; the first failBoxesPrior of them belong to
    // earlier ranges (states) than the batch's last. A primitive over one of those ends the batch: its passing
    // pixels would be drawn before that primitive's failing pixels (the records' second draw, flushBatch).
    std::vector<std::array<int32_t, 4>> failBoxes;
    size_t failBoxesPrior = 0;
    // ... or, in a batch of records, starts a new part of it there (batchCuts: where each part after the first
    // starts, in the batch's vertices): flushBatch draws a part's passing and then its failing pixels before the
    // next part's, which is the order the batch's end gave. The text's letters are such draws, a hundred a picture
    // in a menu, and each ended a batch.
    std::vector<uint32_t> batchCuts, flushCuts;
    uint32_t batchVer = 0xFFFFFFFFu;
    uint64_t sealMix = 0;
    bool batchCoarse = false;                                // [legendia] the batch being drawn is shaded per 2 x 2 pixels (coarseBatch)
    // [legendia] Soft smoke: a copy of the scene's depth per target size, the depth image the last one was made from (null:
    // it has been written since) and the rectangle it holds (Renderer::sceneDepthCopy).
    std::unordered_map<uint64_t, Vulkan::ImageHandle> sceneDepth;
    const void *depthCopyOf = nullptr, *depthCopyTo = nullptr;
    std::array<int, 4> depthCopyBox{};
    bool recOk = false;                                      // two-source blending is there (Renderer's constructor)

    DrawKey batchKey{};

    std::vector<PcVertex> batch;

    DrawState batchState{};

    int batchBox[4] = {0, 0, 0, 0};
 // the batch's pixel bounds (before the target offset)
    // [legendia] Multitexture pairs in one draw. The game draws most of its geometry twice with the same positions: a
    // base pass (opaque, writing depth) and a second pass blended over it (the lightmap: Cd * C in the field, a normal
    // blend in battles), each object's base pass batch followed by its second pass batch (docs/journal/pc-renderer.md
    // "The draw calls: why they are broken").
    // As two draws the second waits for the pixels the first just wrote and costs most of a draw again; together
    // they were most of the draw calls. The second pass' primitives go into the base batch's pairVerts instead (one
    // per base vertex, the same positions), and the batch is drawn once (pc_draw_pair.vert, pc_draw.frag with
    // PS2X_PAIR): the shader blends the second pass over the base pass' colour as the GS blends it over the pixel.
    // The same pixels as two draws: the second pass tests depth GEQUAL against the depth its own base primitive just
    // wrote (the same Z), so it lands where that primitive is the frontmost (a later primitive in front replaces the
    // pair's pixel, as it replaced the base one before the second pass); it writes RGB only. (Two primitives at exactly
    // the same depth over one pixel would get the second pass twice as two draws.) Anything else (another vertex,
    // the base pass' alpha test able to fail, the pipeline still compiling) draws the two batches apart, as before.
    std::vector<PcVertex> pairVerts;
    std::vector<BatchRec> flushRecs;   // (flushBatch's own)
    std::vector<PcPush> flushRecPush, flushFailPush;

    DrawState pairState{};

    uint64_t pairHash = 0;

    bool pairing = false;
    // the batch takes the second pass' primitives into pairVerts
    bool pairBroken = false;
 // one of them did not match the base vertices
    bool pairHeld = false;
   // pairState refers to a texture cache entry (tcHeld)

    // ------------------------------------------------------------------ statistics
    std::map<std::string, uint64_t> stats;

    // Literal names (the hot paths): counted by pointer, merged into stats by TakeStats.
    std::array<std::pair<const char *, uint64_t>, 512> literalStats{};
};
} // namespace ps2x::pc_renderer
