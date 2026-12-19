// Drawing: batches flushed to the GPU, stencil syncs and multitexture pairs drawn as one pass.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::stencilSync(Vulkan::Image &dsImage, StencilState &state, Target &color, int32_t dx, int32_t dy)
{
    endPass("pass end: stencil sync");
    ensureCmd();
    gpuSection("stencil syncs");
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.depth_stencil = &dsImage.get_view();
    rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
    cmd->begin_render_pass(rp);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
    applyPipe(*cmd, pipeKey(kPipeStencilSync, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0u, false, false,
                            VK_COMPARE_OP_ALWAYS, kStencilSet));
    cmd->set_texture(0, 0, color.image->get_view(), Vulkan::StockSampler::NearestClamp);
    auditOp("stencil sync", color.fbp);
    auditImage(&dsImage, kAuDepthStages, kAuDepthRW);
    auditImage(color.image.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    const uint32_t w = std::min(dsImage.get_width(), color.image->get_width()), h = std::min(dsImage.get_height(), color.image->get_height());
    VkRect2D area{{0, 0}, {w, h}};
    static const bool s_noBox = std::getenv("PS2X_PC_NO_STENCIL_BOX") != nullptr; // debug: the whole image, as before
    if (!s_noBox && state.owner == color.id && state.boxEpoch == color.alphaEpoch && state.dx == dx && state.dy == dy)
    {
        // Only where alpha was written since the stencil followed it (one GS pixel more on each side). The shadow
        // volumes of a scene are dozens of small shapes that each change the alpha and then test it.
        const int S = static_cast<int>(scale), iw = static_cast<int>(w), ih = static_cast<int>(h);
        const int x0 = std::clamp((state.box[0] - 1) * S, 0, iw), y0 = std::clamp((state.box[1] - 1) * S, 0, ih);
        const int x1 = std::clamp((state.box[2] + 1) * S, 0, iw), y1 = std::clamp((state.box[3] + 1) * S, 0, ih);
        area = {{x0, y0}, {static_cast<uint32_t>(std::max(0, x1 - x0)), static_cast<uint32_t>(std::max(0, y1 - y0))}};
        count("stencil syncs: a box");
    }
    cmd->set_scissor(area);
    for (int bit = 1; bit >= 0; --bit)
    {
        const int32_t push[4] = {0, 0, bit, 0};
        cmd->push_constants(push, 0, sizeof(push));
        cmd->set_stencil_reference(1, 1, static_cast<uint8_t>(bit));
        cmd->draw(3);
    }
    cmd->end_render_pass();
        appliedCmd = nullptr;
    gpuFullBarrier();
    state = {color.id, color.alphaEpoch, dx, dy};
    count("stencil syncs");
    count("render passes");
}

const char *Renderer::pairWhyNot(const DrawState &b, const DrawState &a, bool adOk)
{
    // The base pass: opaque, all channels, depth tested and written, nothing that reads the target or needs a
    // second pass of its own.
    const int bt = b.push.texMode[2];
    if (b.blend || b.outMode == 5 || b.writeMask != 0xFu)
        return "base blended";
    if (!b.depthTest || !b.depthWrite)
        return "base depth";
    if (b.failPass || b.fx || b.stencilDate != 0u || b.push.dest[0] != 0 || b.push.misc[2] == 2.0f || (bt & kClutVertexFlag))
        return "base other";
    // The second pass: blended by the host's blend (not in the shader), RGB only, depth GEQUAL as the base pass, its
    // texture from the texture cache with the CLUT in the CLUT buffer, no fog, nothing that reads the target.
    // [legendia] Blending with C = Ad (adOk: the target keeps 8 bits of alpha): the destination's alpha at the
    // second pass' pixel is the one the base pass writes there (it passes every pixel, writes all channels and has
    // the same triangles), which the one draw knows: no copy of the target, no end of the render pass. The models'
    // light pass in battles is such a pass (Cs * Ad + Cd, 211 of them in a battle frame).
    const int at = a.push.texMode[2];
    if ((bt | at) & (kRowMaskEven | kRowMaskOdd))
        return "row mask";
    const bool ad = ((a.gsAlpha >> 4) & 3u) == 1u;
    if (!a.blend || !(a.gsAlpha & 0x80000000u) || (ad && !adOk) || a.writeMask != 7u)
        return "second: blend or mask";
    if (!a.depthTest || a.depthCompare != VK_COMPARE_OP_GREATER_OR_EQUAL)
        return "second: depth test";
    if (a.failPass || a.push.alphaTest[2] == 1 || a.fx || (a.push.misc[2] == 2.0f && !ad))
        return "second: other";
    // DATE (the figures' light only where the base's alpha is under 0x80): the alpha it tests is again the one the base
    // pass writes at the same pixel, so pairBlend tests that (pairDate). Apart, each such pair cost a copy of the
    // target, a render pass and two stencil passes: 155 of them in a frame of the wagon scene.
    static const bool s_noPairDate = std::getenv("PS2X_PC_NO_PAIR_DATE") != nullptr; // debug: drawn apart, as before
    if ((a.stencilDate != 0u || a.push.dest[0] != 0) && (!adOk || s_noPairDate))
        return "second: DATE";
    // (Or its linear image, or [legendia] a texture pack image in the same table: pc_draw.frag pairBlend samples it
    // there.)
    const bool aRep = a.replaced && !a.linear && a.push.texOffset[1] != 0 && !(a.texFlags & kTcFlag);
    if (a.clutSnap || (!aRep && ((a.texture && !a.linear) || (a.replaced && !a.linear) || a.texFlags != (kTcFlag | (a.linear ? kTrFlag : 0)))))
        return "second: texture not in the texture cache";
    if ((at & (1 | 8 | 16 | 32 | 4096 | 16384 | kClutVertexFlag | kTcFlag)) != (aRep ? (1 | 16384) : (1 | kTcFlag | (a.linear ? 16384 : 0))))
        return "second: texture flags or fog";
    // One draw: the same scissor, and the same attribute handling at the edges (texMode.z 1024 / 2048).
    if ((at & (1024 | 2048)) != (bt & (1024 | 2048)))
        return "edge attributes";
    if (std::memcmp(&a.scissor, &b.scissor, sizeof(VkRect2D)) != 0)
        return "scissor";
    return nullptr;
}

bool Renderer::pairBasePasses(bool everyTexel) const
{
    const PcPush &q = batchState.push;
    if (q.alphaTest[2] == 2 || q.alphaTest[0] == 1)
        return true;
    const int atst = q.alphaTest[0], aref = q.alphaTest[1];
    if (atst != 5 && atst != 6) // (GEQUAL, GREATER)
        return false;
    uint32_t va = 255u;
    for (size_t i = pairFrom; i < batch.size(); ++i) // (the pair's base primitives)
        va = std::min(va, batch[i].rgba >> 24);
    return pairBasePassesFor(va, everyTexel);
}

bool Renderer::pairBasePassesFor(const DrawState &base, uint32_t va, bool everyTexel) const
{
    const PcPush &q = base.push;
    if (q.alphaTest[2] == 2 || q.alphaTest[0] == 1)
        return true;
    const int atst = q.alphaTest[0], aref = q.alphaTest[1];
    if (atst != 5 && atst != 6) // (GEQUAL, GREATER)
        return false;
    const int tm = q.texMode[2], tfx = q.texMode[3] & 255;
    int minA = static_cast<int>(va);
    if ((tm & 1) && (q.alphaTest[3] & 1) && (tm & 16384) && base.replaced && !base.linear && !(tm & (16 | 32 | 4096)))
    {
        // [legendia] A texture pack image: its lowest alpha (from its blocks when loaded), held to the original's
        // highest as the shader holds it.
        // Or the original's lowest: where the original has no holes the game counts on every pixel passing, and a hole
        // the pack's image has of its own gets no light either (apart, the light was drawn over what is behind it).
        const int own = q.texOffset[0] >= 0 ? std::min(base.repMinA, q.texOffset[0]) : base.repMinA;
        static const bool s_noOrig = std::getenv("PS2X_PC_NO_PACK_HOLES") != nullptr; // debug: such a pair drawn apart
        const int ta = everyTexel || s_noOrig ? own : std::max(own, base.repOrigMinA);
        minA = tfx == 0 ? (ta * static_cast<int>(va)) / 128 : tfx == 2 ? std::min(ta + static_cast<int>(va), 255) : ta;
    }
    else if ((tm & 1) && (q.alphaTest[3] & 1) && base.named)
    {
        const int ta = base.namedMinA; // (as below, worked out when the name was learned)
        if (ta < 0)
            return false;
        minA = tfx == 0 ? (ta * static_cast<int>(va)) / 128 : tfx == 2 ? std::min(ta + static_cast<int>(va), 255) : ta;
    }
    else if ((tm & 1) && (q.alphaTest[3] & 1))
    {
        // A texture with its CLUT in a CPU slot: the lowest alpha among the entries it can read.
        const uint32_t psm = static_cast<uint32_t>(q.tex0[2]), slot1 = static_cast<uint32_t>(q.tex0[3]) & 0xFFFFu;
        const bool t8 = psm == 0x13u || psm == 0x1Bu, t4 = psm == 0x14u || psm == 0x24u || psm == 0x2Cu;
        // (A linear image's texels are blends of these entries: its alpha is no lower than theirs.)
        if (!(t8 || t4) || (tm & (16 | 32 | 4096)) || ((tm & 16384) && !base.linear) || q.tex0[3] < 0 || slot1 <= kClutSlots || !clutMap)
            return false;
        const uint32_t *e = cpuClutCopy.data() + static_cast<size_t>(slot1 - 1u - kClutSlots) * 256u;
        const uint32_t csa = static_cast<uint32_t>(q.tex0[3]) >> 16, texa = static_cast<uint32_t>(q.texInfo[2]);
        int ta = 255;
        for (uint32_t i = 0; i < (t8 ? 256u : 16u); ++i)
        {
            ta = std::min(ta, clutEntryAlpha(e[(i + csa) & 255u], texa));
        }
        minA = tfx == 0 ? (ta * static_cast<int>(va)) / 128 : tfx == 2 ? std::min(ta + static_cast<int>(va), 255) : ta;
    }
    return atst == 5 ? minA >= aref : minA > aref;
}

// [legendia] A PC game draws large soft layers (smoke, mist) with less work per pixel than the solid picture: they have no
// detail at the size of a pixel. Here the graphics card runs the shader once per 2 x 2 pixels for them, and still covers,
// depth-tests and blends every pixel, so their edges and where they meet the scene are as sharp as before. Only where
// it cannot show and is worth it: at four times the GS's resolution or more, blended, without depth writes, its texture
// stretched over several pixels per texel, and over a good part of the screen. All from the draw itself: the same
// picture in every run.
// (The state's part of it: submitOne keeps such a state's batch as it was, a batch of its own state where its depth
// state or scissor differs from its neighbours'.)
bool Renderer::coarseState(const DrawState &ds) const
{
    static const bool s_off = std::getenv("PS2X_PC_NO_COARSE") != nullptr; // debug
    const int tm = ds.push.texMode[2];
    if (s_off || scale < 4u || (scale & 1u) || !ds.blend || ds.depthWrite || ds.outMode == 5 || ds.fx || !Vulkan::CommandBuffer::supports_coarse_shading(device))
        return false;
    if ((tm & (1 | 4 | 1024 | 16384)) != (1 | 4 | 1024 | 16384) || (tm & (kRowMaskEven | kRowMaskOdd)) || ds.push.texOffset[1] == 0 || ds.push.dest[0] != 0 || ds.stencilDate != 0u || ds.push.misc[2] == 2.0f)
        return false;
    return true;
}

bool Renderer::coarseBatch(const DrawState &ds, const std::vector<PcVertex> &verts) const
{
    const int tm = ds.push.texMode[2];
    if (!coarseState(ds))
        return false;
    const size_t slot = static_cast<size_t>(ds.push.texOffset[1] & 0xFFFFFF) - 1u; // (its image: a texture cache entry's or a pack's)
    if (slot >= linSlots.size() || !linSlots[slot])
        return false;
    const Vulkan::Image &image = *linSlots[slot];
    const bool fst = (tm & 2) != 0;
    const float tu = static_cast<float>(image.get_width()) / (fst ? static_cast<float>(std::max(ds.push.texInfo[0], 1)) : 1.0f);
    const float tv = static_cast<float>(image.get_height()) / (fst ? static_cast<float>(std::max(ds.push.texInfo[1], 1)) : 1.0f);
    double pixels = 0.0, texels = 0.0;
    for (size_t i = 0; i + 2u < verts.size(); i += 3u)
    {
        const PcVertex &a = verts[i], &b = verts[i + 1u], &c = verts[i + 2u];
        pixels += std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
        const float qa = fst ? 1.0f : a.q, qb = fst ? 1.0f : b.q, qc = fst ? 1.0f : c.q;
        if (qa <= 0.0f || qb <= 0.0f || qc <= 0.0f)
            return false;
        const float ua = a.s / qa, va = a.t / qa, ub = b.s / qb, vb = b.t / qb, uc = c.s / qc, vc = c.t / qc;
        texels += std::fabs((ub - ua) * (vc - va) - (uc - ua) * (vb - va));
    }
    pixels *= 0.5;
    texels *= 0.5 * tu * tv;
    const double screen = 512.0 * 448.0 * scale * scale;
    static const bool s_log = std::getenv("PS2X_PC_COARSE_LOG") != nullptr; // debug: every batch asked
    if (s_log)
        std::fprintf(stderr, "[coarse] tbp %d image %ux%u rep %d verts %zu screens %.3f pixels per texel %.1f\n", ds.push.tex0[0], image.get_width(), image.get_height(),
                     ds.linear ? 0 : 1, verts.size(), pixels / screen, texels > 0.0 ? pixels / texels : 0.0);
    return pixels >= 0.5 * screen && pixels >= 16.0 * texels;
}

// [legendia] The depth behind the smoke (kSoftSmokeFlag), at the target's own resolution: the scissor's rectangle copied, if
// the copy there is does not hold it already, with a pixel around it (the shader reads the neighbours) (gpuUse and flushBatch drop it when the depth is written).
Vulkan::ImageHandle Renderer::sceneDepthCopy(const Target &depth, const VkRect2D &r)
{
    const Vulkan::Image &from = *depth.image;
    Vulkan::ImageHandle &copy = sceneDepth[(static_cast<uint64_t>(from.get_width()) << 32) | from.get_height()];
    if (!copy)
    {
        auto info = Vulkan::ImageCreateInfo::render_target(from.get_width(), from.get_height(), kDepthStencilFormat);
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        copy = createImage(info);
        depthCopyOf = nullptr;
    }
    const int iw = static_cast<int>(from.get_width()), ih = static_cast<int>(from.get_height());
    const int x0 = std::clamp(r.offset.x - 1, 0, iw), y0 = std::clamp(r.offset.y - 1, 0, ih);
    const int x1 = std::clamp(r.offset.x + static_cast<int>(r.extent.width) + 1, 0, iw);
    const int y1 = std::clamp(r.offset.y + static_cast<int>(r.extent.height) + 1, 0, ih);
    const std::array<int, 4> box{x0, y0, x1, y1};
    if (depthCopyOf == &from && depthCopyTo == copy.get() && depthCopyBox[0] <= x0 && depthCopyBox[1] <= y0 && depthCopyBox[2] >= x1 && depthCopyBox[3] >= y1)
    {
        count("soft smoke: the depth copy used again");
        return copy;
    }
    endPass("pass end: the scene's depth for soft smoke");
    gpuSection("soft smoke: depth copies");
    gpuUse(copy.get(), GpuUse::TransferWrite);
    gpuUse(&from, GpuUse::TransferRead);
    gpuSync();
    auditOp("scene depth copy", depth.fbp);
    auditImage(&from, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(copy.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (x1 > x0 && y1 > y0)
        cmd->copy_image(*copy, from, {x0, y0, 0}, {x0, y0, 0}, {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0), 1},
                        {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1});
    depthCopyOf = &from;
    depthCopyTo = copy.get();
    depthCopyBox = box;
    count("soft smoke: depth copies");
    return copy;
}

void Renderer::flushBatch()
{
    PcTsc tsc_(PcTsc::kFlush);
    ScopeTime scopeTime_(*this, "time ns: flushBatch (incl.)");
    stripPair.ok = stripPair.baseSet = false; // (the batch it was made in ends)
    if (batch.empty())
    {
        if (!batchLoads.empty())
        {
            flushUploads(); // (the loads read the VRAM after the queued transfers)
            std::vector<std::pair<Target *, PageSet>> loads;
            loads.swap(batchLoads);
            runLoadsNow(loads);
        }
        return;
    }
    failBoxes.clear();
    failBoxesPrior = 0;
    flushCuts.swap(batchCuts);
    batchCuts.clear();
    // [legendia] A batch of records whose last range holds a pair still being recorded: a whole pair becomes a
    // record; otherwise the records before it are drawn first and the pair's batches after them, as a batch of one
    // state (below).
    if (pairing && !batchRecs.empty() && !commitPair())
    {
        const BatchRec tailRec = batchRecs[batchRanges.back().second];
        std::vector<PcVertex> tail(batch.begin() + static_cast<std::ptrdiff_t>(pairFrom), batch.end());
        batch.resize(pairFrom);
        batchRanges.pop_back();
        const bool broken = pairBroken;
        pairing = false;
        flushBatch();
        batchRecs.clear();
        batchRanges.clear();
        batchSecond.clear();
        batch.swap(tail);
        batchState = tailRec.ds;
        batchKey.stateHash = tailRec.hash;
        batchVer = tailRec.version;
        pairFrom = 0;
        pairing = true;
        pairBroken = broken;
        count("pairs: a batch of records drawn before a pair that is not whole");
    }
    bool fuse = false, fuseHoles = false;
    if (pairing)
    {
        pairing = false;
        const char *apart = pairBroken ? "pairs drawn apart: other positions"
                          : pairVerts.size() != batch.size() ? "pairs drawn apart: the second pass covers a part"
                          : !pairBasePasses() ? "pairs drawn apart: the base pass' alpha test can fail" : nullptr;
        if (apart)
        {
            count(apart);
            flushPairApart();
            return;
        }
        fuse = true;
        fuseHoles = !pairBasePasses(true);
    }
    // The draws read the VRAM after the queued transfers: those run first when the batch reads a page one of them
    // writes (with no draws, and for pages nothing here reads, they stay queued).
    if (batchReadsAll || g_pcEnv_PS2X_PC_UPLOAD_FLUSH_ALWAYS || (uploadPages & batchReads).any())
        flushUploads();
    else if (!uploadDescs.empty())
        count("batches drawn with transfers left queued (none of their pages read)");
    batchReads.reset();
    batchReadsAll = false;
    const DrawKey key = batchKey;
    DrawState ds = batchState;
    if (!(ds.push.texMode[2] & kClutVertexFlag)) // (else marked per primitive as it went in)
        snapMark(*key.color, batchBox[0] + key.dx, batchBox[1] + key.dy, batchBox[2] + key.dx, batchBox[3] + key.dy);
    // The batch's vertices move to flushVerts, and the batch takes flushVerts' storage back (both keep their
    // capacity: no allocation per batch).
    std::vector<PcVertex> &verts = flushVerts;
    verts.clear();
    verts.swap(batch);
    // [legendia] A batch of model instances (the GPU model path): its rows, taken as the vertices are. pipeModel is
    // set while this batch is drawn (applyPipe, drawGeom).
    const bool mdl = batchModel;
    batchModel = false;
    const bool firstCovers = batchFirstCovers;
    batchFirstCovers = false;
    std::vector<uint32_t> &rows = flushRows;
    rows.clear();
    rows.swap(batchRows);
    modelRowBase = modelRecord = ~0u;
    ++modelRowsEpoch; // (the matrices in the batch's rows went with them)
    modelPairAt = recFreshAt = ~0u;
    struct PipeModelScope
    {
        bool &flag;
        ~PipeModelScope() { flag = false; }
    } pipeModelScope{pipeModel};
    pipeModel = mdl;
    // [legendia] The batch's records (more than one state: batch_state.h BatchRec), taken as the vertices are.
    std::vector<BatchRec> &recs = flushRecs;
    recs.clear();
    recs.swap(batchRecs);
    const bool recDate = batchRecDate && !recs.empty(); // (a record with DATE as a stencil test: the stencil follows the batch)
    batchRecDate = false;
    // [legendia] Cs * Ad + Cd where the draw writes no alpha: the destination's alpha is the blend state's source
    // factor, as a PC game blends with it, instead of a value the shader reads from a copy of the target (a copy
    // and a render pass per draw: the battles' figures, 35 light passes a picture whose base pass may fail its alpha
    // test and so cannot be one draw with it). The factor is Ad / 255 and the GS's is Ad / 128 up to 2, so the shader
    // gives Cs / 128 in two draws (the part up to 0x80, then the rest: pc_draw.frag modes 6 and 7). The GS rounds the
    // product down and the blend state rounds to nearest, so the shader's value is taken a little under: the same
    // result at Ad = 0x80, at most one step over elsewhere. Debug: PS2X_PC_NO_AD_FACTOR=1.
    bool adFactor = false;
    if (ds.blend && ds.push.misc[2] == 2.0f && ds.outMode == 2 && ds.srcColor == VK_BLEND_FACTOR_ONE &&
        ds.dstColor == VK_BLEND_FACTOR_ONE && ds.colorOp == VK_BLEND_OP_ADD && (ds.writeMask & 8u) == 0u &&
        ds.push.dest[0] == 0 && !ds.failPass && !ds.fx && recs.empty() && !fuse && key.color->psm == GS_PSM_CT32 && !g_pcEnv_PS2X_PC_NO_AD_FACTOR)
    {
        adFactor = true;
        ds.push.misc[2] = 0.0f;
        ds.outMode = 6;
        ds.srcColor = VK_BLEND_FACTOR_DST_ALPHA;
        count("C = Ad by the blend factor");
    }
    if (!recs.empty() && ds.push.misc[2] == 2.0f) // (a record of the batch, recAd: nothing is read from the target)
        ds.push.misc[2] = 0.0f;
    // [legendia] DATE as a stencil test while the stencil does not follow the target's alpha: the test reads a copy of
    // the batch's box instead, when no primitive lies over an earlier one (or none writes alpha). A sync is two
    // draws over the whole image in a pass of its own, about 18 times the copy's time on the graphics card (the
    // boss battle at resolution 4: 0.064 against 0.0035 ms), and the battles' effects write alpha that is not
    // followed between every two of their tests. The stencil is for where it follows already (the shadows).
    if (ds.stencilDate != 0u && recs.empty() && !mdl && !g_pcEnv_PS2X_PC_NO_DATE_COPY && (batchApart || (ds.writeMask & 8u) == 0u))
    {
        Target &c = *key.color;
        const StencilState *st = key.depth ? &key.depth->stencil : c.ownStencil ? &c.ownStencilState : nullptr;
        if (!(st && st->owner == c.id && st->epoch == c.alphaEpoch && st->dx == key.dx && st->dy == key.dy))
        {
            ds.push.dest[0] = static_cast<int32_t>(ds.stencilDate);
            ds.stencilDate = 0u;
            count("DATE: a copy of the box where the stencil does not follow");
        }
    }
    const uint32_t sealedVer = batchVer; // (one state, sealed: sealBatch)
    batchVer = kNoVersion;
    // The records' pairs: the second passes' vertices, one per vertex of the batch (zeros where a record has none).
    std::vector<PcVertex> &second = flushSecond;
    second.clear();
    second.swap(batchSecond);
    bool hasPairs = false;
    for (const BatchRec &r : recs)
        hasPairs = hasPairs || r.paired;
    if (hasPairs && !mdl) // (a model instance's pair is worked out by the shader)
        second.resize(verts.size(), PcVertex{});
    // Debug PS2X_PC_REC_SINGLE=1: every state the record program can draw goes through it, one record a batch (the
    // program against the plain one, without any merging); =2: and no state is joined to another.
    static const int s_recSingle = []() { const char *v = std::getenv("PS2X_PC_REC_SINGLE"); return v ? std::atoi(v) : 0; }();
    if (s_recSingle && recs.empty() && recOk && !pairing && !fuse && !mdl && recEligible(batchState))
    {
        recs.push_back({batchState, batchKey.stateHash, sealedVer});
        batchRanges.clear();
        batchRanges.emplace_back(0u, 0u);
    }
    ensureCmd();
    if (vramDirty.any())
    {
        endPass("pass end: VRAM upload at draw");
        uploadVram();
    }
    // The batch's page loads (claimLoad): before anything that reads the target ahead of the draws, in passes of
    // their own; else as draws in the batch's pass (below).
    std::vector<std::pair<Target *, PageSet>> &loads = flushLoads;
    loads.clear();
    loads.swap(batchLoads);
    // Debug PS2X_PC_LOADS_AHEAD=1: every batch's loads in passes of their own (1: all, 2: depth loads only)
    static const int s_loadsAhead = []() { const char *v = std::getenv("PS2X_PC_LOADS_AHEAD"); return v ? std::atoi(v) : 0; }();
    bool aheadDebug = s_loadsAhead == 1;
    if (s_loadsAhead == 2)
        for (const auto &l : loads)
            aheadDebug = aheadDebug || l.first->depth;
    bool soft = (ds.push.texMode[2] & kSoftSmokeFlag) != 0; // [legendia] soft smoke: reads the scene's depth (below)
    for (const BatchRec &r : recs)
        soft = soft || (r.ds.push.texMode[2] & kSoftSmokeFlag) != 0;
    if (!loads.empty() && (aheadDebug || soft || ds.stencilDate != 0u || recDate || ds.push.dest[0] != 0 || ds.push.misc[2] == 2.0f || ds.outMode == 5 || ds.fx))
    {
        runLoadsNow(loads);
        loads.clear();
    }
    Vulkan::ImageHandle destCopy;
    // DATE that is no stencil test, blending with C = Ad and the blend in the shader read the target's own pixel as
    // an input attachment (a pixel barrier before the draw, below). A native effect reading its own target reads
    // other pixels too: a copy of the target as it is before the draw.
    bool readsDest = ds.push.dest[0] != 0 || ds.push.misc[2] == 2.0f || ds.outMode == 5;
    // Which of them read a copy of the target instead (PS2X_PC_DEST_COPY=<mask>, debug; default 3): 1 DATE, 2 blending
    // with C = Ad, 4 the blend in the shader. [legendia] DATE is on the copy too: through the input attachment its
    // result at scale 4 depended on the GPU's timing (the same command stream gave one of two values in some pixels,
    // docs/journal/pc-renderer.md "PC renderer picture noise: DATE via input attachment; now via the copy, the picture deterministic"); from the copy it is the same every run, at scale 1 identical to the input attachment's, and
    // no slower (gs_compare). C = Ad stays on the copy: through the input attachment the field's
    // colour filter (a full-screen batch into target 336/8 that blends G with C = Ad, ONE + ONE, with a failing-pixel
    // pass) came out up to 109 levels off at scale 4 (scale 1 identical), further from the reference (3.7 % of bytes
    // > 8 against 0.2 %), and a pixel barrier before every draw did not change it. Not understood yet
    // (docs/journal/pc-renderer.md "The glitches in the song scene").
    const int s_destCopy = g_pcDestCopy;
    const int s_destCopyFbp = g_pcDestCopyFbp;
    const bool destFromCopy = readsDest && (s_destCopyFbp < 0 || static_cast<int>(key.color->fbp) == s_destCopyFbp) &&
                              (((s_destCopy & 1) && ds.push.dest[0] != 0) || ((s_destCopy & 2) && ds.push.misc[2] == 2.0f) ||
                               ((s_destCopy & 4) && ds.outMode == 5));
    if (destFromCopy)
        readsDest = false;
    // [legendia] A draw that reads only the target's alpha from the copy and writes none itself: the copy the pass
    // began with holds the same alpha still, so a run of such draws shares one copy and one render pass (the
    // field's minimap: its tiles and dots after the round mask, 3.7 copies a picture before). The first copy takes
    // the whole scissor when that is small, so that the draws after it lie inside. Debug: PS2X_PC_NO_AD_REUSE=1.
    const bool adOnly = destFromCopy && ds.push.misc[2] == 2.0f && ds.push.dest[0] == 0 && ds.outMode != 5 && !ds.fx && (ds.writeMask & 8u) == 0u && recs.empty() && !mdl &&
                        !g_pcEnv_PS2X_PC_NO_AD_REUSE;
    int adBox[4] = {0, 0, 0, 0};
    bool adReuse = false;
    if (adOnly)
    {
        const int S = static_cast<int>(scale);
        const int iw = static_cast<int>(key.color->image->get_width()), ih = static_cast<int>(key.color->image->get_height());
        const int sx0 = ds.scissor.offset.x, sy0 = ds.scissor.offset.y;
        const int sx1 = sx0 + static_cast<int>(ds.scissor.extent.width), sy1 = sy0 + static_cast<int>(ds.scissor.extent.height);
        // What the draws can touch: the batch's rectangle inside the scissor.
        adBox[0] = std::clamp(std::max((batchBox[0] + key.dx) * S, sx0), 0, iw);
        adBox[1] = std::clamp(std::max((batchBox[1] + key.dy) * S, sy0), 0, ih);
        adBox[2] = std::clamp(std::min((batchBox[2] + key.dx) * S, sx1), 0, iw);
        adBox[3] = std::clamp(std::min((batchBox[3] + key.dy) * S, sy1), 0, ih);
        adReuse = passOpen && adCopy.color == key.color && adCopy.serial == passSerial && adBox[0] >= adCopy.x0 && adBox[1] >= adCopy.y0 && adBox[2] <= adCopy.x1 && adBox[3] <= adCopy.y1;
        if (!adReuse && static_cast<int>(ds.scissor.extent.width) <= 256 * S && static_cast<int>(ds.scissor.extent.height) <= 256 * S)
        {
            adBox[0] = std::clamp(sx0, 0, iw);
            adBox[1] = std::clamp(sy0, 0, ih);
            adBox[2] = std::clamp(sx1, 0, iw);
            adBox[3] = std::clamp(sy1, 0, ih);
        }
    }
    if (!adReuse)
        adCopy.color = nullptr; // (any other draw may write the alpha: the copy is good for a run of such draws only)
    if (ds.clutSnap && (destFromCopy || ds.fx))
    {
        // uDest holds the target's copy: the CLUT into a ring slot first.
        const int32_t slot = clutSnapToRing(*ds.clutSnap, ds.push.tex0[3] & 0xFFFF, (ds.push.tex0[3] >> 16) & 0xFFFF,
                                            "CLUTs from a target copy into the ring: the draw reads a copy of its target");
        ds.push.tex0[3] = slot + 1;
        ds.push.texMode[2] &= ~kClutSnapFlag;
        ds.clutSnap.reset();
    }
    if (adReuse)
    {
        destCopy = destScratch[(static_cast<uint64_t>(key.color->width) << 32) | key.color->height];
        count("C = Ad from the copy the pass began with");
    }
    else if ((ds.fx && ds.fx->head[1] == 2) || destFromCopy)
    {
        if (detailStats() && passOpen)
        {
            char what[224];
            std::snprintf(what, sizeof(what), "copy ends a pass: fbp %u model %d recs %d DATE %d C=Ad %d shader blend %d fx %d mask %x tex %x verts %d out %d blend %d %d %d", key.color->fbp, mdl ? 1 : 0,
                          static_cast<int>(recs.size()), ds.push.dest[0], ds.push.misc[2] == 2.0f ? 1 : 0, ds.outMode == 5 ? ds.push.dest[3] : -1, ds.fx ? 1 : 0, static_cast<unsigned>(ds.writeMask), ds.push.tex0[0],
                          static_cast<int>(verts.size()), static_cast<int>(ds.outMode), static_cast<int>(ds.srcColor), static_cast<int>(ds.dstColor), static_cast<int>(ds.colorOp));
            count(std::string(what));
        }
        endPass("pass end: DATE/Ad copy");
        gpuSection(ds.fx ? "fx destination copies" : "DATE/Ad destination copies");
        auto &scratch = destScratch[(static_cast<uint64_t>(key.color->width) << 32) | key.color->height];
        if (!scratch)
        {
            auto info = Vulkan::ImageCreateInfo::render_target(key.color->width * scale, key.color->height * scale, VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            scratch = createImage(info);
        }
        gpuUse(scratch.get(), GpuUse::TransferWrite);
        gpuUse(key.color->image.get(), GpuUse::TransferRead);
        gpuSync();
        {
            // The draws read the copy only at their own pixels: the batch's rectangle is enough (the whole
            // target is tens of MB at a higher scale, and battles run hundreds of effects a frame). An effect
            // reads its own pixel's position in the other layout's quadrants (fxEval), inside the same page: the
            // rectangle grows to whole pages.
            const int S = static_cast<int>(scale);
            const int iw = static_cast<int>(key.color->image->get_width()), ih = static_cast<int>(key.color->image->get_height());
            int bx0 = batchBox[0] + key.dx, by0 = batchBox[1] + key.dy, bx1 = batchBox[2] + key.dx, by1 = batchBox[3] + key.dy;
            if (ds.fx)
            {
                const PageDims d = pageDims(key.color->psm);
                const int pw = static_cast<int>(d.w), ph = static_cast<int>(d.h);
                bx0 = (bx0 >= 0 ? bx0 / pw : (bx0 - pw + 1) / pw) * pw;
                by0 = (by0 >= 0 ? by0 / ph : (by0 - ph + 1) / ph) * ph;
                bx1 = ((bx1 + pw - 1) / pw) * pw;
                by1 = ((by1 + ph - 1) / ph) * ph;
                count("native fx: destination copies (pages)");
            }
            int x0 = std::clamp(bx0 * S, 0, iw), y0 = std::clamp(by0 * S, 0, ih);
            int x1 = std::clamp(bx1 * S, 0, iw), y1 = std::clamp(by1 * S, 0, ih);
            if (adOnly)
            {
                x0 = std::min(x0, adBox[0]);
                y0 = std::min(y0, adBox[1]);
                x1 = std::max(x1, adBox[2]);
                y1 = std::max(y1, adBox[3]);
                adCopy = {key.color, passSerial + 1u, x0, y0, x1, y1}; // (the pass this draw opens)
            }
            auditOp("destination copy", key.color->fbp);
            auditImage(key.color->image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            auditImage(scratch.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            if (x1 > x0 && y1 > y0)
                cmd->copy_image(*scratch, *key.color->image, {x0, y0, 0}, {x0, y0, 0},
                                {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0), 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        }
        destCopy = scratch;
    }
    // [legendia] Soft smoke reads the depth of the scene behind it: from a copy, made once and kept until something
    // draws to the depth again (a frame's smoke comes after its scene).
    const Vulkan::ImageHandle softDepth = soft ? sceneDepthCopy(*key.depth, ds.scissor) : Vulkan::ImageHandle{};
    const bool s_barrierAll = g_pcEnv_PS2X_PC_BARRIER_ALL; // debug
    if (s_barrierAll)
        endPass("pass end: barrier all (debug)");
    // The depth-stencil image: the depth target's; for DATE without one, the colour target's own stencil image.
    Target *const C = key.color;
    Vulkan::Image *dsImage = nullptr;
    StencilState *dsState = nullptr;
    if (key.depth)
    {
        dsImage = key.depth->image.get();
        dsState = &key.depth->stencil;
    }
    else if (ds.stencilDate != 0u || recDate)
    {
        const Vulkan::Image &ci = *C->image;
        if (!C->ownStencil || C->ownStencil->get_width() != ci.get_width() || C->ownStencil->get_height() != ci.get_height())
        {
            if (C->ownStencil.get() == passDs)
                endPass("pass end: target change");
            auto info = Vulkan::ImageCreateInfo::render_target(ci.get_width(), ci.get_height(), kDepthStencilFormat);
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            C->ownStencil = createImage(info);
            C->ownStencilState = {};
            count("stencil images for DATE without a depth target");
        }
        dsImage = C->ownStencil.get();
        dsState = &C->ownStencilState;
    }
    // The stencil follows this colour target's alpha MSB (synced, no alpha change since).
    auto stencilFollows = [&]()
    { return dsState && dsState->owner == C->id && dsState->epoch == C->alphaEpoch && dsState->dx == key.dx && dsState->dy == key.dy; };
    // [legendia] The target's alpha was last written by a clear of all of it (Target::uniformEpoch; the field's
    // shadows clear their buffer and then write and test each figure's volume in its alpha): the stencil is cleared
    // to that bit in this batch's own pass (below) and follows from there. A sync is a pass of its own with two
    // draws over the whole image that read the target.
    static const bool s_noUniform = std::getenv("PS2X_PC_NO_UNIFORM_STENCIL") != nullptr; // debug: the sync, as before
    bool stencilClear = false;
    if ((ds.stencilDate != 0u || recDate) && !stencilFollows() && C->uniformEpoch == C->alphaEpoch && dsImage && !s_noUniform)
    {
        *dsState = {C->id, C->alphaEpoch, key.dx, key.dy};
        stencilClear = true;
        count("stencil syncs left out: the target's alpha is one clear's");
    }
    if ((ds.stencilDate != 0u || recDate) && !stencilFollows())
        stencilSync(*dsImage, *dsState, *C, key.dx, key.dy);
    bool tracked = stencilFollows();
    // [legendia] The texture cache's queued decodes run where a render pass ends anyway (tcRunDecodes).
    if ((!tcPending.empty() || !linPending.empty()) && (!passOpen || passColor != key.color || passDepth != key.depth || passDs != dsImage))
        tcRunDecodes();
    if (g_pcEnv_PS2X_PC_GPU_TIME && gpuTimePerKind())
    {
        // PS2X_PC_GPU_TIME=2: the draws' time apart per kind (target, where the texels come from, how the pixel is made).
        static std::set<std::string> s_tags; // (the GPU profile keeps the pointer)
        const int tm = ds.push.texMode[2];
        char tag[112];
        std::snprintf(tag, sizeof(tag), "draws %3u/%-2u %s%s tp%-5d mode%d%s%s%s%s", key.color->fbp, key.color->fbw,
                      !(tm & 1) ? "untextured" : (tm & 32) ? "fx" : (tm & 16) ? "target" : ds.push.texOffset[1] != 0 ? "linear" : (tm & kTcFlag) ? "texcache" : "vram",
                      (tm & 4) ? " bil" : "", (tm & 1) ? ds.push.tex0[0] : -1, ds.outMode, readsDest ? " readsDest" : "", destFromCopy ? " destCopy" : "",
                      recs.empty() ? "" : " recs", mdl ? " model" : "");
        gpuSection(s_tags.insert(tag).first->c_str());
    }
    else
        gpuSection(ds.fx ? "draws (native fx)" : "draws");
    // What the draws read (the attachments are declared when their pass begins): a read that needs a barrier
    // ends an open pass (it was written outside it since it began).
    gpuUse(vramGpu.get(), GpuUse::FragStorageRead);
    gpuUse(clutRing.get(), GpuUse::FragStorageRead);
    gpuUse(tcBuf.get(), GpuUse::FragStorageRead);
    gpuUse(ds.texture ? ds.texture.get() : dummyImage(), GpuUse::FragSampled);
    for (const BatchRec &r : recs) // (their linear images)
        if (r.ds.texture)
            gpuUse(r.ds.texture.get(), GpuUse::FragSampled);
    for (const BatchRec &r : recs)
        if (r.paired && r.pair.texture)
            gpuUse(r.pair.texture.get(), GpuUse::FragSampled);
    gpuUse(destCopy ? destCopy.get() : softDepth ? softDepth.get() : ds.clutSnap ? ds.clutSnap.get() : dummyImage(), GpuUse::FragSampled);
    bool newPass = !passOpen || passColor != key.color || passDepth != key.depth || passDs != dsImage;
    if (!newPass && gpuSyncNeeded())
    {
        endPass("pass end: a read needs a barrier");
        newPass = true;
    }
    if (!newPass)
        gpuSync(); // (nothing to wait for: the uses are recorded)
    else
    {
        endPass("pass end: target change");
        gpuUse(key.color->image.get(), GpuUse::ColorTarget);
        gpuUse(key.color->image.get(), GpuUse::InputAttachment);
        if (dsImage)
        {
            const bool kept = depthCopyOf == dsImage; // (the attachment alone changes no depth: the draws below do)
            gpuUse(dsImage, GpuUse::DepthTarget);
            if (kept)
                depthCopyOf = dsImage;
        }
        gpuSync();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &key.color->image->get_view();
        rp.load_attachments = 1u;
        rp.store_attachments = 1u;
        if (dsImage)
        {
            rp.depth_stencil = &dsImage->get_view();
            rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        }
        const Vulkan::RenderPassInfo::Subpass sp = drawSubpassInfo(dsImage != nullptr);
        rp.subpasses = &sp;
        rp.num_subpasses = 1;
        cmd->begin_render_pass(rp);
        // [legendia] The viewport is the target's height: its image may hold more rows (allocateTarget).
        cmd->set_viewport({0.0f, 0.0f, static_cast<float>(key.color->width * scale), static_cast<float>(key.color->height * scale), 0.0f, 1.0f});
        auditOp("draw pass", key.color->fbp);
        auditImage(key.color->image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auPassLoaded = true; // (the load operation comes before the subpass's input attachment reads)
        if (dsImage)
            auditImage(dsImage, kAuDepthStages, kAuDepthRW);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        passOpen = true;
        ++passSerial;
        passDirty = false;
        depthOverwritten = false;
        passColor = key.color;
        passDepth = key.depth;
        passDs = dsImage;
        count("render passes");
    }
    if (stencilClear)
    {
        VkClearAttachment att{};
        att.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
        att.clearValue.depthStencil.stencil = C->uniformMsb;
        VkClearRect rect{};
        rect.rect.extent = {std::min(dsImage->get_width(), key.color->image->get_width()), std::min(dsImage->get_height(), key.color->image->get_height())};
        rect.layerCount = 1;
        cmd->clear_quad(rect, &att, 1);
    }
    if (depthCopyOf && depthCopyOf == dsImage)
    {
        bool writes = ds.depthWrite || ds.failDepthWrite;
        for (const BatchRec &r : recs)
            writes = writes || r.ds.depthWrite || r.ds.failDepthWrite;
        for (const auto &l : loads)
            writes = writes || l.first->depth;
        if (writes)
            depthCopyOf = nullptr;
    }
    for (const auto &l : loads)
    {
        if (l.first != key.color && l.first != key.depth)
            continue; // (cannot happen: only the batch's own targets load with it)
        LoadPush push;
        int y0 = 0, y1 = 0;
        if (loadPushFor(*l.first, l.second, push, y0, y1))
            loadDrawInPass(*l.first, push, y0, y1);
        if (!l.first->depth)
        {
            ++l.first->alphaEpoch; // new alpha from the VRAM: the stencil no longer follows the target
            tracked = false;
        }
        count("page loads: with the batch, in its pass");
    }
    cmd->set_program(mdl ? modelProgramFor(recs.empty() ? 0 : hasPairs ? 2 : 1) : recs.empty() ? drawProgram() : hasPairs ? pairRecProgram() : recProgram());
    linBindTable();
    if ((appliedKey & 7u) == kPipeDrawPair || ((appliedKey & kPipeRec) != 0u) != !recs.empty() || isDualKey(appliedKey) || appliedModel != mdl || mdl)
        appliedCmd = nullptr; // (applyPipe's shortcut would keep the program just set for a pair's key: set it again)
    cmd->set_input_attachments(0, 7);
    bool s_barrierEvery = g_pcEnv_PS2X_PC_BARRIER_EVERY; // debug
    // Debug PS2X_PC_BARRIER_SEL=<lo>,<hi>: the barrier of PS2X_PC_BARRIER_EVERY only before the batches lo..hi of each
    // scanout (counted from 0 at each scanout, [op] draw lines' idx=): which in-pass order a race needs.
    static const std::pair<int, int> s_barrierSel = []()
    {
        int lo = -1, hi = -1;
        if (const char *v = std::getenv("PS2X_PC_BARRIER_SEL"))
            std::sscanf(v, "%d,%d", &lo, &hi);
        return std::pair<int, int>{lo, hi};
    }();
    if (batchScanSeen != thashScan)
    {
        batchScanSeen = thashScan;
        batchInScan = 0;
    }
    const int batchIdx = batchInScan++;
    // Debug PS2X_PC_ZWRITE_OFF_SEL=<lo>,<hi>: no depth writes for the batches lo..hi of each scanout
    static const std::pair<int, int> s_zoffSel = []()
    {
        int lo = -1, hi = -1;
        if (const char *v = std::getenv("PS2X_PC_ZWRITE_OFF_SEL"))
            std::sscanf(v, "%d,%d", &lo, &hi);
        return std::pair<int, int>{lo, hi};
    }();
    if (batchIdx >= s_zoffSel.first && batchIdx <= s_zoffSel.second)
        ds.depthWrite = false;
    if (s_barrierSel.first >= 0)
        s_barrierEvery = batchIdx >= s_barrierSel.first && batchIdx <= s_barrierSel.second;
    // [legendia] A draw after one that overwrote the depth (test ALWAYS, depth written: the PS2 games clear the
    // depth by drawing at depth 0 over the screen) in the same pass, testing the depth: the pixel barrier lets the
    // overwrite finish first. Not needed by the Vulkan ordering rules; on the RX 7900 XTX (driver 26.11.2) without it,
    // about once in 150 tries of one field frame, the next draw left a pixel with the colour of a fragment that lost
    // the depth test while the depth kept the winner's (rec_b7k vsync 2323, docs/journal/pc-renderer.md). One such
    // overwrite per frame or so: the barrier costs nothing measurable. PS2X_PC_NO_ZCLEAR_BARRIER=1 leaves it out (debug).
    const bool depthTests = dsImage && ds.depthTest && ds.depthCompare != VK_COMPARE_OP_ALWAYS;
    if (depthOverwritten && depthTests && passDirty && !readsDest && !s_barrierEvery && !g_pcEnv_PS2X_PC_NO_ZCLEAR_BARRIER)
    {
        cmd->pixel_barrier();
        auditBarrier(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
        count("pixel barriers (after a depth overwrite)");
    }
    if (depthTests)
        depthOverwritten = false;
    if ((readsDest || s_barrierEvery) && passDirty)
    {
        // The draws before this one in the pass wrote the pixels this one reads.
        cmd->pixel_barrier();
        auditBarrier(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
        count("pixel barriers (the draw reads its target)");
        if (ds.push.dest[0] != 0 && (ds.writeMask & 8u))
            count("DATE batches with alpha writes (split where primitives overlap)");
    }
    passDirty = true;
    if (dsImage && ds.depthTest && ds.depthCompare == VK_COMPARE_OP_ALWAYS && (ds.depthWrite || (ds.failPass && ds.failDepthWrite)))
        depthOverwritten = true;
    PcVertex *dst = nullptr;
    // (Draw records: each vertex' record index after the vertices, 4 bytes each, in whole vertices.)
    const uint32_t vertFirst = vertexRoom(static_cast<uint32_t>(verts.size() * ((fuse || (hasPairs && !mdl)) ? 2u : 1u) + (recs.empty() ? 0u : (verts.size() + 7u) / 8u * (flushCuts.empty() ? 1u : 2u))), dst);
    // (... twice for a batch in parts: the indices of the records' failing-pixel forms after them, see the parts below.)
    std::memcpy(dst, verts.data(), verts.size() * sizeof(PcVertex));
    uint32_t drawFirst = vertFirst; // (model instances: the first job)
    if (mdl)
    {
        // The instances become jobs in the model chunk, with the batch's rows: pc_model.comp works out their
        // vertices once (modelDispatch, before this command buffer), and the draw reads the triangles from them.
        uint32_t outWords = 0;
        for (const PcVertex &v : verts)
        {
            ModelInst mi;
            std::memcpy(&mi, &v, sizeof(mi));
            outWords += (mi.bits & 31u) * kModelOutWords;
        }
        drawFirst = modelRoom(static_cast<uint32_t>(verts.size()), static_cast<uint32_t>(rows.size()), outWords);
        ModelChunk &mc = modelCur;
        std::memcpy(mc.rowMap + mc.rowsUsed, rows.data(), rows.size() * sizeof(uint32_t));
        const uint32_t rowFirst = mc.rowsUsed / 4u;
        for (size_t i = 0; i < verts.size(); ++i)
        {
            ModelInst mi;
            std::memcpy(&mi, &verts[i], sizeof(mi));
            mc.jobMap[drawFirst + i] = {mc.outUsed, rowFirst, mi.bits, mi.xyoffset, mi.target, mi.rangeX, mi.rangeY, mi.zinv, 0u, mi.meshBase, mi.rowBase + rowFirst, 0u};
            mc.outUsed += (mi.bits & 31u) * kModelOutWords;
        }
        mc.rowsUsed += static_cast<uint32_t>((rows.size() + 3u) & ~size_t(3));
        mc.jobsUsed += static_cast<uint32_t>(verts.size());
        cmd->set_vertex_binding(0, *mc.jobs, 0, sizeof(ModelJob), VK_VERTEX_INPUT_RATE_INSTANCE);
        cmd->set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_UINT, 0);
        cmd->set_vertex_attrib(1, 0, VK_FORMAT_R32G32B32A32_UINT, 16);
        cmd->set_storage_buffer(0, 13, *mc.out);
        count("model batches");
        count("model instances", verts.size());
    }
    else
    setDrawAttribs(*cmd);
    if (fuse && !dsImage)
    {
        fuse = false;
        pairLater = true;
        count("pairs drawn apart: no depth image");
    }
    if (fuse)
    {
        // The second pass' vertices after the base ones in the vertex buffer: binding 1 at that offset (vertex
        // vertFirst + i reads the base vertex i and its pair).
        std::memcpy(dst + verts.size(), pairVerts.data(), pairVerts.size() * sizeof(PcVertex));
        cmd->set_vertex_binding(1, *vtxBuf, static_cast<VkDeviceSize>(verts.size()) * sizeof(PcVertex), sizeof(PcVertex));
        setPairAttribs(*cmd);
        const PcPush &a = pairState.push;
        PairUbo *u = static_cast<PairUbo *>(cmd->allocate_constant_data(0, 10, sizeof(PairUbo)));
        const uint32_t ga = pairState.gsAlpha;
        *u = PairUbo{{a.texMode[0], a.texMode[1], a.texMode[2] & (6 | 16384), a.texMode[3] & 255},
                     {a.texRegion[0], a.texRegion[1], a.texRegion[2], a.texRegion[3]},
                     {a.tex0[3], a.texInfo[2], (a.texMode[2] & 16384) ? (a.texOffset[1] & 0xFFFFFF) - 1 : a.texOffset[0], (a.alphaTest[3] & 1) | pairDate(pairState)},
                     {a.texInfo[0], a.texInfo[1], a.alphaTest[2] == 2 ? -1 : a.alphaTest[0], a.alphaTest[1]},
                     {static_cast<int32_t>((ga & 3u) | (((ga >> 2) & 3u) << 2) | (((ga >> 6) & 3u) << 4)),
                      pairBlendC(ga),
                      (pairState.replaced && !pairState.linear) ? 1 : 0, a.texOffset[0]}}; // (a texture pack image: its alpha limit)
        if (a.tex0[3] < 0) // its CLUT straight from the VRAM, through its load's version
            noteVersionUse((static_cast<uint32_t>(a.tex0[3]) >> 20) & 0x7FFu);
        else if ((a.tex0[3] & 0xFFFF) > static_cast<int32_t>(kClutSlots)) // a CPU CLUT slot (slot + 1)
            noteClutUse(static_cast<uint32_t>((a.tex0[3] & 0xFFFF) - 1) - kClutSlots);
    }
    if (detailStats())
    {
        // (Where the batch's texels come from, weighted by its bounding box: texture cache work.)
        const uint64_t area = static_cast<uint64_t>(std::max(0, batchBox[2] - batchBox[0])) * static_cast<uint64_t>(std::max(0, batchBox[3] - batchBox[1]));
        const int tm = ds.push.texMode[2];
        count(!(tm & 1) ? "batch box pixels: untextured" : (tm & 32) ? "batch box pixels: native fx" : (tm & 16) ? "batch box pixels: target image"
              : (tm & kTcFlag) ? "batch box pixels: texture cache" : "batch box pixels: GS layout", area);
    }
    const uint32_t pipeKind = dsImage ? kPipeDrawDepth : kPipeDraw;
    uint32_t mainKind = fuse ? static_cast<uint32_t>(kPipeDrawPair) : pipeKind; // the pass that writes the colour
    // The shader declares both samplers; unused ones get a 1x1 image (dummyImage, declared above).
    // (A replacement image: sampled at its own resolution with the draw's filter; the shader wraps the coordinates.)
    cmd->set_texture(1, 0, (ds.texture ? ds.texture : dummy)->get_view(),
                     !ds.replaced ? Vulkan::StockSampler::NearestClamp
                                  : (ds.push.texMode[2] & 4) ? linSampler() : Vulkan::StockSampler::NearestWrap);
    cmd->set_texture(0, 1, (destCopy ? destCopy : softDepth ? softDepth : ds.clutSnap ? ds.clutSnap : dummy)->get_view(), Vulkan::StockSampler::NearestClamp);
    // [legendia] Every table version bound; the draw's own in its push constants (alphaTest.w bits 16-26), a CLUT
    // read straight from the VRAM through its load's (tex0.w bits 20-30).
    if (tableDirty)
        publishTable();
    noteVersionUse(tableOffset / (kPages * 4u));
    if (ds.push.tex0[3] < 0) // a CLUT straight from the VRAM, through its load's version
        noteVersionUse((static_cast<uint32_t>(ds.push.tex0[3]) >> 20) & 0x7FFu);
    else if ((ds.push.tex0[3] & 0xFFFF) > static_cast<int32_t>(kClutSlots)) // a CPU CLUT slot (slot + 1)
        noteClutUse(static_cast<uint32_t>((ds.push.tex0[3] & 0xFFFF) - 1) - kClutSlots);
    cmd->set_storage_buffer(0, 2, *vramGpu);
    cmd->set_storage_buffer(0, 8, *pageTableRing);
    cmd->set_storage_buffer(0, 4, *swizzleGpu);
    cmd->set_storage_buffer(0, 6, *clutRing);
    cmd->set_storage_buffer(0, 3, *tcBuf);
    if (warDebug())
        cmd->set_storage_buffer(0, 9, warBuffer());
    if (auditOn())
    {
        auditOp(ds.fx ? "draws (native fx)" : "draws", key.color->fbp);
        auditImage(ds.texture ? ds.texture.get() : dummy.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(destCopy ? destCopy.get() : softDepth ? softDepth.get() : dummy.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        auditBuffer(clutRing.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        auditBuffer(tcBuf.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    if (ds.fx)
    {
        const BufRef fxBuf = transient(ds.fx.get(), (ds.fx->head[0] & 2048) ? sizeof(FxGpu) : offsetof(FxGpu, tab));
        cmd->set_storage_buffer(0, 5, *fxBuf.buf, fxBuf.offset, fxBuf.size);
    }
    else
    {
        if (!fxDummy)
        {
            Vulkan::BufferCreateInfo fi{};
            fi.size = sizeof(FxGpu);
            fi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            fi.domain = Vulkan::BufferDomain::Device;
            fxDummy = device.create_buffer(fi);
        }
        cmd->set_storage_buffer(0, 5, *fxDummy);
    }
    cmd->set_scissor(ds.scissor);
    // Stencil (the GS's destination alpha test, DATE): the stencil's bit 0 holds the target's alpha MSB.
    //  - DATE: a test, EQUAL to DATM, on every pass of the draw; the pass that writes alpha inverts the bit where
    //    the MSB written differs from DATM (Submit keeps DATE that cannot run this way on the copy).
    //  - Other draws that write alpha while the stencil follows the target: the pass that writes alpha sets the bit
    //    (REPLACE with the MSB written; when it varies, two stencil-only passes after it, one per value).
    //  - Alpha written while the stencil does not follow (or by a failing-pixel pass): the target's alpha epoch
    //    advances, and the next DATE syncs the stencil again.
    const uint32_t datm = ds.stencilDate != 0u ? ds.stencilDate - 1u : 0u;
    bool alphaUntracked = false;
    auto setStencil = [&](uint32_t mode, uint32_t ref)
    {
        if (mode != kStencilOff)
            cmd->set_stencil_reference(1, 1, static_cast<uint8_t>(ref));
    };
    // The pass that writes alpha (writes = its colour mask has A): its stencil mode, and the extra passes.
    auto alphaStencil = [&](bool writesAlpha, uint32_t &mode, uint32_t &ref) -> bool
    {
        if (ds.stencilDate != 0u)
        {
            // [legendia] (The MSB written varies: the bit kept here, and one stencil pass after the draw: below.)
            const bool varies = writesAlpha && ds.alphaMsb == 2;
            mode = (!varies && writesAlpha && ds.alphaMsb >= 0 && static_cast<uint32_t>(ds.alphaMsb) != datm) ? kStencilDateInvert : kStencilDate;
            ref = datm;
            return varies;
        }
        if (!writesAlpha)
            return false;
        // A draw that reads its target's alpha for DATE (input attachment or copy) is not followed: its stencil
        // passes would run the shader again after the draw wrote the alpha they test (and they carry their own
        // mode in dest.x, not DATM). The next DATE syncs the stencil.
        if (!tracked || ds.push.dest[0] != 0)
        {
            alphaUntracked = true;
            return false;
        }
        if (ds.alphaMsb == 0 || ds.alphaMsb == 1)
        {
            mode = kStencilSet;
            ref = static_cast<uint32_t>(ds.alphaMsb);
            return false;
        }
        return true; // varies: the two stencil passes
    };
    // A blended draw: the colour pass (RGB, blend factor C in the alpha output, depth written), then the alpha pass
    // (only A = As, no blending; with depth written it tests EQUAL, so it lands exactly where the colour pass won).
    // Sync audit: each draw call reads the target's pixel as an input attachment (when it reads the target) and
    // writes the attachments.
    int drawCalls = 0; // (the [op] draw line's calls=)
    auto auDraw = [&](bool dsWrite)
    {
        ++drawCalls;
        if (!auditOn())
            return;
        auditOp("draw call", C->fbp);
        if (readsDest && !auPassLoaded)
            auditImage(C->image.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
        auditAttachmentWrite(C->image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        if (dsImage && dsWrite)
            auditAttachmentWrite(dsImage, kAuDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        auPassLoaded = false;
    };
    batchCoarse = !mdl && recs.empty() && !fuse && !destFromCopy && !readsDest && coarseBatch(ds, verts);
    auto applySpec = [&](const PcPush &q) { applyVariant(q); };
    // [legendia] Colour and alpha of a blended draw in one pass (pc_draw.frag PS2X_DUAL), when its program is compiled:
    // two-source blending takes the factor from an output of its own, so the alpha output holds the alpha the GS writes.
    // The same pixels pass (one depth test for both), and of primitives over each other the last one's alpha stays, as in
    // two passes. Not for Cd * C (a second colour pass follows) or a stencil test the alpha pass changes (DATE).
    auto dualPass = [&](const PcPush &push, uint32_t mask, bool depthWrite) -> bool
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_DUAL") != nullptr; // debug: two passes, as before
        if (s_off || !recOk || mdl || mainKind != pipeKind || (mask & 7u) == 0u || ds.mulDst || ds.stencilDate != 0u || push.dest[0] != 0 || ds.outMode == 5 || warDebug())
            return false;
        PcPush p = push;
        p.misc[3] = static_cast<float>(ds.outMode);
        auto second = [](VkBlendFactor f)
        { return f == VK_BLEND_FACTOR_SRC_ALPHA ? VK_BLEND_FACTOR_SRC1_ALPHA : f == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA : f; };
        const VkCompareOp compare = ds.depthTest ? ds.depthCompare : VK_COMPARE_OP_ALWAYS;
        uint32_t mode = kStencilOff, ref = 0;
        const bool was = alphaUntracked;
        const bool stencilPasses = alphaStencil(true, mode, ref);
        applyPipe(*cmd, pipeKey(pipeKind, true, second(ds.srcColor), second(ds.dstColor), ds.colorOp, mask, ds.depthTest, depthWrite, compare, mode));
        const uint32_t s = drawSpec(p) | kSpecDual | (batchCoarse ? kSpecCoarse : 0u);
        static const bool s_sync = std::getenv("PS2X_PC_VARIANTS_SYNC") != nullptr; // (compiled where first used)
        if (!s_sync && !variantReady(appliedKey, s))
        {
            alphaUntracked = was;
            count("blended draws in two passes: the one-pass program compiling");
            return false;
        }
        useSpec(*cmd, s);
        setStencil(mode, ref);
        cmd->push_constants(&p, 0, sizeof(p));
        drawGeom(*cmd, verts.size(), drawFirst);
        auDraw(depthWrite || mode != kStencilOff);
        count("blended draws with their alpha in one pass");
        if (stencilPasses) // (the written alpha's MSB varies: as drawPass below)
        {
            for (int bit = 1; bit >= 0; --bit)
            {
                PcPush sp = p;
                sp.misc[3] = 0.0f;
                sp.dest[0] = bit ? 3 : 4;
                applyPipe(*cmd, pipeKey(pipeKind, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0u, ds.depthTest, false,
                                        ds.depthTest && depthWrite ? VK_COMPARE_OP_EQUAL : compare, kStencilSet));
                setStencil(kStencilSet, static_cast<uint32_t>(bit));
                cmd->push_constants(&sp, 0, sizeof(sp));
                applySpec(sp);
                drawGeom(*cmd, verts.size(), drawFirst);
                auDraw(true);
            }
            count("stencil passes (alpha MSB varies)");
        }
        return true;
    };
    auto drawPass = [&](const PcPush &push, uint32_t mask, bool depthWrite)
    {
        const bool split = ds.blend && (mask & 8u) != 0u;
        if (split && dualPass(push, mask, depthWrite))
            return;
        const VkCompareOp laterCompare = !ds.depthTest ? VK_COMPARE_OP_ALWAYS : depthWrite ? VK_COMPARE_OP_EQUAL : ds.depthCompare;
        PcPush p = push;
        p.misc[3] = (ds.blend || ds.outMode == 5) ? static_cast<float>(ds.outMode) : 0.0f; // 5: blended in the shader
        const uint32_t firstMask = ds.blend ? (mask & 7u) : mask;
        uint32_t mode = ds.stencilDate != 0u ? kStencilDate : kStencilOff, ref = datm;
        bool stencilPasses = false;
        if (!split)
            stencilPasses = alphaStencil((firstMask & 8u) != 0u, mode, ref);
        const uint32_t plainKey = pipeKey(pipeKind, ds.blend, ds.srcColor, ds.dstColor, ds.colorOp, firstMask, ds.depthTest, depthWrite,
                                          ds.depthTest ? ds.depthCompare : VK_COMPARE_OP_ALWAYS, mode);
        applyPipe(*cmd, mainKind == kPipeDrawPair ? (plainKey & ~7u) | kPipeDrawPair : plainKey);
        setStencil(mode, ref);
        if (warDebug())
        {
            // the generation (20 bits): bits 0-7 in texInfo.w bits 24-31, 8-14 in alphaTest.w bits 1-7, 15-19 in
            // alphaTest.w bits 27-31 (spare bits)
            static const bool s_self = std::getenv("PS2X_PC_WAR_SELFTEST") != nullptr; // a draw takes the generation before its own: every read counts
            const uint32_t g = (s_self && warGen > 2u ? warGen - 1u : warGen) & 0xFFFFFu;
            p.texInfo[3] = static_cast<int32_t>((static_cast<uint32_t>(p.texInfo[3]) & 0xFFFFFFu) | ((g & 255u) << 24));
            p.alphaTest[3] = static_cast<int32_t>((static_cast<uint32_t>(p.alphaTest[3]) & 0x07FFFF01u) | (((g >> 8) & 0x7Fu) << 1) |
                                                  (((g >> 15) & 0x1Fu) << 27));
        }
        cmd->push_constants(&p, 0, sizeof(p));
        if (mainKind == kPipeDrawPair)
        {
            // The pair's pipeline only once it is compiled (in the background, as the variants): until then the
            // two batches are drawn apart.
            const uint32_t s = drawSpec(p);
            static const bool s_sync = std::getenv("PS2X_PC_VARIANTS_SYNC") != nullptr; // (compiled where first used)
            if (s_sync || variantReady(appliedKey, s))
            {
                useSpec(*cmd, s);
                count("pairs: one draw");
            }
            else
            {
                count("pairs drawn apart: pipeline compiling");
                mainKind = pipeKind;
                pairLater = true;
                applyPipe(*cmd, plainKey);
                applySpec(p);
            }
        }
        else
            applySpec(p);
        drawGeom(*cmd, verts.size(), drawFirst);
        auDraw(depthWrite || stencilPasses || mode != kStencilOff);
        if (ds.blend && ds.mulDst && !ds.mulOnce && (mask & 7u) != 0u)
        {
            // Cd * C above 1.0: dst += dst * max(C - 1, 0) (the products of several primitives commute). With
            // depth written the pixels are the ones the first pass won (EQUAL). DATE: the same test.
            p.misc[3] = 4.0f;
            const uint32_t m2 = ds.stencilDate != 0u ? kStencilDate : kStencilOff;
            applyPipe(*cmd, pipeKey(pipeKind, true, VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, mask & 7u, ds.depthTest, false,
                                    laterCompare, m2));
            setStencil(m2, datm);
            cmd->push_constants(&p, 0, sizeof(p));
            applySpec(p);
            drawGeom(*cmd, verts.size(), drawFirst);
        auDraw(false);
        }
        if (adFactor && (mask & 7u) != 0u)
        {
            // Cs above 0x80: the rest of Cs / 128, added (as Cd * C's second pass: the pixels the first pass won).
            p.misc[3] = 7.0f;
            const uint32_t m2 = ds.stencilDate != 0u ? kStencilDate : kStencilOff;
            applyPipe(*cmd, pipeKey(pipeKind, true, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, mask & 7u, ds.depthTest, false, laterCompare, m2));
            setStencil(m2, datm);
            cmd->push_constants(&p, 0, sizeof(p));
            applySpec(p);
            drawGeom(*cmd, verts.size(), drawFirst);
            auDraw(false);
        }
        if (split)
        {
            p.misc[3] = 0.0f;
            uint32_t am = kStencilOff, aref = 0;
            stencilPasses = alphaStencil(true, am, aref);
            applyPipe(*cmd, pipeKey(pipeKind, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 8u, ds.depthTest, false, laterCompare, am));
            setStencil(am, aref);
            cmd->push_constants(&p, 0, sizeof(p));
            applySpec(p);
            drawGeom(*cmd, verts.size(), drawFirst);
        auDraw(false);
        }
        if (stencilPasses)
        {
            // The written alpha's MSB varies: stencil-only passes over the same pixels (the same depth test, EQUAL
            // where the draw wrote depth), the shader keeping the pixels written with MSB 1, then those with 0.
            // [legendia] With DATE as a stencil test: one pass, over the pixels that passed the test (their bit is
            // still DATM) and were written with the other MSB; their bit is inverted.
            const bool dateVaries = ds.stencilDate != 0u;
            for (int bit = 1; bit >= 0; --bit)
            {
                if (dateVaries && static_cast<uint32_t>(bit) == datm)
                    continue;
                PcPush sp = p;
                sp.misc[3] = 0.0f;
                sp.dest[0] = bit ? 3 : 4;
                const uint32_t sm = dateVaries ? kStencilDateInvert : kStencilSet;
                applyPipe(*cmd, pipeKey(pipeKind, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0u, ds.depthTest, false,
                                        split || depthWrite ? laterCompare : (ds.depthTest ? ds.depthCompare : VK_COMPARE_OP_ALWAYS), sm));
                setStencil(sm, dateVaries ? datm : static_cast<uint32_t>(bit));
                cmd->push_constants(&sp, 0, sizeof(sp));
                applySpec(sp);
                drawGeom(*cmd, verts.size(), drawFirst);
                auDraw(true);
            }
            count("stencil passes (alpha MSB varies)");
        }
    };
    PcPush basePush = ds.push;
    if (fuse && !fuseHoles)
        basePush.alphaTest[2] = 2; // (the base pass' test passes everywhere, pairBasePasses: no discard, depth tested first)
    const uint32_t verNow = tableOffset / (kPages * 4u);
    if (sealedVer != kNoVersion)
        noteVersionUse(sealedVer);
    basePush.alphaTest[3] = (basePush.alphaTest[3] & 0xFFFF) | static_cast<int32_t>((sealedVer != kNoVersion ? sealedVer : verNow) << 16);
    if (destFromCopy)
        basePush.texMode[2] |= 512; // the shader reads the copy (pc_draw.frag destPixel)
    bool recsDrawn = false;
    if (!recs.empty())
    {
        // [legendia] Draw records: one draw call for every state of the batch. Each record is its state's push
        // constants as they would have been sent (the page table version, the blend's output mode) with the blend
        // factors and the colour mask of its fixed state in dest.w (pc_draw.frag, PS2X_REC); each vertex names its
        // record through a second vertex binding. The full shader (no variant: the records take different paths).
        flushRecPush.resize(recs.size());
        const auto imageSize = [](const DrawState &d)
        {
            return static_cast<int32_t>(d.texture->get_width() | (d.texture->get_height() << 16));
        };
        bool writesAlpha = false;
        for (size_t i = 0; i < recs.size(); ++i)
        {
            const DrawState &r = recs[i].ds;
            PcPush &p = flushRecPush[i];
            p = r.push;
            const uint32_t ver = recs[i].version != kNoVersion ? recs[i].version : verNow;
            noteVersionUse(ver);
            p.alphaTest[3] = (p.alphaTest[3] & 0xFFFF) | static_cast<int32_t>(ver << 16);
            if (recs[i].paired && !recs[i].pairHoles)
                p.alphaTest[2] = 2; // (the base pass' test passes everywhere: pairBasePasses)
            p.misc[3] = r.blend ? static_cast<float>(r.outMode) : 0.0f;
            if (recAd(r)) // (its run's two draws: pc_draw.frag modes 6 and 7, the second chosen by the push constants)
            {
                p.misc[2] = 0.0f;
                p.misc[3] = 6.0f;
            }
            p.dest[3] = static_cast<int32_t>((r.blend ? 0x4000u | (static_cast<uint32_t>(r.srcColor) & 31u) | ((static_cast<uint32_t>(r.dstColor) & 31u) << 5) : 0u) |
                                             ((r.writeMask & 15u) << 10));
            writesAlpha = writesAlpha || (r.writeMask & 8u) != 0u;
            if (r.replaced && !r.linear && r.texture) // (its size, for pc_draw.frag replacementTexel)
                p.tex0[0] = imageSize(r);
            if (p.tex0[3] < 0)
                noteVersionUse((static_cast<uint32_t>(p.tex0[3]) >> 20) & 0x7FFu);
            else if ((p.tex0[3] & 0xFFFF) > static_cast<int32_t>(kClutSlots))
                noteClutUse(static_cast<uint32_t>((p.tex0[3] & 0xFFFF) - 1) - kClutSlots);
        }
        static const bool s_recLog = std::getenv("PS2X_PC_REC_LOG") != nullptr; // debug: every record draw's states
        if (s_recLog)
        {
            std::fprintf(stderr, "[rec] fbp %u zbp %d verts %zu ranges %zu tracked %d ztest %d zwrite %d cmp %d box %d,%d-%d,%d\n", C->fbp, key.depth ? static_cast<int>(key.depth->fbp) : -1,
                         verts.size(), batchRanges.size(), tracked ? 1 : 0, ds.depthTest ? 1 : 0, ds.depthWrite ? 1 : 0, static_cast<int>(ds.depthCompare), batchBox[0], batchBox[1], batchBox[2], batchBox[3]);
            for (size_t i = 0; i < recs.size(); ++i)
            {
                const DrawState &r = recs[i].ds;
                const PcPush &p = flushRecPush[i];
                std::fprintf(stderr, "[rec]   %zu: texMode %d,%d,%x,%d tex0 %d,%d,%x,%x atest %d,%d,%d,%x misc %g,%g,%g,%g blend %d src %d dst %d out %d mask %x msb %d lin %d gsAlpha %x\n", i,
                             p.texMode[0], p.texMode[1], static_cast<unsigned>(p.texMode[2]), p.texMode[3], p.tex0[0], p.tex0[1], static_cast<unsigned>(p.tex0[2]), static_cast<unsigned>(p.tex0[3]),
                             p.alphaTest[0], p.alphaTest[1], p.alphaTest[2], static_cast<unsigned>(p.alphaTest[3]), p.misc[0], p.misc[1], p.misc[2], p.misc[3], r.blend ? 1 : 0,
                             static_cast<int>(r.srcColor), static_cast<int>(r.dstColor), r.outMode, r.writeMask, r.alphaMsb, r.linear ? 1 : 0, r.gsAlpha);
            }
        }
        if (s_recLog)
            for (size_t k = 0; k < batchRanges.size(); ++k)
            {
                const size_t a = batchRanges[k].first, e = k + 1u < batchRanges.size() ? batchRanges[k + 1u].first : verts.size();
                float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, s0 = 1e9f, t0 = 1e9f, s1 = -1e9f, t1 = -1e9f;
                for (size_t i = a; i < e; ++i)
                {
                    x0 = std::min(x0, verts[i].x); x1 = std::max(x1, verts[i].x); y0 = std::min(y0, verts[i].y); y1 = std::max(y1, verts[i].y);
                    s0 = std::min(s0, verts[i].s); s1 = std::max(s1, verts[i].s); t0 = std::min(t0, verts[i].t); t1 = std::max(t1, verts[i].t);
                }
                std::fprintf(stderr, "[rec]   range %zu: record %u, vertices %zu-%zu, xy %g,%g-%g,%g st %g,%g-%g,%g rgba %08x\n", k, batchRanges[k].second, a, e, x0, y0, x1, y1, s0, t0, s1, t1,
                             a < e ? verts[a].rgba : 0u);
            }
        const BufRef rb = transient(flushRecPush.data(), flushRecPush.size() * sizeof(PcPush));
        cmd->set_storage_buffer(0, 11, *rb.buf, rb.offset, rb.size);
        if (hasPairs)
        {
            // The records' pairs (pc_draw.frag PairRecs; aTex.w bit 1: the record has one), as the one pair's block
            // above; the second passes' vertices after the base ones (binding 1).
            flushPairRecs.assign(recs.size(), PairUbo{});
            for (size_t i = 0; i < recs.size(); ++i)
            {
                if (!recs[i].paired)
                    continue;
                const DrawState &ps = recs[i].pair;
                const PcPush &a = ps.push;
                const uint32_t ga = ps.gsAlpha;
                flushPairRecs[i] = PairUbo{{a.texMode[0], a.texMode[1], a.texMode[2] & (6 | 16384), a.texMode[3] & 255},
                                           {a.texRegion[0], a.texRegion[1], a.texRegion[2], a.texRegion[3]},
                                           {a.tex0[3], a.texInfo[2], (a.texMode[2] & 16384) ? (a.texOffset[1] & 0xFFFFFF) - 1 : a.texOffset[0], (a.alphaTest[3] & 1) | 2 | pairDate(ps)},
                                           {a.texInfo[0], a.texInfo[1], a.alphaTest[2] == 2 ? -1 : a.alphaTest[0], a.alphaTest[1]},
                                           {static_cast<int32_t>((ga & 3u) | (((ga >> 2) & 3u) << 2) | (((ga >> 6) & 3u) << 4)),
                                            pairBlendC(ga), (ps.replaced && !ps.linear) ? 1 : 0, a.texOffset[0]}};
                if (ps.replaced && !ps.linear && ps.texture)
                    flushPairRecs[i].tex[0] = imageSize(ps);
                if (a.tex0[3] < 0)
                    noteVersionUse((static_cast<uint32_t>(a.tex0[3]) >> 20) & 0x7FFu);
                else if ((a.tex0[3] & 0xFFFF) > static_cast<int32_t>(kClutSlots))
                    noteClutUse(static_cast<uint32_t>((a.tex0[3] & 0xFFFF) - 1) - kClutSlots);
            }
            const BufRef pb = transient(flushPairRecs.data(), flushPairRecs.size() * sizeof(PairUbo));
            cmd->set_storage_buffer(0, 12, *pb.buf, pb.offset, pb.size);
            if (!mdl)
            {
                std::memcpy(dst + verts.size(), second.data(), verts.size() * sizeof(PcVertex));
                cmd->set_vertex_binding(1, *vtxBuf, static_cast<VkDeviceSize>(verts.size()) * sizeof(PcVertex), sizeof(PcVertex));
            }
            count("draw records with a pair");
        }
        second.clear();
        // (The draw's first vertex is vertFirst in every binding: the index binding starts that many indices before
        // its data, which follows the vertices.)
        // (Model instances: a record per instance, the binding stepped per instance from the draw's first instance.)
        const size_t vertSpan = verts.size() * ((hasPairs && !mdl) ? 2u : 1u);
        uint32_t *ri = reinterpret_cast<uint32_t *>(dst + vertSpan);
        cmd->set_vertex_binding((hasPairs && !mdl) ? 2u : 1u, *vtxBuf,
                                static_cast<VkDeviceSize>(vertFirst + vertSpan) * sizeof(PcVertex) - static_cast<VkDeviceSize>(vertFirst) * sizeof(uint32_t), sizeof(uint32_t),
                                mdl ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX);
        bool anyFail = false;
        for (const BatchRec &r : recs)
            anyFail = anyFail || r.ds.failPass;
        flushRanges.assign(batchRanges.begin(), batchRanges.end());
        const auto &recRanges = flushRanges;
        for (size_t k = 0; k < batchRanges.size(); ++k)
        {
            const size_t end = k + 1u < batchRanges.size() ? batchRanges[k + 1u].first : verts.size();
            std::fill(ri + batchRanges[k].first, ri + end, batchRanges[k].second);
            // (A model instance's record index is in its job. From the ranges, not read back out of `ri`: that is the
            // mapped vertex buffer, write-combined memory, where a read costs a hundred times a write.)
            if (mdl)
                for (size_t i = batchRanges[k].first; i < end; ++i)
                    modelCur.jobMap[drawFirst + i].rec = batchRanges[k].second;
        }
        // (A batch in parts: a second list, each vertex' record in its failing-pixel form, which follows the records.)
        const size_t riSpan = (verts.size() + 7u) / 8u * 8u;
        if (!flushCuts.empty() && !mdl)
            for (size_t k = 0; k < batchRanges.size(); ++k)
            {
                const size_t end = k + 1u < batchRanges.size() ? batchRanges[k + 1u].first : verts.size();
                std::fill(ri + riSpan + batchRanges[k].first, ri + riSpan + end, batchRanges[k].second + static_cast<uint32_t>(recs.size()));
            }
        batchRanges.clear();
        if (mdl)
            cmd->set_vertex_attrib(2, 0, VK_FORMAT_R32_UINT, 32);
        else if (hasPairs)
        {
            setPairAttribs(*cmd);
            cmd->set_vertex_attrib(7, 2, VK_FORMAT_R32_UINT, 0);
        }
        else
            setRecAttribs(*cmd);
        // [legendia] The stencil follows the target's alpha through the draw when every record that writes alpha
        // writes one MSB (the GS's alpha test of the destination, DATE, then needs no sync, which ends the render
        // pass): the ranges drawn in runs of one MSB each, the stencil's reference and write mask set between them.
        // The characters' shadow volumes are such draws: each writes alpha 0 and then 0x80 into its shape and tests
        // it next, about twenty shapes a picture. Not for many runs (a scene's batch whose records take turns), with
        // a failing-pixel pass or for model instances: there the alpha is not followed, as before.
        // [legendia] ... and a record with DATE as a stencil test (recDate; the shapes' colour, drawn where the alpha is
        // under 0x80) is a run of its own mode: the test, keeping the bit or inverting it where the alpha it writes
        // differs. The whole of the shadows is then one batch. With such a record the runs are not counted: the
        // batch was put together for it (submitOne: every record one pass and one MSB).
        // [legendia] ... and the records' depth state and scissor may differ: a run is the ranges in a row that share
        // all of it (a model's batch: runs of instances).
        std::vector<StencilRun> &runs = flushRuns;
        runs.clear();
        const auto stencilOf = [&](const DrawState &r, uint32_t &mode, uint32_t &ref, uint32_t &write)
        {
            const int msb = (r.writeMask & 8u) != 0u ? r.alphaMsb : -1;
            if (msb > 1)
                return false; // (it varies inside the primitives)
            mode = kStencilSet;
            ref = static_cast<uint32_t>(std::max(msb, 0));
            write = msb < 0 ? 0u : 1u; // (no alpha written: the bit is left)
            if (r.stencilDate != 0u)
            {
                const uint32_t datm = r.stencilDate - 1u;
                mode = msb >= 0 && static_cast<uint32_t>(msb) != datm ? kStencilDateInvert : kStencilDate;
                ref = datm;
                write = 1u;
            }
            return true;
        };
        bool followRecs = tracked && (writesAlpha || recDate) && !mdl && !hasPairs && !anyFail && (recDate || !g_pcEnv_PS2X_PC_NO_REC_STENCIL);
        {
            // (Without a DATE record: not for many turns of the stencil's mode.)
            uint32_t pm = ~0u, pr = 0, pw = 0;
            size_t turns = 0;
            for (size_t k = 0; followRecs && k < recRanges.size(); ++k)
            {
                uint32_t m = 0, rf = 0, w = 0;
                if (!stencilOf(recs[recRanges[k].second].ds, m, rf, w))
                    followRecs = false;
                else if (m != pm || rf != pr || w != pw)
                {
                    pm = m;
                    pr = rf;
                    pw = w;
                    if (++turns > kMsbRunsMax && !recDate)
                        followRecs = false;
                }
            }
        }
        if (recDate && !followRecs)
            count("draw records: a DATE record without the stencil (wrong)");
        for (size_t k = 0; k < recRanges.size(); ++k)
        {
            const DrawState &r = recs[recRanges[k].second].ds;
            const uint32_t first = recRanges[k].first, end = k + 1u < recRanges.size() ? recRanges[k + 1u].first : static_cast<uint32_t>(verts.size());
            StencilRun run{first, end - first, kStencilOff, 0u, 0u, r.depthTest, r.depthWrite, r.depthTest ? r.depthCompare : VK_COMPARE_OP_ALWAYS, r.scissor};
            if (followRecs)
                stencilOf(r, run.mode, run.ref, run.write);
            if (recAd(r))
            {
                run.ad = 0x10u | (r.writeMask & 7u);
                count("draw records: runs blending with the target's alpha");
            }
            if (!runs.empty())
            {
                StencilRun &b = runs.back();
                if (b.ad == run.ad && b.mode == run.mode && b.ref == run.ref && b.write == run.write && b.depthTest == run.depthTest && b.depthWrite == run.depthWrite && b.compare == run.compare &&
                    std::memcmp(&b.scissor, &run.scissor, sizeof(VkRect2D)) == 0)
                {
                    b.count += run.count;
                    continue;
                }
            }
            runs.push_back(run);
        }
        const uint32_t recKind = hasPairs ? static_cast<uint32_t>(kPipeDrawPair) : pipeKind;
        // (from, to: the part of the batch drawn, in its vertices)
        VkRect2D sc = ds.scissor; // (set above; kept over the calls: the scissor stays as the last run left it)
        // (The records' program takes only the target's size from the push constants, and in texOffset.x which of an
        // Ad run's two draws this is: pc_push.h PushT.)
        PcPush recPush = basePush;
        recPush.texOffset[0] = recPush.texOffset[1] = 0;
        const auto drawRuns = [&](bool failing, uint32_t from, uint32_t to)
        {
            uint32_t key = ~0u;
            for (const StencilRun &whole : runs)
            {
                StencilRun run = whole;
                const uint32_t a = std::max(whole.first, from), b = std::min(whole.first + whole.count, to);
                if (a >= b)
                    continue;
                run.first = a;
                run.count = b - a;
                if (run.ad != 0u && failing)
                    continue; // (no failing-pixel pass: recAd)
                const uint32_t k = pipeKey(recKind, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu, run.depthTest, failing ? false : run.depthWrite, run.compare,
                                           failing ? static_cast<uint32_t>(kStencilOff) : run.mode) | kPipeRec;
                if (k != key)
                {
                    applyPipe(*cmd, key = k);
                    useSpec(*cmd, 0u);
                    cmd->push_constants(&recPush, 0, sizeof(recPush));
                }
                if (run.ad != 0u)
                {
                    // The blend of this run: Cs / 128 * Ad + Cd in two draws (up to 0x80, then the rest), the
                    // alpha left. The state is set past applyPipe, which sets the records' own again after it.
                    cmd->set_blend_factors(VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE);
                    cmd->set_blend_op(VK_BLEND_OP_ADD, VK_BLEND_OP_ADD);
                    cmd->set_color_write_mask(run.ad & 7u);
                    appliedCmd = nullptr;
                    key = ~0u;
                }
                if (std::memcmp(&sc, &run.scissor, sizeof(VkRect2D)) != 0)
                    cmd->set_scissor(sc = run.scissor);
                if (!failing && followRecs)
                    cmd->set_stencil_reference(1, static_cast<uint8_t>(run.write), static_cast<uint8_t>(run.ref));
                // (The barrier after a depth overwrite, as before the batch above: here between the runs.)
                const bool tests = dsImage && run.depthTest && run.compare != VK_COMPARE_OP_ALWAYS;
                if (depthOverwritten && tests && !readsDest && !s_barrierEvery && !g_pcEnv_PS2X_PC_NO_ZCLEAR_BARRIER)
                {
                    cmd->pixel_barrier();
                    auditBarrier(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
                    count("pixel barriers (after a depth overwrite)");
                }
                if (tests)
                    depthOverwritten = false;
                drawGeom(*cmd, run.count, drawFirst + run.first);
                if (run.ad != 0u)
                {
                    recPush.texOffset[0] = 1;
                    cmd->push_constants(&recPush, 0, sizeof(recPush));
                    drawGeom(*cmd, run.count, drawFirst + run.first);
                    recPush.texOffset[0] = 0;
                    cmd->push_constants(&recPush, 0, sizeof(recPush));
                }
                auDraw(!failing && (followRecs || run.depthWrite));
                if (!failing && dsImage && run.depthTest && run.compare == VK_COMPARE_OP_ALWAYS && run.depthWrite)
                    depthOverwritten = true;
            }
        };
        // (The batch's parts, batchCuts: each part's passing pixels and then its failing ones.)
        const uint32_t vertEnd = static_cast<uint32_t>(verts.size());
        const bool parts = anyFail && !flushCuts.empty() && flushCuts.front() < vertEnd;
        // The failing-pixel form of the records lies after them in one table and the vertices name it through a
        // second list of indices: between a part's two draws only the vertex binding changes (a table bound anew
        // for each was most of a menu's flushBatch). With pairs: a table of its own, bound for each draw.
        if (parts)
        {
            const size_t n = recs.size();
            const bool oneTable = !hasPairs && !mdl;
            flushFailPush = flushRecPush;
            for (size_t i = 0; i < n; ++i)
                flushFailPush[i].alphaTest[2] = recs[i].ds.failPass ? 1 : 3;
            BufRef fb{};
            const VkDeviceSize riAt = static_cast<VkDeviceSize>(vertFirst + vertSpan) * sizeof(PcVertex) - static_cast<VkDeviceSize>(vertFirst) * sizeof(uint32_t);
            if (oneTable)
            {
                flushFailPush.insert(flushFailPush.begin(), flushRecPush.begin(), flushRecPush.end());
                const BufRef both = transient(flushFailPush.data(), flushFailPush.size() * sizeof(PcPush));
                cmd->set_storage_buffer(0, 11, *both.buf, both.offset, both.size);
            }
            else
                fb = transient(flushFailPush.data(), flushFailPush.size() * sizeof(PcPush));
            uint32_t from = 0;
            for (size_t c = 0; c <= flushCuts.size(); ++c)
            {
                const uint32_t to = c < flushCuts.size() ? std::min(flushCuts[c], vertEnd) : vertEnd;
                if (to <= from)
                    continue;
                if (from != 0u && !oneTable)
                    cmd->set_storage_buffer(0, 11, *rb.buf, rb.offset, rb.size);
                drawRuns(false, from, to);
                if (oneTable)
                    cmd->set_vertex_binding(1u, *vtxBuf, riAt + riSpan * sizeof(uint32_t), sizeof(uint32_t), VK_VERTEX_INPUT_RATE_VERTEX);
                else
                    cmd->set_storage_buffer(0, 11, *fb.buf, fb.offset, fb.size);
                drawRuns(true, from, to);
                if (oneTable)
                    cmd->set_vertex_binding(1u, *vtxBuf, riAt, sizeof(uint32_t), VK_VERTEX_INPUT_RATE_VERTEX);
                count("draw records: failing-pixel draws");
                from = to;
            }
        }
        else
            drawRuns(false, 0u, vertEnd);
        flushCuts.clear();
        if (followRecs)
            count("draw records: the stencil follows their alpha");
        if (recDate)
            count("draw records: with DATE records, runs", runs.size());
        if (runs.size() > 1u)
            count("draw records: runs of one fixed state", runs.size());
        // [legendia] The records' failing-pixel passes (AFAIL FB_ONLY: the colour without the depth): one more draw
        // of the batch with the test inverted, the records without such a pass drawing nothing. The failing pixels
        // of every record come after the passing pixels of all of them, as they do within one state's batch.
        if (anyFail && !parts)
        {
            for (size_t i = 0; i < recs.size(); ++i)
                flushRecPush[i].alphaTest[2] = recs[i].ds.failPass ? 1 : 3;
            const BufRef fb = transient(flushRecPush.data(), flushRecPush.size() * sizeof(PcPush));
            cmd->set_storage_buffer(0, 11, *fb.buf, fb.offset, fb.size);
            drawRuns(true, 0u, vertEnd);
            count("draw records: failing-pixel draws");
        }
        recsDrawn = true;
        // The alpha written is not followed in the stencil (its MSB differs per record): the target's stencil no
        // longer follows it, as after any draw the stencil does not track.
        alphaUntracked = writesAlpha && !followRecs;
        count("draw records", recs.size());
        count("draw calls of several records");
        recs.clear(); // (the states' images and effects let go)
    }
    else
    drawPass(basePush, ds.writeMask, ds.depthWrite);
    if (ds.failPass && !recsDrawn)
    {
        const bool s_failBarrier = g_pcEnv_PS2X_PC_FAIL_BARRIER; // debug
        if (s_failBarrier && readsDest)
            cmd->pixel_barrier();
        PcPush p = basePush;
        p.alphaTest[2] = 1;
        drawPass(p, ds.failWriteMask, ds.failDepthWrite); // (never with DATE as a stencil test: see Submit)
    }
    if (alphaUntracked)
    {
        const int32_t b[4] = {batchBox[0] + key.dx, batchBox[1] + key.dy, batchBox[2] + key.dx, batchBox[3] + key.dy};
        if (dsState && dsState->owner == C->id && dsState->dx == key.dx && dsState->dy == key.dy)
        {
            StencilState &s = *dsState;
            if (s.epoch == C->alphaEpoch) // it followed until this draw
            {
                std::copy(b, b + 4, s.box);
                s.boxEpoch = C->alphaEpoch + 1u;
            }
            else if (s.boxEpoch == C->alphaEpoch)
            {
                s.box[0] = std::min(s.box[0], b[0]);
                s.box[1] = std::min(s.box[1], b[1]);
                s.box[2] = std::max(s.box[2], b[2]);
                s.box[3] = std::max(s.box[3], b[3]);
                s.boxEpoch = C->alphaEpoch + 1u;
            }
        }
        ++C->alphaEpoch;
        // (A batch of one state whose first primitive wrote all of the target with one MSB: all of it is that.)
        if (firstCovers && recs.empty() && !mdl && (ds.alphaMsb == 0 || ds.alphaMsb == 1))
        {
            C->uniformEpoch = C->alphaEpoch;
            C->uniformMsb = static_cast<uint32_t>(ds.alphaMsb);
        }
    }
    count("draw calls");
    watchAfterDraw(key, ds, verts);
    if (opTraceOn())
        std::fprintf(stderr, "[op] %llu draw fbp=%u box=%d,%d,%d,%d tex%d/%d/%x%s blend%d out%d z%d/%d mask%x clut=%x verts=%zu gen=%u zbp=%d idx=%d calls=%d fail=%d zr=%g..%g cmp=%d\n",
                     static_cast<unsigned long long>(thashScan + 1u), key.color->fbp, batchBox[0] + key.dx, batchBox[1] + key.dy,
                     batchBox[2] + key.dx, batchBox[3] + key.dy, ds.push.tex0[0], ds.push.tex0[1], ds.push.tex0[2],
                     ds.texture ? "i" : "v", ds.blend ? 1 : 0, ds.outMode, ds.depthTest ? 1 : 0, ds.depthWrite ? 1 : 0, ds.writeMask,
                     static_cast<unsigned>(ds.push.tex0[3]), verts.size(), warGen & 0xFFFFFu, key.depth ? static_cast<int>(key.depth->fbp) : -1, batchIdx, drawCalls, ds.failPass ? 1 : 0,
                     verts.empty() ? 0.0 : static_cast<double>(std::min_element(verts.begin(), verts.end(), [](const PcVertex &a, const PcVertex &b) { return a.z < b.z; })->z),
                     verts.empty() ? 0.0 : static_cast<double>(std::max_element(verts.begin(), verts.end(), [](const PcVertex &a, const PcVertex &b) { return a.z < b.z; })->z),
                     static_cast<int>(ds.depthCompare));
    if (opTraceOn() && std::getenv("PS2X_PC_OPTRACE_VERTS")) // debug: hashes of the positions and the coordinates
    {
        uint64_t hp = 1469598103934665603ull, ht = hp, hc = hp;
        for (const auto &v : verts)
        {
            const float p3[3] = {v.x, v.y, v.z}, t3[3] = {v.s, v.t, v.q};
            for (int i = 0; i < 12; ++i) { hp = (hp ^ reinterpret_cast<const uint8_t *>(p3)[i]) * 1099511628211ull; ht = (ht ^ reinterpret_cast<const uint8_t *>(t3)[i]) * 1099511628211ull; }
            hc = (hc ^ v.rgba) * 1099511628211ull;
        }
        std::fprintf(stderr, "[opv] %llu tex%d pos=%016llx tex=%016llx col=%016llx v0=%.3f,%.3f st=%.5f,%.5f,%.5f\n", static_cast<unsigned long long>(thashScan + 1u), ds.push.tex0[0],
                     static_cast<unsigned long long>(hp), static_cast<unsigned long long>(ht), static_cast<unsigned long long>(hc),
                     verts.empty() ? 0.f : verts[0].x, verts.empty() ? 0.f : verts[0].y, verts.empty() ? 0.f : verts[0].s, verts.empty() ? 0.f : verts[0].t, verts.empty() ? 0.f : verts[0].q);
        // PS2X_PC_OPTRACE_VERTS=<tbp>: every vertex of the draws with that texture
        static const int s_vtbp = std::atoi(std::getenv("PS2X_PC_OPTRACE_VERTS"));
        if (s_vtbp > 1 && ds.push.tex0[0] == s_vtbp)
            for (const auto &v : verts)
                std::fprintf(stderr, "[opvv] %llu %.4f %.4f %.6f %08x %.6f %.6f %.6f\n", static_cast<unsigned long long>(thashScan + 1u), v.x, v.y, v.z, v.rgba, v.s, v.t, v.q);
    }
    rhashAfterBatch(key, ds);
    // Hand the recording to the GPU every so often, so the GPU draws while the frame is still being recorded.
    const bool s_noMid = g_pcEnv_PS2X_PC_NO_MIDSUBMIT; // debug
    if (!s_noMid && ++drawsSinceSubmit >= drawsPerSubmit())
    {
        drawsSinceSubmit = 0;
        endPass("pass end: mid submit");
        Vulkan::Fence fence; // (to the queue now, as the flush below: the fence costs nothing more)
        submitCmd(&fence);
        device.flush_frame(); // to the queue now (Granite batches submissions until then)
        cmd.reset();
        transientKeep.clear();
        count("intermediate submits");
    }
    if (pairLater)
    {
        pairLater = false;
        batch.swap(pairVerts);
        batchState = pairState;
        batchKey.stateHash = pairHash;
        pairHeld = false;
        flushBatch();
    }
    else if (fuse)
    {
        pairHeld = false;
        pairVerts.clear();
    }
}
} // namespace ps2x::pc_renderer
