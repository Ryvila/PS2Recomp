// Drawing: primitives from the GS frontend into batches, the fast path and the full draw state.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::setupBlend(const GSDrawState &st, DrawState &ds)
{
    if (!st.prim.abe)
        return;
    const uint64_t alpha = st.context.alpha;
    const int A = static_cast<int>(alpha & 3u), B = static_cast<int>((alpha >> 2) & 3u), C = static_cast<int>((alpha >> 4) & 3u),
              D = static_cast<int>((alpha >> 6) & 3u);
    const uint32_t fix = static_cast<uint32_t>((alpha >> 32) & 0xFFu);
    // [legendia] (Cs - Cs) * C + Cs and (0 - 0) * C + Cs are Cs: the draw is not blended, whatever C names (the
    // battles' screen effects draw so, with C = FIX, and test the destination's alpha: as a blended draw that could
    // not be a stencil test and read a copy of the target). Debug: PS2X_PC_BLEND_CS=1 as before.
    static const bool s_blendCs = std::getenv("PS2X_PC_BLEND_CS") != nullptr;
    if (A == B && D == 0 && !s_blendCs)
    {
        count("blend that is Cs: not blended");
        return;
    }
    ds.gsAlpha = 0x80000000u | static_cast<uint32_t>(alpha & 0xFFu) | (fix << 8);
    if (C == 1)
    {
        ds.push.misc[2] = 2.0f; // Ad: the shader reads it from a copy of the target (as DATE does)
        count("blend C = Ad (destination copy)");
        if (detailStats()) // (debug: which formulas, into which frame, with which write mask and test)
        {
            char form[128];
            std::snprintf(form, sizeof(form), "blend C = Ad: A%d B%d D%d fbp %u fbmsk %08x psm %x test %05x tme %d prim %d", A, B, D, st.context.frame.fbp,
                          st.context.frame.fbmsk, st.context.frame.psm, static_cast<unsigned>(st.context.test & 0xFFFFFu), st.prim.tme ? 1 : 0, static_cast<int>(st.prim.type));
            count(std::string(form));
        }
    }
    if (C == 2)
    {
        ds.push.misc[0] = static_cast<float>(fix) / 128.0f;
        ds.push.misc[2] = 1.0f;
    }
    const VkBlendFactor Cf = VK_BLEND_FACTOR_SRC_ALPHA, Cm = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; // C in the colour pass' alpha
    ds.blend = true;
    // (A - B) * C + D with A, B, D in {Cs (0), Cd (1), 0 (2)}.
    auto set = [&](VkBlendFactor s, VkBlendFactor d, VkBlendOp op)
    {
        ds.srcColor = s;
        ds.dstColor = d;
        ds.colorOp = op;
    };
    if (A == B)
    { // 0 * C + D
        if (D == 0) set(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD);
        else if (D == 1) set(VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD);
        else set(VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD);
        return;
    }
    const VkBlendFactor One = VK_BLEND_FACTOR_ONE, Zero = VK_BLEND_FACTOR_ZERO;
    auto approx = [&]() { count("blend exact only for C <= 1.0 (As or FIX <= 0x80)"); };
    // Exact for any C: the shader pre-multiplies Cs * C (mode 2) where the destination's weight is 0 or 1.
    if (A == 0 && B == 2 && D == 1) { ds.outMode = 2; return set(One, One, VK_BLEND_OP_ADD); }                 // Cs*C + Cd
    if (A == 0 && B == 2 && D == 2) { ds.outMode = 2; return set(One, Zero, VK_BLEND_OP_ADD); }                // Cs*C
    if (A == 2 && B == 0 && D == 1) { ds.outMode = 2; return set(One, One, VK_BLEND_OP_REVERSE_SUBTRACT); }    // Cd - Cs*C
    if (A == 2 && B == 0 && D == 0) { ds.outMode = 3; return set(One, Zero, VK_BLEND_OP_ADD); }                // Cs*(1-C)
    if (A == 2 && B == 1 && D == 1) return set(Zero, Cm, VK_BLEND_OP_ADD);                                       // Cd*(1-C): 0 above 1.0 too
    if (A == 1 && B == 2 && D == 2) { ds.mulDst = true; return set(Zero, Cf, VK_BLEND_OP_ADD); }               // Cd*C (two passes)
    // C above 1.0 would need a negative weight on one side: exact up to 0x80.
    if (A == 0 && B == 1 && D == 1) { approx(); ds.outMode = 2; return set(One, Cm, VK_BLEND_OP_ADD); }        // Cs*C + Cd*(1-C)
    if (A == 0 && B == 1 && D == 2) { approx(); ds.outMode = 2; return set(One, Cf, VK_BLEND_OP_SUBTRACT); }   // Cs*C - Cd*C
    if (A == 1 && B == 0 && D == 0) { approx(); ds.outMode = 3; return set(One, Cf, VK_BLEND_OP_ADD); }        // Cd*C + Cs*(1-C)
    if (A == 1 && B == 2 && D == 0) { approx(); return set(One, Cf, VK_BLEND_OP_ADD); }                         // Cs + Cd*C
    if (A == 1 && B == 0 && D == 2) { approx(); ds.outMode = 2; return set(One, Cf, VK_BLEND_OP_REVERSE_SUBTRACT); } // Cd*C - Cs*C
    if (A == 2 && B == 1 && D == 0) { approx(); return set(One, Cf, VK_BLEND_OP_SUBTRACT); }                    // Cs - Cd*C
    // Anything else (Cd * (1 + C), ...): the shader blends with Cd from a copy of the target (exact; the batch is
    // split where primitives overlap).
    if (detailStats())
    {
        char form[96];
        std::snprintf(form, sizeof(form), "blend in the shader: A%d B%d C%d D%d", A, B, C, D);
        count(std::string(form));
    }
    ds.blend = false;
    ds.outMode = 5;
    ds.push.dest[3] = A | (B << 2) | (D << 4);
}

void Renderer::submitSeries(const GSDrawState &st, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t per,
                  const GSPrimGeom *geometry, const PcVertex *preVerts)
{
    if (st.context.tex0.tbp0 == text::kAtlasTexture && st.prim.tme) // (the game's text: text/text_atlas.cpp)
        return textSeries(st, stateGen, vertices, count, geometry, preVerts);
    if (per == 2u && !modelSub && clearDepthHalvesSeries(st, vertices, count, geometry)) // (a clear's sprites: one clear)
        return;
    const int k = preVerts ? pcPrimVertexCount(st, per) : 0;
    const bool canRun = geometry && preVerts && k > 0 && !g_pcCountStats && !fxSetup && !g_pcEnv_PS2X_PC_NO_FASTPATH &&
                        g_pcPixel.first < 0 && tracePage() < 0;
    bool runOk = false;               // the previous primitive went into the batch on the fast state with these vertices
    uint32_t runFirst = 0, runLen = 0; // primitives taken as a run, vertices not yet in the batch
    auto flushRun = [&]
    {
        if (runLen != 0u)
        {
            const PcVertex *rv = preVerts + static_cast<size_t>(runFirst) * k;
            const size_t rn = static_cast<size_t>(runLen) * static_cast<size_t>(k);
            if (pairing)
            {
                if (!pairSame(rv, rn))
                    pairBroken = true;
                pairVerts.insert(pairVerts.end(), rv, rv + rn);
            }
            else
                batch.insert(batch.end(), rv, rv + rn);
            runLen = 0u;
        }
    };
    for (uint32_t i = 0; i < count; ++i)
    {
        // (an empty box: submitOne would return before anything but the counters)
        if (geometry && !g_pcCountStats && (geometry[i].box[2] <= geometry[i].box[0] || geometry[i].box[3] <= geometry[i].box[1]))
        {
            flushRun();
            continue;
        }
        if (runOk && appendToBatch(st, vertices + static_cast<size_t>(i) * per, per, geometry[i]))
        {
            if (runLen == 0u)
                runFirst = i;
            ++runLen;
            continue;
        }
        flushRun();
        submitOne(st, stateGen, vertices + static_cast<size_t>(i) * per, per, geometry ? geometry + i : nullptr,
                  preVerts ? preVerts + static_cast<size_t>(i) * k : nullptr, k);
        runOk = canRun && lastPrimAppended && fastValid && resolveEpoch == fastEpoch && !batch.empty() && fastDs.stencilDate == 0u &&
                !(fastDs.push.texMode[2] & kClutVertexFlag) && // (its vertices carry the CLUT position: submitOne)
                !(((fastDs.push.dest[0] != 0 || fastDs.push.misc[2] == 2.0f) && (fastDs.writeMask & 8u) != 0u) || fastDs.outMode == 5) &&
                fastDx == 0 && fastDy == 0 && (fastDepth ? depthScale(fastDepth->psm) : 16777216.0) == pcStateZScale(st) &&
                batchKey.color == fastColor && batchKey.depth == fastDepth;
    }
    flushRun();
}

// A strip's passes have one box: what its first pass found (nothing noted on the buffers' pages, the targets' pages
// loaded) stands for the next ones on the same buffers, while nothing was noted and nothing changed how a draw
// resolves (the loaded pages only grow meanwhile). False: the resolved pass does not stand for this box.
bool Renderer::stripCheckRes(ModelResolved &res, const GSContext &ctx, bool depthUsed, uint32_t fpsm, uint32_t zpsm, int bx0, int by0, int bx1, int by1)
{
    const uint64_t buffers = static_cast<uint64_t>(ctx.frame.fbp) | (static_cast<uint64_t>(ctx.frame.fbw) << 16) | (static_cast<uint64_t>(fpsm) << 24) |
                             (depthUsed ? (static_cast<uint64_t>(ctx.zbuf.zbp) << 32) | (static_cast<uint64_t>(zpsm) << 48) | (1ull << 56) : 0ull);
    StripCheck &sc = stripCheck;
    if (sc.ok && sc.box[0] == bx0 && sc.box[1] == by0 && sc.box[2] == bx1 && sc.box[3] == by1 && sc.color == res.color && sc.depth == res.depth && sc.dx == res.dx &&
        sc.dy == res.dy && sc.buffers == buffers && sc.epoch == resolveEpoch && sc.drop == namedDrop && sc.serial == namedSerial && res.epoch == resolveEpoch &&
        res.drop == namedDrop)
        return true;
    sc.ok = false;
    if (!namedLog.empty() && (rectTouches(namedLogPages, pageRectOf(ctx.frame.fbp, ctx.frame.fbw, fpsm, bx0, by0, bx1, by1)) ||
                              (depthUsed && rectTouches(namedLogPages, pageRectOf(ctx.zbuf.zbp, ctx.frame.fbw, zpsm, bx0, by0, bx1, by1)))))
        namedSettleLog("a draw onto its pages");
    bool ok = res.epoch == resolveEpoch && res.drop == namedDrop;
    if (ok)
    {
        sc.cr = pageRectOf(res.color->fbp, res.color->fbw, res.color->psm, bx0 + res.dx, by0 + res.dy, bx1 + res.dx, by1 + res.dy);
        ok = rectPagesIn(sc.cr, res.color->loadedPages);
    }
    if (ok && res.depth)
    {
        sc.zr = pageRectOf(res.depth->fbp, res.depth->fbw, res.depth->psm, bx0 + res.dx, by0 + res.dy, bx1 + res.dx, by1 + res.dy);
        ok = rectPagesIn(sc.zr, res.depth->loadedPages);
    }
    if (!ok)
        return false;
    sc.ok = true;
    sc.box[0] = bx0;
    sc.box[1] = by0;
    sc.box[2] = bx1;
    sc.box[3] = by1;
    sc.color = res.color;
    sc.depth = res.depth;
    sc.dx = res.dx;
    sc.dy = res.dy;
    sc.buffers = buffers;
    sc.epoch = resolveEpoch;
    sc.drop = namedDrop;
    sc.serial = namedSerial;
    return true;
}

// [legendia] A later strip of a model group as one instance of its material: the strip before it went into the batch
// as a base pass and its light pass, fused into one instance with a pair's record (modelPair), both from passes kept
// as resolved. While the batch stands as that strip left it, the next strip is the same but for its mesh, matrices
// and box: its instance is appended with that record, without the two passes going through submitOne. False: not
// taken, the two calls go the general way (which also makes the plan anew).
bool Renderer::stripPairAgain(size_t k)
{
    StripPair &p = stripPair;
    static const bool s_off = std::getenv("PS2X_PC_NO_STRIP_PAIR") != nullptr;
    if (!p.ok || p.callBase != k || k + 1u >= groupCalls.size() || s_off || !modelValid || detailStats() || g_pcPixel.first >= 0 || tracePage() >= 0)
        return false;
    const GroupCall &cb = groupCalls[k], &cl = groupCalls[k + 1u];
    ModelResolved *const rb = cb.res, *const rl = cl.res;
    if (!rb || !rl || rb != p.base || rl != p.light || rb->key != cb.resKey || rl->key != cl.resKey || rb->key != p.baseKey || rl->key != p.lightKey || !rb->valid ||
        !rl->valid || rb->epoch != resolveEpoch || rl->epoch != resolveEpoch || rb->drop != namedDrop || rl->drop != namedDrop || rb->named != cb.named ||
        rl->named != cl.named || (cb.passAndFog & 0xFFFFu) != p.basePassAndFog || (cl.passAndFog & 0xFFFFu) != p.lightPassAndFog)
        return false;
    if (!batchModel || pairing || batch.size() != p.batchSize || batchRanges.size() != p.ranges || batchRecs.size() != p.recs || batchKey.stateHash != p.hPair ||
        sealMix != p.sealMix || !failBoxes.empty() || batchKey.color != rb->color || batchKey.depth != rb->depth || batchKey.dx != rb->dx || batchKey.dy != rb->dy ||
        rl->color != rb->color || rl->depth != rb->depth || rl->dx != rb->dx || rl->dy != rb->dy || !rb->depth)
        return false;
    const GSDrawState &st = cb.state;
    const GSContext &ctx = st.context;
    GSPrimGeom g{};
    if (!modelBox(st, g))
    {
        count("model draws outside the scissor", 2);
        return true;
    }
    const uint8_t aMin = modelExt.aMin, aMax = modelExt.aMax;
    if ((aMax < 0x80u ? 0 : aMin >= 0x80u ? 1 : 2) != p.baseClass || !pairBasePassesFor(aMin))
        return false;
    const int bx0 = g.box[0], by0 = g.box[1], bx1 = g.box[2], by1 = g.box[3];
    const uint64_t test = ctx.test;
    const bool depthUsed = ((test >> 16) & 1u) != 0u && !(static_cast<int>((test >> 17) & 3u) == 1 && ctx.zbuf.zmask);
    if (!stripCheckRes(*rb, ctx, depthUsed, ctx.frame.psm, ctx.zbuf.psm | 0x30u, bx0, by0, bx1, by1))
        return false;
    Target *const color = rb->color, *const depth = rb->depth;
    const int32_t dx = rb->dx, dy = rb->dy;
    if (rb->named)
        namedUse(*rb->named);
    if (rl->named)
        namedUse(*rl->named);
    if (rb->named || rl->named)
    {
        texCacheValid = false; // (the GS's texture cache holds another texture now)
        count("named textures: draws", (rb->named ? 1u : 0u) + (rl->named ? 1u : 0u));
    }
    const bool boxOver = bx0 < batchBox[2] && bx1 > batchBox[0] && by0 < batchBox[3] && by1 > batchBox[1];
    batchApart = batchApart && !boxOver;
    batchBox[0] = std::min(batchBox[0], bx0);
    batchBox[1] = std::min(batchBox[1], by0);
    batchBox[2] = std::max(batchBox[2], bx1);
    batchBox[3] = std::max(batchBox[3], by1);
    if (modelRecord == ~0u)
        modelPutRows();
    ModelInst mi{};
    mi.meshBase = modelHdr.slot * model::kSlotWords;
    mi.rowBase = modelRecord;
    mi.bits = modelHdr.n | (static_cast<uint32_t>(modelHdr.variant) << 5) | ((cb.passAndFog & 0xFFu) << 8) | (st.prim.iip ? 0u : 0x400u) | (st.prim.tme ? 0x800u : 0u) |
              (scale << 12) | (((cb.passAndFog >> 8) & 0xFFu) << 16) | ((modelHdr.vi1 & 0x8000u) ? 0x2000000u : 0u) |
              ((modelHdr.flags & model::kHdrLit) ? 0x4000000u : 0u) | ((modelHdr.flags & model::kHdrBackFaces) ? 0x8000000u : 0u) | 0x1000000u |
              ((cl.passAndFog & 0xFFu) << 28);
    mi.xyoffset = (ctx.xyoffset.ofx & 0xFFFFu) | ((ctx.xyoffset.ofy & 0xFFFFu) << 16);
    mi.target = (static_cast<uint32_t>(dx) & 0xFFFFu) | ((static_cast<uint32_t>(dy) & 0xFFFFu) << 16);
    mi.rangeX = static_cast<uint32_t>(modelExt.minX) | (static_cast<uint32_t>(modelExt.maxX) << 16);
    mi.rangeY = static_cast<uint32_t>(modelExt.minY) | (static_cast<uint32_t>(modelExt.maxY) << 16);
    mi.zinv = static_cast<float>(1.0 / depthScale(depth->psm));
    PcVertex pv;
    std::memcpy(&pv, &mi, sizeof(mi));
    batchRanges.emplace_back(static_cast<uint32_t>(batch.size()), p.rec);
    batch.push_back(pv);
    batchRecs[p.rec].pairHoles = batchRecs[p.rec].pairHoles || !pairBasePassesFor(aMin, true);
    noteBatchRead(rb->texPages, rb->ds.push.tex0[3]);
    noteBatchRead(rl->texPages, rl->ds.push.tex0[3]);
    // The pages written, as submitOne marks them (the base pass': the light pass writes inside them).
    if (!(markEpoch == gpuMarkEpoch && markColorId == color->id && rectInside(stripCheck.cr, markColorRect)))
    {
        addRectPages(color->gpuPages, stripCheck.cr);
        addRectPages(feedbackStale, stripCheck.cr);
        noteGpuRect(stripCheck.cr);
        markColorRect = stripCheck.cr;
        markColorId = color->id;
        markDepthId = 0;
        markEpoch = gpuMarkEpoch;
    }
    if (p.depthWrite && !(markEpoch == gpuMarkEpoch && markDepthId == depth->id && rectInside(stripCheck.zr, markDepthRect)))
    {
        addRectPages(depth->gpuPages, stripCheck.zr);
        noteGpuRect(stripCheck.zr);
        markDepthRect = stripCheck.zr;
        markDepthId = depth->id;
    }
    modelPairAt = recFreshAt = ~0u;
    modelBaseAMin = aMin;
    fastValid = false;
    lastPrimAppended = false;
    lastPrimMsb = p.lightMsb;
    p.batchSize = batch.size();
    p.ranges = batchRanges.size();
    count("model groups: draws on a resolved pass", 2);
    count("model draws", 2);
    count("primitives", 2);
    count("triangles");
    count("draw records: states joined to a batch");
    count("pairs: fused as a record");
    count("model pairs");
    count("model strips appended as one instance of a pair");
    return true;
}

// [legendia] A model group's first strip as one instance of its material's pair: the strip's base pass is held
// (heldFirst), this is its light pass, and both are kept passes that were a pair in a picture before (FirstPair).
// The pair's record is found in the batch or made from the kept states, and the instance appended; neither pass
// goes through submitOne. Asked of the batch what submitOne asks before a state joins it as a record and before a
// light pass becomes its base pass' pair. False: not taken (the caller draws both the general way).
bool Renderer::firstPairTake(const GSDrawState &lightSt, uint32_t lightPassAndFog, ModelResolved *rl, NamedTex *lightNt)
{
    const HeldFirst &hf = heldFirst;
    if (firstPairs.empty() || !modelValid || !modelStrip)
        return false;
    const FirstPair &fp = firstPairs[hf.plan];
    ModelResolved *const rb = hf.slot;
    if (!fp.valid || !rb || !rl || fp.base != rb || fp.light != rl || rb->key != fp.baseKey || rl->key != fp.lightKey || rb->key != hf.key || !rb->valid || !rl->valid ||
        rb->epoch != resolveEpoch || rl->epoch != resolveEpoch || rb->drop != namedDrop || rl->drop != namedDrop || fp.epoch != resolveEpoch || fp.drop != namedDrop ||
        rb->named != hf.nt || rl->named != lightNt || (hf.passAndFog & 0xFFFFu) != fp.basePassAndFog || (lightPassAndFog & 0xFFFFu) != fp.lightPassAndFog)
        return false;
    const GSDrawState &st = hf.st;
    const GSContext &ctx = st.context;
    if (std::memcmp(&fp.scissor, &ctx.scissor, sizeof(ctx.scissor)) != 0 || std::memcmp(&fp.xyoffset, &ctx.xyoffset, sizeof(ctx.xyoffset)) != 0 ||
        std::memcmp(&fp.scissor, &lightSt.context.scissor, sizeof(ctx.scissor)) != 0 || std::memcmp(&fp.xyoffset, &lightSt.context.xyoffset, sizeof(ctx.xyoffset)) != 0)
        return false;
    const uint32_t lightPass = lightPassAndFog & 0xFFu;
    const uint32_t lightA = modelRows[(lightPass == model::kPassXyz ? model::kRowConst : model::kRowBlock + 1u) * 4u + 3u] & 0xFFu;
    if (lightA != fp.lightA)
        return false;
    if (!batchModel || pairing || batch.empty() || batchRecs.empty() || batchRecs.size() + 2u > 4096u || !failBoxes.empty() || batchKey.color != rb->color ||
        batchKey.depth != rb->depth || batchKey.dx != rb->dx || batchKey.dy != rb->dy || rl->color != rb->color || rl->depth != rb->depth || rl->dx != rb->dx ||
        rl->dy != rb->dy || !rb->depth || !(recCompatible(batchState, fp.baseDs) || recCompatible(batchState, fp.baseDs, fp.runsOk)))
        return false;
    GSPrimGeom g{};
    if (!modelBox(st, g))
    {
        count("model draws outside the scissor", 2);
        return true;
    }
    const uint8_t aMin = modelExt.aMin, aMax = modelExt.aMax;
    if ((aMax < 0x80u ? 0 : aMin >= 0x80u ? 1 : 2) != fp.cls || !pairBasePassesFor(fp.baseDs, aMin))
        return false;
    const int bx0 = g.box[0], by0 = g.box[1], bx1 = g.box[2], by1 = g.box[3];
    const uint64_t test = ctx.test;
    const bool depthUsed = ((test >> 16) & 1u) != 0u && !(static_cast<int>((test >> 17) & 3u) == 1 && ctx.zbuf.zmask);
    if (!stripCheckRes(*rb, ctx, depthUsed, ctx.frame.psm, ctx.zbuf.psm | 0x30u, bx0, by0, bx1, by1))
        return false;
    Target *const color = rb->color, *const depth = rb->depth;
    const int32_t dx = rb->dx, dy = rb->dy;
    // The pair's record: one the batch has (a group before this one with the same material), or the base state's
    // record with the pair put in, as modelPair makes it.
    const uint64_t hBase = fp.hBase ^ sealMix, hLight = fp.hLight ^ sealMix, hPair = hBase ^ 0xC2B2AE3D27D4EB4Full;
    uint32_t idx = ~0u;
    for (size_t k = batchRecs.size(), back = 0; k-- > 0 && back < 16u; ++back)
        if (batchRecs[k].paired && batchRecs[k].hash == hPair && batchRecs[k].pairHash == hLight && batchRecs[k].version == kNoVersion)
        {
            idx = static_cast<uint32_t>(k);
            break;
        }
    if (idx == ~0u)
    {
        idx = static_cast<uint32_t>(batchRecs.size());
        BatchRec &r = batchRecs.emplace_back();
        r.ds = fp.baseDs;
        r.hash = hPair;
        r.paired = true;
        r.pair = fp.lightDs;
        r.pairHash = hLight;
    }
    if (rb->named)
        namedUse(*rb->named);
    if (rl->named)
        namedUse(*rl->named);
    texCacheValid = false; // (the GS's texture cache holds another texture now)
    count("named textures: draws", (rb->named ? 1u : 0u) + (rl->named ? 1u : 0u));
    const bool boxOver = bx0 < batchBox[2] && bx1 > batchBox[0] && by0 < batchBox[3] && by1 > batchBox[1];
    batchApart = batchApart && !boxOver;
    batchBox[0] = std::min(batchBox[0], bx0);
    batchBox[1] = std::min(batchBox[1], by0);
    batchBox[2] = std::max(batchBox[2], bx1);
    batchBox[3] = std::max(batchBox[3], by1);
    if (modelRecord == ~0u)
        modelPutRows();
    ModelInst mi{};
    mi.meshBase = modelHdr.slot * model::kSlotWords;
    mi.rowBase = modelRecord;
    mi.bits = modelHdr.n | (static_cast<uint32_t>(modelHdr.variant) << 5) | ((hf.passAndFog & 0xFFu) << 8) | (st.prim.iip ? 0u : 0x400u) | (st.prim.tme ? 0x800u : 0u) |
              (scale << 12) | (((hf.passAndFog >> 8) & 0xFFu) << 16) | ((modelHdr.vi1 & 0x8000u) ? 0x2000000u : 0u) |
              ((modelHdr.flags & model::kHdrLit) ? 0x4000000u : 0u) | ((modelHdr.flags & model::kHdrBackFaces) ? 0x8000000u : 0u) | 0x1000000u | (lightPass << 28);
    mi.xyoffset = (ctx.xyoffset.ofx & 0xFFFFu) | ((ctx.xyoffset.ofy & 0xFFFFu) << 16);
    mi.target = (static_cast<uint32_t>(dx) & 0xFFFFu) | ((static_cast<uint32_t>(dy) & 0xFFFFu) << 16);
    mi.rangeX = static_cast<uint32_t>(modelExt.minX) | (static_cast<uint32_t>(modelExt.maxX) << 16);
    mi.rangeY = static_cast<uint32_t>(modelExt.minY) | (static_cast<uint32_t>(modelExt.maxY) << 16);
    mi.zinv = static_cast<float>(1.0 / depthScale(depth->psm));
    PcVertex pv;
    std::memcpy(&pv, &mi, sizeof(mi));
    batchRanges.emplace_back(static_cast<uint32_t>(batch.size()), idx);
    batch.push_back(pv);
    batchRecs[idx].pairHoles = batchRecs[idx].pairHoles || !pairBasePassesFor(fp.baseDs, aMin, true);
    batchKey.stateHash = hPair;
    batchState = fp.baseDs;
    noteBatchRead(rb->texPages, rb->ds.push.tex0[3]);
    noteBatchRead(rl->texPages, rl->ds.push.tex0[3]);
    if (!(markEpoch == gpuMarkEpoch && markColorId == color->id && rectInside(stripCheck.cr, markColorRect)))
    {
        addRectPages(color->gpuPages, stripCheck.cr);
        addRectPages(feedbackStale, stripCheck.cr);
        noteGpuRect(stripCheck.cr);
        markColorRect = stripCheck.cr;
        markColorId = color->id;
        markDepthId = 0;
        markEpoch = gpuMarkEpoch;
    }
    if (fp.depthWrite && !(markEpoch == gpuMarkEpoch && markDepthId == depth->id && rectInside(stripCheck.zr, markDepthRect)))
    {
        addRectPages(depth->gpuPages, stripCheck.zr);
        noteGpuRect(stripCheck.zr);
        markDepthRect = stripCheck.zr;
        markDepthId = depth->id;
    }
    modelPairAt = recFreshAt = ~0u;
    modelBaseAMin = aMin;
    fastValid = false;
    lastPrimAppended = false;
    lastPrimMsb = fp.lightMsb;
    failBoxesPrior = failBoxes.size();
    firstBase.set = false;
    // (stripPairAgain: the plan for the group's other strips, as submitOne leaves it)
    StripPair &p = stripPair;
    p.ok = hf.call != ~size_t(0);
    p.baseSet = false;
    p.depthWrite = fp.depthWrite;
    p.base = rb;
    p.light = rl;
    p.baseKey = rb->key;
    p.lightKey = rl->key;
    p.hPair = hPair;
    p.sealMix = sealMix;
    p.callBase = hf.call;
    p.basePos = batch.size() - 1u;
    p.batchSize = batch.size();
    p.ranges = batchRanges.size();
    p.recs = batchRecs.size();
    p.rec = idx;
    p.basePassAndFog = fp.basePassAndFog;
    p.lightPassAndFog = fp.lightPassAndFog;
    p.baseClass = fp.cls;
    p.lightMsb = fp.lightMsb;
    p.scissor = fp.scissor;
    p.xyoffset = fp.xyoffset;
    count("model groups: draws on a resolved pass", 2);
    count("model draws", 2);
    count("primitives", 2);
    count("triangles");
    count("draw records: states joined to a batch");
    count("pairs: fused as a record");
    count("model pairs");
    count("model first strips appended as one instance of their material");
    return true;
}

void Renderer::submitOne(const GSDrawState &st, uint64_t stateGen, const GSVertex *bv, int bn, const GSPrimGeom *geometry,
               const PcVertex *preVerts, int preCount)
{
    if (!modelSub && (bn == 2 || bn == 3) && st.prim.tme && st.context.tex0.psm == 0x13u && letterboxMode() != Letterbox::Stretch)
    {
        GSVertex fill[3];
        if (letterboxPicture(st, bv, bn, fill))
        {
            submitOne(st, stateGen, fill, bn);
            lastPrimAppended = false; // (the series' next primitive through here too, not as a run on the decode thread's vertices)
            return;
        }
    }
    lastPrimAppended = false;
    if (!vram || bn == 0)
        return;
    const GSContext &ctx = st.context;
    const uint64_t test = ctx.test;
    const bool ate = (test & 1u) != 0u;
    const int atst = static_cast<int>((test >> 1) & 7u);
    const int aref = static_cast<int>((test >> 4) & 0xFFu);
    const int afail = static_cast<int>((test >> 12) & 3u);
    const bool date = ((test >> 14) & 1u) != 0u;
    const bool zte = ((test >> 16) & 1u) != 0u;
    const int ztst = static_cast<int>((test >> 17) & 3u);
    if (ate && atst == 0 && afail == 0)
        return; // never passes, keeps nothing
    if (date)
        count("DATE draws");
    if (st.pabe)
        count("PABE ignored");
    if (st.dthe & 1u)
        count("dithering ignored");
    // [legendia] COLCLAMP wrap changes only blended results (the blend's sum before the clamp).
    if ((st.colclamp & 1u) == 0u && st.prim.abe)
        count("COLCLAMP wrap ignored");

    // Vertices in window coordinates (+0.5: the GS samples at integer coordinates, Vulkan at pixel centres).
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    std::array<GSVertex, 3> v{};
    for (int i = 0; bv && i < bn; ++i)
        v[i] = bv[i];
    const int n = bn;
    if (!st.prim.iip)
        for (int i = 0; i < n - 1; ++i)
        {
            v[i].r = v[n - 1].r;
            v[i].g = v[n - 1].g;
            v[i].b = v[n - 1].b;
            v[i].a = v[n - 1].a;
        }

    // Scissor (inclusive), the pixels the primitive can cover and the texels it reads (pcPrimGeometry).
    const int sx0 = ctx.scissor.x0, sy0 = ctx.scissor.y0, sx1 = ctx.scissor.x1 + 1, sy1 = ctx.scissor.y1 + 1;
    GSPrimGeom own;
    if (!geometry)
    {
        pcPrimGeometry(st, bv, n, scale, own);
        geometry = &own;
    }
    const int bx0 = geometry->box[0], by0 = geometry->box[1], bx1 = geometry->box[2], by1 = geometry->box[3];
    if (bx1 <= bx0 || by1 <= by0)
        return;
    // Debug: PS2X_PC_PIXEL=x,y prints the state of primitives whose bounds cover that window pixel.
    const std::pair<int, int> &s_pixel = g_pcPixel;
    if (s_pixel.first >= 0 && s_pixel.first >= bx0 && s_pixel.first < bx1 && s_pixel.second >= by0 && s_pixel.second < by1 &&
        (g_pcPixelScan < 0 || static_cast<long long>(thashScan + 1u) == g_pcPixelScan))
    {
        const GSTex0Reg &t = ctx.tex0;
        std::fprintf(stdout, "[pcpixel] prim=%d iip=%d tme=%d fst=%d abe=%d fge=%d fbp=%u tbp=%u tbw=%u psm=%u tw=%u th=%u tcc=%u tfx=%u cbp=%u csa=%u lin=%d tex1=%llx clamp=%llx alpha=%llx test=%llx fba=%llx fbmsk=%08x zbuf=%u/%u/%d\n",
                     static_cast<int>(st.prim.type), st.prim.iip, st.prim.tme, st.prim.fst, st.prim.abe, st.prim.fge, ctx.frame.fbp, t.tbp0, t.tbw, t.psm,
                     t.tw, t.th, t.tcc, t.tfx, t.cbp, t.csa, st.linearFilter, static_cast<unsigned long long>(ctx.tex1),
                     static_cast<unsigned long long>(ctx.clamp), static_cast<unsigned long long>(ctx.alpha), static_cast<unsigned long long>(test),
                     static_cast<unsigned long long>(ctx.fba), ctx.frame.fbmsk, ctx.zbuf.zbp, ctx.zbuf.psm, ctx.zbuf.zmask);
        if (st.prim.tme && (t.psm == GS_PSM_T4 || t.psm == GS_PSM_T8) && clutGpuSlot >= 0)
        {
            uint32_t e[256];
            readRing(static_cast<uint32_t>(clutGpuSlot), e);
            std::fprintf(stdout, "[pcpixel]   clut slot %d: %08x %08x %08x %08x %08x %08x %08x %08x\n", clutGpuSlot, e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]);
        }
        for (int i = 0; i < n; ++i)
            std::fprintf(stdout, "[pcpixel]   v%d xy=%.2f,%.2f z=%.0f rgba=%02x%02x%02x%02x stq=%g,%g,%g uv=%u,%u fog=%u\n", i, v[i].x - ofx, v[i].y - ofy, v[i].z,
                         v[i].r, v[i].g, v[i].b, v[i].a, v[i].s, v[i].t, v[i].q, v[i].u, v[i].v, v[i].fog);
    }
    if (!modelSub && n == 2 && zte && ztst == 1 && !st.prim.tme && ctx.zbuf.zbp == ctx.frame.fbp + ctx.frame.fbw * 7u &&
        clearDepthHalves(st, v[1], bx0, by0, bx1, by1))
        return;
    const uint32_t fpsm = ctx.frame.psm;
    const bool depthUsed = zte && !(ztst == 1 && ctx.zbuf.zmask);
    const uint32_t zpsm = ctx.zbuf.psm | 0x30u;
    const bool isModel = modelSub != nullptr; // [legendia] a model block's pass: an instance goes into the batch

    if (date && detailStats()) // (debug: who draws with the destination alpha test)
    {
        char what[160];
        std::snprintf(what, sizeof(what), "DATE draws: %s pass %d, frame %u mask %08x, tex %u psm %x tme %d abe %d, test %llx alpha %llx", isModel ? "model" : "other",
                      isModel ? static_cast<int>(modelSub->pass) : -1, ctx.frame.fbp, ctx.frame.fbmsk, ctx.tex0.tbp0, ctx.tex0.psm, st.prim.tme ? 1 : 0, st.prim.abe ? 1 : 0,
                      static_cast<unsigned long long>(test), static_cast<unsigned long long>(ctx.alpha));
        count(std::string(what));
    }
    // [legendia] A model group's pass that its first strip resolved (model/model_render.cpp ModelResolved): the
    // material's draw state, targets and hash as they stand, while nothing changed how a draw resolves. What the fast
    // path below asks of a state (the epoch, the drop count, the draw's pages loaded) is asked of it; nothing is looked
    // up, hashed or copied.
    ModelResolved *res = resUse;
    if (res && !stripCheckRes(*res, ctx, depthUsed, fpsm, zpsm, bx0, by0, bx1, by1))
    {
        res = nullptr;
        count("model groups: a resolved pass not taken (resolved anew)");
    }
    DrawState &ds = res ? res->ds : submitDs;
    Target *color = nullptr, *depth = nullptr;
    int32_t dx = 0, dy = 0;
    uint64_t h = 0;
    PageSet colorLoad, depthLoad; // the slow path's page loads, with the draw's batch (claimLoad)
    bool fast = false;
    if (res)
    {
        if (res->named)
        {
            namedUse(*res->named);
            texCacheValid = false; // (the GS's texture cache holds another texture now)
            count("named textures: draws");
        }
        ds.alphaMsb = res->alphaMsb;
        ds.stencilDate = res->stencilDate;
        ds.push.dest[0] = res->dest0;
        color = res->color;
        depth = res->depth;
        dx = res->dx;
        dy = res->dy;
        h = res->hash;
        count("model groups: draws on a resolved pass");
    }
    else
    { // (to the end of the fast and the slow path: not indented)
    texBoxValid = st.prim.tme && !fxSetup && (geometry->flags & GSPrimGeom::kTexBox) != 0u;
    if (texBoxValid)
        for (int k = 0; k < 4; ++k)
            texBox[k] = geometry->texBox[k];
    texExactValid = texBoxValid && (geometry->flags & GSPrimGeom::kTexExact) != 0u;
    if (texExactValid)
        for (int k = 0; k < 4; ++k)
            texExact[k] = geometry->texExact[k];
    // [legendia] The texture by its name (textures/named.cpp): then the draw needs nothing from the GS memory or the
    // palette buffer, and what was noted for them waits on. Any other textured draw, and one onto pages it writes,
    // has it carried out first.
    NamedTex *nt = nullptr;
    const NamedTex *checked = nullptr;
    uint64_t ntKey = 0;
    if (textDraw || (!namedSkip && namedOn()))
    {
        if (namedForce)
            nt = namedForce;
        else if (st.prim.tme && !fxSetup)
            nt = namedFind(st, stateGen, ntKey);
        if (nt && !textDraw && namedCheck()) // (debug: resolved the other way, and compared below)
        {
            checked = nt;
            nt = nullptr;
            namedSettleLog("a check");
        }
        if (!namedLog.empty())
        {
            // (A texture without a palette reads only its own pages, the ones bindTexture takes: when nothing noted
            // lies on them, what was noted waits on. The effects' draws read the picture and their buffers this way,
            // several times a picture, between the models' transfers.)
            bool reads = (st.prim.tme || fxSetup) && !nt;
            if (fxSetup && fxSetup->readsChecked) // (fxDrawPages has asked for the pages the pass reads)
                reads = false;
            if (reads && !fxSetup && ctx.tex0.psm != GS_PSM_T8 && ctx.tex0.psm != GS_PSM_T8H && ctx.tex0.psm != GS_PSM_T4 && ctx.tex0.psm != GS_PSM_T4HL && ctx.tex0.psm != GS_PSM_T4HH && (ctx.tex0.tbp0 & 31u) == 0u && !g_pcEnv_PS2X_PC_NAMED_SETTLE_ALL)
            {
                const GSTex0Reg &tx = ctx.tex0;
                const std::array<int, 4> reach = texBoxValid ? std::array<int, 4>{texBox[0], texBox[1], texBox[2], texBox[3]} : texReach(st);
                if (!rectTouches(namedLogPages, pageRectOf(tx.tbp0 >> 5, tx.tbw, tx.psm, reach[0], reach[1], reach[2], reach[3])))
                {
                    reads = false;
                    count("named textures: a draw's texture read beside what was noted");
                }
            }
            if (reads)
                namedSettleLog(!ntKey ? (isModel ? "a model's texture without a name" : "a draw's texture without a name")
                                      : isModel ? "a model's texture without an image" : "a draw's texture without an image");
            else if (rectTouches(namedLogPages, pageRectOf(ctx.frame.fbp, ctx.frame.fbw, fpsm, bx0, by0, bx1, by1)) ||
                     (depthUsed && rectTouches(namedLogPages, pageRectOf(ctx.zbuf.zbp, ctx.frame.fbw, zpsm, bx0, by0, bx1, by1))))
                namedSettleLog("a draw onto its pages");
        }
        if (nt)
        {
            namedUse(*nt);
            texCacheValid = false; // (the GS's texture cache holds another texture now)
            count("named textures: draws");
        }
        else if (st.prim.tme)
            count(isModel ? "named textures: model draws the other way" : "named textures: other draws the other way");
    }
    const bool learn = checked || (ntKey != 0u && !nt && namedWants(ntKey));
    // The fast path: the same GS state as the previous primitive and nothing in between that changes how it
    // resolves (no target, VRAM, CLUT or texture-cache change: resolveEpoch): its draw state and targets again,
    // when this primitive's pages are among the ones already resolved and loaded.
    // [legendia] The signature depends on the GS state and the CLUT slot only: the frontend's state generation
    // (and the same CLUT slot and format) means the same signature as the previous primitive.
    uint64_t sig;
    const uint64_t clutSnapNow = clutSnapActive ? clutSnapSerial : 0u;
    if (nt)
        sig = namedSignature(st, stateGen, *nt);
    else if (stateGen != 0u && stateGen == sigStateGen && clutGpuSlot == sigClutSlot && clut16 == sigClut16 && clutSnapNow == sigClutSnap)
        sig = lastSig;
    else
    {
        sig = stateSignature(st);
        lastSig = sig;
        sigStateGen = stateGen;
        sigClutSlot = clutGpuSlot;
        sigClut16 = clut16;
        sigClutSnap = clutSnapNow;
    }
    // The texture's pages (as a rectangle; the set only when it is not within the ones the fast path resolved).
    PageRect texRect;
    if (st.prim.tme && !fxSetup && !nt)
    {
        const GSTex0Reg &tx = ctx.tex0;
        texRect = texBoxValid ? pageRectOf(tx.tbp0 >> 5, tx.tbw, tx.psm, texBox[0], texBox[1], texBox[2], texBox[3])
                              : pageRectOf(tx.tbp0 >> 5, tx.tbw, tx.psm, 0, 0, 1 << std::min<int>(tx.tw, 10), 1 << std::min<int>(tx.th, 10));
    }
    const bool s_noFast = g_pcEnv_PS2X_PC_NO_FASTPATH; // debug
    fast = !s_noFast && !learn && fastValid && !fxSetup && (nt != nullptr) == fastDs.named && sig == fastSig && resolveEpoch == fastEpoch && fastModel == isModel &&
                (texRect.empty() || rectInside(texRect, fastTexRect) || rectPagesIn(texRect, fastTexPages));
    // [legendia] Not the previous primitive's state: one of the states resolved since the last change (the table,
    // fast_path_state.h FastEntry) becomes the fast path's state.
    const bool s_noTable = g_pcEnv_PS2X_PC_NO_FAST_TABLE; // debug: only the previous primitive's state
    if (!fast && !learn && (nt || fastTableLive) && !s_noFast && !fxSetup)
    {
        const size_t at = (sig * 0x9E3779B97F4A7C15ull) >> 56;
        const FastEntry &e = nt ? namedStates[at] : fastTable[at >> 4];
        if (e.valid && (!nt || namedStatesAt[at] == namedDrop) && e.sig == sig && e.epoch == resolveEpoch && e.model == isModel &&
            (texRect.empty() || rectInside(texRect, e.texRect) || rectPagesIn(texRect, e.texPages)))
        {
            fastValid = true;
            fastModel = e.model;
            fastSig = sig;
            fastEpoch = e.epoch;
            fastHash = e.hash;
            fastTexKey = e.texKey;
            fastTexPages = e.texPages;
            fastTexRect = e.texRect;
            fastColorRect = e.colorRect;
            fastDepthRect = e.depthRect;
            fastDs = e.ds;
            fastColor = e.color;
            fastDepth = e.depth;
            fastDx = e.dx;
            fastDy = e.dy;
            fastTableOk = true;
            submitDsFromFast = false;
            fast = true;
            count("fast path: states taken from the table");
        }
    }
    // A state the table may hold stays through a TEXFLUSH and a CLUT load that resolved it again before: the GS's
    // texture cache gets here what bindTexture would have given it (its texture, the pages read). A write-back in
    // it (a target drew on the pages since) advances resolveEpoch, and the draw resolves again.
    if (fast && fastTableOk && st.prim.tme && !nt && !(texCacheValid && texCacheKey == fastTexKey && rectPagesIn(texRect, texCachePages)))
    {
        texCacheTouch(fastTexKey, pagesOfRect(texRect));
        fast = resolveEpoch == fastEpoch;
    }
    if (fast)
    {
        // The draw's pages of each target loaded: within the pages the fast path's first primitive loaded, else
        // checked page by page (the loaded pages only grow while resolveEpoch stays).
        const PageRect cr = pageRectOf(fastColor->fbp, fastColor->fbw, fastColor->psm, bx0 + fastDx, by0 + fastDy, bx1 + fastDx, by1 + fastDy);
        fast = rectInside(cr, fastColorRect) || rectPagesIn(cr, fastColor->loadedPages);
        if (fast && fastDepth)
        {
            const PageRect zr = pageRectOf(fastDepth->fbp, fastDepth->fbw, fastDepth->psm, bx0 + fastDx, by0 + fastDy, bx1 + fastDx, by1 + fastDy);
            fast = rectInside(zr, fastDepthRect) || rectPagesIn(zr, fastDepth->loadedPages);
        }
    }
    if (!fast && submitFastOnly && !nt) // (groupRepeat: the state has to be resolved anew, with its own CLUT loaded first)
    {
        submitMissed = true;
        return;
    }
    if (fast)
    {
        if (submitDsFromFast)
        {
            ds.alphaMsb = fastDs.alphaMsb;
            ds.stencilDate = fastDs.stencilDate;
            ds.push.dest[0] = fastDs.push.dest[0];
        }
        else
        {
            ds = fastDs;
            submitDsFromFast = true;
        }
        color = fastColor;
        depth = fastDepth;
        dx = fastDx;
        dy = fastDy;
        h = fastHash;
        count("primitives on the fast path");
    }
    else
    {
    ds = DrawState{}; // [legendia] the slow path builds the state from nothing (submitDs is kept between calls)
    submitDsFromFast = false;
    // Textures resolve before the target (a texture write-back must not see this draw's target half set up).
    if (st.prim.tme && !fxSetup)
    {
        if (nt)
            namedBind(ds, *nt);
        else
            bindTexture(st, ds, nullptr);
        const GSTex0Reg &tex = ctx.tex0;
        ds.push.texInfo[0] = static_cast<int32_t>(1u << std::min<uint32_t>(tex.tw, 10u));
        ds.push.texInfo[1] = static_cast<int32_t>(1u << std::min<uint32_t>(tex.th, 10u));
        ds.push.texInfo[2] = static_cast<int32_t>(st.texa.ta0 | (static_cast<uint32_t>(st.texa.ta1) << 8) | (st.texa.aem ? 0x10000u : 0u) |
                                                  (clut16 ? 0x20000u : 0u));
        if (nt)
            ds.push.texInfo[2] = nt->info;
        ds.push.tex0[0] = static_cast<int32_t>(tex.tbp0);
        ds.push.tex0[1] = static_cast<int32_t>(tex.tbw);
        ds.push.tex0[2] = static_cast<int32_t>(tex.psm);
        const uint64_t clamp = ctx.clamp;
        ds.push.texMode[0] = static_cast<int32_t>(clamp & 3u);
        ds.push.texMode[1] = static_cast<int32_t>((clamp >> 2) & 3u);
        ds.push.texRegion[0] = static_cast<int32_t>((clamp >> 4) & 0x3FFu);
        ds.push.texRegion[1] = static_cast<int32_t>((clamp >> 14) & 0x3FFu);
        ds.push.texRegion[2] = static_cast<int32_t>((clamp >> 24) & 0x3FFu);
        ds.push.texRegion[3] = static_cast<int32_t>((clamp >> 34) & 0x3FFu);
        ds.push.texMode[3] = tex.tfx | static_cast<int32_t>(scale << 8);
        ds.push.alphaTest[3] = tex.tcc;
        if (((ctx.tex1 >> 2) & 7u) != 0u)
            count("mipmapping ignored (level 0 only)");
    }
    ds.push.texMode[2] = (st.prim.tme ? 1 : 0) | (st.prim.fst ? 2 : 0) | (st.prim.tme && st.linearFilter ? 4 : 0) | (st.prim.fge ? 8 : 0) |
                         (ds.texture && !ds.replaced && !(ds.texFlags & kTexMapFlag) ? 16 : 0) | ds.texFlags;
    if (texFoldAlpha && (ds.push.texMode[2] & 16) != 0) // [legendia] the battles' shadow strip (runShadowCast)
        ds.push.texMode[2] |= kTexFoldAlphaFlag;
    ds.push.texMode[3] = (ds.push.texMode[3] & 255) | static_cast<int32_t>(scale << 8); // untextured too (gColor)
    if (n == 3 && scale > 1u)
    {
        // A triangle at a higher scale: the shader evaluates S/T/Q, colour and fog only at points inside the GS's
        // triangle (pc_draw.frag, attrInside), 1024 when it is rasterized with the triangle cover shift (below),
        // 2048 when centred. Debug: PS2X_PC_NO_ATTR_CLAMP=1 leaves them extrapolated past the edges.
        const bool s_noTriCoverAttr = g_pcEnv_PS2X_PC_NO_TRICOVER;
        const bool s_noAttrClamp = g_pcEnv_PS2X_PC_NO_ATTR_CLAMP;
        if (!s_noAttrClamp)
            ds.push.texMode[2] |= s_noTriCoverAttr ? 2048 : 1024;
    }
    if (fxSetup)
    {
        // A native effect: the shader computes the colour (fxEval) and the draw path does the rest (DECAL).
        ds.fx = fxSetup->gpu;
        ds.texture = fxSetup->src;
        ds.clutSnap.reset();
        ds.push.texMode[2] = 1 | 2 | 32;
        ds.push.texMode[3] = 1 | static_cast<int32_t>(scale << 8);
        ds.push.alphaTest[3] = 1;
    }
    // [legendia] SCANMSK 2 / 3: no pixel on an even / odd row is drawn (the game blends each frame into its TV field
    // copy that way, the two halves with different weights). The shader drops the rows (pc_draw.frag): 65536 the
    // target image's even GS rows, 131072 its odd ones (dy: the frame's first row within the target).
    if ((st.scanmsk & 2u) != 0u)
        ds.push.texMode[2] |= (((st.scanmsk & 1u) != 0u) != ((dy & 1) != 0)) ? kRowMaskOdd : kRowMaskEven;
    ds.push.texInfo[3] = static_cast<int32_t>(st.fogR | (static_cast<uint32_t>(st.fogG) << 8) | (static_cast<uint32_t>(st.fogB) << 16));
    ds.push.misc[1] = (ctx.fba & 1u) ? 1.0f : 0.0f;
    ds.push.alphaTest[0] = atst;
    ds.push.alphaTest[1] = aref;
    ds.push.alphaTest[2] = (ate && atst != 1) ? 0 : 2;
    if (texFilter() != 0 && ate && atst == 6 && aref == 0 && !st.prim.abe)
        ds.push.texMode[2] |= kCutoutFlag;
    if (date)
        ds.stencilDate = ((test >> 15) & 1u) ? 2 : 1; // requested; per primitive below: a stencil test or the copy
    setupBlend(st, ds);

    // Targets.
    int32_t zdx = 0, zdy = 0;
    if (detailStats()) // (debug PS2X_PC_DETAIL_STATS: the draws by the frame and depth buffer they name)
    {
        char what[112];
        if (depthUsed)
            std::snprintf(what, sizeof(what), "draws by buffers: frame %u/%u psm %x, depth %u psm %x (ztst %u zmsk %u)", ctx.frame.fbp, ctx.frame.fbw, fpsm,
                          ctx.zbuf.zbp, zpsm, static_cast<unsigned>(ztst), static_cast<unsigned>(ctx.zbuf.zmask));
        else
            std::snprintf(what, sizeof(what), "draws by buffers: frame %u/%u psm %x, no depth", ctx.frame.fbp, ctx.frame.fbw, fpsm);
        count(std::string(what));
    }
    color = resolveTarget(ctx.frame.fbp, ctx.frame.fbw, fpsm, false, pagesOf(ctx.frame.fbp, ctx.frame.fbw, fpsm, bx0, by0, bx1, by1),
                          static_cast<uint32_t>(sy1), dx, dy);
    if (depthUsed)
    {
        depth = resolveTarget(ctx.zbuf.zbp, ctx.frame.fbw, zpsm, true, pagesOf(ctx.zbuf.zbp, ctx.frame.fbw, zpsm, bx0, by0, bx1, by1),
                              static_cast<uint32_t>(sy1), zdx, zdy, dx, dy);
        if (depth->height < color->height)
            allocateTarget(*depth, color->height);
        else if (color->height < depth->height)
            allocateTarget(*color, depth->height);
        if (zdx != dx || zdy != dy || depth->width != color->width)
        {
            count("depth dropped (offset differs from the colour target)");
            depth = nullptr;
        }
    }
    if (ds.fx)
    {
        ds.fx->off[0] = dx;
        ds.fx->off[1] = dy;
        if (fxSetup->srcTarget == color)
        {
            ds.fx->head[1] = 2; // the source is the destination: read the copy taken before the draw
            ds.texture.reset();
        }
    }
    // A draw that samples its own target: write the target back and decode (rare; counted).
    if (ds.texture && !ds.fx && (ds.texture == color->image))
    {
        // The texture is this draw's own target in the same layout: the GS texture cache holds what the first
        // read saw until a TEXFLUSH, so sample a GPU copy of the target taken then (no write-back).
        const GSTex0Reg &tex = ctx.tex0;
        const uint64_t key = static_cast<uint64_t>(tex.tbp0) | (static_cast<uint64_t>(tex.tbw) << 14) |
                             (static_cast<uint64_t>(tex.psm) << 20) | (static_cast<uint64_t>(tex.tw) << 26) |
                             (static_cast<uint64_t>(tex.th) << 30);
        // Only the pages the draw reads are copied, each the first time it is read since the TEXFLUSH (as the GS
        // cache fills on demand): the whole target was copied for every feedback draw, 18 MB at scale 4, about
        // 200 times per frame in battles.
        const bool cached = texCacheValid && texCacheKey == key && feedbackOf == color->image && feedbackCopy;
        int rx0 = 0, ry0 = 0, rx1 = static_cast<int>(color->width), ry1 = static_cast<int>(color->height);
        if (texBoxValid)
        {
            rx0 = std::max(rx0, texBox[0] + ds.push.texOffset[0]);
            ry0 = std::max(ry0, texBox[1] + ds.push.texOffset[1]);
            rx1 = std::min(rx1, texBox[2] + ds.push.texOffset[0]);
            ry1 = std::min(ry1, texBox[3] + ds.push.texOffset[1]);
        }
        PageSet want = rx1 > rx0 && ry1 > ry0 ? pagesOf(color->fbp, color->fbw, color->psm, rx0, ry0, rx1, ry1) & targetPages(*color) : PageSet{};
        if (ds.texFlags & kTexMapFlag) // (read by address: the texture's own pages, bindTexture)
            want = mapPages & targetPages(*color);
        // [legendia] The cache empty (another texture, a TEXFLUSH): the copy's pages that no image write has
        // touched since they were copied are what a new copy would hold, so only the others are taken again. (The
        // battle transition reads one page of its 640-wide blur buffer into the next, 40 times a frame with
        // alternating textures: every one copied the 72 pages its box spans again, 18 MB each at scale 4.)
        const bool sameCopy = feedbackOf == color->image && feedbackCopy && !g_pcEnv_PS2X_PC_NO_FEEDBACK_KEEP;
        if (!cached)
        {
            if (sameCopy)
                feedbackPages &= ~feedbackStale;
            else
                feedbackPages.reset();
            feedbackStale.reset();
        }
        want &= ~feedbackPages;
        if (!cached && want.none() && sameCopy)
        {
            // (Everything the draw reads is in the copy as it is in the image now: the cache holds this texture.)
            texCacheValid = true;
            texCacheKey = key;
            count("feedback: the copy's pages still current (no copy)");
        }
        else if (!cached || want.any())
        {
            flushBatch();
            endPass("pass end: feedback copy");
            ensureCmd();
            gpuSection("feedback copies");
            auto &copy = feedbackScratch[(static_cast<uint64_t>(color->width) << 32) | color->height];
            if (!copy)
            {
                auto info = Vulkan::ImageCreateInfo::render_target(color->width * scale, color->height * scale, VK_FORMAT_R8G8B8A8_UNORM);
                info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
                info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
                info.layout = Vulkan::ImageLayout::General;
                copy = createImage(info);
            }
            gpuFullBarrier();
            const int S = static_cast<int>(scale);
            bool audited = false;
            for (uint32_t pg = 0; pg < kPages; ++pg)
            {
                if (!want.test(pg))
                    continue;
                int px, py, pw, ph;
                pageRect(*color, pg, px, py, pw, ph);
                pw = std::min(pw, static_cast<int>(color->width) - px);
                ph = std::min(ph, static_cast<int>(color->height) - py);
                if (pw <= 0 || ph <= 0)
                    continue;
                if (!audited) // (one access for the pages: they are disjoint parts of the images)
                {
                    audited = true;
                    auditOp("feedback copy", color->fbp);
                    auditImage(color->image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                    auditImage(copy.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                }
                cmd->copy_image(*copy, *color->image, {px * S, py * S, 0}, {px * S, py * S, 0},
                                {static_cast<uint32_t>(pw * S), static_cast<uint32_t>(ph * S), 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
                count("feedback: pages copied on the GPU");
            }
            gpuFullBarrier();
            feedbackPages |= want;
            feedbackStale &= ~want;
            ++gpuMarkEpoch; // (the draws' page marks start again: a write after this copy makes its page stale)
            feedbackCopy = copy;
            feedbackOf = color->image;
            ++resolveEpoch;
            texCacheValid = true;
            texCacheKey = key;
            count("feedback: target copied on the GPU");
        }
        ds.texture = feedbackCopy;
    }
    // The pages the draw touches load with its batch (claimLoad; added to the batch below, once the draw's batch
    // is known).
    const bool s_noBatchLoads = g_pcEnv_PS2X_PC_NO_BATCH_LOADS; // debug: loads of their own
    if (s_noBatchLoads)
    {
        loadPages(*color, pagesOf(color->fbp, color->fbw, color->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy));
        if (depth)
            loadPages(*depth, pagesOf(depth->fbp, depth->fbw, depth->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy));
    }
    else
    {
        colorLoad = claimLoad(*color, pagesOf(color->fbp, color->fbw, color->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy));
        if (depth)
            depthLoad = claimLoad(*depth, pagesOf(depth->fbp, depth->fbw, depth->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy));
    }

    // Colour write mask from FBMSK: whole bytes in the pipeline's write mask; a byte masked in part (some bits)
    // written by the shader, which blends in full and keeps the masked bits from the target (below).
    const uint32_t fbmsk = ctx.frame.fbmsk | (fpsm == GS_PSM_CT24 ? 0xFF000000u : 0u);
    ds.writeMask = 0;
    uint32_t partialMask = 0u;
    for (int c = 0; c < 4; ++c)
    {
        const uint32_t m = (fbmsk >> (8 * c)) & 0xFFu;
        if (m == 0u)
            ds.writeMask |= 1u << c;
        else if (m != 0xFFu)
        {
            ds.writeMask |= 1u << c;
            partialMask |= m << (8 * c);
        }
    }
    // [legendia] FBMSK bit by bit: the GS writes (result & ~FBMSK) | (old & FBMSK). The draw blends in the shader
    // (mode 5, the GS's blend in full with Cd from the target) and merges the masked bits from the target there;
    // the batch ends where its primitives overlap, as for any draw that reads the target. The masks go in the
    // spare bits of dest.w (RGB) and alphaTest.w (alpha). Not here: 16-bit targets (their bits are not the stored
    // bytes'), an alpha mask with its MSB (the stencil kept for DATE follows the written alpha MSB), and the
    // alpha test's fail modes and native effects (other passes).
    if (partialMask != 0u)
    {
        const bool target32 = fpsm == GS_PSM_CT32 || fpsm == GS_PSM_CT24;
        if (g_pcEnv_PS2X_PC_NO_FBMSK_BITS || !target32 || (partialMask & 0x80000000u) != 0u || ds.failPass || ds.fx || ds.push.dest[0] >= 3)
            count("partial FBMSK ignored");
        else
        {
            int sel = 0; // no blend: (Cs - Cs) * C + Cs
            if (ds.outMode == 5)
                sel = ds.push.dest[3] & 63;
            else if (st.prim.abe)
            {
                const uint64_t alpha = ctx.alpha;
                sel = static_cast<int>((alpha & 3u) | (((alpha >> 2) & 3u) << 2) | (((alpha >> 6) & 3u) << 4));
            }
            ds.blend = false;
            ds.mulDst = false;
            ds.outMode = 5;
            ds.push.dest[3] = sel | static_cast<int32_t>((partialMask & 0x00FFFFFFu) << 8);
            ds.push.alphaTest[3] |= static_cast<int32_t>(((partialMask >> 24) & 0xFFu) << 8);
            count("partial FBMSK in the shader");
        }
    }
    if (depth)
    {
        ds.depthTest = true;
        ds.depthWrite = !ctx.zbuf.zmask;
        ds.depthCompare = ztst == 0 ? VK_COMPARE_OP_NEVER : ztst == 1 ? VK_COMPARE_OP_ALWAYS : ztst == 2 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
    }
    if (ate && atst != 1 && afail != 0)
    {
        ds.failPass = true;
        ds.failWriteMask = afail == 1 ? ds.writeMask : afail == 2 ? 0u : (ds.writeMask & 7u);
        ds.failDepthWrite = afail == 2 && ds.depthWrite;
        if (detailStats())
        {
            char what[120];
            std::snprintf(what, sizeof(what), "fail pass: afail %d atst %d aref %d zwrite %d ztest %d blend %d mul %d mask %x date %d tme %d", static_cast<int>(afail), static_cast<int>(atst),
                          aref, ds.depthWrite ? 1 : 0, ds.depthTest ? static_cast<int>(ztst) : -1, ds.blend ? 1 : 0, ds.mulDst ? 1 : 0, ds.writeMask, date ? 1 : 0, st.prim.tme ? 1 : 0);
            count(std::string(what));
        }
    }
    {
        const int S = static_cast<int>(scale);
        ds.scissor = {{(sx0 + dx) * S, (sy0 + dy) * S},
                      {static_cast<uint32_t>(std::max(0, sx1 - sx0) * S), static_cast<uint32_t>(std::max(0, sy1 - sy0) * S)}};
    }
    ds.push.invTargetSize[0] = 2.0f / static_cast<float>(color->width * scale);
    ds.push.invTargetSize[1] = 2.0f / static_cast<float>(color->height * scale);

    // [legendia] A CLUT from a target copy: the position per primitive (kClutVertexFlag) when nothing reads the
    // CLUT through the draw's push constants or the fog: no fog, no native effect, nothing that reads a copy of
    // the target (DATE, C = Ad, the blend in the shader: uDest is that copy, the CLUT goes into the ring there).
    if ((ds.texFlags & kClutSnapFlag) && ds.clutSnap && !(ds.push.texMode[2] & 8) && !ds.fx && ds.stencilDate == 0u &&
        ds.push.dest[0] == 0 && ds.push.misc[2] != 2.0f && ds.outMode != 5 && !g_pcEnv_PS2X_PC_NO_CLUT_VERTEX && !isModel &&
        clutSnapX < 2048 && clutSnapY < 2048)
    {
        ds.push.tex0[3] = 0;
        ds.push.texMode[2] |= kClutVertexFlag;
    }
    if (nt)
        namedBindLinear(ds, *nt);
    else if (!fxSetup)
        linBind(ds, ctx.tex0);
    if (checked)
        namedCompare(*checked, st, ds);
    else if (learn)
        namedLearn(ntKey, ds);
    // [legendia] Soft smoke: not where uDest already holds something else, or the fog the CLUT's position.
    if (softSmoke() && depth && !isModel && !ds.fx && !ds.clutSnap && !(ds.push.texMode[2] & (8 | kClutVertexFlag)) && ds.push.dest[0] == 0 &&
        ds.stencilDate == 0u && ds.push.misc[2] == 0.0f && ds.outMode != 5 && pcSoftSmokeState(st))
    {
        ds.push.texMode[2] |= kSoftSmokeFlag;
        count("soft smoke: states");
        // Debug PS2X_PC_SOFT_SMOKE_LOG=1: each state taken as smoke, once (its texture, tests, blend, clamp and kind).
        static const bool s_smokeLog = std::getenv("PS2X_PC_SOFT_SMOKE_LOG") != nullptr;
        if (s_smokeLog)
        {
            static std::unordered_set<uint64_t> s_seen;
            const uint64_t key = fnv(fnv(1469598103934665603ull, &ctx.tex0, sizeof(ctx.tex0)), &ctx.test, sizeof(ctx.test)) ^ (static_cast<uint64_t>(st.prim.type) << 60);
            if (s_seen.insert(key).second)
                std::fprintf(stderr, "[soft smoke] tbp %x tw %u th %u psm %x tfx %u tcc %u test %llx alpha %llx clamp %llx tex1 %llx prim %u iip %u aa1 %u fba %u named %d\n",
                             static_cast<unsigned>(ctx.tex0.tbp0), static_cast<unsigned>(ctx.tex0.tw), static_cast<unsigned>(ctx.tex0.th), static_cast<unsigned>(ctx.tex0.psm),
                             static_cast<unsigned>(ctx.tex0.tfx), static_cast<unsigned>(ctx.tex0.tcc), static_cast<unsigned long long>(ctx.test),
                             static_cast<unsigned long long>(ctx.alpha), static_cast<unsigned long long>(ctx.clamp), static_cast<unsigned long long>(ctx.tex1),
                             static_cast<unsigned>(st.prim.type), static_cast<unsigned>(st.prim.iip), static_cast<unsigned>(st.prim.aa1), static_cast<unsigned>(ctx.fba), nt ? 1 : 0);
        }
    }
    // Debug PS2X_PC_CUTOUT_LOG=1: each texture asked for as a cut-out, once (what is known of its lowest alpha).
    if ((ds.push.texMode[2] & kCutoutFlag))
    {
        static const bool s_cutLog = std::getenv("PS2X_PC_CUTOUT_LOG") != nullptr;
        if (s_cutLog)
        {
            static std::unordered_set<uint64_t> s_seen;
            const void *image = ds.texture.get();
            if (s_seen.insert(fnv(fnv(fnv(1469598103934665603ull, &ctx.tex0, sizeof(ctx.tex0)), &image, sizeof(image)), &ds.push.texOffset[1], 4)).second)
                std::fprintf(stderr, "[cutout] tbp %x tw %u th %u psm %x tfx %u tcc %u replaced %d linear %d named %d repMinA %d repOrigMinA %d linMinA %d origUsedMinA %d full %d\n",
                             static_cast<unsigned>(ctx.tex0.tbp0), static_cast<unsigned>(ctx.tex0.tw), static_cast<unsigned>(ctx.tex0.th), static_cast<unsigned>(ctx.tex0.psm),
                             static_cast<unsigned>(ctx.tex0.tfx), static_cast<unsigned>(ctx.tex0.tcc), ds.replaced ? 1 : 0, ds.linear ? 1 : 0, nt ? 1 : 0, ds.repMinA,
                             ds.repOrigMinA, ds.linMinA, ds.repOrigUsedMinA, ds.push.texOffset[0]);
        }
    }
    // [legendia] A cut-out's rule for the smaller levels (kCutoutFlag) takes a texel's alpha for how much of its place
    // is covered. That holds only for an image with clear texels. One without any has no edge to keep: its alpha is
    // something else (the green puzzle booth's floor and walls: low over the dark of their pattern, all of it drawn),
    // and the rule cut holes in it wherever it was seen from afar (the user, 2026-12-18). So: not where the game's
    // texture has no clear texel among those it uses (LinImage::minA, TrImage::origUsedMinA), nor where a texture
    // pack's image has none. Where that is not known (a texture without a CLUT) the rule stands as before.
    static const bool s_cutSolid = std::getenv("PS2X_PC_CUTOUT_ALL") == nullptr; // debug: every such draw a cut-out, as before
    if ((ds.push.texMode[2] & kCutoutFlag) && s_cutSolid)
    {
        const int own = ds.push.texOffset[0] >= 0 ? std::min(ds.repMinA, ds.push.texOffset[0]) : ds.repMinA;
        if (ds.linear ? ds.linMinA > 0 : ds.replaced && (ds.repOrigUsedMinA > 0 || own > 0))
        {
            ds.push.texMode[2] &= ~kCutoutFlag;
            count("cut-outs: the image has no clear texel (drawn whole)");
        }
    }
    // [legendia] The rule measures an averaged alpha against the alpha of a texel that is drawn. That is not 0x80
    // everywhere: the wonder chef's pig has 42 over all of its body (the alpha is a weight for a later pass) and clear
    // texels only around its tail, so measured against the image's highest alpha the whole body counted as less than
    // half covered and was cut wherever the image was smaller than its texels (a texture pack's larger image; the user,
    // 2026-12-19). The measure is the lowest alpha the game's texture has in a texel that is not clear (misc.x, free in
    // a draw that does not blend: a cut-out never does); not known (a texture without a CLUT): the highest, as before.
    if ((ds.push.texMode[2] & kCutoutFlag) && ds.coverA > 0 && ds.push.misc[2] != 1.0f)
    {
        ds.push.misc[0] = static_cast<float>(std::min(ds.coverA, 128)) / 128.0f;
        count("cut-outs: measured against the lowest alpha of a drawn texel");
    }
    // Batch: the same targets and state append.
    h = fnv(1469598103934665603ull, &ds.push, sizeof(ds.push));
    const void *texPtr = ds.texture.get();
    h = fnv(h, &texPtr, sizeof(texPtr));
    const void *snapPtr = ds.clutSnap.get();
    h = fnv(h, &snapPtr, sizeof(snapPtr));
    const uint32_t misc[12] = {ds.blend, static_cast<uint32_t>(ds.outMode), ds.mulDst, static_cast<uint32_t>(ds.srcColor), static_cast<uint32_t>(ds.dstColor), static_cast<uint32_t>(ds.colorOp),
                               ds.writeMask, ds.depthTest, ds.depthWrite, static_cast<uint32_t>(ds.depthCompare), ds.failPass,
                               ds.failWriteMask | (ds.failDepthWrite ? 16u : 0u)};
    h = fnv(h, misc, sizeof(misc));
    h = fnv(h, &ds.scissor, sizeof(ds.scissor));
    {
        const void *fxp = ds.fx.get();
        h = fnv(h, &fxp, sizeof(fxp));
    }
    if (!fxSetup)
    {
        fastValid = true;
        fastModel = isModel;
        fastSig = sig;
        fastEpoch = resolveEpoch;
        fastTexRect = texRect;
        fastTexPages = pagesOfRect(texRect);
        fastColorRect = pageRectOf(color->fbp, color->fbw, color->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy);
        fastDepthRect = depth ? pageRectOf(depth->fbp, depth->fbw, depth->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy) : PageRect{};
        fastDs = ds;
        submitDsFromFast = true; // ds == fastDs until this primitive's own fields below
        fastColor = color;
        fastDepth = depth;
        fastDx = dx;
        fastDy = dy;
        fastHash = h;
        // [legendia] Into the table of resolved states when only what advances resolveEpoch (or dropFast) changes
        // how it resolves: no texture, or one in an indexed or 16-bit format on pages no target has drawn on (a
        // 32-bit one may be a target's image, a feedback copy, pages carried between layouts), its CLUT a CPU slot
        // with the mirror equal to the buffer (what the linear images and the texture pack read).
        fastTexKey = st.prim.tme && !nt ? texCacheKeyOf(ctx.tex0) : 0u;
        const uint32_t tpsm = ctx.tex0.psm;
        const bool palettized = tpsm == GS_PSM_T8 || tpsm == GS_PSM_T4 || tpsm == GS_PSM_T8H || tpsm == GS_PSM_T4HL || tpsm == GS_PSM_T4HH;
        fastTableOk = nt || (!s_noTable && !ds.fx && !ds.clutSnap && !clutSnapActive && pendingCluts.empty() &&
                      (!st.prim.tme || (!is32(tpsm) && (gpuAny & fastTexPages).none() && (!palettized || clutMirrorSame()))));
        if (detailStats() && !nt) // (why a state is not kept, and why a kept one was not there)
        {
            const FastEntry &o = fastTable[(sig * 0x9E3779B97F4A7C15ull) >> 60];
            count(!fastTableLive || !o.valid ? "fast table miss: no entry" : o.sig != sig ? "fast table miss: another state in its place" :
                  o.epoch != resolveEpoch ? "fast table miss: resolveEpoch advanced" : o.model != isModel ? "fast table miss: model flag" : "fast table miss: texture pages or target pages");
            if (!fastTableOk)
                count(s_noTable ? "fast table: off" : ds.fx || ds.clutSnap || clutSnapActive ? "fast table not kept: effect or CLUT from a target copy" :
                      !pendingCluts.empty() ? "fast table not kept: CLUT loads pending" : is32(tpsm) ? "fast table not kept: 32-bit texture" :
                      (gpuAny & fastTexPages).any() ? "fast table not kept: texture pages a target drew on" : "fast table not kept: CLUT mirror differs from the buffer");
        }
        if (fastTableOk)
        {
            const size_t at = (sig * 0x9E3779B97F4A7C15ull) >> 56;
            FastEntry &e = nt ? namedStates[at] : fastTable[at >> 4];
            if (nt)
                namedStatesAt[at] = namedDrop;
            e.valid = true;
            e.model = isModel;
            e.sig = sig;
            e.epoch = resolveEpoch;
            e.hash = h;
            e.texKey = fastTexKey;
            e.texPages = fastTexPages;
            e.texRect = texRect;
            e.colorRect = fastColorRect;
            e.depthRect = fastDepthRect;
            e.ds = ds;
            e.color = color;
            e.depth = depth;
            e.dx = dx;
            e.dy = dy;
            if (!nt)
            {
                fastTableLive = true;
                fastTableTex |= fastTexPages;
            }
        }
    }
    }
    // [legendia] Kept for the group's other strips: a named or an untextured pass, as resolved (its own fields of the
    // draw state are the state's here, before this primitive's below).
    if (resCapture && isModel && !fxSetup && !learn && !checked && (nt ? ds.named : !st.prim.tme))
    {
        ModelResolved &r = *resCapture;
        r.ds = ds;
        r.named = nt;
        r.color = color;
        r.depth = depth;
        r.dx = dx;
        r.dy = dy;
        r.hash = h;
        r.texPages = fastTexPages;
        r.alphaMsb = ds.alphaMsb;
        r.stencilDate = ds.stencilDate;
        r.dest0 = ds.push.dest[0];
        r.epoch = resolveEpoch;
        r.drop = namedDrop;
        r.valid = true;
    }
    } // (not a resolved pass)
    const PageSet &readPages = res ? res->texPages : fastTexPages;
    if (s_pixel.first >= 0 && s_pixel.first >= bx0 && s_pixel.first < bx1 && s_pixel.second >= by0 && s_pixel.second < by1 &&
        (g_pcPixelScan < 0 || static_cast<long long>(thashScan + 1u) == g_pcPixelScan))
        std::fprintf(stdout, "[pcpixel]   resolved: model %d pass %d fast %d named %d linear %d replaced %d texMode %x offset %d,%d clut %x info %x blend %d\n", isModel ? 1 : 0,
                     isModel ? static_cast<int>(modelSub->pass) : -1, fast ? 1 : 0, ds.named ? 1 : 0, ds.linear ? 1 : 0, ds.replaced ? 1 : 0,
                     static_cast<unsigned>(ds.push.texMode[2]), ds.push.texOffset[0], ds.push.texOffset[1], static_cast<unsigned>(ds.push.tex0[3]),
                     static_cast<unsigned>(ds.push.texInfo[2]), ds.blend ? 1 : 0);
    // The alpha MSB this primitive writes, and how DATE runs. The alpha comes from the vertices when there is no
    // texture alpha (no TME, TCC 0); interpolated alpha keeps the MSB the vertices share (a sprite takes the second
    // vertex's, flat shading the last one's, already copied into all). FBA sets it.
    {
        const bool writesAlpha = (ds.writeMask & 8u) != 0u || (ds.failPass && (ds.failWriteMask & 8u) != 0u);
        int msb = -1;
        if (writesAlpha)
        {
            if (ds.push.misc[1] != 0.0f)
                msb = 1;
            else if (ds.fx || (st.prim.tme && (ds.push.alphaTest[3] & 1) != 0))
                msb = 2;
            else if (isModel)
                msb = modelSub->aMax < 0x80u ? 0 : modelSub->aMin >= 0x80u ? 1 : 2;
            else
            {
                const int first = (st.prim.type == GS_PRIM_SPRITE && n >= 2) ? 1 : 0;
                int ones = 0, total = 0;
                for (int i = first; i < n; ++i, ++total)
                    ones += v[i].a >= 0x80 ? 1 : 0;
                msb = ones == 0 ? 0 : ones == total ? 1 : 2;
            }
        }
        ds.alphaMsb = msb;
        // DATE as a stencil test keeps the GS's order inside a draw: each pixel tests and updates its bit as the
        // primitives arrive. It needs the bit a primitive writes to be one value (INVERT or KEEP), and a single
        // pass (a blended draw that writes alpha runs a colour and an alpha pass; a failing-pixel pass is another):
        // those read a copy of the target instead (the batch split where primitives overlap).
        const bool s_noStencilDate = g_pcEnv_PS2X_PC_NO_STENCIL_DATE; // debug: DATE from the copy
        // [legendia] A draw whose written MSB varies, not blended: the test keeps the bit, and a stencil pass after it
        // inverts the bit of the pixels written with the other MSB (flushBatch drawPass). The batch is split where
        // its primitives overlap, as with the copy (dateFeedback below). The battles' effects draw so, 24 times a
        // picture, and each read a copy of the target, which ends the render pass and leaves the stencil behind.
        if (ds.stencilDate != 0u && (s_noStencilDate || depthOnly || ds.failPass || (writesAlpha && (ds.blend || (msb == 2 && g_pcEnv_PS2X_PC_NO_DATE_VARIES)))))
        {
            ds.push.dest[0] = static_cast<int32_t>(ds.stencilDate);
            ds.stencilDate = 0u;
            count("DATE from a copy of the target");
            if (detailStats())
                count(ds.failPass ? "DATE from a copy: fail pass" : msb == 2 ? "DATE from a copy: alpha MSB varies" : "DATE from a copy: blended with alpha writes");
        }
        else if (ds.stencilDate != 0u)
            count("DATE as a stencil test");
        // [legendia] Cd * C (mulDst) runs a second pass for C above 1. Where this primitive's C cannot pass 1 (C = FIX
        // up to 0x80, or C = As with its alpha bounded by its vertices and its texture's alpha), that pass adds nothing:
        // left out, and the state can be a draw record.
        ds.mulOnce = false;
        if (ds.mulDst)
        {
            int bound = -1;
            if (ds.push.misc[2] == 1.0f)
                bound = ds.push.misc[0] <= 1.0f ? 128 : 255;
            else if (ds.push.misc[2] == 0.0f)
            {
                int va = 0;
                for (int i = (st.prim.type == GS_PRIM_SPRITE && n >= 2) ? 1 : 0; i < n; ++i)
                    va = std::max(va, static_cast<int>(v[i].a));
                if (isModel)
                    va = modelSub->aMax;
                bound = alphaUpperBound(ds, va);
            }
            ds.mulOnce = bound >= 0 && bound <= 128;
            count(ds.mulOnce ? "Cd * C: one pass (C cannot pass 1)" : "Cd * C: two passes");
        }
        const int32_t extra[4] = {static_cast<int32_t>(ds.stencilDate), ds.push.dest[0], msb, ds.mulOnce ? 1 : 0};
        h = fnv(h, extra, sizeof(extra));
        h ^= sealMix; // (after a transfer the batch outlived: not the sealed state's hash, see sealBatch)
    }
    // DATE with alpha writes from a copy: a primitive over an earlier one of the batch must see that one's alpha, so
    // the batch ends there (the next one copies the target again).
    const bool dateFeedback = ((ds.push.dest[0] != 0 || ds.push.misc[2] == 2.0f) && (ds.writeMask & 8u) != 0u) || ds.outMode == 5 || (ds.stencilDate != 0u && ds.alphaMsb == 2);
    const bool boxOver = !batch.empty() && bx0 < batchBox[2] && bx1 > batchBox[0] && by0 < batchBox[3] && by1 > batchBox[1];
    const bool overlaps = dateFeedback && boxOver;
    // A primitive over the failing-pixel pass of an earlier state of the batch ends it (failBoxes).
    bool failOver = !batch.empty() && !failBoxes.empty() &&
                    overFailBoxes(batchKey.stateHash != h ? failBoxes.size() : failBoxesPrior, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy);
    // (A new part of the batch instead, where the batch can go on as records: batchCuts. Not with model instances
    // or while a pair is being recorded: their batches are drawn other ways.)
    static const bool s_noCuts = std::getenv("PS2X_PC_NO_FAIL_CUTS") != nullptr; // debug: the batch ends, as before
    if (failOver && !s_noCuts && !isModel && !batchModel && !pairing && recOk)
    {
        batchCuts.push_back(static_cast<uint32_t>(batch.size()));
        failBoxes.clear();
        failBoxesPrior = 0;
        failOver = false;
        count("batch parts: over an earlier state's failing-pixel pass");
    }
    if (failOver)
        count("batch ends: over an earlier state's failing-pixel pass");
    // [legendia] A model block's light pass right after its base pass, the batch's last instance: one instance drawn
    // once when the two can be one draw (as a plain pair: pairable, the base pass' alpha test passing everywhere, the
    // base state a record's). Nothing more goes into the batch: the pages are the base pass'.
    static const bool s_noModelPair = std::getenv("PS2X_PC_NO_PAIR_REC") != nullptr || std::getenv("PS2X_PC_MODEL_NO_PAIRS") != nullptr; // debug
    if (detailStats() && isModel && modelSub->pass != model::kPassBase) // (debug: why a model pass blending with C = Ad is not its base pass' pair)
    {
        const bool light = modelSub->pass == model::kPassLight || modelSub->pass == model::kPassFifth;
        const char *why = !light ? "not a light pass" : !(batchModel && !batch.empty()) ? "no model batch" : static_cast<size_t>(modelPairAt) + 1u != batch.size() ? "the base pass is not the batch's last instance"
                        : overlaps ? "overlaps" : failOver ? "over a failing-pixel pass" : !(recOk && depth) ? "no records or no depth"
                        : !(batchKey.color == color && batchKey.depth == depth && batchKey.dx == dx && batchKey.dy == dy) ? "other targets" : batchKey.stateHash == h ? "the same state"
                        : !recEligible(batchState) ? "the base state is no record's" : pairWhyNot(batchState, ds, color->psm == GS_PSM_CT32) ? pairWhyNot(batchState, ds, color->psm == GS_PSM_CT32)
                        : !pairBasePassesFor(modelBaseAMin) && !modelHolesUnlit(ds, color, dx, dy) ? "the base pass' alpha test may fail" : "taken (or no room)";
        char what[112];
        std::snprintf(what, sizeof(what), "model C = Ad pass %d: %s", static_cast<int>(modelSub->pass), why);
        count(std::string(what));
        if (!std::strcmp(why, "second: texture not in the texture cache"))
        {
            char more[200];
            std::snprintf(more, sizeof(more), "model C = Ad, light texture: tex %x/%x clutSnap %d texture %d linear %d replaced %d texFlags %x texMode.z %x texOffset %d,%d",
                          ds.push.tex0[0], ds.push.tex0[3], ds.clutSnap ? 1 : 0, ds.texture ? 1 : 0, ds.linear ? 1 : 0, ds.replaced ? 1 : 0, static_cast<unsigned>(ds.texFlags),
                          static_cast<unsigned>(ds.push.texMode[2]), ds.push.texOffset[0], ds.push.texOffset[1]);
            count(std::string(more));
        }
        if (!std::strcmp(why, "the base pass' alpha test may fail"))
        {
            const PcPush &bp = batchState.push, &sp = ds.push;
            char more[260];
            std::snprintf(more, sizeof(more), "model C = Ad, base may fail: base atst %d aref %d mode %d tex %x/%x tfx %d tcc %d amin %u tm %x named %d minA %d rep %d lin %d | light atst %d aref %d mode %d tex %x/%x tfx %d tcc %d",
                          bp.alphaTest[0], bp.alphaTest[1], bp.alphaTest[2], bp.tex0[0], bp.tex0[3], bp.texMode[3] & 255, bp.alphaTest[3] & 1, modelBaseAMin, static_cast<unsigned>(bp.texMode[2]), batchState.named ? 1 : 0, batchState.namedMinA, batchState.replaced ? 1 : 0, batchState.linear ? 1 : 0,
                          sp.alphaTest[0], sp.alphaTest[1], sp.alphaTest[2], sp.tex0[0], sp.tex0[3], sp.texMode[3] & 255, sp.alphaTest[3] & 1);
            count(std::string(more));
        }
    }
    if (isModel && (modelSub->pass == model::kPassLight || modelSub->pass == model::kPassFifth) && batchModel && !batch.empty() && static_cast<size_t>(modelPairAt) + 1u == batch.size() && !s_noModelPair &&
        !overlaps && !failOver && recOk && depth && batchKey.color == color && batchKey.depth == depth && batchKey.dx == dx && batchKey.dy == dy &&
        batchKey.stateHash != h && recEligible(batchState) && pairable(batchState, ds, *color) && (pairBasePassesFor(modelBaseAMin) || modelHolesUnlit(ds, color, dx, dy)) && modelPair(ds, h))
    {
        noteBatchRead(readPages, ds.push.tex0[3]); // (the light pass' texture, read by the pair's one draw)
        {
            // (stripPairAgain: the plan for the group's next strips, when both passes were kept ones)
            StripPair &p = stripPair;
            p.ok = res && p.baseSet && p.basePos + 1u == batch.size() && groupCallCur == p.callBase + 1u && !dateFeedback && ds.stencilDate == 0u &&
                   ds.push.dest[0] == 0 && std::memcmp(&p.scissor, &ctx.scissor, sizeof(ctx.scissor)) == 0 &&
                   std::memcmp(&p.xyoffset, &ctx.xyoffset, sizeof(ctx.xyoffset)) == 0 && colorLoad.none() && depthLoad.none();
            p.baseSet = false;
            if (p.ok)
            {
                p.light = res;
                p.lightKey = res->key;
                p.lightPassAndFog = static_cast<uint32_t>(modelSub->pass) | (static_cast<uint32_t>(modelSub->fog) << 8);
                p.lightMsb = ds.alphaMsb;
                p.hPair = batchKey.stateHash;
                p.sealMix = sealMix;
                p.rec = batchRanges.back().second;
                p.batchSize = batch.size();
                p.ranges = batchRanges.size();
                p.recs = batchRecs.size();
            }
            // (firstPairTake: the material's pair, kept for the pictures to come, when the two passes were a group's
            // first strip's, one right after the other)
            FirstBase &fb = firstBase;
            if (res && fb.set && fb.pos + 1u == batch.size() && firstSeqNow == fb.seq + 1u && !dateFeedback && ds.stencilDate == 0u && ds.push.dest[0] == 0 &&
                std::memcmp(&fb.scissor, &ctx.scissor, sizeof(ctx.scissor)) == 0 && std::memcmp(&fb.xyoffset, &ctx.xyoffset, sizeof(ctx.xyoffset)) == 0 && colorLoad.none() &&
                depthLoad.none() && !recAd(batchState) && fb.res->key == fb.key && fb.res->named)
            {
                if (firstPairs.empty())
                    firstPairs.resize(kFirstPairs);
                FirstPair &fp = firstPairs[firstPairSlot(fb.key, fb.cls)];
                fp.valid = true;
                fp.base = fb.res;
                fp.light = res;
                fp.baseKey = fb.key;
                fp.lightKey = res->key;
                fp.hBase = (batchKey.stateHash ^ 0xC2B2AE3D27D4EB4Full) ^ sealMix; // (modelPair: the pair's hash is the base's with this)
                fp.hLight = h ^ sealMix;
                fp.epoch = resolveEpoch;
                fp.drop = namedDrop;
                fp.cls = fb.cls;
                fp.lightMsb = ds.alphaMsb;
                fp.basePassAndFog = fb.passAndFog;
                fp.lightPassAndFog = static_cast<uint32_t>(modelSub->pass) | (static_cast<uint32_t>(modelSub->fog) << 8);
                fp.lightA = modelSub->aMin;
                fp.depthWrite = fb.depthWrite;
                fp.runsOk = !coarseState(batchState);
                fp.scissor = ctx.scissor;
                fp.xyoffset = ctx.xyoffset;
                fp.baseDs = batchState;
                fp.lightDs = ds;
            }
            fb.set = false;
        }
        addBatchLoad(*color, colorLoad);
        addBatchLoad(*depth, depthLoad);
        count("model draws");
        count("primitives");
        lastPrimAppended = false;
        lastPrimMsb = ds.alphaMsb;
        return;
    }
    bool toPair = false, pairStarted = false;
    // [legendia] Model instances: a batch of their own (records as for vertices; their pairs above).
    const bool modelMix = isModel || batchModel;
    if (pairing)
        toPair = !isModel && h == pairHash && batchKey.color == color && batchKey.depth == depth && batchKey.dx == dx && batchKey.dy == dy;
    else if (!modelMix && !batch.empty() && batchCuts.empty() && !batchRecDate && (batchRecs.empty() || (recOk && !batchRecs[batchRanges.back().second].paired)) && batchKey.color == color && batchKey.depth == depth &&
             batchKey.dx == dx && batchKey.dy == dy && batchKey.stateHash != h && pairable(batchState, ds, *color))
    {
        // (With records: the base pass is the batch's last range, in the batch's state.)
        pairFrom = batchRecs.empty() ? 0u : batchRanges.back().first;
        pairing = toPair = pairStarted = pairHeld = true;
        pairBroken = false;
        pairState = ds;
        pairHash = h;
        pairVerts.clear();
    }
    // A primitive that is not the second pass ends the pair (also one in the base batch's state: it comes after
    // the second pass).
    // [legendia] Another state on the same targets that the record program can draw with the batch's: the primitive
    // joins the batch with a record of its own (batch_state.h BatchRec). A state the batch held a moment ago (two
    // states taking turns) takes its record again.
    // A whole pair before it becomes a record with its pair (commitPair), and the batch goes on with this primitive.
    if (pairing && !toPair)
        commitPair();
    bool recJoin = false;
    static const std::pair<int, int> s_recSel = []() // debug: only these record batches (by number) are made
    {
        int lo = 0, hi = 0x7FFFFFFF;
        if (const char *v = std::getenv("PS2X_PC_REC_SEL"))
            std::sscanf(v, "%d,%d", &lo, &hi);
        return std::pair<int, int>{lo, hi};
    }();
    static int s_recBatch = 0;
    static const bool s_recNoJoin = []() { const char *v = std::getenv("PS2X_PC_REC_SINGLE"); return v && std::atoi(v) == 2; }();
    static const size_t s_recMaxRanges = []() { const char *v = std::getenv("PS2X_PC_REC_MAXRANGES"); return v ? static_cast<size_t>(std::atoi(v)) : size_t(1) << 30; }(); // debug
    const bool recSel = !s_recNoJoin && batchRanges.size() < s_recMaxRanges && (!batchRecs.empty() || (s_recBatch >= s_recSel.first && s_recBatch <= s_recSel.second));
    // [legendia] A state with DATE as a stencil test joins too (the characters' shadow volumes: each shape writes its
    // alpha and then draws its colour where the alpha is under 0x80, 38 shapes a picture in the town, and each test
    // ended the batch before and after it). Every record of such a batch is one pass and writes one alpha MSB
    // (recDateStrict), none is a pair or a model's: flushBatch draws them in runs of one stencil mode.
    const bool recDate = !g_pcEnv_PS2X_PC_NO_REC_DATE && !batch.empty() && (ds.stencilDate != 0u || (batchRecs.empty() ? batchState.stencilDate != 0u : batchRecDate));
    const auto recDateOk = [&]()
    {
        if (isModel || batchModel || !recDateStrict(ds))
            return false;
        if (batchRecs.empty())
            return recDateStrict(batchState);
        if (batchRecDate)
            return true;
        for (const BatchRec &r : batchRecs)
            if (r.paired || !recDateStrict(r.ds))
                return false;
        return true;
    };
    // (Records whose depth state or scissor differ, drawn by runs: not a state that can be shaded per 2 x 2 pixels
    // as a batch of its own, the large soft layers. flushBatch coarseBatch.)
    const auto recRuns = [&]() { return !coarseState(ds) && !(batchRecs.empty() && coarseState(batchState)); };
    if (batchModel == isModel && !toPair && !pairing && !batch.empty() && !overlaps && !failOver && recOk && batchKey.color == color && batchKey.depth == depth && batchKey.dx == dx &&
        batchKey.dy == dy && batchKey.stateHash != h && batchRecs.size() < 4096u && (recCompatible(batchState, ds) || recCompatible(batchState, ds, recRuns())) && recEligible(ds, recDate) &&
        (!batchRecs.empty() || recEligible(batchState, recDate)) && (!recDate || recDateOk()) &&
        // (A record blending with the target's alpha as the blend factor, recAd: a target that keeps 8 bits of it.)
        ((!recAd(ds) && (!batchRecs.empty() || !recAd(batchState))) || (color->psm == GS_PSM_CT32 && !recDate)))
    {
        if (batchRecs.empty())
            ++s_recBatch;
        if (!recSel)
            ; // (debug: left out)
        else {
        if (batchRecs.empty())
        {
            batchRecs.push_back({batchState, batchKey.stateHash, batchVer});
            batchVer = kNoVersion;
            batchRanges.clear();
            batchRanges.emplace_back(0u, 0u);
        }
        uint32_t idx = ~0u;
        static const size_t s_recBack = []() { const char *v = std::getenv("PS2X_PC_REC_BACK"); return v ? static_cast<size_t>(std::atoi(v)) : size_t(64); }(); // debug: how far back
        for (size_t k = batchRecs.size(), back = 0; k-- > 0 && back < s_recBack; ++back)
            if (batchRecs[k].hash == h)
            {
                idx = static_cast<uint32_t>(k);
                break;
            }
        recFreshAt = ~0u;
        if (idx == ~0u)
        {
            idx = static_cast<uint32_t>(batchRecs.size());
            batchRecs.push_back({ds, h});
            recFreshAt = static_cast<uint32_t>(batch.size());
        }
        batchRanges.emplace_back(static_cast<uint32_t>(batch.size()), idx);
        batchKey.stateHash = h;
        batchState = ds;
        batchRecDate = batchRecDate || recDate;
        recJoin = true;
        count("draw records: states joined to a batch");
        }
    }
    if (detailStats() && !recJoin && !batch.empty() && batchKey.color == color && batchKey.depth == depth && batchKey.dx == dx && batchKey.dy == dy && batchKey.stateHash != h)
    {
        const char *wn = recWhyNot(ds), *wb = batchRecs.empty() ? recWhyNot(batchState) : nullptr;
        std::string why = "rec not joined: ";
        why += toPair ? "a pair's second pass" : pairing ? "the batch holds a pair" : overlaps ? "overlap" : !recOk ? "off" : wn ? std::string("new state: ") + wn
             : wb ? std::string("batch state: ") + wb : !recCompatible(batchState, ds)
             ? (batchState.depthWrite != ds.depthWrite ? "depth write differs" : std::memcmp(&batchState.scissor, &ds.scissor, sizeof(VkRect2D)) != 0 ? "scissor differs" : "depth test differs")
             : "other";
        count(why);
    }
    if (recJoin)
        failBoxesPrior = failBoxes.size();
    if (!recJoin && !toPair && (pairing || batch.empty() || overlaps || failOver || batchKey.color != color || batchKey.depth != depth || batchKey.stateHash != h || batchKey.dx != dx ||
        batchKey.dy != dy || batchModel != isModel))
    {
        if (detailStats() && !batch.empty()) // (debug PS2X_PC_DETAIL_STATS: why this primitive does not join the batch)
        {
            const PcPush &o = batchState.push, &q = ds.push;
            std::string why = "batch ends:";
            if (pairing)
                why += " a pair";
            if (overlaps)
                why += " overlap";
            if (batchKey.color != color || batchKey.depth != depth || batchKey.dx != dx || batchKey.dy != dy)
                why += " target";
            if (batchKey.stateHash != h)
            {
                if (std::memcmp(o.texMode, q.texMode, sizeof(o.texMode)) != 0)
                    why += " texMode";
                if (std::memcmp(o.texRegion, q.texRegion, sizeof(o.texRegion)) != 0)
                    why += " texRegion";
                if (std::memcmp(o.alphaTest, q.alphaTest, sizeof(o.alphaTest)) != 0)
                    why += " alphaTest";
                if (std::memcmp(o.tex0, q.tex0, 3 * sizeof(int32_t)) != 0)
                    why += " tex0";
                if (o.tex0[3] != q.tex0[3])
                    why += o.tex0[3] < 0 || q.tex0[3] < 0 ? " clut(vram)" : (o.tex0[3] >> 16) != (q.tex0[3] >> 16) ? " clut(csa)" : " clut(slot)";
                if (std::memcmp(o.texInfo, q.texInfo, sizeof(o.texInfo)) != 0)
                    why += " texInfo";
                if (std::memcmp(o.misc, q.misc, sizeof(o.misc)) != 0)
                    why += " misc";
                if (std::memcmp(o.dest, q.dest, sizeof(o.dest)) != 0)
                    why += " dest";
                if (std::memcmp(o.texOffset, q.texOffset, sizeof(o.texOffset)) != 0)
                    why += " texOffset";
                if (batchState.texture.get() != ds.texture.get())
                    why += " texture";
                if (std::memcmp(&batchState.scissor, &ds.scissor, sizeof(ds.scissor)) != 0)
                    why += " scissor";
                const DrawState &bs = batchState;
                if (bs.blend != ds.blend || bs.srcColor != ds.srcColor || bs.dstColor != ds.dstColor || bs.colorOp != ds.colorOp || bs.outMode != ds.outMode ||
                    bs.mulDst != ds.mulDst)
                    why += (bs.colorOp != VK_BLEND_OP_ADD && bs.blend) || (ds.colorOp != VK_BLEND_OP_ADD && ds.blend) || bs.mulDst || ds.mulDst ||
                           bs.outMode == 5 || ds.outMode == 5 ? " blend(not additive)" : " blend";
                if (bs.writeMask != ds.writeMask)
                    why += " mask";
                if (bs.depthTest != ds.depthTest || bs.depthCompare != ds.depthCompare)
                    why += " ztest";
                if (bs.depthWrite != ds.depthWrite)
                    why += " zwrite";
                if (bs.failPass != ds.failPass || bs.stencilDate != ds.stencilDate)
                    why += " fail/date";
            }
            count(why);
        }
        flushBatch();
        batchKey = {color, depth, dx, dy, h};
        batchState = ds;
        batchBox[0] = bx0;
        batchBox[1] = by0;
        batchBox[2] = bx1;
        batchBox[3] = by1;
    }
    if (ds.failPass && !toPair)
        failBoxes.push_back({bx0 + dx, by0 + dy, bx1 + dx, by1 + dy});
    if (batch.empty())
    {
        batchFirstCovers = st.prim.type == GS_PRIM_SPRITE && !isModel && (ds.writeMask & 8u) != 0u && (ds.alphaMsb == 0 || ds.alphaMsb == 1) && !ds.blend && !ds.depthTest && !ds.failPass &&
                           ds.stencilDate == 0u && ds.push.dest[0] == 0 && ds.push.alphaTest[2] == 2 && !ds.fx && bx0 + dx <= 0 && by0 + dy <= 0 &&
                           bx1 + dx >= static_cast<int>(color->width) && by1 + dy >= static_cast<int>(color->height);
    }
    batchApart = batch.empty() || (batchApart && !boxOver);
    batchBox[0] = std::min(batchBox[0], bx0);
    batchBox[1] = std::min(batchBox[1], by0);
    batchBox[2] = std::max(batchBox[2], bx1);
    batchBox[3] = std::max(batchBox[3], by1);
    addBatchLoad(*color, colorLoad);
    if (depth)
        addBatchLoad(*depth, depthLoad);

    // Vertices: from the decode thread when the target sits at the offset and depth scale it assumed (0, 0 and
    // the state's), otherwise worked out here (pcPrimVertices either way).
    const double zscale = depth ? depthScale(depth->psm) : 16777216.0;
    PcVertex own6[6];
    const PcVertex *pv = own6;
    int nv;
    if (isModel)
    {
        // The block's pass as an instance; its rows go into the batch's with its first instance there.
        if (modelRecord == ~0u)
            modelPutRows();
        ModelInst mi{};
        mi.meshBase = modelHdr.slot * model::kSlotWords;
        mi.rowBase = modelRecord;
        mi.bits = modelHdr.n | (static_cast<uint32_t>(modelHdr.variant) << 5) | model::passBits(modelSub->pass) | (st.prim.iip ? 0u : 0x400u) |
                  (st.prim.tme ? 0x800u : 0u) | (scale << 12) | (static_cast<uint32_t>(modelSub->fog) << 16) | ((modelHdr.vi1 & 0x8000u) ? 0x2000000u : 0u) |
                  ((modelHdr.flags & model::kHdrLit) ? 0x4000000u : 0u) | ((modelHdr.flags & model::kHdrBackFaces) ? 0x8000000u : 0u);
        mi.xyoffset = (ctx.xyoffset.ofx & 0xFFFFu) | ((ctx.xyoffset.ofy & 0xFFFFu) << 16);
        mi.target = (static_cast<uint32_t>(dx) & 0xFFFFu) | ((static_cast<uint32_t>(dy) & 0xFFFFu) << 16);
        mi.rangeX = static_cast<uint32_t>(modelExt.minX) | (static_cast<uint32_t>(modelExt.maxX) << 16);
        mi.rangeY = static_cast<uint32_t>(modelExt.minY) | (static_cast<uint32_t>(modelExt.maxY) << 16);
        mi.zinv = static_cast<float>(1.0 / zscale);
        std::memcpy(own6, &mi, sizeof(mi));
        nv = 1;
        batchModel = true;
        modelPairAt = modelSub->pass == model::kPassBase ? static_cast<uint32_t>(batch.size()) : ~0u;
        modelBaseAMin = modelSub->aMin;
        // (stripPairAgain: what the strip's base pass was, for its light pass to make the plan of)
        stripPair.ok = stripPair.baseSet = false;
        firstBase.set = false;
        if (res && modelSub->pass == model::kPassBase && !toPair && !ds.failPass && !ds.mulDst && !dateFeedback && ds.stencilDate == 0u && ds.push.dest[0] == 0 &&
            !(ds.push.texMode[2] & kClutVertexFlag))
        {
            StripPair &p = stripPair;
            p.baseSet = true;
            p.base = res;
            p.baseKey = res->key;
            p.callBase = groupCallCur;
            p.basePos = batch.size();
            p.baseClass = modelSub->aMax < 0x80u ? 0 : modelSub->aMin >= 0x80u ? 1 : 2;
            p.basePassAndFog = static_cast<uint32_t>(modelSub->pass) | (static_cast<uint32_t>(modelSub->fog) << 8);
            p.depthWrite = ds.depthWrite;
            p.scissor = ctx.scissor;
            p.xyoffset = ctx.xyoffset;
            // (firstPairTake: the same of a first strip's base pass, for the material's pair)
            FirstBase &fb = firstBase;
            fb.set = true;
            fb.res = res;
            fb.key = res->key;
            fb.seq = firstSeqNow;
            fb.pos = batch.size();
            fb.cls = p.baseClass;
            fb.passAndFog = p.basePassAndFog;
            fb.depthWrite = ds.depthWrite;
            fb.scissor = ctx.scissor;
            fb.xyoffset = ctx.xyoffset;
        }
        if (modelSub->pass == model::kPassXyz)
        {
            modelHoles = {};
            if (modelSub->aMin >= 0x80u && ds.writeMask == 8u && !ds.blend && !ds.failPass && ds.outMode != 5 && pairDate(ds) == 0 &&
                (ds.push.alphaTest[2] == 2 || ds.push.alphaTest[0] == 1) && ds.depthTest && ds.depthCompare == VK_COMPARE_OP_GREATER_OR_EQUAL && !ds.depthWrite)
                modelHoles = {color, dx, dy, ds.scissor};
        }
        count("model draws");
    }
    else if (preVerts && dx == 0 && dy == 0 && zscale == pcStateZScale(st))
    {
        pv = preVerts;
        nv = preCount;
    }
    else
    {
        if (preVerts)
            count("vertices worked out on the worker (target offset or depth scale differs)");
        nv = pcPrimVertices(st, bv, n, scale, dx, dy, zscale, own6);
        if (ds.push.texMode[2] & kSoftSmokeFlag)
            pcSoftSmokeFade(st, bv, n, own6, nv);
    }
    const GSPrimType type = st.prim.type;
    if (nv == 0)
    {
        count("points/lines skipped");
        return;
    }
    if (toPair && pairStarted && !pairSame(pv, static_cast<size_t>(nv)))
    {
        // Not the base batch's first primitive: the batch ends here after all (as above).
        pairing = pairHeld = toPair = false;
        count("pairs: second pass starts elsewhere");
        flushBatch();
        batchApart = true;
        batchKey = {color, depth, dx, dy, h};
        batchState = ds;
        batchBox[0] = bx0;
        batchBox[1] = by0;
        batchBox[2] = bx1;
        batchBox[3] = by1;
    }
    // The VRAM pages this primitive reads on the GPU, with the batch it joins (flushBatch: the queued transfers).
    if (!res && (fxSetup || !fastValid))
        batchReadsAll = true; // (an effect's set-up draw: its pages are not resolved here)
    else
        noteBatchRead(readPages, ds.push.tex0[3]);
    if (toPair)
    {
        if (!pairSame(pv, static_cast<size_t>(nv)))
            pairBroken = true;
        pairVerts.insert(pairVerts.end(), pv, pv + nv);
    }
    else
        batch.insert(batch.end(), pv, pv + nv);
    if (ds.push.texMode[2] & kClutVertexFlag)
        clutPerVertex(*color, nv, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy);
    count((type == GS_PRIM_SPRITE && n >= 2) ? "sprites" : n == 3 ? "triangles" : n == 2 ? "lines" : "points");
    // The pages written: marked once per rectangle (the next primitives mostly fall in the same pages); a
    // write-back clearing GPU pages starts the marks again (gpuMarkEpoch).
    {
        const PageRect cr = res ? stripCheck.cr : pageRectOf(color->fbp, color->fbw, color->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy);
        if (!(markEpoch == gpuMarkEpoch && markColorId == color->id && rectInside(cr, markColorRect)))
        {
            addRectPages(color->gpuPages, cr);
            addRectPages(feedbackStale, cr);
            noteGpuRect(cr);
            markColorRect = cr;
            markColorId = color->id;
            markDepthId = 0;
            markEpoch = gpuMarkEpoch;
        }
    }
    if (tracePage() >= 0 && pagesOf(color->fbp, color->fbw, color->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy).test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u draw fbp=%u (frame %u) fbw=%u psm=%x box %d,%d-%d,%d offset %d,%d\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu, color->fbp, ctx.frame.fbp, color->fbw, color->psm, bx0, by0, bx1, by1, dx, dy);
    if (depth && ds.depthWrite)
    {
        const PageRect zr = res ? stripCheck.zr : pageRectOf(depth->fbp, depth->fbw, depth->psm, bx0 + dx, by0 + dy, bx1 + dx, by1 + dy);
        if (!(markEpoch == gpuMarkEpoch && markDepthId == depth->id && rectInside(zr, markDepthRect)))
        {
            addRectPages(depth->gpuPages, zr);
            noteGpuRect(zr);
            markDepthRect = zr;
            markDepthId = depth->id;
        }
    }
    count("primitives");
    lastPrimAppended = !isModel; // (a model batch takes no vertices: the next series starts through submitOne)
    lastPrimMsb = ds.alphaMsb;
}
} // namespace ps2x::pc_renderer
