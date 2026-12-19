// The game's screen effects run natively (docs/plan.md R2): depth copies and effect library runs.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"

namespace ps2x::pc_renderer
{

// One effect pass over pages of a buffer (fxDrawPages): the source buffer bound (the target that holds it, else the
// VRAM) and one sprite per destination page through the normal draw path (targets, blending, FBMSK).
struct Renderer::FxPass
{
    std::shared_ptr<FxGpu> gpu;
    uint32_t srcBase = 0, dstBase = 0; // the buffers' first pages
    uint32_t fbw = 8;                  // both buffers' width in pages
    uint32_t first = 0, last = 0;      // the pages drawn (of the destination, in its order)
    uint32_t srcPages = 0;             // the source buffer's pages when they are not the pages drawn (0: first..last)
    bool usesSource = true, destSwap = false, abe = false;
    uint64_t alpha = 0x44u;
    uint32_t fbmsk = 0u;
    bool onePixel = false; // only the destination's pixel (0, 0) is drawn
    bool texels = false;   // the sprites carry the buffer's pixel positions as texture coordinates (the wobble)
};

void Renderer::fxReplay()
{
    namedSettleLog("a native effect's own draws");
    std::vector<FxQueued> q;
    q.swap(fxQueue);
    namedForgetClut(); // (its palette loads go past namedLoadClut)
    fxOpen = false;
    fxDrop = false;
    struct Restore
    {
        std::vector<FxQueued> &queue, &spare;
        ~Restore()
        {
            spare.clear();
            if (queue.empty())
                queue.swap(spare); // keep the capacity for the next run
        }
    } restore{fxQueue, q};
    for (const FxQueued &e : q)
    {
        if (e.kind == 0)
            Submit(e.batch);
        else if (e.kind == 1)
        {
            if (g_pcEnv_PS2X_PC_CLUT_FLUSH) // debug: the old batch break (no flush, as at the entry point LoadClut)
                flushBatch();
            namedSettleLog("a native effect's palette load"); // (it reads the GS memory, after what was noted)
            loadClut(e.tex0, e.texclut);
        }
        else
            texCacheValid = false;
    ++resolveEpoch;
    }
}

void Renderer::nativeMarker(uint64_t value)
{
    if (fxMarker.empty())
    {
        if ((value >> 48) != 0x4C46u)
        {
            count("native fx: unknown marker word");
            return;
        }
        const uint32_t kind = static_cast<uint32_t>((value >> 40) & 0xFFu);
        // (A begin withdrawn while the star effect's chain is on its own image: a step of it comes as the game's
        // draws, which draw into the game's buffer.)
        if (kind == nativefx::kWithdrawn && star.own)
            starFlush("a withdrawn begin");
        if (kind == 1u || kind == 3u || kind == 6u)
        {
            if (fxOpen)
                fxReplay();
            fxOpen = true;
            // Kind 6: the game side has read the run's operations with the same reader and found them drawable; the
            // library's own draws are dropped where they arrive (most of them already on the decode thread).
            fxDrop = kind == 6u;
            return;
        }
        if (kind != 2u && kind != 4u && kind != nativefx::kOpEnd)
            return;
        fxMarker.push_back(value);
        fxExpect = kind == nativefx::kOpEnd ? 1u + static_cast<size_t>((value >> 32) & 0xFFu) // an operation's parameter words
                   : kind == 4u ? 3u : 3u + 3u * static_cast<size_t>((value >> 32) & 0xFFu); // 4: depth copy (header + 2)
    }
    else
        fxMarker.push_back(value);
    if (fxMarker.size() < fxExpect)
        return;
    std::vector<uint64_t> words;
    words.swap(fxMarker);
    if (!fxOpen)
        return;
    // [legendia] What was noted for the textures (textures/named.cpp) is carried out here only for the operations
    // that read the GS memory: the depth copy and the three operations below that take a table or a palette
    // from it; the library's own steps ask for the pages they read (fxDrawPages). The others work on targets and on images of the renderer's own;
    // a palette load or a draw of theirs that does read the memory asks for it where it is made (fxDone, fxReplay,
    // submitOne). Until 2026-12-18 every marker had all of it carried out: 20 transfers and 232 KB a picture in a
    // battle, for the shadows' markers alone.
    if (((words[0] >> 40) & 0xFFu) == 4u)
    {
        namedSettleLog("a native effect");
        if ((words[0] & 1u) != 0u && runDepthCopy(words))
            count("depth copies drawn natively");
        else
        {
            count("depth copies replayed");
            fxReplay();
        }
        return;
    }
    if (((words[0] >> 40) & 0xFFu) == nativefx::kOpEnd)
    {
        const uint32_t op = static_cast<uint32_t>(words[0]);
        if (op == nativefx::kOpStarBright || op == nativefx::kOpBufferMax || op == nativefx::kOpStarStreaks || g_pcEnv_PS2X_PC_NO_NATIVE_OPS != 0)
            namedSettleLog("a native effect");
        const bool drawn = (g_pcEnv_PS2X_PC_NO_NATIVE_OPS & static_cast<int>(op)) == 0 && words.size() >= 2u &&
                           (op == nativefx::kOpStarBright ? runStarBright(words[1]) : op == nativefx::kOpBufferMax ? runBufferMax(words[1])
                            : op == nativefx::kOpWobble ? runWobble(words[1]) : op == nativefx::kOpStarStreaks ? runStarStreaks(words)
                            : op == nativefx::kOpShadowBegin ? runShadowBegin(words[1]) : op == nativefx::kOpShadowSave ? runShadowSave(words[1])
                            : op == nativefx::kOpShadowCast ? runShadowCast()
                            : op == nativefx::kOpShadowListBegin ? runShadowList(false) : op == nativefx::kOpShadowListEnd ? runShadowList(true, words[1] != 0u)
                            : op == nativefx::kOpShadowEnd ? runShadowEnd(words) : op == nativefx::kOpFieldShadow ? runFieldShadow(words)
                            : op == nativefx::kOpHaze ? runHaze(words) : op == nativefx::kOpTint ? runTint(words[1])
                             : op == nativefx::kOpFocusSave ? runFocusSave(words[1])
                             : op == nativefx::kOpFocus ? runFocus(words[1])
                             : op == nativefx::kOpFreezeBlur ? runFreezeBlur(words[1])
                             : op == nativefx::kOpStarDown ? runStarDown(words[1])
                             : op == nativefx::kOpMist ? runMist(words[1])
                             : op == nativefx::kOpStarGrey ? runStarGrey(words[1])
                             : op == nativefx::kOpStarNorm ? runStarNorm(words[1])
                             : op == nativefx::kOpGlow ? (words.size() >= 3u && runGlow(words[1], words[2])) : false);
        if (drawn)
        {
            fxDone();
            count(op == nativefx::kOpStarBright ? "native fx: star bright-pass drawn as one pass"
                  : op == nativefx::kOpBufferMax ? "native fx: buffer maximum drawn as one pass"
                  : op == nativefx::kOpStarStreaks ? "native fx: star streaks drawn as PC passes"
                  : op == nativefx::kOpShadowBegin ? "native fx: shadow fills drawn as one draw"
                  : op == nativefx::kOpShadowSave ? "native fx: shadow depth saves drawn as one pass"
                  : op == nativefx::kOpShadowCast ? "native fx: shadow strips drawn with the alpha folded"
                  : op == nativefx::kOpShadowListBegin ? "native fx: shadow lists begun" : op == nativefx::kOpShadowListEnd ? "native fx: shadow lists ended"
                  : op == nativefx::kOpShadowEnd ? "native fx: shadows laid on the ground as two passes"
                  : op == nativefx::kOpFieldShadow ? "native fx: the field's shadows blurred and laid over as three passes"
                  : op == nativefx::kOpHaze ? "native fx: the field's haze drawn as two passes"
                  : op == nativefx::kOpGlow ? "native fx: the glow drawn as eight passes"
                  : op == nativefx::kOpFocusSave ? "native fx: the soft focus: the frame kept"
                  : op == nativefx::kOpFocus ? "native fx: the soft focus drawn as five passes"
                  : op == nativefx::kOpFreezeBlur ? "native fx: the transition's blur drawn as six passes"
                  : op == nativefx::kOpStarDown ? "native fx: the star effect's first step drawn as two passes"
                  : op == nativefx::kOpTint ? "native fx: the frame's tint as one pass"
                  : op == nativefx::kOpMist ? "native fx: the mist's sprites taken"
                  : op == nativefx::kOpStarGrey ? "native fx: the star effect's grey on its own image"
                  : op == nativefx::kOpStarNorm ? "native fx: the star effect normalised on its own image"
                  : "native fx: wobble drawn as one pass");
        }
        else
        {
            count("native fx: whole-buffer operations replayed");
            if (fxDrop)
            {
                count("native fx: A DROPPED RUN COULD NOT BE DRAWN");
                std::fprintf(stderr, "[pc renderer] native fx: operation %u promised as drawable could not be drawn (its draws are lost)\n", op);
            }
            fxReplay();
        }
        return;
    }
    if ((words[0] & 1u) != 0u && runFx(words))
    {
        fxDone();
        count("native fx: library runs drawn natively");
    }
    else
    {
        count("native fx: library runs replayed (unknown sequence)");
        if (fxDrop) // (cannot happen while both sides read the operations with the same reader)
        {
            count("native fx: A DROPPED RUN COULD NOT BE DRAWN");
            std::fprintf(stderr, "[pc renderer] native fx: a run promised as drawable could not be drawn (its draws are lost)\n");
        }
        fxReplay();
    }
}

// A run was drawn natively: its recorded draws are replaced; CLUT loads and TEXFLUSHes are state the following
// draws use, so they still happen.
void Renderer::fxDone()
{
    count("native fx: replaced primitives", fxQueue.size());
    std::vector<FxQueued> q;
    q.swap(fxQueue);
    namedForgetClut(); // (its palette loads go past namedLoadClut)
    fxOpen = false;
    fxDrop = false;
    for (const FxQueued &e : q)
    {
        if (e.kind == 1)
        {
            if (g_pcEnv_PS2X_PC_CLUT_FLUSH) // debug (no flush, as at the entry point LoadClut)
                flushBatch();
            namedSettleLog("a native effect's palette load"); // (it reads the GS memory, after what was noted)
            loadClut(e.tex0, e.texclut);
        }
        else if (e.kind == 2)
            texCacheValid = false;
        ++resolveEpoch;
    }
    q.clear();
    if (fxQueue.empty())
        fxQueue.swap(q);
}

// The game's PSMCT32 draws into a depth buffer leave A = 0x80 in each word's top byte, which a Z24 buffer keeps (read
// back as PSMCT32 / PSMZ32 later): the VRAM holds it. Over a rectangle of the buffer's pages (FBW 8).
void Renderer::z24Alpha(uint32_t base, int px0, int py0, int px1, int py1, uint32_t value)
{
    VramPush vp{};
    vp.a[0] = 8;
    vp.b[0] = static_cast<int32_t>(base);
    vp.b[1] = px0 | (py0 << 8);
    vp.b[2] = (px1 - px0) | ((py1 - py0) << 8);
    vp.c[0] = static_cast<int32_t>(value & 0xFFu);
    ensureCmd();
    dispatchVram(vp, static_cast<uint32_t>((px1 - px0) * (py1 - py0)) * 2048u, nullptr, nullptr);
    PageSet z24; // [legendia] written on the GPU
    for (int py = py0; py < py1; ++py)
        for (int px = px0; px < px1; ++px)
            z24.set((base + static_cast<uint32_t>(px + py * 8)) % kPages);
    gpuWrotePages(z24);
    stampWho = "z24 alpha";
    stampPages(z24);
    stampWho = "other";
    for (auto &o : targets) // (a top byte still to be written there is overwritten)
        o->topPending &= ~z24;
}

// [legendia] A Z24 target's top bytes that are known and not yet in the VRAM (Target::topPending), written for the
// pages of sel: a run of pages a row.
void Renderer::topBytes(Target &t, const PageSet &sel)
{
    const PageSet todo = t.topPending & sel;
    if (todo.none())
        return;
    flushBatch();
    endPass("pass end: top bytes");
    const uint32_t value = t.topValue;
    t.topPending &= ~todo;
    for (int py = 0; py < static_cast<int>(kPages / 8u); ++py)
        for (int px = 0; px < 8;)
        {
            int e = px;
            while (e < 8 && todo.test((t.fbp + static_cast<uint32_t>(e + py * 8)) % kPages))
                ++e;
            if (e > px)
                z24Alpha(t.fbp, px, py, e, py + 1, value);
            px = e + 1;
        }
    count("Z24 top bytes written (pages)", todo.count());
}

void Renderer::topBytesSet(Target &t, const PageSet &pages, uint32_t value)
{
    if (t.topPending.any() && t.topValue != value)
        topBytes(t, t.topPending);
    t.topPending |= pages;
    t.topValue = value;
}

// [legendia] The depth buffer cleared by halves. A PS2 game clears its depth buffer at half the fill: sprites drawn
// with the buffer's upper half as the frame (PSMCT32) and its lower half as the depth buffer, test ALWAYS, so every
// pixel writes two words. In the game: eight sprites of 64 x 224, colour 0 and depth 0, after a field's scene and
// before what it draws over it. Taken as two buffers that became three layouts of the same pages (the depth buffer,
// the frame over its upper half, a Z32 buffer over its lower half), each written back to the VRAM and loaded again
// for the next: three write-backs a picture. Here it is what it means: the depth image cleared, in the open pass
// when that pass has it. Only whole pages (a page's words lie in another order in a depth buffer than in a frame).
// A Z24 image holds 24 bits of each word; the top byte the game's draw leaves is noted (topBytesSet) and written
// when the pages go back to the VRAM or something reads it. PS2X_PC_NO_HALF_CLEAR=1: the game's draws.
// The game's sprites of one clear come as one series (clearDepthHalvesSeries): they are one clear here, the target
// looked up and the batch ended once for all of them.
bool Renderer::clearDepthHalves(const GSDrawState &st, const GSVertex &v, int bx0, int by0, int bx1, int by1)
{
    const std::array<int, 4> box{bx0, by0, bx1, by1};
    return clearDepthHalves(st, v, &box, 1u);
}

// A series of sprites with one colour and one depth, each a clear by itself: all of them as one. False: nothing done
// (submitSeries takes them one by one).
bool Renderer::clearDepthHalvesSeries(const GSDrawState &st, const GSVertex *vertices, uint32_t count, const GSPrimGeom *geometry)
{
    const GSContext &ctx = st.context;
    const uint64_t test = ctx.test;
    if (count < 2u || !geometry || !vram || st.prim.type != GS_PRIM_SPRITE || st.prim.tme || (test & 0x10000u) == 0u || ((test >> 17) & 3u) != 1u ||
        ctx.zbuf.zbp != ctx.frame.fbp + ctx.frame.fbw * 7u || g_pcCountStats || g_pcPixel.first >= 0 || tracePage() >= 0)
        return false;
    const GSVertex &v = vertices[1]; // (an empty one's colour and depth count too: one clear, one value)
    halfClearBoxes.clear();
    for (uint32_t i = 0; i < count; ++i)
    {
        const GSVertex &w = vertices[static_cast<size_t>(i) * 2u + 1u];
        const GSPrimGeom &g = geometry[i];
        if (g.box[2] <= g.box[0] || g.box[3] <= g.box[1])
            continue; // (nothing of it inside the scissor: submitSeries passes it by too)
        if (w.r != v.r || w.g != v.g || w.b != v.b || w.a != v.a || w.z != v.z)
            return false;
        halfClearBoxes.push_back({g.box[0], g.box[1], g.box[2], g.box[3]});
    }
    if (halfClearBoxes.empty())
        return false;
    return clearDepthHalves(st, v, halfClearBoxes.data(), halfClearBoxes.size());
}

bool Renderer::clearDepthHalves(const GSDrawState &st, const GSVertex &v, const std::array<int, 4> *boxes, size_t boxCount)
{
    const GSContext &ctx = st.context;
    const uint64_t test = ctx.test;
    const uint32_t fbw = ctx.frame.fbw;
    const uint32_t zpsm = ctx.zbuf.psm | 0x30u;
    if (g_pcEnv_PS2X_PC_NO_HALF_CLEAR || st.prim.type != GS_PRIM_SPRITE || st.prim.tme || st.prim.abe || st.prim.fge || ctx.frame.psm != GS_PSM_CT32 ||
        ctx.frame.fbmsk != 0u || (ctx.fba & 1u) != 0u || (st.scanmsk & 2u) != 0u || ctx.zbuf.zmask || (zpsm != GS_PSM_Z32 && zpsm != GS_PSM_Z24) ||
        fbw == 0u || ctx.zbuf.zbp != ctx.frame.fbp + fbw * 7u || ((test & 1u) != 0u && ((test >> 1) & 7u) != 1u) || ((test >> 14) & 1u) != 0u ||
        ((test >> 16) & 1u) == 0u || ((test >> 17) & 3u) != 1u)
        return false;
    for (size_t i = 0; i < boxCount; ++i)
    {
        const int bx0 = boxes[i][0], by0 = boxes[i][1], bx1 = boxes[i][2], by1 = boxes[i][3];
        if ((bx0 & 63) != 0 || (bx1 & 63) != 0 || (by0 & 31) != 0 || (by1 & 31) != 0 || by1 > 224 || bx1 > static_cast<int>(fbw * 64u))
            return false;
    }
    Target *z = nullptr;
    for (auto &t : targets)
        if (t->depth && t->fbp == ctx.frame.fbp && t->fbw == fbw && (t->psm == GS_PSM_Z32 || (t->psm == GS_PSM_Z24 && fbw == 8u)) && t->height >= 448u)
            z = t.get();
    if (!z)
        return false;
    const uint32_t psm = z->psm;
    const uint32_t colour = static_cast<uint32_t>(v.r) | (static_cast<uint32_t>(v.g) << 8) | (static_cast<uint32_t>(v.b) << 16) | (static_cast<uint32_t>(v.a) << 24);
    const uint32_t depthWord = static_cast<uint32_t>(std::min(std::max(static_cast<double>(v.z), 0.0), 4294967295.0));
    PageSet upper, lower;
    for (size_t i = 0; i < boxCount; ++i)
    {
        const int bx0 = boxes[i][0], by0 = boxes[i][1], bx1 = boxes[i][2], by1 = boxes[i][3];
        upper |= pagesOf(z->fbp, fbw, psm, bx0, by0, bx1, by1);
        lower |= pagesOf(z->fbp, fbw, psm, bx0, by0 + 224, bx1, by1 + 224);
    }
    const PageSet pages = upper | lower;
    int32_t ox = 0, oy = 0;
    z = resolveTarget(z->fbp, fbw, psm, true, pages, 448u, ox, oy); // (other layouts of these pages go back first)
    flushBatch();
    const bool inPass = passOpen && passDepth == z && passDs == z->image.get();
    if (!inPass)
    {
        endPass("pass end: depth clear");
        ensureCmd();
        gpuUse(z->image.get(), GpuUse::DepthTarget);
        gpuSync();
        Vulkan::RenderPassInfo rp{};
        rp.depth_stencil = &z->image->get_view();
        rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        cmd->begin_render_pass(rp);
        auditOp("depth clear pass", z->fbp);
        auditImage(z->image.get(), kAuDepthStages, kAuDepthRW);
        appliedCmd = nullptr;
        count("render passes");
    }
    else
    {
        auditOp("depth clear in the draw pass", z->fbp);
        auditAttachmentWrite(z->image.get(), kAuDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    }
    const int S = static_cast<int>(scale);
    const double zscale = depthScale(psm);
    const uint32_t mask = psm == GS_PSM_Z24 ? 0xFFFFFFu : 0xFFFFFFFFu;
    // (Boxes side by side are one rectangle: a clear is a call to the driver.)
    for (size_t i = 0; i < boxCount;)
    {
        const int bx0 = boxes[i][0], by0 = boxes[i][1], by1 = boxes[i][3];
        int bx1 = boxes[i][2];
        for (++i; i < boxCount && boxes[i][0] == bx1 && boxes[i][1] == by0 && boxes[i][3] == by1; ++i)
            bx1 = boxes[i][2];
    for (int half = 0; half < 2; ++half)
    {
        VkClearAttachment att{};
        att.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        att.clearValue.depthStencil.depth = static_cast<float>(std::min(static_cast<double>((half ? depthWord : colour) & mask) / zscale, 1.0));
        VkClearRect rect{};
        rect.rect.offset = {(ox + bx0) * S, (oy + by0 + half * 224) * S};
        rect.rect.extent = {static_cast<uint32_t>((bx1 - bx0) * S), static_cast<uint32_t>((by1 - by0) * S)};
        rect.layerCount = 1;
        cmd->clear_quad(rect, &att, 1);
    }
    }
    if (!inPass)
    {
        cmd->end_render_pass();
        appliedCmd = nullptr;
    }
    else
    {
        appliedCmd = nullptr; // (the clear binds a program of its own)
        passDirty = true;
        depthOverwritten = true; // (the next depth-tested draw waits for it: see flushBatch)
    }
    if (depthCopyOf == z->image.get())
        depthCopyOf = nullptr;
    if (psm == GS_PSM_Z24)
    {
        topBytesSet(*z, upper, colour >> 24);
        if (zpsm == GS_PSM_Z32)
            topBytesSet(*z, lower, depthWord >> 24);
    }
    z->loadedPages |= pages; // whole pages are written: no load
    z->gpuPages |= pages;
    feedbackStale |= pages;
    gpuAny |= pages;
    if ((fastTableTex & pages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    count("depth cleared by halves: sprites as clears of the depth image", boxCount);
    return true;
}

bool Renderer::runDepthCopy(const std::vector<uint64_t> &w)
{
    snapDrop();
    const uint32_t srcBase = static_cast<uint32_t>(w[1] & 0xFFFFu), dstBase = static_cast<uint32_t>((w[1] >> 16) & 0xFFFFu);
    const uint32_t fbmsk = static_cast<uint32_t>(w[1] >> 32);
    const int px0 = static_cast<int>(w[2] & 0xFFu), py0 = static_cast<int>((w[2] >> 8) & 0xFFu);
    const int px1 = static_cast<int>((w[2] >> 16) & 0xFFu), py1 = static_cast<int>((w[2] >> 24) & 0xFFu);
    if (fbmsk != 0u || px1 <= px0 || py1 <= py0 || px1 > 8 || py1 > 14)
        return false;
    const bool save = srcBase == 0x70u && dstBase == 0x150u;
    const bool restore = srcBase == 0x150u && dstBase == 0x70u;
    const bool inPlace = srcBase == 0x70u && dstBase == 0x70u;
    if (!save && !restore && !inPlace)
    {
        count("depth copies: other buffers");
        return false;
    }
    const int x0 = px0 * 64, y0 = py0 * 32, x1 = px1 * 64, y1 = py1 * 32;
    const PageSet srcPages = pagesOf(srcBase, 8u, GS_PSM_CT32, x0, y0, x1, y1);
    const PageSet dstPages = pagesOf(dstBase, 8u, GS_PSM_CT32, x0, y0, x1, y1);
    // The target holding a buffer's pages at FBW 8 (64x32 pages), and the buffer's offset in it.
    auto holder = [&](uint32_t base, const PageSet &pages, bool depth, int32_t &ox, int32_t &oy) -> Target *
    {
        Target *best = nullptr;
        for (auto &t : targets)
        {
            if (t->depth != depth || t->fbw != 8u || (depth ? !(t->psm == GS_PSM_Z24 || t->psm == GS_PSM_Z32) : t->psm != GS_PSM_CT32))
                continue;
            if ((pages & ~targetPages(*t)).any() || ((t->gpuPages | t->loadedPages) & pages).none())
                continue;
            const uint32_t delta = (base + kPages - t->fbp) % kPages;
            best = t.get();
            ox = static_cast<int32_t>((delta % 8u) * 64u);
            oy = static_cast<int32_t>((delta / 8u) * 32u);
        }
        return best;
    };
    const bool srcDepth = !restore;
    int32_t sox = 0, soy = 0, dox = 0, doy = 0;
    if (!holder(srcBase, srcPages, srcDepth, sox, soy))
    {
        count("depth copies: no source target");
        return false;
    }

    // The game's draws are replaced except the last page's into the work page 0x1C0 (its final contents: the
    // source page read as PSMZ32, alpha 0x80), which runs as it is, first: it read the source before the copy
    // wrote over it (in place). CLUT loads and TEXFLUSHes still happen.
    {
        std::vector<FxQueued> q;
        q.swap(fxQueue);
        namedForgetClut(); // (its palette loads go past namedLoadClut)
        fxOpen = false;
        const GSPrimitiveBatch *workDraw = nullptr;
        for (const FxQueued &e : q)
            if (e.kind == 0 && e.batch.state.context.frame.fbp == 0x1C0u)
                workDraw = &e.batch;
        for (const FxQueued &e : q)
        {
            if (e.kind == 1)
            {
                if (g_pcEnv_PS2X_PC_CLUT_FLUSH) // debug (no flush, as at the entry point LoadClut)
                    flushBatch();
                namedSettleLog("a native effect's palette load"); // (it reads the GS memory, after what was noted)
                loadClut(e.tex0, e.texclut);
            }
            else if (e.kind == 2)
            {
                texCacheValid = false;
                ++resolveEpoch;
            }
        }
        if (workDraw)
        {
            texCacheValid = false;
            ++resolveEpoch;
            Submit(*workDraw);
        }
        q.clear();
        if (fxQueue.empty())
            fxQueue.swap(q);
    }

    flushBatch();
    endPass("pass end: native fx");
    Target *src = holder(srcBase, srcPages, srcDepth, sox, soy);
    if (!src)
        return true; // (cannot happen: the work draw does not touch these pages)
    if (srcDepth)
        depthCopyPsm = src->psm;
    loadPages(*src, srcPages);
    ensureCmd();
    gpuSection("depth copies");
    const int S = static_cast<int>(scale);
    const int zbits = depthCopyPsm == GS_PSM_Z32 ? 32 : 24;
    // One pass of pc_depthcopy.frag into `image` (colour or depth) over the rectangle at (ox, oy) in it.
    auto pass = [&](const Vulkan::Image &image, bool toDepth, const Vulkan::Image &from, int32_t fx, int32_t fy, int32_t ox, int32_t oy)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        if (!toDepth)
        {
            rp.num_color_attachments = 1;
            rp.color_attachments[0] = &image.get_view();
            rp.load_attachments = 1u;
            rp.store_attachments = 1u;
        }
        else
        {
            rp.depth_stencil = &image.get_view();
            rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        }
        cmd->begin_render_pass(rp);
        auditOp("depth copy pass");
        if (toDepth)
            auditImage(&image, kAuDepthStages, kAuDepthRW);
        else
            auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(toDepth ? kPipeCopyDepth : kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                toDepth ? 0u : 0xFu, toDepth, toDepth, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor({{(x0 + ox) * S, (y0 + oy) * S}, {static_cast<uint32_t>((x1 - x0) * S), static_cast<uint32_t>((y1 - y0) * S)}});
        int32_t push[4] = {(fx - ox) * S, (fy - oy) * S, toDepth ? 1 : 0, zbits};
        cmd->push_constants(push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        gpuFullBarrier();
        count("render passes");
    };

    Target *dst = nullptr;
    if (save)
    {
        dst = resolveTarget(dstBase, 8u, GS_PSM_CT32, false, dstPages, static_cast<uint32_t>(y1), dox, doy);
        dst->loadedPages |= dstPages; // whole pages are written: no load
        pass(*dst->image, false, *src->image, sox, soy, dox, doy);
    }
    else if (restore)
    {
        // The depth target (made if the in-place copy or a colour draw dropped it); other layouts over these pages
        // go back to the VRAM and drop them, as for a draw.
        const Vulkan::ImageHandle from = src->image;
        dst = resolveTarget(dstBase, 8u, depthCopyPsm, true, dstPages, static_cast<uint32_t>(y1), dox, doy);
        dst->loadedPages |= dstPages;
        pass(*dst->image, true, *from, sox, soy, dox, doy);
        if (depthCopyPsm == GS_PSM_Z24)
            z24Alpha(dstBase, px0, py0, px1, py1);
    }
    else
    {
        // In place: through a scratch image (the colour target that replaces the depth target's pages may take
        // the depth image's place), then copied into the colour target.
        auto &scratch = depthCopyScratch[(static_cast<uint64_t>(src->width) << 32) | src->height];
        if (!scratch)
        {
            auto info = Vulkan::ImageCreateInfo::render_target(src->width * scale, src->height * scale, VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            scratch = createImage(info);
        }
        const Vulkan::ImageHandle sc = scratch;
        pass(*sc, false, *src->image, sox, soy, sox, soy);
        dst = resolveTarget(dstBase, 8u, GS_PSM_CT32, false, dstPages, static_cast<uint32_t>(y1), dox, doy);
        dst->loadedPages |= dstPages;
        ensureCmd();
        gpuFullBarrier();
        auditOp("depth copy: scratch to colour target", dst->fbp);
        auditImage(sc.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        auditImage(dst->image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        cmd->copy_image(*dst->image, *sc, {(x0 + dox) * S, (y0 + doy) * S, 0}, {(x0 + sox) * S, (y0 + soy) * S, 0},
                        {static_cast<uint32_t>((x1 - x0) * S), static_cast<uint32_t>((y1 - y0) * S), 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        gpuFullBarrier();
    }
    dst->gpuPages |= dstPages;
    feedbackStale |= dstPages;
    gpuAny |= dstPages;
    if ((fastTableTex & dstPages).any())
        dropFastTable();
    if (!dst->depth)
        ++dst->alphaEpoch; // the save writes A = 0x80 outside any stencil
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    count("depth copies: pages", static_cast<uint64_t>(dstPages.count()));
    count(save ? "depth copies: save" : restore ? "depth copies: restore" : "depth copies: in place");
    return true;
}

bool Renderer::runFx(const std::vector<uint64_t> &w)
{
    snapDrop();
    // (The operations read by the reader the game side uses too: runtime/gs/native_fx_ops.h.)
    nativefx::Parsed fx;
    if (!nativefx::parse(w.data(), w.size(), fx))
    {
        if (fx.badFunc != 0u)
        {
            char what[96];
            std::snprintf(what, sizeof(what), "native fx: unsupported operation %06x (position %zu)", fx.badFunc, fx.badAt);
            count(std::string(what));
        }
        return false;
    }
    const uint32_t srcBase = fx.srcBase, dstBase = fx.dstBase, work = fx.work, first = fx.first, last = fx.last;
    auto gpu = std::make_shared<FxGpu>();
    const int nSteps = fx.nSteps;
    for (int i = 0; i < fx.nPals; ++i)
        fxPalette(work, fx.palOf[i], gpu->palBase[i]);
    for (int i = 0; i < nSteps; ++i)
        for (int k = 0; k < 3; ++k)
            gpu->steps[i][k] = fx.steps[i][k];
    const bool abe = fx.abe, destSwap = fx.destSwap, usesSource = fx.usesSource;
    const uint64_t alpha = fx.alpha;
    const uint32_t fbmsk = fx.fbmsk, out = fx.out;

    FxPass pass;
    pass.gpu = gpu;
    pass.srcBase = srcBase;
    pass.dstBase = dstBase;
    pass.first = first;
    pass.last = last;
    pass.usesSource = usesSource;
    pass.destSwap = destSwap;
    pass.abe = abe;
    pass.alpha = alpha;
    pass.fbmsk = fbmsk;
    gpu->head[0] = nSteps;
    gpu->head[3] = static_cast<int32_t>(out);
    if (mist.active && mistRun(w, fx, *gpu))
        return true;
    fxDrawPages(pass);
    return true;
}

// [legendia] The CLUTs a pass looks up (`used`: a bit per palBase), as numbers in gpu.tab: read from the host copy of
// the GS memory, where the game's transfers put them. False when a page of theirs is not known there (something drew
// on it).
bool Renderer::fxTables(FxGpu &gpu, uint32_t used)
{
    PageSet pals;
    for (uint32_t i = 0; i < 4u; ++i)
        if (used & (1u << i))
            pals.set((static_cast<uint32_t>(gpu.palBase[i]) >> 5) % kPages);
    if ((namedLogPages & pals).any())
        namedSettleLog("a native effect reads its pages");
    syncPagesToVram(pals);
    if (!clutMap || (pals & ~hostValid).any())
        return false;
    // (A table is a CSM1 CLUT of 256 entries at the start of its page: entry k's place as a CLUT load reads it.)
    const ClutPlaces &cp = clutPlaces(GS_PSM_CT32, false);
    const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
    for (uint32_t i = 0; i < 4u; ++i)
    {
        if (!(used & (1u << i)))
            continue;
        const uint32_t first = static_cast<uint32_t>(gpu.palBase[i]) << cp.shift;
        for (uint32_t k = 0; k < 256u; ++k)
            gpu.tab[i][k] = words[(first + cp.at[k]) & 0xFFFFFu];
    }
    return true;
}

// [legendia] The field's mist (FUN_002245b0; legendia/native_effects.cpp says what the game draws). The game works a
// density out on the work buffer at page 0x150: R filled with a level and scaled by a weight looked up from the depth
// (a library run that also leaves the weight in the alpha), drifting clouds drawn into G times that alpha, G looked up
// into the alpha (a run), R raised by the alpha's part of it, and R looked up into a colour and a weight that is
// mixed over the frame (a run). As the game's draws that was 14 draws over the whole buffer and three copies of it.
// Here: one pass writes the work buffer (R, G = 0 and the alpha at once), the clouds' sprites are drawn as they come,
// and one pass lays the result over the frame, reading the work buffer; without clouds one pass works the density out
// from the depth where the frame takes it and the work buffer is not written at all. Each sub-pixel of an image has
// its own depth and takes its own density. What the work buffer holds afterwards is not what the game's draws left
// (R before it was raised, the first alpha; nothing without clouds): nothing reads it.
// PS2X_FX_MIST_SPRITES=1 (debug): the dropped sprites drawn and the runs as library passes, the game's own order.
bool Renderer::runMist(uint64_t w)
{
    const uint32_t part = static_cast<uint32_t>(w & 0xFFu);
    if (part == 0u)
    {
        mist = Mist{};
        mist.active = true;
        mist.fill = true;
        mist.level = static_cast<uint32_t>((w >> 8) & 0xFFu);
        mist.clouds = ((w >> 16) & 1u) != 0u;
        return true;
    }
    if (part == 1u)
    {
        if (!mist.written)
            mistFlat(1u);
        return true;
    }
    if (part == 2u)
    {
        if (mist.written && mist.cloudAlpha)
            mist.boost = true;
        else
            mistFlat(2u);
        return true;
    }
    return false;
}

// One of the mist's sprites over the whole work buffer, as the game draws it (PRIM sprite with ABE, the colour only):
// part 0 the fill of R with the level (ALPHA 0x2A: Cs), 1 the clear of G (0x44 with alpha 0x80), 2 R raised
// (0x59: Cd * Ad + Cd).
void Renderer::mistFlat(uint32_t part)
{
    GSPrimitiveBatch b{};
    b.vertexCount = 2;
    GSDrawState &st = b.state;
    st.prim.type = GS_PRIM_SPRITE;
    st.prim.abe = true;
    st.prim.fst = true;
    st.context.frame.fbp = 0x150u;
    st.context.frame.fbw = 8u;
    st.context.frame.psm = GS_PSM_CT32;
    st.context.frame.fbmsk = part == 1u ? 0xFFFF00FFu : 0xFFFFFF00u;
    st.context.zbuf.zmask = true;
    st.context.scissor.x0 = 0;
    st.context.scissor.x1 = 511;
    st.context.scissor.y0 = 0;
    st.context.scissor.y1 = 447;
    st.context.alpha = part == 0u ? 0x2Aull : part == 1u ? 0x44ull : 0x59ull;
    st.colclamp = 1;
    for (int i = 0; i < 2; ++i)
    {
        b.vertices[i] = GSVertex{};
        b.vertices[i].x = i ? 512.0f : 0.0f;
        b.vertices[i].y = i ? 448.0f : 0.0f;
        b.vertices[i].r = part == 0u ? static_cast<uint8_t>(mist.level) : 0u;
        b.vertices[i].a = part == 1u ? 0x80u : 0u;
    }
    Submit(b);
    flushBatch();
    count("native fx: the mist's sprites drawn as the game's");
}

// A library run while the mist is being drawn: true when it is taken here (drawn as the mist's own pass, or kept
// for it).
bool Renderer::mistRun(const std::vector<uint64_t> &w, const nativefx::Parsed &fx, FxGpu &gpu)
{
    static const bool s_sprites = std::getenv("PS2X_FX_MIST_SPRITES") != nullptr; // debug: the game's own order
    auto step = [&](int i, int32_t op, int32_t how, uint32_t keep)
    { return fx.steps[i][0] == op && fx.steps[i][1] == how && static_cast<uint32_t>(fx.steps[i][2]) == keep; };
    const bool whole = fx.first == 0u && fx.last == 111u && fx.abe && fx.out == 0u && fx.usesSource;
    // The three runs as the game's code has them (FUN_00225140, FUN_00225460, FUN_00225b90).
    const bool density = whole && fx.srcBase == 0x70u && fx.dstBase == 0x150u && fx.nSteps == 4 && fx.nPals == 3 && step(0, 1, 0x100, 0xFF000000u) &&
                         step(1, 1, 0x1201, 0xFF000000u) && step(2, 3, 0x10, 0xFF000000u) && step(3, 2, 0x2000, 0u) && fx.alpha == 0x89u &&
                         fx.fbmsk == 0x00FFFF00u && fx.destSwap;
    const bool weight = whole && fx.srcBase == 0x150u && fx.dstBase == 0x150u && fx.nSteps == 1 && fx.nPals == 1 && step(0, 1, 0x100, 0u) &&
                        fx.alpha == 0xAAu && fx.fbmsk == 0x00FFFFFFu && !fx.destSwap;
    const bool over = whole && fx.srcBase == 0x150u && fx.dstBase == 0xE0u && fx.nSteps == 1 && fx.nPals == 1 && step(0, 1, 0, 0u) && fx.alpha == 0x44u &&
                      fx.fbmsk == 0xFF000000u && !fx.destSwap;
    // The run as a library pass: what was put off before it is drawn first.
    auto plain = [&](const char *why) -> bool
    {
        if (mist.fill)
            mistFlat(0u);
        mist.fill = false;
        if (mist.depth)
        {
            mist.depth = false;
            const bool was = mist.active;
            mist.active = false;
            const std::vector<uint64_t> words = std::move(mist.densityWords);
            runFx(words);
            mist.active = was;
        }
        if (why)
            count(std::string("native fx: the mist as library passes: ") + why);
        if (over)
            mist.active = false;
        return false;
    };
    if (s_sprites)
        return plain(nullptr);
    if (density && mist.fill && !mist.written && !mist.depth)
    {
        if (!fxTables(gpu, 7u))
            return plain("a table's page is drawn on");
        std::memcpy(mistTab[0], gpu.tab[0], sizeof(mistTab[0]) * 3u);
        // debug PS2X_FX_MIST_NO_FOLD=1: the work buffer written without clouds too (the same pictures by two passes).
        static const bool s_noFold = std::getenv("PS2X_FX_MIST_NO_FOLD") != nullptr;
        if (!mist.clouds && !s_noFold)
        {
            mist.depth = true;
            mist.densityWords = w;
            mist.fill = false;
            return true;
        }
        if (!mistPass(0))
            return plain("no depth image");
        mist.fill = false;
        mist.written = true;
        count("native fx: the mist's density written in one pass");
        return true;
    }
    if (weight && mist.written && !mist.cloudAlpha && fxTables(gpu, 1u))
    {
        std::memcpy(mistTab[3], gpu.tab[0], sizeof(mistTab[3]));
        mist.cloudAlpha = true;
        return true;
    }
    if (over && (mist.written || mist.depth) && fxTables(gpu, 1u))
    {
        // (The weight's table, when it was kept, is this one: both runs name table 0x11, sent once a picture.)
        std::memcpy(mistTab[3], gpu.tab[0], sizeof(mistTab[3]));
        if (mistPass(mist.depth ? 2 : 1))
        {
            count(mist.depth ? "native fx: the mist laid over the frame from the depth in one pass" : "native fx: the mist laid over the frame in one pass");
            mist.active = false;
            return true;
        }
    }
    if (mist.cloudAlpha)
    {
        // (Cannot be drawn after all: the weight's run and the raise it stood for were not made. Said, not hidden.)
        count("native fx: THE MIST'S LAST PASS COULD NOT BE DRAWN");
        std::fprintf(stderr, "[pc renderer] native fx: the mist's last pass could not be drawn (the clouds are lost in this picture)\n");
    }
    return plain("a run that is not one of the three, or one that could not be drawn");
}

// One pass of the mist (pc_depthcopy.frag modes 30 to 32): 0 the density into the work buffer, 1 the frame from
// the work buffer, 2 the frame from the depth. False when the depth is not held by a target.
bool Renderer::mistPass(int kind)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const PageSet depthPages = pagesOf(0x70u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    const PageSet workPages = pagesOf(0x150u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    const PageSet framePages = pagesOf(0xE0u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    const int S = static_cast<int>(scale);
    Vulkan::ImageHandle from;
    int32_t sox = 0, soy = 0, dox = 0, doy = 0;
    float zscale = 16777216.0f;
    if (kind != 1)
    {
        Target *depth = nullptr;
        for (auto &t : targets)
        {
            if (!t->depth || t->fbw != 8u || !(t->psm == GS_PSM_Z24 || t->psm == GS_PSM_Z32))
                continue;
            if ((depthPages & ~targetPages(*t)).any() || ((t->gpuPages | t->loadedPages) & depthPages).none())
                continue;
            const uint32_t delta = (0x70u + kPages - t->fbp) % kPages;
            depth = t.get();
            sox = static_cast<int32_t>((delta % 8u) * 64u);
            soy = static_cast<int32_t>((delta / 8u) * 32u);
        }
        if (!depth)
            return false;
        loadPages(*depth, depthPages);
        from = depth->image;
        zscale = static_cast<float>(depthScale(depth->psm));
    }
    else
    {
        Target *work = resolveTarget(0x150u, 8u, GS_PSM_CT32, false, workPages, 448u, sox, soy);
        loadPages(*work, workPages);
        from = work->image;
    }
    Target *dst = resolveTarget(kind == 0 ? 0x150u : 0xE0u, 8u, GS_PSM_CT32, false, kind == 0 ? workPages : framePages, 448u, dox, doy);
    loadPages(*dst, kind == 0 ? workPages : framePages);
    // The four tables as an image (made again when one changes: table 0x10 only with a light, which is not drawn here).
    {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < 4u; ++i)
            for (uint32_t k = 0; k < 256u; ++k)
                h = (h ^ mistTab[i][k]) * 1099511628211ull;
        if (!mistTables || h != mistTablesHash)
        {
            Vulkan::ImageInitialData init{mistTab, 0, 0};
            mistTables = createImage(Vulkan::ImageCreateInfo::immutable_2d_image(256, 4, VK_FORMAT_R8G8B8A8_UNORM), &init);
            mistTablesHash = h;
            count("native fx: the mist's tables made as an image");
        }
    }
    ensureCmd();
    gpuSection("mist");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    } push{};
    push.a[0] = (sox - dox) * S;
    push.a[1] = (soy - doy) * S;
    push.a[2] = 30 + kind;
    std::memcpy(&push.a[3], &zscale, 4);
    push.b[0] = static_cast<int32_t>(mist.level);
    push.b[1] = (mist.boost ? 1 : 0) | (mist.cloudAlpha ? 2 : 0);
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.num_color_attachments = 1;
    rp.color_attachments[0] = &dst->image->get_view();
    rp.load_attachments = 1u;
    rp.store_attachments = 1u;
    cmd->begin_render_pass(rp);
    auditOp("mist pass", dst->fbp);
    auditImage(dst->image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
    auditImage(from.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    auditImage(mistTables.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
    if (kind == 0) // R, G and A written, B kept
        applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xBu, false, false, VK_COMPARE_OP_ALWAYS));
    else // Cs * As + Cd * (1 - As) on R, G, B: the shader gives Cs * As and As
        applyPipe(*cmd, pipeKey(kPipeCopyColor, true, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0x7u, false, false, VK_COMPARE_OP_ALWAYS));
    cmd->set_texture(0, 0, from->get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_texture(0, 1, mistTables->get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_scissor({{dox * S, doy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}});
    cmd->push_constants(&push, 0, sizeof(push));
    cmd->draw(3);
    cmd->end_render_pass();
    appliedCmd = nullptr;
    count("render passes");
    gpuFullBarrier();
    const PageSet &written = kind == 0 ? workPages : framePages;
    dst->gpuPages |= written;
    feedbackStale |= written;
    gpuAny |= written;
    if ((fastTableTex & written).any())
        dropFastTable();
    if (kind == 0)
        ++dst->alphaEpoch; // (the alpha written outside any stencil)
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

void Renderer::fxDrawPages(const FxPass &f)
{
    const std::shared_ptr<FxGpu> &gpu = f.gpu;
    const uint32_t srcBase = f.srcBase, fbw = f.fbw;
    // The source buffer (pages srcBase + strip): the target that holds it (depth: the Z layout, whose page read as
    // bytes is the colour layout with its quadrants swapped), else the VRAM.
    PageSet srcPages;
    if (f.srcPages != 0u)
        for (uint32_t k = 0; k < f.srcPages; ++k)
            srcPages.set((srcBase + k) % kPages);
    else
        for (uint32_t k = f.first; k <= f.last; ++k)
            srcPages.set((srcBase + k) % kPages);
    Target *srcT = nullptr;
    int32_t sdx = 0, sdy = 0;
    bool srcZ = false;
    if (f.usesSource)
    {
        for (auto &t : targets)
        {
            if (t->fbw != fbw || (t->gpuPages & srcPages).none())
                continue;
            const uint32_t delta = (srcBase + kPages - t->fbp) % kPages;
            const PageDims d = pageDims(t->psm);
            if (d.w != 64u || d.h != 32u || delta >= (t->height / 32u) * fbw)
                continue;
            // (Another target with newer GPU writes of these pages: its pages go back and the read is from the VRAM.)
            bool newer = false;
            for (auto &o : targets)
                if (o.get() != t.get() && (o->gpuPages & srcPages & ~t->gpuPages).any())
                    newer = true;
            if (newer)
                continue;
            srcT = t.get();
            sdx = static_cast<int32_t>((delta % fbw) * 64u);
            sdy = static_cast<int32_t>((delta / fbw) * 32u);
        }
        if (srcT)
        {
            loadPages(*srcT, srcPages);
            srcZ = srcT->depth;
            gpu->head[1] = srcT->depth ? 1 : 0;
            const float zscale = static_cast<float>(depthScale(srcT->psm));
            std::memcpy(&gpu->src[3], &zscale, 4);
        }
        else
        {
            syncPagesToVram(srcPages);
            gpu->head[1] = 3;
            gpu->src[0] = static_cast<int32_t>(srcBase * 32u);
            gpu->src[1] = static_cast<int32_t>(fbw);
            count("native fx: source from VRAM");
        }
    }
    gpu->head[2] = (f.usesSource && srcZ != f.destSwap) ? 1 : 0;
    gpu->off[2] = sdx;
    gpu->off[3] = sdy;

    FxSetup setup;
    setup.gpu = gpu;
    setup.src = (srcT && gpu->head[1] <= 1) ? srcT->image : Vulkan::ImageHandle{};
    setup.srcTarget = srcT;
    GSPrimitiveBatch b{};
    b.vertexCount = 2;
    GSDrawState &st = b.state;
    st.prim.type = GS_PRIM_SPRITE;
    st.prim.tme = true;
    st.prim.fst = true;
    st.prim.abe = f.abe;
    st.context.frame.fbp = f.dstBase;
    st.context.frame.fbw = fbw;
    st.context.frame.psm = GS_PSM_CT32;
    st.context.frame.fbmsk = f.fbmsk;
    st.context.zbuf.zmask = true;
    st.context.scissor.x0 = 0;
    st.context.scissor.x1 = static_cast<uint16_t>(fbw * 64u - 1u);
    st.context.scissor.y0 = 0;
    st.context.scissor.y1 = static_cast<uint16_t>((f.last / fbw + 1u) * 32u - 1u);
    st.context.tex0.tbp0 = srcBase * 32u;
    st.context.tex0.tbw = fbw;
    st.context.tex0.tw = 9;
    st.context.tex0.th = 9;
    st.context.tex0.tfx = 1; // DECAL
    st.context.tex0.tcc = 1;
    st.context.alpha = f.alpha;
    st.colclamp = 1;
    // [legendia] What the pass reads from the GS memory: its palettes' pages (a table's, for the wobble), and its
    // source when no target holds it. What was noted for the textures (textures/named.cpp) is carried out only when
    // it writes one of them.
    {
        PageSet reads;
        for (int i = 0; i < 4; ++i)
            reads.set((static_cast<uint32_t>(gpu->palBase[i]) >> 5) % kPages);
        if (gpu->head[1] == 3)
            reads |= srcPages;
        if ((namedLogPages & reads).any())
            namedSettleLog("a native effect reads its pages");
        setup.readsChecked = true;
    }
    // [legendia] The CLUTs as numbers: a pass's lookups read their 256 entries from the pass's own data when the
    // host copy holds the CLUTs' pages (they are transfers of the game's; nothing drew there), instead of each
    // pixel finding its entry's place in the GS memory. PS2X_FX_NO_TABLES=1: from the VRAM as before.
    gpu->head[0] &= ~2048;
    static const bool s_noTables = std::getenv("PS2X_FX_NO_TABLES") != nullptr;
    if (!s_noTables && clutMap && (gpu->head[0] & (256 | 1024)) == 0)
    {
        uint32_t used = 0;
        for (int i = 0; i < (gpu->head[0] & 255) && i < 8; ++i)
            if (gpu->steps[i][0] == 1 || gpu->steps[i][0] == 2)
                used |= 1u << ((gpu->steps[i][1] >> 12) & 3);
        if (used != 0u && fxTables(*gpu, used))
        {
            gpu->head[0] |= 2048;
            count("native fx: passes with their CLUTs as numbers");
        }
        else if (used != 0u)
            count("native fx: passes with their CLUTs from the VRAM");
    }
    fxSetup = &setup;
    for (uint32_t k = f.first; k <= f.last; ++k)
    {
        const float x = static_cast<float>((k % fbw) * 64u), y = static_cast<float>((k / fbw) * 32u);
        b.vertices[0] = GSVertex{};
        b.vertices[0].x = x;
        b.vertices[0].y = y;
        b.vertices[1] = GSVertex{};
        b.vertices[1].x = x + (f.onePixel ? 1.0f : 64.0f);
        b.vertices[1].y = y + (f.onePixel ? 1.0f : 32.0f);
        if (f.texels) // (1/16 texel: the buffer's pixel centres)
        {
            b.vertices[0].u = static_cast<uint16_t>(static_cast<uint32_t>(x) * 16u + 8u);
            b.vertices[0].v = static_cast<uint16_t>(static_cast<uint32_t>(y) * 16u + 8u);
            b.vertices[1].u = static_cast<uint16_t>(b.vertices[0].u + 64u * 16u);
            b.vertices[1].v = static_cast<uint16_t>(b.vertices[0].v + 32u * 16u);
        }
        Submit(b);
    }
    flushBatch();
    fxSetup = nullptr;
}

// [legendia] The battle transition's bright-pass (legendia/native_effects.cpp, kOpStarBright): the game runs it page
// by page of a quarter-size buffer, each page read as 8-bit indices through three CLUTs into work pages, those
// added, and the sum through a fourth CLUT back over the page: 258 sprites per page, 7 224 per frame, with a page
// load, a carry or a copy between most of them. It is a function of each pixel alone:
//     rgb = clut0[min(2 * min(clut2[r].r + clut3[g].r, 255), 255)].rgb, alpha kept
// so it is one pass over the buffer here, in place (the shader reads the copy of the target taken before the draw).
// Every sub-pixel takes its GS pixel's value, as the sprites gave it: with a value of its own for each, the streaks
// showed a raster of dots at scale 4, since the draws before and after give a GS pixel's first sub-pixel the GS's
// sampling point and the others their own, and this curve makes the small difference a large one.
bool Renderer::runStarBright(uint64_t w)
{
    snapDrop();
    const uint32_t base = static_cast<uint32_t>(w & 0xFFFFu), fbw = static_cast<uint32_t>((w >> 16) & 0xFFu);
    const uint32_t cols = static_cast<uint32_t>((w >> 24) & 0xFFu), rows = static_cast<uint32_t>((w >> 32) & 0xFFu);
    const uint32_t work = static_cast<uint32_t>((w >> 40) & 0xFFFFu);
    if (fbw == 0u || cols != fbw || rows == 0u || cols * rows > 112u)
        return false;
    if (star.own)
    {
        if (star.stage == 1 && base == 0x70u && fbw == 4u && rows == 7u && starBright(work, 0u))
            return true;
        starFlush("the bright pass");
    }
    auto gpu = std::make_shared<FxGpu>();
    fxPalette(work, 2u, gpu->palBase[0]);
    fxPalette(work, 3u, gpu->palBase[1]);
    fxPalette(work, 0u, gpu->palBase[2]);
    // op, dst | src << 4 | byte << 8 | palette << 12, keep mask
    const int32_t steps[5][2] = {{1, 0 | (0 << 8) | (0 << 12)},  // W0 = clut2[red]
                                 {1, 1 | (1 << 8) | (1 << 12)},  // W1 = clut3[green]
                                 {3, 0 | (1 << 4)},              // W0 += W1
                                 {3, 0 | (0 << 4)},              // W0 += W0
                                 {2, 2 | (0 << 4) | (2 << 12)}}; // W2 = clut0[red of W0]
    for (int i = 0; i < 5; ++i)
    {
        gpu->steps[i][0] = steps[i][0];
        gpu->steps[i][1] = steps[i][1];
    }
    gpu->head[0] = 5 | 512;
    gpu->head[3] = 2;
    FxPass pass;
    pass.gpu = gpu;
    pass.srcBase = pass.dstBase = base;
    pass.fbw = fbw;
    pass.first = 0u;
    pass.last = cols * rows - 1u;
    pass.fbmsk = 0xFF000000u;
    fxDrawPages(pass);
    return true;
}

// [legendia] The wobble of the field's haze (FUN_0014f4b0, kOpWobble; legendia/native_effects.cpp): the game draws every
// 16 x 16 tile of a 256 x 224 copy of the picture over itself, as an 8-bit texture of 16 x 16 bytes whose palette is the
// tile's own 256 pixels: 224 sprites, each with a palette read from a drawn picture. It is a function of each pixel:
//     rgb = the pixel of the same tile that the table names for this place in the tile, alpha kept
// so it is one pass over the buffer here, in place (the shader reads the copy of the target taken before the draw).
// The table is read from GS memory, where the game's packet put it.
bool Renderer::runWobble(uint64_t w)
{
    snapDrop();
    const uint32_t base = static_cast<uint32_t>(w & 0xFFFFu), fbw = static_cast<uint32_t>((w >> 16) & 0xFFu);
    const uint32_t cols = static_cast<uint32_t>((w >> 24) & 0xFFu), rows = static_cast<uint32_t>((w >> 32) & 0xFFu);
    const uint32_t table = static_cast<uint32_t>((w >> 40) & 0xFFFFu) % kPages;
    if (fbw == 0u || cols != fbw || rows == 0u || cols * rows > 112u)
        return false;
    auto gpu = std::make_shared<FxGpu>();
    PageSet p;
    p.set(table);
    namedSettleLog("the wobble's table");
    syncPagesToVram(p);
    gpu->palBase[0] = static_cast<int32_t>(table * 32u);
    gpu->head[0] = 1024; // no steps: the source's pixels the table names
    gpu->head[3] = 0;
    FxPass pass;
    pass.gpu = gpu;
    pass.srcBase = pass.dstBase = base;
    pass.fbw = fbw;
    pass.first = 0u;
    pass.last = cols * rows - 1u;
    pass.fbmsk = 0xFF000000u;
    pass.texels = true;
    fxDrawPages(pass);
    return true;
}

// [legendia] The star effect's streaks (kOpStarStreaks; legendia/native_effects.cpp says what the game draws): six
// directions of four passes of five shifted layers each, between two work buffers, and each direction's result drawn
// up over the frame. The game does it with 480 sprites of 64 x 224 and six full-screen ones into GS memory; drawn so
// into images at four times the resolution it was 16 times the pixels for a picture that has no detail finer than the
// buffers' own. Here: the two work buffers are images of the effect's own at 256 x 224, each pass is one draw whose
// shader sums the five layers, and the results are drawn up over the frame's image with the same bilinear weights, at
// whatever resolution the frame has. The numbers are the GS's (bilinear in 1/16, the products rounded down), so at
// resolution 1 the picture is the sprites' picture.
// The six directions' results are kept one under the other in the second image (256 x 1344) and laid over the frame
// in one pass that adds their sum (2026-12-19; six passes over the whole frame before): a saturating add of each in
// turn and one of the sum give the same number.
// The game's work buffers in GS memory (pages 0x8C and 0xA8) are not written: nothing reads them but the effect.
bool Renderer::runStarStreaks(const std::vector<uint64_t> &w)
{
    using namespace nativefx;
    const uint32_t nTaps = kStreakDirs * kStreakPasses * kStreakTaps;
    if (w.size() != 2u + nTaps)
        return false;
    snapDrop();
    const uint32_t brightBase = static_cast<uint32_t>(w[1] & 0xFFFFu), frameBase = static_cast<uint32_t>((w[1] >> 48) & 0xFFFFu);
    const int kW = 256, kH = 224;
    flushBatch();
    endPass("pass end: native fx");
    // The bright buffer (FBW 4): the target that holds it, as it is; else its pages from GS memory.
    const PageSet brightPages = pagesOf(brightBase, 4u, GS_PSM_CT32, 0, 0, kW, kH);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 2 * kW, 2 * kH);
    int32_t sox = 0, soy = 0, dox = 0, doy = 0;
    // The chain's own image when it got this far there (2026-12-19); else the game's buffer, as before.
    if (star.own && star.stage != 4)
        starFlush("the streaks before the normalisation");
    const bool own = star.own;
    star.own = false;
    Target *src = nullptr;
    if (!own)
    {
        for (auto &t : targets)
        {
            if (t->depth || t->fbw != 4u || t->psm != GS_PSM_CT32 || (brightPages & ~targetPages(*t)).any() || ((t->gpuPages | t->loadedPages) & brightPages).none())
                continue;
            const uint32_t delta = (brightBase + kPages - t->fbp) % kPages;
            src = t.get();
            sox = static_cast<int32_t>((delta % 4u) * 64u);
            soy = static_cast<int32_t>((delta / 4u) * 32u);
        }
        if (!src)
        {
            src = resolveTarget(brightBase, 4u, GS_PSM_CT32, false, brightPages, static_cast<uint32_t>(kH), sox, soy);
            count("native fx: star streaks: the bright buffer from GS memory");
        }
        loadPages(*src, brightPages);
    }
    else
        count("native fx: star streaks from the chain's own image");
    const Vulkan::ImageHandle srcImage = own ? starImage[2] : src->image; // (resolving the frame may drop other layouts)
    Target *dst = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, static_cast<uint32_t>(2 * kH), dox, doy);
    loadPages(*dst, framePages);
    for (uint32_t i = 0; i < 2u; ++i)
        if (Vulkan::ImageHandle &img = streakImage[i]; !img)
        {
            auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(kW), static_cast<uint32_t>(kH) * (i ? kStreakDirs : 1u),
                                                               VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            img = createImage(info);
        }
    ensureCmd();
    gpuSection("star streaks");
    const int S = static_cast<int>(scale);
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    // One pass of pc_depthcopy.frag: mode 2 (five layers of `from` into a work buffer) or 29 (the six results over the
    // frame). `keep`: what the image holds outside the scissor or under the blend is needed.
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, const Push &push, bool add, bool keep, VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = keep ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("star streak pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(kPipeCopyColor, add, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 0x7u, false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    const VkRect2D whole{{0, 0}, {static_cast<uint32_t>(kW), static_cast<uint32_t>(kH)}};
    const Vulkan::Image &A = *streakImage[0], &B = *streakImage[1]; // (B: the directions' results, one under the other)
    for (uint32_t d = 0; d < kStreakDirs; ++d)
    {
        const int32_t row = static_cast<int32_t>(d) * kH; // where this direction's B starts
        for (uint32_t p = 0; p < kStreakPasses; ++p)
        {
            Push push{};
            const bool fromBright = p == 0u, toB = (p & 1u) != 0u;
            push.a[0] = fromBright ? sox : 0;
            push.a[1] = fromBright ? soy : toB ? 0 : row;
            push.a[2] = 2;
            push.a[3] = fromBright && !own ? S : 1;
            for (uint32_t t = 0; t < kStreakTaps; ++t)
            {
                const uint64_t v = w[2u + (d * kStreakPasses + p) * kStreakTaps + t];
                push.tap[t][0] = static_cast<int16_t>(v & 0xFFFFu);
                push.tap[t][1] = static_cast<int16_t>((v >> 16) & 0xFFFFu) + (toB ? row * 16 : 0); // (the pixel counted from B's start)
                push.tap[t][2] = static_cast<int32_t>((v >> 32) & 0xFFFFFFu);
                push.tap[t][3] = static_cast<int32_t>((v >> 56) & 0xFFu);
            }
            // A = layers of the bright buffer; B = layers of A; A += layers of B; B += layers of A.
            pass(toB ? B : A, fromBright ? *srcImage : toB ? A : B, push, p >= 2u, p >= 2u || toB,
                 toB ? VkRect2D{{0, row}, {static_cast<uint32_t>(kW), static_cast<uint32_t>(kH)}} : whole);
        }
    }
    // debug PS2X_FX_STAR_SIX=1: each result over the frame in a pass of its own (mode 3), as it was; the reference
    // the one pass is compared with.
    static const bool s_six = std::getenv("PS2X_FX_STAR_SIX") != nullptr;
    for (uint32_t d = 0; d < (s_six ? kStreakDirs : 1u); ++d)
    {
        Push push{};
        push.a[1] = s_six ? static_cast<int32_t>(d) * kH : 0;
        push.a[2] = s_six ? 3 : 29;
        push.a[3] = 1;
        push.b[0] = dox;
        push.b[1] = doy;
        push.b[2] = S;
        pass(*dst->image, B, push, true, true, {{dox * S, doy * S}, {static_cast<uint32_t>(2 * kW * S), static_cast<uint32_t>(2 * kH * S)}});
    }
    gpuFullBarrier();
    // The frame's RGB was written (its alpha kept: FBMSK).
    dst->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The battles' shadows (legendia/native_effects.cpp says what the game draws per figure, and why).
//
// The game keeps a second copy of the depth buffer for them, as colour in the buffer at page 0x150: the depth buffer
// is copied there before the first figure, every figure's depth is saved into it (each figure clears the depth buffer
// under itself first), and it is copied back after the last one. Here that copy is a depth image of the renderer's own
// (shadowDepth): no buffer of GS memory, no change of layout, and the saves are depth writes. The buffer at page
// 0x150 is not written at all, so its other use in the same picture (256 wide, the shadows' colour) no longer meets a
// 512-wide layout of the same pages.

// The depth target holding the buffer at page 0x70 (FBW 8) over `pages`, and the buffer's offset in it; made from GS
// memory if there is none.
Target *Renderer::shadowZ(const PageSet &pages, uint32_t rows, int32_t &ox, int32_t &oy)
{
    Target *z = nullptr;
    for (auto &t : targets)
    {
        if (!t->depth || t->fbw != 8u || !(t->psm == GS_PSM_Z24 || t->psm == GS_PSM_Z32) || (pages & ~targetPages(*t)).any() ||
            ((t->gpuPages | t->loadedPages) & pages).none())
            continue;
        const uint32_t delta = (0x70u + kPages - t->fbp) % kPages;
        z = t.get();
        ox = static_cast<int32_t>((delta % 8u) * 64u);
        oy = static_cast<int32_t>((delta / 8u) * 32u);
    }
    if (!z)
    {
        z = resolveTarget(0x70u, 8u, depthCopyPsm, true, pages, rows, ox, oy);
        count("native fx: shadow: the depth from GS memory");
    }
    depthCopyPsm = z->psm;
    return z;
}

// One pass: the depth of `src` written into `dst` over a rectangle (image pixels; the two images share coordinates);
// with `frame`, only where the frame's alpha is under 0x80 (ax, ay: the frame's pixel minus this pixel).
void Renderer::shadowCopy(const Vulkan::Image &dst, const Vulkan::Image &src, const Vulkan::Image *frame, int x, int y, int w, int h, int ax, int ay)
{
    ensureCmd();
    gpuSection("shadows");
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.depth_stencil = &dst.get_view();
    rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
    cmd->begin_render_pass(rp);
    auditOp("shadow depth pass");
    auditImage(&dst, kAuDepthStages, kAuDepthRW);
    auditImage(&src, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (frame)
        auditImage(frame, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
    applyPipe(*cmd, pipeKey(kPipeCopyDepth, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0u, true, true, VK_COMPARE_OP_ALWAYS));
    cmd->set_texture(0, 0, (frame ? *frame : src).get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_texture(0, 1, src.get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_scissor({{x, y}, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)}});
    const int32_t push[8] = {ax, ay, 8, 0, 0, 0, frame ? 1 : 0, 0};
    cmd->push_constants(push, 0, sizeof(push));
    cmd->draw(3);
    cmd->end_render_pass();
    appliedCmd = nullptr;
    gpuFullBarrier();
    count("render passes");
}

// Before the first figure (kOpShadowListBegin; the game's FUN_00148730(3, 4): 112 pages drawn through a work page):
// the depth copied to the second depth image. After the last one (kOpShadowListEnd; FUN_001486c0(4, 3)): copied back.
bool Renderer::runShadowList(bool end, bool nativeEnd)
{
    snapDrop();
    if (end && (!shadowList || !shadowDepth))
    {
        count("native fx: shadow: the list's end without its begin");
        return false;
    }
    flushBatch();
    endPass("pass end: native fx");
    const PageSet pages = pagesOf(0x70u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t ox = 0, oy = 0;
    Target *z = shadowZ(pages, 448u, ox, oy);
    const int S = static_cast<int>(scale);
    if (!end)
    {
        loadPages(*z, pages);
        const Vulkan::ImageHandle zi = z->image;
        if (!shadowDepth || shadowDepth->get_width() != zi->get_width() || shadowDepth->get_height() != zi->get_height() ||
            shadowDepth->get_format() != zi->get_format())
        {
            auto info = Vulkan::ImageCreateInfo::render_target(zi->get_width(), zi->get_height(), zi->get_format());
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            shadowDepth = createImage(info);
            count("native fx: shadow: depth images made");
        }
        shadowCopy(*shadowDepth, *zi, nullptr, ox * S, oy * S, 512 * S, 448 * S, 0, 0);
        shadowList = true;
        return true;
    }
    shadowList = false;
    if (shadowDepth->get_width() != z->image->get_width() || shadowDepth->get_height() != z->image->get_height())
    {
        count("native fx: shadow: THE DEPTH IMAGE CHANGED DURING THE LIST");
        return false;
    }
    z->loadedPages |= pages; // whole pages are written: no load
    shadowCopy(*z->image, *shadowDepth, nullptr, ox * S, oy * S, 512 * S, 448 * S, 0, 0);
    if (z->psm == GS_PSM_Z24)
        z24Alpha(0x70u, 0, 0, 8, 14);
    z->gpuPages |= pages;
    feedbackStale |= pages;
    gpuAny |= pages;
    if ((fastTableTex & pages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    // The game draws the shadows' colour next, into the same pages as a buffer 256 wide (FBW 4, 256 x 224), keeping
    // its alpha, and lays that buffer over the frame where its alpha is above 0. In GS memory that alpha is what the
    // copy of the depth left there (0x80; under the figures at the top of the screen, the frame's alpha). Here
    // nothing else writes those pages, so the alpha is set: 0x80 over the buffer, as one sprite of the game's own
    // kind (a figure's alpha fill), in the pass the game's draws follow in. (Not when runShadowEnd follows: it draws
    // the shadows without that buffer.)
    if (!nativeEnd && shadowFillKnown && shadowFill.vertexCount == 2u && shadowFill.state.prim.type == GS_PRIM_SPRITE)
    {
        GSPrimitiveBatch b = shadowFill;
        b.stateGen = 0u;
        GSContext &c = b.state.context;
        c.frame.fbw = 4u;
        c.zbuf.zmask = true;
        c.scissor.x0 = 0;
        c.scissor.x1 = 255;
        c.scissor.y0 = 0;
        c.scissor.y1 = 223;
        const float ofx = static_cast<float>(c.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(c.xyoffset.ofy) / 16.0f;
        b.vertices[0].x = ofx;
        b.vertices[0].y = ofy;
        b.vertices[1].x = ofx + 256.0f;
        b.vertices[1].y = ofy + 224.0f;
        Submit(b);
        count("native fx: shadow: the colour buffer's alpha set");
    }
    return true;
}

// Before a figure's model (kOpShadowBegin): the game fills the alpha of the buffer at page 0x150 and of the frame with
// 0x80 over the figure's rectangle, in two draws into two targets, the first of which also clears the depth. Here: the
// first draw, into the frame instead; one draw in the frame's own render pass. (The other buffer's alpha is the
// game's mask for the save: not needed here.)
bool Renderer::runShadowBegin(uint64_t w)
{
    (void)w;
    snapDrop();
    std::vector<FxQueued> q;
    q.swap(fxQueue);
    namedForgetClut();
    fxOpen = false;
    fxDrop = false;
    for (const FxQueued &e : q)
    {
        if (e.kind == 0)
        {
            const uint32_t fbp = e.batch.state.context.frame.fbp;
            if (fbp == 0x150u && !e.batch.state.context.zbuf.zmask)
            {
                shadowFill = e.batch;
                shadowFillKnown = true;
                GSPrimitiveBatch b = e.batch;
                b.state.context.frame.fbp = 0xE0u;
                b.stateGen = 0u;
                Submit(b);
            }
            else if (fbp != 0xE0u)
            {
                count("native fx: shadow: another draw among the fills");
                Submit(e.batch);
            }
        }
        else if (e.kind == 1)
        {
            namedSettleLog("a native effect's palette load"); // (it reads the GS memory, after what was noted)
            loadClut(e.tex0, e.texclut);
        }
        else
            texCacheValid = false;
        ++resolveEpoch;
    }
    q.clear();
    if (fxQueue.empty())
        fxQueue.swap(q);
    return true;
}

// After the model (kOpShadowSave): the figure's depth saved, where the frame's alpha is under 0x80 (the figure's
// pixels), into the second depth image: one depth-only pass over the figure's rectangle. The game: the depth
// buffer's pages rewritten in the colour layout, the frame's alpha copied into the buffer at page 0x150, and the depth
// drawn there as colour with an alpha test on the destination.
bool Renderer::runShadowSave(uint64_t w)
{
    snapDrop();
    if (w == 0u || !shadowList || !shadowDepth)
    {
        count("native fx: shadow: a save outside the list");
        return false;
    }
    const int x0 = static_cast<int>(w & 0xFFu) * 64, y0 = static_cast<int>((w >> 8) & 0xFFu) * 32;
    const int x1 = static_cast<int>((w >> 16) & 0xFFu) * 64, y1 = static_cast<int>((w >> 24) & 0xFFu) * 32;
    flushBatch();
    endPass("pass end: native fx");
    const PageSet framePages = pagesOf(0xE0u, 8u, GS_PSM_CT32, x0, y0, x1, y1);
    const PageSet depthPages = pagesOf(0x70u, 8u, GS_PSM_CT32, x0, y0, x1, y1);
    int32_t sox = 0, soy = 0, zox = 0, zoy = 0;
    Target *frame = resolveTarget(0xE0u, 8u, GS_PSM_CT32, false, framePages, static_cast<uint32_t>(y1), sox, soy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    Target *z = shadowZ(depthPages, static_cast<uint32_t>(y1), zox, zoy);
    loadPages(*z, depthPages);
    if (shadowDepth->get_width() != z->image->get_width() || shadowDepth->get_height() != z->image->get_height())
    {
        count("native fx: shadow: THE DEPTH IMAGE CHANGED DURING THE LIST");
        return false;
    }
    const int S = static_cast<int>(scale);
    shadowCopy(*shadowDepth, *z->image, frameImage.get(), (x0 + zox) * S, (y0 + zoy) * S, (x1 - x0) * S, (y1 - y0) * S, (sox - zox) * S, (soy - zoy) * S);
    return true;
}

// The strip that lays a figure's shape on the ground (kOpShadowCast): the game's own draw, with the frame's texels
// read as the game's alpha fill before it would have left them (under 0x80: 0x40).
bool Renderer::runShadowCast()
{
    snapDrop();
    std::vector<FxQueued> q;
    q.swap(fxQueue);
    namedForgetClut();
    fxOpen = false;
    fxDrop = false;
    for (const FxQueued &e : q)
    {
        if (e.kind == 0)
        {
            const GSDrawState &st = e.batch.state;
            texFoldAlpha = st.context.frame.fbp == 0u && st.prim.tme && st.context.tex0.tbp0 == 0xE0u * 32u;
            if (!texFoldAlpha)
                count("native fx: shadow: another draw with the strip");
            Submit(e.batch);
            texFoldAlpha = false;
        }
        else if (e.kind == 1)
        {
            namedSettleLog("a native effect's palette load"); // (it reads the GS memory, after what was noted)
            loadClut(e.tex0, e.texclut);
        }
        else
            texCacheValid = false;
        ++resolveEpoch;
    }
    q.clear();
    if (fxQueue.empty())
        fxQueue.swap(q);
    return true;
}

// The end of the shadows (kOpShadowEnd; the words are described in runtime/gs/native_fx_ops.h). The game: four draws
// with a test on the alpha they write (the mask's edges faded: a frame of Gouraud triangles around the shadows'
// bounds and four sprites outside them), two draws into a 256 x 224 buffer (the shadows' colour, times the mask read
// at half size), and eight sprites that draw that buffer up over the frame with a test on the frame's alpha. Here: one
// pass that makes the 256 x 224 layer from the mask as the strips left it (the fade is a function of the position),
// and one that lays it over the frame. The layer is an image of the renderer's own, 256 x 224 times the scale, read
// bilinear at each of the frame's sub-pixels (as the game's draws, the first sub-pixel of every GS pixel took the
// GS's own texels and the others the scaled ones: a raster of dots in the shadows above scale 1). Neither the mask's
// faded alpha nor the colour buffer at page 0x150 is written. Where the fade's top and bottom would overlap, the
// game's draws let the first one win; here the smaller value does.
bool Renderer::runShadowEnd(const std::vector<uint64_t> &w)
{
    snapDrop();
    if (w.size() < 4u)
        return false;
    flushBatch();
    endPass("pass end: native fx");
    const PageSet maskPages = pagesOf(0u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    const PageSet framePages = pagesOf(0xE0u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t mox = 0, moy = 0, fox = 0, foy = 0;
    Target *mask = resolveTarget(0u, 8u, GS_PSM_CT32, false, maskPages, 448u, mox, moy);
    loadPages(*mask, maskPages);
    const Vulkan::ImageHandle maskImage = mask->image; // (resolving the frame may drop other layouts)
    Target *frame = resolveTarget(0xE0u, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const int S = static_cast<int>(scale);
    // The layer at the picture's scale, as every buffer the game draws into is (the mask is drawn at that scale).
    // debug: PS2X_PC_SHADOW_LAYER_1X keeps it 256 x 224 (the shadows' edges as soft as at scale 1, whatever the scale).
    static const bool s_layer1x = std::getenv("PS2X_PC_SHADOW_LAYER_1X") != nullptr;
    const int L = s_layer1x ? 1 : S;
    if (!shadowLayer || shadowLayer->get_width() != static_cast<uint32_t>(256 * L))
    {
        auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(256 * L), static_cast<uint32_t>(224 * L), VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        shadowLayer = createImage(info);
    }
    ensureCmd();
    gpuSection("shadows");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, Push push, bool over, VkRect2D scissor, int draws)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = over ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("shadow layer pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        // Over the frame: Cd - Cs * Ad, the colour alone.
        applyPipe(*cmd, pipeKey(kPipeCopyColor, over, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_REVERSE_SUBTRACT, over ? 0x7u : 0xFu,
                                false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        for (int i = 0; i < draws; ++i)
        {
            push.tap[0][0] = over ? i : push.tap[0][0];
            cmd->push_constants(&push, 0, sizeof(push));
            cmd->draw(3);
        }
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    // The game's window offset for these buffers (XYOFFSET 1792, 1824).
    const int kOfx = 0x7000, kOfy = 0x7200;
    const uint32_t rgbaq = static_cast<uint32_t>(w[3]);
    const int fix = static_cast<int>((w[3] >> 32) & 0xFFu);
    const int as = static_cast<int>(rgbaq >> 24);
    Push layer{};
    layer.a[0] = mox;
    layer.a[1] = moy;
    layer.a[2] = 9;
    layer.a[3] = S;
    int most = 0;
    for (int i = 0; i < 3; ++i)
    {
        layer.b[i] = (static_cast<int>((rgbaq >> (8 * i)) & 0xFFu) * as) >> 7; // Cs * As
        if (layer.b[i] > 255)
            layer.b[i] = 255;
        if (layer.b[i] > most)
            most = layer.b[i];
    }
    layer.tap[0][0] = static_cast<int>(w[1] & 0xFFFFu) - kOfx;
    layer.tap[0][1] = static_cast<int>((w[1] >> 16) & 0xFFFFu) - kOfy;
    layer.tap[0][2] = static_cast<int>((w[1] >> 32) & 0xFFFFu) - kOfx;
    layer.tap[0][3] = static_cast<int>((w[1] >> 48) & 0xFFFFu) - kOfy;
    layer.tap[1][0] = static_cast<int>(w[2] & 0xFFFFu);
    layer.tap[1][1] = static_cast<int>((w[2] >> 16) & 0xFFFFu);
    layer.tap[1][2] = static_cast<int>((w[2] >> 32) & 0xFFFFu);
    layer.b[3] = L;
    pass(*shadowLayer, *maskImage, layer, false, {{0, 0}, {static_cast<uint32_t>(256 * L), static_cast<uint32_t>(224 * L)}}, 1);
    Push over{};
    over.a[2] = 10;
    over.a[3] = L;
    over.b[0] = fox;
    over.b[1] = foy;
    over.b[2] = S;
    over.b[3] = fix;
    pass(*frame->image, *shadowLayer, over, true, {{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}},
         ((most * fix) >> 7) > 128 ? 2 : 1);
    gpuFullBarrier();
    // The frame's RGB was written (its alpha kept: FBMSK).
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The end of the field's shadows (kOpFieldShadow; legendia/native_effects.cpp). The game draws the buffer
// its shadow volumes are in (page 0x150, 512 x 448) down into the work buffer at page 0x1C0, that nine times over the
// first 256 x 256 of page 0x150 in another layout, and that over the frame. Here the two small buffers are images of
// the renderer's own (at the picture's scale), and the three steps are three passes on them: the shadows drawn down,
// blurred, and taken from the frame. Nothing of it is read from or written to GS memory.
// Two things the game's draws picked up from GS memory by accident are not made: the first step reads 32 rows past
// the buffer's 448 (on a PS2: the work buffer of the picture before in another layout and small textures the game
// keeps in those pages; here the buffer's last row goes on, as a clamped texture), and the second step's first draw
// had the shadows' own buffer under it in a layout that scatters its rows (here nothing is under it).
bool Renderer::runFieldShadow(const std::vector<uint64_t> &w)
{
    snapDrop();
    if (w.size() < 6u)
        return false;
    flushBatch();
    endPass("pass end: native fx");
    const PageSet bufPages = pagesOf(0x150u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    const PageSet framePages = pagesOf(0xE0u, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t box = 0, boy = 0, fox = 0, foy = 0;
    Target *buf = resolveTarget(0x150u, 8u, GS_PSM_CT32, false, bufPages, 448u, box, boy);
    loadPages(*buf, bufPages);
    const Vulkan::ImageHandle bufImage = buf->image; // (resolving the frame may drop other layouts)
    Target *frame = resolveTarget(0xE0u, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    const int S = static_cast<int>(scale);
    const int L = S;
    for (Vulkan::ImageHandle *h : {&fieldShadowA, &fieldShadowB})
        if (!*h || (*h)->get_width() != static_cast<uint32_t>(256 * L))
        {
            auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(256 * L), static_cast<uint32_t>(256 * L), VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            *h = createImage(info);
        }
    ensureCmd();
    gpuSection("shadows");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, const Vulkan::Image &from2, const Push &push, bool over, VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = over ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("field shadow pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        // Over the frame: Cd - Cs, the colour alone.
        applyPipe(*cmd, pipeKey(kPipeCopyColor, over, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_REVERSE_SUBTRACT, over ? 0x7u : 0xFu, false, false,
                                VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    const VkRect2D layerRect{{0, 0}, {static_cast<uint32_t>(256 * L), static_cast<uint32_t>(256 * L)}};
    Push down{};
    down.a[0] = box;
    down.a[1] = boy;
    down.a[2] = 11;
    down.a[3] = S;
    down.b[3] = L;
    pass(*fieldShadowA, *bufImage, *bufImage, down, false, layerRect);
    Push blur{};
    blur.a[0] = box;
    blur.a[1] = boy;
    blur.a[2] = 12;
    blur.a[3] = S;
    blur.b[3] = L;
    for (int i = 0; i < 9; ++i)
    {
        const uint32_t t = static_cast<uint32_t>(w[1 + i / 2] >> (32 * (i & 1)));
        auto s10 = [](uint32_t v) { return static_cast<int32_t>(v << 22) >> 22; };
        blur.tap[i / 2][2 * (i & 1)] = s10(t & 0x3FFu);
        blur.tap[i / 2][2 * (i & 1) + 1] = s10((t >> 10) & 0x3FFu);
        (i == 0 ? blur.b[0] : blur.b[1]) = static_cast<int32_t>((t >> 20) & 0xFFu);
        blur.tap[4][2] |= static_cast<int32_t>((t >> 28) & 3u) << (2 * i); // (which of its sides are 256 long)
    }
    pass(*fieldShadowB, *fieldShadowA, *fieldShadowA, blur, false, layerRect);
    Push over{};
    over.a[2] = 13;
    over.a[3] = L;
    over.b[0] = fox;
    over.b[1] = foy;
    over.b[2] = S;
    pass(*frameImage, *fieldShadowB, *fieldShadowB, over, true, {{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}});
    gpuFullBarrier();
    // The frame's RGB was written (its alpha kept: FBMSK).
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The field's haze (kOpHaze; legendia/native_effects.cpp says what the game draws): the frame drawn down
// to 256 x 224 and moved through the wobble's table, and that drawn up over the frame where the frame's alpha is
// 0x80 or more. Two passes here: one into an image of the renderer's own, 256 x 224 at any resolution (a pixel is
// the mean of the frame's pixels under the place the table names; the game's two steps in one), and one over the
// frame's image with the GS's bilinear weights, which reads the test's alpha from a copy of the frame made before
// it (the pass writes the image it would have to read). Nothing goes through the buffer at page 0x150.
bool Renderer::runHaze(const std::vector<uint64_t> &w)
{
    snapDrop();
    if (w.size() < 10u)
        return false;
    flushBatch();
    endPass("pass end: native fx");
    const uint32_t frameBase = static_cast<uint32_t>(w[1] & 0xFFFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    const int S = static_cast<int>(scale);
    if (!hazeImage)
    {
        auto info = Vulkan::ImageCreateInfo::render_target(256u, 224u, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        hazeImage = createImage(info);
    }
    if (!hazeFrame || hazeFrame->get_width() != static_cast<uint32_t>(512 * S))
    {
        auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        hazeFrame = createImage(info);
    }
    ensureCmd();
    gpuSection("haze");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, const Vulkan::Image &from2, const Push &push, bool over, VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = over ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("haze pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        // Over the frame: the colour alone (FBMSK), where the shader does not discard.
        applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, over ? 0x7u : 0xFu, false, false,
                                VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    Push down{};
    down.a[0] = fox;
    down.a[1] = foy;
    down.a[2] = 15;
    down.a[3] = S;
    for (int r = 0; r < 16; ++r)
        down.tap[r / 4][r % 4] = static_cast<int32_t>(static_cast<uint32_t>(w[2 + r / 2] >> (32 * (r & 1))));
    pass(*hazeImage, *frameImage, *frameImage, down, false, {{0, 0}, {256u, 224u}});
    const VkRect2D frameRect{{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}};
    gpuFullBarrier();
    auditOp("haze: the frame copied", frame->fbp);
    auditImage(frameImage.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(hazeFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*hazeFrame, *frameImage, {0, 0, 0}, {fox * S, foy * S, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    Push up{};
    up.a[2] = 16;
    up.b[0] = fox;
    up.b[1] = foy;
    up.b[2] = S;
    pass(*frameImage, *hazeImage, *hazeFrame, up, true, frameRect);
    gpuFullBarrier();
    // The frame's RGB was written (its alpha kept: FBMSK).
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The glow (kOpGlow; legendia/native_effects.cpp). The game's nine draws through three buffers in GS
// memory, as eight passes on images of the renderer's own, at the game's sizes whatever the resolution:
//   the frame down to 256 x 224 (a pixel the mean of the frame's two by two), less the threshold;
//   that down to 128 x 112, then two blur steps (a step: a pixel and the mean of four pixels beside it, half each);
//   that down to 64 x 56, then two blur steps;
//   both drawn up over the frame, bilinear at every pixel of the frame's image.
// Added to the frame, the last pass is the card's blend (a sum that the card and the GS cut off alike); mixed in,
// it reads a copy of the frame. The shader: pc_depthcopy.frag modes 18 to 22.
bool Renderer::runGlow(uint64_t w, uint64_t v)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const uint32_t frameBase = static_cast<uint32_t>(w & 0xFFFFu);
    const bool alphaOnly = ((w >> 32) & 1u) != 0u, mixed = ((w >> 32) & 2u) != 0u;
    const int threshold = static_cast<int>(v & 0xFFu), weight1 = static_cast<int>((v >> 8) & 0xFFu), weight2 = static_cast<int>((v >> 16) & 0xFFu);
    const int step = static_cast<int>((v >> 24) & 0xFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    const int S = static_cast<int>(scale);
    auto make = [&](Vulkan::ImageHandle &image, uint32_t width, uint32_t height)
    {
        if (image && image->get_width() == width && image->get_height() == height)
            return;
        auto info = Vulkan::ImageCreateInfo::render_target(width, height, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        image = createImage(info);
    };
    make(glowImage, 256u, 224u);
    make(glowSmall[0], 192u, 112u);
    make(glowSmall[1], 192u, 112u);
    if (mixed)
        make(hazeFrame, static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S));
    ensureCmd();
    gpuSection("glow");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    // A pass: `load` keeps what the image holds outside the scissor (the other buffer of a small image); `add`: the
    // card's blend adds the result; `rgb`: the colour alone (the frame's alpha is kept: FBMSK).
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, const Vulkan::Image &from2, const Push &push, bool load, bool add, bool rgb,
                    VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = load ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("glow pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(kPipeCopyColor, add, VK_BLEND_FACTOR_ONE, add ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, rgb ? 0x7u : 0xFu,
                                false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    // The frame down, less the threshold.
    Push down{};
    down.a[0] = fox;
    down.a[1] = foy;
    down.a[2] = 18;
    down.a[3] = S;
    down.b[0] = threshold;
    down.b[1] = alphaOnly ? 1 : 0;
    pass(*glowImage, *frameImage, *frameImage, down, false, false, false, {{0, 0}, {256u, 224u}});
    // A buffer down to half its size into small image `to` at (x, 0), then its two blur steps: it ends in `to`.
    auto half = [&](const Vulkan::Image &src, int sx, int sw, int sh, int to, int x, bool first)
    {
        const int dw = sw / 2, dh = sh / 2;
        const VkRect2D rect{{x, 0}, {static_cast<uint32_t>(dw), static_cast<uint32_t>(dh)}};
        Push p{};
        p.a[0] = sx;
        p.a[2] = 19;
        p.b[2] = step * 8;
        p.tap[0][0] = sw;
        p.tap[0][1] = sh;
        p.tap[0][2] = x;
        pass(*glowSmall[to], src, src, p, !first, false, false, rect);
        for (int k = 0; k < 2; ++k)
        {
            Push q{};
            q.a[0] = x;
            q.a[2] = 20;
            q.b[k] = step;
            q.tap[0][0] = dw;
            q.tap[0][1] = dh;
            q.tap[0][2] = x;
            const int dst = k == 0 ? 1 - to : to;
            pass(*glowSmall[dst], *glowSmall[1 - dst], *glowSmall[1 - dst], q, true, false, false, rect);
        }
    };
    half(*glowImage, 0, 256, 224, 0, 0, true);
    half(*glowSmall[0], 0, 128, 112, 1, 128, false);
    // (The 64 x 56 buffer beside the 128 x 112 one, for the last pass.)
    gpuFullBarrier();
    auditOp("glow: the small buffer copied");
    auditImage(glowSmall[1].get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(glowSmall[0].get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*glowSmall[0], *glowSmall[1], {128, 0, 0}, {128, 0, 0}, {64u, 56u, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    const VkRect2D frameRect{{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}};
    if (mixed)
    {
        gpuFullBarrier();
        auditOp("glow: the frame copied", frame->fbp);
        auditImage(frameImage.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        auditImage(hazeFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        cmd->copy_image(*hazeFrame, *frameImage, {0, 0, 0}, {fox * S, foy * S, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    }
    Push up{};
    up.a[0] = fox;
    up.a[1] = foy;
    up.a[2] = mixed ? 22 : 21;
    up.a[3] = S;
    up.b[0] = weight1;
    up.b[1] = weight2;
    pass(*frameImage, *glowSmall[0], mixed ? *hazeFrame : *glowSmall[0], up, true, !mixed, true, frameRect);
    gpuFullBarrier();
    // Debug: PS2X_PC_GLOW_DUMP=<scan> writes the glow's images of that picture (each run of it: the last one stays)
    // to glow_a.bin (256 x 224) and glow_small.bin (192 x 112), RGBA.
    if (g_pcGlowDump >= 0 && static_cast<long long>(thashScan + 1u) == g_pcGlowDump)
    {
        debugDumpImage(*glowImage, "glow_a.bin");
        debugDumpImage(*glowSmall[0], "glow_small.bin");
    }
    // The frame's RGB was written (its alpha kept: FBMSK).
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// Debug: an image's pixels written to a file (RGBA8), after the commands so far are done.
void Renderer::debugDumpImage(const Vulkan::Image &image, const char *name)
{
    ensureCmd();
    Vulkan::BufferCreateInfo info{};
    info.size = static_cast<VkDeviceSize>(image.get_width()) * image.get_height() * 4u;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    auto rb = device.create_buffer(info);
    gpuFullBarrier();
    cmd->copy_image_to_buffer(*rb, image, 0, {0, 0, 0}, {image.get_width(), image.get_height(), 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    gpuFullBarrier();
    submitAndWait();
    const void *px = device.map_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT);
    if (FILE *f = std::fopen(name, "wb"))
    {
        std::fwrite(px, 1, static_cast<size_t>(image.get_width()) * image.get_height() * 4u, f);
        std::fclose(f);
    }
    device.unmap_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT);
    ensureCmd();
}

// [legendia] The soft focus (kOpFocusSave, kOpFocus; legendia/native_effects.cpp). The game keeps the frame's alpha
// in the buffer at page 0 while the alpha holds the weight from the depth; here the frame is copied to an image of
// the renderer's own before that weight is written (runFocusSave). Then (runFocus): the frame down to 256 x 224 and
// to 128 x 112 (each pixel the mean of two by two), two blur steps, and the result drawn up into the kept copy,
// mixed in by the weight in the frame's alpha: the copy then has the new colour and the old alpha, and goes back to
// the frame. The shader: pc_depthcopy.frag modes 18 to 20 and 23. The small images are the glow's.
bool Renderer::runFocusSave(uint64_t w)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    focusSaved = false;
    if (((w >> 32) & 1u) != 0u) // (the rest was not the known one: the game's draws do all of it)
        return true;
    const uint32_t frameBase = static_cast<uint32_t>(w & 0xFFFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const int S = static_cast<int>(scale);
    if (!focusFrame || focusFrame->get_width() != static_cast<uint32_t>(512 * S))
    {
        auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        focusFrame = createImage(info);
    }
    ensureCmd();
    gpuSection("soft focus");
    gpuFullBarrier();
    auditOp("soft focus: the frame kept", frame->fbp);
    auditImage(frame->image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(focusFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*focusFrame, *frame->image, {0, 0, 0}, {fox * S, foy * S, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    gpuFullBarrier();
    focusSaved = true;
    return true;
}

bool Renderer::runFocus(uint64_t w)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const int S = static_cast<int>(scale);
    if (!focusSaved || !focusFrame || focusFrame->get_width() != static_cast<uint32_t>(512 * S))
    {
        count("native fx: THE SOFT FOCUS WITHOUT ITS KEPT FRAME");
        return false;
    }
    focusSaved = false;
    const uint32_t frameBase = static_cast<uint32_t>(w & 0xFFFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    auto make = [&](Vulkan::ImageHandle &image, uint32_t width, uint32_t height)
    {
        if (image && image->get_width() == width && image->get_height() == height)
            return;
        auto info = Vulkan::ImageCreateInfo::render_target(width, height, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        image = createImage(info);
    };
    make(glowImage, 256u, 224u);
    make(glowSmall[0], 192u, 112u);
    make(glowSmall[1], 192u, 112u);
    ensureCmd();
    gpuSection("soft focus");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    // A pass: `load` keeps what the image holds outside what is written; mask: the channels written.
    auto pass = [&](const Vulkan::Image &image, const Vulkan::Image &from, const Vulkan::Image &from2, const Push &push, bool load, uint32_t mask,
                    VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &image.get_view();
        rp.load_attachments = load ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("soft focus pass");
        auditImage(&image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, mask, false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    {
        Push down{};
        down.a[0] = fox;
        down.a[1] = foy;
        down.a[2] = 18;
        down.a[3] = S;
        pass(*glowImage, *frameImage, *frameImage, down, false, 0xFu, {{0, 0}, {256u, 224u}});
        const VkRect2D rect{{0, 0}, {128u, 112u}};
        Push half{};
        half.a[2] = 19;
        half.tap[0][0] = 256;
        half.tap[0][1] = 224;
        half.tap[1][0] = 16; // (S, T from 1 on: the mean of two by two)
        pass(*glowSmall[0], *glowImage, *glowImage, half, false, 0xFu, rect);
        for (int k = 0; k < 2; ++k)
        {
            Push q{};
            q.a[2] = 20;
            q.b[k] = k == 0 ? 2 : 1;
            q.tap[0][0] = 128;
            q.tap[0][1] = 112;
            pass(*glowSmall[1 - k], *glowSmall[k], *glowSmall[k], q, false, 0xFu, rect);
        }
        Push up{};
        up.a[0] = fox;
        up.a[1] = foy;
        up.a[2] = 23;
        up.a[3] = S;
        pass(*focusFrame, *glowSmall[0], *frameImage, up, true, 0x7u, {{0, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}});
        // Debug: PS2X_PC_GLOW_DUMP=<scan>: the small buffers, the frame with the weight in its alpha (the whole
        // image) and the result, to focus_a.bin, focus_small.bin, focus_frame.bin and focus_out.bin.
        if (g_pcGlowDump >= 0 && static_cast<long long>(thashScan + 1u) == g_pcGlowDump)
        {
            debugDumpImage(*glowImage, "focus_a.bin");
            debugDumpImage(*glowSmall[0], "focus_small.bin");
            debugDumpImage(*frameImage, "focus_frame.bin");
            debugDumpImage(*focusFrame, "focus_out.bin");
        }
        gpuFullBarrier();
        auditOp("soft focus: the result copied to the frame", frame->fbp);
        auditImage(focusFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        auditImage(frameImage.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        cmd->copy_image(*frameImage, *focusFrame, {fox * S, foy * S, 0}, {0, 0, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    }
    gpuFullBarrier();
    // The frame was written, its alpha too (no stencil followed it).
    ++frame->alphaEpoch;
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The star effect's chain on images of its own (2026-12-19). The game works the effect out in a 256 x 224
// buffer at page 0x70, in the depth buffer's memory: the frame brought down (kOpStarDown), the bright pass
// (kOpStarBright), a grey added (kOpStarGrey), the buffer's maximum into a pixel of page 0x1C0 (kOpBufferMax), that
// pixel through a table into the buffer's alpha and the buffer dimmed by a constant and by that alpha (kOpStarNorm),
// and the streaks read from it (kOpStarStreaks). Held as a target that was an image at the frame's scale, written
// and copied whole at every step. Here the steps are passes between three 256 x 224 images and one pixel; the game's
// buffer and the pages 0x1C0 and 0x1C1 are not written (nothing else reads them: the depth is cleared before the next
// picture's draws). When a step cannot be taken (its packets were not the known ones: a withdrawn begin; a table's
// page drawn on), starFlush lays the image into the game's buffer and the rest goes on as it did before.
// PS2X_FX_STAR_TARGET=1 (debug): the chain in the game's buffer as before (the reference).
void Renderer::starPass(const Vulkan::Image &to, const Vulkan::Image &from, const Vulkan::Image &from2, int mode, int b0, int b1, uint32_t w, uint32_t h)
{
    ensureCmd();
    gpuSection("star chain");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    } push{};
    push.a[2] = mode;
    push.a[3] = 1;
    push.b[0] = b0;
    push.b[1] = b1;
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.num_color_attachments = 1;
    rp.color_attachments[0] = &to.get_view();
    rp.store_attachments = 1u;
    cmd->begin_render_pass(rp);
    auditOp("star chain pass");
    auditImage(&to, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
    auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
    applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu, false, false, VK_COMPARE_OP_ALWAYS));
    cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_scissor({{0, 0}, {w, h}});
    cmd->push_constants(&push, 0, sizeof(push));
    cmd->draw(3);
    cmd->end_render_pass();
    appliedCmd = nullptr;
    count("render passes");
    gpuFullBarrier();
}

// The bright pass on the chain's image (and the grey added to it): false when a table's page is not known.
bool Renderer::starBright(uint32_t work, uint32_t grey)
{
    FxGpu gpu{};
    fxPalette(work, 2u, gpu.palBase[0]);
    fxPalette(work, 3u, gpu.palBase[1]);
    fxPalette(work, 0u, gpu.palBase[2]);
    if (!fxTables(gpu, 7u))
        return false;
    std::memcpy(starTab[0], gpu.tab[0], sizeof(starTab[0]) * 3u);
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < 3u; ++i)
        for (uint32_t k = 0; k < 256u; ++k)
            h = (h ^ starTab[i][k]) * 1099511628211ull;
    if (!starTables || h != starTablesHash)
    {
        Vulkan::ImageInitialData init{starTab, 0, 0};
        starTables = createImage(Vulkan::ImageCreateInfo::immutable_2d_image(256, 4, VK_FORMAT_R8G8B8A8_UNORM), &init);
        starTablesHash = h;
        count("native fx: the star effect's tables made as an image");
    }
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    starPass(*starImage[1], *starImage[0], *starTables, 33, static_cast<int>(grey), 0, 256u, 224u);
    star.work = work;
    star.table = gpu.palBase[2];
    star.stage = 2;
    return true;
}

bool Renderer::runStarGrey(uint64_t w)
{
    if (star.own && star.stage == 2 && starBright(star.work, static_cast<uint32_t>(w & 0xFFu)))
        return true;
    starFlush("the grey");
    return false; // (the queued sprites are drawn)
}

bool Renderer::runStarNorm(uint64_t w)
{
    if (star.own && star.stage == 3 && static_cast<int32_t>((w >> 16) & 0xFFFFu) == star.table)
    {
        snapDrop();
        flushBatch();
        endPass("pass end: native fx");
        starPass(*starImage[2], *starImage[1], *starMax, 35, static_cast<int>(w & 0xFFu), static_cast<int>((w >> 8) & 0xFFu), 256u, 224u);
        star.stage = 4;
        return true;
    }
    starFlush("the normalisation");
    return false; // (the queued sprites are drawn)
}

// The chain's image laid into the game's buffer at page 0x70, every sub-pixel of a pixel the same: the steps after
// this are the game's draws (or the operations on the buffer's target, as before 2026-12-19).
void Renderer::starFlush(const char *why)
{
    if (!star.own)
        return;
    star.own = false;
    const int stage = star.stage;
    {
        static int s_said = 0;
        if (s_said < 8 && ++s_said)
            std::fprintf(stderr, "[pc renderer] native fx: the star effect's chain goes on in the game's buffer from stage %d: %s\n", stage, why);
    }
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const int S = static_cast<int>(scale);
    const PageSet pages = pagesOf(0x70u, 4u, GS_PSM_CT32, 0, 0, 256, 224);
    int32_t ox = 0, oy = 0;
    Target *buffer = resolveTarget(0x70u, 4u, GS_PSM_CT32, false, pages, 224u, ox, oy);
    loadPages(*buffer, pages);
    const Vulkan::Image &from = *starImage[stage == 1 ? 0 : stage == 4 ? 2 : 1];
    ensureCmd();
    gpuSection("star chain");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    } push{};
    push.a[0] = ox * S;
    push.a[1] = oy * S;
    push.a[2] = 36;
    push.a[3] = S;
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.num_color_attachments = 1;
    rp.color_attachments[0] = &buffer->image->get_view();
    rp.load_attachments = 1u;
    rp.store_attachments = 1u;
    cmd->begin_render_pass(rp);
    auditOp("star chain laid into the buffer");
    auditImage(buffer->image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
    auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    appliedCmd = nullptr;
    // (The buffer's alpha is the chain's only once the normalisation wrote it.)
    applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, stage == 4 ? 0xFu : 0x7u, false, false, VK_COMPARE_OP_ALWAYS));
    cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_texture(0, 1, from.get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_scissor({{ox * S, oy * S}, {static_cast<uint32_t>(256 * S), static_cast<uint32_t>(224 * S)}});
    cmd->push_constants(&push, 0, sizeof(push));
    cmd->draw(3);
    cmd->end_render_pass();
    appliedCmd = nullptr;
    count("render passes");
    gpuFullBarrier();
    buffer->gpuPages |= pages;
    feedbackStale |= pages;
    gpuAny |= pages;
    if ((fastTableTex & pages).any())
        dropFastTable();
    if (stage == 4)
        ++buffer->alphaEpoch;
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    count("native fx: the star effect's image laid into the game's buffer");
    if (stage == 3) // (the maximum's pixel is read by the game's next draw)
        runBufferMax(star.maxWord);
}

// [legendia] The star effect's first step (kOpStarDown; legendia/native_effects.cpp): the frame down to 256 x 224
// minus two shifted readings of it times FIX / 128, computed once per GS pixel from the frame at the GS's resolution
// (pc_depthcopy.frag mode 27, into a 256 x 224 image), then laid into the buffer's target, every sub-pixel of a
// pixel the same (mode 28; the buffer's alpha is kept). The buffer itself is still a target at the frame's scale,
// which the effect's later steps read by its GS pixels.
bool Renderer::runStarDown(uint64_t w)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const int S = static_cast<int>(scale);
    const uint32_t frameBase = static_cast<uint32_t>(w & 0xFFFFu), base = static_cast<uint32_t>((w >> 16) & 0xFFFFu);
    const uint32_t fix = static_cast<uint32_t>((w >> 32) & 0xFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448), pages = pagesOf(base, 4u, GS_PSM_CT32, 0, 0, 256, 224);
    int32_t fox = 0, foy = 0, ox = 0, oy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const Vulkan::ImageHandle frameImage = frame->image;
    // The chain on its own images (2026-12-19): the game's buffer is not touched. Debug PS2X_FX_STAR_TARGET=1: the
    // chain in the game's buffer, as before.
    static const bool s_target = std::getenv("PS2X_FX_STAR_TARGET") != nullptr;
    star = Star{};
    const bool own = !s_target && base == 0x70u;
    if (own && !starMax)
    {
        for (int i = 0; i < 4; ++i)
        {
            auto info = Vulkan::ImageCreateInfo::render_target(i < 3 ? 256u : 1u, i < 3 ? 224u : 1u, VK_FORMAT_R8G8B8A8_UNORM);
            info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
            info.layout = Vulkan::ImageLayout::General;
            (i < 3 ? starImage[i] : starMax) = createImage(info);
        }
    }
    Target *buffer = nullptr;
    Vulkan::ImageHandle image;
    if (!own)
    {
        buffer = resolveTarget(base, 4u, GS_PSM_CT32, false, pages, 224u, ox, oy);
        loadPages(*buffer, pages); // (its alpha is kept)
        image = buffer->image;
    }
    if (!own && (!glowImage || glowImage->get_width() != 256u || glowImage->get_height() != 224u))
    {
        auto info = Vulkan::ImageCreateInfo::render_target(256u, 224u, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        glowImage = createImage(info);
    }
    ensureCmd();
    gpuSection("star down");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    auto pass = [&](const Vulkan::Image &to, const Vulkan::Image &from, const Push &push, bool load, uint32_t mask, VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &to.get_view();
        rp.load_attachments = load ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("star down pass");
        auditImage(&to, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, mask, false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    Push down{};
    down.a[0] = fox;
    down.a[1] = foy;
    down.a[2] = 27;
    down.a[3] = S;
    down.b[0] = static_cast<int32_t>(fix);
    pass(own ? *starImage[0] : *glowImage, *frameImage, down, false, 0xFu, {{0, 0}, {256u, 224u}});
    if (own)
    {
        gpuFullBarrier();
        star.own = true;
        star.stage = 1;
        return true;
    }
    Push up{};
    up.a[0] = ox * S;
    up.a[1] = oy * S;
    up.a[2] = 28;
    up.a[3] = S;
    pass(*image, *glowImage, up, true, 0x7u, {{ox * S, oy * S}, {static_cast<uint32_t>(256 * S), static_cast<uint32_t>(224 * S)}});
    gpuFullBarrier();
    buffer->gpuPages |= pages;
    feedbackStale |= pages;
    gpuAny |= pages;
    if ((fastTableTex & pages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The battle transition's blur step (kOpFreezeBlur; legendia/native_effects.cpp): the frozen picture
// down to 256 x 224 (each pixel the mean of two by two), four copies with a half-pixel shift between two buffers
// (each the mean of two by two again), and the result drawn up over the picture, bilinear, mixed in by the weight:
// C = Cd + ((Cs - Cd) * FIX >> 7), from a copy of the picture. The buffers are images at the GS's resolution: the
// blur is the same at every scale. The shader: pc_depthcopy.frag modes 18, 25 and 26.
bool Renderer::runFreezeBlur(uint64_t w)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const int S = static_cast<int>(scale);
    const uint32_t base = static_cast<uint32_t>(w & 0xFFFFu), fix = static_cast<uint32_t>((w >> 32) & 0xFFu);
    const PageSet pages = pagesOf(base, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frozen = resolveTarget(base, 8u, GS_PSM_CT32, false, pages, 448u, fox, foy);
    loadPages(*frozen, pages);
    const Vulkan::ImageHandle image = frozen->image;
    auto make = [&](Vulkan::ImageHandle &im, uint32_t width, uint32_t height)
    {
        if (im && im->get_width() == width && im->get_height() == height)
            return;
        auto info = Vulkan::ImageCreateInfo::render_target(width, height, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        im = createImage(info);
    };
    make(glowImage, 256u, 224u);
    make(freezeImage, 256u, 224u);
    make(hazeFrame, static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S));
    ensureCmd();
    gpuSection("transition blur");
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    };
    auto pass = [&](const Vulkan::Image &to, const Vulkan::Image &from, const Vulkan::Image &from2, const Push &push, bool load, uint32_t mask, VkRect2D scissor)
    {
        gpuFullBarrier();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &to.get_view();
        rp.load_attachments = load ? 1u : 0u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("transition blur pass");
        auditImage(&to, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditImage(&from, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        auditImage(&from2, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
        applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, mask, false, false, VK_COMPARE_OP_ALWAYS));
        cmd->set_texture(0, 0, from.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_texture(0, 1, from2.get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_scissor(scissor);
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    };
    const VkRect2D smallRect{{0, 0}, {256u, 224u}};
    Push down{};
    down.a[0] = fox;
    down.a[1] = foy;
    down.a[2] = 18;
    down.a[3] = S;
    down.b[2] = 1; // (weighted as the GS does it at any resolution: gsBilinear)
    pass(*glowImage, *image, *image, down, false, 0xFu, smallRect);
    for (int k = 0; k < 4; ++k)
    {
        Push q{};
        q.a[2] = 25;
        q.b[0] = q.b[1] = k & 1; // (the copy to the second buffer reads half a pixel up and left, the one back half a pixel down and right)
        const Vulkan::Image &from = (k & 1) ? *freezeImage : *glowImage, &to = (k & 1) ? *glowImage : *freezeImage;
        pass(to, from, from, q, false, 0xFu, smallRect);
    }
    gpuFullBarrier();
    auditOp("transition blur: the picture copied", frozen->fbp);
    auditImage(image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(hazeFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*hazeFrame, *image, {0, 0, 0}, {fox * S, foy * S, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    Push up{};
    up.a[0] = fox * S;
    up.a[1] = foy * S;
    up.a[2] = 26;
    up.a[3] = S;
    up.b[0] = static_cast<int32_t>(fix);
    pass(*image, *glowImage, *hazeFrame, up, true, 0x7u, {{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}});
    gpuFullBarrier();
    frozen->gpuPages |= pages;
    feedbackStale |= pages;
    gpuAny |= pages;
    if ((fastTableTex & pages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The frame's tint (kOpTint; legendia/native_effects.cpp): the frame's colour times a colour over 0x80.
// The game reads the frame as a texture while it draws to it, in eight strips; here it is one copy of the frame and
// one pass that writes each pixel's product, cut off as the GS cuts it. (The card's blend can do the multiplication
// without a copy, Cs * Cd + Cd * Cs, but it rounds to the nearest step: in a scene that feeds the frame back
// picture after picture, the blurred change of area in 2026-12-17_223058, that made the picture paler by up to
// eight steps.)
bool Renderer::runTint(uint64_t w)
{
    snapDrop();
    flushBatch();
    endPass("pass end: native fx");
    const uint32_t frameBase = static_cast<uint32_t>((w >> 32) & 0xFFFFu);
    const PageSet framePages = pagesOf(frameBase, 8u, GS_PSM_CT32, 0, 0, 512, 448);
    int32_t fox = 0, foy = 0;
    Target *frame = resolveTarget(frameBase, 8u, GS_PSM_CT32, false, framePages, 448u, fox, foy);
    loadPages(*frame, framePages);
    const int S = static_cast<int>(scale);
    const Vulkan::ImageHandle frameImage = frame->image;
    if (!hazeFrame || hazeFrame->get_width() != static_cast<uint32_t>(512 * S))
    {
        auto info = Vulkan::ImageCreateInfo::render_target(static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        hazeFrame = createImage(info);
    }
    ensureCmd();
    gpuSection("tint");
    gpuFullBarrier();
    auditOp("tint: the frame copied", frame->fbp);
    auditImage(frameImage.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(hazeFrame.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*hazeFrame, *frameImage, {0, 0, 0}, {fox * S, foy * S, 0}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S), 1},
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    struct Push
    {
        int32_t a[4], b[4], tap[5][4];
    } push{};
    push.a[0] = fox * S;
    push.a[1] = foy * S;
    push.a[2] = 17;
    push.b[0] = static_cast<int32_t>(w & 0xFFu);
    push.b[1] = static_cast<int32_t>((w >> 8) & 0xFFu);
    push.b[2] = static_cast<int32_t>((w >> 16) & 0xFFu);
    gpuFullBarrier();
    Vulkan::RenderPassInfo rp{};
    rp.num_color_attachments = 1;
    rp.color_attachments[0] = &frame->image->get_view();
    rp.load_attachments = 1u;
    rp.store_attachments = 1u;
    cmd->begin_render_pass(rp);
    auditOp("tint pass", frame->fbp);
    auditImage(frame->image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
    auditImage(hazeFrame.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    appliedCmd = nullptr; // (Granite resets the program at pass boundaries)
    applyPipe(*cmd, pipeKey(kPipeCopyColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0x7u, false, false, VK_COMPARE_OP_ALWAYS));
    cmd->set_texture(0, 0, hazeFrame->get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_texture(0, 1, hazeFrame->get_view(), Vulkan::StockSampler::NearestClamp);
    cmd->set_scissor({{fox * S, foy * S}, {static_cast<uint32_t>(512 * S), static_cast<uint32_t>(448 * S)}});
    cmd->push_constants(&push, 0, sizeof(push));
    cmd->draw(3);
    cmd->end_render_pass();
    appliedCmd = nullptr;
    count("render passes");
    gpuFullBarrier();
    // The frame's RGB was written (its alpha kept: FBMSK).
    frame->gpuPages |= framePages;
    feedbackStale |= framePages;
    gpuAny |= framePages;
    if ((fastTableTex & framePages).any())
        dropFastTable();
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    return true;
}

// [legendia] The game's "maximum" of a buffer (FUN_0014fad0, kOpBufferMax): every page of the buffer drawn over one
// page with Cd - Cs then Cd + Cs, and that page folded onto itself down to its pixel (0, 0); 78 sprites that each
// read a page in another layout or the page they write. What the pixel ends as is written out in
// legendia/native_effects.cpp: the maximum over all pages of ten positions inside the page and one difference of
// two more. The shader reads those 12 pixels of every page (the GS pixels: the first sub-pixel of each) and writes
// that pixel; the rest of the result page, which nothing reads, is not written.
bool Renderer::runBufferMax(uint64_t w)
{
    snapDrop();
    const uint32_t base = static_cast<uint32_t>(w & 0xFFFFu), fbw = static_cast<uint32_t>((w >> 16) & 0xFFu);
    const uint32_t cols = static_cast<uint32_t>((w >> 24) & 0xFFu), rows = static_cast<uint32_t>((w >> 32) & 0xFFu);
    const uint32_t dst = static_cast<uint32_t>((w >> 40) & 0xFFFFu);
    if (fbw == 0u || cols != fbw || rows == 0u || cols > 8u || rows > 14u)
        return false;
    if (star.own && base == 0x70u)
    {
        if (star.stage == 2 && fbw == 4u && rows == 7u && dst == 0x1C0u)
        {
            flushBatch();
            endPass("pass end: native fx");
            starPass(*starMax, *starImage[1], *starTables, 34, 0, 0, 1u, 1u);
            star.stage = 3;
            star.maxWord = w;
            return true;
        }
        starFlush("the maximum");
    }
    auto gpu = std::make_shared<FxGpu>();
    gpu->head[0] = 256; // no steps: the folded maximum is the value written
    gpu->head[3] = 0;
    // (Not in src: fxDrawPages fills that with the source it binds. The shader also bounds both, so that no value
    // here can keep the graphics card in the loop.)
    gpu->palBase[0] = static_cast<int32_t>(cols);
    gpu->palBase[1] = static_cast<int32_t>(rows);
    FxPass pass;
    pass.gpu = gpu;
    pass.srcBase = base;
    pass.dstBase = dst;
    pass.fbw = fbw;
    pass.srcPages = cols * rows;
    pass.first = pass.last = 0u;
    pass.fbmsk = 0xFF000000u;
    pass.onePixel = true;
    fxDrawPages(pass);
    return true;
}
} // namespace ps2x::pc_renderer
