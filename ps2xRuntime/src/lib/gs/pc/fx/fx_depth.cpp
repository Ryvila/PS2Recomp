// [legendia] PC renderer: the depth buffer's halves and copies: the top bytes of a 24-bit depth kept as alpha, the
// game's clears of depth halves, and the battle's depth save and restore (runDepthCopy). Moved out of native_fx.cpp unchanged.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
} // namespace ps2x::pc_renderer
