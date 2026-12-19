// CLUTs taken from target images (palettes the game draws), and their snapshots.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

bool Renderer::clutFromTarget(const GSTex0Reg &tex0)
{
    const bool s_off = g_pcEnv_PS2X_PC_NO_CLUT_SNAP; // debug: through the VRAM as before
    if (s_off || tex0.csm != 0u || tex0.cpsm != GS_PSM_CT32 || !(tex0.psm == GS_PSM_T8 || tex0.psm == GS_PSM_T8H))
    return false;
    if (!gpuAny.test((tex0.cbp >> 5) % kPages)) // (no target has drawn on its page: asked at every CLUT load)
        return false;
    // The 16x16 entries are blocks cbp .. cbp + 3 (the table's 2x2 square at offset 0, added to CBP): they must
    // lie as such a square in the page.
    const uint32_t b = tex0.cbp & 31u;
    if (b > 28u)
        return false;
    int bx[4], by[4];
    for (uint32_t k = 0; k < 4u; ++k)
        blockPos32(b + k, bx[k], by[k]);
    if (bx[1] != bx[0] + 1 || by[1] != by[0] || bx[2] != bx[0] || by[2] != by[0] + 1 || bx[3] != bx[0] + 1 || by[3] != by[0] + 1)
    return false;
    const uint32_t page = (tex0.cbp >> 5) % kPages;
    Target *t = nullptr;
    for (auto &o : targets)
        if (o->gpuPages.test(page))
        {
            if (t)
            return false;
            t = o.get();
        }
    if (!t || t->depth || t->psm != GS_PSM_CT32 || !targetPages(*t).test(page))
        return false;
    int px, py, pw, ph;
    pageRect(*t, page, px, py, pw, ph);
    const int x0 = px + bx[0] * 8, y0 = py + by[0] * 8;
    if (x0 < 0 || y0 < 0 || x0 + 16 > static_cast<int>(t->width) || y0 + 16 > static_cast<int>(t->height))
        return false;
    // The batch's draws to the target count as written (they are recorded later, but come before this load).
    if (!batch.empty() && batchKey.color == t && !(batchState.push.texMode[2] & kClutVertexFlag))
        snapMark(*t, batchBox[0] + batchKey.dx, batchBox[1] + batchKey.dy, batchBox[2] + batchKey.dx, batchBox[3] + batchKey.dy);
    if (!(snapImage && snapTargetId == t->id && snapSrc == t->image.get() && snapClean(x0, y0, x0 + 16, y0 + 16)))
        snapTake(*t);
    ++resolveEpoch;
    clutSnapActive = true;
    clutSnapX = x0;
    clutSnapY = y0;
    ++clutSnapSerial;
    clut16 = false;
    cpuClutKnown = false;
    lastClut = {}; // (no load pending to read straight from the VRAM)
    trClutUnknown(tex0);
    count("CLUT loads");
    count("CLUT loads from a target copy");
    if (detailStats())
    {
        char what[160];
        std::snprintf(what, sizeof(what), "CLUT loads from a target copy: texture tbp %u tbw %u psm %x %ux%u, target %u/%u",
                      static_cast<unsigned>(tex0.tbp0), static_cast<unsigned>(tex0.tbw), static_cast<unsigned>(tex0.psm), 1u << tex0.tw, 1u << tex0.th, t->fbp, t->fbw);
        count(std::string(what));
    }
    return true;
}

void Renderer::snapTake(Target &t)
{
    flushBatch(); // (the batch's draws come first and may read the copy as it is)
    endPass("pass end: CLUT target copy");
    ensureCmd();
    gpuSection("CLUT target copies");
    const uint32_t iw = t.image->get_width(), ih = t.image->get_height();
    auto &img = snapScratch[(static_cast<uint64_t>(iw) << 32) | ih];
    if (!img)
    {
        auto info = Vulkan::ImageCreateInfo::render_target(iw, ih, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        img = createImage(info);
    }
    gpuUse(img.get(), GpuUse::TransferWrite);
    gpuUse(t.image.get(), GpuUse::TransferRead);
    gpuSync();
    auditOp("CLUT target copy", t.fbp);
    auditImage(t.image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(img.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_image(*img, *t.image, {0, 0, 0}, {0, 0, 0}, {iw, ih, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    // The target's pages it does not hold yet (unless another target holds newer contents) are loaded into the
    // copy from the VRAM: the loop over the image loads them into the target as it gets there, the same contents
    // while the pages' VRAM stamp stays (snapMarkPages), and the copy stays valid. (Loaded into the target itself,
    // the target held pages it never would have, and later reads resolved through it differently.)
    PageSet pre = targetPages(t) & ~t.loadedPages;
    for (auto &o : targets)
        if (o.get() != &t)
            pre &= ~o->gpuPages;
    snapPre.reset();
    LoadPush push;
    int ly0 = 0, ly1 = 0;
    if (pre.any() && loadPushFor(t, pre, push, ly0, ly1))
    {
        flushUploads(); // (the load reads the VRAM after the queued transfers)
        ensureVram();
        ensureCmd();
        gpuUse(vramGpu.get(), GpuUse::FragStorageRead);
        gpuUse(img.get(), GpuUse::ColorTarget);
        gpuSync();
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &img->get_view();
        rp.load_attachments = 1u;
        rp.store_attachments = 1u;
        cmd->begin_render_pass(rp);
        auditOp("CLUT target copy: page loads", t.fbp);
        auditImage(img.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        appliedCmd = nullptr;
        applyPipe(*cmd, pipeKey(kPipeLoadColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xFu, false, false,
                                VK_COMPARE_OP_ALWAYS));
        bindVram(*cmd);
        cmd->set_storage_buffer(0, 4, *swizzleGpu);
        cmd->set_scissor({{0, ly0 * static_cast<int>(scale)}, {t.width * scale, static_cast<uint32_t>(ly1 - ly0) * scale}});
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
        snapPre = pre;
        forEachPage(pre, [&](uint32_t pg) { snapPreStamp[pg] = pageStamp[pg]; });
        count("CLUT target copies: pages loaded into the copy", pre.count());
    }
    snapImage = img;
    snapTargetId = t.id;
    snapSrc = t.image.get();
    snapBw = (t.width + 7u) / 8u;
    snapBh = (t.height + 7u) / 8u;
    snapDirtyBits.assign((static_cast<size_t>(snapBw) * snapBh + 63u) / 64u, 0u);
    ++resolveEpoch;
    count("CLUT target copies");
}

int32_t Renderer::clutSnapToRing(const Vulkan::Image &image, int32_t x, int32_t y, const char *why)
{
    endPass("pass end: CLUT from a target copy into the ring");
    ensureVram();
    ensureCmd();
    gpuSection("CLUT loads");
    const uint32_t slot = clutRingNext;
    clutRingNext = (clutRingNext + 1u) % kClutSlots;
    VramPush p{};
    p.a[0] = 11;
    p.b[0] = x;
    p.b[1] = y;
    p.b[2] = static_cast<int32_t>(slot);
    p.c[1] = static_cast<int32_t>(scale);
    dispatchVram(p, 256u, BufRef{clutRing.get()}, &image, BufRef{});
    count(why);
    return static_cast<int32_t>(slot);
}
} // namespace ps2x::pc_renderer
