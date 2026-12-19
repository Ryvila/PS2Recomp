// Target images and the GS VRAM: pixels converted between them, page loads into targets and write-backs.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

uint32_t Renderer::readPixel(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const
{
    switch (psm)
    {
    case GS_PSM_CT32: return GSMem::ReadCT32(vram, bp, bw, x, y);
    case GS_PSM_CT24: return GSMem::ReadCT24(vram, bp, bw, x, y);
    case GS_PSM_CT16: return GSMem::ReadCT16(vram, bp, bw, x, y);
    case GS_PSM_CT16S: return GSMem::ReadCT16S(vram, bp, bw, x, y);
    case GS_PSM_Z32: return GSMem::ReadZ32(vram, bp, bw, x, y);
    case GS_PSM_Z24: return GSMem::ReadZ24(vram, bp, bw, x, y);
    case GS_PSM_Z16: return GSMem::ReadZ16(vram, bp, bw, x, y);
    case GS_PSM_Z16S: return GSMem::ReadZ16S(vram, bp, bw, x, y);
    case GS_PSM_T8: return GSMem::ReadP8(vram, bp, bw, x, y);
    case GS_PSM_T4: return GSMem::ReadP4(vram, bp, bw, x, y);
    case GS_PSM_T8H: return GSMem::ReadP8H(vram, bp, bw, x, y);
    case GS_PSM_T4HL: return GSMem::ReadP4HL(vram, bp, bw, x, y);
    case GS_PSM_T4HH: return GSMem::ReadP4HH(vram, bp, bw, x, y);
    default: return 0u;
    }
}

void Renderer::writePixel(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t v)
{
    switch (psm)
    {
    case GS_PSM_CT32: GSMem::WriteCT32(vram, bp, bw, x, y, v); break;
    case GS_PSM_CT24: GSMem::WriteCT24(vram, bp, bw, x, y, v); break;
    case GS_PSM_CT16: GSMem::WriteCT16(vram, bp, bw, x, y, v); break;
    case GS_PSM_CT16S: GSMem::WriteCT16S(vram, bp, bw, x, y, v); break;
    case GS_PSM_Z32: GSMem::WriteZ32(vram, bp, bw, x, y, v); break;
    case GS_PSM_Z24: GSMem::WriteZ24(vram, bp, bw, x, y, v); break;
    case GS_PSM_Z16: GSMem::WriteZ16(vram, bp, bw, x, y, v); break;
    case GS_PSM_Z16S: GSMem::WriteZ16S(vram, bp, bw, x, y, v); break;
    case GS_PSM_T8: GSMem::WriteP8(vram, bp, bw, x, y, v); break;
    case GS_PSM_T4: GSMem::WriteP4(vram, bp, bw, x, y, v); break;
    case GS_PSM_T8H: GSMem::WriteP8H(vram, bp, bw, x, y, v); break;
    case GS_PSM_T4HL: GSMem::WriteP4HL(vram, bp, bw, x, y, v); break;
    case GS_PSM_T4HH: GSMem::WriteP4HH(vram, bp, bw, x, y, v); break;
    default: break;
    }
}

bool Renderer::loadPushFor(const Target &t, const PageSet &need, LoadPush &push, int &y0, int &y1)
{
    y0 = INT32_MAX;
    y1 = 0;
    forEachPage(need, [&](uint32_t pg)
    {
        int x, y, w, h;
        pageRect(t, pg, x, y, w, h);
        y0 = std::min(y0, y);
        y1 = std::max(y1, y + h);
    });
    y1 = std::min<int>(y1, static_cast<int>(t.height));
    if (y0 >= y1)
        return false;
    push = {};
    push.a[0] = static_cast<int32_t>(t.psm);
    push.a[1] = static_cast<int32_t>(t.fbp * 32u);
    push.a[2] = static_cast<int32_t>(t.fbw);
    push.a[3] = static_cast<int32_t>(scale) | (t.depth ? 256 : 0);
    const float zscale = static_cast<float>(depthScale(t.psm));
    std::memcpy(&push.b[0], &zscale, 4);
    forEachPage(need, [&](uint32_t pg) { push.mask[pg >> 5] |= 1u << (pg & 31u); });
    return true;
}

void Renderer::loadDrawInPass(const Target &t, const LoadPush &push, int y0, int y1)
{
    applyPipe(*cmd, pipeKey(t.depth ? kPipeLoadDepth : kPipeLoadColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                            t.depth ? 0u : 0xFu, t.depth, t.depth, VK_COMPARE_OP_ALWAYS, kStencilOff,
                            passDs ? kLoadInDrawDsPass : kLoadInDrawPass));
    bindVram(*cmd);
    cmd->set_storage_buffer(0, 4, *swizzleGpu);
    auditOp("page load in the draw pass", t.fbp);
    auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    if (t.depth)
        auditAttachmentWrite(t.image.get(), kAuDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    else
        auditAttachmentWrite(t.image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    auPassLoaded = false;
    cmd->set_scissor({{0, y0 * static_cast<int>(scale)}, {t.width * scale, static_cast<uint32_t>(y1 - y0) * scale}});
    cmd->push_constants(&push, 0, sizeof(push));
    cmd->draw(3);
    passDirty = true;
    if (t.depth)
        depthOverwritten = true; // (the next depth-tested draw waits for it: see flushBatch)
    count("page loads inside the draw pass");
}

// Detail statistics: pages loaded from the VRAM while another target holds newer GPU writes of them (the loaded
// copy is stale; right only as long as nothing reads those pages from this target's image).
void Renderer::countHeldElsewhere(const Target &t, const PageSet &need, const char *how)
{
    if (!detailStats())
        return;
    for (auto &o : targets)
        if (o.get() != &t && (o->gpuPages & need).any())
        {
            char what[160];
            std::snprintf(what, sizeof(what), "page loads (%s) into %u/%u psm %x of pages %u/%u psm %x holds on the GPU", how, t.fbp, t.fbw, t.psm, o->fbp,
                          o->fbw, o->psm);
            count(std::string(what), (o->gpuPages & need).count());
        }
}

PageSet Renderer::claimLoad(Target &t, const PageSet &pages)
{
    const PageSet need = pages & ~t.loadedPages & targetPages(t);
    if (need.none())
        return need;
    countHeldElsewhere(t, need, "with the batch");
    snapMarkPages(t, need);
    ++resolveEpoch;
    if (detailStats())
    {
        char what[96];
        std::snprintf(what, sizeof(what), "page loads into target %u/%u psm %x", t.fbp, t.fbw, t.psm);
        count(std::string(what), need.count());
    }
    if (tracePage() >= 0 && need.test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u page load (with the batch) fbp=%u fbw=%u psm=%x\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu, t.fbp, t.fbw, t.psm);
    // (The alpha epoch advances when the load runs: a stencil synced before that, by another batch's flush, must
    // not count as following the loaded alpha.)
    t.loadedPages |= need;
    feedbackStale |= need;
    count("page loads", need.count());
    count("page load ops: with the batch");
    return need;
}

void Renderer::loadPages(Target &t, const PageSet &pages)
{
    PcTsc tsc_(PcTsc::kLoad);
    ScopeTime scopeTime_(*this, "time ns: loadPages");
    PageSet need = pages & ~t.loadedPages & targetPages(t);
    if (need.none())
        return;
    countHeldElsewhere(t, need, "at once");
    snapMarkPages(t, need);
    gpuSection("page loads");
    ++resolveEpoch;
    if (detailStats())
    {
        char what[96];
        std::snprintf(what, sizeof(what), "page loads into target %u/%u psm %x", t.fbp, t.fbw, t.psm);
        count(std::string(what), need.count());
        const bool attached = passOpen && (passColor == &t || passDs == t.image.get());
        const bool batchUses = !batch.empty() && (batchKey.color == &t || batchKey.depth == &t);
        std::snprintf(what, sizeof(what), "page load ops: %s%s", attached ? "into the open pass's attachment" : "other target",
                      batchUses ? " (the batch draws to it)" : "");
        count(std::string(what));
    }
    if (tracePage() >= 0 && need.test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u page load fbp=%u fbw=%u psm=%x\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu, t.fbp, t.fbw, t.psm);
    flushBatch();
    flushUploads(); // (the load reads the VRAM after the queued transfers)
    // The target is an attachment of the open draw pass (the next draws go there too): the load is a draw in that
    // pass, no pass of its own.
    bool inPass = passOpen && vramDirty.none() && (passColor == &t || (t.depth && passDs == t.image.get()));
    if (inPass)
    {
        // The VRAM read must need no barrier (it cannot stand in the pass): it was declared when the pass began,
        // and its writes end passes.
        gpuUse(vramGpu.get(), GpuUse::FragStorageRead);
        if (gpuSyncNeeded())
        {
            count("page loads: pass ended for a VRAM barrier");
            inPass = false; // (the queued use is synchronised below, after the pass)
        }
        else
            gpuSync();
    }
    if (!inPass)
    {
        endPass("pass end: page load");
        ensureVram();
    }
    ensureCmd();
    LoadPush push;
    int y0 = 0, y1 = 0;
    if (loadPushFor(t, need, push, y0, y1))
    {
        const int S = static_cast<int>(scale);
        if (inPass)
        {
            // (The VRAM's writes all happen outside render passes; its read was synchronised above.)
            loadDrawInPass(t, push, y0, y1);
            goto loaded;
        }
        gpuUse(vramGpu.get(), GpuUse::FragStorageRead);
        gpuUse(t.image.get(), t.depth ? GpuUse::DepthTarget : GpuUse::ColorTarget);
        gpuSync();
        Vulkan::RenderPassInfo rp{};
        if (t.depth)
        {
            rp.depth_stencil = &t.image->get_view();
            rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        }
        else
        {
            rp.num_color_attachments = 1;
            rp.color_attachments[0] = &t.image->get_view();
            rp.load_attachments = 1u;
            rp.store_attachments = 1u;
        }
        cmd->begin_render_pass(rp);
        auditOp("page load pass", t.fbp);
        if (t.depth)
            auditImage(t.image.get(), kAuDepthStages, kAuDepthRW);
        else
            auditImage(t.image.get(), VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, kAuColorRW);
        auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        appliedCmd = nullptr;
        applyPipe(*cmd, pipeKey(t.depth ? kPipeLoadDepth : kPipeLoadColor, false, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                t.depth ? 0u : 0xFu, t.depth, t.depth, VK_COMPARE_OP_ALWAYS));
        bindVram(*cmd);
        cmd->set_storage_buffer(0, 4, *swizzleGpu);
        cmd->set_scissor({{0, y0 * S}, {t.width * scale, static_cast<uint32_t>(y1 - y0) * scale}});
        cmd->push_constants(&push, 0, sizeof(push));
        cmd->draw(3);
        cmd->end_render_pass();
        appliedCmd = nullptr;
        count("render passes");
    }
loaded:
    t.loadedPages |= need;
    feedbackStale |= need;
    if (!t.depth)
        ++t.alphaEpoch; // new alpha from the VRAM: stencils of this target are stale
    count("page loads", need.count());
    const bool s_check = g_pcEnv_PS2X_PC_LOAD_CHECK;
    if (s_check && !t.depth)
    {
        // Debug: the loaded pages of the image against the VRAM (downloaded).
        const PageSet gp = t.gpuPages;
        t.gpuPages.reset(); // keep this target out of the download's write-backs
        downloadVram();
        t.gpuPages = gp;
        ensureCmd();
        Vulkan::BufferCreateInfo info{};
        info.size = static_cast<VkDeviceSize>(t.width) * t.height * 4u;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.domain = Vulkan::BufferDomain::CachedHost;
        auto rb = device.create_buffer(info);
        gpuFullBarrier();
        cmd->copy_image_to_buffer(*rb, *t.image, 0, {0, 0, 0}, {t.width, t.height, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        gpuFullBarrier();
        submitAndWait();
        const auto *px = static_cast<const uint32_t *>(device.map_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT));
        int bad = 0;
        for (uint32_t pg = 0; pg < kPages; ++pg)
        {
            if (!need.test(pg))
                continue;
            int x0, y0, w, h;
            pageRect(t, pg, x0, y0, w, h);
            for (int y = y0; y < y0 + h && y < static_cast<int>(t.height); ++y)
                for (int x = x0; x < x0 + w && x < static_cast<int>(t.width); ++x)
                {
                    const uint32_t got = px[static_cast<size_t>(y) * t.width + x], want = vramToTarget(t, readPixel(t.psm, t.fbp * 32u, t.fbw, x, y));
                    if (got != want && bad++ < 3)
                        std::fprintf(stdout, "[loadcheck]   (%d,%d) image %08x vram %08x%s", x, y, got, want, "\n");
                }
        }
        device.unmap_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT);
        if (bad)
            std::fprintf(stdout, "[loadcheck] target %u/%u psm %x: %d pixels differ after loading %zu pages%s", t.fbp, t.fbw, t.psm, bad, need.count(), "\n");
    }
}

void Renderer::writeBack(Target &t, const char *why, const PageSet *only)
{
    PcTsc tsc_(PcTsc::kWriteBack);
    ScopeTime scopeTime_(*this, "time ns: writeBack");
    const PageSet sel = only ? (t.gpuPages & *only) : t.gpuPages;
    if (!sel.none())
        gpuSection("write-backs");
    if (sel.none())
        return;
    ++resolveEpoch;
    if (detailStats())
    {
        char what[96];
        std::snprintf(what, sizeof(what), "write-backs: %s (target %u/%u psm %x)", why, t.fbp, t.fbw, t.psm);
        count(std::string(what));
    }
    if (tracePage() >= 0 && sel.test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u write-back fbp=%u fbw=%u psm=%x depth=%d %ux%u\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu, t.fbp, t.fbw, t.psm, t.depth ? 1 : 0, t.width, t.height);
    int y0 = INT32_MAX, y1 = 0;
    for (uint32_t p = 0; p < kPages; ++p)
        if (sel.test(p))
        {
            int x, y, w, h;
            pageRect(t, p, x, y, w, h);
            y0 = std::min(y0, y);
            y1 = std::max(y1, y + h);
        }
    y1 = std::min<int>(y1, static_cast<int>(t.height));
    if (y0 < y1)
    {
        flushBatch();
        endPass("pass end: write-back");
        ensureVram();
        ensureCmd();
        VramPush p{};
        p.a[0] = 1;
        p.a[1] = static_cast<int32_t>(t.psm);
        p.a[2] = static_cast<int32_t>(t.fbp * 32u);
        p.a[3] = static_cast<int32_t>(t.fbw);
        p.b[0] = static_cast<int32_t>(t.width);
        p.b[1] = y0;
        p.b[2] = y1 - y0;
        p.b[3] = t.depth ? 1 : 0;
        const float zscale = static_cast<float>(depthScale(t.psm));
        std::memcpy(&p.c[0], &zscale, 4);
        p.c[1] = static_cast<int32_t>(scale);
        for (uint32_t pg = 0; pg < kPages; ++pg)
            if (sel.test(pg))
                p.mask[pg >> 5] |= 1u << (pg & 31u);
        dispatchVram(p, static_cast<uint32_t>(t.width) * static_cast<uint32_t>(y1 - y0), nullptr, t.image.get());
        gpuWrotePages(sel); // [legendia] written on the GPU
    }
    for (uint32_t pg = 0; pg < kPages; ++pg)
        if (sel.test(pg))
            ++pageVersion[pg];
    stampWho = "write-back";
    stampPages(sel);
    stampWho = "other";
    t.gpuPages &= ~sel;
    topBytes(t, sel); // [legendia] (a Z24 target's known top bytes of these pages)
    t.topPending &= t.gpuPages;
    ++gpuMarkEpoch; // Submit's marks of written pages start again
    // The VRAM changed under every other target's copy of these pages: they reload before use.
    for (auto &o : targets)
        if (o.get() != &t)
            o->loadedPages &= ~sel;
    count("target write-backs");
}
} // namespace ps2x::pc_renderer
