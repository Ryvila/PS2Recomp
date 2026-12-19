// Scanout: the displayed frame from the GS display registers, and letterboxed still pictures.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

Vulkan::ImageHandle Renderer::scanout(uint64_t pmode, uint64_t dispfb1, uint64_t display1, uint64_t dispfb2, uint64_t display2)
{
    // [legendia] A frame: the learns due now take effect (learnFrames).
    ++frameCount;
    trWaitLeftMs = g_pcEnv_PS2X_TEX_REPLACE_WAIT_MS;
    // [legendia] The frame was drawn without a pack's image it had asked for (trShort): the picture before stays.
    if (trLoader.ready.load(std::memory_order_acquire) != 0u)
        trTakeLoaded();
    if (g_pcEnv_PS2X_TEX_REPLACE)
        trReadsTick();
    const bool shortFrame = trShort;
    trShort = trAsked != 0u; // (what has not come yet may be drawn before it does, by a draw that asks for nothing)
    bool hold = false;
    if (!shortFrame)
        trHoldSpent = trHolding = false;
    else if (!trHoldSpent && g_pcEnv_PS2X_TEX_REPLACE_HOLD_MS > 0.0)
    {
        const auto now = std::chrono::steady_clock::now();
        if (!trHolding)
            trHeldSince = now;
        trHolding = true;
        hold = std::chrono::duration<double, std::milli>(now - trHeldSince).count() < g_pcEnv_PS2X_TEX_REPLACE_HOLD_MS;
        trHoldSpent = !hold;
    }
    count(hold ? "texrep: frames not shown (an image had not come)" : shortFrame ? "texrep: frames shown without an image asked for" : "texrep: frames whole");
    learnDue();
    // The read circuit: 1 when enabled (PMODE.EN1), else 2. (Merging both circuits is not done.)
    const bool en1 = (pmode & 1u) != 0u, en2 = (pmode & 2u) != 0u;
    if (!en1 && !en2)
        return {};
    const uint64_t dispfb = en1 ? dispfb1 : dispfb2, display = en1 ? display1 : display2;
    {   // Debug: PS2X_PC_DISPLOG=<first>,<last> (vblanks) prints the display registers at each scanout in that range.
        static const std::pair<uint64_t, uint64_t> s_r = []() { unsigned long long a = 0, b = 0; if (const char *v = std::getenv("PS2X_PC_DISPLOG")) std::sscanf(v, "%llu,%llu", &a, &b); return std::pair<uint64_t, uint64_t>{a, b}; }();
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (s_r.second && vb >= s_r.first && vb <= s_r.second)
            std::fprintf(stderr, "[disp] vb=%llu pmode=%llx dispfb1=%llx display1=%llx dispfb2=%llx display2=%llx\n", static_cast<unsigned long long>(vb),
                         static_cast<unsigned long long>(pmode), static_cast<unsigned long long>(dispfb1), static_cast<unsigned long long>(display1),
                         static_cast<unsigned long long>(dispfb2), static_cast<unsigned long long>(display2));
    }
    const uint32_t fbp = static_cast<uint32_t>(dispfb & 0x1FFu), fbw = static_cast<uint32_t>((dispfb >> 9) & 0x3Fu);
    const uint32_t psm = static_cast<uint32_t>((dispfb >> 15) & 0x1Fu);
    const uint32_t dbx = static_cast<uint32_t>((dispfb >> 32) & 0x7FFu), dby = static_cast<uint32_t>((dispfb >> 43) & 0x7FFu);
    const uint32_t magh = static_cast<uint32_t>((display >> 23) & 0xFu), magv = static_cast<uint32_t>((display >> 27) & 3u);
    const uint32_t dw = static_cast<uint32_t>((display >> 32) & 0xFFFu), dh = static_cast<uint32_t>((display >> 44) & 0x7FFu);
    const uint32_t w = std::max<uint32_t>(1u, (dw + 1u) / (magh + 1u)), h = std::max<uint32_t>(1u, (dh + 1u) / (magv + 1u));
    if (fbw == 0u || w > 2048u || h > 2048u)
        return {};
    flushCluts();
    // The displayed buffer as a target (an existing one in this layout, else a new one loaded from the VRAM).
    const PageSet pages = pagesOf(fbp, fbw, psm, static_cast<int>(dbx), static_cast<int>(dby), static_cast<int>(dbx + w),
                                  static_cast<int>(dby + h));
    namedFrame();
    if ((namedLogPages & pages).any())
        namedSettleLog("the picture shown");
    int32_t dx = 0, dy = 0;
    Target *t = resolveTarget(fbp, fbw, psm, false, pages, dby + h, dx, dy);
    loadPages(*t, pages);
    flushBatch();
    endPass("pass end: local copy");
    ensureCmd();
    if (!scanoutImage || scanoutImage->get_width() != w * scale || scanoutImage->get_height() != h * scale)
    {
        hold = false; // (no picture before of this size)
        auto info = Vulkan::ImageCreateInfo::render_target(w * scale, h * scale, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        scanoutImage = createImage(info);
    }
    const uint32_t sx = dbx + static_cast<uint32_t>(dx), sy = dby + static_cast<uint32_t>(dy);
    const uint32_t cw = std::min(w, t->width > sx ? t->width - sx : 0u), ch = std::min(h, t->height > sy ? t->height - sy : 0u);
    gpuFullBarrier();
    auditOp("scanout copy", t->fbp);
    auditImage(t->image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(scanoutImage.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (cw && ch && !hold)
        cmd->copy_image(*scanoutImage, *t->image, {0, 0, 0}, {static_cast<int32_t>(sx * scale), static_cast<int32_t>(sy * scale), 0},
                        {cw * scale, ch * scale, 1},
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    gpuFullBarrier();
    thashRecord();
    if (!fencedSinceScanout && !retiring.empty())
    {
        Vulkan::Fence fence; // (the page pool's resources come back at least once per frame)
        submitCmd(&fence);
    }
    else
        submitCmd();
    fencedSinceScanout = false;
    if (auditOn())
    {
        uint64_t vh = 1469598103934665603ull;
        for (size_t i = 0; i < 4u * 1024u * 1024u; i += 8u)
        {
            uint64_t w8;
            std::memcpy(&w8, vram + i, 8);
            vh = (vh ^ w8) * 1099511628211ull;
        }
        std::fprintf(stderr, "[ophash] vram %016llx known %zu ops %llu hash %016llx\n", static_cast<unsigned long long>(vh), hostValid.count(), static_cast<unsigned long long>(auStreamOps),
                     static_cast<unsigned long long>(auStreamHash));
        auStreamHash = 1469598103934665603ull;
        auStreamOps = 0;
    }
    cmd.reset();
    transientKeep.clear();
    drawsSinceSubmit = 0;
    count("scanouts");
    return scanoutImage;
}
} // namespace ps2x::pc_renderer
