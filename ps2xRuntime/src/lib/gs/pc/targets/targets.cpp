// Render targets: the image pool, allocation and growth, and finding the target a draw writes.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

Vulkan::ImageHandle Renderer::takeImage(const Vulkan::ImageCreateInfo &info)
{
    auto &list = imagePool[poolKey(info.width, info.height, info.format)];
    const bool s_noPool = g_pcEnv_PS2X_PC_NO_IMAGEPOOL; // debug
    if (!s_noPool && !list.empty())
    {
        Vulkan::ImageHandle h = list.back();
        list.pop_back();
        // Cleared, as a new image is: a reused image must not show its previous target's pixels anywhere the
        // new target has not loaded or drawn yet (that made blocks of old pictures flicker on the title screen).
        flushBatch();
        endPass("pass end: pool image clear");
        snapDrop();
        ensureCmd();
        gpuSection("pool clears");
        gpuUse(h.get(), GpuUse::TransferWrite);
        gpuSync();
        VkClearValue zero{};
        auditOp("pool image clear");
        auditImage(h.get(), VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        cmd->clear_image(*h, zero);
        count("target images reused (cleared)");
        return h;
    }
    count("target images allocated");
    return createImage(info);
}

void Renderer::makeListedTargetImages()
{
    targetImagesMade = true;
    if (g_pcEnv_PS2X_PC_NO_IMAGEPOOL)
        return;
    // (At most ~1.5 GB of them: the list only grows.)
    uint64_t bytes = 0;
    uint32_t made = 0;
    for (const auto &[key, n] : targetImageList)
    {
        const uint32_t width = static_cast<uint32_t>(key & 0xFFFFu), rows = static_cast<uint32_t>((key >> 16) & 0xFFFFu);
        const bool depth = (key >> 32) & 1u;
        if (width == 0u || rows == 0u || rows > kTargetRows || width > 2048u)
            continue;
        const Vulkan::ImageCreateInfo info = targetImageInfo(width, rows, depth);
        const uint64_t one = static_cast<uint64_t>(info.width) * info.height * (depth ? 8u : 4u);
        for (uint32_t i = 0; i < std::min<uint32_t>(n, 8u) && bytes + one <= (3ull << 29); ++i)
        {
            Vulkan::ImageHandle h = createImage(info);
            if (!h)
                break;
            returnImage(h);
            bytes += one;
            ++made;
        }
    }
    if (made)
        std::fprintf(stderr, "[gs] %u target images made from the list (%.0f MB)\n", made, static_cast<double>(bytes) / 1048576.0);
    // [legendia] A reserve of memory for target images of sizes no list knows yet: Granite suballocates them from
    // 64 MB blocks of device memory, and a new block is a vkAllocateMemory that Windows zeroes (1.6-3 ms, measured;
    // every fourth new 2048x1792 image at scale 4). Images that fill ~512 MB of blocks are made and dropped here;
    // Granite keeps the freed blocks and gives them to the next target images, so a new size costs ~0.05 ms.
    {
        const Vulkan::ImageCreateInfo info = targetImageInfo(512u, 512u, false);
        const uint64_t one = static_cast<uint64_t>(info.width) * info.height * 4u;
        const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(64u, (512ull << 20) / one));
        std::vector<Vulkan::ImageHandle> reserve;
        reserve.reserve(n);
        for (uint32_t i = 0; i < n; ++i)
            if (Vulkan::ImageHandle h = device.create_image(info))
                reserve.push_back(std::move(h));
        std::fprintf(stderr, "[gs] %zu images' worth of target memory reserved (%.0f MB)\n", reserve.size(),
                     static_cast<double>(reserve.size() * one) / 1048576.0);
    }
}

void Renderer::allocateTarget(Target &t, uint32_t rows)
{
    ++resolveEpoch;
    snapDrop();
    const PageDims d = pageDims(t.psm);
    rows = std::min<uint32_t>(kTargetRows, ((std::max<uint32_t>(rows, d.h) + d.h - 1u) / d.h) * d.h);
    if (!targetImagesMade)
        makeListedTargetImages();
    // [legendia] A target that grows does so in steps of about half its height, not to exactly the rows asked for:
    // some effects grow a target a page of rows at a time (b3000: 1792 to 5248 rows at scale 4 in 28 images, each
    // a new size and the large ones a new 64 MB block of memory). Within the image's rows it grows in place; the
    // draw pass's viewport is the target's height, not the image's (beginDrawPass), so the pixels are the same.
    if (t.image && rows <= t.imageRows)
    {
        flushBatch();
        endPass("pass end: target grow");
        // (The rows below the old height hold nothing loaded or drawn: as for a new image, nothing is known.)
        if (t.depth)
            t.stencil = {};
        else
            ++t.alphaEpoch;
        t.height = rows;
        t.pages = pagesOf(t.fbp, t.fbw, t.psm, 0, 0, static_cast<int>(t.width), static_cast<int>(t.height));
        t.pagesHeight = t.height;
        count("targets grown in place");
        return;
    }
    uint32_t imageRows = rows;
    if (t.image && !g_pcEnv_PS2X_PC_NO_IMAGEPOOL)
        imageRows = std::min<uint32_t>(kTargetRows, ((std::max<uint32_t>(rows, t.height + t.height / 2u) + d.h - 1u) / d.h) * d.h);
    auto info = targetImageInfo(t.width, imageRows, t.depth);
    if (imagePool[poolKey(info.width, info.height, info.format)].empty())
    {
        // A new image: counted for the list (the pool keeps it, so the count is the most in use at once).
        const uint32_t n = ++targetImageSession[targetImageKey(t.width, imageRows, t.depth)];
        const auto it = targetImageList.find(targetImageKey(t.width, imageRows, t.depth));
        if (it == targetImageList.end() || it->second < n)
            targetImagesChanged = true;
    }
    auto image = takeImage(info);
    // A new image: a depth image's stencil holds nothing yet (the growth copies the depth only); a colour image's
    // alpha is new to every stencil.
    if (t.depth)
        t.stencil = {};
    else
        ++t.alphaEpoch;
    if (t.image)
    {
        flushBatch();
        endPass("pass end: target grow");
        ensureCmd();
        gpuSection("target grow copies");
        gpuFullBarrier();
        const VkImageAspectFlags aspect = t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        auditOp("target grow copy", t.fbp);
        auditImage(t.image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        auditImage(image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        cmd->copy_image(*image, *t.image, {0, 0, 0}, {0, 0, 0}, {t.width * scale, t.height * scale, 1}, {aspect, 0, 0, 1}, {aspect, 0, 0, 1});
        gpuFullBarrier();
        count("targets grown");
    }
    returnImage(t.image);
    t.image = image;
    t.imageRows = imageRows;
    t.height = rows;
    t.pages = pagesOf(t.fbp, t.fbw, t.psm, 0, 0, static_cast<int>(t.width), static_cast<int>(t.height));
    t.pagesHeight = t.height;
}

void Renderer::carryPages(const Target &src, Target &dst, const PageSet &pages)
{
    if (pages.none())
        return;
    flushBatch();
    endPass("pass end: page carry");
    ensureCmd();
    gpuSection("page carries");
    gpuFullBarrier();
    auditOp("page carry", dst.fbp);
    auditImage(src.image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditImage(dst.image.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const int S = static_cast<int>(scale);
    PageSet done;
    forEachPage(pages, [&](uint32_t pg)
                {
                    int sx, sy, sw, sh, dx, dy, dw, dh;
                    pageRect(src, pg, sx, sy, sw, sh);
                    pageRect(dst, pg, dx, dy, dw, dh);
                    if (sy + sh > static_cast<int>(src.imageRows) || dy + dh > static_cast<int>(dst.imageRows) ||
                        sx + sw > static_cast<int>(src.width) || dx + dw > static_cast<int>(dst.width))
                        return;
                    cmd->copy_image(*dst.image, *src.image, {dx * S, dy * S, 0}, {sx * S, sy * S, 0},
                                    {static_cast<uint32_t>(sw * S), static_cast<uint32_t>(sh * S), 1}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
                    done.set(pg);
                });
    gpuFullBarrier();
    snapMarkPages(dst, done);
    dst.loadedPages |= done;
    feedbackStale |= done;
    ++dst.alphaEpoch; // (new alpha in the image: as a load)
    ++resolveEpoch;
    texCacheValid = false;
    dropFast();
    count("page carries", done.count());
    if (detailStats())
    {
        char why[96];
        std::snprintf(why, sizeof(why), "page carry %u/%u -> %u/%u (h %u -> %u)", src.fbp, src.fbw, dst.fbp, dst.fbw, src.height, dst.height);
        count(std::string(why), done.count());
    }
    if (tracePage() >= 0 && done.test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u page carry fbp=%u fbw=%u -> fbp=%u fbw=%u psm=%x\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu, src.fbp, src.fbw, dst.fbp, dst.fbw, dst.psm);
}

Target *Renderer::resolveTarget(uint32_t fbp, uint32_t fbw, uint32_t psm, bool depth, const PageSet &touched, uint32_t rows, int32_t &dx, int32_t &dy,
                      int32_t wantDx, int32_t wantDy)
{
    PcTsc tsc_(PcTsc::kTarget);
    Target *found = nullptr;
    const PageDims d = pageDims(psm);
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(fbw, 1u) * 64u) / d.w);
    uint32_t bestDelta = UINT32_MAX;
    uint32_t wantDelta = UINT32_MAX;
    if (wantDx >= 0 && wantDy >= 0 && wantDx % static_cast<int32_t>(d.w) == 0 && wantDy % static_cast<int32_t>(d.h) == 0)
        wantDelta = static_cast<uint32_t>(wantDy) / d.h * perRow + static_cast<uint32_t>(wantDx) / d.w;
    for (auto &t : targets)
    {
        if (t->depth != depth || t->psm != psm || t->fbw != fbw)
            continue;
        const uint32_t delta = (fbp + kPages - t->fbp) % kPages;
        if (wantDelta != UINT32_MAX && delta != wantDelta)
            continue;
        // [legendia] A buffer that starts in the middle of the target's rows: only when every page asked for lies
        // to the right of that column in the target. A page left of it is one the buffer reaches by wrapping to the
        // target's next row, which the target's image cannot show as one rectangle: the movie's 640-wide frame at
        // page 0 was taken from a 640-wide target at page 449 (made for a texture over those pages, tall enough to
        // wrap past the VRAM's end), three pages in, and lost its last three pages of every row (the movie after
        // the first battle at a scale above 1, 2026-12-19).
        const uint32_t col = delta % perRow;
        if (col != 0u && wantDelta == UINT32_MAX)
        {
            bool fits = true;
            forEachPage(touched, [&](uint32_t pg) { fits = fits && ((pg + kPages - t->fbp) % kPages) % perRow >= col; });
            if (!fits)
                continue;
        }
        if (delta < (t->height / d.h) * perRow && delta < bestDelta)
        {
            bestDelta = delta;
            found = t.get();
        }
    }
    if (found)
    {
        dx = static_cast<int32_t>((bestDelta % perRow) * d.w);
        dy = static_cast<int32_t>((bestDelta / perRow) * d.h);
        if (static_cast<uint32_t>(dy) + rows > found->height && found->height < kTargetRows)
        {
            if (passColor == found || passDepth == found || batchKey.color == found || batchKey.depth == found)
            {
                flushBatch();
                endPass("pass end: target alias");
            }
            allocateTarget(*found, static_cast<uint32_t>(dy) + rows);
        }
    }
    else
    {
        auto t = std::make_unique<Target>();
        t->id = nextTargetId++;
        t->fbp = fbp;
        if (wantDelta != UINT32_MAX)
        {
            t->fbp = (fbp + kPages - wantDelta) % kPages;
            rows += static_cast<uint32_t>(wantDy);
            count("targets made at a matching offset");
        }
        t->fbw = std::max<uint32_t>(fbw, 1u);
        t->psm = psm;
        t->depth = depth;
        t->width = t->fbw * 64u;
        allocateTarget(*t, rows);
        found = t.get();
        targets.push_back(std::move(t));
        dx = wantDelta != UINT32_MAX ? wantDx : 0;
        dy = wantDelta != UINT32_MAX ? wantDy : 0;
        count("targets created");
    }
    // Other layouts over these pages: back to VRAM and gone.
    for (size_t i = 0; i < targets.size();)
    {
        Target &o = *targets[i];
        // (A target of this layout whose rows start at another column than the found one's holds the same pages
        // at places the found one cannot share: as another layout.)
        if (&o != found && (targetPages(o) & touched & (o.gpuPages | o.loadedPages)).any() &&
            (!(o.depth == depth && o.psm == psm && o.fbw == fbw) || wantDelta != UINT32_MAX ||
             ((found->fbp + kPages - o.fbp) % kPages) % perRow != 0u))
        {
            // [legendia] The pages the other layout holds that this target's image covers: copied over at the
            // image's scale (carryPages) rather than reloaded from the VRAM at the GS's resolution.
            const bool carry = scale > 1u && !g_pcEnv_PS2X_PC_NO_PAGE_CARRY && !o.depth && !found->depth && o.psm == found->psm && o.image &&
                               found->image;
            const PageSet held = carry ? (o.gpuPages | o.loadedPages) & targetPages(o) & targetPages(*found) : PageSet{};
            writeBack(o, "aliased by another layout");
            if (held.any())
                carryPages(o, *found, held & ~found->loadedPages & ~found->gpuPages);
            o.loadedPages &= ~touched;
            ++resolveEpoch; // (the fast path's loaded pages are no longer all there)
            if (o.loadedPages.none())
            {
                if (passColor == &o || passDepth == &o || batchKey.color == &o || batchKey.depth == &o)
                {
                    flushBatch();
                    endPass("pass end: target alias");
                }
                returnImage(o.image);
                ++resolveEpoch;
                targets.erase(targets.begin() + static_cast<std::ptrdiff_t>(i));
                count("targets dropped (aliased)");
                continue;
            }
        }
        ++i;
    }
    return found;
}
} // namespace ps2x::pc_renderer
