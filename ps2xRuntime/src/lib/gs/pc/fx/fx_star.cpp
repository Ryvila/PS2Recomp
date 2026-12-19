// [legendia] PC renderer: the star effect (bright parts picked out, the streaks, the chain on its own image). Moved out of native_fx.cpp unchanged.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
} // namespace ps2x::pc_renderer
