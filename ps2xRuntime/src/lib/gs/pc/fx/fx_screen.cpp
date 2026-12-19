// [legendia] PC renderer: effects over the whole picture: the wobble, the haze, the glow, the focus, the freeze
// blur, the tint and a buffer's maximum. Moved out of native_fx.cpp unchanged.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
