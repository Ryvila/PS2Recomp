// [legendia] PC renderer: the battles' shadows and the field's shadow. Moved out of native_fx.cpp unchanged.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
} // namespace ps2x::pc_renderer
