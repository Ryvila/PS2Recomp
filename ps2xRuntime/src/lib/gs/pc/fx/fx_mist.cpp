// [legendia] PC renderer: the field's mist. Moved out of native_fx.cpp unchanged.
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
} // namespace ps2x::pc_renderer
