// The game's screen effects run natively (docs/plan.md R2): depth copies and effect library runs.
// [legendia] The effect code is written in several files:
//   native_fx.cpp   the markers followed, an effect library run, the effect's tables, a pass over pages
//                   (fxDrawPages), the debug dump of an image (this file)
//   fx_depth.cpp    depth halves and depth copies
//   fx_mist.cpp     the field's mist
//   fx_star.cpp     the star effect
//   fx_shadow.cpp   the shadows
//   fx_screen.cpp   the wobble, haze, glow, focus, freeze blur, tint, a buffer's maximum
//   fx_pass.h       Renderer::FxPass
#include "../renderer.h"
#include "runtime/gs/native_fx_ops.h"
#include "fx_pass.h"

namespace ps2x::pc_renderer
{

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
} // namespace ps2x::pc_renderer
