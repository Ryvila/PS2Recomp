// Binding a draw's texture: from a target, the texture cache, a linear image or the VRAM.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

// [legendia] The texels a draw without a box of its own (texBox) can read: TW x TH, and on an axis with a region mode only the
// region, whatever the coordinates are. The game names its textures 1024 x 1024 and cuts out the part it has with
// REGION_REPEAT: taking all of TW x TH counted seven pages after a 64 x 64 texture's only one, and a draw that a target
// had drawn on one of those was read from that target, with the GS's weights and without its linear image.
std::array<int, 4> Renderer::texReach(const GSDrawState &st)
{
    const GSTex0Reg &tex = st.context.tex0;
    const uint64_t clamp = st.context.clamp;
    std::array<int, 4> r{0, 0, 1 << std::min<uint32_t>(tex.tw, 10u), 1 << std::min<uint32_t>(tex.th, 10u)};
    for (size_t axis = 0; axis < 2u; ++axis)
    {
        const uint32_t mode = static_cast<uint32_t>(clamp >> (axis * 2u)) & 3u;
        const int lo = static_cast<int>((clamp >> (4u + axis * 20u)) & 0x3FFu), hi = static_cast<int>((clamp >> (14u + axis * 20u)) & 0x3FFu);
        if (mode == 3u || (mode == 2u && lo <= hi)) // (REGION_REPEAT: (c & MIN) | MAX)
        {
            r[axis] = mode == 2u ? lo : hi;
            r[axis + 2u] = (mode == 2u ? hi : lo | hi) + 1;
        }
    }
    return r;
}

bool Renderer::bindTexture(const GSDrawState &st, DrawState &ds, const Target *drawTarget)
{
    PcTsc tsc_(PcTsc::kBind);
    const GSTex0Reg &tex = st.context.tex0;
    const std::array<int, 4> reach = texReach(st);
    const PageSet pages = texBoxValid ? pagesOf(tex.tbp0 >> 5, tex.tbw, tex.psm, texBox[0], texBox[1], texBox[2], texBox[3])
                                      : pagesOf(tex.tbp0 >> 5, tex.tbw, tex.psm, reach[0], reach[1], reach[2], reach[3]);
    // A texture inside one page of a 32-bit target, in any 32-bit format and buffer width: sample that page of the
    // target image (Z and colour layouts differ by their quadrants; a depth target gives its raw values).
    const bool s_noOnePage = g_pcEnv_PS2X_PC_NO_ONEPAGE; // debug: the rule off
    if (!s_noOnePage && texBoxValid && pages.count() == 1u && is32(tex.psm) && (tex.tbp0 & 31u) == 0u)
    {
        uint32_t page = 0;
        while (!pages.test(page))
            ++page;
        for (auto &t : targets)
        {
            if (!is32(t->psm) || t.get() == drawTarget || !(targetPages(*t).test(page)) || !((t->gpuPages | t->loadedPages).test(page)))
                continue;
            // A target holding the page with newer GPU writes wins over one that only loaded it.
            bool newer = false;
            for (auto &o : targets)
                if (o.get() != t.get() && o->gpuPages.test(page))
                    newer = true;
            if (newer && !t->gpuPages.test(page))
                continue;
            PageSet one;
            one.set(page);
            loadPages(*t, one);
            int px, py, pw, ph;
            pageRect(*t, page, px, py, pw, ph);
            const uint32_t rel = (page + kPages - (tex.tbp0 >> 5)) % kPages;
            const uint32_t perRow = std::max<uint32_t>(1u, tex.tbw);
            const int tx = static_cast<int>((rel % perRow) * 64u), ty = static_cast<int>((rel / perRow) * 32u);
            ds.texture = t->image;
            ds.push.texOffset[0] = px - tx;
            ds.push.texOffset[1] = py - ty;
            ds.texFlags = (isZ(tex.psm) != isZ(t->psm) ? 64 : 0) | (t->depth ? (t->psm == GS_PSM_Z32 ? 256 : 128) : 0);
            texCacheOther(tex);
            count("rtt one page (offset, any 32-bit format)");
            return true;
        }
    }
    // [legendia] A PSMCT32 texture over pages that colour targets of other buffer widths hold (PSMCT32 too): the
    // pages are brought into a target of the texture's own width (resolveTarget carries them over from the other
    // layouts at the image's scale, carryPages), which the next rule samples. Through the VRAM they came back at
    // the GS's resolution: the forest's water samples its 256-wide blur buffer while the game's 512-wide view of
    // the same pages (and a 128-wide one) hold them, and showed 8x8 blocks at scale 4.
    // Only when another width holds GPU writes of the pages (newer than the VRAM): pages it merely loaded are the
    // VRAM's, and pulling them in anyway also moved the blur buffers' pages out of and back into the frame's
    // target while the world map sampled the frame as a 512x512 texture (stripes of one GS pixel and a too-light
    // glow over the cloud shadows at scale 4).
    if (!g_pcEnv_PS2X_PC_NO_PAGE_CARRY && scale > 1u && tex.psm == GS_PSM_CT32 && (tex.tbp0 & 31u) == 0u && tex.tbw >= 1u && pages.any() &&
        !drawTarget)
    {
        bool other = false, ok = true;
        for (auto &t : targets)
            if (((t->gpuPages | t->loadedPages) & pages).any())
            {
                if (t->depth || t->psm != GS_PSM_CT32)
                    ok = false;
                else if (t->fbw != tex.tbw && (t->gpuPages & pages).any())
                    other = true;
            }
        if (ok && other)
        {
            const uint32_t base = tex.tbp0 >> 5;
            uint32_t last = 0;
            forEachPage(pages, [&](uint32_t pg) { last = std::max<uint32_t>(last, (pg + kPages - base) % kPages); });
            int32_t odx = 0, ody = 0;
            resolveTarget(base, tex.tbw, GS_PSM_CT32, false, pages, (last / tex.tbw + 1u) * 32u, odx, ody);
            count("rtt pages carried into the texture's width");
        }
    }
    // A texture over whole pages of a 32-bit target with the same buffer width, in any 32-bit format: sample the
    // target image (the page's quadrants swapped when the layouts differ, a depth image's raw values; a Z24 image's
    // top byte from the VRAM). The battle reads its depth buffer as PSMCT32 this way; through the VRAM it came
    // back at the GS's resolution, and the effect compared it with the scaled depth (lines on noses and cheeks).
    const bool s_noAligned = g_pcEnv_PS2X_PC_NO_RTT_ALIGNED; // debug: the rule off
    if (!s_noAligned && is32(tex.psm) && (tex.tbp0 & 31u) == 0u && tex.tbw >= 1u && pages.any())
    {
        for (auto &t : targets)
        {
            if (!is32(t->psm) || t.get() == drawTarget || t->fbw != tex.tbw || (pages & ~targetPages(*t)).any() ||
                ((t->gpuPages | t->loadedPages) & pages).none())
                continue;
            // No other target holds newer GPU writes of these pages.
            bool newer = false;
            for (auto &o : targets)
                if (o.get() != t.get() && (o->gpuPages & pages & ~t->gpuPages).any())
                    newer = true;
            if (newer)
                continue;
            const uint32_t delta = ((tex.tbp0 >> 5) + kPages - t->fbp) % kPages;
            const uint32_t perRow = std::max<uint32_t>(1u, t->fbw);
            if (delta >= (t->height / 32u) * perRow)
                continue;
            // (A Z24 image's top bytes: only PSMCT32 draws write them, and those targets went back to the VRAM when
            // the depth target took the pages over, so the VRAM is current; those a depth clear by halves left are
            // written now: topBytes.)
            if (t->depth && t->psm == GS_PSM_Z24 && tex.psm != GS_PSM_CT24 && tex.psm != GS_PSM_Z24)
                topBytes(*t, pages);
            loadPages(*t, pages);
            ds.texture = t->image;
            ds.push.texOffset[0] = static_cast<int32_t>((delta % perRow) * 64u);
            ds.push.texOffset[1] = static_cast<int32_t>((delta / perRow) * 32u);
            ds.texFlags = (isZ(tex.psm) != isZ(t->psm) ? 64 : 0) | (t->depth ? (t->psm == GS_PSM_Z32 ? 256 : 128) : 0);
            texCacheOther(tex);
            count("rtt aligned (whole pages, any 32-bit format)");
            return true;
        }
    }
    // [legendia] The pages of the texels the GS itself reads, where the primitive knows them (texExact; else all of
    // the box): what a read through the VRAM needs written back first. The margin's texel before a REGION_REPEAT
    // cell wraps to the far end of the region, so the box of the transition's 8-bit reads of its cell buffers (13 x
    // 16 texels read) spanned a megatexel and pages of other buffers, written back for every read.
    const PageSet readPages = texExactValid ? pagesOf(tex.tbp0 >> 5, tex.tbw, tex.psm, texExact[0], texExact[1], texExact[2], texExact[3]) : pages;
    // A target with the same format and layout: sample it (render to texture).
    Target *mapped = nullptr; // (the texture's memory read from this target's image by address, below)
    for (auto &t : targets)
    {
        if (t->depth || (t->gpuPages & readPages).none())
            continue;
        const bool s_noDirect = g_pcEnv_PS2X_PC_NO_RTT_DIRECT; // debug: always via the VRAM
        const bool sameFormat = !s_noDirect && (t->psm == tex.psm || (t->psm == GS_PSM_CT32 && tex.psm == GS_PSM_CT24));
        if (sameFormat && t->fbw == tex.tbw && (tex.tbp0 & 31u) == 0u)
        {
            const PageDims d = pageDims(t->psm);
            const uint32_t perRow = std::max<uint32_t>(1u, (t->fbw * 64u) / d.w);
            const uint32_t delta = ((tex.tbp0 >> 5) + kPages - t->fbp) % kPages;
            // No other target holds newer GPU writes of the target's pages the texture covers (as the aligned rule
            // asks): a page load would fill them from a VRAM that does not have those writes yet.
            bool newer = false;
            if (delta == 0u && t.get() != drawTarget)
            {
                const PageSet inside = pages & targetPages(*t);
                for (auto &o : targets)
                    if (o.get() != t.get() && (o->gpuPages & inside & ~t->gpuPages).any())
                        newer = true;
                if (newer)
                    count("rtt direct not taken: another target holds newer pages");
            }
            if (!newer && delta < (t->height / d.h) * perRow && delta == 0u && t.get() != drawTarget)
            {
                // The image must hold every page of the target the texture covers (pages never drawn come from the
                // VRAM copy).
                loadPages(*t, pages);
                ds.texture = t->image;
                // [legendia] The texture's rows past the target's last row are not in the image: there the GS reads
                // the memory after the buffer (another buffer's pages, or this draw's own target). The field's
                // shadow filter reads its 512x448 buffer as a 512x512 texture, the last 64 rows being the buffer it
                // draws to, and the battle transition's stars are laid over the frame with the row after their
                // 256x224 buffer under the bilinear filter. Those texels the shader reads from the VRAM
                // (pc_draw.frag targetTexel, kTexRowsFlag; the target's rows in tex0.w's high half, which a
                // 32-bit texture does not use for a CLUT), after the GPU writes to their pages have gone back.
                // Before, they came from whatever lay under the image's last row: the transition's frozen picture
                // got other values at the bottom, the stars' brightness (scaled by the picture's maximum) with it.
                // Unless the GS reads none of those rows itself: an FST sprite's box is the texels at its pixels and
                // one more each way for the bilinear filter, and a sprite that steps from texel centre to texel
                // centre gives that one the weight 0. Then the row after the target is only there for the sub-pixels
                // of a larger image, which take the target's last row instead (bit 30 of tex0.w). The field's soft
                // focus puts the frame's alpha back from the buffer at page 0 in seven such sprites, one texel to a
                // pixel, and each wrote a page of the depth buffer (the memory after that buffer) back for it.
                const PageSet outside = pages & ~targetPages(*t);
                const bool marginOnly = !g_pcEnv_PS2X_PC_NO_ROW_CLAMP && st.prim.type == GS_PRIM_SPRITE && st.prim.fst && st.linearFilter && texBoxValid &&
                                        texBox[3] - 1 <= static_cast<int>(t->height) && texBox[3] < (1 << std::min<uint32_t>(tex.th, 10u));
                if (outside.any() && marginOnly)
                {
                    ds.texFlags |= kTexRowsFlag;
                    ds.push.tex0[3] = static_cast<int32_t>((t->height << 16) | 0x40000000u);
                    count("rtt direct: the filter's row past the target is the target's last row");
                }
                else if (outside.any())
                {
                    syncPagesToVram(outside);
                    ds.texFlags |= kTexRowsFlag;
                    ds.push.tex0[3] = static_cast<int32_t>(t->height << 16);
                    count("rtt direct: rows past the target read from the VRAM");
                }
                texCacheOther(tex);
                count("rtt direct");
                if (tex.psm == GS_PSM_CT24)
                    count("rtt direct CT24 (alpha from TEXA not applied)");
                return true;
            }
        }
        // [legendia] The pages' GPU writes belong to one PSMCT32 colour target that spans every page the texture
        // reads: the shader reads each texel's word from that target's image at its GS address (pc_draw.frag
        // mapRead), whatever the texture's format, buffer width or base block. The battle transition's star
        // streaks read their buffers as T8 indices, as Z32 pages and in other widths, about 110 times a frame, and
        // each read wrote the target back and decoded the texture again on the worker (the thread full at 120).
        // Pages of the texture the target has not drawn on come into its image from the VRAM first.
        // Decided by the texels the GS itself reads where the primitive knows them (texExact): the margin's pages
        // may be another buffer's or outside the target (the shader keeps such a texel inside the image).
        if (!g_pcEnv_PS2X_PC_NO_RTT_MAPPED)
        {
            const PageSet &exactPages = readPages;
            Target *cand = nullptr;
            bool several = false;
            for (auto &o : targets)
                if ((o->gpuPages & exactPages).any())
                {
                    several = several || cand != nullptr;
                    cand = o.get();
                }
            if (cand && !several && !cand->depth && cand->psm == GS_PSM_CT32 && cand->fbw >= 1u && (exactPages & ~targetPages(*cand)).none())
            {
                loadPages(*cand, pages & targetPages(*cand));
                mapped = cand;
                mapPages = exactPages;
                break;
            }
            if (detailStats())
            {
                char why[160];
                if (!cand)
                    std::snprintf(why, sizeof(why), "rtt not mapped: no target holds the texels the GS reads (texture %u/%u psm %x, exact %d)", tex.tbp0 >> 5,
                                  tex.tbw, tex.psm, int(texExactValid));
                else if (several)
                    std::snprintf(why, sizeof(why), "rtt not mapped: several targets hold the pages (texture %u/%u psm %x, exact %d)", tex.tbp0 >> 5, tex.tbw,
                                  tex.psm, int(texExactValid));
                else if (cand->depth || cand->psm != GS_PSM_CT32)
                    std::snprintf(why, sizeof(why), "rtt not mapped: target %u/%u psm %x is not a PSMCT32 colour target", cand->fbp, cand->fbw, cand->psm);
                else
                    std::snprintf(why, sizeof(why), "rtt not mapped: pages outside target %u/%u (texture %u/%u psm %x, exact %d, %zu pages)", cand->fbp, cand->fbw,
                                  tex.tbp0 >> 5, tex.tbw, tex.psm, int(texExactValid), exactPages.count());
                count(std::string(why));
            }
        }
        if (detailStats())
        {
            char why[128];
            std::snprintf(why, sizeof(why), "rtt via VRAM: target %u/%u psm %x, texture %u/%u psm %x", t->fbp, t->fbw, t->psm,
                          tex.tbp0 >> 5, tex.tbw, tex.psm);
            count(std::string(why));
        }
        count("rtt via VRAM");
        break;
    }
    // The texture comes from the VRAM (the shader reads it in the GS layout): GPU writes to its pages go back first.
    // The GS's texture cache: until a TEXFLUSH, draws with the same texture read what the first one read (a pass
    // that reads its own target, as the field's screen filter does, sees the target as it was before the pass).
    if (!mapped)
        texCacheTouch(texCacheKeyOf(tex), readPages);
    const bool palettized = tex.psm == GS_PSM_T8 || tex.psm == GS_PSM_T4 || tex.psm == GS_PSM_T8H || tex.psm == GS_PSM_T4HL ||
                            tex.psm == GS_PSM_T4HH;
    if (palettized)
    {
        const bool t4 = tex.psm == GS_PSM_T4 || tex.psm == GS_PSM_T4HL || tex.psm == GS_PSM_T4HH;
        const uint32_t base = clutBase(tex.csa, t4);
        const uint32_t entries = t4 ? 16u : 256u;
        (void)entries;
        // The CLUT buffer: while the last load is still pending the VRAM has not changed since it, so the shader
        // reads the entries from the VRAM at CBP (no dispatch, no break in the render pass) when that load defines
        // every entry this draw uses; otherwise the ring slot (the pending loads run first).
        const bool s_noDirectClut = g_pcEnv_PS2X_PC_NO_DIRECT_CLUT; // debug
        if (clutSnapActive && t4)
            clutSnapMaterialize("CLUTs from a target copy into the ring: a T4 draw");
        const bool pending = lastClut.serial > clutFlushedSerial;
        if (clutSnapActive)
        {
            ds.push.tex0[3] = clutSnapX | (clutSnapY << 16);
            ds.texFlags |= kClutSnapFlag;
            ds.clutSnap = snapImage;
            count("CLUTs read from a target copy");
        }
        else if (!s_noDirectClut && pending && lastClut.csm == 0u && lastClut.t4 == t4 && lastClut.base == base && (t4 || lastClut.entries == 256u))
        {
            // (Through the load's page table version: bits 20-30.)
            ds.push.tex0[3] = static_cast<int32_t>(0x80000000u | (lastClut.cbp & 0x3FFFu) | (lastClut.cpsm << 14) |
                                                   ((lastClut.tableVersion & 0x7FFu) << 20));
            count("CLUTs read from the VRAM");
        }
        else
        {
            if (pending)
                flushCluts("CLUT loads run: a draw reads the CLUT");
            ds.push.tex0[3] = (clutGpuSlot + 1) | static_cast<int32_t>(base << 16); // the GPU CLUT slot, CSA
        }
    }
    if (mapped)
    {
        // (No texture pack image and no texture cache entry: the texels are the target's, not the VRAM's.)
        ds.texture = mapped->image;
        ds.texFlags |= kTexMapFlag;
        ds.push.texOffset[0] = static_cast<int32_t>(mapped->fbp);
        ds.push.texOffset[1] = static_cast<int32_t>(mapped->fbw);
        texCacheOther(tex);
        count("rtt mapped (the texels read from a target image by GS address)");
        return true;
    }
    if (g_pcEnv_PS2X_TEX_REPLACE)
        if (int maxA = -1; Vulkan::ImageHandle rep = [&] { ScopeTime scopeTime_(*this, "time ns: texrep lookup"); return trLookup(st, maxA); }())
        {
            ds.push.texOffset[0] = maxA; // (the original's highest alpha: pc_draw.frag replacementTexel limits the image's to it)
            ds.texture = std::move(rep);
            ds.replaced = true;
            ds.repMinA = trLastMinA;
            ds.repOrigMinA = trLastOrigMinA;
            ds.repOrigUsedMinA = trLastOrigUsedMinA;
            ds.coverA = trLastOrigCoverA;
            ds.texFlags |= kTrFlag;
            ds.push.texOffset[1] = trTableSlot(ds.texture); // (0: its image in uTex; pc_draw.frag replacementTexel)
            count("textures replaced (texture pack)");
            return true;
        }
    tcBind(st, ds);
    count("textures from VRAM");
    return true;
}
} // namespace ps2x::pc_renderer
