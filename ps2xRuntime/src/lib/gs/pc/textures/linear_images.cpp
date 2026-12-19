// Linear images: textures for bilinear draws decoded per draw group to RGBA images.
#include "../renderer.h"

#include "pc_texrgba_comp.h"
#include "pc_texmip_comp.h"

namespace ps2x::pc_renderer
{

bool Renderer::linTable()
{
    if (linTableBroken)
        return false;
    const uint32_t n = std::max<uint32_t>(1u, static_cast<uint32_t>(linSlots.size()));
    if (!linPool || !linPool->allocate_descriptors(n))
    {
        if (linPool)
            linPoolsRetire.push_back(std::move(linPool));
        linPool = device.create_bindless_descriptor_pool(Vulkan::BindlessResourceType::Image, 64u, std::max<uint32_t>(65536u, n * 4u));
        if (!linPool || !linPool->allocate_descriptors(n))
        {
            linTableBroken = true;
            linPool.reset();
            count("linear images: no bindless descriptors (the entries read as before)");
            return false;
        }
        count("linear images: table pools");
    }
    Vulkan::Image *d = dummyImage();
    for (uint32_t i = 0; i < n; ++i)
        linPool->push_texture((i < linSlots.size() && linSlots[i] ? linSlots[i].get() : d)->get_view());
    linPool->update();
    linSet = linPool->get_descriptor_set();
    ++linSetGen;
    count("linear images: tables written");
    count("linear images: table descriptors written", n);
    return true;
}

bool Renderer::linTexelContent(uint32_t gi, const int (&r)[4], uint64_t &out)
{
    const uint64_t rect = static_cast<uint64_t>(r[0]) | (static_cast<uint64_t>(r[1]) << 12) | (static_cast<uint64_t>(r[2]) << 24) | (static_cast<uint64_t>(r[3]) << 36);
    LinTexelMemo &m = linTexelMemo[linMix(linMix(0x7Dull, gi), rect)];
    const TcGroup &g = tcGroups[gi];
    if (m.blocks.empty())
        m.blocks = r[0] == g.x0 && r[2] == g.y0 && r[1] == g.x0 + g.w && r[3] == g.y0 + g.h ? g.blocks : tcBlocksOf(g.psm, g.tbp0, g.tbw, r[0], r[2], r[1] - r[0], r[3] - r[2]);
    if (m.stamp != vramStampNow)
    {
        uint64_t h = 0x84222325CBF29CE4ull;
        bool ok = true;
        for (uint16_t blk : m.blocks)
        {
            const uint32_t p = blk >> 5;
            uint64_t bh;
            if (tcPageHashed(p))
                bh = blockHash[p][blk & 31u];
            else if (wordKnown[blk] == ~0ull)
            {
                const uint8_t *src = vram + static_cast<size_t>(blk) * 256u;
                uint64_t a = 0x9E3779B97F4A7C15ull, c = 0xC2B2AE3D27D4EB4Full;
                for (size_t i = 0; i < 256u; i += 16u)
                {
                    uint64_t w[2];
                    std::memcpy(w, src + i, 16);
                    a = (a ^ w[0]) * 0x9E3779B97F4A7C15ull;
                    c = (c ^ w[1]) * 0xC2B2AE3D27D4EB4Full;
                    a ^= a >> 31;
                    c ^= c >> 29;
                }
                uint64_t x = a ^ std::rotl(c, 23);
                x ^= x >> 33;
                x *= 0xFF51AFD7ED558CCDull;
                x ^= x >> 33;
                bh = x; // (as tcPageHashed hashes a block)
            }
            else
            {
                ok = false;
                break;
            }
            h = (h ^ bh ^ blk) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        m.stamp = vramStampNow;
        m.content = h;
        m.ok = ok;
    }
    out = m.content;
    return m.ok;
}

void Renderer::linBind(DrawState &ds, const GSTex0Reg &curTex0)
{
    if (g_pcEnv_PS2X_PC_NO_LINEAR_IMAGES || !tcBuf)
        return;
    const uint32_t tm = static_cast<uint32_t>(ds.push.texMode[2]);
    if ((tm & (1u | 4u | 16u | 32u | 4096u | 16384u | static_cast<uint32_t>(kTcFlag) | static_cast<uint32_t>(kClutVertexFlag))) !=
            (1u | 4u | static_cast<uint32_t>(kTcFlag)) ||
        ds.texture || ds.clutSnap || ds.fx)
        return;
    ds.push.texOffset[1] = 0; // (no linear image: pc_draw.frag reads the entry)
    if (tcUsedEntry >= tcEntries.size() || linTableBroken)
        return;
    const TcEntry &e = tcEntries[tcUsedEntry];
    if (!e.live || e.word != static_cast<uint32_t>(ds.push.texOffset[0]))
        return;
    const TcGroup &g = tcGroups[e.group];
    const uint32_t bits = tcBits(g.psm);
    const bool pal = bits == 4u || bits == 8u;
    // The CLUT entries the draw reads: a CPU slot's, else the CPU's copy of the CLUT buffer (trClut, kept from the
    // host copy of the VRAM at every load) where it knows them all.
    uint32_t cslot = 0, base = 0;
    const uint32_t *palSrc = nullptr;
    if (pal)
    {
        const int32_t t = ds.push.tex0[3];
        const uint32_t slot1 = static_cast<uint32_t>(t) & 0xFFFFu;
        if (t > 0 && slot1 >= kClutSlots + 1u && slot1 - 1u - kClutSlots < kCpuClutSlots)
        {
            cslot = slot1 - 1u - kClutSlots;
            base = static_cast<uint32_t>(t) >> 16;
            palSrc = cpuClutCopy.data() + static_cast<size_t>(cslot) * 256u;
        }
        else if (t != 0 && !(tm & 4096u))
        {
            const GSTex0Reg &tx = curTex0;
            base = clutBase(tx.csa, bits == 4u);
            if (std::memchr(trClutOk.data() + base, 0, bits == 4u ? 16u : 256u) != nullptr)
            {
                count("linear images: CLUT entries not known on the CPU (the entry read as before)");
                return;
            }
            palSrc = trClut.data();
            cslot = kCpuClutSlots; // (the memo's slot for trClut)
        }
        else
        {
            count("linear images: CLUT from a target copy (the entry read as before)");
            return;
        }
    }
    // The CLUT's colours by content: per block of 16 entries (linPalBlockHash), a CPU slot's once per slot.
    const uint32_t n = bits == 4u ? 16u : 256u;
    uint64_t palHash = 0;
    if (pal)
    {
        if (linSlotMemo.size() != kCpuClutSlots + 1u)
            linSlotMemo.resize(kCpuClutSlots + 1u);
        if (cslot == kCpuClutSlots)
        {
            // trClut: a block hashed again when its version changed (a load from its memo brings the hash).
            uint64_t hh = 0x9AE16A3B2F90404Full;
            for (uint32_t blk = base >> 4; blk < (base + n) >> 4; ++blk)
            {
                if (linBlockVer[blk] != trClutBlockVer[blk] || !linBlockOk[blk])
                {
                    linBlockHash[blk] = linPalBlockHash(trClut.data() + blk * 16u);
                    linBlockVer[blk] = trClutBlockVer[blk];
                    linBlockOk[blk] = true;
                }
                hh = linMix(hh, linBlockHash[blk]);
            }
            palHash = hh;
        }
        else
        {
            LinSlotMemo &m = linSlotMemo[cslot];
            if (!m.valid || m.base != base || m.n != n)
            {
                uint64_t hh = 0x9AE16A3B2F90404Full;
                for (uint32_t blk = 0; blk < n / 16u; ++blk)
                {
                    // [legendia] Every CPU load takes a new slot, so this ran for nearly every bind (~35 000 blocks
                    // per vsync in the crowd, reading slots spread over 4 MB). A slot's block known equal to
                    // trClut's (cpuSlotTrVer) takes trClut's hash, made once per change of that block.
                    const uint32_t tb = ((base >> 4) + blk) & 15u;
                    if (cslot < kCpuClutSlots && cpuSlotTrVer[cslot][tb] != kNoVer && cpuSlotTrVer[cslot][tb] == trClutBlockVer[tb])
                    {
                        if (linBlockVer[tb] != trClutBlockVer[tb] || !linBlockOk[tb])
                        {
                            linBlockHash[tb] = linPalBlockHash(trClut.data() + tb * 16u);
                            linBlockVer[tb] = trClutBlockVer[tb];
                            linBlockOk[tb] = true;
                        }
                        hh = linMix(hh, linBlockHash[tb]);
                        continue;
                    }
                    uint32_t c[16];
                    for (uint32_t i = 0; i < 16u; ++i)
                        c[i] = palSrc[(base + blk * 16u + i) & 255u];
                    hh = linMix(hh, linPalBlockHash(c));
                }
                m = {base, n, hh, true, 0u};
            }
            palHash = m.hash;
        }
    }
    // The draw before with this entry, its inputs unchanged: its result.
    const std::array<int32_t, 11> in{ds.push.tex0[3], ds.push.texMode[0], ds.push.texMode[1], ds.push.texMode[2], ds.push.texRegion[0],
                                     ds.push.texRegion[1], ds.push.texRegion[2], ds.push.texRegion[3], ds.push.texInfo[0],
                                     ds.push.texInfo[1], ds.push.texInfo[2]};
    if (linLastBy.size() < tcEntries.size())
        linLastBy.resize(tcEntries.size());
    LinLast &linLast = linLastBy[tcUsedEntry];
    if (linLast.valid && linLast.entry == tcUsedEntry && linLast.gen == e.gen && linLast.stamp == vramStampNow &&
        linLast.pal == palHash && linLast.epoch == linEpoch && linLast.csa == curTex0.csa && linLast.in == in)
    {
        if (linLast.li && linLast.li->ready)
        {
            linLast.li->lastUse = linClock;
            linApply(ds, *linLast.li);
        }
        return;
    }
    linLast = {true, tcUsedEntry, e.gen, static_cast<uint32_t>(curTex0.csa), vramStampNow, palHash, linEpoch, in, nullptr};
    // The texels the sampler reads, per axis (pc_draw.frag replacementAxis): REPEAT and CLAMP the whole TW x TH,
    // REGION_CLAMP [MIN, MAX], REGION_REPEAT the span MSK + 1 at FIX when that is a plain repeat.
    int r[4];
    for (int axis = 0; axis < 2; ++axis)
    {
        const int mode = ds.push.texMode[axis], size = ds.push.texInfo[axis];
        const int lo = ds.push.texRegion[axis * 2], hi = ds.push.texRegion[axis * 2 + 1];
        int a0 = 0, a1 = size;
        if (mode == 2)
        {
            a0 = lo;
            a1 = hi + 1;
        }
        else if (mode == 3)
        {
            if ((lo & (lo + 1)) != 0 || (hi & lo) != 0)
            {
                count("linear images: REGION_REPEAT not a plain repeat (the entry read as before)");
                return;
            }
            a0 = hi;
            a1 = hi + lo + 1;
        }
        if (a1 <= a0)
            return;
        r[axis * 2] = a0;
        r[axis * 2 + 1] = a1;
    }
    if (r[0] < g.x0 || r[2] < g.y0 || r[1] > g.x0 + g.w || r[3] > g.y0 + g.h)
    {
        count("linear images: texels outside the entry (the entry read as before)");
        return;
    }
    const uint32_t texa = static_cast<uint32_t>(ds.push.texInfo[2]);
    // By the texels' content: a texture decoded again with the same content (the game streams the same textures
    // through a few areas every frame) keeps its image. One whose content the CPU does not know (drawn on the GPU)
    // gets none: it is decoded again every time it is written, and an image would be made for each.
    uint64_t texels = 0;
    if (!linTexelContent(e.group, r, texels))
    {
        count("linear images: texels not known on the CPU (the entry read as before)");
        return;
    }
    uint64_t key = linMix(linMix(linMix(0x51ull, linMix(e.group | (1ull << 40), texels)),
                                 static_cast<uint64_t>(r[0]) | (static_cast<uint64_t>(r[1]) << 16) | (static_cast<uint64_t>(r[2]) << 32) |
                                     (static_cast<uint64_t>(r[3]) << 48)),
                          texa);
    if (pal)
        key = linMix(key, palHash);
    auto [it, fresh] = linImages.try_emplace(key);
    LinImage &li = it->second;
    li.lastUse = linClock;
    linLast.li = &li;
    if (fresh)
    {
        li.entry = tcUsedEntry;
        li.gen = e.gen;
        li.group = e.group;
        li.content = e.content;
        li.byContent = e.hashed; // (an entry with the same content, if this one is gone: the texture cache's own name)
        li.x0 = r[0];
        li.y0 = r[2];
        li.w = r[1] - r[0];
        li.h = r[3] - r[2];
        li.texa = texa;
        if (pal)
        {
            for (uint32_t i = 0; i < n; ++i)
                li.pal[i] = palSrc[(base + i) & 255u];
            // (The lowest alpha its texels have: the cut-outs ask, submitOne.)
            std::array<bool, 256> used{};
            texrep::usedIndices(vram, g.tbp0, g.tbw, g.psm, r[0], r[2], r[1], r[3], used);
            li.minA = 255;
            for (uint32_t i = 0; i < n; ++i)
                if (used[i])
                {
                    const int a = clutEntryAlpha(li.pal[i], texa);
                    li.minA = std::min(li.minA, a);
                    if (a > 0)
                        li.coverA = li.coverA < 0 ? a : std::min(li.coverA, a);
                }
        }
        linPending.push_back(key);
        count("linear images: queued");
        // [legendia] Made at once (the render pass ends here), and this draw samples it: an image made where a pass
        // happens to end left the draws until then on the entry's exact weights, so the picture depended on how the
        // draws were batched (pc_regress.sh differed after every change of the batching). An image is made once per
        // content and palette. Debug PS2X_PC_TEX_LATE=1: where a pass ends, as before.
        static const bool s_late = std::getenv("PS2X_PC_TEX_LATE") != nullptr;
        if (s_late)
            return;
        const uint32_t used = tcUsedEntry;
        linRun();
        auto made = linImages.find(key);
        LinLast &now = linLastBy[used];
        if (made != linImages.end() && made->second.ready)
        {
            now.li = &made->second;
            linApply(ds, made->second);
        }
        else
            now.li = nullptr;
        return;
    }
    if (!li.ready)
        return;
    linApply(ds, li);
}

Vulkan::Program *Renderer::texRgbaProgram()
{
    if (!texRgbaProg)
    {
        Vulkan::ResourceLayout cl{};
        cl.push_constant_size = 16;
        cl.sets[0].storage_buffer_mask = 1u << 0;
        cl.sets[0].uniform_buffer_mask = 1u << 1;
        cl.sets[0].storage_image_mask = 1u << 2;
        cl.sets[0].fp_mask = 1u << 2;
        for (int b = 0; b < 3; ++b)
            cl.sets[0].meta[b].array_size = 1;
        texRgbaProg = device.request_program(pc_texrgba_comp, sizeof(pc_texrgba_comp), &cl);
    }
    return texRgbaProg;
}

Vulkan::Program *Renderer::texMipProgram()
{
    if (!texMipProg)
    {
        Vulkan::ResourceLayout cl{};
        cl.push_constant_size = 4;
        cl.sets[0].storage_image_mask = 3u;
        cl.sets[0].fp_mask = 3u;
        for (int b = 0; b < 2; ++b)
            cl.sets[0].meta[b].array_size = 1;
        texMipProg = device.request_program(pc_texmip_comp, sizeof(pc_texmip_comp), &cl);
    }
    return texMipProg;
}

void Renderer::linMips(const Vulkan::Image &image)
{
    const uint32_t levels = image.get_create_info().levels;
    if (levels < 2u)
        return;
    cmd->set_program(texMipProgram());
    // Down: each level from the one above it. Up again: clear texels take the colour of the level below (as fillClear in
    // texpack/mip_chain.cpp); level 0 stays as it is.
    for (uint32_t pass = 1; pass < levels * 2u - 2u; ++pass)
    {
        const bool up = pass >= levels;
        const uint32_t l = up ? levels * 2u - 2u - pass : pass, from = up ? l + 1u : l - 1u;
        const uint32_t mode = up ? 1u : 0u;
        cmd->image_barrier(image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        cmd->push_constants(&mode, 0, sizeof(mode));
        cmd->set_storage_texture_level(0, 0, image.get_view(), from);
        cmd->set_storage_texture_level(0, 1, image.get_view(), l);
        cmd->dispatch((image.get_width(l) + 7u) / 8u, (image.get_height(l) + 7u) / 8u, 1u);
    }
}

void Renderer::linRun()
{
    ++linClock;
    if (linPending.empty())
        return;
    endPass("pass end: target change");
    std::vector<uint64_t> list;
    list.swap(linPending);
    bool bound = false;
    std::vector<const Vulkan::Image *> made;
    for (const uint64_t key : list)
    {
        auto it = linImages.find(key);
        if (it == linImages.end())
            continue;
        LinImage &li = it->second;
        const TcEntry *e = li.entry < tcEntries.size() ? &tcEntries[li.entry] : nullptr;
        if ((!e || !e->live || e->gen != li.gen) && li.byContent)
        {
            const TcGroup &g = tcGroups[li.group];
            auto c = g.byContent.find(li.content);
            e = c != g.byContent.end() && tcEntries[c->second].live ? &tcEntries[c->second] : nullptr;
            if (e)
            {
                li.entry = c->second;
                li.gen = e->gen;
            }
        }
        if (!e || !e->live || e->gen != li.gen)
        {
            linImages.erase(it);
            ++linEpoch;
            count("linear images: entry gone before the image was made");
            continue;
        }
        if (linSlotsFree.empty() && linSlots.size() >= kLinMaxSlots)
        {
            linImages.erase(it);
            ++linEpoch;
            count("linear images: table full (the entry read as before)");
            continue;
        }
        const uint32_t sizeKey = static_cast<uint32_t>(li.w) | (static_cast<uint32_t>(li.h) << 16);
        auto pooled = linFree.find(sizeKey);
        if (pooled != linFree.end() && !pooled->second.empty())
        {
            li.image = std::move(pooled->second.back());
            pooled->second.pop_back();
            linFreeBytes -= std::min<uint64_t>(linFreeBytes, linImageBytes(li.w, li.h));
            count("linear images: made in a let-go image");
        }
        else
        {
            Vulkan::ImageCreateInfo info = Vulkan::ImageCreateInfo::immutable_2d_image(static_cast<unsigned>(li.w), static_cast<unsigned>(li.h),
                                                                                       VK_FORMAT_R8G8B8A8_UNORM);
            info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
            info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            info.layout = Vulkan::ImageLayout::General;
            info.levels = linLevels(li.w, li.h);
            if (info.levels > 1u)
                info.misc |= Vulkan::IMAGE_MISC_CREATE_PER_MIP_LEVEL_VIEWS_BIT;
            li.image = createImage(info);
        }
        if (!li.image)
        {
            linImages.erase(it);
            ++linEpoch;
            continue;
        }
        gpuSection("linear images");
        gpuUse(tcBuf.get(), GpuUse::CompStorageRead);
        gpuUse(li.image.get(), GpuUse::CompStorageWrite);
        gpuSync();
        cmd->image_barrier(*li.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!bound)
        {
            cmd->set_program(texRgbaProgram());
            appliedCmd = nullptr;
            cmd->set_storage_buffer(0, 0, *tcBuf);
            bound = true;
        }
        if (li.image->get_create_info().levels > 1u)
            cmd->set_storage_texture_level(0, 2, li.image->get_view(), 0u);
        else
            cmd->set_storage_texture(0, 2, li.image->get_view());
        std::memcpy(cmd->allocate_constant_data(0, 1, 1024u), li.pal.data(), 1024u);
        const uint32_t push[4] = {e->word, static_cast<uint32_t>(li.x0) | (static_cast<uint32_t>(li.y0) << 16),
                                  static_cast<uint32_t>(li.w) | (static_cast<uint32_t>(li.h) << 16), li.texa};
        cmd->push_constants(push, 0, sizeof(push));
        cmd->dispatch((static_cast<uint32_t>(li.w) + 7u) / 8u, (static_cast<uint32_t>(li.h) + 7u) / 8u, 1u);
        if (li.image->get_create_info().levels > 1u)
        {
            linMips(*li.image);
            bound = false; // (the next image sets its program and buffer again)
        }
        li.ready = true;
        if (!linSlotsFree.empty())
        {
            li.slot = linSlotsFree.back();
            linSlotsFree.pop_back();
        }
        else
        {
            li.slot = static_cast<uint32_t>(linSlots.size());
            linSlots.emplace_back();
        }
        linSlots[li.slot] = li.image;
        made.push_back(li.image.get());
        linBytes += linImageBytes(li.w, li.h);
        count("linear images: made");
        count("linear images: texels made", static_cast<uint64_t>(li.w) * static_cast<uint64_t>(li.h));
    }
    // Visible to the draws now (one barrier): a pair's second pass samples its image inside a render pass, where
    // none can be placed (flushBatch declares only the base pass' texture).
    for (const Vulkan::Image *im : made)
        gpuUse(im, GpuUse::FragSampled);
    gpuSync();
    tcBound = false;
    if (!made.empty())
        linTable();
    if (linBytes > kLinBudget)
    {
        // The images used least recently go (and every one whose entry is gone); a draw state that holds one
        // keeps it (the handle), and the GPU's use of it ends before Granite frees it.
        std::vector<std::pair<uint64_t, uint64_t>> order;
        for (auto &[k, li] : linImages)
        {
            const TcEntry *e = li.entry < tcEntries.size() ? &tcEntries[li.entry] : nullptr;
            const bool gone = false; // (named by content: valid as long as it is kept)
            (void)e;
            order.push_back({gone ? 0u : li.lastUse, k});
        }
        std::sort(order.begin(), order.end());
        for (const auto &[use, k] : order)
        {
            if (linBytes <= kLinBudget / 4u * 3u && use != 0u)
                break;
            auto it = linImages.find(k);
            if (!it->second.ready)
                continue;
            const LinImage &li = it->second;
            // One a draw state still names stays (its slot must keep its image until that draw is recorded).
            auto holds = [&](const DrawState &d) { return d.linear && d.push.texOffset[1] == static_cast<int32_t>(li.slot) + 1; };
            bool held = holds(batchState) || holds(submitDs) || holds(fastDs) || holds(pairState);
            for (const BatchRec &r : batchRecs)
                held = held || holds(r.ds) || (r.paired && holds(r.pair));
            if (held)
                continue;
            ++namedGen;
            dropFastTableIf(holds); // (the table's states that name it resolve again)
            const uint64_t bytes = linImageBytes(li.w, li.h);
            linBytes -= std::min<uint64_t>(linBytes, bytes);
            // Its slot free for the next table (the tables before keep it for the draws recorded with them); the
            // image kept for one of the same size (no allocation): the GPU's reads of it are ordered before the
            // next write by the tracked barriers.
            if (li.slot < linSlots.size())
            {
                linSlots[li.slot].reset();
                linSlotsFree.push_back(li.slot);
            }
            if (linFreeBytes + bytes <= kLinBudget / 8u)
            {
                linFree[static_cast<uint32_t>(li.w) | (static_cast<uint32_t>(li.h) << 16)].push_back(li.image);
                linFreeBytes += bytes;
            }
            linImages.erase(it);
            ++linEpoch;
            count("linear images: let go");
        }
    }
}
} // namespace ps2x::pc_renderer
