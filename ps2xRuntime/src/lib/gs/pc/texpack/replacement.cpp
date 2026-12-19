// Texture replacement packs made for PCSX2: names, lookups, CLUT hashes and staging the loaded images.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::trEvict()
{
    std::vector<std::pair<uint64_t, texrep::Name>> loaded;
    for (const auto &[n, ti] : trImages)
        if (ti.state == 2)
            loaded.push_back({ti.lastUse, n});
    std::sort(loaded.begin(), loaded.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    ++namedGen;
    for (const auto &[use, n] : loaded)
    {
        if (trBytes <= g_pcEnv_PS2X_TEX_REPLACE_BUDGET / 4u * 3u)
            break;
        TrImage &ti = trImages[n];
        trBytes -= std::min<uint64_t>(trBytes, ti.bytes);
        ti = TrImage{}; // (Granite keeps the image until the GPU is done with it)
        count("texrep: images let go (GPU memory budget)");
    }
}

void Renderer::trReadsTick()
{
    trReads.clear();
    texrep::takeDiscReads(trReads);
    trVb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
    if (!trReads.empty())
        trOpen();
    if (trAheadFile.empty())
        return;
    for (const texrep::DiscRead &r : trReads)
    {
        // A read that goes on where another ended is the same run (a file read in pieces, a sound or movie stream):
        // the run's first read is what tells.
        bool goesOn = false;
        for (uint32_t &end : trReadEnds)
            if (end == r.lsn && end != 0u)
            {
                end = r.lsn + r.sectors;
                goesOn = true;
                break;
            }
        if (goesOn)
            continue;
        trReadEnds[trReadEndAt++ % trReadEnds.size()] = r.lsn + r.sectors;
        trRunStarts.push_back({trVb, r.lsn});
        uint32_t asked = 0;
        if (const auto it = trAhead.find(r.lsn); it != trAhead.end() && !it->second.empty())
        {
            for (const texrep::AheadEntry &e : it->second)
            {
                const auto file = trPack.files.find(e.name);
                if (file == trPack.files.end())
                    continue;
                TrImage &ti = trImages[e.name];
                if (ti.state != 0)
                    continue;
                ti.state = 1;
                ti.ahead = true;
                trLoader.request(e.name, file->second, false);
                ++asked;
                count("texrep: images asked ahead (after a read of the disc)");
            }
            trAheadFires.push_back({trVb, r.lsn, trUseClock});
        }
        if (trLog)
            std::fprintf(trLog, "read vb=%llu lsn=0x%x sectors=%u: %u images asked ahead\n", static_cast<unsigned long long>(trVb), r.lsn, r.sectors, asked);
    }
    while (!trRunStarts.empty() && trRunStarts.front().first + texrep::kAheadWindow < trVb)
        trRunStarts.pop_front();
    // A read's window is over: the images no draw used since lose a point, the others gain one.
    while (!trAheadFires.empty() && trAheadFires.front().vb + texrep::kAheadWindow < trVb)
    {
        const TrAheadFire fire = trAheadFires.front();
        trAheadFires.pop_front();
        const auto it = trAhead.find(fire.key);
        if (it == trAhead.end())
            continue;
        std::vector<texrep::AheadEntry> &list = it->second;
        for (size_t i = 0; i < list.size();)
        {
            const auto im = trImages.find(list[i].name);
            const bool used = im != trImages.end() && im->second.state == 2 && im->second.lastUse > std::max(fire.useClock, im->second.loadedUse);
            if (used && list[i].score < texrep::kAheadScoreMax)
            {
                ++list[i].score;
                trAheadDirty = true;
            }
            else if (!used)
            {
                trAheadDirty = true;
                if (--list[i].score == 0u)
                {
                    list[i] = list.back();
                    list.pop_back();
                    count("texrep: images no longer asked ahead (not drawn after the read)");
                    continue;
                }
            }
            ++i;
        }
    }
    if (trAheadDirty && trAheadSavedVb + texrep::kAheadWindow < trVb)
    {
        trAheadDirty = false;
        trAheadSavedVb = trVb;
        texrep::saveAhead(trAheadFile, trAhead);
    }
}

void Renderer::trLearn(const texrep::Name &n)
{
    if (trAheadFile.empty())
        return;
    size_t keys = 0;
    for (auto r = trRunStarts.rbegin(); r != trRunStarts.rend() && keys < texrep::kAheadKeys; ++r)
    {
        bool seen = false; // (the same read again within the window counts once)
        for (auto q = trRunStarts.rbegin(); q != r && !seen; ++q)
            seen = q->second == r->second;
        if (seen)
            continue;
        ++keys;
        std::vector<texrep::AheadEntry> &list = trAhead[r->second];
        bool have = false;
        for (texrep::AheadEntry &e : list)
            if (e.name == n)
            {
                have = true;
                if (e.score < texrep::kAheadScoreMax)
                {
                    ++e.score;
                    trAheadDirty = true;
                }
                break;
            }
        if (!have && list.size() < texrep::kAheadPerKey)
        {
            list.push_back({n, texrep::kAheadScoreNew});
            trAheadDirty = true;
            count("texrep: images learned for a read of the disc");
        }
    }
}

void Renderer::trTakeOne(texrep::Loader::Done &d)
{
    {
        TrImage &ti = trImages[d.name];
        ++namedGen; // (the names were given what stood in for it)
        if (trLog && d.asked != std::chrono::steady_clock::time_point{})
            std::fprintf(trLog, "took vb=%llu %s %ux%u %zu KB: queued %.2f ms, read %.2f ms (%s), prepare %.2f ms, taken after %.2f ms\n", static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)), texrep::formatName(d.name).c_str(),
                         d.img.width, d.img.height, d.bytes / 1024u, d.msQueued, d.msRead, d.kept ? "levels kept" : "levels made", d.msPrepare,
                         std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - d.asked).count());
        if (!d.ok)
        {
            ti.state = 3;
            std::fprintf(stderr, "[texrep] not loaded: %s\n", d.why.c_str());
            count("texrep: images not loaded");
            return;
        }
        Vulkan::ImageCreateInfo info = Vulkan::ImageCreateInfo::immutable_2d_image(d.img.width, d.img.height, static_cast<VkFormat>(d.img.vkFormat));
        info.levels = d.img.levels;
        if (d.gpu) // prepared on the loader thread (trStage): created there, or staged so only the transfer is recorded here
        {
            TrPrepared &prep = *static_cast<TrPrepared *>(d.gpu.get());
            if (prep.image)
            {
                ti.image = std::move(prep.image);
                count("texrep: images created on the loader thread");
            }
            else
            {
                ti.image = device.create_image_from_staging_buffer(info, &prep.staged);
                count("texrep: images staged on the loader thread");
            }
            d.gpu.reset();
        }
        else
        {
            std::vector<Vulkan::ImageInitialData> init(d.img.levels);
            for (uint32_t l = 0; l < d.img.levels; ++l)
                init[l] = {d.img.data.data() + d.img.offsets[l], 0u, 0u};
            ti.image = device.create_image(info, init.data());
        }
        ti.state = ti.image ? 2 : 3;
        ti.minA = d.img.minAlpha;
        if (ti.image)
        {
            ti.bytes = d.bytes ? d.bytes : d.img.bytes();
            ti.lastUse = ti.loadedUse = ++trUseClock;
            trBytes += ti.bytes;
            count("texrep: images loaded");
            if (d.img.levels > 1u)
                count(d.kept ? "texrep: images' smaller levels read from the kept files" : "texrep: images' smaller levels made (or the file's own)");
            if (trBytes > g_pcEnv_PS2X_TEX_REPLACE_BUDGET)
                trEvict();
        }
        else
            count("texrep: images not created");
    }
}

void Renderer::trStage(Vulkan::Device &dev, texrep::Loader::Done &d, unsigned threadIndex)
{
    const texrep::Image &img = d.img;
    Vulkan::TextureFormatLayout layout;
    layout.set_2d(static_cast<VkFormat>(img.vkFormat), img.width, img.height, 1u, img.levels);
    for (uint32_t l = 0; l < img.levels; ++l)
    {
        const size_t end = l + 1u < img.levels ? img.offsets[l + 1u] : img.data.size();
        if (end - img.offsets[l] != layout.get_layer_size(l))
            return;
    }
    Vulkan::BufferCreateInfo bi = {};
    bi.domain = Vulkan::BufferDomain::Host;
    bi.size = layout.get_required_size();
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto prep = std::make_shared<TrPrepared>();
    Vulkan::InitialImageBuffer &staged = prep->staged;
    staged.buffer = dev.create_buffer(bi, nullptr);
    if (!staged.buffer)
        return;
    void *mapped = dev.map_host_buffer(*staged.buffer, Vulkan::MEMORY_ACCESS_WRITE_BIT);
    if (!mapped)
        return;
    layout.set_buffer(mapped, layout.get_required_size());
    for (uint32_t l = 0; l < img.levels; ++l)
        std::memcpy(layout.data(0u, l), img.data.data() + img.offsets[l], layout.get_layer_size(l));
    dev.unmap_host_buffer(*staged.buffer, Vulkan::MEMORY_ACCESS_WRITE_BIT);
    layout.build_buffer_image_copies(staged.blits);
    if (threadIndex != ~0u)
    {
        // One loader thread at a time: they share the one thread index (its command pool) Granite gave the loader.
        static std::mutex one;
        std::lock_guard<std::mutex> g(one);
        Util::register_thread_index(threadIndex); // (this thread's index for Granite's command pools)
        Vulkan::ImageCreateInfo info = Vulkan::ImageCreateInfo::immutable_2d_image(img.width, img.height, static_cast<VkFormat>(img.vkFormat));
        info.levels = img.levels;
        prep->image = dev.create_image_from_staging_buffer(info, &staged);
        staged = {};
    }
    d.gpu = std::move(prep);
    d.img.data = {}; // (the staging buffer holds it now)
}

uint64_t Renderer::trClutHash(const GSDrawState &st)
{
    const GSTex0Reg &tex = st.context.tex0;
    const uint64_t ck = (static_cast<uint64_t>(tex.cpsm) & 63u) | (static_cast<uint64_t>(tex.csa) << 6) | (texrep::fourBit(tex.psm) ? 1ull << 11 : 0ull) |
                        (static_cast<uint64_t>(st.texa.ta0) << 12) | (static_cast<uint64_t>(st.texa.ta1) << 20) | (st.texa.aem ? 1ull << 28 : 0ull);
    if (trClutGen != trClutVer)
    {
        trClutGen = trClutVer;
        trClutMemoN = 0;
    }
    const uint32_t n = std::min<uint32_t>(trClutMemoN, static_cast<uint32_t>(trClutMemo.size()));
    for (uint32_t i = 0; i < n; ++i)
        if (trClutMemo[i].first == ck)
            return trClutMemo[i].second;
    const uint64_t h = texrep::hashClut(trClut.data(), tex.psm, tex.cpsm, tex.csa, st.texa.ta0, st.texa.ta1, st.texa.aem);
    trClutMemo[trClutMemoN++ % trClutMemo.size()] = {ck, h};
    return h;
}

void Renderer::trClutLoad(const GSTex0Reg &tex0, const GSTexClutReg &texclut, bool allKnown, const PageSet *readPages)
{
    const bool t4 = tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH;
    const uint32_t cpsm = tex0.cpsm;
    const bool c16 = cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
    const uint32_t fmt = c16 ? cpsm : static_cast<uint32_t>(GS_PSM_CT32);
    const uint32_t entries = t4 ? 16u : 256u;
    const uint32_t base = clutBase(tex0.csa, t4);
    const uint32_t n = std::min<uint32_t>(entries, 256u - base);
    const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
    TrClutLoadMemo *memo = nullptr;
    uint64_t stamp = 0;
    if (readPages)
    {
        const uint64_t key = static_cast<uint64_t>(tex0.cbp) | (static_cast<uint64_t>(cpsm) << 14) | (static_cast<uint64_t>(tex0.csm) << 20) |
                             (static_cast<uint64_t>(base) << 21) | (t4 ? 1ull << 29 : 0ull) | (static_cast<uint64_t>(texclut.cou) << 30) |
                             (static_cast<uint64_t>(texclut.cov) << 36) | (static_cast<uint64_t>(texclut.cbw) << 46) | (1ull << 63);
        forEachPage(*readPages, [&](uint32_t p) { stamp = std::max<uint64_t>(stamp, pageStamp[p]); });
        memo = &trClutLoadMemo[(key * 0x9E3779B97F4A7C15ull) >> 57];
        if (memo->valid && memo->key == key && memo->stamp == stamp)
        {
            // The same entries as last time: into the buffer where they differ, block by block.
            bool changed = false;
            for (uint32_t blk = base >> 4; blk < (base + n + 15u) >> 4; ++blk)
            {
                const uint32_t i0 = std::max(blk * 16u, base), i1 = std::min(blk * 16u + 16u, base + n);
                const uint64_t src = memo->gen * 16u + ((i0 - base) >> 4);
                if (i1 - i0 == 16u && trClutBlockSrcVer[blk] == trClutBlockVer[blk] && trClutBlockSrc[blk] == src)
                    continue;
                // (A whole block with constant sizes: compared and copied inline, not through the library.)
                const bool whole = i1 - i0 == 16u;
                const bool same = whole ? std::memcmp(trClut.data() + i0, memo->v.data() + (i0 - base), 64u) == 0 &&
                                              std::memcmp(trClutOk.data() + i0, memo->ok.data() + (i0 - base), 16u) == 0
                                        : std::memcmp(trClut.data() + i0, memo->v.data() + (i0 - base), (i1 - i0) * 4u) == 0 &&
                                              std::memcmp(trClutOk.data() + i0, memo->ok.data() + (i0 - base), i1 - i0) == 0;
                if (same)
                {
                    if (i1 - i0 == 16u)
                    {
                        trClutBlockSrc[blk] = src;
                        trClutBlockSrcVer[blk] = trClutBlockVer[blk];
                    }
                    continue;
                }
                if (whole)
                {
                    std::memcpy(trClut.data() + i0, memo->v.data() + (i0 - base), 64u);
                    std::memcpy(trClutOk.data() + i0, memo->ok.data() + (i0 - base), 16u);
                }
                else
                {
                    std::memcpy(trClut.data() + i0, memo->v.data() + (i0 - base), (i1 - i0) * 4u);
                    std::memcpy(trClutOk.data() + i0, memo->ok.data() + (i0 - base), i1 - i0);
                }
                ++trClutBlockVer[blk];
                if (i1 - i0 == 16u)
                {
                    trClutBlockSrc[blk] = src;
                    trClutBlockSrcVer[blk] = trClutBlockVer[blk];
                    // (Its hash with it: linBind need not hash the block again.)
                    linBlockHash[blk] = memo->bh[(i0 - base) >> 4];
                    linBlockVer[blk] = trClutBlockVer[blk];
                    linBlockOk[blk] = true;
                }
                changed = true;
            }
            if (changed)
                ++trClutVer;
            if (detailStats())
                count("CLUT mirror loads: the entries known (the same load, its pages unchanged)");
            return;
        }
        if (detailStats())
            count(!memo->valid ? "CLUT mirror loads read: no memo yet" : memo->key != key ? "CLUT mirror loads read: another load in its memo place" :
                                                                                           "CLUT mirror loads read: a page of it written since");
        memo->key = key;
        memo->stamp = stamp;
        memo->valid = true;
        memo->gen = ++trClutMemoGen;
    }
    bool changed = false;
    auto put = [&](uint32_t i, uint32_t v, bool ok)
    {
        if (memo)
        {
            memo->v[i - base] = v;
            memo->ok[i - base] = ok;
        }
        if (trClut[i] != v || trClutOk[i] != ok)
        {
            trClut[i] = v;
            trClutOk[i] = ok;
            changed = true;
            ++trClutBlockVer[i >> 4];
        }
    };
    if (tex0.csm == 0u)
    {
        const ClutPlaces &cp = clutPlaces(fmt, t4);
        const uint32_t first = tex0.cbp << cp.shift;
        for (uint32_t k = 0; k < n; ++k)
        {
            if (cp.bits == 32u)
            {
                const uint32_t w = (first + cp.at[k]) & 0xFFFFFu;
                put(base + k, words[w], allKnown || trWordKnown(w));
            }
            else
            {
                const uint32_t a = ((first + cp.at[k]) * 16u) & 0x1FFFFFFu;
                put(base + k, (words[a >> 5] >> (a & 31u)) & 0xFFFFu, allKnown || trWordKnown(a >> 5));
            }
        }
    }
    else
    {
        const gsupload::Locator loc(fmt);
        const uint32_t *swz = gsupload::swizzleTables().data();
        const uint32_t cbw = std::max<uint32_t>(texclut.cbw, 1u);
        for (uint32_t k = 0; k < n; ++k)
        {
            const uint32_t a = loc.bitAddr(swz, tex0.cbp, cbw, (texclut.cou * 16u + k) & 2047u, texclut.cov & 2047u) & 0x1FFFFFFu;
            const uint32_t v = c16 ? (words[a >> 5] >> (a & 31u)) & 0xFFFFu : words[a >> 5];
            put(base + k, v, allKnown || trWordKnown(a >> 5));
        }
    }
    if (memo)
        for (uint32_t i0 = 0; i0 + 16u <= n; i0 += 16u)
        {
            // The buffer's block now holds this fill (and its hash).
            const uint32_t blk = (base + i0) >> 4;
            memo->bh[i0 >> 4] = linPalBlockHash(memo->v.data() + i0);
            trClutBlockSrc[blk] = memo->gen * 16u + (i0 >> 4);
            trClutBlockSrcVer[blk] = trClutBlockVer[blk];
            linBlockHash[blk] = memo->bh[i0 >> 4];
            linBlockVer[blk] = trClutBlockVer[blk];
            linBlockOk[blk] = true;
        }
    if (changed)
        ++trClutVer;
}

Vulkan::ImageHandle Renderer::trLookup(const GSDrawState &st, int &maxA)
{
    static const std::pair<uint64_t, uint64_t> s_r = []() { unsigned long long a = 0, b = 0; if (const char *v = std::getenv("PS2X_TEX_REPLACE_TRACE")) std::sscanf(v, "%llu,%llu", &a, &b); return std::pair<uint64_t, uint64_t>{a, b}; }();
    maxA = -1;
    Vulkan::ImageHandle h = trLookupImpl(st, maxA);
    if (s_r.second)
    {
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (vb >= s_r.first && vb <= s_r.second)
        {
            const GSTex0Reg &t = st.context.tex0;
            std::fprintf(stderr, "[trtrace] vb=%llu tbp=%u tbw=%u psm=%x tw=%u th=%u cbp=%u csa=%u clamp=%llx %s\n", static_cast<unsigned long long>(vb), t.tbp0, t.tbw, t.psm, t.tw, t.th,
                         t.cbp, t.csa, static_cast<unsigned long long>(st.context.clamp), h ? "REP" : "orig");
        }
    }
    return h;
}

void Renderer::trOpen()
{
    if (!trLoaded)
    {
        trLoaded = true;
        trLoader.mips = texFilter() != 0;
        trLoader.threadCount = static_cast<unsigned>(std::clamp(g_pcEnv_PS2X_TEX_REPLACE_THREADS, 0, 16));
        if (!g_pcEnv_PS2X_TEX_REPLACE_NO_STAGE)
            trLoader.prepare = [dev = &device, ti = trThreadIndex](texrep::Loader::Done &d) { trStage(*dev, d, ti); };
        // The images' smaller levels are kept next to the pipeline cache.
        if (!g_pcEnv_PS2X_TEX_REPLACE_NO_KEEP)
            trLoader.cacheFolder = texrep::mipCacheFolder();
        if (const std::string folder = texrep::mipCacheFolder(); !folder.empty() && !g_pcEnv_PS2X_TEX_REPLACE_NO_AHEAD && !g_pcEnv_PS2X_TEX_REPLACE_SYNC)
        {
            trAheadFile = folder + "/ahead.map";
            texrep::loadAhead(trAheadFile, trAhead);
        }
        const auto t0 = std::chrono::steady_clock::now();
        trPack.load(g_pcEnv_PS2X_TEX_REPLACE);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[texrep] %s: %zu images, %zu named, %zu names not parsed, %.0f ms\n", g_pcEnv_PS2X_TEX_REPLACE,
                     trPack.scanned, trPack.files.size(), trPack.unparsed, ms);
        if (g_pcEnv_PS2X_TEX_REPLACE_LOG)
            trLog = std::fopen(g_pcEnv_PS2X_TEX_REPLACE_LOG, "w");
    }
}

void Renderer::trRequest(const texrep::Name &n, TrImage &ti)
{
    ti.state = 1;
    if (g_pcEnv_PS2X_TEX_REPLACE_SYNC)
    {
        texrep::Loader::Done d;
        d.name = n;
        d.ok = texrep::loadPrepared(trPack.files.find(n)->second, trLoader.mips, trLoader.cacheFolder, d.img, d.why, d.kept);
        d.bytes = d.img.bytes();
        if (d.ok && trLoader.prepare)
        {
            // As the loader thread does, on a thread of its own (so the tests cover it), waited for at once.
            if (trThreadIndex != ~0u)
                std::thread([&] { trStage(device, d, trThreadIndex); }).join();
            else
                trStage(device, d, ~0u);
        }
        trTakeOne(d);
    }
    else
    {
        trLoader.request(n, trPack.files.find(n)->second);
        ++trAsked;
        trLearn(n);
        trWaitFirst(n);
    }
}

Vulkan::ImageHandle Renderer::trLookupImpl(const GSDrawState &st, int &maxA)
{
    if (trLoader.ready.load(std::memory_order_acquire) != 0u)
        trTakeLoaded();
    trOpen();
    if (!vram)
        return {};
    const GSTex0Reg &tex = st.context.tex0;
    const uint32_t psm = tex.psm;
    const bool pal = texrep::palettized(psm);
    const uint64_t k1 = static_cast<uint64_t>(tex.tbp0) | (static_cast<uint64_t>(tex.tbw) << 14) | (static_cast<uint64_t>(psm) << 20) |
                        (static_cast<uint64_t>(tex.tw) << 26) | (static_cast<uint64_t>(tex.th) << 30) | (static_cast<uint64_t>(tex.csa) << 34) |
                        (static_cast<uint64_t>(tex.cpsm) << 39) | (static_cast<uint64_t>(st.texa.ta0) << 45) | (static_cast<uint64_t>(st.texa.ta1 & 0x7Fu) << 53) |
                        (st.texa.aem ? 1ull << 60 : 0ull) | (static_cast<uint64_t>(st.texa.ta1 >> 7) << 61);
    const uint64_t k2 = st.context.clamp;
    uint64_t clutHash = 0;
    if (pal)
    {
        if (!trClutKnownFor(tex))
        {
            count("texrep: CLUT not known on the CPU (from a target copy, or GPU-written words)");
            return {};
        }
        clutHash = trClutHash(st);
    }
    TrBind &bind = trBinds[k1 * 0x9E3779B97F4A7C15ull ^ k2 * 0xC2B2AE3D27D4EB4Full];
    if (bind.valid && bind.k1 == k1 && bind.k2 == k2 && bind.clut == clutHash)
    {
        bool same = true;
        for (uint32_t i = 0; i < bind.npages; ++i)
            same = same && pageStamp[bind.pages[i]] <= bind.stamp;
        if (same)
        {
            count("texrep: binds answered from the memo");
            TrImage *ti = bind.image;
            if (!ti || ti->state == 1 || ti->state == 3)
                return {};
            if (ti->state == 2)
            {
                ti->lastUse = ++trUseClock;
                trLastImage = ti;
                maxA = ti->maxA;
                trLastMinA = ti->minA;
                trLastOrigMinA = ti->origMinA;
                trLastOrigUsedMinA = ti->origUsedMinA;
                trLastOrigCoverA = ti->origCoverA;
                return ti->image;
            }
            // (state 0: let go under the memory budget; asked for again below)
        }
    }
    bind.valid = false;
    if (psm != GS_PSM_CT32 && !pal)
    {
        count("texrep: format not hashed here");
        return {};
    }
    const uint32_t tw = std::min<uint32_t>(tex.tw, 10u), th = std::min<uint32_t>(tex.th, 10u);
    const texrep::Region r = texrep::regionOf(tw, th, st.context.clamp);
    int x0, y0, x1, y1;
    texrep::hashRect(tw, th, r, x0, y0, x1, y1);
    if (x1 <= x0 || y1 <= y0)
        return {};
    const PageSet pages = tcPagesOf(tex.tbp0, tex.tbw, psm, x0, y0, x1, y1);
    bool blocksKnown = (pages & ~hostValid).none();
    if (!blocksKnown)
    {
        // Pages the GPU wrote: the blocks the hash reads may still be known (a transfer wrote them since).
        blocksKnown = true;
        texrep::forEachHashBlock(tex.tbp0, tex.tbw, psm, tw, th, r, [&](uint32_t b)
        {
            if (!trBlockKnown(b))
                blocksKnown = false;
        });
        if (blocksKnown)
            count("texrep: hashed from blocks a transfer wrote (page not known)");
    }
    if (!blocksKnown)
    {
        count("texrep: pages the CPU does not know (GPU-written)");
        if (detailStats())
        {
            char w[160];
            std::snprintf(w, sizeof(w), "texrep: unknown pages: psm %x tbp %u tbw %u tw %u th %u", psm, tex.tbp0, tex.tbw, tex.tw, tex.th);
            count(std::string(w));
            const PageSet unk = pages & ~hostValid;
            for (auto &t : targets)
                if (((t->gpuPages | targetPages(*t)) & unk).any())
                {
                    std::snprintf(w, sizeof(w), "texrep: unknown pages: tbp %u overlaps target %u/%u/%x gpu %d", tex.tbp0, t->fbp, t->fbw, t->psm, (t->gpuPages & unk).any() ? 1 : 0);
                    count(std::string(w));
                }
            char lw[96];
            forEachPage(unk, [&](uint32_t pg) { std::snprintf(lw, sizeof(lw), "texrep: unknown page %u stamp by %s", pg, pageStampWho[pg] ? pageStampWho[pg] : "?"); count(std::string(lw)); });
        }
        return {};
    }
    uint64_t stamp = 0;
    forEachPage(pages, [&](uint32_t p) { stamp = std::max<uint64_t>(stamp, pageStamp[p]); });
    const uint64_t key = static_cast<uint64_t>(tex.tbp0) | (static_cast<uint64_t>(tex.tbw) << 14) | (static_cast<uint64_t>(psm) << 20) |
                         (static_cast<uint64_t>(tw) << 26) | (static_cast<uint64_t>(th) << 30);
    const uint64_t key2 = static_cast<uint64_t>(x0) | (static_cast<uint64_t>(x1) << 12) | (static_cast<uint64_t>(y0) << 24) |
                          (static_cast<uint64_t>(y1) << 36);
    TrMemo &m = trTexMemo[key ^ (key2 * 0x9E3779B97F4A7C15ull)];
    if (!m.valid || m.key2 != key2 || m.stamp != stamp || stamp == 0u)
    {
        const uint64_t blocks = texrep::hashBlocks(vram, tex.tbp0, tex.tbw, psm, tw, th, r);
        if (m.valid && m.key2 == key2 && m.blocks == blocks)
            count("texrep: textures written again with the same blocks");
        else if (!texrep::hashExpanded(psm, tw, th, r))
        {
            m.hash = blocks;
            m.ok = true;
            count("texrep: textures hashed (blocks)");
        }
        else
        {
            const uint64_t ek = (key ^ (key2 * 0x9E3779B97F4A7C15ull)) * 0xC2B2AE3D27D4EB4Full ^ blocks;
            auto it = trExpanded.find(ek);
            if (it != trExpanded.end())
                count("texrep: textures whose blocks were hashed before");
            else
            {
                if (trExpanded.size() >= 65536u)
                    trExpanded.clear();
                std::pair<uint64_t, bool> e{};
                e.second = texrep::hashTexture(vram, tex.tbp0, tex.tbw, psm, tw, th, r, e.first, trScratch);
                it = trExpanded.emplace(ek, e).first;
                count("texrep: textures hashed (texels row by row)");
            }
            m.hash = it->second.first;
            m.ok = it->second.second;
        }
        m.key2 = key2;
        m.stamp = stamp;
        m.blocks = blocks;
        m.valid = true;
    }
    if (!m.ok)
        return {};
    texrep::Name n;
    n.tex = m.hash;
    n.rw = r.hasX() ? static_cast<uint32_t>(r.x1 - r.x0) : 0u;
    n.rh = r.hasY() ? static_cast<uint32_t>(r.y1 - r.y0) : 0u;
    n.bits = texrep::nameBits(psm, tex.tw, tex.th, st.texa.ta0, st.texa.ta1, st.texa.aem);
    n.clut = clutHash;
    const bool hit = trPack.files.count(n) != 0u;
    count(hit ? "texrep: binds with a replacement" : "texrep: binds without one");
    auto [sit, fresh] = trSeen.emplace(n, hit);
    if (fresh)
    {
        count(hit ? "texrep: names with a replacement" : "texrep: names without one");
        if (trLog)
        {
            std::fprintf(trLog, "%s %s tbp %u tbw %u psm %x tw %u th %u clamp %llx\n", hit ? "HIT " : "miss", texrep::formatName(n).c_str(),
                         tex.tbp0, tex.tbw, psm, tex.tw, tex.th, static_cast<unsigned long long>(st.context.clamp));
            std::fflush(trLog);
        }
    }
    if (!hit)
    {
        trRemember(bind, k1, k2, clutHash, pages, nullptr);
        return {};
    }
    // The coordinates must wrap in a way the shader does at the image's resolution: REGION_REPEAT only as a plain
    // repeat of a power-of-two span at an aligned offset (the region PCSX2 cuts out).
    for (int axis = 0; axis < 2; ++axis)
    {
        const uint64_t c = st.context.clamp;
        const uint32_t mode = static_cast<uint32_t>((c >> (axis * 2)) & 3u);
        const uint32_t msk = static_cast<uint32_t>((c >> (axis ? 24 : 4)) & 0x3FFu), fix = static_cast<uint32_t>((c >> (axis ? 34 : 14)) & 0x3FFu);
        if (mode == 3u && ((msk & (msk + 1u)) != 0u || (fix & msk) != 0u || !(axis ? r.hasY() : r.hasX())))
        {
            count("texrep: REGION_REPEAT the image cannot follow (original kept)");
            trRemember(bind, k1, k2, clutHash, pages, nullptr);
            return {};
        }
    }
    TrImage &ti = trImages[n];
    if (ti.maxA == -2 && pal)
        ti.origUsedMinA = texrep::usedMinAlpha(vram, tex.tbp0, tex.tbw, psm, tw, th, r, trClut.data(), tex.cpsm, tex.csa, st.texa.ta0, st.texa.ta1, st.texa.aem, &ti.origCoverA);
    if (ti.maxA == -2)
        ti.maxA = pal ? texrep::clutMaxAlpha(trClut.data(), psm, tex.cpsm, tex.csa, st.texa.ta0, st.texa.ta1, st.texa.aem, &ti.origMinA)
                      : texrep::texelMaxAlpha(vram, tex.tbp0, tex.tbw, psm, tw, th, r);
    trRemember(bind, k1, k2, clutHash, pages, &ti);
    trNeed(n, ti);
    if (ti.state != 2)
        return {};
    ti.lastUse = ++trUseClock;
    trLastImage = &ti;
    maxA = ti.maxA;
    trLastMinA = ti.minA;
    trLastOrigMinA = ti.origMinA;
    trLastOrigUsedMinA = ti.origUsedMinA;
    trLastOrigCoverA = ti.origCoverA;
    return ti.image;
}
} // namespace ps2x::pc_renderer
