// The texture cache: textures decoded to RGBA images once and sampled by the GPU, keyed by content.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

uint64_t Renderer::stateSignature(const GSDrawState &st) const
{
    const GSContext &c = st.context;
    const uint64_t f[] = {
        static_cast<uint64_t>(c.frame.fbp) | (static_cast<uint64_t>(c.frame.fbw) << 16) | (static_cast<uint64_t>(c.frame.psm) << 24) |
            (static_cast<uint64_t>(c.frame.fbmsk) << 32),
        static_cast<uint64_t>(c.zbuf.zbp) | (static_cast<uint64_t>(c.zbuf.psm) << 16) | (c.zbuf.zmask ? 1ull << 24 : 0ull),
        static_cast<uint64_t>(c.tex0.tbp0) | (static_cast<uint64_t>(c.tex0.tbw) << 16) | (static_cast<uint64_t>(c.tex0.psm) << 24) |
            (static_cast<uint64_t>(c.tex0.tw) << 32) | (static_cast<uint64_t>(c.tex0.th) << 36) | (static_cast<uint64_t>(c.tex0.tcc) << 40) |
            (static_cast<uint64_t>(c.tex0.tfx) << 41) | (static_cast<uint64_t>(c.tex0.csa) << 44) | (static_cast<uint64_t>(c.tex0.cpsm) << 50),
        c.clamp, c.alpha, c.test, c.tex1, c.fba,
        static_cast<uint64_t>(c.scissor.x0) | (static_cast<uint64_t>(c.scissor.x1) << 16) | (static_cast<uint64_t>(c.scissor.y0) << 32) |
            (static_cast<uint64_t>(c.scissor.y1) << 48),
        static_cast<uint64_t>(c.xyoffset.ofx) | (static_cast<uint64_t>(c.xyoffset.ofy) << 16),
        static_cast<uint64_t>(st.prim.type) | (st.prim.iip ? 8u : 0u) | (st.prim.tme ? 16u : 0u) | (st.prim.fge ? 32u : 0u) | (st.prim.abe ? 64u : 0u) |
            (st.prim.fst ? 128u : 0u) | (st.linearFilter ? 256u : 0u) | (st.pabe ? 512u : 0u),
        static_cast<uint64_t>(st.texa.ta0) | (static_cast<uint64_t>(st.texa.ta1) << 8) | (st.texa.aem ? 1ull << 16 : 0ull) |
            (static_cast<uint64_t>(st.fogR) << 24) | (static_cast<uint64_t>(st.fogG) << 32) | (static_cast<uint64_t>(st.fogB) << 40),
        st.colclamp, st.dthe ^ ((st.scanmsk & 3u) << 32), clut16 ? 1u : 0u, (static_cast<uint64_t>(clutGpuSlot) + 7u) ^ (clutSnapActive ? clutSnapSerial << 32 : 0u)};
    return fnv(1469598103934665603ull, f, sizeof(f));
}

uint32_t Renderer::tcBits(uint32_t psm) // the value's width (gs_addr.h gsLocate); 0: not cached
{
    switch (psm)
    {
    case GS_PSM_CT32:
    case GS_PSM_Z32:
        return 32u;
    case GS_PSM_CT24:
    case GS_PSM_Z24:
        return 24u;
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return 16u;
    case GS_PSM_T8:
    case GS_PSM_T8H:
        return 8u;
    case GS_PSM_T4:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
        return 4u;
    default:
        return 0u;
    }
}

bool Renderer::tcPageHashed(uint32_t p)
{
    if (!hostValid.test(p) || !vram)
        return false;
    if (pageHashStamp[p] != pageStamp[p] || pageStamp[p] == 0u)
    {
        const uint8_t *src = vram + static_cast<size_t>(p) * 8192u;
        for (uint32_t b = 0; b < 32u; ++b)
        {
            uint64_t a = 0x9E3779B97F4A7C15ull, c = 0xC2B2AE3D27D4EB4Full;
            for (size_t i = 0; i < 256u; i += 16u)
            {
                uint64_t w[2];
                std::memcpy(w, src + b * 256u + i, 16);
                a = (a ^ w[0]) * 0x9E3779B97F4A7C15ull;
                c = (c ^ w[1]) * 0xC2B2AE3D27D4EB4Full;
                a ^= a >> 31;
                c ^= c >> 29;
            }
            uint64_t x = a ^ std::rotl(c, 23);
            x ^= x >> 33;
            x *= 0xFF51AFD7ED558CCDull;
            x ^= x >> 33;
            blockHash[p][b] = x;
        }
        pageHashStamp[p] = pageStamp[p];
        count("texture cache: pages hashed");
    }
    return true;
}

uint32_t Renderer::tcBlockOf(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const
{
    uint32_t pws = 6u, phs = 5u, bits = 32u, bitoff = 0u, tbase = 0u;
    switch (psm)
    {
    case GS_PSM_CT16: phs = 6u; bits = 16u; tbase = 4096u; break;
    case GS_PSM_CT16S: phs = 6u; bits = 16u; tbase = 8192u; break;
    case GS_PSM_T8: pws = 7u; phs = 6u; bits = 8u; tbase = 20480u; break;
    case GS_PSM_T4: pws = 7u; phs = 7u; bits = 4u; tbase = 28672u; break;
    case GS_PSM_T8H: bitoff = 24u; break;
    case GS_PSM_T4HL: bitoff = 24u; break;
    case GS_PSM_T4HH: bitoff = 28u; break;
    case GS_PSM_Z32: case GS_PSM_Z24: tbase = 2048u; break;
    case GS_PSM_Z16: phs = 6u; bits = 16u; tbase = 12288u; break;
    case GS_PSM_Z16S: phs = 6u; bits = 16u; tbase = 16384u; break;
    default: break;
    }
    bw = std::max(bw, 1u);
    const uint32_t ppps = pws + phs;
    const uint32_t page = (bp >> 5) + (y >> phs) * ((bw << 6) >> pws) + (x >> pws);
    const uint32_t pixel = (page << ppps) + ((bp & 31u) << (ppps - 5u)) +
                           swzCpu[tbase + ((y & ((1u << phs) - 1u)) << pws) + (x & ((1u << pws) - 1u))];
    const uint32_t bitAddr = (pixel * bits + bitoff) & 0x1FFFFFFu;
    return bitAddr >> 11; // (256 bytes = 2048 bits)
}

bool Renderer::tcGroupContent(TcGroup &g, uint64_t &out)
{
    if (g.memoStamp != vramStampNow)
    {
        uint64_t h = 0x84222325CBF29CE4ull;
        bool ok = true;
        uint32_t lastPage = 0xFFFFFFFFu;
        for (uint16_t b : g.blocks)
        {
            const uint32_t p = b >> 5;
            if (p != lastPage)
            {
                if (!tcPageHashed(p))
                {
                    ok = false;
                    break;
                }
                lastPage = p;
            }
            h = (h ^ blockHash[p][b & 31u] ^ b) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        g.memoStamp = vramStampNow;
        g.memoContent = h;
        g.memoOk = ok;
    }
    out = g.memoContent;
    return g.memoOk;
}

uint32_t Renderer::tcFind(uint32_t gi)
{
    TcGroup &g = tcGroups[gi];
    if (g.current != kTcNone)
    {
        TcEntry &e = tcEntries[g.current];
        if (e.checked == vramStampNow)
            return g.current;
        bool ok = true;
        forEachPage(g.pages, [&](uint32_t p) { ok = ok && pageStamp[p] <= e.stamp; });
        if (ok)
        {
            e.checked = vramStampNow;
            return g.current;
        }
    }
    uint64_t h = 0;
    if (g.byContent.empty())
        return kTcNone;
    if (!tcGroupContent(g, h))
    {
        if (detailStats())
            count("texture cache: find: content unknown (a page the CPU does not know)");
        return kTcNone;
    }
    auto it = g.byContent.find(h);
    if (it == g.byContent.end())
    {
        if (detailStats())
            count("texture cache: find: a content not seen");
        return kTcNone;
    }
    TcEntry &e = tcEntries[it->second];
    e.stamp = e.checked = vramStampNow; // (what it holds is what the pages hold now)
    g.current = it->second;
    count("texture cache: valid by content");
    return it->second;
}

uint32_t Renderer::tcGroupFor(const GSTex0Reg &tex, int x0, int y0, int w, int h)
{
    const uint64_t key = tcKey(tex.tbp0, tex.tbw, tex.psm);
    auto &list = tcGroupsByKey[key];
    for (uint32_t gi : list)
    {
        const TcGroup &g = tcGroups[gi];
        if (g.x0 == x0 && g.y0 == y0 && g.w == w && g.h == h)
            return gi;
    }
    const uint32_t gi = static_cast<uint32_t>(tcGroups.size());
    tcGroups.emplace_back();
    TcGroup &g = tcGroups.back();
    g.key = key;
    g.tbp0 = tex.tbp0;
    g.tbw = tex.tbw;
    g.psm = tex.psm;
    g.x0 = x0;
    g.y0 = y0;
    g.w = w;
    g.h = h;
    g.pages = tcPagesOf(tex.tbp0, tex.tbw, tex.psm, x0, y0, x0 + w, y0 + h);
    g.blocks = tcBlocksOf(tex.psm, tex.tbp0, tex.tbw, x0, y0, w, h);
    list.push_back(gi);
    count("texture cache: groups");
    return gi;
}

void Renderer::tcBind(const GSDrawState &st, DrawState &ds)
{
    if (g_pcEnv_PS2X_PC_NO_TEXCACHE || !tcBuf)
        return;
    const GSTex0Reg &tex = st.context.tex0;
    if (tcBits(tex.psm) == 0u)
        return;
    const int tw = 1 << std::min<uint32_t>(tex.tw, 10u), th = 1 << std::min<uint32_t>(tex.th, 10u);
    // The texels the draw can read, per axis (pc_draw.frag wrapCoord): the box Submit worked out (REPEAT and CLAMP
    // on both axes), else all of TW x TH; REGION_CLAMP [MIN, MAX]; REGION_REPEAT (c & MSK) | FIX, [FIX, MSK | FIX].
    int bx0 = 0, by0 = 0, bx1 = tw, by1 = th;
    if (texBoxValid)
    {
        bx0 = texBox[0];
        by0 = texBox[1];
        bx1 = texBox[2];
        by1 = texBox[3];
    }
    const uint64_t clamp = st.context.clamp;
    auto region = [](uint32_t mode, uint32_t lo, uint32_t hi, int &o0, int &o1)
    {
        if (mode == 2u) // REGION_CLAMP
        {
            if (lo > hi)
                return false;
            o0 = static_cast<int>(lo);
            o1 = static_cast<int>(hi) + 1;
        }
        else if (mode == 3u) // REGION_REPEAT
        {
            o0 = static_cast<int>(hi);
            o1 = static_cast<int>(lo | hi) + 1;
        }
        return true;
    };
    int reach[4] = {0, 0, tw, th};
    if (!region(static_cast<uint32_t>(clamp & 3u), static_cast<uint32_t>((clamp >> 4) & 0x3FFu), static_cast<uint32_t>((clamp >> 14) & 0x3FFu), bx0, bx1) ||
        !region(static_cast<uint32_t>((clamp >> 2) & 3u), static_cast<uint32_t>((clamp >> 24) & 0x3FFu), static_cast<uint32_t>((clamp >> 34) & 0x3FFu), by0, by1) ||
        !region(static_cast<uint32_t>(clamp & 3u), static_cast<uint32_t>((clamp >> 4) & 0x3FFu), static_cast<uint32_t>((clamp >> 14) & 0x3FFu), reach[0], reach[2]) ||
        !region(static_cast<uint32_t>((clamp >> 2) & 3u), static_cast<uint32_t>((clamp >> 24) & 0x3FFu), static_cast<uint32_t>((clamp >> 34) & 0x3FFu), reach[1], reach[3]))
    {
        count("texture cache: REGION_CLAMP with MIN > MAX (not cached)");
        return;
    }
    const uint64_t key = tcKey(tex.tbp0, tex.tbw, tex.psm);
    {
        auto it = tcGroupsByKey.find(key);
        if (it != tcGroupsByKey.end())
            for (uint32_t gi : it->second)
            {
                const TcGroup &g = tcGroups[gi];
                if (g.x0 > bx0 || g.y0 > by0 || g.x0 + g.w < bx1 || g.y0 + g.h < by1)
                    continue;
                if (g.x0 > reach[0] || g.y0 > reach[1] || g.x0 + g.w < reach[2] || g.y0 + g.h < reach[3])
                    continue; // (tcUse)
                const uint32_t e = tcFind(gi);
                if (e != kTcNone && tcUse(ds, e, reach))
                {
                    count("texture cache: hits");
                    return;
                }
            }
    }
    // The decode: the whole texture when it is small and holds the texels read, else those texels grown to whole
    // pages of the format (within TW x TH when they are inside it).
    int x0 = 0, y0 = 0, x1 = tw, y1 = th;
    const bool inside = bx0 >= 0 && by0 >= 0 && bx1 <= tw && by1 <= th;
    if (!inside || tw * th > 65536)
    {
        const PageDims d = pageDims(tex.psm);
        const int pw = static_cast<int>(d.w), ph = static_cast<int>(d.h);
        x0 = bx0 & ~(pw - 1);
        y0 = by0 & ~(ph - 1);
        x1 = std::min(inside ? tw : 2048, (bx1 + pw - 1) & ~(pw - 1));
        y1 = std::min(inside ? th : 2048, (by1 + ph - 1) & ~(ph - 1));
    }
    if (x0 > reach[0] || y0 > reach[1] || x1 < reach[2] || y1 < reach[3])
    {
        count("texture cache: large texture read in part (not cached)"); // (tcUse)
        return;
    }
    const uint32_t gi = tcGroupFor(tex, x0, y0, x1 - x0, y1 - y0);
    count("texture cache: misses");
    if (detailStats())
    {
        const TcGroup &g = tcGroups[gi];
        if (g.current != kTcNone)
        {
            const char *who = "?";
            uint64_t newest = 0;
            forEachPage(g.pages, [&](uint32_t p) { if (pageStamp[p] > newest) { newest = pageStamp[p]; who = pageStampWho[p] ? pageStampWho[p] : "?"; } });
            char line[200];
            std::snprintf(line, sizeof(line), "tc stale: tbp %u tbw %u psm %x %dx%d rect %d,%d %dx%d by %s, %zu contents", tex.tbp0, tex.tbw, tex.psm, tw, th,
                          g.x0, g.y0, g.w, g.h, who, g.byContent.size());
            count(std::string(line));
        }
        else
            count("texture cache: misses: never decoded");
    }
    if (tcPending.size() < 1024u)
    {
        if (tableDirty)
            publishTable(); // (the version the decode reads through holds the pages as they are now)
        TcReq r{gi, tableOffset / (kPages * 4u), vramStampNow, 0u, false};
        r.hashed = tcGroupContent(tcGroups[gi], r.content);
        bool queued = false;
        for (const TcReq &q : tcPending)
            queued = queued || (q.group == gi && q.hashed == r.hashed && (!r.hashed || q.content == r.content));
        if (!queued)
            tcPending.push_back(r);
    }
    // The decodes run now, and this draw reads the new entry. [legendia] Also when a render pass is open (it ends
    // here): which draws read the entry (and its linear image, whose filter weights differ from the GS's by a step)
    // must not depend on where a render pass happens to end, or the picture depends on how the draws are batched.
    // A texture is a miss once per content (48 per 300 vsyncs in a battle). Debug PS2X_PC_TEX_LATE=1: only when no
    // pass is open, as before.
    static const bool s_late = std::getenv("PS2X_PC_TEX_LATE") != nullptr;
    if ((!passOpen || !s_late) && !g_pcEnv_PS2X_PC_TEXCACHE_DEFER)
    {
        if (passOpen)
            endPass("pass end: texture decode");
        tcRunDecodes();
        const uint32_t e = tcFind(gi);
        if (e != kTcNone && tcUse(ds, e, reach))
            count("texture cache: decoded at once (no pass open)");
    }
}

bool Renderer::tcPopOldest()
{
    const uint32_t i = tcRing.front();
    bool onlyFast = false;
    if (tcHeld(tcEntries[i].word, onlyFast))
    {
        if (!onlyFast)
            return false;
        fastValid = false; // (the fast path is only a shortcut: the next primitive resolves again)
    }
    {
        const uint32_t word = tcEntries[i].word; // (the table's states that name it resolve again too)
        dropFastTableIf([&](const DrawState &d) { return (d.texFlags & kTcFlag) && !d.named && static_cast<uint32_t>(d.push.texOffset[0]) == word; });
    }
    if (tcEntries[i].live)
        count("texture cache: evictions");
    tcDrop(i);
    tcRing.pop_front();
    tcFree.push_back(i);
    return true;
}

bool Renderer::tcAlloc(uint32_t words, uint32_t &at)
{
    if (words > kTcWords)
        return false;
    uint32_t head = tcHead;
    if (head + words > kTcWords)
    {
        // Past the end: the entries between the head and the end (the oldest) go, and the ring starts again at 0.
        while (!tcRing.empty() && tcEntries[tcRing.front()].word >= head)
            if (!tcPopOldest())
                return false;
        head = 0;
        tcHead = 0;
    }
    while (!tcRing.empty())
    {
        const TcEntry &e = tcEntries[tcRing.front()];
        if (e.word < head || e.word >= head + words)
            break;
        if (!tcPopOldest())
            return false;
    }
    at = head;
    tcHead = head + words;
    return true;
}

void Renderer::tcDecodeOne(uint32_t gi, uint32_t version, uint64_t stamp, bool hashed, uint64_t content)
{
    const uint32_t bits = tcBits(tcGroups[gi].psm), sb = bits == 24u ? 32u : bits;
    const uint32_t dataWords = static_cast<uint32_t>((static_cast<uint64_t>(tcGroups[gi].w) * static_cast<uint64_t>(tcGroups[gi].h) * sb + 31u) / 32u);
    const uint32_t words = (kTcHeader + dataWords + 15u) & ~15u;
    uint32_t at = 0;
    if (!tcAlloc(words, at))
    {
        count("texture cache: decodes dropped (ring held)");
        return;
    }
    TcGroup &g = tcGroups[gi];
    if (!tcBound)
    {
        ensureCmd();
        gpuSection("texture cache decodes");
        gpuUse(vramGpu.get(), GpuUse::CompStorageRead);
        gpuUse(tcBuf.get(), GpuUse::CompStorageWrite);
        syncTagMode = 10;
        gpuSync();
        syncTagMode = -1;
        cmd->set_program(vramProgram());
        appliedCmd = nullptr;
        cmd->set_texture(0, 0, dummyImage()->get_view(), Vulkan::StockSampler::NearestClamp);
        cmd->set_storage_buffer(0, 1, *tcBuf);
        bindVram(*cmd);
        cmd->set_storage_buffer(0, 8, *pageTableRing); // every version (each decode reads through its own)
        cmd->set_storage_buffer(0, 4, *swizzleGpu);
        cmd->set_storage_buffer(0, 3, *auxDummy);
        if (warDebug())
            cmd->set_storage_buffer(0, 9, warBuffer());
        if (auditOn())
        {
            auditOp("texture cache decodes", 0);
            auditImage(dummyImage(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            auditBuffer(tcBuf.get(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        tcBound = true;
    }
    noteVersionUse(version);
    VramPush p{};
    p.a[0] = 10;
    p.a[1] = static_cast<int32_t>(g.psm);
    p.a[2] = static_cast<int32_t>(g.tbp0);
    p.a[3] = static_cast<int32_t>(g.tbw);
    p.b[0] = g.x0;
    p.b[1] = g.y0;
    p.b[2] = g.w;
    p.b[3] = g.h;
    p.c[0] = static_cast<int32_t>(at);
    p.c[1] = static_cast<int32_t>(sb);
    p.c[2] = static_cast<int32_t>(bits);
    p.c[3] = static_cast<int32_t>(version);
    cmd->push_constants(&p, 0, warDebug() ? sizeof(p) : offsetof(VramPush, war));
    cmd->dispatch((std::max<uint32_t>(dataWords, 1u) + 63u) / 64u, 1, 1);
    uint32_t idx;
    if (!tcFree.empty())
    {
        idx = tcFree.back();
        tcFree.pop_back();
    }
    else
    {
        idx = static_cast<uint32_t>(tcEntries.size());
        tcEntries.emplace_back();
    }
    TcEntry &e = tcEntries[idx];
    e.group = gi;
    e.word = at;
    e.words = words;
    e.stamp = e.checked = stamp;
    e.hashed = hashed;
    e.content = content;
    e.live = true;
    e.gen = ++tcGenNext;
    if (hashed)
    {
        auto old = g.byContent.find(content);
        if (old != g.byContent.end())
            tcDrop(old->second); // (the same content decoded before: replaced)
        g.byContent[content] = idx;
    }
    g.current = idx;
    tcRing.push_back(idx);
    count("texture cache: decodes");
    count("texture cache: decoded texels", static_cast<uint64_t>(g.w) * static_cast<uint64_t>(g.h));
}

void Renderer::tcRunDecodes(bool versionedOnly)
{
    linRun(); // (first: a decode may reuse the words of an entry an image is made from)
    if (tcPending.empty() || (versionedOnly && !tcVersionedPending()))
        return;
    endPass("pass end: target change");
    tcBound = false;
    std::vector<TcReq> list;
    list.swap(tcPending);
    std::vector<TcReq> later;
    for (const TcReq &r : list)
    {
        if (!r.hashed)
        {
            later.push_back(r);
            continue;
        }
        const TcGroup &g = tcGroups[r.group];
        if (g.byContent.count(r.content))
            continue; // (decoded since)
        tcDecodeOne(r.group, r.version, r.stamp, true, r.content);
    }
    if (versionedOnly)
    {
        tcPending = std::move(later);
        return;
    }
    if (!later.empty())
    {
        if (vramDirty.any())
            uploadVram();
        flushUploads();
        if (tableDirty)
            publishTable();
        tcBound = false; // (the transfers set their own program and bindings)
        for (const TcReq &r : later)
        {
            if (tcFind(r.group) != kTcNone)
                continue; // (an earlier decode or the same content)
            uint64_t content = 0;
            const bool hashed = tcGroupContent(tcGroups[r.group], content);
            tcDecodeOne(r.group, tableOffset / (kPages * 4u), vramStampNow, hashed, content);
        }
    }
    tcBound = false;
}
} // namespace ps2x::pc_renderer
