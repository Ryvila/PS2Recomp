// CLUT loads: palettes into the CLUT buffer, on the CPU where the VRAM is known and on the GPU otherwise.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::flushCluts(const char *why)
{
    if (clutFlushedSerial != clutSerial)
        ++resolveEpoch;
    clutFlushedSerial = clutSerial;
    if (pendingCluts.empty())
        return;
    count(why);
    std::vector<std::array<int32_t, 12>> list;
    list.swap(pendingCluts);
    noteVersionUse(pendingClutFirstVersion); // (the oldest the loads read through; the others are newer)
    if (pendingCpuClutFirst != 0xFFFFFFFFu)
        noteClutUse(pendingCpuClutFirst);
    pendingCpuClutFirst = 0xFFFFFFFFu;
    for (uint32_t c : auPendingClutSlots)
        auClutUse[c] = submitCount + 1u;
    auPendingClutSlots.clear();
    endPass("pass end: CLUT loads");
    ensureVram();
    ensureCmd();
    gpuSection("CLUT loads");
    const BufRef descs = transient(list.data(), list.size() * sizeof(list[0]));
    VramPush p{};
    p.a[0] = 7;
    p.b[0] = pendingClutPrev + 1;
    p.b[1] = static_cast<int32_t>(list.size());
    dispatchVram(p, 256u, BufRef{clutRing.get()}, nullptr, descs, static_cast<uint32_t>(list.size())); // (one row per load)
    count("CLUT load dispatches");
}

const ClutPlaces &Renderer::clutPlaces(uint32_t fmt, bool t4)
{
    static ClutPlaces table[3][2];
    static bool made = false;
    if (!made)
    {
        const uint32_t *swz = gsupload::swizzleTables().data();
        const uint32_t fmts[3] = {GS_PSM_CT32, GS_PSM_CT16, GS_PSM_CT16S};
        for (uint32_t f = 0; f < 3u; ++f)
            for (uint32_t h = 0; h < 2u; ++h)
            {
                const gsupload::Locator loc(fmts[f]);
                ClutPlaces &cp = table[f][h];
                cp.shift = loc.pws + loc.phs - 5u;
                cp.bits = loc.bits;
                for (uint32_t k = 0; k < 256u; ++k)
                {
                    uint32_t x, y;
                    if (h)
                    {
                        x = k & 7u;
                        y = (k >> 3) & 1u;
                    }
                    else
                    {
                        const uint32_t j = (k & 0xE7u) | ((k & 0x08u) << 1) | ((k & 0x10u) >> 1);
                        x = j & 15u;
                        y = j >> 4;
                    }
                    cp.at[k] = swz[loc.tbase + (y << loc.pws) + x];
                }
            }
        made = true;
    }
    return table[fmt == GS_PSM_CT32 ? 0 : fmt == GS_PSM_CT16 ? 1 : 2][t4 ? 1 : 0];
}

void Renderer::loadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    lastClutLoad = {}; // (the entry point records this load as the last one; other callers leave none)
    if (clutFromTarget(tex0)) // (the entry point tried it already; replayed library runs come here directly)
        return;
    // [legendia] A load changes how the draws after it resolve, so resolveEpoch advances when it is done, unless it
    // leaves the renderer's CLUT state as an earlier load did (the same slot again, below): the draws resolved under
    // that slot are still right, and the signature tells the slots apart.
    struct EpochAtExit
    {
        Renderer &r;
        bool keep = false;
        ~EpochAtExit()
        {
            if (!keep)
                ++r.resolveEpoch;
        }
    } epochAtExit{*this};
    const bool t4 = tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH;
    const uint32_t entries = t4 ? 16u : 256u;
    const uint32_t cpsm = tex0.cpsm;
    const bool c16 = cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
    PageSet pages;
    pages.set((tex0.cbp >> 5) % kPages);
    pages.set(((tex0.cbp >> 5) + 1u) % kPages);
    syncPagesToVram(pages, "CLUT load");
    const bool fullLoad = !t4 && entries == 256u; // replaces every entry: independent of the buffer before it
    if (clutSnapActive)
    {
        if (fullLoad)
            clutSnapActive = false;
        else
            clutSnapMaterialize("CLUTs from a target copy into the ring: a partial load after it");
    }
    // The pages the entries are read from, exactly (a CLUT at a block offset in the last page does not reach the
    // first one): one pixel per 8x8 (CT32) or 16x8 (CT16) block of the CLUT's area.
    PageSet readPages;
    if (clutMap)
    {
        const gsupload::Locator loc(c16 ? cpsm : static_cast<uint32_t>(GS_PSM_CT32));
        const uint32_t *swz = gsupload::swizzleTables().data();
        const uint32_t cbw = tex0.csm == 0u ? 1u : std::max<uint32_t>(texclut.cbw, 1u);
        const uint32_t bwx = c16 ? 16u : 8u;
        uint32_t x0, y0, x1, y1; // the area, inclusive
        if (tex0.csm == 0u)
        {
            x0 = 0u;
            y0 = 0u;
            x1 = t4 ? 7u : 15u;
            y1 = t4 ? 1u : 15u;
        }
        else
        {
            x0 = texclut.cou * 16u;
            y0 = texclut.cov;
            x1 = x0 + entries - 1u;
            y1 = y0;
        }
        for (uint32_t y = y0; y <= y1 + 7u; y += 8u)
            for (uint32_t x = x0; x <= x1 + bwx - 1u; x += bwx)
                readPages.set(loc.bitAddr(swz, tex0.cbp, cbw, std::min(x, x1) & 2047u, std::min(y, y1) & 2047u) >> 16);
    }
    // [legendia] On the CPU when every entry it reads is known there: on pages the CPU knows, or words a transfer
    // wrote since the GPU drew on the page (wordKnown; the game streams palettes into pages a target was drawn in).
    // The second needs no copy of the page from the GPU, so whether a load goes by the CPU does not depend on when
    // a learn copy finishes (it did: the loads after an upload into such a page went to the GPU until the page was
    // learned, at the first fence seen after it, so the work varied from run to run).
    const bool pagesKnown = (readPages & ~hostValid).none();
    const bool canCpu = clutMap && !g_pcEnv_PS2X_PC_NO_CPU_CLUT && ((pendingCluts.empty() && cpuClutKnown) || fullLoad);
    const uint32_t loadBase = clutBase(tex0.csa, t4), loadN = std::min<uint32_t>(entries, 256u - loadBase);
    bool fromMirror = false;
    if (!(canCpu && pagesKnown))
    {
        // The CLUT mirror (trClut: the texture pack's and the linear images' copy of the CLUT buffer) reads it from
        // the host copy, each entry known or not (after the sync: a target written back makes its words unknown).
        trClutLoad(tex0, texclut, clutMap && pagesKnown, clutMap ? &readPages : nullptr);
        fromMirror = canCpu && clutMap && std::memchr(trClutOk.data() + loadBase, 0, loadN) == nullptr;
        if (fromMirror)
            count("CLUT loads on the CPU: words written by transfers (the page drawn by the GPU)");
    }
    const bool onCpu = canCpu && (pagesKnown || fromMirror);
    static const bool s_noReuse = std::getenv("PS2X_PC_NO_CLUT_REUSE") != nullptr; // debug: every load read, a new slot each
    ClutMemo *memo = nullptr; // (this load's place in the memo, when its pages can be told unchanged later)
    ClutLoadKey memoKey;
    uint64_t memoStamp = 0;
    if (onCpu)
    {
        if (fromMirror)
        {
            // (Its entries as the mirror read them: the same words.)
            if (!cpuClutKnown)
            {
                cpuClut.fill(0u);
                cpuClutTrVer.fill(kNoVer);
            }
            std::memcpy(cpuClut.data() + loadBase, trClut.data() + loadBase, loadN * 4u);
        }
        else
        {
            // [legendia] On the CPU (see kCpuClutSlots): the entries as pc_vram.comp mode 7 reads them.
            if (!cpuClutKnown)
            {
                cpuClut.fill(0u); // (a full load: every entry is replaced below)
                cpuClutTrVer.fill(kNoVer);
            }
            const uint32_t base = clutBase(tex0.csa, t4);
            const uint32_t fmt = c16 ? cpsm : static_cast<uint32_t>(GS_PSM_CT32);
            const uint32_t cbw = tex0.csm == 0u ? 1u : std::max<uint32_t>(texclut.cbw, 1u);
            const uint32_t n = std::min<uint32_t>(entries, 256u - base);
            // [legendia] Palettes by identity: the same load (what it reads and where it puts it) from pages
            // unchanged since (their stamps, none waiting for its upload) read the same entries, which the slot it
            // filled then still holds: they are taken from there, not read out of the VRAM again. (A battle frame
            // loads the same two palettes in turn about a thousand times, one for each pass of each model block.)
            {
                uint64_t newest = 0, oldest = ~0ull;
                forEachPage(readPages, [&](uint32_t pg) { newest = std::max<uint64_t>(newest, pageStamp[pg]); oldest = std::min<uint64_t>(oldest, pageStamp[pg]); });
                if (!s_noReuse && oldest != 0u && oldest != ~0ull && (readPages & vramDirty).none())
                {
                    memoKey = clutLoadKey(tex0, texclut, 0u);
                    memoStamp = newest;
                    memo = &clutMemo[((memoKey.tex0 * 0x9E3779B97F4A7C15ull) ^ (memoKey.texclut * 0xC2B2AE3D27D4EB4Full)) >> 58];
                }
            }
            if (memo && memo->valid && memo->tex0 == memoKey.tex0 && memo->texclut == memoKey.texclut && memo->stamp == memoStamp &&
                cpuSlotGen[memo->slot] == memo->gen)
            {
                std::memcpy(cpuClut.data() + base, cpuClutCopy.data() + static_cast<size_t>(memo->slot) * 256u + base, n * sizeof(uint32_t));
                count("CLUT loads on the CPU: the entries known (the same load, its pages unchanged)");
                static const bool s_memoCheck = std::getenv("PS2X_PC_CLUT_MEMO_CHECK") != nullptr; // debug: against readPixel
                if (s_memoCheck)
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        uint32_t x, y;
                        if (tex0.csm != 0u)
                        {
                            x = texclut.cou * 16u + k;
                            y = texclut.cov;
                        }
                        else if (t4)
                        {
                            x = k & 7u;
                            y = k >> 3;
                        }
                        else
                        {
                            const uint32_t jj = (k & 0xE7u) | ((k & 0x08u) << 1) | ((k & 0x10u) >> 1);
                            x = jj & 15u;
                            y = jj >> 4;
                        }
                        if (cpuClut[base + k] != readPixel(fmt, tex0.cbp, cbw, x, y))
                            count("CLUT memo check: mismatches");
                    }
            }
            else if (tex0.csm == 0u && (fmt == GS_PSM_CT32 || fmt == GS_PSM_CT16 || fmt == GS_PSM_CT16S))
            {
                // CSM1: the entries' places inside the buffer's first page, worked out once per layout (the page's
                // pixel table, gs_upload_patch.h); the buffer's start (cbp, in blocks) adds to them.
                const ClutPlaces &cp = clutPlaces(fmt, t4);
                const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
                const uint32_t first = tex0.cbp << cp.shift;
                if (cp.bits == 32u)
                    for (uint32_t k = 0; k < n; ++k)
                        cpuClut[base + k] = words[(first + cp.at[k]) & 0xFFFFFu];
                else
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        const uint32_t a = ((first + cp.at[k]) * 16u) & 0x1FFFFFFu;
                        cpuClut[base + k] = (words[a >> 5] >> (a & 31u)) & 0xFFFFu;
                    }
                static const bool s_check = std::getenv("PS2X_PC_CPU_CLUT_CHECK") != nullptr; // debug: against readPixel
                if (s_check)
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        uint32_t x, y;
                        if (t4)
                        {
                            x = k & 7u;
                            y = k >> 3;
                        }
                        else
                        {
                            const uint32_t jj = (k & 0xE7u) | ((k & 0x08u) << 1) | ((k & 0x10u) >> 1);
                            x = jj & 15u;
                            y = jj >> 4;
                        }
                        if (cpuClut[base + k] != readPixel(fmt, tex0.cbp, 1u, x, y))
                            count("CLUT check: mismatches");
                    }
            }
            else
            {
                for (uint32_t k = 0; k < n; ++k)
                {
                    uint32_t x, y;
                    if (tex0.csm == 0u)
                    {
                        if (t4)
                        {
                            x = k & 7u;
                            y = k >> 3;
                        }
                        else
                        {
                            const uint32_t j = (k & 0xE7u) | ((k & 0x08u) << 1) | ((k & 0x10u) >> 1);
                            x = j & 15u;
                            y = j >> 4;
                        }
                    }
                    else
                    {
                        x = texclut.cou * 16u + k;
                        y = texclut.cov;
                    }
                    cpuClut[base + k] = readPixel(fmt, tex0.cbp, cbw, x, y);
                }
            }
        }
        cpuClutKnown = true;
        if (!fromMirror) // (the mirror holds them already)
            trClutFromCpu(loadBase, loadN);
        // The loaded blocks now equal trClut's (copied either way).
        for (uint32_t blk = (loadBase + 15u) >> 4; blk < ((loadBase + loadN) >> 4) && blk < 16u; ++blk)
            cpuClutTrVer[blk] = trClutBlockVer[blk];
        // [legendia] Palettes by content: a buffer equal to one of the last few slots uses that slot again (no new
        // slot, no copy; the draws of both loads then carry the same slot, and what is kept per slot, the linear
        // images' palette hash, stays). Only slots a load filled (cpuSlotWrites), the newest first.
        uint32_t cslot = 0xFFFFFFFFu;
        if (!s_noReuse)
            for (uint32_t back = 1; back <= kClutReuseDepth && back <= cpuSlotWrites; ++back)
            {
                const uint32_t s = (clutHead + kCpuClutSlots - back) % kCpuClutSlots;
                if (std::memcmp(cpuClutCopy.data() + static_cast<size_t>(s) * 256u, cpuClut.data(), 1024u) == 0)
                {
                    cslot = s;
                    break;
                }
            }
        const bool reused = cslot != 0xFFFFFFFFu;
        if (reused)
        {
            cpuSlotTrVer[cslot] = cpuClutTrVer; // (the same entries: equal to trClut's blocks as the buffer is now)
            count("CLUT loads on the CPU: a recent slot's entries, the slot used again");
        }
        else
        {
        bool reclaimed = false;
        for (;;) // the slot at the head is written now: wait until nothing reads it
        {
            bool held = cmdOldestClut == clutHead || pendingCpuClutFirst == clutHead;
            for (const Retirement &r : retiring)
                held = held || r.clutUseFrom == clutHead;
            if (!held)
                break;
            if (!reclaimed)
            {
                reclaim(false);
                reclaimed = true;
                continue;
            }
            drainForSpace();
        }
        if (detailStats()) // (debug PS2X_PC_DETAIL_STATS: how often a CPU load repeats the entries of a recent slot)
        {
            int same = 0;
            for (uint32_t back = 1; back <= 16u && same == 0; ++back)
                if (std::memcmp(cpuClutCopy.data() + static_cast<size_t>((clutHead + kCpuClutSlots - back) % kCpuClutSlots) * 256u, cpuClut.data(), 1024u) == 0)
                    same = static_cast<int>(back);
            count(same == 0 ? "CPU CLUT loads: entries not in the last 16 slots" : same == 1 ? "CPU CLUT loads: the entries of the slot before" :
                  same == 2 ? "CPU CLUT loads: the entries of the slot two before" : "CPU CLUT loads: the entries of one of the slots 3-16 before");
        }
        cslot = clutHead;
        clutHead = (clutHead + 1u) % kCpuClutSlots;
        ++cpuSlotGen[cslot];
        ++cpuSlotWrites;
        auHostWrite("CPU CLUT slot", cslot, auClutUse[cslot]);
        std::memcpy(clutMap + static_cast<size_t>(kClutSlots + cslot) * 1024u, cpuClut.data(), 1024u);
        std::memcpy(cpuClutCopy.data() + static_cast<size_t>(cslot) * 256u, cpuClut.data(), 1024u);
        cpuSlotTrVer[cslot] = cpuClutTrVer;
        if (opTraceOn())
            std::fprintf(stderr, "[ev] clut cbp %u csa %u t4 %d: CPU slot %u (pending %zu)\n", tex0.cbp, tex0.csa, t4 ? 1 : 0, cslot, pendingCluts.size());
        if (cslot < linSlotMemo.size())
            linSlotMemo[cslot].valid = false;
        warStampHost(4200u + kClutSlots + cslot);
        }
        if (memo)
            *memo = {memoKey.tex0, memoKey.texclut, memoStamp, cslot, cpuSlotGen[cslot], true};
        if (!pendingCluts.empty())
        {
            // GPU loads are queued before it: the ones queued after it follow this slot (pc_vram.comp mode 7,
            // a step that only reads the slot). Its own result is in the slot already.
            pendingCluts.push_back({0, 0, 0, 0, 0, 0, static_cast<int32_t>(0x80000000u), static_cast<int32_t>(kClutSlots + cslot), 0, 0, 0, 0});
            if (pendingCpuClutFirst == 0xFFFFFFFFu || clutAge(cslot) > clutAge(pendingCpuClutFirst)) // (a slot used again may be the older)
                pendingCpuClutFirst = cslot;
            if (auditOn())
                auPendingClutSlots.push_back(cslot);
            count("CLUT loads on the CPU between queued GPU loads");
        }
        lastClut = {++clutSerial, tex0.cbp, c16 ? cpsm : static_cast<uint32_t>(GS_PSM_CT32), tex0.csm, loadBase, entries, t4};
        clutFlushedSerial = clutSerial; // (nothing pending: the draws read the slot)
        // The same slot as an earlier load, nothing queued, and the mirror equal to the buffer in every block (so
        // what the linear images and the texture pack read is the slot's content, as it was then): the states
        // resolved under this slot stand. Only for states the table may hold (clutMirrorSame was required of them).
        static const bool s_bumpAlways = std::getenv("PS2X_PC_CLUT_EPOCH_ALWAYS") != nullptr; // debug: as before
        if (reused && !s_bumpAlways && pendingCluts.empty() && !clutSnapActive && clut16 == c16 && (!fastValid || fastTableOk) && clutMirrorSame())
        {
            epochAtExit.keep = true;
            count("CLUT loads on the CPU: resolved states kept (the slot's state as before)");
        }
        clutGpuSlot = static_cast<int32_t>(kClutSlots + cslot);
        clut16 = c16;
        count("CLUT loads");
        count("CLUT loads on the CPU");
        return;
    }
    if (clutMap) // why the GPU loads this one
    {
        if (!pendingCluts.empty())
            count("CLUT loads on the GPU: loads before it pending");
        else if ((readPages & ~hostValid).any())
        {
            count("CLUT loads on the GPU: from pages the GPU wrote");
            if (detailStats()) // (debug: which palette, and whose page)
            {
                uint32_t pg = 0;
                forEachPage(readPages & ~hostValid, [&](uint32_t q) { pg = q; });
                const Target *owner = nullptr;
                for (const auto &t : targets)
                    if (t && t->gpuPages.test(pg))
                        owner = t.get();
                char b[160];
                std::snprintf(b, sizeof(b), "CLUT on a GPU page: cbp %u (page %u) psm %x csa %u, target fbp %d psm %x", tex0.cbp, pg, tex0.psm, tex0.csa,
                              owner ? static_cast<int>(owner->fbp) : -1, owner ? owner->psm : 0u);
                count(std::string(b));
            }
        }
        else
            count("CLUT loads on the GPU: the CLUT before it not known on the CPU");
    }
    cpuClutKnown = false; // (the GPU computes this one)
    const uint32_t slot = clutRingNext;
    clutRingNext = (clutRingNext + 1u) % kClutSlots;
    VramPush p{};
    p.a[0] = 5;
    p.a[1] = static_cast<int32_t>(c16 ? cpsm : GS_PSM_CT32);
    p.a[2] = static_cast<int32_t>(tex0.cbp);
    p.a[3] = tex0.csm;
    p.b[0] = clutGpuSlot + 1;
    p.b[1] = static_cast<int32_t>(slot);
    p.b[2] = static_cast<int32_t>(clutBase(tex0.csa, t4));
    p.b[3] = static_cast<int32_t>(entries);
    p.c[0] = texclut.cbw;
    p.c[1] = texclut.cou;
    p.c[2] = texclut.cov;
    p.c[3] = t4 ? 1 : 0;
    if (tableDirty)
        publishTable(); // (the load reads through the table as it is now)
    const uint32_t version = tableOffset / (kPages * 4u);
    if (pendingCluts.empty())
        pendingClutFirstVersion = version;
    pendingCluts.push_back({static_cast<int32_t>(c16 ? cpsm : GS_PSM_CT32), static_cast<int32_t>(tex0.cbp), static_cast<int32_t>(tex0.csm),
                            texclut.cbw, texclut.cou, texclut.cov,
                            static_cast<int32_t>((clutBase(tex0.csa, t4)) | (entries << 16) | (t4 ? 0x40000000u : 0u)),
                            static_cast<int32_t>(slot), static_cast<int32_t>(version), 0, 0, 0});
    lastClut = {++clutSerial, tex0.cbp, c16 ? cpsm : static_cast<uint32_t>(GS_PSM_CT32), tex0.csm,
                clutBase(tex0.csa, t4), entries, t4};
    lastClut.tableVersion = version;
    if (pendingCluts.size() == 1u)
    {
        pendingClutPrev = clutGpuSlot;
        if (clutGpuSlot >= static_cast<int32_t>(kClutSlots)) // the chain starts from a CPU slot
            pendingCpuClutFirst = static_cast<uint32_t>(clutGpuSlot) - kClutSlots;
        if (auditOn() && clutGpuSlot >= static_cast<int32_t>(kClutSlots))
            auPendingClutSlots.push_back(static_cast<uint32_t>(clutGpuSlot) - kClutSlots);
    }
    if (pendingCluts.size() >= kMaxPendingCluts)
        flushCluts();
    const bool s_check = g_pcEnv_PS2X_PC_CLUT_CHECK;
    if (s_check)
    {
        flushCluts();
        // Debug: the slot against the same load done on the host from the downloaded VRAM.
        std::vector<uint32_t> prev(256u, 0u);
        if (clutGpuSlot >= 0)
            readRing(static_cast<uint32_t>(clutGpuSlot), prev.data());
        downloadVram();
        std::vector<uint32_t> got(256u);
        readRing(slot, got.data());
        const uint32_t base = clutBase(tex0.csa, t4);
        int bad = 0;
        for (uint32_t i = 0; i < 256u; ++i)
        {
            uint32_t want = prev[i];
            if (i >= base && i < base + entries)
            {
                const uint32_t k = i - base;
                uint32_t x, y;
                if (tex0.csm == 0u)
                {
                    const uint32_t j = t4 ? k : ((k & 0xE7u) | ((k & 0x08u) << 1) | ((k & 0x10u) >> 1));
                    x = t4 ? (k & 7u) : (j & 15u);
                    y = t4 ? (k >> 3) : (j >> 4);
                }
                else
                {
                    x = texclut.cou * 16u + k;
                    y = texclut.cov;
                }
                want = readPixel(c16 ? cpsm : GS_PSM_CT32, tex0.cbp, tex0.csm == 0u ? 1u : std::max<uint32_t>(texclut.cbw, 1u), x, y);
            }
            bad += want != got[i];
        }
        if (bad)
            std::fprintf(stdout, "[clutcheck] slot %u cbp %u psm %x cpsm %x csm %u csa %u: %d entries differ (e.g. got %08x)\n", slot, tex0.cbp, tex0.psm,
                         cpsm, tex0.csm, tex0.csa, bad, got[base]);
    }
    clutGpuSlot = static_cast<int32_t>(slot);
    clut16 = c16;
    count("CLUT loads");
}
} // namespace ps2x::pc_renderer
