// GS transfers: host to local (uploads), local to local copies.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::upload(const uint8_t *data, uint32_t size)
{
    ScopeTime scopeTime_(*this, "time ns: upload (transfers)");
    gpuSection("transfers");
    if (!vram || transfer.direction != 0u)
        return;
    const GSBitBltBuf &bb = transfer.bitbltbuf;
    const uint32_t w = transfer.trxreg.rrw, h = transfer.trxreg.rrh;
    if (w == 0u || h == 0u)
        return;
    const PageSet pages = pagesOf(bb.dbp >> 5, bb.dbw, bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay,
                                  transfer.trxpos.dsax + static_cast<int>(w), transfer.trxpos.dsay + static_cast<int>(h));
    if (tracePage() >= 0 && pages.test(static_cast<size_t>(tracePage())))
        std::fprintf(stderr, "[pctrace] %llu/%u upload dbp=%u dbw=%u psm=%x at %d,%d %ux%u\n", static_cast<unsigned long long>(thashScan + 1u), warGen & 0xFFFFFu,
                     bb.dbp, bb.dbw, bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay, w, h);
    syncPagesToVram(pages, "upload over it");
    const gsupload::Chunk chunk = cursor.next(transfer, data, size);
    if (!chunk.valid)
        return;
    if (cpuPages && readbackUsed > 0u)
        reclaim(false); // (learns whose copies are done finish now: the chunk may go by the CPU)
    const uint32_t bpp = chunk.bpp, used = chunk.used;
    const uint64_t start = chunk.start, pixels = chunk.pixels;
    data = chunk.data;
    size = chunk.size;
    // The chunk's word changes: from the decode thread, or worked out here (when needed).
    const uint32_t *patch = givenPatch;
    uint32_t patchCount = givenPatchCount;
    auto needPatch = [&]()
    {
        if (!patch)
        {
            patchBuilder.build(transfer, chunk, patchScratch);
            patch = patchScratch.data();
            patchCount = static_cast<uint32_t>(patchScratch.size());
        }
    };
    // [legendia] Pages the CPU knows: the transfer on the CPU into fresh physical pages (see the page pool).
    const uint32_t row0 = static_cast<uint32_t>(start / w), row1 = static_cast<uint32_t>((start + pixels - 1u) / w);
    const PageSet chunkPages = pixels ? pagesOf(bb.dbp >> 5, bb.dbw, bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay + static_cast<int>(row0),
                                                transfer.trxpos.dsax + static_cast<int>(w), transfer.trxpos.dsay + static_cast<int>(row1) + 1)
                                      : PageSet{};
    // The pages the chunk writes, exactly, and the ones it writes completely (every bit of every word: their old
    // content does not matter, so the CPU knows them afterwards even if the GPU wrote them before, as a target's
    // pages reused for textures), from its patch. Without the page pool, the cells' pages.
    PageSet mayWrite = chunkPages, fullPages;
    if (pixels && cpuPages)
    {
        ScopeTime scopeTime_(*this, "time ns: upload: pages of the patch");
        needPatch();
        mayWrite = patchPages(patch);
        fullPages = patchPages(patch, true);
    }
    if (pixels && cpuPages && opTraceOn() && (mayWrite & ~hostValid).none())
    {
        // (debug PS2X_PC_OPTRACE: whether the chunk changes what the host copy of the VRAM holds)
        needPatch();
        const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
        bool same = true;
        gsupload::forEachRun(patch, patchCount, [&](uint32_t w0, uint32_t n, const uint32_t *v, const uint32_t *m)
        {
            const uint32_t *d = words + w0;
            for (uint32_t k = 0; k < n && same; ++k)
                same = m ? (d[k] & m[k]) == v[k] : d[k] == v[k];
        });
        std::fprintf(stderr, "[ev] upload dbp %u dbw %u psm %x at %d,%d %ux%u pixels %llu: %s\n", bb.dbp, bb.dbw, bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay, w, h,
                     static_cast<unsigned long long>(pixels), same ? "changes nothing" : "changes the VRAM");
    }
    if (pixels && cpuPages && (mayWrite & ~(hostValid | fullPages)).none())
    {
        // The draws before it read the VRAM as it was: they keep the current table version (sealBatch), or are
        // recorded now with it. The CLUT loads queued before it read the old pages too (they run first).
        if (!sealBatch(mayWrite))
            flushBatch();
        // (The CLUT loads queued before it stay queued: they read through their own table version.)
        // Transfers queued for the GPU over these pages (from before the CPU knew them) go first: run later, they
        // would write over this one.
        if ((uploadPages & mayWrite).any())
        {
            flushUploads();
            count("upload flushes: GPU transfers queued over pages the CPU now writes");
        }
        if (vramDirty.any())
            uploadVram();
        needPatch();
        const PageSet wrote = applyPatch(patch, patchCount, nullptr);
        hostValid |= fullPages; // (written completely here)
        forgetLearning(fullPages);
        forEachPage(wrote, [&](uint32_t pg) { putPage(pg, patch, patchCount); }); // (in page order; not a test of all 512)
        ++vramWriteSerial;
        count("upload chunks (CPU pages)");
    }
    else if (pixels)
    {
        if (cpuPages)
            count("upload chunks on the GPU: pages the GPU wrote");
        if (cpuPages && detailStats()) // (debug: which pages, and what is known of them)
            forEachPage(mayWrite & ~(hostValid | fullPages), [&](uint32_t p)
            {
                char b[160];
                bool inGpu = false, inLoaded = false;
                for (const auto &t : targets)
                {
                    inGpu = inGpu || t->gpuPages.test(p);
                    inLoaded = inLoaded || t->loadedPages.test(p);
                }
                std::snprintf(b, sizeof(b), "GPU upload page %u (dbp page %u bw %u psm %x %ux%u): target drew %d, target loaded %d, learning %d", p, bb.dbp >> 5, bb.dbw, bb.dpsm, w, h,
                              inGpu ? 1 : 0, inLoaded ? 1 : 0, learning[p].serial != 0u ? 1 : 0);
                count(std::string(b));
            });
        // The draws before the transfer read the VRAM as it was: they go first. The chunk then waits for the
        // next use of the VRAM with the chunks after it (flushUploads).
        flushBatch();
        if (cpuPages)
        {
            PageSet learn;
            forEachPage(mayWrite & ~hostValid, [&](uint32_t p)
            {
                if (learning[p].serial == 0u && submitCount >= learning[p].nextTry && frameCount >= learning[p].nextFrame)
                    learn.set(p);
            });
            startLearning(learn);
            needPatch();
            gpuTransferChunk(patch, patchCount, mayWrite);

        }
        queueUpload(data, used, pages, start == 0u && pixels == static_cast<uint64_t>(w) * h);
        if (cpuPages && auditOn())
        {
            // Sync audit: the queued chunks run in one dispatch, in no set order; two that write the same bits
            // of a word give either value.
            gsupload::forEachRun(patch, patchCount, [&](uint32_t w, uint32_t n, const uint32_t *, const uint32_t *m)
            {
                for (uint32_t k = 0; k < n; ++k)
                {
                    const uint32_t mask = m ? m[k] : 0xFFFFFFFFu;
                    auto &e = auUploadWords[w + k];
                    if ((e.first & mask) && e.second != transferId)
                    {
                        ++auHazards;
                        count("sync audit: queued uploads writing the same bits");
                        if (auHazards <= 3u)
                            for (const UploadRect &q : uploadRects)
                                std::fprintf(stderr, "[syncaudit]   queued transfer %llu: dbp %u dbw %u psm %x rect %d,%d-%d,%d\n", static_cast<unsigned long long>(q.transfer), q.dbp, q.dbw, q.dpsm, q.x0, q.y0, q.x1, q.y1);
                            if (auHazards <= 3u) std::fprintf(stderr, "[syncaudit]   this transfer: dbp %u dbw %u psm %x rect %d,%d %ux%u\n", bb.dbp, bb.dbw, bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay, transfer.trxreg.rrw, transfer.trxreg.rrh);
                            std::fprintf(stderr, "[syncaudit] queued uploads write the same bits: word %u, transfers %llu and %llu\n", w + k,
                                         static_cast<unsigned long long>(e.second), static_cast<unsigned long long>(transferId));
                    }
                    else if ((e.first & mask) && e.second == transferId)
                    {
                        ++auHazards;
                        count("sync audit: one transfer's queued chunks writing the same bits");
                        if (auHazards <= 60u)
                            std::fprintf(stderr, "[syncaudit] one transfer's chunks write the same bits: word %u, transfer %llu\n", w + k,
                                         static_cast<unsigned long long>(transferId));
                    }
                    e.first |= mask;
                    e.second = transferId;
                }
            });
        }
        const int32_t chunk[12] = {static_cast<int32_t>(bb.dpsm), static_cast<int32_t>(bb.dbp), std::max<int32_t>(bb.dbw, 1), 0,
                                   transfer.trxpos.dsax, transfer.trxpos.dsay, static_cast<int32_t>(w), static_cast<int32_t>(start),
                                   static_cast<int32_t>(pixels), static_cast<int32_t>(bpp), 0, 0};
        std::array<int32_t, 12> d;
        std::memcpy(d.data(), chunk, sizeof(chunk));
        d[3] = uploadChunkWord;
        uploadDescs.push_back(d);
        uploadMaxPixels = std::max<uint32_t>(uploadMaxPixels, static_cast<uint32_t>(pixels));
        count("upload chunks");
        const bool s_noBatch = g_pcEnv_PS2X_PC_NO_UPLOAD_BATCH; // debug: one dispatch per chunk
        if (s_noBatch)
            flushUploads();
    }
    const bool exact = cpuPages && !namedSettling; // (no pixels: the end of a transfer, nothing written)
    if (exact && pixels && namedPages.any())
    {
        if (detailStats()) // (debug: the transfers without a name that are looked up word by word)
        {
            char what[120];
            std::snprintf(what, sizeof(what), "named textures: words looked up for a transfer to %u/%u psm %x, %ux%u", transfer.bitbltbuf.dbp >> 5, transfer.bitbltbuf.dbw,
                          transfer.bitbltbuf.dpsm, transfer.trxreg.rrw, transfer.trxreg.rrh);
            count(std::string(what));
        }
        namedKillWords(patch, patchCount, pages);
    }
    stampWho = "upload";
    invalidatePages(pages, exact);
    stampWho = "other";
    count("upload bytes", size);
}

void Renderer::localCopy()
{
    ScopeTime scopeTime_(*this, "time ns: localCopy");
    const GSBitBltBuf &bb = transfer.bitbltbuf;
    const GSTrxPos &pos = transfer.trxpos;
    const uint32_t w = transfer.trxreg.rrw, h = transfer.trxreg.rrh;
    if (w == 0u || h == 0u)
        return;
    const PageSet src = pagesOf(bb.sbp >> 5, bb.sbw, bb.spsm, pos.ssax, pos.ssay, pos.ssax + static_cast<int>(w), pos.ssay + static_cast<int>(h));
    const PageSet dst = pagesOf(bb.dbp >> 5, bb.dbw, bb.dpsm, pos.dsax, pos.dsay, pos.dsax + static_cast<int>(w), pos.dsay + static_cast<int>(h));
    syncPagesToVram(src | dst, "local copy");
    flushBatch();
    endPass("pass end: local-local");
    ensureVram();
    ensureCmd();
    const Vulkan::Buffer &tmp = deviceScratch(static_cast<VkDeviceSize>(w) * h * 4u);
    VramPush p{};
    p.a[0] = 3;
    p.a[1] = bb.spsm;
    p.a[2] = static_cast<int32_t>(bb.sbp);
    p.a[3] = std::max<int32_t>(bb.sbw, 1);
    p.b[0] = pos.ssax;
    p.b[1] = pos.ssay;
    p.b[2] = static_cast<int32_t>(w);
    p.b[3] = static_cast<int32_t>(h);
    dispatchVram(p, w * h, &tmp, nullptr);
    p.a[0] = 4;
    p.a[1] = bb.dpsm;
    p.a[2] = static_cast<int32_t>(bb.dbp);
    p.a[3] = std::max<int32_t>(bb.dbw, 1);
    p.b[0] = pos.dsax;
    p.b[1] = pos.dsay;
    dispatchVram(p, w * h, &tmp, nullptr);
    gpuWrotePages(dst); // [legendia] written on the GPU
    stampWho = "local copy";
    invalidatePages(dst);
    stampWho = "other";
    count("local copies");
}
} // namespace ps2x::pc_renderer
