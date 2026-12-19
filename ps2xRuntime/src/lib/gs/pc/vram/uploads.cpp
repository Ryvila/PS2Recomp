// Uploads from the host: queued in bursts and written by one dispatch.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::queueUpload(const uint8_t *data, uint32_t bytes, const PageSet &pages, bool whole)
{
    const GSBitBltBuf &bb = transfer.bitbltbuf;
    const UploadRect r{transferId, bb.dbp, std::max<uint32_t>(bb.dbw, 1u), bb.dpsm, transfer.trxpos.dsax, transfer.trxpos.dsay,
                       transfer.trxpos.dsax + static_cast<int>(transfer.trxreg.rrw), transfer.trxpos.dsay + static_cast<int>(transfer.trxreg.rrh)};
    if (!uploadDescs.empty() && uploadTransfer != transferId && (uploadPages & pages).any())
    {
        // Over queued pages: an order is needed unless every queued transfer there is the same buffer at a
        // disjoint rectangle (or this same transfer).
        // [legendia] A queued transfer this one writes over completely (the same buffer and rectangle, both whole
        // in one chunk) is dropped unrun: nothing read the GPU's VRAM between them (every reader runs the queue
        // first), so its pixels were never seen. The game streams palette after palette into one place.
        const bool wholeNow = whole && !g_pcEnv_PS2X_PC_UPLOAD_FLUSH_ALWAYS;
        for (size_t qi = 0; wholeNow && qi < uploadRects.size();)
        {
            const UploadRect &q = uploadRects[qi];
            bool dropped = false;
            if (q.transfer != r.transfer && q.dbp == r.dbp && q.dbw == r.dbw && q.dpsm == r.dpsm && q.x0 == r.x0 && q.y0 == r.y0 && q.x1 == r.x1 && q.y1 == r.y1)
            {
                size_t chunks = 0, at = 0;
                bool qWhole = false;
                for (size_t k = 0; k < uploadDescInfo.size(); ++k)
                    if (uploadDescInfo[k].first == q.transfer)
                    {
                        ++chunks;
                        at = k;
                        qWhole = uploadDescInfo[k].second;
                    }
                if (chunks == 1u && qWhole)
                {
                    uploadDescs.erase(uploadDescs.begin() + static_cast<std::ptrdiff_t>(at));
                    uploadDescInfo.erase(uploadDescInfo.begin() + static_cast<std::ptrdiff_t>(at));
                    uploadRects.erase(uploadRects.begin() + static_cast<std::ptrdiff_t>(qi));
                    dropped = true;
                    count("queued transfers dropped unrun (written over completely before any read)");
                }
            }
            if (!dropped)
                ++qi;
        }
        bool conflict = false;
        for (const UploadRect &q : uploadRects)
        {
            if (q.transfer == r.transfer)
                continue;
            const bool sameBuffer = q.dbp == r.dbp && q.dbw == r.dbw && q.dpsm == r.dpsm;
            const bool disjoint = r.x1 <= q.x0 || q.x1 <= r.x0 || r.y1 <= q.y0 || q.y1 <= r.y0;
            if (!(sameBuffer && disjoint) && (pagesOf(q.dbp >> 5, q.dbw, q.dpsm, q.x0, q.y0, q.x1, q.y1) & pages).any())
            {
                conflict = true;
                break;
            }
        }
        if (conflict)
        {
            flushUploads();
            count("upload flushes: a transfer over queued pixels");
        }
    }
    if (uploadRects.empty() || uploadRects.back().transfer != r.transfer)
        uploadRects.push_back(r);
    if (vramDirty.any())
    {
        flushUploads(); // (the host pages are older than the queued chunks)
        ensureVram();
    }
    if (!pendingCluts.empty())
        flushCluts("CLUT loads run: a GPU transfer"); // they read the VRAM before this transfer
    uploadTransfer = transferId;
    uploadDescInfo.emplace_back(transferId, whole); // (its descriptor follows: transfers.cpp)
    uploadPages |= pages;
    ++vramWriteSerial;
    const size_t at = uploadData.size();
    uploadChunkWord = static_cast<int32_t>(at / 4u);
    // The pixels, then 8 zero bytes (a pixel's bits may reach into the next word), padded to whole words.
    uploadData.resize(at + ((static_cast<size_t>(bytes) + 8u + 3u) & ~size_t(3)), 0u);
    std::memcpy(uploadData.data() + at, data, bytes);
}

void Renderer::flushUploads()
{
    if (uploadDescs.empty())
        return;
    std::vector<std::array<int32_t, 12>> descs;
    descs.swap(uploadDescs);
    const uint32_t maxPixels = uploadMaxPixels;
    uploadMaxPixels = 0;
    uploadDescInfo.clear();
    opTraceUploadPages = uploadPages;
    uploadPages.reset();
    auUploadWords.clear();
    uploadRects.clear();
    endPass("pass end: transfer");
    ensureCmd();
    gpuSection("transfers");
    const BufRef staging = transient(uploadData.data(), uploadData.size());
    uploadData.clear();
    const BufRef d = transient(descs.data(), descs.size() * sizeof(descs[0]));
    VramPush p{};
    p.a[0] = 9;
    p.b[0] = static_cast<int32_t>(descs.size());
    dispatchVram(p, maxPixels, staging, nullptr, d, static_cast<uint32_t>(descs.size()));
    count("upload dispatches");
}

void Renderer::uploadVram()
{
    flushUploads();
    ScopeTime scopeTime_(*this, "time ns: uploadVram");
    if (vramDirty.none() || !vram)
        return;
    stampWho = "host pages";
    stampPages(vramDirty);
    stampWho = "other";
    ensureCmd();
    gpuSection("VRAM uploads");
    std::vector<uint32_t> pages;
    forEachPage(vramDirty, [&](uint32_t p) { pages.push_back(p); });
    if (cpuPages)
    {
        // [legendia] The page pool: written by the CPU into fresh physical pages (no copy, no barrier).
        for (uint32_t p : pages)
            putPage(p);
        hostValid |= vramDirty;
        forgetLearning(vramDirty);
        ++vramWriteSerial;
        count("VRAM pages uploaded", pages.size());
        vramDirty.reset();
        return;
    }
    std::vector<uint8_t> data(pages.size() * 8192u);
    std::vector<VkBufferCopy> copies(pages.size());
    for (size_t i = 0; i < pages.size(); ++i)
    {
        std::memcpy(data.data() + i * 8192u, vram + static_cast<size_t>(pages[i]) * 8192u, 8192u);
        copies[i] = {static_cast<VkDeviceSize>(i * 8192u), static_cast<VkDeviceSize>(pageSlot[pages[i]]) * 8192u, 8192u};
    }
    Vulkan::BufferCreateInfo info{};
    info.size = data.size();
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    info.domain = Vulkan::BufferDomain::Host;
    auto staging = device.create_buffer(info, data.data());
    gpuFullBarrier();
    cmd->copy_buffer(*vramGpu, *staging, copies.data(), copies.size());
    ++vramWriteSerial;
    gpuFullBarrier();
    count("VRAM pages uploaded", pages.size());
    hostValid |= vramDirty;
    vramDirty.reset();
}
} // namespace ps2x::pc_renderer
