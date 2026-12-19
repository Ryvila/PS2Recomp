// Pages the GPU wrote: versions, learning their contents back and the page pool.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::learnDue()
{
    const uint64_t n = learnFrames();
    for (;;)
    {
        bool pending = false;
        for (const Retirement &r : retiring)
            for (const LearnCopy &lc : r.learn)
                pending = pending || (lc.frame + n <= frameCount && learning[lc.page].serial == lc.serial); // (not for one written again since)
        if (!pending)
            break;
        count("page pool: waited for a learn copy (its frame came)");
        reclaim(true);
    }
    while (!learnDeferred.empty() && learnDeferred.front().frame + n <= frameCount)
    {
        const LearnCopy lc = learnDeferred.front();
        learnDeferred.pop_front();
        learnPage(lc);
    }
}

void Renderer::auHostWrite(const char *what, uint32_t index, uint64_t lastUse)
{
    if (!auditOn() || lastUse == 0u)
        return;
    const uint64_t serial = lastUse - 1u;
    bool done = false;
    if (serial < submitCount)
    {
        while (!auFences.empty() && auFences.front().second->wait_timeout(0) && auFences.size() > 1u && auFences[1].second->wait_timeout(0))
            auFences.pop_front();
        for (auto &f : auFences)
            if (f.first >= serial)
            {
                done = f.second->wait_timeout(0);
                break;
            }
    }
    if (!done)
    {
        ++auHazards;
        count(std::string("sync audit: host write to ") + what + " still read");
        if (auHazards <= 60u)
            std::fprintf(stderr, "[syncaudit] host write to %s %u while submission %llu may read it (%s; next to submit %llu)\n", what, index,
                         static_cast<unsigned long long>(serial), serial >= submitCount ? "the open command buffer" : "not known done",
                         static_cast<unsigned long long>(submitCount));
    }
}

void Renderer::startLearning(const PageSet &pages)
{
    if (!cpuPages || !readbackRing || pages.none() || g_pcEnv_PS2X_PC_NO_LEARN)
        return;
    flushUploads();
    flushBatch();
    endPass("pass end: learn pages");
    ensureCmd();
    std::vector<VkBufferCopy> copies;
    for (uint32_t p = 0; p < kPages; ++p)
    {
        if (!pages.test(p))
            continue;
        if (readbackUsed >= kReadbackPages)
        {
            count("page pool: readback ring full (page stays unknown)");
            break;
        }
        PageLearn &l = learning[p];
        l.serial = ++learnSerial;
        l.copied = true;
        l.log.clear();
        const uint32_t e = readbackHead;
        readbackHead = (readbackHead + 1u) % kReadbackPages;
        ++readbackUsed;
        copies.push_back({static_cast<VkDeviceSize>(pageSlot[p]) * 8192u, static_cast<VkDeviceSize>(e) * 8192u, 8192u});
        if (auditOn())
            auSlotUse[pageSlot[p]] = submitCount + 1u;
        learnCopies.push_back({p, e, l.serial, submitCount, frameCount});
    }
    if (copies.empty())
        return;
    gpuUse(vramGpu.get(), GpuUse::TransferRead);
    gpuUse(readbackRing.get(), GpuUse::TransferWrite);
    gpuSync();
    auditOp("learn copy");
    auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    auditBuffer(readbackRing.get(), VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    cmd->copy_buffer(*readbackRing, *vramGpu, copies.data(), copies.size());
    count("page pool: pages copied back to learn", copies.size());
}

void Renderer::gpuTransferChunk(const uint32_t *patch, uint32_t count, const PageSet &chunkPages)
{
    const PageSet known = chunkPages & hostValid;
    if (known.any())
        applyPatch(patch, count, &known);
    // [legendia] On the pages the CPU does not know, the words this chunk writes: the host copy takes them (what the
    // GPU's page holds once the queued transfer runs) and they are known (wordKnown). A word written in part stays
    // known only if it was (the rest of it is then known too). Read by the texture pack's naming (trLookup), the CLUT
    // mirror (trClutLoad: the linear images' CLUTs, and the renderer's CPU CLUT loads from such pages, loadClut) and
    // the linear images' texels: the game streams textures and palettes into pages a target was drawn in before.
    if ((chunkPages & ~hostValid).any())
        gsupload::forEachRun(patch, count, [&](uint32_t w, uint32_t n, const uint32_t *v, const uint32_t *m)
        {
            uint32_t *words = reinterpret_cast<uint32_t *>(vram);
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint32_t word = (w + k) & 0xFFFFFu;
                if (hostValid.test(word >> 11))
                    continue;
                uint64_t &known = wordKnown[word >> 6];
                const uint64_t bit = 1ull << (word & 63u);
                if (!m || m[k] == 0xFFFFFFFFu)
                {
                    words[word] = v[k];
                    known |= bit;
                }
                else if (known & bit)
                    words[word] = (words[word] & ~m[k]) | v[k];
            }
        });
    std::shared_ptr<const LoggedChunk> shared;
    for (uint32_t p = 0; p < kPages; ++p)
        if (chunkPages.test(p) && !hostValid.test(p) && learning[p].serial != 0u && learning[p].copied)
        {
            if (!shared)
                shared = std::make_shared<LoggedChunk>(LoggedChunk{std::vector<uint32_t>(patch, patch + count)});
            learning[p].log.push_back(shared);
        }
}

void Renderer::learnPage(const LearnCopy &lc)
{
    if (readbackUsed > 0u)
        --readbackUsed;
    PageLearn &l = learning[lc.page];
    if (l.serial != lc.serial)
    {
        count("page pool: learns dropped (the page written again before it took effect)");
        return; // written again since
    }
    const auto *rb = static_cast<const uint8_t *>(device.map_host_buffer(*readbackRing, Vulkan::MEMORY_ACCESS_READ_BIT));
    std::memcpy(vram + static_cast<size_t>(lc.page) * 8192u, rb + static_cast<size_t>(lc.entry) * 8192u, 8192u);
    device.unmap_host_buffer(*readbackRing, Vulkan::MEMORY_ACCESS_READ_BIT);
    PageSet only;
    only.set(lc.page);
    for (const auto &c : l.log)
        applyChunk(*c, only);
    l.log.clear();
    l.serial = 0u;
    l.fails = 0u;
    if (!vramDirty.test(lc.page))
    {
        hostValid.set(lc.page);
        l.learnedAt = frameCount;
    }
    count("page pool: pages learned again");
}

void Renderer::reclaim(bool wait)
{
    ScopeTime scopeTime_(*this, "time ns: reclaim");
    while (!retiring.empty())
    {
        // The first fenced submission: it and the ones before it are done when its fence signals.
        size_t k = 0;
        while (k < retiring.size() && !retiring[k].fence)
            ++k;
        if (k == retiring.size())
        {
            if (!wait)
                break;
            // None has a fence: an empty submission with one after them.
            Vulkan::Fence fence;
            auto empty = device.request_command_buffer();
            device.submit(empty, &fence);
            retiring.push_back({fence, kNoVersion, kNoVersion, {}});
            if (auditOn())
                auFences.push_back({submitCount, fence}); // (after every submission so far: as if the next)
            count("page pool: fence submitted to wait");
            continue;
        }
        if (wait)
            retiring[k].fence->wait();
        else if (!retiring[k].fence->wait_timeout(0))
            break;
        for (size_t i = 0; i <= k; ++i)
        {
            for (const LearnCopy &lc : retiring.front().learn)
                learnDeferred.push_back(lc); // (takes effect at its frame: learnDue)
            for (ModelChunk &mc : retiring.front().models)
            {
                mc.jobsUsed = mc.rowsUsed = mc.outUsed = mc.dispatched = 0u;
                modelFree.push_back(std::move(mc));
            }
            retiring.pop_front();
        }
        wait = false; // one is enough
    }
    freeReplaced();
}

void Renderer::freeReplaced()
{
    bool any = false;
    uint32_t oldest = 0;
    auto hold = [&](uint32_t v)
    {
        if (v == kNoVersion)
            return;
        if (!any || versionAge(v) > versionAge(oldest))
            oldest = v;
        any = true;
    };
    for (const Retirement &r : retiring)
        hold(r.tableUseFrom);
    hold(cmdOldestVersion);
    if (!pendingCluts.empty())
        hold(pendingClutFirstVersion);
    {
        bool tcAny = false;
        const uint32_t v = tcOldestVersion(tcAny);
        if (tcAny)
            hold(v);
    }
    while (!replaced.empty())
    {
        const Replaced &z = replaced.front();
        // z.version not yet written (the head): every written version maps the page.
        const bool needed = any && (z.version == tableHead || versionAge(oldest) > versionAge(z.version));
        if (needed)
            break;
        freeSlots.push_back(z.slot);
        replaced.pop_front();
    }
}

void Renderer::drainForSpace()
{
    if (!pendingCluts.empty())
        flushCluts("CLUT loads run: page pool full");
    if (retiring.empty() || cmdOldestVersion != kNoVersion || cmdOldestClut != 0xFFFFFFFFu)
    {
        // Everything in use is in the open command buffer: submit it, then wait for it.
        flushBatch();
        endPass("pass end: page pool full");
        if (cmd)
        {
            Vulkan::Fence fence;
            submitCmd(&fence);
            cmd.reset();
            transientKeep.clear();
        }
        count("page pool: waited for the GPU (submitted)");
    }
    else
        count("page pool: waited for the GPU");
    reclaim(true);
}

void Renderer::publishTable()
{
    ScopeTime scopeTime_(*this, "time ns: publishTable");
    reclaim(false);
    // The version at the head is overwritten now: wait until nothing that may read it is left.
    for (;;)
    {
        {
            // (Texture cache decodes through the version about to be written again: dropped, 2048 versions old.)
            const size_t before = tcPending.size();
            const uint32_t head = tableHead;
            tcPending.erase(std::remove_if(tcPending.begin(), tcPending.end(), [&](const TcReq &r) { return r.hashed && r.version == head; }),
                            tcPending.end());
            if (tcPending.size() != before)
                count("texture cache: decodes dropped (table ring wrapped)");
        }
        if (!pendingCluts.empty() && pendingClutFirstVersion == tableHead)
        {
            flushCluts("CLUT loads run: page table ring wrapped"); // (recorded: the open command buffer reads it)
            continue;
        }
        bool retiringUses = false;
        for (const Retirement &r : retiring)
            retiringUses = retiringUses || r.tableUseFrom == tableHead;
        if (cmdOldestVersion == tableHead)
        {
            flushBatch();
            endPass("pass end: page table ring full");
            Vulkan::Fence fence;
            submitCmd(&fence);
            cmd.reset();
            transientKeep.clear();
            count("page pool: waited for the GPU (table ring, submitted)");
            reclaim(true);
            continue;
        }
        if (retiringUses)
        {
            count("page pool: waited for the GPU (table ring)");
            reclaim(true);
            continue;
        }
        break;
    }
    const uint32_t v = tableHead;
    tableHead = (tableHead + 1u) % kTableVersions;
    tableOffset = v * kPages * 4u;
    auHostWrite("table version", v, auVersionUse[v]);
    if (auditOn())
        std::copy(pageSlot.begin(), pageSlot.end(), auVersionSlots[v].begin());
    std::memcpy(tableMap + tableOffset, pageSlot.data(), kPages * 4u);
    tableDirty = false;
    freshSlot.reset(); // (mapped now)
    noteVersionUse(v);
}

void Renderer::putPage(uint32_t page, const uint32_t *patch, uint32_t patchSize)
{
    ScopeTime scopeTime_(*this, "time ns: putPage");
    const uint8_t *src = vram + static_cast<size_t>(page) * 8192u;
    if (freshSlot.test(page))
    {
        auHostWrite("physical page (in place)", pageSlot[page], auSlotUse[pageSlot[page]]);
        warStampHost(pageSlot[page]);
        uint8_t *dst = poolMap + static_cast<size_t>(pageSlot[page]) * 8192u;
        if (!patch)
            std::memcpy(dst, src, 8192u);
        else
            gsupload::forEachRun(patch, patchSize, [&](uint32_t w, uint32_t n, const uint32_t *, const uint32_t *)
            {
                if ((w >> 11) == page)
                    std::memcpy(dst + (w & 2047u) * 4u, src + (w & 2047u) * 4u, static_cast<size_t>(n) * 4u);
            });
        count("page pool: pages written again (no table version maps them yet)");
        return;
    }
    const uint32_t slot = allocSlot();
    auHostWrite("physical page", slot, auSlotUse[slot]);
    warStampHost(slot);
    std::memcpy(poolMap + static_cast<size_t>(slot) * 8192u, src, 8192u);
    replaced.push_back({pageSlot[page], tableHead});
    pageSlot[page] = slot;
    freshSlot.set(page);
    tableDirty = true;
}
} // namespace ps2x::pc_renderer
