// The VRAM compute dispatches (pc_vram.comp), scratch and transient buffers, and VRAM downloads.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

const Vulkan::Buffer &Renderer::deviceScratch(VkDeviceSize size)
{
    if (!scratchDev || scratchDev->get_create_info().size < size)
    {
        Vulkan::BufferCreateInfo info{};
        info.size = std::max<VkDeviceSize>(size, 16u * 1024u * 1024u);
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        info.domain = Vulkan::BufferDomain::Device;
        if (scratchDev)
        {
            endPass("pass end: scratch grow");
            ensureCmd();
            gpuFullBarrier();
        }
        scratchDev = device.create_buffer(info);
    }
    return *scratchDev;
}

void Renderer::dispatchVram(const VramPush &p, uint32_t invocations, BufRef aux, const Vulkan::Image *image, BufRef descs, uint32_t groupsY)
{
    if (p.a[0] == 1 || p.a[0] == 2 || p.a[0] == 4 || p.a[0] == 8 || p.a[0] == 9)
        tcRunDecodes(true); // [legendia] (the texture cache's decodes through older table versions read the pages before this writes them)
    if (p.a[0] != 9)
        flushUploads(); // (the queued transfers come before this use of the VRAM)
    if (p.a[0] != 7 && p.a[0] != 9)
        flushCluts("CLUT loads run: a VRAM dispatch"); // (queued uploads come before the CLUT loads queued after them: mode 9 leaves those queued)
    // What the mode reads and writes (pc_vram.comp): the VRAM, the target image (write-back), and aux when it is
    // a device buffer (the CLUT ring, the scratch buffer; host-written slices are visible at submission).
    const int mode = p.a[0];
    const bool vramWrite = mode == 1 || mode == 2 || mode == 4 || mode == 8 || mode == 9;
    if (vramWrite)
        ++vramWriteSerial;
    gpuUse(vramGpu.get(), vramWrite ? GpuUse::CompStorageWrite : GpuUse::CompStorageRead);
    if (vramWrite && cpuPages)
        poolWriteUnflushed = true; // (submitCmd)
    gpuUse(image ? image : dummyImage(), GpuUse::CompSampled);
    if (aux.buf && (aux.buf == clutRing.get() || aux.buf == scratchDev.get()))
        gpuUse(aux.buf, (mode == 3 || mode == 5 || mode == 6 || mode == 7 || mode == 11) ? GpuUse::CompStorageWrite : GpuUse::CompStorageRead);
    syncTagMode = mode;
    gpuSync();
    syncTagMode = -1;
    cmd->set_program(vramProgram());
    appliedCmd = nullptr; // the next draw sets its program and key again
    cmd->set_texture(0, 0, (image ? image : dummyImage())->get_view(), Vulkan::StockSampler::NearestClamp);
    if (aux.buf)
        cmd->set_storage_buffer(0, 1, *aux.buf, aux.offset, aux.size);
    else
        cmd->set_storage_buffer(0, 1, *auxDummy);
    bindVram(*cmd);
    if (mode == 7)
        cmd->set_storage_buffer(0, 8, *pageTableRing); // every version (each load gives its own)
    cmd->set_storage_buffer(0, 4, *swizzleGpu);
    if (descs.buf)
        cmd->set_storage_buffer(0, 3, *descs.buf, descs.offset, descs.size);
    else
        cmd->set_storage_buffer(0, 3, *auxDummy);
    if (warDebug())
    {
        cmd->set_storage_buffer(0, 9, warBuffer());
        VramPush q = p;
        // Uploads (mode 9) get a generation of their own and mark what they write. The other writers (1, 2, 4, 8,
        // and 5, 7 into CLUT slots) gave reads "after" them even with every barrier full (PS2X_PC_SYNC_FULL), so
        // their marks are not trustworthy yet (cause not found): PS2X_PC_WAR_ALL=1 marks them too.
        static const bool s_warAll = std::getenv("PS2X_PC_WAR_ALL") != nullptr;
        if (mode == 9 || (s_warAll && (vramWrite || mode == 5 || mode == 7)))
            q.war[0] = lastDispatchWar = warNext();
        cmd->push_constants(&q, 0, sizeof(q));
    }
    else
        cmd->push_constants(&p, 0, offsetof(VramPush, war));
    if (auditOn())
    {
        auditOp("VRAM dispatch (mode)", mode);
        auditImage(image ? image : dummyImage(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        if (aux.buf && (aux.buf == clutRing.get() || aux.buf == scratchDev.get()))
            auditBuffer(aux.buf, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        (mode == 3 || mode == 5 || mode == 6 || mode == 7 || mode == 11)
                            ? (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
                            : VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        auditBuffer(vramGpu.get(), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    vramWrite ? (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
                              : VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    cmd->dispatch((invocations + 63u) / 64u, groupsY, 1);
    if (opTraceOn())
    {
        std::string pages;
        if (mode == 9)
            for (uint32_t pg = 0; pg < kPages; ++pg)
                if (opTraceUploadPages.test(pg))
                    pages += " " + std::to_string(pg) + "@" + std::to_string(pageSlot[pg]);
        std::fprintf(stderr, "[op] %llu dispatch mode=%d inv=%u y=%u war=%u gen=%u%s\n", static_cast<unsigned long long>(thashScan + 1u), mode, invocations,
                     groupsY, lastDispatchWar, warGen, pages.c_str());
    }
    count("VRAM dispatches");
    static const char *const kModes[] = {"VRAM dispatches: ?", "VRAM dispatches: 1 write-back", "VRAM dispatches: 2 upload",
                                         "VRAM dispatches: 3 copy read", "VRAM dispatches: 4 copy write", "VRAM dispatches: 5 clut",
                                         "VRAM dispatches: 6 page load", "VRAM dispatches: 7 cluts", "VRAM dispatches: 8 top bytes",
                                         "VRAM dispatches: 9 uploads", "VRAM dispatches: 10 texture cache decodes",
                                         "VRAM dispatches: 11 CLUT from a target copy"};
    count(kModes[std::min(p.a[0], 11)]);
}

void Renderer::readRing(uint32_t slot, uint32_t *out)
{
    flushBatch();
    flushCluts();
    endPass("pass end: ring read");
    ensureCmd();
    Vulkan::BufferCreateInfo info{};
    info.size = 1024u;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    auto rb = device.create_buffer(info);
    gpuFullBarrier();
    cmd->copy_buffer(*rb, 0, *clutRing, static_cast<VkDeviceSize>(slot) * 1024u, 1024u);
    gpuFullBarrier();
    submitAndWait();
    std::memcpy(out, device.map_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT), 1024u);
    device.unmap_host_buffer(*rb, Vulkan::MEMORY_ACCESS_READ_BIT);
}

void Renderer::downloadVram()
{
    for (auto &t : targets)
        writeBack(*t, "download");
    flushBatch();
    flushUploads(); // [legendia] (the queued transfers are part of the VRAM downloaded)
    flushCluts();
    endPass("pass end: download");
    ensureVram();
    ensureCmd();
    Vulkan::BufferCreateInfo info{};
    info.size = 4u * 1024u * 1024u;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    auto readback = device.create_buffer(info);
    gpuFullBarrier();
    {
        // [legendia] The page pool: each logical page from its physical page.
        std::vector<VkBufferCopy> copies(kPages);
        for (uint32_t p = 0; p < kPages; ++p)
            copies[p] = {static_cast<VkDeviceSize>(pageSlot[p]) * 8192u, static_cast<VkDeviceSize>(p) * 8192u, 8192u};
        cmd->copy_buffer(*readback, *vramGpu, copies.data(), copies.size());
    }
    gpuFullBarrier();
    submitAndWait();
    std::memcpy(vram, device.map_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT), info.size);
    device.unmap_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT);
    hostValid.set(); // the host copy is the GPU's again
    for (uint32_t pg = 0; pg < kPages; ++pg)
    forgetLearning(hostValid);
    watchPrint(); // (PS2X_PC_WATCH: gs_compare reads the memory without a Sync)
}
} // namespace ps2x::pc_renderer
