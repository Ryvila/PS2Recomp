// The GPU resources made once: the VRAM buffer, rings, samplers and the page tables.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::createGpuResources()
{
    Vulkan::BufferCreateInfo info{};
    info.size = 4u * 1024u * 1024u;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    {
        // The pool in device memory the CPU can write (a desktop GPU's 256 MB window, or all of it with resizable
        // BAR); without such a memory type, device memory and every transfer on the GPU.
        bool linked = false;
        const VkPhysicalDeviceMemoryProperties &mp = device.get_memory_properties();
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t)
            if ((mp.memoryTypes[t].propertyFlags & want) == want)
                linked = true;
        const bool s_noCpuPages = std::getenv("PS2X_PC_NO_CPU_PAGES") != nullptr;
        cpuPages = linked && !s_noCpuPages;
        info.size = static_cast<VkDeviceSize>(kPoolPages) * 8192u;
        info.domain = cpuPages ? Vulkan::BufferDomain::LinkedDeviceHost : Vulkan::BufferDomain::Device;
        vramGpu = device.create_buffer(info);
        if (cpuPages)
            poolMap = static_cast<uint8_t *>(device.map_host_buffer(*vramGpu, Vulkan::MEMORY_ACCESS_WRITE_BIT));
        cpuPages = cpuPages && poolMap;
        Vulkan::BufferCreateInfo pti{};
        pti.size = static_cast<VkDeviceSize>(kTableVersions) * kPages * 4u;
        pti.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        pti.domain = Vulkan::BufferDomain::LinkedDeviceHost;
        pageTableRing = device.create_buffer(pti);
        tableMap = static_cast<uint8_t *>(device.map_host_buffer(*pageTableRing, Vulkan::MEMORY_ACCESS_WRITE_BIT));
        if (cpuPages)
        {
            Vulkan::BufferCreateInfo rbi{};
            rbi.size = static_cast<VkDeviceSize>(kReadbackPages) * 8192u;
            rbi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            rbi.domain = Vulkan::BufferDomain::CachedHost;
            readbackRing = device.create_buffer(rbi);
            readbackMap = reinterpret_cast<const uint8_t *>(1); // (mapped per read: learnPage)
        }
        for (uint32_t i = 0; i < kPages; ++i)
            pageSlot[i] = i;
        freeSlots.clear();
        for (uint32_t s = kPoolPages; s-- > kPages;)
            freeSlots.push_back(s);
        tableDirty = true;
        count(cpuPages ? "page pool: CPU-written (device memory)" : "page pool: GPU only");
    }
    {
        // The CLUT ring starts zeroed (slot 0 stands for "no CLUT loaded yet").
        std::vector<uint8_t> zeros(static_cast<size_t>(kClutSlots + kCpuClutSlots) * 1024u, 0u);
        info.size = zeros.size();
        if (cpuPages)
        {
            info.domain = Vulkan::BufferDomain::LinkedDeviceHost;
            clutRing = device.create_buffer(info, zeros.data());
            clutMap = static_cast<uint8_t *>(device.map_host_buffer(*clutRing, Vulkan::MEMORY_ACCESS_WRITE_BIT));
            info.domain = Vulkan::BufferDomain::Device;
        }
        else
            clutRing = device.create_buffer(info, zeros.data());
        info.size = 16u;
        auxDummy = device.create_buffer(info, zeros.data());
    }
    {
        Vulkan::BufferCreateInfo ti{}; // the texture cache (tcBuf)
        ti.size = static_cast<VkDeviceSize>(kTcWords) * 4u;
        ti.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ti.domain = Vulkan::BufferDomain::Device;
        tcBuf = device.create_buffer(ti);
    }
    // Tables: page-local pixel address for block base 0, per layout (offsets as in pc_draw.frag).
    std::vector<uint32_t> t(47104u);
    auto fill = [&](uint32_t base, const auto &table, uint32_t w, uint32_t h)
    {
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x)
                t[base + y * w + x] = table[0][y][x];
    };
    fill(0u, GSMem::PageTableC32, 64, 32);
    fill(2048u, GSMem::PageTableZ32, 64, 32);
    fill(4096u, GSMem::PageTableC16, 64, 64);
    fill(8192u, GSMem::PageTableC16S, 64, 64);
    fill(12288u, GSMem::PageTableZ16, 64, 64);
    fill(16384u, GSMem::PageTableZ16S, 64, 64);
    fill(20480u, GSMem::PageTableP8, 128, 64);
    fill(28672u, GSMem::PageTableP4, 128, 128);
    // [legendia] 45056: PSMCT32 the other way, a page-local word to its pixel (x | y << 6): a texel read from a
    // colour target's image by its GS address (pc_draw.frag mapRead).
    for (uint32_t y = 0; y < 32u; ++y)
        for (uint32_t x = 0; x < 64u; ++x)
            t[45056u + (t[y * 64u + x] & 2047u)] = x | (y << 6);
    // Debug: PS2X_PC_DUMP_SWIZZLE=<file> writes the tables (u32 each, offsets as in pc_draw.frag).
    if (const char *dumpPath = std::getenv("PS2X_PC_DUMP_SWIZZLE"))
        if (std::FILE *df = std::fopen(dumpPath, "wb"))
        {
            std::fwrite(t.data(), 4, t.size(), df);
            std::fclose(df);
        }
    Vulkan::BufferCreateInfo ti{};
    ti.size = t.size() * 4u;
    ti.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    ti.domain = Vulkan::BufferDomain::Device;
    swizzleGpu = device.create_buffer(ti, t.data());
    swzCpu = std::move(t); // (the texture cache's block sets: tcBlockOf)
    vramDirty.set();
}
} // namespace ps2x::pc_renderer
