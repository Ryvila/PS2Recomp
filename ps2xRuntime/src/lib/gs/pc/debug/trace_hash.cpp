// Debugging: hashes of targets and transfers to find where two runs part (PS2X_PC_THASH, PS2X_PC_RHASH, war).
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::thashRecord()
{
    const auto range = thashRange();
    if (!range.second)
        return;
    ++thashScan;
    rhashBatch = 0;
    warReport();
    thashPoll();
    if (thashScan < range.first || thashScan > range.second)
        return;
    // PS2X_PC_TARGET_HASH_EVERY=<n>: only every n-th scanout from the first (gs_compare --repeat over a dump of n vsyncs)
    static const uint64_t s_every = []() { const char *v = std::getenv("PS2X_PC_TARGET_HASH_EVERY"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
    if (s_every > 1u && (thashScan - range.first) % s_every != 0u)
        return;
    ensureCmd();
    ThashSet set;
    set.scan = thashScan;
    auto makeBuf = [&](VkDeviceSize size)
    {
        Vulkan::BufferCreateInfo info{};
        info.size = size;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.domain = Vulkan::BufferDomain::CachedHost;
        return device.create_buffer(info);
    };
    for (const auto &t : targets)
    {
        if (!t->image)
            continue;
        const uint32_t w = t->image->get_width(), h = t->image->get_height();
        ThashBuf r{makeBuf(static_cast<VkDeviceSize>(w) * h * 4u), "", static_cast<VkDeviceSize>(w) * h * 4u};
        char b[64];
        std::snprintf(b, sizeof(b), "%u/%u/%x%s", t->fbp, t->fbw, t->psm, t->depth ? "d" : "");
        r.name = b;
        cmd->copy_image_to_buffer(*r.buf, *t->image, 0, {0, 0, 0}, {w, h, 1}, 0, 0,
                                  {static_cast<VkImageAspectFlags>(t->depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1});
        set.bufs.push_back(std::move(r));
    }
    {
        ThashBuf r{makeBuf(4u * 1024u * 1024u), "vram", 4u * 1024u * 1024u};
        std::vector<VkBufferCopy> copies(kPages);
        for (uint32_t pg = 0; pg < kPages; ++pg)
            copies[pg] = {static_cast<VkDeviceSize>(pageSlot[pg]) * 8192u, static_cast<VkDeviceSize>(pg) * 8192u, 8192u};
        cmd->copy_buffer(*r.buf, *vramGpu, copies.data(), copies.size());
        set.bufs.push_back(std::move(r));
    }
    if (scanoutImage) // the picture handed on for display
    {
        const uint32_t w = scanoutImage->get_width(), h = scanoutImage->get_height();
        ThashBuf r{makeBuf(static_cast<VkDeviceSize>(w) * h * 4u), "scanout", static_cast<VkDeviceSize>(w) * h * 4u};
        cmd->copy_image_to_buffer(*r.buf, *scanoutImage, 0, {0, 0, 0}, {w, h, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        set.bufs.push_back(std::move(r));
        gpuUse(scanoutImage.get(), GpuUse::TransferRead);
    }
    cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    // (the copies only read: later writes to the images and the pool wait for them through the next barrier there)
    for (const auto &t : targets)
        if (t->image)
            gpuUse(t->image.get(), GpuUse::TransferRead);
    gpuUse(vramGpu.get(), GpuUse::TransferRead);
    gpuSync();
    set.serial = submitCount;
    thashPending.push_back(std::move(set));
}

const Vulkan::Buffer &Renderer::warBuffer()
{
    if (!warBuf)
    {
        std::vector<uint32_t> zeros(16520 + 1024 * 16, 0u); // (16512 on: the pixel probe's records)
        if (const char *pr = std::getenv("PS2X_PC_PROBE"))
        {
            unsigned px = 0, py = 0;
            if (std::sscanf(pr, "%u,%u", &px, &py) == 2)
            {
                zeros[4140] = 1u;
                zeros[4141] = px;
                zeros[4142] = py;
                zeros[4145] = std::getenv("PS2X_PC_PROBE_DEST") ? 1u : 0u;
            }
        }
        Vulkan::BufferCreateInfo info{};
        info.size = zeros.size() * 4u;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.domain = Vulkan::BufferDomain::Host;
        warBuf = device.create_buffer(info, zeros.data());
    }
    return *warBuf;
}

void Renderer::warReport()
{
    if (!warDebug() || !warBuf)
        return;
    // The pixel probe (PS2X_PC_PROBE=x,y,firstScan,lastScan): the draws from the generation at the start of firstScan's
    // frame to the one at the end of lastScan's (wardbg[4143] start, [4144] span, checked in warProbe); the records
    // are printed two scanouts later (the GPU done with them: pcVsync waits for it).
    if (const char *pr = std::getenv("PS2X_PC_PROBE"))
    {
        unsigned px = 0, py = 0;
        unsigned long long a = 0, b = 0;
        if (std::sscanf(pr, "%u,%u,%llu,%llu", &px, &py, &a, &b) == 4)
        {
            auto *pd = static_cast<uint32_t *>(device.map_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_READ_BIT | Vulkan::MEMORY_ACCESS_WRITE_BIT));
            // PS2X_PC_PROBE_EVERY=<n>: the same window again every n scanouts (gs_compare --repeat over a dump of n
            // vsyncs; the window must end at least two scanouts before the next starts)
            static const unsigned long long s_every = []() { const char *v = std::getenv("PS2X_PC_PROBE_EVERY"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
            const unsigned long long sc = s_every > 1u && thashScan + 1u >= a ? a + (thashScan + 1u - a) % s_every - 1u : thashScan;
            if (sc + 1u == a)
            {
                pd[4143] = warGen & 0xFFFFFu;
                pd[4144] = 0x7FFFFu;
                if (s_every > 1u)
                    pd[16512] = 0u;
            }
            else if (sc == b)
                pd[4144] = (warGen - pd[4143]) & 0xFFFFFu;
            else if (sc == b + 2u)
            {
                const uint32_t n = std::min<uint32_t>(pd[16512], 1024u);
                std::fprintf(stderr, "[probe] %u records (scan %llu)\n", pd[16512], static_cast<unsigned long long>(thashScan));
                for (uint32_t i = 0; i < n; ++i)
                {
                    const uint32_t *r = pd + 16520 + i * 16;
                    std::fprintf(stderr, "[probe] gen %u clut %08x tc %u tm %x ct %08x c %08x stq %08x %08x %08x z %08x col %08x bary %08x %08x tex %08x at %08x ti %08x\n",
                                 r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]);
                }
            }
            device.unmap_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_READ_BIT | Vulkan::MEMORY_ACCESS_WRITE_BIT);
        }
    }
    const auto *d = static_cast<const uint32_t *>(device.map_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_READ_BIT));
    uint32_t v[20], first[6];
    std::memcpy(v, d + 4096, sizeof(v));
    std::memcpy(first, d + 4120, sizeof(first));
    device.unmap_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_READ_BIT);
    if (std::memcmp(v, warLast, sizeof(v)) != 0)
    {
        std::string modes;
        for (int m = 0; m < 16; ++m)
            if (v[4 + m] != warLast[4 + m])
                modes += " m" + std::to_string(m) + "+" + std::to_string(v[4 + m] - warLast[4 + m]);
        std::fprintf(stderr, "[wardbg] scan %llu pool/gpu %u (+%u) pool/host %u (+%u) clut/gpu %u (+%u) clut/host %u (+%u) gen %u;%s\n",
                     static_cast<unsigned long long>(thashScan), v[0], v[0] - warLast[0], v[1], v[1] - warLast[1], v[2],
                     v[2] - warLast[2], v[3], v[3] - warLast[3], warGen, modes.c_str());
        if (first[0])
        {
            std::fprintf(stderr, "[wardbg]   first: draw gen %u mark %08x index %u pixel %u,%u tbp %u psm %x (fbp of the draw unknown)\n", first[1], first[2], first[3],
                         first[4] & 0xFFFFu, first[4] >> 16, first[5] & 0xFFFFu, first[5] >> 16);
            auto *w = static_cast<uint32_t *>(device.map_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_WRITE_BIT));
            w[4120] = 0;
            device.unmap_host_buffer(*warBuf, Vulkan::MEMORY_ACCESS_WRITE_BIT);
        }
    }
    std::memcpy(warLast, v, sizeof(v));
}

void Renderer::rhashAfterBatch(const DrawKey &key, const DrawState &ds)
{
    static const std::array<int, 5> s_r = []()
    {
        std::array<int, 5> r{-1, 0, 0, 0, 0};
        if (const char *v = std::getenv("PS2X_PC_REGION_HASH"))
            std::sscanf(v, "%d,%d,%d,%d,%d", &r[0], &r[1], &r[2], &r[3], &r[4]);
        return r;
    }();
    const auto range = thashRange();
    if (s_r[0] < 0 || !range.second || thashScan + 1u < range.first || thashScan + 1u > range.second)
        return;
    if (key.color->fbp != static_cast<uint32_t>(s_r[0]))
        return;
    static const int s_only = []() { const char *v = std::getenv("PS2X_PC_REGION_ONLY"); return v ? std::atoi(v) : 0; }();
    if ((s_only == 1 && ds.blend) || (s_only == 2 && !ds.blend)) // (debug: 1 only unblended batches, 2 only blended)
        return;
    const int bx0 = batchBox[0] + key.dx, by0 = batchBox[1] + key.dy, bx1 = batchBox[2] + key.dx, by1 = batchBox[3] + key.dy;
    if (bx1 <= s_r[1] || bx0 >= s_r[3] || by1 <= s_r[2] || by0 >= s_r[4])
        return;
    const int S = static_cast<int>(scale);
    const uint32_t w = static_cast<uint32_t>((s_r[3] - s_r[1]) * S), h = static_cast<uint32_t>((s_r[4] - s_r[2]) * S);
    // PS2X_PC_REGION_PICK=<first>,<last>[,<mode>]: only those batches (numbered as in the [thash] lines); mode 1: a
    // pass end and a full barrier after them instead of the hash (which batch's sync takes the race away).
    static const std::array<int, 3> s_pick = []()
    {
        std::array<int, 3> r{0, 1 << 30, 0};
        if (const char *v = std::getenv("PS2X_PC_REGION_PICK"))
            std::sscanf(v, "%d,%d,%d", &r[0], &r[1], &r[2]);
        return r;
    }();
    const int bIndex = static_cast<int>(rhashBatch);
    if (bIndex < s_pick[0] || bIndex > s_pick[1])
    {
        ++rhashBatch;
        return;
    }
    if (s_pick[2] == 1)
    {
        ++rhashBatch;
        endPass("pass end: region cure (debug)");
        gpuFullBarrier();
        return;
    }
    endPass("pass end: region hash (debug)");
    ensureCmd();
    Vulkan::BufferCreateInfo info{};
    info.size = static_cast<VkDeviceSize>(w) * h * 4u;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    ThashSet set;
    set.scan = thashScan + 1u;
    char b[160];
    std::snprintf(b, sizeof(b), "b%u:tex%d/%d/%x%s:blend%d:out%d:dest%d:z%d/%d:mask%x", rhashBatch++, ds.push.tex0[0], ds.push.tex0[1],
                  ds.push.tex0[2], ds.texture ? "i" : "v", ds.blend ? 1 : 0, ds.outMode, ds.push.dest[0], ds.depthTest ? 1 : 0, ds.depthWrite ? 1 : 0, ds.writeMask);
    ThashBuf r{device.create_buffer(info), b, info.size};
    gpuUse(key.color->image.get(), GpuUse::TransferRead);
    gpuSync();
    cmd->copy_image_to_buffer(*r.buf, *key.color->image, 0, {s_r[1] * S, s_r[2] * S, 0}, {w, h, 1}, 0, 0,
                              {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    set.bufs.push_back(std::move(r));
    set.serial = submitCount;
    thashPending.push_back(std::move(set));
}

void Renderer::thashDumpMaybe(uint64_t scan, const ThashBuf &r, const uint8_t *d, uint32_t hsh)
{
    if (!thashRefLoaded)
    {
        thashRefLoaded = true;
        if (const char *path = std::getenv("PS2X_PC_TARGET_REF"))
            if (FILE *f = std::fopen(path, "rb"))
            {
                char line[8192];
                while (std::fgets(line, sizeof(line), f))
                {
                    unsigned long long sc = 0;
                    int n = 0;
                    if (std::sscanf(line, "[thash] scan %llu%n", &sc, &n) != 1)
                        continue;
                    const char *c = line + n;
                    while (*c == ' ')
                    {
                        ++c;
                        const char *e = std::strchr(c, '=');
                        if (!e)
                            break;
                        std::string name(c, e);
                        const uint32_t v = static_cast<uint32_t>(std::strtoul(e + 1, nullptr, 16));
                        thashRef[{sc, name}] = v;
                        c = e + 1;
                        while (*c && *c != ' ' && *c != '\n' && *c != '\r')
                            ++c;
                    }
                }
                std::fclose(f);
            }
    }
    static const std::pair<uint64_t, uint64_t> s_dump = []()
    {
        unsigned long long a = 0, b = 0;
        if (const char *v = std::getenv("PS2X_PC_TARGET_DUMP"))
            std::sscanf(v, "%llu,%llu", &a, &b);
        return std::pair<uint64_t, uint64_t>{a, b};
    }();
    static const std::string s_dumpName = []()
    {
        const char *v = std::getenv("PS2X_PC_TARGET_DUMP_NAME");
        return std::string(v ? v : "224/");
    }();
    bool dump = scan >= s_dump.first && scan <= s_dump.second && r.name.rfind(s_dumpName, 0) == 0;
    if (!dump && !thashRef.empty() && thashDumps < 8u)
    {
        const auto it = thashRef.find({scan, r.name});
        dump = it != thashRef.end() && it->second != hsh;
        if (dump)
            ++thashDumps;
    }
    if (!dump)
        return;
    std::string fn = "tdump_" + std::to_string(scan) + "_" + r.name + ".bin";
    for (char &ch : fn)
        if (ch == '/' || ch == ':')
            ch = '_';
    if (FILE *f = std::fopen(fn.c_str(), "wb"))
    {
        std::fwrite(d, 1, static_cast<size_t>(r.size), f);
        std::fclose(f);
    }
}

void Renderer::thashPoll()
{
    while (!thashPending.empty() && thashDone(thashPending.front().serial))
    {
        ThashSet set = std::move(thashPending.front());
        thashPending.pop_front();
        std::string line = "[thash] scan " + std::to_string(set.scan);
        for (const ThashBuf &r : set.bufs)
        {
            const auto *d = static_cast<const uint8_t *>(device.map_host_buffer(*r.buf, Vulkan::MEMORY_ACCESS_READ_BIT));
            uint64_t hsh = 1469598103934665603ull;
            for (VkDeviceSize i = 0; i + 8u <= r.size; i += 8u)
            {
                uint64_t w8;
                std::memcpy(&w8, d + i, 8);
                hsh = (hsh ^ w8) * 1099511628211ull;
            }
            thashDumpMaybe(set.scan, r, d, static_cast<uint32_t>((hsh ^ (hsh >> 32)) & 0xFFFFFFFFull));
            device.unmap_host_buffer(*r.buf, Vulkan::MEMORY_ACCESS_READ_BIT);
            char b[256];
            std::snprintf(b, sizeof(b), " %s=%08llx", r.name.c_str(), static_cast<unsigned long long>((hsh ^ (hsh >> 32)) & 0xFFFFFFFFull)); // (folded: the low half of the hash alone misses every odd pixel)
            line += b;
            if (r.size <= 64u && std::getenv("PS2X_PC_REGION_PRINT")) // (debug: the region's words themselves)
            {
                const auto *d2 = static_cast<const uint32_t *>(device.map_host_buffer(*r.buf, Vulkan::MEMORY_ACCESS_READ_BIT));
                line += "[";
                for (VkDeviceSize i = 0; i < r.size / 4u; ++i)
                {
                    std::snprintf(b, sizeof(b), "%s%08x", i ? "," : "", d2[i]);
                    line += b;
                }
                line += "]";
                device.unmap_host_buffer(*r.buf, Vulkan::MEMORY_ACCESS_READ_BIT);
            }
        }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
}
} // namespace ps2x::pc_renderer
