// [legendia] GSParallelBackend::Impl: the Vulkan pipeline cache and the PC renderer's pipeline states on disk (loaded
// at start, saved when grown and at exit). Taken out of the struct in gs_parallel_backend.cpp; the bodies are unchanged.
#include "gs_parallel_impl.h"

void GSParallelBackend::Impl::loadPipelineCache()
{
    const char *e = std::getenv("PS2X_PIPELINE_CACHE");
    if (e && e[0] == '0' && e[1] == 0)
        return;
    std::error_code ec;
    pipelineCachePath = e ? std::filesystem::path(e) : std::filesystem::current_path(ec) / "cache" / "pipeline_cache.bin";
    auto readFile = [](const std::filesystem::path &path)
    {
        std::vector<uint8_t> d;
        std::ifstream in(path, std::ios::binary);
        if (in)
            d.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        return d;
    };
    std::vector<uint8_t> data = readFile(pipelineCachePath);
    const std::vector<uint8_t> seed = readFile(pipelineCachePath.parent_path() / "pipeline_seed.bin");
    if (!seed.empty())
    {
        // Both into Vulkan pipeline caches, merged; a blob from another driver or GPU makes an empty cache. Granite's
        // file is the device's pipeline cache UUID, a hash of the data, then the Vulkan data (Device::
        // get_pipeline_cache_data).
        const VolkDeviceTable &t = device->get_device_table();
        const VkDevice vkDevice = device->get_device();
        const uint8_t *uuid = device->get_gpu_properties().pipelineCacheUUID;
        constexpr size_t kHead = VK_UUID_SIZE + sizeof(Util::Hash);
        auto make = [&](const std::vector<uint8_t> &d)
        {
            VkPipelineCacheCreateInfo info = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (d.size() > kHead && std::memcmp(d.data(), uuid, VK_UUID_SIZE) == 0)
            {
                info.initialDataSize = d.size() - kHead;
                info.pInitialData = d.data() + kHead;
            }
            VkPipelineCache c = VK_NULL_HANDLE;
            if (t.vkCreatePipelineCache(vkDevice, &info, nullptr, &c) != VK_SUCCESS)
            {
                info.initialDataSize = 0;
                info.pInitialData = nullptr;
                t.vkCreatePipelineCache(vkDevice, &info, nullptr, &c);
            }
            return c;
        };
        VkPipelineCache mine = make(data), seeded = make(seed);
        if (mine != VK_NULL_HANDLE && seeded != VK_NULL_HANDLE && t.vkMergePipelineCaches(vkDevice, mine, 1, &seeded) == VK_SUCCESS)
        {
            size_t size = 0;
            if (t.vkGetPipelineCacheData(vkDevice, mine, &size, nullptr) == VK_SUCCESS && size)
            {
                std::vector<uint8_t> merged(kHead + size);
                if (t.vkGetPipelineCacheData(vkDevice, mine, &size, merged.data() + kHead) == VK_SUCCESS)
                {
                    merged.resize(kHead + size);
                    std::memcpy(merged.data(), uuid, VK_UUID_SIZE);
                    Util::Hasher h;
                    h.data(merged.data() + kHead, size);
                    const Util::Hash hash = h.get();
                    std::memcpy(merged.data() + VK_UUID_SIZE, &hash, sizeof(hash));
                    data.swap(merged);
                }
            }
        }
        if (mine != VK_NULL_HANDLE)
            t.vkDestroyPipelineCache(vkDevice, mine, nullptr);
        if (seeded != VK_NULL_HANDLE)
            t.vkDestroyPipelineCache(vkDevice, seeded, nullptr);
    }
    bool ok = device->init_pipeline_cache(data.empty() ? nullptr : data.data(), data.size());
    if (!ok && !data.empty())
        ok = device->init_pipeline_cache(nullptr, 0); // a cache from another driver or GPU: start over
    if (!ok)
    {
        pipelineCachePath.clear();
        return;
    }
    pipelineCacheSaved = seed.empty() ? device->get_pipeline_cache_size() : 0; // merged: saved at the next check
    std::fprintf(stderr, "[gs parallel] pipeline cache %s: %zu bytes (seed %zu)\n", pipelineCachePath.string().c_str(), data.size(), seed.size());
}

// [legendia] The PC renderer's pipeline states (GSPcBackend::WarmPipelines): pipeline_states.txt next to the cache,
// one state per line (hex), the ones this machine's sessions have used, plus pipeline_states_seed.txt (collected by
// replaying recordings, put there when the play folder is updated). At start every listed state's pipeline is
// compiled in the background; the cache only makes a compile fast, the list makes it happen before the game needs it.
void GSParallelBackend::Impl::loadPipelineStates()
{
#if PS2X_HAS_PC_RENDERER
    if (!pcBackend)
        return;
    if (pipelineCachePath.empty())
        return pcBackend->WarmPipelines({}); // (the pipelines every session needs, before the first frame)
    std::vector<uint64_t> states; // (bits 32-63: a draw variant of the state, GSPcBackend::WarmPipelines)
    for (const char *name : {"pipeline_states.txt", "pipeline_states_seed.txt"})
    {
        std::ifstream in(pipelineCachePath.parent_path() / name);
        std::string line;
        while (std::getline(in, line))
        {
            char *end = nullptr;
            const unsigned long long v = std::strtoull(line.c_str(), &end, 16);
            if (end != line.c_str())
                states.push_back(static_cast<uint64_t>(v));
        }
    }
    pcBackend->WarmPipelines(states);
    // [legendia] The target image sizes (GSPcBackend::SetTargetImageList), one "%llx" entry per line: this machine's
    // sessions' (target_images.txt) and the recordings' (target_images_seed.txt, put there when the play folder is
    // updated, scripts/play/warm_cache.sh), so even the first scene change after an update allocates none.
    std::vector<uint64_t> images;
    for (const char *name : {"target_images.txt", "target_images_seed.txt"})
    {
        std::ifstream in(pipelineCachePath.parent_path() / name);
        std::string line;
        while (std::getline(in, line))
        {
            char *end = nullptr;
            const unsigned long long v = std::strtoull(line.c_str(), &end, 16);
            if (end != line.c_str())
                images.push_back(static_cast<uint64_t>(v));
        }
    }
    pcBackend->SetTargetImageList(images);
#endif
}

void GSParallelBackend::Impl::saveTargetImages()
{
#if PS2X_HAS_PC_RENDERER
    if (pipelineCachePath.empty() || !pcBackend || !pcBackend->TargetImagesChanged())
        return;
    const std::vector<uint64_t> images = pcBackend->UsedTargetImages();
    std::error_code ec;
    std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
    const std::filesystem::path path = pipelineCachePath.parent_path() / "target_images.txt", tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
            return;
        char buf[24];
        for (uint64_t v : images)
        {
            std::snprintf(buf, sizeof(buf), "%llx", static_cast<unsigned long long>(v));
            out << buf << '\n';
        }
        if (!out)
            return;
    }
    std::filesystem::rename(tmp, path, ec);
#endif
}

void GSParallelBackend::Impl::savePipelineStates()
{
#if PS2X_HAS_PC_RENDERER
    if (pipelineCachePath.empty() || !pcBackend || !pcBackend->PipelineStatesChanged())
        return;
    const std::vector<uint64_t> states = pcBackend->UsedPipelineStates();
    std::error_code ec;
    std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
    const std::filesystem::path path = pipelineCachePath.parent_path() / "pipeline_states.txt", tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
            return;
        char buf[24];
        for (uint64_t v : states)
        {
            std::snprintf(buf, sizeof(buf), "%08llx\n", static_cast<unsigned long long>(v));
            out << buf;
        }
        if (!out)
            return;
    }
    std::filesystem::rename(tmp, path, ec);
#endif
}

void GSParallelBackend::Impl::savePipelineCache(bool force)
{
    if (pipelineCachePath.empty() || !device)
        return;
    if (!force && ++pipelineCacheVsyncs % 600u != 0u)
        return;
#if PS2X_HAS_PC_RENDERER
    if (force && pcBackend)
        pcBackend->FinishPipelineWarm(); // its pipelines go into the cache saved now
#endif
    savePipelineStates();
    saveTargetImages();
    if (force)
    {
        if (pipelineSaveThread.joinable())
            pipelineSaveThread.join();
        writePipelineCache();
        return;
    }
    if (pipelineSaveBusy.load(std::memory_order_acquire))
        return;
    if (pipelineSaveThread.joinable())
        pipelineSaveThread.join(); // (finished)
    pipelineSaveBusy.store(true, std::memory_order_relaxed);
    pipelineSaveThread = std::thread([this]()
                                     {
                                         writePipelineCache();
                                         pipelineSaveBusy.store(false, std::memory_order_release);
                                     });
}

void GSParallelBackend::Impl::writePipelineCache() // (the save thread, or the worker at exit)
{
#if PS2X_HAS_PC_RENDERER
    if (pcBackend)
        pcBackend->MergeVariantPipelines();
#endif
    const size_t size = device->get_pipeline_cache_size();
    if (size == 0 || size == pipelineCacheSaved)
        return;
    std::vector<uint8_t> data(size);
    if (!device->get_pipeline_cache_data(data.data(), size))
        return;
    std::error_code ec;
    std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
    const std::filesystem::path tmp = pipelineCachePath.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            return;
        out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(size));
        if (!out)
            return;
    }
    std::filesystem::rename(tmp, pipelineCachePath, ec);
    if (!ec)
        pipelineCacheSaved = size;
}
