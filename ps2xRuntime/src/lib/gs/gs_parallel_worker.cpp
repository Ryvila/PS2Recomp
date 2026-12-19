// [legendia] GSParallelBackend::Impl: the threads. The worker's loop (the queue's commands, a vsync, the picture
// published), the decode thread's loop, the shadow GS's loop, the PC renderer set up and its vsync. Taken out of the
// struct in gs_parallel_backend.cpp; the bodies are unchanged.
#include "gs_parallel_impl.h"

void GSParallelBackend::Impl::shadowLoop()
{
    Util::register_thread_index(1u);
    GsBytes work;
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(sh.mutex);
            sh.wake.wait(lock, [&]() { return !sh.queue.empty() || sh.stop; });
            if (sh.stop)
                break;
            work.swap(sh.queue);
            sh.queue.clear();
        }
        auto t0 = std::chrono::steady_clock::now();
        for (size_t at = 0; at < work.size();)
        {
            const auto type = static_cast<CommandType>(work[at]);
            uint32_t size;
            std::memcpy(&size, work.data() + at + 1u, sizeof(size));
            const uint8_t *payload = work.data() + at + 5u;
            at += 5u + size;
            if (type == CommandType::TransferShadow)
                shadow->gif_transfer(2u, payload, size);
            else if (type == CommandType::VSync)
            {
                auto &priv = shadow->get_priv_register_state();
                std::memcpy(&priv, payload, sizeof(priv));
                shadow->flush();
                ParallelGS::ScanoutResult result = shadow->vsync(makeVsyncInfo(payload[sizeof(priv)]));
                shadowBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0).count()));
                std::unique_lock<std::mutex> lock(sh.mutex);
                sh.result = result;
                const uint64_t mine = ++sh.vsyncsDone;
                sh.sync.notify_all();
                sh.sync.wait(lock, [&]() { return sh.released >= mine || sh.stop; });
                if (sh.stop)
                    return;
                t0 = std::chrono::steady_clock::now();
            }
        }
        shadowBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - t0).count()));
        work.clear();
    }
}

void GSParallelBackend::Impl::decodeLoop()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia GS decode");
        extern void legendiaGsInnerFrontendThread();
        legendiaGsInnerFrontendThread();
    }
    GsBytes work, calls;
    std::vector<std::function<void()>> workTasks;
    pcRecording->out = &calls;
    auto flushCalls = [&]()
    {
        if (!calls.empty())
            rputBuf(calls); // (calls is an empty buffer again after it)
    };
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(mutex);
            workerSleeping = true;
            wake.wait(lock, [&]() { return !queue.empty() || stop; });
            workerSleeping = false;
            if (stop && queue.empty())
                break;
            work.swap(queue);
            queue.clear();
            workTasks.swap(tasks);
            tasks.clear();
        }
        drained.notify_all();
        const auto busyStart = std::chrono::steady_clock::now();
        for (size_t at = 0; at < work.size();)
        {
            const auto type = static_cast<CommandType>(work[at]);
            uint32_t size;
            std::memcpy(&size, work.data() + at + 1u, sizeof(size));
            const uint8_t *payload = work.data() + at + 5u;
            at += 5u + size;
            if (type == CommandType::Model)
            {
                pcgs->processModelPacket(payload, size);
                decodePackets.fetch_add(1u, std::memory_order_relaxed);
                decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + size, std::memory_order_relaxed);
                if (calls.size() >= kWakeBytes)
                    flushCalls();
            }
            else if (type == CommandType::TransferKept)
            {
                GsKeptPacket *k;
                std::memcpy(&k, payload, sizeof(k));
                {
                    const GsKeptScope scope(k);
                    pcgs->processGIFPacket(k->data.get(), k->size);
                }
                decodePackets.fetch_add(1u, std::memory_order_relaxed);
                decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + k->size, std::memory_order_relaxed);
                k->release();
                if (calls.size() >= kWakeBytes)
                    flushCalls();
            }
            else if (type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow)
            {
                pcgs->processGIFPacket(payload, size);
                decodePackets.fetch_add(1u, std::memory_order_relaxed);
                decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + size, std::memory_order_relaxed);
                // Hand over in pieces, so the worker starts while the decode thread goes on.
                if (calls.size() >= kWakeBytes)
                    flushCalls();
            }
            else
            {
                flushCalls();
                if (type == CommandType::VSync)
                    rput(type, payload, size);
                else
                {
                    uint32_t index;
                    std::memcpy(&index, payload, sizeof(index));
                    rput(type, nullptr, 0u, &workTasks[index]);
                }
            }
        }
        flushCalls();
        workTasks.clear();
        work.clear();
        decodeBusy.store(decodeBusy.load(std::memory_order_relaxed) +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - busyStart).count(),
                         std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lock(rmutex);
        rstop = true;
    }
    rwake.notify_all();
    rdrained.notify_all();
}

bool GSParallelBackend::Impl::initPc()
{
#if PS2X_HAS_PC_RENDERER
    // This thread's GS frontend is the renderer's, not the game's (no raw forwarding, no GS dump).
    extern void legendiaGsInnerFrontendThread();
    legendiaGsInnerFrontendThread();
    pcVram.assign(kVramBytes, 0u);
    pcPriv = std::make_unique<GSRegisters>();
    pcgs = std::make_unique<GS>();
    pcOwned = std::make_unique<GSPcBackend>(*device);
    {
        // [legendia] PS2X_PC_MODEL (the GPU model path, gs/pc/model/model_draw.h): 1 turns on every variant the
        // renderer draws from the mesh. The renderer's mesh pool is
        // new: the VU1 side's slot table starts again.
        extern std::atomic<uint32_t> g_legendiaModelPath, g_legendiaModelPoolGen;
        constexpr uint32_t kDrawn = (1u << ps2x::model::kUnlit) | (1u << ps2x::model::kSkinnedLight) | (1u << ps2x::model::kLight) |
                                    (1u << ps2x::model::kSkinnedLit) | (1u << ps2x::model::kLit) | (1u << ps2x::model::kFull) | (1u << ps2x::model::kFullSkinned);
        uint32_t mask = 0u;
        if (const char *v = std::getenv("PS2X_PC_MODEL"))
            mask = std::atoi(v) != 0 ? kDrawn : 0u;
        if (const char *v = std::getenv("PS2X_PC_MODEL_VARIANTS")) // (debug: only these, a bit per model::Variant)
            mask &= static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
        g_legendiaModelPoolGen.fetch_add(1u, std::memory_order_relaxed);
        g_legendiaModelPath.store(mask, std::memory_order_relaxed);
    }
    pcOwned->SetLoaderThreadIndex(1u);
    pcBackend = pcOwned.get();
    pcRaster = pcBackend;
    auto recording = std::make_unique<RecordingBackend>(*pcBackend);
    pcRecording = recording.get();
    pcgs->setRasterBackend(std::move(recording));
    pcgs->init(pcVram.data(), kVramBytes, pcPriv.get());
    // Its debug history (the debug panel's list of GS events) is never shown: recording it cost ~ms per frame.
    pcgs->setDebugHistoryPaused(true);
    std::fprintf(stderr, "[gs] the PC renderer on %s\n", device->get_gpu_properties().deviceName);
    loadPipelineStates();
    return true;
#else
    std::fprintf(stderr, "[gs] the PC renderer is not built in (no glslang at build time)\n");
    return false;
#endif
}

void GSParallelBackend::Impl::pcVsync(const uint8_t *payload)
{
    setFrameIsMovie(payload[1024u * sizeof(uint64_t) + 10u] != 0u);
#if PS2X_HAS_PC_RENDERER
    uint64_t regs[24];
    std::memcpy(regs, payload, sizeof(regs));
    // PMODE, DISPFB1, DISPLAY1, DISPFB2, DISPLAY2 (GS privileged registers at 0x12000000 + 8 * index).
    // PS2X_GS_PARALLEL_LOG=1: the worker's load and the EE's waits every 300 vblanks.
    static const bool s_log = std::getenv("PS2X_GS_PARALLEL_LOG") != nullptr;
    // [legendia] Always: a pipeline compiled where a draw or dispatch needed it (the caller waited for the driver).
    // With the fixed-function state dynamic none should come after the start (gs/pc/core/pipeline_state.h).
    if (stats.vsyncs % 60u == 0u)
    {
        static uint64_t s_seenCount = 0, s_seenNs = 0;
        uint64_t n = 0, ns = 0;
        Vulkan::CommandBuffer::get_inline_compile_stats(n, ns);
        if (n != s_seenCount)
            std::fprintf(stderr, "[gs pc] vsync %llu: %llu pipelines compiled where drawn, %.1f ms (in all %llu, %.1f ms)\n",
                         static_cast<unsigned long long>(stats.vsyncs), static_cast<unsigned long long>(n - s_seenCount), (ns - s_seenNs) / 1e6,
                         static_cast<unsigned long long>(n), ns / 1e6);
        s_seenCount = n;
        s_seenNs = ns;
    }
    if (s_log && stats.vsyncs % 300u == 0u && stats.vsyncs)
    {
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - stats.since).count();
        // [legendia] The decode thread's load and the GIF bytes it decoded (it takes the packets, see decodeLoop).
        const double decBusy = decodeBusy.exchange(0.0), decBytes = decodeBytes.exchange(0.0);
        std::fprintf(stderr, "[gs pc] vsync %llu: worker busy %.0f%%, decode busy %.0f%%, %.1f MB/s GIF, EE waited for vsyncs %.0f ms, queue full %.0f ms; "
                             "scanout %.0f ms, sync %.0f ms, present %.0f ms\n",
                     static_cast<unsigned long long>(stats.vsyncs), secs > 0 ? 100.0 * stats.busy / secs : 0.0,
                     secs > 0 ? 100.0 * decBusy / secs : 0.0, secs > 0 ? decBytes / secs / 1e6 : 0.0, vsyncWaitNs.exchange(0) / 1e6,
                     fullWaitNs.exchange(0) / 1e6, pcTime[0] * 1e3, pcTime[1] * 1e3, pcTime[2] * 1e3);
        pcTime[0] = pcTime[1] = pcTime[2] = 0.0;
        static const bool s_stats = std::getenv("PS2X_PC_STATS_LOG") != nullptr; // the PC renderer's counters too
        if (s_stats)
            std::fprintf(stderr, "[gs pc] stats: %s\n", pcBackend->TakeStats().c_str());
        // PS2X_PC_GPU_TIME too: the renderer's GPU time per kind of work since the last line (gpuSection), per vsync.
        static const bool s_gpu = std::getenv("PS2X_PC_GPU_TIME") != nullptr || std::getenv("PS2X_PC_GPU_FRAME") != nullptr || std::getenv("PS2X_PC_GPU_BUSY") != nullptr;
        if (s_gpu)
        {
            double total = 0.0;
            device->timestamp_log([&total](const std::string &tag, const Vulkan::TimestampIntervalReport &r)
                                  {
                                      total += r.time_per_frame_context;
                                      std::fprintf(stderr, "[gs pc] gpu %-28s %7.3f ms per vsync (%.3f intervals)\n", tag.c_str(), r.time_per_frame_context * 1e3, r.accumulations_per_frame_context);
                                  });
            std::fprintf(stderr, "[gs pc] gpu total %.3f ms per vsync\n", total * 1e3);
            device->timestamp_log_reset();
        }
        stats.busy = 0;
        stats.bytes = 0;
        stats.since = now;
    }
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    Vulkan::ImageHandle image = pcBackend->Scanout(regs[0], regs[14], regs[16], regs[18], regs[20]);
    const auto t1 = Clock::now();
    // Granite's next_frame_context (also in the swapchain's begin_frame) waits for every requested command buffer:
    // the renderer's recording goes in first, also when nothing is displayed.
    pcBackend->Sync(GSSyncReason::Finish);
    const auto t2 = Clock::now();
    pcTime[0] += std::chrono::duration<double>(t1 - t0).count();
    pcTime[1] += std::chrono::duration<double>(t2 - t1).count();
    struct PresentTime
    {
        double &acc;
        Clock::time_point t;
        ~PresentTime() { acc += std::chrono::duration<double>(Clock::now() - t).count(); }
    } presentTime_{pcTime[2], t2};
    ++stats.vsyncs;
    if (!image)
    {
        if (!wsi)
            device->next_frame_context();
        return;
    }
    if (wsi)
        present(*image);
    else
        device->next_frame_context();
    if (readbackFrames)
        publishFrame(*image, false);
#else
    (void)payload;
#endif
}

void GSParallelBackend::Impl::vsync(const uint8_t *payload)
{
    savePipelineCache(false);
    if (pcMode)
    {
        pcVsync(payload);
        return;
    }
    auto &priv = iface->get_priv_register_state();
    std::memcpy(&priv, payload, sizeof(priv));
    const uint8_t field = payload[sizeof(priv)];
    const bool showShadow = payload[sizeof(priv) + 1u] != 0u && shadow;
    setFrameIsMovie(payload[sizeof(priv) + 10u] != 0u);

    const ParallelGS::VSyncInfo info = makeVsyncInfo(field);
    iface->flush();
    ParallelGS::ScanoutResult result = iface->vsync(info);
    // [legendia] The shadow thread's scanout of this vsync; it waits (no open command buffer) until released at
    // the end of this function, after the present and the frame context advance.
    struct Release
    {
        Impl *self;
        ~Release()
        {
            if (!self->shadow)
                return;
            {
                std::lock_guard<std::mutex> lock(self->sh.mutex);
                self->sh.released = self->mainVsyncs;
            }
            self->sh.sync.notify_all();
        }
    } release{this};
    if (shadow)
    {
        ++mainVsyncs;
        const auto w0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(sh.mutex);
        sh.sync.wait(lock, [&]() { return sh.vsyncsDone >= mainVsyncs || sh.stop; });
        mainWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count()));
        if (showShadow)
            result = sh.result;
    }
    // With manual frame contexts (two instances), advance now unless the swapchain's begin_frame does it below.
    if (shadow && (!wsi || !result.image))
        device->next_frame_context();
    ++stats.vsyncs;
    {
        // [legendia] paraLLEl-GS's own work since the last vsync (PS2X_GS_PARALLEL_LOG prints the sum).
        const ParallelGS::FlushStats f = iface->consume_flush_stats();
        flushTotals.num_primitives += f.num_primitives;
        flushTotals.num_render_passes += f.num_render_passes;
        flushTotals.num_palette_updates += f.num_palette_updates;
        flushTotals.num_copies += f.num_copies;
        flushTotals.num_copy_barriers += f.num_copy_barriers;
    }
    // PS2X_GS_PARALLEL_LOG=1: worker load every 300 vblanks.
    static const bool s_log = std::getenv("PS2X_GS_PARALLEL_LOG") != nullptr;
    if (s_log && (stats.vsyncs % 300u) == 0u)
    {
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - stats.since).count();
        std::fprintf(stderr, "[gs parallel] vsync %llu: scanout %ux%u, since last report %llu packets %.1f MB, %.1f vsync/s, busy %.0f%%\n",
                     static_cast<unsigned long long>(stats.vsyncs), result.image ? result.image->get_width() : 0u,
                     result.image ? result.image->get_height() : 0u, static_cast<unsigned long long>(stats.packets),
                     stats.bytes / 1e6, stats.reportVsyncs / std::max(secs, 1e-9), 100.0 * stats.busy / std::max(secs, 1e-9));
        {
            std::fprintf(stderr, "[gs parallel]   EE blocked: sync %llu calls %.1f ms, queue full %llu waits %.1f ms;",
                         static_cast<unsigned long long>(syncCalls.exchange(0u)), syncNs.exchange(0u) / 1e6,
                         static_cast<unsigned long long>(fullWaits.exchange(0u)), fullWaitNs.exchange(0u) / 1e6);
            std::lock_guard<std::mutex> l(syncSiteMutex);
            for (const auto &[line, e] : syncSites)
                std::fprintf(stderr, " line %u: %llu/%.1f ms", line, static_cast<unsigned long long>(e.first), e.second / 1e6);
            std::fputc('\n', stderr);
            syncSites.clear();
        }
        {
            extern std::atomic<int64_t> g_legendiaFeedLagNs;
            extern std::atomic<uint64_t> g_legendiaFeedLagCount;
            const uint64_t fc = g_legendiaFeedLagCount.exchange(0u);
            std::fprintf(stderr, "[gs parallel]   latency: EE vblank -> feed %.1f ms, feed -> presented %.1f ms (mean); waited for the picture %.1f ms\n",
                         fc ? g_legendiaFeedLagNs.exchange(0) / 1e6 / static_cast<double>(fc) : 0.0,
                         latencyCount ? latencyNs / 1e6 / static_cast<double>(latencyCount) : 0.0, vsyncWaitNs.exchange(0u) / 1e6);
            latencyNs = 0;
            latencyCount = 0;
        }
        if (shadow)
            std::fprintf(stderr, "[gs parallel]   shadow GS thread busy %.0f%%, real GS waited for it %.1f ms\n",
                         100.0 * shadowBusyNs.exchange(0u) / 1e9 / std::max(secs, 1e-9), mainWaitNs.exchange(0u) / 1e6);
        std::fprintf(stderr, "[gs parallel]   work: %u primitives, %u render passes, %u palette updates, %u copies, %u copy barriers\n",
                     flushTotals.num_primitives, flushTotals.num_render_passes, flushTotals.num_palette_updates,
                     flushTotals.num_copies, flushTotals.num_copy_barriers);
        flushTotals = {};
        stats.packets = 0;
        stats.bytes = 0;
        stats.busy = 0;
        stats.reportVsyncs = 0;
        stats.since = now;
    }
    ++stats.reportVsyncs;
    if (!result.image)
        return;
    if (wsi)
        present(*result.image);
    {
        int64_t queuedNs;
        std::memcpy(&queuedNs, payload + sizeof(priv) + 2u, sizeof(queuedNs));
        latencyNs += std::chrono::steady_clock::now().time_since_epoch().count() - queuedNs;
        ++latencyCount;
    }
    if (readbackFrames)
        publishFrame(*result.image, showShadow);
}

// The CPU copy of a presented picture (Present, screenshots, PS2X_SCANOUT_DUMP).
void GSParallelBackend::Impl::publishFrame(const Vulkan::Image &image, bool shadowFlag)
{
    const uint32_t w = image.get_width();
    const uint32_t h = image.get_height();
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4u;
    if (!readback || readback->get_create_info().size < bytes)
    {
        Vulkan::BufferCreateInfo bufinfo{};
        bufinfo.size = bytes;
        bufinfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufinfo.domain = Vulkan::BufferDomain::CachedHost;
        readback = device->create_buffer(bufinfo);
    }
    auto cmd = device->request_command_buffer();
    cmd->copy_image_to_buffer(*readback, image, 0, {}, {w, h, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                 VK_ACCESS_2_HOST_READ_BIT);
    Vulkan::Fence fence;
    device->submit(cmd, &fence);
    fence->wait();

    const auto *src = static_cast<const uint8_t *>(device->map_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT));
    // [legendia] debug PS2X_SCANOUT_RAWHASH=1: the read-back bytes hashed as the PC renderer's [thash] "scanout"
    // (64-bit FNV over 8-byte words, folded: the low half alone does not see odd pixels), to compare the picture read here with the one the renderer made.
    static const bool s_rawHash = std::getenv("PS2X_SCANOUT_RAWHASH") != nullptr;
    if (s_rawHash)
    {
        uint64_t hh = 1469598103934665603ull;
        for (VkDeviceSize i = 0; i + 8u <= bytes; i += 8u)
        {
            uint64_t wv;
            std::memcpy(&wv, src + i, 8u);
            hh = (hh ^ wv) * 1099511628211ull;
        }
        std::fprintf(stderr, "[scanraw] vsync=%llu raw=%08llx\n", static_cast<unsigned long long>(stats.vsyncs),
                     static_cast<unsigned long long>((hh ^ (hh >> 32)) & 0xFFFFFFFFull));
    }
    const VkFormat format = image.get_format();
    std::lock_guard<std::mutex> lock(frameMutex);
    framePixels.resize(static_cast<size_t>(bytes));
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    {
        // [legendia] One pass from the mapped buffer: 16 bytes (4 pixels) at a time, R and B swapped for a BGRA
        // image and alpha set to 255. It was a full copy and then a byte loop over every pixel (the vector's data
        // pointer reloaded per byte): ~18 MB per frame at scale 4, ~4.7 % of the GS worker.
        uint8_t *dst = framePixels.data();
        const size_t n = static_cast<size_t>(bytes);
        const __m128i swapRB = bgra ? _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15)
                                    : _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m128i alpha = _mm_set1_epi32(static_cast<int>(0xFF000000u));
        size_t i = 0;
        for (; i + 16u <= n; i += 16u)
        {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_or_si128(_mm_shuffle_epi8(p, swapRB), alpha));
        }
        for (; i + 4u <= n; i += 4u)
        {
            dst[i] = bgra ? src[i + 2u] : src[i];
            dst[i + 1u] = src[i + 1u];
            dst[i + 2u] = bgra ? src[i] : src[i + 2u];
            dst[i + 3u] = 0xFFu;
        }
    }
    device->unmap_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT);
    frameWidth = w;
    frameHeight = h;
    // [legendia] debug: PS2X_SCANOUT_DUMP=<first vsync>,<count> writes the presented scanout of those vsyncs
    // (worker count) as scan_<vsync>_<M|S>_<w>x<h>.rgba, S when it came from the shadow GS (interpolation).
    // An optional third number takes every n-th vsync of that range (an overview of a long recording).
    static const std::pair<uint64_t, uint64_t> s_dump = []()
    {
        unsigned long long first = 0, count = 0;
        if (const char *v = std::getenv("PS2X_SCANOUT_DUMP"))
            std::sscanf(v, "%llu,%llu", &first, &count);
        return std::pair<uint64_t, uint64_t>{first, count};
    }();
    static const uint64_t s_dumpStride = []()
    {
        unsigned long long first = 0, count = 0, stride = 1;
        if (const char *v = std::getenv("PS2X_SCANOUT_DUMP"))
            std::sscanf(v, "%llu,%llu,%llu", &first, &count, &stride);
        return static_cast<uint64_t>(stride ? stride : 1);
    }();
    // [legendia] debug: PS2X_SCANOUT_HASH=1 prints a hash of every presented scanout read back (headless), to compare
    // two builds or two settings frame by frame.
    static const bool s_scanHash = std::getenv("PS2X_SCANOUT_HASH") != nullptr;
    if (s_scanHash)
    {
        uint64_t hsh = 1469598103934665603ull;
        for (size_t i = 0; i + 8u <= framePixels.size(); i += 8u)
        {
            uint64_t wv;
            std::memcpy(&wv, framePixels.data() + i, 8u);
            hsh = (hsh ^ wv) * 1099511628211ull;
        }
        std::fprintf(stderr, "[scanhash] vsync=%llu %ux%u hash=%016llx\n", static_cast<unsigned long long>(stats.vsyncs), w, h,
                     static_cast<unsigned long long>(hsh));
    }
    // [legendia] debug PS2X_SCANOUT_RECHECK=1: the picture read back a second time once the device is idle; a
    // different result means the first read-back raced with something writing the image.
    static const bool s_recheck = std::getenv("PS2X_SCANOUT_RECHECK") != nullptr;
    if (s_recheck)
    {
        auto rawHash = [&](const Vulkan::Buffer &b)
        {
            const auto *d = static_cast<const uint8_t *>(device->map_host_buffer(b, Vulkan::MEMORY_ACCESS_READ_BIT));
            uint64_t hh = 1469598103934665603ull;
            for (VkDeviceSize i = 0; i + 8u <= bytes; i += 8u)
            {
                uint64_t wv;
                std::memcpy(&wv, d + i, 8u);
                hh = (hh ^ wv) * 1099511628211ull;
            }
            device->unmap_host_buffer(b, Vulkan::MEMORY_ACCESS_READ_BIT);
            return hh;
        };
        const uint64_t first = rawHash(*readback);
        device->wait_idle();
        Vulkan::BufferCreateInfo bi{};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.domain = Vulkan::BufferDomain::CachedHost;
        auto again = device->create_buffer(bi);
        auto c2 = device->request_command_buffer();
        c2->full_barrier();
        c2->copy_image_to_buffer(*again, image, 0, {}, {w, h, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        c2->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        Vulkan::Fence f2;
        device->submit(c2, &f2);
        f2->wait();
        const uint64_t second = rawHash(*again);
        std::fprintf(stderr, "[scanrecheck] vsync=%llu %s %016llx %016llx\n", static_cast<unsigned long long>(stats.vsyncs),
                     first == second ? "same" : "DIFF", static_cast<unsigned long long>(first), static_cast<unsigned long long>(second));
    }
    if (s_dump.second && stats.vsyncs >= s_dump.first && stats.vsyncs < s_dump.first + s_dump.second &&
        (stats.vsyncs - s_dump.first) % s_dumpStride == 0u)
    {
        char name[96];
        std::snprintf(name, sizeof(name), "scan_%06llu_%c_%ux%u.rgba", static_cast<unsigned long long>(stats.vsyncs),
                      shadowFlag ? 'S' : 'M', w, h);
        if (FILE *f = std::fopen(name, "wb"))
        {
            std::fwrite(framePixels.data(), 1, framePixels.size(), f);
            std::fclose(f);
        }
    }
}

void GSParallelBackend::Impl::loop()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia GS worker");
    }
    startOk = initDevice();
    {
        std::lock_guard<std::mutex> lock(mutex);
        started = true;
    }
    drained.notify_all();
    if (!startOk)
        return;
    if (shadow)
        sh.thread = std::thread([this]() { shadowLoop(); });
    decodeSplit = pcMode && !std::getenv("PS2X_GS_NO_DECODE_THREAD");
    if (decodeSplit)
        decodeThread = std::thread([this]() { decodeLoop(); });

    GsBytes work;
    std::vector<GsBytes> workBufs;
    std::vector<std::function<void()>> workTasks;
    std::vector<GSVertex> playScratch;
    for (;;)
    {
        if (decodeSplit)
        {
            // The render queue from the decode thread.
            std::unique_lock<std::mutex> lock(rmutex);
            renderSleeping = true;
            rwake.wait(lock, [&]() { return !rqueue.empty() || rstop; });
            renderSleeping = false;
            if (rstop && rqueue.empty())
                break;
            work.swap(rqueue);
            rqueue.clear();
            workTasks.swap(rtasks);
            rtasks.clear();
            // (The emptied buffers of the last round back for the decode thread, these to play.)
            for (GsBytes &b : workBufs)
                if (rfree.size() < 256u) // (all of them in practice: the queue limit, kMaxQueuedBytes, bounds what is in flight; freeing them cost the worker)
                {
                    b.clear();
                    rfree.push_back(std::move(b));
                }
            workBufs.swap(rbufs);
            rbufs.clear();
            rbufBytes = 0;
            lock.unlock();
            rdrained.notify_all();
        }
        else
        {
            std::unique_lock<std::mutex> lock(mutex);
            workerSleeping = true;
            wake.wait(lock, [&]() { return !queue.empty() || stop; });
            workerSleeping = false;
            if (stop && queue.empty())
                break;
            work.swap(queue);
            queue.clear();
            workTasks.swap(tasks);
            tasks.clear();
            lock.unlock();
            drained.notify_all();
        }
        const auto busyStart = std::chrono::steady_clock::now();
        uint64_t finished = 0;
        for (size_t at = 0; at < work.size();)
        {
            const auto type = static_cast<CommandType>(work[at]);
            uint32_t size;
            std::memcpy(&size, work.data() + at + 1u, sizeof(size));
            const uint8_t *payload = work.data() + at + 5u;
            at += 5u + size;
            if (type == CommandType::BackendBuf)
            {
                uint32_t index;
                std::memcpy(&index, payload, sizeof(index));
                RecordingBackend::play(*pcRaster, workBufs[index].data(), workBufs[index].size(), playScratch);
            }
            else if (type == CommandType::Backend)
                RecordingBackend::play(*pcRaster, payload, size, playScratch);
            else if (type == CommandType::Model)
            {
                if (pcMode)
                    pcgs->processModelPacket(payload, size); // (PS2X_GS_NO_DECODE_THREAD=1)
            }
            else if (type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow)
            {
                if (pcMode)
                    pcgs->processGIFPacket(payload, size); // (PS2X_GS_NO_DECODE_THREAD=1)
                else if (type != CommandType::TransferShadow)
                    iface->gif_transfer(2u, payload, size);
                if (shadow && type != CommandType::TransferMain)
                    shadow->gif_transfer(2u, payload, size);
                ++stats.packets;
                stats.bytes += size;
            }
            else if (type == CommandType::VSync)
            {
                vsync(payload);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    --vsyncsQueued;
                    g_legendiaRendererVsyncsAhead.store(vsyncsQueued, std::memory_order_relaxed); // [legendia]
                }
                drained.notify_all();
            }
            else
            {
                uint32_t index;
                std::memcpy(&index, payload, sizeof(index));
                workTasks[index]();
                ++finished;
            }
        }
        if (finished)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                tasksDone += finished;
            }
            drained.notify_all();
        }
        stats.busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - busyStart).count();
        work.clear();
        workTasks.clear();
    }
    if (decodeThread.joinable())
        decodeThread.join();
    savePipelineCache(true);
    if (sh.thread.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(sh.mutex);
            sh.stop = true;
        }
        sh.wake.notify_all();
        sh.sync.notify_all();
        sh.thread.join();
    }
    shadow.reset();
    iface.reset();
    pcgs.reset();
    // [legendia] The PC renderer holds images and buffers of the device: gone before it. (Left to ~Impl it was
    // destroyed after the device, an access violation at almost every exit of the game.)
    pcBackend = nullptr;
    pcOwned.reset();
    readback.reset();
    device = nullptr;
    ownDevice.reset();
    wsi.reset();
    platform.reset();
}
