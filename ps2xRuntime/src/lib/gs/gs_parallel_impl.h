// [legendia] GSParallelBackend::Impl: the state of the paraLLEl-GS backend and of the PC renderer's threads, and the
// short functions on the producers' path (put, rput). The long ones are in the files named after each declaration.
#pragma once

#include "gs_parallel_detail.h"

struct GSParallelBackend::Impl
{
    // Worker-owned. With a window, Granite's WSI owns the device and the worker presents every scanout to the
    // swapchain; without one (headless) there is no swapchain.
    Vulkan::ContextHandle context;
    std::unique_ptr<Vulkan::Device> ownDevice;
    Vulkan::Device *device = nullptr;
    std::unique_ptr<Vulkan::WSIPlatform> platform;
    std::unique_ptr<Vulkan::WSI> wsi;
    void *presentWindow = nullptr;
    // CPU copies of the scanout, for Present (screenshots, PS2X_SCREENSHOT_EVERY) or when nothing is presented.
    bool readbackFrames = true;
    std::unique_ptr<ParallelGS::GSInterface> iface;
    // [legendia] Frame interpolation (legendia/frame_interpolation.h): the shadow GS renders the in-between picture.
    std::unique_ptr<ParallelGS::GSInterface> shadow;
    Vulkan::BufferHandle readback;

    // [legendia] The shadow GS on its own thread (Granite thread index 1): paraLLEl-GS's CPU work for both pictures on
    // one worker saturated it at 4x (the town and the battle intro fell to ~48 vblanks/s). It gets its packets and the
    // vsyncs in its own queue; at each vsync the main worker waits for the shadow's scanout, presents, advances the
    // device's frame context and then lets the shadow thread go on (it holds no open command buffer while waiting).
    struct ShadowThread
    {
        std::thread thread;
        std::mutex mutex;
        std::condition_variable wake, sync;
        GsBytes queue;
        bool stop = false;
        uint64_t vsyncsDone = 0, released = 0;
        ParallelGS::ScanoutResult result{};
    } sh;
    uint64_t mainVsyncs = 0;
    int64_t latencyNs = 0;     // vsync queued -> presented (worker), PS2X_GS_PARALLEL_LOG
    uint64_t latencyCount = 0;
    std::atomic<uint64_t> shadowBusyNs{0}, mainWaitNs{0}; // PS2X_GS_PARALLEL_LOG

    void putShadow(CommandType type, const void *a, size_t aSize, const void *b = nullptr, size_t bSize = 0)
    {
        {
            std::lock_guard<std::mutex> lock(sh.mutex);
            const size_t at = sh.queue.size();
            sh.queue.resize(at + 1u + sizeof(uint32_t) + aSize + bSize);
            sh.queue[at] = static_cast<uint8_t>(type);
            const uint32_t size = static_cast<uint32_t>(aSize + bSize);
            std::memcpy(sh.queue.data() + at + 1u, &size, sizeof(size));
            if (aSize)
                std::memcpy(sh.queue.data() + at + 5u, a, aSize);
            if (bSize)
                std::memcpy(sh.queue.data() + at + 5u + aSize, b, bSize);
        }
        sh.wake.notify_one();
    }

    static ParallelGS::VSyncInfo makeVsyncInfo(uint8_t field)
    {
        ParallelGS::VSyncInfo info{};
        info.phase = field;
        info.dst_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        info.dst_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        info.dst_access = VK_ACCESS_2_TRANSFER_READ_BIT;
        info.force_progressive = true;
        info.anti_blur = true;
        // [legendia] legendia.ini [graphics] resolution = 2: scan out at twice the resolution from the super samples
        // (paraLLEl-GS needs at least 4x super-sampling, which the settings guarantee).
        static const bool s_hires = std::getenv("PS2X_GS_HIRES") != nullptr;
        info.high_resolution_scanout = s_hires;
        // [legendia] resolution = 4: 4x scanout from 16 ordered samples (our sample_circuit path).
        static const bool s_hires4 = std::getenv("PS2X_GS_HIRES4") != nullptr;
        info.high_resolution_scanout_x4 = s_hires4;
        return info;
    }

    void shadowLoop(); // gs_parallel_worker.cpp

    std::thread worker;
    bool started = false;
    bool startOk = false;

    // Producer -> worker queue: commands as bytes (type, payload), swapped out by the worker.
    mutable std::mutex mutex;
    std::condition_variable wake;    // worker waits for work
    std::condition_variable drained; // producers wait for room or for a task to finish
    // [legendia] Vsyncs queued but not presented yet. The producer waits when this many are ahead, so the picture can
    // never trail the game by more than that (with frame interpolation at 4x the worker could fall ~20 vsyncs, a
    // third of a second, behind while the 64 MB byte limit was still far away).
    static constexpr uint32_t kMaxVsyncsAhead = 2u;
    uint32_t vsyncsQueued = 0; // guarded by mutex
    std::atomic<uint64_t> vsyncWaitNs{0}; // PS2X_GS_PARALLEL_LOG
    GsBytes queue;
    std::vector<std::function<void()>> tasks;
    uint64_t tasksQueued = 0, tasksDone = 0;
    bool stop = false;
    bool workerSleeping = false; // [legendia] the worker waits on `wake` (guarded by mutex)

    // Latest scanout, published by the worker after each vblank.
    std::mutex frameMutex;
    std::vector<uint8_t> framePixels;
    uint32_t frameWidth = 0, frameHeight = 0;

    uint8_t *hostVram = nullptr;

    struct
    {
        uint64_t vsyncs = 0, reportVsyncs = 0, packets = 0;
        double bytes = 0, busy = 0;
        std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    } stats; // worker only

    void put(CommandType type, const void *a, size_t aSize, const void *b = nullptr, size_t bSize = 0)
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (queue.size() >= kMaxQueuedBytes && !stop)
        {
            const auto waitStart = std::chrono::steady_clock::now();
            drained.wait(lock, [&]() { return queue.size() < kMaxQueuedBytes || stop; });
            fullWaits.fetch_add(1u, std::memory_order_relaxed);
            fullWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count()), std::memory_order_relaxed);
        }
        const size_t at = queue.size();
        queue.resize(at + 1u + sizeof(uint32_t) + aSize + bSize);
        queue[at] = static_cast<uint8_t>(type);
        const uint32_t size = static_cast<uint32_t>(aSize + bSize);
        std::memcpy(queue.data() + at + 1u, &size, sizeof(size));
        if (aSize)
            std::memcpy(queue.data() + at + 5u, a, aSize);
        if (bSize)
            std::memcpy(queue.data() + at + 5u + aSize, b, bSize);
        // [legendia] Packets (also the main/shadow-only ones of frame interpolation) wake the worker only in bulk; waking
        // it for every TransferMain packet made the feed thread's work double.
        const bool isTransfer = type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow ||
                                type == CommandType::Model || type == CommandType::TransferKept;
        const bool notify = workerSleeping && (queue.size() >= kWakeBytes || !isTransfer);
        lock.unlock();
        if (notify)
            wake.notify_one();
    }

    // Runs fn on the worker after everything queued before it, and waits for it.
    // [legendia] PS2X_GS_PARALLEL_LOG: time the EE thread spends blocked on the worker, per call site and in put()'s
    // backpressure, reported with the worker's load.
    mutable std::atomic<uint64_t> syncCalls{0}, syncNs{0}, fullWaits{0}, fullWaitNs{0};
    mutable std::mutex syncSiteMutex;
    mutable std::map<uint32_t, std::pair<uint64_t, uint64_t>> syncSites; // line -> calls, ns

    void runSync(std::function<void()> fn, std::source_location where = std::source_location::current()) const
    {
        const auto syncStart = std::chrono::steady_clock::now();
        struct Account
        {
            const Impl *self;
            std::chrono::steady_clock::time_point start;
            uint32_t line;
            ~Account()
            {
                const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
                self->syncCalls.fetch_add(1u, std::memory_order_relaxed);
                self->syncNs.fetch_add(ns, std::memory_order_relaxed);
                std::lock_guard<std::mutex> l(self->syncSiteMutex);
                auto &e = self->syncSites[line];
                ++e.first;
                e.second += ns;
            }
        } account{this, syncStart, where.line()};
        auto *self = const_cast<Impl *>(this);
        uint64_t ticket;
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->tasks.push_back(std::move(fn));
            ticket = ++self->tasksQueued;
            const uint32_t index = static_cast<uint32_t>(self->tasks.size() - 1u);
            const size_t at = self->queue.size();
            self->queue.resize(at + 1u + sizeof(uint32_t) + sizeof(uint32_t));
            self->queue[at] = static_cast<uint8_t>(CommandType::Task);
            const uint32_t size = sizeof(uint32_t);
            std::memcpy(self->queue.data() + at + 1u, &size, sizeof(size));
            std::memcpy(self->queue.data() + at + 5u, &index, sizeof(index));
        }
        self->wake.notify_one();
        std::unique_lock<std::mutex> lock(self->mutex);
        self->drained.wait(lock, [&]() { return self->tasksDone >= ticket || self->stop; });
    }

    // [legendia] The Vulkan pipeline cache on disk (PS2X_PIPELINE_CACHE, default cache/pipeline_cache.bin in the working
    // directory: the play folder). The driver compiles a pipeline the first time a combination of shaders and state is
    // used, about 50 ms each on the worker (sound and picture stall on loading a save and entering a battle); with
    // the cache that happens once per shader version, not every session. Saved when it has grown (checked every
    // 600 vsyncs) and at exit, through a temporary file. A seed next to it (pipeline_seed.bin: a cache warmed on this
    // machine by replaying a session, put there when the play folder is updated) is merged in, so the first session
    // with new shaders does not stall either.
    std::filesystem::path pipelineCachePath;
    size_t pipelineCacheSaved = 0;
    uint64_t pipelineCacheVsyncs = 0;
    void loadPipelineCache(); // gs_parallel_pipeline_cache.cpp
    void loadPipelineStates(); // gs_parallel_pipeline_cache.cpp
    void saveTargetImages(); // gs_parallel_pipeline_cache.cpp
    void savePipelineStates(); // gs_parallel_pipeline_cache.cpp
    // The save itself (variant pipelines merged in, the cache's data read out and written) runs on a thread of its own:
    // the data is the whole cache (~14 MB in the play folder), and reading and writing it on the worker took 18 ms or
    // more, a dropped frame each time the cache had grown (since the draw variants, every time variants compiled in the
    // background were ready). The state list (renderer data, a few KB) stays on the worker. At exit it is done here,
    // after the last background save.
    std::thread pipelineSaveThread;
    std::atomic<bool> pipelineSaveBusy{false};
    void savePipelineCache(bool force); // gs_parallel_pipeline_cache.cpp
    void writePipelineCache(); // gs_parallel_pipeline_cache.cpp

    bool initDevice(); // gs_parallel_present.cpp

#if PS2X_HAS_PC_RENDERER
    // [legendia] The random-encounters-off icon (legendia/encounter_toggle.cpp): drawn over the presented frame in the
    // picture's top-right corner, so it shows whichever renderer made the frame and never enters the frame itself
    // (screenshots and picture comparisons do not see it). Sized and placed as on a 1024x768 picture: 42 pixels, 18
    // from the edges. A pass over the swapchain image (loaded), blended by the icon's alpha.
    Vulkan::Program *iconProgram = nullptr;
    Vulkan::ImageHandle iconImage;
    void drawEncounterIcon(Vulkan::CommandBuffer &cmd, int dx, int dy, int dw, int dh); // gs_parallel_present.cpp
#endif

    void present(const Vulkan::Image &image); // gs_parallel_present.cpp

    ParallelGS::FlushStats flushTotals{};

    // [legendia] fmv_aspect (present): the setting, and whether the vsync being shown is during a movie (the vsync
    // tail's byte 10, set by RawVSync from the IPU's decode count).
    enum class FmvAspect
    {
        Stretch,
        Classic,
        Fill
    };
    const FmvAspect fmvAspect = []()
    {
        const char *v = std::getenv("PS2X_FMV_ASPECT");
        const std::string mode = v ? v : "";
        if (mode == "4:3" || mode == "43")
            return FmvAspect::Classic;
        if (mode == "stretch")
            return FmvAspect::Stretch;
        return FmvAspect::Fill;   // the default (the user's choice, 2026-12-11)
    }();
    bool frameIsMovie = false;
    void setFrameIsMovie(bool movie)
    {
        if (movie != frameIsMovie && fmvAspect != FmvAspect::Stretch)
            std::fprintf(stderr, "[gs] movie %s (fmv_aspect %s)\n", movie ? "starts" : "ends", fmvAspect == FmvAspect::Fill ? "fill" : "4:3");
        frameIsMovie = movie;
    }

    // [legendia] PS2X_GS_RENDERER=pc (legendia.ini [graphics] renderer = pc): the worker feeds the PC renderer
    // (gs_pc_backend.h, docs/plan.md phase 4) through its own GS frontend instead of paraLLEl-GS; queue, thread, swapchain
    // and presentation stay the same.
    bool pcMode = false;
    std::vector<uint8_t> pcVram;
    std::unique_ptr<struct GSRegisters> pcPriv;
    std::unique_ptr<GS> pcgs;
    GSRasterBackend *pcRaster = nullptr;
#if PS2X_HAS_PC_RENDERER
    GSPcBackend *pcBackend = nullptr;
    std::unique_ptr<GSPcBackend> pcOwned; // the renderer (worker); the frontend reaches it through pcRecording
#endif
    RecordingBackend *pcRecording = nullptr;

    // [legendia] The decode thread (see RecordingBackend): takes the producer queue (packets, vsyncs, tasks), decodes
    // the packets into renderer calls and passes those, the vsyncs and the tasks on, in order, in the render queue.
    std::thread decodeThread;
    bool decodeSplit = false; // pcMode and not PS2X_GS_NO_DECODE_THREAD=1 (the frontend on the worker, as before)
    std::mutex rmutex;
    std::condition_variable rwake, rdrained;
    GsBytes rqueue;
    std::vector<std::function<void()>> rtasks;
    // [legendia] The decode thread's recorded calls go to the worker as whole buffers (BackendBuf): copying them into
    // rqueue was ~12 % of the decode thread's work. The worker hands the emptied buffers back (rfree) for reuse.
    std::vector<GsBytes> rbufs, rfree;
    size_t rbufBytes = 0; // in rbufs (counts towards kMaxQueuedBytes)
    void rputBuf(GsBytes &buf)
    {
        std::unique_lock<std::mutex> lock(rmutex);
        if (rqueue.size() + rbufBytes >= kMaxQueuedBytes && !rstop)
            rdrained.wait(lock, [&]() { return rqueue.size() + rbufBytes < kMaxQueuedBytes || rstop; });
        const uint32_t index = static_cast<uint32_t>(rbufs.size());
        rbufBytes += buf.size();
        rbufs.push_back(std::move(buf));
        const size_t at = rqueue.size();
        rqueue.resize(at + 5u + sizeof(index));
        rqueue[at] = static_cast<uint8_t>(CommandType::BackendBuf);
        const uint32_t size = sizeof(index);
        std::memcpy(rqueue.data() + at + 1u, &size, sizeof(size));
        std::memcpy(rqueue.data() + at + 5u, &index, sizeof(index));
        if (!rfree.empty())
        {
            buf = std::move(rfree.back());
            rfree.pop_back();
        }
        else
        {
            // A new one sized for a hand-over (flushed at kWakeBytes): growing from empty reallocated and copied it
            // several times.
            buf = GsBytes();
            buf.reserve(2u * kWakeBytes);
        }
        buf.clear();
        const bool notify = renderSleeping;
        lock.unlock();
        if (notify)
            rwake.notify_one();
    }
    bool rstop = false, renderSleeping = false;
    std::atomic<uint64_t> decodePackets{0};
    std::atomic<double> decodeBytes{0.0}, decodeBusy{0.0};

    void rput(CommandType type, const void *a, size_t aSize, std::function<void()> *task = nullptr)
    {
        std::unique_lock<std::mutex> lock(rmutex);
        if (rqueue.size() + rbufBytes >= kMaxQueuedBytes && !rstop)
            rdrained.wait(lock, [&]() { return rqueue.size() + rbufBytes < kMaxQueuedBytes || rstop; });
        uint32_t index = 0;
        if (task)
        {
            index = static_cast<uint32_t>(rtasks.size());
            rtasks.push_back(std::move(*task));
            a = &index;
            aSize = sizeof(index);
        }
        const size_t at = rqueue.size();
        rqueue.resize(at + 5u + aSize);
        rqueue[at] = static_cast<uint8_t>(type);
        const uint32_t size = static_cast<uint32_t>(aSize);
        std::memcpy(rqueue.data() + at + 1u, &size, sizeof(size));
        if (aSize)
            std::memcpy(rqueue.data() + at + 5u, a, aSize);
        const bool notify = renderSleeping;
        lock.unlock();
        if (notify)
            rwake.notify_one();
    }

    void decodeLoop(); // gs_parallel_worker.cpp

    bool initPc(); // gs_parallel_worker.cpp
    double pcTime[3] = {}; // PS2X_GS_PARALLEL_LOG: seconds in Scanout, Sync and presenting (pcVsync)
    void pcVsync(const uint8_t *payload); // gs_parallel_worker.cpp

    void vsync(const uint8_t *payload); // gs_parallel_worker.cpp

    void publishFrame(const Vulkan::Image &image, bool shadowFlag); // gs_parallel_worker.cpp

    void loop(); // gs_parallel_worker.cpp
};
