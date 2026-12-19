// [legendia] PS2Runtime is written in several files, by what the code does:
//   ps2_runtime.cpp               made and destroyed, the IOP thread and the calls into the IOP, a frame shown, the
//                                 main loop (run), stopping, the EE's checkpoints (this file)
//   ps2_runtime_setup.cpp         initialize, the callbacks between the subsystems, pad recording and replay
//   ps2_runtime_elf.cpp           the ELF loaded, the host paths
//   ps2_runtime_dispatch.cpp      the function table, a guest branch's way to its target
//   ps2_runtime_exceptions.cpp    exceptions, VU0 microprograms, syscalls, the TLB, the kernel's state
//   ps2_runtime_guest_heap.cpp    the guest heap
//   ps2_runtime_guest_access.cpp  loads and stores by guest address
//   ps2_runtime_debug.cpp         the writer map, PS2X_WATCH
//   ps2_runtime_internal.h        what they share
#include "ps2_runtime.h"
#include "runtime/ps2_vu1.h"
#include "vu/ps2_vu1_detail.h"
#include <atomic>
extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug; // [legendia] EeScheduler.cpp
#include <cfenv>
#include <xmmintrin.h>
#include "ps2_log.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_cpu_backend.h"
#if PS2X_HAS_PARALLEL_GS
#include "runtime/gs/gs_parallel_backend.h"
#endif
#if PS2X_HOST_SDL3
#include "runtime/host/host_sdl3.h"
#endif
#include "runtime/ee_scheduler.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "ThreadNaming.h"
#include "Kernel/Stubs/Audio.h"
#include "Kernel/Stubs/GS.h"
#include "Kernel/Stubs/MPEG.h"
#include "ps2_host_backend.h"
#include "rlgl.h" // [legendia] screenshot capture
#include "ps2x/iop/host_pad.h"
#include "ps2x/iop/host_clock.h"
std::atomic<uint64_t> g_legendiaPresentedFrames{0}; // [legendia] presented frame counter for debug logs
// [legendia] Set while generated code unwinds after an EE checkpoint (a yield), cleared by the scheduler before it
// re-enters guest code. dispatchGuestBranch must not mistake a callee that yielded at its own entry PC (a loop
// whose head is the first instruction, e.g. the game's memcpy at 0x131b60) for a stub that returned without
// setting pc: doing so dropped the rest of the loop (copies stopped after a few KB).
bool g_legendiaEeYield = false;
void legendiaClearEeYield() noexcept { g_legendiaEeYield = false; }
#include "ps2_iop_host.h"
#include "ps2_audio_stream.h"
#include "ps2x/iop/iop_subsystem.h"

#include <iostream>
#include <stdexcept>
#include <fstream>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <immintrin.h>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include "ps2_runtime_internal.h"

// [legendia] docs/plan.md 1c: with the SDL3 host, the GPU GS presents to its own swapchain (g_gpuPresents) and the software
// GS shows its frames with SDL's renderer. The latest latched frame is kept for screenshots.
static bool g_gpuPresents = false;
static std::vector<uint8_t> g_lastFrame;
static uint32_t g_lastFrameWidth = 0u, g_lastFrameHeight = 0u;

static void ShowFrame(Texture2D &tex, const uint8_t *rgba, uint32_t width, uint32_t height)
{
#if PS2X_HOST_SDL3
    (void)tex;
    if (rgba && width && height)
    {
        g_lastFrame.assign(rgba, rgba + static_cast<size_t>(width) * height * 4u);
        g_lastFrameWidth = width;
        g_lastFrameHeight = height;
    }
    if (!g_gpuPresents)
        host::presentCpuFrame(rgba, width, height);
#else
    (void)width;
    (void)height;
    UpdateTexture(tex, rgba);
#endif
}

static void UploadFrame(Texture2D &tex, PS2Runtime *rt, uint32_t &outWidth, uint32_t &outHeight)
{
    static uint64_t s_lastPresentationTick = std::numeric_limits<uint64_t>::max();
    static bool s_hasLatchedInitialFrame = false;
    static uint32_t s_lastDisplayFbp = std::numeric_limits<uint32_t>::max();
    static uint32_t s_lastSourceFbp = std::numeric_limits<uint32_t>::max();
    static bool s_lastPreferred = false;
    static uint32_t s_lastWidth = 0u;
    static uint32_t s_lastHeight = 0u;
    static bool s_hasUploadedFrame = false;
    static std::vector<uint8_t> s_scratch;
    static std::vector<uint8_t> s_uploadBuffer(DEFAULT_FB_SIZE, 0u);

    const uint64_t currentTick = rt->eeScheduler().currentVSyncTick();
    // PS2X_PERF_LOG=1 prints guest vblanks/s against host frames/s every 5 s, so a
    // scripted run's log shows where the game drops below full speed. The same line counts
    // all-black frames latched for display (a black flash a player reports is one of these)
    // and the host audio ring's underruns and latency drops (audible as skips or crackle).
    static const bool s_perfLog = std::getenv("PS2X_PERF_LOG") != nullptr;
    static uint32_t s_blackFrames = 0u;
    static uint64_t s_lastBlackTick = 0u;
    static uint32_t s_lastBlackDisplayFbp = 0u;
    static uint32_t s_lastBlackSourceFbp = 0u;
    {
        if (s_perfLog)
        {
            static auto s_lastReport = std::chrono::steady_clock::now();
            static uint64_t s_lastTick = currentTick;
            static uint32_t s_hostFrames = 0u;
            static uint64_t s_lastUnderruns = 0u;
            static uint64_t s_lastAudioDrops = 0u;
            static uint64_t s_lastPushed = 0u;
            ++s_hostFrames;
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - s_lastReport).count();
            // PS2X_PERF_INTERVAL=<seconds> shortens the window (to see where in a slow stretch the time goes).
            static const double s_interval = []
            {
                const char *v = std::getenv("PS2X_PERF_INTERVAL");
                const double d = v ? std::atof(v) : 0.0;
                return d > 0.0 ? d : 5.0;
            }();
            if (elapsed >= s_interval)
            {
                const uint64_t underruns = spu2AudioUnderruns();
                const uint64_t audioDrops = spu2AudioLatencyDroppedFrames();
                const uint64_t pushed = spu2AudioPushedFrames();
                const uint64_t slowFrames = spu2AudioSlowFrames();
                const uint64_t fastFrames = spu2AudioFastFrames();
                static uint64_t s_lastSlow = 0, s_lastFast = 0;
                const Spu2FrameRing::RateStats rate = spu2AudioRateStats();
                std::fprintf(stderr,
                             "[perf] vsync=%llu guest_vps=%.1f host_fps=%.1f black_frames=%u last_black(tick=%llu dispfbp=0x%x srcfbp=0x%x) audio_rate=%.0f audio_underruns=+%llu audio_dropped_frames=+%llu audio_slow=%.0f%% audio_fast=%.0f%% audio_rate_range=%.2f..%.2f%% audio_rate_travel=%.1f%%/s\n",
                             static_cast<unsigned long long>(currentTick),
                             static_cast<double>(currentTick - s_lastTick) / elapsed,
                             static_cast<double>(s_hostFrames) / elapsed,
                             s_blackFrames,
                             static_cast<unsigned long long>(s_lastBlackTick),
                             s_lastBlackDisplayFbp,
                             s_lastBlackSourceFbp,
                             static_cast<double>(pushed - s_lastPushed) / elapsed,
                             static_cast<unsigned long long>(underruns - s_lastUnderruns),
                             static_cast<unsigned long long>(audioDrops - s_lastAudioDrops),
                             100.0 * static_cast<double>(slowFrames - s_lastSlow) / (48000.0 * elapsed),
                             100.0 * static_cast<double>(fastFrames - s_lastFast) / (48000.0 * elapsed),
                             (static_cast<double>(rate.minPpm) - 1e6) / 1e4, (static_cast<double>(rate.maxPpm) - 1e6) / 1e4,
                             static_cast<double>(rate.travelPpm) / 1e4 / elapsed);
                {
                    // [legendia] How often the EE dispatcher is re-entered by a C++ throw (thread switches, waits,
                    // interrupt handler invocations), per second.
                    extern std::atomic<uint64_t> g_legendiaEeThrows[5];
                    static uint64_t s_lastThrows[5] = {};
                    uint64_t now5[5];
                    for (int i = 0; i < 5; ++i)
                        now5[i] = g_legendiaEeThrows[i].load(std::memory_order_relaxed);
                    std::fprintf(stderr, "[perf] ee_throws/s start=%.0f switch=%.0f invoke=%.0f invokeseq=%.0f block=%.0f\n",
                                 (now5[0] - s_lastThrows[0]) / elapsed, (now5[1] - s_lastThrows[1]) / elapsed,
                                 (now5[2] - s_lastThrows[2]) / elapsed, (now5[3] - s_lastThrows[3]) / elapsed,
                                 (now5[4] - s_lastThrows[4]) / elapsed);
                    for (int i = 0; i < 5; ++i)
                        s_lastThrows[i] = now5[i];
                }
                {
                    // [legendia] The checkpoint's room (ps2_memory.h): full decisions and rooms opened per second, and
                    // folds that checkpointFast refused (a bug in the room if ever above 0).
                    extern std::atomic<uint64_t> g_eeCpSlowCount, g_eeCpArmCount, g_eeCpFoldFailCount;
                    static uint64_t s_last[3] = {};
                    const uint64_t now3[3] = {g_eeCpSlowCount.load(std::memory_order_relaxed),
                                              g_eeCpArmCount.load(std::memory_order_relaxed),
                                              g_eeCpFoldFailCount.load(std::memory_order_relaxed)};
                    {
                        // [legendia] Hitches as the player sees them (gs_parallel_present.cpp present()).
                        extern std::atomic<uint64_t> g_legendiaPresentMaxUs, g_legendiaPresentLate;
                        static uint64_t s_lastLate = 0;
                        const uint64_t late = g_legendiaPresentLate.load(std::memory_order_relaxed);
                        std::fprintf(stderr, "[perf] present max_ms=%.1f late25=+%llu\n",
                                     1e-3 * static_cast<double>(g_legendiaPresentMaxUs.exchange(0, std::memory_order_relaxed)),
                                     static_cast<unsigned long long>(late - s_lastLate));
                        s_lastLate = late;
                    }
                    std::fprintf(stderr, "[perf] ee_cp/s slow=%.0f rooms=%.0f fold_fail=+%llu\n",
                                 (now3[0] - s_last[0]) / elapsed, (now3[1] - s_last[1]) / elapsed,
                                 static_cast<unsigned long long>(now3[2] - s_last[2]));
                    for (int i = 0; i < 3; ++i)
                        s_last[i] = now3[i];
                }
                s_lastSlow = slowFrames;
                s_lastFast = fastFrames;
                s_lastReport = now;
                s_lastTick = currentTick;
                s_hostFrames = 0u;
                s_blackFrames = 0u;
                s_lastUnderruns = underruns;
                s_lastAudioDrops = audioDrops;
                s_lastPushed = pushed;
            }
        }
    }
    const bool needsLatch = !s_hasLatchedInitialFrame || currentTick != s_lastPresentationTick;
    if (needsLatch)
    {
        rt->gsUnsynced().latchHostPresentationFrame();
        s_lastPresentationTick = currentTick;
        s_hasLatchedInitialFrame = true;
    }
    else if (s_hasUploadedFrame)
    {
        outWidth = (s_lastWidth != 0u) ? s_lastWidth : FB_WIDTH;
        outHeight = (s_lastHeight != 0u) ? s_lastHeight : DEFAULT_DISPLAY_HEIGHT;
        return;
    }

    s_scratch.clear();
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    bool usedPreferredDisplaySource = false;
    if (!rt->gsUnsynced().copyLatchedHostPresentationFrame(s_scratch,
                                                   width,
                                                   height,
                                                   &displayFbp,
                                                   &sourceFbp,
                                                   &usedPreferredDisplaySource))
    {
        // [legendia] With the GPU GS presenting itself there is never a latched CPU frame: this ran every guest vblank,
        // filling and copying two 1.3 MB magenta images that nothing shows (2.8 % of the main thread). The image is
        // made once, and with the GPU presenting it is passed on once (the screenshot copy keeps it).
        static std::vector<uint8_t> s_blank;
        static bool s_blankShown = false;
        if (s_blank.empty())
        {
            Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, MAGENTA);
            s_blank.assign(static_cast<const uint8_t *>(blank.data),
                           static_cast<const uint8_t *>(blank.data) + static_cast<size_t>(FB_WIDTH) * FB_HEIGHT * 4u);
            UnloadImage(blank);
        }
        if (!(g_gpuPresents && s_blankShown))
            ShowFrame(tex, s_blank.data(), FB_WIDTH, FB_HEIGHT);
        s_blankShown = true;
        outWidth = FB_WIDTH;
        outHeight = DEFAULT_DISPLAY_HEIGHT;
        s_lastWidth = outWidth;
        s_lastHeight = outHeight;
        s_hasUploadedFrame = true;
        return;
    }

    if (s_perfLog && needsLatch && !s_scratch.empty() && width != 0u && height != 0u)
    {
        bool allBlack = true;
        const size_t rowBytes = static_cast<size_t>(width) * 4u;
        for (uint32_t y = 0; y < height && allBlack; ++y)
        {
            const uint8_t *row = s_scratch.data() + static_cast<size_t>(y) * rowBytes;
            if (static_cast<size_t>(y) * rowBytes + rowBytes > s_scratch.size())
                break;
            for (uint32_t x = 0; x < width; ++x)
            {
                if (row[x * 4u] != 0u || row[x * 4u + 1u] != 0u || row[x * 4u + 2u] != 0u)
                {
                    allBlack = false;
                    break;
                }
            }
        }
        if (allBlack)
        {
            ++s_blackFrames;
            s_lastBlackTick = currentTick;
            s_lastBlackDisplayFbp = displayFbp;
            s_lastBlackSourceFbp = sourceFbp;
        }
    }

    PS2_IF_AGRESSIVE_LOGS({
        static uint32_t s_uploadDebugCount = 0u;
        if (s_uploadDebugCount < 128u ||
            displayFbp != s_lastDisplayFbp ||
            sourceFbp != s_lastSourceFbp ||
            usedPreferredDisplaySource != s_lastPreferred ||
            width != s_lastWidth ||
            height != s_lastHeight)
        {
            std::cout << "[frame:upload] idx=" << s_uploadDebugCount
                      << " tick=" << currentTick
                      << " displayFbp=" << displayFbp
                      << " sourceFbp=" << sourceFbp
                      << " size=" << width << "x" << height
                      << " preferred=" << static_cast<uint32_t>(usedPreferredDisplaySource ? 1u : 0u)
                      << std::endl;
        }
        ++s_uploadDebugCount;
    });
    s_lastDisplayFbp = displayFbp;
    s_lastSourceFbp = sourceFbp;
    s_lastPreferred = usedPreferredDisplaySource;
    s_lastWidth = width;
    s_lastHeight = height;

    std::fill(s_uploadBuffer.begin(), s_uploadBuffer.end(), 0u);
    if (!s_scratch.empty() && width != 0u && height != 0u)
    {
        const uint32_t copyWidth = std::min<uint32_t>(width, FB_WIDTH);
        const uint32_t copyHeight = std::min<uint32_t>(height, FB_HEIGHT);
        const size_t srcRowBytes = static_cast<size_t>(width) * 4u;
        const size_t dstRowBytes = static_cast<size_t>(FB_WIDTH) * 4u;
        const size_t copyRowBytes = static_cast<size_t>(copyWidth) * 4u;
        for (uint32_t y = 0; y < copyHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * srcRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * dstRowBytes;
            if (srcOffset + copyRowBytes > s_scratch.size() ||
                dstOffset + copyRowBytes > s_uploadBuffer.size())
            {
                break;
            }
            std::memcpy(s_uploadBuffer.data() + dstOffset, s_scratch.data() + srcOffset, copyRowBytes);
        }
    }

#if PS2X_HOST_SDL3
    ShowFrame(tex, s_scratch.data(), width, height); // the latched frame at its own size
#else
    ShowFrame(tex, s_uploadBuffer.data(), width, height);
#endif
    outWidth = width;
    outHeight = height;
    s_hasUploadedFrame = true;
}

// [legendia] IOP thread (PS2X_IOP_THREAD=1). The IOP used to run inside the EE thread at every batch of EE time
// (EeScheduler::flushIopCycles), in lockstep: its work and its cache misses were the EE thread's. Here each batch runs
// on its own thread while the EE goes on with the next one, deterministically:
// - The batch's input is fixed when it is handed over: the EE time granted and the vblank the IOP sees.
// - What the IOP sends to the EE meanwhile (SIF0 entries with their DMAC interrupt, SIF register writes) is kept in
//   order by the host adapter and applied on the EE thread at the next sync point, as is the run-ahead time the batch
//   returns. A sync point is the next batch, or any EE call into the IOP (the wrappers below call iopSync first).
// - So the IOP's state seen by any EE call is exactly the serial one; only its effects reach the EE up to one batch
//   later. The batch is larger than the serial one (the thread hand-over is paid per batch).
// The thread spins briefly for the next batch, then sleeps on the counter (WaitOnAddress), so it takes no core idle.
namespace
{
    thread_local bool t_onIopWorker = false;
    thread_local uint64_t t_iopWorkerVsync = 0u;

}

bool ps2OnIopWorkerThread() noexcept
{
    return t_onIopWorker;
}

struct PS2Runtime::IopWorker
{
    explicit IopWorker(PS2Runtime &runtime) : rt(runtime)
    {
        thread = std::thread([this]() { loop(); });
    }
    ~IopWorker()
    {
        stop.store(true, std::memory_order_seq_cst);
        posted.fetch_add(1u, std::memory_order_seq_cst);
        posted.notify_all();
        if (thread.joinable())
            thread.join();
    }

    void loop()
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia IOP");
        t_onIopWorker = true;
        // Pauses before sleeping (PS2X_IOP_THREAD_SPIN, measurement): a short spin catches a batch handed over soon
        // after the last one without a wake-up; longer would keep a core busy between batches.
        static const int s_spin = []() { const char *v = std::getenv("PS2X_IOP_THREAD_SPIN"); return v ? std::atoi(v) : 2000; }();
        uint32_t seen = 0u;
        for (;;)
        {
            uint32_t p = posted.load(std::memory_order_acquire);
            for (int i = 0; p == seen && i < s_spin; ++i)
            {
                _mm_pause();
                p = posted.load(std::memory_order_acquire);
            }
            while (p == seen)
            {
                sleeping.store(true, std::memory_order_seq_cst);
                if (posted.load(std::memory_order_seq_cst) == seen)
                    posted.wait(seen, std::memory_order_seq_cst);
                sleeping.store(false, std::memory_order_relaxed);
                p = posted.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire))
                return;
            seen = p;
            {
                std::lock_guard<std::mutex> lock(runMutex);
                t_iopWorkerVsync = jobVsync;
                rt.runIopBatch(jobCycles);
                jobAhead = rt.m_iopSubsystem->takeRunAheadEeCycles();
                ++batches;
            }
            done.store(seen, std::memory_order_release);
        }
    }

    PS2Runtime &rt;
    std::thread thread;
    std::atomic<uint32_t> posted{0u};
    std::atomic<uint32_t> done{0u};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> stop{false};
    std::mutex runMutex; // held while a batch runs: readers on other threads (debug panel, dumps) take it
    // Written by the EE before posting, read by the worker after.
    uint64_t jobCycles = 0u;
    uint64_t jobVsync = 0u;
    // Written by the worker before `done`, read by the EE after.
    uint64_t jobAhead = 0u;
    uint64_t batches = 0u;
    // EE side.
    bool inFlight = false;
    uint64_t aheadCollected = 0u;
    uint64_t waits = 0u;
    uint64_t serialBatches = 0u, serialCycles = 0u, threadBatches = 0u, threadCycles = 0u, reportedAt = 0u;
};

void PS2Runtime::iopSync() const noexcept
{
    iopQuiesce();
    if (m_iopWorker && !t_onIopWorker)
        m_iopHost->flushDeferred();
}

void PS2Runtime::iopQuiesce() const noexcept
{
    IopWorker *w = m_iopWorker.get();
    if (!w || t_onIopWorker)
        return;
    if (w->inFlight)
    {
        const uint32_t target = w->posted.load(std::memory_order_relaxed);
        if (w->done.load(std::memory_order_acquire) != target)
        {
            ++w->waits;
            for (uint32_t i = 0; w->done.load(std::memory_order_acquire) != target; ++i)
            {
                if (i < 4000u)
                    _mm_pause();
                else
                    std::this_thread::yield();
            }
        }
        w->inFlight = false;
        w->aheadCollected += w->jobAhead;
    }
}

uint64_t PS2Runtime::iopViewVSyncTick() const noexcept
{
    if (t_onIopWorker)
        return t_iopWorkerVsync;
    return m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
}

PS2Runtime::PS2Runtime()
{
    m_iopHost = std::make_unique<PS2IopHostAdapter>(*this);
    m_iopSubsystem = std::make_unique<ps2x::iop::IopSubsystem>(*m_iopHost);
    if (const char *v = std::getenv("PS2X_IOP_THREAD"); v && v[0] == '1')
    {
        m_iopWorker = std::make_unique<IopWorker>(*this);
        std::fprintf(stderr, "[iop thread] on, batch %llu EE cycles\n", static_cast<unsigned long long>(EeScheduler::s_iopBatchEeCycles));
    }

    m_eeScheduler = std::make_unique<EeScheduler>(*this);

    // Assign rather than memset: R5900Context's constructor zeroes itself and
    // then applies the COP0 reset values, which a memset here would discard.
    m_cpuContext = R5900Context{};

    // R0 is always zero in MIPS
    m_cpuContext.r[0] = _mm_set1_epi32(0);
    m_cpuContext.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
    m_cpuContext.vu0_q = 1.0f;
    m_cpuContext.vu0_r = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));

    // Stack pointer (SP) and global pointer (GP) will be set by the loaded ELF

    m_loadedModules.clear();
    m_guestHeapBlocks.clear();
    m_guestHeapBase = kRuntimeHeapBase;
    m_guestHeapEnd = kRuntimeHeapBase;
    m_guestHeapLimit = kRuntimeHeapEnd;
    m_guestHeapSuggestedBase = kGuestHeapDefaultBase;
    m_guestHeapConfigured = false;
    m_gameHeapBase = kGuestHeapDefaultBase;
    m_gameHeapLimit = kGuestHeapHardLimit;
    m_gameHeapConfigured = false;
    m_asyncCallbackStackFloor = kRuntimeCallbackStackBase;
    m_asyncCallbackStackTop = kRuntimeCallbackStackEnd;
}

void PS2Runtime::setDebugUiCallbacks(DebugUiCallback initCallback,
                                     DebugUiCallback drawCallback,
                                     DebugUiCallback shutdownCallback,
                                     void *userData)
{
    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }

    m_debugUiInitCallback = initCallback;
    m_debugUiDrawCallback = drawCallback;
    m_debugUiShutdownCallback = shutdownCallback;
    m_debugUiUserData = userData;
}

PS2Runtime::~PS2Runtime()
{
    try
    {
        requestStop();
        m_iopWorker.reset();
        m_iopSubsystem.reset();
        m_iopHost.reset();
#if defined(PLATFORM_VITA)
        m_audioBackend.stopAll();
        m_audioBackend.setAudioReady(false);
#else
        if (IsAudioDeviceReady())
        {
            CloseAudioDevice();
            m_audioBackend.setAudioReady(false);
        }
#endif
        if (m_debugUiInitialized && m_debugUiShutdownCallback)
        {
            m_debugUiShutdownCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = false;
        }

        if (IsWindowReady())
        {
            CloseWindow();
        }

        m_loadedModules.clear();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: unknown" << std::endl;
    }
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModule(std::string_view path, const void *arguments, uint32_t argumentSize)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModule(path, arguments, argumentSize);
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModuleBuffer(guestAddress, arguments, argumentSize);
}

bool PS2Runtime::stopIopModule(int32_t moduleId, int32_t *result)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->stopModule(moduleId, result);
}

ps2x::iop::RpcAbi PS2Runtime::selectIopRpcAbi(const ps2x::iop::RpcAbiRequest &request) const
{
    iopSync();
    return m_iopSubsystem->selectRpcAbi(request);
}

int32_t PS2Runtime::findIopModuleByAddress(uint32_t iopAddress) const noexcept
{
    iopSync();
    return m_iopSubsystem->findModuleByAddress(iopAddress);
}

bool PS2Runtime::canBindIopRpc(uint32_t sid) const noexcept
{
    iopSync();
    return m_iopSubsystem->canBindRpc(sid);
}

ps2x::iop::RpcResult PS2Runtime::handleIopRpc(uint8_t *rdram, R5900Context *ctx, ps2x::iop::RpcRequest request)
{
    iopSync();
    auto scope = m_iopHost->enterCall(ctx, rdram);
    request.callToken = scope.token();
    return m_iopSubsystem->handleRpc(request);
}

void PS2Runtime::notifyIopSifTransfer(uint8_t *rdram, const ps2x::iop::SifTransfer &transfer)
{
    {
        // [legendia] PS2X_RPC_LOG_FROM=<vblank>: EE -> IOP SIF DMA transfers from that vblank on.
        static const uint64_t s_from = std::getenv("PS2X_RPC_LOG_FROM") ? std::strtoull(std::getenv("PS2X_RPC_LOG_FROM"), nullptr, 10) : UINT64_MAX;
        const uint64_t vb = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
        if (vb >= s_from && transfer.phase == ps2x::iop::SifTransferPhase::AfterCopy)
            std::fprintf(stderr, "[sif ee->iop] vblank=%llu src=0x%x dst=0x%x size=0x%x kind=%d\n", static_cast<unsigned long long>(vb),
                         transfer.sourceAddress, transfer.destinationAddress, transfer.size, static_cast<int>(transfer.kind));
    }
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, rdram);
    m_iopSubsystem->onSifTransfer(transfer);
    // [legendia] IOP thread: a request now waits at the IOP, so the next batches run serially (advanceIopEeCycles).
    if (m_iopWorker && m_eeScheduler && m_iopSubsystem->sifBusy())
        m_eeScheduler->setIopBatchEeCycles(EeScheduler::kIopBatchEeCycles);
}

void PS2Runtime::advanceIopEeCycles(uint64_t eeCycles, bool eeIdle) noexcept
{
    if (IopWorker *w = m_iopWorker.get())
    {
        iopSync();
        if (const uint64_t tick = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u; tick / 600u != w->reportedAt)
        {
            // Every 600 vblanks: how the EE's time was split between batches on the IOP thread and batches run here.
            w->reportedAt = tick / 600u;
            const double total = static_cast<double>(w->serialCycles + w->threadCycles);
            std::fprintf(stderr, "[iop thread] vblank=%llu on thread %.1f%% of IOP time (%llu batches), here %.1f%% (%llu batches), EE waited %llu times\n",
                         static_cast<unsigned long long>(tick), total > 0.0 ? 100.0 * w->threadCycles / total : 0.0,
                         static_cast<unsigned long long>(w->threadBatches), total > 0.0 ? 100.0 * w->serialCycles / total : 0.0,
                         static_cast<unsigned long long>(w->serialBatches), static_cast<unsigned long long>(w->waits));
            w->serialBatches = w->serialCycles = w->threadBatches = w->threadCycles = w->waits = 0u;
        }
        // The batch runs here, on the EE thread and exactly as without the thread (the serial batch size), when the
        // EE is waiting on the IOP anyway: it is idle, or a request it sent is still with the IOP's servers (an RPC,
        // a CD read). Handed over, the reply would reach the EE a batch later; thousands of such round trips made
        // the loads take longer. Also when the IOP reboot is pending: the reset reinitialises services that call
        // EE-side code (mcserv's sceMcInit through the host), which only the EE thread may run.
        if (eeIdle || m_iopRebootPendingCycles != 0u || m_iopSubsystem->sifBusy())
        {
            runIopBatch(eeCycles);
            w->aheadCollected += m_iopSubsystem->takeRunAheadEeCycles();
            ++w->serialBatches;
            w->serialCycles += eeCycles;
            if (m_eeScheduler)
                m_eeScheduler->setIopBatchEeCycles(m_iopSubsystem->sifBusy() ? EeScheduler::kIopBatchEeCycles : EeScheduler::s_iopBatchEeCycles);
            return;
        }
        ++w->threadBatches;
        w->threadCycles += eeCycles;
        if (m_eeScheduler)
            m_eeScheduler->setIopBatchEeCycles(EeScheduler::s_iopBatchEeCycles);
        w->jobCycles = eeCycles;
        w->jobVsync = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
        w->inFlight = true;
        w->posted.fetch_add(1u, std::memory_order_seq_cst);
        if (w->sleeping.load(std::memory_order_seq_cst))
            w->posted.notify_one();
        return;
    }
    runIopBatch(eeCycles);
}

void PS2Runtime::runIopBatch(uint64_t eeCycles) noexcept
{
    // [legendia] An IOP reboot (the EE's SIF RESET command) takes time: the IOP runs nothing until it is done,
    // then boots fresh (its sifcmd raises SMFLAG again only then, after the EE has cleared it).
    if (m_iopRebootPendingCycles != 0u)
    {
        if (eeCycles < m_iopRebootPendingCycles)
        {
            m_iopRebootPendingCycles -= eeCycles;
            return;
        }
        eeCycles -= m_iopRebootPendingCycles;
        m_iopRebootPendingCycles = 0u;
        m_iopSubsystem->reset();
    }
    m_iopSubsystem->runEeCycles(eeCycles);
}

void PS2Runtime::scheduleIopReboot(uint64_t eeCycles) noexcept
{
    iopSync();
    m_iopRebootPendingCycles = std::max<uint64_t>(eeCycles, 1u);
}

uint64_t PS2Runtime::takeIopRunAheadEeCycles() noexcept
{
    if (IopWorker *w = m_iopWorker.get())
    {
        // What the batches finished so far returned (collected at the sync points); the batch in flight's comes later.
        const uint64_t ahead = w->aheadCollected;
        w->aheadCollected = 0u;
        return ahead;
    }
    return m_iopSubsystem->takeRunAheadEeCycles();
}

bool PS2Runtime::iopSifBusy() const noexcept
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->sifBusy();
}

bool PS2Runtime::takeIopResetRequest() noexcept
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->takeResetRequest();
}

void PS2Runtime::resetIop()
{
    iopSync();
    m_iopSubsystem->reset();
}

ps2x::iop::DebugSnapshot PS2Runtime::iopDebugSnapshot() const
{
    // Read from the debug panel's thread: not a sync point, so it waits only for the batch in flight to end.
    std::unique_lock<std::mutex> lock;
    if (m_iopWorker)
        lock = std::unique_lock<std::mutex>(m_iopWorker->runMutex);
    return m_iopSubsystem->debugSnapshot();
}

uint32_t PS2Runtime::allocateIopMemory(uint32_t size, uint32_t alignment)
{
    iopSync();
    return m_iopSubsystem ? m_iopSubsystem->allocateMemory(size, alignment) : 0u;
}

bool PS2Runtime::freeIopMemory(uint32_t address)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->freeMemory(address);
}

bool PS2Runtime::readIopMemory(uint32_t address, void *destination, size_t size) const
{
    iopQuiesce(); // also the hash and dump points: they must not change when the IOP's effects reach the EE
    return m_iopSubsystem && m_iopSubsystem->readMemory(address, destination, size);
}

bool PS2Runtime::writeIopMemory(uint32_t address, const void *source, size_t size)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->writeMemory(address, source, size);
}

bool PS2Runtime::zeroIopMemory(uint32_t address, size_t size)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->zeroMemory(address, size);
}

bool PS2Runtime::isIopMemoryRange(uint32_t address, size_t size) const
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->isMemoryRange(address, size);
}

void PS2Runtime::requestStop()
{
    m_stopRequested.store(true, std::memory_order_relaxed);
    if (m_eeScheduler)
    {
        m_eeScheduler->requestStop();
    }
}

bool PS2Runtime::isStopRequested() const
{
    return m_stopRequested.load(std::memory_order_relaxed);
}

EeScheduler &PS2Runtime::eeScheduler()
{
    return *m_eeScheduler;
}

const EeScheduler &PS2Runtime::eeScheduler() const
{
    return *m_eeScheduler;
}

void PS2Runtime::postEeEvent(EeEvent event)
{
    m_eeScheduler->postEvent(event);
}

// [legendia] While > 0, checkpoints never yield (legendia/pc_settings/ calls game functions from a hook, whose C++
// caller must see them return; the cycles stay pending for the next checkpoint after the call).
int g_legendiaNoYield = 0;
EeCpTrace *g_eeCpTrace = nullptr;

bool PS2Runtime::eeCheckpointDueSlow(uint32_t cycles) noexcept
{
    if (g_legendiaNoYield > 0)
    {
        m_eeBlockCycles += cycles;
        return false;
    }
    extern std::atomic<uint64_t> g_eeCpSlowCount;
    g_eeCpSlowCount.store(g_eeCpSlowCount.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    // [legendia] The places of a function's checkpoints, noted while it runs (legendia/model_draw.cpp): the room
    // stays closed meanwhile, so every one of them comes here.
    EeCpTrace *const trace = g_eeCpTrace;
    if (trace != nullptr)
    {
        trace->sum += cycles + m_eeBlockCycles;
        if (trace->n < EeCpTrace::kMax)
            trace->at[trace->n] = trace->sum;
        ++trace->n;
    }
    const bool due = m_eeScheduler->checkpointDue(cycles + takeEeBlockCycles());
    if (due)
        g_legendiaEeYield = true; // [legendia] the generated caller returns now
    else if (trace == nullptr)
        m_eeScheduler->armCheckpointRoom(); // [legendia] the next checkpoints inline (ps2_memory.h)
    return due;
}

[[noreturn]] void PS2Runtime::eeWaitVSyncTicks(uint32_t ticks, uint32_t resumePc)
{
    const uint64_t currentTick = m_eeScheduler->currentVSyncTick();
    const uint64_t waitTicks = std::max<uint64_t>(1u, ticks);
    m_eeScheduler->waitVSync(currentTick + waitTicks - 1u,
                             0,
                             [resumePc](R5900Context &context)
                             {
                                 context.pc = resumePc;
                             });
}

void legendiaNameThread(const wchar_t *name); // below

void PS2Runtime::run()
{
    legendiaNameThread(L"legendia main/host"); // [legendia] the window, input and presentation
    m_stopRequested.store(false, std::memory_order_relaxed);
    ps2_stubs::resetSifState();
    resetIop();
    ps2_stubs::resetAudioStubState();
    ps2_stubs::resetMpegStubState();
    initializeEeKernelState(m_memory.getRDRAM());
    m_cpuContext.r[4] = _mm_setzero_si128();
    m_cpuContext.r[5] = _mm_setzero_si128();
    m_cpuContext.r[29] = _mm_set_epi64x(0, static_cast<int64_t>(PS2_RAM_SIZE - 0x10u));
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);
    m_debugRa.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)), std::memory_order_relaxed);
    m_debugSp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[29], 0)), std::memory_order_relaxed);
    m_debugGp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[28], 0)), std::memory_order_relaxed);

    RUNTIME_LOG("Starting execution at address 0x" << std::hex << m_cpuContext.pc << std::dec);

    // A blank image to use as a framebuffer
#if PS2X_HOST_SDL3
    Texture2D frameTex{}; // not used: the SDL3 host shows frames itself (ShowFrame)
#else
    Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, BLANK);
    Texture2D frameTex = LoadTextureFromImage(blank);
    UnloadImage(blank);
#endif

    std::atomic<bool> gameThreadFinished{false};

    // Rasterize on a GS thread so the EE keeps running while primitives are drawn; PS2X_GS_ASYNC=0 keeps
    // drawing on the game thread.
    {
        const char *asyncSetting = std::getenv("PS2X_GS_ASYNC");
        const char *renderer = std::getenv("PS2X_GS_RENDERER");
        bool parallelGs = false;
#if PS2X_HAS_PARALLEL_GS
        // [legendia] docs/plan.md phase 1b: paraLLEl-GS on the GPU is the default renderer (verified against PCSX2 over the
        // story, docs/journal/graphics.md "Phase 1b: paraLLEl-GS in the game"); PS2X_GS_RENDERER=software selects the software GS, which stays as the reference.
        // PS2X_GS_VERIFY (batch lockstep) and the PS2X_GS_* raster debug tools apply to the software GS only.
        const bool wantSoftware = (renderer && std::strcmp(renderer, "software") == 0) || std::getenv("PS2X_GS_VERIFY");
        if (!wantSoftware)
        {
            auto backend = std::make_unique<GSParallelBackend>();
#if PS2X_HOST_SDL3
            const bool present = !host::headless() && host::window();
            if (present)
                backend->SetPresentWindow(host::window());
#else
            const bool present = false;
#endif
            if (backend->Start())
            {
                m_gs.setRasterBackend(std::move(backend));
                parallelGs = true;
                g_gpuPresents = present;
            }
            else
                std::fprintf(stderr, "[gs] paraLLEl-GS unavailable, using the software GS\n");
        }
#else
        (void)renderer;
#endif
        if (!parallelGs && (!asyncSetting || asyncSetting[0] != '0'))
        {
            auto backend = std::make_unique<GSCpuBackend>();
            backend->SetAsync(true);
            backend->SetDisplayRegisters(&m_memory.gs());
            m_gs.setRasterBackend(std::move(backend));
        }
    }

    std::thread gameThread([&]()
                           {
        ThreadNaming::SetCurrentThreadName("GameThread");
        // [legendia] The EE FPU rounds every result toward zero and has no denormals (PCSX2: EE rounding
        // "Chop", FTZ/DAZ). Host round-to-nearest left values one ULP high, e.g. 1.0f where the game expects
        // 0.99999994f, which changes thresholds in game logic. MXCSR is per thread and all guest EE code runs here.
        _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u /* RZ */ | 0x8000u /* FTZ */ | 0x0040u /* DAZ */);
        std::fesetround(FE_TOWARDZERO);
        try
        {
            m_eeScheduler->reset(m_memory.getRDRAM(), m_cpuContext);
            m_eeScheduler->run();
            uint32_t pc = m_debugPc.load(std::memory_order_relaxed);
            RUNTIME_LOG("Game thread returned. PC=0x" << std::hex << pc
                      << " RA=0x" << static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)) << std::dec << std::endl);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Error during program execution: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::cerr << "Error during program execution: unknown exception" << std::endl;
        }
        gameThreadFinished.store(true, std::memory_order_release); });

    uint64_t tick = 0;
    while (!isStopRequested() && !gameThreadFinished.load(std::memory_order_acquire))
    {
        PS2_IF_AGRESSIVE_LOGS({
            tick++;
            if ((tick % 120) == 0)
            {
                uint64_t curDma = m_memory.dmaStartCount();
                uint64_t curGif = m_memory.gifCopyCount();
                uint64_t curGs = m_memory.gsWriteCount();
                uint64_t curVif = m_memory.vifWriteCount();
                const GSRegisters &gs = m_memory.gs();
                const uint32_t dbgPc = m_debugPc.load(std::memory_order_relaxed);
                const uint32_t dbgRa = m_debugRa.load(std::memory_order_relaxed);
                const uint32_t dbgSp = m_debugSp.load(std::memory_order_relaxed);
                const uint32_t dbgGp = m_debugGp.load(std::memory_order_relaxed);
                const auto eeSnapshot = m_eeScheduler->snapshot();

                RUNTIME_LOG("[run:tick] tick=" << tick
                                               << " pc=0x" << std::hex << dbgPc
                                               << " ra=0x" << dbgRa
                                               << " sp=0x" << dbgSp
                                               << " gp=0x" << dbgGp
                                               << " dispfb1=0x" << gs.dispfb1
                                               << " display1=0x" << gs.display1
                                               << std::dec
                                               << " activeThreads=" << eeSnapshot.threads.size()
                                               << " dma=" << curDma
                                               << " gif=" << curGif
                                               << " gsw=" << curGs
                                               << " vif=" << curVif
                                               << std::endl);

            }
        });
        uint32_t presentWidth = FB_WIDTH;
        uint32_t presentHeight = DEFAULT_DISPLAY_HEIGHT;
#if PS2X_HOST_SDL3
        // [legendia] debug: PS2X_CLOSE_AT=<vblank> closes the game there as the window's close button does (the whole
        // shutdown runs; PS2X_BENCH ends the process without it).
        static const unsigned long long s_closeAt = []() { const char *v = std::getenv("PS2X_CLOSE_AT"); return v ? std::strtoull(v, nullptr, 10) : ~0ull; }();
        static bool s_inputQuit = false; // (the window was closed during the fast input fetch below)
        const auto refreshHostPad = [this]()
        {
            uint8_t padData[32] = {};
            m_padBackend.readState(0, 0, padData, sizeof(padData));
            ps2x::iop::HostPadState host;
            host.buttons = static_cast<uint16_t>(padData[2] | (padData[3] << 8));
            host.rx = padData[4];
            host.ry = padData[5];
            host.lx = padData[6];
            host.ly = padData[7];
            // Debug PS2X_PAD_LAT_LOG=1 (host_pad.h setPadLatencyMark): a new right stick value every 137 ms, each
            // noted with the time it was due, as a press that happened then and is seen when this loop next looks.
            static const bool s_lat = std::getenv("PS2X_PAD_LAT_LOG") != nullptr;
            if (s_lat)
            {
                static const auto s_t0 = std::chrono::steady_clock::now();
                static int64_t s_step = -1;
                const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - s_t0).count();
                const int64_t step = ns / 137000000ll;
                const uint8_t value = static_cast<uint8_t>(0x70u + (step % 32));
                static int64_t s_looks = 0, s_looksAt = 0;
                ++s_looks;
                if (ns - s_looksAt >= 5000000000ll)
                {
                    std::fprintf(stderr, "[pad lat] the host loop looked at the input %.0f times a second\n", static_cast<double>(s_looks) * 1e9 / static_cast<double>(ns - s_looksAt));
                    s_looks = 0;
                    s_looksAt = ns;
                }
                if (step != s_step)
                {
                    s_step = step;
                    ps2x::iop::setPadLatencyMark(value, std::chrono::duration_cast<std::chrono::nanoseconds>(s_t0.time_since_epoch()).count() + step * 137000000ll);
                }
                host.rx = value;
            }
            ps2x::iop::setHostPadState(host);
        };
        if (!host::pumpEvents() || s_inputQuit || g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) >= s_closeAt)
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
        UploadFrame(frameTex, this, presentWidth, presentHeight);
        {
            // The host loop runs at 60 Hz (raylib's SetTargetFPS did this before); the GPU GS presents on its own
            // thread at every guest vblank.
            static auto s_next = std::chrono::steady_clock::now();
            s_next += std::chrono::microseconds(16667);
            const auto now = std::chrono::steady_clock::now();
            static const bool s_unpaced = std::getenv("PS2X_UNPACED") && std::getenv("PS2X_UNPACED")[0] != '0'; // [legendia]
            if (s_next > now && !s_unpaced)
            {
                // [legendia] The player's input is fetched every 2 ms while this loop waits for its next turn (it was
                // once per turn, so a press was up to 16.7 ms old before anything could look at it).
                static const bool s_slowInput = std::getenv("PS2X_INPUT_60HZ") != nullptr; // debug: as before
                while (!s_slowInput && !s_inputQuit)
                {
                    const auto t = std::chrono::steady_clock::now();
                    if (s_next - t <= std::chrono::microseconds(2500))
                        break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (!host::pumpEvents())
                        s_inputQuit = true;
                    refreshHostPad();
                }
                std::this_thread::sleep_until(s_next);
            }
            else if (now - s_next > std::chrono::milliseconds(100))
                s_next = now;
        }
#else
        UploadFrame(frameTex, this, presentWidth, presentHeight);

        BeginDrawing();
        ClearBackground(BLACK);
        const float srcWidth = static_cast<float>(std::max<uint32_t>(1u, presentWidth));
        const float srcHeight = static_cast<float>(std::max<uint32_t>(1u, presentHeight));
        const float screenWidth = static_cast<float>(GetScreenWidth());
        const float screenHeight = static_cast<float>(GetScreenHeight());
        // [legendia] The GS always spreads DISPLAY.DW (2560 clocks) over the full TV width, whatever MAGH says:
        // a 512-wide mode (MAGH=4) fills the screen just like 640 (MAGH=3). Present every mode at 640 logical width.
        const float logicalWidth = std::max(srcWidth, 640.0f);
        const float scale = std::min(screenWidth / logicalWidth, screenHeight / srcHeight);
        const float dstWidth = logicalWidth * scale;
        const float dstHeight = srcHeight * scale;
        const Rectangle srcRect{0.0f, 0.0f, srcWidth, srcHeight};
        const Rectangle dstRect{
            (screenWidth - dstWidth) * 0.5f,
            (screenHeight - dstHeight) * 0.5f,
            dstWidth,
            dstHeight};
        DrawTexturePro(frameTex, srcRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        if (m_debugUiInitialized && m_debugUiDrawCallback)
        {
            m_debugUiDrawCallback(*this, m_debugUiUserData);
        }
        EndDrawing();
#endif

        {
            // [legendia] PS2X_SCREENSHOT_EVERY=N saves shot_<frame>.png every N presented frames (working directory).
            static const int s_shotEvery = []()
            {
                const char *value = std::getenv("PS2X_SCREENSHOT_EVERY");
                return value ? std::atoi(value) : 0;
            }();
            static uint64_t s_presentedFrames = 0;
            ++s_presentedFrames;
            g_legendiaPresentedFrames.store(s_presentedFrames, std::memory_order_relaxed);
            {
                // [legendia] Feed the host keyboard/gamepad to the IOP's emulated DualShock 2 (SIO2 port 0).
                // PS2X_AUTOPAD=<frame>:<hexmask>:<frames>,... presses the DualShock buttons in <hexmask>
                // (e.g. 8 = START, 4000 = CROSS) at presented frame <frame> for <frames> frames, for scripted tests.
                static const std::vector<std::array<uint64_t, 3>> s_autopad = []()
                {
                    std::vector<std::array<uint64_t, 3>> out;
                    const char *v = std::getenv("PS2X_AUTOPAD");
                    std::string str = v ? v : "";
                    size_t start = 0;
                    while (start < str.size())
                    {
                        size_t comma = str.find(',', start);
                        const std::string item = str.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                        unsigned long long f = 0, m = 0, n = 0;
                        if (std::sscanf(item.c_str(), "%llu:%llx:%llu", &f, &m, &n) == 3)
                            out.push_back({f, m, n});
                        if (comma == std::string::npos)
                            break;
                        start = comma + 1;
                    }
                    return out;
                }();
                // [legendia] PS2X_AUTOPAD_VSYNC=1 counts the script in guest vblanks instead of presented frames, so the
                // same presses land at the same game time whatever the emulation speed (repeatable benchmarks).
                static const bool s_autopadVsync = std::getenv("PS2X_AUTOPAD_VSYNC") != nullptr;
                const uint64_t padClock = s_autopadVsync ? m_eeScheduler->currentVSyncTick() : s_presentedFrames;
                uint16_t scripted = 0;
                for (const auto &press : s_autopad)
                    if (padClock >= press[0] && padClock < press[0] + press[2])
                        scripted = static_cast<uint16_t>(scripted | static_cast<uint16_t>(press[1]));
                {
                    // [legendia] PS2X_BENCH=<a>,<b>: host seconds from guest vblank a to b, printed, then the runner exits.
                    static const std::array<uint64_t, 2> s_bench = []()
                    {
                        std::array<uint64_t, 2> r{0u, 0u};
                        if (const char *v = std::getenv("PS2X_BENCH"))
                        {
                            unsigned long long a = 0, b = 0;
                            if (std::sscanf(v, "%llu,%llu", &a, &b) == 2)
                                r = {a, b};
                        }
                        return r;
                    }();
                    static std::chrono::steady_clock::time_point s_benchStart{};
                    static bool s_benchStarted = false;
                    if (s_bench[1] > s_bench[0])
                    {
                        const uint64_t tick = m_eeScheduler->currentVSyncTick();
                        if (!s_benchStarted && tick >= s_bench[0])
                        {
                            s_benchStarted = true;
                            s_benchStart = std::chrono::steady_clock::now();
                        }
                        else if (s_benchStarted && tick >= s_bench[1])
                        {
                            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_benchStart).count();
                            std::fprintf(stderr, "[bench] vblank %llu..%llu: %.2f s, %.2f vblank/s\n", static_cast<unsigned long long>(s_bench[0]),
                                         static_cast<unsigned long long>(tick), secs, static_cast<double>(tick - s_bench[0]) / secs);
                            // The vblank's marker (vsyncTick, [gshash]) may still be in the feed queue: let it run first,
                            // so the last hash line is printed as with the synchronous feed.
                            const auto waitStart = std::chrono::steady_clock::now();
                            while (m_memory.gs().vsyncTick.load(std::memory_order_acquire) < tick &&
                                   std::chrono::steady_clock::now() - waitStart < std::chrono::seconds(10))
                                std::this_thread::yield();
                            m_memory.syncFeed(PS2Memory::FeedSync::Sync);
                            std::fflush(stderr);
                            std::_Exit(0);
                        }
                    }
                }
                {
                    // [legendia] PS2X_PADCTL=<file>: live pad control for driving a headless run from outside. The file
                    // holds lines "<hexmask> <vblanks>" (0 = release); they run one after another from the moment the
                    // file is seen, and the runner deletes it once read. Checked every 10 presented frames.
                    static const char *s_padCtl = std::getenv("PS2X_PADCTL");
                    static std::vector<std::pair<uint16_t, uint64_t>> s_ctlQueue;
                    static uint64_t s_ctlUntil = 0;
                    static uint16_t s_ctlMask = 0;
                    const uint64_t tick = m_eeScheduler->currentVSyncTick();
                    if (s_padCtl && (s_presentedFrames % 10u) == 0u)
                    {
                        std::FILE *f = std::fopen(s_padCtl, "rb");
                        if (f)
                        {
                            // A file starting with "dump" writes EE RAM to <file>.ram instead (debug).
                            char head[5] = {};
                            if (std::fread(head, 1, 4, f) == 4 && std::strcmp(head, "dump") == 0)
                            {
                                std::fclose(f);
                                std::remove(s_padCtl);
                                if (std::FILE *o = std::fopen((std::string(s_padCtl) + ".ram").c_str(), "wb"))
                                {
                                    std::fwrite(m_memory.getRDRAM(), 1, PS2_RAM_SIZE, o);
                                    std::fclose(o);
                                }
                                std::fprintf(stderr, "[padctl] vblank %llu: RAM dumped\n", static_cast<unsigned long long>(tick));
                                f = nullptr;
                            }
                            else
                                std::rewind(f);
                        }
                        if (f)
                        {
                            unsigned int m = 0;
                            unsigned long long n = 0;
                            while (std::fscanf(f, "%x %llu", &m, &n) == 2)
                                s_ctlQueue.emplace_back(static_cast<uint16_t>(m), n);
                            std::fclose(f);
                            std::remove(s_padCtl);
                            std::fprintf(stderr, "[padctl] vblank %llu: %zu steps queued\n", static_cast<unsigned long long>(tick),
                                         s_ctlQueue.size());
                        }
                    }
                    if (tick >= s_ctlUntil)
                    {
                        s_ctlMask = 0;
                        if (!s_ctlQueue.empty())
                        {
                            s_ctlMask = s_ctlQueue.front().first;
                            s_ctlUntil = tick + s_ctlQueue.front().second;
                            s_ctlQueue.erase(s_ctlQueue.begin());
                        }
                    }
                    scripted = static_cast<uint16_t>(scripted | s_ctlMask);
                }
                extern void legendiaSetScriptedPadPress(uint16_t pressedMask);
                legendiaSetScriptedPadPress(scripted);
                refreshHostPad();
            }
            {
                // [legendia] PS2X_DUMP_RAM_WHEN=<hexaddr>:<hexvalue> dumps ram_dump.bin + spr_dump.bin once the
                // 32-bit guest word at <hexaddr> equals <hexvalue> (checked once per presented frame).
                static bool s_dumped = false;
                static const char *s_cond = std::getenv("PS2X_DUMP_RAM_WHEN") ? std::getenv("PS2X_DUMP_RAM_WHEN")
                                            : (std::getenv("PS2X_DUMP_RAM_AT_FRAME") ? "0:ffffffff" : nullptr);
                if (s_cond && !s_dumped)
                {
                    const char *colon = std::strchr(s_cond, ':');
                    if (colon)
                    {
                        const uint32_t addr = static_cast<uint32_t>(std::strtoul(s_cond, nullptr, 16)) & PS2_RAM_MASK;
                        const uint32_t want = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 16));
                        uint32_t have = 0;
                        std::memcpy(&have, m_memory.getRDRAM() + addr, 4);
                        if (have == want ||
                            (std::getenv("PS2X_DUMP_RAM_AT_FRAME") && s_presentedFrames == std::strtoull(std::getenv("PS2X_DUMP_RAM_AT_FRAME"), nullptr, 10)))
                        {
                            s_dumped = true;
                            if (FILE *f = std::fopen("ram_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getRDRAM(), 1, PS2_RAM_SIZE, f);
                                std::fclose(f);
                            }
                            if (m_boundGSVram)
                                if (FILE *f = std::fopen("vram_dump.bin", "wb"))
                                {
                                    std::fwrite(m_boundGSVram, 1, PS2_GS_VRAM_SIZE, f);
                                    std::fclose(f);
                                }
                            m_memory.syncFeed(PS2Memory::FeedSync::Sync);
                            if (FILE *f = std::fopen("vu1_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getVU1Data(), 1, PS2_VU1_DATA_SIZE, f);
                                std::fclose(f);
                            }
                            if (FILE *f = std::fopen("vu1code_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getVU1Code(), 1, PS2_VU1_CODE_SIZE, f);
                                std::fclose(f);
                            }
                            if (FILE *f = std::fopen("spr_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getScratchpad(), 1, PS2_SCRATCHPAD_SIZE, f);
                                std::fclose(f);
                            }
                            if (m_iopSubsystem) // [legendia] IOP RAM (2 MB) for driver state comparisons
                            {
                                std::vector<uint8_t> iop(0x200000u);
                                std::unique_lock<std::mutex> iopLock; // this thread is not a sync point
                                if (m_iopWorker)
                                    iopLock = std::unique_lock<std::mutex>(m_iopWorker->runMutex);
                                if (m_iopSubsystem->readMemory(0u, iop.data(), iop.size()))
                                    if (FILE *f = std::fopen("iop_dump.bin", "wb"))
                                    {
                                        std::fwrite(iop.data(), 1, iop.size(), f);
                                        std::fclose(f);
                                    }
                            }
                            if (m_eeScheduler) // [legendia] EE thread/semaphore state next to the RAM dump
                            {
                                const EeKernelSnapshot snap = m_eeScheduler->snapshot();
                                if (FILE *f = std::fopen("threads.txt", "w"))
                                {
                                    std::fprintf(f, "running=%d eeCycle=%llu\n", snap.runningThreadId, static_cast<unsigned long long>(snap.eeCycle));
                                    for (const EeThreadSnapshot &t : snap.threads)
                                        std::fprintf(f, "thread %d pc=0x%x ra=0x%x sp=0x%x entry=0x%x prio=%d/%d status=%d wait=%d waitId=%d suspend=%d wakeups=%u depth=%u\n",
                                                     t.id, t.pc, t.ra, t.sp, t.entry, t.currentPriority, t.initialPriority, static_cast<int>(t.status),
                                                     static_cast<int>(t.waitReason), t.waitId, t.suspendCount, t.wakeupCount, t.invocationDepth);
                                    for (const EeSemaphoreSnapshot &sem : snap.semaphores)
                                        std::fprintf(f, "sema %d count=%d max=%d\n", sem.id, sem.count, sem.maxCount);
                                    std::fclose(f);
                                }
                            }
                            std::cerr << "[dump] RAM dumped at presented frame " << s_presentedFrames << std::endl;
                        }
                    }
                }
            }
            if ((s_presentedFrames % 60u) == 0u)
            {
                extern void legendiaDumpGsPrimStats(uint64_t frame);
                legendiaDumpGsPrimStats(s_presentedFrames);
            }
            // [legendia] PS2X_SCREENSHOT_VSYNC=1: every N guest vblanks instead, named shot_vNNNNNN.png by vblank, so
            // shots of scripted runs line up with PS2X_AUTOPAD_VSYNC whatever the emulation speed.
            static const bool s_shotVsync = std::getenv("PS2X_SCREENSHOT_VSYNC") != nullptr;
            static uint64_t s_lastShotTick = 0;
            const uint64_t shotTick = m_eeScheduler->currentVSyncTick();
            // PS2X_SCREENSHOT_FROM=<vblank>: no shots before that vblank (dense shots of one moment).
            static const uint64_t s_shotFrom = []() { const char *v = std::getenv("PS2X_SCREENSHOT_FROM"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
            const bool shotDue = s_shotEvery > 0 && shotTick >= s_shotFrom &&
                                 (s_shotVsync ? (shotTick / static_cast<uint64_t>(s_shotEvery) != s_lastShotTick / static_cast<uint64_t>(s_shotEvery))
                                              : (s_presentedFrames % static_cast<uint64_t>(s_shotEvery)) == 0u);
            if (s_shotVsync)
                s_lastShotTick = shotTick;
            if (shotDue)
            {
                char name[64];
                if (s_shotVsync)
                    std::snprintf(name, sizeof(name), "shot_v%06llu.png", static_cast<unsigned long long>(shotTick));
                else
                    std::snprintf(name, sizeof(name), "shot_%06llu.png", static_cast<unsigned long long>(s_presentedFrames));
#if PS2X_HOST_SDL3
                // The latest latched frame at its own size (the window shows it scaled to 640 logical width).
                if (!g_lastFrame.empty())
                {
                    Image shot{g_lastFrame.data(), static_cast<int>(g_lastFrameWidth), static_cast<int>(g_lastFrameHeight), 1,
                               PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
                    ExportImage(shot, name);
                }
#else
                // TakeScreenshot() scales by the monitor DPI and reads past the real framebuffer; read it 1:1 instead.
                const int w = GetRenderWidth();
                const int h = GetRenderHeight();
                unsigned char *pixels = rlReadScreenPixels(w, h);
                Image shot{pixels, w, h, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
                ExportImage(shot, name);
                RL_FREE(pixels);
#endif
            }
        }

#if !PS2X_HOST_SDL3
        if (WindowShouldClose())
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
#endif
    }

    requestStop();
    if (gameThread.joinable())
    {
        gameThread.join();
    }

    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }
#if PS2X_HOST_SDL3
    // The GS backend (and its swapchain on the window) goes before the window.
    m_memory.stopFeedThread();
    m_gs.setRasterBackend(nullptr);
    host::shutdown();
#else
    UnloadTexture(frameTex);
    CloseWindow();
#endif

    RUNTIME_LOG("[run] exiting loop");
}

// [legendia] A name for the current thread (Windows thread description): per-thread measurements tell the EE thread,
// the VU1/feed thread and the GS worker apart by it (scripts/perf/sampler/threadtimes).
#if defined(_WIN32)
extern "C" __declspec(dllimport) long __stdcall SetThreadDescription(void *thread, const wchar_t *description);
extern "C" __declspec(dllimport) void *__stdcall GetCurrentThread();
#endif
void legendiaNameThread(const wchar_t *name)
{
#if defined(_WIN32)
    SetThreadDescription(GetCurrentThread(), name);
#else
    (void)name;
#endif
}
