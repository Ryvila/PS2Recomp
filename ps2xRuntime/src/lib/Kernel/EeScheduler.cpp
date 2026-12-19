#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "runtime/ee_scheduler.h"

#include "ps2_log.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

#if defined(_WIN32)
extern "C"
{
    __declspec(dllimport) void *__stdcall CreateWaitableTimerExW(void *attributes, const wchar_t *name, unsigned long flags, unsigned long access);
    __declspec(dllimport) int __stdcall SetWaitableTimer(void *timer, const long long *dueTime, long period, void *routine, void *arg, int resume);
    __declspec(dllimport) void *__stdcall CreateEventW(void *attributes, int manualReset, int initialState, const wchar_t *name);
    __declspec(dllimport) int __stdcall SetEvent(void *event);
    __declspec(dllimport) unsigned long __stdcall WaitForMultipleObjects(unsigned long count, void *const *handles, int waitAll, unsigned long milliseconds);
}
#endif

namespace
{
    // [legendia] The pacing wait's clock: a high-resolution waitable timer (Windows 10 1803 and later) and an event
    // the posters signal, waited on together. A condition variable's timed wait wakes as coarsely as the system
    // timer (late by 0.56 ms on average and up to 2 ms, measured 2026-12-13), which at 120 frames per second is a
    // quarter of a frame; the timer wakes within a fraction of that without keeping a core busy.
    // PS2X_PACE_TIMER=0 goes back to the condition variable (comparison).
    struct PaceTimer
    {
        void *timer = nullptr;
        void *wake = nullptr;
        PaceTimer()
        {
#if defined(_WIN32)
            const char *v = std::getenv("PS2X_PACE_TIMER");
            if (v && v[0] == '0')
                return;
            timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2u /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, 0x1F0003u /* TIMER_ALL_ACCESS */);
            wake = CreateEventW(nullptr, 0 /* auto reset */, 0, nullptr);
            if (!timer || !wake)
                timer = wake = nullptr;
#endif
        }
    };
    PaceTimer &paceTimer()
    {
        static PaceTimer s_timer;
        return s_timer;
    }
    // After an event is queued or a stop is asked for (the queue's mutex released): ends a pacing wait.
    void paceWake()
    {
#if defined(_WIN32)
        if (void *wake = paceTimer().wake)
            SetEvent(wake);
#endif
    }

    // [legendia] Measurement: PS2X_UNPACED=1 drops the real-time pacing (events fire at their guest cycle without
    // waiting for the host clock, idle waits skip straight to the next deadline). Guest timing is unchanged, so a
    // deterministic game gives the same frames, only faster; it shows the headroom above 60 vblank/s.
    bool unpaced()
    {
        static const bool s_unpaced = [] { const char *v = std::getenv("PS2X_UNPACED"); return v && v[0] && v[0] != '0'; }();
        return s_unpaced;
    }
    // [legendia] debug: PS2X_SCHED_LOG=1 prints once a second where the EE thread's idle time goes.
    struct SchedLog
    {
        bool on = std::getenv("PS2X_SCHED_LOG") != nullptr;
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        uint64_t waits = 0, waitNs = 0, skipCycles = 0, catchupNs = 0, signaled = 0, vblanks = 0, timerWaits = 0;
        uint64_t paceWaits = 0, paceNs = 0; // [legendia] sleeps before a vblank (real-time pacing)
        uint64_t pendingCalls = 0, irqIntc[32] = {}, irqDmac[32] = {}; // [legendia] event path load
        void report(uint64_t eeCycle)
        {
            const auto now = std::chrono::steady_clock::now();
            if (now - last < std::chrono::seconds(1))
                return;
            const double secs = std::chrono::duration<double>(now - last).count();
            static uint64_t lastCycle = 0;
            std::fprintf(stderr, "[sched] waits=%.0f/s idle=%.1f%% signaled=%.0f/s timerWaits=%.0f/s skipped=%.1fM cyc/s catchup=%.1f%% eeCycles=%.1fM/s vblanks=%.1f/s pace=%.0f/s %.1f%%\n",
                         waits / secs, 100.0 * waitNs / 1e9 / secs, signaled / secs, timerWaits / secs, skipCycles / 1e6 / secs,
                         100.0 * catchupNs / 1e9 / secs, (eeCycle - lastCycle) / 1e6 / secs, vblanks / secs,
                         paceWaits / secs, 100.0 * paceNs / 1e9 / secs);
            std::fprintf(stderr, "[sched]   events=%.0f/s", pendingCalls / secs);
            for (int i = 0; i < 32; ++i)
                if (irqIntc[i])
                    std::fprintf(stderr, " intc%d=%.0f/s", i, irqIntc[i] / secs);
            for (int i = 0; i < 32; ++i)
                if (irqDmac[i])
                    std::fprintf(stderr, " dmac%d=%.0f/s", i, irqDmac[i] / secs);
            std::fputc(10, stderr);
            paceWaits = paceNs = pendingCalls = 0;
            std::fill(std::begin(irqIntc), std::end(irqIntc), 0ull);
            std::fill(std::begin(irqDmac), std::end(irqDmac), 0ull);
            lastCycle = eeCycle;
            waits = waitNs = skipCycles = catchupNs = signaled = vblanks = timerWaits = 0;
            last = now;
        }
    };
    SchedLog &schedLog()
    {
        static SchedLog log;
        return log;
    }
}

namespace
{
    constexpr int KE_OK = 0;
    constexpr int KE_ERROR = -1;
    constexpr int KE_ILLEGAL_PRIORITY = -403;
    constexpr int KE_ILLEGAL_THID = -406;
    constexpr int KE_UNKNOWN_THID = -407;
    constexpr int KE_UNKNOWN_SEMID = -408;
    constexpr int KE_UNKNOWN_EVFID = -409;
    constexpr int KE_DORMANT = -413;
    constexpr int KE_NOT_DORMANT = -414;
    constexpr int KE_NOT_SUSPEND = -415;
    constexpr int KE_NOT_WAIT = -416;
    constexpr int KE_RELEASE_WAIT = -418;
    constexpr int KE_SEMA_ZERO = -419;
    constexpr int KE_SEMA_OVF = -420;
    constexpr int KE_EVF_COND = -421;
    constexpr int KE_WAIT_DELETE = -425;

    constexpr uint32_t WEF_OR = 0x01u;
    constexpr uint32_t WEF_CLEAR = 0x10u;
    constexpr uint32_t WEF_CLEAR_ALL = 0x20u;
    constexpr auto kVBlankPeriod = std::chrono::microseconds(16667);
    constexpr auto kVBlankDuration = std::chrono::microseconds(500);
    constexpr uint64_t kAlarmTickMicroseconds = 64u;
    constexpr uint32_t kDebugPublishDispatchInterval = 4096u;

    constexpr uint64_t microsecondsToEeCycles(uint64_t microseconds)
    {
        return (microseconds * EeScheduler::kEeClockHz + 999999ull) / 1000000ull;
    }

    std::chrono::nanoseconds eeCyclesToHostDuration(uint64_t cycles)
    {
        constexpr uint64_t kNanosecondsPerSecond = 1000000000ull;
        const uint64_t wholeSeconds = cycles / EeScheduler::kEeClockHz;
        const uint64_t remainingCycles = cycles % EeScheduler::kEeClockHz;
        const uint64_t remainingNanoseconds = (remainingCycles * kNanosecondsPerSecond + EeScheduler::kEeClockHz - 1u) / EeScheduler::kEeClockHz;
        return std::chrono::seconds(wholeSeconds) + std::chrono::nanoseconds(remainingNanoseconds);
    }

    constexpr uint64_t kVBlankPeriodCycles = microsecondsToEeCycles(16667u);
    constexpr uint64_t kVBlankDurationCycles = microsecondsToEeCycles(500u);
    constexpr uint64_t kAlarmTickCycles = microsecondsToEeCycles(kAlarmTickMicroseconds);

    template <typename Map>
    int allocatePositiveId(int &nextId, const Map &objects)
    {
        const int first = std::max(1, nextId);
        int candidate = first;
        do
        {
            if (!objects.contains(candidate))
            {
                nextId = (candidate == std::numeric_limits<int>::max()) ? 1 : candidate + 1;
                return candidate;
            }
            candidate = (candidate == std::numeric_limits<int>::max()) ? 1 : candidate + 1;
        } while (candidate != first);
        return 0;
    }
}

EeScheduler::EeScheduler(PS2Runtime &runtime)
    : m_runtime(runtime)
{
}

EeScheduler::~EeScheduler()
{
    requestStop();
}

std::atomic<uint64_t> g_legendiaVsyncTickForDebug{0}; // [legendia] the vblank count for debug code without the scheduler
std::atomic<int64_t> g_legendiaFeedLagNs{0}; // [legendia] see the VBlankStart event
std::atomic<uint64_t> g_legendiaFeedLagCount{0};

void EeScheduler::reset(uint8_t *rdram, const R5900Context &mainContext)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    m_executorThread = std::this_thread::get_id();
    m_rdram = rdram;
    m_readyQueues = {};
    m_threads.clear();
    m_semaphores.clear();
    m_eventFlags.clear();
    m_alarms.clear();
    m_intcHandlers.clear();
    m_dmacHandlers.clear();
    m_irqHandlersByCauseValid[0] = m_irqHandlersByCauseValid[1] = false;
    m_nextThreadId = kFirstThreadId;
    m_nextInvocationThreadId = -1;
    m_nextSemaphoreId = 1;
    m_nextEventFlagId = 1;
    m_nextAlarmId = 1;
    m_nextIntcHandlerId = 1;
    m_nextDmacHandlerId = 1;
    m_intcHeadOrder = 0;
    m_intcTailOrder = 1000;
    m_dmacHeadOrder = 0;
    m_dmacTailOrder = 1000;
    // [legendia] INTC_MASK lives in PS2Memory (guest-visible register, 0 after reset as on the hardware: a cause
    // is enabled by EnableIntc or a guest write). m_enabledIntcMask is unused.
    m_runtime.memory().resetIntc();
    m_enabledDmacMask = 0xFFFFFFFFu;
    m_currentThreadId = 0;
    m_rescheduleRequested = false;
    m_timeSliceExpired = false;
    m_insideInterrupt = false;
    m_pendingEeTimerInterrupts = 0u;
    m_eeCycle = 0u;
    m_iopPendingEeCycles = 0u;
    m_sliceEndCycle = kDefaultTimeSliceCycles;
    m_stopRequested.store(false, std::memory_order_release);
    m_checkpointPending.store(false, std::memory_order_release);
    m_debugPublishCountdown = 0u;
    {
        std::lock_guard lock(m_eventMutex);
        m_events.clear();
        m_eventCount.store(0u, std::memory_order_seq_cst);
        m_deadlines.clear();
        m_pendingInvocations.clear();
    }
    m_eventSequence = 0;
    m_invocationSequence = 0;
    m_vsyncTick = 0;
    m_vsyncFlagAddress = 0;
    m_vsyncTickAddress = 0;
    m_gsVSyncCallback = 0;
    m_gsVSyncCallbackGp = 0;
    m_gsVSyncCallbackSp = 0;
    m_runtime.memory().gs().vsyncTick.store(0u, std::memory_order_release);
    m_runtime.memory().resetEeTimers();

    GuestThread main{};
    main.id = kMainThreadId;
    main.context = mainContext;
    main.entry = mainContext.pc;
    // $sp is live execution state, not the stable initial stack descriptor
    // returned by ReferThreadStatus. SetupThread records that metadata.
    main.stack = 0u;
    main.gp = getRegU32(&mainContext, 28);
    main.initialPriority = 0;
    main.currentPriority = 0;
    main.status = EeThreadStatus::Ready;
    m_threads.emplace(main.id, std::move(main));
    m_readyQueues[0].push_back(kMainThreadId);
    scheduleEvent(m_eeCycle + kVBlankPeriodCycles,
                  std::chrono::steady_clock::now() + kVBlankPeriod,
                  EeEvent{EeEventType::VBlankStart, 0, 0});
    {
        // [legendia] The frame clock (PS2X_FPS, legendia/fps60.cpp): tick k at base + k * kEeClockHz / fps.
        extern uint32_t legendiaFrameClockConfigured();
        if (const uint32_t hz = legendiaFrameClockConfigured())
        {
            m_frameTickBaseCycle = m_eeCycle;
            m_frameTickIndex = 1u;
            scheduleEvent(m_frameTickBaseCycle + kEeClockHz / hz, std::chrono::steady_clock::now(),
                          EeEvent{EeEventType::FrameTick, 0, 0});
        }
    }
    publishSnapshot();
    flushSnapshot();
}

// [legendia] The inline checkpoint's room (ps2_memory.h). g_eeCpScheduler: the scheduler whose EE thread may fold.
uint64_t g_eeCpAcc = 0u;
uint64_t g_eeCpFolded = 0u; // [legendia] (legendia/model_draw.cpp, PS2X_MODEL_ITEMS_CHECK: what a call cost)
uint64_t g_eeCpLimit = 0u;
static EeScheduler *g_eeCpScheduler = nullptr;
static thread_local bool t_eeCpOwner = false;
static const bool s_eeCpRoomOn = []()
{
    const char *v = std::getenv("PS2X_EE_CP_ROOM");
    return !(v && v[0] == '0');
}();
// [legendia] For the [perf] line: slow checkpoints (a full decision), rooms opened, and folds checkpointFast refused.
std::atomic<uint64_t> g_eeCpSlowCount{0};
std::atomic<uint64_t> g_eeCpArmCount{0};
std::atomic<uint64_t> g_eeCpFoldFailCount{0};

void EeScheduler::run()
{
    assertExecutor();
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia EE"); // [legendia] for per-thread measurements (scripts/perf/sampler/threadtimes)
    }
    m_running.store(true, std::memory_order_release);
    // [legendia] This thread runs the guest: the inline checkpoint's room is its own (ps2_memory.h).
    t_eeCpOwner = true;
    g_eeCpScheduler = this;
    g_eeCpAcc = 0u;
    g_eeCpLimit = 0u;

    while (!m_stopRequested.load(std::memory_order_acquire))
    {
        processPendingEvents();
        if (m_stopRequested.load(std::memory_order_acquire))
        {
            break;
        }

        if (m_currentThreadId == 0)
        {
            GuestThread *next = selectReady();
            if (!next && m_pendingInvocations.empty())
            {
                copyMainContextToRuntime();
                publishIdleDebugContext();
                flushSnapshot();
                waitForEvent();
                continue;
            }
            if (next)
            {
                makeRunning(*next);
            }
            else
            {
                GuestThread *owner = &acquireInvocationThread();
                GuestInvocation invocation = std::move(m_pendingInvocations.front());
                m_pendingInvocations.pop_front();
                owner->status = EeThreadStatus::Running;
                m_currentThreadId = owner->id;
                renewTimeSlice();
                if (getRegU32(&invocation.context, 29) == 0u)
                {
                    SET_GPR_U32(&invocation.context, 29, invocationStackTop());
                }
                owner->invocations.push_back(std::move(invocation));
            }
        }

        GuestThread *running = currentThread();
        assert(running != nullptr);
        if (running->resumeCompletion)
        {
            auto completion = std::move(running->resumeCompletion);
            running->resumeCompletion = {};
            try
            {
                completion(running->activeContext());
            }
            catch (const EeDispatcherTransfer &)
            {
            }
            if (m_currentThreadId == 0)
            {
                continue;
            }
        }
        R5900Context &context = running->activeContext();
        if (m_debugPublishCountdown == 0u)
        {
            copyMainContextToRuntime();
            publishSnapshot();
            m_debugPublishCountdown = kDebugPublishDispatchInterval - 1u;
        }
        else
        {
            --m_debugPublishCountdown;
        }

        publishDebugContext(context);

        if (context.pc == 0u)
        {
            if (!running->invocations.empty())
            {
                GuestInvocation completed = std::move(running->invocations.back());
                running->invocations.pop_back();
                if (completed.onComplete)
                {
                    try
                    {
                        completed.onComplete(completed.context, running->activeContext());
                    }
                    catch (const EeDispatcherTransfer &)
                    {
                    }
                }
                // [legendia] A suspend aimed at this thread while an interrupt ran on top of it (iSuspendThread from
                // that interrupt) takes effect now that the interrupt has returned (see suspendThread).
                if (running->invocations.empty() && running->suspendCount != 0u && running->status == EeThreadStatus::Running &&
                    m_currentThreadId == running->id)
                {
                    running->status = EeThreadStatus::Suspended;
                    m_currentThreadId = 0;
                    publishSnapshot();
                }
                // A switch requested during the interrupt happens now that it has returned.
                else if (completed.kind == GuestInvocationKind::Interrupt)
                    applyPendingPreemption();
                continue;
            }
            // Returning from the entry point is a normal exit, but a null call or corrupt $ra lands here too.
            if (running->id > 0)
                std::cerr << "[EeScheduler] thread " << running->id << " reached pc=0 from branch_pc=0x" << std::hex
                      << context.branch_pc << " ra=0x" << getRegU32(&context, 31) << std::dec
                      << "; treating as thread exit" << std::endl;
            makeDormant(*running);
            m_currentThreadId = 0;
            copyMainContextToRuntime();
            publishIdleDebugContext();
            publishSnapshot();
            continue;
        }

        if (!m_pendingInvocations.empty() && running->invocations.empty())
        {
            GuestInvocation invocation = std::move(m_pendingInvocations.front());
            m_pendingInvocations.pop_front();
            if (getRegU32(&invocation.context, 29) == 0u)
            {
                SET_GPR_U32(&invocation.context, 29, invocationStackTop());
            }
            running->invocations.push_back(std::move(invocation));
            continue;
        }

        if (!m_runtime.hasFunction(context.pc))
        {
            if (!running->invocations.empty())
            {
                context.pc = 0u;
            }
            else
            {
                m_runtime.reportMissingFunction(m_rdram,
                                                &context,
                                                context.pc,
                                                context.pc,
                                                PS2Runtime::GuestBranchKind::DirectJump,
                                                "EE scheduler");
                makeDormant(*running);
                m_currentThreadId = 0;
            }
            continue;
        }
        PS2Runtime::RecompiledFunction function = m_runtime.lookupFunction(context.pc);

        if (checkpointDue(m_runtime.takeEeBlockCycles()))
        {
            continue;
        }

        try
        {
            m_insideInterrupt = !running->invocations.empty() && running->invocations.back().kind == GuestInvocationKind::Interrupt;
            m_guestExecuting.store(true, std::memory_order_release);
            {
                extern void legendiaClearEeYield() noexcept;
                legendiaClearEeYield(); // [legendia] a new run starts; earlier yields have been unwound
            }
            function(m_rdram, &context, &m_runtime);
            m_guestExecuting.store(false, std::memory_order_release);
            m_insideInterrupt = false;
        }
        catch (const EeDispatcherTransfer &)
        {
            m_guestExecuting.store(false, std::memory_order_release);
            m_insideInterrupt = false;
        }
        catch (...)
        {
            m_guestExecuting.store(false, std::memory_order_release);
            m_running.store(false, std::memory_order_release);
            publishSnapshot();
            throw;
        }

        processPendingEvents();
        if (m_rescheduleRequested && m_currentThreadId != 0 &&
            !(currentThread()->invocations.size() != 0u &&
              currentThread()->invocations.back().kind == GuestInvocationKind::Interrupt)) // [legendia] see applyPendingPreemption
        {
            GuestThread *preempted = currentThread();
            assert(preempted != nullptr);
            enqueueReady(*preempted, !m_timeSliceExpired);
            m_currentThreadId = 0;
            m_rescheduleRequested = false;
            m_timeSliceExpired = false;
        }
    }

    m_guestExecuting.store(false, std::memory_order_release);
    m_running.store(false, std::memory_order_release);
    copyMainContextToRuntime();
    publishSnapshot();
}

void EeScheduler::requestStop()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    m_stopRequested.store(true, std::memory_order_release);
    m_checkpointPending.store(true, std::memory_order_release);
    m_eventCv.notify_all();
    paceWake();
}

void EeScheduler::postEvent(EeEvent event)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (event.type == EeEventType::Stop)
    {
        requestStop();
        return;
    }

    {
        std::lock_guard lock(m_eventMutex);
        m_events.push_back(event);
        m_eventCount.store(static_cast<uint32_t>(m_events.size()), std::memory_order_seq_cst);
        m_checkpointPending.store(true, std::memory_order_seq_cst);
    }
    m_eventCv.notify_one();
    paceWake();
}

// [legendia] EeDispatcherTransfer throws per site (startThread, transferIfRequested, invokeCurrent,
// invokeCurrentSequence, blockCurrent), for the [perf] line.
std::atomic<uint64_t> g_legendiaEeThrows[5];
uint64_t g_legendiaGsStreamHash = 1469598103934665603ull; // [legendia] see the GIF arbiter callback in ps2_runtime.cpp

// [legendia] The EE clock of the game's own code (PC-natural speed). The generated code is charged PCSX2's cycle
// model for a 294.912 MHz R5900, so a game frame has the PS2's budget of guest time per vblank. At 60 fps a heavy
// scene (the crowd walking to Senel before Curtis and Isabella) needs more than one vblank of that budget per frame,
// and the game drops to 30 frames per second exactly as a PS2 running a 60 fps patch would. The host CPU is not the
// limit there: the recompiled code runs at more than twice real time. eeClockScaled divides the charged cycles by
// the clock factor (PS2X_EE_CLOCK=<factor>, from the ini's [game] ee_clock; default 3 with the 60 fps logic, 1 at
// 30 fps so the original timing stays bit-identical). Only the game's instructions are scaled: IOP, timers, DMA,
// the disc and the audio keep their PS2 timing.
uint64_t EeScheduler::rawCyclesToNextDeadline(uint64_t pending) const noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    const uint64_t deadline = m_nextDeadlineCycle.load(std::memory_order_acquire);
    const uint64_t k256 = eeClockK256();
    const uint64_t now = m_eeCycle + (pending * 256u + m_eeClockRemainder) / k256;
    if (deadline == 0u || deadline <= now)
        return 0u;
    return ((deadline - now) * k256 + 255u) / 256u;
}

uint32_t EeScheduler::eeClockK256() const noexcept
{
    extern bool legendiaFps60();
    static const uint32_t s_explicit256 = []() -> uint32_t
    {
        const char *v = std::getenv("PS2X_EE_CLOCK");
        if (!v || !*v)
            return 0u;
        const double f = std::atof(v);
        return f >= 1.0 && f <= 16.0 ? static_cast<uint32_t>(f * 256.0 + 0.5) : 0u;
    }();
    static const uint64_t s_from = []()
    {
        const char *v = std::getenv("PS2X_EE_CLOCK_FROM");
        return v ? std::strtoull(v, nullptr, 10) : 0ull;
    }();
    uint32_t k256 = s_explicit256 != 0u ? s_explicit256 : (legendiaFps60() ? 3u * 256u : 256u);
    {
        // [legendia] The frame clock: the same guest time per frame as at 60 (3 * fps / 60).
        extern uint32_t legendiaFrameClockHz();
        if (const uint32_t hz = legendiaFrameClockHz(); hz != 0u && s_explicit256 == 0u)
            k256 = 3u * 256u * hz / 60u;
    }
    if (s_from != 0u && m_vsyncTick < s_from)
        k256 = 256u;
    return k256;
}

uint32_t g_legendiaEeClockEpoch = 0;
const uint64_t EeScheduler::s_iopBatchEeCycles = []() -> uint64_t
{
    // [legendia] With the IOP on its own thread (PS2X_IOP_THREAD=1, ps2_runtime.cpp) a batch is handed over to it,
    // which costs a thread wake-up: 32768 EE cycles (~0.11 ms of guest time) by default.
    const char *v = std::getenv("PS2X_IOP_BATCH");
    const unsigned long long n = v ? std::strtoull(v, nullptr, 10) : 0ull;
    if (n != 0ull)
        return static_cast<uint64_t>(n);
    const char *t = std::getenv("PS2X_IOP_THREAD");
    return t && t[0] == '1' ? 32768ull : kIopBatchEeCycles;
}();

uint64_t EeScheduler::eeClockScaledSlow(uint32_t cycles) noexcept
{
    const uint32_t k256 = m_eeClockK256Cached;
    if (k256 == 256u)
        return cycles;
    const uint64_t total = static_cast<uint64_t>(cycles) * 256u + m_eeClockRemainder;
    if (k256 == 768u)
    {
        const uint64_t q = total / 768u;
        m_eeClockRemainder = total - q * 768u;
        return q;
    }
    m_eeClockRemainder = total % k256;
    return total / k256;
}



void ps2EeCpSyncSlow() noexcept
{
    if (!t_eeCpOwner || g_eeCpScheduler == nullptr)
        return; // another thread: the EE thread's state is not its to charge (it reads what is charged so far)
    if (!g_eeCpScheduler->foldCheckpointRoom())
        g_eeCpFoldFailCount.store(g_eeCpFoldFailCount.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

bool EeScheduler::foldCheckpointRoom() noexcept
{
    const uint64_t acc = g_eeCpAcc;
    g_eeCpFolded += acc;
    g_eeCpAcc = 0u;
    g_eeCpLimit = 0u;
    if (acc == 0u)
        return true;
    // The room was opened with exactly this state (everything that changes it folds first), and each checkpoint
    // within it would have taken checkpointFast: their charges add up (with the factor 3 the remainder carries over),
    // and below the room no threshold is reached, so one charge of the sum leaves the same state.
    if (checkpointFast(static_cast<uint32_t>(acc)))
        return true;
    // Cannot happen; were the room wrong, charge as the slow way would (the decision it missed is taken at the next
    // checkpoint, which always decides now: the room is closed).
    (void)checkpointDueFull(static_cast<uint32_t>(acc));
    return false;
}

void EeScheduler::armCheckpointRoom() noexcept
{
    g_eeCpLimit = 0u;
    if (!s_eeCpRoomOn || !t_eeCpOwner || g_eeCpAcc != 0u)
        return;
    extern uint32_t g_legendiaEeClockEpoch;
    // checkpointFast's conditions that do not depend on the charge.
    if (m_pendingEeTimerInterrupts != 0u || m_eeClockK256Tick != m_vsyncTick || m_eeClockK256Epoch != g_legendiaEeClockEpoch ||
        m_checkpointPending.load(std::memory_order_acquire) || m_stopRequested.load(std::memory_order_acquire))
        return;
    const uint32_t k256 = m_eeClockK256Cached;
    // [legendia] any factor (the frame clock runs at 6 and 8.25): the same bound with k256 in place of 768.
    // The scaled charge e that reaches a threshold: the IOP batch, the time slice, the next deadline, the timers.
    uint64_t room = 0u;
    if (!m_runtime.memory().eeTimersQuietRoom(room))
        return;
    if (m_iopPendingEeCycles >= m_iopBatchEeCycles || m_eeCycle >= m_sliceEndCycle)
        return;
    room = std::min(room, m_iopBatchEeCycles - m_iopPendingEeCycles);
    room = std::min(room, m_sliceEndCycle - m_eeCycle);
    const uint64_t nextEvent = m_nextDeadlineCycle.load(std::memory_order_acquire);
    if (nextEvent != 0u)
    {
        if (m_eeCycle >= nextEvent)
            return;
        room = std::min(room, nextEvent - m_eeCycle);
    }
    // The raw charges R with a scaled e(R) below the room: R itself at the factor 1, else e(R) = (R * 256 + rem) / 768
    // < room exactly when R < (room * 768 - rem) / 256, rounded up.
    uint64_t limit = room;
    if (k256 != 256u)
        limit = (room * k256 - m_eeClockRemainder + 255u) / 256u;
    g_eeCpLimit = limit;
    g_eeCpArmCount.store(g_eeCpArmCount.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
}

void EeScheduler::accountCycles(uint32_t cycles) noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    advanceGuestCycles(cycles);
    flushIopCycles(true); // the EE is idle: with the IOP thread the batch runs at once, see advanceIopEeCycles
}


// [legendia] checkpointDue when checkpointFast cannot decide (out of line: the rare case).
bool EeScheduler::checkpointDueFull(uint32_t cycles) noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    // [legendia] With a faster EE clock a charge can round to 0 cycles (the remainder carries it); advanceGuestCycles
    // would bill such a charge as 1 cycle, so it is skipped. At the PS2 clock the call is unchanged.
    if (const uint64_t scaled = eeClockScaled(cycles); scaled != 0u || m_eeClockRemainder == 0u)
        advanceGuestCycles(static_cast<uint32_t>(scaled));
    if (m_iopPendingEeCycles >= m_iopBatchEeCycles)
    {
        flushIopCycles();
    }

    if (m_checkpointPending.load(std::memory_order_acquire) ||
        m_stopRequested.load(std::memory_order_acquire))
    {
        return true;
    }

    const uint64_t nextEventCycle = m_nextDeadlineCycle.load(std::memory_order_acquire);
    if (nextEventCycle != 0u && m_eeCycle >= nextEventCycle)
    {
        m_checkpointPending.store(true, std::memory_order_release);
        return true;
    }

    if (m_eeCycle < m_sliceEndCycle)
    {
        return false;
    }
    return checkpointSliceEnd();
}

// [legendia] checkpointDue (inline in ee_scheduler.h) when the time slice has run out.
bool EeScheduler::checkpointSliceEnd() noexcept
{

    const GuestThread *running = currentThread();
    // [legendia] An interrupt is never preempted (see applyPendingPreemption), so its time slice cannot end in a
    // switch. Requesting one anyway left the slice expired: every later checkpoint of a long handler (the game's
    // vblank sound/sequencer pass) ran the whole event path again, about a million times per second.
    const bool inInterrupt = running != nullptr && !running->invocations.empty() &&
                             running->invocations.back().kind == GuestInvocationKind::Interrupt;
    if (running != nullptr && !inInterrupt && hasReadyAtOrAbovePriority(running->currentPriority))
    {
        m_rescheduleRequested = true;
        m_timeSliceExpired = true;
        return true;
    }

    renewTimeSlice();
    return false;
}

void EeScheduler::flushIopCycles(bool eeIdle) noexcept
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (m_iopPendingEeCycles != 0u)
    {
        const uint64_t pending = m_iopPendingEeCycles;
        m_iopPendingEeCycles = 0u;
        m_runtime.advanceIopEeCycles(pending, eeIdle);
    }
    // [legendia] The EE waited (in a synchronous RPC) while the IOP ran this long: its clock and timers advance by
    // it too, without handing the time to the IOP a second time (IopSubsystem::takeRunAheadEeCycles).
    const uint64_t ahead = m_runtime.takeIopRunAheadEeCycles();
    if (ahead != 0u)
    {
        m_eeCycle += ahead;
        m_pendingEeTimerInterrupts |= m_runtime.memory().advanceEeTimersFast(ahead);
        if (m_pendingEeTimerInterrupts != 0u)
            m_checkpointPending.store(true, std::memory_order_release);
    }
}

bool EeScheduler::isExecutingGuest() const noexcept
{
    return m_guestExecuting.load(std::memory_order_acquire);
}

void EeScheduler::setupCurrentThread(uint32_t stack, uint32_t stackSize, uint32_t gp)
{
    assertExecutor();
    GuestThread *target = currentThread();
    if (!target)
    {
        return;
    }

    target->stack = stack;
    target->stackSize = stackSize;
    target->gp = gp;
    publishSnapshot();
}

int EeScheduler::createThread(const EeThreadCreateParams &params)
{
    assertExecutor();
    // [legendia] The EE kernel accepts 0..127 (0 = highest). CRI ADXM creates its threads with
    // priority 0 and fixes it up with ChangeThreadPriority afterwards.
    if (params.priority < 0 || params.priority >= kPriorityCount)
    {
        return KE_ILLEGAL_PRIORITY;
    }

    const int id = allocateThreadId();
    if (id == 0)
    {
        return KE_ERROR;
    }

    GuestThread thread{};
    thread.id = id;
    thread.entry = params.entry;
    thread.stack = params.stack;
    thread.stackSize = params.stackSize;
    thread.gp = params.gp;
    thread.attr = params.attr;
    thread.option = params.option;
    thread.initialPriority = params.priority;
    thread.currentPriority = params.priority;
    thread.status = EeThreadStatus::Dormant;
    m_threads.emplace(id, std::move(thread));
    publishSnapshot();
    return id;
}

int EeScheduler::deleteThread(int id, uint32_t &ownedStack)
{
    assertExecutor();
    ownedStack = 0;
    if (id <= kMainThreadId)
    {
        return KE_ILLEGAL_THID;
    }
    auto it = m_threads.find(id);
    if (it == m_threads.end())
    {
        return KE_UNKNOWN_THID;
    }
    if (it->second.status != EeThreadStatus::Dormant)
    {
        return KE_NOT_DORMANT;
    }
    if (it->second.ownsStack)
    {
        ownedStack = it->second.stack;
    }
    m_threads.erase(it);
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::startThread(int id, uint32_t arg, const R5900Context &caller, bool interruptSafe)
{
    assertExecutor();
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->status != EeThreadStatus::Dormant)
    {
        return KE_NOT_DORMANT;
    }

    target->context = R5900Context{};
    target->context.pc = target->entry;
    target->arg = arg;
    target->suspendCount = 0;
    target->wakeupCount = 0;
    target->wait = {};
    SET_GPR_U32(&target->context, 4, arg);
    SET_GPR_U32(&target->context, 28, target->gp != 0u ? target->gp : getRegU32(&caller, 28));
    const uint32_t stackTop = target->stack != 0u
                                  ? (target->stack + target->stackSize) & ~0xFu
                                  : getRegU32(&caller, 29);
    SET_GPR_U32(&target->context, 29, stackTop);
    SET_GPR_U32(&target->context, 31, 0u);
    enqueueReady(*target);
    requestPreemptionIfHigher(*target, interruptSafe);
    publishSnapshot();
    return KE_OK;
}

[[noreturn]] void EeScheduler::exitCurrent(bool deleteThreadRecord)
{
    assertExecutor();
    GuestThread *exiting = currentThread();
    assert(exiting != nullptr);
    const int id = exiting->id;
    const uint32_t ownedStack = deleteThreadRecord && exiting->ownsStack ? exiting->stack : 0u;
    makeDormant(*exiting);
    m_currentThreadId = 0;
    if (deleteThreadRecord && id != kMainThreadId)
    {
        m_threads.erase(id);
    }
    if (ownedStack != 0u)
    {
        m_runtime.guestFree(ownedStack);
    }
    publishSnapshot();
    g_legendiaEeThrows[0].fetch_add(1, std::memory_order_relaxed); // [legendia] PS2X_PERF_LOG
    throw EeDispatcherTransfer{};
}

int EeScheduler::terminateThread(int id, uint32_t &ownedStack, bool interruptSafe)
{
    assertExecutor();
    ownedStack = 0;
    if (id == 0 || id == m_currentThreadId)
    {
        return KE_ILLEGAL_THID;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->status == EeThreadStatus::Dormant)
    {
        return KE_DORMANT;
    }
    if (target->ownsStack)
    {
        ownedStack = target->stack;
        target->ownsStack = false;
    }
    makeDormant(*target);
    (void)interruptSafe;
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::suspendThread(int id, bool interruptSafe)
{
    assertExecutor();
    if (id == 0)
    {
        id = m_currentThreadId;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->status == EeThreadStatus::Dormant)
    {
        return KE_DORMANT;
    }

    ++target->suspendCount;
    switch (target->status)
    {
    case EeThreadStatus::Running:
        // [legendia] An interrupt running on top of this thread (its invocations) runs to completion on the
        // hardware; the suspend takes effect when it returns (the scheduler's invocation-complete path).
        if (!target->invocations.empty())
            break;
        target->status = EeThreadStatus::Suspended;
        m_currentThreadId = 0;
        m_rescheduleRequested = true;
        break;
    case EeThreadStatus::Ready:
        removeReady(*target);
        target->status = EeThreadStatus::Suspended;
        break;
    case EeThreadStatus::Waiting:
        target->status = EeThreadStatus::WaitingSuspended;
        break;
    case EeThreadStatus::WaitingSuspended:
    case EeThreadStatus::Suspended:
        break;
    case EeThreadStatus::Dormant:
        break;
    }
    if (interruptSafe && m_insideInterrupt)
    {
        m_rescheduleRequested = true;
    }
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::resumeThread(int id, bool interruptSafe)
{
    assertExecutor();
    if (id == 0)
    {
        return KE_ILLEGAL_THID;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->suspendCount == 0)
    {
        return KE_NOT_SUSPEND;
    }
    --target->suspendCount;
    if (target->suspendCount != 0)
    {
        return KE_OK;
    }
    if (target->status == EeThreadStatus::WaitingSuspended)
    {
        target->status = EeThreadStatus::Waiting;
    }
    else if (target->status == EeThreadStatus::Suspended)
    {
        enqueueReady(*target);
        requestPreemptionIfHigher(*target, interruptSafe);
    }
    publishSnapshot();
    return KE_OK;
}

void EeScheduler::sleepCurrent()
{
    assertExecutor();
    GuestThread *self = currentThread();
    assert(self != nullptr);
    if (self->wakeupCount != 0u)
    {
        --self->wakeupCount;
        setReturnS32(&self->activeContext(), KE_OK);
        return;
    }
    blockCurrent(EeWaitState{EeWaitReason::Sleep, std::monostate{}});
}

int EeScheduler::wakeupThread(int id, bool interruptSafe)
{
    assertExecutor();
    if (id == 0 || id == m_currentThreadId)
    {
        return KE_ILLEGAL_THID;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->status == EeThreadStatus::Dormant)
    {
        return KE_DORMANT;
    }
    if ((target->status == EeThreadStatus::Waiting || target->status == EeThreadStatus::WaitingSuspended) &&
        target->wait.reason == EeWaitReason::Sleep)
    {
        makeReady(*target, KE_OK, interruptSafe);
    }
    else
    {
        ++target->wakeupCount;
    }
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::cancelWakeup(int id)
{
    assertExecutor();
    if (id == 0)
    {
        id = m_currentThreadId;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    const int old = static_cast<int>(target->wakeupCount);
    target->wakeupCount = 0;
    publishSnapshot();
    return old;
}

int EeScheduler::changePriority(int id, int priority, bool interruptSafe, int &oldPriority)
{
    assertExecutor();
    if (priority < 0 || priority >= kPriorityCount)  // [legendia] 0 is a valid EE priority
    {
        return KE_ILLEGAL_PRIORITY;
    }
    if (id == 0)
    {
        id = m_currentThreadId;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    oldPriority = target->currentPriority;
    if (target->status == EeThreadStatus::Ready)
    {
        removeReady(*target);
        target->currentPriority = priority;
        enqueueReady(*target);
        requestPreemptionIfHigher(*target, interruptSafe);
    }
    else
    {
        target->currentPriority = priority;
        if (target->status == EeThreadStatus::Running)
        {
            // [legendia] The BIOS keeps the running thread in its ready queue: it moves to the new priority's.
            m_kernelReadyHint = std::min(m_kernelReadyHint, priority);
            for (int p = 0; p < target->currentPriority; ++p)
            {
                if (!m_readyQueues[p].empty())
                {
                    m_rescheduleRequested = true;
                    break;
                }
            }
        }
    }
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::rotateReadyQueue(int priority, bool interruptSafe)
{
    assertExecutor();
    if (priority == 0)
    {
        const GuestThread *self = currentThread();
        priority = self ? self->currentPriority : 0;
    }
    if (priority < 0 || priority >= kPriorityCount)
    {
        return KE_ILLEGAL_PRIORITY;
    }

    GuestThread *self = currentThread();
    if (self && self->currentPriority == priority)
    {
        enqueueReady(*self);
        m_currentThreadId = 0;
        m_rescheduleRequested = true;
    }
    else
    {
        auto &queue = m_readyQueues[priority];
        if (queue.size() > 1u)
        {
            const int head = queue.front();
            queue.pop_front();
            queue.push_back(head);
        }
    }
    (void)interruptSafe;
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::releaseWait(int id, bool interruptSafe)
{
    assertExecutor();
    if (id == 0)
    {
        return KE_ILLEGAL_THID;
    }
    GuestThread *target = thread(id);
    if (!target)
    {
        return KE_UNKNOWN_THID;
    }
    if (target->status != EeThreadStatus::Waiting && target->status != EeThreadStatus::WaitingSuspended)
    {
        return KE_NOT_WAIT;
    }
    removeFromWaitObject(*target);
    makeReady(*target, KE_RELEASE_WAIT, interruptSafe);
    publishSnapshot();
    return KE_OK;
}

void EeScheduler::transferIfRequested(bool interruptSafe)
{
    assertExecutor();
    if (interruptSafe || m_insideInterrupt || !m_rescheduleRequested)
    {
        return;
    }
    if (m_currentThreadId != 0)
    {
        GuestThread *self = currentThread();
        assert(self != nullptr);
        enqueueReady(*self, true);
        m_currentThreadId = 0;
    }
    m_rescheduleRequested = false;
    m_timeSliceExpired = false;
    publishSnapshot();
    g_legendiaEeThrows[1].fetch_add(1, std::memory_order_relaxed); // [legendia] PS2X_PERF_LOG
    throw EeDispatcherBlock{};
}

int EeScheduler::createSemaphore(int initCount, int maxCount, uint32_t attr, uint32_t option)
{
    assertExecutor();
    if (maxCount <= 0 || initCount < 0 || initCount > maxCount)
    {
        return KE_ERROR;
    }
    const int id = allocatePositiveId(m_nextSemaphoreId, m_semaphores);
    if (id == 0)
    {
        return KE_ERROR;
    }
    EeSemaphore semaphore{};
    semaphore.id = id;
    semaphore.count = initCount;
    semaphore.maxCount = maxCount;
    semaphore.initCount = initCount;
    semaphore.attr = attr;
    semaphore.option = option;
    m_semaphores.emplace(id, std::move(semaphore));
    publishSnapshot();
    return id;
}

int EeScheduler::deleteSemaphore(int id, bool interruptSafe)
{
    assertExecutor();
    auto it = m_semaphores.find(id);
    if (it == m_semaphores.end())
    {
        return KE_UNKNOWN_SEMID;
    }
    std::deque<int> waiters = std::move(it->second.waiters);
    m_semaphores.erase(it);
    for (const int threadId : waiters)
    {
        if (GuestThread *waiter = thread(threadId))
        {
            makeReady(*waiter, KE_WAIT_DELETE, interruptSafe);
        }
    }
    publishSnapshot();
    return id;
}

int EeScheduler::signalSemaphore(int id, bool interruptSafe)
{
    assertExecutor();
    EeSemaphore *object = semaphore(id);
    if (!object)
    {
        return KE_UNKNOWN_SEMID;
    }
    if (!object->waiters.empty())
    {
        const int waiterId = object->waiters.front();
        object->waiters.pop_front();
        GuestThread *waiter = thread(waiterId);
        assert(waiter != nullptr);
        makeReady(*waiter, id, interruptSafe);
        publishSnapshot();
        return id;
    }
    if (object->count == object->maxCount)
    {
        return KE_SEMA_OVF;
    }
    ++object->count;
    publishSnapshot();
    return id;
}

int EeScheduler::pollSemaphore(int id)
{
    assertExecutor();
    EeSemaphore *object = semaphore(id);
    if (!object)
    {
        return KE_UNKNOWN_SEMID;
    }
    if (object->count == 0)
    {
        return KE_SEMA_ZERO;
    }
    --object->count;
    publishSnapshot();
    return id;
}

void EeScheduler::waitSemaphore(int id)
{
    assertExecutor();
    EeSemaphore *object = semaphore(id);
    if (!object)
    {
        GuestThread *self = currentThread();
        assert(self != nullptr);
        setReturnS32(&self->activeContext(), KE_UNKNOWN_SEMID);
        return;
    }
    if (object->count != 0)
    {
        --object->count;
        GuestThread *self = currentThread();
        assert(self != nullptr);
        setReturnS32(&self->activeContext(), id);
        publishSnapshot();
        return;
    }
    GuestThread *self = currentThread();
    assert(self != nullptr);
    object->waiters.push_back(self->id);
    blockCurrent(EeWaitState{EeWaitReason::Semaphore, EeSemaphoreWait{id}});
}

int EeScheduler::createEventFlag(uint32_t initialBits, uint32_t attr, uint32_t option)
{
    assertExecutor();
    const int id = allocatePositiveId(m_nextEventFlagId, m_eventFlags);
    if (id == 0)
    {
        return KE_ERROR;
    }
    EeEventFlag flag{};
    flag.id = id;
    flag.attr = attr;
    flag.option = option;
    flag.initBits = initialBits;
    flag.bits = initialBits;
    m_eventFlags.emplace(id, std::move(flag));
    publishSnapshot();
    return id;
}

int EeScheduler::deleteEventFlag(int id, bool interruptSafe)
{
    assertExecutor();
    auto it = m_eventFlags.find(id);
    if (it == m_eventFlags.end())
    {
        return KE_UNKNOWN_EVFID;
    }
    std::deque<int> waiters = std::move(it->second.waiters);
    m_eventFlags.erase(it);
    for (const int threadId : waiters)
    {
        if (GuestThread *waiter = thread(threadId))
        {
            makeReady(*waiter, KE_WAIT_DELETE, interruptSafe);
        }
    }
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::setEventFlag(int id, uint32_t bits, bool interruptSafe)
{
    assertExecutor();
    EeEventFlag *flag = eventFlag(id);
    if (!flag)
    {
        return KE_UNKNOWN_EVFID;
    }
    flag->bits |= bits;
    finishEventWaiters(*flag, interruptSafe);
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::clearEventFlag(int id, uint32_t mask)
{
    assertExecutor();
    EeEventFlag *flag = eventFlag(id);
    if (!flag)
    {
        return KE_UNKNOWN_EVFID;
    }
    flag->bits &= mask;
    publishSnapshot();
    return KE_OK;
}

int EeScheduler::pollEventFlag(int id, uint32_t bits, uint32_t mode, uint32_t &observedBits)
{
    assertExecutor();
    EeEventFlag *flag = eventFlag(id);
    if (!flag)
    {
        return KE_UNKNOWN_EVFID;
    }
    if (!eventCondition(flag->bits, bits, mode))
    {
        return KE_EVF_COND;
    }
    observedBits = flag->bits;
    if ((mode & WEF_CLEAR_ALL) != 0u)
    {
        flag->bits = 0;
    }
    else if ((mode & WEF_CLEAR) != 0u)
    {
        flag->bits &= ~bits;
    }
    publishSnapshot();
    return KE_OK;
}

void EeScheduler::waitEventFlag(int id, uint32_t bits, uint32_t mode, uint32_t resultAddress)
{
    assertExecutor();
    EeEventFlag *flag = eventFlag(id);
    GuestThread *self = currentThread();
    assert(self != nullptr);
    if (!flag)
    {
        setReturnS32(&self->activeContext(), KE_UNKNOWN_EVFID);
        return;
    }
    if (eventCondition(flag->bits, bits, mode))
    {
        const uint32_t observed = flag->bits;
        writeGuestU32(resultAddress, observed);
        if ((mode & WEF_CLEAR_ALL) != 0u)
        {
            flag->bits = 0;
        }
        else if ((mode & WEF_CLEAR) != 0u)
        {
            flag->bits &= ~bits;
        }
        setReturnS32(&self->activeContext(), KE_OK);
        publishSnapshot();
        return;
    }
    flag->waiters.push_back(self->id);
    blockCurrent(EeWaitState{EeWaitReason::EventFlag,
                             EeEventFlagWait{id, bits, mode, resultAddress}});
}

int EeScheduler::setAlarm(uint16_t ticks,
                          uint32_t handler,
                          uint32_t argument,
                          uint32_t gp,
                          uint32_t sp)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    assertExecutor();
    if (handler == 0u || !m_runtime.hasFunction(handler))
    {
        return KE_ERROR;
    }
    const int id = allocatePositiveId(m_nextAlarmId, m_alarms);
    if (id == 0)
    {
        return KE_ERROR;
    }
    m_alarms.emplace(id, EeAlarm{id, ticks, handler, argument, gp, sp});
    const uint64_t tickCount = ticks == 0u ? 1u : static_cast<uint64_t>(ticks);
    scheduleEvent(m_eeCycle + tickCount * kAlarmTickCycles,
                  std::chrono::steady_clock::now() + std::chrono::microseconds(tickCount * kAlarmTickMicroseconds),
                  EeEvent{EeEventType::Alarm, static_cast<uint32_t>(id), 0});
    return id;
}

int EeScheduler::cancelAlarm(int id)
{
    assertExecutor();
    if (m_alarms.erase(id) == 0u)
    {
        return KE_ERROR;
    }
    {
        std::lock_guard lock(m_eventMutex);
        std::erase_if(m_deadlines, [id](const ScheduledEvent &scheduled)
                      { return scheduled.event.type == EeEventType::Alarm &&
                               scheduled.event.id == static_cast<uint32_t>(id); });
        updateNextDeadline();
    }
    return KE_OK;
}

void EeScheduler::queueInvocation(GuestInvocation invocation)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    assertExecutor();
    invocation.sequence = ++m_invocationSequence;
    m_pendingInvocations.push_back(std::move(invocation));
    m_checkpointPending.store(true, std::memory_order_release);
}

[[noreturn]] void EeScheduler::invokeCurrent(GuestInvocation invocation)
{
    assertExecutor();
    GuestThread *owner = currentThread();
    assert(owner != nullptr);
    if (getRegU32(&invocation.context, 29) == 0u)
    {
        SET_GPR_U32(&invocation.context, 29, invocationStackTop());
    }
    invocation.sequence = ++m_invocationSequence;
    owner->invocations.push_back(std::move(invocation));
    publishSnapshot();
    g_legendiaEeThrows[2].fetch_add(1, std::memory_order_relaxed); // [legendia] PS2X_PERF_LOG
    throw EeDispatcherTransfer{};
}

[[noreturn]] void EeScheduler::invokeCurrentSequence(std::vector<GuestInvocation> invocations)
{
    assertExecutor();
    GuestThread *owner = currentThread();
    assert(owner != nullptr);
    assert(!invocations.empty());
    for (auto it = invocations.rbegin(); it != invocations.rend(); ++it)
    {
        if (getRegU32(&it->context, 29) == 0u)
        {
            SET_GPR_U32(&it->context, 29, invocationStackTop());
        }
        it->sequence = ++m_invocationSequence;
        owner->invocations.push_back(std::move(*it));
    }
    publishSnapshot();
    g_legendiaEeThrows[3].fetch_add(1, std::memory_order_relaxed); // [legendia] PS2X_PERF_LOG
    throw EeDispatcherTransfer{};
}

bool EeScheduler::hasInvocation(GuestInvocationKind kind, uint64_t tag) const
{
    const GuestThread *owner = currentThread();
    if (!owner)
    {
        return false;
    }
    return std::any_of(owner->invocations.begin(), owner->invocations.end(),
                       [kind, tag](const GuestInvocation &invocation)
                       {
                           return invocation.kind == kind && invocation.tag == tag;
                       });
}

uint32_t EeScheduler::invocationStackTop()
{
    assertExecutor();
    const GuestThread *owner = currentThread();
    if (!owner)
    {
        throw std::logic_error("EE invocation stack requested without a current guest context");
    }
    const size_t depth = owner ? owner->invocations.size() : 0u;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(owner->id)) << 32u) |
                         static_cast<uint32_t>(depth);
    const auto existing = m_invocationStackTops.find(key);
    if (existing != m_invocationStackTops.end())
    {
        return existing->second;
    }
    constexpr uint32_t kInvocationStackSize = 0x4000u;
    const uint32_t top = m_runtime.reserveAsyncCallbackStack(kInvocationStackSize, 16u);
    if (top == 0u)
    {
        throw std::runtime_error("EE invocation stack space exhausted");
    }
    m_invocationStackTops.emplace(key, top);
    return top;
}

int EeScheduler::addIrqHandler(bool dmac,
                               uint32_t cause,
                               uint32_t handler,
                               bool append,
                               uint32_t argument,
                               uint32_t gp,
                               uint32_t sp)
{
    assertExecutor();
    auto &handlers = dmac ? m_dmacHandlers : m_intcHandlers;
    int &nextId = dmac ? m_nextDmacHandlerId : m_nextIntcHandlerId;
    const int id = allocatePositiveId(nextId, handlers);
    if (id == 0)
    {
        return KE_ERROR;
    }
    int &head = dmac ? m_dmacHeadOrder : m_intcHeadOrder;
    int &tail = dmac ? m_dmacTailOrder : m_intcTailOrder;
    m_irqHandlersByCauseValid[dmac ? 1 : 0] = false;
    handlers.emplace(id,
                     EeIrqHandler{id,
                                  cause,
                                  handler,
                                  argument,
                                  gp,
                                  sp,
                                  true,
                                  append ? ++tail : --head});
    return id;
}

int EeScheduler::removeIrqHandler(bool dmac, uint32_t cause, int id)
{
    assertExecutor();
    auto &handlers = dmac ? m_dmacHandlers : m_intcHandlers;
    auto it = handlers.find(id);
    if (it != handlers.end() && it->second.cause == cause)
    {
        handlers.erase(it);
        m_irqHandlersByCauseValid[dmac ? 1 : 0] = false;
    }
    return KE_OK;
}

int EeScheduler::setIrqHandlerEnabled(bool dmac, int id, bool enabled)
{
    assertExecutor();
    auto &handlers = dmac ? m_dmacHandlers : m_intcHandlers;
    auto it = handlers.find(id);
    if (it != handlers.end())
    {
        it->second.enabled = enabled;
        m_irqHandlersByCauseValid[dmac ? 1 : 0] = false;
    }
    return KE_OK;
}

const std::vector<EeIrqHandler> &EeScheduler::irqHandlersFor(bool dmac, uint32_t cause)
{
    const int k = dmac ? 1 : 0;
    if (!m_irqHandlersByCauseValid[k])
    {
        for (auto &list : m_irqHandlersByCause[k])
            list.clear();
        for (const auto &[id, handler] : dmac ? m_dmacHandlers : m_intcHandlers)
        {
            (void)id;
            if (handler.enabled && handler.cause < 32u && handler.handler != 0u && m_runtime.hasFunction(handler.handler))
                m_irqHandlersByCause[k][handler.cause].push_back(handler);
        }
        for (auto &list : m_irqHandlersByCause[k])
            std::sort(list.begin(), list.end(), [](const EeIrqHandler &left, const EeIrqHandler &right)
                      { return left.order < right.order; });
        m_irqHandlersByCauseValid[k] = true;
    }
    static const std::vector<EeIrqHandler> s_none;
    return cause < 32u ? m_irqHandlersByCause[k][cause] : s_none;
}

int EeScheduler::setIrqCauseEnabled(bool dmac, uint32_t cause, bool enabled)
{
    assertExecutor();
    if (cause < 32u)
    {
        if (!dmac)
        {
            m_runtime.memory().setIntcMaskBit(cause, enabled);
            return KE_OK;
        }
        uint32_t &mask = m_enabledDmacMask;
        if (enabled)
        {
            mask |= 1u << cause;
        }
        else
        {
            mask &= ~(1u << cause);
        }
    }
    return KE_OK;
}

void EeScheduler::dispatchIrq(bool dmac, uint32_t cause)
{
    assertExecutor();
    if (schedLog().on && cause < 32u)
        ++(dmac ? schedLog().irqDmac : schedLog().irqIntc)[cause];
    // [legendia] INTC_STAT: the source sets its bit even when the cause is masked; the kernel clears the bit of a
    // cause it takes, before the guest can see it (it runs the handlers below).
    if (!dmac)
        m_runtime.memory().raiseIntcStat(cause);
    const uint32_t mask = dmac ? m_enabledDmacMask : m_runtime.memory().intcMask();
    if (cause < 32u && (mask & (1u << cause)) == 0u)
    {
        return;
    }
    if (!dmac)
        m_runtime.memory().ackIntcStat(cause);
    // [legendia] The handlers for this cause in call order, kept per cause (no list built and sorted per interrupt:
    // DMAC interrupts reach thousands per frame in crowded scenes).
    const std::vector<EeIrqHandler> &matching = irqHandlersFor(dmac, cause);
    // [legendia] The BIOS kernel's interrupt path (vector 0x80000200, cause lookup, the handler list walk, ERET) costs
    // ~280 EE cycles plus ~95 per handler it calls, measured on the SCPH-70012 kernel with PCSX2's cycle model
    // (scripts/analysis/kernel_cycles.py interrupts). The handlers' own code is charged by the recompiled code.
    m_runtime.eeChargeCycles(kIrqKernelCycles + kIrqHandlerCycles * static_cast<uint32_t>(matching.size()));
    for (const EeIrqHandler &handler : matching)
    {
        GuestInvocation invocation{};
        invocation.kind = GuestInvocationKind::Interrupt;
        invocation.context.pc = handler.handler;
        SET_GPR_U32(&invocation.context, 4, cause);
        SET_GPR_U32(&invocation.context, 5, handler.argument);
        SET_GPR_U32(&invocation.context, 28, handler.gp);
        SET_GPR_U32(&invocation.context, 29, 0u);
        SET_GPR_U32(&invocation.context, 31, 0u);
        queueInvocation(std::move(invocation));
    }
}

void EeScheduler::setVSyncFlag(uint32_t flagAddress, uint32_t tickAddress)
{
    assertExecutor();
    m_vsyncFlagAddress = flagAddress;
    m_vsyncTickAddress = tickAddress;
    writeGuestU32(flagAddress, 0u);
    if (tickAddress != 0u)
    {
        const uint32_t physical = tickAddress & 0x1FFFFFFFu;
        if (m_rdram && physical <= PS2_RAM_SIZE - sizeof(uint64_t))
        {
            const uint64_t zero = 0u;
            std::memcpy(m_rdram + physical, &zero, sizeof(zero));
        }
    }
}

uint64_t EeScheduler::currentVSyncTick() const noexcept
{
    return m_vsyncTick;
}

uint32_t EeScheduler::setGsVSyncCallback(uint32_t callback, uint32_t gp, uint32_t sp)
{
    assertExecutor();
    (void)sp;
    const uint32_t previous = m_gsVSyncCallback;
    m_gsVSyncCallback = callback;
    m_gsVSyncCallbackGp = gp;
    m_gsVSyncCallbackSp = 0u;
    return previous;
}

[[noreturn]] void EeScheduler::waitVSync(uint64_t afterTick, int fixedResult, std::function<void(R5900Context &)> completion)
{
    blockCurrent(EeWaitState{
        EeWaitReason::VSync,
        EeVSyncWait{afterTick, fixedResult},
        std::move(completion)});
}

void EeScheduler::completeVSync(uint64_t tick)
{
    assertExecutor();
    std::vector<int> completed;
    for (const auto &[id, candidate] : m_threads)
    {
        if ((candidate.status == EeThreadStatus::Waiting || candidate.status == EeThreadStatus::WaitingSuspended) &&
            candidate.wait.reason == EeWaitReason::VSync &&
            std::get<EeVSyncWait>(candidate.wait.payload).afterTick < tick)
        {
            completed.push_back(id);
        }
    }
    std::sort(completed.begin(), completed.end());
    for (const int id : completed)
    {
        GuestThread *waiter = thread(id);
        assert(waiter != nullptr);
        const EeVSyncWait wait = std::get<EeVSyncWait>(waiter->wait.payload);
        const int result = wait.fixedResult >= 0
                               ? wait.fixedResult
                               : static_cast<int>((tick - 1u) & 1u);
        makeReady(*waiter, result, false);
    }
    publishSnapshot();
}

void EeScheduler::completeExternalWait(uint32_t type, uint64_t token, int result)
{
    assertExecutor();
    std::vector<int> completed;
    for (const auto &[id, candidate] : m_threads)
    {
        if ((candidate.status != EeThreadStatus::Waiting && candidate.status != EeThreadStatus::WaitingSuspended) ||
            (candidate.wait.reason != EeWaitReason::External &&
             candidate.wait.reason != EeWaitReason::Mpeg))
        {
            continue;
        }
        const auto &external = std::get<EeExternalWait>(candidate.wait.payload);
        if (external.type == type && external.token == token)
        {
            completed.push_back(id);
        }
    }
    std::sort(completed.begin(), completed.end());
    for (const int id : completed)
    {
        GuestThread *waiter = thread(id);
        assert(waiter != nullptr);
        makeReady(*waiter, result, false);
    }
    publishSnapshot();
}

[[noreturn]] void EeScheduler::waitExternal(EeWaitReason reason,
                                            uint32_t type,
                                            uint64_t token,
                                            std::function<void(R5900Context &)> completion)
{
    EeWaitState wait{reason, EeExternalWait{type, token}, std::move(completion)};
    blockCurrent(std::move(wait));
}

GuestThread *EeScheduler::thread(int id)
{
    auto it = m_threads.find(id);
    return it == m_threads.end() ? nullptr : &it->second;
}

const GuestThread *EeScheduler::thread(int id) const
{
    auto it = m_threads.find(id);
    return it == m_threads.end() ? nullptr : &it->second;
}

EeSemaphore *EeScheduler::semaphore(int id)
{
    auto it = m_semaphores.find(id);
    return it == m_semaphores.end() ? nullptr : &it->second;
}

const EeSemaphore *EeScheduler::semaphore(int id) const
{
    auto it = m_semaphores.find(id);
    return it == m_semaphores.end() ? nullptr : &it->second;
}

EeEventFlag *EeScheduler::eventFlag(int id)
{
    auto it = m_eventFlags.find(id);
    return it == m_eventFlags.end() ? nullptr : &it->second;
}

const EeEventFlag *EeScheduler::eventFlag(int id) const
{
    auto it = m_eventFlags.find(id);
    return it == m_eventFlags.end() ? nullptr : &it->second;
}

GuestThread *EeScheduler::currentThread()
{
    return thread(m_currentThreadId);
}

const GuestThread *EeScheduler::currentThread() const
{
    return thread(m_currentThreadId);
}

int EeScheduler::currentThreadId() const noexcept
{
    return m_currentThreadId;
}

R5900Context *EeScheduler::currentContext()
{
    GuestThread *self = currentThread();
    return self ? &self->activeContext() : nullptr;
}

uint8_t *EeScheduler::rdram() const noexcept
{
    return m_rdram;
}

void EeScheduler::bindMainContextForSyscall(R5900Context &ctx, uint8_t *rdram)
{
    if (m_executorThread == std::thread::id{})
    {
        reset(rdram, ctx);
        GuestThread *main = selectReady();
        assert(main != nullptr);
        makeRunning(*main);
        return;
    }
    assertExecutor();
    m_rdram = rdram;
    if (m_currentThreadId == 0)
    {
        GuestThread *main = thread(kMainThreadId);
        assert(main != nullptr);
        assert(main->status == EeThreadStatus::Ready);
        removeReady(*main);
        makeRunning(*main);
    }
}

EeKernelSnapshot EeScheduler::snapshot() const
{
    std::lock_guard lock(m_snapshotMutex);
    return m_snapshot;
}

uint32_t EeScheduler::kernelSchedulerScanCycles() noexcept
{
    int top = kPriorityCount;
    if (const GuestThread *running = currentThread(); running && running->status == EeThreadStatus::Running)
        top = running->currentPriority;
    for (int p = 0; p < top; ++p)
        if (!m_readyQueues[static_cast<size_t>(p)].empty())
        {
            top = p;
            break;
        }
    const int levels = top > m_kernelReadyHint ? top - m_kernelReadyHint : 0;
    m_kernelReadyHint = top;
    return static_cast<uint32_t>(levels) * 11u;
}

void EeScheduler::flushSnapshot()
{
    if (!m_snapshotDirty)
        return;
    m_snapshotDirty = false;
    buildSnapshot();
}

// [legendia] Built on demand (flushSnapshot), not on every kernel state change: the town square's song does
// thousands of thread switches in some frames, and building this (sorted copies, allocations) at each one made
// those frames ~53 ms long. The readers (debug panel, RAM dumps) see the state as of the last vblank or idle.
void EeScheduler::buildSnapshot()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    EeKernelSnapshot next{};
    next.sequence = ++m_snapshotSequence;
    next.eeCycle = m_eeCycle;
    next.sliceEndCycle = m_sliceEndCycle;
    next.nextEventCycle = m_nextDeadlineCycle.load(std::memory_order_acquire);
    next.runningThreadId = m_currentThreadId;
    next.threads.reserve(m_threads.size());
    for (const auto &[id, item] : m_threads)
    {
        if (id < 0)
        {
            continue;
        }
        EeThreadSnapshot snapshot{};
        snapshot.id = id;
        const R5900Context &context = item.activeContext();
        snapshot.pc = context.pc;
        snapshot.ra = getRegU32(&context, 31);
        snapshot.sp = getRegU32(&context, 29);
        snapshot.contextGp = getRegU32(&context, 28);
        snapshot.entry = item.entry;
        snapshot.stack = item.stack;
        snapshot.stackSize = item.stackSize;
        snapshot.gp = item.gp;
        snapshot.initialPriority = item.initialPriority;
        snapshot.currentPriority = item.currentPriority;
        snapshot.status = item.status;
        snapshot.waitReason = item.wait.reason;
        snapshot.waitId = waitObjectId(item.wait);
        snapshot.suspendCount = item.suspendCount;
        snapshot.wakeupCount = item.wakeupCount;
        snapshot.invocationDepth = static_cast<uint32_t>(item.invocations.size());
        next.threads.push_back(snapshot);
    }
    std::sort(next.threads.begin(), next.threads.end(), [](const auto &left, const auto &right)
              { return left.id < right.id; });
    next.semaphores.reserve(m_semaphores.size());
    for (const auto &[id, item] : m_semaphores)
    {
        next.semaphores.push_back(EeSemaphoreSnapshot{id,
                                                      item.count,
                                                      item.maxCount,
                                                      static_cast<uint32_t>(item.waiters.size())});
    }
    std::sort(next.semaphores.begin(), next.semaphores.end(), [](const auto &left, const auto &right)
              { return left.id < right.id; });
    next.eventFlags.reserve(m_eventFlags.size());
    for (const auto &[id, item] : m_eventFlags)
    {
        next.eventFlags.push_back(EeEventFlagSnapshot{id,
                                                      item.bits,
                                                      item.initBits,
                                                      item.attr,
                                                      static_cast<uint32_t>(item.waiters.size())});
    }
    std::sort(next.eventFlags.begin(), next.eventFlags.end(), [](const auto &left, const auto &right)
              { return left.id < right.id; });
    {
        std::lock_guard lock(m_snapshotMutex);
        m_snapshot = std::move(next);
    }
}

void EeScheduler::assertExecutor() const
{
    assert(m_executorThread == std::this_thread::get_id());
}

int EeScheduler::allocateThreadId()
{
    for (int attempts = 0; attempts <= kLastThreadId - kFirstThreadId; ++attempts)
    {
        const int candidate = m_nextThreadId;
        m_nextThreadId = candidate == kLastThreadId ? kFirstThreadId : candidate + 1;
        if (!m_threads.contains(candidate))
        {
            return candidate;
        }
    }
    return 0;
}

GuestThread &EeScheduler::acquireInvocationThread()
{
    for (auto &[id, candidate] : m_threads)
    {
        if (id < 0 && candidate.status == EeThreadStatus::Dormant && candidate.invocations.empty())
        {
            return candidate;
        }
    }

    GuestThread dispatcher{};
    dispatcher.id = m_nextInvocationThreadId--;
    dispatcher.initialPriority = 0;
    dispatcher.currentPriority = 0;
    dispatcher.status = EeThreadStatus::Dormant;
    return m_threads.emplace(dispatcher.id, std::move(dispatcher)).first->second;
}

void EeScheduler::enqueueReady(GuestThread &item, bool front)
{
    assert(item.currentPriority >= 0 && item.currentPriority < kPriorityCount);
    item.status = EeThreadStatus::Ready;
    m_kernelReadyHint = std::min(m_kernelReadyHint, item.currentPriority); // [legendia] the BIOS's ready insert
    auto &queue = m_readyQueues[item.currentPriority];
    if (front)
    {
        queue.push_front(item.id);
    }
    else
    {
        queue.push_back(item.id);
    }
}

void EeScheduler::removeReady(GuestThread &item)
{
    if (item.status != EeThreadStatus::Ready)
    {
        return;
    }
    auto &queue = m_readyQueues[item.currentPriority];
    auto it = std::find(queue.begin(), queue.end(), item.id);
    assert(it != queue.end());
    queue.erase(it);
}

GuestThread *EeScheduler::selectReady()
{
    for (auto &queue : m_readyQueues)
    {
        if (queue.empty())
        {
            continue;
        }
        const int id = queue.front();
        queue.pop_front();
        GuestThread *selected = thread(id);
        assert(selected != nullptr);
        assert(selected->status == EeThreadStatus::Ready);
        return selected;
    }
    return nullptr;
}

void EeScheduler::makeRunning(GuestThread &item)
{
    assert(m_currentThreadId == 0);
    assert(item.status == EeThreadStatus::Ready);
    item.status = EeThreadStatus::Running;
    m_currentThreadId = item.id;
    renewTimeSlice();
}

void EeScheduler::makeDormant(GuestThread &item)
{
    removeReady(item);
    removeFromWaitObject(item);
    item.status = EeThreadStatus::Dormant;
    item.wait = {};
    item.resumeCompletion = {};
    item.suspendCount = 0;
    item.wakeupCount = 0;
    item.invocations.clear();
}

void EeScheduler::removeFromWaitObject(GuestThread &item)
{
    const int id = item.id;
    if (item.wait.reason == EeWaitReason::Semaphore)
    {
        const int objectId = std::get<EeSemaphoreWait>(item.wait.payload).id;
        if (EeSemaphore *object = semaphore(objectId))
        {
            auto it = std::find(object->waiters.begin(), object->waiters.end(), id);
            if (it != object->waiters.end())
            {
                object->waiters.erase(it);
            }
        }
    }
    else if (item.wait.reason == EeWaitReason::EventFlag)
    {
        const int objectId = std::get<EeEventFlagWait>(item.wait.payload).id;
        if (EeEventFlag *object = eventFlag(objectId))
        {
            auto it = std::find(object->waiters.begin(), object->waiters.end(), id);
            if (it != object->waiters.end())
            {
                object->waiters.erase(it);
            }
        }
    }
    item.wait = {};
}

void EeScheduler::blockCurrent(EeWaitState wait)
{
    GuestThread *self = currentThread();
    assert(self != nullptr);
    self->wait = std::move(wait);
    self->status = self->suspendCount == 0 ? EeThreadStatus::Waiting : EeThreadStatus::WaitingSuspended;
    m_currentThreadId = 0;
    publishSnapshot();
    m_runtime.eeChargeCycles(kernelSchedulerScanCycles()); // [legendia] the BIOS scheduler picks the next thread
    g_legendiaEeThrows[4].fetch_add(1, std::memory_order_relaxed); // [legendia] PS2X_PERF_LOG
    throw EeDispatcherBlock{};
}

void EeScheduler::makeReady(GuestThread &item, int result, bool interruptSafe)
{
    auto completion = std::move(item.wait.completion);
    item.wait = {};
    setReturnS32(&item.activeContext(), result);
    item.resumeCompletion = std::move(completion);
    if (item.suspendCount != 0)
    {
        item.status = EeThreadStatus::Suspended;
        return;
    }
    enqueueReady(item);
    requestPreemptionIfHigher(item, interruptSafe);
}

void EeScheduler::requestPreemptionIfHigher(const GuestThread &readyThread, bool interruptSafe)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    const GuestThread *running = currentThread();
    if (!running || readyThread.currentPriority >= running->currentPriority)
    {
        return;
    }
    m_rescheduleRequested = true;
    if (interruptSafe || m_insideInterrupt)
    {
        m_checkpointPending.store(true, std::memory_order_release);
    }
}

void EeScheduler::applyPendingPreemption()
{
    if (!m_rescheduleRequested)
    {
        return;
    }
    if (m_currentThreadId == 0)
    {
        m_rescheduleRequested = false;
        m_timeSliceExpired = false;
        return;
    }
    GuestThread *self = currentThread();
    assert(self != nullptr);
    // [legendia] An interrupt is never preempted by a thread: the switch happens when it returns.
    if (!self->invocations.empty() && self->invocations.back().kind == GuestInvocationKind::Interrupt)
        return;
    enqueueReady(*self, !m_timeSliceExpired);
    m_currentThreadId = 0;
    m_rescheduleRequested = false;
    m_timeSliceExpired = false;
}

void EeScheduler::processPendingEvents()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    assertExecutor();
    ++schedLog().pendingCalls;
    processDueDeadlines();
    const uint32_t timerInterrupts = m_pendingEeTimerInterrupts;
    m_pendingEeTimerInterrupts = 0u;
    for (uint32_t timer = 0u; timer < 4u; ++timer)
    {
        if ((timerInterrupts & (1u << timer)) != 0u)
        {
            dispatchIrq(false, 9u + timer);
        }
    }
    // [legendia] Posted events, taken under the lock only when there are any (the count is kept with m_events), into a
    // buffer that keeps its storage: a new std::deque here allocated on every call.
    if (m_eventCount.load(std::memory_order_seq_cst) != 0u)
    {
        std::deque<EeEvent> nested;
        std::deque<EeEvent> &pending = m_eventsTakenDepth == 0 ? m_eventsTaken : nested;
        {
            std::lock_guard lock(m_eventMutex);
            pending.swap(m_events);
            m_eventCount.store(0u, std::memory_order_seq_cst);
        }
        ++m_eventsTakenDepth;
        struct Restore
        {
            int &depth;
            std::deque<EeEvent> &events;
            ~Restore()
            {
                --depth;
                events.clear();
            }
        } restore{m_eventsTakenDepth, pending};
        for (const EeEvent &event : pending)
        {
            processEvent(event);
        }
    }

    {
        // Without the lock: an event posted meanwhile sets the flag again after its count (seq_cst on both sides).
        // [legendia] Only clearing a set flag needs that (a store and a load with a full barrier between, an xchg on
        // x86: ~70 % of this function's time): a flag already clear overwrites nothing, and a poster sets it after its
        // count whenever it posts, so leaving it clear loses no event.
        const uint64_t nextEventCycle = m_nextDeadlineCycle.load(std::memory_order_acquire);
        const bool cycleEventDue = nextEventCycle != 0u && m_eeCycle >= nextEventCycle;
        const bool pendingWork = cycleEventDue || m_stopRequested.load(std::memory_order_acquire);
        if (pendingWork)
            m_checkpointPending.store(true, std::memory_order_seq_cst);
        else if (m_checkpointPending.load(std::memory_order_acquire))
        {
            m_checkpointPending.store(false, std::memory_order_seq_cst);
            if (m_eventCount.load(std::memory_order_seq_cst) != 0u)
                m_checkpointPending.store(true, std::memory_order_seq_cst);
        }
    }
    applyPendingPreemption();
}

void EeScheduler::processDueDeadlines()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    // [legendia] Nothing is due before the earliest deadline (kept by updateNextDeadline; every scheduleEvent runs on
    // this thread): skip the lock and the scan, which ran on every checkpoint.
    {
        const uint64_t next = m_nextDeadlineCycle.load(std::memory_order_acquire);
        if (next == 0u || m_eeCycle < next)
            return;
    }
    for (;;)
    {
        std::vector<ScheduledEvent> due;
        bool anyDue = false;
        std::chrono::steady_clock::time_point pacingDeadline{};
        {
            std::unique_lock lock(m_eventMutex);
            // [legendia] Events fire by guest cycle alone, in guest-cycle order, as on the hardware. Real time only
            // paces the guest at its vblanks: before a due VBlankStart the EE thread sleeps until that vblank's host
            // time. Gating every event (alarms, timers) on its own host deadline, as before, let the host's speed
            // reorder events and move them in guest time (an alarm's host deadline came from "now" when it was set,
            // the vblanks' from their own timeline), so the game's behaviour depended on how fast the host ran.
            for (const ScheduledEvent &item : m_deadlines)
            {
                if (item.deadlineCycle > m_eeCycle)
                    continue;
                anyDue = true;
                if (item.event.type == EeEventType::VBlankStart &&
                    (pacingDeadline == std::chrono::steady_clock::time_point{} || item.hostDeadline < pacingDeadline))
                    pacingDeadline = item.hostDeadline;
            }
            {
                // [legendia] A due frame tick is paced too (the frames come evenly in real time): its host time
                // from the vblank timeline, as the idle wait takes it.
                extern uint32_t legendiaFrameClockHz();
                if (anyDue && legendiaFrameClockHz() != 0u)
                {
                    const ScheduledEvent *nextVblank = nullptr;
                    for (const ScheduledEvent &item : m_deadlines)
                        if (item.event.type == EeEventType::VBlankStart && (!nextVblank || item.deadlineCycle < nextVblank->deadlineCycle))
                            nextVblank = &item;
                    if (nextVblank)
                        for (const ScheduledEvent &item : m_deadlines)
                        {
                            if (item.deadlineCycle > m_eeCycle || item.event.type != EeEventType::FrameTick)
                                continue;
                            const auto host = item.deadlineCycle <= nextVblank->deadlineCycle
                                                  ? nextVblank->hostDeadline - eeCyclesToHostDuration(nextVblank->deadlineCycle - item.deadlineCycle)
                                                  : nextVblank->hostDeadline + eeCyclesToHostDuration(item.deadlineCycle - nextVblank->deadlineCycle);
                            if (pacingDeadline == std::chrono::steady_clock::time_point{} || host < pacingDeadline)
                                pacingDeadline = host;
                        }
                }
            }

            if (!anyDue)
            {
                updateNextDeadline();
                return;
            }

            if (pacingDeadline != std::chrono::steady_clock::time_point{} && !unpaced() &&
                std::chrono::steady_clock::now() < pacingDeadline)
            {
                const auto paceStart = std::chrono::steady_clock::now();
                // [legendia] The wait to the deadline: the high-resolution timer, ended early by a posted event or a
                // stop (paceTimer above). The event is auto-reset, so a signal left from an earlier post ends one
                // wait early and the loop waits again; a post after the check under the lock always signals after it.
                // PS2X_PACE_SPIN_US=<n> stops the timer n microseconds short and spins the rest (measurement).
                // PS2X_PACE_LOG=1 prints how late the wake-ups are, per 600 waits.
                static const int64_t s_spinUs = []() -> int64_t { const char *v = std::getenv("PS2X_PACE_SPIN_US"); return v ? std::atoll(v) : 0ll; }();
                const auto sleepDeadline = s_spinUs > 0 ? pacingDeadline - std::chrono::microseconds(s_spinUs) : pacingDeadline;
                const auto pending = [this]() { return !m_events.empty() || m_stopRequested.load(std::memory_order_acquire); };
#if defined(_WIN32)
                if (paceTimer().timer)
                {
                    while (!pending())
                    {
                        const int64_t left100ns = std::chrono::duration_cast<std::chrono::nanoseconds>(sleepDeadline - std::chrono::steady_clock::now()).count() / 100;
                        if (left100ns <= 0)
                            break;
                        const long long due = -left100ns; // relative
                        SetWaitableTimer(paceTimer().timer, &due, 0, nullptr, nullptr, 0);
                        void *const handles[2] = {paceTimer().timer, paceTimer().wake};
                        lock.unlock();
                        WaitForMultipleObjects(2u, handles, 0, 0xFFFFFFFFu);
                        lock.lock();
                    }
                }
                else
#endif
                if (std::chrono::steady_clock::now() < sleepDeadline)
                    m_eventCv.wait_until(lock, sleepDeadline, pending);
                if (s_spinUs > 0 && !pending())
                {
                    lock.unlock();
                    while (std::chrono::steady_clock::now() < pacingDeadline)
                        _mm_pause();
                    lock.lock();
                }
                {
                    static const bool s_paceLog = std::getenv("PS2X_PACE_LOG") != nullptr;
                    if (s_paceLog && !pending())
                    {
                        static uint64_t s_n = 0, s_sumUs = 0, s_maxUs = 0, s_over[4] = {};
                        const int64_t lateUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - pacingDeadline).count();
                        const uint64_t late = lateUs > 0 ? static_cast<uint64_t>(lateUs) : 0u;
                        ++s_n; s_sumUs += late; s_maxUs = std::max(s_maxUs, late);
                        s_over[0] += late > 250u; s_over[1] += late > 500u; s_over[2] += late > 1000u; s_over[3] += late > 2000u;
                        if (s_n == 600u)
                        {
                            std::fprintf(stderr, "[pace] %llu waits: late mean %llu us, max %llu us, over 0.25/0.5/1/2 ms: %llu %llu %llu %llu\n",
                                         static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_sumUs / s_n), static_cast<unsigned long long>(s_maxUs),
                                         static_cast<unsigned long long>(s_over[0]), static_cast<unsigned long long>(s_over[1]),
                                         static_cast<unsigned long long>(s_over[2]), static_cast<unsigned long long>(s_over[3]));
                            s_n = s_sumUs = s_maxUs = 0; s_over[0] = s_over[1] = s_over[2] = s_over[3] = 0;
                        }
                    }
                }
                ++schedLog().paceWaits;
                schedLog().paceNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - paceStart).count());
                if (!m_events.empty() || m_stopRequested.load(std::memory_order_acquire))
                {
                    updateNextDeadline();
                    return;
                }
            }

            auto firstFuture = std::partition(m_deadlines.begin(), m_deadlines.end(),
                                              [this](const ScheduledEvent &item)
                                              { return item.deadlineCycle <= m_eeCycle; });
            due.insert(due.end(),
                       std::make_move_iterator(m_deadlines.begin()),
                       std::make_move_iterator(firstFuture));
            m_deadlines.erase(m_deadlines.begin(), firstFuture);
            updateNextDeadline();
        }

        std::sort(due.begin(), due.end(), [](const ScheduledEvent &left, const ScheduledEvent &right)
                  {
                      if (left.deadlineCycle != right.deadlineCycle)
                      {
                          return left.deadlineCycle < right.deadlineCycle;
                      }
                      if (left.event.type != right.event.type)
                      {
                          return left.event.type < right.event.type;
                      }
                      if (left.event.id != right.event.id)
                      {
                          return left.event.id < right.event.id;
                      }
                      return left.sequence < right.sequence; });

        if (due.empty())
        {
            return;
        }

        for (ScheduledEvent &scheduled : due)
        {
            if (scheduled.event.type == EeEventType::VBlankStart)
            {
                // A vblank that fired late (the GS or EE fell behind real time) keeps at most two
                // periods of debt. Chaining from every missed deadline would leave a backlog that
                // fires back-to-back once the load drops, running the game faster than real time.
                // [legendia] Re-anchoring to now (no debt) cost a whole period per late frame: a game
                // that renders every second vblank finished its long frame late, then slept a full
                // period for the idle vblank it was owed (~16 ms of every ~90 ms in the 3D scenes).
                const auto now = std::chrono::steady_clock::now();
                {
                    // [legendia] PS2X_SCHED_LOG: vblanks that come more than ~1.3 periods after the previous one (host time).
                    static std::chrono::steady_clock::time_point s_prevVblank{};
                    if (schedLog().on && s_prevVblank != std::chrono::steady_clock::time_point{} && now - s_prevVblank > kVBlankPeriod * 4 / 3)
                        std::fprintf(stderr, "[sched] slow vblank %llu: %.1f ms after the previous (steady %lld ns)\n", static_cast<unsigned long long>(m_vsyncTick + 1u),
                                     std::chrono::duration<double, std::milli>(now - s_prevVblank).count(),
                                     static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count()));
                    s_prevVblank = now;
                }
                const auto hostBase = std::max(scheduled.hostDeadline, now - 2 * kVBlankPeriod);
                scheduleEvent(scheduled.deadlineCycle + kVBlankDurationCycles,
                              hostBase + kVBlankDuration,
                              EeEvent{EeEventType::VBlankEnd, 0, m_vsyncTick + 1u});
                scheduleEvent(scheduled.deadlineCycle + kVBlankPeriodCycles,
                              hostBase + kVBlankPeriod,
                              EeEvent{EeEventType::VBlankStart, 0, 0});
            }
            else if (scheduled.event.type == EeEventType::FrameTick)
            {
                // [legendia] The next frame tick (exact in guest cycles; a late one does not move the clock).
                extern uint32_t legendiaFrameClockConfigured();
                const uint64_t hz = legendiaFrameClockConfigured();
                ++m_frameTickIndex;
                scheduleEvent(m_frameTickBaseCycle + (m_frameTickIndex * kEeClockHz) / hz, std::chrono::steady_clock::now(),
                              EeEvent{EeEventType::FrameTick, 0, 0});
            }
            processEvent(scheduled.event);
        }
    }
}

void EeScheduler::processEvent(const EeEvent &event)
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    switch (event.type)
    {
    case EeEventType::Stop:
        requestStop();
        break;
    case EeEventType::VBlankStart:
        ++schedLog().vblanks;
        flushSnapshot(); // [legendia] the kernel snapshot as of this vblank (debug panel, RAM dumps)
        ++m_vsyncTick;
        g_legendiaVsyncTickForDebug.store(m_vsyncTick, std::memory_order_relaxed); // [legendia] legendia/fps60.cpp
        {
            extern void legendiaApplyGamePatches(uint8_t *rdram); // [legendia] legendia.ini game patches
            legendiaApplyGamePatches(m_rdram);
        }
        // [legendia] The vblank's GS side (vsyncTick for the presentation, the scanout VSync to the GS backend, CSR
        // FIELD) comes after everything queued for the feed thread before it, so it goes into the feed queue
        // (runInFeedOrder; it runs here when the queue is empty). The EE waits only for the previous vblank's
        // marker: at most one frame of overlap, no growing backlog. Guest reads of CSR sync on their own.
        m_runtime.memory().waitFeedTicket(m_vblankFeedTicket, PS2Memory::FeedSync::Vsync);
        {
            static const bool s_feedStats = std::getenv("PS2X_VU1_THREAD_STATS") != nullptr;
            if (s_feedStats && m_runtime.memory().feedThreadEnabled() && (m_vsyncTick % 60u) == 0u)
                std::fprintf(stderr, "[feed] v=%llu %s\n", static_cast<unsigned long long>(m_vsyncTick), m_runtime.memory().feedStatsLine().c_str());
        }
        {
            static const uint64_t s_gsHashEvery = [] { const char *v = std::getenv("PS2X_RAM_HASH_EVERY"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
            const uint64_t tick = m_vsyncTick;
            const int64_t vblankNs = std::chrono::steady_clock::now().time_since_epoch().count();
            // [legendia] With the frame clock the frames are shown at the frame ticks; the vblank shows one only
            // when no tick did since the last vblank (loading, a long frame), so the window never stands still.
            extern uint32_t legendiaFrameClockHz();
            const bool presentAtVblank = legendiaFrameClockHz() == 0u || !m_framePresentedSinceVblank;
            m_framePresentedSinceVblank = false;
            m_vblankFeedTicket = m_runtime.memory().runInFeedOrder([this, tick, vblankNs, presentAtVblank]
            {
                // [legendia] PS2X_GS_PARALLEL_LOG: how far the feed thread trails the EE's vblank.
                extern std::atomic<int64_t> g_legendiaFeedLagNs;
                extern std::atomic<uint64_t> g_legendiaFeedLagCount;
                g_legendiaFeedLagNs.fetch_add(std::chrono::steady_clock::now().time_since_epoch().count() - vblankNs, std::memory_order_relaxed);
                g_legendiaFeedLagCount.fetch_add(1u, std::memory_order_relaxed);
                m_runtime.memory().gs().vsyncTick.store(tick, std::memory_order_release);
                {
                    // [legendia] With the frame clock the renderer's VSync (scanout and present) comes at the frame
                    // ticks instead (FrameTick below).
                    if (presentAtVblank)
                        m_runtime.gsUnsynced().legendiaDumpVsync(tick); // [legendia] PS2X_GS_DUMP, and the VSync to the GS backend
                }
                if (s_gsHashEvery && (tick % s_gsHashEvery) == 0u)
                {
                    extern uint64_t g_legendiaGsStreamHash;
                    std::fprintf(stderr, "[gshash] vblank=%llu hash=%016llx\n", static_cast<unsigned long long>(tick), g_legendiaGsStreamHash);
                    extern uint64_t g_legendiaRawStreamHash; // [legendia] the stream the renderer received (gs_frontend.cpp)
                    std::fprintf(stderr, "[rawhash] vblank=%llu hash=%016llx\n", static_cast<unsigned long long>(tick), g_legendiaRawStreamHash);
                }
                if ((tick & 1u) != 0u)
                    m_runtime.memory().gs().csr.fetch_or(0x2000ull, std::memory_order_acq_rel);
                else
                    m_runtime.memory().gs().csr.fetch_and(~0x2000ull, std::memory_order_acq_rel);
            });
        }
        {
            // [legendia] Determinism check: PS2X_RAM_HASH_EVERY=<n> prints an FNV-1a hash of EE RAM and the EE cycle at
            // every n-th vblank, on the EE thread at the vblank itself (guest time, unlike screenshots). Two runs of
            // the same pad recording must print the same lines, paced or not (PS2X_UNPACED).
            // [legendia] PS2X_RAM_DUMP_AT=<vblank>[,<vblank>...]: writes EE RAM to ram_v<vblank>.bin at those vblanks (EE thread,
            // guest time), to compare game state between exact moments of a replay.
            static const std::vector<uint64_t> s_dumpAt = []
            {
                std::vector<uint64_t> out;
                if (const char *v = std::getenv("PS2X_RAM_DUMP_AT"))
                    for (const char *p = v; *p;)
                    {
                        char *end = nullptr;
                        out.push_back(std::strtoull(p, &end, 10));
                        p = (*end == ',') ? end + 1 : end;
                        if (end == p && *p != 0)
                            break;
                    }
                return out;
            }();
            for (uint64_t at : s_dumpAt)
                if (at == m_vsyncTick)
                {
                    char name[64];
                    std::snprintf(name, sizeof(name), "ram_v%05llu.bin", static_cast<unsigned long long>(at));
                    if (std::FILE *f = std::fopen(name, "wb"))
                    {
                        std::fwrite(m_runtime.memory().getRDRAM(), 1, PS2_RAM_SIZE, f);
                        std::fclose(f);
                    }
                    {
                        // [legendia] With PS2X_WRITER_MAP: who last wrote each word of its range, writers_v<vblank>.bin
                        // (u32 start, u32 end, then u32 pc and u32 ra per word).
                        extern void legendiaWriterMapDump(const char *path);
                        std::snprintf(name, sizeof(name), "writers_v%05llu.bin", static_cast<unsigned long long>(at));
                        legendiaWriterMapDump(name);
                    }
                    {
                        std::vector<uint8_t> iop(0x200000u); // IOP RAM at the same moment (iop_v<vblank>.bin)
                        if (m_runtime.readIopMemory(0u, iop.data(), iop.size()))
                        {
                            std::snprintf(name, sizeof(name), "iop_v%05llu.bin", static_cast<unsigned long long>(at));
                            if (std::FILE *f = std::fopen(name, "wb"))
                            {
                                std::fwrite(iop.data(), 1, iop.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    // Thread and semaphore state at the same guest moment (threads_v<vblank>.txt).
                    std::snprintf(name, sizeof(name), "threads_v%05llu.txt", static_cast<unsigned long long>(at));
                    if (std::FILE *f = std::fopen(name, "w"))
                    {
                        const EeKernelSnapshot snap = snapshot();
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
            static const uint64_t s_every = [] { const char *v = std::getenv("PS2X_RAM_HASH_EVERY"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
            if (s_every && (m_vsyncTick % s_every) == 0u)
            {
                const uint8_t *ram = m_runtime.memory().getRDRAM();
                uint64_t h = 1469598103934665603ull;
                for (uint32_t i = 0; i < PS2_RAM_SIZE; i += 8u)
                {
                    uint64_t w;
                    std::memcpy(&w, ram + i, 8);
                    h = (h ^ w) * 1099511628211ull;
                }
                std::fprintf(stderr, "[ramhash] vblank=%llu cycle=%llu hash=%016llx\n", static_cast<unsigned long long>(m_vsyncTick),
                             static_cast<unsigned long long>(m_eeCycle), static_cast<unsigned long long>(h));
                // [legendia] IOP RAM and the SPU2 output so far (see ps2_iop_host.cpp).
                extern uint64_t g_legendiaAudioHash, g_legendiaAudioFrames;
                static std::vector<uint8_t> s_iopRam(2u * 1024u * 1024u);
                uint64_t ih = 1469598103934665603ull;
                if (m_runtime.readIopMemory(0u, s_iopRam.data(), s_iopRam.size()))
                    for (size_t i = 0; i < s_iopRam.size(); i += 8u)
                    {
                        uint64_t w;
                        std::memcpy(&w, s_iopRam.data() + i, 8);
                        ih = (ih ^ w) * 1099511628211ull;
                    }
                std::fprintf(stderr, "[iophash] vblank=%llu ram=%016llx audio=%016llx frames=%llu\n",
                             static_cast<unsigned long long>(m_vsyncTick), static_cast<unsigned long long>(ih),
                             static_cast<unsigned long long>(g_legendiaAudioHash), static_cast<unsigned long long>(g_legendiaAudioFrames));
            }
        }
        {
            // [legendia] The frame end's wait takes its vsync flag at the frame tick, not here. This relies on the
            // frame end being the only one that registers a vsync flag (SetVSyncFlag) while g_legendiaFrameWait is set:
            // the flag is set by the hook at the entry of the frame end's sceGsSyncV and cleared right after it.
            extern bool g_legendiaFrameWait;
            if (g_legendiaFrameWait)
                goto legendia_vsync_flag_done;
        }
        writeGuestU32(m_vsyncFlagAddress, 1u);
        if (m_vsyncTickAddress != 0u)
        {
            const uint32_t physical = m_vsyncTickAddress & 0x1FFFFFFFu;
            if (m_rdram && physical <= PS2_RAM_SIZE - sizeof(uint64_t))
            {
                // [legendia] The kernel stores GS CSR here, not a vblank count: libgraph's sceGsSyncV returns its
                // FIELD bit (bit 13), and the game paces interlaced frames on it. FIELD is the new vblank's (the
                // marker in the feed queue sets it in CSR itself). Known difference: SIGNAL and FINISH (bits 0-1)
                // are left out, because the feed thread sets them as it draws and reading them here without waiting
                // for the queue would not be deterministic; libgraph only reads FIELD.
                const uint64_t csr = (m_runtime.memory().gs().csr.load(std::memory_order_acquire) & ~0x2003ull) |
                                     ((m_vsyncTick & 1u) != 0u ? 0x2000ull : 0ull);
                std::memcpy(m_rdram + physical, &csr, sizeof(csr));
            }
        }
        m_vsyncFlagAddress = 0u;
        m_vsyncTickAddress = 0u;
    legendia_vsync_flag_done:
        completeVSync(m_vsyncTick);
        if (m_gsVSyncCallback != 0u && m_runtime.hasFunction(m_gsVSyncCallback))
        {
            GuestInvocation invocation{};
            invocation.kind = GuestInvocationKind::GsCallback;
            invocation.context.pc = m_gsVSyncCallback;
            SET_GPR_U32(&invocation.context, 4, static_cast<uint32_t>(m_vsyncTick));
            SET_GPR_U32(&invocation.context, 28, m_gsVSyncCallbackGp);
            SET_GPR_U32(&invocation.context, 29, m_gsVSyncCallbackSp);
            SET_GPR_U32(&invocation.context, 31, 0u);
            queueInvocation(std::move(invocation));
        }
        dispatchIrq(false, 2u);
        break;
    case EeEventType::ExternalWake:
        completeExternalWait(event.id, event.value, KE_OK);
        break;
    case EeEventType::VBlankEnd:
        dispatchIrq(false, 3u);
        break;
    case EeEventType::FrameTick:
    {
        // [legendia] A tick of the frame clock. The frame end's wait (if the game is in it) gets what a vblank gives
        // sceGsSyncV: the kernel's vsync flag and CSR. The renderer's VSync (scanout, present) goes into the feed
        // queue after everything queued before the tick, as the vblank's does without the frame clock.
        extern uint32_t legendiaFrameClockHz();
        extern bool g_legendiaFrameWait;
        extern uint64_t g_legendiaFrameTicks;
        ++g_legendiaFrameTicks;
        if (legendiaFrameClockHz() == 0u)
            break;
        if (!g_legendiaFrameWait)
            break; // the game is still working on its frame (or loading): nothing new to show at this tick
        {
            // [legendia] A menu page (legendiaFrameHalfRate, legendia/fps60.cpp) is drawn 60 times a second whatever
            // the frame clock's rate: its frame ends at the ticks that are whole 60ths only, and its time step grows
            // with the ticks as for any longer frame. Decided from the game's own state, so every run has the same
            // frames.
            extern bool legendiaFrameHalfRate();
            const uint32_t per60 = legendiaFrameClockHz() / 60u;
            if (per60 > 1u && g_legendiaFrameTicks % per60 != 0u && legendiaFrameHalfRate())
            {
                extern uint64_t g_legendiaFrameWaitFrom;
                g_legendiaFrameWaitFrom = g_legendiaFrameTicks; // (INTC_STAT keeps reading "no tick yet")
                break;
            }
        }
        {
            // Trial, off by default (PS2X_FPS_ADAPTIVE=1): while the renderer has not shown the previous frame yet (or
            // the feed thread has not passed it on) the tick ends no frame; the frame takes one more tick and its
            // time step grows with it, so the frame rate follows what the renderer manages. It makes the frames
            // depend on the host's timing: a recording does not replay the same, and an unpaced run never ends a
            // frame (the renderer always has the vblank's present queued). Without it a late renderer holds the EE
            // thread at the tick (waitFeedTicket below), as it does at the vblank without the frame clock, and the
            // frames are the same in every run.
            extern std::atomic<uint32_t> g_legendiaRendererVsyncsAhead;
            static const bool s_adaptive = std::getenv("PS2X_FPS_ADAPTIVE") != nullptr && !unpaced();
            if (s_adaptive && (!m_runtime.memory().feedTicketDone(m_frameFeedTicket) ||
                               g_legendiaRendererVsyncsAhead.load(std::memory_order_relaxed) != 0u))
            {
                extern uint64_t g_legendiaFrameWaitFrom;
                g_legendiaFrameWaitFrom = g_legendiaFrameTicks; // (INTC_STAT keeps reading "no tick yet")
                break;
            }
        }
        writeGuestU32(m_vsyncFlagAddress, 1u);
        if (m_vsyncTickAddress != 0u)
        {
            const uint32_t physical = m_vsyncTickAddress & 0x1FFFFFFFu;
            if (m_rdram && physical <= PS2_RAM_SIZE - sizeof(uint64_t))
            {
                const uint64_t csr = (m_runtime.memory().gs().csr.load(std::memory_order_acquire) & ~0x2003ull) |
                                     ((g_legendiaFrameTicks & 1u) != 0u ? 0x2000ull : 0ull);
                std::memcpy(m_rdram + physical, &csr, sizeof(csr));
            }
        }
        m_vsyncFlagAddress = 0u;
        m_vsyncTickAddress = 0u;
        m_runtime.memory().waitFeedTicket(m_frameFeedTicket, PS2Memory::FeedSync::Vsync);
        {
            const uint64_t tick = m_vsyncTick;
            m_frameFeedTicket = m_runtime.memory().runInFeedOrder([this, tick]
            {
                m_runtime.gsUnsynced().legendiaDumpVsync(tick);
            });
        }
        m_framePresentedSinceVblank = true;
        break;
    }
    case EeEventType::Dmac:
        break;
    case EeEventType::Alarm:
    {
        auto it = m_alarms.find(static_cast<int>(event.id));
        if (it == m_alarms.end())
        {
            break;
        }
        const EeAlarm alarm = it->second;
        m_alarms.erase(it);
        GuestInvocation invocation{};
        invocation.kind = GuestInvocationKind::Alarm;
        invocation.context.pc = alarm.handler;
        SET_GPR_U32(&invocation.context, 4, static_cast<uint32_t>(alarm.id));
        SET_GPR_U32(&invocation.context, 5, static_cast<uint32_t>(alarm.ticks));
        SET_GPR_U32(&invocation.context, 6, alarm.argument);
        SET_GPR_U32(&invocation.context, 28, alarm.gp);
        SET_GPR_U32(&invocation.context, 29, 0u);
        SET_GPR_U32(&invocation.context, 31, 0u);
        queueInvocation(std::move(invocation));
        break;
    }
    }
}

void EeScheduler::finishEventWaiters(EeEventFlag &flag, bool interruptSafe)
{
    for (auto it = flag.waiters.begin(); it != flag.waiters.end();)
    {
        GuestThread *waiter = thread(*it);
        assert(waiter != nullptr);
        const EeEventFlagWait wait = std::get<EeEventFlagWait>(waiter->wait.payload);
        if (!eventCondition(flag.bits, wait.bits, wait.mode))
        {
            ++it;
            continue;
        }
        const uint32_t observed = flag.bits;
        writeGuestU32(wait.resultAddress, observed);
        if ((wait.mode & WEF_CLEAR_ALL) != 0u)
        {
            flag.bits = 0;
        }
        else if ((wait.mode & WEF_CLEAR) != 0u)
        {
            flag.bits &= ~wait.bits;
        }
        it = flag.waiters.erase(it);
        makeReady(*waiter, KE_OK, interruptSafe);
    }
}

bool EeScheduler::eventCondition(uint32_t current, uint32_t requested, uint32_t mode)
{
    return (mode & WEF_OR) != 0u ? (current & requested) != 0u
                                 : (current & requested) == requested;
}

int EeScheduler::waitObjectId(const EeWaitState &wait)
{
    switch (wait.reason)
    {
    case EeWaitReason::Semaphore:
        return std::get<EeSemaphoreWait>(wait.payload).id;
    case EeWaitReason::EventFlag:
        return std::get<EeEventFlagWait>(wait.payload).id;
    default:
        return 0;
    }
}

void EeScheduler::writeGuestU32(uint32_t address, uint32_t value)
{
    if (address == 0u)
    {
        return;
    }
    const uint32_t physical = address & 0x1FFFFFFFu;
    if (!m_rdram || physical > PS2_RAM_SIZE - sizeof(value))
    {
        return;
    }
    std::memcpy(m_rdram + physical, &value, sizeof(value));
}

void EeScheduler::waitForEvent()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    std::unique_lock lock(m_eventMutex);
    if (!m_events.empty() || m_stopRequested.load(std::memory_order_acquire))
    {
        return;
    }
    const uint64_t timerCycles = m_runtime.memory().cyclesUntilNextEeTimerInterrupt();
    const bool hasTimerDeadline = timerCycles != std::numeric_limits<uint64_t>::max();
    if (m_deadlines.empty() && !hasTimerDeadline)
    {
        m_eventCv.wait(lock, [this]()
                       { return !m_events.empty() || m_stopRequested.load(std::memory_order_acquire); });
        return;
    }

    // [legendia] The next stop is the earliest in guest cycles (event or EE timer). Its host time comes from the
    // vblank timeline (the next VBlankStart's host deadline, moved by the cycles between them), the only place
    // guest time is tied to real time. An alarm's own host deadline was taken from "now" when it was set, so idle
    // sleeps after a slow stretch (loading) slept too long and the guest fell below 60 vblanks/s (audio underruns).
    uint64_t deadlineCycle = std::numeric_limits<uint64_t>::max();
    const ScheduledEvent *nextVblank = nullptr;
    for (const ScheduledEvent &item : m_deadlines)
    {
        if (item.deadlineCycle < deadlineCycle)
            deadlineCycle = item.deadlineCycle;
        if (item.event.type == EeEventType::VBlankStart && (!nextVblank || item.deadlineCycle < nextVblank->deadlineCycle))
            nextVblank = &item;
    }
    if (hasTimerDeadline && m_eeCycle + timerCycles < deadlineCycle)
        deadlineCycle = m_eeCycle + timerCycles;
    // [legendia] While IOP RPC servers work on EE requests, idle time passes in small steps: the IOP runs in them
    // and its reply (a SIF0 packet, DMAC cause 5) wakes the EE within microseconds, as on the hardware, instead of
    // at the next deadline (often the next vblank).
    constexpr uint64_t kSifIdleStepCycles = 8192u; // ~28 us of EE time, 1024 IOP cycles
    if (m_runtime.iopSifBusy() && m_eeCycle + kSifIdleStepCycles < deadlineCycle)
        deadlineCycle = m_eeCycle + kSifIdleStepCycles;
    std::chrono::steady_clock::time_point hostDeadline;
    if (nextVblank)
        hostDeadline = deadlineCycle <= nextVblank->deadlineCycle
                           ? nextVblank->hostDeadline - eeCyclesToHostDuration(nextVblank->deadlineCycle - deadlineCycle)
                           : nextVblank->hostDeadline + eeCyclesToHostDuration(deadlineCycle - nextVblank->deadlineCycle);
    else
        hostDeadline = std::chrono::steady_clock::now() + eeCyclesToHostDuration(deadlineCycle > m_eeCycle ? deadlineCycle - m_eeCycle : 0u);

    SchedLog &slog = schedLog();
    const auto waitStart = slog.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (slog.on)
    {
        static int s_detail = 0;
        const double ms = std::chrono::duration<double, std::milli>(hostDeadline - waitStart).count();
        if (ms > 0.2 && m_vsyncTick > 4000u && s_detail < 60)
        {
            ++s_detail;
            int evType = -1;
            uint64_t evCycle = 0;
            for (const ScheduledEvent &e : m_deadlines)
                if (evType < 0 || e.deadlineCycle < evCycle)
                {
                    evType = static_cast<int>(e.event.type);
                    evCycle = e.deadlineCycle;
                }
            std::fprintf(stderr, "[sched:wait] tick=%llu sleep=%.2fms toDeadline=%.0fk cyc timer=%s timerCyc=%.0fk nextEv=%d evCyc=%.0fk deadlines=%zu\n",
                         static_cast<unsigned long long>(m_vsyncTick), ms, (deadlineCycle - m_eeCycle) / 1000.0,
                         hasTimerDeadline ? "y" : "n", hasTimerDeadline ? timerCycles / 1000.0 : -1.0, evType,
                         evType >= 0 ? (evCycle - m_eeCycle) / 1000.0 : -1.0, m_deadlines.size());
        }
    }
    const bool signaled = unpaced() ? (!m_events.empty() || m_stopRequested.load(std::memory_order_acquire))
                                    : m_eventCv.wait_until(lock, hostDeadline, [this]()
                                                           { return !m_events.empty() ||
                                                                    m_stopRequested.load(std::memory_order_acquire); });
    if (slog.on)
    {
        ++slog.waits;
        slog.waitNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count());
        slog.signaled += signaled ? 1u : 0u;
        slog.timerWaits += hasTimerDeadline ? 1u : 0u;
    }
    if (!signaled)
    {
        const uint64_t elapsed = deadlineCycle > m_eeCycle ? deadlineCycle - m_eeCycle : 0u;
        lock.unlock();
        const auto catchupStart = slog.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint64_t remaining = elapsed;
        while (remaining > 0u)
        {
            const uint32_t step = static_cast<uint32_t>(std::min<uint64_t>(remaining, std::numeric_limits<uint32_t>::max()));
            accountCycles(step);
            remaining -= step;
        }
        m_checkpointPending.store(true, std::memory_order_release);
        if (slog.on)
        {
            slog.skipCycles += elapsed;
            slog.catchupNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - catchupStart).count());
        }
    }
    if (slog.on)
        slog.report(m_eeCycle);
}

void EeScheduler::scheduleEvent(uint64_t deadlineCycle,
                                std::chrono::steady_clock::time_point hostDeadline,
                                EeEvent event)
{
    {
        std::lock_guard lock(m_eventMutex);
        m_deadlines.push_back(ScheduledEvent{deadlineCycle, hostDeadline, event, ++m_eventSequence});
        updateNextDeadline();
    }
    m_eventCv.notify_one();
}

void EeScheduler::updateNextDeadline()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    if (m_deadlines.empty())
    {
        m_nextDeadlineCycle.store(0u, std::memory_order_release);
        return;
    }
    const auto it = std::min_element(m_deadlines.begin(), m_deadlines.end(),
                                     [](const ScheduledEvent &left, const ScheduledEvent &right)
                                     {
                                         if (left.deadlineCycle != right.deadlineCycle)
                                         {
                                             return left.deadlineCycle < right.deadlineCycle;
                                         }
                                         return left.sequence < right.sequence;
                                     });
    m_nextDeadlineCycle.store(it->deadlineCycle, std::memory_order_release);
}

bool EeScheduler::hasReadyAtOrAbovePriority(int priority) const
{
    const int last = std::clamp(priority, 0, kPriorityCount - 1);
    for (int p = 0; p <= last; ++p)
    {
        if (!m_readyQueues[static_cast<size_t>(p)].empty())
        {
            return true;
        }
    }
    return false;
}

void EeScheduler::renewTimeSlice()
{
    ps2EeCpSync(); // [legendia] the inline checkpoints' cycles first (ps2_memory.h)
    m_sliceEndCycle = m_eeCycle + kDefaultTimeSliceCycles;
    m_timeSliceExpired = false;
}

void EeScheduler::copyMainContextToRuntime()
{
    const GuestThread *main = thread(kMainThreadId);
    if (main)
    {
        m_runtime.m_cpuContext = main->context;
    }
}

void EeScheduler::publishDebugContext(const R5900Context &context)
{
    m_runtime.m_debugPc.store(context.pc, std::memory_order_relaxed);
    m_runtime.m_debugRa.store(getRegU32(&context, 31), std::memory_order_relaxed);
    m_runtime.m_debugSp.store(getRegU32(&context, 29), std::memory_order_relaxed);
    m_runtime.m_debugGp.store(getRegU32(&context, 28), std::memory_order_relaxed);
}

void EeScheduler::publishIdleDebugContext()
{
    // Temporary IRQ/RPC/alarm invocations deliberately return to PC=0. Once
    // the scheduler is idle, show a real EE thread context instead of leaving
    // the debugger pinned to that completed dispatcher frame.
    const GuestThread *selected = thread(kMainThreadId);
    if (!selected)
    {
        for (const auto &[id, candidate] : m_threads)
        {
            if (id > 0 && candidate.status != EeThreadStatus::Dormant)
            {
                selected = &candidate;
                break;
            }
        }
    }

    if (selected)
    {
        publishDebugContext(selected->activeContext());
    }
}
