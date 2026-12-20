// [legendia] EeScheduler: time and events. Events posted to the EE thread and taken there (a vblank, an interrupt,
// an alarm, a wait that ended), the deadlines in EE cycles, the pacing against real time, the idle wait, and an
// interrupt cause handed to its handlers. Moved out of EeScheduler.cpp unchanged.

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
#include "EeSchedulerInternal.h"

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
                    extern uint64_t g_legendiaRawStreamHash; // [legendia] the stream the renderer received (gs_frontend_dump.cpp)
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
