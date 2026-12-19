// [legendia] EeScheduler is written in several files, by what the code does:
//   EeScheduler.cpp            made and reset, the EE thread's loop (run), the EE clock, the checkpoints, the IOP's
//                              share of EE time, the snapshot for the debug view (this file)
//   EeSchedulerEvents.cpp      events and deadlines, the pacing against real time, the idle wait
//   EeSchedulerThreads.cpp     the guest threads and the ready queues
//   EeSchedulerWaits.cpp       semaphores, event flags, vblank and outside waits
//   EeSchedulerInterrupts.cpp  alarms, interrupt handlers, invocations
//   EeSchedulerInternal.h      what they share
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

// [legendia] EeDispatcherTransfer throws per site (startThread, transferIfRequested, invokeCurrent,
// invokeCurrentSequence, blockCurrent), for the [perf] line.
std::atomic<uint64_t> g_legendiaEeThrows[5];
uint64_t g_legendiaGsStreamHash = 1469598103934665603ull; // [legendia] see the GIF arbiter callback in ps2_runtime_setup.cpp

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
