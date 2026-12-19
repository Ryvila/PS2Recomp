#pragma once

#include "ps2_runtime.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

// This exception is the EE equivalent of a longjmp to the dispatcher.  It is
// not an error and must only be caught at EeScheduler::run().
struct EeDispatcherTransfer
{
};
// [legendia] A transfer that leaves every context where it is (the current thread blocks, or yields to another):
// PS2Runtime::dispatchGuestBranch catches it at the guest call it passes first and returns through the generated code
// with g_legendiaEeYield set, as a checkpoint does, so the unwinding covers the few frames down to the system call
// instead of the whole guest call stack (Windows' unwinder walks each frame in a 170 MB image). The scheduler sees
// the same state either way. Invocations (interrupt handlers, callbacks) and thread starts change the context storage
// and still throw EeDispatcherTransfer to the scheduler.
struct EeDispatcherBlock final : EeDispatcherTransfer
{
};

enum class EeThreadStatus : uint8_t
{
    Running,
    Ready,
    Waiting,
    WaitingSuspended,
    Suspended,
    Dormant,
};

enum class EeWaitReason : uint8_t
{
    None,
    Sleep,
    Semaphore,
    EventFlag,
    VSync,
    External,
    Mpeg,
};

struct EeSemaphoreWait
{
    int id = 0;
};

struct EeEventFlagWait
{
    int id = 0;
    uint32_t bits = 0;
    uint32_t mode = 0;
    uint32_t resultAddress = 0;
};

struct EeVSyncWait
{
    uint64_t afterTick = 0;
    int fixedResult = -1;
};

struct EeExternalWait
{
    uint32_t type = 0;
    uint64_t token = 0;
};

using EeWaitPayload = std::variant<std::monostate,
                                   EeSemaphoreWait,
                                   EeEventFlagWait,
                                   EeVSyncWait,
                                   EeExternalWait>;

struct EeWaitState
{
    EeWaitReason reason = EeWaitReason::None;
    EeWaitPayload payload{};
    std::function<void(R5900Context &)> completion;
};

enum class GuestInvocationKind : uint8_t
{
    Interrupt,
    Alarm,
    GsCallback,
    RpcCallback,
    SyscallOverride,
    ExitHandler,
    HleCall,
    SifCommand,
};

struct GuestInvocation
{
    GuestInvocationKind kind = GuestInvocationKind::Interrupt;
    uint64_t sequence = 0;
    uint64_t tag = 0;
    R5900Context context{};
    std::function<void(const R5900Context &, R5900Context &)> onComplete;
};

// [legendia] A FIFO of guest invocations in a ring that keeps its storage: std::deque allocated a block per element
// for an element this large (the context is over 1 KB), once per interrupt.
class GuestInvocationQueue
{
public:
    bool empty() const noexcept { return m_count == 0u; }
    size_t size() const noexcept { return m_count; }
    GuestInvocation &front() noexcept { return m_slots[m_head]; }
    void pop_front() noexcept
    {
        m_slots[m_head].onComplete = nullptr;
        m_head = (m_head + 1u) % m_slots.size();
        --m_count;
    }
    void push_back(GuestInvocation &&invocation)
    {
        if (m_count == m_slots.size())
            grow();
        m_slots[(m_head + m_count) % m_slots.size()] = std::move(invocation);
        ++m_count;
    }
    void clear() noexcept
    {
        while (!empty())
            pop_front();
        m_head = 0u;
    }

private:
    void grow()
    {
        std::vector<GuestInvocation> bigger(m_slots.empty() ? 8u : m_slots.size() * 2u);
        for (size_t i = 0; i < m_count; ++i)
            bigger[i] = std::move(m_slots[(m_head + i) % m_slots.size()]);
        m_slots.swap(bigger);
        m_head = 0u;
    }
    std::vector<GuestInvocation> m_slots;
    size_t m_head = 0u;
    size_t m_count = 0u;
};

struct GuestThread
{
    int id = 0;
    R5900Context context{};
    uint32_t entry = 0;
    uint32_t stack = 0;
    uint32_t stackSize = 0;
    uint32_t gp = 0;
    uint32_t attr = 0;
    uint32_t option = 0;
    uint32_t arg = 0;
    int initialPriority = 0;
    int currentPriority = 0;
    EeThreadStatus status = EeThreadStatus::Dormant;
    int suspendCount = 0;
    uint32_t wakeupCount = 0;
    bool ownsStack = false;
    uint32_t tlsBase = 0;
    EeWaitState wait{};
    std::function<void(R5900Context &)> resumeCompletion;
    std::vector<GuestInvocation> invocations;

    [[nodiscard]] R5900Context &activeContext()
    {
        return invocations.empty() ? context : invocations.back().context;
    }

    [[nodiscard]] const R5900Context &activeContext() const
    {
        return invocations.empty() ? context : invocations.back().context;
    }
};

struct EeSemaphore
{
    int id = 0;
    int count = 0;
    int maxCount = 0;
    int initCount = 0;
    uint32_t attr = 0;
    uint32_t option = 0;
    std::deque<int> waiters;
};

struct EeEventFlag
{
    int id = 0;
    uint32_t attr = 0;
    uint32_t option = 0;
    uint32_t initBits = 0;
    uint32_t bits = 0;
    std::deque<int> waiters;
};

struct EeAlarm
{
    int id = 0;
    uint16_t ticks = 0;
    uint32_t handler = 0;
    uint32_t argument = 0;
    uint32_t gp = 0;
    uint32_t sp = 0;
};

struct EeIrqHandler
{
    int id = 0;
    uint32_t cause = 0;
    uint32_t handler = 0;
    uint32_t argument = 0;
    uint32_t gp = 0;
    uint32_t sp = 0;
    bool enabled = true;
    int order = 0;
};

struct EeThreadSnapshot
{
    int id = 0;
    uint32_t pc = 0;
    uint32_t ra = 0;
    uint32_t sp = 0;
    uint32_t contextGp = 0;
    uint32_t entry = 0;
    uint32_t stack = 0;
    uint32_t stackSize = 0;
    uint32_t gp = 0;
    int initialPriority = 0;
    int currentPriority = 0;
    EeThreadStatus status = EeThreadStatus::Dormant;
    EeWaitReason waitReason = EeWaitReason::None;
    int waitId = 0;
    int suspendCount = 0;
    uint32_t wakeupCount = 0;
    uint32_t invocationDepth = 0;
};

struct EeSemaphoreSnapshot
{
    int id = 0;
    int count = 0;
    int maxCount = 0;
    uint32_t waiters = 0;
};

struct EeEventFlagSnapshot
{
    int id = 0;
    uint32_t bits = 0;
    uint32_t initBits = 0;
    uint32_t attr = 0;
    uint32_t waiters = 0;
};

struct EeKernelSnapshot
{
    uint64_t sequence = 0;
    uint64_t eeCycle = 0;
    uint64_t sliceEndCycle = 0;
    uint64_t nextEventCycle = 0;
    int runningThreadId = 0;
    std::vector<EeThreadSnapshot> threads;
    std::vector<EeSemaphoreSnapshot> semaphores;
    std::vector<EeEventFlagSnapshot> eventFlags;
};

enum class EeEventType : uint8_t
{
    Stop,
    VBlankStart,
    VBlankEnd,
    Dmac,
    ExternalWake,
    Alarm,
    FrameTick, // [legendia] the frame clock above 60 Hz (PS2X_FPS, legendia/fps60.cpp)
};

struct EeEvent
{
    EeEventType type = EeEventType::ExternalWake;
    uint32_t id = 0;
    uint64_t value = 0;
};

struct EeThreadCreateParams
{
    uint32_t attr = 0;
    uint32_t entry = 0;
    uint32_t stack = 0;
    uint32_t stackSize = 0;
    uint32_t gp = 0;
    int priority = 0;
    uint32_t option = 0;
};

class EeScheduler
{
public:
    static constexpr int kMainThreadId = 1;
    static constexpr int kFirstThreadId = 2;
    static constexpr int kLastThreadId = 255;
    static constexpr int kPriorityCount = 128;
    static constexpr uint64_t kEeClockHz = 294912000ull;
    static constexpr uint32_t kGeneratedCheckpointCycles = 32u;
    static constexpr uint32_t kGuestDispatchCycles = 8u;
    static constexpr uint64_t kDefaultTimeSliceCycles = 65536ull;
    // Guest checkpoints arrive every few dozen cycles; running the IOP that often spent more time
    // in its scheduler than in IRX code. One IOP time slice (256 IOP cycles) per batch keeps the
    // processors within a few microseconds of each other.
    static constexpr uint64_t kIopBatchEeCycles = 2048ull;
    // [legendia] The batch in use: kIopBatchEeCycles, or PS2X_IOP_BATCH=<EE cycles> (measurement only: how the game
    // depends on the IOP's lockstep). Read once at start (EeScheduler.cpp).
    static const uint64_t s_iopBatchEeCycles;
    void setIopBatchEeCycles(uint64_t cycles) noexcept { m_iopBatchEeCycles = cycles; }

    explicit EeScheduler(PS2Runtime &runtime);
    ~EeScheduler();

    EeScheduler(const EeScheduler &) = delete;
    EeScheduler &operator=(const EeScheduler &) = delete;

    void reset(uint8_t *rdram, const R5900Context &mainContext);
    void run();
    void requestStop();
    void postEvent(EeEvent event);
    [[nodiscard]] bool checkpointDue(uint32_t cycles = kGeneratedCheckpointCycles) noexcept;
    // [legendia] checkpointDue's common case (no event due, the slice and the IOP batch not over, no timer interrupt):
    // true when it only advanced the clocks. Otherwise it changed nothing, and checkpointDueFull decides.
    bool checkpointFast(uint32_t cycles) noexcept;
    bool checkpointDueFull(uint32_t cycles) noexcept;
    // [legendia] The room for the inline checkpoint (ps2_memory.h, g_eeCpLimit): after a checkpoint that goes on, the
    // raw cycles checkpointFast would take without deciding anything else. Opens none when it would take none.
    void armCheckpointRoom() noexcept;
    // [legendia] ps2EeCpSync on the EE thread: charges g_eeCpAcc as checkpointFast does (true; false would be a bug in
    // the room) and closes the room.
    bool foldCheckpointRoom() noexcept;
    // Advances EE time and runs the IOP up to it immediately.
    void accountCycles(uint32_t cycles) noexcept;
    [[nodiscard]] bool isExecutingGuest() const noexcept;

    // Kernel object API. All calls except postEvent/requestStop execute on the
    // EE executor and therefore need no host synchronization.
    void setupCurrentThread(uint32_t stack, uint32_t stackSize, uint32_t gp);
    int createThread(const EeThreadCreateParams &params);
    int deleteThread(int id, uint32_t &ownedStack);
    int startThread(int id, uint32_t arg, const R5900Context &caller, bool interruptSafe);
    [[noreturn]] void exitCurrent(bool deleteThread);
    int terminateThread(int id, uint32_t &ownedStack, bool interruptSafe);
    int suspendThread(int id, bool interruptSafe);
    int resumeThread(int id, bool interruptSafe);
    void sleepCurrent();
    int wakeupThread(int id, bool interruptSafe);
    int cancelWakeup(int id);
    int changePriority(int id, int priority, bool interruptSafe, int &oldPriority);
    int rotateReadyQueue(int priority, bool interruptSafe);
    int releaseWait(int id, bool interruptSafe);
    void transferIfRequested(bool interruptSafe);

    int createSemaphore(int initCount, int maxCount, uint32_t attr, uint32_t option);
    int deleteSemaphore(int id, bool interruptSafe);
    int signalSemaphore(int id, bool interruptSafe);
    int pollSemaphore(int id);
    void waitSemaphore(int id);

    int createEventFlag(uint32_t initialBits, uint32_t attr, uint32_t option);
    int deleteEventFlag(int id, bool interruptSafe);
    int setEventFlag(int id, uint32_t bits, bool interruptSafe);
    int clearEventFlag(int id, uint32_t mask);
    int pollEventFlag(int id, uint32_t bits, uint32_t mode, uint32_t &observedBits);
    void waitEventFlag(int id, uint32_t bits, uint32_t mode, uint32_t resultAddress);

    int setAlarm(uint16_t ticks, uint32_t handler, uint32_t argument, uint32_t gp, uint32_t sp);
    int cancelAlarm(int id);
    void queueInvocation(GuestInvocation invocation);
    [[noreturn]] void invokeCurrent(GuestInvocation invocation);
    [[noreturn]] void invokeCurrentSequence(std::vector<GuestInvocation> invocations);
    [[nodiscard]] bool hasInvocation(GuestInvocationKind kind, uint64_t tag) const;
    [[nodiscard]] uint32_t invocationStackTop();

    int addIrqHandler(bool dmac,
                      uint32_t cause,
                      uint32_t handler,
                      bool append,
                      uint32_t argument,
                      uint32_t gp,
                      uint32_t sp);
    int removeIrqHandler(bool dmac, uint32_t cause, int id);
    int setIrqHandlerEnabled(bool dmac, int id, bool enabled);
    int setIrqCauseEnabled(bool dmac, uint32_t cause, bool enabled);
    void dispatchIrq(bool dmac, uint32_t cause);
    // [legendia] What a DMAC interrupt of this cause charges when it runs no handler (legendia/model_draw.cpp, for the
    // scratchpad DMA it does without): 0 when the cause is masked; ~0 when there are handlers to run.
    uint32_t idleDmacIrqCycles(uint32_t cause)
    {
        if ((m_enabledDmacMask & (1u << cause)) == 0u)
            return 0u;
        return irqHandlersFor(true, cause).empty() ? kIrqKernelCycles : ~0u;
    }
    static constexpr uint32_t kIrqKernelCycles = 280u, kIrqHandlerCycles = 95u; // (dispatchIrq)
    void setVSyncFlag(uint32_t flagAddress, uint32_t tickAddress);
    [[nodiscard]] uint64_t currentVSyncTick() const noexcept;
    // [legendia] EE thread only: guest cycle charged so far, and the next scheduled event (0: none).
    [[nodiscard]] uint64_t guestCycle() const noexcept
    {
        ps2EeCpSync();
        return m_eeCycle;
    }
    [[nodiscard]] uint64_t nextDeadlineCycle() const noexcept
    {
        ps2EeCpSync();
        return m_nextDeadlineCycle.load(std::memory_order_acquire);
    }
    // [legendia] The generated code's cycles (before the EE clock scale, see eeClockScaled) that bring the scheduler's
    // EE time to its next deadline, `pending` such cycles not charged yet: what a polling loop skips when nothing
    // can change until then (0 when the deadline is reached).
    [[nodiscard]] uint64_t rawCyclesToNextDeadline(uint64_t pending) const noexcept;
    uint32_t setGsVSyncCallback(uint32_t callback, uint32_t gp, uint32_t sp);

    [[noreturn]] void waitVSync(uint64_t afterTick, int fixedResult = -1, std::function<void(R5900Context &)> completion = {});
    void completeVSync(uint64_t tick);
    void completeExternalWait(uint32_t type, uint64_t token, int result);
    [[noreturn]] void waitExternal(EeWaitReason reason, uint32_t type, uint64_t token, std::function<void(R5900Context &)> completion = {});

    [[nodiscard]] GuestThread *thread(int id);
    [[nodiscard]] const GuestThread *thread(int id) const;
    [[nodiscard]] EeSemaphore *semaphore(int id);
    [[nodiscard]] const EeSemaphore *semaphore(int id) const;
    [[nodiscard]] EeEventFlag *eventFlag(int id);
    [[nodiscard]] const EeEventFlag *eventFlag(int id) const;
    [[nodiscard]] GuestThread *currentThread();
    [[nodiscard]] const GuestThread *currentThread() const;
    [[nodiscard]] int currentThreadId() const noexcept;
    [[nodiscard]] R5900Context *currentContext();
    [[nodiscard]] uint8_t *rdram() const noexcept;

    // Direct syscall tests use the same main-thread record without starting a
    // second executor. Production execution calls reset() before run().
    void bindMainContextForSyscall(R5900Context &ctx, uint8_t *rdram);

    // [legendia] What the BIOS kernel's scheduler (0x80003940) costs after a syscall that reschedules: it scans the
    // ready queues upward from its hint (0x800155B0, lowered to a thread's priority whenever one joins a ready
    // queue, the running thread included) to the first non-empty one, ~11 EE cycles per empty level, and keeps that
    // priority as the new hint. Measured with scripts/analysis/kernel_cycles.py on the SCPH-70012 kernel.
    [[nodiscard]] uint32_t kernelSchedulerScanCycles() noexcept;
    [[nodiscard]] EeKernelSnapshot snapshot() const;
    // [legendia] Marks the kernel state changed; the snapshot is rebuilt by flushSnapshot (at each vblank and
    // before the executor idles), so thread switches do not build one each.
    void publishSnapshot() noexcept { m_snapshotDirty = true; }
    void flushSnapshot();

private:
    struct ScheduledEvent
    {
        uint64_t deadlineCycle = 0;
        std::chrono::steady_clock::time_point hostDeadline{};
        EeEvent event{};
        uint64_t sequence = 0;
    };

    void assertExecutor() const;
    void advanceGuestCycles(uint32_t cycles) noexcept;
    bool checkpointSliceEnd() noexcept; // [legendia] checkpointDue's rest when the time slice has run out
    void flushIopCycles(bool eeIdle = false) noexcept;
    [[nodiscard]] int allocateThreadId();
    GuestThread &acquireInvocationThread();
    void enqueueReady(GuestThread &thread, bool front = false);
    void removeReady(GuestThread &thread);
    [[nodiscard]] GuestThread *selectReady();
    void makeRunning(GuestThread &thread);
    void makeDormant(GuestThread &thread);
    void removeFromWaitObject(GuestThread &thread);
    [[noreturn]] void blockCurrent(EeWaitState wait);
    void makeReady(GuestThread &thread, int result, bool interruptSafe);
    void requestPreemptionIfHigher(const GuestThread &readyThread, bool interruptSafe);
    void applyPendingPreemption();
    void processPendingEvents();
    void processDueDeadlines();
    void processEvent(const EeEvent &event);
    void finishEventWaiters(EeEventFlag &flag, bool interruptSafe);
    [[nodiscard]] static bool eventCondition(uint32_t current, uint32_t requested, uint32_t mode);
    static int waitObjectId(const EeWaitState &wait);
    void writeGuestU32(uint32_t address, uint32_t value);
    void waitForEvent();
    void scheduleEvent(uint64_t deadlineCycle, std::chrono::steady_clock::time_point hostDeadline, EeEvent event);
    void updateNextDeadline();
    [[nodiscard]] bool hasReadyAtOrAbovePriority(int priority) const;
    void renewTimeSlice();
    void copyMainContextToRuntime();
    void publishDebugContext(const R5900Context &context);
    void publishIdleDebugContext();

    PS2Runtime &m_runtime;
    uint8_t *m_rdram = nullptr;
    std::array<std::deque<int>, kPriorityCount> m_readyQueues{};
    std::unordered_map<int, GuestThread> m_threads;
    std::unordered_map<int, EeSemaphore> m_semaphores;
    std::unordered_map<int, EeEventFlag> m_eventFlags;
    std::unordered_map<int, EeAlarm> m_alarms;
    std::unordered_map<int, EeIrqHandler> m_intcHandlers;
    std::unordered_map<int, EeIrqHandler> m_dmacHandlers;
    // [legendia] Per cause, the enabled handlers in call order (dispatchIrq); rebuilt when a handler list changes.
    std::array<std::vector<EeIrqHandler>, 32> m_irqHandlersByCause[2];
    bool m_irqHandlersByCauseValid[2] = {false, false};
    const std::vector<EeIrqHandler> &irqHandlersFor(bool dmac, uint32_t cause);
    int m_nextThreadId = kFirstThreadId;
    int m_nextInvocationThreadId = -1;
    int m_nextSemaphoreId = 1;
    int m_nextEventFlagId = 1;
    int m_nextAlarmId = 1;
    int m_nextIntcHandlerId = 1;
    int m_nextDmacHandlerId = 1;
    int m_intcHeadOrder = 0;
    int m_intcTailOrder = 1000;
    int m_dmacHeadOrder = 0;
    int m_dmacTailOrder = 1000;
    uint32_t m_enabledIntcMask = 0xFFFFFFFFu;
    uint32_t m_enabledDmacMask = 0xFFFFFFFFu;
    int m_currentThreadId = 0;
    bool m_rescheduleRequested = false;
    bool m_timeSliceExpired = false;
    bool m_insideInterrupt = false;
    uint32_t m_pendingEeTimerInterrupts = 0;
    uint64_t m_eeCycle = 0;
    uint64_t m_eeClockRemainder = 0; // [legendia] eeClockScaled: the fraction of a cycle carried to the next charge
    uint64_t eeClockScaled(uint32_t cycles) noexcept;
    uint64_t eeClockScaledSlow(uint32_t cycles) noexcept; // [legendia] eeClockScaled when the factor is not 1
    uint32_t eeClockK256() const noexcept; // the EE clock's multiple of the PS2's, in 1/256
    // [legendia] eeClockK256 for the vblank m_eeClockK256Tick (it changes only at a vblank): read per checkpoint.
    uint32_t m_eeClockK256Cached = 0;
    uint64_t m_eeClockK256Tick = ~0ull;
    uint32_t m_eeClockK256Epoch = ~0u; // g_legendiaEeClockEpoch: the 60 fps logic switched (at a frame end)
    uint64_t m_iopPendingEeCycles = 0;
    // [legendia] The batch in use (s_iopBatchEeCycles; with the IOP thread, the serial size while the EE waits on the
    // IOP, see PS2Runtime::advanceIopEeCycles).
    uint64_t m_iopBatchEeCycles = s_iopBatchEeCycles;
    uint64_t m_sliceEndCycle = kDefaultTimeSliceCycles;
    std::thread::id m_executorThread{};
    std::atomic<bool> m_running{false};
    std::atomic<bool> m_guestExecuting{false};
    std::atomic<bool> m_stopRequested{false};
    std::atomic<bool> m_checkpointPending{false};
    uint32_t m_debugPublishCountdown = 0u;

    mutable std::mutex m_eventMutex;
    std::condition_variable m_eventCv;
    std::deque<EeEvent> m_events;
    // [legendia] m_events.size(), readable without m_eventMutex (processPendingEvents runs ~1.5 million times a second
    // in crowded scenes and nearly always finds nothing), and the buffer it swaps m_events into (kept, so no allocation).
    std::atomic<uint32_t> m_eventCount{0};
    std::deque<EeEvent> m_eventsTaken;
    int m_eventsTakenDepth = 0;
    std::vector<ScheduledEvent> m_deadlines;
    GuestInvocationQueue m_pendingInvocations;
    uint64_t m_eventSequence = 0;
    uint64_t m_invocationSequence = 0;
    uint64_t m_vsyncTick = 0;
    uint32_t m_vsyncFlagAddress = 0;
    uint32_t m_vsyncTickAddress = 0;
    uint64_t m_vblankFeedTicket = 0; // [legendia] feed-queue ticket of the last vblank marker (PS2Memory::runInFeedOrder)
    uint64_t m_frameFeedTicket = 0;  // [legendia] the same for the frame clock's presents
    uint64_t m_frameTickIndex = 0;   // [legendia] frame ticks scheduled so far (tick k at base + k * kEeClockHz / fps)
    uint64_t m_frameTickBaseCycle = 0;
    bool m_framePresentedSinceVblank = false; // [legendia] a frame tick showed a frame since the last vblank
    uint32_t m_gsVSyncCallback = 0;
    uint32_t m_gsVSyncCallbackGp = 0;
    uint32_t m_gsVSyncCallbackSp = 0;
    std::unordered_map<uint64_t, uint32_t> m_invocationStackTops;
    std::atomic<uint64_t> m_nextDeadlineCycle{0};

    mutable std::mutex m_snapshotMutex;
    EeKernelSnapshot m_snapshot;
    uint64_t m_snapshotSequence = 0;
    bool m_snapshotDirty = false; // executor thread only
    int m_kernelReadyHint = 0;    // the BIOS scheduler's ready-queue hint (see kernelSchedulerScanCycles)
    void buildSnapshot();
};

// [legendia] The generated code's checkpoint at every call between game functions (through dispatchGuestBranch), inline:
// the common case (no event due, the time slice not over) is a few compares and adds instead of three calls. The same
// code as before, the rare parts out of line (checkpointSliceEnd, eeClockScaledSlow, flushIopCycles).
inline uint64_t EeScheduler::eeClockScaled(uint32_t cycles) noexcept
{
    // [legendia] The factor depends only on the settings, the vblank (PS2X_EE_CLOCK_FROM) and whether the 60 fps logic
    // is on (it switches at a game frame end, which bumps g_legendiaEeClockEpoch): worked out again only when one of
    // those changes. At the PS2 clock (factor 1) nothing else is done; the division is out of line.
    extern uint32_t g_legendiaEeClockEpoch;
    if (m_eeClockK256Tick != m_vsyncTick || m_eeClockK256Epoch != g_legendiaEeClockEpoch)
    {
        m_eeClockK256Cached = eeClockK256();
        m_eeClockK256Tick = m_vsyncTick;
        m_eeClockK256Epoch = g_legendiaEeClockEpoch;
    }
    if (m_eeClockK256Cached == 256u)
        return cycles;
    return eeClockScaledSlow(cycles);
}

inline void EeScheduler::advanceGuestCycles(uint32_t cycles) noexcept
{
    const uint64_t elapsed = std::max<uint64_t>(1u, cycles);
    m_eeCycle += elapsed;
    m_pendingEeTimerInterrupts |= m_runtime.memory().advanceEeTimersFast(elapsed);
    m_iopPendingEeCycles += elapsed;
    if (m_pendingEeTimerInterrupts != 0u)
    {
        m_checkpointPending.store(true, std::memory_order_release);
    }
}

// [legendia] The checkpoint at every call between game functions and every backward branch (millions a second). The
// decision and the state afterwards are exactly checkpointDueFull's: the fast path is taken only when that would
// advance the EE clock, the timers' pending cycles and the IOP's pending cycles by the scaled charge and return false
// with nothing else done (factor 1 or 3 cached for this vblank, no timer interrupt reached or pending, the timers'
// fast case, the IOP batch not full, no deadline or slice end reached, nothing posted, no stop). It is inline with no
// call and no division (the factor 3 is a multiply by a constant).
#if defined(_MSC_VER)
#define PS2X_EE_FORCEINLINE __forceinline
#else
#define PS2X_EE_FORCEINLINE inline __attribute__((always_inline))
#endif
PS2X_EE_FORCEINLINE bool EeScheduler::checkpointFast(uint32_t cycles) noexcept
{
    extern uint32_t g_legendiaEeClockEpoch;
    if (cycles == 0u || m_pendingEeTimerInterrupts != 0u || m_eeClockK256Tick != m_vsyncTick ||
        m_eeClockK256Epoch != g_legendiaEeClockEpoch)
        return false;
    uint64_t e;
    uint64_t remainder = m_eeClockRemainder;
    if (m_eeClockK256Cached == 256u)
        e = cycles;
    else if (m_eeClockK256Cached == 768u)
    {
        const uint64_t total = static_cast<uint64_t>(cycles) * 256u + remainder;
        e = total / 768u;
        remainder = total - e * 768u;
    }
    else
    {
        // [legendia] any other factor (the frame clock): one division
        const uint64_t total = static_cast<uint64_t>(cycles) * 256u + remainder;
        e = total / m_eeClockK256Cached;
        remainder = total - e * m_eeClockK256Cached;
    }
    const uint64_t cycle = m_eeCycle + e;
    const uint64_t nextEvent = m_nextDeadlineCycle.load(std::memory_order_acquire);
    if (m_iopPendingEeCycles + e >= m_iopBatchEeCycles || cycle >= m_sliceEndCycle || (nextEvent != 0u && cycle >= nextEvent) ||
        m_checkpointPending.load(std::memory_order_acquire) || m_stopRequested.load(std::memory_order_acquire))
        return false;
    // e == 0 (factor 3, a charge below one cycle): checkpointDueFull keeps the remainder and advances nothing.
    if (e != 0u && !m_runtime.memory().tryAdvanceEeTimersQuiet(e))
        return false;
    m_eeClockRemainder = remainder;
    m_eeCycle = cycle;
    m_iopPendingEeCycles += e;
    return true;
}

inline bool EeScheduler::checkpointDue(uint32_t cycles) noexcept
{
    ps2EeCpSync(); // [legendia] the checkpoints taken within the room first (and the room closed)
    return checkpointFast(cycles) ? false : checkpointDueFull(cycles);
}

// [legendia] The checkpoint with the cycles not charged yet (m_eeBlockCycles) and `cycles`: within the room it only
// adds them to g_eeCpAcc (what checkpointFast would do, charged later by ps2EeCpSync); a charge of 0 cycles is never
// taken there (checkpointDueFull bills it). Otherwise the scheduler decides (eeCheckpointDueSlow, which opens a new
// room when it goes on).
inline bool PS2Runtime::eeCheckpointDue(uint32_t cycles) noexcept
{
    const uint64_t charge = m_eeBlockCycles + cycles;
    const uint64_t acc = g_eeCpAcc + charge;
    if (charge != 0u && acc < g_eeCpLimit)
    {
        g_eeCpAcc = acc;
        m_eeBlockCycles = 0u;
        return false;
    }
    return eeCheckpointDueSlow(cycles);
}

// [legendia] PS2Runtime::eeTransferCheck (see its declaration in ps2_runtime.h).
extern bool g_legendiaEeYield;
extern bool g_ps2FunctionReplaced; // PS2Runtime::replaceFunction was used
inline bool PS2Runtime::eeTransferCheck(R5900Context *ctx, uint32_t targetPc) noexcept
{
    ctx->pc = targetPc;
    // (Not for a debug hook: they log calls only, and the PC settings screen's own calls into the game cannot unwind
    // to the loop: "did not return", then the game ran on broken data.)
    if (g_ps2FunctionReplaced || !m_eeScheduler)
    {
        // The loop runs it (the table entry may be a replacement). The flag makes every caller unwind: without it a
        // caller whose callee jumped back to the callee's own start took that for a return (dispatchGuestBranch), and
        // the main thread ended in the opening movie whenever a call log was on.
        g_legendiaEeYield = true;
        return false;
    }
    return !eeCheckpointDue(0u); // (sets g_legendiaEeYield when due)
}

// [legendia] PS2Runtime::callDirect (see its declaration in ps2_runtime.h).
extern bool g_legendiaEeYield;
extern bool g_ps2DirectCallsOff; // a debug hook (PS2X_CALL_LOG and the like) or PS2Runtime::replaceFunction
inline bool PS2Runtime::callDirect(uint8_t *rdram, R5900Context *ctx, RecompiledFunction fn, uint32_t targetPc,
                                   uint32_t sourcePc, uint32_t fallthroughPc)
{
    if (g_ps2DirectCallsOff || !m_eeScheduler)
        return dispatchGuestBranch(rdram, ctx, targetPc, sourcePc, fallthroughPc, GuestBranchKind::DirectCall, "JAL");
    ctx->pc = targetPc;
    if (eeCheckpointDue(0u)) // (sets g_legendiaEeYield when due)
        return false;
    fn(rdram, ctx, this);
    if (m_stopRequested.load(std::memory_order_relaxed) || ctx->pc == 0u || g_legendiaEeYield)
        return false;
    if (ctx->pc == targetPc)
        ctx->pc = fallthroughPc;
    return ctx->pc == fallthroughPc;
}
