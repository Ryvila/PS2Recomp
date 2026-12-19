#pragma once

#include <functional>

#include "iop_cpu.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace ps2x::iop::detail
{
    class IopMemory;
    class IopGuestExecutor;

    enum class IopThreadState : uint8_t
    {
        Dormant,
        Ready,
        Running,
        Sleep,
        Delay,
        Semaphore,
        EventFlag,
        Suspended,
        Dead,
    };

    struct IopThread
    {
        // [legendia] The fields the scheduler scans on every switch (beginNextReady, nextWakeCycle) come first, in one
        // cache line; the register file (~290 bytes) follows them instead of sitting between them.
        int id = 0;
        IopThreadState state = IopThreadState::Dormant;
        uint32_t priority = 0x40;
        uint64_t wakeCycle = 0;
        // The emulator ended this thread's slice although the thread could still run. The IOP kernel does
        // not time-slice: such a thread keeps the CPU until it blocks or a higher-priority thread becomes
        // ready, and with interrupts suspended (CpuSuspendIntr) not even that can preempt it.
        bool sliceEnded = false;
        bool sliceEndedWithInterruptsOff = false;
        uint32_t initialPriority = 0x40;
        uint32_t entry = 0;
        uint32_t stackBase = 0;
        uint32_t stackSize = 0;
        uint32_t option = 0;
        uint32_t attr = 0;
        int waitId = 0;
        uint32_t waitBits = 0;
        uint32_t waitMode = 0;
        uint32_t waitResultAddress = 0;
        int wakeupCount = 0;
        IopCpuState cpu;
        // [legendia] A C++ ROM service's thread (startServiceThread): called with $v0 when its function returns.
        std::function<void(uint32_t result)> onExit;
    };

    class IopKernel
    {
    public:
        explicit IopKernel(IopMemory &memory) noexcept;

        void reset();

        [[nodiscard]] bool dispatchThreadImport(uint16_t ordinal, IopCpuState &cpu, uint64_t currentCycle);
        [[nodiscard]] bool dispatchSemaphoreImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] bool dispatchEventImport(uint16_t ordinal, IopCpuState &cpu);

        [[nodiscard]] int createInternalEventFlag(uint32_t attr, uint32_t option, uint32_t bits);
        [[nodiscard]] bool setInternalEventFlag(int id, uint32_t bits);

        void sleepCurrent(IopCpuState &cpu);
        // [legendia] Thread id now running (0 outside a thread), and wake a thread put to sleep by sleepCurrent.
        [[nodiscard]] int currentThreadId() const noexcept;
        void wakeThread(int id);
        void delayCurrentUntil(uint64_t wakeCycle, IopCpuState &cpu);
        // [legendia] A thread delayed "until woken" (wakeCycle UINT64_MAX) by a C++ ROM service, e.g. in
        // cdvdman's sceCdSync, becomes ready at `cycle`.
        void endDelay(int id, uint64_t cycle);
        // [legendia] A thread for a C++ ROM service, e.g. LOADFILE starting a module the way modload does: it runs
        // entry(a0, a1) with `gp` at `priority`, then is deleted, and `onExit` gets the function's result.
        int startServiceThread(uint32_t entry, uint32_t gp, uint32_t priority, uint32_t stackSize, uint32_t a0, uint32_t a1,
                               uint32_t returnSentinel, std::function<void(uint32_t)> onExit);

        [[nodiscard]] IopThread *beginNextReady(uint64_t currentCycle);
        [[nodiscard]] uint64_t nextWakeCycle(uint64_t fallback) const;
        // SetAlarm handlers: run the ones that are due (interrupt context) and report the next due cycle.
        void serviceAlarms(uint64_t currentCycle, IopGuestExecutor &executor);
        [[nodiscard]] uint64_t nextAlarmCycle(uint64_t fallback) const noexcept;
        void endTimeslice(IopThread &thread, uint32_t returnSentinel);
        void cleanupDeadThreads();
        void terminateThreadsInRange(uint32_t base, uint32_t size);

        [[nodiscard]] size_t threadCount() const noexcept { return m_threads.size(); }
        [[nodiscard]] bool inThread() const noexcept { return m_currentThread != nullptr; }
        // Priority of the thread now running, or -1 outside any thread.
        [[nodiscard]] int currentPriority() const noexcept
        {
            return m_currentThread != nullptr ? static_cast<int>(m_currentThread->priority) : -1;
        }
        // Whether a thread that would run before one of `priority` is ready (lower value = more urgent;
        // without time-slicing an equal-priority thread that already runs keeps the CPU).
        [[nodiscard]] bool hasReadyAtOrAbove(int priority) const noexcept;
        // Whether the emulator stopped a thread mid-run while it held interrupts off (CpuSuspendIntr).
        [[nodiscard]] bool hasCriticalSectionInProgress() const noexcept;
        // Whether a WaitEventFlag / WaitSema issued now could return without blocking (unknown IDs count as
        // ready so the regular import reports the error).
        [[nodiscard]] bool eventFlagReady(int id, uint32_t bits, uint32_t mode) const;
        [[nodiscard]] bool semaphoreReady(int id) const;

    private:
        struct Semaphore
        {
            int id = 0;
            uint32_t attr = 0;
            uint32_t option = 0;
            int current = 0;
            int maximum = 1;
        };

        struct Alarm
        {
            uint32_t handler = 0;
            uint32_t argument = 0;
            uint32_t gp = 0;
            uint64_t dueCycle = 0;
        };

        struct EventFlag
        {
            int id = 0;
            uint32_t bits = 0;
            uint32_t attr = 0;
            uint32_t option = 0;
        };

        [[nodiscard]] bool referThreadStatus(int id, uint32_t outputAddress);
        void wakeOneSemaphore(int id);
        [[nodiscard]] static bool eventSatisfied(const EventFlag &event, uint32_t bits, uint32_t mode);
        void wakeEventWaiters(EventFlag &event);

        IopMemory &m_memory;
        std::map<int, IopThread> m_threads;
        // Set whenever a thread may have become Dead; endTimeslice runs every slice and must not walk all threads.
        bool m_maybeDeadThreads = false;
        std::map<int, Semaphore> m_semaphores;
        std::map<int, EventFlag> m_eventFlags;
        std::vector<Alarm> m_alarms;
        bool m_servicingAlarms = false;
        uint32_t m_nextThreadId = 1;
        uint32_t m_nextSemaphoreId = 1;
        uint32_t m_nextEventFlagId = 1;
        IopThread *m_currentThread = nullptr;
        // [legendia] beginNextReady's last scan found no thread ready and nothing changed since: until
        // m_schedMinWake (the earliest delayed thread's wake cycle) the answer stays the same.
        bool m_schedValid = false;
        // [legendia] The threads in m_threads' order (by id), contiguous: the scheduler walks this instead of the map's
        // nodes on every slice. Rebuilt whenever a thread is added or removed.
        std::vector<IopThread *> m_threadList;
        void rebuildThreadList();
        uint64_t m_schedMinWake = UINT64_MAX;
    };
}
