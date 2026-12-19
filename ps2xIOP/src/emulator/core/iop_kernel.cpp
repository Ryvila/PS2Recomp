#include "iop_kernel.h"

#include "iop_memory.h"
#include "../iop_emulator_const.h"
#include "../services/iop_rpc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace ps2x::iop::detail
{
    namespace
    {
        uint32_t alignUp(uint32_t value, uint32_t alignment)
        {
            if (alignment <= 1u)
                return value;
            const uint32_t mask = alignment - 1u;
            return (value + mask) & ~mask;
        }
    }

    IopKernel::IopKernel(IopMemory &memory) noexcept
        : m_memory(memory)
    {
    }

    void IopKernel::reset()
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        m_threads.clear();
        rebuildThreadList();
        m_semaphores.clear();
        m_eventFlags.clear();
        m_nextThreadId = 1;
        m_nextSemaphoreId = 1;
        m_nextEventFlagId = 1;
        m_currentThread = nullptr;
        m_maybeDeadThreads = false;
        m_alarms.clear();
    }

    bool IopKernel::dispatchThreadImport(uint16_t ordinal, IopCpuState &cpu, uint64_t currentCycle)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto setV0 = [&](int32_t value)
        {
            cpu.gpr[2] = static_cast<uint32_t>(value);
        };

        switch (ordinal)
        {
        case 4: // CreateThread
        {
            const uint32_t descriptor = cpu.gpr[4];
            IopThread thread;
            thread.id = static_cast<int>(m_nextThreadId++);
            thread.attr = m_memory.read32(descriptor + 0u);
            thread.option = m_memory.read32(descriptor + 4u);
            thread.entry = m_memory.read32(descriptor + 8u);
            thread.stackSize = std::max<uint32_t>(m_memory.read32(descriptor + 12u), 0x100u);
            thread.priority = std::clamp<uint32_t>(m_memory.read32(descriptor + 16u), 1u, 126u);
            thread.initialPriority = thread.priority;
            thread.stackBase = m_memory.allocate(thread.stackSize + kStackGuardBytes, 16u);
            if (thread.stackBase == 0u)
            {
                setV0(-400);
                return true;
            }
            const int id = thread.id;
            m_threads.emplace(id, std::move(thread));
            rebuildThreadList();
            setV0(id);
            return true;
        }
        case 5: // DeleteThread
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.stackBase != 0u)
                (void)m_memory.freeAllocation(it->second.stackBase);
            m_threads.erase(it);
            rebuildThreadList();
            setV0(0);
            return true;
        }
        case 6: // StartThread
        case 7: // StartThreadArgs
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            IopThread &thread = it->second;
            // [legendia] Only a dormant thread starts (KE_NOT_DORMANT otherwise). KORG's sequencer thread starts its
            // voice-upload thread on every request; restarting it mid-upload lost the SPU2 transfer semaphore it held.
            if (thread.state != IopThreadState::Dormant)
            {
                setV0(-414);
                return true;
            }
            thread.cpu = {};
            thread.cpu.pc = thread.entry;
            thread.cpu.gpr[4] = cpu.gpr[5];
            thread.cpu.gpr[5] = ordinal == 7 ? cpu.gpr[6] : 0u;
            thread.cpu.gpr[28] = cpu.gpr[28];
            thread.cpu.gpr[29] = alignUp(thread.stackBase + thread.stackSize, 16u) - 16u;
            thread.cpu.gpr[31] = kThreadReturnSentinel;
            thread.state = IopThreadState::Ready;
            setV0(0);
            return true;
        }
        case 8: // ExitThread
        case 9: // ExitDeleteThread
            if (m_currentThread != nullptr)
            {
                m_currentThread->state = ordinal == 9 ? IopThreadState::Dead : IopThreadState::Dormant;
                m_maybeDeadThreads = m_maybeDeadThreads || ordinal == 9;
                cpu.stopped = true;
                cpu.yielded = true;
            }
            setV0(0);
            return true;
        case 10:
        case 11: // TerminateThread
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            it->second.state = IopThreadState::Dormant;
            setV0(0);
            return true;
        }
        case 12:
        case 13:
            setV0(0);
            return true;
        case 14:
        case 15:
        {
            int id = static_cast<int>(cpu.gpr[4]);
            if (id == 0 && m_currentThread != nullptr)
                id = m_currentThread->id;
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            it->second.priority = std::clamp<uint32_t>(cpu.gpr[5], 1u, 126u);
            setV0(0);
            return true;
        }
        case 16:
        case 17:
            setV0(0);
            cpu.yielded = true;
            return true;
        case 18:
        case 19:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.state == IopThreadState::Sleep ||
                it->second.state == IopThreadState::Delay ||
                it->second.state == IopThreadState::Semaphore ||
                it->second.state == IopThreadState::EventFlag)
            {
                it->second.state = IopThreadState::Ready;
            }
            setV0(0);
            return true;
        }
        case 20:
            setV0(m_currentThread != nullptr ? m_currentThread->id : 0);
            return true;
        case 21:
            setV0(0x1000);
            return true;
        case 22:
        case 23:
            setV0(referThreadStatus(static_cast<int>(cpu.gpr[4]), cpu.gpr[5]) ? 0 : -1);
            return true;
        case 24: // SleepThread
            if (m_currentThread != nullptr)
            {
                if (m_currentThread->wakeupCount > 0)
                    --m_currentThread->wakeupCount;
                else
                    sleepCurrent(cpu);
            }
            setV0(0);
            return true;
        case 25:
        case 26:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.state == IopThreadState::Sleep)
                it->second.state = IopThreadState::Ready;
            else
                ++it->second.wakeupCount;
            setV0(0);
            return true;
        }
        case 27:
        case 28:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            const int old = it->second.wakeupCount;
            it->second.wakeupCount = 0;
            setV0(old);
            return true;
        }
        case 29:
        case 30: // SuspendThread / iSuspendThread
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            it->second.state = IopThreadState::Suspended;
            if (m_currentThread == &it->second)
                cpu.yielded = true;
            setV0(0);
            return true;
        }
        case 31:
        case 32: // ResumeThread / iResumeThread
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_threads.find(id);
            if (it == m_threads.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.state == IopThreadState::Suspended)
                it->second.state = IopThreadState::Ready;
            setV0(0);
            return true;
        }
        case 33: // DelayThread
            if (m_currentThread != nullptr)
            {
                const uint64_t delayCycles = (static_cast<uint64_t>(cpu.gpr[4]) * kIopClockHz + 999'999ull) / 1'000'000ull;
                delayCurrentUntil(currentCycle + std::max<uint64_t>(delayCycles, 1u), cpu);
            }
            setV0(0);
            return true;
        case 34: // GetSystemTime
            m_memory.write32(cpu.gpr[4], static_cast<uint32_t>(currentCycle));
            m_memory.write32(cpu.gpr[4] + 4u, static_cast<uint32_t>(currentCycle >> 32u));
            setV0(0);
            return true;
        case 35: // SetAlarm(const iop_sys_clock_t *clock, unsigned int (*handler)(void *), void *arg)
        case 36: // iSetAlarm
        {
            // [legendia] Alarms were stubs, so drivers ticked by them (KORG's korgivag sequencer, which
            // plays every sound effect) never ran. The handler runs in interrupt context once the clock
            // has elapsed; a non-zero return value re-arms it with that many cycles.
            const uint32_t handler = cpu.gpr[5];
            const uint32_t argument = cpu.gpr[6];
            for (const Alarm &alarm : m_alarms)
            {
                if (alarm.handler == handler && alarm.argument == argument)
                {
                    setV0(static_cast<uint32_t>(-104)); // KE_FOUND_HANDLER
                    return true;
                }
            }
            const uint64_t clock = static_cast<uint64_t>(m_memory.read32(cpu.gpr[4])) |
                                   (static_cast<uint64_t>(m_memory.read32(cpu.gpr[4] + 4u)) << 32u);
            m_alarms.push_back({handler, argument, cpu.gpr[28], currentCycle + std::max<uint64_t>(clock, 100u)});
            static const bool s_alarmLog = std::getenv("PS2X_IOP_ALARM_LOG") != nullptr; // [legendia] debug
            if (s_alarmLog)
                std::fprintf(stderr, "[iop-alarm] set handler=%06x arg=%06x clock=%llu ra=%06x%c", handler, argument,
                             static_cast<unsigned long long>(clock), cpu.gpr[31], 10);
            setV0(0);
            return true;
        }
        case 37: // CancelAlarm(handler, arg)
        case 38: // iCancelAlarm
        {
            const uint32_t handler = cpu.gpr[4];
            const uint32_t argument = cpu.gpr[5];
            const auto it = std::find_if(m_alarms.begin(), m_alarms.end(), [&](const Alarm &alarm)
                                         { return alarm.handler == handler && alarm.argument == argument; });
            if (it == m_alarms.end())
            {
                setV0(static_cast<uint32_t>(-105)); // KE_NOTFOUND_HANDLER
                return true;
            }
            m_alarms.erase(it);
            setV0(0);
            return true;
        }
        case 39: // USec2SysClock
        {
            const uint64_t cycles = (static_cast<uint64_t>(cpu.gpr[4]) * kIopClockHz) / 1'000'000ull;
            m_memory.write32(cpu.gpr[5], static_cast<uint32_t>(cycles));
            m_memory.write32(cpu.gpr[5] + 4u, static_cast<uint32_t>(cycles >> 32u));
            setV0(0);
            return true;
        }
        case 40:
        {
            const uint64_t cycles = static_cast<uint64_t>(m_memory.read32(cpu.gpr[4])) | (static_cast<uint64_t>(m_memory.read32(cpu.gpr[4] + 4u)) << 32u);
            const uint64_t usec = (cycles * 1'000'000ull) / kIopClockHz;
            if (cpu.gpr[5] != 0u)
                m_memory.write32(cpu.gpr[5], static_cast<uint32_t>(usec / 1'000'000ull));
            if (cpu.gpr[6] != 0u)
                m_memory.write32(cpu.gpr[6], static_cast<uint32_t>(usec % 1'000'000ull));
            setV0(0);
            return true;
        }
        case 41:
            setV0(0);
            return true;
        default:
            return false;
        }
    }

    bool IopKernel::referThreadStatus(int id, uint32_t outputAddress)
    {
        if (id == 0 && m_currentThread != nullptr)
            id = m_currentThread->id;
        const auto it = m_threads.find(id);
        if (it == m_threads.end() || outputAddress == 0u)
            return false;

        const IopThread &thread = it->second;
        uint32_t status = 0x10u;
        switch (thread.state)
        {
        case IopThreadState::Running:
            status = 0x01u;
            break;
        case IopThreadState::Ready:
            status = 0x02u;
            break;
        case IopThreadState::Sleep:
        case IopThreadState::Delay:
        case IopThreadState::Semaphore:
        case IopThreadState::EventFlag:
            status = 0x04u;
            break;
        case IopThreadState::Suspended:
            status = 0x08u;
            break;
        default:
            status = 0x10u;
            break;
        }

        m_memory.write32(outputAddress + 0u, thread.attr);
        m_memory.write32(outputAddress + 4u, thread.option);
        m_memory.write32(outputAddress + 8u, status);
        m_memory.write32(outputAddress + 12u, thread.entry);
        m_memory.write32(outputAddress + 16u, thread.stackBase);
        m_memory.write32(outputAddress + 20u, thread.stackSize);
        m_memory.write32(outputAddress + 24u, thread.cpu.gpr[28]);
        m_memory.write32(outputAddress + 28u, thread.initialPriority);
        m_memory.write32(outputAddress + 32u, thread.priority);
        m_memory.write32(outputAddress + 36u, thread.state == IopThreadState::Sleep ? 1u : thread.state == IopThreadState::Delay   ? 2u
                                                                                       : thread.state == IopThreadState::Semaphore ? 3u
                                                                                       : thread.state == IopThreadState::EventFlag ? 4u
                                                                                                                                   : 0u);
        m_memory.write32(outputAddress + 40u, static_cast<uint32_t>(thread.waitId));
        m_memory.write32(outputAddress + 44u, static_cast<uint32_t>(thread.wakeupCount));
        return true;
    }

    bool IopKernel::dispatchSemaphoreImport(uint16_t ordinal, IopCpuState &cpu)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto setV0 = [&](int32_t value)
        {
            cpu.gpr[2] = static_cast<uint32_t>(value);
        };

        switch (ordinal)
        {
        case 4:
        {
            const uint32_t descriptor = cpu.gpr[4];
            Semaphore semaphore;
            semaphore.id = static_cast<int>(m_nextSemaphoreId++);
            semaphore.attr = m_memory.read32(descriptor + 0u);
            semaphore.option = m_memory.read32(descriptor + 4u);
            semaphore.current = static_cast<int>(m_memory.read32(descriptor + 8u));
            semaphore.maximum = std::max(1, static_cast<int>(m_memory.read32(descriptor + 12u)));
            m_semaphores.emplace(semaphore.id, semaphore);
            setV0(semaphore.id);
            return true;
        }
        case 5:
            setV0(m_semaphores.erase(static_cast<int>(cpu.gpr[4])) != 0u ? 0 : -1);
            return true;
        case 6:
        case 7:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_semaphores.find(id);
            if (it == m_semaphores.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.current < it->second.maximum)
                ++it->second.current;
            wakeOneSemaphore(id);
            setV0(0);
            return true;
        }
        case 8:
        case 9:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_semaphores.find(id);
            if (it == m_semaphores.end())
            {
                setV0(-1);
                return true;
            }
            if (it->second.current > 0)
            {
                --it->second.current;
                setV0(0);
            }
            else if (ordinal == 9)
                setV0(-419);
            else if (m_currentThread != nullptr)
            {
                m_currentThread->state = IopThreadState::Semaphore;
                m_currentThread->waitId = id;
                cpu.yielded = true;
                setV0(0);
            }
            return true;
        }
        case 11:
        case 12:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            const auto it = m_semaphores.find(id);
            if (it == m_semaphores.end())
            {
                setV0(-1);
                return true;
            }
            const uint32_t outputAddress = cpu.gpr[5];
            if (outputAddress != 0u)
            {
                m_memory.write32(outputAddress + 0u, it->second.attr);
                m_memory.write32(outputAddress + 4u, it->second.option);
                m_memory.write32(outputAddress + 8u, 0u);
                m_memory.write32(outputAddress + 12u, static_cast<uint32_t>(it->second.maximum));
                m_memory.write32(outputAddress + 16u, static_cast<uint32_t>(it->second.current));
                uint32_t waiters = 0u;
                for (const auto &[threadId, thread] : m_threads)
                {
                    if (thread.state == IopThreadState::Semaphore && thread.waitId == id)
                        ++waiters;
                }
                m_memory.write32(outputAddress + 20u, waiters);
            }
            setV0(0);
            return true;
        }
        default:
            return false;
        }
    }

    void IopKernel::wakeOneSemaphore(int id)
    {
        IopThread *best = nullptr;
        for (IopThread *threadPtr : m_threadList)
        {
            IopThread &thread = *threadPtr;
            if (thread.state != IopThreadState::Semaphore || thread.waitId != id)
                continue;
            if (best == nullptr || thread.priority < best->priority)
                best = &thread;
        }

        const auto semaphore = m_semaphores.find(id);
        if (best != nullptr && semaphore != m_semaphores.end() && semaphore->second.current > 0)
        {
            --semaphore->second.current;
            best->state = IopThreadState::Ready;
            best->waitId = 0;
        }
    }

    bool IopKernel::eventFlagReady(int id, uint32_t bits, uint32_t mode) const
    {
        const auto event = m_eventFlags.find(id);
        return event == m_eventFlags.end() || bits == 0u || eventSatisfied(event->second, bits, mode);
    }

    bool IopKernel::hasReadyAtOrAbove(int priority) const noexcept
    {
        for (const auto &[id, thread] : m_threads)
        {
            if (thread.state == IopThreadState::Ready && static_cast<int>(thread.priority) <= priority)
                return true;
        }
        return false;
    }

    bool IopKernel::hasCriticalSectionInProgress() const noexcept
    {
        for (const auto &[id, thread] : m_threads)
        {
            if (thread.state == IopThreadState::Ready && thread.sliceEndedWithInterruptsOff)
                return true;
        }
        return false;
    }

    bool IopKernel::semaphoreReady(int id) const
    {
        const auto semaphore = m_semaphores.find(id);
        return semaphore == m_semaphores.end() || semaphore->second.current > 0;
    }

    bool IopKernel::eventSatisfied(const EventFlag &event, uint32_t bits, uint32_t mode)
    {
        if (bits == 0u)
            return false;
        return (mode & 1u) != 0u ? (event.bits & bits) != 0u : (event.bits & bits) == bits;
    }

    void IopKernel::wakeEventWaiters(EventFlag &event)
    {
        for (auto &[threadId, thread] : m_threads)
        {
            if (thread.state != IopThreadState::EventFlag || thread.waitId != event.id)
                continue;
            if (!eventSatisfied(event, thread.waitBits, thread.waitMode))
                continue;

            if (thread.waitResultAddress != 0u)
                m_memory.write32(thread.waitResultAddress, event.bits);
            thread.cpu.gpr[2] = 0u;
            if ((thread.waitMode & 0x10u) != 0u)
                event.bits = 0u;
            thread.state = IopThreadState::Ready;
            thread.waitId = 0;
            thread.waitBits = 0;
            thread.waitMode = 0;
            thread.waitResultAddress = 0;
            if (event.bits == 0u)
                break;
        }
    }

    int IopKernel::createInternalEventFlag(uint32_t attr, uint32_t option, uint32_t bits)
    {
        EventFlag event;
        event.id = static_cast<int>(m_nextEventFlagId++);
        event.attr = attr;
        event.option = option;
        event.bits = bits;
        const int id = event.id;
        m_eventFlags.emplace(id, event);
        return id;
    }

    bool IopKernel::setInternalEventFlag(int id, uint32_t bits)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto event = m_eventFlags.find(id);
        if (event == m_eventFlags.end())
            return false;
        event->second.bits |= bits;
        wakeEventWaiters(event->second);
        return true;
    }

    bool IopKernel::dispatchEventImport(uint16_t ordinal, IopCpuState &cpu)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto setV0 = [&](int32_t value)
        {
            cpu.gpr[2] = static_cast<uint32_t>(value);
        };

        switch (ordinal)
        {
        case 4:
        {
            const uint32_t descriptor = cpu.gpr[4];
            setV0(createInternalEventFlag(m_memory.read32(descriptor + 0u),
                                          m_memory.read32(descriptor + 4u),
                                          m_memory.read32(descriptor + 8u)));
            return true;
        }
        case 5:
        {
            const int id = static_cast<int>(cpu.gpr[4]);
            if (m_eventFlags.erase(id) == 0u)
            {
                setV0(-1);
                return true;
            }
            for (auto &[threadId, thread] : m_threads)
            {
                if (thread.state == IopThreadState::EventFlag && thread.waitId == id)
                {
                    thread.state = IopThreadState::Ready;
                    thread.waitId = 0;
                    thread.cpu.gpr[2] = static_cast<uint32_t>(-1);
                }
            }
            setV0(0);
            return true;
        }
        case 6:
        case 7:
        {
            if (!setInternalEventFlag(static_cast<int>(cpu.gpr[4]), cpu.gpr[5]))
            {
                setV0(-1);
                return true;
            }
            setV0(0);
            return true;
        }
        case 8:
        case 9:
        {
            const auto event = m_eventFlags.find(static_cast<int>(cpu.gpr[4]));
            if (event == m_eventFlags.end())
            {
                setV0(-1);
                return true;
            }
            // IOP ClearEventFlag applies a mask: callers pass ~bitsToClear.
            event->second.bits &= cpu.gpr[5];
            setV0(0);
            return true;
        }
        case 10: // WaitEventFlag
        case 11: // PollEventFlag
        {
            const auto event = m_eventFlags.find(static_cast<int>(cpu.gpr[4]));
            if (event == m_eventFlags.end())
            {
                setV0(-1);
                return true;
            }
            const uint32_t bits = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            if (eventSatisfied(event->second, bits, mode))
            {
                if (cpu.gpr[7] != 0u)
                    m_memory.write32(cpu.gpr[7], event->second.bits);
                if ((mode & 0x10u) != 0u)
                    event->second.bits = 0u;
                setV0(0);
            }
            else if (ordinal == 11)
                setV0(-418);
            else if (m_currentThread != nullptr)
            {
                m_currentThread->state = IopThreadState::EventFlag;
                m_currentThread->waitId = event->second.id;
                m_currentThread->waitBits = bits;
                m_currentThread->waitMode = mode;
                m_currentThread->waitResultAddress = cpu.gpr[7];
                setV0(0);
                cpu.yielded = true;
            }
            else
                setV0(-418);
            return true;
        }
        case 13:
        case 14:
        {
            const auto event = m_eventFlags.find(static_cast<int>(cpu.gpr[4]));
            if (event == m_eventFlags.end())
            {
                setV0(-1);
                return true;
            }
            if (cpu.gpr[5] != 0u)
            {
                uint32_t waiters = 0u;
                for (const auto &[threadId, thread] : m_threads)
                {
                    if (thread.state == IopThreadState::EventFlag && thread.waitId == event->second.id)
                        ++waiters;
                }
                m_memory.write32(cpu.gpr[5] + 0u, event->second.attr);
                m_memory.write32(cpu.gpr[5] + 4u, event->second.option);
                m_memory.write32(cpu.gpr[5] + 8u, event->second.bits);
                m_memory.write32(cpu.gpr[5] + 12u, event->second.bits);
                m_memory.write32(cpu.gpr[5] + 16u, waiters);
            }
            setV0(0);
            return true;
        }
        default:
            return false;
        }
    }

    int IopKernel::currentThreadId() const noexcept
    {
        if (m_currentThread == nullptr)
            return 0;
        for (const auto &[id, thread] : m_threads)
            if (&thread == m_currentThread)
                return id;
        return 0;
    }

    void IopKernel::wakeThread(int id)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto it = m_threads.find(id);
        if (it != m_threads.end() && it->second.state == IopThreadState::Sleep)
            it->second.state = IopThreadState::Ready;
    }

    void IopKernel::sleepCurrent(IopCpuState &cpu)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        if (m_currentThread == nullptr)
            return;
        m_currentThread->state = IopThreadState::Sleep;
        cpu.yielded = true;
    }

    int IopKernel::startServiceThread(uint32_t entry, uint32_t gp, uint32_t priority, uint32_t stackSize, uint32_t a0, uint32_t a1,
                                      uint32_t returnSentinel, std::function<void(uint32_t)> onExit)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        IopThread thread;
        thread.id = static_cast<int>(m_nextThreadId++);
        thread.entry = entry;
        thread.stackSize = std::max<uint32_t>(stackSize, 0x100u);
        thread.priority = std::clamp<uint32_t>(priority, 1u, 126u);
        thread.initialPriority = thread.priority;
        thread.stackBase = m_memory.allocate(thread.stackSize + kStackGuardBytes, 16u);
        if (thread.stackBase == 0u)
            return -400;
        thread.cpu = {};
        thread.cpu.pc = entry;
        thread.cpu.gpr[4] = a0;
        thread.cpu.gpr[5] = a1;
        thread.cpu.gpr[28] = gp;
        thread.cpu.gpr[29] = alignUp(thread.stackBase + thread.stackSize, 16u) - 16u;
        thread.cpu.gpr[31] = returnSentinel;
        thread.state = IopThreadState::Ready;
        thread.onExit = std::move(onExit);
        const int id = thread.id;
        m_threads.emplace(id, std::move(thread));
        rebuildThreadList();
        return id;
    }

    void IopKernel::endDelay(int id, uint64_t cycle)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        const auto it = m_threads.find(id);
        if (it != m_threads.end() && it->second.state == IopThreadState::Delay)
            it->second.wakeCycle = std::min(it->second.wakeCycle, cycle);
    }

    void IopKernel::delayCurrentUntil(uint64_t wakeCycle, IopCpuState &cpu)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        if (m_currentThread == nullptr)
            return;
        m_currentThread->wakeCycle = wakeCycle;
        m_currentThread->state = IopThreadState::Delay;
        cpu.yielded = true;
    }

    IopThread *IopKernel::beginNextReady(uint64_t currentCycle)
    {
        // [legendia] An idle IOP asks this on every lockstep batch. While no thread changed since a scan found none
        // ready (every kernel call that can change one clears m_schedValid), the answer stays "none" until the earliest
        // delayed thread's wake cycle: no walk over the thread map.
        if (m_schedValid && currentCycle < m_schedMinWake)
            return nullptr;
        IopThread *next = nullptr;
        bool resumeCriticalSection = false;
        uint64_t minWake = UINT64_MAX;
        for (IopThread *threadPtr : m_threadList)
        {
            IopThread &thread = *threadPtr;
            if (thread.state == IopThreadState::Delay && thread.wakeCycle <= currentCycle)
                thread.state = IopThreadState::Ready;
            if (thread.state == IopThreadState::Delay)
                minWake = std::min(minWake, thread.wakeCycle);
            if (thread.state != IopThreadState::Ready || resumeCriticalSection)
                continue;
            if (thread.sliceEndedWithInterruptsOff)
            {
                next = &thread;
                resumeCriticalSection = true;
                continue;
            }
            // Among equal priorities the interrupted thread goes first; one that merely became ready
            // (e.g. its DelayThread expired) must not cut into it.
            if (next == nullptr || thread.priority < next->priority ||
                (thread.priority == next->priority &&
                 (thread.sliceEnded != next->sliceEnded ? thread.sliceEnded : thread.id < next->id)))
                next = &thread;
        }
        if (next == nullptr)
        {
            m_schedValid = true;
            m_schedMinWake = minWake;
            return nullptr;
        }
        m_schedValid = false;

        m_currentThread = next;
        next->state = IopThreadState::Running;
        next->cpu.stopped = false;
        next->cpu.yielded = false;
        return next;
    }

    uint64_t IopKernel::nextWakeCycle(uint64_t fallback) const
    {
        if (m_schedValid)
            return std::min(fallback, m_schedMinWake);
        uint64_t nextWake = fallback;
        for (const IopThread *threadPtr : m_threadList)
        {
            const IopThread &thread = *threadPtr;
            if (thread.state == IopThreadState::Delay)
                nextWake = std::min(nextWake, thread.wakeCycle);
        }
        return nextWake;
    }

    void IopKernel::endTimeslice(IopThread &thread, uint32_t returnSentinel)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        thread.sliceEnded = false;
        thread.sliceEndedWithInterruptsOff = false;
        if (thread.cpu.pc == returnSentinel || thread.cpu.stopped)
        {
            thread.state = IopThreadState::Dormant;
            if (thread.onExit)
            {
                // A ROM service's thread is done: it goes away and its owner gets the result.
                std::function<void(uint32_t)> onExit = std::move(thread.onExit);
                thread.onExit = nullptr;
                thread.state = IopThreadState::Dead;
                m_maybeDeadThreads = true;
                const uint32_t result = thread.cpu.gpr[2];
                m_currentThread = nullptr;
                onExit(result);
            }
        }
        else if (thread.state == IopThreadState::Running)
        {
            thread.state = IopThreadState::Ready;
            // A yield (e.g. RotateThreadReadyQueue) gives way; running out of emulator budget does not.
            thread.sliceEnded = !thread.cpu.yielded;
            thread.sliceEndedWithInterruptsOff = thread.sliceEnded && m_memory.interruptControl() == 0u;
        }
        m_currentThread = nullptr;
        cleanupDeadThreads();

        // [legendia] debug: PS2X_IOP_THREADS=<seconds> dumps every IOP thread's state periodically.
        static const char *s_dump = std::getenv("PS2X_IOP_THREADS");
        if (s_dump)
        {
            static auto s_last = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            if (now - s_last >= std::chrono::seconds(std::max(1, std::atoi(s_dump))))
            {
                s_last = now;
                static const char *kStates[] = {"dormant", "ready", "running", "sleep", "delay", "sema", "evflag", "suspend", "dead"};
                for (const auto &[id, t] : m_threads)
                {
                    std::fprintf(stderr, "[iop-thread] id=%d entry=%06x pri=%u state=%s pc=%06x ra=%06x wait=%d bits=%x wake=%d\n", id, t.entry,
                                 t.priority, kStates[static_cast<int>(t.state)], t.cpu.pc, t.cpu.gpr[31], t.waitId, t.waitBits, t.wakeupCount);
                }
                for (const auto &[id, sem] : m_semaphores)
                    std::fprintf(stderr, "[iop-sema] id=%d cur=%d max=%d\n", id, sem.current, sem.maximum);
                for (const auto &[id, ev] : m_eventFlags)
                    std::fprintf(stderr, "[iop-evf] id=%d bits=%x\n", id, ev.bits);
            }
        }
    }

    void IopKernel::serviceAlarms(uint64_t currentCycle, IopGuestExecutor &executor)
    {
        if (m_servicingAlarms || m_alarms.empty())
            return;
        m_servicingAlarms = true;
        struct Guard
        {
            bool &flag;
            ~Guard() { flag = false; }
        } guard{m_servicingAlarms};

        // Run every alarm that is due now, once; a handler that re-arms with a short interval runs again
        // on a later service call, never in a loop here.
        std::vector<Alarm> due;
        for (auto it = m_alarms.begin(); it != m_alarms.end();)
        {
            if (it->dueCycle <= currentCycle)
            {
                due.push_back(*it);
                it = m_alarms.erase(it);
            }
            else
                ++it;
        }
        if (!due.empty())
            m_schedValid = false; // [legendia] a handler may wake a thread
        for (const Alarm &alarm : due)
        {
            const uint32_t next = executor.executeGuestFunctionWithBudget(alarm.handler, alarm.argument, 0u, 0u, 0u, alarm.gp, 100000u);
            static int s_fired = 0;
            static const bool s_alarmLog = std::getenv("PS2X_IOP_ALARM_LOG") != nullptr; // [legendia] debug
            if (s_alarmLog && s_fired++ < 40)
                std::fprintf(stderr, "[iop-alarm] fired handler=%06x next=%u%c", alarm.handler, next, 10);
            // The handler may have re-registered itself with SetAlarm; then that registration stands.
            const bool present = std::any_of(m_alarms.begin(), m_alarms.end(), [&](const Alarm &other)
                                             { return other.handler == alarm.handler && other.argument == alarm.argument; });
            if (next != 0u && !present)
                {
                // Keep the alarm's cadence, but do not try to catch up on whole periods that were missed.
                const uint64_t period = std::max<uint64_t>(next, 100u);
                const uint64_t base = alarm.dueCycle + period < currentCycle ? currentCycle : alarm.dueCycle;
                // [legendia] Debug: PS2X_IOP_ALARM_RATE=1 prints, per second of IOP time, how often each alarm ran and
                // how many of its periods were dropped (a sound driver's tick that is dropped slows its music).
                static const bool s_rate = std::getenv("PS2X_IOP_ALARM_RATE") != nullptr;
                if (s_rate)
                {
                    struct Rate { uint32_t handler; uint64_t fired, dropped; };
                    static std::vector<Rate> s_rates;
                    static uint64_t s_secondEnd = currentCycle + kIopClockHz;
                    auto r = std::find_if(s_rates.begin(), s_rates.end(), [&](const Rate &x) { return x.handler == alarm.handler; });
                    if (r == s_rates.end())
                        r = s_rates.insert(s_rates.end(), Rate{alarm.handler, 0, 0});
                    ++r->fired;
                    if (base == currentCycle && currentCycle > alarm.dueCycle)
                        r->dropped += (currentCycle - alarm.dueCycle) / period;
                    if (currentCycle >= s_secondEnd)
                    {
                        for (auto &x : s_rates)
                        {
                            std::fprintf(stderr, "[iop-alarm] handler %06x: %llu runs, %llu periods dropped in 1 s%c", x.handler,
                                         static_cast<unsigned long long>(x.fired), static_cast<unsigned long long>(x.dropped), 10);
                            x.fired = x.dropped = 0;
                        }
                        s_secondEnd += kIopClockHz;
                    }
                }
                m_alarms.push_back({alarm.handler, alarm.argument, alarm.gp, base + period});
            }
        }
    }

    uint64_t IopKernel::nextAlarmCycle(uint64_t fallback) const noexcept
    {
        for (const Alarm &alarm : m_alarms)
            fallback = std::min(fallback, alarm.dueCycle);
        return fallback;
    }

    void IopKernel::cleanupDeadThreads()
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        if (!m_maybeDeadThreads)
            return;
        m_maybeDeadThreads = false;
        for (auto thread = m_threads.begin(); thread != m_threads.end();)
        {
            if (thread->second.state != IopThreadState::Dead)
            {
                ++thread;
                continue;
            }
            if (thread->second.stackBase != 0u)
                (void)m_memory.freeAllocation(thread->second.stackBase);
            thread = m_threads.erase(thread);
        }
        rebuildThreadList();
    }

    void IopKernel::rebuildThreadList()
    {
        m_threadList.clear();
        for (auto &[id, thread] : m_threads)
            m_threadList.push_back(&thread);
    }

    void IopKernel::terminateThreadsInRange(uint32_t base, uint32_t size)
    {
        m_schedValid = false; // [legendia] thread states may change (beginNextReady)
        for (auto &[id, thread] : m_threads)
        {
            const uint32_t pc = IopMemory::physicalAddress(thread.cpu.pc);
            if (pc >= base && pc < base + size)
            {
                thread.state = IopThreadState::Dead;
                m_maybeDeadThreads = true;
            }
        }
    }
}
