#include "iop_emulator.h"
#include "imports/iop_cdvd.h"
#include "imports/iop_dmacman.h"
#include "core/iop_cpu.h"
#include "imports/iop_heaplib.h"
#include "imports/iop_imports.h"
#include "imports/iop_intrman.h"
#include "imports/iop_ioman.h"
#include "core/iop_kernel.h"
#include "imports/iop_loadcore.h"
#include "core/iop_memory.h"
#include "core/iop_native.h"
#include "services/iop_module_loader.h"
#include "services/iop_rpc.h"
#include "services/iop_rom_services.h"
#include "imports/iop_stdio.h"
#include "imports/iop_sysclib.h"
#include "imports/iop_sysmem.h"
#include "imports/iop_timrman.h"
#include "imports/iop_vblank.h"
#include "iop_emulator_const.h"
#include "input/pad_service.h"
#include "service_context.h"
#include "sound/sound_services.h"
#include "storage/card_service.h"

#include <algorithm>
#include <chrono>
#include <intrin.h>
#include <memory>
#include <unordered_set>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <cctype>
#include <map>
#include <unordered_map>
#include <optional>
#include <span>
#include <sstream>
#include <utility>

// [legendia] Debug and verification switches, read once at startup (they were function-local statics in the
// per-block path: a thread-local guard check each time).
static const bool g_iopNativeEnabled = []()
{
    const char *v = std::getenv("PS2X_IOP_NATIVE");
    return !(v && v[0] == '0');
}();
static const bool g_iopNativeVerify = std::getenv("PS2X_IOP_NATIVE_VERIFY") != nullptr;
static const bool g_iopNativeLog = std::getenv("PS2X_IOP_NATIVE_LOG") != nullptr;
// [legendia] PS2X_IOP_IO_INLINE=0: a region leaves after every hardware access (IopNativeContext::io unset).
static const bool g_iopIoInline = []{ const char *v = std::getenv("PS2X_IOP_IO_INLINE"); return !(v && v[0] == '0'); }();
static const bool g_iopInterpHist = std::getenv("PS2X_IOP_INTERP_HIST") != nullptr;
// [legendia] debug: PS2X_IOP_BLOCK_HIST=1 counts native block runs by entry pc and prints the most frequent ones.
static const bool g_iopBlockHist = std::getenv("PS2X_IOP_BLOCK_HIST") != nullptr;
// [legendia] PS2X_IOP_TIME=1: the host time the IOP takes (on the EE thread), SPU2 apart, printed every 5 s.
static const bool g_iopTime = std::getenv("PS2X_IOP_TIME") != nullptr;
// [legendia] PS2X_IOP_CHAIN=0 turns region chaining off (runNative), to compare against it.
static const bool g_iopChain = []()
{
    const char *v = std::getenv("PS2X_IOP_CHAIN");
    return !(v && v[0] == '0');
}();

// [legendia] PS2X_SOUND=old runs the game's recompiled sound modules and the SPU2 model instead of the sound engine, as the
// reference to compare with.
static const bool g_soundEngine = []()
{
    const char *v = std::getenv("PS2X_SOUND");
    return v == nullptr || std::string_view(v) != "old";
}();

// [legendia] PS2X_PAD_CARD=old runs the game's recompiled controller and memory card modules on the modelled IOP processor
// instead of the services in src/input and src/storage, as the reference to compare with.
static const bool g_padCardServices = []()
{
    const char *v = std::getenv("PS2X_PAD_CARD");
    return v == nullptr || std::string_view(v) != "old";
}();

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kRamSize = IopMemory::RamSize;
        constexpr uint32_t kKernelHeapBase = IopMemory::HeapBase;
        constexpr uint32_t kKernelHeapLimit = IopMemory::HeapLimit;
        constexpr uint32_t kCallStackBase = kKernelHeapLimit;
        constexpr uint32_t kCallStackLimit = 0x001FFF00u;
        constexpr uint32_t kCallStackSize = 0x2000u;
        constexpr uint32_t kCallStackCapacity = (kCallStackLimit - kCallStackBase) / kCallStackSize;
        constexpr uint64_t kCdvdCompletionCycles = 128u;
        constexpr uint64_t kSifDmaCompletionCycles = 128u;

        uint32_t physicalAddress(uint32_t address)
        {
            return IopMemory::physicalAddress(address);
        }

        int32_t sign16(uint32_t value)
        {
            return static_cast<int16_t>(value & 0xFFFFu);
        }

        bool iequals(std::string_view lhs, std::string_view rhs)
        {
            if (lhs.size() != rhs.size())
                return false;
            for (size_t i = 0; i < lhs.size(); ++i)
            {
                if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
                    std::tolower(static_cast<unsigned char>(rhs[i])))
                    return false;
            }
            return true;
        }

    }

    // [legendia] A recompiled entry point of a loaded module (core/iop_native.h). Everything an entry needs sits in
    // this one cache line (copied from IopNativeBlock): the EE code that runs between IOP batches evicts the IOP's data.
    // IopBlockHead is the part generated code reads (a register target's lookup).
    struct alignas(64) RegisteredBlock : IopBlockHead
    {
        const IopNativeBlock *block;
    };
    static_assert(sizeof(RegisteredBlock) == 64u);

    // [legendia] PCSX2's IOP recompiler (iR3000A.h psxInstCycles_Mult/Div): MULT/MULTU cost 7 extra cycles and
    // DIV/DIVU 40; every other instruction costs 1, loads and stores included.
    inline uint32_t iopMultDivPenalty(uint32_t word) noexcept
    {
        if ((word >> 26u) != 0u)
            return 0u;
        const uint32_t funct = word & 63u;
        if (funct == 0x18u || funct == 0x19u)
            return 7u;
        if (funct == 0x1Au || funct == 0x1Bu)
            return 40u;
        return 0u;
    }

    class IopEmulator::Impl final : public IopGuestExecutor
    {
    public:
        using CpuState = IopCpuState;

        struct Module
        {
            int id = 0;
            std::string path;
            std::string name;
            uint32_t base = 0;
            uint32_t size = 0;
            uint32_t entry = 0;
            uint32_t gp = 0;
            bool resident = false;
            bool reserved = false;
        };

        struct GuestCallback
        {
            uint32_t function = 0;
            uint32_t gp = 0;
        };

        struct ScheduledGuestCallback
        {
            uint32_t function = 0u;
            uint32_t gp = 0u;
            uint32_t argument = 0u;
        };

        explicit Impl(IopHost &hostRef)
            : host(hostRef),
              sysmem(host, memory),
              kernel(memory),
              cdvd(host, memory, kernel),
              vblank(kernel),
              rpc(host, memory, kernel),
              sysclib(memory),
              stdio(host, memory),
              heaplib(memory),
              intrman(memory),
              dmacman(memory),
              timrman(),
              ioman(memory),
              cpuCore(memory),
              imports(memory),
              loadcore(memory, imports)
        {
            // [legendia] RPC end functions run like the SIF interrupt callback (see sceSifSetDmaIntr).
            rpc.traceClock = &totalCycles;
            rpc.scheduleGuestCallback = [this](uint32_t function, uint32_t gp, uint32_t argument)
            {
                pendingGuestCallbacks.emplace(totalCycles + kSifDmaCompletionCycles, ScheduledGuestCallback{function, gp, argument});
            };
            // [legendia] The DVD drive's timed commands and the ROM services' completions run at IOP cycles.
            cdvd.setScheduler(
                [this](uint64_t delayCycles, std::function<void()> event)
                { scheduleNative(delayCycles, std::move(event)); },
                [this]() { return totalCycles; },
                [this](uint32_t function, uint32_t gp, uint32_t argument)
                {
                    pendingGuestCallbacks.emplace(totalCycles + kCdvdCompletionCycles, ScheduledGuestCallback{function, gp, argument});
                });
            if (g_soundEngine)
            {
                soundServices = std::make_unique<sound::SoundServices>(
                    services,
                    [this](const int16_t *samples, size_t frames) { host.audioOutput(samples, frames); },
                    std::getenv("PS2X_RAM_HASH_EVERY") != nullptr);
                soundServices->install();
            }
            if (g_padCardServices)
            {
                padService = std::make_unique<input::PadService>(services);
                padService->install();
                const std::string root = host.hostPath(HostPathKind::MemoryCardRoot);
                cardService = std::make_unique<storage::CardService>(services, root.empty() ? std::string{} : root + ".ps2");
                cardService->install();
            }
            reset();
            romServices.loadModuleImage = [this](const std::string &path, std::span<const uint8_t> image, const void *args, uint32_t size,
                                                 std::function<void(ModuleLoadResult)> done)
            {
                if ((soundServices && soundServices->loadModule(path, image)) || (padService && isPadOrCardModule(path)))
                {
                    done({true, static_cast<int32_t>(nextModuleId++), 0});
                    return;
                }
                loadImageThreaded(path, image, args, size, std::move(done));
            };
            romServices.loadModuleFile = [this](const std::string &path, const void *args, uint32_t size)
            { return loadModule(path, args, size); };
            romServices.install();
        }

        void reset()
        {
            memory.reset();
            if (!cardService)
                attachMemoryCard();
            kernel.reset();
            modules.clear();
            modulesRun = false;
            imports.reset();
            rpc.reset();
            cdvd.reset();
            romServices.reset();
            intrman.reset();
            timrman.reset();
            ioman.reset();
            pendingDmaInterrupts.clear();
            earliestDmaInterrupt = UINT64_MAX;
            pendingGuestCallbacks.clear();
            nativeEvents.clear();
            nextModuleId = 1;
            totalCycles = 0;
            spu2Cycle = 0;
            spu2Output.clear();
            totalInstructions = 0;
            eeCycleCarry = 0;
            grantedCycles = 0;
            activeCpu = nullptr;
            lastError.clear();
            servicingDmaInterrupts = false;
            servicingGuestCallbacks = false;
            callDepth = 0u;
            secrMcCommandHandler = {};
            secrMcDevIdHandler = {};
            checkKelfPathCallback = {};
            if (soundServices)
                soundServices->reset();
            if (padService)
                padService->reset();
            if (cardService)
                cardService->reset();
        }

        // The modules whose work the services in src/input and src/storage do.
        static bool isPadOrCardModule(const std::string &path)
        {
            std::string name = path.substr(path.find_last_of("/\\:") + 1u);
            name = name.substr(0u, name.find('.'));
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
            constexpr std::string_view kNames[] = {"SIO2MAN", "SIO2D", "DBCMAN", "DS2U_D", "MCMAN", "MCSERV"};
            return std::find(std::begin(kNames), std::end(kNames), name) != std::end(kNames);
        }

        uint8_t read8(uint32_t address) const
        {
            return memory.read8(address);
        }

        uint16_t read16(uint32_t address) const
        {
            return memory.read16(address);
        }

        uint32_t read32(uint32_t address) const
        {
            return memory.read32(address);
        }

        void write8(uint32_t address, uint8_t value)
        {
            memory.write8(address, value);
            schedulePendingDma();
        }

        void write16(uint32_t address, uint16_t value)
        {
            memory.write16(address, value);
            schedulePendingDma();
        }

        void write32(uint32_t address, uint32_t value)
        {
            memory.write32(address, value);
            schedulePendingDma();
        }

        void attachMemoryCard()
        {
            // Slot 1 is a raw card image next to the folder the HLE memory card services use.
            const std::string root = host.hostPath(HostPathKind::MemoryCardRoot);
            if (root.empty())
                return;
            (void)memory.attachMemoryCard(0, root + ".ps2");
        }

        void schedulePendingDma()
        {
            if (!memory.hasDmaStart())
                return;
            while (const auto dma = memory.takeDmaStart())
            {
                pendingDmaInterrupts[dma->irq] = totalCycles + dma->delayCycles;
                earliestDmaInterrupt = std::min(earliestDmaInterrupt, totalCycles + dma->delayCycles);
            }
        }

        bool readRam(uint32_t address, void *destination, size_t size) const
        {
            return memory.readRam(address, destination, size);
        }

        bool writeRam(uint32_t address, const void *source, size_t size)
        {
            return memory.writeRam(address, source, size);
        }

        bool zeroRam(uint32_t address, size_t size)
        {
            return memory.zeroRam(address, size);
        }

        bool isHardwareAddress(uint32_t phys) const
        {
            return memory.isHardwareAddress(phys);
        }

        uint32_t allocate(uint32_t size, uint32_t alignment = 16u, std::optional<uint32_t> fixed = std::nullopt)
        {
            return memory.allocate(size, alignment, fixed);
        }

        bool freeAllocation(uint32_t address)
        {
            return memory.freeAllocation(address);
        }

        void log(LogLevel level, std::string_view text)
        {
            host.log(level, text);
        }

        bool checkInterrupt(CpuState &cpu)
        {
            const uint32_t status = cpu.cop0[12];
            if ((status & 1u) == 0u)
                return false;
            if ((status & 0x2u) != 0u)
                return false;
            const bool pending = memory.interruptControl() != 0u && (memory.interruptStatus() & memory.interruptMask()) != 0u;
            if (!pending)
                return false;
            cpu.cop0[13] |= 0x400u;
            cpuCore.raiseException(cpu, 0u, cpu.pc, false);
            return true;
        }

        enum class ImportDisposition
        {
            Handled,
            JumpToGuest,
            Missing,
        };

        static constexpr int32_t kKernelIllegalContext = -100;

        // The thread-context calls threadman refuses in interrupt context with `if (QueryIntrContext()) return
        // KE_ILLEGAL_CONTEXT;` (PS2SDK iop/system/threadman/src, ordinals from exports.tab). The i-variants, the
        // always-KE_ERROR calls (Suspend/ResumeThread, Disable/EnableDispatchThread) and the calls without a check
        // (GetSystemTime, USec2SysClock, iReferThreadStatus, ...) are not in the lists. CheckThreadStack returns KE_OK
        // there instead (checkStackInInterrupt).
        static bool refusedInInterrupt(IopImportLib lib, uint16_t ordinal)
        {
            const auto in = [ordinal](std::initializer_list<uint16_t> list)
            { return std::find(list.begin(), list.end(), ordinal) != list.end(); };
            switch (lib)
            {
            case IopImportLib::Thbase: // thbase, threadman
                return in({4u, 5u, 6u, 7u, 8u, 9u, 10u, 14u, 16u, 18u, 20u, 22u, 24u, 25u, 27u, 33u, 35u, 37u, 42u, 45u, 46u, 47u});
            case IopImportLib::Thsemap:
                return in({4u, 5u, 6u, 8u, 9u, 11u}); // Create/DeleteSema, SignalSema, WaitSema, PollSema, ReferSemaStatus
            case IopImportLib::Thevent:
                return in({4u, 5u, 6u, 8u, 10u, 11u, 13u}); // Create/Delete, Set, Clear, Wait, Poll, ReferEventFlagStatus
            case IopImportLib::Thmsgbx:
                return in({4u, 5u, 6u, 8u, 9u, 11u}); // Create/DeleteMbx, SendMbx, ReceiveMbx, PollMbx, ReferMbxStatus
            case IopImportLib::Thfpool: // thfpool, thvpool
                return in({4u, 5u, 6u, 7u, 9u, 11u}); // Create/Delete, Allocate, pAllocate, Free, Refer...Status
            default:
                return false;
            }
        }

        static bool checkStackInInterrupt(IopImportLib lib, uint16_t ordinal)
        {
            return lib == IopImportLib::Thbase && ordinal == 21u; // CheckThreadStack
        }

        struct InterruptScope
        {
            uint32_t &depth;
            explicit InterruptScope(uint32_t &d) : depth(d) { ++depth; }
            ~InterruptScope() { --depth; }
        };

        ImportDisposition dispatchImport(const IopImportCall &call, CpuState &cpu)
        {
            const uint32_t a0 = cpu.gpr[4];
            auto setV0 = [&](uint32_t value)
            {
                cpu.gpr[2] = value;
            };

            if (call.lib == IopImportLib::Sysmem && sysmem.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            if (call.lib == IopImportLib::Cdvdman && cdvd.dispatchImport(call.ordinal, cpu))
            {
                if (const auto callback = cdvd.takeCompletionCallback())
                {
                    pendingGuestCallbacks.emplace(
                        totalCycles + kCdvdCompletionCycles,
                        ScheduledGuestCallback{
                            callback->address,
                            callback->gp,
                            callback->reason,
                        });
                }
                return ImportDisposition::Handled;
            }

            if (call.lib == IopImportLib::Loadcore && loadcore.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            // [legendia] Interrupt context (an interrupt handler, an alarm, a timer or a SIF/CD completion callback): the
            // IOP kernel refuses the calls that may block or switch threads with KE_ILLEGAL_CONTEXT; only the i-variants
            // work there. Waiting here instead blocked the interrupted thread, or ran other threads inside the handler.
            // The game's own kernel lets a semaphore be taken and given back there when nobody has to wait: KORG's driver does
            // so from IXAUDIO's alarm, and in PCSX2 the notes that are held follow the song's volume, which the driver only
            // does with the semaphore taken. PS2SDK's threadman, the source of the list, refuses these two as well.
            const bool semaphoreFree = call.lib == IopImportLib::Thsemap &&
                                       (call.ordinal == 6u || (call.ordinal == 8u && kernel.semaphoreReady(static_cast<int>(a0))));
            if (interruptDepth > 0u && !semaphoreFree && refusedInInterrupt(call.lib, call.ordinal))
            {
                // Logged once per call, so a module that leans on a refused call is visible.
                const uint32_t key = (static_cast<uint32_t>(std::hash<std::string_view>{}(call.library)) << 8u) ^ call.ordinal;
                if (refusedLogged.insert(key).second)
                    std::fprintf(stderr, "[IOP] %.*s #%u refused in interrupt context (KE_ILLEGAL_CONTEXT)\n",
                                 static_cast<int>(call.library.size()), call.library.data(), static_cast<unsigned>(call.ordinal));
                setV0(static_cast<uint32_t>(kKernelIllegalContext));
                return ImportDisposition::Handled;
            }
            if (interruptDepth > 0u && checkStackInInterrupt(call.lib, call.ordinal))
            {
                setV0(0u);
                return ImportDisposition::Handled;
            }
            if (!kernel.inThread() && callDepth > 0u)
                waitOutsideThread(call.library, call.ordinal, cpu);

            if (call.lib == IopImportLib::Thbase)
            {
                return kernel.dispatchThreadImport(call.ordinal, cpu, totalCycles)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (call.lib == IopImportLib::Thsemap)
            {
                return kernel.dispatchSemaphoreImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (call.lib == IopImportLib::Thevent)
            {
                return kernel.dispatchEventImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (call.lib == IopImportLib::Sifcmd)
            {
                if (!rpc.dispatchSifCmdImport(call.ordinal, cpu))
                    return ImportDisposition::Missing;
                // [legendia] sceSifRpcLoop moved pc itself (into a server function, or stays on the stub while the
                // thread sleeps).
                return rpc.takeJumpToGuest() ? ImportDisposition::JumpToGuest : ImportDisposition::Handled;
            }
            if (call.lib == IopImportLib::Intrman && intrman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (call.lib == IopImportLib::Secrman)
            {
                switch (call.ordinal)
                {
                case 4: // SecrSetMcCommandHandler
                    secrMcCommandHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                case 5: // SecrSetMcDevIDHandler
                    secrMcDevIdHandler = {a0, cpu.gpr[28]};
                    setV0(0);
                    return ImportDisposition::Handled;
                case 6: // SecrAuthCard(port, slot, cnum)
                    // Without the ROM's MagicGate keys the handshake cannot be replayed; the emulated
                    // card is genuine by construction, so report it authenticated as the BIOS would.
                    setV0(1);
                    return ImportDisposition::Handled;
                case 7: // SecrResetAuthCard
                    setV0(0);
                    return ImportDisposition::Handled;
                default:
                    break;
                }
            }
            if (call.lib == IopImportLib::Modload && call.ordinal == 13u)
            {
                checkKelfPathCallback = {a0, cpu.gpr[28]};
                setV0(0);
                return ImportDisposition::Handled;
            }
            if (call.lib == IopImportLib::Ioman && ioman.dispatchImport(call.ordinal, cpu, *this))
                return ImportDisposition::Handled;
            if (call.lib == IopImportLib::Sifman && call.ordinal == 32u)
            {
                // sceSifSetDmaIntr(transfers, count, callback, argument): the copy is sceSifSetDma's,
                // and completion runs the callback as the SIF0 DMA interrupt would.
                const uint32_t callback = cpu.gpr[6];
                const uint32_t argument = cpu.gpr[7];
                (void)rpc.dispatchSifManImport(7u, cpu);
                if (cpu.gpr[2] != 0u && callback != 0u)
                {
                    pendingGuestCallbacks.emplace(totalCycles + kSifDmaCompletionCycles,
                                                  ScheduledGuestCallback{callback, cpu.gpr[28], argument});
                }
                return ImportDisposition::Handled;
            }
            if (call.lib == IopImportLib::Sifman)
            {
                return rpc.dispatchSifManImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (call.lib == IopImportLib::Vblank && vblank.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (call.lib == IopImportLib::Timrman && timrman.dispatchImport(call.ordinal, cpu, totalCycles))
                return ImportDisposition::Handled;
            if (call.lib == IopImportLib::Dmacman && dmacman.dispatchImport(call.ordinal, cpu))
            {
                // A started channel (SIO2, SPU) queues its completion here, before the caller resumes.
                schedulePendingDma();
                return ImportDisposition::Handled;
            }
            if (call.lib == IopImportLib::Stdio && stdio.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;
            if (call.lib == IopImportLib::Sysclib)
            {
                return sysclib.dispatchImport(call.ordinal, cpu)
                           ? ImportDisposition::Handled
                           : ImportDisposition::Missing;
            }
            if (call.lib == IopImportLib::Heaplib && heaplib.dispatchImport(call.ordinal, cpu))
                return ImportDisposition::Handled;

            const uint32_t target = imports.resolveDecoded(call);
            if (target != 0u)
            {
                cpu.pc = target;
                cpu.branchPending = false;
                return ImportDisposition::JumpToGuest;
            }

            std::ostringstream out;
            out << "[IOP] unhandled import " << call.library << ':' << call.ordinal
                << " version=0x" << std::hex << call.version << " pc=0x" << cpu.pc;
            log(LogLevel::Warning, out.str());
            setV0(0);
            return ImportDisposition::Missing;
        }

        bool step(CpuState &cpu)
        {
            if (cpu.stopped)
                return false;
            if (cpu.pc == kThreadReturnSentinel || cpu.pc == kCallReturnSentinel)
            {
                cpu.stopped = true;
                return false;
            }
            if (physicalAddress(cpu.pc) >= kRamSize)
            {
                std::ostringstream out;
                out << "[IOP] execution outside RAM pc=0x" << std::hex << cpu.pc;
                log(LogLevel::Error, out.str());
                cpu.stopped = true;
                return false;
            }
            if (checkInterrupt(cpu))
                return true;

            // Import stubs are 'jr ra' followed by the ordinal; skip the registry for every other instruction.
            constexpr uint32_t kJrRa = 0x03E00008u;
            if (memory.read32(cpu.pc) == kJrRa)
            {
                if (const auto import = imports.decode(cpu.pc))
                {
                    const ImportDisposition disposition = dispatchImport(*import, cpu);
                    ++totalInstructions;
                    ++totalCycles;
                    if (disposition == ImportDisposition::JumpToGuest)
                        return true;
                    cpu.pc = cpu.gpr[31];
                    cpu.branchPending = false;
                    return !cpu.stopped;
                }
            }

            if (const uint32_t ran = runNative(cpu))
                return !cpu.stopped;

            {
                // [legendia] debug: PS2X_IOP_INTERP_HIST=1 counts the instructions the interpreter still executes, by
                // pc and why (0 no entry point, 1 delay slot, 2 budget/DMA/callbacks, 3 exit before this instruction).
                if (g_iopInterpHist)
                    noteInterpreted(cpu);
            }
            const uint32_t word = memory.read32(cpu.pc);
            const bool running = cpuCore.executeInstruction(cpu);
            schedulePendingDma();
            ++totalInstructions;
            totalCycles += 1u + iopMultDivPenalty(word);
            ++nativeStats.interpretedInstructions;
            return running;
        }

        std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> blockHist; // entry pc -> runs, instructions
        uint64_t blockHistCount = 0;
        void noteBlock(const CpuState &cpu, const RegisteredBlock &entry, uint32_t ran)
        {
            auto &h = blockHist[entry.address];
            ++h.first;
            h.second += ran;
            if (++blockHistCount % 20000000u != 0u)
                return;
            std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> top(blockHist.begin(), blockHist.end());
            std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.second.first > b.second.first; });
            std::fprintf(stderr, "[iop blocks] %llu runs, now pc=%08x\n", static_cast<unsigned long long>(blockHistCount), cpu.pc);
            for (size_t i = 0; i < top.size() && i < 20u; ++i)
                std::fprintf(stderr, "[iop blocks]   pc=%08x runs=%llu (%.1f%%) instr=%llu\n", top[i].first,
                             static_cast<unsigned long long>(top[i].second.first),
                             100.0 * static_cast<double>(top[i].second.first) / static_cast<double>(blockHistCount),
                             static_cast<unsigned long long>(top[i].second.second));
        }

        std::map<uint64_t, uint64_t> interpHist;
        uint64_t interpHistCount = 0;
        void noteInterpreted(const CpuState &cpu)
        {
            uint32_t why = 0u;
            const uint32_t phys = cpu.pc & IopMemory::PhysicalMask;
            const RegisteredBlock *entry = (!nativeBlocks.empty() && phys < IopMemory::RamSize) ? nativeBlocks[phys >> 2u] : nullptr;
            if (cpu.branchPending)
                why = 1u;
            else if (entry && entry->address == cpu.pc)
                why = (totalInstructions >= stepLimit || totalCycles >= earliestDmaInterrupt || cpu.pendingLoad ||
                       !pendingGuestCallbacks.empty()) ? 2u : 3u;
            ++interpHist[(static_cast<uint64_t>(cpu.pc) << 4) | why];
            if (++interpHistCount % 20000000u == 0u)
            {
                std::vector<std::pair<uint64_t, uint64_t>> top(interpHist.begin(), interpHist.end());
                std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
                uint64_t byWhy[4] = {};
                for (const auto &e : interpHist)
                    byWhy[e.first & 3u] += e.second;
                std::fprintf(stderr, "[iop interp] %llu: no entry %llu, delay slot %llu, budget/dma %llu, exit %llu\n",
                             static_cast<unsigned long long>(interpHistCount), static_cast<unsigned long long>(byWhy[0]),
                             static_cast<unsigned long long>(byWhy[1]), static_cast<unsigned long long>(byWhy[2]),
                             static_cast<unsigned long long>(byWhy[3]));
                for (size_t i = 0; i < top.size() && i < 25u; ++i)
                    std::fprintf(stderr, "[iop interp]   pc=%08llx why=%llu n=%llu word=%08x\n", static_cast<unsigned long long>(top[i].first >> 4),
                                 static_cast<unsigned long long>(top[i].first & 15u), static_cast<unsigned long long>(top[i].second),
                                 memory.read32(static_cast<uint32_t>(top[i].first >> 4)));
            }
        }

        // [legendia] Runs the recompiled region entry at cpu.pc when that is what the interpreter would do (see
        // core/iop_native.h). Returns the instructions it executed (0: the interpreter takes this instruction).
        uint32_t runNative(CpuState &cpu)
        {
            uint32_t total = runOneNative(cpu);
            if (total == 0u)
                return 0u;
            // A region left to the runtime (a hardware access, an import stub, the limit): when every check runCpu()
            // and step() would make in between comes out the same (see canChain), the next entry runs here directly.
            while (g_iopChain && canChain(cpu))
            {
                const uint32_t ran = runOneNative(cpu);
                if (ran == 0u)
                    break;
                total += ran;
            }
            return total;
        }

        // True when runCpu()'s loop and step() would go straight on to runNative() at cpu.pc: the thread neither
        // stopped nor yielded, no DMA interrupt or guest callback is due, the slice budget is not used up, pc is an
        // ordinary RAM address, no interrupt would be taken and pc is not an import stub.
        bool canChain(const CpuState &cpu)
        {
            if (cpu.stopped || cpu.yielded)
                return false;
            if (!servicingDmaInterrupts && totalCycles >= earliestDmaInterrupt)
                return false;
            if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                return false;
            if (totalInstructions >= stepLimit)
                return false;
            if (cpu.pc == kThreadReturnSentinel || cpu.pc == kCallReturnSentinel || physicalAddress(cpu.pc) >= kRamSize)
                return false;
            const uint32_t status = cpu.cop0[12];
            if ((status & 3u) == 1u && memory.interruptControl() != 0u && (memory.interruptStatus() & memory.interruptMask()) != 0u)
                return false;
            // An import stub ('jr ra' and the ordinal, see step()); a plain 'jr ra' goes on like any instruction (step()
            // finds no import there either and runs it the same way).
            constexpr uint32_t kJrRa = 0x03E00008u;
            return memory.read32(cpu.pc) != kJrRa || (memory.read32(cpu.pc + 4u) & 0xFFFF0000u) != 0x24000000u;
        }

        // [legendia] A region's JAL to an import stub (IopNativeContext::imp, iop_recomp.cpp importCall): runs the
        // import from the region when the runtime would go straight to it, in the same order: the region's exit at
        // the stub (counters, schedulePendingDma), runCpu()'s loop checks, step()'s checks and its import branch, the
        // loop's checks again, and runOneNative()'s at the next pc. Anything else returns before the import (0: the
        // region leaves at the stub and the runtime takes it as before) or after it (3: the region leaves there).
        // Removed: one region exit and entry, a runtime loop iteration and a step() per import call (~120 000 a
        // second in the crowd, two thirds of the runtime's region entries).
        static uint32_t importTrampoline(IopNativeContext &c, uint32_t stub, uint32_t ret, uint64_t n, uint64_t cy)
        {
            return static_cast<Impl *>(c.owner)->importInline(c, stub, ret, n, cy);
        }
        uint32_t importInline(IopNativeContext &c, uint32_t stub, uint32_t ret, uint64_t n, uint64_t cy)
        {
            CpuState &cpu = c.cpu;
            // The region's exit at the stub, as runOneNative() finishes it.
            schedulePendingDma(); // (before the counters, as runOneNative)
            totalInstructions = c.baseI + n;
            totalCycles = c.baseC + cy;
            // runNative(): canChain() is false at a stub. runCpu()'s loop, then step() up to its import branch.
            if (cpu.stopped || cpu.yielded || cpu.pendingLoad || cpu.branchPending || totalInstructions >= stepLimit)
                return 0u;
            if (!servicingDmaInterrupts && totalCycles >= earliestDmaInterrupt)
                return 0u;
            if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                return 0u;
            if (stub == kThreadReturnSentinel || stub == kCallReturnSentinel || physicalAddress(stub) >= kRamSize)
                return 0u;
            {
                const uint32_t status = cpu.cop0[12];
                if ((status & 3u) == 1u && memory.interruptControl() != 0u &&
                    (memory.interruptStatus() & memory.interruptMask()) != 0u)
                    return 0u; // (checkInterrupt would take it)
            }
            const auto import = imports.decode(stub);
            if (!import)
                return 0u;
            const ImportDisposition disposition = dispatchImport(*import, cpu);
            ++totalInstructions;
            ++totalCycles;
            if (disposition != ImportDisposition::JumpToGuest)
            {
                cpu.pc = cpu.gpr[31];
                cpu.branchPending = false;
            }
            // The loop's checks and the next step() up to runOneNative(), which would run the entry at cpu.pc.
            if (!g_iopNativeEnabled || g_iopNativeVerify || !canChain(cpu) || cpu.branchPending || cpu.pendingLoad)
                return 3u;
            const uint32_t phys = cpu.pc & IopMemory::PhysicalMask;
            if ((phys & 3u) != 0u)
                return 3u;
            const RegisteredBlock *entry = nativeBlocks[phys >> 2u];
            if (!entry || entry->address != cpu.pc || entry->pend != 0u || memory.read32(cpu.pc) != entry->guard)
                return 3u;
            // The limit a new entry there would get (runOneNative), in the region's terms: cycles since c.baseC.
            const uint64_t cy1 = cy + 1u;
            uint64_t lim = cy1 + (stepLimit - totalInstructions);
            if (!servicingDmaInterrupts)
                lim = std::min<uint64_t>(lim, earliestDmaInterrupt - c.baseC);
            c.lim = lim;
            if (cpu.pc == ret && entry->base == c.base)
                return 1u;
            c.xfn = entry->fn;
            c.xe = entry->start;
            c.base = entry->base;
            return 2u;
        }

        // [legendia] After a hardware access in a region (IopNativeContext::io, iop_recomp.cpp afterIo): the checks
        // between the region's exit there and the entry at the next instruction, as the exit (IOPR_LEAVE), the end of
        // runOneNative(), runNative()'s canChain() and runOneNative() at pc make them. True: the region goes on (the
        // same as leaving and entering again); false: it leaves, and the runtime makes them itself.
        static bool ioTrampoline(IopNativeContext &c, uint32_t pc, uint64_t n, uint64_t cy, uint32_t pend)
        {
            return static_cast<Impl *>(c.owner)->ioContinue(c, pc, n, cy, pend);
        }
        bool ioContinue(IopNativeContext &c, uint32_t pc, uint64_t n, uint64_t cy, uint32_t pend)
        {
            CpuState &cpu = c.cpu;
            cpu.pc = pc;
            cpu.branchPending = false;
            cpu.branchTarget = 0u;
            cpu.exception = false;
            cpu.yielded = false;
            schedulePendingDma(); // (before the counters, as runOneNative: a DMA starts at the access's own time)
            totalInstructions = c.baseI + n;
            totalCycles = c.baseC + cy;
            if (!canChain(cpu))
                return false;
            const uint32_t phys = pc & IopMemory::PhysicalMask;
            if ((phys & 3u) != 0u)
                return false;
            const RegisteredBlock *entry = nativeBlocks[phys >> 2u];
            if (!entry || entry->address != pc || entry->pend != pend || memory.read32(pc) != entry->guard)
                return false;
            uint64_t lim = stepLimit - totalInstructions;
            if (!servicingDmaInterrupts)
                lim = std::min<uint64_t>(lim, earliestDmaInterrupt - totalCycles);
            c.lim = cy + lim;
            return true;
        }

        uint32_t runOneNative(CpuState &cpu)
        {
            if (!g_iopNativeEnabled || nativeBlocks.empty() || cpu.branchPending)
                return 0u;
            const uint32_t phys = cpu.pc & IopMemory::PhysicalMask;
            if (phys >= IopMemory::RamSize || (phys & 3u) != 0u)
                return 0u;
            const RegisteredBlock *entry = nativeBlocks[phys >> 2u];
            if (!entry || entry->address != cpu.pc || memory.read32(cpu.pc) != entry->guard)
                return 0u;
            if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                return 0u;
            // The limit, in cycles from here: the slice budget (instructions; cycles are never fewer) and the next DMA
            // interrupt. The region checks it where a block ends, as PCSX2's recompiler tests its events.
            if (stepLimit <= totalInstructions)
                return 0u;
            uint64_t limit = stepLimit - totalInstructions;
            if (!servicingDmaInterrupts)
            {
                if (earliestDmaInterrupt <= totalCycles)
                    return 0u;
                limit = std::min<uint64_t>(limit, earliestDmaInterrupt - totalCycles);
            }
            // The load delay here. An entry that expects a load pending (right after a hardware load) takes it as it
            // is; any other entry commits a pending load before its first instruction, which neither reads nor writes
            // that register (else the interpreter takes the instruction): the same registers after it.
            if (entry->pend != 0u)
            {
                if (!cpu.pendingLoad || cpu.pendingLoadReg != entry->pend)
                    return 0u;
            }
            else if (cpu.pendingLoad)
            {
                const uint32_t reg = cpu.pendingLoadReg & 31u;
                if ((entry->hazard >> reg) & 1u)
                    return 0u;
                if (reg != 0u)
                    cpu.gpr[reg] = cpu.pendingLoadValue;
                cpu.pendingLoad = false;
            }

            const uint64_t baseI = totalInstructions, baseC = totalCycles;
            uint64_t ran = 0u, cycles = 0u;
            if (g_iopNativeVerify)
                ran = runNativeVerified(cpu, *entry, limit, cycles);
            else
            {
                IopNativeContext context{cpu, memory, entry->base, true};
                context.chainOn = g_iopChain && !g_iopBlockHist;
                context.lim = limit;
                context.table = reinterpret_cast<const void *const *>(nativeBlocks.data());
                context.baseI = baseI;
                context.baseC = baseC;
                context.totalInstructions = &totalInstructions;
                context.totalCycles = &totalCycles;
                if (context.chainOn)
                {
                    context.imp = &importTrampoline;
                    if (g_iopIoInline) context.io = &ioTrampoline;
                    context.owner = this;
                }
                entry->fn(context, entry->start);
                ran = context.n;
                cycles = context.cy;
                schedulePendingDma(); // a hardware store in the region may have started a DMA
            }
            if (ran == 0u)
                return 0u;
            // Absolute: a hardware access in the region set the counters to its own instruction already.
            totalInstructions = baseI + ran;
            totalCycles = baseC + cycles;
            nativeStats.nativeInstructions += ran;
            ++nativeStats.blocks;
            if (g_iopBlockHist)
                noteBlock(cpu, *entry, static_cast<uint32_t>(ran));
            if (g_iopNativeLog) [[unlikely]]
            {
                noteNativeEnd(cpu);
                if (totalInstructions >= nativeStats.reportAt)
                    reportNativeStats();
            }
            return static_cast<uint32_t>(ran);
        }

        [[gnu::noinline]] void noteNativeEnd(const CpuState &cpu)
        {
            ++nativeStats.entries;
            if (totalInstructions >= stepLimit || (!servicingDmaInterrupts && totalCycles >= earliestDmaInterrupt))
                ++nativeStats.endBudget;
            else if (memory.read32(cpu.pc) == 0x03E00008u)
                ++nativeStats.endImport;
            else
            {
                ++nativeStats.endOther;
                ++nativeStats.endPc[cpu.pc];
            }
        }

        // Debug output (PS2X_IOP_NATIVE_LOG), kept out of the hot function above.
        [[gnu::noinline]] void reportNativeStats()
        {
            std::fprintf(stderr, "[iop native] runtime entries %llu: ended at budget/DMA %llu, import stub %llu, other %llu\n",
                         static_cast<unsigned long long>(nativeStats.entries), static_cast<unsigned long long>(nativeStats.endBudget),
                         static_cast<unsigned long long>(nativeStats.endImport), static_cast<unsigned long long>(nativeStats.endOther));
            {
                std::vector<std::pair<uint32_t, uint64_t>> top(nativeStats.endPc.begin(), nativeStats.endPc.end());
                std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
                for (size_t i = 0; i < top.size() && i < 12u; ++i)
                    std::fprintf(stderr, "[iop native]   end pc=%08x n=%llu word=%08x\n", top[i].first,
                                 static_cast<unsigned long long>(top[i].second), memory.read32(top[i].first));
            }
            nativeStats.reportAt = totalInstructions + 50000000u;
            const double total = static_cast<double>(nativeStats.nativeInstructions + nativeStats.interpretedInstructions);
            std::fprintf(stderr, "[iop native] %.1f%% of %llu instructions native, %llu blocks (%.1f instr/block), verified %llu, mismatches %llu\n",
                         total > 0.0 ? 100.0 * static_cast<double>(nativeStats.nativeInstructions) / total : 0.0,
                         static_cast<unsigned long long>(total), static_cast<unsigned long long>(nativeStats.blocks),
                         nativeStats.blocks ? static_cast<double>(nativeStats.nativeInstructions) / static_cast<double>(nativeStats.blocks) : 0.0,
                         static_cast<unsigned long long>(nativeStats.verified), static_cast<unsigned long long>(nativeStats.mismatches));
        }

        // Lockstep: the block runs first (its RAM stores logged and then undone), the interpreter runs the same
        // number of instructions from the same state, and registers, delay state and every byte either wrote must
        // agree. The interpreter's result is kept.
        uint64_t runNativeVerified(CpuState &cpu, const RegisteredBlock &entry, uint64_t limit, uint64_t &cycles)
        {
            const CpuState before = cpu;
            CpuState native = cpu;
            nativeLogA.clear();
            memory.storeLog = &nativeLogA;
            IopNativeContext context{native, memory, entry.base, false};
            uint64_t scratchI = 0u, scratchC = 0u;
            context.lim = limit;
            context.totalInstructions = &scratchI;
            context.totalCycles = &scratchC;
            entry.fn(context, entry.start);
            const uint64_t ran = context.n;
            cycles = context.cy;
            memory.storeLog = nullptr;
            uint8_t *ram = memory.ramData();
            // Native results, then undo (newest first).
            std::vector<std::pair<uint32_t, uint8_t>> nativeBytes;
            for (const auto &e : nativeLogA)
                for (uint32_t i = 0; i < e.size; ++i)
                    nativeBytes.emplace_back(e.phys + i, ram[e.phys + i]);
            for (auto it = nativeLogA.rbegin(); it != nativeLogA.rend(); ++it)
                std::memcpy(ram + it->phys, &it->old, it->size);
            if (ran == 0u)
                return 0u;

            nativeLogB.clear();
            memory.storeLog = &nativeLogB;
            for (uint64_t i = 0; i < ran; ++i)
                cpuCore.executeInstruction(cpu);
            memory.storeLog = nullptr;

            bool same = native.gpr == cpu.gpr && native.hi == cpu.hi && native.lo == cpu.lo && native.pc == cpu.pc &&
                        native.pendingLoad == cpu.pendingLoad && native.branchPending == cpu.branchPending &&
                        (!cpu.branchPending || native.branchTarget == cpu.branchTarget) && native.cop0 == cpu.cop0 &&
                        native.exception == cpu.exception && native.yielded == cpu.yielded && native.stopped == cpu.stopped &&
                        (!cpu.pendingLoad || (native.pendingLoadReg == cpu.pendingLoadReg && native.pendingLoadValue == cpu.pendingLoadValue));
            // Bytes the native block wrote: compare with the interpreter's RAM now.
            std::vector<std::pair<uint32_t, uint8_t>> finalNative = nativeBytes;
            for (const auto &e : nativeLogB)
            {
                // Bytes only the interpreter wrote: the native side left them at their old value.
                for (uint32_t i = 0; i < e.size; ++i)
                {
                    const uint32_t a = e.phys + i;
                    bool seen = false;
                    for (const auto &nb : nativeBytes)
                        if (nb.first == a)
                        {
                            seen = true;
                            break;
                        }
                    if (!seen)
                        finalNative.emplace_back(a, static_cast<uint8_t>(e.old >> (8u * i)));
                }
            }
            // Last write wins in both lists: compare each address's last native value with RAM.
            std::map<uint32_t, uint8_t> nativeFinal;
            for (const auto &nb : finalNative)
                nativeFinal[nb.first] = nb.second;
            uint32_t badAddress = 0u;
            for (const auto &[a, v] : nativeFinal)
                if (ram[a] != v)
                {
                    same = false;
                    badAddress = a;
                    break;
                }
            ++nativeStats.verified;
            if (!same)
            {
                ++nativeStats.mismatches;
                if (nativeStats.mismatches <= 20u)
                {
                    std::fprintf(stderr, "[iop native verify] mismatch at 0x%08x ran %llu: pc %08x/%08x pl %d/%d br %d/%d tgt %08x/%08x ram@%06x\n",
                                 entry.address, static_cast<unsigned long long>(ran), native.pc, cpu.pc, native.pendingLoad, cpu.pendingLoad,
                                 native.branchPending, cpu.branchPending, native.branchTarget, cpu.branchTarget, badAddress);
                    for (uint32_t r = 0; r < 32u; ++r)
                        if (native.gpr[r] != cpu.gpr[r])
                            std::fprintf(stderr, "    r%u native %08x interp %08x (before %08x)\n", r, native.gpr[r], cpu.gpr[r], before.gpr[r]);
                }
            }
            return ran;
        }

        uint32_t runCpu(CpuState &cpu, uint32_t instructionBudget)
        {
            CpuState *previous = activeCpu;
            activeCpu = &cpu;
            const uint64_t start = totalInstructions;
            const uint64_t previousLimit = stepLimit;
            stepLimit = start + instructionBudget;
            while (!cpu.stopped && !cpu.yielded && totalInstructions - start < instructionBudget)
            {
                if (!step(cpu))
                    break;
                if (!servicingDmaInterrupts && totalCycles >= earliestDmaInterrupt)
                    servicePendingDmaInterrupts();
                if (!servicingGuestCallbacks && !pendingGuestCallbacks.empty())
                    servicePendingGuestCallbacks();
            }
            activeCpu = previous;
            stepLimit = previousLimit;
            return static_cast<uint32_t>(totalInstructions - start);
        }

        uint32_t callFunction(uint32_t address,
                              uint32_t a0,
                              uint32_t a1,
                              uint32_t a2,
                              uint32_t a3,
                              uint32_t gp,
                              uint32_t budget = kMaxCallInstructions)
        {
            struct CallDepthGuard
            {
                uint32_t &depth;
                ~CallDepthGuard() { --depth; }
            };

            const uint32_t depth = callDepth++;
            const CallDepthGuard depthGuard{callDepth};
            CpuState cpu{};
            cpu.pc = address;
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            cpu.gpr[6] = a2;
            cpu.gpr[7] = a3;
            cpu.gpr[28] = gp;
            if (depth < kCallStackCapacity)
            {
                const uint32_t stackTop = kCallStackLimit - depth * kCallStackSize;
                cpu.gpr[29] = stackTop - 32u;
            }
            else if (activeCpu && activeCpu->gpr[29] > kCallStackBase + kStackGuardBytes)
            {
                // Extremely deep re-entrancy borrows unused space below the
                // suspended caller's live frame. Stack growth remains away
                // from the caller, so its saved registers stay intact.
                cpu.gpr[29] = (activeCpu->gpr[29] - kStackGuardBytes) & ~15u;
            }
            else
            {
                cpu.gpr[29] = kCallStackBase - 32u;
            }
            cpu.gpr[31] = kCallReturnSentinel;
            runCpu(cpu, budget);
            return cpu.gpr[2];
        }

        uint32_t executeGuestFunction(uint32_t address,
                                      uint32_t a0,
                                      uint32_t a1,
                                      uint32_t a2,
                                      uint32_t a3,
                                      uint32_t gp) override
        {
            return callFunction(address, a0, a1, a2, a3, gp);
        }

        uint32_t executeGuestFunctionWithBudget(uint32_t address,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t a2,
                                                uint32_t a3,
                                                uint32_t gp,
                                                uint32_t instructionBudget) override
        {
            return callFunction(address, a0, a1, a2, a3, gp, instructionBudget);
        }

        // Not that good to use exception handling for control flow but will do for now
        void servicePendingDmaInterrupts()
        {
            if (servicingDmaInterrupts || pendingDmaInterrupts.empty())
                return;

            servicingDmaInterrupts = true;

            std::vector<int> completed;
            earliestDmaInterrupt = UINT64_MAX;
            for (auto it = pendingDmaInterrupts.begin(); it != pendingDmaInterrupts.end();)
            {
                if (it->second > totalCycles)
                {
                    earliestDmaInterrupt = std::min(earliestDmaInterrupt, it->second);
                    ++it;
                    continue;
                }
                completed.push_back(it->first);
                memory.finishDma(it->first);
                it = pendingDmaInterrupts.erase(it);
            }
            try
            {
                const InterruptScope scope(interruptDepth);
                for (const int irq : completed)
                    (void)intrman.dispatchInterrupt(irq, *this);
            }
            catch (...)
            {
                servicingDmaInterrupts = false;
                throw;
            }
            servicingDmaInterrupts = false;
        }

        void servicePendingGuestCallbacks()
        {
            if (servicingGuestCallbacks || pendingGuestCallbacks.empty())
                return;

            std::vector<ScheduledGuestCallback> callbacks;
            for (auto it = pendingGuestCallbacks.begin(); it != pendingGuestCallbacks.end();)
            {
                if (it->first > totalCycles)
                    break;
                callbacks.push_back(it->second);
                it = pendingGuestCallbacks.erase(it);
            }
            if (callbacks.empty())
                return;

            servicingGuestCallbacks = true;
            try
            {
                const InterruptScope scope(interruptDepth); // completion callbacks run from the SIF/CD interrupt
                for (const ScheduledGuestCallback &callback : callbacks)
                {
                    if (callback.function != 0u)
                    {
                        (void)callFunction(callback.function,
                                           callback.argument,
                                           0u,
                                           0u,
                                           0u,
                                           callback.gp,
                                           100000u);
                    }
                }
            }
            catch (...)
            {
                servicingGuestCallbacks = false;
                throw;
            }
            servicingGuestCallbacks = false;
        }

        // [legendia] A C++ event (a drive command finishing, a ROM service replying) at an IOP cycle.
        void scheduleNative(uint64_t delayCycles, std::function<void()> event)
        {
            nativeEvents.emplace(totalCycles + std::max<uint64_t>(delayCycles, 1u), std::move(event));
        }

        void serviceNativeEvents()
        {
            while (!nativeEvents.empty() && nativeEvents.begin()->first <= totalCycles)
            {
                std::function<void()> event = std::move(nativeEvents.begin()->second);
                nativeEvents.erase(nativeEvents.begin());
                event();
            }
        }

        // [legendia] With the services for everything the game asks of the IOP, time is only their events: no processor runs.
        void runServices(uint64_t target) noexcept
        {
            while (!nativeEvents.empty() && nativeEvents.begin()->first <= target)
            {
                totalCycles = std::max(totalCycles, nativeEvents.begin()->first);
                const auto event = nativeEvents.extract(nativeEvents.begin());
                event.mapped()();
                if (modulesRun)
                    return; // an event has loaded a module: the rest of the time is the processor's
            }
            totalCycles = target;
        }

        void runCycles(uint64_t cycles) noexcept
        {
            if (!modulesRun)
            {
                const uint64_t target = totalCycles + cycles;
                runServices(target);
                if (totalCycles >= target)
                    return;
                cycles = target - totalCycles;
            }
            try
            {
                const uint64_t target = totalCycles + cycles;
                while (totalCycles < target)
                {
                    advanceSpu2();
                    serviceNativeEvents();
                    servicePendingDmaInterrupts();
                    servicePendingGuestCallbacks();
                    {
                        const InterruptScope scope(interruptDepth);
                        timrman.serviceDue(totalCycles, *this);
                        kernel.serviceAlarms(totalCycles, *this);
                    }
                    IopThread *next = kernel.beginNextReady(totalCycles);
                    if (!next)
                    {
                        uint64_t nextWake = kernel.nextWakeCycle(target);
                        for (const auto &[irq, completionCycle] : pendingDmaInterrupts)
                            nextWake = std::min(nextWake, completionCycle);
                        if (!pendingGuestCallbacks.empty())
                            nextWake = std::min(nextWake, pendingGuestCallbacks.begin()->first);
                        if (!nativeEvents.empty())
                            nextWake = std::min(nextWake, nativeEvents.begin()->first);
                        nextWake = timrman.nextEventCycle(nextWake);
                        nextWake = kernel.nextAlarmCycle(nextWake);
                        // AutoDMA completions fall on SPU2 block boundaries; sleeping past them starves streams.
                        if (!soundServices)
                            nextWake = std::min(nextWake, spu2Cycle + static_cast<uint64_t>(memory.spu2FramesUntilBlock()) * IopSpu2::kCyclesPerSample);
                        totalCycles = std::max(totalCycles + 1u, std::min(target, nextWake));
                        if (g_iopTime) [[unlikely]]
                            ++timeIdleIters;
                        continue;
                    }
                    const uint64_t before = totalCycles;
                    uint64_t slice = std::min<uint64_t>(kDefaultSlice, target - totalCycles);
                    if (!nativeEvents.empty() && nativeEvents.begin()->first > totalCycles)
                        slice = std::min<uint64_t>(slice, nativeEvents.begin()->first - totalCycles);
                    if (g_iopTime) [[unlikely]]
                    {
                        ++timeBusyIters;
                        const uint64_t t0 = __rdtsc();
                        runCpu(next->cpu, static_cast<uint32_t>(std::max<uint64_t>(slice, 1u)));
                        timeCpuTicks += __rdtsc() - t0;
                    }
                    else
                        runCpu(next->cpu, static_cast<uint32_t>(std::max<uint64_t>(slice, 1u)));
                    kernel.endTimeslice(*next, kThreadReturnSentinel);
                    if (totalCycles == before)
                        ++totalCycles;
                }
            }
            catch (...)
            {
                // Runtime scheduling must never throw through EeScheduler::accountCycles().
            }
        }

        // RPC handlers run synchronously, outside any IOP thread, so a blocking wait cannot park them. The
        // real server thread would sleep while the rest of the IOP keeps running, so do exactly that here:
        // run other threads, timers and interrupts until the wait can be satisfied.
        void waitOutsideThread(std::string_view library, uint16_t ordinal, const CpuState &cpu)
        {
            constexpr uint64_t kSliceCycles = 2048u;
            constexpr uint64_t kGiveUpCycles = kIopClockHz; // a second of IOP time; then fall back to not blocking
            std::function<bool()> ready;
            uint64_t wakeCycle = 0u;
            if (iequals(library, "thevent") && ordinal == 10u) // WaitEventFlag
                ready = [&, id = static_cast<int>(cpu.gpr[4]), bits = cpu.gpr[5], mode = cpu.gpr[6]]()
                { return kernel.eventFlagReady(id, bits, mode); };
            else if (iequals(library, "thsemap") && ordinal == 8u) // WaitSema
                ready = [&, id = static_cast<int>(cpu.gpr[4])]()
                { return kernel.semaphoreReady(id); };
            else if ((iequals(library, "thbase") || iequals(library, "threadman")) && ordinal == 33u) // DelayThread
            {
                wakeCycle = totalCycles + (static_cast<uint64_t>(cpu.gpr[4]) * kIopClockHz + 999'999ull) / 1'000'000ull;
                ready = [&]()
                { return totalCycles >= wakeCycle; };
            }
            else
                return;

            // The waiting handler's instruction budget must not be spent by the code that runs meanwhile.
            const uint64_t instructionsBefore = totalInstructions;
            const uint64_t giveUp = totalCycles + kGiveUpCycles;
            while (!ready() && totalCycles < giveUp)
                runCycles(wakeCycle != 0u ? std::min(kSliceCycles, std::max<uint64_t>(wakeCycle - totalCycles, 1u)) : kSliceCycles);
            totalInstructions = instructionsBefore;
        }

        // The handler stands in for the server's own thread, which only gets the CPU once every ready
        // thread that outranks it has blocked. Running it at once lets a stop request tear down objects
        // a more urgent thread is still iterating (CRI's PSM thread then calls through a freed vtable).
        RpcResult handleRpc(const RpcRequest &request)
        {
            const int priority = rpc.serverPriority(request.sid);
            // The request arrives as a SIF interrupt, so a thread stopped inside CpuSuspendIntr also keeps the
            // server out until it re-enables interrupts, whatever its priority.
            const auto mustWait = [&]()
            { return kernel.hasCriticalSectionInProgress() || (priority >= 0 && kernel.hasReadyAtOrAbove(priority)); };
            constexpr uint64_t kSliceCycles = 2048u;
            const uint64_t giveUp = totalCycles + kIopClockHz; // a busy-looping thread must not hang the EE
            while (mustWait() && totalCycles < giveUp)
                runCycles(kSliceCycles);
            return rpc.handleRpc(request, *this);
        }

        // PS2X_IOP_TIME: TSC ticks in runCycles (SPU2 included) and in advanceSpu2, reported per host second.
        uint64_t timeTicks = 0u, spu2Ticks = 0u, timeTsc0 = 0u;
        uint64_t timeCalls = 0u, timeIdleIters = 0u, timeBusyIters = 0u, timeCpuTicks = 0u;
        std::chrono::steady_clock::time_point timeT0{};
        void reportTime()
        {
            const auto now = std::chrono::steady_clock::now();
            if (timeTsc0 == 0u)
            {
                timeTsc0 = __rdtsc();
                timeT0 = now;
                timeTicks = spu2Ticks = 0u;
                timeCalls = timeIdleIters = timeBusyIters = timeCpuTicks = 0u;
                return;
            }
            const double secs = std::chrono::duration<double>(now - timeT0).count();
            if (secs < 5.0)
                return;
            const double tscPerMs = static_cast<double>(__rdtsc() - timeTsc0) / (secs * 1000.0);
            std::fprintf(stderr, "[iop time] per host second: iop %.2f ms (cpu and runtime %.2f, spu2 %.2f) threads %.2f ms; "
                                 "calls %.0f, idle iterations %.0f, thread slices %.0f\n",
                         timeTicks / tscPerMs / secs, (timeTicks - spu2Ticks) / tscPerMs / secs, spu2Ticks / tscPerMs / secs,
                         timeCpuTicks / tscPerMs / secs, timeCalls / secs, timeIdleIters / secs, timeBusyIters / secs);
            timeTsc0 = __rdtsc();
            timeT0 = now;
            timeTicks = spu2Ticks = 0u;
            timeCalls = timeIdleIters = timeBusyIters = timeCpuTicks = 0u;
        }

        void advanceSpu2()
        {
            if (soundServices)
                return; // the sound engine's thread makes the sound
            if (g_iopTime) [[unlikely]]
            {
                const uint64_t t0 = __rdtsc();
                advanceSpu2Untimed();
                spu2Ticks += __rdtsc() - t0;
                return;
            }
            advanceSpu2Untimed();
        }

        void advanceSpu2Untimed()
        {
            constexpr size_t kFlushFrames = 512u;
            while (totalCycles - spu2Cycle >= IopSpu2::kCyclesPerSample)
            {
                const uint64_t due = (totalCycles - spu2Cycle) / IopSpu2::kCyclesPerSample;
                // Stop at each AutoDMA block so a completion IRQ can restart the stream before the next pull.
                const uint32_t frames = static_cast<uint32_t>(std::min<uint64_t>(due, memory.spu2FramesUntilBlock()));
                memory.mixSpu2(frames, spu2Output);
                spu2Cycle += static_cast<uint64_t>(frames) * IopSpu2::kCyclesPerSample;
                schedulePendingDma();
                servicePendingDmaInterrupts();
                // [legendia] Deferred frames count (IopSpu2::generate): the host gets the same blocks at the same time.
                if (spu2Output.size() + static_cast<size_t>(memory.spu2().pendingFrames()) * 2u >= kFlushFrames * 2u)
                {
                    memory.spu2().catchUp();
                    host.audioOutput(spu2Output.data(), spu2Output.size() / 2u);
                    spu2Output.clear();
                }
            }
        }

        // Disc modules are loaded from anonymous buffers; their export table names what they are.
        std::string exportedLibraryName(const Module &module) const
        {
            constexpr uint32_t kExportMagic = 0x41C00000u;
            for (uint32_t address = module.base; address + 20u <= module.base + module.size; address += 4u)
            {
                if (memory.read32(address) != kExportMagic)
                    continue;
                std::string name;
                for (uint32_t i = 0; i < 8u; ++i)
                {
                    const char c = static_cast<char>(memory.read8(address + 12u + i));
                    if (c == '\0')
                        break;
                    name.push_back(c);
                }
                return name;
            }
            return {};
        }

        // [legendia] End of the IRX's executable sections (relative to its base), from the ELF section headers.
        static uint32_t irxTextSize(std::span<const uint8_t> image)
        {
            auto rd16 = [&](size_t o) -> uint32_t { return o + 2u <= image.size() ? static_cast<uint32_t>(image[o] | (image[o + 1u] << 8u)) : 0u; };
            auto rd32 = [&](size_t o) -> uint32_t
            {
                uint32_t v = 0u;
                if (o + 4u <= image.size())
                    std::memcpy(&v, image.data() + o, 4u);
                return v;
            };
            const uint32_t shoff = rd32(0x20u), shentsize = rd16(0x2Eu), shnum = rd16(0x30u);
            uint32_t end = 0u;
            for (uint32_t i = 0; i < shnum && shentsize >= 40u; ++i)
            {
                const size_t sh = shoff + static_cast<size_t>(i) * shentsize;
                const uint32_t type = rd32(sh + 4u), flags = rd32(sh + 8u), addr = rd32(sh + 12u), size = rd32(sh + 20u);
                if (type == 1u && (flags & 4u) != 0u)
                    end = std::max(end, addr + size);
            }
            return (end + 3u) & ~3u;
        }

        // [legendia] Registers the module's recompiled code if this exact IRX file was translated (ps2xRecomp/src/iop_tool/iop_recomp.cpp
        // translates the files from the disc, valid at any base); PS2X_IOP_GEN=<dir> writes the loaded image (debug).
        void registerNativeModule(const std::string &path, std::span<const uint8_t> image, uint32_t base, uint32_t size, uint32_t entry)
        {
            const uint32_t textSize = std::min(irxTextSize(image), size);
            if (textSize == 0u || base + textSize > IopMemory::RamSize)
                return;
            std::vector<uint8_t> loadedImage(size);
            if (!memory.readRam(base, loadedImage.data(), size))
                return;
            uint64_t hash = 1469598103934665603ull;
            for (const uint8_t byte : image)
                hash = (hash ^ byte) * 1099511628211ull;
            std::string name = path;
            const size_t slash = name.find_last_of("/\\:");
            if (slash != std::string::npos)
                name = name.substr(slash + 1u);
            if (const size_t semi = name.find(';'); semi != std::string::npos)
                name = name.substr(0, semi);
            for (char &ch : name)
                if (!std::isalnum(static_cast<unsigned char>(ch)))
                    ch = '_';
            if (const char *dir = std::getenv("PS2X_IOP_GEN"); dir && dir[0])
            {
                std::ofstream(std::string(dir) + "/" + name + ".bin", std::ios::binary).write(reinterpret_cast<const char *>(loadedImage.data()), size);
                char meta[256];
                std::snprintf(meta, sizeof(meta), "%s %x %x %x %llx %x\n", name.c_str(), base, size, textSize,
                              static_cast<unsigned long long>(hash), entry);
                std::ofstream(std::string(dir) + "/" + name + ".meta") << meta;
            }
            const IopNativeModule *native = iopNativeFindModule(hash);
            std::ostringstream out;
            if (!native)
            {
                out << "[IOP] " << name << ": no recompiled code (file hash=" << std::hex << hash << "), interpreted";
                log(LogLevel::Info, out.str());
                return;
            }
            if (nativeBlocks.empty())
                nativeBlocks.assign(IopMemory::RamSize / 4u, nullptr);
            if (native->textSize != textSize)
            {
                out << "[IOP] " << name << ": recompiled code size differs (0x" << std::hex << native->textSize << " vs 0x" << textSize
                    << "), interpreted";
                log(LogLevel::Warning, out.str());
                return;
            }
            auto registered = std::make_unique<RegisteredBlock[]>(native->blockCount);
            for (uint32_t i = 0; i < native->blockCount; ++i)
            {
                const IopNativeBlock &block = native->blocks[i];
                RegisteredBlock &r = registered[i];
                r.block = &block;
                r.fn = block.fn;
                r.start = block.start;
                r.hazard = block.hazard;
                r.pend = block.pend;
                r.address = base + block.offset;
                r.base = base;
                r.guard = memory.read32(r.address);
                nativeBlocks[(r.address & IopMemory::PhysicalMask) >> 2u] = &r;
            }
            nativeModules.push_back(std::move(registered));
            out << "[IOP] " << name << ": " << native->blockCount << " recompiled entry points at base 0x" << std::hex << base;
            log(LogLevel::Info, out.str());
        }

        ModuleLoadResult loadImage(std::string path, std::span<const uint8_t> image, const void *arguments, uint32_t argumentSize)
        {
            modulesRun = true;
            ModuleLoadResult result{true, -1, -1};
            const IopImageLoadResult loaded = IopModuleLoader::load(image, memory);
            if (!loaded)
            {
                if (loaded.error == IopImageLoadError::InvalidElf)
                    log(LogLevel::Error, "[IOP] rejected invalid/non-MIPS IRX ELF");
                else if (loaded.error == IopImageLoadError::ArenaExhausted)
                    log(LogLevel::Error, "[IOP] module arena exhausted");
                return result;
            }
            if (!loaded.relocationsComplete)
                log(LogLevel::Warning, "[IOP] one or more IRX relocations were unsupported");
            imports.forgetDecodedStubs();
            registerNativeModule(path, image, loaded.base, loaded.size, loaded.entry);

            Module module;
            module.id = nextModuleId++;
            module.path = std::move(path);
            const size_t slash = module.path.find_last_of("/\\:");
            module.name = slash == std::string::npos ? module.path : module.path.substr(slash + 1u);
            module.base = loaded.base;
            module.size = loaded.size;
            module.entry = loaded.entry;
            module.gp = loaded.gp;
            module.reserved = loaded.reserved;

            // Module entries take (argc, argv); drivers such as CRI ADX read their configuration
            // ("spucore=1", thread priorities) from argv and silently fall back to defaults otherwise.
            const std::span<const uint8_t> rawArguments(static_cast<const uint8_t *>(arguments),
                                                        arguments ? argumentSize : 0u);
            uint32_t argc = 0u;
            const size_t argvBytes = IopModuleLoader::buildStartArguments(module.name, rawArguments, 0u, argc).size();
            uint32_t args = allocate(static_cast<uint32_t>(argvBytes), 16u);
            if (args)
            {
                const std::vector<uint8_t> argv = IopModuleLoader::buildStartArguments(module.name, rawArguments, args, argc);
                writeRam(args, argv.data(), argv.size());
            }
            else
            {
                argc = 0u;
            }
            const uint32_t startResult = callFunction(module.entry, argc, args, 0u, 0u, module.gp);
            if (args)
                freeAllocation(args);
            return finishModule(std::move(module), startResult, argc, rawArguments);
        }

        // [legendia] As loadImage, but the module's start function runs in its own IOP thread, as modload runs it in
        // the caller's (LOADFILE's RPC) thread, so its waits are real thread waits; `done` gets the result when it returns.
        void loadImageThreaded(std::string path, std::span<const uint8_t> image, const void *arguments, uint32_t argumentSize,
                               std::function<void(ModuleLoadResult)> done)
        {
            modulesRun = true;
            constexpr uint32_t kLoadfileThreadPriority = 16u; // an RPC server thread's priority (LOADFILE's)
            constexpr uint32_t kStartStackSize = 0x4000u;
            const IopImageLoadResult loaded = IopModuleLoader::load(image, memory);
            if (!loaded)
            {
                log(LogLevel::Error, "[IOP] rejected IRX image (invalid ELF or arena exhausted)");
                done({true, -1, -1});
                return;
            }
            if (!loaded.relocationsComplete)
                log(LogLevel::Warning, "[IOP] one or more IRX relocations were unsupported");
            imports.forgetDecodedStubs();
            registerNativeModule(path, image, loaded.base, loaded.size, loaded.entry);
            auto module = std::make_shared<Module>();
            module->id = nextModuleId++;
            module->path = std::move(path);
            const size_t slash = module->path.find_last_of("/\\:");
            module->name = slash == std::string::npos ? module->path : module->path.substr(slash + 1u);
            module->base = loaded.base;
            module->size = loaded.size;
            module->entry = loaded.entry;
            module->gp = loaded.gp;
            module->reserved = loaded.reserved;
            auto rawArguments = std::make_shared<std::vector<uint8_t>>(static_cast<const uint8_t *>(arguments),
                                                                        static_cast<const uint8_t *>(arguments) + (arguments ? argumentSize : 0u));
            uint32_t argc = 0u;
            const size_t argvBytes = IopModuleLoader::buildStartArguments(module->name, *rawArguments, 0u, argc).size();
            const uint32_t args = allocate(static_cast<uint32_t>(argvBytes), 16u);
            if (args)
            {
                const std::vector<uint8_t> argv = IopModuleLoader::buildStartArguments(module->name, *rawArguments, args, argc);
                writeRam(args, argv.data(), argv.size());
            }
            else
                argc = 0u;
            const int thread = kernel.startServiceThread(module->entry, module->gp, kLoadfileThreadPriority, kStartStackSize, argc, args,
                                                         kThreadReturnSentinel, [this, module, args, argc, rawArguments, done](uint32_t startResult)
            {
                if (args)
                    freeAllocation(args);
                done(finishModule(std::move(*module), startResult, argc, *rawArguments));
            });
            if (thread < 0)
            {
                if (args)
                    freeAllocation(args);
                done({true, -1, -1});
            }
        }

        ModuleLoadResult finishModule(Module module, uint32_t startResult, uint32_t argc, std::span<const uint8_t> rawArguments)
        {
            ModuleLoadResult result{true, -1, -1};
            module.resident = startResult == 0u || startResult == 2u;
            result.moduleId = module.id;
            result.startResult = static_cast<int32_t>(startResult);
            modules[module.id] = std::move(module);

            std::ostringstream out;
            out << "[IOP] loaded IRX id=" << result.moduleId
                << " entry=0x" << std::hex << modules[result.moduleId].entry
                << " base=0x" << modules[result.moduleId].base
                << " start=" << std::dec << result.startResult;
            if (const std::string library = exportedLibraryName(modules[result.moduleId]); !library.empty())
                out << " exports=" << library;
            if (argc > 1u)
            {
                out << " args=\"";
                for (const uint8_t c : rawArguments)
                    out << (c == 0u ? ' ' : static_cast<char>(c));
                out << '"';
            }
            log(LogLevel::Info, out.str());
            return result;
        }

        ModuleLoadResult loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
        {
            std::vector<uint8_t> image;
            if (!IopModuleLoader::readWholeHostFile(host, path, image))
            {
                log(LogLevel::Warning, std::string("[IOP] failed to open IRX '") + std::string(path) + "'");
                return {true, -1, -1};
            }
            return loadImage(std::string(path), image, arguments, argumentSize);
        }

        ModuleLoadResult loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
        {
            std::vector<uint8_t> image;
            // sceSifLoadModuleBuffer takes an IOP address the EE filled with sceSifSetDma;
            // EE memory remains a fallback for hosts that stage the image there.
            if (!IopModuleLoader::readElfFromIopRam(memory, guestAddress, image) &&
                !IopModuleLoader::readElfFromGuest(host, guestAddress, image))
            {
                std::ostringstream out;
                out << "[IOP] no ELF image at buffer 0x" << std::hex << guestAddress << " in IOP or EE memory";
                log(LogLevel::Warning, out.str());
                return {true, -1, -1};
            }
            std::ostringstream tag;
            tag << "buffer@0x" << std::hex << guestAddress;
            return loadImage(tag.str(), image, arguments, argumentSize);
        }

        bool stopModule(int32_t moduleId, int32_t *result)
        {
            auto it = modules.find(moduleId);
            if (it == modules.end())
                return false;
            // A removable IRX normally exposes a stop entry through module metadata. We do not guess it; terminate owned execution and release the image cleanly.
            kernel.terminateThreadsInRange(it->second.base, it->second.size);
            rpc.removeServersInRange(it->second.base, it->second.size);
            imports.eraseRange(it->second.base, it->second.size);
            if (it->second.reserved)
                (void)memory.freeAllocation(it->second.base);
            modules.erase(it);
            kernel.cleanupDeadThreads();
            if (result)
                *result = 0;
            return true;
        }

        IopHost &host;
        IopMemory memory;
        IopSysmem sysmem;
        IopKernel kernel;
        IopCdvd cdvd;
        IopVblank vblank;
        IopRpcBridge rpc;
        IopRomServices romServices{rpc, cdvd, memory}; // [legendia] cdvdfsv and FILEIO
        IopSysclib sysclib;
        IopStdio stdio;
        IopHeaplib heaplib;
        IopIntrman intrman;
        IopDmacman dmacman;
        IopTimrman timrman;
        IopIoman ioman;
        IopCpuCore cpuCore;
        IopImportRegistry imports;
        IopLoadcore loadcore;
        // [legendia] What the C++ services use of all this.
        ServiceContext services{memory, rpc, host, [this](uint64_t delay, std::function<void()> event) { scheduleNative(delay, std::move(event)); },
                                [this]() { return totalCycles; }, [this](const std::string &message) { log(LogLevel::Warning, message); }};
        std::map<int, Module> modules;
        std::map<int, uint64_t> pendingDmaInterrupts;
        // Never later than the earliest entry above, so the per-instruction check can skip the map walk.
        uint64_t earliestDmaInterrupt = UINT64_MAX;
        std::multimap<uint64_t, ScheduledGuestCallback> pendingGuestCallbacks;
        std::multimap<uint64_t, std::function<void()>> nativeEvents;
        std::unordered_set<uint32_t> refusedLogged;
        uint32_t interruptDepth = 0u; // [legendia] > 0 while interrupt-context guest code runs
        uint32_t nextModuleId = 1;
        uint64_t totalCycles = 0;
        uint64_t spu2Cycle = 0;
        std::vector<int16_t> spu2Output;
        uint64_t totalInstructions = 0;
        uint64_t eeCycleCarry = 0;
        uint64_t grantedCycles = 0; // [legendia] IOP time the EE has handed over (sum of runEeCycles / 8)
        CpuState *activeCpu = nullptr;
        std::string lastError;
        bool servicingDmaInterrupts = false;
        bool servicingGuestCallbacks = false;

        // [legendia] Statically recompiled IOP code (core/iop_native.h).
        std::vector<std::unique_ptr<RegisteredBlock[]>> nativeModules;
        std::vector<const RegisteredBlock *> nativeBlocks; // by (physical address / 4), RAM only
        uint64_t stepLimit = 0;                           // totalInstructions the running slice may reach
        struct
        {
            uint64_t nativeInstructions = 0, interpretedInstructions = 0, blocks = 0, verified = 0, mismatches = 0;
            uint64_t reportAt = 0;
            // Runtime entries that ran something, and why the run ended: budget/DMA, an import stub next, other.
            uint64_t entries = 0, endBudget = 0, endImport = 0, endOther = 0;
            std::unordered_map<uint32_t, uint64_t> endPc;
        } nativeStats;
        std::vector<IopMemory::StoreLogEntry> nativeLogA, nativeLogB;
        uint32_t callDepth = 0u;
        GuestCallback secrMcCommandHandler;
        GuestCallback secrMcDevIdHandler;
        GuestCallback checkKelfPathCallback;
        // [legendia] The game's sound as PC code (src/sound), in place of its three sound modules and the SPU2. Last: its
        // thread must be gone before the rest.
        std::unique_ptr<sound::SoundServices> soundServices;
        // [legendia] The controller and the memory card, in place of the game's six modules for them.
        std::unique_ptr<input::PadService> padService;
        std::unique_ptr<storage::CardService> cardService;
        // A module of the game is loaded, so the modelled processor and its kernel run. With all the services it never is.
        bool modulesRun = false;
    };

    IopEmulator::IopEmulator(IopHost &host)
        : m_impl(std::make_unique<Impl>(host))
    {
    }

    IopEmulator::~IopEmulator() = default;

    void IopEmulator::reset()
    {
        m_impl->reset();
    }

    ModuleLoadResult IopEmulator::loadModule(std::string_view path, const void *arguments, uint32_t argumentSize)
    {
        return m_impl->loadModule(path, arguments, argumentSize);
    }

    ModuleLoadResult IopEmulator::loadModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
    {
        return m_impl->loadModuleBuffer(guestAddress, arguments, argumentSize);
    }

    bool IopEmulator::stopModule(int32_t moduleId, int32_t *result)
    {
        return m_impl->stopModule(moduleId, result);
    }

    int32_t IopEmulator::findModuleByAddress(uint32_t address) const noexcept
    {
        const uint32_t phys = address & 0x1FFFFFFFu;
        for (const auto &[id, module] : m_impl->modules)
        {
            if (phys >= module.base && phys - module.base < module.size)
                return id;
        }
        return -1;
    }

    void IopEmulator::runEeCycles(uint64_t eeCycles) noexcept
    {
        const uint64_t total = m_impl->eeCycleCarry + eeCycles;
        const uint64_t iopCycles = total / 8u;
        m_impl->eeCycleCarry = total % 8u;
        m_impl->grantedCycles += iopCycles;
        // [legendia] The IOP runs up to the time the EE has handed over. Time it ran beyond that (in synchronous RPCs
        // and waits outside a thread, see takeRunAheadEeCycles) is not run again.
        if (m_impl->totalCycles < m_impl->grantedCycles)
        {
            if (g_iopTime) [[unlikely]]
            {
                const uint64_t t0 = __rdtsc();
                m_impl->runCycles(m_impl->grantedCycles - m_impl->totalCycles);
                m_impl->timeTicks += __rdtsc() - t0;
                ++m_impl->timeCalls;
                m_impl->reportTime();
                return;
            }
            m_impl->runCycles(m_impl->grantedCycles - m_impl->totalCycles);
        }
    }

    bool IopEmulator::sifBusy() const noexcept
    {
        return m_impl->rpc.sifBusy();
    }

    bool IopEmulator::takeResetRequest() noexcept
    {
        return m_impl->rpc.takeResetRequest();
    }

    uint64_t IopEmulator::takeRunAheadEeCycles() noexcept
    {
        // [legendia] Synchronous RPCs and waits outside a thread (handleRpc, waitOutsideThread) run the IOP while the
        // EE's clock stands still. On the hardware the EE waits for the reply meanwhile, so its time passes too: the
        // caller advances the EE clock by what is returned here, and both clocks stay together. Before, the IOP clock
        // (which also clocks SPU2's 48 kHz) drifted 1-6% ahead of the game's time: ~50-51 k samples/s at full speed,
        // dropped by the host audio ring as crackle. (Making the IOP skip that time later instead starved IOP threads
        // for up to 100 ms after an RPC; the game then read an empty memory card as corrupt.) Run-ahead beyond 100 ms
        // comes from waits that gave up after 1 s of IOP time (boot); that excess is written off, not charged.
        constexpr uint64_t kMaxAheadCycles = kIopClockHz / 10u;
        static uint64_t s_writtenOff = 0;
        if (m_impl->totalCycles <= m_impl->grantedCycles)
            return 0u;
        uint64_t ahead = m_impl->totalCycles - m_impl->grantedCycles;
        if (ahead > kMaxAheadCycles)
        {
            s_writtenOff += ahead - kMaxAheadCycles;
            std::fprintf(stderr, "[iop time] a synchronous IOP wait ran %.1f ms; %.1f ms written off (total %.1f ms)\n",
                         1000.0 * ahead / kIopClockHz, 1000.0 * (ahead - kMaxAheadCycles) / kIopClockHz,
                         1000.0 * s_writtenOff / kIopClockHz);
            ahead = kMaxAheadCycles;
        }
        m_impl->grantedCycles = m_impl->totalCycles;
        return ahead * 8u;
    }

    RpcResult IopEmulator::handleRpc(const RpcRequest &request)
    {
        return m_impl->handleRpc(request);
    }

    bool IopEmulator::hasRpcServer(uint32_t sid) const noexcept
    {
        return m_impl->rpc.hasServer(sid);
    }

    void IopEmulator::onSifTransfer(const SifTransfer &transfer)
    {
        m_impl->rpc.onSifTransfer(transfer);
    }

    uint32_t IopEmulator::allocateMemory(uint32_t size, uint32_t alignment)
    {
        return m_impl->memory.allocate(size, alignment);
    }

    bool IopEmulator::freeMemory(uint32_t address)
    {
        return m_impl->memory.freeAllocation(address);
    }

    bool IopEmulator::readMemory(uint32_t address, void *destination, size_t size) const
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.readRam(address, destination, size);
    }

    bool IopEmulator::writeMemory(uint32_t address, const void *source, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.writeRam(address, source, size);
    }

    bool IopEmulator::zeroMemory(uint32_t address, size_t size)
    {
        return isMemoryRange(address, size) &&
               m_impl->memory.zeroRam(address, size);
    }

    bool IopEmulator::isMemoryRange(uint32_t address, size_t size) const
    {
        const bool physicalSegment = address < IopMemory::RamSize;
        const bool cachedSegment = address >= 0x80000000u && address < 0x80200000u;
        const bool uncachedSegment = address >= 0xA0000000u && address < 0xA0200000u;
        if (!physicalSegment && !cachedSegment && !uncachedSegment)
            return false;
        const uint32_t physical = IopMemory::physicalAddress(address);
        return physical <= IopMemory::RamSize && size <= IopMemory::RamSize - physical;
    }

    uint64_t IopEmulator::cycles() const noexcept
    {
        return m_impl->totalCycles;
    }

    uint64_t IopEmulator::instructions() const noexcept
    {
        return m_impl->totalInstructions;
    }

    uint32_t IopEmulator::loadedModuleCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->modules.size());
    }

    uint32_t IopEmulator::threadCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->kernel.threadCount());
    }

    uint32_t IopEmulator::rpcServerCount() const noexcept
    {
        return static_cast<uint32_t>(m_impl->rpc.serverCount());
    }

}
