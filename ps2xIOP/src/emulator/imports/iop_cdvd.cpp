#include <cstdio>
#include <cstdlib>
#include "iop_cdvd.h"
#include "../iop_emulator_const.h"

#include "../core/iop_cpu.h"
#include "../core/iop_kernel.h"
#include "../core/iop_memory.h"
#include "ps2x/iop/iop_host.h"
#include "ps2x/iop/host_clock.h"
#include "ps2x/iop/ps2_path.h"

#include <algorithm>
#include <ctime>
#include <atomic>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kSectorSize = 2048u;
        constexpr uint32_t kPrimaryVolumeDescriptorLsn = 16u;
        constexpr uint32_t kVolumeDescriptorTerminatorLsn = 17u;
        constexpr uint32_t kFirstDirectoryLsn = 20u;
        constexpr uint32_t kCdvdErrorNone = 0u;
        constexpr uint32_t kCdvdErrorRead = 0x30u;
        constexpr uint32_t kCdvdTypePs2Dvd = 0x14u;
        constexpr uint32_t kCdvdReadyComplete = 2u;
        constexpr uint32_t kCdvdStatusPause = 0x0Au;
        constexpr uint32_t kCdvdInitExit = 5u;
        constexpr uint32_t kCdvdCallbackRead = 1u;
        constexpr uint32_t kCdvdCallbackSeek = 4u;
        constexpr uint32_t kCdvdInterruptReadyBits = 0x29u;
        constexpr uint32_t kEventFlagMulti = 2u;
        constexpr uint32_t kCdvdStreamTimeout = 5000u;
        constexpr uint32_t kCdvdSyncTimeout = 15000u;
        constexpr uint32_t kCdvdmanVersion = 0x0226u;
        constexpr uint32_t kCdvdStatusRead = 0x06u;
        constexpr uint32_t kCdvdStatusSeek = 0x12u;
        constexpr uint32_t kCdvdNotReady = 6u;
        constexpr uint32_t kCdvdErrorAbort = 0x01u;

        // [legendia] DVD drive timing, PCSX2's model (pcsx2/CDVD/CDVD.cpp; runs/cdvd_timing_pcsx2.md). IOP cycles.
        constexpr double kPsxClock = static_cast<double>(kIopClockHz); // 36.864 MHz
        constexpr uint64_t kFullSeekCycles = 3'686'400u;               // 100 ms
        constexpr uint64_t kFastSeekCycles = 1'105'920u;               // 30 ms
        constexpr uint32_t kFullSeekSectors = 14764u;                  // DVD distance for a full seek
        constexpr uint32_t kFastSeekSectors = 16u;                     // below this the drive reads on
        constexpr uint64_t kSpinUpCycles = static_cast<uint64_t>(kIopClockHz / 3u);
        constexpr uint64_t kSectorDmaCycles = (2064u / 4u) * 12u;      // 6192: a 2064-byte block to IOP RAM
        constexpr double kDvdSectors = 2298496.0;                      // CAV position scale (single layer)
        constexpr uint32_t kReadAheadSectors = 16u;
        constexpr uint8_t kSpindleCav = 0x80u;

        uint32_t alignSectors(uint64_t bytes)
        {
            return static_cast<uint32_t>((bytes + kSectorSize - 1u) / kSectorSize);
        }

        void writeLe16(uint8_t *destination, uint16_t value)
        {
            destination[0] = static_cast<uint8_t>(value);
            destination[1] = static_cast<uint8_t>(value >> 8u);
        }

        void writeBe16(uint8_t *destination, uint16_t value)
        {
            destination[0] = static_cast<uint8_t>(value >> 8u);
            destination[1] = static_cast<uint8_t>(value);
        }

        void writeLe32(uint8_t *destination, uint32_t value)
        {
            for (uint32_t i = 0u; i < 4u; ++i)
                destination[i] = static_cast<uint8_t>(value >> (i * 8u));
        }

        void writeBe32(uint8_t *destination, uint32_t value)
        {
            for (uint32_t i = 0u; i < 4u; ++i)
                destination[i] = static_cast<uint8_t>(value >> ((3u - i) * 8u));
        }

        void writeBoth16(uint8_t *destination, uint16_t value)
        {
            writeLe16(destination, value);
            writeBe16(destination + 2u, value);
        }

        void writeBoth32(uint8_t *destination, uint32_t value)
        {
            writeLe32(destination, value);
            writeBe32(destination + 4u, value);
        }

        std::string isoName(const std::filesystem::path &path, bool directory)
        {
            std::string name = path.filename().string();
            for (char &character : name)
            {
                const unsigned char byte = static_cast<unsigned char>(character);
                character = byte < 0x80u ? static_cast<char>(std::toupper(byte)) : '_';
            }
            if (name.size() > 200u)
                name.resize(200u);
            if (!directory && name.find(';') == std::string::npos)
                name += ";1";
            return name;
        }

        size_t directoryRecordSize(size_t identifierSize)
        {
            const size_t unpadded = 33u + identifierSize;
            return unpadded + (unpadded & 1u);
        }

        uint32_t directoryBytesFor(const std::vector<size_t> &identifierSizes)
        {
            uint64_t cursor = 0u;
            for (const size_t identifierSize : identifierSizes)
            {
                const uint64_t recordSize = directoryRecordSize(identifierSize);
                const uint64_t sectorOffset = cursor % kSectorSize;
                if (sectorOffset + recordSize > kSectorSize)
                    cursor += kSectorSize - sectorOffset;
                cursor += recordSize;
            }
            return static_cast<uint32_t>(std::max<uint64_t>(kSectorSize, alignSectors(cursor) * kSectorSize));
        }

        std::string normalizedIsoComponent(std::string_view value)
        {
            std::string result(value);
            const size_t semicolon = result.rfind(';');
            if (semicolon != std::string::npos && semicolon + 1u < result.size() &&
                std::all_of(result.begin() + static_cast<std::ptrdiff_t>(semicolon + 1u), result.end(),
                            [](unsigned char ch)
                            { return std::isdigit(ch) != 0; }))
            {
                result.resize(semicolon);
            }
            std::transform(result.begin(), result.end(), result.begin(),
                           [](unsigned char ch)
                           { return static_cast<char>(std::toupper(ch)); });
            return result;
        }

        size_t writeDirectoryRecord(uint8_t *destination,
                                    uint32_t lsn,
                                    uint32_t size,
                                    bool directory,
                                    const uint8_t *identifier,
                                    size_t identifierSize)
        {
            const size_t recordSize = directoryRecordSize(identifierSize);
            std::memset(destination, 0, recordSize);
            destination[0] = static_cast<uint8_t>(recordSize);
            writeBoth32(destination + 2u, lsn);
            writeBoth32(destination + 10u, size);
            destination[25] = directory ? 2u : 0u;
            writeBoth16(destination + 28u, 1u);
            destination[32] = static_cast<uint8_t>(identifierSize);
            std::memcpy(destination + 33u, identifier, identifierSize);
            return recordSize;
        }
    }

    class IopCdvd::Impl
    {
    public:
        struct Callback
        {
            uint32_t address = 0u;
            uint32_t gp = 0u;
        };

        struct IsoNode
        {
            std::filesystem::path hostPath;
            std::string identifier;
            size_t parent = 0u;
            bool directory = false;
            uint32_t lsn = 0u;
            uint32_t size = 0u;
            uint32_t sectors = 0u;
            uint64_t handle = 0u;
            std::vector<size_t> children;
            bool fixedLsn = false; // [legendia] placed at its real sector by DISC_LAYOUT.txt
        };

        // [legendia] DISC_LAYOUT.txt (written by ps2_iso_extract, ps2xRecomp/src/iso_tool) next to the extracted game: where each file and directory
        // lies on the real disc. Keys are the paths relative to the CD root, upper case, with '/'.
        struct LayoutEntry
        {
            uint32_t lsn = 0u;
            uint32_t size = 0u;
            bool directory = false;
        };
        struct DiscLayout
        {
            uint32_t volume = 0u;
            std::unordered_map<std::string, LayoutEntry> entries;
        };

        static std::string layoutKey(std::string text)
        {
            for (char &c : text)
            {
                if (c == '\\')
                    c = '/';
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
            return text;
        }

        static bool loadDiscLayout(const std::filesystem::path &root, DiscLayout &layout)
        {
            std::ifstream in(root / "DISC_LAYOUT.txt");
            if (!in)
                return false;
            std::string line;
            while (std::getline(in, line))
            {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty() || line[0] == '#')
                    continue;
                std::istringstream fields(line);
                if (line.rfind("volume ", 0) == 0)
                {
                    std::string word;
                    fields >> word >> layout.volume;
                    continue;
                }
                LayoutEntry entry;
                std::string kind;
                fields >> entry.lsn >> entry.size >> kind;
                if (!fields || (kind != "d" && kind != "f"))
                    return false;
                std::string path;
                std::getline(fields, path);
                const size_t first = path.find_first_not_of(' ');
                path = first == std::string::npos ? std::string() : path.substr(first);
                entry.directory = kind == "d";
                layout.entries[layoutKey(path)] = entry;
            }
            return layout.volume != 0u && layout.entries.count(std::string()) != 0u;
        }

        // Puts the nodes at their real sectors; nodes the disc does not have (e.g. the memory card folders next to the
        // game) leave the disc. Returns false, changing nothing, when the layout does not fit the folder.
        bool applyDiscLayout(const std::filesystem::path &root, const DiscLayout &layout)
        {
            std::vector<const LayoutEntry *> placed(nodes.size(), nullptr);
            for (size_t index = 0u; index < nodes.size(); ++index)
            {
                const std::string key = index == 0u ? std::string() : layoutKey(nodes[index].hostPath.lexically_relative(root).generic_string());
                const auto found = layout.entries.find(key);
                if (found == layout.entries.end() || found->second.directory != nodes[index].directory)
                    continue;
                if (index != 0u && !placed[nodes[index].parent])
                    continue;
                const LayoutEntry &entry = found->second;
                if (nodes[index].directory)
                {
                    // The generated directory records must fit in the real extent (each of this disc's directories is
                    // one sector).
                    const uint32_t realSectors = std::max<uint32_t>(alignSectors(entry.size), 1u);
                    if (nodes[index].sectors > realSectors)
                        return false;
                }
                else if (nodes[index].size != entry.size)
                    return false;
                placed[index] = &entry;
            }
            size_t placedCount = 0u;
            for (const LayoutEntry *entry : placed)
                placedCount += entry ? 1u : 0u;
            if (placedCount != layout.entries.size())
                return false;

            for (size_t index = 0u; index < nodes.size(); ++index)
            {
                IsoNode &node = nodes[index];
                std::vector<size_t> kept;
                for (const size_t child : node.children)
                {
                    if (placed[child])
                        kept.push_back(child);
                }
                node.children = std::move(kept);
                if (placed[index])
                {
                    node.lsn = placed[index]->lsn;
                    node.fixedLsn = true;
                    if (!node.directory)
                        node.sectors = alignSectors(node.size);
                }
                else
                {
                    node.lsn = 0u;
                    node.sectors = 0u;
                    node.size = 0u;
                }
            }
            volumeSectors = layout.volume;
            return true;
        }

        Impl(IopHost &hostRef, IopMemory &memoryRef, IopKernel &kernelRef)
            : host(hostRef), memory(memoryRef), kernel(kernelRef)
        {
        }

        ~Impl()
        {
            closeFiles();
        }

        void reset()
        {
            closeFiles();
            callback = {};
            initialized = false;
            mediaMode = 0u;
            currentLsn = 0u;
            lastError = kCdvdErrorNone;
            streamFlag = 0u;
            lastReadTimeout = 0u;
            interruptEventFlagId = 0;
            virtualIsoBuilt = false;
            virtualIsoValid = false;
            completionCallback.reset();
            nodes.clear();
            metadataSectors.clear();
            imageHandle = 0u;
            drive = Drive{};
            queued.clear();
            syncWaiters.clear();
            ++driveGeneration; // completions scheduled before the reboot are dropped
            searchVolumeRead = false;
            searchLastDirLsn = 0u;
            lastFoundNode = nullptr;
        }

        // ---------------- [legendia] the DVD drive ----------------
        struct Drive
        {
            uint32_t position = 0u;     // next sector under the head
            bool spinning = true;       // the BIOS has read the disc by the time anything runs
            uint8_t spindle = 3u;       // CLV, 4x (cdvdReset: SpindlCtrl 0, Speed 4)
            bool busy = false;
            uint8_t status = kCdvdStatusPause;
            uint64_t idleSince = 0u;    // read-ahead fills from `position` while idle
            uint32_t buffered = 0u;     // sectors already buffered at idleSince
            std::function<void()> abort;
        };

        static double speedOf(uint8_t spindle)
        {
            switch (spindle & 7u)
            {
            case 1u: return 1.0;
            case 2u: return 2.0;
            default: return 4.0;
            }
        }

        static double readCycles(uint8_t spindle, uint32_t lsn)
        {
            const double speed = speedOf(spindle);
            if ((spindle & kSpindleCav) != 0u)
                return kPsxClock / (675.0 * speed * (0.4 + 0.6 * std::min(1.0, lsn / kDvdSectors)));
            return kPsxClock / (675.0 * std::min(speed, 1.6));
        }

        static double rotationCycles(uint8_t spindle, uint32_t lsn)
        {
            const double speed = speedOf(spindle);
            double rps = 0.0;
            if ((spindle & kSpindleCav) != 0u)
                rps = 1515.0 * speed / 60.0;
            else
                rps = 1515.0 * std::min(speed, 1.6) * ((1.0 - std::min(1.0, lsn / kDvdSectors) * 0.6) + 0.4) / 60.0;
            return kPsxClock / rps;
        }

        // cdvdman_speedctl for DVD media (PS2SDK's cdvdman, "based on the module from SCE SDK 3.1.0";
        // runs/cdvdman_ps2sdk.md). Nominal is 0x83 on mechacon 1.7+ drives.
        static uint8_t spindleParam(uint8_t spindlctrl)
        {
            switch (spindlctrl)
            {
            case 0u: return 0x02u;  // SCECdSpinMax / Stm
            case 2u: return 0x01u;  // X1
            case 3u: return 0x02u;  // X2
            case 4u: return 0x02u;  // X4
            case 5u: return 0x03u;  // X12
            case 10u: return 0x40u; // Nm2
            case 20u: return 0x03u; // Mx
            default: return 0x83u;  // Nom, 1p6 and others
            }
        }

        // sceCdRMode.spindlctrl to the drive's spindle byte; 0 bits 0-5 mean "max speed" (3 = 4x).
        static uint8_t spindleFor(uint8_t spindlctrl)
        {
            uint8_t param = spindleParam(spindlctrl);
            if ((param & 0x3Fu) == 0u)
                param = static_cast<uint8_t>((param & kSpindleCav) | 3u);
            return param;
        }

        // Cycles from the command until the last of `sectors` sectors at `lsn` is in IOP memory; moves the head.
        // [legendia] legendia.ini [loading] fast = 1 (PS2X_CD_FAST): no spin-up, seek or rotation, and no media read
        // time; each sector still takes its transfer to IOP RAM, so a read is never instant (games may assume that).
        static bool fastLoading()
        {
            static const bool s_fast = std::getenv("PS2X_CD_FAST") != nullptr;
            return s_fast;
        }

        uint64_t accessCycles(uint32_t lsn, uint32_t sectors, uint8_t spindle, uint64_t start)
        {
            if (fastLoading())
            {
                drive.spinning = true;
                drive.spindle = spindle;
                drive.position = lsn + sectors;
                drive.buffered = 0u;
                return static_cast<uint64_t>(std::max<uint32_t>(sectors, 1u)) * kSectorDmaCycles;
            }
            const uint8_t old = drive.spindle;
            const bool toClv = drive.spinning && (old & kSpindleCav) != 0u && (spindle & kSpindleCav) == 0u;
            uint64_t cycles = drive.spinning ? 0u : kSpinUpCycles;
            drive.spinning = true;
            drive.spindle = spindle;
            const double readTime = readCycles(spindle, lsn);
            const double rotation = rotationCycles(spindle, lsn);
            if (toClv)
            {
                const double oldRpm = kPsxClock / rotationCycles(old, lsn) * 60.0;
                const double newRpm = kPsxClock / rotation * 60.0;
                cycles += static_cast<uint64_t>((kPsxClock / 1000.0) * 0.054950495049505 * std::fabs(newRpm - oldRpm));
            }

            // Sectors the read-ahead buffer holds at `position` now (it fills one per read time while idle).
            uint32_t buffered = 0u;
            if (!toClv && start >= drive.idleSince)
                buffered = static_cast<uint32_t>(std::min<double>(kReadAheadSectors,
                                                                  drive.buffered + (start - drive.idleSince) / readTime));
            const uint32_t distance = lsn > drive.position ? lsn - drive.position : drive.position - lsn;
            uint32_t inBuffer = 0u;
            if (distance >= kFullSeekSectors || distance >= kFastSeekSectors)
            {
                // After a seek the first sector counts as buffered when it ends (PCSX2).
                cycles += distance >= kFullSeekSectors ? kFullSeekCycles : kFastSeekCycles;
                cycles += kSectorDmaCycles;
            }
            else if (lsn >= drive.position && lsn - drive.position < buffered)
            {
                inBuffer = buffered - (lsn - drive.position);
                cycles += kSectorDmaCycles;
            }
            else
                cycles += static_cast<uint64_t>(rotation / 2.0 + readTime) + kSectorDmaCycles;
            // The rest stream in one per read time; buffered ones only cost their DMA.
            for (uint32_t i = 1u; i < sectors; ++i)
                cycles += i < inBuffer ? kSectorDmaCycles : static_cast<uint64_t>(readTime);
            drive.position = lsn + sectors;
            drive.buffered = 0u;
            return cycles;
        }

        uint64_t seekCycles(uint32_t lsn)
        {
            if (fastLoading())
            {
                drive.spinning = true;
                drive.position = lsn;
                drive.buffered = 0u;
                return kSectorDmaCycles;
            }
            uint64_t cycles = drive.spinning ? 0u : kSpinUpCycles;
            drive.spinning = true;
            const uint32_t distance = lsn > drive.position ? lsn - drive.position : drive.position - lsn;
            if (distance >= kFullSeekSectors)
                cycles += kFullSeekCycles;
            else if (distance >= kFastSeekSectors)
                cycles += kFastSeekCycles;
            else
                cycles += static_cast<uint64_t>(rotationCycles(drive.spindle, lsn) / 2.0);
            drive.position = lsn;
            drive.buffered = 0u;
            return cycles;
        }

        // Runs a timed command: the drive is busy until `cycles` from now, then `finish` runs and waiters wake.
        void startCommand(uint64_t cycles, uint8_t status, std::function<void(bool aborted)> finish)
        {
            drive.busy = true;
            drive.status = status;
            const uint64_t generation = driveGeneration;
            auto done = std::make_shared<bool>(false);
            auto complete = [this, generation, done, finish](bool aborted)
            {
                if (*done || generation != driveGeneration)
                    return;
                *done = true;
                drive.busy = false;
                drive.status = kCdvdStatusPause;
                drive.idleSince = schedulerNow ? schedulerNow() : 0u;
                drive.abort = nullptr;
                lastError = aborted ? kCdvdErrorAbort : lastError;
                finish(aborted);
                signalCommandComplete();
                for (const int id : syncWaiters)
                    kernel.endDelay(id, drive.idleSince);
                syncWaiters.clear();
                while (!drive.busy && !queued.empty())
                {
                    std::function<void()> next = std::move(queued.front());
                    queued.pop_front();
                    next();
                }
            };
            drive.abort = [complete]() { complete(true); };
            if (schedule)
                schedule(cycles, [complete]() { complete(false); });
            else
                complete(false);
        }

        void queueOrRun(std::function<void()> command)
        {
            if (drive.busy)
                queued.push_back(std::move(command));
            else
                command();
        }

        void scheduleCallback(uint32_t reason)
        {
            if (callback.address != 0u && guestCallback)
                guestCallback(callback.address, callback.gp, reason);
        }

        // Blocks the calling IOP thread until the drive is idle (cdvdman's sceCdSync(0) / blocking DiskReady).
        void waitIdle(IopCpuState &cpu)
        {
            const int id = kernel.currentThreadId();
            if (!drive.busy || id == 0)
                return;
            syncWaiters.push_back(id);
            kernel.delayCurrentUntil(std::numeric_limits<uint64_t>::max(), cpu);
        }

    public:
        void setScheduler(IopCdvd::Scheduler scheduleFn, std::function<uint64_t()> nowFn,
                          std::function<void(uint32_t, uint32_t, uint32_t)> guestCallbackFn)
        {
            schedule = std::move(scheduleFn);
            schedulerNow = std::move(nowFn);
            guestCallback = std::move(guestCallbackFn);
        }

        void driveRead(uint32_t lsn, uint32_t sectors, uint8_t spindlctrl, std::function<void(bool, std::vector<uint8_t>)> done)
        {
            queueOrRun([this, lsn, sectors, spindlctrl, done]()
            {
                auto data = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(sectors) * kSectorSize);
                const bool ok = readSource(lsn, sectors, data->data());
                logRead(lsn, sectors, 0u, ok);
                const uint64_t cycles = accessCycles(lsn, sectors, spindleFor(spindlctrl), schedulerNow ? schedulerNow() : 0u);
                logTiming(spindlctrl, cycles);
                lastError = ok ? kCdvdErrorNone : kCdvdErrorRead;
                startCommand(cycles, kCdvdStatusRead, [data, ok, done](bool aborted)
                             { done(ok && !aborted, std::move(*data)); });
            });
        }

        void driveSeek(uint32_t lsn, std::function<void()> done)
        {
            queueOrRun([this, lsn, done]()
            {
                lastError = kCdvdErrorNone;
                startCommand(seekCycles(lsn), kCdvdStatusSeek, [done](bool) { done(); });
            });
        }

        void driveBreak()
        {
            if (drive.busy && drive.abort)
                drive.abort();
        }

        bool driveBusy() const noexcept { return drive.busy; }
        uint32_t driveStatus() const noexcept { return drive.status; }
        void driveWhenIdle(std::function<void()> fn) { queueOrRun(std::move(fn)); }
        uint32_t driveLastError() const noexcept { return lastError; }

        void driveSearch(std::string path, std::function<void(bool, std::array<uint8_t, 0x24>)> done)
        {
            auto cdl = std::make_shared<std::array<uint8_t, 0x24>>();
            const bool found = findFile(path, *cdl);
            // The directory that holds the file (the root when it is not found).
            uint32_t dirLsn = 0u, dirSectors = 1u;
            if (const IsoNode *node = lastFoundNode; found && node != nullptr && node->parent < nodes.size())
            {
                dirLsn = nodes[node->parent].lsn;
                dirSectors = std::max<uint32_t>(1u, alignSectors(nodes[node->parent].size));
            }
            else if (!nodes.empty())
            {
                dirLsn = nodes[0].lsn;
                dirSectors = std::max<uint32_t>(1u, alignSectors(nodes[0].size));
            }
            auto reads = std::make_shared<std::vector<std::pair<uint32_t, uint32_t>>>();
            if (!searchVolumeRead)
            {
                reads->push_back({kPrimaryVolumeDescriptorLsn, 1u});
                searchVolumeRead = true;
            }
            if (dirLsn != 0u && dirLsn != searchLastDirLsn)
            {
                reads->push_back({dirLsn, dirSectors});
                searchLastDirLsn = dirLsn;
            }
            auto step = std::make_shared<std::function<void(size_t)>>();
            *step = [this, reads, step, cdl, found, done](size_t i)
            {
                if (i >= reads->size())
                {
                    done(found, *cdl);
                    return;
                }
                const auto [lsn, sectors] = (*reads)[i];
                driveRead(lsn, sectors, 1u, [step, i](bool, std::vector<uint8_t>) { (*step)(i + 1u); });
            };
            (*step)(0u);
        }

        bool findFile(std::string_view path, std::array<uint8_t, 0x24> &cdlFile)
        {
            std::string guestPath(path);
            if (guestPath.find(':') == std::string::npos)
                guestPath = "cdrom0:" + guestPath;
            IsoNode *node = findVirtualIsoNode(guestPath);
            lastFoundNode = node;
            if (!node)
                return false;
            cdlFile.fill(0u);
            writeLe32(cdlFile.data(), node->lsn);
            writeLe32(cdlFile.data() + 4u, node->size);
            const std::string leaf = normalizedIsoComponent(node->identifier);
            std::memcpy(cdlFile.data() + 8u, leaf.data(), std::min<size_t>(16u, leaf.size()));
            cdlFile[0x20u] = node->directory ? 2u : 0u;
            return true;
        }
    public:

        bool dispatchImport(uint16_t ordinal, IopCpuState &cpu)
        {
            const uint32_t a0 = cpu.gpr[4];
            const uint32_t a1 = cpu.gpr[5];
            const uint32_t a2 = cpu.gpr[6];

            switch (ordinal)
            {
            case 4: // sceCdInit
                initialized = a0 != kCdvdInitExit;
                if (initialized)
                {
                    callback = {};
                    completionCallback.reset();
                }
                lastError = kCdvdErrorNone;
                cpu.gpr[2] = 1u;
                return true;

            case 5: // sceCdStandby: the head goes to sector 0, the disc keeps spinning
                if (drive.busy)
                {
                    cpu.gpr[2] = 0u;
                    return true;
                }
                lastError = kCdvdErrorNone;
                startCommand(seekCycles(0u), kCdvdStatusSeek, [](bool) {});
                cpu.gpr[2] = 1u;
                return true;

            case 6: // sceCdRead(lsn, sectors, buffer, mode): a new N-command is refused while one runs
            {
                if (drive.busy)
                {
                    cpu.gpr[2] = 0u;
                    return true;
                }
                const uint32_t mode = cpu.gpr[7];
                const uint8_t spindlctrl = mode != 0u ? memory.read8(mode + 1u) : 0u;
                auto data = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(a1) * kSectorSize);
                const uint64_t byteCount = static_cast<uint64_t>(a1) * kSectorSize;
                bool ok = byteCount <= IopMemory::RamSize && memory.ownsRamRange(a2, static_cast<size_t>(byteCount)) &&
                          readSource(a0, a1, data->data());
                logRead(a0, a1, a2, ok);
                lastError = ok ? kCdvdErrorNone : kCdvdErrorRead;
                const uint64_t cycles = accessCycles(a0, a1, spindleFor(spindlctrl), schedulerNow ? schedulerNow() : 0u);
                const uint32_t destination = a2;
                startCommand(cycles, kCdvdStatusRead, [this, data, ok, destination](bool aborted)
                {
                    if (ok && !aborted)
                        (void)memory.writeRam(destination, data->data(), data->size());
                    scheduleCallback(kCdvdCallbackRead);
                });
                cpu.gpr[2] = 1u;
                return true;
            }

            case 7: // sceCdSeek
                if (drive.busy)
                {
                    cpu.gpr[2] = 0u;
                    return true;
                }
                currentLsn = a0;
                lastError = kCdvdErrorNone;
                startCommand(seekCycles(a0), kCdvdStatusSeek, [this](bool) { scheduleCallback(kCdvdCallbackSeek); });
                cpu.gpr[2] = 1u;
                return true;

            case 8: // sceCdGetError
                cpu.gpr[2] = lastError;
                return true;

            case 10: // sceCdSearchFile
                cpu.gpr[2] = searchFile(a0, a1) ? 1u : 0u;
                return true;

            case 11: // sceCdSync(mode): 0 waits for the drive, 1 polls (1 = still busy)
                if ((a0 & 1u) != 0u)
                {
                    cpu.gpr[2] = drive.busy ? 1u : 0u;
                    return true;
                }
                cpu.gpr[2] = 0u;
                waitIdle(cpu);
                return true;

            case 12: // sceCdGetDiskType
                cpu.gpr[2] = kCdvdTypePs2Dvd;
                return true;

            case 13: // sceCdDiskReady(mode): 0 waits until the drive takes commands, 1 asks
                if (a0 != 0u)
                {
                    cpu.gpr[2] = drive.busy ? kCdvdNotReady : kCdvdReadyComplete;
                    return true;
                }
                cpu.gpr[2] = kCdvdReadyComplete;
                waitIdle(cpu);
                return true;

            case 24: // sceCdReadClock
                cpu.gpr[2] = readClock(a0) ? 1u : 0u;
                return true;

            case 28: // sceCdStatus
                cpu.gpr[2] = drive.status;
                return true;

            case 37: // sceCdCallback
            {
                const uint32_t previous = callback.address;
                callback = {a0, cpu.gpr[28]};
                cpu.gpr[2] = previous;
                return true;
            }

            case 50: // sceCdSC
            {
                const int32_t code = static_cast<int32_t>(a0);
                switch (code)
                {
                case -23: // Translate a logical sector for a dual-layer disc.
                    // The host image exposes one continuous LSN space, so no layer offset is required.
                    cpu.gpr[2] = a1 != 0u ? memory.read32(a1) : 0u;
                    return true;
                case -18:
                    lastReadTimeout = a1 != 0u ? memory.read32(a1) : 0u;
                    cpu.gpr[2] = 0u;
                    return true;
                case -17:
                    cpu.gpr[2] = kCdvdStreamTimeout;
                    return true;
                case -15:
                    cpu.gpr[2] = kCdvdSyncTimeout;
                    return true;
                case -11:
                    cpu.gpr[2] = static_cast<uint32_t>(ensureInterruptEventFlag());
                    return true;
                case -9:
                    cpu.gpr[2] = kCdvdmanVersion;
                    return true;
                case -2:
                    lastError = a1 != 0u ? memory.read8(a1) : kCdvdErrorNone;
                    cpu.gpr[2] = lastError;
                    return true;
                case -1:
                case 0:
                case 1:
                case 2:
                    if (a1 != 0u)
                        memory.write32(a1, lastError & 0xFFu);
                    if (code != -1)
                        streamFlag = static_cast<uint32_t>(code);
                    cpu.gpr[2] = streamFlag;
                    return true;
                default:
                    // sceCdSC is intentionally extensible; unsupported controls are no-ops in cdvdman.
                    cpu.gpr[2] = 0u;
                    return true;
                }
            }

            case 75: // sceCdMmode
                mediaMode = a0;
                cpu.gpr[2] = 1u;
                return true;

            default:
                return false;
            }
        }

        std::optional<CompletionCallback> takeCompletionCallback() noexcept
        {
            std::optional<CompletionCallback> result = completionCallback;
            completionCallback.reset();
            return result;
        }

    private:
        // sceCdCLOCK: status, then BCD second, minute, hour, a pad byte, day, month and two-digit year. Memory
        // card drivers stamp saved files with it, so an unanswered call leaves garbage dates on the card.
        bool readClock(uint32_t address)
        {
            const std::time_t now = ps2x::iop::guestNow(); // [legendia] emulated RTC (host_clock.h)
            std::tm local{};
#ifdef _WIN32
            localtime_s(&local, &now);
#else
            localtime_r(&now, &local);
#endif
            const auto bcd = [](int value)
            { return static_cast<uint8_t>(((value / 10) << 4) | (value % 10)); };
            const uint8_t clock[8] = {
                0u,
                bcd(local.tm_sec),
                bcd(local.tm_min),
                bcd(local.tm_hour),
                0u,
                bcd(local.tm_mday),
                bcd(local.tm_mon + 1),
                bcd((local.tm_year + 1900) % 100),
            };
            return address != 0u && memory.writeRam(address, clock, sizeof(clock));
        }

        int ensureInterruptEventFlag()
        {
            if (interruptEventFlagId == 0)
            {
                interruptEventFlagId = kernel.createInternalEventFlag(
                    kEventFlagMulti, 0u, kCdvdInterruptReadyBits);
            }
            return interruptEventFlagId;
        }

        void signalCommandComplete()
        {
            if (interruptEventFlagId != 0)
                (void)kernel.setInternalEventFlag(interruptEventFlagId, kCdvdInterruptReadyBits);
        }

        void closeFiles()
        {
            if (imageHandle != 0u)
                host.closeHostFile(imageHandle);
            imageHandle = 0u;
            for (IsoNode &node : nodes)
            {
                if (node.handle != 0u)
                    host.closeHostFile(node.handle);
                node.handle = 0u;
            }
        }

        bool addDirectory(size_t parent, const std::filesystem::path &path)
        {
            std::error_code error;
            std::vector<std::filesystem::directory_entry> entries;
            for (
                std::filesystem::directory_iterator iterator(path, std::filesystem::directory_options::skip_permission_denied, error),
                end;
                !error && iterator != end;
                iterator.increment(error))
            {
                const std::filesystem::directory_entry &entry = *iterator;
                if (entry.is_symlink(error))
                {
                    error.clear();
                    continue;
                }
                error.clear();
                if (entry.is_directory(error) || entry.is_regular_file(error))
                    entries.push_back(entry);
                error.clear();
            }

            std::sort(entries.begin(), entries.end(),
                      [](const auto &lhs, const auto &rhs)
                      {
                          return isoName(lhs.path(), lhs.is_directory()) < isoName(rhs.path(), rhs.is_directory());
                      });

            for (const auto &entry : entries)
            {
                error.clear();
                const bool directory = entry.is_directory(error);
                if (error)
                    continue;
                IsoNode node;
                node.hostPath = entry.path();
                node.identifier = isoName(entry.path(), directory);
                node.parent = parent;
                node.directory = directory;
                if (!directory)
                {
                    const uint64_t fileSize = entry.file_size(error);
                    if (error)
                        continue;
                    node.size = static_cast<uint32_t>(std::min<uint64_t>(fileSize, std::numeric_limits<uint32_t>::max()));
                }
                const size_t index = nodes.size();
                nodes.push_back(std::move(node));
                nodes[parent].children.push_back(index);
                if (directory && !addDirectory(index, entry.path()))
                    return false;
            }
            return true;
        }

        bool buildVirtualIso()
        {
            if (virtualIsoBuilt)
                return virtualIsoValid;
            virtualIsoBuilt = true;

            const std::string rootValue = host.hostPath(HostPathKind::CdRoot);
            if (rootValue.empty())
                return false;
            const std::filesystem::path rootPath(rootValue);
            std::error_code error;
            if (!std::filesystem::is_directory(rootPath, error) || error)
                return false;

            nodes.clear();
            IsoNode root;
            root.hostPath = rootPath;
            root.identifier.clear();
            root.parent = 0u;
            root.directory = true;
            nodes.push_back(std::move(root));
            if (!addDirectory(0u, rootPath))
                return false;

            for (IsoNode &node : nodes)
            {
                if (!node.directory)
                    continue;
                std::vector<size_t> identifierSizes = {1u, 1u};
                identifierSizes.reserve(node.children.size() + 2u);
                for (const size_t child : node.children)
                    identifierSizes.push_back(nodes[child].identifier.size());
                node.size = directoryBytesFor(identifierSizes);
                node.sectors = node.size / kSectorSize;
            }

            // [legendia] With DISC_LAYOUT.txt the files and directories lie where they lie on the real disc, so seek
            // distances, read-ahead hits and the CAV read speed (which depends on the position) match it; the data still
            // comes from the folder. Without it (or when it does not fit), they are packed from sector 20 as before.
            DiscLayout layout;
            bool laidOut = false;
            if (loadDiscLayout(rootPath, layout))
            {
                // The directory sizes above count the memory card folders; recount once those have left the disc.
                std::vector<IsoNode> before = nodes;
                laidOut = applyDiscLayout(rootPath, layout);
                if (laidOut)
                {
                    for (IsoNode &node : nodes)
                    {
                        if (!node.directory || !node.fixedLsn)
                            continue;
                        std::vector<size_t> identifierSizes = {1u, 1u};
                        for (const size_t child : node.children)
                            identifierSizes.push_back(nodes[child].identifier.size());
                        node.size = directoryBytesFor(identifierSizes);
                        node.sectors = node.size / kSectorSize;
                    }
                }
                else
                {
                    nodes = std::move(before);
                    std::fprintf(stderr, "[CDVD] DISC_LAYOUT.txt does not match the game folder; files packed from sector 20\n");
                }
            }
            if (!laidOut)
            {
                uint32_t cursor = kFirstDirectoryLsn;
                for (IsoNode &node : nodes)
                {
                    if (!node.directory)
                        continue;
                    node.lsn = cursor;
                    cursor += node.sectors;
                }
                for (IsoNode &node : nodes)
                {
                    if (node.directory)
                        continue;
                    node.lsn = cursor;
                    node.sectors = alignSectors(node.size);
                    cursor += node.sectors;
                }
                volumeSectors = std::max<uint32_t>(cursor, 32u);
            }

            std::array<uint8_t, kSectorSize> primary{};
            primary[0] = 1u;
            std::memcpy(primary.data() + 1u, "CD001", 5u);
            primary[6] = 1u;
            std::memset(primary.data() + 8u, ' ', 32u);
            std::memcpy(primary.data() + 8u, "PS2XRECOMP", 10u);
            std::memset(primary.data() + 40u, ' ', 32u);
            std::memcpy(primary.data() + 40u, "PS2X VIRTUAL DISC", 17u);
            writeBoth32(primary.data() + 80u, volumeSectors);
            writeBoth16(primary.data() + 120u, 1u);
            writeBoth16(primary.data() + 124u, 1u);
            writeBoth16(primary.data() + 128u, static_cast<uint16_t>(kSectorSize));
            const uint8_t rootIdentifier = 0u;
            (void)writeDirectoryRecord(primary.data() + 156u, nodes[0].lsn, nodes[0].size, true, &rootIdentifier, 1u);
            primary[881] = 1u;
            metadataSectors[kPrimaryVolumeDescriptorLsn] = primary;

            std::array<uint8_t, kSectorSize> terminator{};
            terminator[0] = 255u;
            std::memcpy(terminator.data() + 1u, "CD001", 5u);
            terminator[6] = 1u;
            metadataSectors[kVolumeDescriptorTerminatorLsn] = terminator;

            for (size_t nodeIndex = 0u; nodeIndex < nodes.size(); ++nodeIndex)
            {
                const IsoNode &node = nodes[nodeIndex];
                if (!node.directory || node.sectors == 0u)
                    continue;
                std::vector<uint8_t> bytes(node.size, 0u);
                size_t offset = 0u;
                const auto appendRecord = [&](const IsoNode &entry, const uint8_t *identifier, size_t identifierSize)
                {
                    const size_t recordSize = directoryRecordSize(identifierSize);
                    const size_t sectorOffset = offset % kSectorSize;
                    if (sectorOffset + recordSize > kSectorSize)
                        offset += kSectorSize - sectorOffset;
                    offset += writeDirectoryRecord(bytes.data() + offset,
                                                   entry.lsn,
                                                   entry.size,
                                                   entry.directory,
                                                   identifier,
                                                   identifierSize);
                };
                const uint8_t selfIdentifier = 0u;
                const uint8_t parentIdentifier = 1u;
                appendRecord(node, &selfIdentifier, 1u);
                appendRecord(nodes[node.parent], &parentIdentifier, 1u);
                for (const size_t childIndex : node.children)
                {
                    const IsoNode &child = nodes[childIndex];
                    appendRecord(child, reinterpret_cast<const uint8_t *>(child.identifier.data()), child.identifier.size());
                }
                for (uint32_t sector = 0u; sector < node.sectors; ++sector)
                {
                    std::array<uint8_t, kSectorSize> contents{};
                    std::memcpy(contents.data(), bytes.data() + sector * kSectorSize, kSectorSize);
                    metadataSectors[node.lsn + sector] = contents;
                }
            }

            virtualIsoValid = true;
            return true;
        }

        IsoNode *findVirtualIsoNode(std::string_view guestPath)
        {
            if (!buildVirtualIso())
                return nullptr;

            const ParsedPs2Path parsed = parsePs2Path(guestPath);
            if (!parsed || parsed.device != Ps2PathDevice::Cdrom)
                return nullptr;

            size_t current = 0u;
            size_t begin = 0u;
            while (begin <= parsed.path.size())
            {
                const size_t end = parsed.path.find('/', begin);
                const size_t length = (end == std::string::npos) ? parsed.path.size() - begin : end - begin;
                const std::string_view component(parsed.path.data() + begin, length);
                begin = (end == std::string::npos) ? parsed.path.size() + 1u : end + 1u;

                if (component.empty() || component == ".")
                    continue;
                if (component == "..")
                    return nullptr;

                const std::string wanted = normalizedIsoComponent(component);
                const auto child = std::find_if(nodes[current].children.begin(), nodes[current].children.end(),
                                                [&](size_t childIndex)
                                                {
                                                    return normalizedIsoComponent(nodes[childIndex].identifier) == wanted;
                                                });
                if (child == nodes[current].children.end())
                    return nullptr;
                current = *child;
            }
            return &nodes[current];
        }

        bool searchFile(uint32_t resultAddress, uint32_t nameAddress)
        {
            if (resultAddress == 0u || nameAddress == 0u)
                return false;

            const std::string guestPath = memory.readString(nameAddress, 1024u);
            IsoNode *node = findVirtualIsoNode(guestPath);
            if (!node)
                return false;

            // sceCdlFILE: lsn, size, name[16], date/flags[8].
            std::array<uint8_t, 32u> result{};
            writeLe32(result.data(), node->lsn);
            writeLe32(result.data() + 4u, node->size);
            const std::string leaf = normalizedIsoComponent(node->identifier);
            std::memcpy(result.data() + 8u, leaf.data(), std::min<size_t>(16u, leaf.size()));
            result[24u] = node->directory ? 2u : 0u;
            return memory.writeRam(resultAddress, result.data(), result.size());
        }

        IsoNode *fileForSector(uint32_t lsn)
        {
            for (IsoNode &node : nodes)
            {
                if (!node.directory && lsn >= node.lsn && lsn < node.lsn + node.sectors)
                    return &node;
            }
            return nullptr;
        }

        bool readVirtualSector(uint32_t lsn, uint8_t *destination)
        {
            const auto metadata = metadataSectors.find(lsn);
            if (metadata != metadataSectors.end())
            {
                std::memcpy(destination, metadata->second.data(), kSectorSize);
                return true;
            }

            IsoNode *node = fileForSector(lsn);
            if (!node)
            {
                std::memset(destination, 0, kSectorSize);
                return lsn < volumeSectors;
            }
            if (node->handle == 0u)
                node->handle = host.openHostFile(node->hostPath.string());
            if (node->handle == 0u)
                return false;

            std::memset(destination, 0, kSectorSize);
            const uint64_t offset = static_cast<uint64_t>(lsn - node->lsn) * kSectorSize;
            const size_t wanted = static_cast<size_t>(std::min<uint64_t>(kSectorSize, static_cast<uint64_t>(node->size) - offset));
            size_t bytesRead = 0u;
            return host.readHostFile(node->handle, offset, destination, wanted, bytesRead) && bytesRead == wanted;
        }

        // [legendia] Sector data from the disc image or the extracted folder (the timing is the drive's).
        bool readSource(uint32_t lsn, uint32_t sectors, uint8_t *out)
        {
            if (sectors == 0u)
                return true;
            const size_t byteCount = static_cast<size_t>(sectors) * kSectorSize;
            const std::string imagePath = host.hostPath(HostPathKind::CdImage);
            if (!imagePath.empty())
            {
                if (imageHandle == 0u)
                    imageHandle = host.openHostFile(imagePath);
                size_t bytesRead = 0u;
                if (imageHandle != 0u &&
                    host.readHostFile(imageHandle, static_cast<uint64_t>(lsn) * kSectorSize, out, byteCount, bytesRead) &&
                    bytesRead == byteCount)
                    return true;
            }
            if (!buildVirtualIso())
                return false;
            for (uint32_t sector = 0u; sector < sectors; ++sector)
                if (!readVirtualSector(lsn + sector, out + static_cast<size_t>(sector) * kSectorSize))
                    return false;
            return true;
        }

        // PS2X_CD_LOG: the drive time of a read and when it starts (IOP cycles; 36,864,000 per second).
        void logTiming(uint8_t spindlctrl, uint64_t cycles)
        {
            static const bool s_cdLog = std::getenv("PS2X_CD_LOG") != nullptr;
            if (s_cdLog)
                std::fprintf(stderr, "[iop:cdtime] now=%llu spindle=0x%02x cycles=%llu (%.1f ms)\n",
                             static_cast<unsigned long long>(schedulerNow ? schedulerNow() : 0u), spindlctrl,
                             static_cast<unsigned long long>(cycles), static_cast<double>(cycles) / 36864.0);
        }

        void logRead(uint32_t lsn, uint32_t sectors, uint32_t destination, bool ok)
        {
            ps2x::iop::discReadHook(lsn, sectors); // [legendia] (host_clock.h)
            // [legendia] PS2X_CD_LOG=1 logs every drive read with the file it falls in.
            static const bool s_cdLog = std::getenv("PS2X_CD_LOG") != nullptr;
            if (!s_cdLog)
                return;
            const IsoNode *node = host.hostPath(HostPathKind::CdImage).empty() ? fileForSector(lsn) : nullptr;
            std::fprintf(stderr, "[iop:cdread] lsn=0x%x sectors=%u dst=0x%x ok=%d file=%s+0x%x\n", lsn, sectors, destination,
                         ok ? 1 : 0, node ? node->identifier.c_str() : "?", node ? lsn - node->lsn : 0u);
        }

        IopHost &host;
        IopMemory &memory;
        IopKernel &kernel;
        Callback callback;
        std::optional<CompletionCallback> completionCallback;
        bool initialized = false;
        uint32_t mediaMode = 0u;
        uint32_t currentLsn = 0u;
        uint32_t lastError = kCdvdErrorNone;
        uint32_t streamFlag = 0u;
        uint32_t lastReadTimeout = 0u;
        int interruptEventFlagId = 0;
        uint64_t imageHandle = 0u;
        bool virtualIsoBuilt = false;
        bool virtualIsoValid = false;
        uint32_t volumeSectors = 0u;
        Drive drive;
        std::deque<std::function<void()>> queued;
        std::vector<int> syncWaiters;
        uint64_t driveGeneration = 0u;
        bool searchVolumeRead = false;
        uint32_t searchLastDirLsn = 0u;
        const IsoNode *lastFoundNode = nullptr;
        IopCdvd::Scheduler schedule;
        std::function<uint64_t()> schedulerNow;
        std::function<void(uint32_t, uint32_t, uint32_t)> guestCallback;
        std::vector<IsoNode> nodes;
        std::unordered_map<uint32_t, std::array<uint8_t, kSectorSize>> metadataSectors;
    };

    IopCdvd::IopCdvd(IopHost &host, IopMemory &memory, IopKernel &kernel)
        : m_impl(std::make_unique<Impl>(host, memory, kernel))
    {
    }

    IopCdvd::~IopCdvd() = default;

    void IopCdvd::reset() noexcept
    {
        m_impl->reset();
    }

    bool IopCdvd::dispatchImport(uint16_t ordinal, IopCpuState &cpu)
    {
        return m_impl->dispatchImport(ordinal, cpu);
    }

    std::optional<IopCdvd::CompletionCallback> IopCdvd::takeCompletionCallback() noexcept
    {
        return m_impl->takeCompletionCallback();
    }

    void IopCdvd::setScheduler(Scheduler schedule, std::function<uint64_t()> now,
                               std::function<void(uint32_t, uint32_t, uint32_t)> guestCallback)
    {
        m_impl->setScheduler(std::move(schedule), std::move(now), std::move(guestCallback));
    }

    void IopCdvd::driveRead(uint32_t lsn, uint32_t sectors, uint8_t spindlctrl,
                            std::function<void(bool, std::vector<uint8_t>)> done)
    {
        m_impl->driveRead(lsn, sectors, spindlctrl, std::move(done));
    }

    void IopCdvd::driveSeek(uint32_t lsn, std::function<void()> done)
    {
        m_impl->driveSeek(lsn, std::move(done));
    }

    void IopCdvd::driveBreak()
    {
        m_impl->driveBreak();
    }

    bool IopCdvd::driveBusy() const noexcept
    {
        return m_impl->driveBusy();
    }

    uint32_t IopCdvd::driveStatus() const noexcept
    {
        return m_impl->driveStatus();
    }

    void IopCdvd::driveWhenIdle(std::function<void()> fn)
    {
        m_impl->driveWhenIdle(std::move(fn));
    }

    uint32_t IopCdvd::lastError() const noexcept
    {
        return m_impl->driveLastError();
    }

    bool IopCdvd::findFile(std::string_view path, std::array<uint8_t, 0x24> &cdlFile) const
    {
        return m_impl->findFile(path, cdlFile);
    }

    void IopCdvd::driveSearch(std::string path, std::function<void(bool, std::array<uint8_t, 0x24>)> done)
    {
        m_impl->driveSearch(std::move(path), std::move(done));
    }
}

namespace ps2x::iop
{
    namespace
    {
        std::atomic<GuestClockFn> g_guestClock{nullptr};
        std::atomic<DiscReadFn> g_discRead{nullptr};
    }
    void setGuestClock(GuestClockFn fn) noexcept { g_guestClock.store(fn, std::memory_order_release); }
    void setDiscReadHook(DiscReadFn fn) noexcept { g_discRead.store(fn, std::memory_order_release); }
    void discReadHook(unsigned lsn, unsigned sectors) noexcept
    {
        if (const DiscReadFn fn = g_discRead.load(std::memory_order_acquire))
            fn(lsn, sectors);
    }
    std::time_t guestNow() noexcept
    {
        const GuestClockFn fn = g_guestClock.load(std::memory_order_acquire);
        return fn ? fn() : std::time(nullptr);
    }
}
