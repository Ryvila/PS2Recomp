#include "iop_rom_services.h"

#include "iop_rpc.h"
#include "../core/iop_memory.h"
#include "../imports/iop_cdvd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace ps2x::iop::detail
{
    namespace
    {
        // cdvdfsv's servers (SCE SDK 3.1 numbering, as the game's libcdvd binds them).
        constexpr uint32_t kSidCdInit = 0x80000592u;
        constexpr uint32_t kSidCdScmd = 0x80000593u;
        constexpr uint32_t kSidCdNcmd = 0x80000595u;
        constexpr uint32_t kSidCdSearchFile = 0x80000597u;
        constexpr uint32_t kSidCdDiskReadyOld = 0x8000059Au;
        constexpr uint32_t kSidCdDiskReady = 0x8000059Cu;
        constexpr uint32_t kSidFileio = 0x80000001u;
        constexpr uint32_t kSidIopHeap = 0x80000003u;
        constexpr uint32_t kSidLoadfile = 0x80000006u;

        constexpr uint32_t kCdvdfsvVersion = 0x0226u;
        constexpr uint32_t kCdvdmanVersion = 0x0226u;
        constexpr uint32_t kDiskTypePs2Dvd = 0x14u;
        constexpr uint32_t kCdComplete = 2u;
        constexpr uint32_t kCdNotReady = 6u;
        constexpr uint32_t kSectorSize = 2048u;

        constexpr uint32_t kFileioCmdReply = 0x80000011u;
        constexpr uint32_t kFileioVersion = 0x30303033u; // "3000": the SDK 3.0 fileio checks it on every sceOpen
        constexpr uint8_t kCdromSpindleNominal = 1u;     // cdvdman's cdrom0: device reads at SCECdSpinNom

        // The fake BIOS's ROM version, the same string the EE's rom0: device gives (ps2xRuntime ps2_rom_device.cpp).
        constexpr std::string_view kRomVersion = "0200AC20040614";

        std::vector<uint8_t> words(std::initializer_list<uint32_t> values)
        {
            std::vector<uint8_t> out;
            for (const uint32_t v : values)
                for (int i = 0; i < 4; ++i)
                    out.push_back(static_cast<uint8_t>(v >> (8 * i)));
            return out;
        }

        bool log()
        {
            static const bool s_on = std::getenv("PS2X_SIF_LOG") != nullptr || std::getenv("PS2X_CD_LOG") != nullptr;
            return s_on;
        }
    }

    IopRomServices::IopRomServices(IopRpcBridge &rpc, IopCdvd &cdvd, IopMemory &memory) noexcept
        : m_rpc(rpc), m_cdvd(cdvd), m_memory(memory)
    {
    }

    void IopRomServices::reset()
    {
        m_fileioReplyBuffer = 0u;
        m_files.clear();
        m_nextFd = 3;
    }

    void IopRomServices::install()
    {
        using Request = IopRpcBridge::NativeRequest;

        // sceCdInit: cdvdman's init, then {1, cdvdfsv version, cdvdman version, debug flag}.
        m_rpc.addNativeServer(kSidCdInit, 0x10u, [this](const Request &r)
                              { m_rpc.completeNative(r.token, words({1u, kCdvdfsvVersion, kCdvdmanVersion, 0u})); });

        // S-commands: answered at once from cdvdman's state.
        m_rpc.addNativeServer(kSidCdScmd, 0x40u, [this](const Request &r)
        {
            uint32_t result = 0u;
            switch (r.fno)
            {
            case 0x03u: result = kDiskTypePs2Dvd; break;       // sceCdGetDiskType
            case 0x04u: result = m_cdvd.lastError(); break;    // sceCdGetError
            case 0x0Cu: result = m_cdvd.driveStatus(); break;  // sceCdStatus
            case 0x16u: m_cdvd.driveBreak(); result = 1u; break; // sceCdBreak
            case 0x22u: result = 1u; break;                     // sceCdMmode
            default:
                if (log())
                    std::fprintf(stderr, "[cdvdfsv] unhandled scmd fno=0x%x\n", r.fno);
                break;
            }
            m_rpc.completeNative(r.token, words({result}));
        });

        // N-commands: the drive's commands, answered when the drive has finished them.
        m_rpc.addNativeServer(kSidCdNcmd, 0x40u, [this](const Request &r)
        {
            const uint32_t send = r.send;
            const uint32_t token = r.token;
            switch (r.fno)
            {
            case 0x01u: // sceCdRead {lsn, sectors, ee buffer, mode[4], rdata, read position}
            {
                const uint32_t lsn = m_memory.read32(send);
                const uint32_t sectors = m_memory.read32(send + 4u);
                const uint32_t buffer = m_memory.read32(send + 8u);
                const uint8_t spindlctrl = m_memory.read8(send + 0xDu);
                const uint8_t pattern = m_memory.read8(send + 0xEu);
                const uint32_t rdata = m_memory.read32(send + 0x10u);
                const uint32_t position = m_memory.read32(send + 0x14u);
                if (log())
                    std::fprintf(stderr, "[cdvdfsv] read lsn=0x%x sectors=%u ee=0x%x spindl=%u pattern=%u\n", lsn, sectors, buffer,
                                 spindlctrl, pattern);
                // DVD reads are 2048-byte sectors whatever the pattern asks (cdvdfsv forces it).
                m_cdvd.driveRead(lsn, sectors, spindlctrl, [this, token, buffer, rdata, position, sectors](bool ok, std::vector<uint8_t> data)
                {
                    const uint32_t bytes = ok ? sectors * kSectorSize : 0u;
                    if (ok)
                        m_rpc.sendEeData(buffer, std::move(data)); // the whole range: no head/tail split needed
                    // The unaligned head/tail record: both lengths 0, so the EE end function copies nothing.
                    if (rdata != 0u)
                        m_rpc.sendEeData(rdata, words({0u, 0u, 0u, 0u}));
                    if (position != 0u)
                        m_rpc.sendEeData(position, words({bytes}));
                    m_rpc.completeNative(token, words({bytes}));
                });
                return;
            }
            case 0x05u: // sceCdSeek {lsn}
                m_cdvd.driveSeek(m_memory.read32(send), [this, token]() { m_rpc.completeNative(token, words({1u})); });
                return;
            case 0x0Eu: // sceCdNcmdDiskReady
                m_rpc.completeNative(token, words({m_cdvd.driveBusy() ? kCdNotReady : kCdComplete}));
                return;
            default:
                if (log())
                    std::fprintf(stderr, "[cdvdfsv] unhandled ncmd fno=0x%x\n", r.fno);
                m_rpc.completeNative(token, words({0u}));
                return;
            }
        });

        // sceCdLayerSearchFile {sceCdlFILE out[0x24], path[256], ee address of the result, layer}.
        m_rpc.addNativeServer(kSidCdSearchFile, 0x130u, [this](const Request &r)
        {
            const std::string path = m_memory.readString(r.send + 0x24u, 256u);
            const uint32_t eeResult = m_memory.read32(r.send + 0x124u);
            const uint32_t token = r.token;
            m_cdvd.driveSearch(path, [this, path, eeResult, token](bool found, std::array<uint8_t, 0x24> file)
            {
                if (log())
                    std::fprintf(stderr, "[cdvdfsv] search '%s' -> %d\n", path.c_str(), found ? 1 : 0);
                if (found && eeResult != 0u)
                    m_rpc.sendEeData(eeResult, std::vector<uint8_t>(file.begin(), file.end()));
                m_rpc.completeNative(token, words({found ? 1u : 0u}));
            });
        });

        // sceCdDiskReady(mode): 0 waits until the drive takes commands.
        const auto diskReady = [this](const Request &r)
        {
            const uint32_t mode = m_memory.read32(r.send);
            const uint32_t token = r.token;
            if (mode == 0u)
                m_cdvd.driveWhenIdle([this, token]() { m_rpc.completeNative(token, words({kCdComplete})); });
            else
                m_rpc.completeNative(token, words({m_cdvd.driveBusy() ? kCdNotReady : kCdComplete}));
        };
        m_rpc.addNativeServer(kSidCdDiskReady, 0x10u, diskReady);
        m_rpc.addNativeServer(kSidCdDiskReadyOld, 0x10u, diskReady);

        // FILEIO: the call is accepted at once ({1}); the result comes later as a reply record in the EE's buffer
        // and SIF command 0x80000011 (the SDK 3.0 protocol).
        m_rpc.addNativeServer(kSidFileio, 0x440u, [this](const Request &r)
        {
            if (r.fno == 0xFFu) // init {reply buffer 0, reply buffer 1}: version "3000", one buffer in use
            {
                m_fileioReplyBuffer = m_memory.read32(r.send);
                m_rpc.completeNative(r.token, words({kFileioVersion, 0u}));
                return;
            }
            m_rpc.completeNative(r.token, words({1u}));
            fileioCall(r.token, r.fno, r.send, r.sendSize);
        });

        // LOADFILE: module loading for the EE (sceSifLoadModule and friends), SDK 3.0 protocol ("3000").
        m_rpc.addNativeServer(kSidLoadfile, 0x200u, [this](const Request &r) { loadfileCall(r.token, r.fno, r.send); });
        // The IOP heap service (sceSifAllocIopHeap and friends).
        m_rpc.addNativeServer(kSidIopHeap, 0x110u, [this](const Request &r) { heapCall(r.token, r.fno, r.send); });
    }

    void IopRomServices::loadfileCall(uint32_t token, uint32_t fno, uint32_t send)
    {
        switch (fno)
        {
        case 0xFFu: // version
            m_rpc.completeNative(token, words({kFileioVersion}));
            return;
        case 0u: // load and start a module {arg_len, -, path[252], args[252]}: reply {module id or error, start result}
        {
            const uint32_t argLen = std::min<uint32_t>(m_memory.read32(send), 0xFCu);
            const std::string path = m_memory.readString(send + 8u, 252u);
            auto args = std::make_shared<std::vector<uint8_t>>(argLen);
            for (uint32_t i = 0; i < argLen; ++i)
                (*args)[i] = m_memory.read8(send + 0x104u + i);
            const auto reply = [this, token, path](const ModuleLoadResult &result)
            {
                if (log())
                    std::fprintf(stderr, "[loadfile] '%s' -> id %d start %d\n", path.c_str(), result.moduleId, result.startResult);
                m_rpc.completeNative(token, words({static_cast<uint32_t>(result.moduleId > 0 ? result.moduleId : -1),
                                                    static_cast<uint32_t>(result.startResult)}));
            };
            std::string lower(path);
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lower.rfind("cdrom", 0) == 0 && loadModuleImage)
            {
                // The file is looked up and read off the disc through cdvdman's cdrom0: device (timed); modload
                // links and starts it.
                m_cdvd.driveSearch(path, [this, reply, path, args](bool found, std::array<uint8_t, 0x24> cdl)
                {
                    if (!found)
                    {
                        reply({true, -1, -1});
                        return;
                    }
                    uint32_t lsn = 0, size = 0;
                    std::memcpy(&lsn, cdl.data(), 4u);
                    std::memcpy(&size, cdl.data() + 4u, 4u);
                    m_cdvd.driveRead(lsn, (size + kSectorSize - 1u) / kSectorSize, kCdromSpindleNominal,
                                     [this, reply, path, args, size](bool ok, std::vector<uint8_t> data)
                    {
                        if (!ok || data.size() < size)
                        {
                            reply({true, -1, -1});
                            return;
                        }
                        data.resize(size);
                        loadModuleImage(path, data, args->empty() ? nullptr : args->data(), static_cast<uint32_t>(args->size()), reply);
                    });
                });
                return;
            }
            reply(loadModuleFile ? loadModuleFile(path, args->empty() ? nullptr : args->data(), static_cast<uint32_t>(args->size()))
                                 : ModuleLoadResult{true, -1, -1});
            return;
        }
        default:
            if (log())
                std::fprintf(stderr, "[loadfile] unhandled rpc %u\n", fno);
            m_rpc.completeNative(token, words({static_cast<uint32_t>(-1), 0u}));
            return;
        }
    }

    void IopRomServices::heapCall(uint32_t token, uint32_t fno, uint32_t send)
    {
        uint32_t result = 0u;
        switch (fno)
        {
        case 1u: // alloc {size}: address or 0
            result = m_memory.allocate(m_memory.read32(send), 16u);
            break;
        case 2u: // free {address}
            result = m_memory.freeAllocation(m_memory.read32(send)) ? 0u : static_cast<uint32_t>(-1);
            break;
        case 4u: // AllocSysMemory {size, mode, address}: mode 2 places it at the address
        {
            const uint32_t size = m_memory.read32(send);
            const uint32_t mode = m_memory.read32(send + 4u);
            const uint32_t at = m_memory.read32(send + 8u);
            result = mode == 2u ? m_memory.allocate(size, 16u, at) : m_memory.allocate(size, 16u);
            break;
        }
        default:
            if (log())
                std::fprintf(stderr, "[iopheap] unhandled rpc %u\n", fno);
            result = static_cast<uint32_t>(-1);
            break;
        }
        if (log())
            std::fprintf(stderr, "[iopheap] rpc %u -> 0x%x\n", fno, result);
        m_rpc.completeNative(token, words({result}));
    }

    void IopRomServices::fileioReply(uint32_t fno, uint32_t sema, uint32_t resultPtr, uint32_t resultSize, int32_t result)
    {
        // {sema, rpc, result pointer, result size, result, head_len 0, tail_len 0, ...}: the EE copies the result,
        // has nothing to copy for read, and signals the caller's semaphore.
        std::vector<uint8_t> reply = words({sema, fno, resultPtr, resultSize, static_cast<uint32_t>(result), 0u, 0u, 0u, 0u});
        if (m_fileioReplyBuffer != 0u)
            m_rpc.sendEeData(m_fileioReplyBuffer, std::move(reply));
        m_rpc.sendEeCommand(kFileioCmdReply, 0u, {});
    }

    void IopRomServices::fileioCall(uint32_t token, uint32_t fno, uint32_t send, uint32_t sendSize)
    {
        (void)token;
        (void)sendSize;
        const uint32_t sema = m_memory.read32(send);
        const uint32_t resultPtr = m_memory.read32(send + 4u);
        const uint32_t resultSize = m_memory.read32(send + 8u);
        const auto reply = [this, fno, sema, resultPtr, resultSize](int32_t result)
        { fileioReply(fno, sema, resultPtr, resultSize, result); };
        constexpr int32_t kEnoent = -2, kEbadf = -9, kEinval = -22, kEnodev = -19;

        switch (fno)
        {
        case 0u: // open {flags, mode, path[0x400], iob}
        {
            const std::string path = m_memory.readString(send + 0x14u, 0x400u);
            std::string lower(path);
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            OpenFile file;
            int32_t result = kEnoent;
            if (lower.rfind("rom0:", 0) == 0)
            {
                std::string name = path.substr(5);
                while (!name.empty() && (name.front() == '\\' || name.front() == '/'))
                    name.erase(name.begin());
                if (name == "ROMVER")
                {
                    file.rom = true;
                    file.romData.assign(kRomVersion.begin(), kRomVersion.end());
                    result = 0;
                }
            }
            else if (lower.rfind("cdrom", 0) == 0)
            {
                // cdvdman's cdrom0: device looks the path up in the ISO 9660 directory, reading it off the disc.
                m_cdvd.driveSearch(path, [this, path, reply](bool found, std::array<uint8_t, 0x24> cdl)
                {
                    int32_t opened = -2; // ENOENT
                    if (found)
                    {
                        OpenFile cdFile;
                        std::memcpy(&cdFile.lsn, cdl.data(), 4u);
                        std::memcpy(&cdFile.size, cdl.data() + 4u, 4u);
                        opened = m_nextFd++;
                        m_files[opened] = std::move(cdFile);
                    }
                    if (log())
                        std::fprintf(stderr, "[fileio] open '%s' -> %d\n", path.c_str(), opened);
                    reply(opened);
                });
                return;
            }
            else
                result = kEnodev;
            if (result == 0)
            {
                result = m_nextFd++;
                m_files[result] = std::move(file);
            }
            if (log())
                std::fprintf(stderr, "[fileio] open '%s' -> %d\n", path.c_str(), result);
            reply(result);
            return;
        }
        case 1u: // close {fd, iob}
        {
            const int32_t fd = static_cast<int32_t>(m_memory.read32(send + 0xCu));
            reply(m_files.erase(fd) != 0u ? 0 : kEbadf);
            return;
        }
        case 4u: // lseek {fd, offset, whence}
        {
            const int32_t fd = static_cast<int32_t>(m_memory.read32(send + 0xCu));
            const int32_t offset = static_cast<int32_t>(m_memory.read32(send + 0x10u));
            const uint32_t whence = m_memory.read32(send + 0x14u);
            const auto it = m_files.find(fd);
            if (it == m_files.end())
            {
                reply(kEbadf);
                return;
            }
            OpenFile &file = it->second;
            const int64_t size = file.rom ? static_cast<int64_t>(file.romData.size()) : file.size;
            const int64_t base = whence == 0u ? 0 : whence == 1u ? file.position : whence == 2u ? size : -1;
            const int64_t target = base + offset;
            if (base < 0 || target < 0)
            {
                reply(kEinval);
                return;
            }
            file.position = static_cast<uint32_t>(target);
            reply(static_cast<int32_t>(file.position));
            return;
        }
        case 2u: // read {fd, ee buffer, size}
        {
            const int32_t fd = static_cast<int32_t>(m_memory.read32(send + 0xCu));
            const uint32_t buffer = m_memory.read32(send + 0x10u);
            const uint32_t wanted = m_memory.read32(send + 0x14u);
            const auto it = m_files.find(fd);
            if (it == m_files.end())
            {
                reply(kEbadf);
                return;
            }
            OpenFile &file = it->second;
            const uint32_t size = file.rom ? static_cast<uint32_t>(file.romData.size()) : file.size;
            const uint32_t count = file.position < size ? std::min(wanted, size - file.position) : 0u;
            const uint32_t start = file.position;
            file.position += count;
            if (count == 0u)
            {
                reply(0);
                return;
            }
            if (file.rom)
            {
                m_rpc.sendEeData(buffer, std::vector<uint8_t>(file.romData.begin() + start, file.romData.begin() + start + count));
                reply(static_cast<int32_t>(count));
                return;
            }
            // cdvdman's cdrom0: device reads the sectors through the drive (timed), then the bytes go to the EE.
            const uint32_t first = start / kSectorSize;
            const uint32_t last = (start + count - 1u) / kSectorSize;
            const uint32_t skip = start % kSectorSize;
            m_cdvd.driveRead(file.lsn + first, last - first + 1u, kCdromSpindleNominal,
                             [this, reply, buffer, skip, count](bool ok, std::vector<uint8_t> data)
            {
                if (!ok || data.size() < skip + count)
                {
                    reply(-5); // EIO
                    return;
                }
                m_rpc.sendEeData(buffer, std::vector<uint8_t>(data.begin() + skip, data.begin() + skip + count));
                reply(static_cast<int32_t>(count));
            });
            return;
        }
        default:
            if (log())
                std::fprintf(stderr, "[fileio] unhandled rpc %u\n", fno);
            reply(kEinval);
            return;
        }
    }
}
