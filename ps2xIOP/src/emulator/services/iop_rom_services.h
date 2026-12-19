#pragma once

#include "ps2x/iop/iop_types.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps2x::iop::detail
{
    class IopCdvd;
    class IopMemory;
    class IopRpcBridge;

    // [legendia] The IOP ROM modules behind the EE's libcdvd (cdvdfsv) and fileio (FILEIO), as C++ on the
    // modelled SIF (like sifman/sifcmd). Both use the one DVD drive in cdvdman, with its timing. The protocols
    // are those of the game's own EE libraries: runs/cdvd_protocol.md, runs/fileio_protocol.md and, for
    // cdvdfsv's behaviour, PS2SDK's reimplementation of the SCE SDK 3.1 module (runs/cdvdman_ps2sdk.md).
    class IopRomServices
    {
    public:
        IopRomServices(IopRpcBridge &rpc, IopCdvd &cdvd, IopMemory &memory) noexcept;

        // Registers the servers with sifcmd (they come back after every IOP reboot by themselves).
        void install();
        void reset();

        // modload: links an IRX image and starts it in an IOP thread (the emulator's module loader); `done` gets the
        // result when the start function returns. For paths outside cdrom0:, the loader reads the file itself (rom0:
        // modules are the HLE services).
        std::function<void(const std::string &path, std::span<const uint8_t> image, const void *args, uint32_t argSize,
                           std::function<void(ModuleLoadResult)> done)> loadModuleImage;
        std::function<ModuleLoadResult(const std::string &path, const void *args, uint32_t argSize)> loadModuleFile;

    private:
        struct OpenFile
        {
            bool rom = false;
            uint32_t lsn = 0, size = 0, position = 0;
            std::vector<uint8_t> romData;
        };

        void fileioCall(uint32_t token, uint32_t fno, uint32_t send, uint32_t sendSize);
        void loadfileCall(uint32_t token, uint32_t fno, uint32_t send);
        void heapCall(uint32_t token, uint32_t fno, uint32_t send);
        void fileioReply(uint32_t fno, uint32_t sema, uint32_t resultPtr, uint32_t resultSize, int32_t result);

        IopRpcBridge &m_rpc;
        IopCdvd &m_cdvd;
        IopMemory &m_memory;
        uint32_t m_fileioReplyBuffer = 0; // EE buffer 0 from fileio's init
        std::unordered_map<int32_t, OpenFile> m_files;
        int32_t m_nextFd = 3;
    };
}
