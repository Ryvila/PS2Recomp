#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ps2x::iop
{
    class IopHost;
}

namespace ps2x::iop::detail
{
    struct IopCpuState;
    class IopKernel;
    class IopMemory;

    class IopCdvd
    {
    public:
        struct CompletionCallback
        {
            uint32_t address = 0u;
            uint32_t gp = 0u;
            uint32_t reason = 0u;
        };

        IopCdvd(IopHost &host, IopMemory &memory, IopKernel &kernel);
        ~IopCdvd();

        IopCdvd(const IopCdvd &) = delete;
        IopCdvd &operator=(const IopCdvd &) = delete;

        void reset() noexcept;

        [[nodiscard]] bool dispatchImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] std::optional<CompletionCallback> takeCompletionCallback() noexcept;

        // [legendia] The DVD drive. cdvdman's commands (from IOP modules such as KORG) and the ROM services'
        // reads (cdvdfsv for the EE's libcdvd, FILEIO for cdrom0:) share the one drive and its timing.
        using Scheduler = std::function<void(uint64_t delayCycles, std::function<void()> event)>;
        void setScheduler(Scheduler schedule,
                          std::function<uint64_t()> now,
                          std::function<void(uint32_t function, uint32_t gp, uint32_t argument)> guestCallback);
        // Queued while the drive is busy; `done` runs when the last sector is in (data: sectors * 2048 bytes).
        void driveRead(uint32_t lsn, uint32_t sectors, uint8_t spindlctrl,
                       std::function<void(bool ok, std::vector<uint8_t> data)> done);
        void driveSeek(uint32_t lsn, std::function<void()> done);
        // Aborts the running command at once (sceCdBreak); its `done` still runs, with an error.
        void driveBreak();
        [[nodiscard]] bool driveBusy() const noexcept;
        [[nodiscard]] uint32_t driveStatus() const noexcept; // sceCdStatus
        // Runs `fn` once the drive takes commands (at once if idle), in order with queued commands.
        void driveWhenIdle(std::function<void()> fn);
        [[nodiscard]] uint32_t lastError() const noexcept;
        // ISO 9660 lookup ("\\DIR\\FILE;1", with or without cdrom0:): sceCdlFILE (lsn, size, name[16], date[8], flag).
        [[nodiscard]] bool findFile(std::string_view path, std::array<uint8_t, 0x24> &cdlFile) const;
        // sceCdSearchFile as cdvdman does it: the directory sectors it needs come off the disc through the drive
        // (the volume descriptor once, then the file's directory unless it was the last one read).
        void driveSearch(std::string path, std::function<void(bool found, std::array<uint8_t, 0x24> cdlFile)> done);

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
