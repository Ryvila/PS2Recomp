#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ps2x::iop::storage
{
    // An 8 MB PS2 memory card kept in memory and in a file with PCSX2's layout (pages of 512 bytes, each followed by 16
    // spare bytes with the error correcting code). Changes go to the file in one piece at save(): a thread of its own
    // writes a new file beside the old one and lets it take the old one's place, so a power cut leaves either the old
    // card or the new one, never a half written one.
    class MemoryCard
    {
    public:
        static constexpr uint32_t kPageSize = 512u, kSpareSize = 16u, kRawPageSize = kPageSize + kSpareSize;
        static constexpr uint32_t kPages = 0x4000u, kPagesPerCluster = 2u, kPagesPerBlock = 16u;
        static constexpr uint32_t kClusterSize = kPageSize * kPagesPerCluster;
        static constexpr uint32_t kClusters = kPages / kPagesPerCluster;
        static constexpr uint32_t kClustersPerBlock = kPagesPerBlock / kPagesPerCluster;
        static constexpr size_t kFileSize = size_t{kRawPageSize} * kPages;

        MemoryCard() = default;
        ~MemoryCard();
        MemoryCard(const MemoryCard &) = delete;
        MemoryCard &operator=(const MemoryCard &) = delete;

        // Opens the card file; a missing one is made, with the saves of the folder next to it (see iop_mc_format.h).
        [[nodiscard]] bool open(const std::filesystem::path &path);
        [[nodiscard]] bool isOpen() const noexcept { return !m_data.empty(); }

        [[nodiscard]] const uint8_t *cluster(uint32_t index) const noexcept { return m_data.data() + size_t{index} * kClusterSize; }
        // For writing: the cluster is part of the next commit.
        [[nodiscard]] uint8_t *change(uint32_t index);
        // Replaces everything (formatting): `raw` is a whole card file.
        void replace(const std::vector<uint8_t> &raw);

        // Ends a step the PS2 would write to the card: returns how many of its 8 kB blocks have changed since the last.
        uint32_t commit();
        // Hands everything committed to the file's thread, as one change.
        void save();
        void waitUntilWritten();

    private:
        using RawPage = std::pair<uint32_t, std::vector<uint8_t>>;
        void run();
        [[nodiscard]] bool writeFile(const std::vector<uint8_t> &image) const;

        std::filesystem::path m_path;
        std::vector<uint8_t> m_data;     // the pages without their spare bytes
        std::vector<uint32_t> m_changed; // clusters, in the order they were first changed
        std::vector<bool> m_isChanged;
        std::vector<RawPage> m_committed;

        std::thread m_thread;
        std::mutex m_mutex;
        std::condition_variable m_wake, m_written;
        std::vector<RawPage> m_queue; // pages on their way to the file
        bool m_busy = false, m_stop = false;
        std::vector<uint8_t> m_fileImage; // the thread's: what the file holds
    };
}
