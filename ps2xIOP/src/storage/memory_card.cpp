#include "memory_card.h"

#include "emulator/core/iop_mc_format.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <system_error>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace ps2x::iop::storage
{
    MemoryCard::~MemoryCard()
    {
        if (!m_thread.joinable())
            return;
        {
            const std::lock_guard lock(m_mutex);
            m_stop = true;
        }
        m_wake.notify_one();
        m_thread.join();
    }

    bool MemoryCard::open(const std::filesystem::path &path)
    {
        if (!detail::createMemoryCardFile(path))
        {
            std::cerr << "[card] could not make " << path.string() << "; the slot reads as empty" << std::endl;
            return false;
        }
        std::ifstream file(path, std::ios::binary);
        m_fileImage.assign(kFileSize, 0xFFu);
        if (!file.read(reinterpret_cast<char *>(m_fileImage.data()), static_cast<std::streamsize>(kFileSize)))
        {
            // Never write over a file that is not a card of this kind.
            std::cerr << "[card] " << path.string() << " is not an 8 MB memory card file; the slot reads as empty" << std::endl;
            return false;
        }
        m_path = path;
        m_data.resize(size_t{kPages} * kPageSize);
        for (uint32_t page = 0; page < kPages; ++page)
            std::memcpy(m_data.data() + size_t{page} * kPageSize, m_fileImage.data() + size_t{page} * kRawPageSize, kPageSize);
        m_isChanged.assign(kClusters, false);
        m_changed.clear();
        m_thread = std::thread([this]() { run(); });
        return true;
    }

    uint8_t *MemoryCard::change(uint32_t index)
    {
        if (!m_isChanged[index])
        {
            m_isChanged[index] = true;
            m_changed.push_back(index);
        }
        return m_data.data() + size_t{index} * kClusterSize;
    }

    void MemoryCard::replace(const std::vector<uint8_t> &raw)
    {
        if (raw.size() != kFileSize)
            return;
        for (uint32_t index = 0; index < kClusters; ++index)
        {
            uint8_t *const data = change(index);
            for (uint32_t page = 0; page < kPagesPerCluster; ++page)
                std::memcpy(data + page * kPageSize, raw.data() + size_t{index * kPagesPerCluster + page} * kRawPageSize, kPageSize);
        }
    }

    uint32_t MemoryCard::commit()
    {
        if (m_changed.empty())
            return 0u;
        std::vector<uint32_t> blocks;
        blocks.reserve(m_changed.size());
        for (const uint32_t index : m_changed)
        {
            m_isChanged[index] = false;
            blocks.push_back(index / kClustersPerBlock);
            for (uint32_t page = 0; page < kPagesPerCluster; ++page)
            {
                std::vector<uint8_t> raw(kRawPageSize, 0u);
                std::memcpy(raw.data(), cluster(index) + page * kPageSize, kPageSize);
                // An erased page has erased spare bytes; a written one has its code there.
                if (std::all_of(raw.begin(), raw.begin() + kPageSize, [](uint8_t b) { return b == 0xFFu; }))
                    std::fill(raw.begin() + kPageSize, raw.end(), uint8_t{0xFFu});
                else
                    detail::memoryCardPageEcc(raw.data(), raw.data() + kPageSize);
                m_committed.emplace_back(index * kPagesPerCluster + page, std::move(raw));
            }
        }
        m_changed.clear();
        std::sort(blocks.begin(), blocks.end());
        return static_cast<uint32_t>(std::unique(blocks.begin(), blocks.end()) - blocks.begin());
    }

    void MemoryCard::save()
    {
        if (m_committed.empty())
            return;
        {
            const std::lock_guard lock(m_mutex);
            std::move(m_committed.begin(), m_committed.end(), std::back_inserter(m_queue));
        }
        m_committed.clear();
        m_wake.notify_one();
    }

    void MemoryCard::waitUntilWritten()
    {
        std::unique_lock lock(m_mutex);
        m_written.wait(lock, [this]() { return m_queue.empty() && !m_busy; });
    }

    void MemoryCard::run()
    {
        std::unique_lock lock(m_mutex);
        while (true)
        {
            m_wake.wait(lock, [this]() { return m_stop || !m_queue.empty(); });
            if (m_queue.empty())
                return; // stopped, with everything written
            const std::vector<RawPage> pages = std::exchange(m_queue, {});
            m_busy = true;
            lock.unlock();
            for (const auto &[page, raw] : pages)
                std::memcpy(m_fileImage.data() + size_t{page} * kRawPageSize, raw.data(), kRawPageSize);
            if (!writeFile(m_fileImage))
                std::cerr << "[card] could not save to " << m_path.string() << ": check the disk" << std::endl;
            lock.lock();
            m_busy = false;
            if (m_queue.empty())
                m_written.notify_all();
        }
    }

    bool MemoryCard::writeFile(const std::vector<uint8_t> &image) const
    {
        const auto write = [&image](const std::filesystem::path &path, bool existing)
        {
#ifdef _WIN32
            std::FILE *const file = _wfopen(path.c_str(), existing ? L"r+b" : L"wb");
#else
            std::FILE *const file = std::fopen(path.c_str(), existing ? "r+b" : "wb");
#endif
            if (file == nullptr)
                return false;
            bool good = std::fwrite(image.data(), 1u, image.size(), file) == image.size() && std::fflush(file) == 0;
            // On the disk itself before the new file takes the old one's place.
#ifdef _WIN32
            good = good && _commit(_fileno(file)) == 0;
#else
            good = good && ::fsync(::fileno(file)) == 0;
#endif
            return std::fclose(file) == 0 && good;
        };

        std::filesystem::path next = m_path;
        next += ".new";
        std::error_code error;
        if (write(next, false))
        {
            // Another program (a virus scanner, a backup) may hold the old file for a moment.
            for (int attempt = 0; attempt < 20; ++attempt)
            {
                std::filesystem::rename(next, m_path, error);
                if (!error)
                    return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
        // It is held for longer: write into it.
        if (!write(m_path, true))
            return false;
        std::filesystem::remove(next, error);
        return true;
    }
}
