#include "iop_mc_format.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <system_error>

namespace ps2x::iop::detail
{
    namespace
    {
        // The PS2 memory card filesystem on an 8 MB card (values as PCSX2's _pcsx2_superblock and mcman format it).
        constexpr uint32_t kPageSize = 512u;
        constexpr uint32_t kSpareSize = 16u;
        constexpr uint32_t kRawPage = kPageSize + kSpareSize;
        constexpr uint32_t kPagesPerCluster = 2u;
        constexpr uint32_t kClusterSize = kPageSize * kPagesPerCluster;
        constexpr uint32_t kPagesPerBlock = 16u;
        constexpr uint32_t kClusters = 8192u;
        constexpr uint32_t kIfcCluster = 8u;
        constexpr uint32_t kFirstFatCluster = 9u;
        constexpr uint32_t kFatClusters = kClusters * 4u / kClusterSize; // 32
        constexpr uint32_t kAllocOffset = kFirstFatCluster + kFatClusters; // 41
        constexpr uint32_t kBackupBlock1 = 1023u;
        constexpr uint32_t kBackupBlock2 = 1022u;
        constexpr uint32_t kAllocEnd = kBackupBlock2 * (kPagesPerBlock / kPagesPerCluster) - kAllocOffset; // 8135
        constexpr uint32_t kDirentSize = 512u;
        constexpr uint32_t kDirentsPerCluster = kClusterSize / kDirentSize;

        constexpr uint32_t kFatFree = 0x7FFFFFFFu;
        constexpr uint32_t kFatLast = 0xFFFFFFFFu;
        constexpr uint32_t kFatLink = 0x80000000u;
        constexpr uint32_t kFatBeyondEnd = 0xFFFFFFFFu;

        // Directory entry modes.
        constexpr uint16_t kModeRead = 0x0001u, kModeWrite = 0x0002u, kModeExecute = 0x0004u;
        constexpr uint16_t kModeFile = 0x0010u, kModeDir = 0x0020u, kModeClosed = 0x0080u;
        constexpr uint16_t kMode0400 = 0x0400u, kModeHidden = 0x2000u, kModeExists = 0x8000u;
        constexpr uint16_t kModeRwx = kModeRead | kModeWrite | kModeExecute;
        constexpr uint16_t kDirMode = kModeRwx | kModeDir | kMode0400 | kModeExists;                // 0x8427
        constexpr uint16_t kDotDotMode = kModeWrite | kModeExecute | kModeDir | kMode0400 | kModeHidden | kModeExists; // 0xA426
        constexpr uint16_t kFileMode = kModeRwx | kModeFile | kModeClosed | kMode0400 | kModeExists; // 0x8497

        uint8_t parity(uint8_t b)
        {
            b ^= b >> 4;
            b ^= b >> 2;
            b ^= b >> 1;
            return b & 1u;
        }

        struct EccTables
        {
            std::array<uint8_t, 256> parity{};
            std::array<uint8_t, 256> columnMask{};
            EccTables()
            {
                constexpr uint8_t kMasks[7] = {0x55u, 0x33u, 0x0Fu, 0x00u, 0xAAu, 0xCCu, 0xF0u};
                for (uint32_t b = 0; b < 256u; ++b)
                {
                    parity[b] = detail::parity(static_cast<uint8_t>(b));
                    uint8_t mask = 0u;
                    for (uint32_t i = 0; i < 7u; ++i)
                        mask = static_cast<uint8_t>(mask | (detail::parity(static_cast<uint8_t>(b & kMasks[i])) << i));
                    columnMask[b] = mask;
                }
            }
        };

        // Hamming code of a 128-byte chunk (mymc's / PCSX2's FolderMemoryCard calculation).
        void ecc128(const uint8_t *chunk, uint8_t out[3])
        {
            static const EccTables tables;
            uint8_t column = 0x77u, line0 = 0x7Fu, line1 = 0x7Fu;
            for (uint32_t i = 0; i < 128u; ++i)
            {
                const uint8_t b = chunk[i];
                column ^= tables.columnMask[b];
                if (tables.parity[b])
                {
                    line0 ^= static_cast<uint8_t>(~i);
                    line1 ^= static_cast<uint8_t>(i);
                }
            }
            out[0] = column;
            out[1] = line0 & 0x7Fu;
            out[2] = line1;
        }

        void put16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
        void put32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }

        // sceMcStDateTime {resv, sec, min, hour, day, month, year16}, in the console clock's time (the recomp's RTC
        // is local time, see host_clock.h), so the browser shows the same times the game writes itself.
        void putTime(uint8_t *p, std::time_t t)
        {
            std::tm local{};
#ifdef _WIN32
            localtime_s(&local, &t);
#else
            localtime_r(&t, &local);
#endif
            p[0] = 0u;
            p[1] = static_cast<uint8_t>(local.tm_sec);
            p[2] = static_cast<uint8_t>(local.tm_min);
            p[3] = static_cast<uint8_t>(local.tm_hour);
            p[4] = static_cast<uint8_t>(local.tm_mday);
            p[5] = static_cast<uint8_t>(local.tm_mon + 1);
            put16(p + 6, static_cast<uint16_t>(local.tm_year + 1900));
        }

        std::time_t fileTime(const std::filesystem::path &path)
        {
            std::error_code ec;
            const auto ft = std::filesystem::last_write_time(path, ec);
            if (ec)
                return std::time(nullptr);
            const auto sys = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                ft - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
            return std::chrono::system_clock::to_time_t(sys);
        }

        struct Dirent
        {
            uint16_t mode = 0;
            uint32_t length = 0, cluster = 0, dirEntry = 0;
            std::time_t created = 0, modified = 0;
            std::string name;
        };

        void writeDirent(uint8_t *p, const Dirent &d)
        {
            std::memset(p, 0, kDirentSize);
            put16(p, d.mode);
            put32(p + 4, d.length);
            putTime(p + 8, d.created);
            put32(p + 0x10, d.cluster);
            put32(p + 0x14, d.dirEntry);
            putTime(p + 0x18, d.modified);
            std::memcpy(p + 0x40, d.name.data(), std::min<size_t>(d.name.size(), 31u));
        }

        class Builder
        {
        public:
            Builder() : m_data(static_cast<size_t>(kClusters) * kClusterSize, 0xFFu), m_written(kClusters, false), m_fat(kClusters)
            {
                for (uint32_t n = 0; n < kClusters; ++n)
                    m_fat[n] = n < kAllocEnd ? kFatFree : kFatBeyondEnd;
            }

            // Allocates `count` clusters (relative to the allocatable area) as one chain; returns them.
            bool allocate(uint32_t count, std::vector<uint32_t> &chain)
            {
                chain.clear();
                for (uint32_t i = 0; i < count; ++i)
                {
                    if (m_next >= kAllocEnd)
                        return false;
                    chain.push_back(m_next++);
                }
                for (size_t i = 0; i < chain.size(); ++i)
                    m_fat[chain[i]] = i + 1 < chain.size() ? (kFatLink | chain[i + 1]) : kFatLast;
                return true;
            }

            uint8_t *cluster(uint32_t absolute)
            {
                m_written[absolute] = true;
                return m_data.data() + static_cast<size_t>(absolute) * kClusterSize;
            }

            void writeBytes(const std::vector<uint32_t> &chain, const uint8_t *bytes, size_t size)
            {
                for (size_t i = 0; i < chain.size(); ++i)
                {
                    uint8_t *c = cluster(kAllocOffset + chain[i]);
                    std::memset(c, 0, kClusterSize);
                    const size_t offset = i * kClusterSize;
                    if (offset < size)
                        std::memcpy(c, bytes + offset, std::min<size_t>(kClusterSize, size - offset));
                }
            }

            void writeDirectory(const std::vector<uint32_t> &chain, const std::vector<Dirent> &entries)
            {
                std::vector<uint8_t> bytes(chain.size() * kClusterSize, 0u);
                for (size_t i = 0; i < entries.size(); ++i)
                    writeDirent(bytes.data() + i * kDirentSize, entries[i]);
                writeBytes(chain, bytes.data(), bytes.size());
            }

            void finish(std::vector<uint8_t> &image)
            {
                // Superblock (cluster 0).
                uint8_t *sb = cluster(0u);
                std::memset(sb, 0xFF, kClusterSize);
                std::memcpy(sb, "Sony PS2 Memory Card Format 1.2.0.0", 35);
                std::memset(sb + 35, 0, 5);
                put16(sb + 0x28, kPageSize);
                put16(sb + 0x2A, kPagesPerCluster);
                put16(sb + 0x2C, kPagesPerBlock);
                put16(sb + 0x2E, 0xFF00u);
                put32(sb + 0x30, kClusters);
                put32(sb + 0x34, kAllocOffset);
                put32(sb + 0x38, kAllocEnd);
                put32(sb + 0x3C, 0u); // root directory cluster
                put32(sb + 0x40, kBackupBlock1);
                put32(sb + 0x44, kBackupBlock2);
                std::memset(sb + 0x48, 0, 8);
                for (uint32_t i = 0; i < 32u; ++i)
                    put32(sb + 0x50 + i * 4u, i == 0u ? kIfcCluster : 0u);
                for (uint32_t i = 0; i < 32u; ++i)
                    put32(sb + 0xD0 + i * 4u, 0xFFFFFFFFu);
                sb[0x150] = 2u;    // card type: PS2
                sb[0x151] = 0x52u; // card flags

                // Indirect FAT cluster, then the FAT.
                uint8_t *ifc = cluster(kIfcCluster);
                std::memset(ifc, 0xFF, kClusterSize); // unused entries 0xFFFFFFFF (mcman)
                for (uint32_t i = 0; i < kFatClusters; ++i)
                    put32(ifc + i * 4u, kFirstFatCluster + i);
                for (uint32_t i = 0; i < kFatClusters; ++i)
                {
                    uint8_t *fat = cluster(kFirstFatCluster + i);
                    for (uint32_t e = 0; e < kClusterSize / 4u; ++e)
                        put32(fat + e * 4u, m_fat[i * (kClusterSize / 4u) + e]);
                }

                // Raw pages: data + ECC for written clusters; erased flash (all 0xFF) elsewhere.
                image.assign(static_cast<size_t>(kClusters) * kPagesPerCluster * kRawPage, 0xFFu);
                for (uint32_t c = 0; c < kClusters; ++c)
                {
                    if (!m_written[c])
                        continue;
                    for (uint32_t p = 0; p < kPagesPerCluster; ++p)
                    {
                        const uint8_t *page = m_data.data() + static_cast<size_t>(c) * kClusterSize + p * kPageSize;
                        uint8_t *raw = image.data() + (static_cast<size_t>(c) * kPagesPerCluster + p) * kRawPage;
                        std::memcpy(raw, page, kPageSize);
                        memoryCardPageEcc(page, raw + kPageSize);
                        std::memset(raw + kPageSize + 12u, 0, kSpareSize - 12u);
                    }
                }
            }

        private:
            std::vector<uint8_t> m_data;
            std::vector<bool> m_written;
            std::vector<uint32_t> m_fat;
            uint32_t m_next = 0u;
        };

        uint32_t clustersFor(uint64_t bytes)
        {
            return static_cast<uint32_t>((bytes + kClusterSize - 1u) / kClusterSize);
        }
    }

    void memoryCardPageEcc(const uint8_t *page, uint8_t ecc[12])
    {
        for (uint32_t i = 0; i < 4u; ++i)
            ecc128(page + i * 128u, ecc + i * 3u);
    }

    bool buildMemoryCardImage(const std::filesystem::path &folder, std::vector<uint8_t> &image, std::string &error)
    {
        struct SaveFile
        {
            std::filesystem::path path;
            std::string name;
            uint64_t size = 0;
        };
        struct SaveDir
        {
            std::filesystem::path path;
            std::string name;
            std::vector<SaveFile> files;
        };

        std::vector<SaveDir> dirs;
        std::error_code ec;
        if (std::filesystem::is_directory(folder, ec))
        {
            for (const auto &entry : std::filesystem::directory_iterator(folder, ec))
            {
                if (!entry.is_directory(ec))
                    continue;
                SaveDir dir{entry.path(), entry.path().filename().string(), {}};
                for (const auto &file : std::filesystem::directory_iterator(entry.path(), ec))
                    if (file.is_regular_file(ec))
                        dir.files.push_back({file.path(), file.path().filename().string(), file.file_size(ec)});
                std::sort(dir.files.begin(), dir.files.end(), [](const SaveFile &a, const SaveFile &b) { return a.name < b.name; });
                dirs.push_back(std::move(dir));
            }
            std::sort(dirs.begin(), dirs.end(), [](const SaveDir &a, const SaveDir &b) { return a.name < b.name; });
        }

        Builder builder;
        const std::time_t now = std::time(nullptr);
        std::vector<uint32_t> rootChain;
        const uint32_t rootEntries = 2u + static_cast<uint32_t>(dirs.size());
        if (!builder.allocate(std::max<uint32_t>(1u, (rootEntries + kDirentsPerCluster - 1u) / kDirentsPerCluster), rootChain))
        {
            error = "no room for the root directory";
            return false;
        }

        std::vector<Dirent> root;
        root.push_back({kDirMode, rootEntries, 0u, 0u, now, now, "."});
        root.push_back({kDotDotMode, 0u, 0u, 0u, now, now, ".."});
        for (uint32_t d = 0; d < dirs.size(); ++d)
        {
            const SaveDir &dir = dirs[d];
            const uint32_t entries = 2u + static_cast<uint32_t>(dir.files.size());
            std::vector<uint32_t> dirChain;
            if (!builder.allocate((entries + kDirentsPerCluster - 1u) / kDirentsPerCluster, dirChain))
            {
                error = "the saves do not fit on an 8 MB card";
                return false;
            }
            const std::time_t dirTime = fileTime(dir.path);
            std::vector<Dirent> list;
            // '.' points back at the parent directory's first cluster and this directory's index there; '..' copies
            // the parent's own '.' (root: cluster 0, entry 0) with its creation time, as mcman's mkdir writes them.
            list.push_back({kDirMode, 0u, rootChain.front(), 2u + d, dirTime, dirTime, "."});
            list.push_back({kDirMode, 0u, 0u, 0u, now, now, ".."});
            for (const SaveFile &file : dir.files)
            {
                std::vector<uint8_t> bytes(static_cast<size_t>(file.size));
                std::ifstream in(file.path, std::ios::binary);
                if (!in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
                {
                    error = "cannot read " + file.path.string();
                    return false;
                }
                std::vector<uint32_t> fileChain;
                if (!builder.allocate(clustersFor(file.size), fileChain))
                {
                    error = "the saves do not fit on an 8 MB card";
                    return false;
                }
                builder.writeBytes(fileChain, bytes.data(), bytes.size());
                const std::time_t t = fileTime(file.path);
                list.push_back({kFileMode, static_cast<uint32_t>(file.size), fileChain.empty() ? kFatLast : fileChain.front(), 0u, t, t,
                                file.name});
            }
            builder.writeDirectory(dirChain, list);
            root.push_back({kDirMode, entries, dirChain.front(), 0u, dirTime, dirTime, dir.name});
        }
        builder.writeDirectory(rootChain, root);
        builder.finish(image);
        return true;
    }

    bool createMemoryCardFile(const std::filesystem::path &path)
    {
        std::error_code ec;
        if (std::filesystem::exists(path, ec))
            return true;
        std::filesystem::path folder(path);
        if (folder.extension() == ".ps2")
            folder.replace_extension();
        std::vector<uint8_t> image;
        std::string error;
        if (!buildMemoryCardImage(folder, image, error))
        {
            std::cerr << "[card] " << path.string() << ": " << error << "; it starts blank (the game formats it)" << std::endl;
            image.assign(static_cast<size_t>(kClusters) * kPagesPerCluster * kRawPage, 0xFFu);
        }
        else if (std::filesystem::is_directory(folder, ec))
            std::cerr << "[card] " << path.string() << " created from the saves in " << folder.string() << std::endl;
        std::ofstream create(path, std::ios::binary);
        create.write(reinterpret_cast<const char *>(image.data()), static_cast<std::streamsize>(image.size()));
        return static_cast<bool>(create.flush());
    }
}
