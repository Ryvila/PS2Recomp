// [legendia] Extracts a PS2 DVD image (ISO 9660) to a folder and writes the disc's file layout next to the files.
//
// usage: ps2_iso_extract <image.iso> <folder>
//
// Every file is written to <folder>/<path> (the ";1" version suffix dropped, as 7-Zip and Windows show the names), so
// the build needs neither 7-Zip nor mounting the image. <folder>/DISC_LAYOUT.txt says where each file and directory
// lies on the disc ("volume <sectors>", then "<lsn> <size> <d|f> <path>", path with '/'): cdvdman's virtual ISO in the
// runtime puts every file at its real sector with it, so the drive's seek times are those of the real disc
// (docs/journal/disc-memcard.md). The layout part is the former scripts/data/disc_layout.py, with the same lines.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace
{
    namespace fs = std::filesystem;
    constexpr uint64_t kSector = 2048;

    uint32_t le32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24); }

    struct Image
    {
        std::ifstream f;
        std::vector<uint8_t> read(uint64_t lsn, uint64_t bytes)
        {
            std::vector<uint8_t> d(bytes);
            f.clear();
            f.seekg(static_cast<std::streamoff>(lsn * kSector));
            f.read(reinterpret_cast<char *>(d.data()), static_cast<std::streamsize>(bytes));
            if (static_cast<uint64_t>(f.gcount()) != bytes)
                throw std::runtime_error("the image ends early (sector " + std::to_string(lsn) + ")");
            return d;
        }
    };

    struct Entry
    {
        uint32_t lsn, size;
        bool dir;
        std::string path;
    };

    void walk(Image &img, uint32_t lsn, uint32_t size, const std::string &path, std::vector<Entry> &out, std::set<uint32_t> &seen)
    {
        if (!seen.insert(lsn).second)
            return;
        const std::vector<uint8_t> data = img.read(lsn, (static_cast<uint64_t>(size) + kSector - 1) / kSector * kSector);
        size_t i = 0;
        while (i < size)
        {
            const uint8_t n = data[i];
            if (n == 0)
            {
                i = (i / kSector + 1) * kSector; // records never cross a sector; the rest of this one is padding
                continue;
            }
            if (i + n > data.size() || n < 34)
                throw std::runtime_error("a broken directory record in sector " + std::to_string(lsn));
            const uint8_t *rec = &data[i];
            const uint32_t childLsn = le32(rec + 2), childSize = le32(rec + 10);
            const bool dir = (rec[25] & 2) != 0;
            const uint8_t nameLen = rec[32];
            std::string name(reinterpret_cast<const char *>(rec + 33), nameLen);
            i += n;
            if (name == std::string(1, '\0') || name == std::string(1, '\1'))
                continue;
            if (!dir && name.find(';') != std::string::npos)
                name = name.substr(0, name.find(';'));
            const std::string child = path.empty() ? name : path + "/" + name;
            out.push_back({childLsn, childSize, dir, child});
            if (dir)
                walk(img, childLsn, childSize, child, out, seen);
        }
    }

    int run(int argc, char **argv)
    {
        if (argc != 3)
        {
            std::fprintf(stderr, "usage: ps2_iso_extract <image.iso> <folder>\n");
            return 2;
        }
        const fs::path isoPath = fs::path(argv[1]), folder = fs::path(argv[2]);
        Image img;
        img.f.open(isoPath, std::ios::binary);
        if (!img.f)
            throw std::runtime_error("cannot open " + isoPath.string());
        const std::vector<uint8_t> pvd = img.read(16, kSector);
        if (std::string(reinterpret_cast<const char *>(&pvd[1]), 5) != "CD001")
            throw std::runtime_error("no ISO 9660 primary volume descriptor at sector 16");
        const uint32_t volume = le32(&pvd[80]);
        const uint32_t rootLsn = le32(&pvd[156 + 2]), rootSize = le32(&pvd[156 + 10]);
        std::vector<Entry> entries = {{rootLsn, rootSize, true, ""}};
        std::set<uint32_t> seen;
        walk(img, rootLsn, rootSize, "", entries, seen);

        fs::create_directories(folder);
        std::vector<char> buf(4u << 20);
        uint64_t files = 0, bytes = 0;
        for (const Entry &e : entries)
        {
            const fs::path target = folder / fs::path(e.path);
            if (e.dir)
            {
                fs::create_directories(target);
                continue;
            }
            std::ofstream o(target, std::ios::binary | std::ios::trunc);
            if (!o)
                throw std::runtime_error("cannot write " + target.string());
            img.f.clear();
            img.f.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(e.lsn) * kSector));
            uint64_t left = e.size;
            while (left)
            {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
                img.f.read(buf.data(), static_cast<std::streamsize>(n));
                if (static_cast<size_t>(img.f.gcount()) != n)
                    throw std::runtime_error("the image ends early in " + e.path);
                o.write(buf.data(), static_cast<std::streamsize>(n));
                left -= n;
            }
            if (!o)
                throw std::runtime_error("writing " + target.string() + " failed");
            ++files;
            bytes += e.size;
        }

        std::ofstream layout(folder / "DISC_LAYOUT.txt", std::ios::binary | std::ios::trunc);
        layout << "# disc layout of " << isoPath.filename().string() << " (ps2_iso_extract): lsn size d|f path\n";
        layout << "volume " << volume << "\n";
        for (const Entry &e : entries)
            layout << e.lsn << ' ' << e.size << ' ' << (e.dir ? 'd' : 'f') << ' ' << e.path << "\n";
        if (!layout)
            throw std::runtime_error("writing DISC_LAYOUT.txt failed");
        std::printf("%llu files, %llu bytes, %zu layout entries, volume %u sectors -> %s\n", static_cast<unsigned long long>(files),
                    static_cast<unsigned long long>(bytes), entries.size(), volume, folder.string().c_str());
        return 0;
    }
} // namespace

int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "ps2_iso_extract: %s\n", e.what());
        return 1;
    }
}
