// [legendia] The smaller levels (mipmaps) of a texture pack's image: level 0 unpacked two block rows at a time and halved,
// clear texels given the colours around them, and the levels packed again in the image's own format (block_codec.cpp),
// spread over a few cores.
#include "mip_chain.h"
#include "texture_pack.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <cstdio>
#include <filesystem>

namespace texrep
{
namespace
{
    // The cores that share a large image's work: three threads that sleep between images, and the caller.
    class Helpers
    {
    public:
        ~Helpers()
        {
            {
                std::lock_guard<std::mutex> g(mu);
                stop = true;
            }
            cv.notify_all();
            for (auto &t : threads)
                t.join();
        }
        void run(uint32_t n, const std::function<void(uint32_t)> &fn)
        {
            std::lock_guard<std::mutex> one(callers);
            if (threads.empty())
                for (uint32_t i = 0; i < 3u; ++i)
                    threads.emplace_back([this] { work(); });
            {
                std::lock_guard<std::mutex> g(mu);
                job = &fn;
                count = n;
                next.store(0, std::memory_order_relaxed);
                busy = static_cast<uint32_t>(threads.size());
                ++generation;
            }
            cv.notify_all();
            for (uint32_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;)
                fn(i);
            std::unique_lock<std::mutex> g(mu);
            done.wait(g, [&] { return busy == 0u; });
        }

    private:
        void work()
        {
            uint64_t seen = 0;
            for (;;)
            {
                const std::function<void(uint32_t)> *fn;
                uint32_t n;
                {
                    std::unique_lock<std::mutex> g(mu);
                    cv.wait(g, [&] { return stop || generation != seen; });
                    if (stop)
                        return;
                    seen = generation;
                    fn = job;
                    n = count;
                }
                for (uint32_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;)
                    (*fn)(i);
                std::lock_guard<std::mutex> g(mu);
                if (--busy == 0u)
                    done.notify_one();
            }
        }
        std::mutex mu, callers;
        std::condition_variable cv, done;
        std::vector<std::thread> threads;
        const std::function<void(uint32_t)> *job = nullptr;
        uint32_t count = 0, busy = 0;
        uint64_t generation = 0;
        std::atomic<uint32_t> next{0};
        bool stop = false;
    };
    Helpers &helpers()
    {
        static Helpers h;
        return h;
    }

    // Bytes per block of a block compressed VkFormat (BC1, BC3, BC7), 0 for the 32-bit ones.
    uint32_t blockBytes(uint32_t format) { return format == 133u ? 8u : format == 137u || format == 145u ? 16u : 0u; }

    // Four texels into one. The colours weigh by their alpha, so a clear texel's colour (never seen at level 0) does not
    // show at the edge of what is seen; a little weight is left, for a texture whose alpha is not its visibility.
    inline void halve(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, uint8_t *o)
    {
        const uint32_t wa = a[3] + 1u, wb = b[3] + 1u, wc = c[3] + 1u, wd = d[3] + 1u, sum = wa + wb + wc + wd;
        const float inv = 1.0f / static_cast<float>(sum);
        for (uint32_t k = 0; k < 3u; ++k)
            o[k] = static_cast<uint8_t>(static_cast<float>(a[k] * wa + b[k] * wb + c[k] * wc + d[k] * wd) * inv + 0.5f);
        o[3] = static_cast<uint8_t>((sum - 4u + 2u) >> 2);
    }
    void halveRow(const uint8_t *r0, const uint8_t *r1, uint32_t srcW, uint8_t *o, uint32_t w)
    {
        for (uint32_t x = 0; x < w; ++x)
        {
            const uint32_t x0 = std::min(x * 2u, srcW - 1u) * 4u, x1 = std::min(x * 2u + 1u, srcW - 1u) * 4u;
            halve(r0 + x0, r0 + x1, r1 + x0, r1 + x1, o + x * 4u);
        }
    }

    struct Level
    {
        uint32_t w = 0, h = 0;
        size_t at = 0;           // where it starts in the image's data
        std::vector<uint8_t> px; // unpacked (not level 0)
    };

    // One block row of level dst (its four texel rows) from eight rows of the level before. Level 0 is unpacked here, two
    // block rows at a time, so the whole of it is never in memory unpacked.
    void halveBlockRow(const Image &img, uint32_t bb, const Level &src, Level &dst, bool first, uint32_t by,
                       std::vector<uint8_t> &tmp)
    {
        const uint8_t *s = first && bb == 0u ? img.data.data() : src.px.data();
        uint32_t pitch = src.w, sy0 = 0;
        if (first && bb != 0u)
        {
            const uint32_t bw = (src.w + 3u) / 4u, bh = (src.h + 3u) / 4u;
            pitch = bw * 4u;
            sy0 = by * 8u;
            tmp.resize(static_cast<size_t>(pitch) * 8u * 4u);
            for (uint32_t k = 0; k < 2u; ++k)
            {
                const uint32_t sb = std::min(by * 2u + k, bh - 1u);
                for (uint32_t bx = 0; bx < bw; ++bx)
                {
                    uint8_t px[64];
                    decodeBlock(img.vkFormat, img.data.data() + (static_cast<size_t>(sb) * bw + bx) * bb, px);
                    for (uint32_t y = 0; y < 4u; ++y)
                        std::memcpy(tmp.data() + (static_cast<size_t>(k * 4u + y) * pitch + bx * 4u) * 4u, px + y * 16u, 16);
                }
            }
            s = tmp.data();
        }
        const uint32_t y0 = by * 4u, y1 = std::min(y0 + 4u, dst.h);
        for (uint32_t y = y0; y < y1; ++y)
        {
            const uint32_t a = std::min(y * 2u, src.h - 1u) - sy0, b = std::min(y * 2u + 1u, src.h - 1u) - sy0;
            halveRow(s + static_cast<size_t>(a) * pitch * 4u, s + static_cast<size_t>(b) * pitch * 4u, src.w,
                     dst.px.data() + static_cast<size_t>(y) * dst.w * 4u, dst.w);
        }
    }

    // A clear texel has no colour of its own to show, but the filter mixes it in at the edge of what is seen: it takes the
    // colour of the level below it, where its surroundings are averaged (that level filled before).
    void fillClear(Level &l, const Level &below, uint32_t y0, uint32_t y1)
    {
        for (uint32_t y = y0; y < y1; ++y)
        {
            uint8_t *p = l.px.data() + static_cast<size_t>(y) * l.w * 4u;
            const uint8_t *q = below.px.data() + static_cast<size_t>(std::min(y >> 1, below.h - 1u)) * below.w * 4u;
            for (uint32_t x = 0; x < l.w; ++x, p += 4)
                if (p[3] == 0u)
                    std::memcpy(p, q + std::min(x >> 1, below.w - 1u) * 4u, 3);
        }
    }

    // One block row of a level packed into the image's data.
    void packBlockRow(Image &img, uint32_t bb, const Level &dst, uint32_t by)
    {
        const uint32_t y0 = by * 4u, y1 = std::min(y0 + 4u, dst.h);
        uint8_t *out = img.data.data() + dst.at;
        if (bb == 0u)
        {
            const size_t from = static_cast<size_t>(y0) * dst.w * 4u;
            std::memcpy(out + from, dst.px.data() + from, static_cast<size_t>(y1 - y0) * dst.w * 4u);
            return;
        }
        const uint32_t bw = (dst.w + 3u) / 4u;
        for (uint32_t bx = 0; bx < bw; ++bx)
        {
            uint8_t px[64];
            for (uint32_t y = 0; y < 4u; ++y)
                for (uint32_t x = 0; x < 4u; ++x)
                {
                    const size_t from = static_cast<size_t>(std::min(y0 + y, dst.h - 1u)) * dst.w + std::min(bx * 4u + x, dst.w - 1u);
                    std::memcpy(px + (y * 4u + x) * 4u, dst.px.data() + from * 4u, 4);
                }
            encodeBlock(img.vkFormat, px, out + (static_cast<size_t>(by) * bw + bx) * bb);
        }
    }
} // namespace

void buildMips(Image &img)
{
    const uint32_t bb = blockBytes(img.vkFormat);
    if (img.levels != 1u || (bb == 0u && img.vkFormat != 37u && img.vkFormat != 44u))
        return;
    std::vector<Level> lv(1);
    lv[0].w = img.width;
    lv[0].h = img.height;
    size_t total = img.data.size();
    while (std::min(lv.back().w, lv.back().h) >= 8u)
    {
        Level l;
        l.w = lv.back().w >> 1;
        l.h = lv.back().h >> 1;
        l.at = total;
        l.px.resize(static_cast<size_t>(l.w) * l.h * 4u);
        total += bb ? static_cast<size_t>((l.w + 3u) / 4u) * ((l.h + 3u) / 4u) * bb : l.px.size();
        lv.push_back(std::move(l));
    }
    img.data.resize(total);
    // Each step over a level's block rows, shared between the cores when the level is large.
    auto overRows = [](const Level &level, auto &&fn)
    {
        const uint32_t rows = (level.h + 3u) / 4u;
        if (static_cast<size_t>(level.w) * level.h < 128u * 128u)
        {
            fn(0u, rows);
            return;
        }
        constexpr uint32_t kStep = 8u;
        helpers().run((rows + kStep - 1u) / kStep, [&](uint32_t j) { fn(j * kStep, std::min(rows, (j + 1u) * kStep)); });
    };
    for (size_t l = 1; l < lv.size(); ++l)
        overRows(lv[l], [&](uint32_t from, uint32_t to)
        {
            std::vector<uint8_t> tmp;
            for (uint32_t by = from; by < to; ++by)
                halveBlockRow(img, bb, lv[l - 1u], lv[l], l == 1u, by, tmp);
        });
    for (size_t l = lv.size() - 1u; l-- > 1u && img.minAlpha == 0;)
        fillClear(lv[l], lv[l + 1u], 0u, lv[l].h);
    for (size_t l = 1; l < lv.size(); ++l)
    {
        const Level &dst = lv[l];
        overRows(dst, [&](uint32_t from, uint32_t to)
        {
            for (uint32_t by = from; by < to; ++by)
                packBlockRow(img, bb, dst, by);
        });
        img.offsets.push_back(dst.at);
        ++img.levels;
        // (An average lies between its texels; the packing may round a step below.)
        if (img.minAlpha > 0)
        {
            Image low;
            low.vkFormat = img.vkFormat;
            low.levels = 1;
            low.offsets.assign(1, 0);
            const size_t end = l + 1u < lv.size() ? lv[l + 1u].at : total;
            low.data.assign(img.data.begin() + static_cast<std::ptrdiff_t>(dst.at), img.data.begin() + static_cast<std::ptrdiff_t>(end));
            img.minAlpha = std::min(img.minAlpha, imageMinAlpha(low));
        }
    }
}

namespace
{
    // The kept levels' file: this header, then the levels below level 0 as buildMips left them in the image's data.
    // A change to what buildMips or the block packing gives must raise the version (the old files are then made
    // anew).
    constexpr uint32_t kMipCacheMagic = 0x504D4C54u; // "TLMP"
    constexpr uint32_t kMipCacheVersion = 1u;
    struct MipFileHeader
    {
        uint32_t magic, version, vkFormat, width, height, levels;
        int32_t minAlpha;
        uint32_t pad;
        uint64_t sourceSize, sourceHash, bytes; // (level 0's data: its size and XXH3)
    };
    // The sizes buildMips gives the levels below level 0 (the same halving, down to 4 texels on the shorter side).
    size_t lowerLevels(const Image &img, std::vector<size_t> &offsets)
    {
        const uint32_t bb = blockBytes(img.vkFormat);
        if (bb == 0u && img.vkFormat != 37u && img.vkFormat != 44u)
            return 0;
        size_t total = 0;
        uint32_t w = img.width, h = img.height;
        while (std::min(w, h) >= 8u)
        {
            w >>= 1;
            h >>= 1;
            offsets.push_back(img.data.size() + total);
            total += bb ? static_cast<size_t>((w + 3u) / 4u) * ((h + 3u) / 4u) * bb : static_cast<size_t>(w) * h * 4u;
        }
        return total;
    }
} // namespace

bool loadPrepared(const std::string &path, bool mips, const std::string &cacheFolder, Image &img, std::string &why, bool &kept)
{
    kept = false;
    if (!loadImageFile(path, img, why))
        return false;
    if (!mips || img.levels != 1u)
        return true;
    std::vector<size_t> offsets;
    const size_t lower = lowerLevels(img, offsets);
    if (lower == 0u)
        return true;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path source(path);
    MipFileHeader want{};
    fs::path file;
    if (!cacheFolder.empty())
    {
        want.magic = kMipCacheMagic;
        want.version = kMipCacheVersion;
        want.vkFormat = img.vkFormat;
        want.width = img.width;
        want.height = img.height;
        want.levels = static_cast<uint32_t>(offsets.size());
        // By what the image holds, not by where or when its file was written: a game folder copied to another
        // computer keeps its levels, and a pack's new image of the same name gets new ones.
        want.sourceSize = img.data.size();
        want.sourceHash = XXH3_64bits(img.data.data(), img.data.size());
        want.bytes = lower;
        file = fs::path(cacheFolder) / (source.stem().string() + ".mip");
        if (std::FILE *f = std::fopen(file.string().c_str(), "rb"))
        {
            MipFileHeader have{};
            const size_t level0 = img.data.size();
            bool ok = std::fread(&have, sizeof(have), 1, f) == 1u;
            want.minAlpha = have.minAlpha; // (the one thing the file tells; the rest must be as asked)
            ok = ok && std::memcmp(&have, &want, sizeof(have)) == 0 && have.minAlpha >= 0 && have.minAlpha <= img.minAlpha;
            if (ok)
            {
                img.data.resize(level0 + lower);
                ok = std::fread(img.data.data() + level0, 1, lower, f) == lower && std::fgetc(f) == EOF;
            }
            std::fclose(f);
            if (ok)
            {
                img.offsets.insert(img.offsets.end(), offsets.begin(), offsets.end());
                img.levels += static_cast<uint32_t>(offsets.size());
                img.minAlpha = have.minAlpha;
                kept = true;
                return true;
            }
            img.data.resize(level0); // (a file of another version or image, or a broken one: made anew below)
        }
    }
    const size_t level0 = img.data.size();
    buildMips(img);
    if (!file.empty() && img.levels == 1u + offsets.size() && img.data.size() == level0 + lower)
    {
        // Written under another name and renamed, so a file that is there is whole (two loader threads, or a session
        // that ended in the middle).
        want.minAlpha = img.minAlpha;
        const fs::path tmp = fs::path(file.string() + "." + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id())) + ".tmp");
        if (std::FILE *f = std::fopen(tmp.string().c_str(), "wb"))
        {
            const bool ok = std::fwrite(&want, sizeof(want), 1, f) == 1u && std::fwrite(img.data.data() + level0, 1, lower, f) == lower;
            if (std::fclose(f) == 0 && ok)
                fs::rename(tmp, file, ec);
            else
                ec = std::make_error_code(std::errc::io_error);
            if (ec)
                fs::remove(tmp, ec);
        }
    }
    return true;
}

std::string mipCacheFolder()
{
    std::error_code ec;
    const std::filesystem::path folder = std::filesystem::current_path(ec) / "cache" / "texpack";
    std::filesystem::create_directories(folder, ec);
    return ec ? std::string() : folder.string();
}

size_t preparePack(const std::string &packFolder, const std::string &cacheFolder, void (*progress)(size_t, size_t))
{
    Pack pack;
    pack.load(packFolder);
    std::vector<const std::string *> paths;
    for (const auto &f : pack.files)
        paths.push_back(&f.second);
    std::atomic<size_t> next{0}, made{0}, done{0};
    auto work = [&]
    {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < paths.size();)
        {
            Image img;
            std::string why;
            bool kept = false;
            if (loadPrepared(*paths[i], true, cacheFolder, img, why, kept) && !kept && img.levels > 1u)
                made.fetch_add(1, std::memory_order_relaxed);
            done.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 0, n = std::max(std::thread::hardware_concurrency(), 2u) - 1u; i < n; ++i)
        threads.emplace_back(work);
    while (done.load(std::memory_order_relaxed) < paths.size())
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (progress)
            progress(done.load(std::memory_order_relaxed), paths.size());
    }
    for (std::thread &t : threads)
        t.join();
    return made.load();
}
} // namespace texrep
