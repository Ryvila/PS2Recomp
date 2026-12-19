// [legendia] A texture pack's images asked for ahead: what the game read from the disc tells what it is about to show.
#include "preload.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <mutex>

namespace texrep
{
namespace
{
    std::mutex g_readsMutex;
    std::vector<DiscRead> g_reads;
} // namespace

void noteDiscRead(unsigned lsn, unsigned sectors)
{
    std::lock_guard<std::mutex> g(g_readsMutex);
    if (g_reads.size() < 4096u) // (nobody takes them when the PC renderer or a pack is not in use)
        g_reads.push_back({lsn, sectors});
}

void takeDiscReads(std::vector<DiscRead> &out)
{
    std::lock_guard<std::mutex> g(g_readsMutex);
    out.insert(out.end(), g_reads.begin(), g_reads.end());
    g_reads.clear();
}

namespace
{
    constexpr uint32_t kAheadMagic = 0x48414C54u; // "TLAH"
    constexpr uint32_t kAheadVersion = 1u;
    struct AheadRecord
    {
        uint64_t tex, clut;
        uint32_t rw, rh, bits, score;
    };
} // namespace

void loadAhead(const std::string &file, AheadMap &map)
{
    std::FILE *f = std::fopen(file.c_str(), "rb");
    if (!f)
        return;
    uint32_t head[3] = {};
    if (std::fread(head, sizeof(head), 1, f) == 1u && head[0] == kAheadMagic && head[1] == kAheadVersion)
        for (uint32_t k = 0; k < head[2]; ++k)
        {
            uint32_t key[2] = {};
            if (std::fread(key, sizeof(key), 1, f) != 1u || key[1] > kAheadPerKey)
                break;
            std::vector<AheadRecord> recs(key[1]);
            if (key[1] && std::fread(recs.data(), sizeof(AheadRecord), recs.size(), f) != recs.size())
                break;
            std::vector<AheadEntry> &list = map[key[0]];
            for (const AheadRecord &r : recs)
            {
                AheadEntry e;
                e.name.tex = r.tex;
                e.name.clut = r.clut;
                e.name.rw = r.rw;
                e.name.rh = r.rh;
                e.name.bits = r.bits;
                e.score = std::min(r.score, kAheadScoreMax);
                list.push_back(e);
            }
        }
    std::fclose(f);
}

void saveAhead(const std::string &file, const AheadMap &map)
{
    // Under another name and renamed, so the file that is there is whole.
    const std::string tmp = file + ".tmp";
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f)
        return;
    uint32_t keys = 0;
    for (const auto &m : map)
        keys += m.second.empty() ? 0u : 1u;
    const uint32_t head[3] = {kAheadMagic, kAheadVersion, keys};
    bool ok = std::fwrite(head, sizeof(head), 1, f) == 1u;
    for (const auto &m : map)
    {
        if (m.second.empty())
            continue;
        const uint32_t key[2] = {m.first, static_cast<uint32_t>(m.second.size())};
        ok = ok && std::fwrite(key, sizeof(key), 1, f) == 1u;
        for (const AheadEntry &e : m.second)
        {
            const AheadRecord r{e.name.tex, e.name.clut, e.name.rw, e.name.rh, e.name.bits, e.score};
            ok = ok && std::fwrite(&r, sizeof(r), 1, f) == 1u;
        }
    }
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok)
        std::filesystem::rename(tmp, file, ec);
    if (!ok || ec)
        std::filesystem::remove(tmp, ec);
}
} // namespace texrep
