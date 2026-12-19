#pragma once
// [legendia] A texture pack's images asked for ahead (preload.cpp).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "texture_pack.h"

namespace texrep
{
    struct DiscRead
    {
        uint32_t lsn = 0, sectors = 0;
    };
    // The drive's hook (ps2x/iop/host_clock.h setDiscReadHook), on the thread that reads: the read is noted for the
    // renderer.
    void noteDiscRead(unsigned lsn, unsigned sectors);
    // The reads noted since the last call (the renderer's thread).
    void takeDiscReads(std::vector<DiscRead> &out);

    // What was learned: after a read that starts at this sector, the game drew these images (within kAheadWindow
    // vblanks). When the read comes again its images are asked of the loader at once, so they are there when the
    // game draws them. Each image has a score: up when a draw used it after the read, down when none did, dropped at
    // zero (a read that many screens follow, a sound effect, keeps only what really follows it).
    struct AheadEntry
    {
        Name name;
        uint32_t score = 0;
    };
    using AheadMap = std::unordered_map<uint32_t, std::vector<AheadEntry>>;
    constexpr uint64_t kAheadWindow = 600;  // vblanks (10 s)
    constexpr size_t kAheadKeys = 6;        // an image is learned for the last so many reads
    constexpr size_t kAheadPerKey = 512;    // images per read at most
    constexpr uint32_t kAheadScoreNew = 2, kAheadScoreMax = 3;
    // Kept between sessions (cache/texpack/ahead.map).
    void loadAhead(const std::string &file, AheadMap &map);
    void saveAhead(const std::string &file, const AheadMap &map);
} // namespace texrep
