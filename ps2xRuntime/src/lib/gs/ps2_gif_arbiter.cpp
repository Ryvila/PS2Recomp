#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/legendia/frame_interpolation.h"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <atomic>

int g_legendiaFindzHits = 0; // [legendia] debug, see PS2X_GIF_FINDZ

GifArbiter::GifArbiter(ProcessPacketFn processFn)
    : m_processFn(std::move(processFn))
{
}

bool GifArbiter::isImagePacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16u)
        return false;

    uint64_t tagLo = 0;
    std::memcpy(&tagLo, data, sizeof(tagLo));
    const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
    // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
    return flg == 2u || flg == 3u;
}

void GifArbiter::processNow(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16 || !m_processFn)
        return;
    debugFindZ(pathId, data, sizeBytes);
    m_processFn(data, sizeBytes);
}

void GifArbiter::submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl)
{
    if (!data || sizeBytes < 16 || !m_processFn)
        return;
    debugFindZ(pathId, data, sizeBytes);
    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path2DirectHl = (pathId == GifPathId::Path2) && path2DirectHl;
    pkt.path3Image = (pathId == GifPathId::Path3) && isImagePacket(data, sizeBytes);
    pkt.target = static_cast<uint8_t>(legendia_interp::target());
    pkt.data.resize(sizeBytes);
    std::memcpy(pkt.data.data(), data, sizeBytes);
    m_queue.push_back(std::move(pkt));
}

void GifArbiter::debugFindZ(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes)
{

    {
        // [legendia] debug: PS2X_GIF_FINDZ=<hex> logs the path and first qwords of packets holding that 32-bit value
        // at a packed XYZ2 Z position (offset 8 of a qword).
        static const uint32_t s_findZ = []()
        {
            const char *v = std::getenv("PS2X_GIF_FINDZ");
            return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : 0u;
        }();
        static int s_findCount = 0;
        static const uint64_t s_findFrom = []()
        {
            const char *v = std::getenv("PS2X_GIF_FINDZ_FROM");
            return v ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) : 0ull;
        }();
        extern std::atomic<uint64_t> g_legendiaFrame;
        if (s_findZ != 0u && s_findCount < 40 && !isImagePacket(data, sizeBytes) &&
            g_legendiaFrame.load(std::memory_order_relaxed) >= s_findFrom)
        {
            // Walk the GIF tags: a packed XYZ2 that kicks (ADC=0) with z >= 0x80000000.
            uint32_t hitOff = UINT32_MAX;
            for (uint32_t pos = 0u; pos + 16u <= sizeBytes && hitOff == UINT32_MAX;)
            {
                uint64_t tagLo = 0, tagHi = 0;
                std::memcpy(&tagLo, data + pos, 8u);
                std::memcpy(&tagHi, data + pos + 8u, 8u);
                const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
                const uint32_t flg = static_cast<uint32_t>((tagLo >> 58) & 3u);
                uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
                if (nreg == 0u)
                    nreg = 16u;
                pos += 16u;
                if (flg == 0u)
                {
                    for (uint32_t l = 0u; l < nloop && pos + 16u <= sizeBytes; ++l)
                        for (uint32_t r = 0u; r < nreg && pos + 16u <= sizeBytes; ++r, pos += 16u)
                        {
                            if (((tagHi >> (4u * r)) & 0xFu) != 5u)
                                continue;
                            uint64_t hi = 0;
                            std::memcpy(&hi, data + pos + 8u, 8u);
                            if (((hi >> 47) & 1u) == 0u && (hi & 0x80000000u) != 0u && hitOff == UINT32_MAX)
                                hitOff = pos;
                        }
                }
                else if (flg == 1u)
                    pos += ((nloop * nreg + 1u) / 2u) * 16u;
                else
                    pos += nloop * 16u;
            }
            if (hitOff != UINT32_MAX)
            {
                const uint32_t off = hitOff;
                ++s_findCount;
                extern int g_legendiaFindzHits;
                ++g_legendiaFindzHits;
                std::fprintf(stderr, "[gif:findz] f=%llu path=%u size=%u at=%u qw:",
                             static_cast<unsigned long long>(g_legendiaFrame.load()), static_cast<unsigned>(pathId), sizeBytes, off);
                for (uint32_t q = (off / 16u > 40u ? off / 16u - 40u : 0u); q < std::min<uint32_t>(sizeBytes / 16u, off / 16u + 24u); ++q)
                {
                    uint64_t lo = 0, hi = 0;
                    std::memcpy(&lo, data + q * 16u, 8u);
                    std::memcpy(&hi, data + q * 16u + 8u, 8u);
                    std::fprintf(stderr, " %016llx_%016llx", static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
                }
                std::fprintf(stderr, "\n");
            }
        }
    }
}

void GifArbiter::drain()
{
    if (!m_processFn)
        return;

    std::stable_sort(m_queue.begin(), m_queue.end(),
                     [](const GifArbiterPacket &a, const GifArbiterPacket &b)
                     {
                         // DIRECTHL cannot preempt PATH3 IMAGE transfers.
                         if (a.path2DirectHl != b.path2DirectHl || a.path3Image != b.path3Image)
                         {
                             if (a.path3Image && b.path2DirectHl)
                                 return true;
                             if (a.path2DirectHl && b.path3Image)
                                 return false;
                         }
                         return pathPriority(a.pathId) < pathPriority(b.pathId);
                     });

    for (size_t i = 0; i < m_queue.size(); ++i)
    {
        auto &pkt = m_queue[i];
        if (!pkt.data.empty())
        {
            legendia_interp::ScopedTarget target(static_cast<legendia_interp::Target>(pkt.target));
            m_processFn(pkt.data.data(), static_cast<uint32_t>(pkt.data.size()));
        }
    }
    m_queue.clear();
}

uint8_t GifArbiter::pathPriority(GifPathId id)
{
    return static_cast<uint8_t>(id);
}
