// [legendia] What the files GS (the frontend) is written in share (the list stands at the top of gs_frontend.cpp): the
// packed GIF packet's walk, a vertex put and copied, and the GS dump and raw stream's state and helpers. Those were
// in a namespace without a name while one file used them; here they are inline, so that the files share one state.
#pragma once

#include "pc/text/text_item.h"
#include <bitset>
#include "pc/model/model_group.h"
#include "pc/model/model_draw.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "ps2_log.h"
#include "runtime/ps2_memory.h"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <immintrin.h>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>
#include <iostream>
#include <sstream>

namespace
{
    static constexpr uint32_t kHostFrameWidth = 640u;

    GSPrimReg decodePrimRegister(uint64_t value)
    {
        GSPrimReg prim{};
        prim.type = static_cast<GSPrimType>(value & 0x7u);
        prim.iip = ((value >> 3) & 1u) != 0u;
        prim.tme = ((value >> 4) & 1u) != 0u;
        prim.fge = ((value >> 5) & 1u) != 0u;
        prim.abe = ((value >> 6) & 1u) != 0u;
        prim.aa1 = ((value >> 7) & 1u) != 0u;
        prim.fst = ((value >> 8) & 1u) != 0u;
        prim.ctxt = ((value >> 9) & 1u) != 0u;
        prim.fix = ((value >> 10) & 1u) != 0u;
        return prim;
    }

    static inline uint64_t loadLE64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }

    struct PackedGifPacketTag
    {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        uint32_t payloadOffset = 0u;
        uint32_t nloop = 0u;
        uint32_t nreg = 0u;
        uint8_t regs[16]{};
    };

    template <typename Visitor>
    bool visitPackedGifPacket(const uint8_t *data, uint32_t sizeBytes, Visitor &&visitor)
    {
        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            PackedGifPacketTag tag{};
            tag.lo = loadLE64(data + offset);
            tag.hi = loadLE64(data + offset + 8u);

            const uint8_t flg = static_cast<uint8_t>((tag.lo >> 58u) & 0x3u);
            if (flg != GIF_FMT_PACKED)
                return false;

            tag.nloop = static_cast<uint32_t>(tag.lo & 0x7FFFu);
            tag.nreg = static_cast<uint32_t>((tag.lo >> 60u) & 0xFu);
            if (tag.nreg == 0u)
                tag.nreg = 16u;

            const uint64_t payloadBytes64 =
                static_cast<uint64_t>(tag.nloop) * static_cast<uint64_t>(tag.nreg) * 16ull;
            if (payloadBytes64 > 0xFFFFFFFFull)
                return false;

            offset += 16u;
            const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);
            if (payloadBytes > sizeBytes - offset)
                return false;

            tag.payloadOffset = offset;
            for (uint32_t i = 0u; i < tag.nreg; ++i)
                tag.regs[i] = static_cast<uint8_t>((tag.hi >> (i * 4u)) & 0xFu);

            if (!visitor(tag))
                return false;

            offset += payloadBytes;
        }

        return offset == sizeBytes;
    }

    bool validatePackedGifPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        return visitPackedGifPacket(data, sizeBytes, [](const PackedGifPacketTag &)
                                    { return true; });
    }

    std::atomic<uint32_t> s_debugGifPacketCount{0};
    std::atomic<uint32_t> s_debugGsRegisterCount{0};
    std::atomic<uint32_t> s_debugGsPackedVertexCount{0};
    std::atomic<uint32_t> s_debugGsVertexKickCount{0};
    std::atomic<uint32_t> s_debugCopyRegCount{0};
    std::atomic<uint32_t> s_debugTexaWriteCount{0};
    std::atomic<uint32_t> s_debugCvFontUploadCount{0};
    std::atomic<uint32_t> s_debugLocalCopyCount{0};
}

// [legendia] Writes a vertex in three stores (x y z | r g b a q s t | u v fog: 16 + 16 + 8 bytes), the pieces copyVertex
// reads: fields stored one by one and then read back as one vector stalled on store forwarding. The attributes come
// from words written whole (m_curRgba, m_curSt, m_curUv) for the same reason.
static inline void putVertex(GSVertex &vtx, float x, float y, double z, uint32_t rgba, float q, uint64_t st, uint32_t uv, uint8_t fog)
{
    static_assert(offsetof(GSVertex, y) == 4 && offsetof(GSVertex, z) == 8 && offsetof(GSVertex, r) == 16 &&
                      offsetof(GSVertex, g) == 17 && offsetof(GSVertex, b) == 18 && offsetof(GSVertex, a) == 19 &&
                      offsetof(GSVertex, q) == 20 && offsetof(GSVertex, s) == 24 && offsetof(GSVertex, t) == 28 &&
                      offsetof(GSVertex, u) == 32 && offsetof(GSVertex, v) == 34 && offsetof(GSVertex, fog) == 36 &&
                      sizeof(GSVertex) == 40,
                  "GSVertex layout");
    uint32_t xb, yb, qb;
    uint64_t zb;
    std::memcpy(&xb, &x, 4);
    std::memcpy(&yb, &y, 4);
    std::memcpy(&qb, &q, 4);
    std::memcpy(&zb, &z, 8);
    const __m128i a = _mm_set_epi64x(static_cast<long long>(zb), static_cast<long long>(xb | (static_cast<uint64_t>(yb) << 32)));
    const __m128i b = _mm_set_epi64x(static_cast<long long>(st), static_cast<long long>(rgba | (static_cast<uint64_t>(qb) << 32)));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&vtx.x), a);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&vtx.r), b);
    const uint64_t c = uv | (static_cast<uint64_t>(fog) << 32);
    std::memcpy(&vtx.u, &c, 8);
}

// [legendia] A vertex copy in the pieces putVertex writes (16 + 16 + 8 bytes), so each load forwards from one store. The
// compiler barriers keep the loads apart: clang otherwise merges the two 16-byte loads into one 32-byte load (as it does
// for a plain struct copy), which cannot forward from two stores, while it splits a 32-byte unaligned store in two.
static inline void copyVertex(GSVertex &dst, const GSVertex &src)
{
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&src.x));
    __asm__ volatile("" ::: "memory");
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&src.r));
    __asm__ volatile("" ::: "memory");
    uint64_t c;
    std::memcpy(&c, &src.u, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&dst.x), a);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(&dst.r), b);
    std::memcpy(&dst.u, &c, 8);
}

// [legendia] PS2X_GS_DUMP (see gs_frontend.h). The dump records what the GS receives, as GIF packets: the packets
// themselves, and the few register writes and image uploads that reach it outside a packet, rebuilt as packets.
extern uint64_t g_legendiaRawStreamHash; // gs_frontend_dump.cpp
// Only with the hash log on (PS2X_RAM_HASH_EVERY, as [gshash]): hashing every packet costs the feed thread ~3 %.
inline const bool g_legendiaRawHashOn = std::getenv("PS2X_RAM_HASH_EVERY") != nullptr;

namespace gs_frontend_detail
{
    struct LegendiaGsDump
    {
        std::string dir;
        uint64_t first = 0, count = 0;
        uint64_t every = 0;  // [legendia] with every: a dump of count vblanks every `every` vblanks, in <base>/vNNNNNN
        std::string base;
        bool configured = false;
        std::FILE *file = nullptr;
        uint64_t frame = 0; // vblanks written since the start
        uint64_t clears = 0;
        std::vector<uint8_t> vram;
    };

    inline LegendiaGsDump &gsDump()
    {
        static LegendiaGsDump d = []()
        {
            LegendiaGsDump r;
            if (const char *v = std::getenv("PS2X_GS_DUMP"))
            {
                const std::string text(v);
                const size_t c1 = text.find(',');
                const size_t c2 = c1 == std::string::npos ? c1 : text.find(',', c1 + 1);
                if (c2 != std::string::npos)
                {
                    r.dir = text.substr(0, c1);
                    r.first = std::strtoull(text.c_str() + c1 + 1, nullptr, 10);
                    r.count = std::strtoull(text.c_str() + c2 + 1, nullptr, 10);
                    r.configured = r.count != 0u;
                    const size_t c3 = text.find(',', c2 + 1);
                    if (c3 != std::string::npos)
                    {
                        r.every = std::strtoull(text.c_str() + c3 + 1, nullptr, 10);
                        r.base = r.dir;
                        char sub[32];
                        std::snprintf(sub, sizeof(sub), "/v%06llu", static_cast<unsigned long long>(r.first));
                        r.dir = r.base + sub;
                    }
                }
            }
            return r;
        }();
        return d;
    }

    inline void dumpWrite(const void *data, size_t size)
    {
        if (gsDump().file)
            std::fwrite(data, 1, size, gsDump().file);
    }
    template <typename T>
    void dumpPut(T v)
    {
        dumpWrite(&v, sizeof(v));
    }

    inline GSRasterBackend *g_rawSink = nullptr; // [legendia] the backend when it WantsRawStream (set under the GS state mutex)

    inline bool rawActive()
    {
        return gsDump().file || g_rawSink;
    }

    // The frontend takes every packet as starting with a GIF tag and drops what a tag announces beyond the packet's
    // end (GifArbiter and the DMA paths hand over IMAGE transfers in slices, each with its own tag: e.g. the setup
    // chunk ends with an IMAGE tag for 1280 qwords and no data, and the next packet repeats the tag with the data).
    // A GS that keeps tag state across packets, as paraLLEl-GS and the hardware do, would read the next packet's tag
    // as image data. So the raw stream gets the same meaning: the last tag's NLOOP is cut to the loops the packet
    // holds. Returns the bytes to pass on (whole qwords).
    // [legendia] Write false: only finds out whether the packet needs a change (the return value is then 0 when it
    // does, else the size it keeps), so dumpTransfer copies only the rare packet whose last tag is cut.
    template <bool Write = true>
    uint32_t normalizeGifPacketT(std::conditional_t<Write, uint8_t *, const uint8_t *> data, uint32_t sizeBytes)
    {
        uint32_t off = 0;
        while (off + 16u <= sizeBytes)
        {
            uint64_t lo;
            std::memcpy(&lo, data + off, 8);
            const uint32_t tagAt = off;
            off += 16u;
            const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu);
            const uint32_t flg = static_cast<uint32_t>((lo >> 58) & 3u);
            uint32_t nreg = static_cast<uint32_t>((lo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;
            const uint32_t left = sizeBytes - off;
            uint32_t loops = nloop;
            uint32_t bytes;
            if (flg == 0u)
            {
                loops = std::min<uint32_t>(nloop, left / (nreg * 16u));
                bytes = loops * nreg * 16u;
            }
            else if (flg == 1u)
            {
                auto need = [&](uint32_t n) { return ((n * nreg + 1u) / 2u) * 16u; };
                while (loops > 0u && need(loops) > left)
                    --loops;
                bytes = need(loops);
            }
            else
            {
                loops = std::min<uint32_t>(nloop, left / 16u);
                bytes = loops * 16u;
            }
            if (loops != nloop)
            {
                if constexpr (!Write)
                    return 0u;
                else
                {
                    lo = (lo & ~0x7FFFull) | loops;
                    std::memcpy(data + tagAt, &lo, 8);
                    return off + bytes;
                }
            }
            off += bytes;
        }
        return off > sizeBytes ? sizeBytes & ~15u : off;
    }
    inline uint32_t normalizeGifPacket(uint8_t *data, uint32_t sizeBytes) { return normalizeGifPacketT<true>(data, sizeBytes); }

    // A GIF packet as the GS received it: to the dump (transfer packet on GIF path index 2, path 3; paraLLEl-GS keeps a
    // tag state per path index) and to a backend that renders from the raw stream.
    // [legendia] A frontend run inside a renderer's own thread (the PC renderer's, gs_parallel_worker.cpp) is not the
    // game's: it never forwards packets to the raw sink (that is the renderer itself) or writes the GS dump.
    inline thread_local bool t_innerFrontend = false;

    inline void dumpTransfer(const uint8_t *dataIn, uint32_t sizeBytes)
    {
        if (sizeBytes < 16u || t_innerFrontend || !rawActive())
            return;
        sizeBytes &= ~15u;
        // [legendia] Most packets are whole: passed on as they are; only a cut one is copied and its tag fixed.
        const uint8_t *data = dataIn;
        if (const uint32_t whole = normalizeGifPacketT<false>(dataIn, sizeBytes); whole != 0u)
            sizeBytes = whole;
        else
        {
            static thread_local std::vector<uint8_t> scratch;
            scratch.assign(dataIn, dataIn + sizeBytes);
            sizeBytes = normalizeGifPacket(scratch.data(), sizeBytes);
            data = scratch.data();
        }
        if (sizeBytes == 0u)
            return;
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
            {
                uint64_t h = g_legendiaRawStreamHash;
                for (uint32_t i = 0; i < sizeBytes; i += 8u)
                {
                    uint64_t w;
                    std::memcpy(&w, data + i, 8);
                    h = (h ^ w) * 1099511628211ull;
                }
                g_legendiaRawStreamHash = h;
            }
            g_rawSink->RawPacket(data, sizeBytes);
        }
        if (!gsDump().file)
            return;
        dumpPut<uint8_t>(0u);
        dumpPut<uint8_t>(2u);
        dumpPut<uint32_t>(sizeBytes);
        dumpWrite(data, sizeBytes);
    }

    inline void dumpAdWrites(const uint8_t *regs, const uint64_t *values, uint32_t n)
    {
        std::vector<uint64_t> q;
        q.reserve(2u + 2u * n);
        q.push_back(static_cast<uint64_t>(n) | (1ull << 15) | (1ull << 60)); // NLOOP n, EOP, PACKED, NREG 1
        q.push_back(0xEull);                                                  // A+D
        for (uint32_t i = 0; i < n; ++i)
        {
            q.push_back(values[i]);
            q.push_back(regs[i]);
        }
        dumpTransfer(reinterpret_cast<const uint8_t *>(q.data()), static_cast<uint32_t>(q.size() * 8u));
    }

    inline void dumpImage(const uint8_t *data, uint32_t sizeBytes)
    {
        std::vector<uint8_t> packet;
        uint32_t done = 0;
        while (done < sizeBytes)
        {
            const uint32_t qwords = std::min<uint32_t>((sizeBytes - done + 15u) / 16u, 0x7FFFu);
            const uint32_t bytes = std::min<uint32_t>(qwords * 16u, sizeBytes - done);
            const bool last = done + bytes >= sizeBytes;
            const uint64_t tag[2] = {static_cast<uint64_t>(qwords) | (last ? (1ull << 15) : 0ull) | (2ull << 58), 0ull};
            packet.assign(16u + qwords * 16u, 0u);
            std::memcpy(packet.data(), tag, 16u);
            std::memcpy(packet.data() + 16u, data + done, bytes);
            dumpTransfer(packet.data(), static_cast<uint32_t>(packet.size()));
            done += bytes;
        }
    }
}
using namespace gs_frontend_detail;
