// [legendia] Blocks of 4 x 4 texels in the packs' compressed formats (BC1, BC3, BC7) unpacked, and packed again for an
// image's smaller levels (mip_chain.cpp).
#include "mip_chain.h"
#include "bc7_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace texrep
{
namespace
{
    constexpr uint32_t kBc3 = 137u, kBc7 = 145u; // VkFormat values (BC1 with alpha: 133)

    constexpr uint8_t kWeight2[4] = {0, 21, 43, 64};
    constexpr uint8_t kWeight3[8] = {0, 9, 18, 27, 37, 46, 55, 64};
    constexpr uint8_t kWeight4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

    struct Bc7Mode
    {
        uint8_t subsets, partitionBits, rotationBits, selectBits, colourBits, alphaBits, endpointP, sharedP, index1, index2;
    };
    constexpr Bc7Mode kModes[8] = {
        {3, 4, 0, 0, 4, 0, 1, 0, 3, 0}, {2, 6, 0, 0, 6, 0, 0, 1, 3, 0}, {3, 6, 0, 0, 5, 0, 0, 0, 2, 0}, {2, 6, 0, 0, 7, 0, 1, 0, 2, 0},
        {1, 0, 2, 1, 5, 6, 0, 0, 2, 3}, {1, 0, 2, 0, 7, 8, 0, 0, 2, 2}, {1, 0, 0, 0, 7, 7, 1, 0, 4, 0}, {2, 6, 0, 0, 5, 5, 1, 0, 2, 0}};

    struct BitReader
    {
        uint64_t lo, hi;
        uint32_t at = 0;
        explicit BitReader(const uint8_t *b)
        {
            std::memcpy(&lo, b, 8);
            std::memcpy(&hi, b + 8, 8);
        }
        uint32_t get(uint32_t n)
        {
            if (n == 0)
                return 0;
            const uint64_t v = at >= 64u ? hi >> (at - 64u) : at == 0u ? lo : (lo >> at) | (hi << (64u - at));
            at += n;
            return static_cast<uint32_t>(v) & ((1u << n) - 1u);
        }
    };
    struct BitWriter
    {
        uint64_t w[2] = {0, 0};
        uint32_t at = 0;
        void put(uint64_t v, uint32_t n)
        {
            if (at < 64u)
            {
                w[0] |= v << at;
                if (at + n > 64u)
                    w[1] |= v >> (64u - at);
            }
            else
                w[1] |= v << (at - 64u);
            at += n;
        }
    };

    inline uint8_t lerp64(uint32_t a, uint32_t b, uint32_t w) { return static_cast<uint8_t>(((64u - w) * a + w * b + 32u) >> 6); }

    void decodeBc7(const uint8_t *block, uint8_t out[64])
    {
        uint32_t mode = 0;
        while (mode < 8u && !((block[0] >> mode) & 1u))
            ++mode;
        if (mode == 8u)
        {
            std::memset(out, 0, 64);
            return;
        }
        const Bc7Mode &m = kModes[mode];
        BitReader r(block);
        r.at = mode + 1u;
        const uint32_t partition = r.get(m.partitionBits), rotation = r.get(m.rotationBits), select = r.get(m.selectBits);
        const uint32_t ends = m.subsets * 2u;
        uint32_t e[6][4];
        for (uint32_t c = 0; c < 3u; ++c)
            for (uint32_t i = 0; i < ends; ++i)
                e[i][c] = r.get(m.colourBits);
        for (uint32_t i = 0; i < ends; ++i)
            e[i][3] = m.alphaBits ? r.get(m.alphaBits) : 255u;
        uint32_t cb = m.colourBits, ab = m.alphaBits;
        if (m.endpointP || m.sharedP)
        {
            uint32_t p[6] = {};
            if (m.endpointP)
                for (uint32_t i = 0; i < ends; ++i)
                    p[i] = r.get(1);
            else
                for (uint32_t i = 0; i < m.subsets; ++i)
                    p[i * 2u] = p[i * 2u + 1u] = r.get(1);
            for (uint32_t i = 0; i < ends; ++i)
            {
                for (uint32_t c = 0; c < 3u; ++c)
                    e[i][c] = (e[i][c] << 1) | p[i];
                if (ab)
                    e[i][3] = (e[i][3] << 1) | p[i];
            }
            ++cb;
            if (ab)
                ++ab;
        }
        for (uint32_t i = 0; i < ends; ++i)
        {
            for (uint32_t c = 0; c < 3u; ++c)
                e[i][c] = ((e[i][c] << (8u - cb)) | (e[i][c] >> (2u * cb - 8u))) & 255u;
            if (ab)
                e[i][3] = ((e[i][3] << (8u - ab)) | (e[i][3] >> (2u * ab - 8u))) & 255u;
        }
        uint8_t subset[16] = {};
        uint32_t anchor1 = 99u, anchor2 = 99u;
        if (m.subsets == 2u)
        {
            for (uint32_t i = 0; i < 16u; ++i)
                subset[i] = static_cast<uint8_t>((kBc7Part2[partition] >> i) & 1u);
            anchor1 = kBc7Anchor2[partition];
        }
        else if (m.subsets == 3u)
        {
            for (uint32_t i = 0; i < 16u; ++i)
                subset[i] = static_cast<uint8_t>((kBc7Part3[partition] >> (2u * i)) & 3u);
            anchor1 = kBc7Anchor3a[partition];
            anchor2 = kBc7Anchor3b[partition];
        }
        auto weights = [](uint32_t bits) -> const uint8_t * { return bits == 2u ? kWeight2 : bits == 3u ? kWeight3 : kWeight4; };
        uint8_t w1[16], w2[16];
        for (uint32_t i = 0; i < 16u; ++i)
            w1[i] = weights(m.index1)[r.get(m.index1 - (i == 0u || i == anchor1 || i == anchor2 ? 1u : 0u))];
        const uint8_t *wc = w1, *wa = w1;
        if (m.index2)
        {
            for (uint32_t i = 0; i < 16u; ++i)
                w2[i] = weights(m.index2)[r.get(m.index2 - (i == 0u ? 1u : 0u))];
            (select ? wc : wa) = w2;
        }
        for (uint32_t i = 0; i < 16u; ++i)
        {
            const uint32_t *a = e[subset[i] * 2u], *b = e[subset[i] * 2u + 1u];
            uint8_t *o = out + i * 4u;
            for (uint32_t c = 0; c < 3u; ++c)
                o[c] = lerp64(a[c], b[c], wc[i]);
            o[3] = lerp64(a[3], b[3], wa[i]);
            if (rotation)
                std::swap(o[rotation - 1u], o[3]);
        }
    }

    void unpack565(uint32_t v, uint32_t c[3])
    {
        const uint32_t r = v >> 11, g = (v >> 5) & 63u, b = v & 31u;
        c[0] = (r << 3) | (r >> 2);
        c[1] = (g << 2) | (g >> 4);
        c[2] = (b << 3) | (b >> 2);
    }
    // The colour half of BC1 and BC3 (BC3 always has four colours).
    void decodeColour(const uint8_t *b, uint8_t out[64], bool bc1)
    {
        const uint32_t c0 = b[0] | (static_cast<uint32_t>(b[1]) << 8), c1 = b[2] | (static_cast<uint32_t>(b[3]) << 8);
        uint32_t a[3], d[3];
        unpack565(c0, a);
        unpack565(c1, d);
        uint8_t pal[4][4];
        const bool four = !bc1 || c0 > c1;
        for (uint32_t c = 0; c < 3u; ++c)
        {
            pal[0][c] = static_cast<uint8_t>(a[c]);
            pal[1][c] = static_cast<uint8_t>(d[c]);
            pal[2][c] = static_cast<uint8_t>(four ? (2u * a[c] + d[c]) / 3u : (a[c] + d[c]) / 2u);
            pal[3][c] = static_cast<uint8_t>(four ? (a[c] + 2u * d[c]) / 3u : 0u);
        }
        pal[0][3] = pal[1][3] = pal[2][3] = 255u;
        pal[3][3] = four ? 255u : 0u;
        uint32_t idx;
        std::memcpy(&idx, b + 4, 4);
        for (uint32_t i = 0; i < 16u; ++i)
            std::memcpy(out + i * 4u, pal[(idx >> (2u * i)) & 3u], 4);
    }
    void decodeBc3(const uint8_t *b, uint8_t out[64])
    {
        decodeColour(b + 8, out, false);
        const uint32_t a0 = b[0], a1 = b[1];
        uint8_t pal[8] = {b[0], b[1], 0, 0, 0, 0, 0, 255};
        const uint32_t n = a0 > a1 ? 7u : 5u;
        for (uint32_t i = 1; i < n; ++i)
            pal[i + 1u] = static_cast<uint8_t>(((n - i) * a0 + i * a1) / n);
        uint64_t idx = 0;
        std::memcpy(&idx, b + 2, 6);
        for (uint32_t i = 0; i < 16u; ++i)
            out[i * 4u + 3u] = pal[(idx >> (3u * i)) & 7u];
    }

    // ---- Packing. The block's colours as a line through their middle along the direction they vary most in (a few
    // steps of power iteration on the covariance), the ends fitted once more to the indices that gave.
    struct Texels
    {
        alignas(32) float c[4][16];
        float lo[4], hi[4]; // the line's ends
    };
    void load(const uint8_t rgba[64], Texels &t)
    {
        for (uint32_t i = 0; i < 16u; ++i)
            for (uint32_t k = 0; k < 4u; ++k)
                t.c[k][i] = rgba[i * 4u + k];
    }
    template <uint32_t N> void fitLine(Texels &t)
    {
        float mean[N], d[N][16], cov[N][N], axis[N];
        for (uint32_t k = 0; k < N; ++k)
        {
            float s = 0;
            for (uint32_t i = 0; i < 16u; ++i)
                s += t.c[k][i];
            mean[k] = s * (1.0f / 16.0f);
            for (uint32_t i = 0; i < 16u; ++i)
                d[k][i] = t.c[k][i] - mean[k];
        }
        for (uint32_t a = 0; a < N; ++a)
            for (uint32_t b = a; b < N; ++b)
            {
                float s = 0;
                for (uint32_t i = 0; i < 16u; ++i)
                    s += d[a][i] * d[b][i];
                cov[a][b] = cov[b][a] = s;
            }
        // (Start: the row of the channel that varies most, never at a right angle to the answer.)
        uint32_t best = 0;
        for (uint32_t k = 1; k < N; ++k)
            if (cov[k][k] > cov[best][best])
                best = k;
        for (uint32_t k = 0; k < N; ++k)
            axis[k] = cov[best][k];
        for (uint32_t it = 0; it < 4u; ++it)
        {
            float n[N], m = 1e-12f;
            for (uint32_t a = 0; a < N; ++a)
            {
                n[a] = 0;
                for (uint32_t b = 0; b < N; ++b)
                    n[a] += cov[a][b] * axis[b];
                m = std::max(m, std::fabs(n[a]));
            }
            for (uint32_t a = 0; a < N; ++a)
                axis[a] = n[a] / m;
        }
        float len = 1e-12f;
        for (uint32_t k = 0; k < N; ++k)
            len += axis[k] * axis[k];
        float p[16] = {}, lo = 1e30f, hi = -1e30f;
        for (uint32_t k = 0; k < N; ++k)
            for (uint32_t i = 0; i < 16u; ++i)
                p[i] += d[k][i] * axis[k];
        for (uint32_t i = 0; i < 16u; ++i)
        {
            lo = std::min(lo, p[i]);
            hi = std::max(hi, p[i]);
        }
        for (uint32_t k = 0; k < N; ++k)
        {
            t.lo[k] = std::clamp(mean[k] + axis[k] * lo / len, 0.0f, 255.0f);
            t.hi[k] = std::clamp(mean[k] + axis[k] * hi / len, 0.0f, 255.0f);
        }
    }
    // The ends that fit the texels best (least squares) when texel i lies at w[i] (0..1) from lo to hi.
    template <uint32_t N> bool refit(Texels &t, const float w[16])
    {
        float aa = 0, ab = 0, bb = 0;
        for (uint32_t i = 0; i < 16u; ++i)
        {
            aa += (1.0f - w[i]) * (1.0f - w[i]);
            ab += (1.0f - w[i]) * w[i];
            bb += w[i] * w[i];
        }
        const float det = aa * bb - ab * ab;
        if (det < 1e-3f)
            return false;
        for (uint32_t k = 0; k < N; ++k)
        {
            float x = 0, y = 0;
            for (uint32_t i = 0; i < 16u; ++i)
            {
                x += (1.0f - w[i]) * t.c[k][i];
                y += w[i] * t.c[k][i];
            }
            t.lo[k] = std::clamp((x * bb - y * ab) / det, 0.0f, 255.0f);
            t.hi[k] = std::clamp((y * aa - x * ab) / det, 0.0f, 255.0f);
        }
        return true;
    }

    // BC7 as mode 6: one line for the whole block, 7 + 1 bits per channel and 16 steps.
    struct Mode6
    {
        uint32_t e[2][4], p[2], idx[16];
        float err;
    };
    void mode6(const Texels &t, bool opaque, Mode6 &o)
    {
        float v[2][4];
        for (uint32_t s = 0; s < 2u; ++s)
        {
            const float *end = s ? t.hi : t.lo;
            float bestErr = 1e30f;
            for (uint32_t p = opaque ? 1u : 0u; p < 2u; ++p) // (opaque stays exactly 255)
            {
                uint32_t q[4];
                float err = 0;
                for (uint32_t k = 0; k < 4u; ++k)
                {
                    q[k] = static_cast<uint32_t>(std::clamp((end[k] - static_cast<float>(p)) * 0.5f + 0.5f, 0.0f, 127.0f));
                    const float d = static_cast<float>(q[k] * 2u + p) - end[k];
                    err += d * d;
                }
                if (err < bestErr)
                {
                    bestErr = err;
                    o.p[s] = p;
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        o.e[s][k] = q[k];
                        v[s][k] = static_cast<float>(q[k] * 2u + p);
                    }
                }
            }
        }
        float len = 0, pr[16] = {};
        for (uint32_t k = 0; k < 4u; ++k)
        {
            const float d = v[1][k] - v[0][k];
            len += d * d;
            for (uint32_t i = 0; i < 16u; ++i)
                pr[i] += (t.c[k][i] - v[0][k]) * d;
        }
        const float s = len > 0 ? 15.0f / len : 0.0f;
        float w[16];
        for (uint32_t i = 0; i < 16u; ++i)
        {
            o.idx[i] = static_cast<uint32_t>(std::clamp(pr[i] * s + 0.5f, 0.0f, 15.0f));
            w[i] = static_cast<float>(kWeight4[o.idx[i]]) * (1.0f / 64.0f);
        }
        o.err = 0;
        for (uint32_t k = 0; k < 4u; ++k)
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const float d = v[0][k] + (v[1][k] - v[0][k]) * w[i] - t.c[k][i];
                o.err += d * d;
            }
    }
    void encodeBc7(const uint8_t rgba[64], uint8_t *block)
    {
        Texels t;
        load(rgba, t);
        uint32_t minA = 255;
        for (uint32_t i = 0; i < 16u; ++i)
            minA = std::min<uint32_t>(minA, rgba[i * 4u + 3u]);
        const bool opaque = minA == 255u;
        fitLine<4>(t);
        if (opaque)
            t.lo[3] = t.hi[3] = 255.0f;
        Mode6 m;
        mode6(t, opaque, m);
        if (m.err > 16.0f)
        {
            float w[16];
            for (uint32_t i = 0; i < 16u; ++i)
                w[i] = static_cast<float>(kWeight4[m.idx[i]]) * (1.0f / 64.0f);
            if (refit<4>(t, w))
            {
                if (opaque)
                    t.lo[3] = t.hi[3] = 255.0f;
                Mode6 n;
                mode6(t, opaque, n);
                if (n.err < m.err)
                    m = n;
            }
        }
        if (m.idx[0] & 8u) // texel 0's index has three bits: the ends change places
        {
            std::swap(m.p[0], m.p[1]);
            for (uint32_t k = 0; k < 4u; ++k)
                std::swap(m.e[0][k], m.e[1][k]);
            for (uint32_t i = 0; i < 16u; ++i)
                m.idx[i] = 15u - m.idx[i];
        }
        BitWriter w;
        w.put(1u << 6, 7);
        for (uint32_t k = 0; k < 4u; ++k)
        {
            w.put(m.e[0][k], 7);
            w.put(m.e[1][k], 7);
        }
        w.put(m.p[0], 1);
        w.put(m.p[1], 1);
        w.put(m.idx[0], 3);
        for (uint32_t i = 1; i < 16u; ++i)
            w.put(m.idx[i], 4);
        std::memcpy(block, w.w, 16);
    }

    uint32_t pack565(const float c[3])
    {
        const auto q = [](float v, float n) { return static_cast<uint32_t>(std::clamp(v * n / 255.0f + 0.5f, 0.0f, n)); };
        return (q(c[0], 31.0f) << 11) | (q(c[1], 63.0f) << 5) | q(c[2], 31.0f);
    }
    struct Colour4
    {
        uint32_t c0, c1, bits;
        float err;
    };
    // Four colours between two 5:6:5 ends (c0 the larger); w: where each texel lies from c0 to c1.
    void colour4(const Texels &t, Colour4 &o, float w[16])
    {
        o.c0 = pack565(t.lo);
        o.c1 = pack565(t.hi);
        if (o.c0 < o.c1)
            std::swap(o.c0, o.c1);
        uint32_t a[3], b[3];
        unpack565(o.c0, a);
        unpack565(o.c1, b);
        float len = 0, pr[16] = {};
        for (uint32_t k = 0; k < 3u; ++k)
        {
            const float d = static_cast<float>(b[k]) - static_cast<float>(a[k]);
            len += d * d;
            for (uint32_t i = 0; i < 16u; ++i)
                pr[i] += (t.c[k][i] - static_cast<float>(a[k])) * d;
        }
        const float s = len > 0 ? 3.0f / len : 0.0f;
        static constexpr uint32_t kOrder[4] = {0, 2, 3, 1}; // the format's order: the ends, then the two between
        o.bits = 0;
        for (uint32_t i = 0; i < 16u; ++i)
        {
            const uint32_t step = static_cast<uint32_t>(std::clamp(pr[i] * s + 0.5f, 0.0f, 3.0f));
            w[i] = static_cast<float>(step) * (1.0f / 3.0f);
            o.bits |= kOrder[step] << (2u * i);
        }
        o.err = 0;
        for (uint32_t k = 0; k < 3u; ++k)
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const float d = static_cast<float>(a[k]) + (static_cast<float>(b[k]) - static_cast<float>(a[k])) * w[i] - t.c[k][i];
                o.err += d * d;
            }
    }
    void writeColour(const Colour4 &m, uint8_t *b)
    {
        b[0] = static_cast<uint8_t>(m.c0);
        b[1] = static_cast<uint8_t>(m.c0 >> 8);
        b[2] = static_cast<uint8_t>(m.c1);
        b[3] = static_cast<uint8_t>(m.c1 >> 8);
        std::memcpy(b + 4, &m.bits, 4);
    }
    void encodeColour(const uint8_t rgba[64], uint8_t *b)
    {
        Texels t;
        load(rgba, t);
        fitLine<3>(t);
        Colour4 m;
        float w[16];
        colour4(t, m, w);
        if (m.err > 16.0f && refit<3>(t, w))
        {
            Colour4 n;
            float w2[16];
            colour4(t, n, w2);
            if (n.err < m.err)
                m = n;
        }
        // (Equal ends: index 0 everywhere, so BC1 does not read them as its three-colour form with a clear texel.)
        if (m.c0 == m.c1)
            m.bits = 0;
        writeColour(m, b);
    }
    void encodeBc1(const uint8_t rgba[64], uint8_t *b)
    {
        bool clear[16];
        uint32_t seen = 16u, clears = 0; // the first texel that is seen
        for (uint32_t i = 0; i < 16u; ++i)
        {
            clear[i] = rgba[i * 4u + 3u] < 128u;
            clears += clear[i] ? 1u : 0u;
            if (!clear[i] && seen == 16u)
                seen = i;
        }
        if (clears == 0u)
        {
            encodeColour(rgba, b);
            return;
        }
        // Three colours and a clear texel (c0 <= c1): the line through the texels that are seen.
        uint8_t c[64];
        std::memcpy(c, rgba, 64);
        for (uint32_t i = 0; i < 16u && seen < 16u; ++i)
            if (clear[i])
                std::memcpy(c + i * 4u, rgba + seen * 4u, 4);
        Texels t;
        load(c, t);
        fitLine<3>(t);
        Colour4 m{pack565(t.lo), pack565(t.hi), 0, 0};
        if (m.c0 > m.c1)
            std::swap(m.c0, m.c1);
        uint32_t a[3], d[3];
        unpack565(m.c0, a);
        unpack565(m.c1, d);
        for (uint32_t i = 0; i < 16u; ++i)
        {
            uint32_t best = 3u;
            float bestErr = 1e30f;
            for (uint32_t s = 0; s < 3u && !clear[i]; ++s)
            {
                float err = 0;
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    const float v = s == 0u ? static_cast<float>(a[k]) : s == 1u ? static_cast<float>(d[k]) : static_cast<float>(a[k] + d[k]) * 0.5f;
                    err += (v - t.c[k][i]) * (v - t.c[k][i]);
                }
                if (err < bestErr)
                {
                    bestErr = err;
                    best = s;
                }
            }
            m.bits |= best << (2u * i);
        }
        writeColour(m, b);
    }
    void encodeBc3(const uint8_t rgba[64], uint8_t *b)
    {
        encodeColour(rgba, b + 8);
        uint32_t lo = 255, hi = 0;
        for (uint32_t i = 0; i < 16u; ++i)
        {
            lo = std::min<uint32_t>(lo, rgba[i * 4u + 3u]);
            hi = std::max<uint32_t>(hi, rgba[i * 4u + 3u]);
        }
        b[0] = static_cast<uint8_t>(hi);
        b[1] = static_cast<uint8_t>(lo);
        uint64_t idx = 0;
        if (hi > lo)
            for (uint32_t i = 0; i < 16u; ++i)
            {
                // Sevenths from hi (0) to lo (7); the format's order is hi, lo, then those between.
                const uint32_t step = ((hi - rgba[i * 4u + 3u]) * 14u + (hi - lo)) / (2u * (hi - lo));
                idx |= static_cast<uint64_t>(step == 0u ? 0u : step == 7u ? 1u : step + 1u) << (3u * i);
            }
        std::memcpy(b + 2, &idx, 6);
    }
} // namespace

void decodeBlock(uint32_t format, const uint8_t *block, uint8_t rgba[64])
{
    if (format == kBc7)
        decodeBc7(block, rgba);
    else if (format == kBc3)
        decodeBc3(block, rgba);
    else
        decodeColour(block, rgba, true);
}
void encodeBlock(uint32_t format, const uint8_t rgba[64], uint8_t *block)
{
    if (format == kBc7)
        encodeBc7(rgba, block);
    else if (format == kBc3)
        encodeBc3(rgba, block);
    else
        encodeBc1(rgba, block);
}
} // namespace texrep
