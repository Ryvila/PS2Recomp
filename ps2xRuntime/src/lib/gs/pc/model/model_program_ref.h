// [legendia] The game's VU1 model program (microcode image 7de5c0997848e37b, entered at 0x78) as plain PC code.
//
// This is the reading of the microcode that the GPU model path's vertex shader is written from (journal/vu1.md "The
// model blocks carry their own GS state"). It is checked against VU1 itself: PS2X_VU1_MODEL_VERIFY=1 runs it beside
// every model program and compares the packet words (ps2_vu1_compiled.cpp).
//
// A block is 0x200 qwords at XTOP (see the journal for the layout). modelProgramRef() takes the block as it is when
// the program starts and the registers the setup programs (0x0, 0x30) left, and writes what the program leaves in the
// block: the patched GIF packet with the vertices' ST, RGBAQ and XYZ2 qwords.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

namespace ps2x::model
{
struct RefRegs
{
    float vf[32][4]; // the VF registers at the program's start
    int32_t vi[16];  // the VI registers at the program's start
};

enum RefVariant : int
{
    kRefUnsupported = -1,
    kRefUnlit = 0,        // flags & 2: 0x910
    kRefSkinnedLight = 1, // flags & 8: 0x13C8 (bones, three lights, the light pass's packet)
    kRefLight = 2,        // flags & 0x20: 0xD38 (one matrix, three lights, the light pass's packet)
    kRefSkinnedLit = 3,   // flags & 4: 0xFA0 (bones, three lights, one packet)
    kRefLit = 4,          // flags & 0x10: 0xAE0 (one matrix, three lights, one packet, the depth offset)
    kRefFull = 5,         // no variant flag, one matrix: 0x1F0, then the passes at 0x1800
    kRefFullSkinned = 6,  // no variant flag, bones: 0x4B0, then the passes at 0x1800
    kRefVariants = 7,
};

namespace detail
{
// A word as the VU reads a float: no infinities, NaNs or denormals (an exponent of 255 is a large number, of 0 is
// zero). It matters where the program reads a matrix that is not there: a bone index of 0x6F9 with weight 0.
inline float f(uint32_t w)
{
    if ((w & 0x7F800000u) == 0x7F800000u)
        w = (w & 0x80000000u) | 0x7F7FFFFFu;
    else if ((w & 0x7F800000u) == 0u)
        w &= 0x80000000u;
    float v;
    std::memcpy(&v, &w, 4);
    return v;
}
inline uint32_t u(float v)
{
    uint32_t w;
    std::memcpy(&w, &v, 4);
    return w;
}
inline uint32_t ftoi(float v, float scale)
{
    const float y = v * scale;
    if (!(y < 2147483648.0f))
        return 0x7FFFFFFFu;
    if (!(y > -2147483648.0f))
        return 0x80000000u;
    return static_cast<uint32_t>(static_cast<int32_t>(y));
}
inline bool neg(float v) { return (u(v) & 0x80000000u) != 0u; }
} // namespace detail

// The lit variants (0x13C8 skinned, 0xD38 one matrix). mem is the whole VU1 data memory (0x400 qwords) at the
// program's start and top the block's first qword in it: the bone matrices are read at (top + index) & 0x3FF and the
// lights at 1014..1020, outside the block.
inline int modelProgramRefLit(const uint32_t (*in)[4], const uint32_t (*mem)[4], uint32_t top, const RefRegs &r,
                              uint32_t (*out)[4], uint32_t flags, uint32_t n)
{
    using namespace detail;
    // (the program tests 4, 8, 0x10, 0x20 in this order)
    const int variant = (flags & 4u) ? kRefSkinnedLit : (flags & 8u) ? kRefSkinnedLight : (flags & 0x10u) ? kRefLit : kRefLight;
    const bool skinned = variant == kRefSkinnedLit || variant == kRefSkinnedLight;
    const bool pass2 = variant == kRefSkinnedLight || variant == kRefLight;
    const uint32_t off = in[0x1F3][1] & 0xFFFFu, off2 = pass2 ? in[0x1F3][2] & 0xFFFFu : 0u;
    if (off + 3u * n > 0x200u || off2 + 3u * n > 0x200u || 0x15Du + 6u * n > 0x1EDu)
        return kRefUnsupported;
    const float zOffset = f(in[0x1F0][3]);
    auto row = [&](uint32_t absIndex, int c) { return f(mem[absIndex & 0x3FFu][c]); };
    const float uvOff[2] = {f(in[0x1F0][0]), f(in[0x1F0][1])};
    const float *c21 = reinterpret_cast<const float *>(in[0x1ED]); // (x, y: the light pass's coordinate scale; w: alpha)
    float colScale[4];
    for (int c = 0; c < 4; ++c)
        colScale[c] = f(in[0x1F2][c]);
    const float *colMax = r.vf[20];
    const float *limit = r.vf[22];

    uint16_t hist = 0;
    for (uint32_t k = 0; k < n; ++k)
    {
        const uint32_t *vin = in[0x15D + 6u * k];
        const float pos[3] = {f(vin[0]), f(vin[1]), f(vin[2])};
        const float nrm[3] = {f(vin[4]), f(vin[5]), f(vin[6])};
        float p[4], nv[4];
        if (skinned)
        {
            const float w[4] = {f(vin[16]), f(vin[17]), f(vin[18]), f(vin[19])};
            const uint32_t idx[4] = {vin[20] & 0xFFFFu, vin[21] & 0xFFFFu, vin[22] & 0xFFFFu, vin[23] & 0xFFFFu};
            // (as the program tests them: the fourth index first, then the third)
            const int bones = idx[3] != 0x6F9u ? (idx[2] != 0x6F9u ? 4 : 2) : 3;
            for (int c = 0; c < 4; ++c)
            {
                float acc = 0.0f, accN = 0.0f;
                for (int b = 0; b < bones; ++b)
                {
                    const uint32_t base = top + idx[b];
                    const float px = pos[0] * w[b], py = pos[1] * w[b], pz = pos[2] * w[b];
                    const float t0 = row(base, c) * px;
                    acc = b == 0 ? t0 : acc + t0;
                    acc = acc + row(base + 1, c) * py;
                    acc = acc + row(base + 2, c) * pz;
                    acc = acc + row(base + 3, c) * w[b];
                    const float nx = nrm[0] * w[b], ny = nrm[1] * w[b], nz = nrm[2] * w[b];
                    const float n0 = row(base + 4, c) * nx;
                    accN = b == 0 ? n0 : accN + n0;
                    accN = accN + row(base + 5, c) * ny;
                    accN = accN + row(base + 6, c) * nz;
                }
                p[c] = acc;
                nv[c] = accN;
            }
        }
        else
        {
            for (int c = 0; c < 4; ++c)
            {
                const float m0 = f(in[0x1F4][c]), m1 = f(in[0x1F5][c]), m2 = f(in[0x1F6][c]), m3 = f(in[0x1F7][c]);
                float acc;
                if (k == 0u) // (the first vertex adds the translation last, the others first)
                {
                    acc = m0 * pos[0];
                    acc = acc + m1 * pos[1];
                    acc = acc + m2 * pos[2];
                    acc = acc + m3;
                }
                else
                {
                    acc = m3 + m0 * pos[0];
                    acc = acc + m1 * pos[1];
                    acc = acc + m2 * pos[2];
                }
                p[c] = acc;
                float an = f(in[0x1F8][c]) * nrm[0];
                an = an + f(in[0x1F9][c]) * nrm[1];
                nv[c] = an + f(in[0x1FA][c]) * nrm[2];
            }
        }
        const float q = 1.0f / p[3];
        p[0] = p[0] * q;
        p[1] = p[1] * q;
        p[2] = p[2] * q;
        const bool outside = neg(p[0] - 0.0f) || neg(p[1] - 0.0f) || neg(p[2] - 0.0f) || neg(p[3] - 1.0f) ||
                             neg(limit[0] - p[0]) || neg(limit[1] - p[1]) || neg(limit[2] - p[2]);
        hist = static_cast<uint16_t>((hist + hist) & 0x300u);
        hist = static_cast<uint16_t>(hist + (outside ? 0x80u : 0u));
        hist = static_cast<uint16_t>(0u - hist);
        const uint16_t adc = static_cast<uint16_t>((vin[3] & 0xFFFFu) | hist);

        if (variant == kRefLit) // (after the flags, before the conversion)
            p[2] = p[2] + zOffset;
        uint32_t *o = out[off + 3u * k];
        o[0] = u((f(vin[12]) + uvOff[0]) * q);
        o[1] = u((f(vin[13]) + uvOff[1]) * q);
        o[2] = u(1.0f * q);
        o[3] = vin[15];
        // three directional lights: the light directions' dot with the normal, clamped to 0..max, through the
        // light colours with the ambient first, times the vertex colour
        float l[4];
        for (int c = 0; c < 4; ++c)
        {
            float a = row(1014, c) * nv[0];
            a = a + row(1015, c) * nv[1];
            a = a + row(1016, c) * nv[2];
            if (c < 3 && !(a > 0.0f))
                a = 0.0f;
            if (a > colMax[c])
                a = colMax[c];
            l[c] = a;
        }
        for (int c = 0; c < 4; ++c)
        {
            const float vc = static_cast<float>(static_cast<int32_t>(vin[8 + c])) * colScale[c];
            float col;
            if (c < 3)
            {
                float a;
                if (skinned) // (the skinned variants start from the ambient, the others add it last)
                {
                    a = row(1020, c) + row(1017, c) * l[0];
                    a = a + row(1018, c) * l[1];
                    a = a + row(1019, c) * l[2];
                }
                else
                {
                    a = row(1017, c) * l[0];
                    a = a + row(1018, c) * l[1];
                    a = a + row(1019, c) * l[2];
                    a = a + row(1020, c);
                }
                col = a * vc;
            }
            else
                col = vc * c21[3];
            if (col > colMax[c])
                col = colMax[c];
            o[4 + c] = ftoi(col, 1.0f);
        }
        o[8] = ftoi(p[0], 16.0f);
        o[9] = ftoi(p[1], 16.0f);
        o[10] = ftoi(p[2], 16.0f);
        o[11] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(adc)));
        if (!pass2)
            continue;
        // the light pass: coordinates from the normal, a constant colour, the same position
        uint32_t *o2 = out[off2 + 3u * k];
        o2[0] = u(c21[0] * (nv[0] + 1.0f));
        o2[1] = u(c21[1] * (nv[1] + 1.0f));
        o2[2] = u(1.0f);
        o2[3] = u(1.0f - nv[2]);
        std::memcpy(o2 + 4, in[0x1EE], 16);
        std::memcpy(o2 + 8, o + 8, 16);
    }
    return variant;
}

// The variants without a variant flag (0x1F0 one matrix, 0x4B0 bones): five qwords a vertex into the work area at
// +0xE4 (ST, RGBA, XYZ, the light pass's coordinates, a fifth pair), then the passes at 0x1800: back faces by the
// screen-space cross product of each strip triangle, and the copies into one to three packets.
inline int modelProgramRefFull(const uint32_t (*in)[4], const uint32_t (*mem)[4], uint32_t top, const RefRegs &r,
                               uint32_t (*out)[4], uint32_t flags, uint32_t n)
{
    using namespace detail;
    const uint32_t h3 = in[0x1F1][0] & 0xFFFFu, h5 = in[0x1F1][2] & 0xFFFFu, h6 = in[0x1F1][3] & 0xFFFFu;
    const bool skinned = (h3 & 1u) != 0u;
    const bool lit = (flags & 1u) != 0u;
    if (0x15Du + 6u * n > 0x1EDu || 0xE4u + 5u * n > 0x15Du)
        return kRefUnsupported;
    auto row = [&](uint32_t absIndex, int c) { return f(mem[absIndex & 0x3FFu][c]); };
    const float uvOff[2] = {f(in[0x1F0][0]), f(in[0x1F0][1])};
    const float zOffset = f(in[0x1F0][3]);
    const float c21[4] = {f(in[0x1ED][0]), f(in[0x1ED][1]), f(in[0x1ED][2]), f(in[0x1ED][3])};
    const float c17[4] = {f(in[0x1EF][0]), f(in[0x1EF][1]), f(in[0x1EF][2]), f(in[0x1EF][3])};
    float colScale[4];
    for (int c = 0; c < 4; ++c)
        colScale[c] = f(in[0x1F2][c]);
    const float *colMax = r.vf[20], *limit = r.vf[22], *c23 = r.vf[23], *c18 = r.vf[18], *c16 = r.vf[16], *c15 = r.vf[15];

    uint16_t hist = 0;
    for (uint32_t k = 0; k < n; ++k)
    {
        const uint32_t *vin = in[0x15D + 6u * k];
        const float pos[3] = {f(vin[0]), f(vin[1]), f(vin[2])};
        const float nrm[3] = {f(vin[4]), f(vin[5]), f(vin[6])};
        float p[4], nv[4];
        if (skinned)
        {
            const float w[4] = {f(vin[16]), f(vin[17]), f(vin[18]), f(vin[19])};
            const uint32_t idx[4] = {vin[20] & 0xFFFFu, vin[21] & 0xFFFFu, vin[22] & 0xFFFFu, vin[23] & 0xFFFFu};
            const int bones = idx[3] != 0x6F9u ? (idx[2] != 0x6F9u ? 4 : 2) : 3;
            for (int c = 0; c < 4; ++c)
            {
                float acc = 0.0f, accN = 0.0f;
                for (int b = 0; b < bones; ++b)
                {
                    const uint32_t base = top + idx[b];
                    const float t0 = row(base, c) * (pos[0] * w[b]);
                    acc = b == 0 ? t0 : acc + t0;
                    acc = acc + row(base + 1, c) * (pos[1] * w[b]);
                    acc = acc + row(base + 2, c) * (pos[2] * w[b]);
                    acc = acc + row(base + 3, c) * w[b];
                    const float n0 = row(base + 4, c) * (nrm[0] * w[b]);
                    accN = b == 0 ? n0 : accN + n0;
                    accN = accN + row(base + 5, c) * (nrm[1] * w[b]);
                    accN = accN + row(base + 6, c) * (nrm[2] * w[b]);
                }
                p[c] = acc;
                nv[c] = accN;
            }
        }
        else
            for (int c = 0; c < 4; ++c)
            {
                float acc = f(in[0x1F4][c]) * pos[0];
                acc = acc + f(in[0x1F5][c]) * pos[1];
                acc = acc + f(in[0x1F6][c]) * pos[2];
                p[c] = acc + f(in[0x1F7][c]);
                float an = f(in[0x1F8][c]) * nrm[0];
                an = an + f(in[0x1F9][c]) * nrm[1];
                nv[c] = an + f(in[0x1FA][c]) * nrm[2];
            }
        const float q = 1.0f / p[3];
        p[0] = p[0] * q;
        p[1] = p[1] * q;
        p[2] = p[2] * q;
        if (skinned) // (0x4B0 adds the depth offset before the flags, 0x1F0 after)
            p[2] = p[2] + zOffset;
        const bool outside = neg(p[0] - 0.0f) || neg(p[1] - 0.0f) || neg(p[2] - 0.0f) || neg(p[3] - 1.0f) ||
                             neg(limit[0] - p[0]) || neg(limit[1] - p[1]) || neg(limit[2] - p[2]);
        if (!skinned)
            p[2] = p[2] + zOffset;
        hist = static_cast<uint16_t>((hist + hist) & 0x300u);
        hist = static_cast<uint16_t>(hist + (outside ? 0x80u : 0u));
        hist = static_cast<uint16_t>(0u - hist);
        const uint16_t adc = static_cast<uint16_t>((vin[3] & 0xFFFFu) | hist);

        uint32_t *o = out[0xE4u + 5u * k];
        o[0] = u((f(vin[12]) + uvOff[0]) * q);
        o[1] = u((f(vin[13]) + uvOff[1]) * q);
        o[2] = u(1.0f * q);
        o[3] = vin[15];
        float l[3];
        for (int c = 0; c < 3; ++c)
        {
            float a = row(1014, c) * nv[0];
            a = a + row(1015, c) * nv[1];
            a = a + row(1016, c) * nv[2];
            if (!(a > 0.0f))
                a = 0.0f;
            if (a > colMax[c])
                a = colMax[c];
            l[c] = a;
        }
        for (int c = 0; c < 4; ++c)
        {
            const float vc = static_cast<float>(static_cast<int32_t>(vin[8 + c])) * colScale[c];
            float col = vc;
            if (c == 3)
                col = vc * c21[3];
            else if (lit)
            {
                float a = row(1017, c) * l[0];
                a = a + row(1018, c) * l[1];
                a = a + row(1019, c) * l[2];
                a = a + row(1020, c);
                col = a * vc;
            }
            if (col > colMax[c])
                col = colMax[c];
            o[4 + c] = ftoi(col, 1.0f);
        }
        o[8] = ftoi(p[0], 16.0f);
        o[9] = ftoi(p[1], 16.0f);
        o[10] = ftoi(p[2], 16.0f);
        o[11] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(adc)));
        o[12] = u(c21[0] * (nv[0] + 1.0f));
        o[13] = u(c21[1] * (nv[1] + 1.0f));
        o[14] = u(1.0f);
        o[15] = u(1.0f - nv[2]);
        // the fifth pair: from the screen position and the normal
        float w5 = skinned ? p[3] * c17[3] : c17[3] * q;
        if (!(w5 > c16[0]))
            w5 = c16[0];
        if (w5 > c16[1])
            w5 = c16[1];
        for (int c = 0; c < 2; ++c)
        {
            float t = p[c] - c23[c];
            t = t * c18[c];
            t = t * w5;
            t = t - c17[c];
            const float e = skinned ? f(u(nv[c]) & 0x7FFFFFFFu) * c15[c] : (nv[c] * nv[c]) * c15[c];
            o[16 + c] = u(t + e);
        }
        o[18] = u(1.0f);
        o[19] = u(w5);
    }

    auto work = [&](uint32_t k) { return out[0xE4u + 5u * k]; };
    const uint32_t offX = in[0x1F3][0] & 0xFFFFu, offY = in[0x1F3][1] & 0xFFFFu, offZ = in[0x1F3][2] & 0xFFFFu;
    auto copy3 = [&](uint32_t off, int a, int b, int c) -> bool {
        if (off + 3u * n > 0x200u)
            return false;
        for (uint32_t k = 0; k < n; ++k)
        {
            uint32_t tmp[12];
            if (a >= 0) std::memcpy(tmp, work(k) + a * 4, 16); else std::memcpy(tmp, in[0x1EE], 16);
            if (b >= 0) std::memcpy(tmp + 4, work(k) + b * 4, 16); else std::memcpy(tmp + 4, in[0x1EE], 16);
            std::memcpy(tmp + 8, work(k) + c * 4, 16);
            std::memcpy(out[off + 3u * k], tmp, 48);
        }
        return true;
    };
    if ((h6 & 2u) != 0u) // 0x1F58: one packet
        return copy3(offX, 0, 1, 2) ? (skinned ? kRefFullSkinned : kRefFull) : kRefUnsupported;
    if ((h3 & 2u) != 0u)
    {
        // back faces: each strip triangle's screen-space cross product, the winding alternating; a negative one
        // puts the setup's ADC word (vi1) in the third vertex's w
        if (n < 3u)
            return kRefUnsupported;
        auto xyz = [&](uint32_t k, float *v, bool zeroZ) {
            const uint32_t *wq = work(k) + 8;
            v[0] = static_cast<float>(static_cast<int32_t>(wq[0])) / 16.0f;
            v[1] = static_cast<float>(static_cast<int32_t>(wq[1])) / 16.0f;
            v[2] = zeroZ ? 0.0f : static_cast<float>(static_cast<int32_t>(wq[2])) / 16.0f;
        };
        auto rsq = [](float t) { // RSQRT q = vf0w / sqrt(t)
            t = f(u(t) & 0x7FFFFFFFu);
            return t == 0.0f ? f(0x7F7FFFFFu) : 1.0f / std::sqrt(t);
        };
        float v6[3], v5[3], v4[3];
        xyz(0, v6, true);
        xyz(1, v5, true);
        float wind = -1.0f;
        for (uint32_t k = 2; k < n; ++k)
        {
            xyz(k, v4, false);
            float e8[3], e7[3];
            for (int c = 0; c < 3; ++c)
            {
                e8[c] = v6[c] - v5[c];
                e7[c] = v6[c] - v4[c];
            }
            float len8 = e8[0] * e8[0] + e8[1] * e8[1];
            len8 = len8 + e8[2] * e8[2];
            float len7 = e7[0] * e7[0] + e7[1] * e7[1];
            len7 = len7 + e7[2] * e7[2];
            const float q8 = rsq(len8), q7 = rsq(len7);
            for (int c = 0; c < 3; ++c)
            {
                e8[c] = e8[c] * q8;
                e7[c] = e7[c] * q7;
            }
            float cz = e7[0] * e8[1];
            cz = cz - e8[0] * e7[1];
            cz = cz * wind;
            wind = 0.0f - wind;
            if (neg(0.0f + cz))
                work(k)[11] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(r.vi[1] & 0xFFFF)));
            std::memcpy(v6, v5, sizeof(v6));
            std::memcpy(v5, v4, sizeof(v5));
        }
    }
    if ((h3 & 4u) != 0u)
    {
        // 0x1AD0: texel coordinates from the screen position and the light pass's pair, into the fifth row; then
        // (0x1D68) a packet of that row and the position. vf13 is the last qword the vertex loop loaded ahead:
        // the colour qword of the vertex after the last one (integers: nothing as floats), or, with 24 vertices,
        // the block's row 0x1EF.
        if (offX + 2u * n > 0x200u)
            return kRefUnsupported;
        float v13[2];
        for (int c = 0; c < 2; ++c)
        {
            const uint32_t raw = in[(0x15Fu + 6u * n) & 0x3FFu][c];
            v13[c] = (raw & 0x7F800000u) == 0u ? 0.0f : f(raw);
        }
        const float half[2] = {255.0f, 223.0f};
        for (uint32_t k = 0; k < n; ++k)
        {
            uint32_t *const o = work(k);
            for (int c = 0; c < 2; ++c)
            {
                float p1 = static_cast<float>(static_cast<int32_t>(o[8 + c])) / 16.0f;
                float l2 = f(o[12 + c]) + f(o[12 + c]);
                p1 = p1 - c23[c];
                l2 = l2 - 1.0f;
                p1 = p1 + v13[c];
                l2 = l2 * f(in[0x1F0][2]);
                p1 = p1 + half[c];
                p1 = p1 - l2;
                if (!(p1 > 0.0f))
                    p1 = 0.0f;
                if (p1 > half[c] + half[c])
                    p1 = half[c] + half[c];
                o[16 + c] = ftoi(p1, 16.0f);
            }
            o[18] = o[10];
            o[19] = o[11];
            std::memcpy(out[offX + 2u * k], o + 16, 16);
            std::memcpy(out[offX + 2u * k + 1u], o + 8, 16);
        }
    }
    else if (h6 != 0u)
    {
        if (h5 == 0u)
        {
            if (!copy3(offX, 0, 1, 2))
                return kRefUnsupported;
        }
        else
        {
            if (offX + n > 0x200u)
                return kRefUnsupported;
            for (uint32_t k = 0; k < n; ++k)
            {
                uint32_t tmp[4];
                std::memcpy(tmp, work(k) + 8, 16);
                std::memcpy(out[offX + k], tmp, 16);
            }
        }
    }
    if (!copy3(offY, 0, 1, 2))
        return kRefUnsupported;
    if (h5 == 1u && !copy3(offZ, 3, -1, 2))
        return kRefUnsupported;
    if (h5 == 2u && !copy3(offZ, 4, -1, 2))
        return kRefUnsupported;
    return skinned ? kRefFullSkinned : kRefFull;
}

// in: the block at the program's start; out: the block as the program leaves it (in and out may not alias).
// Returns the variant, or kRefUnsupported (out is then only the patched copy).
inline int modelProgramRef(const uint32_t (*in)[4], const RefRegs &r, uint32_t (*out)[4],
                           const uint32_t (*mem)[4] = nullptr, uint32_t top = 0)
{
    using namespace detail;
    std::memcpy(out, in, 0x200u * 16u);
    // The patch list: qwords written into the packet (index in the low 16 bits of w; 0x7FFF ends the list).
    for (uint32_t i = 0x120u; i < 0x200u; ++i)
    {
        const uint32_t idx = in[i][3] & 0xFFFFu;
        if (idx == 0x7FFFu)
            break;
        if (idx >= 0x200u)
            return kRefUnsupported;
        std::memcpy(out[idx], in[i], 16);
    }
    const uint32_t flags = in[0x1F1][1] & 0xFFFFu;
    const uint32_t n = in[0x15C][0] & 0xFFFFu;
    if (n == 0u)
        return kRefUnsupported;
    if ((flags & 2u) == 0u)
    {
        // (the program tests the flags in this order: 2, 4, 8, 0x10, 0x20)
        if (mem == nullptr)
            return kRefUnsupported;
        if ((flags & 0x3Cu) != 0u)
            return modelProgramRefLit(in, mem, top, r, out, flags, n);
        return modelProgramRefFull(in, mem, top, r, out, flags, n);
    }
    const uint32_t off = in[0x1F3][1] & 0xFFFFu;
    if (off + 3u * n > 0x200u || 0x15Du + 6u * n > 0x1EDu)
        return kRefUnsupported;

    float M[4][4];
    for (int row = 0; row < 4; ++row)
        for (int c = 0; c < 4; ++c)
            M[row][c] = f(in[0x1F4 + row][c]);
    const float uvOff[2] = {f(in[0x1F0][0]), f(in[0x1F0][1])};
    const float alphaScale = f(in[0x1ED][3]);
    float colScale[4];
    for (int c = 0; c < 4; ++c)
        colScale[c] = f(in[0x1F2][c]);
    const float *colMax = r.vf[20];
    const float *limit = r.vf[22];
    const uint32_t staleStW = u(r.vf[5][3]); // (the program stores vf5 whole; its w is never written here)

    uint16_t hist = 0; // the sign flags of the last vertices, as the program keeps them in vi12
    for (uint32_t k = 0; k < n; ++k)
    {
        const uint32_t *vin = in[0x15D + 6u * k];
        const float px = f(vin[0]), py = f(vin[1]), pz = f(vin[2]);
        // position x matrix, one rounded step at a time as MULA/MADDA/MADD do
        float p[4];
        for (int c = 0; c < 4; ++c)
        {
            float acc = M[0][c] * px;
            acc = acc + M[1][c] * py;
            acc = acc + M[2][c] * pz;
            p[c] = acc + M[3][c];
        }
        const float q = 1.0f / p[3];
        p[0] = p[0] * q;
        p[1] = p[1] * q;
        p[2] = p[2] * q;
        // outside the limits: any of (p - (0,0,0,1)) or (limit - p).xyz negative
        const bool outside = neg(p[0] - 0.0f) || neg(p[1] - 0.0f) || neg(p[2] - 0.0f) || neg(p[3] - 1.0f) ||
                             neg(limit[0] - p[0]) || neg(limit[1] - p[1]) || neg(limit[2] - p[2]);
        hist = static_cast<uint16_t>((hist + hist) & 0x300u);
        hist = static_cast<uint16_t>(hist + (outside ? 0x80u : 0u));
        hist = static_cast<uint16_t>(0u - hist);
        const uint16_t adc = static_cast<uint16_t>((vin[3] & 0xFFFFu) | hist);

        uint32_t *o = out[off + 3u * k];
        // ST and Q
        o[0] = u((f(vin[3 * 4 + 0]) + uvOff[0]) * q);
        o[1] = u((f(vin[3 * 4 + 1]) + uvOff[1]) * q);
        o[2] = u(1.0f * q);
        o[3] = staleStW;
        // colour: the vertex colour x the block's scale, alpha x the block's alpha, clamped
        for (int c = 0; c < 4; ++c)
        {
            float col = static_cast<float>(static_cast<int32_t>(vin[2 * 4 + c])) * colScale[c];
            if (c == 3)
                col = col * alphaScale;
            if (col > colMax[c])
                col = colMax[c];
            o[4 + c] = ftoi(col, 1.0f);
        }
        // XYZ in 1/16 units, the ADC bit and flags in w
        o[8] = ftoi(p[0], 16.0f);
        o[9] = ftoi(p[1], 16.0f);
        o[10] = ftoi(p[2], 16.0f);
        o[11] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(adc)));
    }
    return kRefUnlit;
}
} // namespace ps2x::model
