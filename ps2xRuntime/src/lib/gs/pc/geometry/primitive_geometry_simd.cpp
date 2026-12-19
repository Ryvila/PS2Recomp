// Primitive geometry and vertices with AVX2: eight triangles or sprites at a time.
#include "primitive_geometry.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <immintrin.h>
#include <limits>

namespace ps2x::pc_renderer
{
// [legendia] Triangle series (three vertices per primitive, not sprites) eight primitives at a time with AVX2: the
// same float and double operations in the same order as pcPrimGeometry and pcPrimVertices (the build has no FMA
// contraction, -ffp-contract=off; IEEE single and double operations give the same result in a vector lane), so the
// geometry and the vertices are the scalar functions' bit for bit (PS2X_PC_SERIES_SIMD_CHECK=1 compares them).
// The lanes of a triangle come from the GSVertex array: each corner's eight vertices are loaded and transposed once
// (Prim8), so that every component is one aligned load; a PcVertex is eight 32-bit values, so the eight component
// vectors of one corner transpose to the eight primitives' vertices.
// [legendia] Loads and a transpose instead of a gather per component: on this CPU (Zen 5) a gather is microcoded,
// and the gathers were about half of SeriesVertices' and SeriesGeometry's samples. The values are the same bits.
template <uint32_t N>
struct Prim8
{
    alignas(32) int32_t c[N][10][8]; // per corner, per 32-bit word of the GSVertex (40 bytes), the eight lanes
    alignas(32) double zd[N][8];
    // Lanes past the end (m) repeat the last primitive.
    Prim8(const GSVertex *v, uint32_t i, uint32_t m)
    {
        static_assert(sizeof(GSVertex) == 40u, "Prim8 transposes ten 32-bit words per vertex");
        const uint8_t *base = reinterpret_cast<const uint8_t *>(v + static_cast<size_t>(i) * N);
        for (uint32_t k = 0; k < N; ++k)
        {
            __m256i r[8];
            for (uint32_t l = 0; l < 8u; ++l)
            {
                const uint8_t *p = base + (static_cast<size_t>(std::min<uint32_t>(l, m - 1u)) * N + k) * sizeof(GSVertex);
                r[l] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                std::memcpy(&c[k][8][l], p + 32, 4);
                std::memcpy(&c[k][9][l], p + 36, 4);
                std::memcpy(&zd[k][l], p + 8, 8);
            }
            const __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]), t1 = _mm256_unpackhi_epi32(r[0], r[1]);
            const __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]), t3 = _mm256_unpackhi_epi32(r[2], r[3]);
            const __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]), t5 = _mm256_unpackhi_epi32(r[4], r[5]);
            const __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]), t7 = _mm256_unpackhi_epi32(r[6], r[7]);
            const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
            const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
            const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
            const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
            auto *o = reinterpret_cast<__m256i *>(c[k]);
            _mm256_store_si256(o + 0, _mm256_permute2x128_si256(u0, u4, 0x20));
            _mm256_store_si256(o + 1, _mm256_permute2x128_si256(u1, u5, 0x20));
            _mm256_store_si256(o + 2, _mm256_permute2x128_si256(u2, u6, 0x20));
            _mm256_store_si256(o + 3, _mm256_permute2x128_si256(u3, u7, 0x20));
            _mm256_store_si256(o + 4, _mm256_permute2x128_si256(u0, u4, 0x31));
            _mm256_store_si256(o + 5, _mm256_permute2x128_si256(u1, u5, 0x31));
            _mm256_store_si256(o + 6, _mm256_permute2x128_si256(u2, u6, 0x31));
            _mm256_store_si256(o + 7, _mm256_permute2x128_si256(u3, u7, 0x31));
        }
    }
    __m256 f(int vi, int off) const { return _mm256_load_ps(reinterpret_cast<const float *>(c[vi][off >> 2])); }
    __m256i u(int vi, int off) const { return _mm256_load_si256(reinterpret_cast<const __m256i *>(c[vi][off >> 2])); }
    void z(int vi, __m256d &lo, __m256d &hi) const
    {
        lo = _mm256_load_pd(zd[vi]);
        hi = _mm256_load_pd(zd[vi] + 4);
    }
};
using Tri8 = Prim8<3>;
static inline __m256 ceilPs(__m256 a) { return _mm256_round_ps(a, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); }
static inline __m256 floorPs(__m256 a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
static inline __m256i clampEpi32(__m256i v, int lo, int hi) // std::clamp
{
    return _mm256_min_epi32(_mm256_max_epi32(v, _mm256_set1_epi32(lo)), _mm256_set1_epi32(hi));
}
static inline __m256 finitePs(__m256 a) // all-ones where finite
{
    const __m256 abs = _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    return _mm256_cmp_ps(abs, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_LT_OQ);
}

bool pcTriSeriesSimd(const GSDrawState &st, uint8_t verticesPer)
{
    static const bool s_off = std::getenv("PS2X_PC_NO_SERIES_SIMD") != nullptr;
    return !s_off && verticesPer == 3u && st.prim.type != GS_PRIM_SPRITE && !g_pcEnv_PS2X_PC_NO_TEXBOX && !g_pcEnv_PS2X_PC_NO_TRICOVER;
}

void pcTriGeometry8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, GSPrimGeom *out)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const __m256 vofx = _mm256_set1_ps(ofx), vofy = _mm256_set1_ps(ofy);
    const int sx0 = ctx.scissor.x0, sy0 = ctx.scissor.y0, sx1 = ctx.scissor.x1 + 1, sy1 = ctx.scissor.y1 + 1;
    const bool early = scale > 1u;
    const __m256 vearly = _mm256_set1_ps(early ? static_cast<float>(scale - 1u) / static_cast<float>(scale) : 0.0f);
    const bool tme = st.prim.tme != 0, fst = st.prim.fst != 0, linear = st.linearFilter;
    const GSTex0Reg &tex = ctx.tex0;
    const int tw = 1 << std::min<int>(tex.tw, 10), th = 1 << std::min<int>(tex.th, 10);
    const __m256 vtw = _mm256_set1_ps(static_cast<float>(tw)), vth = _mm256_set1_ps(static_cast<float>(th));
    const uint32_t wms = static_cast<uint32_t>(ctx.clamp & 3u), wmt = static_cast<uint32_t>((ctx.clamp >> 2) & 3u);
    const bool boxes = wms < 2u && wmt < 2u;
    const __m256 vhigh = _mm256_set1_ps(1e9f), vlow = _mm256_set1_ps(-1e9f), sixteenth = _mm256_set1_ps(16.0f);
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), zero = _mm256_setzero_ps();
    const __m256i ione = _mm256_set1_epi32(1);
    alignas(32) int32_t b[4][8], tb[4][8], fl[8];
    for (uint32_t i = 0; i < count; i += 8u)
    {
        const uint32_t m = std::min<uint32_t>(8u, count - i);
        const Tri8 t(v, i, m);
        __m256 minx = vhigh, miny = vhigh, maxx = vlow, maxy = vlow;
        for (int k = 0; k < 3; ++k)
        {
            const __m256 x = _mm256_sub_ps(t.f(k, 0), vofx), y = _mm256_sub_ps(t.f(k, 4), vofy);
            minx = _mm256_min_ps(x, minx);
            maxx = _mm256_max_ps(x, maxx);
            miny = _mm256_min_ps(y, miny);
            maxy = _mm256_max_ps(y, maxy);
        }
        if (early)
        {
            minx = _mm256_sub_ps(minx, vearly);
            miny = _mm256_sub_ps(miny, vearly);
        }
        const __m256i b0 = _mm256_max_epi32(_mm256_set1_epi32(sx0), _mm256_cvttps_epi32(ceilPs(minx)));
        const __m256i b1 = _mm256_max_epi32(_mm256_set1_epi32(sy0), _mm256_cvttps_epi32(ceilPs(miny)));
        const __m256i b2 = _mm256_min_epi32(_mm256_set1_epi32(sx1), _mm256_cvttps_epi32(ceilPs(maxx)));
        const __m256i b3 = _mm256_min_epi32(_mm256_set1_epi32(sy1), _mm256_cvttps_epi32(ceilPs(maxy)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[0]), b0);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[1]), b1);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[2]), b2);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[3]), b3);
        __m256i flags = _mm256_setzero_si256();
        if (tme && boxes)
        {
            __m256 u0 = vhigh, v0 = vhigh, u1 = vlow, v1 = vlow;
            for (int k = 0; k < 3; ++k)
            {
                __m256 uu, vv;
                if (fst)
                {
                    const __m256i w = t.u(k, 32);
                    uu = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w, _mm256_set1_epi32(0xFFFF))), sixteenth);
                    vv = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w, 16)), sixteenth);
                }
                else
                {
                    __m256 q = t.f(k, 20);
                    q = _mm256_blendv_ps(q, one, _mm256_cmp_ps(q, zero, _CMP_EQ_OQ));
                    uu = _mm256_mul_ps(_mm256_div_ps(t.f(k, 24), q), vtw);
                    vv = _mm256_mul_ps(_mm256_div_ps(t.f(k, 28), q), vth);
                }
                u0 = _mm256_min_ps(uu, u0);
                u1 = _mm256_max_ps(uu, u1);
                v0 = _mm256_min_ps(vv, v0);
                v1 = _mm256_max_ps(vv, v1);
            }
            __m256i iu0, iu1, iv0, iv1;
            if (linear)
            {
                iu0 = _mm256_cvttps_epi32(floorPs(_mm256_sub_ps(u0, half)));
                iu1 = _mm256_add_epi32(_mm256_cvttps_epi32(ceilPs(_mm256_sub_ps(u1, half))), ione);
                iv0 = _mm256_cvttps_epi32(floorPs(_mm256_sub_ps(v0, half)));
                iv1 = _mm256_add_epi32(_mm256_cvttps_epi32(ceilPs(_mm256_sub_ps(v1, half))), ione);
            }
            else
            {
                iu0 = _mm256_cvttps_epi32(floorPs(u0));
                iu1 = _mm256_add_epi32(_mm256_cvttps_epi32(floorPs(u1)), ione);
                iv0 = _mm256_cvttps_epi32(floorPs(v0));
                iv1 = _mm256_add_epi32(_mm256_cvttps_epi32(floorPs(v1)), ione);
            }
            // (margin 1: a triangle)
            iu0 = _mm256_sub_epi32(iu0, ione);
            iv0 = _mm256_sub_epi32(iv0, ione);
            iu1 = _mm256_add_epi32(iu1, ione);
            iv1 = _mm256_add_epi32(iv1, ione);
            auto axis = [&](__m256i a0, __m256i a1, int size, uint32_t mode, __m256i &o0, __m256i &o1)
            {
                const __m256i c0 = clampEpi32(a0, 0, size - 1), c1 = clampEpi32(a1, 1, size);
                if (mode == 1u)
                {
                    o0 = c0;
                    o1 = c1;
                    return;
                }
                const __m256i inside = _mm256_and_si256(_mm256_cmpgt_epi32(a0, _mm256_set1_epi32(-1)),
                                                        _mm256_cmpgt_epi32(_mm256_set1_epi32(size + 1), a1));
                // (REPEAT outside [0, size) within one period: the texels of that span, as pcTexBox.)
                const __m256i vmask = _mm256_set1_epi32(size - 1);
                const __m256i period = _mm256_and_si256(_mm256_cmpgt_epi32(a1, a0),
                                                        _mm256_cmpeq_epi32(_mm256_andnot_si256(vmask, _mm256_xor_si256(a0, _mm256_sub_epi32(a1, _mm256_set1_epi32(1)))),
                                                                           _mm256_setzero_si256()));
                const __m256i w0 = _mm256_and_si256(a0, vmask), w1 = _mm256_add_epi32(w0, _mm256_sub_epi32(a1, a0));
                o0 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_setzero_si256(), w0, period), c0, inside);
                o1 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_set1_epi32(size), w1, period), c1, inside);
            };
            __m256i t0, t1, t2, t3;
            axis(iu0, iu1, tw, wms, t0, t2);
            axis(iv0, iv1, th, wmt, t1, t3);
            const __m256 finite = _mm256_and_ps(_mm256_and_ps(finitePs(u0), finitePs(u1)), _mm256_and_ps(finitePs(v0), finitePs(v1)));
            const __m256i boxOk = _mm256_and_si256(_mm256_cmpgt_epi32(b2, b0), _mm256_cmpgt_epi32(b3, b1));
            const __m256i texOk = _mm256_and_si256(_mm256_cmpgt_epi32(t2, t0), _mm256_cmpgt_epi32(t3, t1));
            flags = _mm256_and_si256(_mm256_and_si256(_mm256_castps_si256(finite), boxOk), _mm256_and_si256(texOk, ione));
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[0]), t0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[1]), t1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[2]), t2);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[3]), t3);
        }
        _mm256_store_si256(reinterpret_cast<__m256i *>(fl), flags);
        for (uint32_t j = 0; j < m; ++j)
        {
            GSPrimGeom &g = out[i + j];
            for (int c = 0; c < 4; ++c)
                g.box[c] = b[c][j];
            g.flags = static_cast<uint32_t>(fl[j]);
            if (fl[j])
                for (int c = 0; c < 4; ++c)
                    g.texBox[c] = tb[c][j];
        }
    }
}

static inline void transpose8(__m256 &r0, __m256 &r1, __m256 &r2, __m256 &r3, __m256 &r4, __m256 &r5, __m256 &r6, __m256 &r7)
{
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// pcPrimVertices for each primitive at offset 0 and depth scale zscale; a primitive whose geometry box is empty gets
// zeros (as SeriesVertices).
void pcTriVertices8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, double zscale, const GSPrimGeom *geometry, PcVertex *o)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const float fscale = static_cast<float>(scale);
    const double zinv = zscale == 16777216.0 ? 1.0 / 16777216.0 : zscale == 65536.0 ? 1.0 / 65536.0
                      : zscale == 4294967296.0 ? 1.0 / 4294967296.0 : 1.0 / zscale;
    const bool fst = st.prim.fst != 0, tme = st.prim.tme != 0, iip = st.prim.iip != 0;
    const bool cover = scale > 1u; // (PS2X_PC_NO_TRICOVER takes the scalar path)
    const __m256 vofx = _mm256_set1_ps(ofx), vofy = _mm256_set1_ps(ofy), vscale = _mm256_set1_ps(fscale);
    const __m256 vzero = _mm256_setzero_ps(), vsh = _mm256_set1_ps(cover ? 0.5f : 0.5f * fscale);
    const __m256 sixteenth = _mm256_set1_ps(16.0f), one = _mm256_set1_ps(1.0f), f255 = _mm256_set1_ps(255.0f);
    const __m256 vd = _mm256_set1_ps((0.5f * fscale - 0.5f) / fscale), eps = _mm256_set1_ps(1e-6f);
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256d vzinv = _mm256_set1_pd(zinv), done = _mm256_set1_pd(1.0);
    alignas(32) float rows[8][8];
    for (uint32_t i = 0; i < count; i += 8u)
    {
        const uint32_t m = std::min<uint32_t>(8u, count - i);
        const Tri8 t(v, i, m);
        __m256 x[3], y[3], s[3], tt[3], q[3];
        __m256i rgba[3];
        for (int k = 0; k < 3; ++k)
        {
            x[k] = t.f(k, 0);
            y[k] = t.f(k, 4);
            rgba[k] = t.u(k, 16);
            if (fst)
            {
                const __m256i w = t.u(k, 32);
                s[k] = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w, _mm256_set1_epi32(0xFFFF))), sixteenth);
                tt[k] = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w, 16)), sixteenth);
                q[k] = one;
            }
            else
            {
                s[k] = t.f(k, 24);
                tt[k] = t.f(k, 28);
                q[k] = t.f(k, 20);
            }
        }
        if (cover && tme)
        {
            const __m256 x1 = _mm256_sub_ps(x[1], x[0]), y1 = _mm256_sub_ps(y[1], y[0]);
            const __m256 x2 = _mm256_sub_ps(x[2], x[0]), y2 = _mm256_sub_ps(y[2], y[0]);
            const __m256 det = _mm256_sub_ps(_mm256_mul_ps(x1, y2), _mm256_mul_ps(x2, y1));
            const __m256 use = _mm256_cmp_ps(_mm256_and_ps(det, absMask), eps, _CMP_GT_OQ);
            auto move = [&](__m256 (&a)[3])
            {
                const __m256 a1 = _mm256_sub_ps(a[1], a[0]), a2 = _mm256_sub_ps(a[2], a[0]);
                const __m256 g = _mm256_div_ps(_mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(a1, y2), _mm256_mul_ps(a2, y1)),
                                                             _mm256_sub_ps(_mm256_mul_ps(a2, x1), _mm256_mul_ps(a1, x2))),
                                               det);
                const __m256 dg = _mm256_mul_ps(vd, g);
                for (__m256 &e : a)
                    e = _mm256_blendv_ps(e, _mm256_sub_ps(e, dg), use);
            };
            move(s);
            move(tt);
            if (!fst)
                move(q);
        }
        // Lanes whose geometry box is empty get zeros.
        alignas(32) int32_t emptyLane[8] = {};
        bool anyEmpty = false;
        if (geometry)
            for (uint32_t j = 0; j < m; ++j)
            {
                const GSPrimGeom &g = geometry[i + j];
                emptyLane[j] = (g.box[2] <= g.box[0] || g.box[3] <= g.box[1]) ? -1 : 0;
                anyEmpty |= emptyLane[j] != 0;
            }
        const __m256 keep = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(emptyLane)), _mm256_setzero_si256()));
        for (int k = 0; k < 3; ++k)
        {
            __m256 r0 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(x[k], vofx), vzero), vscale), vsh);
            __m256 r1 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(y[k], vofy), vzero), vscale), vsh);
            __m256d zlo, zhi;
            t.z(k, zlo, zhi);
            zlo = _mm256_min_pd(_mm256_mul_pd(zlo, vzinv), done);
            zhi = _mm256_min_pd(_mm256_mul_pd(zhi, vzinv), done);
            __m256 r2 = _mm256_set_m128(_mm256_cvtpd_ps(zhi), _mm256_cvtpd_ps(zlo));
            __m256 r3 = _mm256_castsi256_ps(iip ? rgba[k] : rgba[2]);
            __m256 r4 = s[k], r5 = tt[k], r6 = q[k];
            const __m256i fog = t.u(k, 36); // (fog, then padding)
            __m256 r7 = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(fog, _mm256_set1_epi32(0xFF))), f255);
            if (anyEmpty)
            {
                r0 = _mm256_and_ps(r0, keep);
                r1 = _mm256_and_ps(r1, keep);
                r2 = _mm256_and_ps(r2, keep);
                r3 = _mm256_and_ps(r3, keep);
                r4 = _mm256_and_ps(r4, keep);
                r5 = _mm256_and_ps(r5, keep);
                r6 = _mm256_and_ps(r6, keep);
                r7 = _mm256_and_ps(r7, keep);
            }
            transpose8(r0, r1, r2, r3, r4, r5, r6, r7);
            PcVertex *dst = o + static_cast<size_t>(i) * 3u + k;
            if (m == 8u)
            {
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 0), r0);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 3), r1);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 6), r2);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 9), r3);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 12), r4);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 15), r5);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 18), r6);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 21), r7);
            }
            else
            {
                _mm256_store_ps(rows[0], r0);
                _mm256_store_ps(rows[1], r1);
                _mm256_store_ps(rows[2], r2);
                _mm256_store_ps(rows[3], r3);
                _mm256_store_ps(rows[4], r4);
                _mm256_store_ps(rows[5], r5);
                _mm256_store_ps(rows[6], r6);
                _mm256_store_ps(rows[7], r7);
                for (uint32_t j = 0; j < m; ++j)
                    std::memcpy(dst + static_cast<size_t>(j) * 3u, rows[j], sizeof(PcVertex));
            }
        }
    }
}

// [legendia] Sprite series (two vertices per primitive) eight primitives at a time with AVX2, as the triangle series
// above: the same float and double operations in the same order as pcPrimGeometry's and pcPrimVertices' sprite cases,
// bit for bit (PS2X_PC_SERIES_SIMD_CHECK=1 compares them). Branches of the scalar code become per-lane blends.
bool pcSpriteSeriesSimd(const GSDrawState &st, uint8_t verticesPer)
{
    static const bool s_off = std::getenv("PS2X_PC_NO_SERIES_SIMD") != nullptr;
    // (Not with a region mode: those sprites get their box and the texels the GS reads from pcPrimGeometry.)
    return !s_off && verticesPer == 2u && st.prim.type == GS_PRIM_SPRITE && !g_pcEnv_PS2X_PC_NO_TEXBOX &&
           ((st.context.clamp & 3u) < 2u && ((st.context.clamp >> 2) & 3u) < 2u || g_pcEnv_PS2X_PC_NO_REGION_TEXBOX);
}
using Spr8 = Prim8<2>; // (Prim8: loads and a transpose, see Tri8)

void pcSpriteGeometry8(const GSDrawState &st, const GSVertex *v, uint32_t count, GSPrimGeom *out)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const __m256 vofx = _mm256_set1_ps(ofx), vofy = _mm256_set1_ps(ofy);
    const int sx0 = ctx.scissor.x0, sy0 = ctx.scissor.y0, sx1 = ctx.scissor.x1 + 1, sy1 = ctx.scissor.y1 + 1;
    const bool tme = st.prim.tme != 0, fst = st.prim.fst != 0, linear = st.linearFilter;
    const GSTex0Reg &tex = ctx.tex0;
    const int tw = 1 << std::min<int>(tex.tw, 10), th = 1 << std::min<int>(tex.th, 10);
    const __m256 vtw = _mm256_set1_ps(static_cast<float>(tw)), vth = _mm256_set1_ps(static_cast<float>(th));
    const uint32_t wms = static_cast<uint32_t>(ctx.clamp & 3u), wmt = static_cast<uint32_t>((ctx.clamp >> 2) & 3u);
    const bool boxes = wms < 2u && wmt < 2u;
    const int margin = (!fst || linear) ? 1 : 0;
    const __m256i vmargin = _mm256_set1_epi32(margin);
    const __m256 vhigh = _mm256_set1_ps(1e9f), vlow = _mm256_set1_ps(-1e9f), sixteenth = _mm256_set1_ps(16.0f);
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), zero = _mm256_setzero_ps(), eps = _mm256_set1_ps(1e-6f);
    const __m256i ione = _mm256_set1_epi32(1);
    alignas(32) int32_t b[4][8], tb[4][8], fl[8];
    for (uint32_t i = 0; i < count; i += 8u)
    {
        const uint32_t m = std::min<uint32_t>(8u, count - i);
        const Spr8 t(v, i, m);
        __m256 minx = vhigh, miny = vhigh, maxx = vlow, maxy = vlow;
        for (int k = 0; k < 2; ++k)
        {
            const __m256 x = _mm256_sub_ps(t.f(k, 0), vofx), y = _mm256_sub_ps(t.f(k, 4), vofy);
            minx = _mm256_min_ps(x, minx);
            maxx = _mm256_max_ps(x, maxx);
            miny = _mm256_min_ps(y, miny);
            maxy = _mm256_max_ps(y, maxy);
        }
        const __m256i b0 = _mm256_max_epi32(_mm256_set1_epi32(sx0), _mm256_cvttps_epi32(ceilPs(minx)));
        const __m256i b1 = _mm256_max_epi32(_mm256_set1_epi32(sy0), _mm256_cvttps_epi32(ceilPs(miny)));
        const __m256i b2 = _mm256_min_epi32(_mm256_set1_epi32(sx1), _mm256_cvttps_epi32(ceilPs(maxx)));
        const __m256i b3 = _mm256_min_epi32(_mm256_set1_epi32(sy1), _mm256_cvttps_epi32(ceilPs(maxy)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[0]), b0);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[1]), b1);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[2]), b2);
        _mm256_store_si256(reinterpret_cast<__m256i *>(b[3]), b3);
        __m256i flags = _mm256_setzero_si256();
        if (tme && boxes)
        {
            __m256 u0 = vhigh, v0 = vhigh, u1 = vlow, v1 = vlow;
            __m256 fu[2], fv[2];
            for (int k = 0; k < 2; ++k)
            {
                __m256 uu, vv;
                if (fst)
                {
                    const __m256i w = t.u(k, 32);
                    uu = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w, _mm256_set1_epi32(0xFFFF))), sixteenth);
                    vv = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w, 16)), sixteenth);
                }
                else
                {
                    __m256 q = t.f(k, 20);
                    q = _mm256_blendv_ps(q, one, _mm256_cmp_ps(q, zero, _CMP_EQ_OQ));
                    uu = _mm256_mul_ps(_mm256_div_ps(t.f(k, 24), q), vtw);
                    vv = _mm256_mul_ps(_mm256_div_ps(t.f(k, 28), q), vth);
                }
                fu[k] = uu;
                fv[k] = vv;
                u0 = _mm256_min_ps(uu, u0);
                u1 = _mm256_max_ps(uu, u1);
                v0 = _mm256_min_ps(vv, v0);
                v1 = _mm256_max_ps(vv, v1);
            }
            if (fst)
            {
                // The U (V) range of the pixels the sprite covers (pcPrimGeometry's range()); t0/t1 are the vertices'
                // u/16 (v/16), the same values as fu/fv above.
                auto range = [&](__m256 p0, __m256 p1, __m256 t0, __m256 t1, __m256 &lo, __m256 &hi)
                {
                    const __m256 a = _mm256_min_ps(p1, p0), bb = _mm256_max_ps(p1, p0);
                    const __m256 first = ceilPs(a), last = _mm256_sub_ps(ceilPs(bb), one);
                    const __m256 skip = _mm256_or_ps(_mm256_cmp_ps(last, first, _CMP_LT_OQ), _mm256_cmp_ps(_mm256_sub_ps(bb, a), eps, _CMP_LT_OQ));
                    const __m256 dt = _mm256_div_ps(_mm256_sub_ps(t1, t0), _mm256_sub_ps(p1, p0));
                    const __m256 ta = _mm256_add_ps(t0, _mm256_mul_ps(_mm256_sub_ps(first, p0), dt));
                    const __m256 tbv = _mm256_add_ps(t0, _mm256_mul_ps(_mm256_sub_ps(last, p0), dt));
                    lo = _mm256_blendv_ps(_mm256_min_ps(tbv, ta), lo, skip);
                    hi = _mm256_blendv_ps(_mm256_max_ps(tbv, ta), hi, skip);
                };
                range(t.f(0, 0), t.f(1, 0), fu[0], fu[1], u0, u1);
                range(t.f(0, 4), t.f(1, 4), fv[0], fv[1], v0, v1);
            }
            __m256i iu0, iu1, iv0, iv1;
            if (linear)
            {
                iu0 = _mm256_cvttps_epi32(floorPs(_mm256_sub_ps(u0, half)));
                iu1 = _mm256_add_epi32(_mm256_cvttps_epi32(ceilPs(_mm256_sub_ps(u1, half))), ione);
                iv0 = _mm256_cvttps_epi32(floorPs(_mm256_sub_ps(v0, half)));
                iv1 = _mm256_add_epi32(_mm256_cvttps_epi32(ceilPs(_mm256_sub_ps(v1, half))), ione);
            }
            else
            {
                iu0 = _mm256_cvttps_epi32(floorPs(u0));
                iu1 = _mm256_add_epi32(_mm256_cvttps_epi32(floorPs(u1)), ione);
                iv0 = _mm256_cvttps_epi32(floorPs(v0));
                iv1 = _mm256_add_epi32(_mm256_cvttps_epi32(floorPs(v1)), ione);
            }
            iu0 = _mm256_sub_epi32(iu0, vmargin);
            iv0 = _mm256_sub_epi32(iv0, vmargin);
            iu1 = _mm256_add_epi32(iu1, vmargin);
            iv1 = _mm256_add_epi32(iv1, vmargin);
            auto axis = [&](__m256i a0, __m256i a1, int size, uint32_t mode, __m256i &o0, __m256i &o1)
            {
                const __m256i c0 = clampEpi32(a0, 0, size - 1), c1 = clampEpi32(a1, 1, size);
                if (mode == 1u)
                {
                    o0 = c0;
                    o1 = c1;
                    return;
                }
                const __m256i inside = _mm256_and_si256(_mm256_cmpgt_epi32(a0, _mm256_set1_epi32(-1)),
                                                        _mm256_cmpgt_epi32(_mm256_set1_epi32(size + 1), a1));
                // (REPEAT outside [0, size) within one period: the texels of that span, as pcTexBox.)
                const __m256i vmask = _mm256_set1_epi32(size - 1);
                const __m256i period = _mm256_and_si256(_mm256_cmpgt_epi32(a1, a0),
                                                        _mm256_cmpeq_epi32(_mm256_andnot_si256(vmask, _mm256_xor_si256(a0, _mm256_sub_epi32(a1, _mm256_set1_epi32(1)))),
                                                                           _mm256_setzero_si256()));
                const __m256i w0 = _mm256_and_si256(a0, vmask), w1 = _mm256_add_epi32(w0, _mm256_sub_epi32(a1, a0));
                o0 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_setzero_si256(), w0, period), c0, inside);
                o1 = _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_set1_epi32(size), w1, period), c1, inside);
            };
            __m256i t0, t1, t2, t3;
            axis(iu0, iu1, tw, wms, t0, t2);
            axis(iv0, iv1, th, wmt, t1, t3);
            const __m256 finite = _mm256_and_ps(_mm256_and_ps(finitePs(u0), finitePs(u1)), _mm256_and_ps(finitePs(v0), finitePs(v1)));
            const __m256i boxOk = _mm256_and_si256(_mm256_cmpgt_epi32(b2, b0), _mm256_cmpgt_epi32(b3, b1));
            const __m256i texOk = _mm256_and_si256(_mm256_cmpgt_epi32(t2, t0), _mm256_cmpgt_epi32(t3, t1));
            flags = _mm256_and_si256(_mm256_and_si256(_mm256_castps_si256(finite), boxOk), _mm256_and_si256(texOk, ione));
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[0]), t0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[1]), t1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[2]), t2);
            _mm256_store_si256(reinterpret_cast<__m256i *>(tb[3]), t3);
        }
        _mm256_store_si256(reinterpret_cast<__m256i *>(fl), flags);
        for (uint32_t j = 0; j < m; ++j)
        {
            GSPrimGeom &g = out[i + j];
            for (int c = 0; c < 4; ++c)
                g.box[c] = b[c][j];
            g.flags = static_cast<uint32_t>(fl[j]);
            if (fl[j])
                for (int c = 0; c < 4; ++c)
                    g.texBox[c] = tb[c][j];
        }
    }
}

// pcPrimVertices' sprite case for each primitive at offset 0 and depth scale zscale (six vertices each); a primitive
// whose geometry box is empty gets zeros (as SeriesVertices).
void pcSpriteVertices8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, double zscale, const GSPrimGeom *geometry, PcVertex *o)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const float fscale = static_cast<float>(scale);
    const double zinv = zscale == 16777216.0 ? 1.0 / 16777216.0 : zscale == 65536.0 ? 1.0 / 65536.0
                      : zscale == 4294967296.0 ? 1.0 / 4294967296.0 : 1.0 / zscale;
    const bool fst = st.prim.fst != 0;
    const bool snapOn = scale > 1u;
    const __m256 vofx = _mm256_set1_ps(ofx), vofy = _mm256_set1_ps(ofy), vscale = _mm256_set1_ps(fscale);
    const __m256 vzero = _mm256_setzero_ps(), vsh = _mm256_set1_ps(0.5f * fscale);
    const __m256 sixteenth = _mm256_set1_ps(16.0f), one = _mm256_set1_ps(1.0f), f255 = _mm256_set1_ps(255.0f);
    const __m256 eps = _mm256_set1_ps(1e-6f), halfv = _mm256_set1_ps(0.5f);
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256d vzinv = _mm256_set1_pd(zinv), done = _mm256_set1_pd(1.0);
    alignas(32) float rows[8][8];
    for (uint32_t i = 0; i < count; i += 8u)
    {
        const uint32_t m = std::min<uint32_t>(8u, count - i);
        const Spr8 t(v, i, m);
        __m256 ax = t.f(0, 0), ay = t.f(0, 4), cx = t.f(1, 0), cy = t.f(1, 4);
        __m256 s0, t0, q0, s1, t1, q1;
        if (fst)
        {
            const __m256i w0 = t.u(0, 32), w1 = t.u(1, 32);
            s0 = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w0, _mm256_set1_epi32(0xFFFF))), sixteenth);
            t0 = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w0, 16)), sixteenth);
            s1 = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(w1, _mm256_set1_epi32(0xFFFF))), sixteenth);
            t1 = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w1, 16)), sixteenth);
            q0 = one;
            q1 = one;
        }
        else
        {
            s0 = t.f(0, 24);
            t0 = t.f(0, 28);
            q0 = t.f(0, 20);
            s1 = t.f(1, 24);
            t1 = t.f(1, 28);
            q1 = t.f(1, 20);
        }
        if (snapOn)
        {
            // pcPrimVertices' snap(): the corners to X - 0.5 of the GS pixels covered, S/T following linearly.
            auto snap = [&](__m256 &pa, __m256 &pc, __m256 &ta0, __m256 &ta1, __m256 ofs)
            {
                const __m256 o0 = pa, w = _mm256_sub_ps(pc, pa);
                const __m256 skip = _mm256_cmp_ps(_mm256_and_ps(w, absMask), eps, _CMP_LT_OQ);
                const __m256 lo = _mm256_min_ps(pc, pa), hi = _mm256_max_ps(pc, pa);
                const __m256 nlo = _mm256_sub_ps(_mm256_add_ps(ceilPs(_mm256_sub_ps(lo, ofs)), ofs), halfv);
                const __m256 nhi = _mm256_sub_ps(_mm256_add_ps(ceilPs(_mm256_sub_ps(hi, ofs)), ofs), halfv);
                const __m256 forward = _mm256_cmp_ps(pa, pc, _CMP_LE_OQ);
                const __m256 na = _mm256_blendv_ps(nhi, nlo, forward), nc = _mm256_blendv_ps(nlo, nhi, forward);
                const __m256 dt = _mm256_div_ps(_mm256_sub_ps(ta1, ta0), w);
                const __m256 t0n = _mm256_add_ps(ta0, _mm256_mul_ps(_mm256_sub_ps(na, o0), dt));
                const __m256 t1n = _mm256_add_ps(ta0, _mm256_mul_ps(_mm256_sub_ps(nc, o0), dt));
                pa = _mm256_blendv_ps(na, pa, skip);
                pc = _mm256_blendv_ps(nc, pc, skip);
                ta0 = _mm256_blendv_ps(t0n, ta0, skip);
                ta1 = _mm256_blendv_ps(t1n, ta1, skip);
            };
            snap(ax, cx, s0, s1, vofx);
            snap(ay, cy, t0, t1, vofy);
        }
        // Lanes whose geometry box is empty get zeros.
        alignas(32) int32_t emptyLane[8] = {};
        bool anyEmpty = false;
        if (geometry)
            for (uint32_t j = 0; j < m; ++j)
            {
                const GSPrimGeom &g = geometry[i + j];
                emptyLane[j] = (g.box[2] <= g.box[0] || g.box[3] <= g.box[1]) ? -1 : 0;
                anyEmpty |= emptyLane[j] != 0;
            }
        const __m256 keep = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(emptyLane)), _mm256_setzero_si256()));
        const __m256 px0 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(ax, vofx), vzero), vscale), vsh);
        const __m256 px1 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(cx, vofx), vzero), vscale), vsh);
        const __m256 py0 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(ay, vofy), vzero), vscale), vsh);
        const __m256 py1 = _mm256_add_ps(_mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(cy, vofy), vzero), vscale), vsh);
        __m256d zlo, zhi;
        t.z(1, zlo, zhi);
        zlo = _mm256_min_pd(_mm256_mul_pd(zlo, vzinv), done);
        zhi = _mm256_min_pd(_mm256_mul_pd(zhi, vzinv), done);
        const __m256 vz = _mm256_set_m128(_mm256_cvtpd_ps(zhi), _mm256_cvtpd_ps(zlo));
        const __m256 vrgba = _mm256_castsi256_ps(t.u(1, 16));
        const __m256 vfog = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_and_si256(t.u(1, 36), _mm256_set1_epi32(0xFF))), f255);
        // The six corners: (a,a) (c,a) (c,c) (a,a) (c,c) (a,c), with S/T/Q of the corner's vertex per axis.
        const __m256 X[6] = {px0, px1, px1, px0, px1, px0}, Y[6] = {py0, py0, py1, py0, py1, py1};
        const __m256 Sv[6] = {s0, s1, s1, s0, s1, s0}, Tv[6] = {t0, t0, t1, t0, t1, t1}, Qv[6] = {q0, q0, q1, q0, q1, q0};
        for (int k = 0; k < 6; ++k)
        {
            __m256 r0 = X[k], r1 = Y[k], r2 = vz, r3 = vrgba, r4 = Sv[k], r5 = Tv[k], r6 = Qv[k], r7 = vfog;
            if (anyEmpty)
            {
                r0 = _mm256_and_ps(r0, keep);
                r1 = _mm256_and_ps(r1, keep);
                r2 = _mm256_and_ps(r2, keep);
                r3 = _mm256_and_ps(r3, keep);
                r4 = _mm256_and_ps(r4, keep);
                r5 = _mm256_and_ps(r5, keep);
                r6 = _mm256_and_ps(r6, keep);
                r7 = _mm256_and_ps(r7, keep);
            }
            transpose8(r0, r1, r2, r3, r4, r5, r6, r7);
            PcVertex *dst = o + static_cast<size_t>(i) * 6u + k;
            if (m == 8u)
            {
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 0), r0);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 6), r1);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 12), r2);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 18), r3);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 24), r4);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 30), r5);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 36), r6);
                _mm256_storeu_ps(reinterpret_cast<float *>(dst + 42), r7);
            }
            else
            {
                _mm256_store_ps(rows[0], r0);
                _mm256_store_ps(rows[1], r1);
                _mm256_store_ps(rows[2], r2);
                _mm256_store_ps(rows[3], r3);
                _mm256_store_ps(rows[4], r4);
                _mm256_store_ps(rows[5], r5);
                _mm256_store_ps(rows[6], r6);
                _mm256_store_ps(rows[7], r7);
                for (uint32_t j = 0; j < m; ++j)
                    std::memcpy(dst + static_cast<size_t>(j) * 6u, rows[j], sizeof(PcVertex));
            }
        }
    }
}
} // namespace ps2x::pc_renderer
