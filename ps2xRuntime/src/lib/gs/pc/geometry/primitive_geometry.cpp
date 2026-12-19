// Primitive geometry and vertices, one primitive at a time.
#include "primitive_geometry.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <immintrin.h>
#include <limits>

namespace ps2x::pc_renderer
{
// [legendia] The texels a primitive reads whose texel coordinates span u0..u1, v0..v1 (texBox, with kTexBox when it
// can be said: CLAMP, or REPEAT within the texture). Also for a model block (Renderer::submitModel).
void pcTexBox(const GSDrawState &st, float u0, float u1, float v0, float v1, GSPrimGeom &g, bool exactPoints)
{
    const GSContext &ctx = st.context;
    const GSTex0Reg &tex = ctx.tex0;
    const int tw = 1 << std::min<int>(tex.tw, 10), th = 1 << std::min<int>(tex.th, 10);
    // The texels read (exclusive ends): nearest floor(u); bilinear the pair around u - 0.5 (a second texel of
    // weight 0 at an exact texel centre is not counted).
    int iu0, iu1, iv0, iv1;
    if (st.linearFilter)
    {
        iu0 = static_cast<int>(std::floor(u0 - 0.5f));
        iu1 = static_cast<int>(std::ceil(u1 - 0.5f)) + 1;
        iv0 = static_cast<int>(std::floor(v0 - 0.5f));
        iv1 = static_cast<int>(std::ceil(v1 - 0.5f)) + 1;
    }
    else
    {
        iu0 = static_cast<int>(std::floor(u0));
        iu1 = static_cast<int>(std::floor(u1)) + 1;
        iv0 = static_cast<int>(std::floor(v0));
        iv1 = static_cast<int>(std::floor(v1)) + 1;
    }
    const int eu0 = iu0, eu1 = iu1, ev0 = iv0, ev1 = iv1; // (the texels the GS reads at those coordinates)
    {
        // A texel of margin where the sampling points are not computed exactly here (S/T/Q, bilinear, triangles);
        // FST sprites with nearest sampling are exact (their single-page reads stay single-page).
        const int margin = (!st.prim.fst || st.linearFilter || st.prim.type != GS_PRIM_SPRITE) ? 1 : 0;
        iu0 -= margin;
        iv0 -= margin;
        iu1 += margin;
        iv1 += margin;
    }
    const uint32_t wms = static_cast<uint32_t>(ctx.clamp & 3u), wmt = static_cast<uint32_t>((ctx.clamp >> 2) & 3u);
    // (lo, hi: the axis' MIN and MAX of CLAMP, for the region modes.)
    auto axis = [](int a0, int a1, int size, uint32_t mode, int lo, int hi, int &o0, int &o1)
    {
        if (mode == 2u) // REGION_CLAMP: every coordinate is clamped to [MIN, MAX], so those are the texels read
        {
            if (lo > hi)
                return false;
            o0 = std::clamp(a0, lo, hi);
            o1 = std::clamp(a1, lo + 1, hi + 1);
        }
        else if (mode == 3u) // REGION_REPEAT: (c & MIN) | MAX, within [MAX, MIN | MAX]
        {
            o0 = hi;
            o1 = (lo | hi) + 1;
        }
        else if (mode == 1u || (a0 >= 0 && a1 <= size)) // CLAMP, or inside
        {
            o0 = std::clamp(a0, 0, size - 1);
            o1 = std::clamp(a1, 1, size);
        }
        else if (a1 > a0 && ((a0 ^ (a1 - 1)) & ~(size - 1)) == 0)
        {
            // REPEAT outside [0, size) within one period: the texels of that span (the battle transition's blur
            // reads its 640-wide buffer at such coordinates; all of TW x TH counted 72 pages for a 24 x 2 read).
            o0 = a0 & (size - 1);
            o1 = o0 + (a1 - a0);
        }
        else
        {
            o0 = 0;
            o1 = size;
        }
        return true;
    };
    // The region modes too, for sprites: a texture the game cuts out of a larger area with REGION_CLAMP (the battle
    // transition's 256x224 blur buffers, TW x TH 256x256) reads no texel outside the region; taking all of TW x TH
    // counted the pages after it, another buffer's, and sent every such read through the VRAM. (Triangles keep no
    // box in the region modes, as before: the series paths, pcTriGeometry8, work them out without one.)
    const bool s_noBox = g_pcEnv_PS2X_PC_NO_TEXBOX; // debug: the whole texture (TW/TH)
    const bool s_noRegionBox = g_pcEnv_PS2X_PC_NO_REGION_TEXBOX; // debug: no box for the region modes (as before)
    const bool region = wms >= 2u || wmt >= 2u;
    if (!s_noBox && (!region || (!s_noRegionBox && st.prim.type == GS_PRIM_SPRITE)) && std::isfinite(u0) && std::isfinite(u1) && std::isfinite(v0) &&
        std::isfinite(v1))
    {
        const uint64_t clamp = ctx.clamp;
        const int minu = static_cast<int>((clamp >> 4) & 0x3FFu), maxu = static_cast<int>((clamp >> 14) & 0x3FFu);
        const int minv = static_cast<int>((clamp >> 24) & 0x3FFu), maxv = static_cast<int>((clamp >> 34) & 0x3FFu);
        if (axis(iu0, iu1, tw, wms, minu, maxu, g.texBox[0], g.texBox[2]) && axis(iv0, iv1, th, wmt, minv, maxv, g.texBox[1], g.texBox[3]) &&
            g.texBox[2] > g.texBox[0] && g.texBox[3] > g.texBox[1])
            g.flags |= GSPrimGeom::kTexBox;
        // The texels the GS itself reads (texExact), where the coordinates given are its sampling points (an FST
        // sprite) and a region mode is on: the margin's texel before the first one wraps under REGION_REPEAT to the
        // far end of the region, and one past a REGION_CLAMP buffer's last page is another buffer's. What reads a
        // target's image by address (bindTexture, "rtt mapped") decides by these.
        auto exact = [](int a0, int a1, int size, uint32_t mode, int lo, int hi, int &o0, int &o1)
        {
            if (a1 <= a0)
                return false;
            if (mode == 2u) // REGION_CLAMP
            {
                if (lo > hi)
                    return false;
                o0 = std::clamp(a0, lo, hi);
                o1 = std::clamp(a1 - 1, lo, hi) + 1;
            }
            else if (mode == 3u) // REGION_REPEAT: (c & MIN) | MAX of each coordinate (a short span), else its bounds
            {
                if (a1 - a0 > 64)
                {
                    o0 = hi;
                    o1 = (lo | hi) + 1;
                }
                else
                {
                    int mn = 1024, mx = -1;
                    for (int c = a0; c < a1; ++c)
                    {
                        const int r = (c & lo) | hi;
                        mn = std::min(mn, r);
                        mx = std::max(mx, r);
                    }
                    o0 = mn;
                    o1 = mx + 1;
                }
            }
            else if (mode == 1u) // CLAMP
            {
                o0 = std::clamp(a0, 0, size - 1);
                o1 = std::clamp(a1 - 1, 0, size - 1) + 1;
            }
            else if (a0 >= 0 && a1 <= size) // REPEAT, inside
            {
                o0 = a0;
                o1 = a1;
            }
            else
            {
                o0 = 0;
                o1 = size;
            }
            return true;
        };
        int e[4];
        if (exactPoints && region && (g.flags & GSPrimGeom::kTexBox) && exact(eu0, eu1, tw, wms, minu, maxu, e[0], e[2]) &&
            exact(ev0, ev1, th, wmt, minv, maxv, e[1], e[3]))
        {
            for (int k = 0; k < 4; ++k)
                g.texExact[k] = static_cast<int16_t>(e[k]);
            g.flags |= GSPrimGeom::kTexExact;
        }
    }
}

// [legendia] A primitive's geometry (GSPrimGeom): the pixels it can cover and the texels it reads. It depends on the
// GS state, the vertices and the scale only, so the decode thread works it out for a whole series
// (GSPcBackend::SeriesGeometry) and the worker takes it from there (submitOne computes it itself for the primitives
// that come another way).
void pcPrimGeometry(const GSDrawState &st, const GSVertex *v, int n, uint32_t scale, GSPrimGeom &g)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    g.flags = 0u;

    // Scissor (inclusive) and the pages the draw can touch.
    const int sx0 = ctx.scissor.x0, sy0 = ctx.scissor.y0, sx1 = ctx.scissor.x1 + 1, sy1 = ctx.scissor.y1 + 1;
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    for (int i = 0; i < n; ++i)
    {
        minx = std::min(minx, v[i].x - ofx);
        maxx = std::max(maxx, v[i].x - ofx);
        miny = std::min(miny, v[i].y - ofy);
        maxy = std::max(maxy, v[i].y - ofy);
    }
    // Lines and points cover the pixels around their vertices (drawn as quads half a pixel to each side).
    if (n <= 2 && st.prim.type != GS_PRIM_SPRITE)
    {
        minx -= 0.5f;
        miny -= 0.5f;
        maxx += 1.0f;
        maxy += 1.0f;
    }
    // A scaled image samples a triangle at each GS pixel's sub-pixels (x + j / S, see emit): a thin triangle that
    // misses every GS sampling point still covers sub-pixels (dropping it left holes in faces at scale 4, where the
    // mesh behind showed through as dark lines on noses and cheeks). Its GS pixels start S - 1 sub-pixels earlier.
    if (scale > 1u && n == 3 && st.prim.type != GS_PRIM_SPRITE)
    {
        const float early = static_cast<float>(scale - 1u) / static_cast<float>(scale);
        minx -= early;
        miny -= early;
    }
    // The pixels a primitive can cover: the GS samples at integer coordinates with x0 <= x < x1 (top-left rule), so
    // [ceil(min), ceil(max)). A bound one pixel larger marks pages the draw never writes, and their write-back
    // puts the target's stale copy over newer VRAM.
    g.box[0] = std::max(sx0, static_cast<int>(std::ceil(minx)));
    g.box[1] = std::max(sy0, static_cast<int>(std::ceil(miny)));
    g.box[2] = std::min(sx1, static_cast<int>(std::ceil(maxx)));
    g.box[3] = std::min(sy1, static_cast<int>(std::ceil(maxy)));
    if (g.box[2] <= g.box[0] || g.box[3] <= g.box[1] || !st.prim.tme)
        return;

    // The texels the primitive reads (texBox): CLAMP, or REPEAT within the texture.
    const GSTex0Reg &tex = ctx.tex0;
    const int tw = 1 << std::min<int>(tex.tw, 10), th = 1 << std::min<int>(tex.th, 10);
    float u0 = 1e9f, v0 = 1e9f, u1 = -1e9f, v1 = -1e9f;
    for (int i = 0; i < n; ++i)
    {
        float uu, vv;
        if (st.prim.fst)
        {
            uu = static_cast<float>(v[i].u) / 16.0f;
            vv = static_cast<float>(v[i].v) / 16.0f;
        }
        else
        {
            const float q = v[i].q != 0.0f ? v[i].q : 1.0f;
            uu = v[i].s / q * static_cast<float>(tw);
            vv = v[i].t / q * static_cast<float>(th);
        }
        u0 = std::min(u0, uu);
        u1 = std::max(u1, uu);
        v0 = std::min(v0, vv);
        v1 = std::max(v1, vv);
    }
    // A sprite samples at its pixels: the last texel is at u1 - du (du per pixel), not at u1.
    if (st.prim.type == GS_PRIM_SPRITE && n >= 2 && st.prim.fst)
    {
        // A sprite samples at the pixels it covers, ceil(x0) .. ceil(x1) - 1, with U interpolated from the
        // first vertex: the exact U range of those samples (whichever way U runs).
        auto range = [](float p0, float p1, float t0, float t1, float &lo, float &hi)
        {
            const float a = std::min(p0, p1), b = std::max(p0, p1);
            const float first = std::ceil(a), last = std::ceil(b) - 1.0f;
            if (last < first || b - a < 1e-6f)
                return;
            const float dt = (t1 - t0) / (p1 - p0);
            const float ta = t0 + (first - p0) * dt, tb = t0 + (last - p0) * dt;
            lo = std::min(ta, tb);
            hi = std::max(ta, tb);
        };
        range(v[0].x, v[1].x, static_cast<float>(v[0].u) / 16.0f, static_cast<float>(v[1].u) / 16.0f, u0, u1);
        range(v[0].y, v[1].y, static_cast<float>(v[0].v) / 16.0f, static_cast<float>(v[1].v) / 16.0f, v0, v1);
        pcTexBox(st, u0, u1, v0, v1, g, true);
        return;
    }
    pcTexBox(st, u0, u1, v0, v1, g, false);
}

// [legendia] The vertices the renderer draws for one primitive (two triangles for a sprite, line or point), in target
// pixels at the scale, the target at (dx, dy) in the window, depth divided by zscale. Returns how many it wrote to out
// (up to 6; 0: no primitive of that kind). A pure function of its arguments: the decode thread works the vertices out
// ahead (GSPcBackend::SeriesVertices, at offset 0 and the depth scale the state implies) and the worker takes them when
// its target matches, otherwise it calls this itself (submitOne): the same code either way.
int pcPrimVertices(const GSDrawState &st, const GSVertex *bv, int n, uint32_t scale, int32_t dx, int32_t dy, double zscale, PcVertex *out)
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    const float fscale = static_cast<float>(scale), fdx = static_cast<float>(dx), fdy = static_cast<float>(dy);
    // [legendia] zscale is a power of two (2^16, 2^24 or 2^32: depthScale, pcStateZScale), so multiplying by its
    // reciprocal gives exactly the quotient; the three are constants (a division per primitive showed in the profile).
    const double zinv = zscale == 16777216.0 ? 1.0 / 16777216.0 : zscale == 65536.0 ? 1.0 / 65536.0
                      : zscale == 4294967296.0 ? 1.0 / 4294967296.0 : 1.0 / zscale;
    // Fog as a fraction: the 256 quotients fog / 255.0f, worked out once (the same floats as the division per vertex).
    static const auto s_fog = []
    {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i)
            t[static_cast<size_t>(i)] = static_cast<float>(i) / 255.0f;
        return t;
    }();
    // [legendia] The caller's vertices are read directly, field by field: copying them first (as this did) wrote the
    // copies in pieces and read them back whole, which stalled on store forwarding (~16 % of this function).
    // Flat shading (IIP 0) takes the last vertex's colour.
    auto rgbaOf = [](const GSVertex &p)
    {
        return static_cast<uint32_t>(p.r) | (static_cast<uint32_t>(p.g) << 8) | (static_cast<uint32_t>(p.b) << 16) | (static_cast<uint32_t>(p.a) << 24);
    };
    const bool iip = st.prim.iip != 0;
    int nout = 0;
    // A vertex at (x, y) with depth, colour and fog of its own.
    auto emit = [&](float x, float y, double z, uint32_t rgba, uint8_t fog, float s, float t, float q, float shift = -1.0f)
    {
        PcVertex o;
        // The GS samples a pixel at its integer coordinate; a scaled image samples the S x S sub-pixels centred on
        // it (x - (S - 1) / 2S .. x + (S - 1) / 2S), so they stay inside the texel the GS reads there (sampling from
        // the top-left reached nearly a texel further and showed the next strip's texels as lines at strip seams).
        // A triangle passes shift = 0.5 (see there).
        const float sh = shift >= 0.0f ? shift : 0.5f * fscale;
        o.x = (x - ofx + fdx) * fscale + sh;
        o.y = (y - ofy + fdy) * fscale + sh;
        o.z = static_cast<float>(std::min(z * zinv, 1.0));
        o.rgba = rgba;
        o.s = s;
        o.t = t;
        o.q = q;
        o.fog = s_fog[fog];
        out[nout++] = o;
    };
    auto stq = [&](const GSVertex &p, float &s, float &t, float &q)
    {
        if (st.prim.fst)
        {
            s = static_cast<float>(p.u) / 16.0f;
            t = static_cast<float>(p.v) / 16.0f;
            q = 1.0f;
        }
        else
        {
            s = p.s;
            t = p.t;
            q = p.q;
        }
    };
    const GSPrimType type = st.prim.type;
    if (type == GS_PRIM_SPRITE && n >= 2)
    {
        // Two corners; colour, depth and fog of the second vertex; S/T/Q (or U/V) interpolated between them.
        const GSVertex &cv = bv[1];
        float ax = bv[0].x, ay = bv[0].y, cx = cv.x, cy = cv.y;
        const double z = cv.z;
        const uint32_t rgba = rgbaOf(cv);
        const uint8_t fog = cv.fog;
        float s0, t0, q0, s1, t1, q1;
        stq(bv[0], s0, t0, q0);
        stq(cv, s1, t1, q1);
        if (scale > 1u)
        {
            // At a higher resolution a sprite covers exactly the sub-pixels of the GS pixels it covers,
            // [ceil(x0), ceil(x1)): edges between GS pixels (sprites that meet with a fraction of a pixel between
            // them, as the movie's strips do) would otherwise leave sub-pixel gaps (dark lines) or overlaps. The
            // corners move to X - 0.5 (where the scaled raster puts the edge of GS pixel X) and S/T follow linearly.
            float ofs = ofx;
            auto snap = [&](float &pa, float &pc, float &ta0, float &ta1)
            {
                const float o = pa, w = pc - pa;
                if (std::fabs(w) < 1e-6f)
                    return;
                const float lo = std::min(pa, pc), hi = std::max(pa, pc);
                const float nlo = std::ceil(lo - ofs) + ofs - 0.5f, nhi = std::ceil(hi - ofs) + ofs - 0.5f;
                const float na = pa <= pc ? nlo : nhi, nc = pa <= pc ? nhi : nlo;
                const float dt = (ta1 - ta0) / w;
                const float t0n = ta0 + (na - o) * dt, t1n = ta0 + (nc - o) * dt;
                pa = na;
                pc = nc;
                ta0 = t0n;
                ta1 = t1n;
            };
            snap(ax, cx, s0, s1);
            ofs = ofy;
            snap(ay, cy, t0, t1);
        }
        emit(ax, ay, z, rgba, fog, s0, t0, q0);
        emit(cx, ay, z, rgba, fog, s1, t0, q0);
        emit(cx, cy, z, rgba, fog, s1, t1, q1);
        emit(ax, ay, z, rgba, fog, s0, t0, q0);
        emit(cx, cy, z, rgba, fog, s1, t1, q1);
        emit(ax, cy, z, rgba, fog, s0, t1, q0);
    }
    else if (n == 3)
    {
        float s[3], t[3], q[3];
        for (int i = 0; i < 3; ++i)
            stq(bv[i], s[i], t[i], q[i]);
        float shift = -1.0f;
        const bool noTriCover = g_pcEnv_PS2X_PC_NO_TRICOVER; // debug: centred triangles
        if (scale > 1u && !noTriCover)
        {
            // At a higher resolution a triangle covers the sub-pixels of the GS pixels it covers: an edge on an
            // integer GS coordinate (a full-screen quad, a fade) starts at that GS pixel's first sub-pixel, as at
            // scale 1 (centred sub-pixels left the first S / 2 columns and rows of the screen undrawn: lines at
            // the left and top edges). The texture coordinates stay those of the centred sub-pixels (sampling as
            // the GS does, see emit): S/T/Q are linear in screen space, so each moves back by its gradient times
            // the (S / 2 - 0.5) / S GS pixels the raster moved.
            shift = 0.5f;
            const float x1 = bv[1].x - bv[0].x, y1 = bv[1].y - bv[0].y, x2 = bv[2].x - bv[0].x, y2 = bv[2].y - bv[0].y;
            const float det = x1 * y2 - x2 * y1;
            if (st.prim.tme && std::fabs(det) > 1e-6f)
            {
                const float d = (0.5f * fscale - 0.5f) / fscale;
                auto move = [&](float (&a)[3])
                {
                    const float a1 = a[1] - a[0], a2 = a[2] - a[0];
                    const float g = ((a1 * y2 - a2 * y1) + (a2 * x1 - a1 * x2)) / det; // d/dx + d/dy
                    for (float &e : a)
                        e -= d * g;
                };
                move(s);
                move(t);
                if (!st.prim.fst)
                    move(q);
            }
        }
        const uint32_t flat = rgbaOf(bv[2]);
        for (int i = 0; i < 3; ++i)
            emit(bv[i].x, bv[i].y, bv[i].z, iip ? rgbaOf(bv[i]) : flat, bv[i].fog, s[i], t[i], q[i], shift);
    }
    else if (n == 2)
    {
        // A line: one pixel per step along its major axis (the GS's DDA), as a quad one pixel across the minor
        // axis: half a pixel to each side of the line, so each column (row) holds exactly one pixel centre.
        const GSVertex &a = bv[0], &c = bv[1];
        uint32_t ca = iip ? rgbaOf(a) : rgbaOf(c), cc = rgbaOf(c);
        float s0, t0, q0, s1, t1, q1;
        stq(a, s0, t0, q0);
        stq(c, s1, t1, q1);
        const bool xMajor = std::fabs(c.x - a.x) >= std::fabs(c.y - a.y);
        const float ex = xMajor ? 0.0f : 0.5f, ey = xMajor ? 0.5f : 0.0f;
        float ax = a.x, ay = a.y, cx = c.x, cy = c.y;
        double az = a.z, cz = c.z;
        if (scale > 1u)
        {
            // At a higher resolution the line covers exactly the sub-pixels of the GS pixels it covers along its
            // major axis, [ceil(m0), ceil(m1)), as a sprite does (above): its ends move to M - 0.5, where the scaled
            // raster puts the edge of GS pixel M, and everything else follows along the line. Without this a line
            // from the target's edge started half a GS pixel inside it: the rows of lines that wipe the screen
            // between scenes left a strip of the old picture at the left edge.
            const float ma = xMajor ? ax : ay, mc = xMajor ? cx : cy, of = xMajor ? ofx : ofy;
            const float w = mc - ma;
            if (std::fabs(w) >= 1e-6f)
            {
                const float lo = std::min(ma, mc), hi = std::max(ma, mc);
                const float nlo = std::ceil(lo - of) + of - 0.5f, nhi = std::ceil(hi - of) + of - 0.5f;
                const float ka = ((ma <= mc ? nlo : nhi) - ma) / w, kc = ((ma <= mc ? nhi : nlo) - ma) / w;
                auto mix = [&](float &p, float &r)
                {
                    const float o = p, d = r - p;
                    p = o + ka * d;
                    r = o + kc * d;
                };
                mix(ax, cx);
                mix(ay, cy);
                mix(s0, s1);
                mix(t0, t1);
                mix(q0, q1);
                {
                    const double o = az, d = cz - az;
                    az = std::max(o + static_cast<double>(ka) * d, 0.0);
                    cz = std::max(o + static_cast<double>(kc) * d, 0.0);
                }
                if (ca != cc)
                {
                    uint32_t na = 0u, nc = 0u;
                    for (int sh8 = 0; sh8 < 32; sh8 += 8)
                    {
                        float p = static_cast<float>((ca >> sh8) & 0xFFu), r = static_cast<float>((cc >> sh8) & 0xFFu);
                        mix(p, r);
                        na |= static_cast<uint32_t>(std::lround(std::clamp(p, 0.0f, 255.0f))) << sh8;
                        nc |= static_cast<uint32_t>(std::lround(std::clamp(r, 0.0f, 255.0f))) << sh8;
                    }
                    ca = na;
                    cc = nc;
                }
            }
        }
        const float a1x = ax - ex, a1y = ay - ey, a2x = ax + ex, a2y = ay + ey;
        const float c1x = cx - ex, c1y = cy - ey, c2x = cx + ex, c2y = cy + ey;
        emit(a1x, a1y, az, ca, a.fog, s0, t0, q0);
        emit(c1x, c1y, cz, cc, c.fog, s1, t1, q1);
        emit(c2x, c2y, cz, cc, c.fog, s1, t1, q1);
        emit(a1x, a1y, az, ca, a.fog, s0, t0, q0);
        emit(c2x, c2y, cz, cc, c.fog, s1, t1, q1);
        emit(a2x, a2y, az, ca, a.fog, s0, t0, q0);
    }
    else if (n == 1)
    {
        // A point: the pixel it falls on (the half-pixel square around it, all of its sub-pixels when scaled).
        const GSVertex &a = bv[0];
        const uint32_t rgba = rgbaOf(a);
        float s0, t0, q0;
        stq(a, s0, t0, q0);
        const float x = std::floor(a.x - ofx + 0.5f) + ofx - 0.5f;
        const float y = std::floor(a.y - ofy + 0.5f) + ofy - 0.5f;
        emit(x, y, a.z, rgba, a.fog, s0, t0, q0);
        emit(x + 1.0f, y, a.z, rgba, a.fog, s0, t0, q0);
        emit(x + 1.0f, y + 1.0f, a.z, rgba, a.fog, s0, t0, q0);
        emit(x, y, a.z, rgba, a.fog, s0, t0, q0);
        emit(x + 1.0f, y + 1.0f, a.z, rgba, a.fog, s0, t0, q0);
        emit(x, y + 1.0f, a.z, rgba, a.fog, s0, t0, q0);
    }
    return nout;
}
// [legendia] Upright rectangles drawn as two triangles (a whole-screen picture, a band: a strip of four vertices) at a
// higher resolution: they cover exactly the sub-pixels of the GS pixels they cover, as a sprite does (pcPrimVertices).
// With its right edge at 511.5 the GS fills pixel 511, but the raster stopped half way through it, and the scene behind
// showed as a thin strip. The corners move to the whole coordinates the GS rounds them up to, S/T following linearly.
// Only when everything the series draws is such rectangles (one depth, no perspective): a lone right-angled triangle of
// a model has neighbours its edges must keep meeting. out: the series' vertices (three per triangle, offset 0).
void pcSnapRects(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, const GSPrimGeom *geometry, PcVertex *out)
{
    static const bool s_off = std::getenv("PS2X_PC_NO_RECT_COVER") != nullptr; // debug
    if (s_off || g_pcEnv_PS2X_PC_NO_TRICOVER || scale <= 1u || count < 2u)
        return;
    auto empty = [&](uint32_t i)
    {
        const GSVertex *t = v + static_cast<size_t>(i) * 3u;
        return (geometry && (geometry[i].box[2] <= geometry[i].box[0] || geometry[i].box[3] <= geometry[i].box[1])) ||
               (t[1].x - t[0].x) * (t[2].y - t[0].y) == (t[2].x - t[0].x) * (t[1].y - t[0].y);
    };
    // The vertex at the right angle between two edges along the axes; -1: none.
    auto corner = [](const GSVertex *t)
    {
        for (int k = 0; k < 3; ++k)
        {
            const GSVertex &p = t[k], &a = t[(k + 1) % 3], &b = t[(k + 2) % 3];
            if ((p.x == a.x && p.y == b.y) || (p.x == b.x && p.y == a.y))
                return k;
        }
        return -1;
    };
    auto flat = [&](const GSVertex *t, const GSVertex &r) { return t[0].z == r.z && t[1].z == r.z && t[2].z == r.z && (st.prim.fst || !st.prim.tme || (t[0].q == r.q && t[1].q == r.q && t[2].q == r.q)); };
    auto at = [](const GSVertex *t, float x, float y) { return (t[0].x == x && t[0].y == y) || (t[1].x == x && t[1].y == y) || (t[2].x == x && t[2].y == y); };
    bool any = false;
    for (uint32_t i = 0; i < count; ++i)
    {
        if (empty(i))
            continue;
        const GSVertex *t = v + static_cast<size_t>(i) * 3u, *u = t + 3;
        const int k = corner(t);
        if (k < 0 || i + 1u >= count || empty(i + 1u) || !flat(t, t[0]) || !flat(u, t[0]))
            return;
        // The other half: the same diagonal, and the fourth corner.
        const GSVertex &p = t[k], &a = t[(k + 1) % 3], &b = t[(k + 2) % 3];
        const float ox = p.x == a.x ? b.x : a.x, oy = p.y == a.y ? b.y : a.y;
        if (!at(u, a.x, a.y) || !at(u, b.x, b.y) || !at(u, ox, oy))
            return;
        any = true;
        ++i;
    }
    if (!any)
        return;
    const float ofx = static_cast<float>(st.context.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(st.context.xyoffset.ofy) / 16.0f;
    const float fscale = static_cast<float>(scale);
    for (uint32_t i = 0; i < count; ++i)
    {
        if (empty(i))
            continue;
        const GSVertex *t = v + static_cast<size_t>(i) * 3u;
        PcVertex *o = out + static_cast<size_t>(i) * 3u;
        const float x1 = t[1].x - t[0].x, y1 = t[1].y - t[0].y, x2 = t[2].x - t[0].x, y2 = t[2].y - t[0].y, det = x1 * y2 - x2 * y1;
        const float s1 = o[1].s - o[0].s, s2 = o[2].s - o[0].s, t1 = o[1].t - o[0].t, t2 = o[2].t - o[0].t;
        const float sx = (s1 * y2 - s2 * y1) / det, sy = (s2 * x1 - s1 * x2) / det, tx = (t1 * y2 - t2 * y1) / det, ty = (t2 * x1 - t1 * x2) / det;
        for (int k = 0; k < 3; ++k)
        {
            const float dx = std::ceil(t[k].x - ofx) - (t[k].x - ofx), dy = std::ceil(t[k].y - ofy) - (t[k].y - ofy);
            o[k].x += dx * fscale;
            o[k].y += dy * fscale;
            o[k].s += sx * dx + sy * dy;
            o[k].t += tx * dx + ty * dy;
        }
    }
}

// How many vertices pcPrimVertices writes per primitive of a series (its kind and vertex count are the series').
// [legendia] Soft smoke: the states the game draws smoke, dust and spray with. A small perspective texture blended by its alpha
// over the scene (Cs * As + Cd * (1 - As)), behind what is nearer, without writing depth or fog. Not the additive ones: those are
// glows, which sit right on what glows. (The world's own textures come from 1024 x 1024 pages.)
bool pcSoftSmokeState(const GSDrawState &st)
{
    const GSContext &ctx = st.context;
    const uint64_t test = ctx.test;
    return softSmoke() && st.prim.tme && !st.prim.fst && st.prim.abe && !st.prim.fge && (ctx.alpha & 0xFFu) == 0x44u && ctx.zbuf.zmask &&
           ((test >> 16) & 1u) != 0u && ((test >> 17) & 3u) >= 2u && ctx.tex0.tw <= 8u && ctx.tex0.th <= 8u &&
           (st.prim.type == GS_PRIM_TRIANGLE || st.prim.type == GS_PRIM_TRISTRIP || st.prim.type == GS_PRIM_TRIFAN);
}
// A puff faces the camera: one depth at all corners (anything else is not faded, 0). The game works the corners out one by
// one, and its rounding sets them up to 0.17 % apart, differently every frame; what really slants starts at 1 %. The limit
// (1/256) lies between: at 1/4096 a puff's triangles went in and out of the rule, and the smoke flickered. It stands for a ball
// of smoke as deep as it is wide, so it fades over a distance in proportion to its size. The game's Z is proportional
// to 1 / distance (the same constant in every scene), so the surface is (Z puff / Z surface - 1) of the puff's distance
// behind it, and the size in the same measure is pixels / focal length: the shader needs one factor per puff. The
// longest side is the diagonal, the same for both of its triangles. Nearly opaque ones are pictures, not smoke.
void pcSoftSmokeFade(const GSDrawState &st, const GSVertex *bv, int n, PcVertex *out, int k)
{
    float fade = 0.0f;
    if (n == 3)
    {
        const double lo = std::min({bv[0].z, bv[1].z, bv[2].z}), hi = std::max({bv[0].z, bv[1].z, bv[2].z});
        const int a = st.prim.iip ? std::max({bv[0].a, bv[1].a, bv[2].a}) : bv[2].a;
        if (hi > 0.0 && hi - lo <= 8.0 + hi / 256.0 && a < 0x78)
        {
            auto side = [&](int i, int j) { return std::hypot(static_cast<float>(bv[i].x - bv[j].x), static_cast<float>(bv[i].y - bv[j].y)); };
            static const float s_deep = [] { const char *e = std::getenv("PS2X_PC_SOFT_SMOKE_DEPTH"); return e ? static_cast<float>(std::atof(e)) : 0.35f; }();
            constexpr float kFocal = 600.0f; // GS pixels, about the game's usual view
            const float size = std::max({side(0, 1), side(1, 2), side(2, 0), 1.0f});
            fade = kFocal / (size * s_deep * std::min(1.0f, static_cast<float>(0x78 - a) / 32.0f));
        }
    }
    for (int i = 0; i < k; ++i)
        out[i].fog = fade;
}
int pcPrimVertexCount(const GSDrawState &st, int n)
{
    return (st.prim.type == GS_PRIM_SPRITE && n >= 2) ? 6 : n == 3 ? 3 : (n == 2 || n == 1) ? 6 : 0;
}
// The depth scale the worker divides by when the state's depth target is used as it stands (submitOne: depthScale of
// the resolved target, 2^24 without one).
double pcStateZScale(const GSDrawState &st)
{
    const GSContext &ctx = st.context;
    const uint64_t test = ctx.test;
    const bool zte = ((test >> 16) & 1u) != 0u;
    const int ztst = static_cast<int>((test >> 17) & 3u);
    if (!(zte && !(ztst == 1 && ctx.zbuf.zmask)))
        return 16777216.0;
    const uint32_t psm = ctx.zbuf.psm | 0x30u;
    return psm == GS_PSM_Z32 ? 4294967296.0 : (psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) ? 65536.0 : 16777216.0;
}
// [legendia] PS2X_PC_SERIES_SIMD_CHECK=1: the scalar functions run too and every primitive is compared; the counts
// are printed every 2^16 primitives.
bool pcSeriesSimdCheck()
{
    static const bool s_on = std::getenv("PS2X_PC_SERIES_SIMD_CHECK") != nullptr;
    return s_on;
}
void pcSeriesSimdCount(bool same, const char *what)
{
    static std::atomic<uint64_t> s_n{0}, s_bad{0};
    if (!same && s_bad.fetch_add(1) < 8u)
        std::fprintf(stderr, "[series simd] %s differs\n", what);
    const uint64_t n = s_n.fetch_add(1) + 1u;
    if ((n & ((1u << 16) - 1u)) == 0u)
        std::fprintf(stderr, "[series simd] checked %llu, differing %llu\n", static_cast<unsigned long long>(n), static_cast<unsigned long long>(s_bad.load()));
}
} // namespace ps2x::pc_renderer
