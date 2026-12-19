#pragma once
// [legendia] Still pictures with black bars baked in (the story pictures of MAP.AFS: 512x512 8-bit textures drawn
// over the whole screen, band rows 62-386). Shared by the PC renderer (gs/pc/) and the test tool
// scripts/graphics/lbtest.cpp, which runs it on every picture of the game.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_upload_patch.h"

namespace legendia_letterbox
{
struct Result
{
    int top = 0, bot = 0; // the band's texel rows [top, bot)
    int r0 = 0, r1 = 0;   // the texel rows the draw shows
    float aspect = 0.0f;  // the band's aspect on a 4:3 TV
};

// True when the draw (a sprite, n = 2, or a triangle, n = 3, with an 8-bit texture over the whole scissor) shows
// such a picture; res says where the band is. With out, the vertices remapped so the band fills the scissor's
// height at the band's own aspect on a 16:9 screen (the frame's pixels shown 4/3 wider), about the frame's centre.
inline bool detect(const GSDrawState &st, const GSVertex *v, int n, const uint8_t *vram, Result &res, GSVertex *out)
{
    const GSContext &ctx = st.context;
    const GSTex0Reg &tx = ctx.tex0;
    if (!vram || !st.prim.tme || tx.psm != 0x13u || tx.csm != 0u || tx.tw < 8u || tx.th < 8u)
        return false;
    const bool sprite = st.prim.type == GS_PRIM_SPRITE && n == 2;
    if (!sprite && n != 3)
        return false;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    float x0 = v[0].x, x1 = v[0].x, y0 = v[0].y, y1 = v[0].y;
    for (int i = 1; i < n; ++i)
        x0 = std::min(x0, v[i].x), x1 = std::max(x1, v[i].x), y0 = std::min(y0, v[i].y), y1 = std::max(y1, v[i].y);
    x0 -= ofx, x1 -= ofx, y0 -= ofy, y1 -= ofy;
    const float sx0 = ctx.scissor.x0, sx1 = ctx.scissor.x1 + 1.0f, sy0 = ctx.scissor.y0, sy1 = ctx.scissor.y1 + 1.0f;
    if (x0 > sx0 + 0.5f || x1 < sx1 - 1.0f || y0 > sy0 + 0.5f || y1 < sy1 - 1.0f || sx1 - sx0 < 256.0f || sy1 - sy0 < 200.0f)
        return false;
    const float tw = static_cast<float>(1u << tx.tw), th = static_cast<float>(1u << tx.th);
    if (!st.prim.fst)
        for (int i = 1; i < n; ++i)
            if (v[i].q != v[0].q) // (no perspective)
                return false;
    auto texU = [&](const GSVertex &p) { return st.prim.fst ? p.u / 16.0f : p.s / p.q * tw; };
    auto texV = [&](const GSVertex &p) { return st.prim.fst ? p.v / 16.0f : p.t / p.q * th; };
    // The mapping u = a x + ua, v = bb y + va (texels per pixel; across only with x, down only with y).
    float a, ua, bb, va;
    if (sprite)
    {
        const float dx = v[1].x - v[0].x, dy = v[1].y - v[0].y;
        if (dx == 0.0f || dy == 0.0f)
            return false;
        a = (texU(v[1]) - texU(v[0])) / dx, bb = (texV(v[1]) - texV(v[0])) / dy;
    }
    else
    {
        const double ax = v[1].x - v[0].x, ay = v[1].y - v[0].y, bx = v[2].x - v[0].x, by = v[2].y - v[0].y;
        const double det = ax * by - ay * bx;
        if (std::fabs(det) < 1.0)
            return false;
        const double du1 = texU(v[1]) - texU(v[0]), du2 = texU(v[2]) - texU(v[0]);
        const double dv1 = texV(v[1]) - texV(v[0]), dv2 = texV(v[2]) - texV(v[0]);
        const double ux = (du1 * by - du2 * ay) / det, uy = (du2 * ax - du1 * bx) / det;
        const double vx = (dv1 * by - dv2 * ay) / det, vy = (dv2 * ax - dv1 * bx) / det;
        if (std::fabs(uy) > 1e-3 * std::fabs(ux) || std::fabs(vx) > 1e-3 * std::fabs(vy))
            return false;
        a = static_cast<float>(ux), bb = static_cast<float>(vy);
    }
    if (!(a > 0.0f) || !(bb > 0.0f))
        return false;
    ua = texU(v[0]) - v[0].x * a, va = texV(v[0]) - v[0].y * bb;
    const float u0 = ua + (sx0 + ofx) * a, vt0 = va + (sy0 + ofy) * bb;
    // The texels the pixels' centres sample (a row past the last pixel can hold anything: the 512x512 texture's
    // rows 448-511 are not shown, and picture 714 has white there).
    const int cu0 = std::max(0, static_cast<int>(std::floor(u0 + 0.5f * a)));
    const int cu1 = std::min(static_cast<int>(tw), static_cast<int>(std::floor(u0 + (sx1 - sx0 - 0.5f) * a)) + 1);
    const int r0 = std::max(0, static_cast<int>(std::floor(vt0 + 0.5f * bb)));
    const int r1 = std::min(static_cast<int>(th), static_cast<int>(std::floor(vt0 + (sy1 - sy0 - 0.5f) * bb)) + 1);
    if (cu1 - cu0 < 64 || r1 - r0 < 64)
        return false;
    // The palette's black entries (CSM1, CT32 or CT16 at CBP; CSA 0 for an 8-bit texture).
    const uint32_t *swz = gsupload::swizzleTables().data();
    std::array<bool, 256> black{};
    const gsupload::Locator cl(tx.cpsm);
    for (uint32_t i = 0; i < 256u; ++i)
    {
        const uint32_t j = (i & ~0x18u) | ((i & 8u) << 1) | ((i & 16u) >> 1);
        const uint32_t bit = cl.bitAddr(swz, tx.cbp, 1u, j & 15u, j >> 4);
        uint32_t r, g, b2;
        if (tx.cpsm == 0x00u || tx.cpsm == 0x01u)
        {
            const uint32_t c = reinterpret_cast<const uint32_t *>(vram)[bit >> 5];
            r = c & 255u, g = (c >> 8) & 255u, b2 = (c >> 16) & 255u;
        }
        else
        {
            const uint32_t c = reinterpret_cast<const uint16_t *>(vram)[bit >> 4];
            r = (c & 31u) << 3, g = ((c >> 5) & 31u) << 3, b2 = ((c >> 10) & 31u) << 3;
        }
        black[i] = r <= 16u && g <= 16u && b2 <= 16u;
    }
    const gsupload::Locator loc(0x13u);
    auto rowBlack = [&](int y)
    {
        for (int x = cu0; x < cu1; x += 2)
            if (!black[vram[loc.bitAddr(swz, tx.tbp0, tx.tbw, static_cast<uint32_t>(x), static_cast<uint32_t>(y)) >> 3]])
                return false;
        return true;
    };
    // The two rows at each edge are not looked at: a stretch a hair over 1:1 makes the last pixel row reach a
    // texel row past the picture (14 of the 15 pictures have white rows from 448 on), and bars must be 16 rows anyway.
    int top = r0 + 2, bot = r1 - 2;
    while (top < r1 && rowBlack(top))
        ++top;
    if (top >= r1)
        return false; // all black (a fade)
    while (bot > top && rowBlack(bot - 1))
        --bot;
    // Bars of at least 16 pixels at both edges, and the band about 1.6-2.6:1 on a 4:3 TV.
    const float topPx = (top - vt0) / bb, botPx = (vt0 + (sy1 - sy0) * bb - bot) / bb, bandPx = (bot - top) / bb;
    const float bandAspect = (4.0f / 3.0f) * (sy1 - sy0) / bandPx; // (the band spans the frame's width)
    if (topPx < 16.0f || botPx < 16.0f || bandAspect < 1.6f || bandAspect > 2.6f)
        return false;
    res.top = top, res.bot = bot, res.r0 = r0, res.r1 = r1, res.aspect = bandAspect;
    if (!out)
        return true;
    // The band over the scissor's height; across, the same texels per pixel times 4/3 (the 16:9 screen shows the
    // frame's pixels 4/3 wider than the 4:3 TV the picture was made for), about the frame's centre.
    const float b2 = static_cast<float>(bot - top) / (sy1 - sy0);
    const float a2 = (4.0f / 3.0f) * a * b2 / bb;
    const float xc = (sx0 + sx1) * 0.5f + ofx;
    const float uc = ua + xc * a;
    for (int i = 0; i < n; ++i)
    {
        out[i] = v[i];
        const float u = uc + (v[i].x - xc) * a2;
        const float t = static_cast<float>(top) + (v[i].y - (sy0 + ofy)) * b2;
        if (st.prim.fst)
        {
            out[i].u = static_cast<uint16_t>(std::clamp(u * 16.0f + 0.5f, 0.0f, 65535.0f));
            out[i].v = static_cast<uint16_t>(std::clamp(t * 16.0f + 0.5f, 0.0f, 65535.0f));
        }
        else
        {
            out[i].s = u / tw * v[i].q;
            out[i].t = t / th * v[i].q;
        }
    }
    return true;
}
} // namespace legendia_letterbox
