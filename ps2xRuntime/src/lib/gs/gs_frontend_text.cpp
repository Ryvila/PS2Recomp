// [legendia] GS (the frontend): a text item's letters as sprites of the atlas. Moved out of gs_frontend.cpp unchanged.
#include "gs_frontend_internal.h"

// [legendia] The letters of a text item (gs/pc/text/text_item.h) as sprites of the atlas, in the registers the game's
// text is drawn with (its run's start set them: FUN_0022E280), and with the registers left as the game's own letters
// leave them: PRIM, the colour, and TEST after a letter with an outline or a shadow.
void GS::processTextItem(const uint8_t *p, uint32_t qwords)
{
    namespace text = ps2x::text;
    settleMaterials();
    flushSeries();
    writeRegisterUnlocked(GS_REG_PRIM, 0x15Eu);
    const uint32_t known = text::g_glyphCount.load(std::memory_order_acquire);
    GSTex0Reg &tex0 = m_ctx[0].tex0;
    const GSTex0Reg game = tex0;
    tex0.tbp0 = text::kAtlasTexture;
    tex0.tbw = 16;
    tex0.psm = GS_PSM_CT32;
    tex0.tw = tex0.th = 10;
    ++m_drawStateGen;
    // A letter with an outline or a shadow is two states: the rectangles under it (no alpha test), then its own (alpha
    // test, a failing pixel written without its depth). The letters of a run go as two series, all the rectangles
    // under them and then all their own, as long as that gives every pixel the same draws in the same order with the
    // same depth before each: the letters have the same two depths, and no rectangle under a letter covers a pixel
    // of an earlier letter's own in the group (it would be tested against that letter's depth, and drawn over its faint
    // pixels). A letter that breaks this starts a new group. Letters without anything under them are drawn with the
    // state as it stands, in their place in the order.
    std::vector<GSVertex> &v = m_textVertices, &vUnder = m_textUnder, &vOwn = m_textOwn;
    std::vector<TextOwnRect> &ownRects = m_textOwnRects;
    // The GS pixels a rectangle covers, [first, end) each way: ceil of its corners, as a sprite's at every resolution
    // (pc/geometry/primitive_geometry.cpp pcPrimVertices).
    const int32_t ofx = static_cast<int32_t>(m_ctx[0].xyoffset.ofx), ofy = static_cast<int32_t>(m_ctx[0].xyoffset.ofy);
    auto pixels = [&](const text::Quad &r)
    {
        auto up = [](int32_t c) { return (c + 15) >> 4; };
        return std::array<int32_t, 4>{up(std::min<int32_t>(r.x0, r.x1) - ofx), up(std::min<int32_t>(r.y0, r.y1) - ofy), up(std::max<int32_t>(r.x0, r.x1) - ofx),
                                      up(std::max<int32_t>(r.y0, r.y1) - ofy)};
    };
    // Whether a letter's rectangle reads only clear texels (alpha 0 in the game's picture of the letter) at the GS
    // pixels [x0, x1) x [y0, y1) it covers. Only for a rectangle the letter's size (a texel a pixel, read at the texels'
    // middles, so every sub-pixel of a pixel reads that pixel's texel); a scaled one counts as not clear.
    auto clearIn = [&](const text::Quad &r, uint32_t glyph, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        const text::Glyph &g = text::g_glyphs[glyph];
        if (r.x1 - r.x0 != (static_cast<int32_t>(g.w) + 1) * 16 || r.y1 - r.y0 != (static_cast<int32_t>(g.h) + 1) * 16)
            return false;
        for (int32_t y = y0; y < y1; ++y)
            for (int32_t x = x0; x < x1; ++x)
            {
                // The texel at the pixel: 3.5 and 0.5 at the rectangle's corner, a texel a pixel.
                const int32_t tu = (x * 16 + ofx - r.x0 + 0x38) >> 4, tv = (y * 16 + ofy - r.y0 + 0x8) >> 4;
                if (tu < 0 || tv < 0 || (g.palette[g.index(static_cast<uint32_t>(tu), static_cast<uint32_t>(tv))] >> 24) != 0u)
                    return false;
            }
        return true;
    };
    v.clear();
    vUnder.clear();
    vOwn.clear();
    ownRects.clear();
    uint32_t groupZUnder = 0, groupZOwn = 0;
    auto hand = [&](std::vector<GSVertex> &list)
    {
        if (!list.empty() && m_backend)
            m_backend->SubmitSeries(buildDrawState(), m_drawStateGen, list.data(), static_cast<uint32_t>(list.size() / 2u), 2u);
        list.clear();
    };
    auto handGroup = [&]
    {
        if (vOwn.empty() && vUnder.empty())
            return;
        hand(vUnder);
        writeRegisterUnlocked(GS_REG_TEST_1, 0x5120Du);
        hand(vOwn);
        writeRegisterUnlocked(GS_REG_TEST_1, 0x50000u);
        ownRects.clear();
    };
    for (uint32_t at = 0; at + 2u <= qwords;)
    {
        text::Letter l;
        std::memcpy(&l, p + static_cast<size_t>(at) * 16u, sizeof(l));
        const uint32_t n = static_cast<uint32_t>(l.under) + l.own;
        if (l.qwords != text::letterQwords(n) || at + l.qwords > qwords || l.glyph >= known)
            break;
        const text::Quad *const quads = reinterpret_cast<const text::Quad *>(p + static_cast<size_t>(at) * 16u + sizeof(l));
        at += l.qwords;
        const text::Glyph &g = text::g_glyphs[l.glyph];
        // The texels the game's rectangles have, in the letter's cell: (3.5, 0.5) to (w + 4.5, h + 1.5).
        const uint32_t cx = (l.glyph % text::kCellsPerRow) * text::kCellW * 16u, cy = (l.glyph / text::kCellsPerRow) * text::kCellH * 16u;
        const uint32_t uv0 = (cx + 0x38u) | ((cy + 0x8u) << 16), uv1 = (cx + (g.w + 4u) * 16u + 8u) | ((cy + (g.h + 1u) * 16u + 8u) << 16);
        auto draw = [&](std::vector<GSVertex> &list, uint32_t from, uint32_t count, uint32_t z, uint64_t color)
        {
            m_curRgba = static_cast<uint32_t>(color);
            const uint32_t qBits = static_cast<uint32_t>(color >> 32);
            float q;
            std::memcpy(&q, &qBits, 4);
            m_curQ = q == 0.0f ? 1.0f : q;
            for (uint32_t i = from; i < from + count; ++i)
            {
                const text::Quad &r = quads[i];
                const size_t k = list.size();
                list.resize(k + 2u);
                putVertex(list[k], static_cast<float>(r.x0) / 16.0f, static_cast<float>(r.y0) / 16.0f, static_cast<double>(z), m_curRgba, m_curQ, m_curSt, uv0, m_curFog);
                putVertex(list[k + 1u], static_cast<float>(r.x1) / 16.0f, static_cast<float>(r.y1) / 16.0f, static_cast<double>(z), m_curRgba, m_curQ, m_curSt, uv1, m_curFog);
            }
        };
        if (l.under != 0u)
        {
            hand(v);
            bool apart = !ownRects.empty() && (l.zUnder != groupZUnder || l.zOwn != groupZOwn);
            for (uint32_t i = 0; i < l.under && !apart; ++i)
            {
                const std::array<int32_t, 4> u = pixels(quads[i]);
                for (const TextOwnRect &o : ownRects)
                {
                    const int32_t x0 = std::max(u[0], o.px[0]), y0 = std::max(u[1], o.px[1]), x1 = std::min(u[2], o.px[2]), y1 = std::min(u[3], o.px[3]);
                    if (x0 >= x1 || y0 >= y1)
                        continue;
                    // They share pixels. Where both are clear there (the margins of two letters side by side), neither
                    // draws a colour, both write alpha 0 and only the one under writes a depth: the order is free.
                    const text::Quad oq{o.q[0], o.q[1], o.q[2], o.q[3]};
                    if (!clearIn(quads[i], l.glyph, x0, y0, x1, y1) || !clearIn(oq, o.glyph, x0, y0, x1, y1))
                    {
                        apart = true;
                        break;
                    }
                }
            }
            if (apart)
                handGroup();
            groupZUnder = l.zUnder;
            groupZOwn = l.zOwn;
            draw(vUnder, 0u, l.under, l.zUnder, l.colorUnder);
            draw(vOwn, l.under, l.own, l.zOwn, l.colorOwn);
            for (uint32_t i = l.under; i < n; ++i)
            {
                ownRects.push_back(TextOwnRect{pixels(quads[i]), {quads[i].x0, quads[i].y0, quads[i].x1, quads[i].y1}, l.glyph});
            }
        }
        else
        {
            handGroup();
            draw(v, 0u, l.own, l.zOwn, l.colorOwn);
        }
        m_curUv = ((g.w + 4u) * 16u + 8u) | (((g.h + 1u) * 16u + 8u) << 16);
    }
    handGroup();
    hand(v);
    tex0 = game;
    ++m_drawStateGen;
    m_vtxCount = 0;
}
