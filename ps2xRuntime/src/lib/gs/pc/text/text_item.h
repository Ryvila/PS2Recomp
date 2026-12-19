// [legendia] The game's text as a PC game has it (docs/journal/pc-renderer.md "The text taken over where the game draws
// it"): each letter's picture is kept once, and a letter on the screen is the picture's number, its colours and the
// rectangles it is drawn with. legendia/text_draw.cpp writes a run of letters into the frame's chain as one item; the
// frontend (GS::processTextItem) recognises it and the renderer draws the rectangles from an atlas of the pictures
// (text_atlas.cpp).
//
// An item is a GIF packet in IMAGE mode with kItemMark where the register list would be (the GIF ignores it in that mode),
// so every stage between the game and the frontend passes it on like any picture data. Behind the tag: letters, each a
// Letter and its rectangles (first the outline's or the shadow's, then the letter's own), padded to 16 bytes.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace ps2x::text
{
inline constexpr uint64_t kItemMark = 0x315458544745474Cull; // "LGEGTXT1"
inline constexpr uint32_t kMaxItemQwords = 2048u;

struct Quad // in the GS's 12.4 coordinates, as the game's vertices have them
{
    uint16_t x0, y0, x1, y1;
};

struct Letter
{
    uint16_t glyph;
    uint8_t under; // rectangles under the letter: its outline or shadow
    uint8_t own;   // the letter's own (more than one: bold)
    uint32_t zUnder, zOwn;
    uint32_t qwords; // the letter with its rectangles
    uint64_t colorUnder, colorOwn; // as RGBAQ
};
static_assert(sizeof(Letter) == 32 && sizeof(Quad) == 8);
inline constexpr uint32_t letterQwords(uint32_t quads) { return 2u + (quads + 1u) / 2u; }

// The pictures: 4-bit indices and the 16 colours. Written by the game's thread and never changed or removed, so whoever
// has a letter's number can read its picture. The letter lies at (kX, kY) in a cell of the atlas, as it did in the 64 x 64 texture
// the game made for each letter (which is also how a texture pack knows it).
inline constexpr uint32_t kCellW = 40u, kCellH = 32u, kCellsPerRow = 25u; // (an atlas 1024 texels wide)
inline constexpr uint32_t kMaxGlyphs = kCellsPerRow * 32u;      // (and as high)
inline constexpr uint32_t kX = 4u, kY = 1u;
struct Glyph
{
    uint8_t w, h;         // the letter's size
    uint8_t columns, rows; // what the game's picture holds (rows of columns / 2 bytes)
    std::array<uint32_t, 16> palette;
    std::array<uint8_t, 512> pixels;
    uint32_t bytes() const { return static_cast<uint32_t>(columns) / 2u * rows; }
    uint32_t index(uint32_t x, uint32_t y) const // at a place in the cell
    {
        if (x < kX || y < kY || x - kX >= columns || y - kY >= rows)
            return 0u;
        const uint32_t i = (y - kY) * columns + (x - kX);
        return (pixels[i >> 1] >> ((i & 1u) * 4u)) & 15u;
    }
};
inline std::array<Glyph, kMaxGlyphs> g_glyphs;
inline std::atomic<uint32_t> g_glyphCount{0};

// A state whose texture is the atlas (GSTex0Reg::tbp0 in what the frontend hands over, no address of the GS's).
inline constexpr uint32_t kAtlasTexture = 0x54584554u;
} // namespace ps2x::text
