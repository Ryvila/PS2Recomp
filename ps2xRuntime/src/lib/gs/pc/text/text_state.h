// [legendia] Part of the PC renderer's state (renderer.h). The game's text drawn from an atlas (text/text_atlas.cpp).
#pragma once

#include <array>
#include <vector>

#include "../renderer_deps.h"
#include "../textures/named_state.h"
#include "text_item.h"

namespace ps2x::pc_renderer
{
struct TextState
{
    // The letters' pictures as the game has them, each in its cell; and, with a texture pack, the pack's pictures of the
    // letters it has, in the same cells at the pack's scale.
    Vulkan::ImageHandle textAtlas, textPackAtlas;
    uint32_t textRows = 0;      // cells down (the atlas is textRows * kCellH texels high, a power of two)
    uint32_t textInAtlas = 0;   // the letters 0 .. textInAtlas - 1 are in textAtlas
    uint32_t textPackScale = 0; // the pack atlas' pixels per texel
    struct PackGlyph
    {
        uint8_t state = 0; // 0 not asked, 1 the pack has none (or it cannot be used), 2 being loaded, 3 in textPackAtlas
        uint8_t source = 0; // (state 3) its place in textSources
        int maxA = -1;     // the highest alpha of the letter's own colours: the pack's picture gives no more
        texrep::Name name{};
    };
    std::array<PackGlyph, text::kMaxGlyphs> textPack{};
    // What a letter is drawn from: textAtlas (0), or textPackAtlas with an alpha limit (1 on, one per limit).
    struct Source
    {
        NamedTex tex;
        int maxA = -1;
    };
    std::vector<Source> textSources;
    bool textDraw = false; // submitOne: the draw's texture is the one handed to it (namedForce)
    Vulkan::Program *textCopyProg = nullptr;
    std::vector<uint8_t> textScratch;
    std::vector<GSVertex> textVertices;
};
} // namespace ps2x::pc_renderer
