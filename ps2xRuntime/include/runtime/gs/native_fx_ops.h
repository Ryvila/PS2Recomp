// [legendia] The operations of a native effect run (the end marker's words; src/lib/legendia/native_effects.cpp
// writes them, gs/pc/fx/native_fx.cpp draws them), read into the steps the effect shader runs. One reader for both
// sides: the game side promises the renderer a run it can draw (begin marker kind 6, the library's own draws are
// then dropped unseen), so both must agree on what can be drawn.
#pragma once
#include <cstddef>
#include <cstdint>

namespace ps2x::nativefx
{
constexpr uint64_t kMagic = 0x4C46ull; // "LF" in a marker's top 16 bits
// Marker kinds (bits 40-47): 1 library begin (draws recorded, replayed if the run cannot be drawn natively),
// 2 library end + operations, 3 depth copy begin, 4 depth copy end, 5 withdrawn begin (no meaning), 6 library begin
// of a run that is drawn natively (its draws are dropped).
constexpr uint32_t kBegin = 1u, kEnd = 2u, kCopyBegin = 3u, kCopyEnd = 4u, kWithdrawn = 5u, kBeginNative = 6u;
// 7: the end of a run that is one whole-buffer operation of the game's own code (not the library's strip calls):
// bits 0-31 the operation, bits 32-39 the number of parameter words that follow.
constexpr uint32_t kOpEnd = 7u;
// The operations of kOpEnd (src/lib/legendia/native_effects.cpp says where in the game each comes from).
// kOpStarBright: the battle transition's bright-pass over a quarter-size buffer, in place. One word: the buffer's
//   first page | FBW << 16 | page columns << 24 | page rows << 32 | the library's work page << 40.
// kOpBufferMax: FUN_0014fad0, the "maximum" of a buffer folded into one pixel. One word: the buffer's first page |
//   FBW << 16 | page columns << 24 | page rows << 32 | the page the result goes to << 40.
// kOpWobble: FUN_0014f4b0, every 16 x 16 tile of a quarter-size buffer drawn over itself through a table of 16 x 16
//   bytes (an 8-bit texture) that says which of the tile's own pixels each pixel takes. One word: the buffer's first
//   page | FBW << 16 | page columns << 24 | page rows << 32 | the table's page << 40.
// kOpStarStreaks: the star effect's streaks (FUN_001e4a10 from 0x1e5b0c): six directions of four passes of five
//   shifted layers each between two 256 x 224 work buffers, each direction's result added over the frame. 121 words:
//   the bright buffer's page | the two work buffers' pages << 16 and << 32 | the frame's page << 48, then one word
//   per layer in the game's order (direction, pass, layer): its shift in 1/16 pixel as two signed 16-bit numbers
//   (x | y << 16) | its colour (R, G, B) << 32 | its weight (FIX) << 56.
constexpr uint32_t kOpStarBright = 1u, kOpBufferMax = 2u, kOpWobble = 3u, kOpStarStreaks = 4u;
constexpr uint32_t kStreakDirs = 6u, kStreakPasses = 4u, kStreakTaps = 5u;
// The battles' shadows (legendia/native_effects.cpp says what the game draws; gs/pc/fx/native_fx.cpp): three
// operations per figure, each with one word, the figure's rectangle in pages of the 512-wide buffers
// (x0 | y0 << 8 | x1 << 16 | y1 << 24). The numbers are single bits (PS2X_PC_NO_NATIVE_OPS).
//   kOpShadowBegin: before the figure's model: the frame's alpha set and the depth cleared over the rectangle.
//   kOpShadowSave:  after it: the figure's depth saved (into the renderer's own second depth image).
//   kOpShadowCast:  the figure's shape drawn down on the ground, into the alpha of the buffer at page 0.
constexpr uint32_t kOpShadowBegin = 8u, kOpShadowSave = 16u, kOpShadowCast = 32u;
// Around all figures of a picture (one word, unused): the game copies the depth buffer to the buffer at page 0x150
// before the first figure and back after the last one; the figures' saves go into that copy.
//   kOpShadowListBegin: the depth copied to the renderer's second depth image.
//   kOpShadowListEnd:   that image copied back to the depth buffer.
constexpr uint32_t kOpShadowListBegin = 64u, kOpShadowListEnd = 128u;
// The end of the shadows (the game's FUN_002780f0 in its plain variant): the mask's edges faded, the mask drawn down
// to 256 x 224 times the shadows' colour, and that laid over the frame where the ground is. kOpShadowListEnd's word
// is 1 when this operation follows it (the colour buffer at page 0x150 is then not drawn at all). Three words:
//   the mask's bounds, GS window coordinates in 1/16 pixel: x0 | y0 << 16 | x1 << 32 | y1 << 48;
//   the fade's widths in 1/16 pixel: left and right | top << 16 | bottom << 32;
//   the shadows' colour (RGBAQ: R | G << 8 | B << 16 | A << 24) | the overlay's FIX << 32.
constexpr uint32_t kOpShadowEnd = 256u;
// The end of the field's shadows (the game's FUN_001c9410 after its volumes are drawn into the buffer at page 0x150):
// the buffer drawn down to 256 x 256 (mirrored) into the buffer at page 0x1C0, that drawn nine times over the first
// 256 x 256 of page 0x150, each time shifted a little and mixed in by its alpha, and the result taken from the frame.
// Five words, two draws a word (the tenth is unused): the draw's shift in 1/16 pixel (signed) and its
// vertex alpha, packed by fieldTap().
constexpr uint32_t kOpFieldShadow = 512u;
// One draw of kOpFieldShadow in 30 bits: x (10 bits, signed) | y << 10 | alpha << 20 | (its sprite 256 wide instead of
// 255.9375) << 28 | (256 high) << 29; two a word (the second << 32).
inline uint64_t fieldTap(int32_t x, int32_t y, uint32_t alpha, bool wide, bool high)
{
    return (static_cast<uint64_t>(x) & 0x3FFu) | ((static_cast<uint64_t>(y) & 0x3FFu) << 10) | (static_cast<uint64_t>(alpha & 0xFFu) << 20) |
           (wide ? 1ull << 28 : 0ull) | (high ? 1ull << 29 : 0ull);
}

// The field's haze (the game's FUN_001f4580: water, hot air): the frame drawn down to 256 x 224, every 16 x 16 tile
// of that moved through a table (kOpWobble's), and the result drawn up over the frame where the frame's alpha is
// 0x80 or more. Nine words: the frame's page; then the table, two bits a place (the row its pixel comes from,
// minus this row, plus 1; the column is its own), 16 places = one row of a tile in 32 bits, two rows a word.
constexpr uint32_t kOpHaze = 1024u;
// The frame's colour times a colour (the game's FUN_001493b0: the frame drawn over itself, each pixel its own texel
// times the vertex colour over 0x80). One word: R | G << 8 | B << 16 | the frame's page << 32.
constexpr uint32_t kOpTint = 2048u;
// The glow (the game's FUN_001e44d0, FUN_001e4580 and FUN_001e4630): the frame drawn down to 256 x 224 less a
// threshold, that down to 128 x 112 and 64 x 56, each of the two blurred twice, and both drawn up over the frame.
// Two words: the frame's page | flags << 32 (1: only the frame's pixels whose alpha is 0x80 or more glow; 2: the
// two are mixed into the frame, (C - frame) * weight, instead of added); then the threshold | the first weight << 8
// | the second weight << 16 | the blur's step in pixels << 24 (the two down draws are moved by half of it).
constexpr uint32_t kOpGlow = 4096u;
// The soft focus (the game's FUN_001e0450: what is far away is blurred). The game saves the frame's alpha in the
// buffer at page 0, writes a weight from the depth into the frame's alpha (a library run of its own, drawn as
// before), draws the frame down to 128 x 112, blurs that twice, draws it up over the frame mixed in by that weight,
// and puts the alpha back.
//   kOpFocusSave: instead of the save: the frame kept in an image of the renderer's own. One word: the frame's page
//                 | flags << 32 (1: nothing is done: the rest was not the known one and all of it is the game's
//                 draws).
//   kOpFocus:     the rest. One word: the frame's page.
constexpr uint32_t kOpFocusSave = 8192u, kOpFocus = 16384u;
// The battle transition's frozen picture blurred a step further (the game's FUN_00274040): the picture at page 0x150
// drawn down to 256 x 224, blurred by four half-pixel steps between two buffers, and drawn up over itself mixed in
// by a weight. One word: the frozen picture's page | the weight (FIX) << 32.
constexpr uint32_t kOpFreezeBlur = 32768u;
// The star effect's first step (the game's FUN_001e4a10): the frame drawn down to the 256 x 224 buffer at page 0x70,
// minus two shifted copies of it times a weight. One word: the frame's page | the buffer's page << 16 | the weight
// (FIX) << 32.
constexpr uint32_t kOpStarDown = 65536u;
// The field's mist (FUN_002245b0): a density from the depth worked out on the work buffer at page 0x150, clouds drawn
// into it, and the result laid over the frame through a table, in three library runs with sprites of the game's own
// between them. kOpMist stands for those sprites; the runs follow as they are. One word: the part (bits 0-7) and
//   part 0: the work buffer's R filled with a level (bits 8-15); bit 16: the clouds are on (parts 1 and 2 follow)
//   part 1: the work buffer's G cleared (before the clouds' sprites)
//   part 2: the work buffer's R raised by its alpha's part of it (Cd * Ad + Cd)
constexpr uint32_t kOpMist = 131072u;
// The star effect's steps between its bright pass and its streaks (FUN_001e4a10), which the game draws as sprites
// into the buffer at page 0x70. Each stands for the draws queued before it: drawn by the renderer on the effect's own
// image when the chain is there, else the queued draws are drawn.
//   kOpStarGrey: a grey added to the buffer (strength over 0.9). One word: the grey (bits 0-7).
//   kOpStarNorm: the buffer's maximum through the table into the buffer's alpha, the buffer minus FIX and minus the
//                grey's part by that alpha, black over its last four columns and rows. One word: FIX (bits 0-7),
//                the grey (8-15), the table's block address (16-31).
constexpr uint32_t kOpStarGrey = 262144u, kOpStarNorm = 524288u;

struct Parsed
{
    int nSteps = 0, nPals = 0;
    int32_t steps[8][3] = {}; // op (1 LUT of the source, 2 LUT of a register, 3 add), dst | src << 4 | byte << 8 | palette << 12, keep mask
    uint32_t palOf[4] = {};   // the CLUT numbers, in the order of their first use
    bool abe = false, destSwap = false, usesSource = false;
    uint64_t alpha = 0x44u;
    uint32_t fbmsk = 0u, out = 0u;
    uint32_t srcBase = 0u, dstBase = 0u, work = 0u, first = 0u, last = 0u;
    uint32_t badFunc = 0u; // the operation that cannot be drawn (when parse returns false for one)
    size_t badAt = 0u;
};

// The words of an end marker (w[0] the header) into `p`; false when the run cannot be drawn natively.
inline bool parse(const uint64_t *w, size_t n, Parsed &p)
{
    p = Parsed{};
    if (n < 3u || (w[0] & 1u) == 0u)
        return false;
    p.srcBase = static_cast<uint32_t>(w[1] & 0xFFFFu);
    p.dstBase = static_cast<uint32_t>((w[1] >> 16) & 0xFFFFu);
    p.work = static_cast<uint32_t>((w[1] >> 32) & 0xFFFFu);
    p.first = static_cast<uint32_t>(w[2]);
    p.last = static_cast<uint32_t>(w[2] >> 32);
    const size_t nOps = static_cast<size_t>((w[0] >> 32) & 0xFFu);
    if (p.first > p.last || p.last >= 112u || nOps == 0u || n < 3u + 3u * nOps)
        return false;
    auto palSlot = [&](uint32_t num) -> int
    {
        for (int i = 0; i < p.nPals; ++i)
            if (p.palOf[i] == num)
                return i;
        if (p.nPals == 4)
            return -1;
        p.palOf[p.nPals] = num;
        return p.nPals++;
    };
    auto step = [&](int op, uint32_t dst, uint32_t src, uint32_t byte, int pal, uint32_t keep) -> bool
    {
        if (p.nSteps == 8 || pal < 0 || dst > 3u || src > 3u || byte > 3u)
            return false;
        p.steps[p.nSteps][0] = op;
        p.steps[p.nSteps][1] = static_cast<int32_t>(dst | (src << 4) | (byte << 8) | (static_cast<uint32_t>(pal) << 12));
        p.steps[p.nSteps][2] = static_cast<int32_t>(keep);
        ++p.nSteps;
        return true;
    };
    // The operations of one page; the last one draws to the destination.
    for (size_t i = 0; i < nOps; ++i)
    {
        const uint32_t func = static_cast<uint32_t>(w[3 + 3 * i]);
        const uint32_t a0 = static_cast<uint32_t>(w[3 + 3 * i] >> 32), a1 = static_cast<uint32_t>(w[4 + 3 * i]);
        const uint32_t a2 = static_cast<uint32_t>(w[4 + 3 * i] >> 32), a3 = static_cast<uint32_t>(w[5 + 3 * i]);
        const uint32_t a4 = static_cast<uint32_t>(w[5 + 3 * i] >> 32);
        const bool lastOp = i + 1 == nOps;
        bool ok = true;
        switch (func)
        {
        case 0x14ACA0u: // W[a4] = pal a3 [byte a1 of the source], FBMSK a2
            ok = !lastOp && step(1, a4 & 0xFFu, 0u, a1 & 0xFFu, palSlot(a3 & 0xFFu), a2);
            p.usesSource = true;
            break;
        case 0x14B090u: // W[a2] = pal a4 [byte a1 of W[a0]], FBMSK a3
            ok = !lastOp && step(2, a2 & 0xFFu, a0 & 0xFFu, a1 & 0xFFu, palSlot(a4 & 0xFFu), a3);
            break;
        case 0x14BC40u: // W[a1] += W[a0] (ALPHA Cs + Cd), FBMSK a2
            ok = !lastOp && step(3, a1 & 0xFFu, a0 & 0xFFu, 0u, 0, a2);
            break;
        case 0x14B460u: // W[0] = pal a2 [W[0].r]; destination = blend(a3) of W[0] through the quadrant sprites
        case 0x14B850u: // the same without blending
            ok = lastOp && step(2, 0u, 0u, 0u, palSlot(a2 & 0xFFu), 0u);
            p.abe = func == 0x14B460u;
            p.alpha = a3;
            p.fbmsk = a1;
            p.destSwap = true;
            break;
        case 0x14BE30u: // destination = blend(a2) of W[0]
            ok = lastOp;
            p.abe = true;
            p.alpha = a2;
            p.fbmsk = a1;
            break;
        case 0x14B290u: // destination = W[0]
            ok = lastOp;
            p.fbmsk = a1;
            break;
        case 0x14AE90u: // destination = pal a4 [byte a1 of W[a0]]
            ok = lastOp && step(2, 3u, a0 & 0xFFu, a1 & 0xFFu, palSlot(a4 & 0xFFu), 0u);
            p.fbmsk = a3;
            p.out = 3u;
            break;
        default:
            ok = false;
        }
        if (!ok)
        {
            p.badFunc = func;
            p.badAt = i;
            return false;
        }
    }
    return true;
}
} // namespace ps2x::nativefx
