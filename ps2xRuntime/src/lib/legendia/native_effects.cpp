// [legendia] Native screen effects (docs/plan.md R2): the game's effect library (0x14a000-0x14c000) builds its screen
// filters as GS tricks, page by page: a 64x32 page of a 512x448 buffer (the frame, the depth buffer, ...) is read as
// 8-bit indices through a CLUT, into work pages 508/509, combined, looked up again and blended back. A renderer with
// real render targets (the PC renderer) would have to emulate GS memory for that; it does the same per-pixel
// computation in one shader pass instead.
//
// These hooks record the library's calls between its begin (FUN_0014a960) and end (FUN_0014aa20) and put two markers
// into the game's DMA chain, in stream order: "library begin" before the library's packets and "library end" with
// the recorded operations after them. A marker is a GIF A+D write to GS register 0x7F, which the GS, paraLLEl-GS
// and the software GS ignore; the PC renderer skips the library's draws between the markers and runs the recorded
// operations natively at the end one. The game's packets are unchanged, so every other renderer draws as before.
//
// The library (from the decompiled code): buffers by kind 1-5 at pages 0, 0xE0, 0x70, 0x150, 0x1C0 (512x448, FBW 8),
// FUN_0014abc0(src kind, dst kind) sets the source and destination page bases ($gp-0x7A90, $gp-0x7A8C); the work
// pages are at $gp-0x7A88 (508), block $gp-0x7A84; CLUT n at page (work - n - 1). Per page ("strip") k:
//   FUN_0014aca0(k, mode, fbmsk, pal, w)   W[w]     = pal[byte `mode` of src page k]
//   FUN_0014ae90(w, mode, k, fbmsk, pal)   dst[k]   = pal[byte `mode` of W[w]]
//   FUN_0014b090(w, mode, d, fbmsk, pal)   W[d]     = pal[byte `mode` of W[w]]
//   FUN_0014bc40(w, d, fbmsk)              W[d]    += W[w]  (ALPHA Cs + Cd)
//   FUN_0014b460(k, fbmsk, pal, alpha)     W[0]     = pal[W[0].r]; dst[k] = blend(alpha) of W[0] (quadrant sprites)
//   FUN_0014b850(k, fbmsk, pal)            W[0]     = pal[W[0].r]; dst[k] = W[0]                 (quadrant sprites)
//   FUN_0014be30(k, fbmsk, alpha)          dst[k]   = blend(alpha) of W[0]
//   FUN_0014b290(k, fbmsk)                 dst[k]   = W[0]
//
// The battle's depth save and restore (docs/plan.md R5) uses the library's begin and end without its operations:
// FUN_0014f7b0(src kind, dst kind, fbmsk, page) copies page `page` of buffer kind 3 (page 0x70, the depth buffer) or
// 4 (page 0x150) to the other one: the source page read as PSMZ32 (TBW 1, DECAL, TCC 0: alpha 0x80) is drawn as
// PSMCT32 into the work page 0x1C0, which is drawn into the destination page (FBMSK both times; static sprites at
// 0x388e90 / 0x388f00). FUN_001486c0 and FUN_00148730 call it for all 112 pages, FUN_001487a0 for the pages of a
// rectangle (FUN_001483b0: x0 >> 6, y0 >> 5, (x1 + 63) >> 6, (y1 + 31) >> 5). These three get their own markers
// around the whole loop ("depth copy begin" / "end": source and destination page, FBMSK, the page rectangle); the PC
// renderer copies all pages in one pass (gs/pc/fx/fx_depth.cpp runDepthCopy). Inside, the library's own markers are left
// out.
//
// The battle transition's star effect (FUN_001e4a10(strength, table, flag), every frame of the transition) is one
// function that writes all its packets itself, between the library's begin and end. In order: the frame (page 0xE0)
// drawn down into a 256x224 buffer at page 0x70 (FBW 4; the depth buffer's memory holds four such buffers during the
// effect); a bright-pass over that buffer in place; the frame dimmed; FUN_0014fad0(0xE00, 256, 224), which folds the
// buffer's "maximum" into one pixel of page 0x1C0; that pixel into the buffer's alpha, which scales it; then six
// directions of streaks between the buffers at pages 0x8C and 0xA8, each added over the frame. Most of that is
// ordinary sprites. Two parts are GS memory tricks, and they get markers of their own (kOpEnd):
//   - the bright-pass (0x1e4ed0-0x1e5388), 28 times, once per page P of the buffer: page P read as 8-bit indices
//     (128x64 texels, every byte of the pixels) through the library's CLUT 2 (byte 0, red) into work page 0x8C,
//     through CLUT 3 (byte 1, green) into 0x8D and through CLUT 4 (byte 2, blue) into 0x8E; 0x8C += 0x8D; 0x8C +=
//     0x8C (the texture is page 0x8C itself: the blue page is never used); page P = CLUT 0 [red of 0x8C], alpha
//     kept (CLUT 0 is the effect's own table at 0x4a5390, loaded before the loop). 258 sprites per page.
//     So: P.rgb = clut0[min(2 * min(clut2[P.r].r + clut3[P.g].r, 255), 255)].rgb for every pixel.
//   - the streaks (0x1e5b0c-0x1e6064), one packet of 2 275 register writes: for each of six directions four passes
//     between the work buffers at pages 0x8C (A) and 0xA8 (B), each pass five layers of the source drawn shifted
//     along the direction (as four sprites of 64 x 224, bilinear, the texture times the layer's colour, times FIX):
//       A  = sum of the bright buffer (page 0x70) shifted by 0, 1, 2, 3, 4 steps
//       B  = sum of A shifted by 0, 4, 8, 12, 16 steps
//       A += sum of B shifted by 0, 8, 16, 24, 32 steps
//       B += sum of A shifted by 0, 16, 32, 48, 64 steps times a factor up to 3
//     and B drawn up over the frame (page 0xE0), added. 480 sprites and 6 full-screen ones a frame; on a PC image
//     at four times the resolution that was the graphics card's heaviest work known. The hook reads the layers'
//     shifts, colours and weights out of the packet the game wrote and hands them to the renderer (kOpStarStreaks),
//     which runs each pass as one draw over buffers of its own at the effect's own 256 x 224.
//   - FUN_0014fad0(tbp, w, h): every page of the buffer read as PSMZ32 and drawn over page 0x1C0 (PSMCT32) with
//     Cd - Cs, then Cd + Cs (the maximum per pixel), then page 0x1C0 folded onto itself the same way, 16 rows to 1
//     and 32 columns to 1. A page read as PSMZ32 has its quadrants swapped, so the folds do not meet: the pixel at
//     (0, 0) ends as the maximum, over all pages, of ten positions inside the page ((0,1) (0,2) (0,4) (0,8) (1,0)
//     (2,0) (4,0) (8,0) (16,0) (32,0)) and of |max of (32,16) - max of (0,16)| (the first fold reads the rows it
//     writes). That pixel is all the effect reads.
// The PC renderer runs each as one pass (gs/pc/fx/fx_star.cpp runStarBright, fx_screen.cpp runBufferMax) and takes none of the
// sprites between the markers.
//
// The battles' shadows. Every figure of a battle (party and enemies) throws a shadow on the ground: its own shape,
// laid down flat. The GS has no way to tell one figure's pixels from the rest, so the game does it with the frame's
// alpha and a second copy of the depth buffer, per figure, around its model (R: the figure's rectangle on the screen,
// widened to whole 64 x 32 pages):
//   before the model, FUN_002400c0:
//     FUN_00240360  buffer 0x150: alpha = 0x80 over R, and the depth buffer cleared over R (the sprite writes Z = 0)
//     FUN_002403b0  frame (0xE0): alpha = 0x80 over R
//     the ground again, into the depth alone; then the model, which writes alpha under 0x80 where it draws: the
//     figure's whole shape, also where another figure stands in front
//   after the model, FUN_00240180:
//     FUN_001487a0(3, 3)  the depth buffer's pages of R rewritten in the colour layout (a "depth copy in place")
//     FUN_00240410  buffer 0x150: alpha = the frame's alpha, over R
//     FUN_00240470  buffer 0x150: the depth (read as colour) where its alpha is under 0x80 (DATE): the figure's
//                   depth is kept there, since the next figure clears it; FUN_0023fd80 copies buffer 0x150 back to
//                   the depth buffer when all figures are drawn (the buffer was a copy of the depth to begin with)
//     FUN_002761b0 -> FUN_00276d60, when shadows are on ($gp-0x7EB8):
//       the frame's alpha = 0x40 where it is under 0x80 (DATE), over R
//       a triangle strip into the alpha of buffer 0 (the picture being shown is in 0xE0; 0's alpha is free): the
//       figure's rectangle from its top down to the ground line under it, one column per point the game follows
//       on the figure, drawn flattened and slanted on the ground; the frame as the texture, bilinear, HIGHLIGHT
//       with alpha 0x40 and the test "alpha <= 0x80": only texels of the figure (0x40 + 0x40) pass and write 0x80
//   at the end (FUN_0023fd80, FUN_002780f0): the edges of buffer 0's alpha faded, the alpha drawn down to 256 x 224
//   times the shadow's colour, and that laid over the frame where the ground is.
// Around the figures: FUN_0023fcf0 copies the depth buffer to the buffer at page 0x150 (FUN_00148730(3, 4), from
// 0x23fd58) before the first one, and FUN_0023fd80 copies it back (FUN_001486c0(4, 3), from 0x23fdf0).
// Twelve render passes a figure in the PC renderer, and the depth target's pages written back to GS memory and loaded
// again for every figure. Here the copy of the depth is a depth image of the renderer's own (runtime/gs/
// native_fx_ops.h: kOpShadowListBegin / End around the figures), and the per-figure parts are three operations: the
// two fills before the model are one draw in the frame's own pass; the depth is saved from the depth image into the
// second one in one pass (no layout change of the depth buffer, no alpha test on the destination); the strip is the
// game's own draw, and its texels take "under 0x80 is 0x40" as they are read, so the frame's alpha is not rewritten
// first. The frame's alpha is the model's own until FUN_0023fd80 clears it, as it does whenever the shadows are on.
// The end (FUN_002780f0 with FUN_00277bb0, the plain variant) is one operation, kOpShadowEnd: its packets are dropped
// and the renderer makes the shadows' layer from the mask and lays it over the ground in two passes of its own; the
// fade's bounds and widths are read from the packet FUN_00277bb0 wrote. Then the mask's faded alpha and the 256-wide
// buffer at page 0x150 are not written to GS memory either.
// Not written, as GS memory would have it: the buffer at page 0x150 in its 512-wide layout (the depth as colour; the
// end of the list draws over it in its 256-wide layout before anything reads it), the work page 0x1C0 by the depth
// copies (every other user writes it first), and the frame's alpha 0x40 on the figures between a figure's end and
// the end of the list.
//
// The field's shadows (towns, fields, the world map; FUN_001c9410). The figures' shadows are volumes drawn into the
// buffer at page 0x150 (512 x 448, cleared first; FUN_001ca170: the volumes' faces counted in the alpha, then the
// shadow's colour where the count says "inside"). Three sprite steps then soften that and lay it over the frame:
//   1. the buffer drawn down to half size into a work buffer at page 0x1C0 (256 wide), mirrored both ways (the
//      texture coordinates run from 1 to 0 over a 512 x 512 texture). The texture is 448 rows high, so the first 32
//      rows of the work buffer read past it, which in GS memory is the work buffer itself (as the picture before
//      left it, its pages eight to a row instead of four) and the small textures the game keeps in the same pages
//      (a 16 x 16 one at page 0x1C0 and one at 0x1C3, sent every picture);
//   2. nine copies of the work buffer, the first as it is and eight shifted by about a pixel with alpha 0x40, blended
//      one over the other back into the buffer at 0x150 in a 256-wide layout (over whatever its pages hold in that
//      layout: the volumes, cut up);
//   3. that drawn up over the frame, colour times alpha taken from the frame's colour, again mirrored.
// The work buffer lies on pages where the game keeps textures and palettes (0x1C0-0x1DF): every picture the draws
// wrote over them and the game sent them again, which in the PC renderer made each of those transfers a write of
// GS memory on the graphics card and ended the render pass around it (the menus over a field: 27 transfers and
// 66 render passes a picture).
// Here the three steps are one operation, kOpFieldShadow (hooks at 0x1C9860, before the steps' packets, and at
// 0x1CA098, after them; the packets are checked word for word against the known ones and the nine copies' shifts
// and alphas read from them): the renderer keeps the two small buffers as images of its own and runs the steps as
// passes on them (gs/pc/fx/fx_shadow.cpp runFieldShadow), at the frame's resolution. Nothing is written to pages
// 0x1C0-0x1DF or to the 256-wide layout at 0x150, and nothing is read from them: what the game's draws picked up
// from GS memory by accident (the first 32 rows of step 1, which came out as dark smears in the frame's last three
// rows, and what lay under step 2's first draw) is not made since 2026-12-19.
// Still the game's draws, into the target at 0x150: the clear and the volumes (one batch; each volume written into
// the alpha and tested there, the test a stencil test that follows the alpha from the clear on).
//
// [legendia] The field's haze (FUN_001f4580: the wobble over water and hot air, every picture of a field or a town
// that has it). The game draws it in three steps through the buffer at page 0x150 in a 256-wide layout:
//   1. FUN_0014ca10: the frame drawn down to 256 x 224 (each pixel the mean of four);
//   2. FUN_0014f4b0: every 16 x 16 tile of that drawn over itself through table 15 (FUN_001f4230 makes it each
//      picture: a pixel takes the pixel one row up or down in its tile, or its own; kOpWobble alone was this step);
//   3. FUN_0014dfc0: the result drawn up over the frame, bilinear, where the frame's alpha is 0x80 or more (DATE).
// The buffer shares its pages with the shadows' buffer (512 wide), so each picture the two layouts took the pages
// from each other through GS memory, and step 3's test read copies of the frame.
// Here the three steps are one operation, kOpHaze (hooks at 0x1F45B0, before step 1, and at 0x1F45C4, after step
// 3): the renderer keeps the small picture as an image of its own, 256 x 224 at any resolution (what it holds has
// no finer detail), and runs two passes (gs/pc/fx/fx_screen.cpp runHaze). Nothing is written to the buffer at
// 0x150. The game still writes the packets of steps 1 and 3, which are dropped; step 2 writes nothing (as before).
// The table is read here, from the packet FUN_0014a820 put it in.
//
// [legendia] The glow (FUN_001e44d0, FUN_001e4580, FUN_001e4630 (threshold, weight, step): bright lights in fields
// and towns). All three: the library begun, the frame drawn down to the buffer at page 0x150 (256 x 224; FUN_0014ca10,
// or FUN_0014cc00: only where the frame's alpha is 0x80 or more), a threshold taken from it (FUN_0014d150 /
// FUN_0014cff0), that drawn down to page 0x16C (128 x 112; FUN_0014d2d0) and blurred twice in place (FUN_0014daf0),
// that drawn down to page 0x174 (64 x 56; FUN_0014d550) and blurred twice in place (FUN_0014dd70), and the two
// drawn up over the frame, added (FUN_0014ec50, FUN_0014ee60) or mixed in (FUN_0014f080, FUN_0014f290). Those
// buffers lie in the pages of the shadows' buffer in other widths, so every picture wrote four targets back to GS
// memory and loaded them again. Here it is one operation, kOpGlow, on images of the renderer's own (hooks after the
// library's begin and at the delay slot of the call of FUN_0014aa20; the packets are checked by their size and
// their source and dropped): gs/pc/fx/fx_screen.cpp runGlow.
//
// [legendia] The soft focus (FUN_001e0450: far things blurred, in fields and towns). The game: the frame's alpha
// saved into the buffer at page 0 (FUN_00133fa0, eight strips of its 2D sprite code); a weight from the depth
// written into the frame's alpha (FUN_001491e0(3, 2, 9, 10, 0xb): a library run, already drawn natively and left
// as it is); then, in a library bracket, the frame down to page 0x150 as 256 x 224 and that down to page 0x16C as
// 128 x 112 (FUN_0014d7f0), two blur steps of 2 pixels sideways and 1 downwards (FUN_0014daf0(2, 1)), that drawn
// up over the frame mixed in by the frame's alpha, (Cs - Cd) * Ad (FUN_0014ea30), and the alpha put back from page 0
// (FUN_00134130, eight strips). Here: kOpFocusSave for the save (hooks at 0x1E0468 and 0x1E0480, the delay slots of
// the calls of FUN_00133fa0 and FUN_001491e0) and kOpFocus for the rest (0x1E048C, after the library's begin, and
// 0x1E04CC, the delay slot of the call of FUN_0014aa20); the packets are known by their sizes and dropped. Both
// parts are decided at the end: if either is not the known one, all of it stays the game's draws.
//
// [legendia] The frame's tint (FUN_001493b0(r, g, b, fix): a field's colour of the hour). The game draws the frame
// over itself in eight strips of 64 x 448, each pixel its own texel (nearest) times the vertex colour over 0x80,
// times FIX over 0x80, the alpha kept: a multiplication of the frame by a colour, written as a texture read of the
// buffer being drawn. In the PC renderer each strip took a copy of the frame first and ended a render pass.
// Here it is one operation, kOpTint (hooks at 0x1493DC, after the library's begin, and at 0x1495E8, when the packet
// is in the chain; the packet is checked against the known words and dropped; FIX 0x80 only): the renderer takes
// one copy of the frame and writes every pixel's product in one pass (gs/pc/fx/fx_screen.cpp runTint), cut off as
// the GS cuts it: scenes that feed the frame back picture after picture show a rounding there.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/native_fx_ops.h"

extern uint64_t g_eeCpFolded; // raw cycles charged by closing the checkpoint room (EeScheduler.cpp)
extern int g_legendiaNoYield; // the generated code's checkpoints only count (ps2_runtime.cpp)
namespace legendia_shadow
{
    bool active();
}

namespace
{
    constexpr uint64_t kMagic = 0x4C46ull; // "LF" in the marker's top 16 bits
    constexpr uint32_t kOpTable = 0x3F8700u;

    struct Op
    {
        uint32_t func;
        uint32_t args[5];
    };

    struct LibraryRun
    {
        bool open = false;
        bool valid = true;
        uint32_t src = 0, dst = 0, work = 0, workBlock = 0;
        uint32_t chainEnd = 0;     // the packet pointer after the last recorded call (an unknown packet in between
                                   // makes the run invalid)
        std::vector<Op> first;     // the operations of the first strip
        std::vector<Op> current;   // the operations of the strip in progress
        uint32_t strips = 0, firstStrip = 0xFFFFFFFFu, lastStrip = 0;
        uint32_t beginWord = 0;    // where the begin marker's word is in the chain (withdrawn if the run is invalid)
        bool bufferMax = false;    // the run is FUN_0014fad0's (its arguments in s_max)
        const char *why = nullptr; // PS2X_GSFX_LOG: the first reason the run became invalid
        std::vector<Op> all;       // PS2X_GSFX_LOG: every recorded operation
    };

    LibraryRun s_run;

    // A depth copy loop (FUN_001486c0 / FUN_00148730 / FUN_001487a0) in progress.
    struct DepthCopy
    {
        bool open = false;
        bool valid = true;
        uint32_t srcKind = 0, dstKind = 0, fbmsk = 0;
        uint32_t x0 = 0, y0 = 0, x1 = 8, y1 = 14; // the page rectangle (pages of the 512-wide buffers, 8 per row)
        uint32_t calls = 0, next = 0;            // FUN_0014f7b0 calls seen; the page the next one must copy
        uint32_t chainStart = 0;
        bool columns = false; // FUN_001487a0's order (down each column); the others go 0, 1, 2, ...
        int list = 0;         // the battle shadows' copy before the first figure (1) or after the last one (2)
        uint32_t beginWord = 0;
    };
    DepthCopy s_copy;

    // The star effect's bright-pass loop (0x1e4ed0-0x1e5388) in progress.
    struct StarBright
    {
        bool open = false;
        uint32_t beginWord = 0, chainStart = 0;
    };
    StarBright s_star;
    // The star effect's streak packet (0x1e5b0c-0x1e6064) being written.
    struct StarStreaks
    {
        bool open = false;
        uint32_t beginWord = 0, chainStart = 0;
    };
    StarStreaks s_streaks;
    // A battle figure's shadow sequence in progress: 1 the fills before the model (FUN_002400c0), 2 the depth save
    // after it (FUN_00240180), 3 the strip (FUN_00276d60).
    struct Shadow
    {
        int stage = 0;
        uint32_t beginWord = 0;
        uint64_t rect = 0;
    };
    Shadow s_shadow;
    bool s_shadowList = false; // the copy before the first figure went out as kOpShadowListBegin: the figures follow it
    // FUN_0014fad0's arguments, from its entry until its begin (FUN_0014a960 called from 0x14fafc).
    struct BufferMax
    {
        bool armed = false;
        uint32_t tbp = 0, w = 0, h = 0;
    };
    BufferMax s_max;

    uint32_t kindPage(uint32_t kind) { return kind == 3u ? 0x70u : kind == 4u ? 0x150u : 0xFFFFFFFFu; }

    // The page a call must copy after `page` in the loop's order (FUN_001487a0: down each column, then the next one).
    uint32_t nextPage(const DepthCopy &c, uint32_t page)
    {
        if (!c.columns)
            return page + 1u;
        const uint32_t x = page % 8u, y = page / 8u;
        if (y + 1u < c.y1)
            return page + 8u;
        return (x + 1u) + c.y0 * 8u;
    }
    void invalidate(const char *why)
    {
        if (s_run.valid)
            s_run.why = why;
        s_run.valid = false;
    }

    bool enabled()
    {
        static const bool s_on = []
        {
            const char *v = std::getenv("PS2X_GS_NATIVE_FX");
            return !(v && v[0] == '0');
        }();
        return s_on;
    }

    uint32_t gpWord(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, int32_t offset)
    {
        return READ32(GPR_U32(ctx, 28) + static_cast<uint32_t>(offset));
    }

    // The end of the shadows as the renderer's own two passes (kOpShadowEnd): the game's plain variant only. The other
    // one ($gp-0x777C set: the layer blurred through two smaller buffers first) stays the game's draws. Decided where
    // the list ends (the renderer then leaves the colour buffer's alpha alone) and kept until the end is written.
    // The field's shadows (FUN_001c9410): the begin marker written before its three sprite steps, and where they start.
    struct
    {
        uint32_t beginWord = 0, packet = 0;
    } s_fieldShadow;
    // The field's haze (FUN_001f4580): the begin marker before its three steps, where their packets start, and the
    // table as kOpHaze carries it.
    struct Haze
    {
        bool open = false;
        uint32_t beginWord = 0, packet = 0;
        uint64_t table[8] = {};
    } s_haze;
    // The glow (FUN_001e44d0 / 1e4580 / 1e4630): the begin marker, where the packets start, the three arguments.
    struct
    {
        uint32_t beginWord = 0, packet = 0, threshold = 0, weight = 0, step = 0;
    } s_glow;
    // The soft focus (FUN_001e0450): the begin marker of the part being written, where its packets start, and
    // whether the save was taken.
    struct
    {
        uint32_t beginWord = 0, packet = 0;
        uint32_t saveBegin = 0, saveWord = 0; // (the save's begin marker, not yet decided, and its operation's word)
    } s_focus;
    constexpr uint32_t kFocusSaveBytes = 0x1B0u, kFocusBytes = 0x730u; // (the sizes of the two parts' packets)
    // The star effect's first step (FUN_001e4a10): the begin marker before its packets, and where they start.
    struct
    {
        uint32_t beginWord = 0, packet = 0;
    } s_starDown;
    // The battle transition's blur step (FUN_00274040): the begin marker before its packets, where they start, and
    // its weight.
    struct
    {
        uint32_t beginWord = 0, packet = 0, fix = 0;
    } s_freeze;
    // The frame's tint (FUN_001493b0): the begin marker before its packet, and where the packet starts.
    struct
    {
        uint32_t beginWord = 0, packet = 0;
    } s_tint;

    // The field's mist (FUN_002245b0): which of its sprites is being written (1 the fill of R, 3 the clear of G, 5 the
    // raise of R; 2, 4, 6: that one is decided), the begin marker before it and where its packets start.
    struct Mist
    {
        int stage = 0;
        uint32_t beginWord = 0, packet = 0, level = 0;
        bool clouds = false;
    } s_mist;

    // The star effect's grey (FUN_001e4a10, strength over 0.9): the begin marker before its packet and where the
    // packet starts.
    struct StarGrey
    {
        uint32_t beginWord = 0, packet = 0;
    } s_starGrey;

    bool s_shadowEndNative = false;
    uint32_t s_shadowEndPacket = 0; // where FUN_00277bb0 writes its packet
    bool shadowOn();
    bool shadowEndNative(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        static const bool s_endOff = std::getenv("PS2X_FX_NO_SHADOW_END") != nullptr;
        s_shadowEndNative = !s_endOff && shadowOn() && READ8(GPR_U32(ctx, 28) - 0x777Cu) == 0u;
        return s_shadowEndNative;
    }

    bool shadowOn()
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_SHADOW") != nullptr; // debug: the game's draws as they come
        return enabled() && !s_off;
    }

    // FUN_001483b0 on a rectangle (four floats): the pages it covers, x0 | y0 << 8 | x1 << 16 | y1 << 24, or 0 when
    // it covers none or does not fit the buffers (the game's helpers draw nothing for an empty one).
    uint64_t pageRect(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t r)
    {
        uint32_t v[4];
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t bits = READ32(r + 4u * static_cast<uint32_t>(i));
            float f;
            std::memcpy(&f, &bits, 4);
            v[i] = !(f >= 0.0f) ? 0u : f < 2147483648.0f ? static_cast<uint32_t>(f) : (static_cast<uint32_t>(f - 2147483648.0f) | 0x80000000u);
        }
        const uint32_t x0 = v[0] >> 6, y0 = v[1] >> 5, x1 = (v[2] + 0x3Fu) >> 6, y1 = (v[3] + 0x1Fu) >> 5;
        if (x1 <= x0 || y1 <= y0 || x1 > 8u || y1 > 14u)
            return 0u;
        return static_cast<uint64_t>(x0) | (static_cast<uint64_t>(y0) << 8) | (static_cast<uint64_t>(x1) << 16) | (static_cast<uint64_t>(y1) << 24);
    }

    // Appends a block to the game's DMA chain exactly as the library does (FUN_0014aae0): link the previous "next"
    // tag to it, a cnt tag with VIF NOP + DIRECT and a GIF packet (PACKED, A+D to register 0x7F), then a "next" tag
    // that the following call links.
    void emitMarker(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, const std::vector<uint64_t> &words)
    {
        const uint32_t gp = GPR_U32(ctx, 28);
        const uint32_t idx = READ32(gp - 0x7B78u);
        const uint32_t ptr = READ32(gp - 0x7B88u);
        const uint32_t base = READ32(gp - 0x7B80u);
        const uint32_t slot = READ32(kOpTable + idx * 4u);
        const uint32_t qwc = 1u + static_cast<uint32_t>(words.size());
        WRITE32(slot + 4u, ptr & 0x0FFFFFFFu);
        WRITE64(ptr, 0x10000000ull | qwc);
        WRITE32(ptr + 8u, 0u);
        WRITE32(ptr + 12u, 0x50000000u | qwc);
        WRITE64(ptr + 16u, static_cast<uint64_t>(words.size()) | (1ull << 15) | (1ull << 60)); // NLOOP, EOP, NREG 1
        WRITE64(ptr + 24u, 0xEull);                                                              // A+D
        uint32_t p = ptr + 32u;
        for (uint64_t w : words)
        {
            WRITE64(p, w);
            WRITE64(p + 8u, 0x7Full);
            p += 16u;
        }
        WRITE64(p, (static_cast<uint64_t>((base + 0x10u) & 0x0FFFFFFFu) << 32) | 0x20000000ull);
        WRITE32(p + 8u, 0u);
        WRITE32(p + 12u, 0u);
        WRITE32(kOpTable + idx * 4u, p);
        WRITE32(gp - 0x7B88u, p + 16u);
    }

    constexpr uint64_t kBeginWord = (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kBegin) << 40);

    // debug: PS2X_GSFX_PLAIN_BEGIN leaves every begin marker as it is (the run's draws are recorded; the renderer
    // draws the run natively or, with PS2X_PC_NO_NATIVE_OPS, replays them: one stream for both ways).
    bool plainBegin()
    {
        static const bool s_plain = std::getenv("PS2X_GSFX_PLAIN_BEGIN") != nullptr;
        return s_plain;
    }

    // A begin marker still in the chain's memory rewritten: withdrawn (the draws after it are drawn as they come),
    // or the begin of a run the renderer draws itself (its draws are dropped where they arrive).
    void resolveBegin(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t word, bool native)
    {
        if (word == 0u || READ64(word) != kBeginWord)
            return;
        if (!native)
            WRITE64(word, (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kWithdrawn) << 40));
        else if (!plainBegin())
            WRITE64(word, (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kBeginNative) << 40));
    }

    // The mist's fill of R is written (FUN_00224cd0 without a light, and the links of the three tables FUN_00225140
    // sends): decided where the library begins. The packets as they are known: the work buffer's R as the target,
    // the level as the colour, the game's sprite over the whole buffer.
    uint64_t opHeader(uint32_t op, uint32_t words);
    void mistFillWritten(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t p = s_mist.packet;
        const bool known = READ32(GPR_U32(ctx, 28) - 0x7B88u) == p + 0x1B0u && READ64(p + 0x20u) == 0xFFFFFF0000080150ull &&
                           READ64(p + 0x30u) == 0x131000070ull && READ64(p + 0xA0u) == 0x31001ull && READ64(p + 0xE0u) == 0x2Aull &&
                           READ64(p + 0x120u) == s_mist.level && READ64(p + 0x130u) == 0x003EB1D03000000Bull && READ64(p + 0x150u) == 0x003FE44030000086ull &&
                           READ64(p + 0x170u) == 0x003FECA030000086ull && READ64(p + 0x190u) == 0x0040380030000086ull;
        resolveBegin(rdram, ctx, runtime, s_mist.beginWord, known);
        if (known)
            emitMarker(rdram, ctx, runtime,
                       {opHeader(ps2x::nativefx::kOpMist, 1u), (static_cast<uint64_t>(s_mist.level) << 8) | (s_mist.clouds ? 0x10000ull : 0ull)});
        else
        {
            static bool s_said = false;
            if (!s_said)
                std::fprintf(stderr, "[gsfx] the mist: the fill's packets are not the known ones; drawn as the game's draws\n");
            s_said = true;
        }
        s_mist.stage = known ? 2 : 0;
    }

    // A marker where the game writes its tags one after the other (inside one of its own packet runs, the next tag
    // follows the data): a cnt tag with the GIF packet, at the chain pointer.
    void emitInline(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, const std::vector<uint64_t> &words)
    {
        const uint32_t gp = GPR_U32(ctx, 28);
        const uint32_t ptr = READ32(gp - 0x7B88u);
        const uint32_t qwc = 1u + static_cast<uint32_t>(words.size());
        WRITE64(ptr, 0x10000000ull | qwc);
        WRITE32(ptr + 8u, 0u);
        WRITE32(ptr + 12u, 0x50000000u | qwc);
        WRITE64(ptr + 16u, static_cast<uint64_t>(words.size()) | (1ull << 15) | (1ull << 60));
        WRITE64(ptr + 24u, 0xEull);
        uint32_t p = ptr + 32u;
        for (uint64_t w : words)
        {
            WRITE64(p, w);
            WRITE64(p + 8u, 0x7Full);
            p += 16u;
        }
        WRITE32(gp - 0x7B88u, p);
    }

    uint64_t opHeader(uint32_t op, uint32_t words)
    {
        return (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kOpEnd) << 40) | (static_cast<uint64_t>(words) << 32) | op;
    }

    // The strip an operation draws to (the ones that end a strip), or -1.
    int64_t stripOf(const Op &op)
    {
        switch (op.func)
        {
        case 0x14B460u:
        case 0x14B850u:
        case 0x14BE30u:
        case 0x14B290u:
            return op.args[0];
        case 0x14AE90u:
            return op.args[2];
        default:
            return -1;
        }
    }

    // The operation without its strip index (the same for every strip of a run).
    Op normalized(Op op)
    {
        if (op.func == 0x14ACA0u || op.func == 0x14B460u || op.func == 0x14B850u || op.func == 0x14BE30u || op.func == 0x14B290u)
            op.args[0] = 0u;
        if (op.func == 0x14AE90u)
            op.args[2] = 0u;
        // (Only the arguments the function has: the other registers hold what the call before left there.)
        const uint32_t n = op.func == 0x14B290u ? 2u : op.func == 0x14BC40u || op.func == 0x14B850u || op.func == 0x14BE30u ? 3u : op.func == 0x14B460u ? 4u : 5u;
        for (uint32_t i = n; i < 5u; ++i)
            op.args[i] = 0u;
        return op;
    }

    bool sameOps(const std::vector<Op> &a, const std::vector<Op> &b)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const Op x = normalized(a[i]), y = normalized(b[i]);
            if (x.func != y.func || std::memcmp(x.args, y.args, sizeof(x.args)) != 0)
                return false;
        }
        return true;
    }

    void record(uint32_t func, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (!s_run.open)
            return;
        const uint32_t ptr = gpWord(rdram, ctx, runtime, -0x7B88);
        if (ptr != s_run.chainEnd)
            invalidate("other packets inside the run"); // something else wrote packets inside the run
        Op op{func, {GPR_U32(ctx, 4), GPR_U32(ctx, 5), GPR_U32(ctx, 6), GPR_U32(ctx, 7), GPR_U32(ctx, 8)}};
        s_run.current.push_back(op);
        static const bool s_log = std::getenv("PS2X_GSFX_LOG") != nullptr;
        if (s_log)
            s_run.all.push_back(op);
        const int64_t strip = stripOf(op);
        if (strip >= 0)
        {
            if (s_run.strips == 0u)
                s_run.first = s_run.current;
            else if (!sameOps(s_run.first, s_run.current))
                invalidate("strips differ");
            // aca0's strip must match the strip it ends in
            for (const Op &o : s_run.current)
                if (o.func == 0x14ACA0u && o.args[0] != static_cast<uint32_t>(strip))
                    invalidate("source strip differs from destination strip");
            s_run.current.clear();
            ++s_run.strips;
            s_run.firstStrip = std::min<uint32_t>(s_run.firstStrip, static_cast<uint32_t>(strip));
            s_run.lastStrip = std::max<uint32_t>(s_run.lastStrip, static_cast<uint32_t>(strip));
        }
    }

    // ---- The library's operations taken where the game calls them (legendiaFxTakeHook below).
    // A place in the game that runs the library (by the return address of its begin call and its first operation: one
    // place runs it with several sets of palettes), once a run from it has been drawn as a PC pass: the operations of
    // one strip and what each costs the EE.
    struct Site
    {
        uint32_t ra = 0;
        bool known = false;
        std::vector<Op> ops;        // (normalized)
        std::vector<uint32_t> cost; // EE cycles of each
    };
    std::vector<Site> s_sites;
    struct Take
    {
        uint32_t site = 0xFFFFFFFFu; // the run's place (s_sites)
        uint32_t beginRa = 0;
        bool maySkip = false;
        bool skip = false;           // the run's operations are not run: recorded, and their cycles charged
        uint32_t index = 0;          // operations of the run so far
        std::vector<Op> skipped;     // not run yet, in order
        uint32_t link = 0, list = 0; // where their packets belong in the chain: the last tag then, and its list
        std::vector<uint32_t> cost;  // a run that is run: what each operation cost (0: not measured)
    };
    Take s_take;
    bool s_replaying = false; // the skipped operations are being run after all (materialise): nothing is recorded
    bool s_inside = false;    // a hooked function is being run from its hook

    bool takeOn()
    {
        static const bool s_on = []
        {
            const char *v = std::getenv("PS2X_FX_TAKE");
            const char *renderer = std::getenv("PS2X_GS_RENDERER");
            return enabled() && (!v || std::atoi(v) != 0) && renderer && std::strcmp(renderer, "pc") == 0 && !std::getenv("PS2X_GS_DUMP");
        }();
        return s_on;
    }

    uint64_t s_takeStats[6]; // PS2X_FX_TAKE_LOG: operations skipped, run, runs skipped, runs run, runs written after all, their operations

    // The skipped operations written after all, by the game's own functions, where they belong in the chain: after the
    // tag that was the last one when the first of them was skipped (packets written since then follow them).
    void materialise(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (s_take.skipped.empty())
            return;
        const R5900Context saved = *ctx;
        const auto acc = g_eeCpAcc;
        const auto cycles = runtime->m_eeBlockCycles;
        const uint32_t gp = GPR_U32(ctx, 28);
        const uint32_t list = READ32(gp - 0x7B78u), last = READ32(kOpTable + s_take.list * 4u);
        const uint32_t target = READ32(s_take.link + 4u);
        WRITE32(gp - 0x7B78u, s_take.list);
        WRITE32(kOpTable + s_take.list * 4u, s_take.link);
        s_replaying = s_inside = true;
        ++g_legendiaNoYield;
        for (const Op &op : s_take.skipped)
        {
            for (uint32_t i = 0; i < 5u; ++i)
                SET_GPR_S32(ctx, 4 + static_cast<int>(i), static_cast<int32_t>(op.args[i]));
            ctx->pc = op.func;
            runtime->lookupFunction(op.func)(rdram, ctx, runtime);
        }
        --g_legendiaNoYield;
        s_replaying = s_inside = false;
        if (last != s_take.link) // packets were written after the skipped ones' place: they follow, and the list ends where it did
        {
            WRITE32(READ32(kOpTable + s_take.list * 4u) + 4u, target);
            WRITE32(kOpTable + s_take.list * 4u, last);
        }
        WRITE32(gp - 0x7B78u, list);
        *ctx = saved;
        g_eeCpAcc = acc;
        runtime->m_eeBlockCycles = cycles;
        ++s_takeStats[4];
        s_takeStats[5] += s_take.skipped.size();
        s_take.skipped.clear();
        s_run.chainEnd = READ32(gp - 0x7B88u);
    }

    // The most common of the costs measured for operation i of each strip (n operations a strip).
    uint32_t usualCost(const std::vector<uint32_t> &cost, size_t n, size_t i)
    {
        uint32_t best = 0, bestCount = 0;
        for (size_t k = i; k < cost.size(); k += n)
        {
            if (cost[k] == 0u)
                continue;
            uint32_t c = 0;
            for (size_t j = i; j < cost.size(); j += n)
                c += cost[j] == cost[k] ? 1u : 0u;
            if (c > bestCount)
            {
                best = cost[k];
                bestCount = c;
            }
        }
        return best;
    }
}

// [legendia] The wobble of the field's haze, taken where the game draws it (a function hook at FUN_0014f4b0). The
// function writes 224 sprites, one per 16 x 16 tile of the 256 x 224 buffer at page 0x150: the tile drawn over itself
// as an 8-bit texture (the library's table n at page work - n - 1, sent by FUN_0014a820 / FUN_0014aae0) whose palette
// is the tile's own pixels. Here nothing of that is written: one marker says "the wobble over that buffer through that
// table", and the PC renderer runs it as one pass (gs/pc/fx/fx_screen.cpp runWobble). The registers the sprites would
// leave (FRAME_1, TEX0_1, CLAMP_1, the palette buffer) are not left: both callers set theirs before they draw again.
// The EE time is the function's own (it has one path), charged in one piece.
// PS2X_FX_TAKE=0: the game's function. PS2X_FX_TAKE_CHECK=1: the game's function too, and its cost compared.
//
// [legendia] The library's operations, taken the same way (function hooks at the eight of them): in a run from a place
// whose runs are drawn as a PC pass, an operation writes nothing. It is recorded as before, its EE cycles are charged, and
// the end marker carries the run to the renderer; before, the 448 operations of a run wrote their sprites, which were
// read and dropped. A place becomes known by a run that is run (its packets written, each operation's cost
// measured). If a skipped run turns out not to be one the renderer can draw (another operation than the place's, other
// packets inside it), the skipped operations are written after all, in their place in the chain (materialise).
// PS2X_FX_TAKE_CHECK=1: nothing is skipped; each operation's cost is compared with the place's.
// PS2X_FX_TAKE_REPLAY=1 (debug): every skipped run is written after all at its end.
bool legendiaFxTakeHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if ((address & 0xFFF00000u) != 0x80100000u)
        return false;
    const uint32_t func = address & 0x0FFFFFFFu;
    static const bool s_check = std::getenv("PS2X_FX_TAKE_CHECK") != nullptr;
    if (func == 0x14F4B0u)
    {
        if (s_inside || !takeOn() || legendia_shadow::active() || s_copy.open)
            return true;
        constexpr uint32_t kCost = 17136u; // the function's EE cycles: the most the check measures (a third of the calls; the others up to
                                           // 0.6 % less, in a few fixed steps: not looked into. The library's operations measure the same every time)
        const uint32_t n = GPR_U32(ctx, 4) & 0xFFu, ra = GPR_U32(ctx, 31);
        if (s_check)
        {
            const uint64_t before = g_eeCpAcc + runtime->m_eeBlockCycles + g_eeCpFolded;
            s_inside = true;
            runtime->lookupFunction(0x14F4B0u)(rdram, ctx, runtime);
            s_inside = false;
            const uint64_t cost = g_eeCpAcc + runtime->m_eeBlockCycles + g_eeCpFolded - before;
            static uint64_t s_n = 0, s_bad = 0;
            if (cost != kCost && s_bad++ < 20u)
                std::fprintf(stderr, "[fx take check] the wobble cost %llu, charged %u (pc %x, ra %x)\n", static_cast<unsigned long long>(cost), kCost, ctx->pc, ra);
            if ((++s_n % 2000u) == 0u)
                std::fprintf(stderr, "[fx take check] the wobble: checked=%llu mismatches=%llu\n", static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_bad));
            return true;
        }
        // Inside the field's haze (kOpHaze: the whole effect is one operation) nothing is written here.
        if (s_haze.open && n == 15u)
        {
            runtime->m_eeBlockCycles += kCost;
            ctx->pc = ra;
            return true;
        }
        if (s_haze.open) // (another table than the one read: the haze is drawn as the game's draws after all)
        {
            resolveBegin(rdram, ctx, runtime, s_haze.beginWord, false);
            s_haze.open = false;
        }
        // (An open library run is other code's bracket around this, as around the star effect: withdrawn.)
        if (s_run.open)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        const uint32_t work = gpWord(rdram, ctx, runtime, -0x7A88);
        emitMarker(rdram, ctx, runtime,
                   {(kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kBeginNative) << 40), opHeader(ps2x::nativefx::kOpWobble, 1u),
                    0x150ull | (4ull << 16) | (4ull << 24) | (7ull << 32) | (static_cast<uint64_t>((work - n - 1u) & 0xFFFFu) << 40)});
        runtime->m_eeBlockCycles += kCost;
        ctx->pc = ra;
        return true;
    }
    if (func == 0x148730u || func == 0x1486C0u || func == 0x1487A0u)
    {
        // The battle shadows' depth copies (a loop of FUN_0014f7b0, 304 bytes of packets a page: all 112 pages before
        // the first figure and after the last one, and the pages of each figure's rectangle, most of the screen): the
        // renderer draws none of those packets (kOpShadowListBegin / End, kOpShadowSave). Here the loop is not run:
        // only its last page is written, by the game's own function, so the GS registers and the library's state end
        // as the loop leaves them, and the loop's EE cycles are charged in one piece. What a loop costs is measured
        // the first time it is met (per function, and per size of the rectangle), by running it.
        // PS2X_FX_NO_COPY_TAKE=1: the game's loops. PS2X_FX_TAKE_CHECK=1: the game's loops too, and their cost compared.
        static const bool s_off = std::getenv("PS2X_FX_NO_COPY_TAKE") != nullptr;
        if (s_inside || s_off || !takeOn() || !shadowOn() || s_copy.open || s_shadow.stage != 0 || GPR_U32(ctx, 6) != 0u)
            return true;
        const uint32_t ra = GPR_U32(ctx, 31), a0 = GPR_U32(ctx, 4), a1 = GPR_U32(ctx, 5);
        int kind = 0;
        uint32_t cols = 8u, rows = 14u, last = 111u;
        uint64_t rect = 0u;
        if (func == 0x148730u && ra == 0x23FD60u && a0 == 3u && a1 == 4u)
            kind = 1;
        else if (func == 0x1486C0u && ra == 0x23FDF8u && a0 == 4u && a1 == 3u && s_shadowList)
            kind = 2;
        else if (func == 0x1487A0u && ra == 0x2401FCu && a0 == 3u && a1 == 3u && s_shadowList)
        {
            rect = pageRect(rdram, ctx, runtime, GPR_U32(ctx, 7));
            if (rect != 0u)
            {
                const uint32_t x0 = static_cast<uint32_t>(rect & 0xFFu), y0 = static_cast<uint32_t>((rect >> 8) & 0xFFu);
                const uint32_t x1 = static_cast<uint32_t>((rect >> 16) & 0xFFu), y1 = static_cast<uint32_t>((rect >> 24) & 0xFFu);
                kind = 3;
                cols = x1 - x0;
                rows = y1 - y0;
                last = (x1 - 1u) + (y1 - 1u) * 8u; // (the loop goes down each column)
            }
        }
        if (kind == 0)
            return true;
        static uint32_t s_cost[2 + 16 * 16]; // the loops' EE cycles: the two whole copies, then by columns and rows
        uint32_t &known = s_cost[kind == 3 ? 2u + cols * 16u + rows : static_cast<uint32_t>(kind - 1)];
        auto cyclesNow = [&] { return g_eeCpAcc + runtime->m_eeBlockCycles + g_eeCpFolded; };
        if (known == 0u || s_check)
        {
            // The game's loop, in one piece (its checkpoints only count, so that all of it is measured).
            const uint64_t before = cyclesNow();
            s_inside = true;
            ++g_legendiaNoYield;
            runtime->lookupFunction(func)(rdram, ctx, runtime);
            --g_legendiaNoYield;
            s_inside = false;
            const uint64_t cost = cyclesNow() - before;
            if (ctx->pc != ra)
            {
                std::fprintf(stderr, "[fx take] depth copy %x stopped at %x\n", func, ctx->pc);
                std::abort();
            }
            static uint64_t s_n = 0, s_bad = 0;
            if (known != 0u && cost != known && s_bad++ < 20u)
                std::fprintf(stderr, "[fx take check] depth copy %x (%u x %u) cost %llu, charged %u\n", func, cols, rows, static_cast<unsigned long long>(cost), known);
            if (s_check && (++s_n % 2000u) == 0u)
                std::fprintf(stderr, "[fx take check] depth copies: checked=%llu mismatches=%llu\n", static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_bad));
            if (known == 0u)
                known = static_cast<uint32_t>(cost);
            return true;
        }
        // The markers the loop's hooks write (legendiaGsfxHook: 0x1486c4 / 0x148734 / 0x1487a4 and the loops' ends).
        if (s_run.open) // (other game code's bracket around its own packets: drawn as they come)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        if (kind == 3)
        {
            s_shadow.rect = rect;
            s_shadow.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
            emitMarker(rdram, ctx, runtime, {kBeginWord});
            s_shadow.stage = 2; // (the library's begin and end inside the page's copy write no markers)
        }
        else
        {
            emitMarker(rdram, ctx, runtime, {plainBegin() ? kBeginWord : (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kBeginNative) << 40)});
            s_copy = DepthCopy{};
            s_copy.open = true; // (the same)
        }
        const R5900Context saved = *ctx;
        const uint64_t before = cyclesNow();
        SET_GPR_S32(ctx, 7, static_cast<int32_t>(last));
        ctx->pc = 0x14F7B0u;
        s_inside = true;
        ++g_legendiaNoYield;
        runtime->lookupFunction(0x14F7B0u)(rdram, ctx, runtime);
        --g_legendiaNoYield;
        s_inside = false;
        if (ctx->pc != ra)
        {
            std::fprintf(stderr, "[fx take] depth copy %x: its page's copy stopped at %x\n", func, ctx->pc);
            std::abort();
        }
        const uint64_t ran = cyclesNow() - before;
        *ctx = saved;
        ctx->pc = ra;
        if (known > ran)
            runtime->m_eeBlockCycles += known - ran;
        if (kind != 3)
        {
            s_copy = DepthCopy{};
            emitMarker(rdram, ctx, runtime,
                       {opHeader(kind == 1 ? ps2x::nativefx::kOpShadowListBegin : ps2x::nativefx::kOpShadowListEnd, 1u),
                        kind == 2 && shadowEndNative(rdram, ctx, runtime) ? 1ull : 0ull});
            s_shadowList = kind == 1;
        }
        return true;
    }
    if (func != 0x14ACA0u && func != 0x14AE90u && func != 0x14B090u && func != 0x14B290u && func != 0x14B460u && func != 0x14B850u && func != 0x14BC40u &&
        func != 0x14BE30u)
        return false;
    if (s_inside || !s_run.open || s_copy.open || !takeOn() || legendia_shadow::active())
        return true;
    const uint32_t ra = GPR_U32(ctx, 31);
    const Op op{func, {GPR_U32(ctx, 4), GPR_U32(ctx, 5), GPR_U32(ctx, 6), GPR_U32(ctx, 7), GPR_U32(ctx, 8)}};
    const uint32_t at = s_take.index++;
    if (at == 0u)
    {
        const Op first = normalized(op);
        for (uint32_t i = 0; i < s_sites.size(); ++i)
            if (s_sites[i].ra == s_take.beginRa && s_sites[i].ops[0].func == first.func && std::memcmp(s_sites[i].ops[0].args, first.args, sizeof(first.args)) == 0)
                s_take.site = i;
        s_take.skip = s_take.maySkip && s_take.site != 0xFFFFFFFFu && s_sites[s_take.site].known;
    }
    if (s_take.skip)
    {
        const Site &site = s_sites[s_take.site];
        const size_t k = at % site.ops.size();
        const Op want = site.ops[k], have = normalized(op);
        const bool same = want.func == have.func && std::memcmp(want.args, have.args, sizeof(want.args)) == 0;
        if (!same || gpWord(rdram, ctx, runtime, -0x7B88) != s_run.chainEnd)
        {
            // Not the place's run after all: what was skipped is written, and the rest of the run is run.
            materialise(rdram, ctx, runtime);
            s_take.skip = false;
            s_sites[s_take.site].known = false;
        }
        else
        {
            if (s_take.skipped.empty())
            {
                s_take.list = gpWord(rdram, ctx, runtime, -0x7B78);
                s_take.link = READ32(kOpTable + s_take.list * 4u);
            }
            s_take.skipped.push_back(op);
            record(func, rdram, ctx, runtime);
            if (!s_run.valid) // (the strips do not fit together: this operation is written too)
            {
                materialise(rdram, ctx, runtime);
                s_take.skip = false;
                s_sites[s_take.site].known = false;
            }
            runtime->m_eeBlockCycles += site.cost[k];
            ++s_takeStats[0];
            ctx->pc = ra;
            return true;
        }
    }
    // Run, and what it costs measured.
    const uint64_t before = g_eeCpAcc + runtime->m_eeBlockCycles + g_eeCpFolded;
    s_inside = true;
    runtime->lookupFunction(func)(rdram, ctx, runtime);
    s_inside = false;
    const uint64_t cost = g_eeCpAcc + runtime->m_eeBlockCycles + g_eeCpFolded - before;
    if (ctx->pc != ra)
    {
        std::fprintf(stderr, "[fx take] operation %x stopped at %x\n", func, ctx->pc);
        std::abort();
    }
    if (s_take.cost.size() <= at)
        s_take.cost.resize(at + 1u, 0u);
    s_take.cost[at] = static_cast<uint32_t>(cost);
    ++s_takeStats[1];
    if (s_check && s_take.site != 0xFFFFFFFFu && s_sites[s_take.site].known)
    {
        const Site &site = s_sites[s_take.site];
        static uint64_t s_n = 0, s_bad = 0, s_most = 0;
        const uint64_t want = site.cost[at % site.cost.size()];
        const uint64_t off = cost > want ? cost - want : want - cost;
        s_bad += off != 0u ? 1u : 0u;
        s_most = std::max(s_most, off);
        if ((++s_n % 100000u) == 0u)
            std::fprintf(stderr, "[fx take check] operations: checked=%llu cost differs=%llu, by at most %llu cycles\n", static_cast<unsigned long long>(s_n),
                         static_cast<unsigned long long>(s_bad), static_cast<unsigned long long>(s_most));
    }
    return true;
}

// Called after the instruction at `address` (recomp game_hooks); returns whether the address is one of ours.
bool legendiaGsfxHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    static const bool s_log = std::getenv("PS2X_GSFX_LOG") != nullptr;
    if (s_log && (address == 0x14A964u || address == 0x14AA24u))
        std::fprintf(stderr, "[gsfx] %06x open=%d valid=%d strips=%u ops=%zu ptr=%08x end=%08x ra=%08x\n", address, s_run.open ? 1 : 0,
                     s_run.valid ? 1 : 0, s_run.strips, s_run.first.size(), gpWord(rdram, ctx, runtime, -0x7B88), s_run.chainEnd,
                     GPR_U32(ctx, 31));
    if (s_replaying && address >= 0x14ACA0u && address < 0x14C030u)
        return true; // (operations written after all: they are recorded already)
    switch (address)
    {
    case 0x240360u: // a battle figure's shadow: FUN_00240360, the first fill before the model (a1: the rectangle)
    {
        if (s_shadow.stage != 0)
        {
            std::fprintf(stderr, "[gsfx] shadow: a sequence was left open at stage %d\n", s_shadow.stage);
            resolveBegin(rdram, ctx, runtime, s_shadow.beginWord, false);
            s_shadow.stage = 0;
        }
        if (!shadowOn() || s_copy.open || !s_shadowList)
            return true;
        s_shadow.rect = pageRect(rdram, ctx, runtime, GPR_U32(ctx, 5));
        if (s_shadow.rect == 0u)
            return true;
        if (s_run.open) // (other game code's bracket around its own packets: drawn as they come)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        emitMarker(rdram, ctx, runtime, {kBeginWord}); // (stays a plain begin: the renderer keeps the fills' draws)
        s_shadow.beginWord = 0u;
        s_shadow.stage = 1;
        return true;
    }
    case 0x240138u: // FUN_002400c0: both fills are written
        if (s_shadow.stage == 1)
        {
            emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpShadowBegin, 1u), s_shadow.rect});
            s_shadow.stage = 0;
        }
        return true;
    case 0x276DC8u: // FUN_00276d60: its alpha fill is written; the strip's packets follow
        if (s_shadow.stage == 2)
        {
            resolveBegin(rdram, ctx, runtime, s_shadow.beginWord, true);
            emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpShadowSave, 1u), s_shadow.rect});
            emitMarker(rdram, ctx, runtime, {kBeginWord}); // (plain: the strip is the renderer's draw)
            s_shadow.beginWord = 0u;
            s_shadow.stage = 3;
        }
        return true;
    case 0x2761D8u: // FUN_002761b0: FUN_00276d60 has returned
        if (s_shadow.stage == 3)
        {
            emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpShadowCast, 1u), s_shadow.rect});
            s_shadow.stage = 0;
        }
        return true;
    case 0x1C9860u: // FUN_001c9410 (the field's shadows): the volumes are drawn; the three sprite steps follow
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_FIELD_SHADOW") != nullptr; // debug: the game's draws as they come
        s_fieldShadow.beginWord = 0u;
        if (enabled() && !s_off)
        {
            s_fieldShadow.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
            emitMarker(rdram, ctx, runtime, {kBeginWord});
            s_fieldShadow.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        }
        return true;
    }
    case 0x1CA098u: // FUN_001c9410: its last packet is in the chain
        if (s_fieldShadow.beginWord != 0u)
        {
            // What the function wrote, as it is known (the header comment): three target and texture states and three
            // draws, 0x840 bytes. Anything else is drawn as the game's draws.
            const uint32_t p = s_fieldShadow.packet;
            auto xy = [&](uint32_t at, int32_t &x, int32_t &y)
            {
                x = static_cast<int32_t>(READ32(at) & 0xFFFFu);
                y = static_cast<int32_t>(READ32(at + 4u) & 0xFFFFu);
            };
            bool known = gpWord(rdram, ctx, runtime, -0x7B88) == p + 0x840u;
            known = known && READ64(p + 0x60u) == 0x401C0ull && READ64(p + 0xF0u) == 0xE64022A00ull && READ64(p + 0x140u) == 0x310F400000008002ull &&
                    READ64(p + 0x148u) == 0x512ull;
            known = known && READ64(p + 0x220u) == 0x40150ull && READ64(p + 0x270u) == 0x44ull && READ64(p + 0x2B0u) == 0x620013800ull &&
                    READ64(p + 0x300u) == 0x312F400000008012ull && READ64(p + 0x308u) == 0x512ull;
            known = known && READ64(p + 0x6E0u) == 0xFF000000000800E0ull && READ64(p + 0x730u) == 0x42ull && READ64(p + 0x770u) == 0xE20012A00ull &&
                    READ64(p + 0x7C0u) == 0x312F400000008002ull && READ64(p + 0x7C8u) == 0x512ull;
            // The draw down: S, T 1 to 0 over (-0.5, -0.5)-(255.4375, 255.4375) (XYOFFSET 1920).
            known = known && READ64(p + 0x150u) == 0x3F8000003F800000ull && READ64(p + 0x170u) == 0x000077F8000077F8ull && READ64(p + 0x180u) == 0ull &&
                    READ64(p + 0x1A0u) == 0x000087F7000087F7ull;
            // The draw over the frame: S 1 to 0, T 1 to 0.125 over (-0.5, -0.5)-(511.4375, 447.4375) (XYOFFSET 1792, 1824).
            known = known && READ64(p + 0x7D0u) == 0x3F8000003F800000ull && READ64(p + 0x7F0u) == 0x000071F800006FF8ull &&
                    READ64(p + 0x800u) == 0x3E00000000000000ull && READ64(p + 0x820u) == 0x00008DF700008FF7ull;
            // The nine draws between: S, T 0 to 1 over 255.9375 or 256 pixels each way, each at its own place, white, the
            // first with alpha 0x80 and the others with one alpha.
            uint64_t taps[5] = {};
            uint32_t alpha0 = 0, alphaN = 0;
            for (uint32_t k = 0; known && k < 9u; ++k)
            {
                const uint32_t v = p + 0x310u + k * 0x60u;
                int32_t x0, y0, x1, y1;
                xy(v + 0x20u, x0, y0);
                xy(v + 0x50u, x1, y1);
                const uint32_t a = READ32(v + 0x1Cu) & 0xFFu;
                known = READ64(v) == 0ull && READ64(v + 0x30u) == 0x3F8000003F800000ull && (x1 - x0 == 0xFFF || x1 - x0 == 0x1000) && (y1 - y0 == 0xFFF || y1 - y0 == 0x1000) && READ32(v + 0x4Cu) == a &&
                        READ32(v + 0x10u) == 0x80u && READ32(v + 0x14u) == 0x80u && READ32(v + 0x18u) == 0x80u && x0 - 0x77F8 >= -256 && x0 - 0x77F8 <= 256 &&
                        y0 - 0x77F8 >= -256 && y0 - 0x77F8 <= 256 && (k < 2u || a == alphaN);
                (k == 0u ? alpha0 : alphaN) = a;
                taps[k / 2u] |= ps2x::nativefx::fieldTap(x0 - 0x77F8, y0 - 0x77F8, a, x1 - x0 == 0x1000, y1 - y0 == 0x1000) << (32u * (k & 1u));
            }
            known = known && taps[0] != 0u && (taps[0] & 0xFFFFFu) == 0u && alpha0 != 0u; // (the first draw is not shifted)
            resolveBegin(rdram, ctx, runtime, s_fieldShadow.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpFieldShadow, 5u), taps[0], taps[1], taps[2], taps[3], taps[4]});
            else
            {
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] field shadows: the packets are not the known ones; drawn as the game's draws\n");
                s_said = true;
            }
            s_fieldShadow.beginWord = 0u;
        }
        return true;
    case 0x1F45B0u: // FUN_001f4580 (the field's haze), the delay slot of its call of FUN_0014ca10: table 15 is sent and the library begun; the three steps follow
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_HAZE") != nullptr || std::getenv("PS2X_FX_TAKE_CHECK") != nullptr; // debug: the game's draws
        s_haze = Haze{};
        // (FUN_0014abc0(2, 2) has just set the buffer the steps read and the one they draw over: the frame.)
        if (!enabled() || s_off || !takeOn() || s_copy.open || s_shadow.stage != 0 || legendia_shadow::active() ||
            gpWord(rdram, ctx, runtime, -0x7A90) != 0xE0u || gpWord(rdram, ctx, runtime, -0x7A8C) != 0xE0u)
            return true;
        // Table 15, in the packet FUN_0014a820 wrote it to (32 words of eight bytes, 16 bytes apart): a place's byte
        // is a palette index, entry i standing at (j & 15, j >> 4) of the tile, j the index with bits 3 and 4
        // swapped. The game's table moves a pixel by rows only, one at most; anything else is the game's draws.
        const uint32_t at = 0x3FB200u + 15u * 0x860u + 0x50u;
        bool ok = true;
        for (uint32_t r = 0; r < 16u && ok; ++r)
            for (uint32_t c = 0; c < 16u && ok; ++c)
            {
                const uint32_t i = READ8(at + (r * 2u + c / 8u) * 16u + (c & 7u));
                const uint32_t j = (i & 0xE7u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
                const int32_t dy = static_cast<int32_t>(j >> 4) - static_cast<int32_t>(r);
                ok = (j & 15u) == c && dy >= -1 && dy <= 1;
                s_haze.table[r / 2u] |= static_cast<uint64_t>(dy + 1) << (32u * (r & 1u) + 2u * c);
            }
        if (!ok)
        {
            static bool s_said = false;
            if (!s_said)
                std::fprintf(stderr, "[gsfx] the haze: the table moves a pixel another way than by one row; drawn as the game's draws\n");
            s_said = true;
            return true;
        }
        // (The library's begin around it, FUN_0014a960: other code's bracket, withdrawn as for the wobble alone.)
        if (s_run.open)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_haze.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_haze.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        s_haze.open = true;
        return true;
    }
    case 0x1F45C4u: // FUN_001f4580: FUN_0014dfc0 has returned
        if (s_haze.open)
        {
            s_haze.open = false;
            // What the two functions wrote, as it is known: 0xC0 bytes (the draw down) and 0x280 (the eight strips up).
            const uint32_t p = s_haze.packet, q = p + 0xC0u;
            const bool known = gpWord(rdram, ctx, runtime, -0x7B88) == p + 0x340u && READ64(p + 0x20u) == 0xFF00000000040150ull &&
                               READ64(p + 0x30u) == 0xE64021C00ull && READ64(q + 0x20u) == 0xFF000000000800E0ull && READ64(q + 0x30u) == 0xE20012A00ull &&
                               READ64(q + 0x50u) == 0x3D001ull;
            resolveBegin(rdram, ctx, runtime, s_haze.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime,
                           {opHeader(ps2x::nativefx::kOpHaze, 9u), 0xE0ull, s_haze.table[0], s_haze.table[1], s_haze.table[2], s_haze.table[3], s_haze.table[4],
                            s_haze.table[5], s_haze.table[6], s_haze.table[7]});
            else
            {
                // (The wobble between them was not written: the picture has the haze without it until this is looked into.)
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] THE HAZE: the packets are not the known ones; drawn as the game's draws, without the wobble\n");
                s_said = true;
            }
        }
        return true;
    case 0x1E44F4u: // the glow (FUN_001e44d0, FUN_001e4580, FUN_001e4630): the library is begun; the packets follow
    case 0x1E45A4u:
    case 0x1E4654u:
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_GLOW") != nullptr; // debug: the game's draws
        s_glow.beginWord = 0u;
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0)
            return true;
        if (s_run.open) // (the library's begin around it: other code's bracket, withdrawn)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_glow.threshold = GPR_U32(ctx, 16) & 0xFFu;
        s_glow.step = GPR_U32(ctx, 17) & 0xFFu;
        s_glow.weight = GPR_U32(ctx, 18) & 0xFFu;
        s_glow.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_glow.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x1E4558u: // the glow: its packets are in the chain (the delay slots of the calls of FUN_0014aa20)
    case 0x1E4608u:
    case 0x1E46B8u:
        if (s_glow.beginWord != 0u)
        {
            // The packets as they are known: their size, and the frame (page 0xE0) as the first one's texture.
            const uint32_t p = s_glow.packet;
            const bool alpha = address == 0x1E4608u, mix = address == 0x1E46B8u;
            const uint32_t size = alpha ? 0xEB0u : mix ? 0xB60u : 0xB90u;
            const bool known = gpWord(rdram, ctx, runtime, -0x7B88) == p + size && READ64(p + (alpha ? 0x190u : 0x30u)) == 0xE64021C00ull &&
                               READ64(p + 0x20u) == 0xFF00000000040150ull && s_glow.step < 16u;
            resolveBegin(rdram, ctx, runtime, s_glow.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime,
                           {opHeader(ps2x::nativefx::kOpGlow, 2u), 0xE0ull | (static_cast<uint64_t>((alpha ? 1u : 0u) | (mix ? 2u : 0u)) << 32),
                            static_cast<uint64_t>(s_glow.threshold | ((s_glow.weight >> 1) << 8) | (s_glow.weight << 16) | (s_glow.step << 24))});
            else
            {
                static bool s_said[3] = {};
                if (!s_said[alpha ? 1 : mix ? 2 : 0])
                    std::fprintf(stderr, "[gsfx] THE GLOW: the packets are not the known ones; drawn as the game's draws (%x: size %x, %llx %llx)\n", address, gpWord(rdram, ctx, runtime, -0x7B88) - p, static_cast<unsigned long long>(READ64(p + 0x20u)), static_cast<unsigned long long>(READ64(p + (alpha ? 0x190u : 0x30u))));
                s_said[alpha ? 1 : mix ? 2 : 0] = true;
            }
            s_glow.beginWord = 0u;
        }
        return true;
    // [legendia] The star effect's first step (FUN_001e4a10, from its library begin to the load of its CLUT): the
    // frame (page 0xE0) drawn down to the 256 x 224 buffer at page 0x70 as four sprites of 64 x 224, each pixel the
    // mean of two by two of the frame's; then, subtracted from it times FIX / 128 (FIX = (1 - strength) * 96), the
    // frame once more read four pixels down and right, and once more with texture coordinates that were meant to
    // be four pixels up and left but are negative, which the GS's unsigned coordinates turn into 1021 and more:
    // that sprite reads the frame's last row in every row (and, in the first strip, its last column for 36 columns
    // and then a mirrored sweep). The picture depends on it, so it is kept as it is. It is one operation (kOpStarDown) that
    // reads the frame at the GS's resolution (a GS pixel is the mean of its sub-pixels), so that the effect is the
    // same at every scale. Hooks: 0x1E4AEC (after the library's begin) and 0x1E4EAC (the delay slot of the call
    // that loads the CLUT; the packets are in the chain).
    case 0x1E4AECu:
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_STAR_DOWN") != nullptr; // debug: the game's draws
        s_starDown.beginWord = 0u;
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0)
            return true;
        if (s_run.open) // (the library's begin around it: other code's bracket, withdrawn)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_starDown.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_starDown.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x1E4EACu:
        if (s_starDown.beginWord != 0u)
        {
            // The packets as they are known: their size, the buffer, the frame as the texture, its clamp, the
            // blend of the second one, and the first and last coordinates of the sprites.
            const uint32_t p = s_starDown.packet, size = gpWord(rdram, ctx, runtime, -0x7B88) - p;
            const uint64_t alpha = READ64(p + 0x190u);
            const bool known = size == 0x3B0u && READ64(p + 0x20u) == 0xFF00000000040070ull && READ64(p + 0x30u) == 0xE64021C00ull &&
                               READ64(p + 0x60u) == 0x6FC007FC00Aull && (alpha & 0xFFFFFFFFull) == 0x62ull && (alpha >> 32) <= 0xFFull &&
                               READ64(p + 0x70u) == 0x100010ull && READ64(p + 0x1A0u) == 0x500050ull && READ64(p + 0x1E0u) == 0xFFFFFFFFFFD0ull &&
                               READ64(p + 0x380u) == 0x1BD01FD0ull;
            resolveBegin(rdram, ctx, runtime, s_starDown.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpStarDown, 1u), 0xE0ull | (0x70ull << 16) | ((alpha >> 32) << 32)});
            else
            {
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] THE STAR EFFECT'S FIRST STEP: the packets are not the known ones (%x bytes, %llx %llx %llx %llx); drawn as the game's draws\n", size,
                                 static_cast<unsigned long long>(alpha), static_cast<unsigned long long>(READ64(p + 0x1A0u)),
                                 static_cast<unsigned long long>(READ64(p + 0x1E0u)), static_cast<unsigned long long>(READ64(p + 0x380u)));
                s_said = true;
            }
            s_starDown.beginWord = 0u;
        }
        return true;
    // [legendia] The battle transition (FUN_00273900) blurs its frozen picture (page 0x150, 512 x 448) a step
    // further every frame while its progress is 0.3 to 0.6 (FUN_00274040(_, 0x40)): the picture drawn down to
    // 256 x 224 at page 0xE0 (the frame's own memory, 256 wide), copied with a half-pixel shift to a second buffer
    // at page 0xFC and back, twice (each copy the mean of two by two pixels), and drawn up over the picture at twice
    // the size, mixed in by the weight. The game's buffers lie in the frame's memory in another width, and their
    // last column and row read past them; here it is kOpFreezeBlur on images of the renderer's own at 256 x 224
    // (the buffers' edges clamped), and the frame is left alone (the game draws all of it anew afterwards).
    // Hooks: 0x274040 (the function's first instruction) and 0x27440C (its last before the return).
    case 0x274040u:
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_FREEZE_BLUR") != nullptr; // debug: the game's draws
        s_freeze.beginWord = 0u;
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0 || s_run.open)
            return true;
        s_freeze.fix = GPR_U32(ctx, 5) & 0xFFu;
        s_freeze.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_freeze.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x27440Cu:
        if (s_freeze.beginWord != 0u)
        {
            // The packets as they are known: their size, the first draw's target and texture, the last one's target
            // and blend.
            const uint32_t p = s_freeze.packet, size = gpWord(rdram, ctx, runtime, -0x7B88) - p;
            const bool known = size == 0x370u && READ64(p + 0x20u) == 0xFF000000000400E0ull && READ64(p + 0x30u) == 0xE64022A00ull &&
                               READ64(p + 0x2D0u) == 0xFF00000000080150ull && READ64(p + 0x300u) == ((static_cast<uint64_t>(s_freeze.fix) << 32) | 0x64ull);
            resolveBegin(rdram, ctx, runtime, s_freeze.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpFreezeBlur, 1u), 0x150ull | (static_cast<uint64_t>(s_freeze.fix) << 32)});
            else
            {
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] THE TRANSITION'S BLUR: the packets are not the known ones (%x bytes, %llx %llx %llx %llx); drawn as the game's draws\n", size,
                                 static_cast<unsigned long long>(READ64(p + 0x20u)), static_cast<unsigned long long>(READ64(p + 0x30u)),
                                 static_cast<unsigned long long>(READ64(p + 0x2D0u)), static_cast<unsigned long long>(READ64(p + 0x300u)));
                s_said = true;
            }
            s_freeze.beginWord = 0u;
        }
        return true;
    case 0x1E0468u: // the soft focus (FUN_001e0450): the save of the alpha follows
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_FOCUS") != nullptr; // debug: the game's draws
        s_focus.beginWord = 0u;
        s_focus.saveBegin = 0u;
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0 || s_run.open)
            return true;
        s_focus.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_focus.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x1E0480u: // the soft focus: the save is in the chain; the library's run from the depth follows
        if (s_focus.beginWord != 0u)
        {
            const uint32_t size = gpWord(rdram, ctx, runtime, -0x7B88) - s_focus.packet;
            if (size == kFocusSaveBytes)
            {
                // (Its begin marker is decided with the rest; the operation's word is where emitMarker puts it.)
                s_focus.saveBegin = s_focus.beginWord;
                s_focus.saveWord = gpWord(rdram, ctx, runtime, -0x7B88) + 48u;
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpFocusSave, 1u), 0xE0ull});
            }
            else
            {
                resolveBegin(rdram, ctx, runtime, s_focus.beginWord, false);
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] THE SOFT FOCUS: the save is not the known one (%x bytes); drawn as the game's draws\n", size);
                s_said = true;
            }
            s_focus.beginWord = 0u;
        }
        return true;
    case 0x1E048Cu: // the soft focus: the library is begun; the blur's packets and the alpha's way back follow
        s_focus.beginWord = 0u;
        if (s_focus.saveBegin == 0u)
            return true;
        if (s_run.open) // (the library's begin around it: other code's bracket, withdrawn)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_focus.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_focus.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    case 0x1E04CCu: // the soft focus: its packets are in the chain (the delay slot of its call of FUN_0014aa20)
        if (s_focus.beginWord != 0u)
        {
            // The packets as they are known: their size, the frame (page 0xE0) as the first draw's texture and as
            // the target of the draw up.
            const uint32_t p = s_focus.packet, size = gpWord(rdram, ctx, runtime, -0x7B88) - p;
            const bool known = size == kFocusBytes && READ64(p + 0x70u) == 0xE64021C00ull && READ64(p + 0x60u) == 0xFF00000000040150ull &&
                               READ64(p + 0x190u + 0x130u + 0x20u) == 0xFF000000000800E0ull;
            resolveBegin(rdram, ctx, runtime, s_focus.beginWord, known);
            resolveBegin(rdram, ctx, runtime, s_focus.saveBegin, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpFocus, 1u), 0xE0ull});
            else
            {
                WRITE64(s_focus.saveWord, 0xE0ull | (1ull << 32));
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] THE SOFT FOCUS: the packets are not the known ones (%x bytes, %llx %llx %llx); drawn as the game's draws\n", size,
                                 static_cast<unsigned long long>(READ64(p + 0x70u)), static_cast<unsigned long long>(READ64(p + 0x60u)),
                                 static_cast<unsigned long long>(READ64(p + 0x190u + 0x130u + 0x20u)));
                s_said = true;
            }
            s_focus.beginWord = 0u;
            s_focus.saveBegin = 0u;
        }
        return true;
    case 0x2246E4u: // FUN_002245b0 (the field's mist), the delay slot of its call of FUN_00224cd0: the fill of the work buffer's R follows
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_MIST") != nullptr; // debug: the game's draws
        s_mist = Mist{};
        const uint32_t obj = GPR_U32(ctx, 16);
        // debug PS2X_FX_MIST_TEST_NO_CLOUDS=1: the game's clouds switched off in the area's mist (changes the game: only
        // to try the mist without them, which is drawn another way).
        static const bool s_noClouds = std::getenv("PS2X_FX_MIST_TEST_NO_CLOUDS") != nullptr;
        if (s_noClouds)
            WRITE8(obj + 0x46u, 0u);
        // (With a light FUN_00224cd0 draws its glow over the fill: all of it stays the game's draws.)
        if (READ32(obj + 0x60u) != 0u)
        {
            static bool s_said = false;
            if (!s_said)
                std::fprintf(stderr, "[gsfx] the mist with a light: drawn as the game's draws\n");
            s_said = true;
            return true;
        }
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0)
            return true;
        if (s_run.open) // (the library's begin around it: other code's bracket, withdrawn)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_mist.level = READ8(obj + 0x45u);
        s_mist.clouds = READ8(obj + 0x46u) != 0u;
        s_mist.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_mist.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        s_mist.stage = 1;
        return true;
    }
    case 0x2254D0u: // FUN_00225460 (the mist's clouds), the delay slot of its first call: the clear of the work buffer's G follows
    case 0x225A00u: // FUN_00225460: the clouds are drawn and looked up into the alpha; the sprite that raises R follows
        if (s_mist.stage == (address == 0x2254D0u ? 2 : 4))
        {
            s_mist.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
            emitMarker(rdram, ctx, runtime, {kBeginWord});
            s_mist.packet = gpWord(rdram, ctx, runtime, -0x7B88);
            ++s_mist.stage;
        }
        return true;
    case 0x225580u: // FUN_00225460: the clear is written (the delay slot of its call of FUN_00225dc0)
    case 0x225B84u: // FUN_00225460's last instruction: the raise is written
        if (s_mist.stage == (address == 0x225580u ? 3 : 5))
        {
            const uint32_t p = s_mist.packet;
            const bool clear = address == 0x225580u;
            // The packets as they are known: the work buffer's G (R) as the target, ALPHA 0x44 with alpha 0x80
            // (0x59), the game's sprite over the whole buffer.
            const bool known = clear ? gpWord(rdram, ctx, runtime, -0x7B88) == p + 0x190u && READ64(p + 0x20u) == 0xFFFF00FF00080150ull &&
                                           READ64(p + 0xA0u) == 0x31001ull && READ64(p + 0x120u) == 0x44ull && READ64(p + 0x160u) == 0x80000000ull &&
                                           READ64(p + 0x170u) == 0x003EB1D03000000Bull
                                     : gpWord(rdram, ctx, runtime, -0x7B88) == p + 0xF0u && READ64(p + 0x20u) == 0xFFFFFF0000080150ull &&
                                           READ64(p + 0xA0u) == 0x31001ull && READ64(p + 0xB0u) == 0x59ull && READ64(p + 0xD0u) == 0x003EB1D03000000Bull;
            resolveBegin(rdram, ctx, runtime, s_mist.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpMist, 1u), clear ? 1ull : 2ull});
            else
            {
                static bool s_said = false;
                if (!s_said)
                    std::fprintf(stderr, "[gsfx] the mist: the %s's packets are not the known ones; drawn as the game's draws\n", clear ? "clear" : "raise");
                s_said = true;
            }
            s_mist.stage = known ? s_mist.stage + 1 : 0;
        }
        return true;
    case 0x224710u: // FUN_002245b0: its last part (FUN_00225b90) has returned
        s_mist.stage = 0;
        return true;
    case 0x1493DCu: // FUN_001493b0 (the frame's tint): the library is begun; its packet follows
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_TINT") != nullptr; // debug: the game's draws
        s_tint.beginWord = 0u;
        if (!enabled() || s_off || s_copy.open || s_shadow.stage != 0)
            return true;
        // (The library's begin around it, FUN_0014a960: other code's bracket, withdrawn.)
        if (s_run.open)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_tint.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_tint.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x1495E8u: // FUN_001493b0: its packet is in the chain (the delay slot of its call of FUN_0014aa20)
        if (s_tint.beginWord != 0u)
        {
            // The packet as it is known: 0x290 bytes, the frame as target and texture, Cs * FIX, eight strips of
            // 64 x 448 whose texel is the pixel's own (U, V = X, Y + 0.5).
            const uint32_t p = s_tint.packet;
            bool known = gpWord(rdram, ctx, runtime, -0x7B88) == p + 0x290u && READ64(p + 0x20u) == 0xFF000000000800E0ull && READ64(p + 0x30u) == 0x664021C00ull &&
                         READ64(p + 0x40u) == 0x80000000A8ull && READ64(p + 0x60u) == 0x6FC007FC00Aull && (READ64(p + 0x70u) >> 24) == 0ull;
            for (uint32_t k = 0; known && k < 8u; ++k)
            {
                const uint32_t v = p + 0x80u + k * 0x40u;
                known = READ64(v) == (0x80008ull + k * 0x400u) && READ64(v + 0x10u) == (0x72007000ull + k * 0x400u) &&
                        READ64(v + 0x20u) == (0x1C080008ull + (k + 1u) * 0x400u) && READ64(v + 0x30u) == (0x8E007000ull + (k + 1u) * 0x400u);
            }
            resolveBegin(rdram, ctx, runtime, s_tint.beginWord, known);
            if (known)
                emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpTint, 1u), (READ64(p + 0x70u) & 0xFFFFFFull) | (0xE0ull << 32)});
            s_tint.beginWord = 0u;
        }
        return true;
    case 0x2780F0u: // FUN_002780f0 (the end of the shadows), after its first instruction
        if (s_shadowEndNative && s_shadow.stage == 0 && !s_copy.open && READ8(GPR_U32(ctx, 28) - 0x777Cu) == 0u)
        {
            s_shadow.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
            emitMarker(rdram, ctx, runtime, {kBeginWord});
            s_shadowEndPacket = gpWord(rdram, ctx, runtime, -0x7B88);
            s_shadow.stage = 4; // (the library's begin and end inside write no markers)
        }
        else if (s_shadowEndNative)
            std::fprintf(stderr, "[gsfx] shadow: the end is not the one the list's end promised; the shadows are lost in this picture\n");
        s_shadowEndNative = false;
        return true;
    case 0x2783E4u: // FUN_002780f0: its packets are written
        if (s_shadow.stage == 4)
        {
            // FUN_00277bb0's packet: the frame of triangles around the bounds; outer corners (x0, y0) and (x1, y1),
            // inner corners (x0 + w, y0 + top) and (x1 - w, y1 - bottom).
            const uint32_t p = s_shadowEndPacket;
            const bool known = READ64(p) == 0x10000021ull && READ64(p + 8u * 0x0Bu) == 0xDull && READ64(p + 8u * 0x1Bu) == 5ull;
            const uint64_t o0 = READ64(p + 8u * 0x0Au), i0 = READ64(p + 8u * 0x0Eu), o1 = READ64(p + 8u * 0x1Au), i1 = READ64(p + 8u * 0x1Eu);
            auto x = [](uint64_t v) { return static_cast<int32_t>(v & 0xFFFFu); };
            auto y = [](uint64_t v) { return static_cast<int32_t>((v >> 16) & 0xFFFFu); };
            const int32_t w = x(i0) - x(o0), top = y(i0) - y(o0), bottom = y(o1) - y(i1);
            const bool valid = known && x(o1) >= x(o0) && y(o1) >= y(o0) && w >= 0 && top >= 0 && bottom >= 0;
            resolveBegin(rdram, ctx, runtime, s_shadow.beginWord, valid);
            if (valid)
                emitMarker(rdram, ctx, runtime,
                           {opHeader(ps2x::nativefx::kOpShadowEnd, 3u),
                            static_cast<uint64_t>(x(o0)) | (static_cast<uint64_t>(y(o0)) << 16) | (static_cast<uint64_t>(x(o1)) << 32) |
                                (static_cast<uint64_t>(y(o1)) << 48),
                            static_cast<uint64_t>(w) | (static_cast<uint64_t>(top) << 16) | (static_cast<uint64_t>(bottom) << 32),
                            static_cast<uint64_t>(READ32(0x3DB468u)) | (0x80ull << 32)});
            else
                std::fprintf(stderr, "[gsfx] shadow: the end's packet is not the known one; drawn as the game's draws without the colour buffer's alpha\n");
            s_shadow.beginWord = 0u;
            s_shadow.stage = 0;
        }
        return true;
    case 0x24021Cu: // FUN_00240180: FUN_002761b0 has returned (shadows off: no strip)
        if (s_shadow.stage == 2)
        {
            resolveBegin(rdram, ctx, runtime, s_shadow.beginWord, true);
            emitMarker(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpShadowSave, 1u), s_shadow.rect});
            s_shadow.stage = 0;
        }
        return true;
    case 0x1486C4u: // FUN_001486c0 / FUN_00148730 (all pages), FUN_001487a0 (a rectangle): after the first instruction
    case 0x148734u:
    case 0x1487A4u:
    {
        if (!enabled() || s_shadow.stage != 0)
            return true;
        // A battle figure's depth save (FUN_00240180 calls FUN_001487a0 first): one operation with the two draws
        // after it; the copy's own markers are left out.
        if (address == 0x1487A4u && GPR_U32(ctx, 31) == 0x2401FCu && shadowOn() && !s_copy.open && s_shadowList)
        {
            s_shadow.rect = pageRect(rdram, ctx, runtime, GPR_U32(ctx, 7));
            if (s_shadow.rect != 0u)
            {
                if (s_run.open)
                {
                    resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
                    s_run.open = false;
                }
                s_shadow.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
                emitMarker(rdram, ctx, runtime, {kBeginWord});
                s_shadow.stage = 2;
                return true;
            }
        }
        s_copy = DepthCopy{};
        s_copy.open = true;
        s_copy.srcKind = GPR_U32(ctx, 4);
        s_copy.dstKind = GPR_U32(ctx, 5);
        s_copy.fbmsk = GPR_U32(ctx, 6);
        // The battle shadows' two copies of the whole depth buffer, around the figures.
        if (shadowOn() && s_copy.fbmsk == 0u)
        {
            const uint32_t ra = GPR_U32(ctx, 31);
            if (address == 0x148734u && ra == 0x23FD60u && s_copy.srcKind == 3u && s_copy.dstKind == 4u)
            {
                s_copy.list = 1;
                s_shadowList = false;
            }
            else if (address == 0x1486C4u && ra == 0x23FDF8u && s_copy.srcKind == 4u && s_copy.dstKind == 3u && s_shadowList)
                s_copy.list = 2;
        }
        if (address == 0x1487A4u)
        {
            s_copy.columns = true;
            // FUN_001483b0 on the rectangle (four floats at a3).
            const uint32_t r = GPR_U32(ctx, 7);
            uint32_t v[4];
            for (int i = 0; i < 4; ++i)
            {
                const uint32_t bits = READ32(r + 4u * static_cast<uint32_t>(i));
                float f;
                std::memcpy(&f, &bits, 4);
                v[i] = !(f >= 0.0f) ? 0u : f < 2147483648.0f ? static_cast<uint32_t>(f) : (static_cast<uint32_t>(f - 2147483648.0f) | 0x80000000u);
            }
            s_copy.x0 = v[0] >> 6;
            s_copy.y0 = v[1] >> 5;
            s_copy.x1 = (v[2] + 0x3Fu) >> 6;
            s_copy.y1 = (v[3] + 0x1Fu) >> 5;
        }
        s_copy.next = s_copy.x0 + s_copy.y0 * 8u;
        if (kindPage(s_copy.srcKind) == 0xFFFFFFFFu || kindPage(s_copy.dstKind) == 0xFFFFFFFFu || s_copy.x1 > 8u || s_copy.y1 > 14u)
            s_copy.valid = false;
        if (s_copy.list != 0)
        {
            s_copy.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
            emitMarker(rdram, ctx, runtime, {kBeginWord});
        }
        else
            emitMarker(rdram, ctx, runtime, {(kMagic << 48) | (3ull << 40)});
        s_copy.chainStart = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    }
    case 0x14F7B4u: // FUN_0014f7b0, after its first instruction: one page of the copy
        if (s_copy.open)
        {
            if (GPR_U32(ctx, 4) != s_copy.srcKind || GPR_U32(ctx, 5) != s_copy.dstKind || GPR_U32(ctx, 6) != s_copy.fbmsk ||
                GPR_U32(ctx, 7) != s_copy.next)
                s_copy.valid = false;
            s_copy.next = nextPage(s_copy, GPR_U32(ctx, 7));
            ++s_copy.calls;
        }
        return true;
    case 0x14870Cu: // the loops' ends (after ld ra)
    case 0x14877Cu:
    case 0x148868u:
    {
        if (!s_copy.open)
            return true;
        s_copy.open = false;
        // Every page once, and nothing but the copies' packets in the chain: per call the library's begin and end
        // (32 bytes each) and FUN_0014f7b0's two blocks (240 bytes).
        const uint32_t pages = s_copy.x1 > s_copy.x0 && s_copy.y1 > s_copy.y0 ? (s_copy.x1 - s_copy.x0) * (s_copy.y1 - s_copy.y0) : 0u;
        const uint32_t ptr = gpWord(rdram, ctx, runtime, -0x7B88);
        const bool valid = s_copy.valid && pages != 0u && s_copy.calls == pages && ptr - s_copy.chainStart == pages * 304u;
        static const bool s_log = std::getenv("PS2X_GSFX_LOG") != nullptr;
        if (s_log)
            std::fprintf(stderr, "[gsfx] depth copy %u->%u fbmsk=%08x pages %u,%u-%u,%u calls=%u bytes=%u valid=%d\n", s_copy.srcKind, s_copy.dstKind,
                         s_copy.fbmsk, s_copy.x0, s_copy.y0, s_copy.x1, s_copy.y1, s_copy.calls, ptr - s_copy.chainStart, valid ? 1 : 0);
        if (s_copy.list != 0 && valid)
        {
            resolveBegin(rdram, ctx, runtime, s_copy.beginWord, true);
            emitMarker(rdram, ctx, runtime,
                       {opHeader(s_copy.list == 1 ? ps2x::nativefx::kOpShadowListBegin : ps2x::nativefx::kOpShadowListEnd, 1u),
                        s_copy.list == 2 && shadowEndNative(rdram, ctx, runtime) ? 1ull : 0ull});
            s_shadowList = s_copy.list == 1;
            return true;
        }
        if (s_copy.list == 2) // (cannot happen: the same loop as every picture's)
        {
            std::fprintf(stderr, "[gsfx] shadow: the copy after the last figure is not the known one; the figures' depth is lost\n");
            s_shadowList = false;
        }
        emitMarker(rdram, ctx, runtime,
                   {(kMagic << 48) | (4ull << 40) | (2ull << 32) | (valid ? 1u : 0u),
                    static_cast<uint64_t>(kindPage(s_copy.srcKind) & 0xFFFFu) | (static_cast<uint64_t>(kindPage(s_copy.dstKind) & 0xFFFFu) << 16) |
                        (static_cast<uint64_t>(s_copy.fbmsk) << 32),
                    static_cast<uint64_t>(s_copy.x0) | (static_cast<uint64_t>(s_copy.y0) << 8) | (static_cast<uint64_t>(s_copy.x1) << 16) |
                        (static_cast<uint64_t>(s_copy.y1) << 24)});
        return true;
    }
    case 0x1E4ED0u: // the star effect (FUN_001e4a10): its CLUTs are loaded, the bright-pass loop starts
    {
        if (!enabled() || s_copy.open)
            return true;
        // (The function's own begin: its run is the function's packets, never the library's operations.)
        if (s_run.open)
        {
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
            s_run.open = false;
        }
        s_star.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitMarker(rdram, ctx, runtime, {kBeginWord});
        s_star.chainStart = gpWord(rdram, ctx, runtime, -0x7B88);
        s_star.open = true;
        return true;
    }
    case 0x1E5388u: // the loop is done: 28 pages of 0x280 bytes of packets each
    {
        if (!s_star.open)
            return true;
        s_star.open = false;
        const bool valid = gpWord(rdram, ctx, runtime, -0x7B88) - s_star.chainStart == 28u * 0x280u;
        if (s_log)
            std::fprintf(stderr, "[gsfx] star bright-pass bytes=%u valid=%d\n", gpWord(rdram, ctx, runtime, -0x7B88) - s_star.chainStart, valid ? 1 : 0);
        resolveBegin(rdram, ctx, runtime, s_star.beginWord, valid);
        if (valid) // the buffer at page 0x70, FBW 4, 4 x 7 pages; the library's work page (its CLUTs below it)
        {
            const uint32_t before = gpWord(rdram, ctx, runtime, -0x7B88);
            emitInline(rdram, ctx, runtime,
                           {opHeader(ps2x::nativefx::kOpStarBright, 1u),
                            0x70ull | (4ull << 16) | (4ull << 24) | (7ull << 32) |
                                (static_cast<uint64_t>(gpWord(rdram, ctx, runtime, -0x7A88) & 0xFFFFu) << 40)});
            // The code after the loop writes its first tag through a3, the chain pointer the loop's last
            // instruction stored (0x1e537c); the rest it takes from the global. Both must move past the marker.
            if (GPR_U32(ctx, 7) == before)
                SET_GPR_S32(ctx, 7, static_cast<int32_t>(gpWord(rdram, ctx, runtime, -0x7B88)));
            else
                std::fprintf(stderr, "[gsfx] star effect: a3 is not the chain pointer after the loop\n");
        }
        return true;
    }
    case 0x1E62B0u: // the star effect: the first instruction of the grey's block (strength over 0.9); $a3 is the chain pointer
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_STAR_NORM") != nullptr; // debug: the game's sprites, no marker
        s_starGrey = StarGrey{};
        if (!enabled() || s_off || s_copy.open || s_run.open || GPR_U32(ctx, 7) != gpWord(rdram, ctx, runtime, -0x7B88))
            return true;
        // (A plain begin: the sprites are queued, and drawn if the renderer's chain is not on its own image.)
        s_starGrey.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitInline(rdram, ctx, runtime, {kBeginWord});
        s_starGrey.packet = gpWord(rdram, ctx, runtime, -0x7B88);
        SET_GPR_S32(ctx, 7, static_cast<int32_t>(s_starGrey.packet));
        return true;
    }
    case 0x1E554Cu: // the star effect: before its call of the maximum; $t0 is the chain pointer
        if (s_starGrey.beginWord != 0u)
        {
            // The packet as it is known: four strips over the buffer at page 0x70, Cs + Cd of a grey.
            const uint32_t p = s_starGrey.packet, ptr = gpWord(rdram, ctx, runtime, -0x7B88);
            const uint64_t grey = READ64(p + 0x40u);
            const bool known = GPR_U32(ctx, 8) == ptr && ptr - p == 0xD0u && READ64(p + 0x10u) == 0x10A340000000800Bull &&
                               READ64(p + 0x20u) == 0xFF00000000040070ull && READ64(p + 0x30u) == 0x8000000068ull && (grey & 0xFFull) * 0x010101ull == grey &&
                               READ64(p + 0x50u) == 0x72007000ull && READ64(p + 0xC0u) == 0x80008000ull;
            if (!known)
                resolveBegin(rdram, ctx, runtime, s_starGrey.beginWord, false);
            else if (GPR_U32(ctx, 8) == ptr)
            {
                emitInline(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpStarGrey, 1u), grey & 0xFFull});
                SET_GPR_S32(ctx, 8, static_cast<int32_t>(gpWord(rdram, ctx, runtime, -0x7B88)));
            }
            s_starGrey = StarGrey{};
        }
        return true;
    case 0x1E5B0Cu: // the star effect: the streak packet starts at the chain pointer
    {
        static const bool s_off = std::getenv("PS2X_FX_NO_STREAKS") != nullptr; // debug: the game's sprites
        static const bool s_normOff = std::getenv("PS2X_FX_NO_STAR_NORM") != nullptr; // debug: the game's sprites, no marker
        s_streaks.open = false;
        if (!enabled() || s_copy.open || s_off)
            return true;
        // The function's second library begin brackets its own packets: the buffer's maximum through a table into
        // its alpha, the dim and the normalisation, the black edges (kOpStarNorm; the begin stays a plain one, so
        // the sprites are queued, and drawn if the renderer's chain is not on its own image).
        if (s_run.open)
        {
            const uint32_t p = s_run.chainEnd, ptr = gpWord(rdram, ctx, runtime, -0x7B88);
            const uint64_t fix = READ64(p + 0x1A0u), grey = READ64(p + 0x250u);
            const bool known = !s_normOff && ptr - p == 0x3B0u && READ64(p + 0x10u) == 0x1000000000000003ull && READ64(p + 0x20u) == 0x2007EC0D9D353800ull &&
                               READ64(p + 0x30u) == 0x00FFFFFF000A01C1ull && READ64(p + 0x50u) == 0x003F98E030000086ull &&
                               READ64(p + 0x70u) == 0x108B40000000800Cull && READ64(p + 0x80u) == 0x00FFFFFF00040070ull && READ64(p + 0x90u) == 0xD98007820ull &&
                               READ64(p + 0xB0u) == 0x80008ull && READ64(p + 0xC0u) == 0x72007000ull && READ64(p + 0x130u) == 0x80008000ull &&
                               READ64(p + 0x160u) == 0x10A3400000008017ull && READ64(p + 0x170u) == 0xFF00000000040070ull &&
                               (fix & 0xFFFFFFFFull) == 0x62ull && (fix >> 32) <= 0xFFull && READ64(p + 0x1B0u) == 0x80808080ull &&
                               READ64(p + 0x1C0u) == 0x72007000ull && READ64(p + 0x230u) == 0x80008000ull && READ64(p + 0x240u) == 0x8000000052ull &&
                               (grey >> 24) == 0x80ull && (grey & 0xFFull) * 0x010101ull == (grey & 0xFFFFFFull) && READ64(p + 0x260u) == 0x72007000ull &&
                               READ64(p + 0x2D0u) == 0x80008000ull && READ64(p + 0x2F0u) == 0x108340000000800Bull && READ64(p + 0x300u) == 0ull &&
                               READ64(p + 0x310u) == 0x80007FC0ull && READ64(p + 0x320u) == 0x72008000ull && READ64(p + 0x330u) == 0x7FC07000ull &&
                               READ64(p + 0x3A0u) == 0x80008000ull;
            if (known)
                emitInline(rdram, ctx, runtime, {opHeader(ps2x::nativefx::kOpStarNorm, 1u), (fix >> 32) | ((grey & 0xFFull) << 8) | (0x3F60ull << 16)});
            else
            {
                resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
                static bool s_said = false;
                if (!s_said && !s_normOff)
                    std::fprintf(stderr, "[gsfx] the star effect's normalisation: the packets are not the known ones (%x bytes); drawn as the game's draws\n", ptr - p);
                s_said = true;
            }
            s_run.open = false;
        }
        s_streaks.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u;
        emitInline(rdram, ctx, runtime, {kBeginWord});
        s_streaks.chainStart = gpWord(rdram, ctx, runtime, -0x7B88);
        s_streaks.open = true;
        return true;
    }
    case 0x1E6064u: // the six directions are written: one packet of 1 + 0x8e4 quadwords
    {
        if (!s_streaks.open)
            return true;
        s_streaks.open = false;
        using namespace ps2x::nativefx;
        const uint32_t start = s_streaks.chainStart, end = gpWord(rdram, ctx, runtime, -0x7B88);
        // The packet's layout (quadwords: data, register): tag, GIF tag, TEX1; per direction SCISSOR, CLAMP, four
        // passes of FRAME, TEX0 and five layers of RGBAQ, ALPHA and four sprites (UV, XYZ, UV, XYZ), then the
        // nine registers that add the result over the frame.
        const uint32_t kTap = 2u + 4u * 4u, kPass = 2u + kStreakTaps * kTap, kDir = 2u + kStreakPasses * kPass + 9u;
        bool valid = end - start == (3u + kStreakDirs * kDir) * 16u;
        auto data = [&](uint32_t q) { return READ64(start + q * 16u); };
        auto reg = [&](uint32_t q) { return READ32(start + q * 16u + 8u) & 0xFFu; };
        static const uint32_t kFrame[4] = {0x0004008Cu, 0x000400A8u, 0x0004008Cu, 0x000400A8u}, kTbp[4] = {0xE00u, 0x1180u, 0x1500u, 0x1180u};
        std::vector<uint64_t> words;
        words.reserve(2u + kStreakDirs * kStreakPasses * kStreakTaps);
        words.push_back(opHeader(kOpStarStreaks, 1u + kStreakDirs * kStreakPasses * kStreakTaps));
        words.push_back(0x70ull | (0x8Cull << 16) | (0xA8ull << 32) | (0xE0ull << 48));
        for (uint32_t d = 0; valid && d < kStreakDirs; ++d)
        {
            const uint32_t dq = 3u + d * kDir;
            for (uint32_t p = 0; valid && p < kStreakPasses; ++p)
            {
                const uint32_t pq = dq + 2u + p * kPass;
                valid = reg(pq) == 0x4Cu && static_cast<uint32_t>(data(pq)) == kFrame[p] && reg(pq + 1u) == 0x06u && (data(pq + 1u) & 0x3FFFu) == kTbp[p];
                for (uint32_t t = 0; valid && t < kStreakTaps; ++t)
                {
                    const uint32_t tq = pq + 2u + t * kTap;
                    const uint64_t rgba = data(tq), alpha = data(tq + 1u), xyz = data(tq + 3u);
                    const int32_t ox = static_cast<int32_t>(xyz & 0xFFFFu) - 0x7000, oy = static_cast<int32_t>((xyz >> 16) & 0xFFFFu) - 0x7200;
                    // The first layer of the first two passes replaces what the buffer held (D = 0), from no shift:
                    // the buffer starts from nothing.
                    const bool first = p < 2u && t == 0u;
                    valid = reg(tq) == 0x01u && reg(tq + 1u) == 0x42u && reg(tq + 2u) == 0x03u && reg(tq + 3u) == 0x0Du &&
                            (alpha & 0xFFu) == (first ? 0xA8u : 0x68u) && (!first || (ox == 0 && oy == 0)) && ox >= -32768 && ox < 32768 && oy >= -32768 &&
                            oy < 32768;
                    words.push_back((static_cast<uint64_t>(ox) & 0xFFFFu) | ((static_cast<uint64_t>(oy) & 0xFFFFu) << 16) | ((rgba & 0xFFFFFFu) << 32) |
                                    (((alpha >> 32) & 0xFFu) << 56));
                }
            }
            const uint32_t cq = dq + 2u + kStreakPasses * kPass;
            valid = valid && reg(cq) == 0x42u && data(cq) == 0x8000000068ull && reg(cq + 1u) == 0x4Cu && static_cast<uint32_t>(data(cq + 1u)) == 0x000800E0u &&
                    reg(cq + 2u) == 0x06u && (data(cq + 2u) & 0x3FFFu) == 0x1500u && data(cq + 6u) == 0x71F86FF8ull && data(cq + 8u) == 0x8DF88FF8ull;
        }
        if (s_log)
            std::fprintf(stderr, "[gsfx] star streaks bytes=%u valid=%d\n", end - start, valid ? 1 : 0);
        resolveBegin(rdram, ctx, runtime, s_streaks.beginWord, valid);
        if (valid)
        {
            emitInline(rdram, ctx, runtime, words);
            // The code after the loop writes its last tag through a3, the chain pointer it stored at 0x1e6060.
            if (GPR_U32(ctx, 7) == end)
                SET_GPR_S32(ctx, 7, static_cast<int32_t>(gpWord(rdram, ctx, runtime, -0x7B88)));
            else
                std::fprintf(stderr, "[gsfx] star streaks: a3 is not the chain pointer after the loop\n");
        }
        return true;
    }
    case 0x14FAD4u: // FUN_0014fad0(tbp, w, h), after its first instruction
        s_max = BufferMax{enabled() && !s_copy.open, GPR_U32(ctx, 4), GPR_U32(ctx, 5), GPR_U32(ctx, 6)};
        return true;
    case 0x14A964u: // FUN_0014a960 (library begin), after its first instruction
        if (!enabled() || s_copy.open || s_shadow.stage != 0)
            return true;
        if (s_mist.stage == 1)
            mistFillWritten(rdram, ctx, runtime);
        // A begin inside a run: the outer one is other game code's bracket around its own packets (it has no end
        // of its own), so its draws are drawn as they come.
        if (s_run.open)
            resolveBegin(rdram, ctx, runtime, s_run.beginWord, false);
        s_run = LibraryRun{};
        s_run.open = true;
        s_run.bufferMax = s_max.armed && GPR_U32(ctx, 31) == 0x14FB04u;
        s_max.armed = false;
        s_run.src = gpWord(rdram, ctx, runtime, -0x7A90);
        s_run.dst = gpWord(rdram, ctx, runtime, -0x7A8C);
        s_run.work = gpWord(rdram, ctx, runtime, -0x7A88);
        s_run.workBlock = gpWord(rdram, ctx, runtime, -0x7A84);
        s_run.beginWord = gpWord(rdram, ctx, runtime, -0x7B88) + 32u; // (emitMarker: tag, VIF words, GIF tag, then the words)
        emitMarker(rdram, ctx, runtime, {(kMagic << 48) | (1ull << 40)});
        {
            // The library's operations taken over (legendiaFxTakeHook): skipped in a run from a known place.
            static const bool s_noSkip = std::getenv("PS2X_FX_TAKE_CHECK") != nullptr;
            s_take.skipped.clear();
            s_take.cost.clear();
            s_take.index = 0;
            s_take.beginRa = GPR_U32(ctx, 31);
            s_take.site = 0xFFFFFFFFu; // (found at the run's first operation)
            s_take.skip = false;
            s_take.maySkip = takeOn() && !s_noSkip && !s_run.bufferMax;
        }
        return true;
    case 0x14AA18u: // FUN_0014a960's last instruction (delay slot): its packet is in the chain
        if (s_run.open)
            s_run.chainEnd = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    case 0x14ACA4u: // operations, after their first instruction (arguments still in a0-t0)
    case 0x14AE94u:
    case 0x14B094u:
    case 0x14B294u:
    case 0x14B464u:
    case 0x14B854u:
    case 0x14BC44u:
    case 0x14BE34u:
        record(address - 4u, rdram, ctx, runtime);
        return true;
    case 0x14AE84u: // their last instructions (delay slots): where the next packet must start
    case 0x14B088u:
    case 0x14B288u:
    case 0x14B450u:
    case 0x14B848u:
    case 0x14BC34u:
    case 0x14BE20u:
    case 0x14C024u:
        if (s_run.open)
            s_run.chainEnd = gpWord(rdram, ctx, runtime, -0x7B88);
        return true;
    case 0x14AA20u + 4u: // FUN_0014aa20 (library end), after its first instruction
    {
        if (!s_run.open || s_copy.open || s_shadow.stage != 0)
            return true;
        static const bool s_takeReplay = std::getenv("PS2X_FX_TAKE_REPLAY") != nullptr;
        // (debug, =2: a packet without meaning is written first, so that the operations must go in before it)
        static const bool s_takeReplayAfter = s_takeReplay && std::atoi(std::getenv("PS2X_FX_TAKE_REPLAY")) == 2;
        if (s_take.skip && s_takeReplayAfter && !s_take.skipped.empty())
            emitMarker(rdram, ctx, runtime, {(kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kWithdrawn) << 40) | 0x7E57u});
        if (s_take.skip && (!s_run.valid || !s_run.current.empty() || gpWord(rdram, ctx, runtime, -0x7B88) != s_run.chainEnd || s_takeReplay))
        {
            materialise(rdram, ctx, runtime); // (not a run the renderer can draw: its operations written after all)
            s_take.skip = false;
            if (!s_takeReplay)
                s_sites[s_take.site].known = false;
        }
        const uint32_t ptr = gpWord(rdram, ctx, runtime, -0x7B88);
        if (s_run.bufferMax)
        {
            // FUN_0014fad0's packets: 12 quadwords per page and 147 around them, from the library begin's packet on.
            const uint32_t cols = s_max.w >> 6, rows = s_max.h >> 5, pages = cols * rows;
            const bool valid = (s_max.tbp & 31u) == 0u && (s_max.w & 63u) == 0u && (s_max.h & 31u) == 0u && cols >= 1u && cols <= 8u &&
                               rows >= 1u && pages <= 112u && ptr - s_run.chainEnd == (pages * 12u + 147u) * 16u;
            if (s_log)
                std::fprintf(stderr, "[gsfx] buffer maximum tbp=%x %ux%u bytes=%u valid=%d\n", s_max.tbp, s_max.w, s_max.h, ptr - s_run.chainEnd, valid ? 1 : 0);
            if (valid)
            {
                resolveBegin(rdram, ctx, runtime, s_run.beginWord, true);
                emitMarker(rdram, ctx, runtime,
                           {opHeader(ps2x::nativefx::kOpBufferMax, 1u),
                            static_cast<uint64_t>(s_max.tbp >> 5) | (static_cast<uint64_t>(cols) << 16) | (static_cast<uint64_t>(cols) << 24) |
                                (static_cast<uint64_t>(rows) << 32) | (0x1C0ull << 40)});
                s_run.open = false;
                return true;
            }
        }
        if (ptr != s_run.chainEnd)
            invalidate("other packets before the end");
        if (!s_run.current.empty())
            invalidate("operations after the last strip");
        if (s_log)
        {
            std::fprintf(stderr, "[gsfx] run src=%x dst=%x work=%x strips=%u (%u-%u) valid=%d why=%s ra=%08x ops:", s_run.src, s_run.dst,
                         s_run.work, s_run.strips, s_run.firstStrip, s_run.lastStrip, s_run.valid ? 1 : 0, s_run.why ? s_run.why : "-",
                         GPR_U32(ctx, 31));
            for (size_t i = 0; i < s_run.all.size() && i < 24; ++i)
                std::fprintf(stderr, " %x(%x,%x,%x,%x,%x)", s_run.all[i].func, s_run.all[i].args[0], s_run.all[i].args[1], s_run.all[i].args[2],
                             s_run.all[i].args[3], s_run.all[i].args[4]);
            std::fprintf(stderr, "%s\n", s_run.all.size() > 24 ? " ..." : "");
        }
        std::vector<uint64_t> words;
        const uint64_t count = s_run.valid ? s_run.first.size() : 0u;
        words.push_back((kMagic << 48) | (2ull << 40) | (count << 32) | (s_run.valid ? 1u : 0u));
        words.push_back(static_cast<uint64_t>(s_run.src) | (static_cast<uint64_t>(s_run.dst) << 16) |
                        (static_cast<uint64_t>(s_run.work) << 32) | (static_cast<uint64_t>(s_run.workBlock >> 5) << 48));
        words.push_back(static_cast<uint64_t>(s_run.firstStrip) | (static_cast<uint64_t>(s_run.lastStrip) << 32));
        for (uint64_t i = 0; i < count; ++i)
        {
            const Op &op = s_run.first[i];
            words.push_back(static_cast<uint64_t>(op.func) | (static_cast<uint64_t>(op.args[0]) << 32));
            words.push_back(static_cast<uint64_t>(op.args[1]) | (static_cast<uint64_t>(op.args[2]) << 32));
            words.push_back(static_cast<uint64_t>(op.args[3]) | (static_cast<uint64_t>(op.args[4]) << 32));
        }
        // The begin marker, still in the chain's memory (the chain is sent at the end of the frame), now that the run
        // is known. A run that is not the library's own (other game code uses its begin and end around its own
        // packets, several times a frame): withdrawn, and the renderer draws the packets as they come instead of
        // recording and replaying them. A run the renderer draws natively (its operations read here with the
        // renderer's own reader): kind 6, and the library's draws (about 2 700 sprites a frame in a battle) are dropped
        // where they arrive, most of them already on the decode thread, instead of being recorded and thrown away.
        // (Were the chain sent already, the begin marker stays as it is: recorded, then replayed or thrown away.)
        bool native = false;
        if (!plainBegin() && READ64(s_run.beginWord) == kBeginWord)
        {
            ps2x::nativefx::Parsed parsed;
            if (!s_run.valid)
                WRITE64(s_run.beginWord, (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kWithdrawn) << 40));
            else if (ps2x::nativefx::parse(words.data(), words.size(), parsed))
            {
                WRITE64(s_run.beginWord, (kMagic << 48) | (static_cast<uint64_t>(ps2x::nativefx::kBeginNative) << 40));
                native = true;
            }
        }
        if (s_take.skip && !native)
        {
            // (Cannot happen while a place is known only by a run that was drawn so: the same operations are read the
            // same way. The begin marker is as it was, so the renderer records the operations written now and replays them.)
            materialise(rdram, ctx, runtime);
            s_sites[s_take.site].known = false;
            s_take.skip = false;
        }
        s_takeStats[s_take.skip ? 2 : 3] += s_run.strips != 0u ? 1u : 0u;
        // A run that was run and is drawn as a PC pass makes its place known: one strip's operations and their costs.
        if (!s_take.skip && native && takeOn() && s_run.strips != 0u && !s_run.first.empty() && s_take.cost.size() == s_run.first.size() * s_run.strips)
        {
            if (s_take.site == 0xFFFFFFFFu)
            {
                s_take.site = static_cast<uint32_t>(s_sites.size());
                s_sites.emplace_back().ra = s_take.beginRa;
            }
            Site &site = s_sites[s_take.site];
            site.ops.clear();
            site.cost.clear();
            site.known = true;
            for (size_t i = 0; i < s_run.first.size(); ++i)
            {
                site.ops.push_back(normalized(s_run.first[i]));
                site.cost.push_back(usualCost(s_take.cost, s_run.first.size(), i));
                site.known = site.known && site.cost.back() != 0u;
            }
        }
        {
            static const bool s_takeLog = std::getenv("PS2X_FX_TAKE_LOG") != nullptr;
            static uint64_t s_runs = 0;
            if (s_takeLog && (++s_runs % 2000u) == 0u)
            {
                std::fprintf(stderr, "[fx take] operations skipped=%llu run=%llu, runs skipped=%llu run=%llu, written after all: runs=%llu operations=%llu; places=%zu\n",
                             static_cast<unsigned long long>(s_takeStats[0]), static_cast<unsigned long long>(s_takeStats[1]), static_cast<unsigned long long>(s_takeStats[2]),
                             static_cast<unsigned long long>(s_takeStats[3]), static_cast<unsigned long long>(s_takeStats[4]), static_cast<unsigned long long>(s_takeStats[5]), s_sites.size());
                std::memset(s_takeStats, 0, sizeof(s_takeStats));
            }
        }
        emitMarker(rdram, ctx, runtime, words);
        s_run.open = false;
        return true;
    }
    default:
        return false;
    }
}
