// [legendia] Part of the PC renderer's state (renderer.h). Native screen effects.
#pragma once

#include "../renderer_deps.h"
#include "../targets/target_state.h"

namespace ps2x::nativefx
{
struct Parsed;
}

namespace ps2x::pc_renderer
{

// ================================================================== native screen effects (docs/plan.md R2)
// The game's effect library (legendia/native_effects.cpp) is bracketed by markers (GS register 0x7F): "library begin",
// then the library's packets, then "library end" with the operations it ran per page. The draws in between are
// queued; at the end the operations run here as one shader pass over the destination buffer (the same per-pixel
// computation, PC-native), or, for a sequence this does not know, the queued draws are replayed as they came.
struct FxGpu // binding 5 (pc_draw.frag, Fx)
{
    int32_t head[4] = {};    // steps (bit 8: the source value is not the pixel's own but the buffer's folded
                             // maximum, palBase[0] x palBase[1] pages: runBufferMax;
                             // bit 9: every sub-pixel takes its GS pixel's value), source kind (0 colour image, 1 depth
                             // image, 2 the copy of the target, 3 VRAM), quadrant swap, output register
    int32_t off[4] = {};     // the destination buffer's offset in its target, the source buffer's in its image
    int32_t src[4] = {};     // VRAM source: TBP (blocks), TBW, table base (0 C32, 2048 Z32); w: depth scale (float)
    int32_t steps[8][4] = {}; // op (1 LUT of the source, 2 LUT of a register, 3 add), dst | src << 4 | byte << 8 |
                              // palette << 12, keep mask (FBMSK), unused
    int32_t palBase[4] = {};    // up to four CLUTs (block addresses; the shader reads them from the GPU VRAM)
    // [legendia] The CLUTs' entries themselves, by index (head[0] bit 11: the shader reads these, not the VRAM).
    // fxDrawPages fills them from the host copy when it holds the CLUTs' pages (the game sends them as transfers);
    // only then is this part sent.
    uint32_t tab[4][256] = {};
};

struct FxSetup
{
    std::shared_ptr<FxGpu> gpu;
    Vulkan::ImageHandle src;
    const Target *srcTarget = nullptr;
    bool readsChecked = false; // fxDrawPages has had carried out what was noted for the pages the pass reads
};

struct FxQueued
{
    int kind = 0; // 0 primitive, 1 CLUT load, 2 TEXFLUSH
    GSPrimitiveBatch batch{};
    GSTex0Reg tex0{};
    GSTexClutReg texclut{};
};

struct FxState
{

    const FxSetup *fxSetup = nullptr;
 // set while Submit draws an effect's sprites
    bool fxOpen = false;
    bool fxDrop = false; // the open run is drawn natively for certain (marker kind 6): its draws are not recorded

    std::vector<uint64_t> fxMarker;
   // the marker being received
    size_t fxExpect = 0;

    std::vector<FxQueued> fxQueue;

    // [legendia] The star effect's streaks: its two work buffers, images of the effect's own (256 x 224, the
    // resolution their content has), not the GS memory the game keeps them in (runStarStreaks).
    Vulkan::ImageHandle streakImage[2];

    // [legendia] The battles' shadows (runShadowList / Begin / Save / Cast). shadowDepth: the second depth image, in
    // the depth target's image coordinates: the depth as it was before the first figure, with every figure's depth
    // saved into it; it is the depth buffer again after the last one (the game keeps it as colour in the buffer at
    // page 0x150). shadowList: between the two. texFoldAlpha: Submit marks the draw's target texture
    // kTexFoldAlphaFlag.
    Vulkan::ImageHandle shadowDepth;
    Vulkan::ImageHandle shadowLayer; // runShadowEnd: the shadows' colour times their mask, 256 x 224
    Vulkan::ImageHandle fieldShadowA, fieldShadowB; // runFieldShadow: the shadows drawn down, and blurred; 256 x 256
    Vulkan::ImageHandle hazeImage, hazeFrame;
    // [legendia] The star effect's chain on images of its own (runStarDown to runStarStreaks; starFlush lays it into
    // the game's buffer when a step has to go on as the game's draws). stage: what the images hold: 1 the first step
    // (starImage[0]), 2 the bright pass (and the grey; [1]), 3 also the maximum (starMax), 4 the normalised buffer
    // ([2]).
    struct Star
    {
        bool own = false;
        int stage = 0;
        uint32_t work = 0;    // the library's work page (its tables below it)
        int32_t table = 0;    // the block address of the table the bright pass ends with
        uint64_t maxWord = 0; // the maximum's operation as it came
    } star;
    Vulkan::ImageHandle starImage[3], starMax, starTables;
    uint32_t starTab[4][256] = {};
    uint64_t starTablesHash = 0;
    // [legendia] The field's mist (runMist, mistRun, mistPass; legendia/native_effects.cpp kOpMist), from its first
    // sprite to its last library run.
    struct Mist
    {
        bool active = false, clouds = false;
        bool fill = false;       // the fill of the work buffer's R is owed (its sprite was dropped)
        bool depth = false;      // no clouds: the density is worked out from the depth where the frame takes it
        bool written = false;    // the density pass wrote the work buffer (R, G = 0, A)
        bool cloudAlpha = false; // the clouds' weight is read from the work buffer's G where it is used
        bool boost = false;      // R is raised by that weight where it is read
        uint32_t level = 0;
        std::vector<uint64_t> densityWords; // the density's run as it came (a library pass after all if the one pass cannot be drawn)
    } mist;
    // Tables 6, 7 and 0x10 (the density from the depth) and 0x11 (the mist's colour and weight by density), and the
    // same as a 256 x 4 image.
    uint32_t mistTab[4][256] = {};
    Vulkan::ImageHandle mistTables;
    uint64_t mistTablesHash = 0;
    // runGlow: the frame drawn down (256 x 224), and two images of 192 x 112 that hold the 128 x 112 buffer at
    // (0, 0) and the 64 x 56 one at (128, 0): a blur step reads one and writes the other.
    Vulkan::ImageHandle glowImage, glowSmall[2];
    // runFocusSave / runFocus: the frame as it was before the soft focus (its alpha is put back from here; the
    // result is drawn into it and copied to the frame), and whether it holds this picture's.
    Vulkan::ImageHandle focusFrame;
    // runFreezeBlur: the second 256 x 224 buffer of the transition's blur (the first is glowImage).
    Vulkan::ImageHandle freezeImage;
    bool focusSaved = false; // runHaze: the small picture (256 x 224), and the frame as it was (its alpha is the test; runTint reads its colour)
    bool shadowList = false;
    GSPrimitiveBatch shadowFill{}; // a figure's alpha fill as the game draws it (runShadowList: the colour buffer's alpha)
    bool shadowFillKnown = false;
    bool texFoldAlpha = false;
};
} // namespace ps2x::pc_renderer
