// [legendia] Part of the PC renderer's state (renderer.h). The per-primitive fast path: the draw state signature and what it covers.
#pragma once

#include <array>

#include "../renderer_deps.h"
#include "../targets/target_state.h"
#include "batch_state.h"

namespace ps2x::pc_renderer
{
struct FastPathState
{


    // The image a draw samples: a target image directly, or the decoded texture (cached).
    // docs/plan.md R5: target images are `scale` times the GS's resolution in each direction (PS2X_PC_SCALE = 1, 2 or 4;
    // legendia.ini resolution). Everything the GS defines (pages, VRAM, rectangles, texels) stays in GS pixels; only
    // the images, the rasterisation and the transfers between them and the VRAM are scaled.
    const uint32_t scale = pcScale();

    // The fast path's cache (Submit) and the epoch every change that affects resolving a primitive advances.
    uint64_t resolveEpoch = 1;

    bool fastValid = false;

    uint64_t fastSig = 0, fastEpoch = 0, fastHash = 0;

    PageSet fastTexPages;

    PageRect fastTexRect, fastColorRect, fastDepthRect;
 // the fast path's resolved texture pages and loaded target pages
    // Submit's marks of written pages (see there): the last rectangle marked per target, valid while gpuMarkEpoch stays.
    uint64_t gpuMarkEpoch = 1, markEpoch = 0, markColorId = 0, markDepthId = 0;

    PageRect markColorRect, markDepthRect;

    DrawState fastDs{};

    // [legendia] Submit's draw state, kept between primitives: on the fast path it already holds fastDs except for the
    // three fields a primitive sets (alphaMsb, stencilDate, push.dest[0]), which are put back instead of copying the
    // whole state (with its reference-counted texture and effect handles: atomic increments and decrements per triangle).
    DrawState submitDs{};

    uint64_t lastSig = 0, sigStateGen = 0;
 // stateSignature of the frontend's state generation sigStateGen
    int sigClutSlot = -2;

    bool sigClut16 = false;

    uint64_t sigClutSnap = 0;
 // [legendia] clutSnapSerial while a CLUT from a target copy is the buffer
    bool submitDsFromFast = false;

    Target *fastColor = nullptr, *fastDepth = nullptr;

    int32_t fastDx = 0, fastDy = 0;

    // [legendia] The resolved states of the draws since the last change (the frame's materials): a scene draws its
    // model blocks with a handful of states in turn (base pass, light pass, the next material), each after a CLUT
    // load and a TEXFLUSH, so the one state the fast path keeps was never the next draw's and some 2 700 draws a
    // frame were resolved from nothing. A state the fast path resolves is kept here too, by its signature, when
    // nothing but the things that advance resolveEpoch (or call dropFast) can change how it resolves: no texture, or
    // an indexed or 16-bit one whose pages no target has drawn on (fastTableOk). A draw onto pages one of them reads
    // empties the table (the marks of written pages, renderer.h noteGpuPages).
    struct FastEntry
    {
        bool valid = false, model = false;
        uint64_t sig = 0, epoch = 0, hash = 0, texKey = 0;
        PageSet texPages;
        PageRect texRect, colorRect, depthRect;
        DrawState ds{};
        Target *color = nullptr, *depth = nullptr;
        int32_t dx = 0, dy = 0;
    };
    static constexpr uint32_t kFastTable = 16u;
    std::array<FastEntry, kFastTable> fastTable{};
    bool fastTableLive = false; // some entry is valid
    PageSet fastTableTex;       // the texture pages of its entries
    bool fastTableOk = false;   // the fast path's own state is one the table may hold
    uint64_t fastTexKey = 0;    // its texture (texCacheKey's value for it)

    void dropFastTable()
    {
        if (!fastTableLive)
            return;
        for (FastEntry &e : fastTable)
        {
            e.valid = false;
            e.ds = DrawState{}; // (its handles released)
        }
        fastTableLive = false;
        fastTableTex.reset();
    }
    // The fast path's state and the table's: after anything that changes how a draw resolves without advancing
    // resolveEpoch.
    uint64_t namedDrop = 1; // the states with named textures too (textures/named_state.h namedStates)
    void dropFast()
    {
        ++namedDrop;
        fastValid = false;
        dropFastTable();
    }
    // The table's entries whose draw state `pred` names (something it refers to is going away).
    template <typename P>
    void dropFastTableIf(P &&pred)
    {
        if (!fastTableLive)
            return;
        for (FastEntry &e : fastTable)
            if (e.valid && pred(e.ds))
            {
                e.valid = false;
                e.ds = DrawState{};
            }
    }

    int texBox[4] = {};
     // the texels the current primitive reads (Submit), when texBoxValid
    bool texBoxValid = false;
    int texExact[4] = {}; // the texels the GS itself reads (GSPrimGeom::texExact), when texExactValid; the slow path's
    bool texExactValid = false;
};
} // namespace ps2x::pc_renderer
