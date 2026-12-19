// [legendia] Part of the PC renderer's state (renderer.h). Multitexture pairs drawn as one pass.
#pragma once

#include "../renderer_deps.h"
#include "batch_state.h"

namespace ps2x::pc_renderer
{

// The second pass' parameters (pc_draw.frag PairA, binding 10).
struct PairUbo
{
    int32_t texMode[4], region[4], tex[4], size[4], blend[4];
};

struct PairState
{
    std::vector<PairUbo> flushPairRecs; // [legendia] the pairs of a batch of records (pc_draw.frag PairRecs)

    uint32_t drawsSinceSubmit = 0;

    // Why a primitive in state `a` cannot be drawn in one draw with the batch in state `b` before it (the same
    // targets and offset checked by the caller); nullptr: it can.

    bool pairLater = false;
};
} // namespace ps2x::pc_renderer
