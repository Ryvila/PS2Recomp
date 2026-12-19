// [legendia] Part of the PC renderer's state (renderer.h). Timing statistics of the renderer's entry points.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

struct StatsState
{

    // The renderer's whole time (PS2X_PC_DETAIL_STATS): every public entry, the outermost only (one calls another).
    int entryDepth = 0;
};
} // namespace ps2x::pc_renderer
