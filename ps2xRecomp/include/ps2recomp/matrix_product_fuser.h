#pragma once
// [legendia] The game's matrix products as one operation (ps2xRuntime/include/ps2_vu0_matrix.h).
#include "ps2recomp/types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace ps2recomp
{
    struct MatrixProductRun
    {
        size_t count = 0; // Instructions it replaces (4, 8 or 16); 0: there is none here.
        std::string code; // The C++ for them.
    };

    // A run of VMULAx / VMADDAy / VMADDAz / VMADDw groups (all lanes, the same matrix in fs) from `first`: as many as
    // are there, taken four, two or one at a time. Nothing inside it may be a jump target or a game hook.
    MatrixProductRun matchMatrixProduct(const std::vector<Instruction> &instructions, size_t first,
                                        const std::unordered_set<uint32_t> &jumpTargets);
}
