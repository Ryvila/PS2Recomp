// [legendia] Recognizes the VU0 matrix products in the game's code: see ps2recomp/matrix_product_fuser.h.
//
// A group is the four instructions that multiply a matrix (columns in four registers fs) by one vector ft:
//   vmulax.xyzw ACC, c0, ftx / vmadday.xyzw ACC, c1, fty / vmaddaz.xyzw ACC, c2, ftz / vmaddw.xyzw fd, c3, ftw
// The fourth factor may come from another register (the game transforms points with VF0's w).
// Four groups with the same matrix are a matrix product. The groups of a run are computed together, so no group may
// write a register that a later group of the run reads.
#include "ps2recomp/matrix_product_fuser.h"
#include "ps2recomp/instructions.h"

#include <array>
#include <fmt/format.h>

namespace ps2recomp
{
    namespace
    {
        struct Group
        {
            std::array<unsigned, 4> column{};
            unsigned vector = 0, wVector = 0, result = 0;
        };

        // COP2 with the CO bit and dest xyzw.
        bool isFullVectorOp(uint32_t raw) { return (raw >> 26) == 0x12u && (raw & 0x03E00000u) == 0x03E00000u; }

        // The operation number of a "special2" instruction (the ACC forms), or ~0 when it is none.
        uint32_t accumulatorOp(uint32_t raw)
        {
            return (raw & 0x3Cu) == 0x3Cu ? (((raw >> 6) & 0x1Fu) << 2) | (raw & 3u) : ~0u;
        }

        bool matchGroup(const std::vector<Instruction> &code, size_t first, const std::unordered_set<uint32_t> &jumpTargets, Group &group)
        {
            static constexpr uint32_t kMulaX = 0x18u, kMaddaY = 0x09u, kMaddaZ = 0x0Au, kMaddW = 0x0Bu;
            if (first + 4 > code.size())
                return false;
            group.vector = (code[first].raw >> 16) & 31u;
            for (size_t i = 0; i < 4; ++i)
            {
                const Instruction &inst = code[first + i];
                if (!isFullVectorOp(inst.raw) || (i != 3 && ((inst.raw >> 16) & 31u) != group.vector) || inst.hasDelaySlot ||
                    inst.address != code[first].address + 4u * static_cast<uint32_t>(i) || (i != 0 && jumpTargets.contains(inst.address)))
                    return false;
                group.column[i] = (inst.raw >> 11) & 31u;
            }
            group.wVector = (code[first + 3].raw >> 16) & 31u;
            group.result = (code[first + 3].raw >> 6) & 31u;
            return accumulatorOp(code[first].raw) == kMulaX && accumulatorOp(code[first + 1].raw) == kMaddaY &&
                   accumulatorOp(code[first + 2].raw) == kMaddaZ && (code[first + 3].raw & 63u) == kMaddW && group.result != 0u;
        }
    }

    MatrixProductRun matchMatrixProduct(const std::vector<Instruction> &instructions, size_t first,
                                        const std::unordered_set<uint32_t> &jumpTargets)
    {
        std::array<Group, 4> groups;
        size_t n = 0;
        for (; n < groups.size(); ++n)
        {
            const size_t at = first + 4 * n;
            if ((n != 0 && at < instructions.size() && jumpTargets.contains(instructions[at].address)) ||
                !matchGroup(instructions, at, jumpTargets, groups[n]))
                break;
            if (n == 0)
                continue;
            if (groups[n].column != groups[0].column || instructions[at].address != instructions[at - 1].address + 4u)
                break;
            bool readsEarlierResult = false;
            for (size_t k = 0; k < n; ++k)
            {
                readsEarlierResult = readsEarlierResult || groups[k].result == groups[n].vector || groups[k].result == groups[n].wVector;
                for (unsigned column : groups[n].column)
                    readsEarlierResult = readsEarlierResult || groups[k].result == column;
            }
            if (readsEarlierResult)
                break;
        }
        n = n == 3 ? 2 : n;
        if (n == 0)
            return {};

        const auto vf = [](unsigned reg) { return fmt::format("ctx->vu0_vf[{}]", reg); };
        const auto row = [&](const Group &group)
        {
            return group.wVector == group.vector ? vf(group.vector) : fmt::format("ps2_vrowXyzW({}, {})", vf(group.vector), vf(group.wVector));
        };
        const Group &g = groups[0];
        const std::string matrix = fmt::format("{}, {}, {}, {}", vf(g.column[0]), vf(g.column[1]), vf(g.column[2]), vf(g.column[3]));
        MatrixProductRun run;
        run.count = 4 * n;
        if (n == 1)
            run.code = fmt::format("{{ const Ps2Matrix1 m = ps2_vmatrix1({}, {}); {} = m.r0; ctx->vu0_acc = m.acc; }}", matrix, row(g),
                                   vf(g.result));
        else if (n == 2)
            run.code = fmt::format("{{ const Ps2Matrix2 m = ps2_vmatrix2({}, ps2_vrows({}, {})); {} = ps2_vrow0(m.r01); {} = ps2_vrow1(m.r01); "
                                   "ctx->vu0_acc = m.acc; }}",
                                   matrix, row(g), row(groups[1]), vf(g.result), vf(groups[1].result));
        else
            run.code = fmt::format("{{ const Ps2Matrix4 m = ps2_vmatrix4({}, ps2_vrows({}, {}), ps2_vrows({}, {})); {} = ps2_vrow0(m.r01); "
                                   "{} = ps2_vrow1(m.r01); {} = ps2_vrow0(m.r23); {} = ps2_vrow1(m.r23); ctx->vu0_acc = m.acc; }}",
                                   matrix, row(g), row(groups[1]), row(groups[2]), row(groups[3]), vf(g.result),
                                   vf(groups[1].result), vf(groups[2].result), vf(groups[3].result));
        return run;
    }
}
