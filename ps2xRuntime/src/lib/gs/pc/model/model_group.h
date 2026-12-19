// [legendia] A material's strips as one command (docs/journal/vu1.md "The models taken over where the game draws
// them"): the registers and constants once, the strips with the matrices they use by number, each matrix sent once per
// VIF1 chain. In the raw stream in the place of one command per strip (GS::processModelPacket takes both).
//
// GroupHdr, the command (BlockHdr, kRowsPlain rows, the sections; its strips' n, slot and define are theirs), the
// strips, the matrices that are new to the chain's table (from matrixFirst on; 0: a new table), and the words of the
// meshes that are new to their slots, in the strips' order.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "model_draw.h"

namespace ps2x::model
{
constexpr uint32_t kGroupMark = 0xFFFFFFFFu; // (in the place of BlockHdr::slot)
constexpr uint32_t kMatrixWords = 28u;       // four rows, three of the normal matrix
constexpr uint32_t kMatrixTable = 65000u;    // a table's size (the numbers have 16 bits)
constexpr uint16_t kNoMatrix = 0xFFFFu;

struct GroupHdr
{
    uint32_t mark;
    uint32_t bytes;        // the whole
    uint32_t commandBytes; // the command's
    uint32_t strips;
    uint32_t matrixFirst, matrices;
};
static_assert(sizeof(GroupHdr) == 24);

struct GroupStrip
{
    uint32_t slot;
    uint8_t n, define, bones, pad; // bones 0: matrix[0] is the whole strip's
    uint16_t matrix[8];
};
static_assert(sizeof(GroupStrip) == 24);

inline bool isGroup(const uint8_t *data, uint32_t bytes)
{
    uint32_t mark = 0u;
    if (bytes >= sizeof(GroupHdr))
        std::memcpy(&mark, data, 4);
    return mark == kGroupMark;
}

// The parts of a group; false: not whole.
struct GroupView
{
    GroupHdr h;
    BlockHdr block{};
    const uint8_t *command = nullptr, *strips = nullptr, *matrices = nullptr, *meshes = nullptr;
    bool open(const uint8_t *data, uint32_t bytes)
    {
        if (!isGroup(data, bytes))
            return false;
        std::memcpy(&h, data, sizeof(h));
        const uint64_t need = sizeof(h) + static_cast<uint64_t>(h.commandBytes) + static_cast<uint64_t>(h.strips) * sizeof(GroupStrip) +
                              static_cast<uint64_t>(h.matrices) * kMatrixWords * 4u;
        if (h.bytes > bytes || need > h.bytes || (h.strips != 0u && h.commandBytes < sizeof(BlockHdr) + kRowsPlain * 16u) || h.matrixFirst + h.matrices > 65536u)
            return false;
        command = data + sizeof(h);
        if (h.strips != 0u)
            std::memcpy(&block, command, sizeof(block));
        strips = command + h.commandBytes;
        matrices = strips + h.strips * sizeof(GroupStrip);
        meshes = matrices + h.matrices * kMatrixWords * 4u;
        return true;
    }
    GroupStrip strip(uint32_t i) const
    {
        GroupStrip s;
        std::memcpy(&s, strips + i * sizeof(s), sizeof(s));
        return s;
    }
    // The group's new matrices into the chain's table.
    void take(std::vector<float> &table) const
    {
        const size_t end = static_cast<size_t>(h.matrixFirst + h.matrices) * kMatrixWords;
        if (table.size() < end)
            table.resize(end + 256u * kMatrixWords);
        if (h.matrices != 0u)
            std::memcpy(table.data() + static_cast<size_t>(h.matrixFirst) * kMatrixWords, matrices, static_cast<size_t>(h.matrices) * kMatrixWords * 4u);
    }
};

// The group as one command per strip, each as VU1's own path makes it: fn(command, bytes).
template <typename Fn>
inline void expandGroup(const uint8_t *data, uint32_t bytes, std::vector<float> &table, Fn &&fn)
{
    GroupView g;
    if (!g.open(data, bytes))
        return;
    g.take(table);
    const bool skinned = g.block.rows == kRowsSkinned;
    const uint32_t sectionsAt = static_cast<uint32_t>(sizeof(BlockHdr)) + kRowsPlain * 16u, sectionBytes = g.h.commandBytes - sectionsAt;
    static thread_local std::vector<uint8_t> cmd;
    cmd.resize(kMaxCommandBytes);
    const uint8_t *mesh = g.meshes, *const end = data + g.h.bytes;
    for (uint32_t i = 0; i < g.h.strips; ++i)
    {
        const GroupStrip s = g.strip(i);
        const uint32_t meshBytes = s.n * kVertexWords * 4u;
        BlockHdr h = g.block;
        h.slot = s.slot;
        h.n = s.n;
        h.define = s.define;
        uint32_t at = static_cast<uint32_t>(sizeof(h)) + static_cast<uint32_t>(h.rows) * 16u;
        std::memcpy(cmd.data() + sizeof(h), g.command + sizeof(h), kRowsPlain * 16u);
        auto matrix = [&](uint8_t *to, uint16_t m)
        {
            if (m != kNoMatrix && (static_cast<size_t>(m) + 1u) * kMatrixWords <= table.size())
                std::memcpy(to, table.data() + static_cast<size_t>(m) * kMatrixWords, kMatrixWords * 4u);
            else
                std::memset(to, 0, kMatrixWords * 4u);
        };
        if (skinned)
            for (uint32_t b = 0; b < 8u; ++b)
                matrix(cmd.data() + sizeof(h) + (kRowBone + 7u * b) * 16u, b < s.bones ? s.matrix[b] : kNoMatrix);
        else
            matrix(cmd.data() + sizeof(h) + (kRowBlock + 7u) * 16u, s.matrix[0]);
        std::memcpy(cmd.data() + at, g.command + sectionsAt, sectionBytes);
        for (uint32_t k = 0, p = at; k < h.sections; ++k)
        {
            uint32_t w;
            std::memcpy(&w, cmd.data() + p, 4);
            p += 4u;
            if ((w >> 24) == kSectionState)
            {
                p += (w & 0xFFFFFFu) * 16u;
                continue;
            }
            uint16_t lo;
            std::memcpy(&lo, cmd.data() + p, 2);
            lo = static_cast<uint16_t>((lo & 0x8000u) | s.n);
            std::memcpy(cmd.data() + p, &lo, 2);
            p += 8u;
        }
        at += sectionBytes;
        h.bytes = at;
        h.meshAt = static_cast<uint16_t>(at);
        if (s.define)
        {
            if (mesh + meshBytes > end)
                return;
            std::memcpy(cmd.data() + at, mesh, meshBytes);
            mesh += meshBytes;
            at += meshBytes;
        }
        std::memcpy(cmd.data(), &h, sizeof(h));
        fn(static_cast<const uint8_t *>(cmd.data()), at);
    }
}

// What the decode side hands the renderer for a group (SubmitModelGroup): GroupBlock, kRowsPlain rows, the strips, the
// new matrices, the new meshes' words.
struct GroupBlock
{
    BlockHdr hdr;
    uint32_t strips, matrixFirst, matrices;
};
static_assert(sizeof(GroupBlock) == 32);
struct GroupDraw
{
    GroupStrip s;
    Extents e;
    uint32_t pad;
};
static_assert(sizeof(GroupDraw) == 64);
} // namespace ps2x::model
