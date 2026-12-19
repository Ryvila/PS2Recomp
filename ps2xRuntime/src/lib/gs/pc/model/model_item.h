// [legendia] A model part taken where the game draws it (docs/journal/vu1.md "The models taken over where the game
// draws them"): the items the EE side writes into the frame's chain in the place of the game's DMA tags, and what they
// become in the transfer.
//
// In the game's memory an item is one CNT tag (its upper half kItemMark and the number of strips) whose data is a row
// of entries, 32 bytes each, in drawing order: a head (a material: its register list, its constants) before the first
// strip drawn with it, and one strip per mesh. A material has at most two heads: the first strip after a texture
// change also writes the texture's registers (way 1), the others do not (way 0).
// The chain walk (PS2Memory::takeModelItem) copies what the heads and strips point at into the transfer, as a span of
// kind DmaBytes::kSpanModelItem: an ItemBytes, then per entry a TransferHead or TransferStrip with its bytes.
#pragma once

#include <cstdint>

#include "model_draw.h"

namespace ps2x::model
{
constexpr uint32_t kItemMark = 0x00004C4Du; // (a VIF NOP)
constexpr uint32_t kEntryHead = 1u, kEntryStrip = 2u;
// A register list written for the strips that follow (the material kinds whose registers the game writes per strip):
// `a` qwords of DMA tags ended by RET come after this entry, an even number; the next head's list is there.
constexpr uint32_t kEntryList = 3u;

struct ItemEntry
{
    uint8_t type;  // kEntryHead, kEntryStrip
    uint8_t way;   // 0, 1 (above)
    uint8_t kind;  // the game's material kind (context + 0x10C): 1, 5, and 0, 2 (kEntryList)
    uint8_t n;     // strip: vertices
    uint32_t a;    // head: the register list (DMA tags ended by RET); strip: the mesh packet
    uint32_t b;    // head: the six constant qwords; strip: the matrix (7 qwords), or the table of the bones'
    uint16_t qwc;  // strip: the mesh packet's
    uint8_t bones; // strip: how many of `bone` (0: b is the matrix of the whole strip)
    uint8_t pad;
    uint32_t offsets; // strip: the packet offsets the block carries at 0x1F3
    uint8_t bone[8];
    uint32_t pad2; // strip of the kinds 0, 2: the row of its register list's end mark
};
static_assert(sizeof(ItemEntry) == 32);

constexpr uint32_t kMatrixBytes = 0x70u; // a matrix with its normal matrix
constexpr uint32_t kConstantBytes = 0x60u;

// In the transfer.
struct TransferEntry
{
    ItemEntry e;
    uint32_t bytes;       // what follows this header (padded to 16)
    uint32_t meshInline;  // strip: the mesh packet follows the matrices (else it is at mesh)
    uint64_t version;     // strip: the mesh packet's version (DmaMirror; 0: none)
    const uint8_t *mesh;  // strip: the mirror's copy
    uint16_t matrix[8];   // strip: its matrices' numbers in the chain's table (e.bones of them, or the one)
    uint16_t matrixFirst, matrices; // strip: the matrices it is the first to use follow, with these numbers
    uint32_t pad;
};
static_assert(sizeof(TransferEntry) == 80);

// At the start of the span.
struct ItemBytes
{
    uint32_t strips;
    uint32_t matrixAfter; // the game's own strip of the same material follows: it expects its matrix in VU1 memory
    uint32_t pad[2];
};

// A mesh packet's vertices as the model command carries them (kept by stage A of the VIF1 stage while the game keeps
// the packet: PS2Memory::modelMesh).
struct ItemMesh
{
    // Stage A's: written for every strip drawn.
    uint32_t ea = 0, len = 0, verts = 0; // (verts: n)
    uint64_t usedChain = 0, usedSeq = 0; // when it was last drawn, and the item of stage B's queue that needs it
    uint32_t row[4] = {}, col[4] = {};   // the VIF's row and column registers it was decoded with
    // Stage B's (a cache line of its own).
    alignas(64) uint64_t hash = 0;
    uint32_t n = 0;
    uint32_t slot = 0xFFFFFFFFu; // the slot it last had in the renderer's pool
    uint32_t words[kSlotWords];
};

// What stage A hands stage B: a material's command without what VU1's registers hold (BlockHdr, kRowsPlain rows, the
// sections), and the strips drawn with it.
struct ItemStrip
{
    ItemMesh *mesh;
    const uint8_t *matrices; // the matrices it is the first to use: `count` of them, numbered from `first` on
    uint16_t first, count;
    uint32_t bones;
    uint16_t matrix[8];
};
static_assert(sizeof(ItemStrip) == 40);
}
