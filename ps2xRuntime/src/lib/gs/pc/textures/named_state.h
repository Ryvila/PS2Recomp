// [legendia] Part of the PC renderer's state (renderer.h). Textures and palettes by name (textures/named.cpp).
#pragma once

#include <array>
#include <unordered_map>
#include <vector>

#include "../renderer_deps.h"
#include "../draw/fast_path_state.h"
#include "runtime/gs/gs_kept_packet.h"

namespace ps2x::pc_renderer
{
struct LinImage;
struct TrImage;

// The words a named transfer writes, per 256-byte block of the GS memory: the ones it writes at all and the ones it
// writes completely. A function of where the transfer goes, not of its pixels.
struct NamedShape
{
    struct Block
    {
        uint16_t block;
        uint64_t any, full;
    };
    std::vector<Block> blocks; // by block
    PageSet pages;
    // Something standing there named by its content, and then written over: not named again before frame `restless` when
    // that happened kRestless times in one frame (a place the game streams small pictures through: text, menus).
    uint32_t over = 0;
    uint64_t overFrame = 0, restless = 0;
};

// A part of the GS memory with a name for what it holds, unwritten since: one transfer's pixels, whether or not they are
// there yet, or a palette or texture that has stood there for longer, named by its content.
struct NamedArea
{
    uint64_t id = 0; // the pixels and their place (GsKeptPacket::Patch::id; kNamedByContent: their hash); 0: no area
    uint32_t shape = 0;
    bool logged = false; // its transfer has not been carried out (namedLog)
};
inline constexpr uint64_t kNamedByContent = 1ull << 63;
inline constexpr uint64_t kNamedNone = ~0ull; // (a noted palette load's: its colours have no name)

// What the game sent and no draw needed in the GS memory: a transfer, or a palette load.
struct NamedItem
{
    const GsKeptPacket *packet = nullptr; // a transfer (held), else a palette load
    const GsKeptPacket::Patch *patch = nullptr;
    GSTransferCommand command{};
    uint32_t shape = 0;
    uint64_t id = 0; // the transfer's, or the one the palette is read from
    GSTex0Reg tex0{};
    GSTexClutReg texclut{};
    uint32_t first = 0, count = 0; // the palette blocks (of 16 entries) it loads
};

// What a texture with its palette and sampling state became: an image of its own, so a draw needs neither the GS
// memory nor the palette buffer. ok false: no such image (tried again now and then).
struct NamedTex
{
    uint64_t serial = 0, gen = 0;
    bool ok = false, linear = false;
    uint32_t wait = 0;
    LinImage *lin = nullptr;
    TrImage *tr = nullptr;
    Vulkan::ImageHandle image; // (a texture pack image)
    uint64_t *slotUse = nullptr; // [legendia] its table slot's last use (trSlots' entry), while namedGen is slotGen
    uint64_t slotGen = 0;
    int32_t offset[2] = {0, 0}, clutWord = 0, info = 0;
    int coverA = -1; // (LinImage::coverA or TrImage::origCoverA)
    int minA = 0, origMinA = 0, usedMinA = -1; // (usedMinA: the lowest alpha the texels have, LinImage::minA or TrImage::origUsedMinA)
    uint64_t texels = 0;
    std::string why; // (debug, namedCheck: when it was learned)
};

struct NamedState
{
    std::vector<NamedShape> namedShapes;
    struct ShapeKey
    {
        uint64_t a, b, c;
        bool operator==(const ShapeKey &) const = default;
    };
    struct ShapeHash
    {
        size_t operator()(const ShapeKey &k) const
        {
            uint64_t h = (k.a * 0x9E3779B97F4A7C15ull) ^ (k.b + (k.a >> 29));
            h = (h * 0xC2B2AE3D27D4EB4Full) ^ (k.c * 0xBF58476D1CE4E5B9ull);
            return static_cast<size_t>(h ^ (h >> 32));
        }
    };
    std::unordered_map<ShapeKey, uint32_t, ShapeHash> namedShapeOf; // by the transfer's registers
    std::unordered_map<uint64_t, uint8_t> namedPairs;               // two shapes: 1 share words, 2 the first holds all of the second
    std::unordered_map<ShapeKey, bool, ShapeHash> namedCovers;      // whether a shape holds a texture or a palette

    std::vector<NamedArea> namedAreas; // (slots: id 0 is a free one)
    std::vector<uint32_t> namedAreasFree;
    std::array<std::vector<uint32_t>, kPages> namedOnPage; // the areas on each page
    PageSet namedPages;                                    // the pages with any
    std::vector<NamedItem> namedLog;
    PageSet namedLogPages;          // the pages its transfers write
    std::vector<uint8_t> namedMark; // (namedSettlePages: the items chosen)
    GSTransferCommand namedBegin{}; // a transfer begun whose pixels have not come yet
    bool namedBegun = false;
    std::array<uint64_t, 16> namedClut{}; // the palette buffer's blocks by name (0: none)
    uint64_t namedSerial = 1;             // any of the above that names a draw's texture changed
    // [legendia] ... and anything but the palette buffer's names (the areas, the names' table): what a material's name
    // stands on beside its palette (matNames).
    uint64_t namedOtherSerial = 1;
    uint64_t namedClutMix = 0;            // the 16 blocks' names as one (namedKey's for an 8-bit texture), when namedClutMixOk
    bool namedClutMixOk = false;
    bool namedKeyArea = false;            // namedKey: the name it gave is a transfer's area's (not the texels' content)

    std::unordered_map<uint64_t, NamedTex> namedTex;
    uint64_t namedGen = 1; // an image they name went away
    uint64_t namedTexSerial = 0;

    // A draw's name, by the frontend's state generation.
    struct NamedMemo
    {
        uint64_t stateGen = 0, serial = 0, gen = 0, key = 0, sigGen = 0, sigTex = 0, sig = 0;
        NamedTex *tex = nullptr;
    };
    std::array<NamedMemo, 16> namedMemo{};
    // [legendia] A material's texture by name, kept between the model groups: the GS state (without the palette
    // buffer) and the palette's name give the same name while namedOtherSerial stands, when the name is a transfer's
    // area's. namedFind's own memo is by the frontend's state generation, new for every group.
    // The name is an area's on the texture's first page (namedKey looks at no other page's areas), so it stands
    // while that page holds the same areas (namedPageSig: every area on the page, its id and shape, mixed and
    // XORed together; the game sends a texture again every picture, and the same transfer over the one before
    // leaves the page as it was) and nothing else that a name hangs on changed (namedOtherSerial: a name's entry
    // made, the names started again). Which of a page's areas comes first does not matter: two areas that share
    // a bit never stand together (namedUpload drops the ones a new one shares with).
    struct MatName
    {
        uint64_t key = 0, serial = 0, pageSig = 0;
        uint32_t page = 0;
        NamedTex *tex = nullptr; // (the names' table's entry; none yet: nullptr)
    };
    std::array<uint64_t, kPages> namedPageSig{};
    uint32_t namedKeyPage = 0; // namedKey: the page whose areas it looked at (when namedKeyArea)
    std::array<MatName, 1024> matNames{};
    std::array<FastPathState::FastEntry, 256> namedStates{}; // the states resolved with named textures (beside fastTable)
    std::array<uint64_t, 256> namedStatesAt{};               // (namedDrop then)

    std::vector<uint32_t> namedScratch;
    std::vector<uint16_t> namedWritten; // (namedKillWords: the blocks written, and their words; all 0 between calls)
    std::vector<uint64_t> namedWrittenWords = std::vector<uint64_t>(static_cast<size_t>(kPages) * 32u, 0u);

    NamedTex *namedForce = nullptr; // the next draws' texture (a model group's later strips)
    bool namedSkip = false;         // the next draws bring their palette slot themselves
    bool namedHold = false;         // nothing is put off now
    bool namedSettling = false;
    TrImage *trLastImage = nullptr; // the texture pack image trLookup gave last
};
} // namespace ps2x::pc_renderer
