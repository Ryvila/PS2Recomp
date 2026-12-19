// [legendia] The models taken over where the game draws them (docs/journal/vu1.md "The models taken over where the
// game draws them"). FUN_00144620 makes one strip of a model from the context struct at *(0x3DB150) (in the
// scratchpad) and the model reader at *(*(0x3DB0FC) + 4): it writes the strip's DMA tags (some ten: bones or matrix,
// the material's register list, constants, mesh) into a scratchpad buffer and copies that into the frame's chain with
// a scratchpad DMA. Here the strip becomes 32 bytes at the end of one item per material (gs/pc/model/model_item.h).
//
// The game's state is left as its own function leaves it (the context, the texture a bucket holds, the bucket's last
// tag), the EE time is the same cycle for cycle (cost below: the generated code's blocks along the path the game's
// function would take), and the call is taken only when no checkpoint inside it could have interrupted it. The chain is
// shorter, so addresses in the frame's arena differ from the game's.
//
// Taken: the material kinds 1 and 5 (with and without a second texture pass) with the model program's drawn variants,
// and the kinds 0, 2 and 4, whose registers the game writes per strip (the material's list goes into the item, see
// Draw::material). Everything else goes the game's way. PS2X_MODEL_ITEMS_KINDS=0: the kinds 0, 2 and 4 do too. PS2X_MODEL_ITEMS=0: all of it does. PS2X_MODEL_ITEMS_CHECK=1: the game's
// function runs as well as the one here, and what it changed and what it cost are compared (nothing is taken).
// PS2X_MODEL_ITEMS_LOG=1: counts per 600 vblanks.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../gs/pc/model/model_draw.h"
#include "../gs/pc/model/model_item.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ee_scheduler.h"

extern std::atomic<uint32_t> g_legendiaModelPath;
extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
extern uint64_t g_legendiaVif1Kicks;     // VIF1 chains started (ps2_model_items.cpp)
extern bool g_legendiaEeYield;           // a checkpoint was due: the generated callers return (ps2_runtime.cpp)
extern uint64_t g_eeCpFolded;            // raw cycles charged by closing the checkpoint room (EeScheduler.cpp)
namespace legendia_shadow
{
bool active();
}

namespace
{
namespace model = ps2x::model;

// The game's variables.
constexpr uint32_t kCursor = 0x3DB068u;      // the arena's next free qword
constexpr uint32_t kBucketEntry = 0x3DB070u; // the current bucket's place in the ordering table, and its number
constexpr uint32_t kBucket = 0x3DB078u;
constexpr uint32_t kLastTag = 0x3F8700u;     // per bucket: the last tag (a NEXT back to the table)
constexpr uint32_t kBoneMode = 0x3DB0F0u;    // 1: a strip has its own bones
constexpr uint32_t kReader = 0x3DB0FCu;
constexpr uint32_t kSkinned = 0x3DB10Cu;
constexpr uint32_t kOneMatrix = 0x3DB128u, kOneMatrixAt = 0x3DB12Cu;
constexpr uint32_t kMatrixSent = 0x3DB148u;  // per VU1 buffer
constexpr uint32_t kContext = 0x3DB150u;
constexpr uint32_t kTexture = 0x3DB170u, kTextureEntry = 0x3DB174u, kTextures = 0x3DB180u;
constexpr uint32_t kTexHeld = 0x4048C0u, kPaletteHeld = 0x406940u; // per pass (0x1040 / 0x410 apart) and bucket
constexpr uint32_t kTagBuffers = 0x3DB3B0u, kTagCursor = 0x3DB3B8u, kTagBuffer = 0x3DB3BCu;
constexpr uint32_t kListPlain = 0x3DB3C0u, kListTexture = 0x3DB3C4u;
constexpr uint32_t kReaderVtable = 0x3D4520u;

inline uint32_t rd(const uint8_t *p)
{
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void wr(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }

// EE cycles of a block of the generated code with this cost (PS2L_END_BLOCK).
constexpr uint32_t C(uint32_t eighths) { return eighths >= 8u ? eighths >> 3u : 1u; }
// The same, and with H the block goes into s_path: the blocks along the path the game's function would take, in the
// order the plan adds them. Where the function's checkpoints lie follows from that path alone (see "The checkpoints
// inside a call" below).
uint64_t s_path = 0;
uint32_t s_matDiff = 0; // (the check: how far the registers written were the same)
// Why the last plan was not made (the n-th "return why(n)" of Draw::plan; PS2X_MODEL_ITEMS_LOG counts them).
uint32_t s_why = 0;
inline bool why(uint32_t n)
{
    s_why = n;
    return false;
}
template <bool H>
inline uint32_t K(uint32_t eighths)
{
    if (H)
    {
        s_path = (s_path ^ eighths) * 0x9E3779B97F4A7C15ull;
        s_path ^= s_path >> 32;
    }
    return C(eighths);
}

constexpr uint32_t kMatBytes = 40u * 16u;
// What the strip is and what the game's function would do, worked out without changing anything.
struct Plan
{
    uint32_t cost = 0;
    model::ItemEntry strip{};
    uint32_t list = 0, constants = 0;
    uint32_t sentFlag = 0;     // the new value of kMatrixSent for this buffer
    bool sentSet = false;
    uint32_t calls[4];         // texture and palette lists to call before the strip
    uint32_t callCount = 0;
    uint32_t texture = 0;      // kTexture after it (textureSet)
    bool textureSet = false;
    struct Held
    {
        bool set = false;
        uint32_t texture = 0;
        uint8_t palette = 0;
    } held[2];
    uint8_t ctxB = 0;    // the context's + 0x0B and + 0x24 after the call
    uint32_t ctx24 = 0;
    // The kinds 0 and 2 (Draw::material).
    bool learned = false;  // the cost lacks FUN_0020FE10's part for the kind: the path's entry has it (Places::extra)
    uint16_t ctxO = 0;     // the context's + 0x10E after the call
    uint64_t matKey = 0;   // what the registers are made of, without the strip's size
    uint32_t matBytes = 0; // the game's bytes in mat (the check compares them where matMask is set)
    uint32_t matQw = 0;    // mat with its RET tag, an even number of qwords
    uint8_t mat[kMatBytes], matMask[kMatBytes];
};

class Draw
{
public:
    Draw(uint8_t *ram, uint8_t *spr) : m_ram(ram), m_spr(spr) {}
    template <bool H>
    bool plan(Plan &p);
    void commit(const Plan &p);
    // (the check: what the game's function left is what commit would have)
    bool same(const Plan &p, uint32_t cursor, const char *&what) const;

private:
    uint8_t *at(uint32_t a) const { return (a >> 28) == 7u ? m_spr + (a & 0x3FFFu) : m_ram + (a & 0x1FFFFFFu); }
    uint32_t w(uint32_t a) const { return rd(m_ram + a); }
    template <bool H>
    void texture(Plan &p, uint32_t id, uint32_t pass, uint32_t palette, bool tail);
    template <bool H>
    bool paletteList(uint32_t entry, uint32_t palette, Plan &p, uint32_t &cost) const;
    bool material(Plan &p, uint32_t kind, uint32_t n, uint8_t *offsets) const;

    uint8_t *m_ram, *m_spr;
    uint8_t *m_ctx = nullptr;
    uint32_t m_bucket = 0;
};

// FUN_001506A0: the palette by its number in the texture's palettes.
template <bool H>
bool Draw::paletteList(uint32_t entry, uint32_t palette, Plan &p, uint32_t &cost) const
{
    const uint32_t t = rd(at(entry)), step = rd(at(t + 0x58u)) + 0x70u;
    const int32_t last = static_cast<int8_t>(*at(t + 0x4Au));
    for (uint32_t i = 0;; ++i)
    {
        cost += K<H>(i == 0u ? 60u + 59u : 59u);
        const uint32_t q = t + i * step;
        if (static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(*at(q + 0x4Fu)))) == palette)
        {
            p.calls[p.callCount++] = q + rd(at(t + 0x54u));
            p.calls[p.callCount++] = q + rd(at(t + 0x50u));
            cost += K<H>(361u) + K<H>(18u);
            return true;
        }
        cost += K<H>(29u);
        if (static_cast<uint32_t>(last) < i + 1u)
            break;
        if (i > 256u)
            return false;
    }
    cost += K<H>(9u + 18u);
    return false;
}

// The part of FUN_001456F0 / FUN_001459C0 that puts a texture into the pass's place: FUN_00151140, then
// FUN_00150D00, or with a palette number FUN_00150B40 and, if that did nothing, FUN_00150C20.
template <bool H>
void Draw::texture(Plan &p, uint32_t id, uint32_t pass, uint32_t palette, bool tail)
{
    (void)tail;
    const uint32_t entry = w(kTextures) + id * 0x18u, t = rd(at(entry));
    p.texture = id;
    p.textureSet = true;
    const uint32_t heldTexture = p.held[pass].set ? p.held[pass].texture : w(kTexHeld + pass * 0x1040u + m_bucket * 4u);
    const uint8_t heldPalette = p.held[pass].set ? p.held[pass].palette : m_ram[kPaletteHeld + pass * 0x410u + m_bucket];
    if (palette == 0u)
    {
        p.cost += K<H>(162u);
        if (heldTexture == id)
        {
            p.cost += K<H>(20u) + K<H>(32u);
            return;
        }
        p.cost += K<H>(82u) + K<H>(378u) + K<H>(41u);
        p.held[pass] = {true, id, 0u};
        p.calls[p.callCount++] = t + rd(at(t + 0x54u));
        p.calls[p.callCount++] = t + rd(at(t + 0x50u));
        return;
    }
    // FUN_00150B40
    p.cost += K<H>(217u);
    bool held = heldTexture == id;
    if (held)
    {
        p.cost += K<H>(79u);
        held = heldPalette == palette;
    }
    if (held)
        p.cost += K<H>(20u) + K<H>(74u);
    else
    {
        p.cost += K<H>(32u);
        const bool found = paletteList<H>(entry, palette, p, p.cost);
        p.cost += K<H>(20u);
        if (found)
        {
            p.cost += K<H>(137u + 74u);
            p.held[pass] = {true, id, static_cast<uint8_t>(palette)};
            p.cost += K<H>(20u); // (the caller goes on)
            return;
        }
        p.cost += K<H>(20u) + K<H>(74u);
    }
    // FUN_00150C20: the palette by its place
    p.cost += K<H>(20u) + K<H>(46u) + K<H>(217u);
    if (heldTexture == id)
    {
        p.cost += K<H>(79u);
        if (held)
        {
            p.cost += K<H>(20u) + K<H>(74u);
            return;
        }
    }
    p.cost += K<H>(32u) + K<H>(62u);
    if (static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(*at(t + 0x4Au)))) < palette)
    {
        p.cost += K<H>(20u) + K<H>(18u) + K<H>(20u) + K<H>(20u) + K<H>(74u);
        return;
    }
    const uint32_t q = t + palette * (rd(at(t + 0x58u)) + 0x70u);
    p.calls[p.callCount++] = q + rd(at(t + 0x54u));
    p.calls[p.callCount++] = q + rd(at(t + 0x50u));
    p.cost += K<H>(384u + 18u) + K<H>(20u) + K<H>(137u + 74u);
    p.held[pass] = {true, id, static_cast<uint8_t>(palette)};
}

// FUN_0020FE10 for the kinds 0, 2 and 4: the material's registers written for this strip, as the DMA tags the game's
// function puts into its tag buffer (p.mat), and what it leaves in the context. The rows go to the block's patch list
// from 0x124 on, each with its place in the packet (the context's + 0x10E counts them, the strip's size between the
// passes), so the list is the strip's own.
//   kind 0: a pass of positions alone that writes alpha (FUN_0020EAC0), the texture's pass (FUN_0020F200), the second
//           texture's pass (FUN_0020EE60); the textures' own registers by reference (FUN_0020FCE0, FUN_0020FBC0).
//   kind 2: one pass (FUN_0020E840).
//   kind 4: the picture's copy as a texture (FUN_0020E740) for a pass with texel coordinates (FUN_0020F050), then
//           the two textures' passes as in kind 0.
// Bytes the game's function does not write (it leaves what the buffer held) are 0 here.
bool Draw::material(Plan &p, uint32_t kind, uint32_t n, uint8_t *offsets) const
{
    const uint8_t *const c = m_ctx;
    std::memset(p.mat, 0, sizeof(p.mat));
    std::memset(p.matMask, 0, sizeof(p.matMask));
    uint32_t q = 0, A = 0x8124u, O = 0x3Cu, B = c[0x0B];
    auto put = [&](uint32_t o, uint64_t v, uint32_t bytes)
    {
        std::memcpy(p.mat + q + o, &v, bytes);
        std::memset(p.matMask + q + o, 0xFF, bytes);
    };
    auto rd64 = [&](uint32_t o)
    {
        uint64_t v;
        std::memcpy(&v, c + o, 8);
        return v;
    };
    auto sx = [](uint8_t v) { return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(v))); };
    // A tag of register writes: `rows` of them at the list's A, the first going to the packet's place O.
    auto head = [&](uint32_t rows, uint32_t loop)
    {
        put(0, 0x10000000u | rows, 8);
        put(8, 0u, 4);
        put(12, A | 0x6C000000u | (rows << 16), 4);
        put(16, loop, 2);
        put(20, 0x10000000u, 4);
        put(24, 0xEu, 2);
        put(28, O, 2);
    };
    auto reg = [&](uint32_t o, uint64_t v, uint8_t r, uint32_t place)
    {
        put(o, v, 8);
        put(o + 8u, r, 1);
        put(o + 12u, place, 2);
    };
    // FUN_00151140, FUN_001509F0 and the five places: the texture's own registers.
    auto texRows = [&](uint32_t id)
    {
        const uint32_t t = rd(at(w(kTextures) + id * 0x18u));
        put(0, (static_cast<uint64_t>((t + rd(at(t + 0x58u)) + 0x10u) & 0x0FFFFFFFu) << 32) | 0x30000005u, 8);
        put(8, 0u, 4);
        put(12, A | 0x7C050000u, 4);
        q += 16u;
        put(0, 0x10000002u, 8);
        put(8, 0x20000000u, 4);
        put(12, 0x3F3F3F3Fu, 4);
        put(16, 0u, 4);
        put(20, A | 0x72054000u, 4);
        put(24, ((O + 3u) << 24) | ((O + 2u) << 16) | O | ((O + 1u) << 8), 4);
        put(28, O + 4u, 4);
        put(32, 0x20000000u, 4);
        put(36, 0u, 4);
        put(40, 0u, 8);
        q += 48u;
        O += 5u;
        A += 5u;
        p.texture = id;
        p.textureSet = true;
    };
    put(0, (static_cast<uint64_t>((static_cast<int32_t>(static_cast<int8_t>(c[0xFC])) * 0x40 + static_cast<int32_t>(static_cast<int8_t>(c[0x80])) * 0x80 + 0x3F97E0) & 0x0FFFFFFF) << 32) | 0x30000004u, 8);
    put(8, 0u, 4);
    put(12, 0x6C048120u, 4);
    q += 16u;
    uint32_t last = 0; // the tag that ends the packet
    if (kind == 4u)
    {
        // FUN_0020E740 (its TEXFLUSH's value is whatever the buffer held)
        put(0, 0x10000005u, 8);
        put(8, 0u, 4);
        put(12, A | 0x6C050000u, 4);
        put(16, 0x1000000000000004ull, 8);
        put(24, 0xEu, 4);
        put(28, O, 4);
        put(40, 0x3Fu, 4);
        put(44, O + 1u, 4);
        put(48, 0x60u, 8);
        put(56, 0x14u, 4);
        put(60, O + 2u, 4);
        put(64, 0x664022A00ull, 8);
        put(72, 6u, 4);
        put(76, O + 3u, 4);
        put(80, 5u, 8);
        put(88, 8u, 4);
        put(92, O + 4u, 4);
        q += 96u;
        A += 5u;
        O += 5u;
        B = 1u;
        // FUN_0020F050
        head(5u, 3u);
        reg(32, rd64(0xB8u), 0x47u, O + 1u);
        reg(48, c[0xFD], 0x4Au, O + 2u);
        reg(64, 0x7E808080u, 0x01u, O + 3u);
        put(80, n, 2);
        put(84, 0x208E4000u, 4);
        put(88, 0x53u, 2);
        put(92, O + 4u, 2);
        q += 96u;
        O += 5u;
        A += 5u;
        offsets[0] = static_cast<uint8_t>(O);
        O += 2u * n;
    }
    if (kind == 0u)
    {
        // FUN_0020EAC0
        head(7u, 5u);
        reg(32, 0x5000Cu, 0x47u, O + 1u);
        reg(48, 0x00FFFFFF000800E0ull, 0x4Cu, O + 2u);
        reg(64, 0x131000070ull, 0x4Eu, O + 3u);
        reg(80, 1u, 0x4Au, O + 4u);
        reg(96, 0x80808080u, 0x01u, O + 5u);
        put(112, n, 2);
        put(116, 0x10064000u, 4);
        put(120, 5u, 2);
        put(124, O + 6u, 2);
        q += 128u;
        O += 7u;
        A += 7u;
        head(4u, 3u);
        put(28, O + n, 2);
        reg(32, (c[0xFF] == 0u ? 0ull : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(rd(c + 0x108u)))) << 32) | 0x800E0u, 0x4Cu, O + n + 1u);
        reg(48, (sx(c[0xFC]) << 32) | 0x31000070u, 0x4Eu, O + n + 2u);
        reg(64, 0u, 0x4Au, O + n + 3u);
        q += 80u;
        A += 4u;
        offsets[0] = static_cast<uint8_t>(O);
        O += n + 4u;
    }
    if (kind == 0u || kind == 4u)
    {
        if (B != 0u)
        {
            texRows(rd(c + 0x84u));
            B = 0u;
        }
        // FUN_0020F200
        head(5u, 3u);
        reg(32, rd64(0xB8u), 0x47u, O + 1u);
        reg(48, rd64(0xA8u), 0x42u, O + 2u);
        reg(64, c[0xFD], 0x4Au, O + 3u);
        put(80, n, 2);
        put(84, (((static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(c[0xF0]))) << 6) | 0x1Cu) << 15) | 0x30004000u, 4);
        put(88, 0x512u, 2);
        put(92, O + 4u, 2);
        q += 96u;
        O += 5u;
        A += 5u;
        offsets[1] = static_cast<uint8_t>(O);
        O += 3u * n;
        texRows(rd(c + 0x90u));
        B = 1u;
        // FUN_0020EE60
        head(5u, 3u);
        reg(32, c[0xFE] == 0u ? ((sx(c[0xF8]) << 14) | 0x5000Du) : rd64(0x100u), 0x47u, O + 1u);
        reg(48, rd64(0xB0u), 0x42u, O + 2u);
        reg(64, 0xFF000000000800E0ull, 0x4Cu, O + 3u);
        put(80, n, 2);
        put(84, 0x302E4000u, 4);
        put(88, 0x512u, 2);
        put(92, O + 4u, 2);
        last = q + 80u;
        q += 96u;
        O += 5u;
        A += 5u;
        offsets[2] = static_cast<uint8_t>(O);
        O += 3u * n;
    }
    else
    {
        if (B != 0u)
        {
            texRows(rd(c + 0x84u));
            B = 0u;
        }
        // FUN_0020E840
        head(4u, 2u);
        reg(32, sx(c[0xF2]) | 0x5000Cu, 0x47u, O + 1u);
        reg(48, 0xFFFFFFFF000800E0ull, 0x4Cu, O + 2u);
        put(64, n, 2);
        put(68, 0x300E4000u, 4);
        put(72, 0x512u, 2);
        put(76, O + 3u, 2);
        q += 80u;
        O += 4u;
        A += 4u;
        head(2u, 1u);
        put(28, O + 3u * n, 2);
        reg(32, (c[0xFF] == 0u ? 0ull : static_cast<uint64_t>(rd(c + 0x108u)) << 32) | 0x800E0u, 0x4Cu, O + 3u * n + 1u);
        last = q + 16u;
        q += 48u;
        A += 2u;
        offsets[0] = static_cast<uint8_t>(O);
        O += 3u * n + 2u;
    }
    p.mat[last + 1u] |= 0x80u;
    if (O > 0x15Cu)
        return false;
    p.matBytes = q;
    put(0, 0x60000000u, 8);
    put(8, 0u, 8);
    q += (q & 16u) ? 16u : 32u;
    p.matQw = q >> 4;
    p.ctxB = static_cast<uint8_t>(B);
    p.ctx24 = A;
    p.ctxO = static_cast<uint16_t>(O);
    uint64_t k = kind + 1u;
    auto mix = [&](uint64_t v)
    {
        k = (k ^ v) * 0x9E3779B97F4A7C15ull;
        k ^= k >> 32;
    };
    for (const uint64_t v : {static_cast<uint64_t>(c[0x0B]), static_cast<uint64_t>(c[0xFF]), static_cast<uint64_t>(rd(c + 0x108u)), static_cast<uint64_t>(c[0xFC]),
                             static_cast<uint64_t>(c[0x80]), rd64(0xB8u), rd64(0xA8u), static_cast<uint64_t>(c[0xFD]), static_cast<uint64_t>(c[0xF0]), static_cast<uint64_t>(c[0xFE]),
                             static_cast<uint64_t>(c[0xF8]), rd64(0x100u), rd64(0xB0u), static_cast<uint64_t>(c[0xF2]), static_cast<uint64_t>(rd(c + 0x84u)),
                             static_cast<uint64_t>(rd(c + 0x90u)), static_cast<uint64_t>(w(kTextures))})
        mix(v);
    p.matKey = k | 1u;
    return true;
}

bool kindsOn()
{
    static const bool s_on = []() { const char *v = std::getenv("PS2X_MODEL_ITEMS_KINDS"); return !v || std::atoi(v) != 0; }();
    return s_on;
}

template <bool H>
bool Draw::plan(Plan &p)
{
    const uint32_t ctxAt = w(kContext);
    if ((ctxAt >> 28) != 7u)
        return why(1);
    uint8_t *const c = m_ctx = at(ctxAt);
    const uint32_t kind = c[0x10C];
    const bool written = kind == 0u || kind == 2u || kind == 4u; // (the registers written per strip)
    if (kind != 1u && kind != 5u && !(written && kindsOn()))
        return why(2);
    const uint32_t reader = rd(at(w(kReader) + 4u)) & 0x1FFFFFFu;
    if (rd(m_ram + reader) != kReaderVtable)
        return why(3);
    m_bucket = w(kBucket);
    const uint32_t meshHead = rd(m_ram + reader + 0x14u) & 0x1FFFFFFu;
    const uint32_t n = m_ram[meshHead + 0x14u], qwc = m_ram[meshHead + 0x16u], bones = m_ram[meshHead + 0x17u];
    if (n < 3u || n > model::kMaxVerts || qwc == 0u)
        return why(4);
    p.constants = rd(c + 0x1Cu);
    bool skinnedVariant = false;
    {
        // (the variant, as buildCommand finds it from the block's header; one it does not draw goes the game's way)
        const uint8_t *const q = at(p.constants);
        const uint32_t h3 = rd(q + 0x40u) & 0xFFFFu, flags = rd(q + 0x44u) & 0xFFFFu;
        const uint32_t variant = (flags & 2u) ? model::kUnlit : (flags & 4u) ? model::kSkinnedLit : (flags & 8u) ? model::kSkinnedLight
                               : (flags & 0x10u) ? model::kLit : (flags & 0x20u) ? model::kLight : (h3 & 1u) ? model::kFullSkinned : model::kFull;
        if (((g_legendiaModelPath.load(std::memory_order_relaxed) >> variant) & 1u) == 0u ||
            ((variant == model::kFull || variant == model::kFullSkinned) && ((h3 & 4u) != 0u) != (kind == 4u)))
            return why(5);
        if (written)
        {
            // (the passes buildCommand finds for these kinds: the header's words 5 and 6 must choose them)
            const uint32_t h5 = rd(q + 0x48u) & 0xFFFFu, h6 = rd(q + 0x4Cu) & 0xFFFFu;
            const bool one = (h6 & 2u) != 0u;
            if ((variant != model::kFull && variant != model::kFullSkinned) ||
                (kind == 0u ? one || h6 == 0u || (h5 != 1u && h5 != 2u) || (c[0xF0] & 4u) != 0u : kind == 4u ? one || h5 != 1u || (c[0xF0] & 4u) != 0u : !one && h6 == 0u))
                return why(5);
        }
        skinnedVariant = variant == model::kSkinnedLight || variant == model::kSkinnedLit || variant == model::kFullSkinned;
    }
    model::ItemEntry &s = p.strip;
    s.type = model::kEntryStrip;
    s.kind = static_cast<uint8_t>(kind);
    s.n = static_cast<uint8_t>(n);
    s.qwc = static_cast<uint16_t>(qwc);
    s.a = rd(m_ram + reader + 4u) + rd(m_ram + meshHead + 0x10u);
    const uint32_t parity = c[0x0A] ^ 1u;
    uint32_t cost = K<H>(190u) + K<H>(37u) + K<H>(125u) + K<H>(37u) + K<H>(102u) + K<H>(37u) + K<H>(76u);
    uint32_t open = 14u; // eighths of the block being collected (0x144CB0)
    if (w(kSkinned) == 0u)
    {
        cost += K<H>(39u);
        if (w(kOneMatrix) == 0u)
        {
            s.b = rd(c + 0x30u);
            cost += K<H>(89u);
            if (w(kMatrixSent + parity * 4u) == 0u)
            {
                cost += K<H>(273u);
                p.sentSet = true;
                p.sentFlag = 1u;
            }
        }
        else
        {
            s.b = w(kOneMatrixAt);
            cost += K<H>(259u);
            p.sentSet = true;
        }
    }
    else
    {
        cost += K<H>(34u);
        const uint8_t *const list = m_ram + meshHead + 0x18u;
        if (w(kBoneMode) == 1u)
        {
            if (bones == 0u || bones > 8u)
                return why(6);
            cost += K<H>(74u) + K<H>(37u) + K<H>(83u) + K<H>(32u) + K<H>(38u) + K<H>(29u) + K<H>(29u) + K<H>(27u + 304u) + (bones - 1u) * K<H>(304u) + K<H>(25u);
            open = 0u;
            s.bones = static_cast<uint8_t>(bones);
            s.b = rd(c + 0x20u);
            std::memcpy(s.bone, list, bones);
        }
        else
        {
            cost += K<H>(60u) + K<H>(37u) + K<H>(83u) + K<H>(32u) + K<H>(43u);
            p.sentSet = true;
            if (bones == 1u)
            {
                s.b = rd(c + 0x20u) + list[0] * model::kMatrixBytes;
                cost += K<H>(323u);
            }
            else
            {
                cost += K<H>(39u);
                if (w(kOneMatrix) == 0u)
                {
                    s.b = rd(c + 0x30u);
                    open += 262u;
                    p.sentFlag = 1u;
                }
                else
                {
                    s.b = w(kOneMatrixAt);
                    cost += K<H>(273u);
                }
            }
        }
    }
    if (skinnedVariant != (s.bones != 0u)) // (a program that reads what another strip left)
        return why(7);
    cost += K<H>(open + 144u) + K<H>(18u);

    // FUN_0020FE10: the material's registers.
    const uint32_t entryB = c[0x0B];
    uint8_t offsets[4] = {c[0], 0u, 0u, 1u};
    cost += K<H>(41u) + K<H>(96u);
    if (written)
    {
        // (which of FUN_0020FE10's branches run; their cost is the path's own, Places::extra)
        if (H)
            for (const uint64_t v : {static_cast<uint64_t>(kind + 16u), static_cast<uint64_t>(entryB != 0u), static_cast<uint64_t>(c[0xFF] != 0u), static_cast<uint64_t>(c[0xFE] != 0u)})
            {
                s_path = (s_path ^ v) * 0x9E3779B97F4A7C15ull;
                s_path ^= s_path >> 32;
            }
        p.learned = true;
        s.way = 0u;
        offsets[1] = c[1];
        offsets[2] = c[2];
        if (!material(p, kind, n, offsets))
            return why(4);
        s.pad2 = p.ctx24 & 0x3FFu; // (the list's end mark)
    }
    else if (kind == 1u)
    {
        cost += K<H>(1391u);
        p.list = w(kListTexture);
        s.way = 1u;
        offsets[1] = 0x46u;
        offsets[2] = static_cast<uint8_t>(3u * n + 0x50u);
        p.ctxB = 1u;
        p.ctx24 = 0x8138u;
    }
    else
    {
        p.ctxB = 0u;
        p.ctx24 = entryB != 0u ? 0x812Eu : 0x8129u;
        s.way = entryB != 0u ? 1u : 0u;
        p.list = w(entryB != 0u ? kListTexture : kListPlain);
        cost += K<H>(53u) + (entryB != 0u ? K<H>(596u + 18u) : K<H>(593u) + K<H>(18u));
        offsets[1] = entryB != 0u ? 0x46u : 0x41u;
        offsets[2] = c[2];
    }
    std::memcpy(&s.offsets, offsets, 4);

    const bool first = c[0x80] == 1u, second = c[0x8C] == 1u;
    p.cost = cost;
    if (c[4] != 0u) // FUN_001456F0: the texture goes in while VU1 works on the block
    {
        p.cost += K<H>(57u) + (first ? K<H>(20u) : K<H>(34u) + (second ? K<H>(20u) : 0u));
        p.cost += K<H>(34u);
        if (!first && !second)
            p.cost += K<H>(615u) + K<H>(25u);
        else
        {
            offsets[3] = 0u;
            p.cost += K<H>(671u);
            if (first)
            {
                p.cost += K<H>(18u) + K<H>(87u) + K<H>(48u) + K<H>(18u);
                const uint32_t palette = rd(c + 0x88u);
                texture<H>(p, rd(c + 0x84u), 0u, palette, true);
                p.cost += palette == 0u ? K<H>(25u) + K<H>(25u) : K<H>(14u + 25u);
            }
            p.cost += K<H>(62u);
            if (second)
            {
                p.cost += K<H>(18u) + K<H>(87u) + K<H>(18u);
                texture<H>(p, rd(c + 0x90u), 1u, 0u, true);
                p.cost += K<H>(39u);
            }
            p.cost += K<H>(227u + 25u);
        }
        p.cost += K<H>(18u) + K<H>(14u + 180u);
    }
    else // FUN_001459C0: the texture first
    {
        p.cost += K<H>(62u);
        if (first)
        {
            p.cost += K<H>(148u) + K<H>(87u) + K<H>(48u) + K<H>(18u);
            const uint32_t palette = rd(c + 0x88u);
            texture<H>(p, rd(c + 0x84u), 0u, palette, false);
            p.cost += palette == 0u ? K<H>(25u) + K<H>(25u) : K<H>(14u + 25u);
        }
        p.cost += K<H>(62u);
        if (second)
        {
            p.cost += K<H>(148u) + K<H>(87u) + K<H>(18u);
            texture<H>(p, rd(c + 0x90u), 1u, 0u, false);
            p.cost += K<H>(39u);
        }
        p.cost += K<H>(652u) + K<H>(32u) + K<H>(25u) + K<H>(180u);
    }
    p.cost += K<H>(435u) + K<H>(74u);
    s.pad = offsets[3]; // (the byte the game's function leaves in the context)
    return true;
}

// The item being written: strips go to its end while nothing else has come after it.
struct OpenItem
{
    uint32_t tag = 0, next = 0, bucket = 0, constants = 0, strips = 0;
    uint64_t list[2] = {}; // per way: the register list, or the key of the registers written per strip
    uint64_t chains = 0;
} s_open;

void Draw::commit(const Plan &p)
{
    uint8_t *const c = m_ctx;
    const uint32_t lastAt = kLastTag + m_bucket * 4u;
    uint32_t cursor = w(kCursor);
    auto put = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
    {
        uint8_t *const d = at(cursor);
        wr(d, w0);
        wr(d + 4, w1);
        wr(d + 8, w2);
        wr(d + 12, w3);
        cursor += 16u;
    };
    OpenItem &o = s_open;
    const bool more = p.callCount == 0u && o.tag != 0u && o.chains == g_legendiaVif1Kicks && o.bucket == m_bucket && o.constants == p.constants &&
                      w(lastAt) == o.next && cursor == o.next + 16u && o.strips < 1000u;
    if (!more)
    {
        wr(at(w(lastAt)) + 4, cursor & 0x0FFFFFFFu);
        for (uint32_t i = 0; i < p.callCount; ++i)
            put(0x50000000u, p.calls[i] & 0x0FFFFFFFu, 0u, 0u);
        o = OpenItem{};
        o.tag = cursor;
        o.bucket = m_bucket;
        o.constants = p.constants;
        o.chains = g_legendiaVif1Kicks;
        cursor += 16u;
    }
    else
        cursor = o.next;
    const uint32_t way = p.strip.way;
    const uint64_t listKey = p.learned ? p.matKey : p.list;
    if (o.list[way] != listKey)
    {
        uint32_t list = p.list;
        if (p.learned)
        {
            // The registers written for this strip, in the item itself.
            model::ItemEntry l{};
            l.type = model::kEntryList;
            l.a = p.matQw;
            std::memcpy(at(cursor), &l, sizeof(l));
            cursor += sizeof(l);
            list = cursor;
            std::memcpy(at(cursor), p.mat, p.matQw * 16u);
            cursor += p.matQw * 16u;
        }
        model::ItemEntry h{};
        h.type = model::kEntryHead;
        h.way = static_cast<uint8_t>(way);
        h.kind = p.strip.kind;
        h.a = list;
        h.b = p.constants;
        std::memcpy(at(cursor), &h, sizeof(h));
        cursor += sizeof(h);
        o.list[way] = listKey;
    }
    std::memcpy(at(cursor), &p.strip, sizeof(p.strip));
    cursor += sizeof(p.strip);
    ++o.strips;
    uint8_t *const tag = at(o.tag);
    wr(tag, 0x10000000u | ((cursor - o.tag - 16u) >> 4));
    wr(tag + 4, 0u);
    wr(tag + 8, model::kItemMark);
    wr(tag + 12, o.strips);
    o.next = cursor;
    put(0x20000000u, (w(kBucketEntry) + 16u) & 0x0FFFFFFFu, 0u, 0u);
    wr(m_ram + lastAt, o.next);
    wr(m_ram + kCursor, cursor);

    // What the game's function leaves.
    const uint32_t parity = c[0x0A] ^ 1u;
    c[0x0A] = static_cast<uint8_t>(parity);
    wr(c + 0x10u, p.strip.a);
    c[9] = p.strip.n;
    wr(c + 0x0Cu, p.strip.qwc);
    if (p.sentSet)
        wr(m_ram + kMatrixSent + parity * 4u, p.sentFlag);
    c[0] = static_cast<uint8_t>(p.strip.offsets);
    c[1] = static_cast<uint8_t>(p.strip.offsets >> 8);
    c[2] = static_cast<uint8_t>(p.strip.offsets >> 16);
    c[3] = p.strip.pad;
    c[0x0B] = p.ctxB;
    wr(c + 0x24u, p.ctx24);
    if (p.learned)
        std::memcpy(c + 0x10Eu, &p.ctxO, 2);
    if (p.textureSet)
    {
        wr(m_ram + kTexture, p.texture);
        wr(m_ram + kTextureEntry, w(kTextures) + p.texture * 0x18u);
    }
    for (uint32_t pass = 0; pass < 2u; ++pass)
        if (p.held[pass].set)
        {
            wr(m_ram + kTexHeld + pass * 0x1040u + m_bucket * 4u, p.held[pass].texture);
            m_ram[kPaletteHeld + pass * 0x410u + m_bucket] = p.held[pass].palette;
        }
    if (c[0x80] == 1u)
        c[0x80] = 0u;
    if (c[0x8C] == 1u)
        c[0x8C] = 0u;
    m_ram[kTagBuffer] ^= 1u;
    wr(m_ram + kTagCursor, w(kTagBuffers + m_ram[kTagBuffer] * 4u));
}

bool Draw::same(const Plan &p, uint32_t cursor, const char *&what) const
{
    const uint8_t *const c = m_ctx;
    auto is = [&](bool ok, const char *name)
    {
        if (!ok)
            what = name;
        return ok;
    };
    if (!is(rd(c + 0x10u) == p.strip.a && c[9] == p.strip.n && rd(c + 0x0Cu) == p.strip.qwc, "mesh"))
        return false;
    if (!is(c[0] == (p.strip.offsets & 0xFFu) && c[1] == ((p.strip.offsets >> 8) & 0xFFu) && c[2] == ((p.strip.offsets >> 16) & 0xFFu) && c[3] == p.strip.pad, "offsets"))
        return false;
    if (!is(c[0x0B] == p.ctxB && rd(c + 0x24u) == p.ctx24, "registers"))
        return false;
    if (p.learned)
    {
        uint16_t o;
        std::memcpy(&o, c + 0x10Eu, 2);
        if (!is(o == p.ctxO, "the packet's count"))
            return false;
    }
    if (!is(!p.sentSet || w(kMatrixSent + c[0x0A] * 4u) == p.sentFlag, "matrix sent"))
        return false;
    if (!is(!p.textureSet || (w(kTexture) == p.texture && w(kTextureEntry) == w(kTextures) + p.texture * 0x18u), "texture"))
        return false;
    for (uint32_t pass = 0; pass < 2u; ++pass)
        if (p.held[pass].set && !is(w(kTexHeld + pass * 0x1040u + m_bucket * 4u) == p.held[pass].texture && m_ram[kPaletteHeld + pass * 0x410u + m_bucket] == p.held[pass].palette, "texture held"))
            return false;
    if (p.learned)
    {
        // The registers it wrote: the same bytes somewhere in its tags (where the game's function writes them).
        uint32_t best = 0;
        for (uint32_t a = cursor; a + p.matBytes <= w(kCursor); a += 16u)
        {
            const uint8_t *const g = at(a);
            uint32_t i = 0;
            while (i < p.matBytes && (g[i] & p.matMask[i]) == p.mat[i])
                ++i;
            if (i == p.matBytes)
                return true;
            best = std::max(best, i);
        }
        s_matDiff = best;
        return is(false, "the registers written");
    }
    // The tags it wrote at `cursor`: every address the item would hold, in the game's order.
    uint32_t calls = 0, bones = 0;
    bool list = false, constants = false, mesh = false, matrix = false;
    for (uint32_t a = cursor, tags = 0; a < w(kCursor) && tags < 64u; ++tags)
    {
        const uint8_t *const t = at(a);
        const uint32_t id = rd(t) >> 28, qwc = rd(t) & 0xFFFFu, addr = rd(t + 4);
        auto to = [&](uint32_t x) { return addr == (x & 0x0FFFFFFFu); };
        if (id == 5u)
        {
            if (calls < p.callCount && to(p.calls[calls]))
                ++calls;
            else if (to(p.list) && !list)
                list = true;
            else
                return is(false, "a list");
        }
        else if (id == 3u)
        {
            if (to(p.constants))
                constants = qwc == 6u;
            else if (to(p.strip.a))
                mesh = qwc == p.strip.qwc;
            else if (p.strip.bones == 0u && to(p.strip.b))
                matrix = qwc == 7u;
            else if (bones < p.strip.bones && to(p.strip.b + p.strip.bone[bones] * model::kMatrixBytes))
                ++bones;
            else
                return is(false, "a reference");
        }
        a += 16u + (id == 1u ? qwc * 16u : 0u);
    }
    return is(calls == p.callCount && list && constants && mesh && bones == p.strip.bones, "references left out") &&
           is(p.strip.bones != 0u || matrix || !p.sentSet || p.sentFlag == 0u, "matrix");
}

// A strip goes the game's way: when it is the open item's material it may rely on the matrix the game sent with the
// strips before it, which the item then puts into VU1 memory after all.
void leaveMatrix(uint8_t *ram)
{
    if (s_open.tag != 0u && s_open.chains == g_legendiaVif1Kicks)
    {
        uint8_t *const strips = ram + (s_open.tag & 0x1FFFFFFu) + 12u;
        wr(strips, rd(strips) | 0x80000000u);
    }
    s_open.tag = 0u;
}

bool itemsOn()
{
    static const bool s_on = []()
    {
        auto set = [](const char *n) { const char *v = std::getenv(n); return v && std::atoi(v) != 0; };
        const char *v = std::getenv("PS2X_MODEL_ITEMS");
        return (!v || std::atoi(v) != 0) && set("PS2X_PC_MODEL_SKIP") && (!std::getenv("PS2X_GS_DUMP") || set("PS2X_PC_MODEL_SKIP_DUMP"));
    }();
    return s_on;
}

enum Count
{
    kTaken,
    kItems,
    kWithLists,
    kOtherKind,
    kNoRoom,
    kInside,
    kDue,
    kCounts
};
uint64_t s_count[kCounts];
uint64_t s_whyCount[8], s_kindCount[16]; // (the log: why a strip went the game's way, and the kinds not taken)
bool s_inside = false; // the game's own function is running from here (to note its checkpoints, or the check)

// ---- The checkpoints inside a call ----
// The EE's time is charged at checkpoints (calls and backward jumps of the generated code). While none of them can
// decide anything (the checkpoint's room, ps2_memory.h), a call taken here charges its whole cost at once. When one
// inside the call could decide (the IOP's batch, a timer, an event, the time slice: about 7 % of the calls), the
// charges are made as the game's function makes them: the same cycles at the same checkpoints, so the scheduler
// decides at the same cycle with the same state. Where the checkpoints lie follows from the path through the
// function (s_path), and is noted the first time that path meets a checkpoint that may decide: that once the game's
// own function runs, with every checkpoint traced (EeCpTrace). If a checkpoint inside is due (an interrupt, a thread
// switch), the thread unwinds as the generated code does and goes on at kResume, where the rest is charged; the
// strip is already in the item, which nothing the game runs in between reads.
// PS2X_MODEL_ITEMS_INSIDE=0: such calls go the game's way, as before 2026-12-19.
constexpr uint32_t kResume = 0x144624u; // (inside FUN_00144620, not an entry of the generated code)
struct Places
{
    uint64_t key = 0;
    uint8_t state = 0; // 0: free, 1: known, 2: not usable (more checkpoints than fit, or the cost did not add up)
    uint8_t n = 0;
    uint32_t extra = 0;           // a path with p.learned: the cycles the plan's cost lacks
    bool unwinds = false;         // the game's function comes back through the dispatcher (runTraced): the call ends so
    uint32_t at[EeCpTrace::kMax]; // cycles from the call's start to each checkpoint
};
constexpr uint32_t kPlaceSlots = 2048u;
Places s_places[kPlaceSlots];
uint32_t s_placesUsed = 0;
Places *placesFor(uint64_t key)
{
    for (uint32_t i = static_cast<uint32_t>(key >> 40) & (kPlaceSlots - 1u), tries = 0; tries < 16u; i = (i + 1u) & (kPlaceSlots - 1u), ++tries)
    {
        Places &e = s_places[i];
        if (e.state != 0u && e.key == key)
            return &e;
        if (e.state == 0u)
        {
            if (s_placesUsed >= kPlaceSlots / 2u)
                return nullptr;
            e.key = key;
            return &e;
        }
    }
    return nullptr;
}
struct Pending
{
    bool used = false;
    int thread = 0;
    const Places *places = nullptr;
    uint32_t next = 0, prev = 0, cost = 0;
} s_pending[8];
Pending *pendingFree()
{
    for (Pending &w : s_pending)
        if (!w.used)
            return &w;
    return nullptr;
}

// The call's cycles from checkpoint `next` on. Ends with the call over (ctx->pc is the return address), or with a
// checkpoint due and the thread to go on at kResume.
void chargeInside(R5900Context *ctx, PS2Runtime *runtime, const Places *places, uint32_t next, uint32_t prev, uint32_t cost)
{
    for (uint32_t i = next; i < places->n; ++i)
    {
        runtime->m_eeBlockCycles += places->at[i] - prev;
        prev = places->at[i];
        if (runtime->eeCheckpointDue(0u))
        {
            // (One was free when the call was taken. A thread holds at most one: an entry of this thread's that is
            // still there belongs to a thread that ended inside a call, and its place is taken.)
            const int thread = runtime->eeScheduler().currentThreadId();
            Pending *w = pendingFree();
            for (Pending &old : s_pending)
                if (old.used && old.thread == thread)
                    w = &old;
            if (w != nullptr)
            {
                *w = {true, thread, places, i + 1u, prev, cost};
                ++s_count[kDue];
                ctx->pc = kResume;
                return;
            }
        }
    }
    runtime->m_eeBlockCycles += cost - prev;
    ctx->pc = GPR_U32(ctx, 31);
    if (places->unwinds)
        g_legendiaEeYield = true;
}

void modelResume(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
{
    const int thread = runtime->eeScheduler().currentThreadId();
    for (Pending &w : s_pending)
        if (w.used && w.thread == thread)
        {
            const Pending now = w;
            w.used = false;
            chargeInside(ctx, runtime, now.places, now.next, now.prev, now.cost);
            return;
        }
    std::fprintf(stderr, "[model items] a thread came back to a call that is not open (thread %d)\n", thread);
    ctx->pc = GPR_U32(ctx, 31);
}

uint64_t pathKey(Draw &d, const Plan &p, uint32_t interrupt)
{
    Plan again;
    s_path = 0u;
    (void)d.plan<true>(again);
    uint64_t k = s_path;
    for (const uint64_t v : {static_cast<uint64_t>(p.strip.bones), static_cast<uint64_t>(interrupt), static_cast<uint64_t>(p.cost)})
    {
        k = (k ^ v) * 0x9E3779B97F4A7C15ull;
        k ^= k >> 32;
    }
    return k;
}

// The game's own function for this call, with its checkpoints traced. True: it ran to its end and `t` holds every
// checkpoint (the cycles from the call's start).
uint64_t s_measured = 0; // what the last traced call cost
bool s_unwound = false;  // ... and whether it came back through the dispatcher
constexpr uint32_t kLearn = ~0u; // (runTraced's cost: not known, s_measured is taken)
bool runTraced(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, EeCpTrace &t, uint32_t cost)
{
    ps2EeCpSync(); // the room closed: every checkpoint of the call is seen (and none opens it while the trace is on)
    const uint64_t entry = runtime->m_eeBlockCycles;
    const uint32_t ra = GPR_U32(ctx, 31);
    t.n = 0u;
    t.sum = 0u;
    g_eeCpTrace = &t;
    s_inside = true;
    runtime->lookupFunction(0x144620u)(rdram, ctx, runtime);
    // A call made from a branch of FUN_0020FE10's jump table that the generated code cannot go on from (kind 4,
    // 0x20F7FC) comes back with the callers unwound, and EeScheduler's loop runs the rest piece by piece, with its
    // own checkpoint before each. That loop's part is done here, so the trace holds those checkpoints too; a call
    // taken for such a path ends with the callers unwound as well (Places::unwinds), and the loop goes on as after
    // the game's function.
    s_unwound = false;
    for (uint32_t i = 0; ctx->pc != ra && ctx->pc != 0u && !g_legendiaEeYield && i < 64u; ++i)
    {
        const PS2Runtime::RecompiledFunction fn = runtime->lookupFunction(ctx->pc);
        s_unwound = true;
        if (runtime->eeCheckpointDue(0u))
            break;
        fn(rdram, ctx, runtime);
    }
    s_inside = false;
    g_eeCpTrace = nullptr;
    if (ctx->pc != ra || g_legendiaEeYield)
        return false; // (a checkpoint was due: the rest of the call runs later, unseen)
    s_measured = t.sum + runtime->m_eeBlockCycles - entry;
    if (t.n > EeCpTrace::kMax || (cost != kLearn && s_measured != cost))
    {
        t.n = EeCpTrace::kMax + 1u;
        return true;
    }
    for (uint32_t i = 0; i < t.n; ++i)
        t.at[i] -= entry;
    return true;
}
// After a traced call that ran to its end: the callers unwind when they would have after the game's function.
inline void endTraced(const R5900Context *ctx, uint32_t ra)
{
    if (s_unwound && ctx->pc == ra)
        g_legendiaEeYield = true;
}

void note(Places &e, const EeCpTrace &t, uint32_t extra = 0u)
{
    ++s_placesUsed;
    e.extra = extra;
    e.unwinds = s_unwound;
    if (t.n > EeCpTrace::kMax)
    {
        e.state = 2u;
        return;
    }
    e.state = 1u;
    e.n = static_cast<uint8_t>(t.n);
    for (uint32_t i = 0; i < t.n; ++i)
        e.at[i] = static_cast<uint32_t>(t.at[i]);
}
} // namespace

// True: the hook at `address` was this one (the function's call is taken over when ctx->pc was changed).
bool legendiaModelDrawHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (address != 0x80144620u)
        return false;
    if (s_inside || !itemsOn() || g_legendiaModelPath.load(std::memory_order_relaxed) == 0u || legendia_shadow::active())
        return true;
    Draw d(rdram, runtime->memory().getScratchpad());
    Plan p;
    static const bool s_log = std::getenv("PS2X_MODEL_ITEMS_LOG") != nullptr;
    if (s_log)
    {
        static uint64_t s_at = 0;
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (vb / 600u != s_at / 600u)
        {
            s_at = vb;
            std::fprintf(stderr, "[model items] vb=%llu strips taken=%llu (through a checkpoint=%llu, one due inside=%llu) in items=%llu with texture lists=%llu the game's way: other kind=%llu checkpoints not known=%llu paths known=%u\n",
                         (unsigned long long)vb, (unsigned long long)s_count[kTaken], (unsigned long long)s_count[kInside], (unsigned long long)s_count[kDue], (unsigned long long)s_count[kItems], (unsigned long long)s_count[kWithLists],
                         (unsigned long long)s_count[kOtherKind], (unsigned long long)s_count[kNoRoom], s_placesUsed);
            if (s_count[kOtherKind] != 0u)
            {
                std::fprintf(stderr, "[model items]   not taken, why (0: the DMA interrupt has a handler, 1: the context, 2: the kind, 3: the reader, 4: the mesh, 5: the variant, 6: the bones, 7: reads what another strip left):");
                for (uint32_t i = 0; i < 8u; ++i)
                    std::fprintf(stderr, " %llu", (unsigned long long)s_whyCount[i]);
                std::fprintf(stderr, "; kinds:");
                for (uint32_t i = 0; i < 16u; ++i)
                    if (s_kindCount[i] != 0u)
                        std::fprintf(stderr, " %u=%llu", i, (unsigned long long)s_kindCount[i]);
                std::fprintf(stderr, "\n");
            }
            std::memset(s_count, 0, sizeof(s_count));
            std::memset(s_whyCount, 0, sizeof(s_whyCount));
            std::memset(s_kindCount, 0, sizeof(s_kindCount));
        }
    }
    // The scratchpad DMA's interrupt, which has nothing to run.
    const uint32_t interrupt = runtime->eeScheduler().idleDmacIrqCycles(8u);
    if (interrupt == ~0u || !d.plan<false>(p))
    {
        leaveMatrix(rdram);
        ++s_count[kOtherKind];
        if (s_log)
        {
            ++s_whyCount[interrupt == ~0u ? 0u : s_why & 7u];
            if (interrupt != ~0u && s_why == 2u)
            {
                const uint32_t c = rd(rdram + kContext);
                ++s_kindCount[runtime->memory().getScratchpad()[(c & 0x3FFFu) + 0x10Cu] & 15u];
            }
        }
        return true;
    }
    p.cost += interrupt;
    static const bool s_check = std::getenv("PS2X_MODEL_ITEMS_CHECK") != nullptr;
    if (s_check)
    {
        // The game's function runs and nothing is taken: what it left, what it cost and where its checkpoints lay are
        // compared with the plan and with what was noted for the path.
        static uint64_t s_n = 0, s_bad = 0, s_placesBad = 0, s_placesSame = 0;
        const uint64_t key = pathKey(d, p, interrupt);
        const uint32_t ra = GPR_U32(ctx, 31), cursor = rd(rdram + kCursor), base = p.cost;
        ps2EeCpSync();
        const uint64_t before = g_eeCpAcc + runtime->m_eeBlockCycles, folded = g_eeCpFolded;
        EeCpTrace t;
        const bool whole = runTraced(rdram, ctx, runtime, t, p.learned ? kLearn : p.cost);
        const bool unwound = whole && s_unwound;
        const uint64_t after = g_eeCpAcc + runtime->m_eeBlockCycles + (g_eeCpFolded - folded) + t.sum;
        const char *what = nullptr;
        const bool same = d.same(p, cursor, what) && ctx->pc == ra;
        ++s_n;
        Places *const e = whole ? placesFor(key) : nullptr;
        if (p.learned) // (the first call of a path gives the part of the cost the plan lacks; the others must agree)
            p.cost = e != nullptr && e->state != 0u ? base + e->extra : static_cast<uint32_t>(s_measured);
        if (whole && (!same || t.sum + runtime->m_eeBlockCycles - before != p.cost) && s_bad++ < 40u)
            std::fprintf(stderr, "[model items check] MISMATCH %s kind=%u way=%u bones=%u calls=%u cost %llu / %u pc=%x (registers the same for %u of %u bytes)\n", what ? what : "cost", p.strip.kind,
                         p.strip.way, p.strip.bones, p.callCount, (unsigned long long)(t.sum + runtime->m_eeBlockCycles - before), p.cost, ctx->pc, s_matDiff, p.matBytes);
        (void)after;
        if (whole)
        {
            if (e != nullptr && e->state == 0u)
                note(*e, t, p.learned ? static_cast<uint32_t>(s_measured) - base : 0u);
            else if (e != nullptr)
            {
                bool equal = e->state == 1u ? t.n == e->n : t.n > EeCpTrace::kMax;
                for (uint32_t i = 0; equal && e->state == 1u && i < t.n; ++i)
                    equal = e->at[i] == t.at[i];
                ++(equal ? s_placesSame : s_placesBad);
                if (!equal && s_placesBad <= 40u)
                    std::fprintf(stderr, "[model items check] PLACES differ for one path: %u / %u checkpoints, kind=%u way=%u bones=%u cost=%u\n", t.n, e->n, p.strip.kind, p.strip.way, p.strip.bones, p.cost);
            }
        }
        if (unwound)
            endTraced(ctx, ra);
        if ((s_n % 200000u) == 0u)
            std::fprintf(stderr, "[model items check] checked=%llu mismatches=%llu paths=%u places the same=%llu differ=%llu\n", (unsigned long long)s_n, (unsigned long long)s_bad, s_placesUsed,
                         (unsigned long long)s_placesSame, (unsigned long long)s_placesBad);
        return true;
    }
    const Places *places = nullptr;
    extern int g_legendiaNoYield;
    Places *known = nullptr;
    if (p.learned)
    {
        // The path's entry has the rest of the cost. A path met for the first time goes the game's way, traced.
        known = g_legendiaNoYield == 0 && g_eeCpTrace == nullptr ? placesFor(pathKey(d, p, interrupt)) : nullptr;
        if (known == nullptr || known->state != 1u)
        {
            leaveMatrix(rdram);
            ++s_count[kOtherKind];
            if (known != nullptr && known->state == 0u)
            {
                const uint32_t base = p.cost;
                EeCpTrace t;
                const uint32_t ra = GPR_U32(ctx, 31);
                if (runTraced(rdram, ctx, runtime, t, kLearn))
                {
                    note(*known, t, static_cast<uint32_t>(s_measured) - base);
                    endTraced(ctx, ra);
                }
            }
            return true;
        }
        p.cost += known->extra;
    }
    if (g_eeCpAcc + runtime->m_eeBlockCycles + p.cost >= g_eeCpLimit)
    {
        // A checkpoint inside the call may decide.
        static const bool s_on = []() { const char *v = std::getenv("PS2X_MODEL_ITEMS_INSIDE"); return !v || std::atoi(v) != 0; }();
        static const bool s_resume = s_on && runtime->addNativeEntry(kResume, modelResume);
        Places *const e = !(s_resume && g_legendiaNoYield == 0 && g_eeCpTrace == nullptr && pendingFree() != nullptr) ? nullptr : p.learned ? known : placesFor(pathKey(d, p, interrupt));
        if (e == nullptr || e->state != 1u)
        {
            leaveMatrix(rdram);
            ++s_count[kNoRoom];
            if (e != nullptr && e->state == 0u)
            {
                EeCpTrace t;
                if (runTraced(rdram, ctx, runtime, t, p.cost))
                    note(*e, t);
            }
            return true;
        }
        places = e;
    }
    d.commit(p);
    ++s_count[kTaken];
    s_count[kItems] += s_open.strips == 1u ? 1u : 0u;
    s_count[kWithLists] += p.callCount != 0u ? 1u : 0u;
    if (places != nullptr)
    {
        ++s_count[kInside];
        chargeInside(ctx, runtime, places, 0u, 0u, p.cost);
        return true;
    }
    runtime->m_eeBlockCycles += p.cost;
    ctx->pc = GPR_U32(ctx, 31);
    if (known != nullptr && known->unwinds)
        g_legendiaEeYield = true;
    return true;
}
