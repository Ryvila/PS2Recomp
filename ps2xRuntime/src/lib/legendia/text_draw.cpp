// [legendia] The text taken over where the game draws it (docs/journal/pc-renderer.md "The text taken over where the game
// draws it"). FUN_0022E460(font, char, x, y) draws one letter: it clears a 64 x 64 texture in GS memory, copies the
// letter's picture there, loads its palette and draws one to some twenty rectangles with it, every frame for every letter.
// Here the letter becomes its picture's number and the rectangles (gs/pc/text/text_item.h), letters after one
// another in one item.
//
// The font object is left as the game's own function leaves it and the EE time is the same cycle for cycle (the generated
// code's blocks along the path the game's function takes). The start and the end of a run of text (FUN_0022E280,
// FUN_0022FEE0: the registers the text is drawn with) are the game's own.
//
// Goes the game's way: the fonts with 8-bit or 32-bit pictures, and a letter too big for a cell of the atlas.
// PS2X_TEXT_ITEMS=0: everything does. PS2X_TEXT_ITEMS_CHECK=1: the game's function runs too, and what it wrote and what
// it cost are compared (nothing is taken). PS2X_TEXT_ITEMS_EXACT=1: see the hook. PS2X_TEXT_ITEMS_LOG=1: counts per 600
// vblanks.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

#include "../gs/pc/text/text_item.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
extern uint64_t g_legendiaVif1Kicks; // VIF1 chains started (ps2_model_items.cpp)
extern uint64_t g_eeCpFolded;        // raw cycles charged by closing the checkpoint room (EeScheduler.cpp)
extern int g_legendiaNoYield;        // the generated code's checkpoints only count (ps2_runtime.cpp)
namespace legendia_shadow
{
bool active();
}

namespace
{
namespace text = ps2x::text;

constexpr uint32_t kRepeat = 0x3C7210u;        // bold: the letter is drawn this many times more
constexpr uint32_t kShadowOffset = 0x3C7220u;  // x, y
constexpr uint32_t kOutlineOffsets = 0x3C7230u; // x, y eight times
constexpr uint32_t kMetrics = 0x22D2B0u, kAfterMetrics = 0x22E4B8u;
// The font object.
constexpr uint32_t kSheet = 0x18u, kGlyph = 0x1Cu, kSendPalette = 0x2Cu, kHalfSpace = 0x64u, kBoldStep = 0x6Cu, kColorOwn = 0x90u,
                   kColorUnder = 0x98u, kZOwn = 0xB8u, kZUnder = 0xBCu, kStyle = 0xC0u, kIndent = 0xC4u, kLeft = 0xF8u, kWidth = 0xFCu, kUp = 0x108u,
                   kDown = 0x10Cu, kCentre = 0x114u, kCursor = 0x120u, kFirst = 0x134u;
constexpr uint32_t kBold = 1u, kShadow = 4u, kOutline = 8u;

inline uint32_t rd(const uint8_t *p)
{
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline float rdf(const uint8_t *p)
{
    float v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void wr(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }

// EE cycles of the generated code's blocks along a path (PS2L_ADD8, PS2L_END_BLOCK).
struct Cost
{
    uint32_t cycles = 0, carried = 0;
    void add(uint32_t eighths) { carried += eighths; }
    void end(uint32_t eighths)
    {
        const uint32_t t = carried + eighths;
        carried = 0;
        cycles += t >= 8u ? t >> 3u : 1u;
    }
};

// A letter's picture by its address: the number it has, as long as the picture there is the same.
struct Known
{
    uint32_t glyph = 0, palette = 0, id = 0;
    bool valid = false;
};
Known s_known[2048];
std::unordered_map<std::string, uint32_t> s_byContent;

bool picture(const uint8_t *glyph, const uint8_t *sheet, uint32_t glyphAt, uint32_t sheetAt, uint32_t &id)
{
    const uint32_t columns = sheet[0x36], h = glyph[0xC], w = glyph[0xD], rows = (h + 1u) & ~1u;
    const uint32_t sent = (columns * ((h + 3u) & ~3u)) >> 5u; // (qwords of the picture the game transfers)
    if (sheet[0x3E] != 4u || columns < 2u || (columns & 1u) != 0u || columns + text::kX > text::kCellW || rows + text::kY > text::kCellH || w + text::kX + 1u > text::kCellW ||
        columns / 2u * rows > sent * 16u || columns / 2u * rows > sizeof(text::Glyph::pixels))
        return false;
    const uint8_t *const pixels = glyph + 0x10u, *const palette = sheet + 0x40u;
    const uint32_t bytes = columns / 2u * rows;
    Known &k = s_known[((glyphAt >> 3) ^ (sheetAt << 3)) * 0x9E3779B1u >> 21];
    auto same = [&](const text::Glyph &g)
    { return g.w == w && g.h == h && g.columns == columns && g.rows == rows && std::memcmp(g.pixels.data(), pixels, bytes) == 0 && std::memcmp(g.palette.data(), palette, 64u) == 0; };
    if (k.valid && k.glyph == glyphAt && k.palette == sheetAt && same(text::g_glyphs[k.id]))
    {
        id = k.id;
        return true;
    }
    std::string content(reinterpret_cast<const char *>(pixels), bytes);
    content.append(reinterpret_cast<const char *>(palette), 64u);
    for (const uint32_t v : {w, h, columns, rows})
        content.push_back(static_cast<char>(v));
    auto it = s_byContent.find(content);
    if (it == s_byContent.end())
    {
        const uint32_t n = text::g_glyphCount.load(std::memory_order_relaxed);
        if (n == text::kMaxGlyphs)
            return false;
        text::Glyph &g = text::g_glyphs[n];
        g.w = static_cast<uint8_t>(w);
        g.h = static_cast<uint8_t>(h);
        g.columns = static_cast<uint8_t>(columns);
        g.rows = static_cast<uint8_t>(rows);
        std::memcpy(g.palette.data(), palette, 64u);
        std::memcpy(g.pixels.data(), pixels, bytes);
        text::g_glyphCount.store(n + 1u, std::memory_order_release);
        it = s_byContent.emplace(std::move(content), n).first;
    }
    k = {glyphAt, sheetAt, it->second, true};
    id = it->second;
    return true;
}

// The item the next letter can join: its DMA tag and where it ends, in the chain being made.
struct Open
{
    uint32_t tag = 0, end = 0, qwords = 0;
    uint64_t chain = 0;
} s_open;

enum Count
{
    kTaken,
    kItems,
    kQuads,
    kOtherFont,
    kNoRoom,
    kCounts
};
uint64_t s_count[kCounts];

class Draw
{
public:
    Draw(uint8_t *ram, uint8_t *spr, uint32_t font) : m_ram(ram), m_spr(spr), m_f(at(font)) {}

    // After the metrics (FUN_0022D2B0): the letter at x, y and what the game's function costs from there on. False: not taken.
    bool plan(float x, float y);
    void commit();
    bool same(uint32_t cursor, const char *&what) const;
    uint8_t *font() const { return m_f; }
    uint32_t cost() const { return m_cost.cycles; }
    uint32_t quads() const { return m_letter.under + m_letter.own; }

private:
    uint8_t *at(uint32_t a) const { return (a >> 28) == 7u ? m_spr + (a & 0x3FFFu) : m_ram + (a & 0x1FFFFFFu); }
    bool quad(float x0, float x1, float y0, float y1);

    uint8_t *m_ram, *m_spr, *m_f;
    Cost m_cost;
    text::Letter m_letter{};
    text::Quad m_quads[256];
};

bool Draw::quad(float x0, float x1, float y0, float y1)
{
    const int32_t v[4] = {FPU_CVT_W_S(FPU_MUL_S(16.0f, x0)), FPU_CVT_W_S(FPU_MUL_S(16.0f, y0)), FPU_CVT_W_S(FPU_MUL_S(16.0f, x1)), FPU_CVT_W_S(FPU_MUL_S(16.0f, y1))};
    // As the game puts a corner into the register: x | y << 16 | z << 32, each 32 bits wide. A letter placed beyond
    // 4096 (a menu page waiting outside the screen) wraps in x, and its upper bits fall into y. Not taken: one whose y
    // would reach into z.
    const uint64_t a = static_cast<uint32_t>(v[0]) | (static_cast<uint64_t>(static_cast<uint32_t>(v[1])) << 16), b = static_cast<uint32_t>(v[2]) | (static_cast<uint64_t>(static_cast<uint32_t>(v[3])) << 16);
    if ((a >> 32) != 0u || (b >> 32) != 0u)
        return false;
    m_quads[quads()] = {static_cast<uint16_t>(a), static_cast<uint16_t>(a >> 16), static_cast<uint16_t>(b), static_cast<uint16_t>(b >> 16)};
    return true;
}

bool Draw::plan(float px, float py)
{
    const uint8_t *const f = m_f;
    const uint32_t sheetAt = rd(f + kSheet), glyphAt = rd(f + kGlyph);
    const uint8_t *const sheet = at(sheetAt), *const glyph = at(glyphAt);
    if (rd(f + kSendPalette) == 0u || sheet[0x3C] != 0u)
    {
        static int s_n = 0;
        if (std::getenv("PS2X_TEXT_ITEMS_LOG") && s_n++ < 30)
            std::fprintf(stderr, "[text items] not taken: send palette %u type %u columns %u w %u h %u palette qwc %u\n", rd(f + kSendPalette), sheet[0x3C], sheet[0x36], glyph[0xD], glyph[0xC], sheet[0x3E]);
        return false;
    }
    uint32_t id = 0;
    if (!picture(glyph, sheet, glyphAt, sheetAt, id))
    {
        static int s_n = 0;
        if (std::getenv("PS2X_TEXT_ITEMS_LOG") && s_n++ < 30)
            std::fprintf(stderr, "[text items] not taken: picture: type %u columns %u w %u h %u palette qwc %u\n", sheet[0x3C], sheet[0x36], glyph[0xD], glyph[0xC], sheet[0x3E]);
        return false;
    }

    Cost &c = m_cost;
    c.end(241u);
    float x = FPU_ADD_S(px, 1792.0f);
    const float y = FPU_ADD_S(py, 1824.0f);
    c.end(34u);
    if (rd(f + kFirst) != 0u)
    {
        const float left = rdf(f + kLeft);
        float back = 0.0f;
        c.end(57u);
        if (left < 0.0f)
        {
            back = FPU_SUB_S(FPU_NEG_S(left), rdf(f + kCentre));
            c.add(28u);
        }
        x = FPU_ADD_S(x, FPU_ADD_S(rdf(f + kIndent), FPU_ADD_S(back, rdf(f + kHalfSpace))));
        c.add(63u);
    }
    for (const uint32_t b : {34u, 71u, 94u, 20u, 479u, 246u, 61u + 18u, 62u, 34u, 25u, 20u, 18u, 1660u, 25u, 107u, 25u, 137u})
        c.end(b);

    const float x0 = FPU_ADD_S(rdf(f + kCentre), FPU_ADD_S(x, rdf(f + kLeft))), x1 = FPU_ADD_S(rdf(f + kWidth), x0);
    const float y0 = FPU_SUB_S(y, rdf(f + kUp)), y1 = FPU_ADD_S(y, rdf(f + kDown));
    const float dx = FPU_DIV_S(FPU_SUB_S(x1, x0), static_cast<float>(glyph[0xD])), dy = FPU_DIV_S(FPU_SUB_S(y1, y0), static_cast<float>(glyph[0xC]));
    const float l = FPU_SUB_S(x0, dx), r = FPU_ADD_S(x1, dx), t = FPU_SUB_S(y0, dy), b = FPU_ADD_S(y1, dy);

    const uint32_t style = f[kStyle];
    const bool bold = (style & kBold) != 0u;
    const int32_t more = static_cast<int32_t>(rd(m_ram + kRepeat));
    if (bold && (more < 0 || more > 24))
        return false;
    const uint32_t times = bold ? static_cast<uint32_t>(more) + 1u : 1u;
    const float step = rdf(f + kBoldStep);
    auto loops = [&](uint32_t before, uint32_t each)
    {
        c.add(before);
        for (uint32_t i = 0; i < times; ++i)
            c.end(each);
    };
    bool ok = true;
    auto under = [&](uint32_t offsetAt)
    {
        const float ox = rdf(m_ram + offsetAt), oy = rdf(m_ram + offsetAt + 4u);
        const float ya = FPU_ADD_S(t, oy), yb = FPU_ADD_S(b, oy);
        for (uint32_t i = 0; i < times && ok; ++i)
        {
            const float s = bold ? FPU_MUL_S(static_cast<float>(i), step) : 0.0f;
            ok = quad(FPU_ADD_S(bold ? FPU_ADD_S(l, s) : l, ox), FPU_ADD_S(bold ? FPU_ADD_S(r, s) : r, ox), ya, yb);
            ++m_letter.under;
        }
    };
    if (style & kShadow)
    {
        c.end(18u);
        c.end(561u);
        under(kShadowOffset);
        if (bold)
        {
            c.end(75u);
            c.end(140u);
            loops(239u, 835u);
            c.add(9u);
            c.end(293u);
            c.end(75u);
            loops(216u, 821u);
        }
        else
        {
            c.end(1070u);
            c.end(293u);
            c.end(940u);
        }
        c.end(614u);
        c.end(18u);
        c.end(20u);
    }
    else if (style & kOutline)
    {
        c.end(38u);
        c.end(18u);
        c.add(758u);
        for (uint32_t i = 0; i < 8u; ++i)
        {
            under(kOutlineOffsets + i * 8u);
            c.end(57u);
            if (bold)
            {
                c.end(29u);
                c.end(174u);
                loops(225u, 844u);
                c.add(9u);
            }
            else
                c.end(1090u);
            c.end(38u);
        }
        c.end(293u);
        if (bold)
        {
            c.end(29u);
            loops(216u, 821u);
        }
        else
            c.end(940u);
        c.end(614u);
        c.end(102u);
        c.end(20u);
    }
    else
    {
        c.end(38u);
        c.end(18u);
        c.end(552u);
        if (bold)
        {
            c.end(75u);
            loops(216u, 821u);
            c.add(9u);
        }
        else
            c.end(940u);
        c.end(503u);
        c.end(18u);
    }
    c.end(25u);
    c.end(158u);
    for (uint32_t i = 0; i < times && ok; ++i)
    {
        const float s = bold ? FPU_MUL_S(static_cast<float>(i), step) : 0.0f;
        ok = quad(bold ? FPU_ADD_S(l, s) : l, bold ? FPU_ADD_S(r, s) : r, t, b);
        ++m_letter.own;
    }
    if (!ok && std::getenv("PS2X_TEXT_ITEMS_LOG"))
    {
        static int s_n = 0;
        if (s_n++ < 30)
            std::fprintf(stderr, "[text items] not taken: corner: x %g..%g y %g..%g style %x times %u\n", l, r, t, b, style, times);
    }
    if (!ok)
        return false;
    m_letter.glyph = static_cast<uint16_t>(id);
    m_letter.zUnder = rd(f + kZUnder);
    m_letter.zOwn = rd(f + kZOwn);
    m_letter.qwords = text::letterQwords(quads());
    std::memcpy(&m_letter.colorUnder, f + kColorUnder, 8);
    std::memcpy(&m_letter.colorOwn, f + kColorOwn, 8);
    return true;
}

void Draw::commit()
{
    const uint32_t n = quads();
    uint32_t cursor = rd(m_f + kCursor);
    const bool join = s_open.tag != 0u && s_open.end == cursor && s_open.chain == g_legendiaVif1Kicks && s_open.qwords + m_letter.qwords <= text::kMaxItemQwords;
    if (!join)
    {
        s_open = {cursor, 0u, 0u, g_legendiaVif1Kicks};
        cursor += 32u;
        ++s_count[kItems];
    }
    uint8_t *const p = at(cursor);
    std::memcpy(p, &m_letter, sizeof(m_letter));
    std::memcpy(p + sizeof(m_letter), m_quads, n * sizeof(text::Quad));
    if (n & 1u)
        std::memset(p + sizeof(m_letter) + n * sizeof(text::Quad), 0, sizeof(text::Quad));
    s_open.qwords += m_letter.qwords;
    s_open.end = cursor + m_letter.qwords * 16u;
    // The tag: CNT over the GIF tag and the letters, DIRECT; the GIF tag: IMAGE, EOP.
    uint8_t *const tag = at(s_open.tag);
    const uint32_t q = s_open.qwords;
    const uint32_t words[6] = {0x10000000u | (q + 1u), 0u, 0u, 0x50000000u | (q + 1u), 0x8000u | q, 2u << 26};
    std::memcpy(tag, words, sizeof(words));
    std::memcpy(tag + 24u, &text::kItemMark, 8);
    wr(m_f + kCursor, s_open.end);
    wr(m_f + kFirst, 0u);
}

// (The check: what the game's function wrote from `cursor` on, its last tag's registers, is the letter here.)
bool Draw::same(uint32_t cursor, const char *&what) const
{
    const uint32_t end = rd(m_f + kCursor);
    uint32_t a = cursor, last = 0;
    for (uint32_t tags = 0; a < end && tags < 32u; ++tags)
    {
        const uint32_t w = rd(at(a));
        last = a;
        a += 16u + ((w >> 28) == 1u ? (w & 0xFFFFu) * 16u : 0u);
    }
    if (a != end || last == 0u)
    {
        what = "tags";
        return false;
    }
    const text::Glyph &g = text::g_glyphs[m_letter.glyph];
    const uint8_t *p = at(last) + 32u, *const stop = at(last) + (end - last);
    auto is = [&](uint64_t value, uint64_t reg, const char *name)
    {
        uint64_t v = 0, r = 0;
        if (p < stop)
        {
            std::memcpy(&v, p, 8);
            std::memcpy(&r, p + 8, 8);
        }
        p += 16u;
        if (v == value && r == reg)
            return true;
        what = name;
        return false;
    };
    auto list = [&](uint32_t from, uint32_t n, uint32_t z, uint64_t color)
    {
        if (!is(color, 1u, "colour"))
            return false;
        for (uint32_t i = from; i < from + n; ++i)
        {
            const text::Quad &q = m_quads[i];
            const uint64_t depth = static_cast<uint64_t>(z) << 32;
            if (!is(0x80038u, 3u, "uv") || !is(depth | q.x0 | (static_cast<uint32_t>(q.y0) << 16), 0xDu, "corner") ||
                !is(((g.w + 4u) * 16u + 8u) | (((g.h + 1u) * 16u + 8u) << 16), 3u, "uv") || !is(depth | q.x1 | (static_cast<uint32_t>(q.y1) << 16), 5u, "corner"))
                return false;
        }
        return true;
    };
    if (m_letter.under != 0u && (!list(0u, m_letter.under, m_letter.zUnder, m_letter.colorUnder) || !is(0x5120Du, 0x47u, "test")))
        return false;
    if (!list(m_letter.under, m_letter.own, m_letter.zOwn, m_letter.colorOwn) || (m_letter.under != 0u && !is(0x50000u, 0x47u, "test")))
        return false;
    what = "length";
    return p == stop;
}

bool itemsOn()
{
    static const bool s_on = []()
    {
        const char *v = std::getenv("PS2X_TEXT_ITEMS"), *renderer = std::getenv("PS2X_GS_RENDERER");
        return (!v || std::atoi(v) != 0) && renderer && std::strcmp(renderer, "pc") == 0 && !std::getenv("PS2X_GS_DUMP");
    }();
    return s_on;
}
} // namespace

// True: the hook at `address` was this one (the function's call is taken over when ctx->pc was changed).
bool legendiaTextDrawHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    if (address != 0x8022E460u)
        return false;
    static bool s_inside = false; // (the check runs the game's function)
    if (s_inside || !itemsOn() || legendia_shadow::active())
        return true;
    static const bool s_log = std::getenv("PS2X_TEXT_ITEMS_LOG") != nullptr;
    if (s_log)
    {
        static uint64_t s_at = 0;
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (vb / 600u != s_at / 600u)
        {
            s_at = vb;
            std::fprintf(stderr, "[text items] vb=%llu letters taken=%llu in items=%llu rectangles=%llu, the game's way: other font=%llu something due inside (EXACT)=%llu; pictures known=%u\n", (unsigned long long)vb,
                         (unsigned long long)s_count[kTaken], (unsigned long long)s_count[kItems], (unsigned long long)s_count[kQuads], (unsigned long long)s_count[kOtherFont],
                         (unsigned long long)s_count[kNoRoom], text::g_glyphCount.load(std::memory_order_relaxed));
            std::memset(s_count, 0, sizeof(s_count));
        }
    }
    // The letter is one piece of EE time: what the scheduler has due inside it (an interrupt, the IOP's turn) comes at its
    // end, up to some 2300 cycles (8 microseconds of the PS2's time) later than in the game's own function, which asks at
    // every call and loop turn. PS2X_TEXT_ITEMS_EXACT=1: a letter with something due inside it goes the game's way instead
    // (one in eight), which keeps every such moment where it was; that is how the takeover was compared with the build
    // before it.
    constexpr uint32_t kMetricsRoom = 800u; // (it takes up to 693)
    static const bool s_check = std::getenv("PS2X_TEXT_ITEMS_CHECK") != nullptr;
    static const bool s_exact = s_check || std::getenv("PS2X_TEXT_ITEMS_EXACT") != nullptr;
    if (s_exact && g_eeCpAcc + runtime->m_eeBlockCycles + kMetricsRoom >= g_eeCpLimit)
    {
        ++s_count[kNoRoom];
        return true;
    }
    const uint32_t font = GPR_U32(ctx, 4), character = GPR_U32(ctx, 5), ra = GPR_U32(ctx, 31), sp = GPR_U32(ctx, 29);
    const float x = ctx->f[12], y = ctx->f[13];
    const auto acc = g_eeCpAcc;
    const auto cycles = runtime->m_eeBlockCycles;
    const uint64_t folded = g_eeCpFolded;
    const uint32_t entry = ctx->pc;
    // The metrics and the picture, by the game's own function, called as its caller does.
    SET_GPR_S32(ctx, 29, static_cast<int32_t>(sp - 0xA0u));
    SET_GPR_S32(ctx, 31, static_cast<int32_t>(kAfterMetrics));
    ctx->pc = kMetrics;
    g_legendiaNoYield += s_exact ? 0 : 1;
    runtime->lookupFunction(kMetrics)(rdram, ctx, runtime);
    g_legendiaNoYield -= s_exact ? 0 : 1;
    SET_GPR_S32(ctx, 29, static_cast<int32_t>(sp));
    SET_GPR_S32(ctx, 31, static_cast<int32_t>(ra));
    if (ctx->pc != kAfterMetrics || g_eeCpFolded != folded)
    {
        std::fprintf(stderr, "[text items] the metrics function stopped at %x\n", ctx->pc);
        std::abort();
    }
    Draw d(rdram, runtime->memory().getScratchpad(), font);
    const bool planned = d.plan(x, y);
    const bool room = !s_exact || g_eeCpAcc + runtime->m_eeBlockCycles + d.cost() < g_eeCpLimit;
    if (planned && room && !s_check)
    {
        d.commit();
        runtime->m_eeBlockCycles += d.cost();
        ++s_count[kTaken];
        s_count[kQuads] += d.quads();
        ctx->pc = ra;
        return true;
    }
    // The game's way: as if nothing had been called (its function asks for the metrics again).
    ++s_count[planned ? kNoRoom : kOtherFont];
    const uint64_t metrics = (g_eeCpAcc + runtime->m_eeBlockCycles) - (acc + cycles);
    g_eeCpAcc = acc;
    runtime->m_eeBlockCycles = cycles;
    ctx->pc = entry;
    SET_GPR_S32(ctx, 4, static_cast<int32_t>(font));
    SET_GPR_S32(ctx, 5, static_cast<int32_t>(character));
    ctx->f[12] = x;
    ctx->f[13] = y;
    if (s_check && planned && room)
    {
        static uint64_t s_n = 0, s_bad = 0;
        const uint32_t cursor = rd(d.font() + kCursor);
        s_inside = true;
        runtime->lookupFunction(0x22E460u)(rdram, ctx, runtime);
        s_inside = false;
        const uint64_t after = (g_eeCpAcc + runtime->m_eeBlockCycles) - (acc + cycles) + (g_eeCpFolded - folded);
        const char *what = nullptr;
        const bool same = d.same(cursor, what) && ctx->pc == ra;
        ++s_n;
        if ((!same || after != metrics + d.cost()) && s_bad++ < 40u)
            std::fprintf(stderr, "[text items check] MISMATCH %s quads=%u style=%x cost %llu / %llu pc=%x\n", same ? "cost" : what, d.quads(), d.font()[kStyle], (unsigned long long)after,
                         (unsigned long long)(metrics + d.cost()), ctx->pc);
        if ((s_n % 20000u) == 0u)
            std::fprintf(stderr, "[text items check] checked=%llu mismatches=%llu\n", (unsigned long long)s_n, (unsigned long long)s_bad);
    }
    return true;
}
