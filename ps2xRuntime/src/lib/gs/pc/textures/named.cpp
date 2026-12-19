// [legendia] Textures and palettes by name. The game sends each material's texels and palette into a few places of the
// GS memory before the draws that use them, every frame. The packets stand in the texture's file and are kept by what
// they are (gs_kept_packet.h), so "this packet sent to this place" names the pixels. A PC game uploads a texture once
// and then uses it by its name; this does the same: a named transfer, and a palette load from one, is not carried out
// but noted (namedLog), and a draw whose texture and palette are both named takes the image made for that name
// (NamedTex). Nothing is copied, hashed or looked up by content for it.
//
// What was noted is carried out, in the game's order, when something does need the GS memory or the palette buffer: a
// draw whose texture has no image of its own, a transfer without a name, a draw onto the same pages, a read-back
// (namedSettle). A later transfer or load to the same place replaces one nothing has read, so what is left to do then
// is the last of each.
//
// A texture or palette that has stood in the memory since before gets a name from its content (namedStanding), except
// where the game streams small pictures through one place (NamedShape::restless).
//
// Debug PS2X_PC_TEX_NAMES=0: every transfer and load carried out as it arrives. PS2X_PC_TEX_NAMES_CHECK=1: every draw by
// name also resolved the other way, its texels and palette compared (namedCompare).
#include "../renderer.h"

namespace ps2x::pc_renderer
{
namespace
{
bool csmOk(const GSTex0Reg &t) { return t.csm == 0u; }
bool fourBit(uint32_t psm) { return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH; }
bool paletted(uint32_t psm) { return psm == GS_PSM_T8 || psm == GS_PSM_T8H || fourBit(psm); }
uint64_t mix(uint64_t h, uint64_t v)
{
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 31);
}
bool shapeHolds(const NamedShape &s, uint32_t block, uint64_t words)
{
    const auto it = std::lower_bound(s.blocks.begin(), s.blocks.end(), block, [](const NamedShape::Block &b, uint32_t v) { return b.block < v; });
    return it != s.blocks.end() && it->block == block && (words & ~it->full) == 0u;
}
constexpr size_t kMaxLog = 128u;
constexpr uint32_t kMaxStanding = 1024u; // blocks of a standing texture that gets a name
constexpr uint32_t kRestless = 4u, kRestlessFrames = 120u;
constexpr uint32_t kRetry = 64u; // a name without an image: tried again after so many draws
} // namespace

bool Renderer::namedOn() const
{
    static const bool s_on = []() { const char *v = std::getenv("PS2X_PC_TEX_NAMES"); return !v || std::atoi(v) != 0; }();
    return s_on && cpuPages;
}

uint32_t Renderer::namedShapeFor(const GsKeptPacket::Patch &p)
{
    auto [it, fresh] = namedShapeOf.try_emplace(ShapeKey{p.bitblt, p.trxpos, p.trxreg}, static_cast<uint32_t>(namedShapes.size()));
    if (!fresh)
        return it->second;
    NamedShape &s = namedShapes.emplace_back();
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> at;
    gsupload::forEachRun(p.words.data(), static_cast<uint32_t>(p.words.size()), [&](uint32_t w0, uint32_t n, const uint32_t *, const uint32_t *m)
    {
        for (uint32_t k = 0; k < n; ++k)
        {
            if (m && m[k] == 0u)
                continue;
            const uint32_t w = (w0 + k) & 0xFFFFFu;
            auto &b = at[w >> 6];
            b.first |= 1ull << (w & 63u);
            if (!m || m[k] == ~0u)
                b.second |= 1ull << (w & 63u);
        }
    });
    for (const auto &[b, masks] : at)
    {
        s.blocks.push_back({static_cast<uint16_t>(b), masks.first, masks.second});
        s.pages.set(b >> 5);
    }
    std::sort(s.blocks.begin(), s.blocks.end(), [](const auto &a, const auto &b) { return a.block < b.block; });
    return it->second;
}

// The shape made of the words `forWords` gives.
template <typename F>
uint32_t Renderer::namedShapeOfWords(const ShapeKey &key, F &&forWords)
{
    auto [it, fresh] = namedShapeOf.try_emplace(key, static_cast<uint32_t>(namedShapes.size()));
    if (!fresh)
        return it->second;
    NamedShape &s = namedShapes.emplace_back();
    std::unordered_map<uint32_t, uint64_t> at;
    forWords([&](uint32_t w) { at[(w & 0xFFFFFu) >> 6] |= 1ull << (w & 63u); });
    for (const auto &[b, m] : at)
    {
        s.blocks.push_back({static_cast<uint16_t>(b), m, m});
        s.pages.set(b >> 5);
    }
    std::sort(s.blocks.begin(), s.blocks.end(), [](const auto &a, const auto &b) { return a.block < b.block; });
    return it->second;
}

// Bit 0: the two share words. Bit 1: a writes every word b writes, completely.
uint8_t Renderer::namedPair(uint32_t a, uint32_t b)
{
    if (a == b)
        return 3u; // (the same bits of the same words)
    auto [it, fresh] = namedPairs.try_emplace((static_cast<uint64_t>(a) << 32) | b, uint8_t{0});
    if (!fresh)
        return it->second;
    const auto &x = namedShapes[a].blocks, &y = namedShapes[b].blocks;
    bool shares = false, holds = true;
    size_t i = 0;
    for (const auto &e : y)
    {
        while (i < x.size() && x[i].block < e.block)
            ++i;
        const bool here = i < x.size() && x[i].block == e.block;
        shares = shares || (here && (x[i].any & e.any) != 0u);
        holds = holds && here && (e.any & ~x[i].full) == 0u;
    }
    return it->second = static_cast<uint8_t>((shares ? 1u : 0u) | (holds ? 2u : 0u));
}

void Renderer::namedAdd(const NamedArea &a)
{
    uint32_t i;
    if (!namedAreasFree.empty())
    {
        i = namedAreasFree.back();
        namedAreasFree.pop_back();
        namedAreas[i] = a;
    }
    else
    {
        i = static_cast<uint32_t>(namedAreas.size());
        namedAreas.push_back(a);
    }
    forEachPage(namedShapes[a.shape].pages, [&](uint32_t p)
    {
        namedOnPage[p].push_back(i);
        namedPageSig[p] ^= mix(mix(0x9Au, a.id), a.shape);
    });
    namedPages |= namedShapes[a.shape].pages;
    ++namedSerial;
}

void Renderer::namedDropArea(uint32_t i)
{
    forEachPage(namedShapes[namedAreas[i].shape].pages, [&](uint32_t p)
    {
        auto &l = namedOnPage[p];
        std::erase(l, i);
        namedPageSig[p] ^= mix(mix(0x9Au, namedAreas[i].id), namedAreas[i].shape);
        if (l.empty())
            namedPages.reset(p);
    });
    namedAreas[i] = {};
    namedAreasFree.push_back(i);
    ++namedSerial;
}

// The areas that share words with a shape (each once).
void Renderer::namedSharing(uint32_t shape, std::vector<uint32_t> &out)
{
    out.clear();
    const PageSet both = namedShapes[shape].pages & namedPages;
    forEachPage(both, [&](uint32_t p)
    {
        for (uint32_t i : namedOnPage[p])
            if ((namedPair(shape, namedAreas[i].shape) & 1u) && std::find(out.begin(), out.end(), i) == out.end())
                out.push_back(i);
    });
}

// A palette or texture no transfer noted here brought: an area of its own, named by what it holds, when the CPU knows
// every word of it. `shape` is made of the words it reads.
uint64_t Renderer::namedStanding(uint32_t shape)
{
    const NamedShape &s = namedShapes[shape];
    if (s.blocks.empty() || s.restless > frameCount || s.blocks.size() > kMaxStanding || ((gpuAny | namedLogPages) & s.pages).any())
        return 0u;
    namedSharing(shape, namedScratch);
    for (uint32_t i : namedScratch)
        if (!(namedAreas[i].id & kNamedByContent))
            return 0u; // (some of it a transfer's)
    uint64_t h = mix(0x57u, shape);
    const uint32_t *const words = reinterpret_cast<const uint32_t *>(vram);
    for (const NamedShape::Block &b : s.blocks)
    {
        if (!hostValid.test(b.block >> 5) && (b.any & ~wordKnown[b.block]) != 0u)
        {
            count("named textures: standing texels the CPU does not know");
            return 0u;
        }
        const uint32_t *w = words + static_cast<size_t>(b.block) * 64u;
        if (b.any == ~0ull)
        {
            for (uint32_t k = 0; k < 64u; k += 2u)
            {
                uint64_t v;
                std::memcpy(&v, w + k, 8);
                h = (h ^ v) * 0x9E3779B97F4A7C15ull;
                h ^= h >> 29;
            }
        }
        else
            for (uint64_t m = b.any; m != 0u; m &= m - 1u)
                h = mix(h, w[std::countr_zero(m)]);
    }
    h |= kNamedByContent;
    namedAdd({h, shape, false});
    count("named textures: areas named by what stands there");
    return h;
}

// The palette a load reads, by name: the area its entries stand in and where in it. 0: not all in one area.
uint64_t Renderer::namedClutName(const GSTex0Reg &tex0, uint64_t &area, uint32_t *wordsShape)
{
    area = 0;
    if (tex0.csm != 0u)
        return 0u;
    const bool t4 = fourBit(tex0.psm), c16 = tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S;
    const uint32_t page = (tex0.cbp >> 5) % kPages;
    const uint64_t place = static_cast<uint64_t>(tex0.cbp) | (static_cast<uint64_t>(tex0.cpsm) << 16) | (t4 ? 1ull << 24 : 0ull);
    auto named = [&](uint64_t id)
    {
        area = id;
        const uint64_t n = mix(mix(0xC1u, id), place);
        return n ? n : 1u;
    };
    auto forWords = [&](auto &&f)
    {
        const gsupload::Locator loc(c16 ? tex0.cpsm : static_cast<uint32_t>(GS_PSM_CT32));
        const uint32_t *swz = gsupload::swizzleTables().data();
        for (uint32_t y = 0; y < (t4 ? 2u : 16u); ++y)
            for (uint32_t x = 0; x < (t4 ? 8u : 16u); ++x)
                f(loc.bitAddr(swz, tex0.cbp, 1u, x, y) >> 5);
    };
    for (uint32_t ai : namedOnPage[page])
    {
        const NamedArea &a = namedAreas[ai];
        auto [it, fresh] = namedCovers.try_emplace(ShapeKey{a.shape | (1ull << 40), place, 0u}, false);
        if (fresh)
        {
            bool all = true;
            forWords([&](uint32_t w) { all = all && shapeHolds(namedShapes[a.shape], w >> 6, 1ull << (w & 63u)); });
            it->second = all;
        }
        if (it->second)
            return named(a.id);
    }
    const uint32_t shape = namedShapeOfWords(ShapeKey{place, ~0ull, 0u}, forWords);
    if (wordsShape)
        *wordsShape = shape;
    const uint64_t id = namedStanding(shape);
    return id ? named(id) : 0u;
}

// A draw's texture and palette by name, with everything in the state that decides what is sampled (0: no name).
uint64_t Renderer::namedKey(const GSDrawState &st)
{
    namedKeyArea = false;
    const GSTex0Reg &t = st.context.tex0;
    if (tcBits(t.psm) == 0u)
        return 0u;
    uint64_t pal = 0;
    if (paletted(t.psm))
    {
        if (fourBit(t.psm))
            pal = namedClut[(clutBase(t.csa, true) >> 4) & 15u];
        else
        {
            pal = 0x51u;
            for (uint64_t n : namedClut)
            {
                if (n == 0u)
                {
                    pal = 0u;
                    break;
                }
                pal = mix(pal, n);
            }
        }
        if (pal == 0u)
        {
            count("named textures: no name, the palette has none");
            if (detailStats())
            {
                char b[160];
                std::snprintf(b, sizeof(b), "named textures: no name, no palette: tbp %u (page %u) tbw %u psm %x cbp %u csa %u", t.tbp0, t.tbp0 >> 5, t.tbw, t.psm, t.cbp, t.csa);
                count(std::string(b));
            }
            return 0u;
        }
    }
    // The texels the sampler can reach (as linBind).
    const uint64_t clamp = st.context.clamp;
    int r[4];
    for (int axis = 0; axis < 2; ++axis)
    {
        const uint32_t mode = static_cast<uint32_t>((clamp >> (axis * 2)) & 3u);
        const int lo = static_cast<int>((clamp >> (axis ? 24 : 4)) & 0x3FFu), hi = static_cast<int>((clamp >> (axis ? 34 : 14)) & 0x3FFu);
        int a0 = 0, a1 = 1 << std::min<uint32_t>(axis ? t.th : t.tw, 10u);
        if (mode == 2u)
        {
            a0 = lo;
            a1 = hi + 1;
        }
        else if (mode == 3u)
        {
            if ((lo & (lo + 1)) != 0 || (hi & lo) != 0)
                return 0u;
            a0 = hi;
            a1 = hi + lo + 1;
        }
        if (a1 <= a0)
            return 0u;
        r[axis * 2] = a0;
        r[axis * 2 + 1] = a1;
    }
    const uint64_t layout = static_cast<uint64_t>(t.tbp0) | (static_cast<uint64_t>(t.tbw) << 16) | (static_cast<uint64_t>(t.psm) << 24);
    const uint64_t rect = static_cast<uint64_t>(r[0]) | (static_cast<uint64_t>(r[1]) << 16) | (static_cast<uint64_t>(r[2]) << 32) |
                          (static_cast<uint64_t>(r[3]) << 48);
    const uint32_t page = tcBlockOf(t.psm, t.tbp0, t.tbw, static_cast<uint32_t>(r[0]) & 2047u, static_cast<uint32_t>(r[2]) & 2047u) >> 5;
    auto named = [&](uint64_t id)
    {
        uint64_t k = mix(mix(mix(0x7Eu, id), pal), layout);
        k = mix(k, static_cast<uint64_t>(t.tw) | (static_cast<uint64_t>(t.th) << 8) | (static_cast<uint64_t>(t.tcc) << 16) |
                       (static_cast<uint64_t>(t.tfx) << 20) | (static_cast<uint64_t>(t.csa) << 24) | (static_cast<uint64_t>(t.cpsm) << 32) |
                       (st.linearFilter ? 1ull << 40 : 0ull) | (st.prim.fst ? 1ull << 41 : 0ull));
        k = mix(k, clamp);
        k = mix(k, st.context.tex1);
        k = mix(k, static_cast<uint64_t>(st.texa.ta0) | (static_cast<uint64_t>(st.texa.ta1) << 8) | (st.texa.aem ? 1ull << 16 : 0ull));
        return k ? k : 1u;
    };
    namedKeyPage = page;
    for (uint32_t ai : namedOnPage[page])
    {
        const NamedArea &a = namedAreas[ai];
        auto [it, fresh] = namedCovers.try_emplace(ShapeKey{a.shape, layout, rect}, false);
        if (fresh)
        {
            bool all = true;
            for (uint16_t b : tcBlocksOf(t.psm, t.tbp0, t.tbw, r[0], r[2], r[1] - r[0], r[3] - r[2]))
                if (!shapeHolds(namedShapes[a.shape], b, ~0ull))
                {
                    all = false;
                    break;
                }
            it->second = all;
        }
        if (it->second)
        {
            namedKeyArea = true;
            return named(a.id);
        }
    }
    // (At most kMaxStanding blocks of 2048 bits: not the screen-sized ones, which are drawn anew all the time.)
    if (static_cast<uint64_t>(r[1] - r[0]) * static_cast<uint64_t>(r[3] - r[2]) * tcBits(t.psm) <= static_cast<uint64_t>(kMaxStanding) * 2048u)
    {
        auto [it, fresh] = namedShapeOf.try_emplace(ShapeKey{layout, ~1ull, rect}, static_cast<uint32_t>(namedShapes.size()));
        const uint32_t shape = it->second;
        if (fresh)
        {
            NamedShape &s = namedShapes.emplace_back();
            std::vector<uint16_t> blocks = tcBlocksOf(t.psm, t.tbp0, t.tbw, r[0], r[2], r[1] - r[0], r[3] - r[2]);
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            for (uint16_t b : blocks)
            {
                s.blocks.push_back({b, ~0ull, ~0ull});
                s.pages.set(b >> 5);
            }
        }
        if (const uint64_t id = namedStanding(shape))
            return named(id);
    }
    if (detailStats())
    {
        char b[160];
        std::snprintf(b, sizeof(b), "named textures: no texel name: tbp %u (page %u) tbw %u psm %x, %d,%d-%d,%d", t.tbp0, t.tbp0 >> 5, t.tbw, t.psm, r[0], r[2], r[1], r[3]);
        count(std::string(b));
    }
    count("named textures: no name, the texels do not stand in one transfer");
    return 0u;
}

// [legendia] A model material's texture by name (nullptr: none that can be taken this way; namedFind then). `pure` is
// the state's signature without the palette buffer (stateSignaturePure).
NamedTex *Renderer::materialName(const GSDrawState &st, uint64_t stateGen, uint64_t pure)
{
    const GSTex0Reg &t = st.context.tex0;
    uint64_t pal = 0;
    if (paletted(t.psm))
    {
        if (fourBit(t.psm))
            pal = namedClut[(clutBase(t.csa, true) >> 4) & 15u];
        else
        {
            if (!namedClutMixOk)
            {
                pal = 0x51u;
                for (uint64_t n : namedClut)
                {
                    if (n == 0u)
                    {
                        pal = 0u;
                        break;
                    }
                    pal = mix(pal, n);
                }
                namedClutMix = pal;
                namedClutMixOk = true;
            }
            pal = namedClutMix;
        }
        if (pal == 0u)
            return nullptr;
    }
    if (trLoader.ready.load(std::memory_order_acquire) != 0u)
        trTakeLoaded(); // (as namedFind)
    const uint64_t k = mix(pure, pal) | 1u;
    MatName &m = matNames[(k * 0x9E3779B97F4A7C15ull) >> 54];
    if (!(m.key == k && m.serial == namedOtherSerial && m.pageSig == namedPageSig[m.page]))
    {
        const uint64_t key = namedKey(st);
        // (namedFind, should the draw go that way, finds the key worked out)
        NamedMemo &f = namedMemo[stateGen & 15u];
        f.stateGen = stateGen;
        f.serial = namedSerial;
        f.key = key;
        f.gen = 0u;
        if (key == 0u || !namedKeyArea)
            return nullptr;
        auto it = namedTex.find(key);
        m.key = k;
        m.serial = namedOtherSerial;
        m.page = namedKeyPage;
        m.pageSig = namedPageSig[namedKeyPage];
        m.tex = it != namedTex.end() ? &it->second : nullptr;
        count("model materials: names looked up");
    }
    return m.tex && m.tex->gen == namedGen && m.tex->ok ? m.tex : nullptr;
}

// What a state with a named texture is known by among the resolved ones (namedSignature's value).
uint64_t Renderer::materialKey(uint64_t pure, const NamedTex *t) { return mix(pure, t ? t->serial : 0u); }

NamedTex *Renderer::namedFind(const GSDrawState &st, uint64_t stateGen, uint64_t &key)
{
    if (trLoader.ready.load(std::memory_order_acquire) != 0u)
        trTakeLoaded(); // (as trLookup: an image that arrived takes the place of what the names gave)
    NamedMemo &m = namedMemo[stateGen & 15u];
    if (!(stateGen != 0u && m.stateGen == stateGen && m.serial == namedSerial))
    {
        m.stateGen = stateGen;
        m.serial = namedSerial;
        m.key = namedKey(st);
        m.gen = 0u;
    }
    key = m.key;
    if (key == 0u)
        return nullptr;
    if (m.gen != namedGen)
    {
        auto it = namedTex.find(key);
        m.tex = it != namedTex.end() && it->second.gen == namedGen && it->second.ok ? &it->second : nullptr;
        m.gen = namedGen;
    }
    return m.tex;
}

// A state's signature without the palette buffer.
uint64_t Renderer::stateSignaturePure(const GSDrawState &st)
{
    const int32_t slot = clutGpuSlot;
    const bool c16 = clut16, snap = clutSnapActive;
    clutGpuSlot = 0;
    clut16 = clutSnapActive = false;
    const uint64_t s = stateSignature(st);
    clutGpuSlot = slot;
    clut16 = c16;
    clutSnapActive = snap;
    return s;
}

// The signature of a state whose texture is named: the palette buffer is no part of it.
uint64_t Renderer::namedSignature(const GSDrawState &st, uint64_t stateGen, const NamedTex &t)
{
    NamedMemo &m = namedMemo[stateGen & 15u];
    if (stateGen != 0u && m.sigGen == stateGen && m.sigTex == t.serial)
        return m.sig;
    const uint64_t s = mix(stateSignaturePure(st), t.serial);
    m.sigGen = stateGen;
    m.sigTex = t.serial;
    m.sig = s;
    return s;
}

// Whether a draw with the name `key`, which has no image, is to be resolved anew to find out (namedLearn).
bool Renderer::namedWants(uint64_t key)
{
    auto it = namedTex.find(key);
    if (it == namedTex.end() || it->second.gen != namedGen)
        return true;
    if (it->second.wait != 0u)
    {
        --it->second.wait;
        return false;
    }
    return true;
}

// What the draw with the name `key` was resolved to, the way that reads the GS memory.
void Renderer::namedLearn(uint64_t key, const DrawState &ds)
{
    NamedTex &n = namedTex[key];
    n = NamedTex{};
    n.serial = ++namedTexSerial;
    n.gen = namedGen;
    n.wait = kRetry;
    if (namedCheck())
    {
        char b[200];
        std::snprintf(b, sizeof(b), "serial %llu, vsync %llu, model %d, hold %d, slot %d, entry by content %d", static_cast<unsigned long long>(n.serial),
                      static_cast<unsigned long long>(frameCount), modelSub ? 1 : 0, namedHold ? 1 : 0, clutGpuSlot, 0);
        n.why = b;
        for (uint32_t i = 0; i < namedAreas.size(); ++i)
            if (namedAreas[i].id)
                n.why += " " + std::to_string(namedAreas[i].id) + (namedAreas[i].logged ? "L" : "") + "@" + std::to_string(namedShapes[namedAreas[i].shape].blocks.front().block);
    }
    ++namedSerial;
    ++namedOtherSerial;
    if (ds.fx || ds.clutSnap || !ds.replaced)
    {
        count("named textures: no image of its own");
        if (detailStats())
        {
            char b[200];
            std::snprintf(b, sizeof(b), "named textures: no image: tbp %d tbw %d psm %x, %dx%d, texMode %d %d %x, texFlags %x, texture %d model %d", ds.push.tex0[0], ds.push.tex0[1],
                          ds.push.tex0[2], ds.push.texInfo[0], ds.push.texInfo[1], ds.push.texMode[0], ds.push.texMode[1], static_cast<unsigned>(ds.push.texMode[2]),
                          static_cast<unsigned>(ds.texFlags), ds.texture ? 1 : 0, modelSub ? 1 : 0);
            count(std::string(b));
        }
        return;
    }
    if (ds.linear)
    {
        n.lin = tcUsedEntry < linLastBy.size() ? linLastBy[tcUsedEntry].li : nullptr;
        if (!n.lin || !n.lin->ready)
            return;
        n.linear = true;
        n.usedMinA = n.lin->minA;
        n.coverA = n.lin->coverA;
        n.offset[1] = ds.push.texOffset[1];
        const uint32_t psm = static_cast<uint32_t>(ds.push.tex0[2]);
        if (paletted(psm))
        {
            n.minA = 255;
            for (uint32_t i = 0; i < (fourBit(psm) ? 16u : 256u); ++i)
                n.minA = std::min(n.minA, clutEntryAlpha(n.lin->pal[i], static_cast<uint32_t>(ds.push.texInfo[2])));
        }
        else
            n.minA = -1;
    }
    else
    {
        n.tr = trLastImage;
        if (!n.tr || n.tr->state != 2 || !ds.texture)
            return;
        n.image = ds.texture;
        n.offset[0] = ds.push.texOffset[0];
        n.offset[1] = ds.push.texOffset[1];
        n.minA = ds.repMinA;
        n.origMinA = ds.repOrigMinA;
        n.usedMinA = ds.repOrigUsedMinA;
        n.coverA = ds.coverA;
    }
    if (namedCheck() && n.lin)
        for (uint16_t b : tcBlocksOf(static_cast<uint32_t>(ds.push.tex0[2]), static_cast<uint32_t>(ds.push.tex0[0]), static_cast<uint32_t>(ds.push.tex0[1]), n.lin->x0, n.lin->y0, n.lin->w, n.lin->h))
            for (uint32_t k = 0; k < 64u; ++k)
                n.texels = mix(n.texels, reinterpret_cast<const uint32_t *>(vram)[b * 64u + k]);
    n.clutWord = ds.push.tex0[3] != 0 ? 1 : 0; // (not read)
    n.info = ds.push.texInfo[2];
    n.ok = true;
    count("named textures: learned");
}

// Debug PS2X_PC_TEX_NAMES_CHECK=1: every draw with a name is resolved the way that reads the GS memory too, and drawn
// so; what the name gave must be the same image.
bool Renderer::namedCheck()
{
    static const bool s_on = std::getenv("PS2X_PC_TEX_NAMES_CHECK") != nullptr;
    return s_on;
}

void Renderer::namedCompare(const NamedTex &t, const GSDrawState &st, const DrawState &ds)
{
    static uint64_t s_n = 0, s_bad = 0, s_none = 0;
    bool same = t.gen != namedGen || (ds.replaced && ds.linear == t.linear && ds.push.texOffset[1] == t.offset[1] && ds.push.texInfo[2] == t.info &&
                                            (t.linear || (ds.push.texOffset[0] == t.offset[0] && ds.texture.get() == t.image.get())));
    ++s_n;
    const LinImage *const other = ds.linear && tcUsedEntry < linLastBy.size() ? linLastBy[tcUsedEntry].li : nullptr;
    if (!same && t.linear && other && t.lin && ds.push.texInfo[2] == t.info)
    {
        // Two images of the same texels: the texture cache tells textures apart by whole blocks, also the texels in
        // them that this one does not have.
        uint64_t h = 0;
        const GSTex0Reg &q = st.context.tex0;
        for (uint16_t b : tcBlocksOf(q.psm, q.tbp0, q.tbw, other->x0, other->y0, other->w, other->h))
            for (uint32_t k = 0; k < 64u; ++k)
                h = mix(h, reinterpret_cast<const uint32_t *>(vram)[b * 64u + k]);
        same = h == t.texels && other->x0 == t.lin->x0 && other->y0 == t.lin->y0 && other->w == t.lin->w && other->h == t.lin->h && other->texa == t.lin->texa &&
               other->pal == t.lin->pal;
    }
    if (!same && !ds.replaced && !ds.linear && ds.push.texOffset[0] == 0)
    {
        ++s_none; // (no entry in the texture cache: read from the GS memory, with the GS's weights)
        same = true;
    }
    if (!same && s_bad++ < 40u)
    {
        const GSTex0Reg &x = st.context.tex0;
        std::fprintf(stderr, "[tex names] DIFFERS tbp %u tbw %u psm %x tw %u th %u cbp %u csa %u clamp %llx: by name %d/%d info %x, else replaced %d linear %d %d/%d info %x\n",
                     x.tbp0, x.tbw, x.psm, x.tw, x.th, x.cbp, x.csa, static_cast<unsigned long long>(st.context.clamp), t.offset[0], t.offset[1],
                     static_cast<unsigned>(t.info), ds.replaced ? 1 : 0, ds.linear ? 1 : 0, ds.push.texOffset[0], ds.push.texOffset[1],
                     static_cast<unsigned>(ds.push.texInfo[2]));
        const LinImage *o = ds.linear && tcUsedEntry < linLastBy.size() ? linLastBy[tcUsedEntry].li : nullptr;
        if (o && t.lin)
        {
            int colours = 0;
            for (uint32_t i = 0; i < 256u; ++i)
                colours += o->pal[i] != t.lin->pal[i] ? 1 : 0;
            std::fprintf(stderr, "[tex names]   texels %s, %d palette colours differ, learned as %s\n", o->content == t.lin->content ? "the same" : "differ", colours, t.why.c_str());
        }
    }
    if ((s_n % 100000u) == 0u)
        std::fprintf(stderr, "[tex names] checked %llu, different %llu, without an entry the other way %llu\n", static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_bad),
                     static_cast<unsigned long long>(s_none));
}

void Renderer::namedUse(NamedTex &t)
{
    if (t.lin)
        t.lin->lastUse = linClock;
    else if (t.tr)
    {
        t.tr->lastUse = ++trUseClock;
        if (t.offset[1] != 0)
        {
            // (its slot used; the entry is kept by its address: a look-up in the table per draw otherwise. An entry
            // that goes away advances namedGen.)
            if (t.slotUse && t.slotGen == namedGen && !linTableBroken)
                *t.slotUse = submitCount;
            else
            {
                trTableSlot(t.image);
                auto it = trSlots.find(t.image.get());
                t.slotUse = it != trSlots.end() ? &it->second.lastUse : nullptr;
                t.slotGen = namedGen;
            }
        }
    }
}

// bindTexture's part for a named texture. A linear image goes in where linBind does it (namedBindLinear).
void Renderer::namedBind(DrawState &ds, const NamedTex &t)
{
    ds.named = true;
    ds.push.tex0[3] = t.clutWord;
    if (t.linear)
    {
        ds.push.texOffset[0] = 0;
        ds.namedMinA = t.minA;
        ds.texFlags |= kTcFlag; // (as the entry's: the pairs ask for it)
        return;
    }
    ds.push.texOffset[0] = t.offset[0];
    ds.push.texOffset[1] = t.offset[1];
    ds.texture = t.image;
    ds.replaced = true;
    ds.repMinA = t.minA;
    ds.repOrigMinA = t.origMinA;
    ds.repOrigUsedMinA = t.usedMinA;
    ds.coverA = t.coverA;
    ds.texFlags |= kTrFlag;
}

void Renderer::namedBindLinear(DrawState &ds, const NamedTex &t)
{
    if (!t.linear)
        return;
    ds.push.texOffset[1] = t.offset[1];
    ds.replaced = true;
    ds.linear = true;
    ds.linMinA = t.usedMinA;
    ds.coverA = t.coverA;
    ds.texFlags |= kTrFlag;
    ds.push.texMode[2] |= kTrFlag;
}

// Pages written some other way: the areas on them hold no transfer's pixels any more. (One whose transfer has not been
// carried out is written after this, so it stays.)
void Renderer::namedKill(const PageSet &pages)
{
    namedScratch.clear();
    forEachPage(pages & namedPages, [&](uint32_t p)
    {
        for (uint32_t i : namedOnPage[p])
            if (!namedAreas[i].logged && std::find(namedScratch.begin(), namedScratch.end(), i) == namedScratch.end())
                namedScratch.push_back(i);
    });
    if (namedScratch.empty())
        return;
    for (uint32_t i : namedScratch)
        namedDropArea(i);
    if (detailStats())
        count(std::string("named textures: areas written by ") + (stampWho ? stampWho : "?"));
    count("named textures: areas written another way", namedScratch.size());
}

// A kept packet's transfer: noted, not carried out. False: to be carried out now (what was noted before it has been).
// A transfer without a name, by the words it writes: the pages hold other things beside them.
void Renderer::namedKillWords(const uint32_t *patch, uint32_t patchCount, const PageSet &pages)
{
    if ((pages & namedPages).none())
        return;
    namedWritten.clear();
    auto mark = [&](uint32_t block, uint64_t bits)
    {
        uint64_t &b = namedWrittenWords[block];
        if (b == 0u)
            namedWritten.push_back(static_cast<uint16_t>(block));
        b |= bits;
    };
    gsupload::forEachRun(patch, patchCount, [&](uint32_t w0, uint32_t n, const uint32_t *, const uint32_t *m)
    {
        if (m)
        {
            for (uint32_t k = 0; k < n; ++k)
                if (m[k] != 0u)
                {
                    const uint32_t w = (w0 + k) & 0xFFFFFu;
                    mark(w >> 6, 1ull << (w & 63u));
                }
            return;
        }
        // A run written whole: its words marked 64 at a time, not one by one (the transfers of a field area are
        // 200 to 600 MB a second, and this was a third of the GS worker's time on a Steam Deck).
        for (uint32_t w = w0 & 0xFFFFFu; n != 0u;)
        {
            const uint32_t part = std::min(n, 0x100000u - w); // (to the end of the VRAM; the rest from its start)
            const uint32_t last = w + part - 1u;
            const uint64_t head = ~0ull << (w & 63u), tail = ~0ull >> (63u - (last & 63u));
            if ((w >> 6) == (last >> 6))
                mark(w >> 6, head & tail);
            else
            {
                mark(w >> 6, head);
                for (uint32_t b = (w >> 6) + 1u; b < (last >> 6); ++b)
                    mark(b, ~0ull);
                mark(last >> 6, tail);
            }
            n -= part;
            w = 0u;
        }
    });
    namedScratch.clear();
    forEachPage(pages & namedPages, [&](uint32_t p)
    {
        for (uint32_t i : namedOnPage[p])
        {
            if (namedAreas[i].logged || std::find(namedScratch.begin(), namedScratch.end(), i) != namedScratch.end())
                continue;
            for (const NamedShape::Block &b : namedShapes[namedAreas[i].shape].blocks)
                if (b.any & namedWrittenWords[b.block])
                {
                    namedScratch.push_back(i);
                    break;
                }
        }
    });
    for (uint16_t b : namedWritten)
        namedWrittenWords[b] = 0u;
    for (uint32_t i : namedScratch)
    {
        if (namedAreas[i].id & kNamedByContent)
        {
            NamedShape &s = namedShapes[namedAreas[i].shape];
            s.over = s.overFrame == frameCount ? s.over + 1u : 1u;
            s.overFrame = frameCount;
            if (s.over >= kRestless)
                s.restless = frameCount + kRestlessFrames;
        }
        namedDropArea(i);
    }
    if (!namedScratch.empty())
        count("named textures: areas written by a transfer without a name", namedScratch.size());
}

bool Renderer::namedUpload(const GsKeptPacket *k, const GsKeptPacket::Patch *p)
{
    if (!namedOn() || namedHold || !namedBegun || p->id == 0u)
    {
        namedSettle("a transfer that cannot wait");
        return false;
    }
    const GSTransferCommand c = namedBegin;
    const uint64_t pixels = static_cast<uint64_t>(c.trxreg.rrw) * c.trxreg.rrh;
    if (p->start != 0u || pixels == 0u || p->words.empty() || static_cast<uint64_t>(p->bytes) * 8u < pixels * bitsPerPixel(c.bitbltbuf.dpsm))
    {
        namedSettle("a transfer in parts");
        return false;
    }
    const uint32_t shape = namedShapeFor(*p);
    const PageSet pages = namedShapes[shape].pages;
    // (GPU writes of these pages go back first, as before any transfer.)
    syncPagesToVram(pages, "upload over it");
    // (gpuAny may hold more than the targets' pages: a write-back leaves its pages in it. Made exact before it is
    // believed: the first transfers after an effect that drew over the textures' pages, the shadows' 256 x 256
    // buffer at page 448, were carried out at once for it, with everything noted before them, in every picture.)
    if ((gpuAny & pages).any() && !g_pcEnv_PS2X_PC_NAMED_COARSE_GPU)
    {
        gpuAny.reset();
        for (const auto &t : targets)
            gpuAny |= t->gpuPages;
    }
    if ((gpuAny & pages).any())
    {
        namedSettle("a transfer onto a target's pages");
        return false;
    }
    count("named textures: transfers noted");
    for (uint32_t i : namedOnPage[namedShapes[shape].blocks.front().block >> 5])
        if (namedAreas[i].id == p->id)
        {
            namedBegun = false;
            count("named textures: transfers of what is there already");
            k->release();
            return true;
        }
    if (namedLog.size() >= kMaxLog)
        namedSettleLog("the list full");
    // Transfers noted before whose every word this one writes, and that no noted palette load reads: never carried out.
    // (Looked for only when some noted transfer writes one of its pages: the list is long now that the effects'
    // markers no longer have it carried out.)
    bool erased = false;
    for (size_t i = (namedLogPages & pages).any() ? namedLog.size() : 0u; i-- > 0;)
    {
        const NamedItem &e = namedLog[i];
        if (!e.packet || (namedShapes[e.shape].pages & pages).none() || !(namedPair(shape, e.shape) & 2u))
            continue;
        bool read = false;
        for (size_t j = i + 1u; j < namedLog.size(); ++j)
            read = read || (!namedLog[j].packet && namedLog[j].id == e.id);
        if (read)
            continue;
        e.packet->release();
        namedLog.erase(namedLog.begin() + static_cast<std::ptrdiff_t>(i));
        erased = true;
        count("named textures: transfers never carried out");
    }
    namedSharing(shape, namedScratch);
    for (uint32_t i : namedScratch)
        namedDropArea(i);
    namedAdd({p->id, shape, true});
    NamedItem &e = namedLog.emplace_back();
    e.packet = k; // (held by the recorded call; released when done or dropped)
    e.patch = p;
    e.command = c;
    e.shape = shape;
    e.id = p->id;
    namedBegun = false;
    if (erased)
    {
        namedLogPages.reset();
        for (const NamedItem &i : namedLog)
            if (i.packet)
                namedLogPages |= namedShapes[i.shape].pages;
    }
    else
        namedLogPages |= pages;
    ++namedSerial; // (the areas' pages are marked by namedAdd and namedDropArea: namedPageSig)
    return true;
}

// A palette load (one that loads: CLD is looked at before): noted when its colours have a name.
bool Renderer::namedLoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    if (!namedOn())
        return false;
    const bool t4 = fourBit(tex0.psm);
    const uint32_t first = clutBase(tex0.csa, t4) >> 4, n = t4 ? 1u : 16u;
    uint64_t area = 0;
    uint32_t words = ~0u;
    const uint64_t name = namedClutName(tex0, area, &words);
    bool same = name != 0u;
    for (uint32_t i = 0; i < n; ++i)
    {
        const uint64_t v = name ? mix(name, i) | 1u : 0u;
        uint64_t &at = namedClut[(first + i) & 15u];
        same = same && at == v;
        if (at != v)
        {
            at = v;
            ++namedSerial;
            namedClutMixOk = false;
        }
    }
    if (!name && detailStats())
    {
        char b[160];
        std::snprintf(b, sizeof(b), "named textures: no palette name: cbp %u (page %u) cpsm %x csm %u psm %x", tex0.cbp, tex0.cbp >> 5, tex0.cpsm, tex0.csm, tex0.psm);
        count(std::string(b));
    }
    // A palette without a name is noted too when nothing noted writes where it reads: the draws that use it have no
    // name and bring everything noted to be carried out, in order. (A palette the game loads again and again from a place nothing
    // named stands in, 17 times a picture in the menus, ended every wait before.)
    const bool unnamed = !name && !namedHold && words != ~0u && csmOk(tex0) && (namedShapes[words].pages & namedLogPages).none();
    if ((!name && !unnamed) || namedHold)
    {
        namedSettle(name ? "a palette load that cannot wait" : "a palette without a name");
        return false;
    }
    count(name ? "named textures: palette loads noted" : "named textures: palette loads without a name noted");
    if (same)
    {
        count("named textures: palettes loaded already");
        return true;
    }
    std::erase_if(namedLog, [&](const NamedItem &e) { return !e.packet && e.first >= first && e.first + e.count <= first + n; });
    if (namedLog.size() >= kMaxLog)
        namedSettleLog("the list full");
    NamedItem &e = namedLog.emplace_back();
    e.id = name ? area : kNamedNone;
    e.tex0 = tex0;
    e.texclut = texclut;
    e.first = first;
    e.count = n;
    return true;
}

void Renderer::namedCarry(const NamedItem e)
{
    if (e.packet)
    {
        beginTransfer(e.command);
        givenPatch = e.patch->words.data();
        givenPatchCount = static_cast<uint32_t>(e.patch->words.size());
        upload(e.packet->data.get() + e.patch->at, e.patch->bytes);
        givenPatch = nullptr;
        givenPatchCount = 0;
        e.packet->release();
        count("named textures: transfers carried out");
    }
    else
    {
        clutLoadNow(e.tex0, e.texclut);
        count("named textures: palette loads carried out");
    }
}

// Something reads the pages `need` of the GS memory and nothing else: only what was noted for them is carried out,
// in the game's order, with what has to go with it for the rest to come out the same later:
//   - every noted transfer on a page one of the chosen ones writes (two transfers may share words),
//   - every palette load noted before the last chosen transfer (it reads the memory as it was before it; the loads
//     keep their order between themselves),
//   - the transfer such a load reads its colours from.
// The rest waits on: the big texel transfers on other pages are the bulk of it.
void Renderer::namedSettlePages(const PageSet &need, const char *why)
{
    if (namedSettling || namedLog.empty() || (namedLogPages & need).none())
        return;
    const size_t n = namedLog.size();
    namedMark.assign(n, 0u);
    PageSet grow = need;
    for (bool more = true; more;)
    {
        more = false;
        size_t last = 0;
        bool any = false;
        for (size_t i = 0; i < n; ++i)
        {
            const NamedItem &e = namedLog[i];
            if (!e.packet)
                continue;
            if (!namedMark[i] && (namedShapes[e.shape].pages & grow).any())
            {
                namedMark[i] = 1u;
                if ((namedShapes[e.shape].pages & ~grow).any())
                {
                    grow |= namedShapes[e.shape].pages;
                    more = true;
                }
            }
            if (namedMark[i])
            {
                last = i;
                any = true;
            }
        }
        if (!any)
            return;
        for (size_t i = 0; i < last; ++i)
        {
            const NamedItem &e = namedLog[i];
            if (e.packet)
                continue;
            namedMark[i] = 1u;
            if (e.id == kNamedNone)
                continue;
            for (size_t j = 0; j < i; ++j)
                if (namedLog[j].packet && namedLog[j].id == e.id && !namedMark[j])
                {
                    namedMark[j] = 1u;
                    grow |= namedShapes[namedLog[j].shape].pages;
                    more = true;
                }
        }
    }
    namedSettling = true;
    count("named textures: what was noted for some pages carried out");
    if (detailStats())
        count(std::string("named textures: carried out for ") + why);
    size_t keep = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (!namedMark[i])
        {
            if (keep != i)
                namedLog[keep] = namedLog[i];
            ++keep;
            continue;
        }
        const NamedItem e = namedLog[i];
        namedCarry(e);
        if (e.packet)
            for (NamedArea &a : namedAreas)
                if (a.id == e.id && a.shape == e.shape)
                    a.logged = false;
    }
    count("named textures: noted items left waiting by a carry-out for some pages", keep);
    namedLog.resize(keep);
    namedLogPages.reset();
    for (const NamedItem &i : namedLog)
        if (i.packet)
            namedLogPages |= namedShapes[i.shape].pages;
    namedSettling = false;
}

// What was noted, carried out in the game's order.
void Renderer::namedSettleLog(const char *why)
{
    if (namedSettling || namedLog.empty())
        return;
    namedSettling = true;
    count("named textures: what was noted carried out");
    if (detailStats())
        count(std::string("named textures: carried out for ") + why);
    for (size_t i = 0; i < namedLog.size(); ++i)
        namedCarry(namedLog[i]);
    namedLog.clear();
    namedLogPages.reset();
    for (NamedArea &a : namedAreas)
        a.logged = false;
    namedSettling = false;
}

void Renderer::namedSettle(const char *why)
{
    if (namedSettling)
        return;
    namedSettleLog(why);
    if (namedBegun)
    {
        namedBegun = false;
        beginTransfer(namedBegin);
    }
}

// The palette buffer was loaded some other way (a replayed library run).
void Renderer::namedForgetClut()
{
    namedClut.fill(0u);
    ++namedSerial;
    namedClutMixOk = false;
}

void Renderer::namedReset()
{
    for (const NamedItem &e : namedLog)
        if (e.packet)
            e.packet->release();
    namedLog.clear();
    namedLogPages.reset();
    namedAreas.clear();
    namedAreasFree.clear();
    for (auto &l : namedOnPage)
        l.clear();
    namedPageSig.fill(0u);
    namedPages.reset();
    namedBegun = false;
    namedTex.clear();
    namedMemo.fill(NamedMemo{});
    namedForgetClut();
    ++namedOtherSerial;
    ++namedGen;
}

// Once per picture, between draws: the names start again when there are very many.
void Renderer::namedFrame()
{
    if (namedTex.size() > 32768u)
    {
        namedTex.clear();
        namedMemo.fill(NamedMemo{});
        ++namedSerial;
        ++namedOtherSerial;
    }
}
} // namespace ps2x::pc_renderer
