// [legendia] The game's text drawn from an atlas of its letters (text_item.h; docs/journal/pc-renderer.md "The text taken
// over where the game draws it"). A series whose texture is kAtlasTexture holds sprites of letters' cells. A letter's
// picture is put into the atlas once, the first time a series comes after the game has made it known; a texture pack's
// picture of the letter is found by the name PCSX2 gives the 64 x 64 texture the game itself would have made for it.
#include "../renderer.h"

#include "pc_glyph_comp.h"

namespace ps2x::pc_renderer
{
namespace
{
constexpr uint32_t kAtlasW = 1024u;
inline uint32_t glyphOf(const GSVertex &v) { return (v.v >> 4) / text::kCellH * text::kCellsPerRow + (v.u >> 4) / text::kCellW; }
} // namespace

// The atlas with room for `count` letters, and those not in it yet put there.
void Renderer::textUpload(uint32_t known)
{
    uint32_t rows = std::max<uint32_t>(textRows, 8u);
    while (rows * text::kCellsPerRow < known)
        rows *= 2u;
    ensureCmd();
    endPass("pass end: target change");
    if (rows != textRows || !textAtlas)
    {
        // A higher atlas: every letter again, the pack's too.
        textRows = rows;
        Vulkan::ImageCreateInfo info = Vulkan::ImageCreateInfo::immutable_2d_image(kAtlasW, rows * text::kCellH, VK_FORMAT_R8G8B8A8_UNORM);
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        info.layout = Vulkan::ImageLayout::General;
        textAtlas = createImage(info);
        if (!textAtlas)
            return;
        cmd->image_barrier(*textAtlas, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
        textInAtlas = 0;
        textPackAtlas.reset();
        for (auto &g : textPack)
            if (g.state == 3u)
                g.state = 2u;
        textSources.clear();
        count("text: atlases made");
    }
    gpuSection("text atlas");
    gpuUse(textAtlas.get(), GpuUse::TransferWrite);
    gpuSync();
    for (uint32_t id = textInAtlas; id < known; ++id)
    {
        const text::Glyph &g = text::g_glyphs[id];
        const VkOffset3D at{static_cast<int32_t>((id % text::kCellsPerRow) * text::kCellW), static_cast<int32_t>((id / text::kCellsPerRow) * text::kCellH), 0};
        uint32_t *const d = static_cast<uint32_t *>(cmd->update_image(*textAtlas, at, {text::kCellW, text::kCellH, 1u}, text::kCellW, text::kCellH, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}));
        for (uint32_t y = 0; y < text::kCellH; ++y)
            for (uint32_t x = 0; x < text::kCellW; ++x)
                d[y * text::kCellW + x] = g.palette[g.index(x, y)];
        count("text: letters put into the atlas");
    }
    textInAtlas = known;
    gpuUse(textAtlas.get(), GpuUse::FragSampled);
    gpuSync();
}

Vulkan::Program *Renderer::textCopyProgram()
{
    if (!textCopyProg)
    {
        Vulkan::ResourceLayout cl{};
        cl.push_constant_size = 24;
        cl.sets[0].sampled_image_mask = 1u << 0;
        cl.sets[0].storage_image_mask = 1u << 1;
        cl.sets[0].fp_mask = 3u;
        for (int b = 0; b < 2; ++b)
            cl.sets[0].meta[b].array_size = 1;
        textCopyProg = device.request_program(pc_glyph_comp, sizeof(pc_glyph_comp), &cl);
    }
    return textCopyProg;
}

// The name PCSX2 gives the letter's texture: 64 x 64 4-bit texels, the letter's picture at (kX, kY) and nothing else, and its 16 colours.
void Renderer::textPackName(uint32_t id, PackGlyph &p)
{
    const text::Glyph &g = text::g_glyphs[id];
    textScratch.assign(8192u, 0u); // (one page of 4-bit texels)
    const uint32_t *const swz = gsupload::swizzleTables().data();
    const gsupload::Locator loc(GS_PSM_T4);
    for (uint32_t y = 0; y < g.rows; ++y)
        for (uint32_t x = 0; x < g.columns; ++x)
        {
            const uint32_t a = loc.bitAddr(swz, 0u, 1u, x + text::kX, y + text::kY);
            textScratch[a >> 3] |= static_cast<uint8_t>(g.index(x + text::kX, y + text::kY) << (a & 7u));
        }
    const texrep::Region r = texrep::regionOf(6u, 6u, 5u); // (CLAMP on both axes: no region)
    std::array<uint32_t, 256> clut{};
    std::copy(g.palette.begin(), g.palette.end(), clut.begin());
    std::vector<uint8_t> scratch;
    p.name = texrep::Name{};
    if (!texrep::hashTexture(textScratch.data(), 0u, 1u, GS_PSM_T4, 6u, 6u, r, p.name.tex, scratch))
    {
        p.state = 1u;
        return;
    }
    p.name.bits = texrep::nameBits(GS_PSM_T4, 6u, 6u, 0u, 0u, false);
    p.name.clut = texrep::hashClut(clut.data(), GS_PSM_T4, GS_PSM_CT32, 0u, 0u, 0u, false);
    p.maxA = texrep::clutMaxAlpha(clut.data(), GS_PSM_T4, GS_PSM_CT32, 0u, 0u, 0u, false);
    const bool hit = trPack.files.count(p.name) != 0u;
    p.state = hit ? 2u : 1u;
    count(hit ? "text: letters the texture pack has" : "text: letters the texture pack does not have");
    if (trLog && trSeen.emplace(p.name, hit).second)
    {
        std::fprintf(trLog, "%s %s text\n", hit ? "HIT " : "miss", texrep::formatName(p.name).c_str());
        std::fflush(trLog);
    }
}

// What the letter is drawn from now (an index into textSources).
uint32_t Renderer::textSource(uint32_t id)
{
    if (!g_pcEnv_PS2X_TEX_REPLACE)
        return 0u;
    PackGlyph &p = textPack[id];
    if (p.state == 0u)
    {
        trOpen();
        textPackName(id, p);
    }
    if (p.state == 2u)
    {
        TrImage &ti = trImages[p.name];
        if (ti.state == 0)
            trRequest(p.name, ti);
        if (ti.state == 3)
            p.state = 1u;
        else if (ti.state == 2 && ti.image)
        {
            // Into the pack's atlas: at the scale of the first picture seen (a larger one later makes a larger atlas).
            const uint32_t iw = ti.image->get_width(), ih = ti.image->get_height();
            const uint32_t scale = std::clamp<uint32_t>(std::min(iw, ih) / 64u, 1u, 8u);
            ensureCmd();
            endPass("pass end: target change");
            if (!textPackAtlas || scale > textPackScale)
            {
                textPackScale = scale;
                Vulkan::ImageCreateInfo info = Vulkan::ImageCreateInfo::immutable_2d_image(kAtlasW * scale, textRows * text::kCellH * scale, VK_FORMAT_R8G8B8A8_UNORM);
                info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                info.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                info.layout = Vulkan::ImageLayout::General;
                textPackAtlas = createImage(info);
                if (!textPackAtlas)
                {
                    p.state = 1u;
                    return 0u;
                }
                cmd->image_barrier(*textPackAtlas, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                for (auto &g : textPack)
                    if (g.state == 3u)
                        g.state = 2u;
                textSources.resize(std::min<size_t>(textSources.size(), 1u));
                count("text: texture pack atlases made");
            }
            gpuSection("text pack atlas");
            gpuUse(ti.image.get(), GpuUse::CompSampled);
            gpuUse(textPackAtlas.get(), GpuUse::CompStorageWrite);
            gpuSync();
            cmd->set_program(textCopyProgram());
            appliedCmd = nullptr;
            cmd->set_texture(0, 0, ti.image->get_view(), Vulkan::StockSampler::LinearClamp);
            cmd->set_storage_texture(0, 1, textPackAtlas->get_view());
            struct
            {
                int32_t at[2], size[2];
                float step[2];
            } push{{static_cast<int32_t>((id % text::kCellsPerRow) * text::kCellW * textPackScale), static_cast<int32_t>((id / text::kCellsPerRow) * text::kCellH * textPackScale)},
                   {static_cast<int32_t>(text::kCellW * textPackScale), static_cast<int32_t>(text::kCellH * textPackScale)},
                   {static_cast<float>(iw) / static_cast<float>(64u * textPackScale), static_cast<float>(ih) / static_cast<float>(64u * textPackScale)}};
            cmd->push_constants(&push, 0, sizeof(push));
            cmd->dispatch((static_cast<uint32_t>(push.size[0]) + 7u) / 8u, (static_cast<uint32_t>(push.size[1]) + 7u) / 8u, 1u);
            gpuUse(textPackAtlas.get(), GpuUse::FragSampled);
            gpuSync();
            tcBound = false;
            uint32_t s = 1u;
            while (s < textSources.size() && textSources[s].maxA != p.maxA)
                ++s;
            if (s >= 250u)
            {
                p.state = 1u;
                return 0u;
            }
            if (s >= textSources.size())
            {
                textSources.resize(std::max<size_t>(s + 1u, 1u));
                textSources[s].maxA = p.maxA;
            }
            p.source = static_cast<uint8_t>(s);
            p.state = 3u;
            count("text: texture pack letters put into the atlas");
        }
    }
    return p.state == 3u ? p.source : 0u;
}

// The texture of a source, for submitOne (namedForce): the atlas as a picture sampled whole.
NamedTex *Renderer::textTexture(uint32_t source)
{
    if (textSources.empty())
        textSources.resize(1u);
    Source &s = textSources[source];
    const Vulkan::ImageHandle &image = source == 0u ? textAtlas : textPackAtlas;
    const int32_t slot = trTableSlot(image);
    NamedTex &t = s.tex;
    if (!t.ok || t.image.get() != image.get() || t.offset[1] != slot)
    {
        t = NamedTex{};
        t.serial = ++namedTexSerial;
        t.ok = true;
        t.image = image;
        t.offset[0] = source == 0u ? -1 : s.maxA; // (pc_draw.frag replacementTexel: the alpha no higher than this)
        t.offset[1] = slot;
        t.minA = 0;
        t.origMinA = 0;
    }
    return &t;
}

void Renderer::textSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count_, const GSPrimGeom *geometry, const PcVertex *preVerts)
{
    const uint32_t known = text::g_glyphCount.load(std::memory_order_acquire);
    if (textInAtlas < known || !textAtlas)
        textUpload(known);
    if (!textAtlas)
        return;
    if (g_pcEnv_PS2X_TEX_REPLACE && trLoader.ready.load(std::memory_order_acquire) != 0u)
        trTakeLoaded();
    GSDrawState st = state;
    GSTex0Reg &tex = st.context.tex0;
    tex.tbp0 = 0x3FF0u; // (where the game's own letters were: no target's pages)
    tex.tbw = 1;
    tex.psm = GS_PSM_CT32;
    tex.tw = 10;
    tex.th = static_cast<uint8_t>(std::countr_zero(textRows * text::kCellH));
    st.textureHeight = static_cast<uint16_t>(textRows * text::kCellH);
    const int k = preVerts ? pcPrimVertexCount(st, 2) : 0;
    count("text: rectangles", count_);
    for (uint32_t i = 0; i < count_;)
    {
        const uint32_t id = glyphOf(vertices[static_cast<size_t>(i) * 2u]);
        const uint32_t source = id < known ? textSource(id) : 0u;
        uint32_t n = 1;
        while (i + n < count_)
        {
            const uint32_t next = glyphOf(vertices[static_cast<size_t>(i + n) * 2u]);
            if (next != id && (next < known ? textSource(next) : 0u) != source)
                break;
            ++n;
        }
        namedForce = textTexture(source);
        textDraw = true;
        submitSeries(st, stateGen, vertices + static_cast<size_t>(i) * 2u, n, 2u, geometry ? geometry + i : nullptr, preVerts ? preVerts + static_cast<size_t>(i) * k : nullptr);
        textDraw = false;
        namedForce = nullptr;
        i += n;
    }
}
} // namespace ps2x::pc_renderer
