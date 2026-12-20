// GSPcBackend, the PC renderer's public face (runtime/gs/gs_pc_backend.h): forwards to the Renderer.
#include "renderer.h"

using namespace ps2x::pc_renderer;

// Presents left that show a letterboxed still picture (Renderer::letterboxPicture; the present's 4:3).
std::atomic<int> g_legendiaPicturePresents{0};

struct GSPcBackend::Impl : Renderer
{
    using Renderer::Renderer;
};
GSPcBackend::GSPcBackend(Vulkan::Device &device) : m(std::make_unique<Impl>(device))
{
    GSMem::InitLookupTables();
}
GSPcBackend::~GSPcBackend() = default;

void GSPcBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    Impl::EntryTime e_(*m);
    (void)vramSize;
    m->vram = vram;
    if (!m->vramGpu)
        m->createGpuResources();
    if (texFilter() != 0)
        m->device.configure_default_geometry_samplers(static_cast<float>(texFilter()), 0.0f);
    Reset();
}
void GSPcBackend::Reset()
{
    Impl::EntryTime e_(*m);
    m->flushBatch();
    m->endPass();
    m->targets.clear();
    m->textures.clear();
    m->pageVersion.fill(0u);
    m->tcClear();
    m->namedReset();
    m->clutGpuSlot = -1;
    m->clutSnapActive = false;
    m->snapDrop();
    m->cpuClut.fill(0u); // [legendia] slot -1: no CLUT loaded (zeros), known on the CPU
    m->trClut.fill(0u); // [legendia] (as the CPU CLUT: zeros, known)
    m->trClutOk.fill(true);
    ++m->trClutVer;
    m->cpuClutKnown = true;
    m->lastClutLoad = {};
    m->clutCbpReg[0] = m->clutCbpReg[1] = 0u;
    m->dropFast();
    ++m->resolveEpoch;
    m->vramDirty.set();
}
// Debug PS2X_PC_SERIES_LOG=<first picture>,<count>: every series of primitives the GIF path hands over in those
// pictures, with its state in short and the box of its positions.
static uint64_t s_seriesPicture = 0;
static void seriesLog(const char *how, const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t per)
{
    static const char *const s_env = envKept("PS2X_PC_SERIES_LOG");
    if (!s_env)
        return;
    static const unsigned long long s_first = std::strtoull(s_env, nullptr, 10);
    static const unsigned long long s_count = std::strchr(s_env, ',') ? std::strtoull(std::strchr(s_env, ',') + 1, nullptr, 10) : 1ull;
    if (s_seriesPicture < s_first || s_seriesPicture >= s_first + s_count)
        return;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (uint32_t i = 0; i < count * per; ++i)
    {
        x0 = std::min(x0, v[i].x), y0 = std::min(y0, v[i].y);
        x1 = std::max(x1, v[i].x), y1 = std::max(y1, v[i].y);
    }
    const auto &c = st.context;
    std::fprintf(stderr, "[series] p%llu %s n=%u per=%u type=%d tme=%d abe=%d fbp=%x fbw=%u fpsm=%x msk=%08x tbp=%x tpsm=%x tw=%u th=%u cbp=%x alpha=%llx test=%llx zmsk=%d z=%.0f rgba=%02x%02x%02x%02x box %.0f,%.0f-%.0f,%.0f\n",
                 static_cast<unsigned long long>(s_seriesPicture), how, count, per, static_cast<int>(st.prim.type), st.prim.tme, st.prim.abe, c.frame.fbp,
                 c.frame.fbw, c.frame.psm, c.frame.fbmsk, st.prim.tme ? c.tex0.tbp0 : 0u, c.tex0.psm, c.tex0.tw, c.tex0.th, c.tex0.cbp,
                 static_cast<unsigned long long>(c.alpha), static_cast<unsigned long long>(c.test), c.zbuf.zmask, v[0].z, v[0].r, v[0].g, v[0].b, v[0].a, x0, y0, x1, y1);
}
void GSPcBackend::Submit(const GSPrimitiveBatch &batch)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kSeries);
    Impl::EntryTime e_(*m);
    seriesLog(m->fxOpen ? (m->fxDrop ? "one-dropped" : "one-fx") : "one", batch.state, batch.vertices.data(), 1u, batch.vertexCount);
    if (m->fxOpen)
    {
        if (m->fxDrop)
            return;
        FxQueued q;
        q.batch = batch;
        m->fxQueue.push_back(q);
        return;
    }
    Impl::ScopeTime t_(*m, "time ns: entry Submit (incl.)");
    m->Submit(batch);
}
void GSPcBackend::SubmitSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kSeries);
    Impl::EntryTime e_(*m);
    seriesLog(m->fxOpen ? (m->fxDrop ? "dropped" : "fx") : "series", state, vertices, count, verticesPer);
    if (m->fxOpen)
    {
        if (m->fxDrop)
            return;
        // A native effect records its primitives (as Submit does, one entry each).
        for (uint32_t i = 0; i < count; ++i)
        {
            FxQueued q;
            q.batch.state = state;
            q.batch.stateGen = stateGen;
            q.batch.vertexCount = verticesPer;
            for (uint32_t k = 0; k < verticesPer; ++k)
                q.batch.vertices[k] = vertices[static_cast<size_t>(i) * verticesPer + k];
            m->fxQueue.push_back(q);
        }
        return;
    }
    // Test (gs_compare): PS2X_PC_TEST_SERIES=1 works out the series' geometry and vertices here, as the decode thread
    // does in the game, so the comparison takes the same path (submitSeries' runs).
    static const bool s_testSeries = std::getenv("PS2X_PC_TEST_SERIES") != nullptr;
    if (s_testSeries && WantsSeriesGeometry())
    {
        static thread_local std::vector<GSPrimGeom> geometry;
        static thread_local std::vector<PcVertex> verts;
        geometry.resize(count);
        verts.resize(static_cast<size_t>(count) * 6u);
        SeriesGeometry(state, vertices, count, verticesPer, geometry.data());
        SeriesVertices(state, vertices, count, verticesPer, verts.data(), geometry.data());
        return SubmitSeriesGeometry(state, stateGen, vertices, count, verticesPer, geometry.data(), verts.data());
    }
    Impl::ScopeTime t_(*m, "time ns: entry Submit (incl.)");
    m->submitSeries(state, stateGen, vertices, count, verticesPer);
}
bool GSPcBackend::DropsNativeFxDraws() const { return true; }
bool GSPcBackend::WantsSeriesGeometry() const
{
    static const bool s_off = std::getenv("PS2X_PC_NO_SERIES_GEOMETRY") != nullptr;
    return !s_off;
}
// [legendia] On the decode thread: reads only its arguments (and the scale, fixed at start).
void GSPcBackend::SeriesGeometry(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, GSPrimGeom *out) const
{
    const uint32_t scale = pcScale();
    const bool tri8 = pcTriSeriesSimd(state, verticesPer);
    if (tri8 || pcSpriteSeriesSimd(state, verticesPer))
    {
        if (tri8)
            pcTriGeometry8(state, vertices, count, scale, out);
        else
            pcSpriteGeometry8(state, vertices, count, out);
        if (pcSeriesSimdCheck())
            for (uint32_t i = 0; i < count; ++i)
            {
                GSPrimGeom g{};
                pcPrimGeometry(state, vertices + static_cast<size_t>(i) * verticesPer, verticesPer, scale, g);
                const bool same = std::memcmp(g.box, out[i].box, sizeof(g.box)) == 0 && g.flags == out[i].flags &&
                                  (!g.flags || std::memcmp(g.texBox, out[i].texBox, sizeof(g.texBox)) == 0);
                if (!same)
                {
                    static int s_shown = 0;
                    if (s_shown++ < 6)
                        std::fprintf(stderr, "[series simd] geom scalar box %d %d %d %d tex %d %d %d %d fl %u | simd box %d %d %d %d tex %d %d %d %d fl %u (tme %d fst %d lin %d clamp %llx)\n",
                                     g.box[0], g.box[1], g.box[2], g.box[3], g.texBox[0], g.texBox[1], g.texBox[2], g.texBox[3], g.flags,
                                     out[i].box[0], out[i].box[1], out[i].box[2], out[i].box[3], out[i].texBox[0], out[i].texBox[1], out[i].texBox[2], out[i].texBox[3], out[i].flags,
                                     (int)state.prim.tme, (int)state.prim.fst, (int)state.linearFilter, (unsigned long long)state.context.clamp);
                }
                pcSeriesSimdCount(same, "geometry");
            }
        return;
    }
    for (uint32_t i = 0; i < count; ++i)
        pcPrimGeometry(state, vertices + static_cast<size_t>(i) * verticesPer, verticesPer, scale, out[i]);
}
size_t GSPcBackend::SeriesVertexBytes(const GSDrawState &state, uint32_t count, uint8_t verticesPer) const
{
    static const bool s_off = std::getenv("PS2X_PC_NO_SERIES_VERTICES") != nullptr; // debug: vertices on the worker
    return s_off ? 0u : static_cast<size_t>(count) * pcPrimVertexCount(state, verticesPer) * sizeof(PcVertex);
}
// [legendia] On the decode thread: reads only its arguments (and the scale, fixed at start). At offset 0 and the depth
// scale the state implies; the worker uses them when its target matches (submitOne).
// A primitive whose geometry box is empty (outside the scissor, no area) draws nothing: submitOne returns before it
// reads its vertices, so they are not worked out (zeros instead).
void GSPcBackend::SeriesVertices(const GSDrawState &state, const GSVertex *vertices, uint32_t count, uint8_t verticesPer, void *out,
                                 const GSPrimGeom *geometry) const
{
    const uint32_t scale = pcScale();
    const double zscale = pcStateZScale(state);
    const int k = pcPrimVertexCount(state, verticesPer);
    PcVertex *o = static_cast<PcVertex *>(out);
    auto soften = [&]
    {
        if (verticesPer == 3u && pcSoftSmokeState(state))
            for (uint32_t i = 0; i < count; ++i)
                pcSoftSmokeFade(state, vertices + static_cast<size_t>(i) * 3u, 3, o + static_cast<size_t>(i) * k, k);
    };
    const bool tri8 = pcTriSeriesSimd(state, verticesPer);
    if (tri8 || pcSpriteSeriesSimd(state, verticesPer))
    {
        if (tri8)
            pcTriVertices8(state, vertices, count, scale, zscale, geometry, o);
        else
            pcSpriteVertices8(state, vertices, count, scale, zscale, geometry, o);
        if (pcSeriesSimdCheck())
            for (uint32_t i = 0; i < count; ++i)
            {
                PcVertex ref[6] = {};
                if (!(geometry && (geometry[i].box[2] <= geometry[i].box[0] || geometry[i].box[3] <= geometry[i].box[1])))
                    pcPrimVertices(state, vertices + static_cast<size_t>(i) * verticesPer, verticesPer, scale, 0, 0, zscale, ref);
                const bool same = std::memcmp(ref, o + static_cast<size_t>(i) * k, static_cast<size_t>(k) * sizeof(PcVertex)) == 0;
                if (!same)
                {
                    static int s_shown = 0;
                    if (s_shown++ < 6)
                        for (int c = 0; c < k; ++c)
                        {
                            const PcVertex &a = ref[c], &b = o[static_cast<size_t>(i) * k + c];
                            std::fprintf(stderr, "[series simd] v%d scalar %a %a %a %08x %a %a %a %a | simd %a %a %a %08x %a %a %a %a\n", c,
                                         a.x, a.y, a.z, a.rgba, a.s, a.t, a.q, a.fog, b.x, b.y, b.z, b.rgba, b.s, b.t, b.q, b.fog);
                        }
                }
                pcSeriesSimdCount(same, "vertices");
            }
        if (tri8)
            pcSnapRects(state, vertices, count, scale, geometry, o);
        soften();
        return;
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        if (geometry && (geometry[i].box[2] <= geometry[i].box[0] || geometry[i].box[3] <= geometry[i].box[1]))
        {
            std::memset(o + static_cast<size_t>(i) * k, 0, static_cast<size_t>(k) * sizeof(PcVertex));
            continue;
        }
        pcPrimVertices(state, vertices + static_cast<size_t>(i) * verticesPer, verticesPer, scale, 0, 0, zscale, o + static_cast<size_t>(i) * k);
    }
    if (verticesPer == 3u)
        pcSnapRects(state, vertices, count, scale, geometry, o);
    soften();
}
void GSPcBackend::SubmitSeriesGeometry(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer,
                                       const GSPrimGeom *geometry, const void *vertexData)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kSeries);
    if (m->fxOpen) // (a native effect records its primitives; their geometry is worked out when they are drawn)
    {
        if (m->fxDrop)
            return;
        return SubmitSeries(state, stateGen, vertices, count, verticesPer);
    }
    seriesLog("geom", state, vertices, count, verticesPer);
    Impl::EntryTime e_(*m);
    Impl::ScopeTime t_(*m, "time ns: entry Submit (incl.)");
    m->submitSeries(state, stateGen, vertices, count, verticesPer, geometry, static_cast<const PcVertex *>(vertexData));
}
void GSPcBackend::SubmitModelBlock(const void *block, uint32_t sizeBytes)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kModelData);
    Impl::EntryTime e_(*m);
    m->modelBlock(block, sizeBytes);
}
void GSPcBackend::SubmitModelDraw(const GSDrawState &state, uint64_t stateGen, uint32_t passAndFog)
{
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kModelFirst);
    Impl::EntryTime e_(*m);
    Impl::ScopeTime t_(*m, "time ns: entry Submit (incl.)");
    m->submitModelFirst(state, stateGen, passAndFog);
}
// [legendia] A material the frontend knows (gs_frontend_model.cpp "Materials"): its group's calls kept here, and a group of
// it as one call. The renderer sees what it saw when each of them came as a call of its own.
void GSPcBackend::DefineModelMaterial(uint32_t id, const void *ops, uint32_t sizeBytes)
{
    if (id >= 65536u)
        return;
    if (m->materialOps.size() <= id)
        m->materialOps.resize(id + 1u);
    std::vector<GSModelMaterialOp> &v = m->materialOps[id];
    v.resize(sizeBytes / sizeof(GSModelMaterialOp));
    if (!v.empty())
        std::memcpy(static_cast<void *>(v.data()), ops, v.size() * sizeof(GSModelMaterialOp));
    if (m->materialPures.size() <= id)
        m->materialPures.resize(id + 1u);
    std::vector<uint64_t> &pures = m->materialPures[id];
    pures.resize(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        pures[i] = v[i].kind == GSModelMaterialOp::kDraw ? m->stateSignaturePure(v[i].state) : 0u;
    m->count("model materials defined");
}
void GSPcBackend::SubmitModelMaterial(const void *block, uint32_t sizeBytes, uint32_t id, uint64_t genBase)
{
    SubmitModelGroup(block, sizeBytes);
    if (id < m->materialOps.size())
    {
        const uint64_t *pure = m->materialPures[id].data();
        for (const GSModelMaterialOp &op : m->materialOps[id])
        {
            switch (op.kind)
            {
            case GSModelMaterialOp::kClut:
                LoadClut(op.tex0, op.texclut);
                break;
            case GSModelMaterialOp::kDraw:
                m->materialPure = pure;
                SubmitModelDraw(op.state, genBase + op.gen, op.passAndFog);
                m->materialPure = nullptr;
                break;
            default:
                TextureFlush();
                break;
            }
            ++pure;
        }
    }
    EndModelGroup();
    m->count("model groups of a known material");
}
void GSPcBackend::SubmitModelGroup(const void *block, uint32_t sizeBytes)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kModelData);
    Impl::EntryTime e_(*m);
    m->modelGroup(block, sizeBytes);
}
// The first strip's passes again for each of the others. The game's register writes load the CLUT before each pass; here
// the passes of a material that loads one or more palettes in turn are drawn with the CLUT slots the first strip's
// loads gave, and a load is made again only for a pass whose state is not among the resolved ones. The CLUT buffer ends
// as the last load leaves it. (A texture flush between the passes: nothing wrote a texture since.)
void GSPcBackend::EndModelGroup()
{
    m->modelRelease();
    Impl &r = *m;
    if (!r.groupOpen)
        return;
    r.groupOpen = false;
    // [legendia] The passes whose textures have names need no palette in the buffer. At the first one that does, what
    // was noted is carried out and nothing put off until the group is done.
    auto live = [&](const Impl::GroupCall &c) { return !Impl::namedCheck() && c.named && c.namedAt == r.namedGen && c.named->ok; };
    const size_t loads = r.groupLoads.size();
    const bool turns = loads > 1u;
    size_t applied = loads - 1u; // the load the CLUT buffer is as after
    int32_t slot = r.clutGpuSlot;
    bool slot16 = r.clut16;
    auto loadUpTo = [&](size_t want)
    {
        r.clutGpuSlot = slot;
        r.clut16 = slot16;
        while (applied != want)
        {
            applied = applied + 1u < loads ? applied + 1u : 0u;
            LoadClut(r.groupLoads[applied].first, r.groupLoads[applied].second);
        }
        slot = r.clutGpuSlot;
        slot16 = r.clut16;
    };
    auto holdNow = [&](const Impl::GroupCall &why)
    {
        if (r.namedHold || !r.namedOn())
            return;
        r.namedSettle("a model group's later strips");
        r.namedHold = true;
        slot = r.clutGpuSlot;
        slot16 = r.clut16;
        r.groupSnap = r.groupSnap || r.clutSnapActive || !r.pendingCluts.empty() || slot < 0;
        r.count("model groups: later strips with a palette loaded");
        if (r.detailStats())
        {
            const GSTex0Reg &t = why.state.context.tex0;
            char b[200];
            std::snprintf(b, sizeof(b), "model groups: no name for tbp %u tbw %u psm %x %ux%u cbp %u csa %u lin %d, pass %u, learned %d", t.tbp0, t.tbw, t.psm, 1u << t.tw, 1u << t.th,
                          t.cbp, t.csa, why.state.linearFilter ? 1 : 0, why.passAndFog & 0xFFu, why.named ? 1 : 0);
            r.count(std::string(b));
        }
    };
    for (size_t i = 1; i < r.groupStrips.size(); ++i)
    {
        Impl::EntryTime e_(r);
        {
            ps2x::pc_renderer::PcTsc tsc_(ps2x::pc_renderer::PcTsc::kModelData);
            r.modelGroupStrip(i);
        }
        for (size_t k = 0; k < r.groupCalls.size(); ++k)
        {
            Impl::GroupCall &c = r.groupCalls[k];
            ps2x::pc_renderer::PcTsc tsc_(ps2x::pc_renderer::PcTsc::kModelLater);
            // (The strip as one instance of its material's pair, when the strip before it was: both passes at once.)
            if (r.stripPair.ok && r.stripPair.callBase == k && k + 1u < r.groupCalls.size() && (live(c) || (c.plain && !r.namedHold)) &&
                (live(r.groupCalls[k + 1u]) || (r.groupCalls[k + 1u].plain && !r.namedHold)) && r.stripPairAgain(k))
            {
                ++k;
                continue;
            }
            if (live(c))
            {
                r.namedForce = c.named;
                r.groupCallAgain(k);
                r.namedForce = nullptr;
                continue;
            }
            if (c.plain && !r.namedHold)
            {
                r.groupCallAgain(k);
                continue;
            }
            if (GSPrimGeom g{}; !r.namedHold && r.namedOn() && !r.modelBox(c.state, g))
                continue; // (nothing of it in the picture: nothing to load for it)
            holdNow(c);
            const size_t want = c.load < loads ? c.load : loads - 1u; // (a pass before the first load: the last one's)
            if (turns && want != applied)
            {
                if (r.groupSnap)
                    loadUpTo(want);
                else
                {
                    r.clutGpuSlot = c.clutSlot;
                    r.clut16 = c.clut16;
                }
            }
            else if (turns)
            {
                r.clutGpuSlot = slot;
                r.clut16 = slot16;
            }
            if (c.sig != 0u && !r.groupSnap && r.clutGpuSlot == c.clutSlot && r.clut16 == c.clut16)
            {
                r.lastSig = c.sig;
                r.sigStateGen = c.gen;
                r.sigClutSlot = c.clutSlot;
                r.sigClut16 = c.clut16;
                r.sigClutSnap = 0u;
            }
            r.submitFastOnly = turns && want != applied;
            r.namedSkip = r.submitFastOnly;
            r.submitMissed = false;
            r.submitModel(c.state, c.gen, c.passAndFog);
            r.submitFastOnly = false;
            r.namedSkip = false;
            if (r.submitMissed)
            {
                loadUpTo(want);
                r.submitModel(c.state, c.gen, c.passAndFog);
                r.count("model groups: a palette loaded again");
            }
            if (c.sig == 0u || c.clutSlot != r.clutGpuSlot || c.clut16 != r.clut16)
            {
                c.clutSlot = r.clutGpuSlot;
                c.clut16 = r.clut16;
                c.sig = r.sigStateGen == c.gen ? r.lastSig : 0u;
            }
        }
    }
    if (loads != 0u)
        loadUpTo(loads - 1u);
    r.namedHold = false;
    r.modelStrip = nullptr;
    r.modelValid = false;
}
void GSPcBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kClut);
    if (m->groupOpen && tex0.cld != 0u && (tex0.psm == GS_PSM_T8 || tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T8H || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH))
        m->noteGroupClut(tex0, texclut);
    Impl::EntryTime e_(*m);
    // [legendia] The GS's rule for when a TEX0 / TEX2 write loads the CLUT buffer (as the software GS,
    // gs_cpu_backend.cpp LoadClutNow; paraLLEl-GS has the same): only for an indexed texture format, and
    // by CLD: 0 no load, 1 load, 2 / 3 load and keep CBP in CBP0 / CBP1, 4 / 5 load only when CBP differs from the
    // kept one. Until 2026-12-14 every write loaded: the game's writes for its 32-bit textures (CBP 0) each read 256
    // "entries" out of the frame buffer at page 0, which no draw used, and every 16-entry load after one had to be
    // worked out on the GPU behind it (1 216 of a battle frame's 3 382 loads).
    static const bool s_everyWrite = std::getenv("PS2X_PC_CLUT_EVERY_TEX0") != nullptr; // debug: as before
    if (!s_everyWrite)
    {
        if (tex0.psm != GS_PSM_T8 && tex0.psm != GS_PSM_T4 && tex0.psm != GS_PSM_T8H && tex0.psm != GS_PSM_T4HL && tex0.psm != GS_PSM_T4HH)
            return;
        switch (tex0.cld)
        {
        case 1u:
            break;
        case 2u:
        case 3u:
            m->clutCbpReg[tex0.cld & 1u] = tex0.cbp;
            break;
        case 4u:
        case 5u:
            if (m->clutCbpReg[tex0.cld & 1u] == tex0.cbp)
                return;
            m->clutCbpReg[tex0.cld & 1u] = tex0.cbp;
            break;
        default:
            return;
        }
    }
    if (m->fxOpen)
    {
        FxQueued q;
        q.kind = 1;
        q.tex0 = tex0;
        q.texclut = texclut;
        m->fxQueue.push_back(q);
        return;
    }
    Impl::ScopeTime t_(*m, "time ns: entry LoadClut (incl.)");
    if (m->namedLoadClut(tex0, texclut)) // [legendia] noted (textures/named.cpp)
        return;
    m->clutLoadNow(tex0, texclut);
}
// (A load that loads, carried out.)
void Renderer::clutLoadNow(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    // [legendia] A CLUT a target holds: read from a copy of the target (no write-back; Impl::clutFromTarget).
    if (clutFromTarget(tex0))
    {
        lastClutLoad = {};
        return;
    }
    // The CLUT pages back in the VRAM first (a target drawn over them); then a load equal to the last one with the
    // VRAM unwritten since changes nothing (Impl::lastClutLoad).
    PageSet pages;
    pages.set((tex0.cbp >> 5) % kPages);
    pages.set(((tex0.cbp >> 5) + 1u) % kPages);
    syncPagesToVram(pages, "CLUT load");
    const bool s_noDedupe = g_pcEnv_PS2X_PC_NO_CLUT_DEDUPE; // debug
    const ClutLoadKey key = clutLoadKey(tex0, texclut, vramWriteSerial);
    if (!s_noDedupe && vramDirty.none() && clutGpuSlot >= 0 && key == lastClutLoad)
    {
        count("CLUT loads skipped (the same load, the VRAM unwritten since)");
        return;
    }
    // No batch flush: the batch's draws carry their CLUT (slot or VRAM address) in their push constants, the load
    // fills a new ring slot (the slots they read stay), and a VRAM write flushes the batch anyway. Draws without a
    // CLUT go on in the same batch.
    const bool s_flushAtClut = g_pcEnv_PS2X_PC_CLUT_FLUSH; // debug: the old batch break
    if (s_flushAtClut)
        flushBatch();
    loadClut(tex0, texclut);
    lastClutLoad = clutLoadKey(tex0, texclut, vramWriteSerial);
}
void GSPcBackend::BeginTransfer(const GSTransferCommand &command)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kTransfer);
    Impl::EntryTime e_(*m);
    if (m->fxOpen && m->fxDrop)
        m->count("native fx: transfer inside a natively drawn run (done in stream order)");
    else if (m->fxOpen)
    {
        m->count("native fx: transfer inside a library run (replayed)");
        m->fxReplay();
    }
    Impl::ScopeTime t_(*m, "time ns: entry BeginTransfer (incl.)");
    if (command.direction == 0u && !m->fxOpen && m->namedOn() && !m->namedHold) // [legendia] until its pixels come (namedUpload)
    {
        m->namedBegin = command;
        m->namedBegun = true;
        return;
    }
    m->namedBegun = false;
    m->namedSettle("another kind of transfer");
    m->beginTransfer(command);
}
bool GSPcBackend::WantsUploadPatches() const
{
    return m->cpuPages;
}
void GSPcBackend::UploadImagePatched(const uint8_t *data, uint32_t sizeBytes, const uint32_t *patch, uint32_t count)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kTransfer);
    m->givenPatch = patch;
    m->givenPatchCount = count;
    UploadImage(data, sizeBytes);
    m->givenPatch = nullptr;
    m->givenPatchCount = 0;
}
void GSPcBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kTransfer);
    Impl::EntryTime e_(*m);
    Impl::ScopeTime t_(*m, "time ns: entry UploadImage (incl.)");
    if (m->detailStats())
    {
        char b[160];
        const GSTransferCommand &t = m->namedBegin;
        std::snprintf(b, sizeof(b), "named textures: no name for a transfer to %u (page %u) psm %x %ux%u, %u bytes", t.bitbltbuf.dbp, t.bitbltbuf.dbp >> 5, t.bitbltbuf.dpsm,
                      t.trxreg.rrw, t.trxreg.rrh, sizeBytes);
        m->count(std::string(b));
    }
    m->namedSettle("a transfer without a name");
    m->upload(data, sizeBytes);
}
void GSPcBackend::UploadImageKept(const GsKeptPacket *packet, const GsKeptPacket::Patch *patch)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kTransfer);
    {
        Impl::EntryTime e_(*m);
        Impl::ScopeTime t_(*m, "time ns: entry UploadImageKept (incl.)");
        if (m->namedUpload(packet, patch)) // (noted; it releases the packet)
            return;
    }
    UploadImagePatched(packet->data.get() + patch->at, patch->bytes, patch->words.data(), static_cast<uint32_t>(patch->words.size()));
    packet->release();
}
void GSPcBackend::Flush()
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    m->flushBatch();
}
void GSPcBackend::TextureFlush()
{
    Impl::EntryTime e_(*m);
    if (m->fxOpen)
    {
        FxQueued q;
        q.kind = 2;
        m->fxQueue.push_back(q);
        return;
    }
    m->texFlush();
}
void GSPcBackend::NativeMarker(uint64_t value)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kEffect);
    Impl::EntryTime e_(*m);
    Impl::ScopeTime t_(*m, "time ns: entry NativeMarker (incl.)");
    // [legendia] (What was noted for the textures is carried out by the operations that read the GS memory:
    // Renderer::nativeMarker.)
    if (m->namedBegun)
        m->namedSettle("a native effect inside a transfer");
    m->nativeMarker(value);
}
Vulkan::ImageHandle GSPcBackend::Scanout(uint64_t pmode, uint64_t dispfb1, uint64_t display1, uint64_t dispfb2, uint64_t display2)
{
    m->modelRelease();
    ps2x::pc_renderer::PcTsc::picture();
    ++s_seriesPicture;
    ps2x::pc_renderer::PcTsc tsc_(PcTsc::kScanout);
    Impl::EntryTime e_(*m);
    Impl::ScopeTime t_(*m, "time ns: entry Scanout (incl.)");
    return m->scanout(pmode, dispfb1, display1, dispfb2, display2);
}
void GSPcBackend::Sync(GSSyncReason reason)
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    (void)reason;
    Impl::ScopeTime t_(*m, "time ns: entry Sync (incl.)");
    m->flushBatch();
    m->endPass();
    // PS2X_PC_GPU_FRAME (profiling): one GPU timestamp per frame (at each vsync's sync), the interval between two in
    // Granite's timestamp log as "frame": the GPU's time per frame when it is the bottleneck (it never idles then),
    // without the stalls a timestamp between every kind of work adds (PS2X_PC_GPU_TIME).
    const bool s_gpuFrame = g_pcEnv_PS2X_PC_GPU_FRAME;
    if (s_gpuFrame)
    {
        m->ensureCmd();
        auto ts = m->cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        if (m->frameTs)
            m->device.register_time_interval("pc", m->frameTs, ts, "frame");
        m->frameTs = ts;
    }
    if (m->cmd)
    {
        m->submitCmd();
        m->cmd.reset();
        m->transientKeep.clear();
    }
    m->watchPrint();
}
PresentationFrame GSPcBackend::Present(const GSPresentationRequest &request)
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    (void)request;
    return {};
}
bool GSPcBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    (void)context;
    (void)rgba;
    return false;
}
uint32_t GSPcBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    (void)dst;
    (void)maxBytes;
    return 0u;
}
uint32_t GSPcBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    m->namedSettle("a read-back");
    m->downloadVram(); // rare (debug reads): the host copy is only current after a download
    return m->readPixel(psm, base, bw, x, y);
}
void GSPcBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    m->namedSettle("a write from the CPU");
    m->downloadVram();
    m->writePixel(psm, base, bw, x, y, value);
    m->vramDirty.set((base >> 5) % kPages); // uploaded from the (now current) host copy
    PageSet p;
    p.set((base >> 5) % kPages);
    m->invalidatePages(p);
}
void GSPcBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    m->namedSettle("a read-back");
    m->downloadVram();
    out.assign(m->vram, m->vram + 4u * 1024u * 1024u);
}
GSTransferSnapshot GSPcBackend::GetTransferSnapshot() const
{
    GSTransferSnapshot s{};
    s.direction = m->transfer.direction;
    return s;
}
void GSPcBackend::WriteBackAll()
{
    m->modelRelease();
    Impl::EntryTime e_(*m);
    m->namedSettle("a read-back");
    m->downloadVram();
}
void GSPcBackend::WarmPipelines(const std::vector<uint64_t> &states)
{
    Impl::EntryTime e_(*m);
    m->warmPipelines(states);
}

std::vector<uint64_t> GSPcBackend::UsedPipelineStates()
{
    m->pipeUsedChanged = false;
    // (A state used for model instances is listed as the state: the warm-up makes both kinds from it.)
    std::set<uint64_t> all(m->pipeUsed.begin(), m->pipeUsed.end());
    all.insert(m->pipeUsedModel.begin(), m->pipeUsedModel.end());
    for (uint64_t kv : m->variantUsed)
        all.insert(kv & ~Renderer::kModelKey);
    return std::vector<uint64_t>(all.begin(), all.end());
}

void GSPcBackend::FinishPipelineWarm()
{
    Impl::EntryTime e_(*m);
    for (std::thread &t : m->warmThreads)
        t.join();
    m->warmThreads.clear();
}

void GSPcBackend::MergeVariantPipelines()
{
    m->mergeVariantCache();
}

void GSPcBackend::SetTargetImageList(const std::vector<uint64_t> &entries)
{
    for (uint64_t e : entries)
    {
        uint32_t &n = m->targetImageList[e & 0xFFFFFFFFFFull];
        n = std::max<uint32_t>(n, static_cast<uint32_t>(e >> 40));
    }
}

std::vector<uint64_t> GSPcBackend::UsedTargetImages()
{
    m->targetImagesChanged = false;
    std::map<uint64_t, uint32_t> all = m->targetImageList;
    for (const auto &[key, n] : m->targetImageSession)
        all[key] = std::max(all[key], n);
    std::vector<uint64_t> v;
    for (const auto &[key, n] : all)
        v.push_back(key | (static_cast<uint64_t>(std::min<uint32_t>(n, 255u)) << 40));
    return v;
}

bool GSPcBackend::TargetImagesChanged() const
{
    return m->targetImagesChanged;
}

bool GSPcBackend::PipelineStatesChanged() const
{
    return m->pipeUsedChanged;
}

void GSPcBackend::SetLoaderThreadIndex(unsigned index)
{
    m->trThreadIndex = index;
}
void GSPcBackend::SetCountStats(bool on)
{
    g_pcCountStats = on || g_pcCountStats;
}
std::string GSPcBackend::TakeStats()
{
    std::ostringstream os;
    for (const auto &[k, v] : m->allStats())
        os << k << "=" << v << "; ";
    m->stats.clear();
    return os.str();
}
