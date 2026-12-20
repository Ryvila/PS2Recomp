// [legendia] GS (the frontend): the GPU model path. A model block's command and a model group taken in the place of
// the packets VU1 would kick, the meshes defined, the materials known by their register lists. Moved out of gs_frontend.cpp unchanged.
#include "gs_frontend_internal.h"

// A model command in the [rawhash]: what it draws, not how it was made. Left out: the mesh's place in the renderer's pool
// (its words count instead), and what pc_model.comp does not read for the variant and its passes. Those fields hold
// whatever stood in the game's memory (old DMA tags among it), which depends on where its chain lies.
static uint64_t modelCommandHash(uint64_t hash, const uint8_t *data, const ps2x::model::BlockHdr &h)
{
    namespace model = ps2x::model;
    static std::vector<uint32_t> s_meshes;
    if (s_meshes.empty())
        s_meshes.resize(static_cast<size_t>(model::kMeshSlots) * model::kSlotWords);
    uint32_t *const mesh = s_meshes.data() + static_cast<size_t>(h.slot) * model::kSlotWords;
    if (h.define)
        std::memcpy(mesh, data + h.meshAt, h.n * model::kVertexWords * 4u);
    auto add = [&](uint32_t w) { hash = (hash ^ w) * 1099511628211ull; };
    auto word = [](const uint8_t *p)
    {
        uint32_t w;
        std::memcpy(&w, p, 4);
        return w;
    };
    const uint32_t at = static_cast<uint32_t>(sizeof(h)) + h.rows * 16u;
    uint32_t passes = 0u; // a bit per pass drawn
    for (uint32_t s = 0, p = at; s < h.sections; ++s)
    {
        const uint32_t w = word(data + p);
        p += 4u;
        add(w);
        if ((w >> 24) == model::kSectionDraw)
        {
            passes |= 1u << (w & 7u);
            add(word(data + p) & 0xFFFFu); // (the tag's bits 16..45 mean nothing)
            add(word(data + p + 4u) >> 14);
            p += 8u;
            continue;
        }
        for (uint32_t q = 0, regs = 0; q < (w & 0xFFFFFFu); ++q, p += 16u)
            if (regs == 0u) // a tag, its register writes after it
            {
                regs = word(data + p) & 0x7FFFu;
                add(word(data + p) & 0xFFFFu);
            }
            else
            {
                --regs;
                add(word(data + p));
                add(word(data + p + 4u));
                add(word(data + p + 8u) & 0xFFu);
            }
    }
    const bool skinned = h.rows == model::kRowsSkinned, normals = h.variant != model::kUnlit;
    const bool lit = h.variant >= model::kFull ? (h.flags & model::kHdrLit) != 0u : normals;
    add(h.n | (static_cast<uint32_t>(h.variant) << 8) | (static_cast<uint32_t>(h.sections) << 16) | (static_cast<uint32_t>(h.flags) << 24));
    if ((h.flags & model::kHdrBackFaces) != 0u)
        add(h.vi1);
    // The vertices: position and ADC bit, normal, colour, texture coordinates, weights and bones.
    uint64_t bones = 0u; // the rows the vertices name
    for (uint32_t k = 0; k < h.n; ++k)
    {
        const uint32_t *const v = mesh + k * model::kVertexWords;
        for (uint32_t i = 0; i < 24u; ++i)
            if (i < 3u || (i >= 8u && i < 14u) || (normals && i >= 4u && i < 7u) || (skinned && i >= 16u))
                add(v[i]);
        add(v[3] & 0x8000u);
        if (skinned)
            for (uint32_t b = 20u; b < 24u; ++b)
                if ((v[b] & 0xFFFFu) < 56u)
                    bones |= 0x7Full << (v[b] & 0xFFFFu);
    }
    const uint32_t light = 1u << model::kPassLight, fifth = 1u << model::kPassFifth, screen = 1u << model::kPassScreen;
    for (uint32_t r = 0; r < h.rows; ++r)
    {
        uint32_t lanes = 15u; // x, y, z, w
        if (r == 0u)
            lanes = (passes & (light | screen)) != 0u ? 11u : 8u;
        else if (r == 1u)
            lanes = (passes & (light | fifth)) != 0u ? 15u : 0u;
        else if (r == 2u || (r >= 16u && r < 20u))
            lanes = (passes & fifth) != 0u ? 15u : (passes & screen) != 0u && (r == 16u || (r == 2u && h.n == 24u)) ? 3u : 0u;
        else if (r == 3u)
            lanes = (passes & screen) != 0u ? 15u : 11u;
        else if (r == 4u || r == 6u)
            lanes = 0u;
        else if (r >= 7u && r < 11u)
            lanes = skinned ? 0u : 15u;
        else if (r >= 11u && r < 14u)
            lanes = skinned || !normals ? 0u : 7u;
        else if (r == model::kRowLimit)
            lanes = 7u;
        else if (r >= model::kRowLight && r < model::kRowConst)
            lanes = lit ? 7u : 0u;
        else if (r == model::kRowConst)
            lanes = (passes & ((1u << model::kPassXyz) | screen)) != 0u ? 15u : 0u;
        else if (r >= model::kRowBone)
            lanes = ((bones >> (r - model::kRowBone)) & 1u) != 0u ? ((r - model::kRowBone) % 7u < 4u ? 15u : 7u) : 0u;
        for (uint32_t i = 0; i < 4u; ++i)
            if ((lanes >> i) & 1u)
                add(word(data + sizeof(h) + r * 16u + i * 4u));
    }
    return hash;
}

// [legendia] The GPU model path (pc/model/model_draw.h): a model block's command, in the place of the GIF packet VU1
// kicks for it. The command's register writes go the way a packet's do; each primitive section becomes a model draw
// in the state the frontend has at that point. The vertices never pass through here: the frontend's vertex queue and
// its RGBAQ, ST and XYZ registers keep what the packets before left.
void GS::defineModelMesh(uint32_t slot, uint32_t n, const uint8_t *words)
{
    namespace model = ps2x::model;
    if (m_modelMesh.empty())
        m_modelMesh.resize(static_cast<size_t>(model::kMeshSlots) * model::kSlotWords);
    if (!m_modelExtents)
        m_modelExtents = std::shared_ptr<model::MeshExtents[]>(new model::MeshExtents[model::kMeshSlots]());
    if (n == 0u)
        return;
    uint32_t *mesh = m_modelMesh.data() + static_cast<size_t>(slot) * model::kSlotWords;
    std::memcpy(mesh, words, n * model::kVertexWords * 4u);
    model::meshExtents(n, mesh, m_modelExtents[slot]);
}

// PS2X_MODEL_EXTENTS_CHECK=1 (debug): a block's extents against the vertex by vertex form.
static bool modelExtentsChecked()
{
    static const bool s_check = std::getenv("PS2X_MODEL_EXTENTS_CHECK") != nullptr;
    return s_check;
}
static void checkModelExtents(const ps2x::model::BlockHdr &h, const uint32_t *rows, const uint32_t *mesh, const ps2x::model::Extents &e)
{
    namespace model = ps2x::model;
    if (!modelExtentsChecked())
        return;
    static uint64_t s_n = 0, s_skinned = 0, s_bad = 0;
    model::Extents r{};
    model::blockExtentsRef(h, rows, mesh, r);
    const bool same = r.minX == e.minX && r.minY == e.minY && r.maxX == e.maxX && r.maxY == e.maxY && r.aMin == e.aMin && r.aMax == e.aMax &&
                      r.uvMin[0] == e.uvMin[0] && r.uvMin[1] == e.uvMin[1] && r.uvMax[0] == e.uvMax[0] && r.uvMax[1] == e.uvMax[1];
    s_skinned += h.rows == model::kRowsSkinned ? 1u : 0u;
    if (!same && s_bad++ < 20u)
        std::fprintf(stderr, "[model extents] MISMATCH n=%u skinned=%d %d %d %d %d a %u %u / %d %d %d %d a %u %u\n", h.n, h.rows == model::kRowsSkinned, e.minX, e.minY, e.maxX,
                     e.maxY, e.aMin, e.aMax, r.minX, r.minY, r.maxX, r.maxY, r.aMin, r.aMax);
    if ((++s_n % 1000000u) == 0u)
        std::fprintf(stderr, "[model extents] checked=%llu (skinned %llu) mismatches=%llu\n", (unsigned long long)s_n, (unsigned long long)s_skinned, (unsigned long long)s_bad);
}

// A material's strips (pc/model/model_group.h). The register writes of the first strip are everyone's when the state
// each pass is drawn in does not depend on the strip before (every register written after a pass is also written before
// it); the renderer then gets the first strip's calls and repeats them for the others. PS2X_MODEL_GROUPS=0 (debug):
// always one command per strip.
// [legendia] Materials. A model group's register list (its command's sections) and the registers it leaves alone
// decide every call the group makes to the renderer: the palette loads and one draw state a pass. The first time a
// list is seen in a given surrounding it is run as before and those calls are kept, here and in the renderer
// (DefineModelMaterial). After that a group of it is one call (SubmitModelMaterial), and this frontend does not make
// the register writes at all: when something else needs its registers (settleMaterials) it takes what the groups
// left in them from the entries, which is the last one's surrounding and each one's own registers' last values.
// Between two known groups the surrounding is what the entry before left. The state generations are counted as if
// every write had been made, so the renderer gets the numbers it got before.
// PS2X_MODEL_MATERIALS=0: every group as before. PS2X_MODEL_MATERIALS_CHECK=1: a known group is run as before too and
// its calls compared with the kept ones.
struct GS::ModelMaterials
{
    // What a group's calls depend on beside its list.
    struct Ambient
    {
        GSContext ctx[2];
        GSPrimReg prim, primRegister, prmodeRegister;
        GSTexaReg texa;
        GSTexClutReg texclut;
        uint64_t scanmsk, dimx, dthe, colclamp;
        uint8_t prmodecont, pabe, fogR, fogG, fogB, curFog, pad[2];
    };
    struct Entry
    {
        uint64_t key = 0;
        bool used = false;
        uint32_t sections = 0, genSpan = 0;
        std::vector<uint8_t> bytes; // the sections
        Ambient before, after;
        uint64_t afterHash = 0;
        std::vector<GSModelMaterialOp> ops;
        // What the list leaves outside the surrounding: the registers it writes, as last written, and the vertex
        // registers' values.
        std::vector<std::pair<uint8_t, uint64_t>> raw;
        bool tag = false, prim = false, rgbaq = false, st = false, uv = false;
        uint32_t curRgba = 0, curUv = 0;
        uint64_t curSt = 0;
        float curQ = 1.0f;
    };
    static constexpr uint32_t kSlots = 4096u;
    std::vector<Entry> table = std::vector<Entry>(kSlots);
    std::vector<uint32_t> pending, settling;
    std::vector<GSModelMaterialOp> checkOps;
    uint64_t checked = 0, checkFailed = 0;

    static uint64_t hash(const void *data, size_t n, uint64_t h)
    {
        const uint8_t *b = static_cast<const uint8_t *>(data);
        for (; n >= 8u; b += 8, n -= 8u)
        {
            uint64_t w;
            std::memcpy(&w, b, 8);
            h = (h ^ w) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        if (n != 0u)
        {
            uint64_t w = 0;
            std::memcpy(&w, b, n);
            h = (h ^ w) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        return h;
    }
    static void capture(const GS &gs, Ambient &a)
    {
        std::memset(static_cast<void *>(&a), 0, sizeof(a));
        std::memcpy(static_cast<void *>(a.ctx), gs.m_ctx, sizeof(a.ctx));
        a.prim = gs.m_prim;
        a.primRegister = gs.m_primRegister;
        a.prmodeRegister = gs.m_prmodeRegister;
        a.texa.ta0 = gs.m_texa.ta0;
        a.texa.aem = gs.m_texa.aem;
        a.texa.ta1 = gs.m_texa.ta1;
        a.texclut.cbw = gs.m_texclut.cbw;
        a.texclut.cou = gs.m_texclut.cou;
        a.texclut.cov = gs.m_texclut.cov;
        a.scanmsk = gs.m_scanmsk;
        a.dimx = gs.m_dimx;
        a.dthe = gs.m_dthe;
        a.colclamp = gs.m_colclamp;
        a.prmodecont = gs.m_prmodecont;
        a.pabe = gs.m_pabe;
        a.fogR = gs.m_fogR;
        a.fogG = gs.m_fogG;
        a.fogB = gs.m_fogB;
        a.curFog = gs.m_curFog;
    }
    static void restore(GS &gs, const Ambient &a)
    {
        std::memcpy(static_cast<void *>(gs.m_ctx), a.ctx, sizeof(a.ctx));
        gs.m_prim = a.prim;
        gs.m_primRegister = a.primRegister;
        gs.m_prmodeRegister = a.prmodeRegister;
        gs.m_texa.ta0 = a.texa.ta0;
        gs.m_texa.aem = a.texa.aem;
        gs.m_texa.ta1 = a.texa.ta1;
        gs.m_texclut.cbw = a.texclut.cbw;
        gs.m_texclut.cou = a.texclut.cou;
        gs.m_texclut.cov = a.texclut.cov;
        gs.m_scanmsk = a.scanmsk;
        gs.m_dimx = a.dimx;
        gs.m_dthe = a.dthe;
        gs.m_colclamp = a.colclamp;
        gs.m_prmodecont = a.prmodecont != 0u;
        gs.m_pabe = a.pabe != 0u;
        gs.m_fogR = a.fogR;
        gs.m_fogG = a.fogG;
        gs.m_fogB = a.fogB;
        gs.m_curFog = a.curFog;
    }
    // The registers a list writes (a TEX2 is kept in its TEX0), and which of the vertex registers.
    static void written(Entry &e)
    {
        std::bitset<256> regs;
        e.tag = false;
        const uint8_t *p = e.bytes.data();
        for (uint32_t s = 0; s < e.sections; ++s)
        {
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            if ((w >> 24) != ps2x::model::kSectionState)
            {
                uint64_t tagLo;
                std::memcpy(&tagLo, p, 8);
                if ((tagLo >> 46) & 1u)
                    regs.set(GS_REG_PRIM);
                p += 8;
                continue;
            }
            for (uint32_t q = 0, value = w & 0xFFFFFFu; q < value; ++q)
            {
                uint64_t lo;
                std::memcpy(&lo, p, 8);
                p += 16;
                e.tag = true;
                if ((lo >> 46) & 1u)
                    regs.set(GS_REG_PRIM);
                for (uint32_t i = static_cast<uint32_t>(lo & 0x7FFFu); i != 0u; --i, ++q, p += 16)
                {
                    regs.set(p[8]);
                    if (p[8] == GS_REG_TEX2_1 || p[8] == GS_REG_TEX2_2)
                        regs.set(p[8] - GS_REG_TEX2_1 + GS_REG_TEX0_1);
                }
            }
        }
        e.prim = regs[GS_REG_PRIM];
        e.rgbaq = regs[GS_REG_RGBAQ];
        e.st = regs[GS_REG_ST];
        e.uv = regs[GS_REG_UV];
        e.raw.clear();
        for (uint32_t r = 0; r < 256u; ++r)
            if (regs[r])
                e.raw.emplace_back(static_cast<uint8_t>(r), 0u);
    }
    // The sections are register writes this path follows: A+D rows of the registers that set a draw's state. (A
    // vertex, a transfer or anything else that makes a call of its own: the group goes as before.)
    static bool plain(const uint8_t *p, const uint8_t *end, uint32_t sections)
    {
        static const std::bitset<256> s_ok = []()
        {
            std::bitset<256> b;
            for (const uint8_t r : {0x00, 0x01, 0x02, 0x03, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C,
                                    0x22, 0x34, 0x35, 0x36, 0x37, 0x3B, 0x3D, 0x3F, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
                                    0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F})
                b.set(r);
            return b;
        }();
        for (uint32_t s = 0; s < sections; ++s)
        {
            if (p + 4 > end)
                return false;
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            const uint32_t value = w & 0xFFFFFFu;
            if ((w >> 24) != ps2x::model::kSectionState)
            {
                p += 8;
                continue;
            }
            if (p + static_cast<size_t>(value) * 16u > end)
                return false;
            for (uint32_t q = 0; q < value;)
            {
                uint64_t lo, hi;
                std::memcpy(&lo, p + q * 16u, 8);
                std::memcpy(&hi, p + q * 16u + 8u, 8);
                const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu);
                if (((lo >> 58) & 3u) != 0u || ((lo >> 60) & 0xFu) != 1u || (hi & 0xFu) != 0xEu || q + 1u + nloop > value)
                    return false;
                for (uint32_t i = 1; i <= nloop; ++i)
                    if (!s_ok[p[(q + i) * 16u + 8u]])
                        return false;
                q += 1u + nloop;
            }
            p += value * 16u;
        }
        return p <= end;
    }
};

static const bool s_matLog = std::getenv("PS2X_MODEL_MATERIALS_LOG") != nullptr;
static thread_local uint64_t t_matTicks = 0, t_matGroups = 0, t_matChain = 0, t_matFresh = 0, t_matLearn = 0, t_matOther = 0, t_matSettle = 0;
static thread_local bool t_matInGroup = false;

// What the known groups that went on left in the registers, taken from their entries.
void GS::settleMaterialsNow()
{
    struct Time
    {
        const uint64_t t0 = s_matLog && !t_matInGroup ? __rdtsc() : 0u;
        ~Time()
        {
            if (t0 != 0u)
                t_matTicks += __rdtsc() - t0;
        }
    } time;
    ModelMaterials &m = *m_mat;
    m_matPending = false;
    ++t_matSettle;
    for (const uint32_t slot : m.pending)
    {
        const ModelMaterials::Entry &e = m.table[slot];
        for (const auto &[reg, value] : e.raw)
            m_legendiaRawRegs[reg] = value;
        if (e.tag)
            m_curQ = e.curQ;
        if (e.rgbaq)
            m_curRgba = e.curRgba;
        if (e.st)
            m_curSt = e.curSt;
        if (e.uv)
            m_curUv = e.curUv;
        if (e.prim)
            m_vtxCount = m_vtxIndex = 0;
    }
    ModelMaterials::restore(*this, m.table[m.pending.back()].after);
    m.pending.clear();
}

void GS::processModelGroup(const uint8_t *data, uint32_t sizeBytes)
{
    namespace model = ps2x::model;
    static const bool s_on = []() { const char *v = std::getenv("PS2X_MODEL_GROUPS"); return !v || std::atoi(v) != 0; }();
    model::GroupView g;
    if (!g.open(data, sizeBytes) || legendia_interp::target() == legendia_interp::Target::Shadow)
        return;
    const bool gameSide = !t_innerFrontend && rawActive();
    const uint8_t *const sectionsAt = g.command + sizeof(model::BlockHdr) + model::kRowsPlain * 16u;
    auto sections = [&](auto &&fn)
    {
        const uint8_t *p = sectionsAt, *const end = g.command + g.h.commandBytes;
        for (uint32_t s = 0; s < g.block.sections && p + 4 <= end; ++s)
        {
            uint32_t w;
            std::memcpy(&w, p, 4);
            p += 4;
            const uint32_t kind = w >> 24, value = w & 0xFFFFFFu, bytes = kind == model::kSectionState ? value * 16u : 8u;
            if (p + bytes > end)
                return;
            fn(kind, value, p);
            p += bytes;
        }
    };
    if (gameSide)
    {
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
                model::expandGroup(data, sizeBytes, m_modelMatrices, [&](const uint8_t *cmd, uint32_t)
                                   {
                                       model::BlockHdr h;
                                       std::memcpy(&h, cmd, sizeof(h));
                                       g_legendiaRawStreamHash = modelCommandHash(g_legendiaRawStreamHash, cmd, h); });
            g_rawSink->ModelPacket(data, sizeBytes);
        }
        if (leanStream())
        {
            if (g.h.strips != 0u)
                sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                         {
                             if (kind == model::kSectionState)
                                 observeGifPacketUnlocked(p, value * 16u); });
            return;
        }
        // (the whole frontend on the game's side: its registers follow, the draws are the renderer's)
        if (m_backend && g.h.strips != 0u)
            sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                     {
                         if (kind == model::kSectionState)
                         {
                             m_noRawForward = true;
                             processGIFPacket(p, value * 16u);
                             m_noRawForward = false;
                             return;
                         }
                         uint64_t tagLo;
                         std::memcpy(&tagLo, p, 8);
                         if ((tagLo >> 46) & 1u)
                             writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu); });
        return;
    }
    if (!m_backend)
        return;
    bool same = s_on;
    if (same && g.h.strips > 1u)
    {
        std::bitset<256> before, after;
        // (from the end: what is written after a pass has to be written before it)
        struct Section
        {
            bool draw;
            std::bitset<256> regs;
        };
        Section list[16];
        uint32_t count = 0u;
        bool whole = true;
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (count == 16u)
                     {
                         whole = false;
                         return;
                     }
                     Section &s = list[count++];
                     s = {};
                     s.draw = kind == model::kSectionDraw;
                     if (s.draw)
                         return;
                     for (uint32_t q = 0, regs = 0; q < value; ++q, p += 16)
                         if (regs == 0u)
                         {
                             uint32_t w;
                             std::memcpy(&w, p, 4);
                             regs = w & 0x7FFFu;
                         }
                         else
                         {
                             --regs;
                             s.regs.set(p[8]);
                         } });
        same = whole && count == g.block.sections;
        for (uint32_t i = 0; i < count && same; ++i)
            if (list[i].draw)
            {
                before.reset();
                after.reset();
                for (uint32_t k = 0; k < count; ++k)
                    (k < i ? before : after) |= list[k].regs;
                same = (after & ~before).none();
            }
    }
    if (!same)
    {
        // One command per strip.
        static std::atomic<uint64_t> s_split{0};
        if (s_on && s_split.fetch_add(1u, std::memory_order_relaxed) == 0u)
            std::fprintf(stderr, "[model groups] a material whose strips need their own register writes\n");
        settleMaterials();
        model::expandGroup(data, sizeBytes, m_modelMatrices, [&](const uint8_t *cmd, uint32_t bytes) { processModelPacket(cmd, bytes); });
        return;
    }
    g.take(m_modelMatrices);
    // For the renderer: GroupBlock, rows, strips with their extents, the new matrices, the new meshes.
    const uint32_t rowBytes = model::kRowsPlain * 16u, matrixBytes = g.h.matrices * model::kMatrixWords * 4u;
    const uint8_t *const end = data + g.h.bytes;
    const uint32_t meshBytes = static_cast<uint32_t>(end - g.meshes);
    const uint32_t stripsAt = static_cast<uint32_t>(sizeof(model::GroupBlock)) + rowBytes;
    const uint32_t blockBytes = stripsAt + g.h.strips * static_cast<uint32_t>(sizeof(model::GroupDraw)) + matrixBytes + meshBytes;
    m_modelBlock.resize((blockBytes + 3u) / 4u);
    uint8_t *const b = reinterpret_cast<uint8_t *>(m_modelBlock.data());
    if (g.h.strips != 0u)
        std::memcpy(b + sizeof(model::GroupBlock), g.command + sizeof(model::BlockHdr), rowBytes);
    const uint32_t *const rows = reinterpret_cast<const uint32_t *>(b + sizeof(model::GroupBlock));
    const uint8_t *mesh = g.meshes;
    uint32_t strips = 0u;
    static const float s_none[model::kMatrixWords] = {};
    for (uint32_t i = 0; i < g.h.strips; ++i)
    {
        model::GroupDraw d{};
        d.s = g.strip(i);
        const uint32_t bytes = d.s.n * model::kVertexWords * 4u;
        if (d.s.slot >= model::kMeshSlots || d.s.n > model::kMaxVerts || (d.s.define && mesh + bytes > end))
            return;
        if (d.s.define || m_modelMesh.empty())
            defineModelMesh(d.s.slot, d.s.define ? d.s.n : 0u, mesh);
        if (d.s.define)
            mesh += bytes;
        const float *mats[8];
        for (uint32_t k = 0; k < 8u; ++k)
        {
            const size_t at = static_cast<size_t>(d.s.matrix[k]) * model::kMatrixWords;
            mats[k] = k < std::max<uint32_t>(d.s.bones, 1u) && at + model::kMatrixWords <= m_modelMatrices.size() ? m_modelMatrices.data() + at : s_none;
        }
        model::BlockHdr h = g.block;
        h.n = d.s.n;
        const bool known = model::blockExtents(h, rows, mats, m_modelExtents[d.s.slot], d.e);
        if (!known || modelExtentsChecked())
        {
            // (the block with rows of its own)
            uint32_t all[model::kRowsSkinned * 4u];
            std::memcpy(all, rows, rowBytes);
            if (h.rows == model::kRowsSkinned)
                for (uint32_t k = 0; k < 8u; ++k)
                    std::memcpy(all + (model::kRowBone + 7u * k) * 4u, mats[k], model::kMatrixWords * 4u);
            else
                std::memcpy(all + (model::kRowBlock + 7u) * 4u, mats[0], model::kMatrixWords * 4u);
            const uint32_t *const words = m_modelMesh.data() + static_cast<size_t>(d.s.slot) * model::kSlotWords;
            if (!known)
                model::blockExtentsRef(h, all, words, d.e);
            checkModelExtents(h, all, words, d.e);
        }
        std::memcpy(b + stripsAt + strips++ * sizeof(d), &d, sizeof(d));
    }
    model::GroupBlock gb{};
    gb.hdr = g.block;
    gb.strips = strips;
    gb.matrixFirst = g.h.matrixFirst;
    gb.matrices = g.h.matrices;
    std::memcpy(b, &gb, sizeof(gb));
    uint8_t *const tail = b + stripsAt + strips * sizeof(model::GroupDraw);
    if (matrixBytes != 0u)
        std::memcpy(tail, g.matrices, matrixBytes);
    if (meshBytes != 0u)
        std::memcpy(tail + matrixBytes, g.meshes, meshBytes);
    flushSeries();
    // The material: known (one call), to be learned, or as before.
    static const int s_materials = []() { const char *v = std::getenv("PS2X_MODEL_MATERIALS"); return v ? std::atoi(v) : 1; }();
    static const bool s_check = std::getenv("PS2X_MODEL_MATERIALS_CHECK") != nullptr;
    using Materials = ModelMaterials;
    Materials::Entry *known = nullptr, *learn = nullptr;
    uint32_t slot = 0u;
    const uint32_t sectionBytes = static_cast<uint32_t>(g.command + g.h.commandBytes - sectionsAt);
    if (strips != 0u && s_materials != 0 && m_backend->WantsModelMaterials() && m_debugHistoryPaused && m_hwreg.empty() && !m_matLearn)
    {
        if (!m_mat)
            m_mat = std::make_shared<Materials>();
        Materials &m = *m_mat;
        const uint64_t listHash = Materials::hash(sectionsAt, sectionBytes, g.block.sections);
        auto find = [&](const Materials::Ambient &a, uint64_t aHash)
        {
            const uint64_t key = listHash ^ (aHash * 0xD6E8FEB86659FD93ull);
            slot = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ull) >> 52);
            Materials::Entry &e = m.table[slot];
            if (e.used && e.key == key && e.sections == g.block.sections && e.bytes.size() == sectionBytes &&
                std::memcmp(e.bytes.data(), sectionsAt, sectionBytes) == 0 && std::memcmp(&e.before, &a, sizeof(a)) == 0)
                return &e;
            return static_cast<Materials::Entry *>(nullptr);
        };
        if (m_matPending)
        {
            const Materials::Entry &last = m.table[m.pending.back()];
            known = find(last.after, last.afterHash);
            t_matChain += known != nullptr;
        }
        if (!known)
        {
            settleMaterials();
            Materials::Ambient a;
            Materials::capture(*this, a);
            const uint64_t aHash = Materials::hash(&a, sizeof(a), 1u);
            known = find(a, aHash);
            t_matFresh += known != nullptr;
            if (!known && Materials::plain(sectionsAt, sectionsAt + sectionBytes, g.block.sections))
            {
                ++t_matLearn;
                learn = &m.table[slot];
                learn->used = false;
                learn->key = listHash ^ (aHash * 0xD6E8FEB86659FD93ull);
                learn->sections = g.block.sections;
                learn->bytes.assign(sectionsAt, sectionsAt + sectionBytes);
                learn->before = a;
                learn->ops.clear();
            }
        }
        if (known && s_check)
        {
            // (as before, and compared)
            settleMaterials();
            m.checkOps.clear();
        }
        else if (known)
        {
            m_backend->SubmitModelMaterial(b, blockBytes, slot, m_drawStateGen);
            m_drawStateGen += known->genSpan;
            m.pending.push_back(slot);
            m_matPending = true;
            return;
        }
    }
    else
        settleMaterials();
    m_backend->SubmitModelGroup(b, blockBytes);
    if (strips == 0u)
        return;
    m_matGen0 = m_drawStateGen;
    m_matLearn = learn ? &learn->ops : known ? &m_mat->checkOps : nullptr;
    sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
             {
                 if (kind == model::kSectionState)
                 {
                     processGIFPacket(p, value * 16u);
                     return;
                 }
                 uint64_t tagLo;
                 std::memcpy(&tagLo, p, 8);
                 if ((tagLo >> 46) & 1u)
                     writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu);
                 flushSeries();
                 const uint32_t passAndFog = (value & 0xFFu) | (static_cast<uint32_t>(m_curFog) << 8);
                 if (!m_matLearn)
                 {
                     m_backend->SubmitModelDraw(buildDrawState(), m_drawStateGen, passAndFog);
                     return;
                 }
                 GSModelMaterialOp &op = m_matLearn->emplace_back();
                 std::memset(static_cast<void *>(&op), 0, sizeof(op));
                 op.state = buildDrawState();
                 op.kind = GSModelMaterialOp::kDraw;
                 op.gen = static_cast<uint32_t>(m_drawStateGen - m_matGen0);
                 op.passAndFog = passAndFog;
                 m_backend->SubmitModelDraw(op.state, m_drawStateGen, passAndFog); });
    m_matLearn = nullptr;
    m_backend->EndModelGroup();
    if (learn)
    {
        learn->genSpan = static_cast<uint32_t>(m_drawStateGen - m_matGen0);
        Materials::capture(*this, learn->after);
        learn->afterHash = Materials::hash(&learn->after, sizeof(learn->after), 1u);
        Materials::written(*learn);
        for (auto &[reg, value] : learn->raw)
            value = m_legendiaRawRegs[reg];
        learn->curRgba = m_curRgba;
        learn->curUv = m_curUv;
        learn->curSt = m_curSt;
        learn->curQ = m_curQ;
        m_backend->DefineModelMaterial(slot, learn->ops.data(), static_cast<uint32_t>(learn->ops.size() * sizeof(GSModelMaterialOp)));
        learn->used = true;
    }
    else if (known)
    {
        Materials &m = *m_mat;
        Materials::Ambient after;
        Materials::capture(*this, after);
        bool left = (!known->tag || std::memcmp(&m_curQ, &known->curQ, 4) == 0) && (!known->rgbaq || m_curRgba == known->curRgba) &&
                    (!known->st || m_curSt == known->curSt) && (!known->uv || m_curUv == known->curUv) && (!known->prim || (m_vtxCount == 0 && m_vtxIndex == 0));
        for (const auto &[reg, value] : known->raw)
            left = left && m_legendiaRawRegs[reg] == value;
        const bool same = left && m.checkOps.size() == known->ops.size() && known->genSpan == static_cast<uint32_t>(m_drawStateGen - m_matGen0) &&
                          std::memcmp(&after, &known->after, sizeof(after)) == 0 &&
                          (m.checkOps.empty() || std::memcmp(static_cast<const void *>(m.checkOps.data()), static_cast<const void *>(known->ops.data()), m.checkOps.size() * sizeof(GSModelMaterialOp)) == 0);
        ++m.checked;
        if (!same && m.checkFailed++ < 16u)
            std::fprintf(stderr, "[model materials] check: a known group's calls differ (slot %u, %zu against %zu calls)\n", slot, m.checkOps.size(), known->ops.size());
        if ((m.checked & 0xFFFFu) == 0u)
            std::fprintf(stderr, "[model materials] check: %llu known groups, %llu differ\n", static_cast<unsigned long long>(m.checked), static_cast<unsigned long long>(m.checkFailed));
    }
}

void GS::processModelPacket(const uint8_t *data, uint32_t sizeBytes, const uint8_t *packet, uint32_t packetBytes)
{
    namespace model = ps2x::model;
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    model::BlockHdr h;
    if (!data || sizeBytes < sizeof(h))
        return;
    if (model::isGroup(data, sizeBytes))
    {
        if (!s_matLog)
            return processModelGroup(data, sizeBytes);
        // (PS2X_MODEL_MATERIALS_LOG=1: the time a group takes here, what it leaves for settleMaterials included)
        t_matInGroup = true;
        const uint64_t t0 = __rdtsc();
        processModelGroup(data, sizeBytes);
        t_matTicks += __rdtsc() - t0;
        t_matInGroup = false;
        if ((++t_matGroups & 0xFFFFu) == 0u)
            std::fprintf(stderr, "[model materials] %s frontend: %llu groups, %.1f ticks a group; known after a known one %llu, after other writes %llu, learned %llu, settled %llu\n",
                         t_innerFrontend ? "inner" : "game", static_cast<unsigned long long>(t_matGroups), static_cast<double>(t_matTicks) / static_cast<double>(t_matGroups),
                         static_cast<unsigned long long>(t_matChain), static_cast<unsigned long long>(t_matFresh), static_cast<unsigned long long>(t_matLearn), static_cast<unsigned long long>(t_matSettle));
        return;
    }
    settleMaterials();
    std::memcpy(&h, data, sizeof(h));
    const uint32_t rowBytes = static_cast<uint32_t>(h.rows) * 16u, meshBytes = static_cast<uint32_t>(h.n) * model::kVertexWords * 4u;
    if (h.bytes > sizeBytes || sizeof(h) + rowBytes > h.bytes || h.slot >= model::kMeshSlots || h.n > model::kMaxVerts ||
        (h.define && static_cast<uint32_t>(h.meshAt) + meshBytes > sizeBytes))
        return;
    // The sections after the rows: fn(kind, value, the section's bytes).
    auto sections = [&](auto &&fn)
    {
        uint32_t at = static_cast<uint32_t>(sizeof(h)) + rowBytes;
        for (uint32_t s = 0; s < h.sections && at + 4u <= h.bytes; ++s)
        {
            uint32_t w;
            std::memcpy(&w, data + at, 4);
            at += 4u;
            const uint32_t kind = w >> 24, value = w & 0xFFFFFFu;
            const uint32_t bytes = kind == model::kSectionState ? value * 16u : 8u;
            if (at + bytes > h.bytes)
                return;
            fn(kind, value, data + at);
            at += bytes;
        }
    };
    if (legendia_interp::target() == legendia_interp::Target::Shadow)
        return;
    // The game's side (as dumpTransfer for a packet): the command goes on to the renderer's decode side, and into a
    // GS dump as a record of its own (type 0x4C; not a PCSX2 dump record): the command, then the packet it stands
    // for, so a replay can draw the block either way (scripts/graphics/gscompare, GSC_MODEL).
    const bool gameSide = !t_innerFrontend && rawActive();
    if (gameSide)
    {
        if (g_rawSink)
        {
            if (g_legendiaRawHashOn)
            {
                g_legendiaRawStreamHash = modelCommandHash(g_legendiaRawStreamHash, data, h);
            }
            g_rawSink->ModelPacket(data, sizeBytes);
        }
        if (gsDump().file)
        {
            dumpPut<uint8_t>(0x4Cu);
            dumpPut<uint32_t>(sizeBytes);
            dumpWrite(data, sizeBytes);
            dumpPut<uint32_t>(packet ? packetBytes : 0u);
            if (packet && packetBytes)
                dumpWrite(packet, packetBytes);
        }
    }
    if (leanStream())
    {
        // Only what the game can see of the register writes.
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (kind == model::kSectionState)
                         observeGifPacketUnlocked(p, value * 16u); });
        return;
    }
    if (!m_backend)
        return;
    // (On the game's side with the whole frontend, a GS dump or the debug panel: the frontend's registers follow the
    // command, the draws are the renderer's.)
    if (gameSide)
    {
        sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
                 {
                     if (kind == model::kSectionState)
                     {
                         m_noRawForward = true;
                         processGIFPacket(p, value * 16u);
                         m_noRawForward = false;
                         return;
                     }
                     uint64_t tagLo;
                     std::memcpy(&tagLo, p, 8);
                     if ((tagLo >> 46) & 1u)
                         writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu); });
        return;
    }
    if (h.define || m_modelMesh.empty())
        defineModelMesh(h.slot, h.define ? h.n : 0u, data + h.meshAt);
    uint32_t *mesh = m_modelMesh.data() + static_cast<size_t>(h.slot) * model::kSlotWords;
    // The block for the backend: header, extents (kExtentsBytes), rows, the mesh when it is new to its slot.
    const uint32_t head = static_cast<uint32_t>(sizeof(h)) + model::kExtentsBytes;
    const uint32_t blockBytes = head + rowBytes + (h.define ? meshBytes : 0u);
    m_modelBlock.resize((blockBytes + 3u) / 4u);
    uint8_t *b = reinterpret_cast<uint8_t *>(m_modelBlock.data());
    std::memcpy(b, &h, sizeof(h));
    std::memcpy(b + head, data + sizeof(h), rowBytes);
    model::Extents e{};
    const uint32_t *const rows = reinterpret_cast<const uint32_t *>(b + head);
    const float *mats[8];
    model::blockMatrices(h, rows, mats);
    if (!model::blockExtents(h, rows, mats, m_modelExtents[h.slot], e))
        model::blockExtentsRef(h, rows, mesh, e);
    checkModelExtents(h, rows, mesh, e);
    std::memset(b + sizeof(h), 0, model::kExtentsBytes);
    std::memcpy(b + sizeof(h), &e, sizeof(e));
    if (h.define)
        std::memcpy(b + head + rowBytes, mesh, meshBytes);
    flushSeries();
    m_backend->SubmitModelBlock(b, blockBytes);
    sections([&](uint32_t kind, uint32_t value, const uint8_t *p)
             {
                 if (kind == model::kSectionState)
                 {
                     processGIFPacket(p, value * 16u);
                     return;
                 }
                 uint64_t tagLo;
                 std::memcpy(&tagLo, p, 8);
                 if ((tagLo >> 46) & 1u)
                     writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FFu);
                 flushSeries();
                 m_backend->SubmitModelDraw(buildDrawState(), m_drawStateGen, (value & 0xFFu) | (static_cast<uint32_t>(m_curFog) << 8)); });
}
