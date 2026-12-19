// [legendia] Model strips taken where the game draws them, on their way to the renderer (gs/pc/model/model_item.h;
// docs/journal/vu1.md "The models taken over where the game draws them"). The chain walk copies what an item points at
// into the transfer (takeModelItem, EE thread); stage A of the VIF1 stage makes the material's command from its register
// list and constants once, and looks each strip's mesh up by its version (vifModelItem); stage B fills in what VU1's
// registers hold and sends a command per strip (VU1Interpreter::modelItem). VU1 memory and the VU1 program are not
// used.
#include "runtime/ps2_memory.h"
#include "runtime/ps2_dma_mirror.h"
#include "gs/pc/model/model_draw.h"
#include "gs/pc/model/model_item.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace model = ps2x::model;

uint64_t g_legendiaVif1Kicks = 0u; // VIF1 chains started (EE thread; legendia/model_draw.cpp)

// The number of the matrix at ea; its bytes go into the transfer when the chain uses it for the first time. (Memory
// does not change while a chain is read, so the address is the matrix.)
uint16_t PS2Memory::itemMatrix(uint32_t ea, DmaBytes &out, uint32_t &added)
{
    constexpr uint32_t kSlots = 8192u;
    if (m_itemMatrices.empty())
        m_itemMatrices.resize(kSlots);
    uint32_t at = ((ea >> 4) * 0x9E3779B1u) >> 19;
    while (m_itemMatrices[at].chain == m_itemMatrixChain)
    {
        if (m_itemMatrices[at].ea == ea)
            return m_itemMatrices[at].number;
        at = (at + 1u) & (kSlots - 1u);
    }
    const uint16_t number = static_cast<uint16_t>(m_itemMatrixCount++);
    if (m_itemMatrixFilled < kSlots * 3u / 4u) // (past that a matrix may be sent more than once)
    {
        m_itemMatrices[at] = {ea, m_itemMatrixChain, number};
        ++m_itemMatrixFilled;
    }
    ++added;
    out.append(m_rdram + (ea <= PS2_RAM_SIZE - model::kMatrixBytes ? ea : 0u), model::kMatrixBytes);
    return number;
}

void PS2Memory::takeModelItem(uint32_t tagAddr, DmaBytes &out, uint64_t kick)
{
    const uint8_t *const ram = m_rdram;
    uint32_t tag[4];
    std::memcpy(tag, ram + tagAddr, 16);
    const uint32_t count = (tag[0] & 0xFFFFu) / 2u;
    const uint8_t *entries = ram + tagAddr + 16u;
    static constexpr uint8_t kZero[16] = {};
    auto inRam = [](uint32_t a, uint32_t n) { return a <= PS2_RAM_SIZE && n <= PS2_RAM_SIZE - a; };
    if (m_itemMatrixKick != g_legendiaVif1Kicks || m_itemMatrixCount > 60000u)
    {
        m_itemMatrixKick = g_legendiaVif1Kicks;
        ++m_itemMatrixChain;
        m_itemMatrixCount = m_itemMatrixFilled = 0u;
    }
    const size_t span = out.noteModelItem();
    model::ItemBytes head{};
    head.strips = tag[3] & 0xFFFFFFu;
    head.matrixAfter = tag[3] >> 31;
    out.append(reinterpret_cast<const uint8_t *>(&head), sizeof(head));
    for (uint32_t i = 0; i < count; ++i, entries += sizeof(model::ItemEntry))
    {
        model::TransferEntry t{};
        std::memcpy(&t.e, entries, sizeof(t.e));
        if (t.e.type == model::kEntryList) // (the next head points at it)
        {
            const uint32_t skip = std::min(t.e.a / 2u, count - i - 1u);
            i += skip;
            entries += skip * sizeof(model::ItemEntry);
            continue;
        }
        const size_t at = out.ownedSize();
        out.append(reinterpret_cast<const uint8_t *>(&t), sizeof(t));
        const uint32_t b = t.e.b & 0x1FFFFFFu;
        if (t.e.type == model::kEntryHead)
        {
            if (!inRam(b, model::kConstantBytes))
                break;
            out.append(ram + b, model::kConstantBytes);
            // The register list's tags as the VIF bytes they give.
            uint32_t a = t.e.a & 0x1FFFFFFu, back[2] = {}, depth = 0u;
            for (uint32_t tags = 0; tags < 64u && inRam(a, 16u); ++tags)
            {
                uint32_t w[4];
                std::memcpy(w, ram + a, 16);
                const uint32_t id = (w[0] >> 28) & 7u, bytes = (w[0] & 0xFFFFu) * 16u;
                const uint32_t src = id == 3u ? (w[1] & 0x1FFFFFFu) : a + 16u;
                if (!inRam(src, bytes))
                    break;
                out.append(ram + a + 8u, 8u);
                if (bytes != 0u)
                    out.append(ram + src, bytes);
                if (id == 3u)
                    a += 16u;
                else if (id == 1u)
                    a += 16u + bytes;
                else if (id == 2u)
                    a = w[1] & 0x1FFFFFFu;
                else if (id == 5u && depth < 2u)
                {
                    back[depth++] = a + 16u + bytes;
                    a = w[1] & 0x1FFFFFFu;
                }
                else if (id == 6u && depth != 0u)
                    a = back[--depth];
                else
                    break; // (RET: the list's end)
            }
        }
        else
        {
            uint32_t added = 0u;
            t.matrixFirst = static_cast<uint16_t>(m_itemMatrixCount);
            const uint32_t uses = t.e.bones == 0u ? 1u : std::min<uint32_t>(t.e.bones, 8u);
            for (uint32_t k = 0; k < uses; ++k)
                t.matrix[k] = itemMatrix(t.e.bones == 0u ? b : b + t.e.bone[k] * model::kMatrixBytes, out, added);
            t.matrices = static_cast<uint16_t>(added);
            const uint32_t mesh = t.e.a & 0x1FFFFFFu, meshBytes = t.e.qwc * 16u;
            if (!inRam(mesh, meshBytes))
                break;
            t.mesh = m_dmaMirror && kick != 0u ? m_dmaMirror->lookup(mesh, meshBytes, kick, t.version) : nullptr;
            if (!t.mesh)
            {
                t.version = 0u;
                t.meshInline = 1u;
                out.append(ram + mesh, meshBytes);
            }
        }
        t.bytes = static_cast<uint32_t>(out.ownedSize() - at - sizeof(t));
        if (const uint32_t odd = t.bytes & 15u)
        {
            out.append(kZero, 16u - odd);
            t.bytes += 16u - odd;
        }
        std::memcpy(out.ownedAt(at), &t, sizeof(t));
    }
    out.endModelItem(span);
}

void PS2Memory::vifNextItem(size_t from)
{
    m_vifItemOff = 0xFFFFFFFFu;
    if (!m_vifItemSpans)
        return;
    for (size_t i = from; i < m_vifItemSpanCount; ++i)
        if (m_vifItemSpans[i].kind == DmaBytes::kSpanModelItem)
        {
            m_vifItemSpan = i;
            m_vifItemOff = m_vifItemSpans[i].off;
            return;
        }
}

// VIF bytes decoded as processVIF1Data decodes them, written into m_itemImage (a block at qword 0) instead of VU1
// memory. Only what they UNPACK counts.
void PS2Memory::vifToImage(const uint8_t *bytes, uint32_t len)
{
    if (m_itemBytes.size() < len + 64u)
        m_itemBytes.resize(len + 64u);
    std::memcpy(m_itemBytes.data(), bytes, len);
    std::memset(m_itemBytes.data() + len, 0, 16u);
    const VIFRegisters regs = vif1_regs;
    vif1_regs.tops = 0u;
    const DmaBytes::Span *const spans = m_vifSpans;
    const uint32_t itemOff = m_vifItemOff, leftOff = m_vifLeftOff, limit = m_vifLimit, start = m_vifStart;
    VifOpBuf *const ops = m_vifOps;
    const size_t lastCached = m_vifLastCached;
    m_vifSpans = nullptr;
    m_vifItemOff = m_vifLeftOff = 0xFFFFFFFFu;
    m_vifLimit = len;
    m_vifStart = 0u;
    m_itemOps.clear();
    m_vifOps = &m_itemOps;
    processVIF1Data(m_itemBytes.data(), len + 4u);
    m_vifOps = ops;
    m_vifLastCached = lastCached;
    m_vifSpans = spans;
    m_vifItemOff = itemOff;
    m_vifLeftOff = leftOff;
    m_vifLimit = limit;
    m_vifStart = start;
    vif1_regs = regs;
    const uint8_t *p = m_itemOps.data();
    size_t at = 0u;
    while (at < m_itemOps.size())
    {
        VifOp op;
        std::memcpy(&op, p + at, sizeof(op));
        at += sizeof(op);
        if (op.type == kOpUnpack)
        {
            storeUnpack(reinterpret_cast<uint8_t *>(m_itemImage.data()), op, p + at, 0u);
            at += static_cast<size_t>(op.n) * 16u;
        }
        else if (op.type != kOpMscnt && op.type != kOpMscal)
            break;
    }
}

namespace
{
uint32_t modelMeshSlot(uint32_t ea) { return ((ea >> 5) ^ (ea >> 19)) & 16383u; }
}

// The mesh of a strip: known by its packet's version, else by its bytes, else decoded.
model::ItemMesh *PS2Memory::modelMesh(const model::TransferEntry &t, const uint8_t *bytes)
{
    const uint32_t len = t.e.qwc * 16u;
    if (m_modelMeshLast.empty())
        m_modelMeshLast.resize(kModelMeshSlots);
    // (the packets are 16 bytes aligned and follow each other in a model's file)
    ModelMeshSlot &last = m_modelMeshLast[modelMeshSlot(t.e.a)];
    auto regsSame = [&](const model::ItemMesh &m) { return std::memcmp(m.row, vif1_regs.row, 16) == 0 && std::memcmp(m.col, vif1_regs.col, 16) == 0; };
    auto used = [&](model::ItemMesh *m)
    {
        m->usedChain = m_vifChain;
        m->usedSeq = m_vuPushed + 1u;
        if (t.version != 0u)
            last = {t.version, t.e.a, len, m, 0u};
        return m;
    };
    if (t.version != 0u && last.version == t.version && last.ea == t.e.a && last.len == len && regsSame(*last.mesh))
    {
        last.mesh->usedChain = m_vifChain;
        last.mesh->usedSeq = m_vuPushed + 1u;
        return last.mesh;
    }
    std::vector<ModelMeshEntry> &vars = m_modelMeshes[(static_cast<uint64_t>(t.e.a) << 32) | len];
    if (t.version != 0u)
        for (ModelMeshEntry &e : vars)
            if (e.version == t.version && regsSame(*e.mesh))
                return used(e.mesh.get());
    for (ModelMeshEntry &e : vars)
        if (regsSame(*e.mesh) && std::memcmp(e.src.get(), bytes, len) == 0)
        {
            e.version = t.version;
            return used(e.mesh.get());
        }
    ModelMeshEntry e;
    e.src.reset(new uint8_t[len]);
    std::memcpy(e.src.get(), bytes, len);
    e.version = t.version;
    e.mesh.reset(new model::ItemMesh);
    for (uint32_t i = 0x15Cu; i < 0x1EDu; ++i)
        m_itemImage[i] = {};
    vifToImage(bytes, len);
    model::ItemMesh &m = *e.mesh;
    std::memcpy(m.row, vif1_regs.row, 16);
    std::memcpy(m.col, vif1_regs.col, 16);
    m.ea = t.e.a;
    m.len = len;
    m.n = std::min<uint32_t>(m_itemImage[0x15Cu][0] & 0xFFFFu, model::kMaxVerts);
    std::memset(m.words, 0, sizeof(m.words));
    model::meshWords(reinterpret_cast<const uint32_t (*)[4]>(m_itemImage.data()), m.n, m.words);
    m.verts = m.n;
    m.hash = model::meshHash(reinterpret_cast<const uint8_t *>(m.words), m.n * model::kVertexWords * 4u);
    ++m_itemStats[3];
    m_modelMeshBytes += sizeof(model::ItemMesh) + len;
    if (vars.size() >= 8u) // (a packet the game keeps rewriting: the one unused longest makes room once B is past it)
    {
        size_t oldest = 0u;
        for (size_t i = 1; i < vars.size(); ++i)
            if (vars[i].mesh->usedSeq < vars[oldest].mesh->usedSeq)
                oldest = i;
        if (vars[oldest].mesh->usedSeq <= m_vuRun.load(std::memory_order_acquire))
        {
            m_modelMeshBytes -= sizeof(model::ItemMesh) + len;
            m_modelMeshLast.assign(kModelMeshSlots, ModelMeshSlot{});
            vars[oldest] = std::move(e);
            return used(vars[oldest].mesh.get());
        }
    }
    vars.push_back(std::move(e));
    return used(vars.back().mesh.get());
}

// Over its share of memory: the meshes not drawn for a while go.
void PS2Memory::modelMeshSweep()
{
    static uint64_t s_last = 0;
    if (m_modelMeshBytes <= (96u << 20) || m_vifChain < s_last + 120u)
        return;
    s_last = m_vifChain;
    m_modelMeshLast.assign(kModelMeshSlots, ModelMeshSlot{});
    const uint64_t run = m_vuRun.load(std::memory_order_acquire);
    for (auto it = m_modelMeshes.begin(); it != m_modelMeshes.end();)
    {
        auto &vars = it->second;
        for (size_t i = 0; i < vars.size();)
        {
            if (vars[i].mesh->usedChain + 600u < m_vifChain && vars[i].mesh->usedSeq <= run)
            {
                m_modelMeshBytes -= sizeof(model::ItemMesh) + vars[i].mesh->len;
                std::swap(vars[i], vars.back());
                vars.pop_back();
            }
            else
                ++i;
        }
        it = vars.empty() ? m_modelMeshes.erase(it) : std::next(it);
    }
}

void PS2Memory::vifModelItem(const uint8_t *data, uint32_t len)
{
    extern std::atomic<uint32_t> g_legendiaModelPath;
    if (m_itemImage.empty())
        m_itemImage.resize(0x400u);
    modelMeshSweep();
    const bool direct = m_vifOps == nullptr; // (no stage B for this job: its ops are run here at once)
    if (direct)
    {
        m_itemDirect.clear();
        m_vifOps = &m_itemDirect;
    }
    model::ItemBytes head;
    std::memcpy(&head, data, sizeof(head));
    ++m_itemStats[0];
    // The strips collected for one op (a run drawn with one template).
    static thread_local std::vector<model::ItemStrip> strips;
    strips.clear();
    auto flush = [&]()
    {
        if (strips.empty())
            return;
        VifOp op;
        op.type = kOpModelStrips;
        op.n = static_cast<uint32_t>(strips.size());
        std::memcpy(emitVifOp(*m_vifOps, op, strips.size() * sizeof(model::ItemStrip)), strips.data(), strips.size() * sizeof(model::ItemStrip));
        strips.clear();
    };
    const uint8_t *heads[2] = {}; // the material's two ways, as they stand in the transfer
    uint32_t headBytes[2] = {};
    int built = -1;               // the way the last template is for (-2: it could not be made)
    uint32_t buffer[2] = {0xFFFFFFFFu, 0xFFFFFFFFu}; // (matrixAfter) the last strip's matrix per VU1 buffer
    const uint8_t *bufferMatrix[2] = {};
    uint32_t at = sizeof(head);
    while (at + sizeof(model::TransferEntry) <= len)
    {
        model::TransferEntry t;
        std::memcpy(&t, data + at, sizeof(t));
        const uint8_t *const body = data + at + sizeof(t);
        at += static_cast<uint32_t>(sizeof(t)) + t.bytes;
        if (at > len)
            break;
        // The next strip's mesh on its way while this one is worked on: its slot, then what the slot names.
        if (at + sizeof(t) <= len && !m_modelMeshLast.empty())
        {
            model::ItemEntry next;
            uint32_t nextBytes;
            std::memcpy(&next, data + at, sizeof(next));
            std::memcpy(&nextBytes, data + at + offsetof(model::TransferEntry, bytes), 4);
            if (next.type == model::kEntryStrip)
                _mm_prefetch(reinterpret_cast<const char *>(m_modelMeshLast[modelMeshSlot(next.a)].mesh), _MM_HINT_T0);
            const uint32_t after = at + static_cast<uint32_t>(sizeof(t)) + nextBytes;
            if (after + sizeof(t) <= len)
            {
                std::memcpy(&next, data + after, sizeof(next));
                if (next.type == model::kEntryStrip)
                    _mm_prefetch(reinterpret_cast<const char *>(&m_modelMeshLast[modelMeshSlot(next.a)]), _MM_HINT_T0);
            }
        }
        const uint32_t way = t.e.way & 1u;
        if (t.e.type == model::kEntryHead)
        {
            heads[way] = body;
            headBytes[way] = t.bytes;
            if (built == static_cast<int>(way))
                built = -1;
            continue;
        }
        if (!heads[way])
            continue;
        ++m_itemStats[1];
        const uint32_t matrixBytes = t.matrices * model::kMatrixBytes;
        if (m_vifMatrices.size() < t.matrixFirst + t.matrices)
            m_vifMatrices.resize(t.matrixFirst + t.matrices + 256u);
        for (uint32_t k = 0; k < t.matrices; ++k)
            m_vifMatrices[t.matrixFirst + k] = body + k * model::kMatrixBytes;
        model::ItemMesh *const mesh = modelMesh(t, t.meshInline ? body + matrixBytes : t.mesh);
        // What the strip's MSCNT does to the VIF's registers (the game's other blocks go on from there).
        const uint32_t top = vif1_regs.tops & 0x3FFu;
        vif1_regs.top = top;
        vif1_regs.itop = vif1_regs.itops & 0x3FFu;
        vif1_regs.tops = (vif1_regs.stat & (1u << 7)) != 0u ? vif1_regs.base & 0x3FFu : (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
        vif1_regs.stat ^= 1u << 7;
        if (t.e.bones == 0u)
        {
            const uint32_t b = buffer[0] == top || buffer[0] == 0xFFFFFFFFu ? 0u : 1u;
            buffer[b] = top;
            bufferMatrix[b] = m_vifMatrices[t.matrix[0]];
        }
        if (built != static_cast<int>(way))
        {
            flush();
            // The block's registers as VU1 memory would hold them, then the command made of them as for a block in
            // VU1 memory. The rows VU1's registers fill are stage B's.
            auto *const image = reinterpret_cast<uint32_t (*)[4]>(m_itemImage.data());
            std::memset(image + 0x120u, 0, (0x15Cu - 0x120u) * 16u);
            vifToImage(heads[way] + model::kConstantBytes, headBytes[way] - model::kConstantBytes);
            const uint32_t n = t.e.n;
            uint32_t mark = way != 0u ? 0x12Eu : 0x129u;
            if (t.e.kind == 1u)
            {
                image[0x12Du][0] = n;
                image[0x137u][0] = n | 0x8000u;
                for (uint32_t i = 0; i < 10u; ++i)
                    image[0x12Eu + i][3] = 3u * n + 0x46u + i;
                mark = 0x138u;
            }
            else if (t.e.kind == 5u)
                image[mark - 1u][0] = n | 0x8000u;
            else
                mark = 0x124u + ((t.e.pad2 - 0x124u) & 0xFFu) % (0x15Cu - 0x124u); // (written for the strip, with its sizes)
            for (uint32_t &w : image[mark])
                w = 0x7FFFu;
            image[0x15Cu][0] = n;
            std::memcpy(image + 0x1EDu, heads[way], model::kConstantBytes);
            for (uint32_t i = 0; i < 4u; ++i)
                image[0x1F3u][i] = (t.e.offsets >> (8u * i)) & 0xFFu;
            static const float s_vf[32][4] = {};
            static const int32_t s_vi[16] = {};
            static const auto s_mem = std::make_unique<std::array<std::array<uint32_t, 4>, 0x400>>();
            alignas(16) static thread_local uint8_t s_cmd[model::kMaxCommandBytes];
            const uint32_t built2 = model::buildCommand(image, reinterpret_cast<const uint32_t (*)[4]>(s_mem->data()), 0u, s_vf, s_vi,
                                                        g_legendiaModelPath.load(std::memory_order_relaxed), s_cmd, n);
            built = static_cast<int>(way);
            if (built2 == 0u)
            {
                built = -2;
                static int s_told = 0;
                if (s_told++ < 8)
                    std::fprintf(stderr, "[model items] a command that could not be made: kind=%u way=%u n=%u\n", t.e.kind, way, n);
            }
            else
            {
                ++m_itemStats[2];
                // (The bones' rows are the strips' own: left out.)
                model::BlockHdr h;
                std::memcpy(&h, s_cmd, sizeof(h));
                const uint32_t plain = static_cast<uint32_t>(sizeof(h)) + model::kRowsPlain * 16u, sectionsAt = static_cast<uint32_t>(sizeof(h)) + h.rows * 16u;
                VifOp op;
                op.type = kOpModelTemplate;
                op.n = plain + h.bytes - sectionsAt;
                uint8_t *const d = emitVifOp(*m_vifOps, op, op.n);
                std::memcpy(d, s_cmd, plain);
                std::memcpy(d + plain, s_cmd + sectionsAt, h.bytes - sectionsAt);
            }
        }
        model::ItemStrip strip{};
        strip.mesh = mesh;
        if (built == -2 || mesh->verts != t.e.n)
        {
            ++m_itemStats[4];
            strip.mesh = nullptr; // (not drawn; the matrices it brought are the chain's)
        }
        strip.matrices = body;
        strip.first = t.matrixFirst;
        strip.count = t.matrices;
        strip.bones = t.e.bones;
        std::memcpy(strip.matrix, t.matrix, sizeof(strip.matrix));
        strips.push_back(strip);
    }
    flush();
    // (as the lists and the mesh packets leave them)
    vif1_regs.mask = 0u;
    vif1_regs.cycle = 0x0101u;
    if (head.matrixAfter != 0u)
        for (uint32_t b = 0; b < 2u; ++b)
            if (buffer[b] != 0xFFFFFFFFu)
            {
                VifOp op;
                op.type = kOpUnpack;
                op.a = static_cast<uint16_t>((buffer[b] + 0x1F4u) & 0x3FFu);
                op.c = 0x0101u;
                op.n = 7u;
                std::memcpy(emitVifOp(*m_vifOps, op, model::kMatrixBytes), bufferMatrix[b], model::kMatrixBytes);
            }
    if (direct)
    {
        m_vifOps = nullptr;
        applyVifOps(m_itemDirect.data(), m_itemDirect.size());
    }
    static const bool s_log = std::getenv("PS2X_MODEL_ITEMS_LOG") != nullptr;
    if (s_log && (m_itemStats[0] % 100000u) == 0u)
        std::fprintf(stderr, "[model items] items=%llu strips=%llu commands made=%llu meshes decoded=%llu not made=%llu mesh memory=%zu KB\n", (unsigned long long)m_itemStats[0],
                     (unsigned long long)m_itemStats[1], (unsigned long long)m_itemStats[2], (unsigned long long)m_itemStats[3], (unsigned long long)m_itemStats[4], m_modelMeshBytes >> 10);
}
