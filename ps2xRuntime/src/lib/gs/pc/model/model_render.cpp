// [legendia] The GPU model path (model_draw.h): the renderer's side. A model block arrives as its header, extents and
// rows (and its mesh, when the pool's slot does not hold it yet); each of its passes then arrives as a draw in the GS
// state of that moment and goes through submitOne as one model instance (pc_model.vert draws it from the mesh).
#include "../renderer.h"

#include <atomic>
#include <cmath>

extern std::atomic<uint32_t> g_legendiaModelPoolGen; // (vu/ps2_vu1_model.cpp: a new pool empties the slot table)

namespace ps2x::pc_renderer
{
void Renderer::modelBlock(const void *block, uint32_t bytes)
{
    const uint8_t *b = static_cast<const uint8_t *>(block);
    modelValid = false;
    modelPairAt = ~0u;
    if (bytes < sizeof(model::BlockHdr) + model::kExtentsBytes)
        return;
    std::memcpy(&modelHdr, b, sizeof(modelHdr));
    std::memcpy(&modelExt, b + sizeof(modelHdr), sizeof(modelExt));
    stripCheck.ok = false;
    const uint32_t head = static_cast<uint32_t>(sizeof(modelHdr)) + model::kExtentsBytes, rowBytes = static_cast<uint32_t>(modelHdr.rows) * 16u;
    const uint32_t meshBytes = static_cast<uint32_t>(modelHdr.n) * model::kVertexWords * 4u;
    if (head + rowBytes + (modelHdr.define ? meshBytes : 0u) > bytes || modelHdr.slot >= model::kMeshSlots || modelHdr.n > model::kMaxVerts)
        return;
    modelRows.resize(static_cast<size_t>(modelHdr.rows) * 4u);
    std::memcpy(modelRows.data(), b + head, rowBytes);
    modelRowBase = modelRecord = ~0u;
    modelStrip = nullptr;
    modelHoles = {};
    modelPoolReady();
    if (!modelPoolMap)
        return;
    if (modelHdr.define)
    {
        std::memcpy(modelPoolMap + static_cast<size_t>(modelHdr.slot) * model::kSlotWords, b + head + rowBytes, meshBytes);
        count("model meshes defined");
    }
    modelValid = true;
}

void Renderer::modelPoolReady()
{
    if (!modelPool)
    {
        // Device memory the CPU writes directly (as the VRAM's page pool): a slot is written only when no draw has
        // read it for kSlotIdleVblanks, so no draw in flight reads the words being replaced.
        Vulkan::BufferCreateInfo info{};
        info.size = static_cast<VkDeviceSize>(model::kMeshSlots) * model::kSlotWords * 4u;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.domain = Vulkan::BufferDomain::LinkedDeviceHost;
        modelPool = device.create_buffer(info);
        modelPoolMap = static_cast<uint32_t *>(device.map_host_buffer(*modelPool, Vulkan::MEMORY_ACCESS_WRITE_BIT));
        count("model mesh pools");
    }
}

// The block's record in the batch's rows (pc_model.comp): x its constant rows, y its matrix' rows, or for a block with
// bones the two rows after the record, which hold the eight matrices' rows (all counted from the batch's first row).
void Renderer::modelPutRows()
{
    if (modelRowBase == ~0u)
    {
        modelRowBase = static_cast<uint32_t>(batchRows.size() / 4u);
        batchRows.insert(batchRows.end(), modelRows.begin(), modelRows.begin() + model::kRowsPlain * 4u);
    }
    const bool skinned = modelHdr.rows == model::kRowsSkinned;
    uint32_t at[8];
    for (uint32_t k = 0; k < (skinned ? 8u : 1u); ++k)
    {
        if (!modelStrip)
        {
            if (!skinned)
                at[0] = modelRowBase + model::kRowBlock + 7u;
            else if (k == 0u)
            {
                at[0] = static_cast<uint32_t>(batchRows.size() / 4u);
                batchRows.insert(batchRows.end(), modelRows.begin() + model::kRowBone * 4u, modelRows.begin() + model::kRowsSkinned * 4u);
            }
            else
                at[k] = at[0] + 7u * k;
            continue;
        }
        const uint32_t m = modelStrip->matrix[k];
        at[k] = ~0u;
        if (k >= std::max<uint32_t>(modelStrip->bones, 1u) || m >= modelMatrixRows.size())
            continue;
        MatrixRow &r = modelMatrixRows[m];
        if (r.epoch != modelRowsEpoch)
        {
            r.epoch = modelRowsEpoch;
            r.row = static_cast<uint32_t>(batchRows.size() / 4u);
            const uint32_t *w = modelMatrices.data() + static_cast<size_t>(m) * model::kMatrixWords;
            batchRows.insert(batchRows.end(), w, w + model::kMatrixWords);
        }
        at[k] = r.row;
    }
    modelRecord = static_cast<uint32_t>(batchRows.size() / 4u);
    const uint32_t rec[4] = {modelRowBase, at[0], 0u, 0u};
    batchRows.insert(batchRows.end(), rec, rec + 4);
    if (skinned)
        batchRows.insert(batchRows.end(), at, at + 8);
}

// A material's strips: their matrices and meshes put in place, the first strip made the one the next calls draw.
void Renderer::modelGroup(const void *block, uint32_t bytes)
{
    const uint8_t *const b = static_cast<const uint8_t *>(block);
    modelValid = groupOpen = false;
    modelPairAt = ~0u;
    groupStrips.clear();
    groupCalls.clear();
    groupLoads.clear();
    groupSnap = false;
    stripPair.ok = stripPair.baseSet = false;
    model::GroupBlock g;
    if (bytes < sizeof(g))
        return;
    std::memcpy(&g, b, sizeof(g));
    const uint32_t rowBytes = model::kRowsPlain * 16u, matrixBytes = g.matrices * model::kMatrixWords * 4u;
    uint32_t at = static_cast<uint32_t>(sizeof(g)) + rowBytes;
    if (static_cast<uint64_t>(at) + static_cast<uint64_t>(g.strips) * sizeof(model::GroupDraw) + matrixBytes > bytes)
        return;
    const uint8_t *const rows = b + sizeof(g);
    modelRows.resize(static_cast<size_t>(model::kRowsPlain) * 4u);
    std::memcpy(modelRows.data(), rows, rowBytes);
    groupStrips.resize(g.strips);
    if (g.strips != 0u)
        std::memcpy(groupStrips.data(), b + at, g.strips * sizeof(model::GroupDraw));
    at += g.strips * static_cast<uint32_t>(sizeof(model::GroupDraw));
    if (g.matrices != 0u)
    {
        if (g.matrixFirst == 0u)
            ++modelRowsEpoch; // (a new chain: its numbers mean other matrices)
        const size_t end = static_cast<size_t>(g.matrixFirst) + g.matrices;
        if (modelMatrixRows.size() < end)
        {
            modelMatrixRows.resize(end + 256u);
            modelMatrices.resize(modelMatrixRows.size() * model::kMatrixWords);
        }
        std::memcpy(modelMatrices.data() + static_cast<size_t>(g.matrixFirst) * model::kMatrixWords, b + at, matrixBytes);
        at += matrixBytes;
    }
    modelPoolReady();
    if (!modelPoolMap || g.strips == 0u)
        return;
    for (const model::GroupDraw &d : groupStrips)
        if (d.s.define)
        {
            const uint32_t n = d.s.n * model::kVertexWords * 4u;
            if (at + n > bytes || d.s.slot >= model::kMeshSlots)
                return;
            std::memcpy(modelPoolMap + static_cast<size_t>(d.s.slot) * model::kSlotWords, b + at, n);
            at += n;
            count("model meshes defined");
        }
    modelHdr = g.hdr;
    modelRowBase = ~0u;
    modelValid = groupOpen = true;
    modelGroupStrip(0u);
    count("model groups");
}

void Renderer::modelGroupStrip(size_t i)
{
    const model::GroupDraw &d = groupStrips[i];
    modelStrip = &d.s;
    modelHdr.slot = d.s.slot;
    modelHdr.n = d.s.n;
    modelExt = d.e;
    modelRecord = modelPairAt = ~0u;
    modelHoles = {};
    stripCheck.ok = false;
}

void Renderer::noteGroupDraw(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog, ModelResolved *res, bool nameKnown, NamedTex *name)
{
    if (!groupOpen || groupStrips.size() < 2u)
        return;
    GroupCall &c = groupCalls.emplace_back();
    c.state = st;
    c.gen = stateGen;
    c.passAndFog = passAndFog;
    c.res = res;
    c.resKey = res ? res->key : 0u;
    uint64_t key = 0;
    c.plain = !st.prim.tme;
    c.named = nameKnown ? name : !c.plain && namedOn() ? namedFind(st, stateGen, key) : nullptr;
    c.namedAt = namedGen;
    c.sig = sigStateGen == stateGen && !c.named ? lastSig : 0u; // (else it was outside the scissor: none worked out)
    c.clutSlot = c.named || !namedLog.empty() ? kNoClutSlot : clutGpuSlot; // (the palette may not be in the buffer)
    c.clut16 = clut16;
    c.load = groupLoads.size() - 1u;
    groupSnap = groupSnap || c.named ? groupSnap : clutSnapActive || !pendingCluts.empty() || clutGpuSlot < 0;
}

// A pass of a group's first strip (or of a block of its own): with the material's pass as resolved when it stands,
// else resolved and kept (submitOne). The pass is known by the state's signature and its texture's name; a textured
// pass whose texture has no name of a transfer's goes the whole way, and nothing of it is kept.
void Renderer::submitModelFirst(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog)
{
    const uint64_t seq = ++firstSeq;
    static const bool s_noFirstPair = std::getenv("PS2X_PC_NO_FIRST_PAIR") != nullptr; // debug: every first strip's pass the general way
    const bool lookup = !g_pcEnv_PS2X_PC_NO_MODEL_RESOLVED && !namedCheck() && namedOn() && !namedSkip && !namedForce;
    // [legendia] The strip as one instance of its material (firstPairTake): a base pass whose material's pair is
    // kept is held until the next pass is seen; this one is that pass.
    if (heldFirst.on || (lookup && !s_noFirstPair && !firstPairs.empty() && !detailStats() && g_pcPixel.first < 0 && tracePage() < 0 && modelValid))
    {
        ModelResolved *slot = nullptr; // (the kept pass, when it stands)
        NamedTex *nt = nullptr;
        uint64_t key = 0;
        if (lookup)
        {
            const uint64_t pure = materialPure ? *materialPure : stateSignaturePure(st);
            if (st.prim.tme)
                nt = materialName(st, stateGen, pure);
            if (nt || !st.prim.tme)
            {
                key = materialKey(pure, nt) | 1u;
                slot = &matPasses[(key * 0x9E3779B97F4A7C15ull) >> 54];
                if (slot->key != key || !slot->valid || slot->epoch != resolveEpoch || slot->drop != namedDrop || slot->named != nt)
                    slot = nullptr;
            }
        }
        const size_t callNow = groupOpen && groupStrips.size() >= 2u ? groupCalls.size() : ~size_t(0);
        if (heldFirst.on)
        {
            if (slot && firstPairTake(st, passAndFog, slot, nt))
            {
                heldFirst.on = false;
                noteGroupDraw(st, stateGen, passAndFog, slot, true, nt);
                return;
            }
            modelRelease();
            submitModelFirstNow(st, stateGen, passAndFog, groupOpen && groupStrips.size() >= 2u ? groupCalls.size() : ~size_t(0), seq);
            return;
        }
        if (slot && nt && (passAndFog & 0xFFu) == model::kPassBase)
        {
            const uint8_t aMin = modelExt.aMin, aMax = modelExt.aMax;
            const size_t plan = firstPairSlot(key, aMax < 0x80u ? 0 : aMin >= 0x80u ? 1 : 2);
            const FirstPair &fp = firstPairs[plan];
            if (fp.valid && fp.baseKey == key && fp.base == slot && fp.epoch == resolveEpoch && fp.drop == namedDrop && batchModel && !batchRecs.empty())
            {
                HeldFirst &hf = heldFirst;
                hf.on = true;
                hf.st = st;
                hf.gen = stateGen;
                hf.seq = seq;
                hf.key = key;
                hf.passAndFog = passAndFog;
                hf.slot = slot;
                hf.nt = nt;
                hf.call = groupOpen && groupStrips.size() >= 2u ? groupCalls.size() : ~size_t(0);
                hf.plan = plan;
                noteGroupDraw(st, stateGen, passAndFog, slot, true, nt);
                return;
            }
        }
        if (lookup)
        {
            submitModelFirstNow(st, stateGen, passAndFog, callNow, seq, true, nt, key);
            return;
        }
    }
    submitModelFirstNow(st, stateGen, passAndFog, groupOpen && groupStrips.size() >= 2u ? groupCalls.size() : ~size_t(0), seq);
}

// (The held pass the general way: at its place among the group's calls, which noteGroupDraw gave it when it was
// held.)
void Renderer::modelRelease()
{
    if (!heldFirst.on)
        return;
    heldFirst.on = false;
    const HeldFirst &hf = heldFirst;
    const size_t calls = groupCalls.size();
    // (With the name it had when it came: the palette buffer may hold the next pass' palette by now.)
    submitModelFirstNow(hf.st, hf.gen, hf.passAndFog, hf.call, hf.seq, true, hf.nt, hf.key);
    if (groupCalls.size() > calls) // (noted when it was held)
        groupCalls.pop_back();
}

void Renderer::submitModelFirstNow(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog, size_t call, uint64_t seq, bool looked, NamedTex *nt, uint64_t key)
{
    ModelResolved *slot = nullptr;
    bool nameKnown = false;
    if (!g_pcEnv_PS2X_PC_NO_MODEL_RESOLVED && !namedCheck() && namedOn() && !namedSkip && !namedForce)
    {
        uint64_t pure = 0;
        if (!looked)
        {
            pure = materialPure ? *materialPure : stateSignaturePure(st);
            nt = st.prim.tme ? materialName(st, stateGen, pure) : nullptr;
        }
        if (nt || !st.prim.tme)
        {
            nameKnown = true;
            if (!looked)
                key = materialKey(pure, nt) | 1u;
            slot = &matPasses[(key * 0x9E3779B97F4A7C15ull) >> 54];
            if (slot->key != key)
            {
                slot->key = key;
                slot->valid = false;
            }
            if (slot->valid && slot->epoch == resolveEpoch && slot->drop == namedDrop && slot->named == nt)
                resUse = slot;
            resCapture = slot;
            namedForce = nt;
        }
    }
    groupCallCur = call;
    firstSeqNow = seq;
    submitModel(st, stateGen, passAndFog);
    if (nameKnown)
        namedForce = nullptr;
    resUse = resCapture = nullptr;
    noteGroupDraw(st, stateGen, passAndFog, slot, nameKnown, nt);
}

// A later strip's pass (EndModelGroup): the same, the pass known from the first strip.
void Renderer::groupCallAgain(size_t k)
{
    GroupCall &c = groupCalls[k];
    ModelResolved *const r = c.res && c.res->key == c.resKey ? c.res : nullptr;
    if (r && r->valid && r->epoch == resolveEpoch && r->drop == namedDrop && r->named == namedForce && !g_pcEnv_PS2X_PC_NO_MODEL_RESOLVED)
        resUse = r;
    resCapture = r;
    groupCallCur = k;
    submitModel(c.state, c.gen, c.passAndFog);
    resUse = resCapture = nullptr;
}

void Renderer::noteGroupClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    if (groupOpen && groupStrips.size() > 1u)
        groupLoads.emplace_back(tex0, texclut);
}

// Room for a batch's instances in the chunk: `jobs` jobs, their rows and their vertices. A chunk without room is
// closed (its jobs dispatched; it is used again when the submissions that draw from it are done).
uint32_t Renderer::modelRoom(uint32_t jobs, uint32_t rowWords, uint32_t outWords)
{
    ModelChunk &c = modelCur;
    if (c.jobs && c.jobsUsed + jobs <= c.jobCap && c.rowsUsed + rowWords <= c.rowCap && c.outUsed + outWords <= c.outCap)
        return c.jobsUsed;
    if (c.jobs)
        modelDispatch(true);
    for (size_t i = 0; i < modelFree.size(); ++i)
        if (modelFree[i].jobCap >= jobs && modelFree[i].rowCap >= rowWords && modelFree[i].outCap >= outWords)
        {
            modelCur = std::move(modelFree[i]);
            modelFree.erase(modelFree.begin() + static_cast<std::ptrdiff_t>(i));
            return 0u;
        }
    ModelChunk n;
    n.jobCap = std::max<uint32_t>(2048u, jobs);
    n.rowCap = std::max<uint32_t>(512u * 1024u, rowWords);
    n.outCap = std::max<uint32_t>(n.jobCap * 16u * kModelOutWords, outWords);
    Vulkan::BufferCreateInfo info{};
    info.domain = Vulkan::BufferDomain::Host;
    info.size = static_cast<VkDeviceSize>(n.jobCap) * sizeof(ModelJob);
    info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    n.jobs = device.create_buffer(info);
    n.jobMap = static_cast<ModelJob *>(device.map_host_buffer(*n.jobs, Vulkan::MEMORY_ACCESS_WRITE_BIT));
    info.size = static_cast<VkDeviceSize>(n.rowCap) * 4u;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    n.rows = device.create_buffer(info);
    n.rowMap = static_cast<uint32_t *>(device.map_host_buffer(*n.rows, Vulkan::MEMORY_ACCESS_WRITE_BIT));
    info.domain = Vulkan::BufferDomain::Device;
    info.size = static_cast<VkDeviceSize>(n.outCap) * 4u;
    n.out = device.create_buffer(info);
    modelCur = std::move(n);
    count("model chunks made");
    return 0u;
}

void Renderer::modelDispatch(bool close)
{
    ModelChunk &c = modelCur;
    if (!c.jobs)
        return;
    if (c.jobsUsed > c.dispatched)
    {
        // A command buffer of its own, submitted here: before the one that draws these instances.
        auto pre = device.request_command_buffer();
        const bool timed = g_pcEnv_PS2X_PC_GPU_TIME;
        Vulkan::QueryPoolHandle t0;
        if (timed)
            t0 = pre->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        pre->set_program(modelComputeProgram());
        pre->set_storage_buffer(0, 0, *c.jobs);
        pre->set_storage_buffer(0, 1, *modelPool);
        pre->set_storage_buffer(0, 2, *c.rows);
        pre->set_storage_buffer(0, 3, *c.out);
        const uint32_t push[2] = {c.dispatched, c.jobsUsed - c.dispatched};
        pre->push_constants(push, 0, sizeof(push));
        pre->dispatch((push[1] * model::kMaxVerts + 63u) / 64u, 1, 1);
        pre->barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        if (timed)
            device.register_time_interval("pc", t0, pre->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT), "model vertices");
        device.submit(pre);
        c.dispatched = c.jobsUsed;
        count("model dispatches");
    }
    if (close)
    {
        modelDone.push_back(std::move(modelCur));
        modelCur = ModelChunk{};
    }
}

// The window pixels the block can cover (empty: none), from the range of its vertices (pcPrimGeometry's rule for a
// triangle).
bool Renderer::modelBox(const GSDrawState &st, GSPrimGeom &g) const
{
    const GSContext &ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx) / 16.0f, ofy = static_cast<float>(ctx.xyoffset.ofy) / 16.0f;
    float minx = static_cast<float>(modelExt.minX) / 16.0f - ofx, miny = static_cast<float>(modelExt.minY) / 16.0f - ofy;
    const float maxx = static_cast<float>(modelExt.maxX) / 16.0f - ofx, maxy = static_cast<float>(modelExt.maxY) / 16.0f - ofy;
    if (scale > 1u)
    {
        const float early = static_cast<float>(scale - 1u) / static_cast<float>(scale);
        minx -= early;
        miny -= early;
    }
    g.box[0] = std::max<int32_t>(ctx.scissor.x0, static_cast<int32_t>(std::ceil(minx)));
    g.box[1] = std::max<int32_t>(ctx.scissor.y0, static_cast<int32_t>(std::ceil(miny)));
    g.box[2] = std::min<int32_t>(ctx.scissor.x1 + 1, static_cast<int32_t>(std::ceil(maxx)));
    g.box[3] = std::min<int32_t>(ctx.scissor.y1 + 1, static_cast<int32_t>(std::ceil(maxy)));
    return g.box[2] > g.box[0] && g.box[3] > g.box[1];
}

void Renderer::submitModel(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog)
{
    if (!modelValid)
        return;
    const GSContext &ctx = st.context;
    GSPrimGeom g{};
    const bool some = modelBox(st, g);
    g.flags = 0u;
    if (!some)
    {
        count("model draws outside the scissor");
        return;
    }
    // The texels read: the base pass's from the range of the block's coordinates, as for a plain triangle (the game
    // names textures far larger than the part it draws from: without the range the whole of one is resolved, and
    // the texture cache and the linear images take the draw for another texture than the plain draws beside it).
    // The other passes take theirs from the normals: the whole texture.
    if (!resUse && st.prim.tme && (passAndFog & 0xFFu) == model::kPassBase && modelExt.uvMin[0] <= modelExt.uvMax[0])
    {
        const float tw = static_cast<float>(1 << std::min<int>(ctx.tex0.tw, 10)), th = static_cast<float>(1 << std::min<int>(ctx.tex0.th, 10));
        pcTexBox(st, modelExt.uvMin[0] * tw, modelExt.uvMax[0] * tw, modelExt.uvMin[1] * th, modelExt.uvMax[1] * th, g);
    }
    ModelSub sub{};
    sub.pass = static_cast<uint8_t>(passAndFog & 0xFFu);
    sub.fog = static_cast<uint8_t>((passAndFog >> 8) & 0xFFu);
    if (sub.pass != model::kPassBase)
    {
        // (the light pass's colour is the block's constant: its alpha byte)
        const uint32_t a = modelRows[(sub.pass == model::kPassXyz || sub.pass == model::kPassScreen ? model::kRowConst : model::kRowBlock + 1u) * 4u + 3u] & 0xFFu;
        sub.aMin = sub.aMax = static_cast<uint8_t>(a);
    }
    else
    {
        sub.aMin = modelExt.aMin;
        sub.aMax = modelExt.aMax;
    }
    modelSub = &sub;
    submitOne(st, stateGen, nullptr, 3, &g);
    modelSub = nullptr;
}

// The block's light pass, in state `ds` (hash h), arrives right after its base pass, the batch's last instance: the
// two become one instance drawn once, as a record with its pair (what commitPair makes of a plain pair; the caller
// has checked that the pair can be one draw). The shader works out the light pass' colour and coordinates from the
// same vertices. A block after another with the same two states takes the same record.
bool Renderer::modelPair(const DrawState &ds, uint64_t h)
{
    if (batchRecs.size() + 2u > 4096u)
        return false;
    const uint64_t pairedHash = batchKey.stateHash ^ 0xC2B2AE3D27D4EB4Full;
    bool fresh = recFreshAt == modelPairAt; // the last range is this instance alone, its record no one else's
    if (batchRecs.empty())
    {
        batchRecs.push_back({batchState, batchKey.stateHash, batchVer});
        batchVer = kNoVersion;
        batchRanges.clear();
        batchRanges.emplace_back(0u, 0u);
        fresh = modelPairAt == 0u;
    }
    if (batchRanges.back().first != modelPairAt)
    {
        batchRanges.emplace_back(modelPairAt, batchRanges.back().second);
        fresh = false;
    }
    const uint32_t cur = batchRanges.back().second;
    fresh = fresh && cur + 1u == batchRecs.size();
    uint32_t idx = ~0u;
    for (size_t k = batchRecs.size(), back = 0; k-- > 0 && back < 8u; ++back)
        if (batchRecs[k].paired && batchRecs[k].hash == pairedHash && batchRecs[k].pairHash == h && batchRecs[k].version == batchRecs[cur].version)
        {
            idx = static_cast<uint32_t>(k);
            break;
        }
    if (idx != ~0u)
    {
        batchRanges.back().second = idx;
        if (fresh)
            batchRecs.pop_back();
    }
    else
    {
        // (The base pass' record stays as it is, also when it is this instance's alone: the next strip's base pass
        // finds it and joins without a record made and thrown away, and its light pass finds the pair's.)
        {
            BatchRec copy = batchRecs[cur];
            idx = static_cast<uint32_t>(batchRecs.size());
            batchRecs.push_back(std::move(copy));
            batchRanges.back().second = idx;
        }
        BatchRec &r = batchRecs[idx];
        r.paired = true;
        r.pair = ds;
        r.pairHash = h;
        r.hash = pairedHash;
    }
    // (A record taken from an earlier block: one of them with holes is enough for the test to stay.)
    batchRecs[idx].pairHoles = batchRecs[idx].pairHoles || !pairBasePassesFor(modelBaseAMin, true);
    batchKey.stateHash = pairedHash; // (a later instance in the base state starts a range of its own)
    ModelInst mi;
    std::memcpy(&mi, &batch[modelPairAt], sizeof(mi));
    mi.bits |= 0x1000000u | (static_cast<uint32_t>(modelSub->pass) << 28);
    std::memcpy(&batch[modelPairAt], &mi, sizeof(mi));
    modelPairAt = recFreshAt = ~0u;
    fastValid = false; // (the previous primitive's state only: the pair changed the batch's record, not how a state resolves)
    count("pairs: fused as a record");
    count("model pairs");
    return true;
}
} // namespace ps2x::pc_renderer
