#include "../gs/pc/model/model_draw.h"
#include "../gs/pc/model/model_group.h"
#include "../gs/pc/model/model_item.h"
#include <atomic>
#include <unordered_map>
#include <vector>
#include "runtime/legendia/frame_interpolation.h"
#include <iostream>
#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "vu_host_float.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <ps2_log.h>


namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }
}

void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (reg == 0u || lanes == 0u)
        return;
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

std::shared_ptr<Vu1Compiled> legendiaMakeVu1Compiled(); // [legendia] ps2_vu1_compiled.cpp

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    m_compiled = legendiaMakeVu1Compiled(); // VU0 micro programs use the same traces
    reset();
}

namespace
{
    // [legendia] Reset the XGKICK transfer without clearing its 64 KB packet buffer: only bytes already copied in
    // the current transfer are ever read, so the old contents are never observed.
    template <typename Xgkick>
    void resetXgkickFields(Xgkick &x)
    {
        x.sourceAddress = 0;
        x.totalBytes = 0;
        x.copiedBytes = 0;
        x.currentTagEnd = 0;
        x.cycleCredit = 0;
        x.issueCycle = 0;
        x.active = false;
        x.currentTagEop = false;
        x.model = false;
    }
}

// [legendia] The GPU model path (gs/pc/model/model_draw.h). g_legendiaModelPath: the variants drawn that way (a bit
// per model::Variant; 0: off), set by the GS backend when the PC renderer runs with it. g_legendiaModelPoolGen: the
// renderer's mesh pool (a new pool: every slot is empty again).
std::atomic<uint32_t> g_legendiaModelPath{0};
std::atomic<uint32_t> g_legendiaModelPoolGen{0};
std::atomic<uint64_t> g_legendiaModelStats[8]; // sent, meshes defined, not built, meshes hashed from VU1 memory, kick elsewhere, no slot, program not run, late runs

namespace
{
    // The meshes the renderer's pool holds, by the hash of their words: a slot per mesh, given to a new mesh only
    // when it has not been drawn for kSlotIdleVblanks (the draws that read it are long done on the GPU by then).
    struct ModelSlots
    {
        struct Slot
        {
            uint64_t key = 0, used = 0;
            bool taken = false;
        };
        std::unordered_map<uint64_t, uint32_t> bySlotKey;
        std::vector<Slot> slots = std::vector<Slot>(ps2x::model::kMeshSlots);
        uint32_t hand = 0, gen = 0;

        // The slot of the mesh with this hash; define: the mesh is new to it. False: no slot is free.
        // last: the slot the caller remembers for the mesh (one look there instead of one in the map), kept up to date.
        bool assign(uint64_t h, uint64_t vblank, uint32_t &slot, bool &define, uint32_t *last)
        {
            const uint32_t g = g_legendiaModelPoolGen.load(std::memory_order_relaxed);
            if (g != gen)
            {
                gen = g;
                bySlotKey.clear();
                for (Slot &s : slots)
                    s.taken = false;
            }
            if (last && *last < ps2x::model::kMeshSlots && slots[*last].taken && slots[*last].key == h)
            {
                slot = *last;
                slots[slot].used = vblank;
                define = false;
                return true;
            }
            const auto it = bySlotKey.find(h);
            if (it != bySlotKey.end())
            {
                slot = it->second;
                slots[slot].used = vblank;
                define = false;
                if (last)
                    *last = slot;
                return true;
            }
            for (uint32_t tries = 0; tries < 64u; ++tries)
            {
                const uint32_t s = hand;
                hand = (hand + 1u) % ps2x::model::kMeshSlots;
                Slot &e = slots[s];
                if (e.taken && e.used + ps2x::model::kSlotIdleVblanks >= vblank)
                    continue;
                if (e.taken)
                    bySlotKey.erase(e.key);
                e.taken = true;
                e.key = h;
                e.used = vblank;
                bySlotKey.emplace(h, s);
                slot = s;
                define = true;
                if (last)
                    *last = s;
                return true;
            }
            return false;
        }
        // A slot given to a mesh whose command was never sent: empty again.
        void revoke(uint32_t s)
        {
            if (slots[s].taken)
            {
                bySlotKey.erase(slots[s].key);
                slots[s].taken = false;
            }
        }
    };
    ModelSlots &modelSlots()
    {
        static ModelSlots s;
        return s;
    }
}

// PS2X_PC_MODEL_LOG=1: what the model path took, per 600 vblanks (kick: a PATH1 transfer ended).
static void modelLog(bool kick)
{
    static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
    if (!s_log)
        return;
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    extern std::atomic<uint64_t> g_legendiaVu1EeAccesses;
    static uint64_t s_at = 0, s_kicks = 0;
    if (kick)
        ++s_kicks;
    const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
    if (vb / 600u == s_at / 600u)
        return;
    s_at = vb;
    std::fprintf(stderr, "[pcmodel] vb=%llu packets kicked=%llu as model=%llu meshes defined=%llu not built=%llu kick elsewhere=%llu no slot=%llu program not run=%llu late runs=%llu meshes hashed from VU1 memory=%llu EE accesses to VU1 memory=%llu\n",
                 (unsigned long long)vb, (unsigned long long)s_kicks, (unsigned long long)g_legendiaModelStats[0].exchange(0u),
                 (unsigned long long)g_legendiaModelStats[1].exchange(0u), (unsigned long long)g_legendiaModelStats[2].exchange(0u),
                 (unsigned long long)g_legendiaModelStats[4].exchange(0u), (unsigned long long)g_legendiaModelStats[5].exchange(0u),
                 (unsigned long long)g_legendiaModelStats[6].exchange(0u), (unsigned long long)g_legendiaModelStats[7].exchange(0u),
                 (unsigned long long)g_legendiaModelStats[3].exchange(0u),
                 (unsigned long long)g_legendiaVu1EeAccesses.exchange(0u));
    s_kicks = 0;
}

// [legendia] The GPU model path: the mesh slot into the command's header. False: no slot is free.
// mesh: the command was built without its mesh's words; these are they (with their hash), put in when the slot is new.
bool VU1Interpreter::modelSlot(uint8_t *cmd, const uint32_t *mesh, uint64_t meshHash, uint32_t *lastSlot)
{
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    ps2x::model::BlockHdr h;
    std::memcpy(&h, cmd, sizeof(h));
    uint32_t slot = 0;
    bool define = false;
    if (!mesh)
        g_legendiaModelStats[3].fetch_add(1u, std::memory_order_relaxed);
    if (!modelSlots().assign(mesh ? meshHash : ps2x::model::meshHash(cmd + h.meshAt, h.n * ps2x::model::kVertexWords * 4u),
                             g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed), slot, define, mesh ? lastSlot : nullptr))
    {
        if (mesh) // (the caller goes on with a whole command)
            std::memcpy(cmd + h.meshAt, mesh, h.n * ps2x::model::kVertexWords * 4u);
        return false;
    }
    if (mesh && define)
        std::memcpy(cmd + h.meshAt, mesh, h.n * ps2x::model::kVertexWords * 4u);
    h.slot = slot;
    h.define = define ? 1u : 0u;
    std::memcpy(cmd, &h, sizeof(h));
    return true;
}

// The command in its packet's place (the mesh's words only when the renderer's pool does not hold them). The packet
// is only there when the program ran; a GS dump keeps it beside the command.
void VU1Interpreter::modelSend(uint8_t *cmd, const uint8_t *packet, uint32_t packetBytes)
{
    ps2x::model::BlockHdr h;
    std::memcpy(&h, cmd, sizeof(h));
    m_activeMemory->submitGifModel(cmd, h.bytes + (h.define ? h.n * ps2x::model::kVertexWords * 4u : 0u), packet, packetBytes);
    g_legendiaModelStats[0].fetch_add(1u, std::memory_order_relaxed);
    if (h.define)
        g_legendiaModelStats[1].fetch_add(1u, std::memory_order_relaxed);
    if (!packet)
        modelLog(false);
}

// The command being held is not sent after all.
void VU1Interpreter::modelDrop()
{
    if (m_modelCmdBytes != 0u && m_modelSlotSet)
    {
        ps2x::model::BlockHdr h;
        std::memcpy(&h, m_modelCmd.data(), sizeof(h));
        if (h.define)
            modelSlots().revoke(h.slot);
    }
    m_modelCmdBytes = 0u;
    m_modelHeld = false;
    m_modelSlotSet = false;
}

// PS2Memory calls modelTouched before a write into the block these depend on.
void VU1Interpreter::modelWatch()
{
    if (!m_activeMemory)
        return;
    if (m_modelSkip.active)
        m_activeMemory->setVu1Watch(m_modelSkip.top, !m_modelSkip.lightsKept);
    else if (m_modelHeld)
        m_activeMemory->setVu1Watch(m_modelHeldTop, false); // (the program ran: the lights no longer matter)
    else
        m_activeMemory->clearVu1Watch();
}

void VU1Interpreter::modelTouched(bool lights)
{
    if (lights)
    {
        if (m_modelSkip.active && !m_modelSkip.lightsKept && m_activeVuData)
        {
            std::memcpy(m_modelSkip.lights, m_activeVuData + 1014u * 16u, sizeof(m_modelSkip.lights));
            m_modelSkip.lightsKept = true;
        }
        return;
    }
    if (m_modelSkip.active)
        modelLateRun(); // before the write: the program as it would have run
    else
        modelDrop(); // the program ran; its packet is kicked from VU memory as it will be then
    modelWatch();
}

// A program is about to start (MSCAL) or continue (MSCNT) at startPc.
// The microcode's entry points and what a run from each reads before writing it (scripts/vu1/vu1live.py on the
// image 7de5c0997848e37b): 0x0, 0x30 and 0x2070 read nothing; 0x78 reads the constants 0x0 and 0x30 load (the model
// program writes none of them) and vf4.w and vf5.w, which only pass through into lanes of the packet the GS does
// not read; 0x2048 reads vi7, the packet's address (set by modelSkipBlock). So after a block that was not run, a
// start at one of these sees nothing of what the program would have left in the registers. Anywhere else (the grid
// program at 0x2088, never seen running) the program is run late first.
void VU1Interpreter::modelBeforeProgram(uint32_t startPc)
{
    if (m_modelSkip.active)
    {
        const bool known = startPc == 0x0u || startPc == 0x30u || startPc == 0x78u || startPc == 0x2048u || startPc == 0x2070u;
        // PS2X_PC_MODEL_SKIP_TEST=<n> (debug): every n-th of these is run late as if the start were unknown.
        static const uint32_t s_test = std::getenv("PS2X_PC_MODEL_SKIP_TEST") ? static_cast<uint32_t>(std::atoi(std::getenv("PS2X_PC_MODEL_SKIP_TEST"))) : 0u;
        static uint32_t s_count = 0;
        if (!known || (s_test != 0u && ++s_count % s_test == 0u))
        {
            static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
            static uint32_t s_shown = 0;
            if (s_log && !known && s_shown < 16u && ++s_shown)
                std::fprintf(stderr, "[pcmodel] a program starts at 0x%x after a block that was not run\n", startPc);
            modelLateRun();
        }
        else if (startPc != 0x2048u)
        {
            // (A command still waiting here was for a kick that never came: on the PS2 its packet is not sent either.)
            modelDrop();
            m_modelSkip.active = false;
        }
    }
    if (!(m_modelHeld && startPc == 0x2048u))
        modelDrop();
    modelWatch();
}

// The model program is not run for this block: its command (m_modelCmd, just built from the block) says everything
// the renderer draws from it. What stays of the program is done here: its patch list into the packet (later blocks
// of this buffer start from that memory), the packet's address in vi7 for the continuation, and where it ends.
// The command goes out now if the program kicks itself (the word at +0x1F3.w), else at the continuation's kick.
// Not done: the program's other register results (see modelBeforeProgram) and the vertices it writes into the
// packet (nothing reads them: the kick is the command's).
bool VU1Interpreter::modelSkipBlock(uint8_t *vuData, uint32_t top, const uint32_t *mesh, uint64_t meshHash, uint32_t *lastSlot)
{
    if (m_unit != Unit::VU1 || !m_activeMemory || legendia_interp::target() == legendia_interp::Target::Shadow)
        return false;
    if (!modelSlot(m_modelCmd.data(), mesh, meshHash, lastSlot))
        return false;
    m_modelSlotSet = true;
    auto *mem = reinterpret_cast<uint32_t (*)[4]>(vuData);
    for (uint32_t i = top + 0x120u;; ++i) // (buildCommand checked the list: it ends inside the block, into the packet)
    {
        const uint32_t idx = mem[i][3] & 0xFFFFu;
        if (idx == 0x7FFFu)
            break;
        std::memcpy(mem[top + idx], mem[i], 16);
    }
    const bool kickNow = (mem[top + 0x1F3u][3] & 0xFFFFu) != 0u;
    m_state.vi[7] = static_cast<int32_t>(top + 0x38u);
    m_state.pc = kickNow ? 0x78u : 0x2048u;
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.branchPending = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
    m_viBranchBackupValid = false;
    m_modelSkip.active = true;
    m_modelSkip.kickSent = kickNow;
    m_modelSkip.top = top;
    m_modelSkip.itop = m_state.itop;
    m_modelSkip.lightsKept = false;
    if (kickNow)
    {
        modelSend(m_modelCmd.data(), nullptr, 0u);
        m_modelCmdBytes = 0u;
        m_modelSlotSet = false;
    }
    else
        m_modelHeld = true;
    modelWatch();
    g_legendiaModelStats[6].fetch_add(1u, std::memory_order_relaxed);
    return true;
}

// The program of the block that was not run, now: nothing ran and nothing wrote its block since, so it reads what
// it would have read and leaves what it would have left. Its packet: already sent as the command (the kick is
// dropped), or still to come, then as the packet from VU memory (the command is dropped).
void VU1Interpreter::modelLateRun()
{
    extern bool g_legendiaVu1SuppressKick;
    const ModelSkip d = m_modelSkip;
    m_modelSkip.active = false;
    modelDrop();
    if (!m_activeMemory || !m_activeVuData || !m_activeGs)
        return;
    const uint32_t pc = m_state.pc, top = m_state.top, itop = m_state.itop;
    const bool suppress = g_legendiaVu1SuppressKick;
    m_state.pc = 0x78u;
    m_state.top = d.top;
    m_state.itop = d.itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_timingNode = kNoTimingNode;
    m_pendingTimingFrom = kNoTimingNode;
    m_modelLate = true;
    if (d.kickSent)
        g_legendiaVu1SuppressKick = true;
    static constexpr uint32_t kBudget = 4u * 1024u * 1024u;
    uint8_t *code = m_activeMemory->getVU1Code();
    uint32_t lightsNow[7][4];
    if (d.lightsKept) // the lights as they were when the program would have run (it only reads them)
    {
        std::memcpy(lightsNow, m_activeVuData + 1014u * 16u, sizeof(lightsNow));
        std::memcpy(m_activeVuData + 1014u * 16u, d.lights, sizeof(lightsNow));
    }
    m_activeMemory->vu1MeshNeeded(2); // (step D: the block's mesh, if it was left out of VU1 memory)
    if (!(m_compiledEnabled && m_compiled && runCompiled(code, PS2_VU1_CODE_SIZE, m_activeVuData, m_activeVuDataSize, *m_activeGs, m_activeMemory, kBudget)))
        run(code, PS2_VU1_CODE_SIZE, m_activeVuData, m_activeVuDataSize, *m_activeGs, m_activeMemory, kBudget);
    if (d.lightsKept)
        std::memcpy(m_activeVuData + 1014u * 16u, lightsNow, sizeof(lightsNow));
    g_legendiaVu1SuppressKick = suppress;
    m_modelLate = false;
    m_state.pc = pc;
    m_state.top = top;
    m_state.itop = itop;
    g_legendiaModelStats[7].fetch_add(1u, std::memory_order_relaxed);
}

namespace
{
    // n words as the VU reads floats (ps2x::model::vuFloatWord), n a multiple of 4.
    inline void vuFloatWords(uint8_t *out, const uint8_t *in, uint32_t n)
    {
        const __m128i exponent = _mm_set1_epi32(0x7F800000), sign = _mm_set1_epi32(static_cast<int>(0x80000000u)), top = _mm_set1_epi32(0x7F7FFFFF);
        for (uint32_t i = 0; i < n; i += 4u)
        {
            const __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + i * 4u));
            const __m128i e = _mm_and_si128(w, exponent), s = _mm_and_si128(w, sign);
            __m128i v = _mm_blendv_epi8(w, _mm_or_si128(s, top), _mm_cmpeq_epi32(e, exponent));
            v = _mm_blendv_epi8(v, s, _mm_cmpeq_epi32(e, _mm_setzero_si128()));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i * 4u), v);
        }
    }
}

void VU1Interpreter::modelItem(bool strips, const uint8_t *data, uint32_t n, const uint8_t *vuData, PS2Memory *memory)
{
    namespace model = ps2x::model;
    constexpr uint32_t kRows = sizeof(model::BlockHdr);
    m_activeMemory = memory;
    if (!strips)
    {
        if (m_modelSkip.active || m_modelCmdBytes != 0u) // (a block of the game's own before this one)
        {
            m_activeVuData = const_cast<uint8_t *>(vuData);
            modelBeforeProgram(0x78u);
        }
        m_itemCmd.assign(data, data + n);
        uint8_t *const cmd = m_itemCmd.data();
        // The constants the game's setup programs left in VU1's registers, the lights in its memory.
        uint32_t row = model::kRowColMax;
        for (int r : {20, 22, 23, 18, 16, 15})
            vuFloatWords(cmd + kRows + 16u * row++, reinterpret_cast<const uint8_t *>(m_state.vf[r]), 4u);
        vuFloatWords(cmd + kRows + 16u * model::kRowLight, vuData + 1014u * 16u, 28u);
        const uint16_t vi1 = static_cast<uint16_t>(m_state.vi[1] & 0xFFFF);
        std::memcpy(cmd + offsetof(model::BlockHdr, vi1), &vi1, 2);
        return;
    }
    // The strips as groups (one, but for a new matrix table or very many strips).
    extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
    const uint64_t vblank = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
    constexpr uint32_t kMost = 256u;
    const uint32_t commandBytes = static_cast<uint32_t>(m_itemCmd.size());
    for (uint32_t i = 0; i < n;)
    {
        m_itemGroup.resize(sizeof(model::GroupHdr) + commandBytes + std::min(n - i, kMost) * sizeof(model::GroupStrip));
        m_itemMatrices.clear();
        m_itemMeshes.clear();
        model::GroupHdr g{};
        g.mark = model::kGroupMark;
        g.commandBytes = commandBytes;
        std::memcpy(m_itemGroup.data() + sizeof(g), m_itemCmd.data(), commandBytes);
        uint8_t *const out = m_itemGroup.data() + sizeof(g) + commandBytes;
        for (const uint32_t first = i; i < n && i - first < kMost; ++i)
        {
            model::ItemStrip s;
            std::memcpy(&s, data + i * sizeof(s), sizeof(s));
            if (s.count != 0u)
            {
                if (g.matrices == 0u)
                    g.matrixFirst = s.first;
                else if (s.first != g.matrixFirst + g.matrices)
                    break; // (a new table)
                const size_t at = m_itemMatrices.size();
                m_itemMatrices.resize(at + s.count * model::kMatrixBytes);
                vuFloatWords(m_itemMatrices.data() + at, s.matrices, s.count * model::kMatrixWords);
                g.matrices += s.count;
            }
            model::GroupStrip t{};
            bool define = false;
            if (!s.mesh)
                continue; // (only its matrices: a strip that is not drawn)
            if (!modelSlots().assign(s.mesh->hash, vblank, t.slot, define, &s.mesh->slot))
            {
                g_legendiaModelStats[5].fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            t.n = static_cast<uint8_t>(s.mesh->n);
            t.define = define ? 1u : 0u;
            t.bones = static_cast<uint8_t>(s.bones);
            std::memcpy(t.matrix, s.matrix, sizeof(t.matrix));
            if (define)
            {
                const uint8_t *const w = reinterpret_cast<const uint8_t *>(s.mesh->words);
                m_itemMeshes.insert(m_itemMeshes.end(), w, w + s.mesh->n * model::kVertexWords * 4u);
                g_legendiaModelStats[1].fetch_add(1u, std::memory_order_relaxed);
            }
            std::memcpy(out + g.strips * sizeof(t), &t, sizeof(t));
            ++g.strips;
        }
        m_itemGroup.resize(sizeof(g) + commandBytes + g.strips * sizeof(model::GroupStrip));
        m_itemGroup.insert(m_itemGroup.end(), m_itemMatrices.begin(), m_itemMatrices.end());
        m_itemGroup.insert(m_itemGroup.end(), m_itemMeshes.begin(), m_itemMeshes.end());
        g.bytes = static_cast<uint32_t>(m_itemGroup.size());
        std::memcpy(m_itemGroup.data(), &g, sizeof(g));
        memory->submitGifModel(m_itemGroup.data(), g.bytes, nullptr, 0u);
        g_legendiaModelStats[0].fetch_add(g.strips, std::memory_order_relaxed);
        modelLog(false);
    }
}

void VU1Interpreter::resetScheduler()
{
    m_flagPipeline = {};
    m_fdiv = {};
    m_commitHint = 0; // [legendia]
    m_efu = {};
    m_storePipeline = {};
    m_vfWritePipeline = {};
    m_viWritePipeline = {};
    m_accWritePipeline = {};
    m_flagValid = m_storeValid = m_vfValid = m_viValid = m_accValid = 0u; // [legendia]
    resetXgkickFields(m_xgkick); // [legendia] was m_xgkick = {} (a 64 KB clear per program)
    m_vfReady = {};
    m_vfReadyMax = {};
    m_timingNode = kNoTimingNode; // [legendia]
    m_pendingTimingFrom = kNoTimingNode;
    m_viReady = {};
    m_accReady = {};
    m_vfLatestWrite = {};
    m_viLatestWrite = {};
    m_accLatestWrite = {};
    m_nextWriteSequence = 0;
    m_efuResourceReady = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    m_commitHint = 0; // [legendia]
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        uint32_t bits = 0u;
        uint8_t flags = 0u, productFlags = 0u;
        bool productSum = false;
        if (calculateFmacPs2Result(component, bits, flags, productFlags, productSum))
        {
            std::memcpy(&result[component], &bits, sizeof(bits));
            laneFlags[component] = flags;
            continue;
        }

        uint32_t f = 0u;
        result[component] = normalizeResult(result[component], f);
        laneFlags[component] = static_cast<uint8_t>(f);
    }
}

// [legendia] FMAC arithmetic of one lane, bit-exact with the PS2 (ps2_softfloat.h): raw operand words (exponent 0
// is zero, exponent 255 an ordinary number), additions with the smaller operand cut below one guard bit, the
// Booth multiplier, truncation, overflow to +-0x7FFFFFFF and underflow to +-0 with their flags. The VU's
// MADDA/MSUBA overflow carry from a previous ACC overflow is not modelled (unknown on hardware): ACC is treated
// as for the EE FPU, which the hardware tests cover.
bool VU1Interpreter::calculateFmacPs2Result(uint32_t component, uint32_t &bits, uint8_t &flags,
                                            uint8_t &productFlags, bool &productSum) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const bool accForm = op >= 0x3Cu;
    const uint8_t code = accForm ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : op;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    enum Kind
    {
        Add,
        Sub,
        Madd,
        Msub,
        Mul,
        Cross
    };
    Kind kind;
    int t = 0; // 0..3: broadcast field, 4: Q, 5: I, 6: vector
    if (code <= 0x03u)
    {
        kind = Add;
        t = code & 3;
    }
    else if (code <= 0x07u)
    {
        kind = Sub;
        t = code & 3;
    }
    else if (code <= 0x0Bu)
    {
        kind = Madd;
        t = code & 3;
    }
    else if (code <= 0x0Fu)
    {
        kind = Msub;
        t = code & 3;
    }
    else if (code >= 0x18u && code <= 0x1Bu)
    {
        kind = Mul;
        t = code & 3;
    }
    else
    {
        switch (code)
        {
        case 0x1Cu: kind = Mul; t = 4; break;
        case 0x1Eu: kind = Mul; t = 5; break;
        case 0x20u: kind = Add; t = 4; break;
        case 0x21u: kind = Madd; t = 4; break;
        case 0x22u: kind = Add; t = 5; break;
        case 0x23u: kind = Madd; t = 5; break;
        case 0x24u: kind = Sub; t = 4; break;
        case 0x25u: kind = Msub; t = 4; break;
        case 0x26u: kind = Sub; t = 5; break;
        case 0x27u: kind = Msub; t = 5; break;
        case 0x28u: kind = Add; t = 6; break;
        case 0x29u: kind = Madd; t = 6; break;
        case 0x2Au: kind = Mul; t = 6; break;
        case 0x2Cu: kind = Sub; t = 6; break;
        case 0x2Du: kind = Msub; t = 6; break;
        case 0x2Eu: kind = Cross; t = 6; break; // OPMSUB (fd), OPMULA (ACC)
        default: return false;
        }
    }

    const auto word = [](float v)
    {
        uint32_t w;
        std::memcpy(&w, &v, sizeof(w));
        return w;
    };
    static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
    static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
    const uint32_t sw = word(m_state.vf[fs][kind == Cross ? crossLeft[component] : component]);
    uint32_t tw;
    if (t < 4)
        tw = word(m_state.vf[ft][t]);
    else if (t == 4)
        tw = word(m_state.q);
    else if (t == 5)
        tw = word(m_state.i);
    else
        tw = word(m_state.vf[ft][kind == Cross ? crossRight[component] : component]);
    const uint32_t accw = word(m_state.acc[component]);

    const bool opmsub = kind == Cross && !accForm;
    productSum = kind == Madd || kind == Msub || opmsub;
    // [legendia] vuhf::fmacLane: PC arithmetic (vu_host_float.h), or the exact model with PS2X_VU1_EXACT=1.
    int laneKind = 0;
    switch (kind)
    {
    case Add: laneKind = 0; break;
    case Sub: laneKind = 1; break;
    case Mul: laneKind = 2; break;
    case Madd: laneKind = 3; break;
    case Msub: laneKind = 4; break;
    case Cross: laneKind = opmsub ? 4 : 2; break;
    }
    uint8_t pf = 0u;
    bits = vuhf::fmacLane(laneKind, accw, sw, tw, flags, pf);
    if (kind == Cross && component == 3u)
    {
        bits = 0u; // OPMSUB/OPMULA leave an exact 0 in w (its product still feeds OPMSUB's sticky bits)
        flags = 1u;
    }
    productFlags = productSum ? static_cast<uint8_t>(pf & 0xFu) : 0u;
    return true;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    // Product-sum instructions report Z/S/U/O from the add/subtract result as current flags, while every product
    // condition accumulates into the corresponding sticky flag.
    uint32_t extraSticky = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        uint32_t bits = 0u;
        uint8_t flags = 0u, productFlags = 0u;
        bool productSum = false;
        if (calculateFmacPs2Result(component, bits, flags, productFlags, productSum) && productSum)
            extraSticky |= productFlags;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = nullptr;
    for (FlagPipelineEntry &candidate : m_flagPipeline)
    {
        if (!candidate.valid)
        {
            entry = &candidate;
            break;
        }
    }
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }

    *entry = {};
    entry->valid = true;
    m_flagValid |= 1u << static_cast<uint32_t>(entry - m_flagPipeline.data()); // [legendia]
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    m_commitHint = std::min(m_commitHint, entry->readyCycle); // [legendia]
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.status = static_cast<uint32_t>(immediate) & 0xFC0u;
            entry.writesSticky = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFEu);
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFFDu);
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFAu);
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    // [legendia] value is already the PS2 result (ps2sf::div/sqrt/rsqrt); exponent 255 is a number, kept as is.
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    m_commitHint = std::min(m_commitHint, m_fdiv.readyCycle); // [legendia]
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

void VU1Interpreter::queueStore(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    for (PendingStore &store : m_storePipeline)
    {
        if (!store.valid)
        {
            store.valid = true;
            m_storeValid |= 1u << static_cast<uint32_t>(&store - m_storePipeline.data()); // [legendia]
            store.readyCycle = m_cycle + 1u;
            m_commitHint = std::min(m_commitHint, store.readyCycle); // [legendia]
            store.address = address;
            store.laneMask = laneMask;
            std::copy(words, words + 4, store.words.begin());
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFCu);
}

void VU1Interpreter::queueVfWrite(uint8_t reg, uint8_t laneMask,
                                  const float value[4], uint32_t latency)
{
    if (reg == 0u || laneMask == 0u)
        return;
    for (PendingVfWrite &write : m_vfWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_vfValid |= 1u << static_cast<uint32_t>(&write - m_vfWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_vfLatestWrite[reg][component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF7u);
}

void VU1Interpreter::queueViWrite(uint8_t reg, int32_t value, uint32_t latency)
{
    if (reg == 0u)
        return;
    for (PendingViWrite &write : m_viWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_viValid |= 1u << static_cast<uint32_t>(&write - m_viWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.value = value;
            m_viLatestWrite[reg] = write.sequence;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF6u);
}

void VU1Interpreter::queueAccWrite(uint8_t laneMask, const float value[4], uint32_t latency)
{
    if (laneMask == 0u)
        return;
    for (PendingAccWrite &write : m_accWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_accValid |= 1u << static_cast<uint32_t>(&write - m_accWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_accLatestWrite[component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFF5u);
}

void VU1Interpreter::commitReadyPipelines()
{
    // [legendia] This runs every VU cycle. Nothing queued becomes ready before m_commitHint, and one pass both
    // commits what is ready and finds the next ready cycle (entries are only marked invalid; queue sites reset them).
    if (m_cycle < m_commitHint)
        return;
    uint64_t nextReady = UINT64_MAX;
    for (uint32_t bits = m_flagValid; bits != 0u; bits &= bits - 1u) // [legendia] valid entries only
    {
        FlagPipelineEntry &entry = m_flagPipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (entry.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, entry.readyCycle);
            continue;
        }

        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
        {
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        }
        if (entry.writesClip)
            m_state.clip = entry.clip;
        entry.valid = false;
        m_flagValid &= ~(1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()));
    }

    if (m_fdiv.valid)
    {
        if (m_fdiv.readyCycle <= m_cycle)
        {
            m_state.q = m_fdiv.value;
            const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
            m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
            m_fdiv = {};
        }
        else
            nextReady = std::min(nextReady, m_fdiv.readyCycle);
    }

    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
            continue;
        if (entry.readyCycle <= m_cycle)
        {
            m_state.p = entry.value;
            entry.valid = false;
        }
        else
            nextReady = std::min(nextReady, entry.readyCycle);
    }

    for (uint32_t bits = m_storeValid; bits != 0u; bits &= bits - 1u)
    {
        PendingStore &store = m_storePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (store.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, store.readyCycle);
            continue;
        }
        if (m_activeVuData && store.address + 16u <= m_activeVuDataSize)
        {
            uint32_t oldWords[4]{};
            std::memcpy(oldWords, m_activeVuData + store.address, sizeof(oldWords));
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((store.laneMask & laneForComponent(component)) != 0u)
                {
                    oldWords[component] = store.words[component];
                    vu1DepsWrite(store.address, static_cast<uint8_t>(1u << component));
                }
            }
            std::memcpy(m_activeVuData + store.address, oldWords, sizeof(oldWords));
        }
        store.valid = false;
        m_storeValid &= ~(1u << static_cast<uint32_t>(&store - m_storePipeline.data()));
    }

    for (uint32_t bits = m_vfValid; bits != 0u; bits &= bits - 1u)
    {
        PendingVfWrite &write = m_vfWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_vfLatestWrite[write.reg][component] == write.sequence)
            {
                m_state.vf[write.reg][component] = write.value[component];
            }
        }
        write.valid = false;
        m_vfValid &= ~(1u << static_cast<uint32_t>(&write - m_vfWritePipeline.data()));
    }

    for (uint32_t bits = m_viValid; bits != 0u; bits &= bits - 1u)
    {
        PendingViWrite &write = m_viWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        if (m_viLatestWrite[write.reg] == write.sequence)
            m_state.vi[write.reg] = static_cast<int16_t>(write.value);
        write.valid = false;
        m_viValid &= ~(1u << static_cast<uint32_t>(&write - m_viWritePipeline.data()));
    }

    for (uint32_t bits = m_accValid; bits != 0u; bits &= bits - 1u)
    {
        PendingAccWrite &write = m_accWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_accLatestWrite[component] == write.sequence)
            {
                m_state.acc[component] = write.value[component];
            }
        }
        write.valid = false;
        m_accValid &= ~(1u << static_cast<uint32_t>(&write - m_accWritePipeline.data()));
    }
    m_commitHint = nextReady;
}

void VU1Interpreter::progressXgkickCycles(uint32_t n)
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    // One credit per cycle and a qword per two credits: after the packet ends, the leftover credit is never read
    // (startXgkick sets it again), so n cycles at once copy what n single steps copy.
    // VU1 data memory is 16 kB: positions wrap with a mask.
    m_xgkick.cycleCredit += n;
    while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
    {
        // [legendia] Inside a GIFtag's data: every qword the credit pays for, up to the tag's end, in one copy (the
        // same bytes the qword-by-qword loop below copies, as VU memory does not change during this call).
        if (m_xgkick.currentTagEnd != 0u && m_xgkick.copiedBytes + 16u < m_xgkick.currentTagEnd)
        {
            uint32_t q = std::min(m_xgkick.cycleCredit / 2u, (m_xgkick.currentTagEnd - m_xgkick.copiedBytes) / 16u - 1u);
            q = std::min(q, (XgkickPipeline::kBufferSize - m_xgkick.copiedBytes) / 16u);
            uint32_t done = 0u;
            while (done < q)
            {
                const uint32_t src = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) & (m_activeVuDataSize - 1u);
                const uint32_t run = std::min(q - done, (m_activeVuDataSize - src) / 16u);
                if (run == 0u)
                    break; // a qword across the end of VU memory: the loop below copies it byte by byte
                vu1DepsRead(src, run * 16u);
                std::memcpy(m_xgkick.packet.data() + m_xgkick.copiedBytes, m_activeVuData + src, run * 16u);
                m_xgkick.copiedBytes += run * 16u;
                m_xgkick.cycleCredit -= run * 2u;
                done += run;
            }
            if (m_xgkick.cycleCredit < 2u)
                break;
        }
        m_xgkick.cycleCredit -= 2u;
        if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const uint32_t qwordOffset = m_xgkick.copiedBytes;
        const uint32_t sourceStart = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) & (m_activeVuDataSize - 1u);
        if (sourceStart + 16u <= m_activeVuDataSize) // [legendia] one 16-byte copy unless the qword wraps
        {
            vu1DepsRead(sourceStart, 16u);
            std::memcpy(m_xgkick.packet.data() + m_xgkick.copiedBytes, m_activeVuData + sourceStart, 16u);
        }
        else
        {
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) & (m_activeVuDataSize - 1u);
                vu1DepsRead(source & ~15u, 16u);
                m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
            }
        }
        m_xgkick.copiedBytes += 16u;

        if (m_xgkick.currentTagEnd == 0u)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u || format == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                reportReservedInstruction(false, 0xFFFFFFF8u);
                m_xgkick.active = false;
                return;
            }

            if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

uint32_t VU1Interpreter::finishXgkickNow()
{
    if (!m_xgkick.active)
        return 0u;
    if (!m_activeVuData || m_activeVuDataSize == 0u)
    {
        // progressXgkick does nothing here: the loop would never end. Keep the old behaviour (one step).
        return 1u;
    }
    // A qword (or a failed attempt that ends it) takes two credits; the loop's k-th step has credit c0 + k.
    const uint32_t c0 = m_xgkick.cycleCredit;
    constexpr uint32_t kHuge = 1u << 30;
    m_xgkick.cycleCredit = c0 + kHuge;
    progressXgkickCycles(0u);
    const uint32_t qwords = (c0 + kHuge - m_xgkick.cycleCredit) / 2u;
    m_xgkick.cycleCredit = 0u;
    if (m_xgkick.active)
        return 1u; // cannot happen: the packet ends within the buffer
    const uint32_t need = 2u * qwords;
    return need > c0 ? need - c0 : 1u;
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    {
        // [legendia] PS2X_VU1_TRACE: fold every XGKICK packet into a running hash (see ps2_runtime_setup.cpp).
        // Only PS2X_VU1_VERIFY and PS2X_VU1_TRACE read the hash; hashing every packet byte by byte cost ~3 % of
        // the EE thread in the 3D scenes.
        static const bool s_hashKicks = std::getenv("PS2X_VU1_VERIFY") != nullptr || std::getenv("PS2X_VU1_TRACE") != nullptr;
        if (s_hashKicks)
        {
            extern uint64_t g_legendiaVu1KickHash;
            uint64_t h = g_legendiaVu1KickHash ^ (0x9E3779B97F4A7C15ull * (m_xgkick.totalBytes + 1u));
            for (uint32_t i = 0; i < m_xgkick.totalBytes; ++i)
                h = (h ^ m_xgkick.packet[i]) * 1099511628211ull;
            g_legendiaVu1KickHash = h;
        }
        extern bool g_legendiaVu1SuppressKick;
        if (g_legendiaVu1SuppressKick)
        {
            m_xgkick.active = false; // lockstep candidate run: hashed, not sent to the GS
            return;
        }
    }
    // [legendia] Frame interpolation: the shadow VU1 (its own thread) sends straight to the GS frontend, which passes
    // shadow packets to the shadow GS only; the GIF arbiter belongs to the feed thread.
    bool asModel = false;
    if (m_xgkick.model && m_activeMemory && legendia_interp::target() != legendia_interp::Target::Shadow)
    {
        // [legendia] The GPU model path: the block's command in the packet's place.
        if (modelSlot(m_modelKick.data()))
        {
            modelSend(m_modelKick.data(), m_xgkick.packet.data(), m_xgkick.totalBytes);
            asModel = true;
        }
        else
            g_legendiaModelStats[5].fetch_add(1u, std::memory_order_relaxed);
    }
    modelLog(m_unit == Unit::VU1);
    if (asModel)
        ;
    else if (legendia_interp::target() == legendia_interp::Target::Shadow)
    {
        extern void legendiaShadowRawPacket(const uint8_t *data, uint32_t sizeBytes);
        legendiaShadowRawPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    }
    else if (m_activeMemory)
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.totalBytes);
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
    {
        // [legendia] debug: when PS2X_GIF_FINDZ flagged this packet, dump VU1 data memory, registers and code.
        extern int g_legendiaFindzHits;
        static int s_dumped = 0;
        if (g_legendiaFindzHits > s_dumped && s_dumped < 4 && m_activeVuData)
        {
            ++s_dumped;
            extern uint32_t g_legendiaVu1ProgStart;
            char name[64];
            std::snprintf(name, sizeof(name), "vu1hit_%d.bin", s_dumped);
            if (FILE *f = std::fopen(name, "wb"))
            {
                const uint32_t hdr[4] = {g_legendiaVu1ProgStart, m_state.pc, m_activeVuDataSize, static_cast<uint32_t>(sizeof(m_state))};
                std::fwrite(hdr, sizeof(hdr), 1, f);
                std::fwrite(&m_state, sizeof(m_state), 1, f);
                std::fwrite(m_activeVuData, m_activeVuDataSize, 1, f);
                if (m_cachedVuCode)
                    std::fwrite(m_cachedVuCode, 16384, 1, f);
                std::fclose(f);
            }
            std::fprintf(stderr, "[vu1:hit] dumped %s prog=0x%x pc=0x%x\n", name, g_legendiaVu1ProgStart, m_state.pc);
        }
    }
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    {
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        extern uint32_t g_legendiaVu1ProgStart;
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 XGKICK prog", g_legendiaVu1ProgStart); // [legendia] debug stats
    }
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    resetXgkickFields(m_xgkick); // [legendia] was m_xgkick = {}
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
    // [legendia] The GPU model path: the model program's kick of the block its command was built from.
    if (m_modelCmdBytes != 0u)
    {
        if (sourceAddress == m_modelCmdAddress && m_modelSkip.active && !m_modelSkip.kickSent)
        {
            // The block's program was not run (modelSkipBlock): there is no packet in VU memory to transfer. The
            // command goes out now, where the packet would have started.
            modelSend(m_modelCmd.data(), nullptr, 0u);
            m_modelSkip.kickSent = true;
            m_modelCmdBytes = 0u;
            m_modelHeld = false;
            m_modelSlotSet = false;
            m_xgkick.active = false;
            return;
        }
        if (sourceAddress == m_modelCmdAddress)
        {
            m_modelKick.swap(m_modelCmd);
            m_modelKickBytes = m_modelCmdBytes;
            m_xgkick.model = true;
            m_modelCmdBytes = 0u;
            m_modelHeld = false;
        }
        else
        {
            g_legendiaModelStats[4].fetch_add(1u, std::memory_order_relaxed);
            modelDrop();
        }
        modelWatch();
    }
}

void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    m_state.cycles = m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    commitReadyPipelines();
    progressXgkick();
}

void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
        advanceOneCycle();
}

bool VU1Interpreter::pipelinesPending() const
{
    if (m_fdiv.valid || m_xgkick.active)
        return true;
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            return true;
    return (m_flagValid | m_storeValid | m_vfValid | m_viValid | m_accValid) != 0u; // [legendia]
}

void VU1Interpreter::flushPipelines()
{
    while (pipelinesPending())
        advanceOneCycle();
}

uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    const InstructionUsage *usages[2] = {
        &decoded.upperUsage,
        &decoded.lowerUsage};
    for (const InstructionUsage *usage : usages)
    {
        if (!usage)
            continue;
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            if (m_vfReadyMax[access.reg] <= ready)
                continue; // [legendia] no lane of this register is pending past `ready`
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((access.lanes & laneForComponent(component)) != 0u)
                    ready = std::max(ready, m_vfReady[access.reg][component]);
            }
        }
        for (uint32_t bits = usage->viRead & 0xFFFEu; bits != 0u; bits &= bits - 1u) // [legendia] set bits only
        {
            const uint32_t reg = static_cast<uint32_t>(__builtin_ctz(bits));
            if (reg < m_viReady.size())
                ready = std::max(ready, m_viReady[reg]);
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((usage->accRead & laneForComponent(component)) != 0u)
                ready = std::max(ready, m_accReady[component]);
        }
    }

    if (decoded.lowerUsage.pipeline == PipelineFdiv && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitQ && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerUsage.pipeline == PipelineXgkick && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u &&
        decoded.suppressedLowerVf != lowerWrite.reg)
    {
        const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                     ? decoded.lowerUsage.vfLatency
                                     : decoded.lowerUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((lowerWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[lowerWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[lowerWrite.reg] = std::max(m_vfReadyMax[lowerWrite.reg], m_cycle + latency);
    }

    const VfAccess upperWrite = decoded.upperUsage.vfWrite;
    if (upperWrite.reg != 0u)
    {
        const uint32_t latency = decoded.upperUsage.vfLatency != 0u
                                     ? decoded.upperUsage.vfLatency
                                     : decoded.upperUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((upperWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[upperWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[upperWrite.reg] = std::max(m_vfReadyMax[upperWrite.reg], m_cycle + latency);
    }

    for (uint32_t reg = 1; reg < m_viReady.size(); ++reg)
    {
        if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            m_viReady[reg] = m_cycle + (decoded.lowerUsage.viLatency != 0u ? decoded.lowerUsage.viLatency : decoded.lowerUsage.latency);
    }
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((decoded.upperUsage.accWrite & laneForComponent(component)) != 0u)
            m_accReady[component] = m_cycle + kAccForwardLatency;
    }
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x77:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x77:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7C:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x79:
            usage.latency = 29u;
            break;
        case 0x7D:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    decoded.iBit = (decoded.upper & 0x80000000u) != 0u;
    decoded.eBit = (decoded.upper & 0x40000000u) != 0u;
    decoded.mBit = (decoded.upper & 0x20000000u) != 0u;
    decoded.dBit = (decoded.upper & 0x10000000u) != 0u;
    decoded.tBit = (decoded.upper & 0x08000000u) != 0u;
    decoded.upperUsage = decodeUpperUsage(decoded.upper);
    if (!decoded.iBit)
        decoded.lowerUsage = decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = decoded.upperUsage.vfWrite.reg;
    if (upperWriteReg != 0u && (vfReadLanes(decoded.lowerUsage, upperWriteReg) != 0u || decoded.lowerUsage.vfWrite.reg == upperWriteReg))
    {
        decoded.upperVfShadowReg = upperWriteReg;
        if (decoded.lowerUsage.vfWrite.reg == upperWriteReg)
            decoded.suppressedLowerVf = upperWriteReg;
    }
    return decoded;
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    for (uint32_t i = 0; i < pairCount; ++i)
        m_decodedCodeCache[i] = decodeInstructionPair(vuCode, i * 8u);

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    if ((pc & 7u) != 0u)
        return decodeInstructionPair(vuCode, pc);

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return decodeInstructionPair(vuCode, pc);

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return decodeInstructionPair(vuCode, pc);
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

uint32_t g_legendiaVu1ProgStart = 0u; // [legendia]
uint64_t g_legendiaVu1KickHash = 0u;  // [legendia] hash of XGKICK packets since the program started
bool g_legendiaVu1SuppressKick = false; // [legendia] PS2X_VU1_VERIFY candidate runs hash their packets only
// [legendia] With PS2X_VU1_DUMP, one byte per executed VU1 pair (written to coverage.txt as program entries arrive).
static uint8_t *g_legendiaVu1Coverage = nullptr;
Vu1DepsTracker *g_vu1Deps = nullptr; // [legendia] PS2X_VU1_DEPS (ps2_vu1_detail.h)

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    if (m_modelSkip.active || m_modelCmdBytes != 0u) // [legendia] the GPU model path
        modelBeforeProgram(startPC & microAddressMask());
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    if (m_unit == Unit::VU1) // [legendia] debug stats: which microprograms run and how many XGKICKs each issues
    {
        extern uint32_t g_legendiaVu1ProgStart;
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        g_legendiaVu1ProgStart = m_state.pc;
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 prog", m_state.pc);
        // PS2X_VU1_DUMP=<dir>: write each distinct micro memory image (code_<hash>.bin) and the start addresses
        // run from it (entries.txt: "<hash> <startpc> <count>" on exit-free append), for the VU1 recompiler.
        static const char *s_dumpDir = std::getenv("PS2X_VU1_DUMP");
        if (s_dumpDir && memory)
        {
            static uint64_t s_lastGeneration = UINT64_MAX;
            static uint64_t s_hash = 0u;
            static std::set<std::pair<uint64_t, uint32_t>> s_seen;
            const uint64_t generation = memory->getVU1CodeGeneration();
            if (generation != s_lastGeneration)
            {
                s_lastGeneration = generation;
                uint64_t h = 1469598103934665603ull; // FNV-1a over the whole micro memory
                for (uint32_t i = 0; i < codeSize; ++i)
                    h = (h ^ vuCode[i]) * 1099511628211ull;
                s_hash = h;
                char path[512];
                std::snprintf(path, sizeof(path), "%s/code_%016llx.bin", s_dumpDir, static_cast<unsigned long long>(h));
                if (FILE *probe = std::fopen(path, "rb"))
                    std::fclose(probe);
                else if (FILE *f = std::fopen(path, "wb"))
                {
                    std::fwrite(vuCode, 1, codeSize, f);
                    std::fclose(f);
                }
            }
            static uint8_t s_coverage[0x800] = {};
            static uint32_t s_starts = 0u;
            static uint32_t s_lastCount = 0u;
            g_legendiaVu1Coverage = s_coverage;
            if ((++s_starts & 0x3FFu) == 0u)
            {
                uint32_t count = 0u;
                for (uint8_t c : s_coverage)
                    count += c;
                if (count != s_lastCount)
                {
                    s_lastCount = count;
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/coverage_%016llx.txt", s_dumpDir, static_cast<unsigned long long>(s_hash));
                    if (FILE *f = std::fopen(path, "w"))
                    {
                        for (uint32_t i = 0; i < 0x800u; ++i)
                            if (s_coverage[i])
                                std::fprintf(f, "%04x\n", i * 8u);
                        std::fclose(f);
                    }
                }
            }
            if (s_seen.insert({s_hash, m_state.pc}).second)
            {
                char path[512];
                std::snprintf(path, sizeof(path), "%s/entries.txt", s_dumpDir);
                if (FILE *f = std::fopen(path, "a"))
                {
                    std::fprintf(f, "%016llx %04x\n", static_cast<unsigned long long>(s_hash), m_state.pc);
                    std::fclose(f);
                }
            }
        }
    }
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    // [legendia] Stage 2: precompiled traces when enabled (they hand over to run() where they cannot continue).
    if (m_compiledEnabled && m_compiled && !g_legendiaVu1Coverage &&
        runCompiled(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles))
        return;
    if (memory)
        memory->vu1MeshNeeded(2); // (step D: a mesh left out of VU1 memory is written before a program really runs)
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    if (m_modelSkip.active || m_modelCmdBytes != 0u) // [legendia] the GPU model path
        modelBeforeProgram(m_state.pc);
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_timingNode = kNoTimingNode; // [legendia] the timing state may be mid-program; look it up again
    m_pendingTimingFrom = kNoTimingNode;
    // [legendia] Stage 2: the traces also continue a program (they check that the pipeline is empty first).
    if (m_compiledEnabled && m_compiled && !g_legendiaVu1Coverage &&
        runCompiled(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles))
        return;
    if (memory)
        memory->vu1MeshNeeded(2); // (step D: a mesh left out of VU1 memory is written before a program really runs)
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

std::string VU1Interpreter::timingKey(uint32_t pc) const
{
    // [legendia] Everything calculatePairReadyCycle reads, relative to the current cycle (anything already ready
    // counts as 0), plus the pc. XGKICK is left out: its pairs always compute their stall.
    std::string key;
    key.reserve(4 + 32 * 4 + 16 + 4 + 8);
    auto rel = [this](uint64_t ready) -> char
    {
        const uint64_t d = ready > m_cycle ? ready - m_cycle : 0u;
        return static_cast<char>(d > 255u ? 255u : d);
    };
    key.append(reinterpret_cast<const char *>(&pc), sizeof(pc));
    for (uint32_t reg = 0; reg < 32u; ++reg)
        for (uint32_t c = 0; c < 4u; ++c)
            key.push_back(rel(m_vfReady[reg][c]));
    for (uint32_t reg = 0; reg < 16u; ++reg)
        key.push_back(rel(m_viReady[reg]));
    for (uint32_t c = 0; c < 4u; ++c)
        key.push_back(rel(m_accReady[c]));
    key.push_back(m_fdiv.valid ? static_cast<char>(1 + static_cast<unsigned char>(rel(m_fdiv.readyCycle))) : 0);
    key.push_back(rel(m_efuResourceReady));
    for (const ScalarPipelineEntry &entry : m_efu)
        key.push_back(entry.valid ? static_cast<char>(1 + static_cast<unsigned char>(rel(entry.readyCycle))) : 0);
    return key;
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const int previousRoundingMode = std::fegetround();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    const uint64_t budgetEnd = m_cycle + maxCycles;
    bool programEnded = false;
    while (m_cycle < budgetEnd && !m_stopRequested)
    {
        commitReadyPipelines();
        if (m_state.pc + 8u > codeSize)
            break;

        const DecodedInstructionPair decoded = getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
        if (Vu1DepsTracker *t = g_vu1Deps) // [legendia] PS2X_VU1_DEPS
        {
            for (const InstructionUsage *u : {&decoded.upperUsage, &decoded.lowerUsage})
            {
                for (uint32_t r = 0; r < u->vfReadCount; ++r)
                    if (u->vfRead[r].reg != 0u)
                        t->vfRbw[u->vfRead[r].reg] |= static_cast<uint8_t>(u->vfRead[r].lanes & ~t->vfW[u->vfRead[r].reg]);
                t->viRbw |= static_cast<uint16_t>(u->viRead & ~t->viW & ~1u);
                t->accRbw |= static_cast<uint8_t>(u->accRead & ~t->accW);
                if (u->readsClip && !t->clipW)
                    t->clipRbw = true;
            }
            for (const InstructionUsage *u : {&decoded.upperUsage, &decoded.lowerUsage})
            {
                if (u->vfWrite.reg != 0u)
                    t->vfW[u->vfWrite.reg] |= u->vfWrite.lanes;
                t->viW |= u->viWrite;
                t->accW |= u->accWrite;
                if (u->writesClip)
                    t->clipW = true;
                if (u->pipeline == PipelineXgkick)
                    ++t->kicks;
            }
        }
        if (g_legendiaVu1Coverage && m_unit == Unit::VU1 && m_state.pc < 0x4000u) // [legendia] PS2X_VU1_DUMP coverage
            g_legendiaVu1Coverage[m_state.pc / 8u] = 1u;
        if (decoded.upperUsage.reserved || decoded.lowerUsage.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            break;
        }

        // [legendia] Timing graph: replay the recorded stall along a known path; otherwise look the (pc, timing
        // state) node up, recording its stall the first time. XGKICK pairs wait on a data-dependent transfer.
        const bool dynamicStall = !m_timingMemo || decoded.lowerUsage.pipeline == PipelineXgkick;
        uint64_t readyCycle;
        if (dynamicStall)
        {
            readyCycle = calculatePairReadyCycle(decoded);
            m_timingNode = kNoTimingNode;
            m_pendingTimingFrom = kNoTimingNode;
        }
        else
        {
            TimingGraph &graph = *m_timingGraph;
            const uint64_t generation = memory ? memory->getVU1CodeGeneration() : 0u;
            if (graph.codeGeneration != generation)
            {
                graph.codeGeneration = generation;
                graph.nodes.clear();
                graph.byKey.clear();
                m_timingNode = kNoTimingNode;
            }
            if (m_timingNode == kNoTimingNode)
            {
                const std::string key = timingKey(m_state.pc);
                auto it = graph.byKey.find(key);
                if (it == graph.byKey.end())
                {
                    TimingNode node;
                    node.pc = m_state.pc;
                    node.stall = static_cast<uint32_t>(calculatePairReadyCycle(decoded) - m_cycle);
                    it = graph.byKey.emplace(key, static_cast<uint32_t>(graph.nodes.size())).first;
                    graph.nodes.push_back(node);
                }
                m_timingNode = it->second;
                if (m_pendingTimingFrom != kNoTimingNode)
                {
                    TimingNode &from = graph.nodes[m_pendingTimingFrom];
                    for (uint32_t k = 0; k < 2u; ++k)
                        if (from.nextPc[k] == UINT32_MAX)
                        {
                            from.nextPc[k] = m_state.pc;
                            from.nextNode[k] = m_timingNode;
                            break;
                        }
                    m_pendingTimingFrom = kNoTimingNode;
                }
            }
            readyCycle = m_cycle + graph.nodes[m_timingNode].stall;
        }
        while (readyCycle > m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                advanceTo(budgetEnd);
                break;
            }
            advanceTo(readyCycle);
            if (dynamicStall)
                readyCycle = calculatePairReadyCycle(decoded);
        }
        if (m_cycle >= budgetEnd)
            break;

        uint8_t writtenVi = 0u;
        int32_t oldVi = 0;
        for (uint32_t reg = 1; reg < 16u; ++reg)
        {
            if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            {
                writtenVi = static_cast<uint8_t>(reg);
                oldVi = m_state.vi[reg];
                break;
            }
        }

        const VfAccess upperWrite = decoded.upperUsage.vfWrite;
        const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
        const bool hasUpperWrite = upperWrite.reg != 0u;
        const bool hasLowerWrite = lowerWrite.reg != 0u && decoded.suppressedLowerVf != lowerWrite.reg;
        const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lowerWrite.reg != upperWrite.reg);
        float oldUpperVf[4]{};
        float newUpperVf[4]{};
        float oldLowerVf[4]{};
        float newLowerVf[4]{};
        float oldAcc[4]{};
        float newAcc[4]{};
        if (hasUpperWrite)
            std::memcpy(oldUpperVf, m_state.vf[upperWrite.reg], sizeof(oldUpperVf));
        if (hasDistinctLowerWrite)
            std::memcpy(oldLowerVf, m_state.vf[lowerWrite.reg], sizeof(oldLowerVf));
        if (decoded.upperUsage.accWrite != 0u)
            std::memcpy(oldAcc, m_state.acc, sizeof(oldAcc));

        if (decoded.iBit)
        {
            execUpper(decoded.upper);
            float immediate = 0.0f;
            std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
            m_state.i = immediate; // [legendia] I holds the raw word (FMAC reads raw words)
        }
        else if (decoded.upperVfShadowReg != 0u)
        {
            float oldVf[4]{};
            float upperVf[4]{};
            std::memcpy(oldVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(oldVf));
            execUpper(decoded.upper);
            std::memcpy(upperVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(upperVf));
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        oldVf,
                        sizeof(oldVf));
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        upperVf,
                        sizeof(upperVf));
        }
        else
        {
            execUpper(decoded.upper);
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
        }

        m_viBranchBackupValid = false;

        if (hasUpperWrite)
        {
            std::memcpy(newUpperVf, m_state.vf[upperWrite.reg], sizeof(newUpperVf));
            std::memcpy(m_state.vf[upperWrite.reg], oldUpperVf, sizeof(oldUpperVf));
            const uint32_t latency =
                decoded.upperUsage.vfLatency != 0u
                    ? decoded.upperUsage.vfLatency
                    : decoded.upperUsage.latency;
            queueVfWrite(upperWrite.reg, upperWrite.lanes, newUpperVf, latency);
        }
        if (hasDistinctLowerWrite)
        {
            std::memcpy(newLowerVf, m_state.vf[lowerWrite.reg], sizeof(newLowerVf));
            std::memcpy(m_state.vf[lowerWrite.reg], oldLowerVf, sizeof(oldLowerVf));
            const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                         ? decoded.lowerUsage.vfLatency
                                         : decoded.lowerUsage.latency;
            queueVfWrite(lowerWrite.reg, lowerWrite.lanes, newLowerVf, latency);
        }
        if (decoded.upperUsage.accWrite != 0u)
        {
            std::memcpy(newAcc, m_state.acc, sizeof(newAcc));
            std::memcpy(m_state.acc, oldAcc, sizeof(oldAcc));
            // ACC is forwarded to the next upper instruction. Its arithmetic
            // flags still use the normal four-cycle FMAC timeline.
            queueAccWrite(decoded.upperUsage.accWrite, newAcc,
                          kAccForwardLatency);
        }
        if (writtenVi != 0u)
        {
            const int32_t newVi = m_state.vi[writtenVi];
            m_state.vi[writtenVi] = oldVi;
            const uint32_t latency =
                decoded.lowerUsage.viLatency != 0u
                    ? decoded.lowerUsage.viLatency
                    : decoded.lowerUsage.latency;
            queueViWrite(writtenVi, newVi, latency);
        }

        markPairWrites(decoded);
        if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
            recordViWriteForBranch(writtenVi, oldVi);

        m_state.vf[0][0] = 0.0f;
        m_state.vf[0][1] = 0.0f;
        m_state.vf[0][2] = 0.0f;
        m_state.vf[0][3] = 1.0f;
        m_state.vi[0] = 0;

        uint32_t nextPc = m_state.pc + 8u;
        if (nextPc >= codeSize)
            nextPc = 0u;
        m_state.pc = nextPc;

        if (m_state.branchPending)
        {
            if (m_state.branchDelay == 0u)
            {
                m_state.pc = m_state.branchTarget & microAddressMask();
                m_state.branchPending = false;
            }
            else
            {
                --m_state.branchDelay;
            }
        }
        if (m_timingNode != kNoTimingNode)
        {
            // [legendia] Follow (or record) the edge to the next pair's node. The pair's issue cycle advances by one
            // (advanceOneCycle below), which the successor's state already accounts for when it is recorded.
            m_pendingTimingFrom = m_timingNode;
            m_timingNode = kNoTimingNode;
            TimingNode &node = m_timingGraph->nodes[m_pendingTimingFrom];
            for (uint32_t k = 0; k < 2u; ++k)
                if (node.nextPc[k] == m_state.pc)
                {
                    m_timingNode = node.nextNode[k];
                    m_pendingTimingFrom = kNoTimingNode;
                    break;
                }
        }

        const bool dHalt = decoded.dBit && m_state.dBitEnabled;
        const bool tHalt = decoded.tBit && m_state.tBitEnabled;
        const bool haltBit = dHalt || tHalt;
        const bool haltBranch = haltBit && decoded.lowerUsage.pipeline == PipelineBranch;

        if (m_state.haltAfterDelaySlot)
        {
            m_state.stoppedByD = m_pendingHaltD;
            m_state.stoppedByT = m_pendingHaltT;
            programEnded = true;
        }
        else if (m_state.ebit)
            programEnded = true;
        else if (haltBit && !haltBranch)
        {
            m_state.stoppedByD = dHalt;
            m_state.stoppedByT = tHalt;
            programEnded = true;
        }
        else if (decoded.eBit)
            m_state.ebit = true;
        else if (haltBranch)
        {
            m_state.haltAfterDelaySlot = true;
            m_pendingHaltD = dHalt;
            m_pendingHaltT = tHalt;
        }

        advanceOneCycle();
        if (programEnded)
            break;
    }

    if (!programEnded && m_unit == Unit::VU0 && m_cycle >= budgetEnd)
    {
        static int s_vu0BudgetLog = 0; // [legendia]
        if (s_vu0BudgetLog++ < 20)
            std::cerr << "[vu0] cycle budget exhausted pc=0x" << std::hex << m_state.pc << std::dec << std::endl;
    }
    if (!programEnded && m_unit == Unit::VU1 && m_cycle >= budgetEnd)
    {
        // [legendia] debug stats: a microprogram ran out of its cycle budget and was cut off.
        extern uint32_t g_legendiaVu1ProgStart;
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 budget hit prog", g_legendiaVu1ProgStart);
        static int s_budgetLog = 0;
        if (s_budgetLog++ < 20)
            std::cerr << "[vu1] cycle budget exhausted prog=0x" << std::hex << g_legendiaVu1ProgStart << " pc=0x" << m_state.pc << std::dec << std::endl;
    }
    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);
}
