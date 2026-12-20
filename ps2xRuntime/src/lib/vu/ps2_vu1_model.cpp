// [legendia] VU1Interpreter: the GPU model path on the VU1 side. A model program's block sent as a command instead of
// run (the mesh slots, the watch on VU1 data memory, a block skipped or run late, a model item). Moved out of ps2_vu1_core.cpp unchanged.
#include "ps2_vu1_internal.h"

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
void modelLog(bool kick)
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
