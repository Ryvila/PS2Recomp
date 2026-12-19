// [legendia] PS2Memory: what the VIF1 stage knows from before, so that it is not decoded again: the watch on VU1
// data memory and the meshes held back from it, the packet cache (a packet the game keeps in its memory, known by
// its address and version: ps2_memory.h VifPacket, VifKnown), the kept image packets (runtime/gs/gs_kept_packet.h)
// and a transfer's bytes without the packets left out. Moved out of ps2_memory.cpp unchanged.

#include <cfenv>
#include <chrono>
#include "runtime/ps2_memory.h"
#include "runtime/ps2_address.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_kept_packet.h"
#include "ps2_log.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "gs/pc/model/model_draw.h"
#include "gs/pc/model/model_item.h"

extern uint64_t g_legendiaVif1Kicks; // [legendia] ps2_model_items.cpp
#include <atomic>
#include <map>
#include <tuple>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <vector>
#include "ps2_memory_internal.h"

// [legendia] The GPU model path's watch (ps2_memory.h, setVu1Watch): qwords [first, first + n) of VU1 data memory
// (the address wraps at 0x400) are about to be written.
void PS2Memory::vu1WatchRange(uint32_t firstQword, uint32_t qwords)
{
    const uint32_t first = firstQword & 0x3FFu, end = first + qwords;
    auto hits = [&](uint32_t b0, uint32_t b1)
    {
        return (first < b1 && end > b0) || (end > 0x400u && end - 0x400u > b0);
    };
    // A block is 0x1FB qwords (its last, the normal matrix, at +0x1FA): the game's two buffers are 507 apart.
    if (qwords >= 0x400u || hits(m_vu1WatchTop, m_vu1WatchTop + 0x1FBu))
    {
        static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
        static uint32_t s_shown = 0;
        if (s_log && s_shown < 16u && ++s_shown)
            std::fprintf(stderr, "[pcmodel] write of qwords %u..%u while the block at %u was not run\n", first, end - 1u, m_vu1WatchTop);
        vu1WatchAll();
    }
    else if (m_vu1WatchLights && hits(1014u, 1021u) && m_vu1WatchCallback)
    {
        m_vu1WatchLights = false;
        m_vu1WatchCallback(true);
    }
}

std::atomic<uint64_t> g_legendiaVu1EeAccesses{0}; // PS2X_PC_MODEL_LOG prints it

void PS2Memory::vu1MemAccess()
{
    syncFeed(FeedSync::Vu1Mem); // VU1 memory belongs to the feed thread
    // What a model block that was not run would have left in VU1 memory can only be made up for while its block is
    // remembered (until the next program starts). The game's EE code is not seen touching VU1 memory at all; the
    // count is in the model path's log so that it shows if that ever changes.
    g_legendiaVu1EeAccesses.fetch_add(1u, std::memory_order_relaxed);
    vu1MeshNeeded(6);
    vu1WatchAll();
}

// [legendia] The VIF1 stage's packet cache (ps2_memory.h VifPacket). The registers a packet's result depends on:
// all of them but CODE and NUM (set by every command before they are read), and MASK / CYCLE when the packet sets
// them before it reads them.
static bool vifRegsMatch(const VIFRegisters &a, const VIFRegisters &b, bool mask, bool cycle)
{
    return a.stat == b.stat && a.fbrst == b.fbrst && a.err == b.err && a.mark == b.mark && a.mode == b.mode && a.itops == b.itops &&
           a.base == b.base && a.ofst == b.ofst && a.tops == b.tops && a.itop == b.itop && a.top == b.top &&
           std::memcmp(a.row, b.row, sizeof(a.row)) == 0 && std::memcmp(a.col, b.col, sizeof(a.col)) == 0 && (!mask || a.mask == b.mask) &&
           (!cycle || a.cycle == b.cycle);
}

// Step D, second part (ps2_memory.h): the held meshes are written into VU1 memory after all.
void PS2Memory::vu1MeshWriteOne(const VifPacket *p)
{
    const bool was = m_vu1MeshWriting;
    m_vu1MeshWriting = true; // (no watch, no guard: the writes are the ones left out earlier)
    applyVifOps(p->opsMesh.get(), p->opsMeshSize);
    m_vu1MeshWriting = was;
}

void PS2Memory::vu1MeshWrite(int why)
{
    for (MeshHold &h : m_vu1MeshHold)
    {
        for (uint32_t i = 0; i < h.n; ++i)
        {
            ++m_vu1MeshStats[why];
            vu1MeshWriteOne(h.p[i]);
        }
        m_vu1MeshHeldCount -= h.n;
        h.n = 0u;
    }
    if (const VifPacket *p = m_vu1MeshPending)
    {
        m_vu1MeshPending = nullptr;
        ++m_vu1MeshStats[why];
        vu1MeshWriteOne(p);
    }
}

void PS2Memory::vu1MeshKeep()
{
    const VifPacket *p = m_vu1MeshPending;
    if (!p)
        return;
    m_vu1MeshPending = nullptr;
    MeshHold *h = nullptr;
    for (MeshHold &c : m_vu1MeshHold)
        if (c.n != 0u && c.top == p->meshTop)
            h = &c;
    if (!h)
        for (MeshHold &c : m_vu1MeshHold)
            if (c.n == 0u && !h)
                h = &c;
    if (!h)
    {
        // (Two other blocks hold meshes: the game has two buffers. Written, so that nothing is lost.)
        ++m_vu1MeshStats[9];
        vu1MeshWriteOne(p);
        return;
    }
    h->top = p->meshTop;
    // The held ones this one covers (it writes every word they would have) go unwritten.
    uint32_t kept = 0;
    for (uint32_t i = 0; i < h->n; ++i)
    {
        const VifPacket *old = h->p[i];
        bool covered = true;
        for (uint32_t k = 0; k < 9u; ++k)
            covered = covered && (old->cover[k] & ~p->cover[k]) == 0u;
        if (covered)
            ++m_vu1MeshStats[1];
        else
            h->p[kept++] = old;
    }
    m_vu1MeshHeldCount -= h->n - kept;
    h->n = kept;
    if (h->n == 6u) // (full: the oldest is written; the later ones go on top of it when their turn comes)
    {
        ++m_vu1MeshStats[4];
        vu1MeshWriteOne(h->p[0]);
        for (uint32_t i = 1; i < 6u; ++i)
            h->p[i - 1u] = h->p[i];
        --h->n;
        --m_vu1MeshHeldCount;
    }
    h->p[h->n++] = p;
    ++m_vu1MeshHeldCount;
    ++m_vu1MeshStats[0];
}

// An unpack is about to write qwords first..last: a held mesh whose vertex area it touches is written first.
void PS2Memory::vu1MeshUnpackGuard(uint32_t first, uint32_t last)
{
    auto touchesTop = [&](uint32_t top)
    {
        const uint32_t a0 = top + kMeshAreaFirst, a1 = a0 + kMeshAreaQwords;
        return last >= 0x400u || (first < a1 && last >= a0);
    };
    auto touches = [&](const VifPacket *p) { return touchesTop(p->meshTop); };
    for (MeshHold &h : m_vu1MeshHold)
        if (h.n != 0u && touchesTop(h.top))
        {
            for (uint32_t i = 0; i < h.n; ++i)
            {
                ++m_vu1MeshStats[3];
                vu1MeshWriteOne(h.p[i]);
            }
            m_vu1MeshHeldCount -= h.n;
            h.n = 0u;
        }
    if (const VifPacket *p = m_vu1MeshPending; p && touches(p))
    {
        m_vu1MeshPending = nullptr;
        ++m_vu1MeshStats[3];
        vu1MeshWriteOne(p);
    }
}

// The cache is over its size: the packets not used for a while go (the models of a place the player has left), once
// stage B has run every item that names them. Its keys' "dead" marks go with them.
void PS2Memory::vifPacketSweep()
{
    static uint64_t s_last = 0;
    if (m_vifChain < s_last + 120u) // (not again at once when little could be freed)
        return;
    s_last = m_vifChain;
    std::fill(m_vifKnown.begin(), m_vifKnown.end(), VifKnown{}); // (they name packets; known again at their next use)
    const uint64_t run = m_vuRun.load(std::memory_order_acquire);
    // A packet whose mesh is still held back (its vertex data not yet written to VU1 memory, see vu1MeshKeep) stays:
    // the hold keeps a pointer to it, however long ago the packet itself was last drawn. (A battle loading after
    // five minutes of play swept such a packet and the guard then wrote from freed memory: the user's crash,
    // 2026-12-14_151048.)
    auto held = [&](const VifPacket *v)
    {
        if (v == m_vu1MeshPending)
            return true;
        for (const MeshHold &h : m_vu1MeshHold)
            for (uint32_t k = 0; k < h.n; ++k)
                if (h.p[k] == v)
                    return true;
        return false;
    };
    for (auto it = m_vifPackets.begin(); it != m_vifPackets.end();)
    {
        auto &vars = it->second.variants;
        for (size_t i = 0; i < vars.size();)
        {
            VifPacket *v = vars[i];
            if (v->usedChain + 600u < m_vifChain && v->usedSeq <= run && !held(v))
            {
                m_vifPacketBytes -= v->bytes;
                delete v;
                vars[i] = vars.back();
                vars.pop_back();
            }
            else
                ++i;
        }
        it = vars.empty() ? m_vifPackets.erase(it) : std::next(it);
    }
}

// The packet at `pos` (the start of a tag's data, at a VIF command): the cached one when its bytes and registers are
// the same; else decoding goes on as usual and the packet is learned when it ends (vifPacketLearned).
const PS2Memory::VifPacket *PS2Memory::vifPacketAt(const DmaBytes::Span &sp, const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    if (sp.len < 64u || sp.len > 65536u || (sp.len & 3u) != 0u || pos + sp.len > sizeBytes)
        return nullptr;
    VifPacketKey &key = m_vifPackets[(static_cast<uint64_t>(sp.ea) << 32) | sp.len];
    if (key.dead)
        return nullptr;
    const uint32_t extra = std::min<uint32_t>(4u, sizeBytes - pos - sp.len);
    for (const VifPacket *v : key.variants)
        if (v->extra == extra && v->align == (pos & 15u) && vifRegsMatch(v->before, vif1_regs, v->needMask, v->needCycle) && std::memcmp(data + pos, v->src.get(), sp.len + extra) == 0)
        {
            if (!v->usable)
                return nullptr;
            // PS2X_VIF_PACKET_VERIFY=1: the packet is decoded all the same and the result compared with the cached.
            static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
            if (s_verify)
            {
                m_vifLearn = VifLearn{};
                m_vifLearn.active = true;
                m_vifLearn.end = pos + sp.len;
                m_vifLearn.len = sp.len;
                m_vifLearn.opsAt = m_vifOps->size();
                m_vifLearn.gen = m_vifOpsGen;
                m_vifLearn.before = vif1_regs;
                m_vifLearn.verify = v;
                return nullptr;
            }
            ++m_vifPacketStats[0];
            m_vifPacketStats[3] += sp.len;
            const_cast<VifPacket *>(v)->usedSeq = m_vuPushed + 1u; // (the ops being made now are the next item pushed)
            const_cast<VifPacket *>(v)->usedChain = m_vifChain;
            vifKnownNote(sp, v);
            return v;
        }
    if (key.variants.size() >= 8u)
    {
        key.dead = true;
        return nullptr;
    }
    // (PS2X_VIF_PACKET_CAP_MB: another size, for testing the sweep.)
    static const size_t s_cap = std::getenv("PS2X_VIF_PACKET_CAP_MB") ? static_cast<size_t>(std::atoi(std::getenv("PS2X_VIF_PACKET_CAP_MB"))) << 20 : kVifPacketCap;
    if (m_vifPacketBytes > s_cap)
    {
        // (The sweep may drop this key: nothing is learned here this time.)
        vifPacketSweep();
        return nullptr;
    }
    m_vifLearn = VifLearn{};
    m_vifLearn.active = true;
    m_vifLearn.ea = sp.ea;
    m_vifLearn.version = sp.version;
    m_vifLearn.len = sp.len;
    m_vifLearn.end = pos + sp.len;
    m_vifLearn.extra = extra;
    m_vifLearn.align = pos & 15u;
    m_vifLearn.opsAt = m_vifOps->size();
    m_vifLearn.gen = m_vifOpsGen;
    m_vifLearn.before = vif1_regs;
    m_vifLearn.key = &key;
    return nullptr;
}

// Decoding has passed the end of the packet being learned (or the data's end): it is kept when it ended at a VIF
// command with only UNPACK ops and MSCAL / MSCNT made for it, in one piece of the ops buffer.
void PS2Memory::vifPacketLearned(const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    VifLearn l = m_vifLearn;
    m_vifLearn.active = false;
    if (const VifPacket *v = l.verify)
    {
        static uint64_t s_checked = 0, s_bad = 0;
        ++s_checked;
        VIFRegisters want = v->after;
        if (!v->setMask)
            want.mask = l.before.mask;
        if (!v->setCycle)
            want.cycle = l.before.cycle;
        const bool whole = pos == l.end && l.gen == m_vifOpsGen;
        const size_t size = whole ? m_vifOps->size() - l.opsAt : 0u;
        const bool opsSame = whole && size == v->opsSize && std::memcmp(m_vifOps->data() + l.opsAt, v->ops.get(), size) == 0;
        const bool regsSame = std::memcmp(&want, &vif1_regs, sizeof(want)) == 0;
        if ((!opsSame || !regsSame) && s_bad++ < 20u)
        {
            size_t d = 0;
            while (whole && d < size && d < v->opsSize && m_vifOps->data()[l.opsAt + d] == v->ops[d])
                ++d;
            std::fprintf(stderr, "[vif packet verify] MISMATCH ea=0x%x len=%u whole=%d ops %zu/%u first diff %zu regs %d\n", v->ea, v->len, whole, size, v->opsSize, d, regsSame);
            for (size_t at = 0u; whole && at < size && at < v->opsSize;)
            {
                VifOp op;
                std::memcpy(&op, v->ops.get() + at, sizeof(VifOp));
                const size_t body = op.type == kOpUnpack ? static_cast<size_t>(op.n) * 16u : 0u;
                if (d < at + sizeof(VifOp) + body)
                {
                    const size_t in = d - at;
                    std::fprintf(stderr, "    op type %u at %zu: a=0x%x keep=0x%x cl/wl=0x%x n=%u; byte %zu of the op (vector %zu, byte %zu): now %02x cached %02x\n", op.type, at, op.a, op.b,
                                 op.c, op.n, in, in >= sizeof(VifOp) ? (in - sizeof(VifOp)) / 16u : 0u, in >= sizeof(VifOp) ? (in - sizeof(VifOp)) % 16u : 0u,
                                 m_vifOps->data()[l.opsAt + d], v->ops[d]);
                    break;
                }
                at += sizeof(VifOp) + body;
            }
        }
        if ((s_checked % 200000u) == 0u)
            std::fprintf(stderr, "[vif packet verify] packets checked=%llu mismatches=%llu\n", (unsigned long long)s_checked, (unsigned long long)s_bad);
        return;
    }
    auto *pk = new VifPacket; // (kept for good: stage B reads it whenever an op names it)
    pk->ea = l.ea;
    pk->len = l.len;
    pk->extra = l.extra;
    pk->align = l.align;
    pk->before = l.before;
    pk->after = vif1_regs;
    pk->needMask = l.needMask;
    pk->needCycle = l.needCycle;
    pk->setMask = l.sawMask;
    pk->setCycle = l.sawCycle;
    const uint32_t start = l.end - l.len;
    pk->src.reset(new uint8_t[l.len + l.extra]);
    std::memcpy(pk->src.get(), data + start, l.len + l.extra);
    std::memcpy(&pk->extraWord, pk->src.get() + l.len, l.extra);
    bool ok = pos == l.end && l.gen == m_vifOpsGen && m_vifOps && m_vifOps->size() >= l.opsAt && m_vif1PendingPath2ImageQwc == 0u;
    if (ok)
    {
        const uint8_t *ops = m_vifOps->data() + l.opsAt;
        const size_t size = m_vifOps->size() - l.opsAt;
        size_t at = 0u;
        while (ok && at < size)
        {
            VifOp op;
            std::memcpy(&op, ops + at, sizeof(VifOp));
            at += sizeof(VifOp);
            if (op.type == kOpUnpack)
                at += static_cast<size_t>(op.n) * 16u;
            else if (op.type != kOpMscal && op.type != kOpMscnt)
                ok = false;
        }
        if (ok && at == size && size != 0u)
        {
            pk->ops.reset(new uint8_t[size]);
            std::memcpy(pk->ops.get(), ops, size);
            pk->opsSize = static_cast<uint32_t>(size);
            pk->usable = true;
            // A model block's mesh packet: the ops end with the one program start, on the block at the entry's TOPS,
            // and write every word of the vertex count and the vertices. Then the mesh is the packet's own.
            const uint32_t top = l.before.tops & 0x3FFu;
            std::unique_ptr<uint32_t[]> blk(new uint32_t[0x200u * 4u]());
            uint8_t written[0x200] = {};
            bool model = top + 0x200u <= 0x400u;
            for (at = 0u; model && at < size;)
            {
                VifOp op;
                std::memcpy(&op, ops + at, sizeof(VifOp));
                at += sizeof(VifOp);
                if (op.type != kOpUnpack)
                {
                    model = at == size && op.c == top; // (the start: the last op)
                    continue;
                }
                const uint8_t *vals = ops + at;
                at += static_cast<size_t>(op.n) * 16u;
                model = at < size;
                // (as applyVifOps writes them)
                const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
                uint32_t cyclePos = 0u, block = 0u;
                for (uint32_t i = 0; i < op.n; ++i)
                {
                    const uint32_t cp = cyclePos;
                    const uint32_t destVec = cl >= wl ? ((op.a + block * cl + cp) & 0x3FFu) : ((op.a + i) & 0x3FFu);
                    if (++cyclePos == wl)
                    {
                        cyclePos = 0u;
                        ++block;
                    }
                    if (destVec < top || destVec >= top + 0x200u)
                        continue;
                    const uint32_t keep = (op.b >> ((cp > 3u ? 3u : cp) * 4u)) & 0xFu, rel = destVec - top;
                    for (uint32_t w = 0; w < 4u; ++w)
                        if (((keep >> w) & 1u) == 0u)
                        {
                            std::memcpy(&blk[rel * 4u + w], vals + i * 16u + w * 4u, 4);
                            written[rel] |= static_cast<uint8_t>(1u << w);
                        }
                }
            }
            const uint32_t n = blk[0x15Cu * 4u] & 0xFFFFu;
            model = model && (written[0x15C] & 1u) != 0u && n >= 3u && n <= ps2x::model::kMaxVerts;
            // Each vertex's qwords 0-3 (position, normal, colour, coordinates) whole; its qwords 4 and 5 (the bone
            // weights and indices) whole for every vertex, or written for none: a mesh without bones (meshPlain).
            uint32_t boneWhole = 0u, boneNone = 0u;
            for (uint32_t k = 0; model && k < 6u * n; ++k)
            {
                const uint8_t wr = written[0x15Du + k];
                if (k % 6u < 4u)
                    model = wr == 0xFu;
                else
                {
                    boneWhole += wr == 0xFu ? 1u : 0u;
                    boneNone += wr == 0u ? 1u : 0u;
                }
            }
            model = model && (boneWhole == 2u * n || boneNone == 2u * n);
            if (model)
            {
                pk->meshPlain = boneNone == 2u * n; // (its words there are zero: blk)
                pk->mesh.reset(new uint32_t[n * ps2x::model::kVertexWords]);
                ps2x::model::meshWords(reinterpret_cast<const uint32_t (*)[4]>(blk.get()), n, pk->mesh.get());
                pk->meshHash = ps2x::model::meshHash(reinterpret_cast<const uint8_t *>(pk->mesh.get()), n * ps2x::model::kVertexWords * 4u);
                pk->meshTop = top;
                pk->meshN = n;
                // The two parts (ps2_memory.h): every unpack wholly inside or wholly outside the vertex area.
                const uint32_t a0 = top + kMeshAreaFirst, a1 = a0 + kMeshAreaQwords;
                std::vector<uint8_t> part[2] = {std::vector<uint8_t>(size), std::vector<uint8_t>(size)};
                size_t partSize[2] = {0u, 0u};
                bool split = true;
                for (at = 0u; split && at < size;)
                {
                    VifOp op;
                    std::memcpy(&op, ops + at, sizeof(VifOp));
                    size_t bytes = sizeof(VifOp);
                    int to = 0; // the rest
                    if (op.type == kOpUnpack)
                    {
                        bytes += static_cast<size_t>(op.n) * 16u;
                        const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
                        const uint32_t first = op.a, last = op.n == 0u ? op.a : (cl >= wl ? op.a + ((op.n - 1u) / wl) * cl + (op.n - 1u) % wl : op.a + op.n - 1u);
                        if (last >= 0x400u)
                            split = false;
                        else if (first >= a0 && last < a1)
                            to = 1;
                        else if (!(last < a0 || first >= a1))
                            split = false;
                        if (to == 1)
                        {
                            uint32_t cyclePos = 0u, block = 0u;
                            for (uint32_t i = 0; i < op.n; ++i)
                            {
                                const uint32_t cp = cyclePos;
                                const uint32_t rel = (cl >= wl ? op.a + block * cl + cp : op.a + i) - a0;
                                if (++cyclePos == wl)
                                {
                                    cyclePos = 0u;
                                    ++block;
                                }
                                const uint64_t wr = ~static_cast<uint64_t>((op.b >> ((cp > 3u ? 3u : cp) * 4u)) & 0xFu) & 0xFu;
                                pk->cover[rel >> 4] |= wr << ((rel & 15u) * 4u);
                            }
                        }
                    }
                    std::memcpy(part[to].data() + partSize[to], ops + at, bytes);
                    partSize[to] += bytes;
                    at += bytes;
                }
                if (split && partSize[1] != 0u)
                {
                    pk->opsHead.reset(new uint8_t[partSize[0]]);
                    std::memcpy(pk->opsHead.get(), part[0].data(), partSize[0]);
                    pk->opsHeadSize = static_cast<uint32_t>(partSize[0]);
                    pk->opsMesh.reset(new uint8_t[partSize[1]]);
                    std::memcpy(pk->opsMesh.get(), part[1].data(), partSize[1]);
                    pk->opsMeshSize = static_cast<uint32_t>(partSize[1]);
                    // (The two parts are all of it, and write different qwords: not kept a second time.)
                    static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
                    if (!s_verify)
                    {
                        pk->ops.reset();
                        pk->opsSize = 0u;
                    }
                }
            }
        }
    }
    pk->bytes = static_cast<uint32_t>(l.len + l.extra + sizeof(VifPacket) + pk->opsSize + pk->opsHeadSize + pk->opsMeshSize + pk->meshN * ps2x::model::kVertexWords * 4u);
    pk->usedChain = m_vifChain;
    m_vifPacketBytes += pk->bytes;
    ++m_vifPacketStats[pk->usable ? 1 : 2];
    l.key->variants.push_back(pk);
    if (l.version != 0u)
    {
        DmaBytes::Span sp{};
        sp.ea = l.ea;
        sp.len = l.len;
        sp.version = l.version;
        vifKnownNote(sp, pk);
    }
}

thread_local GsKeptPacket *t_gsKeptPacket = nullptr;

// The entry of this reference, or nullptr.
PS2Memory::VifKnown *PS2Memory::vifKnownAt(uint32_t ea, uint32_t len, uint64_t version)
{
    if (m_vifKnown.empty())
        return nullptr;
    const uint64_t h = ((static_cast<uint64_t>(ea) << 24) ^ len) * 0x9E3779B97F4A7C15ull;
    VifKnown *set = &m_vifKnown[static_cast<size_t>(h >> 51) * 2u]; // (13 bits: kVifKnownSets)
    for (uint32_t w = 0; w < 2u; ++w)
        if (set[w].ea == ea && set[w].len == len && set[w].version == version)
            return &set[w];
    return nullptr;
}

// The reference `sp` has turned out to be packet p.
void PS2Memory::vifKnownNote(const DmaBytes::Span &sp, const VifPacket *p)
{
    static const bool s_on = []()
    { const char *v = std::getenv("PS2X_MODEL_BY_REF"); return (!v || std::atoi(v) != 0) && !std::getenv("PS2X_VIF_PACKET_VERIFY") && !std::getenv("PS2X_VIF_VERIFY") && !std::getenv("PS2X_VIF_HASH_LOG"); }();
    if (!s_on || sp.version == 0u || !p->usable)
        return;
    if (VifKnown *k = vifKnownAt(sp.ea, sp.len, sp.version))
    {
        if (k->gif)
            return; // (the same bytes as a DIRECT's data)
        if (k->p[0] != p && k->p[1] != p)
            k->p[k->p[0] ? 1 : 0] = p;
        return;
    }
    vifKnownSlot(sp)->p[0] = p;
}

// The table's entry for the reference `sp`, taken anew (its packets still to be set).
PS2Memory::VifKnown *PS2Memory::vifKnownSlot(const DmaBytes::Span &sp)
{
    if (m_vifKnown.empty())
        m_vifKnown.resize(kVifKnownSets * 2u);
    const uint64_t h = ((static_cast<uint64_t>(sp.ea) << 24) ^ sp.len) * 0x9E3779B97F4A7C15ull;
    VifKnown *set = &m_vifKnown[static_cast<size_t>(h >> 51) * 2u];
    // (The same packet with older bytes first, then an empty one, then the one whose pages were copied longest ago.)
    VifKnown *to = nullptr;
    for (uint32_t w = 0; w < 2u; ++w)
        if (set[w].version != 0u && set[w].ea == sp.ea && set[w].len == sp.len)
            to = &set[w];
    if (!to)
        to = set[0].version <= set[1].version ? &set[0] : &set[1];
    const uint32_t misses = to->ea == sp.ea && to->len == sp.len ? to->misses : 0u;
    *to = VifKnown{};
    to->ea = sp.ea;
    to->len = sp.len;
    to->misses = misses;
    to->version = sp.version;
    return to;
}

// The kept image packet of a DIRECT's data `data`, all of the reference `sp`; nullptr: not one to keep.
GsKeptPacket *PS2Memory::gifKeptFor(const DmaBytes::Span &sp, const uint8_t *data)
{
    static const bool s_on = []()
    { const char *v = std::getenv("PS2X_TEX_BY_REF"); return (!v || std::atoi(v) != 0) && !std::getenv("PS2X_VIF_VERIFY") && !std::getenv("PS2X_VIF_HASH_LOG"); }();
    if (!s_on || sp.version == 0u || sp.len < 64u || (sp.len & 15u) != 0u)
        return nullptr;
    // One IMAGE tag whose data is all the rest (what the texture files' lists hold).
    uint64_t tag;
    std::memcpy(&tag, data, 8);
    if (((tag >> 58) & 3u) < 2u || (tag & 0x7FFFu) * 16u + 16u != sp.len)
        return nullptr;
    if (const VifKnown *k = vifKnownAt(sp.ea, sp.len, sp.version))
        return k->gif;
    GsKeptPacket *p = nullptr;
    std::vector<GsKeptPacket *> &vars = m_gifKept[(static_cast<uint64_t>(sp.ea) << 32) | sp.len];
    for (GsKeptPacket *v : vars)
        if (std::memcmp(v->data.get(), data, sp.len) == 0)
            p = v;
    if (!p)
    {
        if (vars.size() >= 8u) // (a texture the game draws into: not kept over and over)
            return nullptr;
        p = new GsKeptPacket;
        p->data.reset(new uint8_t[sp.len]);
        std::memcpy(p->data.get(), data, sp.len);
        p->size = sp.len;
        vars.push_back(p);
        m_gifKeptBytes += 2u * sp.len; // (its word changes are about as much again)
        ++m_gifKeptStats[2];
    }
    p->usedChain = m_vifChain;
    vifKnownSlot(sp)->gif = p;
    return p;
}

// A kept image packet as stage B's next op.
void PS2Memory::gifKeptEmit(GsKeptPacket *p, bool directHl)
{
    p->usedChain = m_vifChain;
    p->hold(); // (applyVifOps releases it)
    ++m_gifKeptStats[0];
    m_gifKeptStats[1] += p->size;
    VifOp op;
    op.type = kOpGif2Kept;
    op.flag = directHl ? 1u : 0u;
    op.n = p->size;
    op.ptr = reinterpret_cast<const uint8_t *>(p);
    emitVifOp(*m_vifOps, op);
}

// Over its share of memory (a transfer begins, nothing left out yet): the image packets not sent for a while and
// standing in no queue go.
void PS2Memory::gifKeptSweep()
{
    static const size_t s_cap = []()
    { const char *v = std::getenv("PS2X_TEX_KEPT_CAP_MB"); return static_cast<size_t>(v ? std::atol(v) : 96) << 20; }();
    static uint64_t s_last = 0;
    if (m_gifKeptBytes <= s_cap || m_vifChain < s_last + 120u)
        return;
    s_last = m_vifChain;
    std::fill(m_vifKnown.begin(), m_vifKnown.end(), VifKnown{}); // (known again at their next use)
    for (auto it = m_gifKept.begin(); it != m_gifKept.end();)
    {
        auto &vars = it->second;
        for (size_t i = 0; i < vars.size();)
        {
            GsKeptPacket *v = vars[i];
            if (v->usedChain + 600u < m_vifChain && v->uses.load(std::memory_order_acquire) == 0u)
            {
                m_gifKeptBytes -= 2u * v->size;
                delete v;
                vars[i] = vars.back();
                vars.pop_back();
            }
            else
                ++i;
        }
        it = vars.empty() ? m_gifKept.erase(it) : std::next(it);
    }
}

// The transfer's bytes in one piece for stage A to decode, without those of the packets it knows by their version
// (their spans become kSpanLeftOut). Sets m_vifSpans. A packet is left out only with bytes of the tags on both sides
// of it, so that its place in the copy is its own.
const uint8_t *PS2Memory::vifTransferBytes(const DmaBytes &d, DmaBytes &out, uint32_t &sizeBytes)
{
    const std::vector<DmaBytes::Ref> &refs = d.refs();
    const size_t n = d.spanCount();
    if (m_vifSpanBuf.size() < n)
        m_vifSpanBuf.resize(n + n / 2u);
    static const bool s_check = std::getenv("PS2X_MODEL_BY_REF_CHECK") != nullptr || std::getenv("PS2X_TEX_BY_REF_CHECK") != nullptr;
    uint32_t removed = 0u;
    gifKeptSweep();
    for (size_t i = 0; i < n; ++i)
    {
        DmaBytes::Span &t = m_vifSpanBuf[i];
        t = d.spans()[i];
        t.off -= removed;
        if (t.version == 0u)
            continue;
        const size_t r = static_cast<size_t>(t.ref);
        const size_t before = r == 0u ? 0u : refs[r - 1u].at, after = r + 1u < refs.size() ? refs[r + 1u].at : d.ownedSize();
        if (refs[r].at <= before || after < refs[r].at + 4u)
            continue;
        const VifKnown *k = vifKnownAt(t.ea, t.len, t.version);
        if (!k || k->misses > 4u)
            continue;
        if (s_check)
        {
            static uint64_t s_n = 0, s_bad = 0;
            if (std::memcmp(refs[r].src, k->gif ? k->gif->data.get() : k->p[0]->src.get(), t.len) != 0 && s_bad++ < 20u)
                std::fprintf(stderr, "[model by ref] MISMATCH ea=0x%x len=%u version=%llu\n", t.ea, t.len, (unsigned long long)t.version);
            if ((++s_n % 500000u) == 0u)
                std::fprintf(stderr, "[model by ref] checked=%llu mismatches=%llu\n", (unsigned long long)s_n, (unsigned long long)s_bad);
        }
        t.kind = DmaBytes::kSpanLeftOut;
        t.src = refs[r].src;
        // (its packets stay while this transfer is decoded: vifPacketSweep)
        for (const VifPacket *p : k->p)
            if (p)
                const_cast<VifPacket *>(p)->usedChain = m_vifChain;
        removed += t.len;
        if (k->gif)
            k->gif->usedChain = m_vifChain;
        m_vifLefts.push_back(VifLeft{static_cast<uint32_t>(i), {k->p[0], k->p[1]}, k->gif});
        ++m_vifLeftStats[0];
        m_vifLeftStats[1] += t.len;
    }
    out.clear();
    out.reserve(d.size() - removed);
    size_t own = 0u, left = 0u;
    for (size_t r = 0; r < refs.size(); ++r)
    {
        if (left < m_vifLefts.size() && d.spans()[m_vifLefts[left].span].ref == r)
        {
            ++left;
            continue;
        }
        if (refs[r].at > own)
            out.append(d.data() + own, refs[r].at - own);
        own = refs[r].at;
        out.append(refs[r].src, refs[r].len);
    }
    if (d.ownedSize() > own)
        out.append(d.data() + own, d.ownedSize() - own);
    sizeBytes = static_cast<uint32_t>(out.size());
    m_vifTransferLast = out.size();
    if (!m_vifLefts.empty())
        m_vifLeftOff = m_vifSpanBuf[m_vifLefts[0].span].off;
    return out.data();
}

void PS2Memory::vifEmitCached(const VifPacket *hit)
{
    // The next packet's address into the op before it: stage B fetches its lines while it works on this one.
    if (m_vifLastCached != ~size_t(0))
    {
        const uint64_t at = reinterpret_cast<uintptr_t>(hit);
        std::memcpy(const_cast<uint8_t *>(m_vifOps->data()) + m_vifLastCached + offsetof(VifOp, b), &at, 8);
    }
    m_vifLastCached = m_vifOps->size();
    VifOp op;
    op.type = kOpCached;
    op.ptr = reinterpret_cast<const uint8_t *>(hit);
    op.n = hit->opsMesh ? hit->opsHeadSize : 0u;
    uint8_t *head = emitVifOp(*m_vifOps, op, op.n);
    if (op.n != 0u)
        std::memcpy(head, hit->opsHead.get(), op.n);
    const uint32_t mask = vif1_regs.mask, cycle = vif1_regs.cycle;
    vif1_regs = hit->after;
    if (!hit->setMask)
        vif1_regs.mask = mask;
    if (!hit->setCycle)
        vif1_regs.cycle = cycle;
}

// Decoding has come, at a command, to a packet that was left out. True: its ops are made. False: its bytes are needed
// in the transfer (vifBringBack).
bool PS2Memory::vifLeftOut(const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    const VifLeft known = m_vifLefts[m_vifLeftAt];
    const size_t at = known.span;
    const DmaBytes::Span sp = m_vifSpanBuf[at];
    uint32_t word = 0u;
    const uint32_t extra = std::min<uint32_t>(4u, sizeBytes - pos);
    std::memcpy(&word, data + pos, extra);
    auto next = [&]()
    {
        m_vifSpanAt = at + 1u;
        ++m_vifLeftAt;
        m_vifLeftOff = m_vifLeftAt < m_vifLefts.size() ? m_vifSpanBuf[m_vifLefts[m_vifLeftAt].span].off : 0xFFFFFFFFu;
    };
    bool whole = false; // a packet of these bytes whose commands had the lengths they have now
    for (const VifPacket *v : known.p)
    {
        if (!v)
            continue;
        if (v->extra == extra && v->extraWord == word && v->align == (pos & 15u) && vifRegsMatch(v->before, vif1_regs, v->needMask, v->needCycle))
        {
            ++m_vifPacketStats[0];
            m_vifPacketStats[3] += sp.len;
            const_cast<VifPacket *>(v)->usedSeq = m_vuPushed + 1u;
            const_cast<VifPacket *>(v)->usedChain = m_vifChain;
            vifEmitCached(v);
            next();
            return true;
        }
        whole = whole || !v->needCycle || v->before.cycle == vif1_regs.cycle;
    }
    if (!whole)
        return false;
    // Known bytes in another state of the registers (the game's other buffer): this packet alone is decoded, or found
    // by its bytes, as it would be in its place in the transfer.
    ++m_vifLeftStats[2];
    const uint32_t pad = pos & 15u;
    if (m_vifOnePacket.size() < pad + sp.len + 4u)
        m_vifOnePacket.resize(pad + sp.len + 4u);
    std::memcpy(m_vifOnePacket.data() + pad, sp.src, sp.len);
    std::memcpy(m_vifOnePacket.data() + pad + sp.len, &word, 4);
    DmaBytes::Span one = sp;
    one.off = pad;
    one.kind = 0u;
    const DmaBytes::Span *const spans = m_vifSpans;
    const size_t count = m_vifSpanCount;
    const uint64_t chain = m_vifChain;
    m_vifSpans = &one;
    m_vifSpanCount = 1u;
    m_vifSpanAt = 0u;
    m_vifLeftOff = 0xFFFFFFFFu;
    const uint32_t itemOff = m_vifItemOff;
    m_vifItemOff = 0xFFFFFFFFu;
    m_vifLimit = pad + sp.len;
    m_vifStart = pad;
    processVIF1Data(m_vifOnePacket.data(), pad + sp.len + extra);
    m_vifItemOff = itemOff;
    m_vifLimit = 0xFFFFFFFFu;
    m_vifStart = 0u;
    m_vifSpans = spans;
    m_vifSpanCount = count;
    m_vifChain = chain;
    next();
    return true;
}

// The next packet left out goes back into the bytes being decoded (from where decoding stands).
void PS2Memory::vifBringBack(const uint8_t *&data, uint32_t &sizeBytes, uint32_t &pos)
{
    const size_t at = m_vifLefts[m_vifLeftAt].span;
    DmaBytes::Span &l = m_vifSpanBuf[at];
    if (VifKnown *k = vifKnownAt(l.ea, l.len, l.version); k && k->misses < 255u)
        k->misses = k->misses + 1u;
    ++m_vifLeftStats[3];
    const uint32_t base = std::min(pos, m_vifLearn.active ? m_vifLearn.end - m_vifLearn.len : pos) & ~15u;
    DmaBytes b = m_dmaBuffers.acquire(sizeBytes - base + l.len);
    b.append(data + base, l.off - base);
    b.append(l.src, l.len);
    b.append(data + l.off, sizeBytes - l.off);
    for (size_t i = m_vifSpanAt; i < m_vifSpanCount; ++i)
        m_vifSpanBuf[i].off = m_vifSpanBuf[i].off - base + (i > at ? l.len : 0u);
    l.kind = 0u;
    if (m_vifLearn.active)
        m_vifLearn.end -= base;
    pos -= base;
    sizeBytes = static_cast<uint32_t>(b.size());
    data = b.data();
    m_vifFlats->push_back(std::move(b)); // (the ops may point into it)
    ++m_vifLeftAt;
    m_vifLeftOff = m_vifLeftAt < m_vifLefts.size() ? m_vifSpanBuf[m_vifLefts[m_vifLeftAt].span].off : 0xFFFFFFFFu;
    if (m_vifItemOff != 0xFFFFFFFFu)
        m_vifItemOff = m_vifItemSpans[m_vifItemSpan].off;
}
