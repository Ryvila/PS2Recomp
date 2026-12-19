// [legendia] PS2Memory: the threads after the EE. The feed thread takes a frame's GIF and VIF1 transfers as jobs in
// order; the VIF1 stage decodes a transfer into ops (stage A) and the VU1 thread applies them: unpacks into VU1
// memory, runs the programs, sends the packets (stage B). Moved out of ps2_memory.cpp unchanged.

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

// ---------------------------------------------------------------------------------------------------------------------
// [legendia] Feed thread (PS2X_VU1_THREAD=1). See the declaration in ps2_memory.h.

void PS2Memory::startFeedThread()
{
    if (m_feedEnabled)
        return;
    m_feedStop = false;
    m_feedEnabled = true;
    {
        const char *v = std::getenv("PS2X_VIF_STAGE");
        m_vifStageEnabled = !(v && v[0] == '0');
    }
    if (m_vifStageEnabled)
    {
        m_vuStop = false;
        m_vuThread = std::thread([this]
                                 { vuThreadMain(); });
        m_vuThreadId = m_vuThread.get_id();
    }
    m_feedThread = std::thread([this]
                               { feedThreadMain(); });
    m_feedThreadId = m_feedThread.get_id();
}

void PS2Memory::stopFeedThread()
{
    if (!m_feedEnabled)
        return;
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedStop = true;
    }
    m_feedWake.notify_all();
    if (m_feedThread.joinable())
        m_feedThread.join();
    if (m_vifStageEnabled)
    {
        {
            std::lock_guard<std::mutex> lock(m_vuMutex);
            m_vuStop = true;
        }
        m_vuWake.notify_all();
        if (m_vuThread.joinable())
            m_vuThread.join();
    }
    m_feedEnabled = false;
}

// [legendia] Frame interpolation: a VIF1 chain starts, so the shadow VU1 data memory takes the real one (the shadow
// VU1 copies the real VU1 at its next program). Divergence from blocks blended earlier never outlives a frame.
void PS2Memory::vif1ChainStartShadow()
{
    if (!m_vu1DataShadow || !legendia_shadow::active())
        return;
    legendia_shadow::chainStart(m_vu1Data);
    m_shadowResync.store(true, std::memory_order_release);
}

PS2Memory::DmaBytes PS2Memory::DmaBufferPool::acquire(size_t capacity)
{
    DmaBytes buf;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        // The smallest buffer that holds it, else the largest (it grows once and comes back bigger).
        size_t pick = m_free.size();
        for (size_t i = 0; i < m_free.size(); ++i)
        {
            const size_t c = m_free[i].capacity();
            if (pick == m_free.size())
                pick = i;
            else
            {
                const size_t pc = m_free[pick].capacity();
                const bool fits = c >= capacity, pickFits = pc >= capacity;
                if ((fits && (!pickFits || c < pc)) || (!fits && !pickFits && c > pc))
                    pick = i;
            }
        }
        if (pick != m_free.size())
        {
            buf = std::move(m_free[pick]);
            m_free[pick] = std::move(m_free.back());
            m_free.pop_back();
        }
    }
    buf.clear();
    buf.reserve(capacity);
    return buf;
}

void PS2Memory::DmaBufferPool::release(DmaBytes &&buf)
{
    // Enough for the chains and copies in flight in the feed queue; beyond that a buffer is freed.
    // Small ones (single FIFO qwords, short packets) are cheap to allocate and would only crowd the pool.
    constexpr size_t kMaxFree = 64u;
    constexpr size_t kMinPooled = 4096u;
    if (buf.capacity() < kMinPooled)
        return;
    DmaBytes drop;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_free.size() < kMaxFree)
        {
            m_free.push_back(std::move(buf));
            return;
        }
        drop = std::move(buf);
    }
}

void PS2Memory::enqueueFeedJob(FeedJob &&job)
{
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedQueue.push_back(std::move(job));
        m_feedQueued.fetch_add(1, std::memory_order_relaxed);
    }
    m_feedSyncJobs.fetch_add(1, std::memory_order_relaxed);
    m_feedWake.notify_one();
}

void PS2Memory::runFeedJob(FeedJob &job)
{
    m_feedJobFbrst = job.fbrst;
    for (const FeedSegment &seg : job.segments)
    {
        if (seg.kind == 0u)
            submitGifPacket(GifPathId::Path3, seg.data.data(), static_cast<uint32_t>(seg.data.size()), false);
        else
        {
            if (seg.chainStart)
                vif1ChainStartShadow();
            m_vif1ShadowPatches = seg.shadowPatches.empty() ? nullptr : &seg.shadowPatches;
            static thread_local DmaBytes s_flat; // (the feed thread's: a chain with references put together)
            m_vifItemSpans = seg.data.modelItems() == 0u ? nullptr : seg.data.spans();
            m_vifItemSpanCount = seg.data.spanCount();
            vifNextItem(0u);
            processVIF1Data(seg.data.flat(s_flat), static_cast<uint32_t>(seg.data.size()));
            m_vifItemSpans = nullptr;
            m_vifItemOff = 0xFFFFFFFFu;
            dmaMirrorDone(seg.data);
            m_vif1ShadowPatches = nullptr;
            if (seg.shadowId && legendia_shadow::active())
                legendia_shadow::chainEnd(seg.shadowId);
            if (seg.shadowId && legendia_shadow::active())
                legendia_interp::mainChainDone(seg.shadowId);
        }
    }
    if (job.drain && m_gifArbiter)
        m_gifArbiter->drain();
    if (legendia_shadow::active())
        legendia_shadow::flush(); // [legendia] frame interpolation: this job's shadow work to the shadow thread
    if (job.fn)
        job.fn();
}

uint64_t PS2Memory::runInFeedOrder(std::function<void()> fn)
{
    // The queue empty means the feed thread is idle and touches nothing until the EE queues again, so the work
    // can run here, exactly where it ran before the feed thread existed.
    if (!m_feedEnabled || onFeedThread() ||
        m_feedDone.load(std::memory_order_acquire) >= m_feedQueued.load(std::memory_order_relaxed))
    {
        fn();
        return 0;
    }
    FeedJob job;
    job.drain = false;
    job.fn = std::move(fn);
    uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> lock(m_feedMutex);
        m_feedQueue.push_back(std::move(job));
        ticket = m_feedQueued.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    m_feedWake.notify_one();
    return ticket;
}

void PS2Memory::waitFeedTicket(uint64_t ticket, FeedSync reason)
{
    if (!m_feedEnabled || onFeedThread() || ticket == 0)
        return;
    m_feedSyncCount[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    waitFeedDone(ticket);
}

void PS2Memory::waitFeedDone(uint64_t target)
{
    if (m_feedDone.load(std::memory_order_acquire) >= target)
        return;
    m_feedSyncWaited.fetch_add(1, std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    // Spin briefly (jobs are short), then sleep on the condition variable.
    for (int i = 0; i < 2000 && m_feedDone.load(std::memory_order_acquire) < target; ++i)
        _mm_pause();
    if (m_feedDone.load(std::memory_order_acquire) < target)
    {
        std::unique_lock<std::mutex> lock(m_feedMutex);
        m_feedIdle.wait(lock, [&]
                        { return m_feedDone.load(std::memory_order_acquire) >= target; });
    }
    m_feedSyncWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                               std::memory_order_relaxed);
}

void PS2Memory::feedThreadMain()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(m_vifStageEnabled ? L"legendia VIF1" : L"legendia VU1/feed");
    }
    // The same floating-point mode as the EE game thread (round toward zero, denormals flushed/treated as zero).
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    std::fesetround(FE_TOWARDZERO);
    for (;;)
    {
        FeedJob job;
        {
            std::unique_lock<std::mutex> lock(m_feedMutex);
            m_feedWake.wait(lock, [this]
                            { return m_feedStop || !m_feedQueue.empty(); });
            if (m_feedQueue.empty())
                return; // stop requested and nothing left
            job = std::move(m_feedQueue.front());
            m_feedQueue.pop_front();
        }
        if (m_vifStageEnabled)
        {
            const auto t0 = std::chrono::steady_clock::now();
            vifStageJob(std::move(job)); // stage B finishes it (and counts it done)
            m_vifStageBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                       std::memory_order_relaxed);
            continue;
        }
        const auto busy0 = std::chrono::steady_clock::now();
        runFeedJob(job);
        m_feedBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busy0).count()),
                               std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(m_feedMutex);
            m_feedDone.fetch_add(1, std::memory_order_release);
        }
        m_feedIdle.notify_all();
        for (FeedSegment &seg : job.segments)
            m_dmaBuffers.release(std::move(seg.data));
    }
}

// [legendia] The feed's two stages (see StagedJob in ps2_memory.h).

PS2Memory::VifOpBuf PS2Memory::takeOpsBuffer()
{
    VifOpBuf buf;
    {
        std::lock_guard<std::mutex> lock(m_vuMutex);
        if (!m_opsFree.empty())
        {
            buf = std::move(m_opsFree.back());
            m_opsFree.pop_back();
        }
    }
    buf.clear();
    return buf;
}

void PS2Memory::vifStagePush(StagedJob &&st)
{
    {
        std::lock_guard<std::mutex> lock(m_vuMutex);
        m_vuQueue.push_back(std::move(st));
    }
    ++m_vuPushed;
    m_vuWake.notify_one();
}

void PS2Memory::vifStageFlush()
{
    m_vifLastCached = ~size_t(0);
    m_vifStageDirect.fetch_add(1, std::memory_order_relaxed);
    ++m_vifOpsGen;
    if (m_vifOps && !m_vifOps->empty())
    {
        StagedJob piece;
        piece.staged = true;
        piece.final = false;
        piece.fbrst = m_vifStageFbrst;
        piece.ops = std::move(*m_vifOps);
        *m_vifOps = takeOpsBuffer();
        vifStagePush(std::move(piece));
    }
    // Stage B idle with everything before this point run: VU1 memory is A's until the next push.
    for (int i = 0; i < 4000 && m_vuRun.load(std::memory_order_acquire) < m_vuPushed; ++i)
        _mm_pause();
    if (m_vuRun.load(std::memory_order_acquire) < m_vuPushed)
    {
        std::unique_lock<std::mutex> lock(m_vuMutex);
        m_vuIdle.wait(lock, [&]
                      { return m_vuRun.load(std::memory_order_acquire) >= m_vuPushed; });
    }
    vu1MeshNeeded(7); // (stage A writes VU1 memory itself now; B is idle and the wait above synced with it)
}

void PS2Memory::vifStageJob(FeedJob &&job)
{
    StagedJob st;
    st.fbrst = job.fbrst;
    // Frame interpolation's shadow work follows the feed's order step by step: such jobs run on B as before.
    st.staged = !legendia_shadow::active();
    if (st.staged)
    {
        st.ops = takeOpsBuffer();
        m_vifOps = &st.ops;
        m_vifLastCached = ~size_t(0);
        m_vifStageFbrst = job.fbrst;
        for (const FeedSegment &seg : job.segments)
        {
            if (seg.kind == 0u)
            {
                VifOp op;
                op.type = kOpPath3;
                op.ptr = seg.data.data();
                op.n = static_cast<uint32_t>(seg.data.size());
                emitVifOp(*m_vifOps, op);
                continue;
            }
            const uint8_t *bytes = seg.data.data();
            uint32_t sizeBytes = static_cast<uint32_t>(seg.data.size());
            static const bool s_packetCache = []() { const char *v = std::getenv("PS2X_VIF_PACKET_CACHE"); return !v || std::atoi(v) != 0; }();
            m_vifSpans = s_packetCache && seg.data.spanCount() != 0u ? seg.data.spans() : nullptr;
            m_vifSpanCount = seg.data.spanCount();
            m_vifSpanAt = 0;
            m_vifLefts.clear();
            m_vifLeftAt = 0;
            m_vifLeftOff = 0xFFFFFFFFu;
            m_vifFlats = &st.flats;
            if (seg.data.hasRefs())
            {
                DmaBytes whole = m_dmaBuffers.acquire(m_vifTransferLast);
                if (m_vifSpans && m_vif1PendingPath2ImageQwc == 0u)
                {
                    bytes = vifTransferBytes(seg.data, whole, sizeBytes);
                    m_vifSpans = m_vifSpanBuf.data();
                }
                else
                    bytes = seg.data.flat(whole);
                st.flats.push_back(std::move(whole)); // (the ops point into it)
            }
            const bool mirrorRead = !m_vifLefts.empty() || seg.data.modelItems() != 0u;
            if (!mirrorRead)
                dmaMirrorDone(seg.data); // put together: the mirror's pages are free again
            m_vifItemSpans = seg.data.modelItems() == 0u ? nullptr : seg.data.hasRefs() && bytes != nullptr && m_vifSpans == m_vifSpanBuf.data() ? m_vifSpanBuf.data() : seg.data.spans();
            m_vifItemSpanCount = seg.data.spanCount();
            vifNextItem(0u);
            processVIF1Data(bytes, sizeBytes);
            m_vifSpans = nullptr;
            m_vifItemSpans = nullptr;
            m_vifItemOff = 0xFFFFFFFFu;
            m_vifFlats = nullptr;
            if (mirrorRead)
                dmaMirrorDone(seg.data); // (a packet left out may have been read there until now)
        }
        m_vifOps = nullptr;
    }
    st.job = std::move(job);
    vifStagePush(std::move(st));
}

// An UNPACK op's values into VU1 memory at vu (or a block image: ps2_model_items.cpp).
void PS2Memory::storeUnpack(uint8_t *vu, const VifOp &op, const uint8_t *vals, uint32_t prefetch)
{
    const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
    const bool clGeWl = cl >= wl;
    const uint32_t vuAddr = op.a;
    uint32_t cyclePos = 0u, block = 0u;
    if (op.b == 0u)
    {
        for (uint32_t i = 0; i < op.n; ++i)
        {
            const uint32_t destVec = clGeWl ? ((vuAddr + block * cl + cyclePos) & 0x3FFu) : ((vuAddr + i) & 0x3FFu);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                ++block;
            }
            if (prefetch && (i & 3u) == 0u)
                _mm_prefetch(reinterpret_cast<const char *>(vals + i * 16u + prefetch), _MM_HINT_T0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + destVec * 16u),
                             _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u)));
        }
    }
    else
    {
        // Write-protected fields keep VU1 memory's value.
        __m128i keep[4];
        for (uint32_t mc = 0; mc < 4u; ++mc)
        {
            const uint32_t k = (op.b >> (mc * 4u)) & 0xFu;
            keep[mc] = _mm_setr_epi32((k & 1u) ? -1 : 0, (k & 2u) ? -1 : 0, (k & 4u) ? -1 : 0, (k & 8u) ? -1 : 0);
        }
        for (uint32_t i = 0; i < op.n; ++i)
        {
            const uint32_t cp = cyclePos;
            const uint32_t destVec = clGeWl ? ((vuAddr + block * cl + cp) & 0x3FFu) : ((vuAddr + i) & 0x3FFu);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                ++block;
            }
            if (prefetch && (i & 3u) == 0u)
                _mm_prefetch(reinterpret_cast<const char *>(vals + i * 16u + prefetch), _MM_HINT_T0);
            __m128i *dst = reinterpret_cast<__m128i *>(vu + destVec * 16u);
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u));
            _mm_storeu_si128(dst, _mm_blendv_epi8(v, _mm_loadu_si128(dst), keep[cp > 3u ? 3u : cp]));
        }
    }
}

void PS2Memory::applyVifOps(const uint8_t *ops, size_t size)
{
    size_t at = 0u;
    while (at < size)
    {
        VifOp op;
        std::memcpy(&op, ops + at, sizeof(VifOp));
        at += sizeof(VifOp);
        switch (op.type)
        {
        case kOpUnpack:
        {
            const uint8_t *vals = ops + at;
            at += static_cast<size_t>(op.n) * 16u;
            uint8_t *const vu = m_vu1Data;
            // The values were written on stage A's core: fetch them ahead (the lines come from its cache).
            static const uint32_t s_pf = std::getenv("PS2X_VIF_APPLY_PF") ? static_cast<uint32_t>(std::atoi(std::getenv("PS2X_VIF_APPLY_PF"))) : 4096u; // 0: off
            const uint32_t cl = op.c & 0xFFu, wl = (op.c >> 8) & 0xFFu;
            const bool clGeWl = cl >= wl;
            const uint32_t vuAddr = op.a;
            if (op.n != 0u && !m_vu1MeshWriting) // (the GPU model path: a block whose program was not run may depend on these qwords)
            {
                const uint32_t span = clGeWl && wl != 0u ? ((op.n - 1u) / wl) * cl + wl : op.n;
                if (m_vu1MeshHeldCount != 0u || m_vu1MeshPending)
                    vu1MeshUnpackGuard(vuAddr, vuAddr + span - 1u);
                vu1WatchWrite(vuAddr, span);
            }
            storeUnpack(vu, op, vals, s_pf);
            break;
        }
        case kOpPath3:
            submitGifPacket(GifPathId::Path3, op.ptr, op.n, false);
            break;
        case kOpMpg:
            vu1WatchAll();
            std::memcpy(m_vu1Code + op.b, op.ptr, op.n);
            markVU1CodeModified();
            break;
        case kOpMscal:
            if (m_vu1MscalCallback)
                m_vu1MscalCallback(op.b, op.c, op.n);
            break;
        case kOpMscnt:
            if (m_vu1MscntCallback)
                m_vu1MscntCallback(op.c, op.n);
            break;
        case kOpGif2:
            submitGifPacket(GifPathId::Path2, op.ptr, op.n, true, op.flag != 0u);
            break;
        case kOpGif2Kept:
        {
            GsKeptPacket *const kept = reinterpret_cast<GsKeptPacket *>(const_cast<uint8_t *>(op.ptr));
            {
                const GsKeptScope scope(kept);
                submitGifPacket(GifPathId::Path2, kept->data.get(), kept->size, true, op.flag != 0u);
            }
            kept->release();
            break;
        }
        case kOpGif2Inline:
            submitGifPacket(GifPathId::Path2, ops + at, op.n, true, op.flag != 0u);
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            break;
        case kOpCached:
        {
            const VifPacket *pk = reinterpret_cast<const VifPacket *>(op.ptr);
            const uint8_t *const head = ops + at;
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            if (const uint64_t next = op.b | (static_cast<uint64_t>(op.c) << 32))
            {
                const char *p = reinterpret_cast<const char *>(static_cast<uintptr_t>(next));
                _mm_prefetch(p + offsetof(VifPacket, ops), _MM_HINT_T0);
                _mm_prefetch(p + offsetof(VifPacket, ops) + 64, _MM_HINT_T0);
                _mm_prefetch(p + offsetof(VifPacket, ops) + 128, _MM_HINT_T0);
            }
            const VifPacket *outer = m_vu1Packet;
            m_vu1Packet = pk;
            // Step D, second part: a model block's mesh is not written; it is held until something needs it
            // (the block's program, when it is not skipped after all, is the first that may: Vu1Compiled::run).
            // PS2X_VIF_MESH_DEFER=0: written as before. Not with PS2X_VIF_PACKET_VERIFY (it reads the block).
            extern std::atomic<uint32_t> g_legendiaModelPath;
            static const bool s_defer = []() { const char *v = std::getenv("PS2X_VIF_MESH_DEFER"); return !v || std::atoi(v) != 0; }() &&
                                        !std::getenv("PS2X_VIF_PACKET_VERIFY") && std::getenv("PS2X_PC_MODEL_SKIP") != nullptr &&
                                        std::atoi(std::getenv("PS2X_PC_MODEL_SKIP")) != 0;
            if (s_defer && pk->opsMesh && !m_vu1MeshWriting && g_legendiaModelPath.load(std::memory_order_relaxed) != 0u)
            {
                m_vu1MeshPending = pk;
                applyVifOps(head, op.n);
                if (m_vu1MeshPending == pk) // (nothing asked for it, and no skip took it: written now, as before)
                {
                    m_vu1MeshPending = nullptr;
                    ++m_vu1MeshStats[9];
                    vu1MeshWriteOne(pk);
                }
            }
            else if (pk->opsSize != 0u)
                applyVifOps(pk->ops.get(), pk->opsSize);
            else
            {
                applyVifOps(pk->opsMesh.get(), pk->opsMeshSize);
                applyVifOps(head, op.n);
            }
            m_vu1Packet = outer;
            break;
        }
        case kOpModelHead:
        {
            // A model block's head into the block: the six constants at 0x1ED, the packet offsets at 0x1F3
            // (bytes as integers), the patch list's end mark (its value in all four lanes).
            const uint8_t *vals = ops + at;
            at += 104u;
            uint8_t *const vu = m_vu1Data;
            const uint32_t first = (op.a + 0x1EDu) & 0x3FFu, mark = op.c & 0x3FFu;
            if (!m_vu1MeshWriting)
            {
                if (m_vu1MeshHeldCount != 0u || m_vu1MeshPending)
                {
                    vu1MeshUnpackGuard(first, first + 5u);
                    vu1MeshUnpackGuard((first + 6u) & 0x3FFu, (first + 6u) & 0x3FFu);
                    vu1MeshUnpackGuard(mark, mark);
                }
                vu1WatchWrite(first, 6u);
                vu1WatchWrite((first + 6u) & 0x3FFu, 1u);
                vu1WatchWrite(mark, 1u);
            }
            for (uint32_t i = 0; i < 6u; ++i)
                _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + ((first + i) & 0x3FFu) * 16u),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i *>(vals + i * 16u)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + ((first + 6u) & 0x3FFu) * 16u),
                             _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(op.b))));
            uint32_t value;
            std::memcpy(&value, vals + 96u, 4);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vu + mark * 16u), _mm_set1_epi32(static_cast<int>(value)));
            break;
        }
        case kOpModelTemplate:
            m_vu1ModelCallback(false, ops + at, op.n);
            at += (static_cast<size_t>(op.n) + 7u) & ~size_t(7u);
            break;
        case kOpModelStrips:
            m_vu1ModelCallback(true, ops + at, op.n);
            at += static_cast<size_t>(op.n) * sizeof(ps2x::model::ItemStrip);
            break;
        case kOpMaskPath3:
        {
            const bool wasMasked = m_path3Masked;
            m_path3Masked = op.flag != 0u;
            if (wasMasked && !m_path3Masked)
                flushMaskedPath3Packets();
            break;
        }
        default:
            std::fprintf(stderr, "[vif stage] bad op %u\n", static_cast<unsigned>(op.type));
            return;
        }
    }
}

void PS2Memory::runStagedJob(StagedJob &st)
{
    if (!st.staged)
    {
        vu1MeshNeeded(5);
        runFeedJob(st.job);
        return;
    }
    m_feedJobFbrst = st.fbrst;
    applyVifOps(st.ops.data(), st.ops.size());
    if (!st.final)
        return;
    if (st.job.drain && m_gifArbiter)
        m_gifArbiter->drain();
    if (st.job.fn)
        st.job.fn();
}

void PS2Memory::vuThreadMain()
{
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia VU1/feed");
    }
    // The same floating-point mode as the EE game thread (round toward zero, denormals flushed/treated as zero).
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    std::fesetround(FE_TOWARDZERO);
    for (;;)
    {
        StagedJob st;
        {
            std::unique_lock<std::mutex> lock(m_vuMutex);
            m_vuWake.wait(lock, [this]
                          { return m_vuStop || !m_vuQueue.empty(); });
            if (m_vuQueue.empty())
                return;
            st = std::move(m_vuQueue.front());
            m_vuQueue.pop_front();
        }
        const auto busy0 = std::chrono::steady_clock::now();
        runStagedJob(st);
        m_feedBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - busy0).count()),
                               std::memory_order_relaxed);
        if (st.final)
        {
            {
                std::lock_guard<std::mutex> lock(m_feedMutex);
                m_feedDone.fetch_add(1, std::memory_order_release);
            }
            m_feedIdle.notify_all();
        }
        for (FeedSegment &seg : st.job.segments)
            m_dmaBuffers.release(std::move(seg.data));
        for (DmaBytes &f : st.flats)
            m_dmaBuffers.release(std::move(f));
        {
            std::lock_guard<std::mutex> lock(m_vuMutex);
            if (st.staged && m_opsFree.size() < 16u)
                m_opsFree.push_back(std::move(st.ops));
            m_vuRun.fetch_add(1, std::memory_order_release);
        }
        m_vuIdle.notify_all();
    }
}

void PS2Memory::syncFeed(FeedSync reason)
{
    if (!m_feedEnabled || onFeedThread())
        return;
    m_feedSyncCount[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    waitFeedDone(m_feedQueued.load(std::memory_order_relaxed));
}

void PS2Memory::checkFeedOwner(const char *what)
{
    if (!m_feedEnabled || onFeedThread())
        return;
    if (m_feedDone.load(std::memory_order_acquire) >= m_feedQueued.load(std::memory_order_relaxed))
        return;
    const uint64_t n = m_feedOwnerViolations.fetch_add(1, std::memory_order_relaxed);
    if (n < 8)
        std::fprintf(stderr, "[feed] VIOLATION: %s on the EE thread while feed jobs are queued\n", what);
}

std::string PS2Memory::feedStatsLine()
{
    static const char *names[] = {"gsreg", "vu1mem", "vifgifreg", "gs", "vsync", "gifsubmit", "sync"};
    std::string out = "jobs=" + std::to_string(m_feedSyncJobs.exchange(0));
    for (size_t i = 0; i < static_cast<size_t>(FeedSync::Count); ++i)
        out += std::string(" ") + names[i] + "=" + std::to_string(m_feedSyncCount[i].exchange(0));
    out += " waited=" + std::to_string(m_feedSyncWaited.exchange(0));
    out += " waitMs=" + std::to_string(m_feedSyncWaitNs.exchange(0) / 1000000ull);
    out += " busyMs=" + std::to_string(m_feedBusyNs.exchange(0) / 1000000ull);
    if (m_vifStageEnabled)
    {
        out += " vifBusyMs=" + std::to_string(m_vifStageBusyNs.exchange(0) / 1000000ull);
        out += " vifDirect=" + std::to_string(m_vifStageDirect.exchange(0));
    }
    out += " violations=" + std::to_string(m_feedOwnerViolations.load());
    return out;
}
