// [legendia] Frame interpolation's shadow pipeline thread, see runtime/legendia/shadow_pipeline.h.
#include "runtime/legendia/shadow_pipeline.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

void legendiaShadowRawPacket(const uint8_t *data, uint32_t sizeBytes); // gs_frontend_dump.cpp

extern std::atomic<uint64_t> g_shadowBusyNs, g_shadowFullWaitNs, g_shadowQueueMax; // legendia/frame_interpolation/interpolation.cpp

namespace legendia_shadow
{
    namespace
    {
        // The feed thread waits when the worker falls this far behind (queued items).
        constexpr size_t kMaxQueued = 1u << 18;

        struct Worker
        {
            std::thread thread;
            std::mutex mutex;
            std::condition_variable wake, room;
            std::deque<std::function<void(Context &)>> queue;
            bool running = false;
            bool sleeping = false; // the worker waits on `wake` (guarded by mutex)
            GS *gs = nullptr;
            PS2Memory *memory = nullptr;
            uint8_t *code = nullptr;

            void loop()
            {
                std::vector<uint8_t> mem(PS2_VU1_DATA_SIZE, 0u);
                auto vu = std::make_unique<VU1Interpreter>(VU1Interpreter::Unit::VU1);
                vu->setCompiled(true);
                vu->setTimingMemo(true);
                Context ctx{mem.data(), vu.get(), gs, memory, code};
                legendia_interp::target() = legendia_interp::Target::Shadow;
                std::deque<std::function<void(Context &)>> work;
                for (;;)
                {
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        sleeping = true;
                        wake.wait(lock, [&]() { return !queue.empty(); });
                        sleeping = false;
                        work.swap(queue);
                    }
                    room.notify_all();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (auto &fn : work)
                        fn(ctx);
                    work.clear();
                    g_shadowBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - t0).count()),
                                             std::memory_order_relaxed);
                }
            }
        };

        Worker &worker()
        {
            static Worker w;
            return w;
        }
    }

    bool start(GS &gs, PS2Memory &memory, uint8_t *vuCode)
    {
        Worker &w = worker();
        if (w.running || !legendia_interp::enabled() || std::getenv("PS2X_INTERP_NOGS"))
            return w.running;
        w.gs = &gs;
        w.memory = &memory;
        w.code = vuCode;
        w.running = true;
        w.thread = std::thread([&w]() { w.loop(); });
        w.thread.detach();
        return true;
    }

    bool active()
    {
        return worker().running;
    }

    namespace
    {
        // UNPACKs and GS packets collected on the feed thread since the last queued work, in order (fn null: a
        // packet). Each queued job and each wake-up costs; tens of thousands per frame made the hand-over itself the
        // bottleneck (the town ran at ~51 vblanks/s with no thread busy).
        enum class Kind : uint8_t
        {
            Unpack,
            Packet,
            Run,
        };
        struct Record
        {
            Kind kind;
            UnpackFn fn;
            VIFRegisters regs;
            uint32_t at, bytes, writeVectorCount, sourceVectorCount, bytesPerVector, cl, wl, vuAddr;
            bool zeroExtend;
            // Run: startPC = at, top = bytes, itop = vuAddr, resume = zeroExtend, D/T bits in cl/wl.
        };
        struct Batch
        {
            std::vector<Record> records;
            std::vector<uint8_t> bytes;
        };
        thread_local Batch t_batch;
        thread_local bool t_feed = false; // this thread posts the VIF1 work (it flushes its batch with every job)
        constexpr size_t kBatchFlushBytes = 1u << 20;
        constexpr uint32_t kBatchFlushRuns = 64u; // programs per hand-over (each one used to be its own job and wake-up)
        thread_local uint32_t t_batchRuns = 0;
    }

    // mayWait: the feed thread waits for room; a caller holding the GS frontend's lock must not (the worker needs it).
    static void push(std::function<void(Context &)> work, bool mayWait)
    {
        Worker &w = worker();
        std::function<void(Context &)> batchWork;
        if (!t_batch.records.empty())
        {
            auto batch = std::make_shared<Batch>(std::move(t_batch));
            t_batch = Batch{};
            t_batchRuns = 0;
            batchWork = [batch](Context &ctx)
            {
                for (Record &r : batch->records)
                {
                    if (r.kind == Kind::Run)
                    {
                        static constexpr uint32_t kBudget = 4u * 1024u * 1024u;
                        ctx.vu->state().dBitEnabled = r.cl != 0u;
                        ctx.vu->state().tBitEnabled = r.wl != 0u;
                        if (r.zeroExtend)
                            ctx.vu->resume(ctx.code, PS2_VU1_CODE_SIZE, ctx.mem, PS2_VU1_DATA_SIZE, *ctx.gs, ctx.memory, r.bytes, r.vuAddr, kBudget);
                        else
                            ctx.vu->execute(ctx.code, PS2_VU1_CODE_SIZE, ctx.mem, PS2_VU1_DATA_SIZE, *ctx.gs, ctx.memory, r.at, r.bytes, r.vuAddr,
                                            kBudget);
                        continue;
                    }
                    const uint8_t *src = batch->bytes.data() + r.at;
                    if (r.kind == Kind::Packet)
                        legendiaShadowRawPacket(src, r.bytes);
                    else
                        r.fn(ctx.mem, r.regs, src, r.bytes, 0u, src, r.writeVectorCount, r.sourceVectorCount, r.bytesPerVector, r.cl, r.wl,
                             r.vuAddr, r.zeroExtend);
                }
            };
        }
        if (!work && !batchWork)
            return;
        {
            std::unique_lock<std::mutex> lock(w.mutex);
            if (batchWork)
                w.queue.push_back(std::move(batchWork));
            if (mayWait && w.queue.size() >= kMaxQueued)
            {
                const auto t0 = std::chrono::steady_clock::now();
                w.room.wait(lock, [&]() { return w.queue.size() < kMaxQueued; });
                g_shadowFullWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - t0).count()));
            }
            g_shadowQueueMax.store(std::max<uint64_t>(g_shadowQueueMax.load(std::memory_order_relaxed), w.queue.size()),
                                   std::memory_order_relaxed);
            if (work)
                w.queue.push_back(std::move(work));
            if (!w.sleeping)
                return;
        }
        w.wake.notify_one();
    }

    void flush()
    {
        if (!t_batch.records.empty())
            push(nullptr, false);
    }

    void post(std::function<void(Context &)> work)
    {
        t_feed = true;
        push(std::move(work), true);
    }

    void unpack(UnpackFn fn, const VIFRegisters &regs, const uint8_t *src, uint32_t bytes, uint32_t writeVectorCount,
                uint32_t sourceVectorCount, uint32_t bytesPerVector, uint32_t cl, uint32_t wl, uint32_t vuAddr, bool zeroExtend)
    {
        t_feed = true;
        const uint32_t at = static_cast<uint32_t>(t_batch.bytes.size());
        t_batch.bytes.insert(t_batch.bytes.end(), src, src + bytes);
        t_batch.records.push_back(Record{Kind::Unpack, fn, regs, at, bytes, writeVectorCount, sourceVectorCount, bytesPerVector, cl, wl, vuAddr,
                                         zeroExtend});
    }

    void passThrough(const uint8_t *data, uint32_t sizeBytes)
    {
        // Into the batch (in order with the UNPACKs); a thread that posts no VIF1 work (the EE thread) sends at once.
        const uint32_t at = static_cast<uint32_t>(t_batch.bytes.size());
        t_batch.bytes.insert(t_batch.bytes.end(), data, data + sizeBytes);
        Record r{};
        r.kind = Kind::Packet;
        r.fn = nullptr;
        r.at = at;
        r.bytes = sizeBytes;
        t_batch.records.push_back(r);
        if (!t_feed || t_batch.bytes.size() >= kBatchFlushBytes)
            push(nullptr, false);
    }

    void chainStart(const uint8_t *realVuData)
    {
        auto copy = std::make_shared<std::vector<uint8_t>>(realVuData, realVuData + PS2_VU1_DATA_SIZE);
        post([copy](Context &ctx) { std::memcpy(ctx.mem, copy->data(), PS2_VU1_DATA_SIZE); });
    }

    void syncState(const VU1State &state)
    {
        post([state](Context &ctx) { ctx.vu->state() = state; });
    }

    void run(uint32_t startPC, uint32_t top, uint32_t itop, bool resume, bool dBit, bool tBit)
    {
        t_feed = true;
        Record r{};
        r.kind = Kind::Run;
        r.at = startPC;
        r.bytes = top;
        r.vuAddr = itop;
        r.zeroExtend = resume;
        r.cl = dBit ? 1u : 0u;
        r.wl = tBit ? 1u : 0u;
        t_batch.records.push_back(r);
        if (++t_batchRuns >= kBatchFlushRuns)
            push(nullptr, true);
    }

    void chainEnd(uint64_t id)
    {
        post([id](Context &) { legendia_interp::shadowChainDone(id); });
    }
}
