// [legendia] docs/plan.md phase 1b: paraLLEl-GS as the GS backend (see gs_parallel_backend.h).
//
// The backend is written in several files:
//   gs_parallel_backend.cpp         GSParallelBackend's own calls, made on the producers' threads (this file)
//   gs_parallel_worker.cpp          the worker's, the decode thread's and the shadow GS's loops, a vsync
//   gs_parallel_present.cpp         the device and the swapchain, a picture presented
//   gs_parallel_pipeline_cache.cpp  the pipeline cache and the pipeline states on disk
//   gs_parallel_impl.h              GSParallelBackend::Impl: the state, the queues' short functions
//   gs_parallel_detail.h            the commands, RecordingBackend, the SDL swapchain platform
#include "gs_parallel_impl.h"

std::atomic<uint64_t> g_legendiaPresentMaxUs{0}, g_legendiaPresentLate{0}; // [legendia] see present()

GSParallelBackend::GSParallelBackend() : m(std::make_unique<Impl>()) {}

GSParallelBackend::~GSParallelBackend()
{
    if (m->worker.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(m->mutex);
            m->stop = true;
        }
        m->wake.notify_all();
        m->drained.notify_all();
        m->worker.join();
    }
}

void GSParallelBackend::SetPresentWindow(void *sdlWindow)
{
    m->presentWindow = sdlWindow;
}

bool GSParallelBackend::Start()
{
    m->worker = std::thread([this]() { m->loop(); });
    std::unique_lock<std::mutex> lock(m->mutex);
    m->drained.wait(lock, [&]() { return m->started; });
    if (!m->startOk)
    {
        lock.unlock();
        m->worker.join();
        return false;
    }
    return true;
}

void GSParallelBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    // The frontend hands over GS memory in its shared 4 MB block (see GS::setRasterBackend).
    m->hostVram = vram;
    if (!vram || vramSize < kVramBytes)
        return;
    m->runSync([this, vram]()
               {
                   if (m->pcMode)
                   {
                       std::memcpy(m->pcVram.data(), vram, kVramBytes);
                       m->pcRaster->Reset();
                       return;
                   }
                   for (ParallelGS::GSInterface *gs : {m->iface.get(), m->shadow.get()})
                   {
                       if (!gs)
                           continue;
                       std::memcpy(gs->map_vram_write(0, kVramBytes), vram, kVramBytes);
                       gs->end_vram_write(0, kVramBytes);
                       gs->write_register(ParallelGS::RegisterAddr::TEXFLUSH, uint64_t(0));
                   } });
}

void GSParallelBackend::Reset()
{
    m->runSync([this]()
               {
                   if (m->pcMode)
                       return;
                   m->iface->reset_context_state();
                   if (m->shadow)
                       m->shadow->reset_context_state(); });
}

// [legendia] The GPU model path: a model block's command, in the stream where its packet would be.
void GSParallelBackend::ModelPacket(const uint8_t *data, uint32_t sizeBytes)
{
    m->put(CommandType::Model, data, sizeBytes);
}

void GSParallelBackend::RawPacket(const uint8_t *data, uint32_t sizeBytes)
{
    const legendia_interp::Target target = legendia_interp::target();
    // [legendia] Frame interpolation: a packet for both GSs reaches the shadow GS through the shadow thread, in order
    // with the shadow VU1's output.
    if (target == legendia_interp::Target::Both && legendia_shadow::active())
    {
        m->put(CommandType::TransferMain, data, sizeBytes);
        legendia_shadow::passThrough(data, sizeBytes);
        return;
    }
    if (target == legendia_interp::Target::Shadow && m->shadow)
    {
        m->putShadow(CommandType::TransferShadow, data, sizeBytes);
        return;
    }
    // [legendia] A texture's packet the VIF1 stage keeps: its address instead of its bytes.
    if (GsKeptPacket *const k = t_gsKeptPacket; k && data == k->data.get() && sizeBytes == k->size && target != legendia_interp::Target::Shadow && m->decodeSplit)
    {
        k->hold(); // (the decode thread releases it)
        m->put(CommandType::TransferKept, &k, sizeof(k));
        return;
    }
    m->put(target == legendia_interp::Target::Main     ? CommandType::TransferMain
           : target == legendia_interp::Target::Shadow ? CommandType::TransferShadow
                                                       : CommandType::Transfer,
           data, sizeBytes);
}

// [legendia] VSyncs (presents) queued to the renderer and not yet shown: the frame clock ends no frame while one
// waits (EeScheduler, FrameTick).
std::atomic<uint32_t> g_legendiaRendererVsyncsAhead{0};

void GSParallelBackend::RawVSync(const uint64_t *privRegs1024, uint8_t field)
{
    // [legendia] Frame interpolation: the field, and whether this vblank shows the shadow GS's in-between picture.
    // The tail also carries when the vsync was queued (PS2X_GS_PARALLEL_LOG: latency to the present).
    // Byte 10: a movie is playing (fmv_aspect): the IPU decoded within the last 30 vblanks (movies decode every 2).
    static uint32_t s_ipuSeen = 0;
    static uint32_t s_movieVsyncs = 0;
    const uint32_t ipuDecodes = ps2IpuDecodeCount();
    if (ipuDecodes != s_ipuSeen)
    {
        s_ipuSeen = ipuDecodes;
        s_movieVsyncs = 30;
    }
    else if (s_movieVsyncs)
        --s_movieVsyncs;
    uint8_t tail[11] = {field, static_cast<uint8_t>(legendia_interp::takeShowShadow() ? 1u : 0u)};
    tail[10] = s_movieVsyncs ? 1u : 0u;
    const int64_t queuedNs = std::chrono::steady_clock::now().time_since_epoch().count();
    std::memcpy(tail + 2, &queuedNs, sizeof(queuedNs));
    {
        std::unique_lock<std::mutex> lock(m->mutex);
        if (m->vsyncsQueued >= Impl::kMaxVsyncsAhead && !m->stop)
        {
            const auto t0 = std::chrono::steady_clock::now();
            m->drained.wait(lock, [&]() { return m->vsyncsQueued < Impl::kMaxVsyncsAhead || m->stop; });
            m->vsyncWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
        }
        ++m->vsyncsQueued;
        g_legendiaRendererVsyncsAhead.store(m->vsyncsQueued, std::memory_order_relaxed); // [legendia]
    }
    m->put(CommandType::VSync, privRegs1024, 1024u * sizeof(uint64_t), tail, sizeof(tail));
    if (m->shadow)
        m->putShadow(CommandType::VSync, privRegs1024, 1024u * sizeof(uint64_t), tail, sizeof(tail));
}

PresentationFrame GSParallelBackend::Present(const GSPresentationRequest &request)
{
    PresentationFrame frame{};
    std::lock_guard<std::mutex> lock(m->frameMutex);
    frame.pixels = m->framePixels;
    frame.width = m->frameWidth;
    frame.height = m->frameHeight;
    frame.displayFbp = static_cast<uint32_t>(request.dispfb1 & 0x1FFu);
    frame.sourceFbp = frame.displayFbp;
    return frame;
}

uint32_t GSParallelBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    // The local->host transfer was started by a TRXDIR write earlier in the stream; paraLLEl-GS returns zeros past
    // its end, as the GS FIFO would hold nothing more.
    const uint32_t qwords = maxBytes / 16u;
    if (!dst || qwords == 0u)
        return 0u;
    m->runSync([this, dst, qwords]()
               {
                   if (m->pcMode)
                   {
                       std::memset(dst, 0, qwords * 16u); // not implemented in the PC renderer (the game never reads)
                       return;
                   }
                   m->iface->flush();
                   m->iface->read_transfer_fifo(dst, qwords); });
    return qwords * 16u;
}

void GSParallelBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    out.resize(kVramBytes);
    uint8_t *dst = out.data();
    m->runSync([this, dst]()
               {
                   if (m->pcMode)
                   {
                       std::vector<uint8_t> v;
                       m->pcRaster->SnapshotVram(v);
                       std::memcpy(dst, v.data(), kVramBytes);
                       return;
                   }
                   m->iface->flush();
                   std::memcpy(dst, m->iface->map_vram_read(0, kVramBytes), kVramBytes); });
}

// Single pixels (debug UI): through a CPU backend on a copy of GS memory, so the swizzling is the verified one.
uint32_t GSParallelBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::vector<uint8_t> copy;
    SnapshotVram(copy);
    GSCpuBackend cpu;
    cpu.Initialize(copy.data(), kVramBytes);
    return cpu.ReadVram(psm, base, bw, x, y);
}

void GSParallelBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::vector<uint8_t> copy;
    SnapshotVram(copy);
    {
        GSCpuBackend cpu;
        cpu.Initialize(copy.data(), kVramBytes);
        cpu.WriteVram(psm, base, bw, x, y, value);
    }
    uint8_t *src = copy.data();
    m->runSync([this, src]()
               {
                   if (m->pcMode)
                   {
                       std::memcpy(m->pcVram.data(), src, kVramBytes);
                       m->pcRaster->Reset();
                       return;
                   }
                   std::memcpy(m->iface->map_vram_write(0, kVramBytes), src, kVramBytes);
                   m->iface->end_vram_write(0, kVramBytes); });
}
