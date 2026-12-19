// [legendia] The paraLLEl-GS backend's own types (gs_parallel_impl.h): the command queues' bytes and commands, the
// decode thread's RecordingBackend (the renderer's calls recorded in order), the swapchain on the SDL window.
#pragma once

#include "pc/debug_tsc.h"
#include "pc/model/model_draw.h"
#include "runtime/gs/gs_upload_patch.h"
#include "runtime/gs/native_fx_ops.h"
#include "runtime/gs/gs_parallel_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_frontend.h"
#if PS2X_HAS_PC_RENDERER
#include "runtime/gs/gs_pc_backend.h"
#endif
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "runtime/ps2_ipu.h"

#include "context.hpp"
#include "device.hpp"
#include "gs_interface.hpp"
#include "wsi.hpp"
#include "thread_id.hpp"

#if PS2X_HOST_SDL3
#include <SDL3/SDL.h>
#include <immintrin.h>
#include <SDL3/SDL_vulkan.h>
#endif

#include <algorithm>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <type_traits>
#include "runtime/gs/gs_kept_packet.h"
#define XXH_INLINE_ALL
#define XXH_STATIC_LINKING_ONLY
#include "pc/third_party/xxhash.h"
#include <mutex>
#include <map>
#include <source_location>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
extern std::atomic<uint32_t> g_legendiaRendererVsyncsAhead; // [legendia]
extern std::atomic<uint64_t> g_legendiaPresentMaxUs, g_legendiaPresentLate; // gs_parallel_backend.cpp

namespace gs_parallel_detail
{
    // [legendia] The command queues' bytes: resize() leaves the new bytes as they are (default-initialised) instead of
    // zeroing them, since put() writes every one of them at once (the zeroing was a second pass over each packet on
    // the producer's thread, under the queue's lock).
    template <typename T>
    struct NoInitAllocator : std::allocator<T>
    {
        using value_type = T;
        template <typename U>
        struct rebind
        {
            using other = NoInitAllocator<U>;
        };
        NoInitAllocator() noexcept = default;
        template <typename U>
        NoInitAllocator(const NoInitAllocator<U> &) noexcept
        {
        }
        template <typename U>
        void construct(U *p) noexcept(std::is_nothrow_default_constructible_v<U>)
        {
            ::new (static_cast<void *>(p)) U;
        }
        template <typename U, typename... Args>
        void construct(U *p, Args &&...args)
        {
            ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
        }
    };
    using GsBytes = std::vector<uint8_t, NoInitAllocator<uint8_t>>;

    constexpr uint32_t kVramBytes = 4u * 1024u * 1024u;
    // The EE may run this far ahead of paraLLEl-GS before it waits (bytes of queued GIF data).
    constexpr size_t kMaxQueuedBytes = 64u * 1024u * 1024u;
    // [legendia] A sleeping worker is woken once this much is queued (or at a vsync, a synchronous task, stop), not
    // for every packet: waking it thousands of times per frame cost ~6 % of the EE thread. Order and sync points are
    // unchanged; queued work only waits a little longer before the worker starts on it.
    constexpr size_t kWakeBytes = 128u * 1024u;

    enum class CommandType : uint8_t
    {
        Transfer = 0,
        VSync = 1,
        Task = 2,
        TransferMain = 3,   // [legendia] frame interpolation: only the real GS
        TransferShadow = 4, // only the shadow GS
        Backend = 5,        // [legendia] the PC renderer's calls, recorded by the decode thread (RecordingBackend)
        BackendBuf = 6,     // [legendia] the same, handed over as a buffer (payload: its index in rbufs), not copied
        Model = 7,          // [legendia] the GPU model path: a model block's command (GS::processModelPacket)
        TransferKept = 8,   // [legendia] a texture's packet by its address (gs_kept_packet.h), only with the decode thread
    };

    // [legendia] The PC renderer runs on two threads: the decode thread runs the renderer's GS frontend (the GIF stream
    // into primitives, series and transfers) and the worker runs the PC renderer itself (page tracking, Vulkan). The
    // frontend talks to the renderer only through GSRasterBackend; while it decodes packets it makes only calls that
    // return nothing. RecordingBackend records those calls, in order, with copies of their data, and the worker makes
    // the same calls in the same order on the real renderer (playRecorded): the renderer sees exactly the calls it saw
    // when the frontend ran on its own thread. Without `out` (setting up, on the worker) a call goes straight through.
    enum class RecordedCall : uint8_t
    {
        Submit,
        SubmitSeries,
        SubmitSeriesGeometry, // [legendia] SubmitSeries | the primitives' GSPrimGeom (worked out on the decode thread)
        LoadClut,
        BeginTransfer,
        UploadImage,
        UploadImagePatched, // [legendia] size | count | data | patch (gs_upload_patch.h)
        UploadImageKept,    // [legendia] packet | patch (gs_kept_packet.h): the same, the data and the patch in the packet
        Flush,
        TextureFlush,
        NativeMarker,
        Sync,
        Reset,
        ModelBlock, // [legendia] the GPU model path (GSRasterBackend::SubmitModelBlock, SubmitModelDraw)
        ModelDraw,
        ModelGroup, // (SubmitModelGroup, EndModelGroup)
        ModelGroupEnd,
        ModelMaterialDefine, // id | pad | the ops
        ModelMaterial,       // genBase | id | pad | the group's block
    };
    static_assert(std::is_trivially_copyable_v<GSDrawState> && std::is_trivially_copyable_v<GSVertex> &&
                  std::is_trivially_copyable_v<GSPrimitiveBatch> && std::is_trivially_copyable_v<GSTransferCommand>);
    static_assert(alignof(GSDrawState) <= 8 && alignof(GSVertex) <= 8 && alignof(GSPrimGeom) <= 8 && sizeof(GSVertex) % alignof(GSPrimGeom) == 0,
                  "recorded series are read in place (8-byte aligned)");

    class RecordingBackend final : public GSRasterBackend
    {
    public:
        explicit RecordingBackend(GSRasterBackend &target) : m_target(target) {}
        GsBytes *out = nullptr;
        bool fxDrop = false;        // [legendia] inside a natively drawn effect run (NativeMarker)
        uint32_t fxMarkerSkip = 0u; // words of an end marker still to come

        void Initialize(uint8_t *vram, uint32_t vramSize) override { direct("Initialize"); m_target.Initialize(vram, vramSize); }
        void Reset() override
        {
            if (!out)
                return m_target.Reset();
            begin(RecordedCall::Reset, 0u);
        }
        void Submit(const GSPrimitiveBatch &batch) override
        {
            if (!out)
                return m_target.Submit(batch);
            if (fxDrop)
                return;
            put(begin(RecordedCall::Submit, sizeof(batch)), &batch, sizeof(batch));
        }
        bool WantsSeries() const override { return m_target.WantsSeries(); }
        void SubmitSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t verticesPer) override
        {
            if (!out)
                return m_target.SubmitSeries(state, stateGen, vertices, count, verticesPer);
            if (fxDrop) // (a natively drawn effect run's own draws: not recorded, no geometry worked out)
                return;
            const size_t vbytes = static_cast<size_t>(count) * verticesPer * sizeof(GSVertex);
            // [legendia] A renderer that takes the primitives' geometry gets it from here (the decode thread), after
            // the vertices: the worker does not work it out.
            const bool geometry = m_target.WantsSeriesGeometry();
            const size_t gbytes = geometry ? static_cast<size_t>(count) * sizeof(GSPrimGeom) : 0u;
            // And the vertices it draws, after the geometry (opaque here; the play side asks the size again).
            const size_t pbytes = geometry ? m_target.SeriesVertexBytes(state, count, verticesPer) : 0u;
            uint8_t *d = begin(geometry ? RecordedCall::SubmitSeriesGeometry : RecordedCall::SubmitSeries, kSeriesHead + vbytes + gbytes + pbytes);
            std::memcpy(d, &state, sizeof(state));
            std::memset(d + sizeof(state), 0, kGenAt - sizeof(state)); // (the gaps defined: GsBytes is not zeroed)
            std::memcpy(d + kGenAt, &stateGen, sizeof(stateGen));
            std::memcpy(d + kCountAt, &count, sizeof(count));
            std::memset(d + kPerAt, 0, kSeriesHead - kPerAt);
            d[kPerAt] = verticesPer;
            std::memcpy(d + kSeriesHead, vertices, vbytes);
            if (geometry)
                m_target.SeriesGeometry(state, vertices, count, verticesPer, reinterpret_cast<GSPrimGeom *>(d + kSeriesHead + vbytes));
            if (pbytes)
                m_target.SeriesVertices(state, vertices, count, verticesPer, d + kSeriesHead + vbytes + gbytes,
                                        geometry ? reinterpret_cast<const GSPrimGeom *>(d + kSeriesHead + vbytes) : nullptr);
        }
        void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override
        {
            if (!out)
                return m_target.LoadClut(tex0, texclut);
            uint8_t *d = begin(RecordedCall::LoadClut, sizeof(tex0) + sizeof(texclut));
            std::memcpy(d, &tex0, sizeof(tex0));
            std::memcpy(d + sizeof(tex0), &texclut, sizeof(texclut));
        }
        void BeginTransfer(const GSTransferCommand &command) override
        {
            m_transfer = command; // [legendia] the transfer the next uploads belong to (word patches)
            m_cursor.begin();
            if (!out)
                return m_target.BeginTransfer(command);
            put(begin(RecordedCall::BeginTransfer, sizeof(command)), &command, sizeof(command));
        }
        void UploadImage(const uint8_t *data, uint32_t sizeBytes) override
        {
            // [legendia] For a renderer that takes them (the PC renderer's page pool): the chunk's word changes, worked
            // out here on the decode thread, so the worker only applies them. The cursor cuts the transfer into the
            // same chunks as the renderer's own.
            if (m_target.WantsUploadPatches() && m_transfer.direction == 0u)
            {
                if (out && t_gsKeptPacket && uploadKept(*t_gsKeptPacket, data, sizeBytes))
                    return;
                if (out)
                    if (GsKeptPacket *const k = keptByContent(data, sizeBytes); k && uploadKept(*k, k->data.get(), sizeBytes))
                        return;
                // PS2X_UPLOAD_WHY: what the uploads that come here as bytes are (not kept by version or content).
                static const bool s_why = std::getenv("PS2X_UPLOAD_WHY") != nullptr;
                if (s_why)
                {
                    static uint64_t s_n = 0, s_bytes = 0, s_kept = 0, s_part = 0, s_big = 0, s_small = 0;
                    ++s_n;
                    s_bytes += sizeBytes;
                    const uint64_t px = static_cast<uint64_t>(m_transfer.trxreg.rrw) * m_transfer.trxreg.rrh;
                    const bool whole = m_cursor.trxX == 0u && m_cursor.trxY == 0u && m_cursor.carry.empty() &&
                                       px * gsupload::bitsPerPixel(m_transfer.bitbltbuf.dpsm) == static_cast<uint64_t>(sizeBytes) * 8u;
                    if (t_gsKeptPacket) ++s_kept; else if (!whole) ++s_part; else if (sizeBytes > kContentMaxBytes) ++s_big; else ++s_small;
                    if (s_n <= 100u || (s_n % 5000u) < 40u)
                        std::fprintf(stderr, "[upload why] n=%llu dbp=%u dbw=%u psm=%x %ux%u at %d,%d bytes=%u cursor=%u,%u kept=%d whole=%d hash=%016llx\n",
                                     static_cast<unsigned long long>(s_n), m_transfer.bitbltbuf.dbp, m_transfer.bitbltbuf.dbw, m_transfer.bitbltbuf.dpsm,
                                     m_transfer.trxreg.rrw, m_transfer.trxreg.rrh, m_transfer.trxpos.dsax, m_transfer.trxpos.dsay, sizeBytes,
                                     m_cursor.trxX, m_cursor.trxY, t_gsKeptPacket ? 1 : 0, whole ? 1 : 0, static_cast<unsigned long long>(XXH3_64bits(data, sizeBytes)));
                    if ((s_n % 5000u) == 0u)
                        std::fprintf(stderr, "[upload why] sum n=%llu MB=%llu inside a kept packet=%llu in parts=%llu whole over 64K=%llu whole small=%llu\n",
                                     static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_bytes >> 20), static_cast<unsigned long long>(s_kept),
                                     static_cast<unsigned long long>(s_part), static_cast<unsigned long long>(s_big), static_cast<unsigned long long>(s_small));
                }
                const gsupload::Chunk c = m_cursor.next(m_transfer, data, sizeBytes);
                m_builder.build(m_transfer, c, m_patch);
                if (!out)
                    return m_target.UploadImagePatched(data, sizeBytes, m_patch.data(), static_cast<uint32_t>(m_patch.size()));
                const uint32_t count = static_cast<uint32_t>(m_patch.size());
                const size_t pbytes = static_cast<size_t>(count) * 4u;
                const size_t dataAt = 8u, patchAt = dataAt + ((static_cast<size_t>(sizeBytes) + 7u) & ~size_t{7u});
                uint8_t *d = begin(RecordedCall::UploadImagePatched, static_cast<uint32_t>(patchAt + pbytes));
                std::memcpy(d, &sizeBytes, 4);
                std::memcpy(d + 4, &count, 4);
                std::memcpy(d + dataAt, data, sizeBytes);
                std::memset(d + dataAt + sizeBytes, 0, patchAt - dataAt - sizeBytes);
                if (pbytes)
                    std::memcpy(d + patchAt, m_patch.data(), pbytes);
                return;
            }
            if (!out)
                return m_target.UploadImage(data, sizeBytes);
            put(begin(RecordedCall::UploadImage, sizeBytes), data, sizeBytes);
        }
        void Flush() override
        {
            if (!out)
                return m_target.Flush();
            begin(RecordedCall::Flush, 0u);
        }
        void SubmitModelBlock(const void *block, uint32_t sizeBytes) override
        {
            if (!out)
                return m_target.SubmitModelBlock(block, sizeBytes);
            put(begin(RecordedCall::ModelBlock, sizeBytes), block, sizeBytes);
        }
        void SubmitModelDraw(const GSDrawState &state, uint64_t stateGen, uint32_t passAndFog) override
        {
            if (!out)
                return m_target.SubmitModelDraw(state, stateGen, passAndFog);
            uint8_t *d = begin(RecordedCall::ModelDraw, kSeriesHead);
            std::memcpy(d, &state, sizeof(state));
            std::memset(d + sizeof(state), 0, kGenAt - sizeof(state));
            std::memcpy(d + kGenAt, &stateGen, sizeof(stateGen));
            std::memcpy(d + kCountAt, &passAndFog, sizeof(passAndFog));
            std::memset(d + kPerAt, 0, kSeriesHead - kPerAt);
        }
        void SubmitModelGroup(const void *block, uint32_t sizeBytes) override
        {
            if (!out)
                return m_target.SubmitModelGroup(block, sizeBytes);
            put(begin(RecordedCall::ModelGroup, sizeBytes), block, sizeBytes);
        }
        void EndModelGroup() override
        {
            if (!out)
                return m_target.EndModelGroup();
            begin(RecordedCall::ModelGroupEnd, 0u);
        }
        bool WantsModelMaterials() const override { return m_target.WantsModelMaterials(); }
        void DefineModelMaterial(uint32_t id, const void *ops, uint32_t sizeBytes) override
        {
            if (!out)
                return m_target.DefineModelMaterial(id, ops, sizeBytes);
            uint8_t *d = begin(RecordedCall::ModelMaterialDefine, 8u + sizeBytes);
            const uint32_t head[2] = {id, 0u};
            std::memcpy(d, head, 8);
            std::memcpy(d + 8, ops, sizeBytes);
        }
        void SubmitModelMaterial(const void *block, uint32_t sizeBytes, uint32_t id, uint64_t genBase) override
        {
            if (!out)
                return m_target.SubmitModelMaterial(block, sizeBytes, id, genBase);
            uint8_t *d = begin(RecordedCall::ModelMaterial, 16u + sizeBytes);
            const uint32_t head[2] = {id, 0u};
            std::memcpy(d, &genBase, 8);
            std::memcpy(d + 8, head, 8);
            std::memcpy(d + 16, block, sizeBytes);
        }
        void TextureFlush() override
        {
            if (!out)
                return m_target.TextureFlush();
            begin(RecordedCall::TextureFlush, 0u);
        }
        void NativeMarker(uint64_t value) override
        {
            if (!out)
                return m_target.NativeMarker(value);
            // [legendia] The markers followed here as the renderer follows them (gs/pc/fx/native_fx.cpp nativeMarker):
            // between a kind 6 begin and its end the renderer draws the effect itself and wants none of its draws.
            if (fxMarkerSkip != 0u)
                --fxMarkerSkip; // (an end marker's operation words)
            else if ((value >> 48) == ps2x::nativefx::kMagic)
            {
                const uint32_t kind = static_cast<uint32_t>((value >> 40) & 0xFFu);
                if (kind == ps2x::nativefx::kBeginNative)
                    fxDrop = m_target.DropsNativeFxDraws();
                else if (kind == ps2x::nativefx::kBegin || kind == ps2x::nativefx::kCopyBegin)
                    fxDrop = false;
                else if (kind == ps2x::nativefx::kEnd)
                {
                    fxDrop = false;
                    fxMarkerSkip = 2u + 3u * static_cast<uint32_t>((value >> 32) & 0xFFu);
                }
                else if (kind == ps2x::nativefx::kCopyEnd)
                    fxMarkerSkip = 2u;
                else if (kind == ps2x::nativefx::kOpEnd)
                {
                    fxDrop = false;
                    fxMarkerSkip = static_cast<uint32_t>((value >> 32) & 0xFFu);
                }
            }
            put(begin(RecordedCall::NativeMarker, sizeof(value)), &value, sizeof(value));
        }
        void Sync(GSSyncReason reason) override
        {
            if (!out)
                return m_target.Sync(reason);
            put(begin(RecordedCall::Sync, sizeof(reason)), &reason, sizeof(reason));
        }
        // Calls with a result: only while setting up (the frontend makes none while it decodes packets).
        PresentationFrame Present(const GSPresentationRequest &request) override { direct("Present"); return m_target.Present(request); }
        bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override { direct("ClearFramebuffer"); return m_target.ClearFramebuffer(context, rgba); }
        uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override { direct("ConsumeLocalToHostBytes"); return m_target.ConsumeLocalToHostBytes(dst, maxBytes); }
        uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override { direct("ReadVram"); return m_target.ReadVram(psm, base, bw, x, y); }
        void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override { direct("WriteVram"); m_target.WriteVram(psm, base, bw, x, y, value); }
        void SnapshotVram(std::vector<uint8_t> &o) const override { direct("SnapshotVram"); m_target.SnapshotVram(o); }
        GSTransferSnapshot GetTransferSnapshot() const override { direct("GetTransferSnapshot"); return m_target.GetTransferSnapshot(); }

        // The worker: makes the recorded calls on the renderer.
        static void play(GSRasterBackend &r, const uint8_t *p, size_t n, std::vector<GSVertex> &scratch)
        {
            static thread_local std::vector<GSPrimGeom> geomScratch; // (the worker's; kept between calls)
            ps2x::pc_renderer::PcTsc tsc_(ps2x::pc_renderer::PcTsc::kPlay);
            size_t at = 0;
            while (at < n)
            {
                const auto call = static_cast<RecordedCall>(p[at]);
                uint32_t size;
                std::memcpy(&size, p + at + 1u, sizeof(size));
                const uint8_t *d = p + at + kHead;
                at += kHead + ((static_cast<size_t>(size) + 7u) & ~size_t{7u});
                switch (call)
                {
                case RecordedCall::Submit:
                {
                    GSPrimitiveBatch b;
                    std::memcpy(&b, d, sizeof(b));
                    r.Submit(b);
                    break;
                }
                case RecordedCall::SubmitSeries:
                case RecordedCall::SubmitSeriesGeometry:
                {
                    // The state, the vertices and the geometry copied out in one sweep first: the renderer reads them
                    // many times per primitive, and reading them in place (lines another core just wrote) made the
                    // worker slower (measured with scripts/perf/sampler/threadshare.py).
                    GSDrawState state;
                    uint64_t gen;
                    uint32_t count;
                    std::memcpy(&state, d, sizeof(state));
                    std::memcpy(&gen, d + kGenAt, sizeof(gen));
                    std::memcpy(&count, d + kCountAt, sizeof(count));
                    const uint8_t per = d[kPerAt];
                    const size_t nv = static_cast<size_t>(count) * per;
                    scratch.resize(nv);
                    std::memcpy(scratch.data(), d + kSeriesHead, nv * sizeof(GSVertex));
                    if (call == RecordedCall::SubmitSeriesGeometry)
                    {
                        geomScratch.resize(count);
                        const size_t gbytes = static_cast<size_t>(count) * sizeof(GSPrimGeom);
                        std::memcpy(geomScratch.data(), d + kSeriesHead + nv * sizeof(GSVertex), gbytes);
                        // The drawn vertices are read once (copied into the draw batch), so in place.
                        const size_t pbytes = r.SeriesVertexBytes(state, count, per);
                        r.SubmitSeriesGeometry(state, gen, scratch.data(), count, per, geomScratch.data(),
                                               pbytes ? d + kSeriesHead + nv * sizeof(GSVertex) + gbytes : nullptr);
                    }
                    else
                        r.SubmitSeries(state, gen, scratch.data(), count, per);
                    break;
                }
                case RecordedCall::ModelBlock:
                    r.SubmitModelBlock(d, size);
                    break;
                case RecordedCall::ModelGroup:
                    r.SubmitModelGroup(d, size);
                    break;
                case RecordedCall::ModelGroupEnd:
                    r.EndModelGroup();
                    break;
                case RecordedCall::ModelMaterialDefine:
                {
                    uint32_t id;
                    std::memcpy(&id, d, 4);
                    r.DefineModelMaterial(id, d + 8, static_cast<uint32_t>(size - 8u));
                    break;
                }
                case RecordedCall::ModelMaterial:
                {
                    uint64_t genBase;
                    uint32_t id;
                    std::memcpy(&genBase, d, 8);
                    std::memcpy(&id, d + 8, 4);
                    r.SubmitModelMaterial(d + 16, static_cast<uint32_t>(size - 16u), id, genBase);
                    break;
                }
                case RecordedCall::ModelDraw:
                {
                    GSDrawState state;
                    uint64_t gen;
                    uint32_t passAndFog;
                    std::memcpy(&state, d, sizeof(state));
                    std::memcpy(&gen, d + kGenAt, sizeof(gen));
                    std::memcpy(&passAndFog, d + kCountAt, sizeof(passAndFog));
                    r.SubmitModelDraw(state, gen, passAndFog);
                    break;
                }
                case RecordedCall::LoadClut:
                {
                    GSTex0Reg tex0;
                    GSTexClutReg texclut;
                    std::memcpy(&tex0, d, sizeof(tex0));
                    std::memcpy(&texclut, d + sizeof(tex0), sizeof(texclut));
                    r.LoadClut(tex0, texclut);
                    break;
                }
                case RecordedCall::BeginTransfer:
                {
                    GSTransferCommand c;
                    std::memcpy(&c, d, sizeof(c));
                    r.BeginTransfer(c);
                    break;
                }
                case RecordedCall::UploadImage:
                    r.UploadImage(d, size);
                    break;
                case RecordedCall::UploadImagePatched:
                {
                    uint32_t bytes, count;
                    std::memcpy(&bytes, d, 4);
                    std::memcpy(&count, d + 4, 4);
                    const size_t patchAt = 8u + ((static_cast<size_t>(bytes) + 7u) & ~size_t{7u});
                    r.UploadImagePatched(d + 8, bytes, reinterpret_cast<const uint32_t *>(d + patchAt), count);
                    break;
                }
                case RecordedCall::UploadImageKept:
                {
                    const GsKeptPacket *k;
                    const GsKeptPacket::Patch *patch;
                    std::memcpy(&k, d, sizeof(k));
                    std::memcpy(&patch, d + sizeof(k), sizeof(patch));
                    r.UploadImageKept(k, patch); // (releases it)
                    break;
                }
                case RecordedCall::Flush:
                    r.Flush();
                    break;
                case RecordedCall::TextureFlush:
                    r.TextureFlush();
                    break;
                case RecordedCall::NativeMarker:
                {
                    uint64_t v;
                    std::memcpy(&v, d, sizeof(v));
                    r.NativeMarker(v);
                    break;
                }
                case RecordedCall::Sync:
                {
                    GSSyncReason reason;
                    std::memcpy(&reason, d, sizeof(reason));
                    r.Sync(reason);
                    break;
                }
                case RecordedCall::Reset:
                    r.Reset();
                    break;
                }
            }
        }

    private:
        static constexpr size_t kHead = 8u; // call, size (u32), padding: data 8-byte aligned
        static constexpr size_t kGenAt = (sizeof(GSDrawState) + 7u) & ~size_t{7u};
        static constexpr size_t kCountAt = kGenAt + 8u;
        static constexpr size_t kPerAt = kCountAt + 4u;
        static constexpr size_t kSeriesHead = kPerAt + 4u;
        GSRasterBackend &m_target;
        GSTransferCommand m_transfer{};      // [legendia] word patches (UploadImage)
        gsupload::TransferCursor m_cursor;
        gsupload::PatchBuilder m_builder;
        std::vector<uint32_t> m_patch;
        uint8_t *begin(RecordedCall call, size_t size)
        {
            const size_t at = out->size();
            const size_t padded = (size + 7u) & ~size_t{7u};
            out->resize(at + kHead + padded); // (not zeroed: GsBytes)
            uint8_t *h = out->data() + at;
            h[0] = static_cast<uint8_t>(call);
            const uint32_t s32 = static_cast<uint32_t>(size);
            std::memcpy(h + 1u, &s32, sizeof(s32));
            h[5] = h[6] = h[7] = 0u;
            if (padded != size) // the caller writes the data; its padding stays defined
                std::memset(h + kHead + size, 0, padded - size);
            return h + kHead;
        }
        static void put(uint8_t *d, const void *src, size_t n) { std::memcpy(d, src, n); }
        // [legendia] A whole transfer's pixels that came as bytes (a palette: too small for the VIF1 stage to keep; a
        // texture on a memory page the game writes all the time, which the DMA mirror does not number): kept here by
        // their content, so that they have a name as the others (gs/pc/textures/named.cpp). The menus' pictures and
        // palettes come this way. nullptr: not kept (in parts, large, or the store full of packets still in use).
        struct ContentKept
        {
            std::unique_ptr<GsKeptPacket> packet;
            uint64_t hash = 0;
        };
        std::vector<ContentKept> m_contentKept; // (open addressing by hash; a power of two)
        size_t m_contentCount = 0, m_contentBytes = 0;
        uint64_t m_contentClock = 0;
        static constexpr uint32_t kContentMaxBytes = 65536u;
        static constexpr size_t kContentSlots = 16384u, kContentCap = 24u << 20;
        GsKeptPacket *keptByContent(const uint8_t *data, uint32_t sizeBytes)
        {
            static const bool s_on = []() { const char *v = std::getenv("PS2X_TEX_BY_CONTENT"); return !v || std::atoi(v) != 0; }();
            const uint64_t pixels = static_cast<uint64_t>(m_transfer.trxreg.rrw) * m_transfer.trxreg.rrh;
            if (!s_on || sizeBytes < 16u || sizeBytes > kContentMaxBytes || m_cursor.trxX != 0u || m_cursor.trxY != 0u || !m_cursor.carry.empty() ||
                pixels * gsupload::bitsPerPixel(m_transfer.bitbltbuf.dpsm) != static_cast<uint64_t>(sizeBytes) * 8u)
                return nullptr;
            if (m_contentKept.empty())
                m_contentKept.resize(kContentSlots);
            ++m_contentClock;
            const uint64_t h = XXH3_64bits(data, sizeBytes) | 1u;
            size_t at = static_cast<size_t>(h >> 20) & (kContentSlots - 1u);
            for (uint32_t probe = 0; probe < 8u; ++probe, at = (at + 1u) & (kContentSlots - 1u))
            {
                ContentKept &e = m_contentKept[at];
                if (!e.packet)
                    break;
                if (e.hash == h && e.packet->size == sizeBytes && std::memcmp(e.packet->data.get(), data, sizeBytes) == 0)
                {
                    e.packet->usedChain = m_contentClock;
                    return e.packet.get();
                }
            }
            if (m_contentBytes > kContentCap || m_contentCount > kContentSlots / 2u)
                contentSweep();
            at = static_cast<size_t>(h >> 20) & (kContentSlots - 1u);
            for (uint32_t probe = 0; probe < 8u; ++probe, at = (at + 1u) & (kContentSlots - 1u))
            {
                ContentKept &e = m_contentKept[at];
                if (e.packet)
                    continue;
                e.packet = std::make_unique<GsKeptPacket>();
                e.packet->data.reset(new uint8_t[sizeBytes]);
                std::memcpy(e.packet->data.get(), data, sizeBytes);
                e.packet->size = sizeBytes;
                e.packet->usedChain = m_contentClock;
                e.hash = h;
                ++m_contentCount;
                m_contentBytes += sizeBytes;
                return e.packet.get();
            }
            return nullptr;
        }
        // The packets nothing holds, least recently sent first, until half the room is free. (Pixels the game makes anew
        // every frame end here.) The table is filled again from what is left, so that a probe never stops early.
        void contentSweep()
        {
            std::vector<ContentKept> left;
            std::vector<uint64_t> ages;
            for (ContentKept &e : m_contentKept)
                if (e.packet)
                    ages.push_back(e.packet->usedChain);
            std::sort(ages.begin(), ages.end());
            const uint64_t keepFrom = ages.empty() ? 0u : ages[ages.size() / 2u];
            for (ContentKept &e : m_contentKept)
            {
                if (!e.packet)
                    continue;
                if (e.packet->usedChain >= keepFrom || e.packet->uses.load(std::memory_order_acquire) != 0u)
                    left.push_back(std::move(e));
                else
                    m_contentBytes -= e.packet->size;
                e = ContentKept{};
            }
            m_contentCount = 0;
            for (ContentKept &e : left)
            {
                size_t at = static_cast<size_t>(e.hash >> 20) & (kContentSlots - 1u);
                while (m_contentKept[at].packet)
                    at = (at + 1u) & (kContentSlots - 1u);
                m_contentKept[at] = std::move(e);
                ++m_contentCount;
            }
        }
        // [legendia] Image data inside a kept packet (gs_kept_packet.h): its word changes are worked out the first time
        // it is sent to a place, and kept with it. False: to be recorded with its bytes.
        bool uploadKept(GsKeptPacket &k, const uint8_t *data, uint32_t sizeBytes)
        {
            if (data < k.data.get() || data + sizeBytes > k.data.get() + k.size || !m_cursor.carry.empty())
                return false;
            GsKeptPacket::Patch key;
            const GSBitBltBuf &bb = m_transfer.bitbltbuf;
            key.bitblt = static_cast<uint64_t>(bb.dbp) | (static_cast<uint64_t>(bb.dbw) << 16) | (static_cast<uint64_t>(bb.dpsm) << 32);
            key.trxpos = static_cast<uint64_t>(static_cast<uint32_t>(m_transfer.trxpos.dsax)) | (static_cast<uint64_t>(static_cast<uint32_t>(m_transfer.trxpos.dsay)) << 32);
            key.trxreg = static_cast<uint64_t>(m_transfer.trxreg.rrw) | (static_cast<uint64_t>(m_transfer.trxreg.rrh) << 32);
            key.start = static_cast<uint64_t>(m_cursor.trxX) | (static_cast<uint64_t>(m_cursor.trxY) << 32);
            key.at = static_cast<uint32_t>(data - k.data.get());
            key.bytes = sizeBytes;
            const GsKeptPacket::Patch *patch = nullptr;
            for (const auto &p : k.patches)
                if (*p == key)
                    patch = p.get();
            if (!patch && k.patches.size() >= GsKeptPacket::kMaxPatches)
                return false;
            const gsupload::Chunk c = m_cursor.next(m_transfer, data, sizeBytes);
            static const bool s_check = std::getenv("PS2X_TEX_BY_REF_CHECK") != nullptr;
            if (patch && s_check)
            {
                static uint64_t s_n = 0, s_bad = 0;
                m_builder.build(m_transfer, c, m_patch);
                if (m_patch != patch->words && s_bad++ < 20u)
                    std::fprintf(stderr, "[tex by ref] MISMATCH dbp=%u psm=%x bytes=%u\n", bb.dbp, bb.dpsm, sizeBytes);
                if ((++s_n % 20000u) == 0u)
                    std::fprintf(stderr, "[tex by ref] checked=%llu mismatches=%llu\n", static_cast<unsigned long long>(s_n), static_cast<unsigned long long>(s_bad));
            }
            if (!patch)
            {
                auto p = std::make_unique<GsKeptPacket::Patch>(key);
                m_builder.build(m_transfer, c, m_patch);
                p->words = m_patch;
                static uint64_t s_id = 0; // (the decode thread's)
                p->id = ++s_id;
                patch = p.get();
                k.patches.push_back(std::move(p));
            }
            const GsKeptPacket *const kp = &k;
            uint8_t *d = begin(RecordedCall::UploadImageKept, sizeof(kp) + sizeof(patch));
            std::memcpy(d, &kp, sizeof(kp));
            std::memcpy(d + sizeof(kp), &patch, sizeof(patch));
            k.hold(); // (play releases it)
            return true;
        }
        void direct(const char *what) const
        {
            if (out)
                std::fprintf(stderr, "[gs pc] decode thread: %s called while recording (made at once, out of order)\n", what);
        }
    };

#if PS2X_HOST_SDL3
    // [legendia] docs/plan.md phase 1c: the swapchain on the host's SDL3 window, for Granite's WSI.
    class SdlPlatform final : public Vulkan::WSIPlatform
    {
    public:
        explicit SdlPlatform(SDL_Window *window) : m_window(window) {}

        VkSurfaceKHR create_surface(VkInstance instance, VkPhysicalDevice) override
        {
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (!SDL_Vulkan_CreateSurface(m_window, instance, nullptr, &surface))
                std::fprintf(stderr, "[gs parallel] SDL_Vulkan_CreateSurface: %s\n", SDL_GetError());
            return surface;
        }
        std::vector<const char *> get_instance_extensions() override
        {
            Uint32 count = 0;
            const char *const *ext = SDL_Vulkan_GetInstanceExtensions(&count);
            return std::vector<const char *>(ext, ext + count);
        }
        uint32_t get_surface_width() override { return size().first; }
        uint32_t get_surface_height() override { return size().second; }
        bool alive(Vulkan::WSI &) override { return true; }
        void poll_input() override {}
        void poll_input_async(Granite::InputTrackerHandler *) override {}

        // Called before each frame: a new window size recreates the swapchain.
        void checkResize()
        {
            const auto s = size();
            if (s.first != 0u && s.second != 0u && (s.first != current_swapchain_width || s.second != current_swapchain_height))
                resize = true;
        }

    private:
        std::pair<uint32_t, uint32_t> size() const
        {
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(m_window, &w, &h);
            return {static_cast<uint32_t>(std::max(w, 1)), static_cast<uint32_t>(std::max(h, 1))};
        }
        SDL_Window *m_window;
    };
#endif
}
using namespace gs_parallel_detail;
