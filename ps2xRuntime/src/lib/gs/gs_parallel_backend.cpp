// [legendia] docs/plan.md phase 1b: paraLLEl-GS as the GS backend (see gs_parallel_backend.h).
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
#if PS2X_HAS_PC_RENDERER
#include "pc_copy_vert.h"      // [legendia] the encounters-off icon over the presented frame (present)
#include "overlay_icon_frag.h"
#include "../legendia/encounter_icon.h"
#endif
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

std::atomic<uint64_t> g_legendiaPresentMaxUs{0}, g_legendiaPresentLate{0}; // [legendia] see present()

namespace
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

struct GSParallelBackend::Impl
{
    // Worker-owned. With a window, Granite's WSI owns the device and the worker presents every scanout to the
    // swapchain; without one (headless) there is no swapchain.
    Vulkan::ContextHandle context;
    std::unique_ptr<Vulkan::Device> ownDevice;
    Vulkan::Device *device = nullptr;
    std::unique_ptr<Vulkan::WSIPlatform> platform;
    std::unique_ptr<Vulkan::WSI> wsi;
    void *presentWindow = nullptr;
    // CPU copies of the scanout, for Present (screenshots, PS2X_SCREENSHOT_EVERY) or when nothing is presented.
    bool readbackFrames = true;
    std::unique_ptr<ParallelGS::GSInterface> iface;
    // [legendia] Frame interpolation (legendia/frame_interpolation.h): the shadow GS renders the in-between picture.
    std::unique_ptr<ParallelGS::GSInterface> shadow;
    Vulkan::BufferHandle readback;

    // [legendia] The shadow GS on its own thread (Granite thread index 1): paraLLEl-GS's CPU work for both pictures on
    // one worker saturated it at 4x (the town and the battle intro fell to ~48 vblanks/s). It gets its packets and the
    // vsyncs in its own queue; at each vsync the main worker waits for the shadow's scanout, presents, advances the
    // device's frame context and then lets the shadow thread go on (it holds no open command buffer while waiting).
    struct ShadowThread
    {
        std::thread thread;
        std::mutex mutex;
        std::condition_variable wake, sync;
        GsBytes queue;
        bool stop = false;
        uint64_t vsyncsDone = 0, released = 0;
        ParallelGS::ScanoutResult result{};
    } sh;
    uint64_t mainVsyncs = 0;
    int64_t latencyNs = 0;     // vsync queued -> presented (worker), PS2X_GS_PARALLEL_LOG
    uint64_t latencyCount = 0;
    std::atomic<uint64_t> shadowBusyNs{0}, mainWaitNs{0}; // PS2X_GS_PARALLEL_LOG

    void putShadow(CommandType type, const void *a, size_t aSize, const void *b = nullptr, size_t bSize = 0)
    {
        {
            std::lock_guard<std::mutex> lock(sh.mutex);
            const size_t at = sh.queue.size();
            sh.queue.resize(at + 1u + sizeof(uint32_t) + aSize + bSize);
            sh.queue[at] = static_cast<uint8_t>(type);
            const uint32_t size = static_cast<uint32_t>(aSize + bSize);
            std::memcpy(sh.queue.data() + at + 1u, &size, sizeof(size));
            if (aSize)
                std::memcpy(sh.queue.data() + at + 5u, a, aSize);
            if (bSize)
                std::memcpy(sh.queue.data() + at + 5u + aSize, b, bSize);
        }
        sh.wake.notify_one();
    }

    static ParallelGS::VSyncInfo makeVsyncInfo(uint8_t field)
    {
        ParallelGS::VSyncInfo info{};
        info.phase = field;
        info.dst_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        info.dst_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        info.dst_access = VK_ACCESS_2_TRANSFER_READ_BIT;
        info.force_progressive = true;
        info.anti_blur = true;
        // [legendia] legendia.ini [graphics] resolution = 2: scan out at twice the resolution from the super samples
        // (paraLLEl-GS needs at least 4x super-sampling, which the settings guarantee).
        static const bool s_hires = std::getenv("PS2X_GS_HIRES") != nullptr;
        info.high_resolution_scanout = s_hires;
        // [legendia] resolution = 4: 4x scanout from 16 ordered samples (our sample_circuit path).
        static const bool s_hires4 = std::getenv("PS2X_GS_HIRES4") != nullptr;
        info.high_resolution_scanout_x4 = s_hires4;
        return info;
    }

    void shadowLoop()
    {
        Util::register_thread_index(1u);
        GsBytes work;
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lock(sh.mutex);
                sh.wake.wait(lock, [&]() { return !sh.queue.empty() || sh.stop; });
                if (sh.stop)
                    break;
                work.swap(sh.queue);
                sh.queue.clear();
            }
            auto t0 = std::chrono::steady_clock::now();
            for (size_t at = 0; at < work.size();)
            {
                const auto type = static_cast<CommandType>(work[at]);
                uint32_t size;
                std::memcpy(&size, work.data() + at + 1u, sizeof(size));
                const uint8_t *payload = work.data() + at + 5u;
                at += 5u + size;
                if (type == CommandType::TransferShadow)
                    shadow->gif_transfer(2u, payload, size);
                else if (type == CommandType::VSync)
                {
                    auto &priv = shadow->get_priv_register_state();
                    std::memcpy(&priv, payload, sizeof(priv));
                    shadow->flush();
                    ParallelGS::ScanoutResult result = shadow->vsync(makeVsyncInfo(payload[sizeof(priv)]));
                    shadowBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - t0).count()));
                    std::unique_lock<std::mutex> lock(sh.mutex);
                    sh.result = result;
                    const uint64_t mine = ++sh.vsyncsDone;
                    sh.sync.notify_all();
                    sh.sync.wait(lock, [&]() { return sh.released >= mine || sh.stop; });
                    if (sh.stop)
                        return;
                    t0 = std::chrono::steady_clock::now();
                }
            }
            shadowBusyNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - t0).count()));
            work.clear();
        }
    }

    std::thread worker;
    bool started = false;
    bool startOk = false;

    // Producer -> worker queue: commands as bytes (type, payload), swapped out by the worker.
    mutable std::mutex mutex;
    std::condition_variable wake;    // worker waits for work
    std::condition_variable drained; // producers wait for room or for a task to finish
    // [legendia] Vsyncs queued but not presented yet. The producer waits when this many are ahead, so the picture can
    // never trail the game by more than that (with frame interpolation at 4x the worker could fall ~20 vsyncs, a
    // third of a second, behind while the 64 MB byte limit was still far away).
    static constexpr uint32_t kMaxVsyncsAhead = 2u;
    uint32_t vsyncsQueued = 0; // guarded by mutex
    std::atomic<uint64_t> vsyncWaitNs{0}; // PS2X_GS_PARALLEL_LOG
    GsBytes queue;
    std::vector<std::function<void()>> tasks;
    uint64_t tasksQueued = 0, tasksDone = 0;
    bool stop = false;
    bool workerSleeping = false; // [legendia] the worker waits on `wake` (guarded by mutex)

    // Latest scanout, published by the worker after each vblank.
    std::mutex frameMutex;
    std::vector<uint8_t> framePixels;
    uint32_t frameWidth = 0, frameHeight = 0;

    uint8_t *hostVram = nullptr;

    struct
    {
        uint64_t vsyncs = 0, reportVsyncs = 0, packets = 0;
        double bytes = 0, busy = 0;
        std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    } stats; // worker only

    void put(CommandType type, const void *a, size_t aSize, const void *b = nullptr, size_t bSize = 0)
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (queue.size() >= kMaxQueuedBytes && !stop)
        {
            const auto waitStart = std::chrono::steady_clock::now();
            drained.wait(lock, [&]() { return queue.size() < kMaxQueuedBytes || stop; });
            fullWaits.fetch_add(1u, std::memory_order_relaxed);
            fullWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count()), std::memory_order_relaxed);
        }
        const size_t at = queue.size();
        queue.resize(at + 1u + sizeof(uint32_t) + aSize + bSize);
        queue[at] = static_cast<uint8_t>(type);
        const uint32_t size = static_cast<uint32_t>(aSize + bSize);
        std::memcpy(queue.data() + at + 1u, &size, sizeof(size));
        if (aSize)
            std::memcpy(queue.data() + at + 5u, a, aSize);
        if (bSize)
            std::memcpy(queue.data() + at + 5u + aSize, b, bSize);
        // [legendia] Packets (also the main/shadow-only ones of frame interpolation) wake the worker only in bulk; waking
        // it for every TransferMain packet made the feed thread's work double.
        const bool isTransfer = type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow ||
                                type == CommandType::Model || type == CommandType::TransferKept;
        const bool notify = workerSleeping && (queue.size() >= kWakeBytes || !isTransfer);
        lock.unlock();
        if (notify)
            wake.notify_one();
    }

    // Runs fn on the worker after everything queued before it, and waits for it.
    // [legendia] PS2X_GS_PARALLEL_LOG: time the EE thread spends blocked on the worker, per call site and in put()'s
    // backpressure, reported with the worker's load.
    mutable std::atomic<uint64_t> syncCalls{0}, syncNs{0}, fullWaits{0}, fullWaitNs{0};
    mutable std::mutex syncSiteMutex;
    mutable std::map<uint32_t, std::pair<uint64_t, uint64_t>> syncSites; // line -> calls, ns

    void runSync(std::function<void()> fn, std::source_location where = std::source_location::current()) const
    {
        const auto syncStart = std::chrono::steady_clock::now();
        struct Account
        {
            const Impl *self;
            std::chrono::steady_clock::time_point start;
            uint32_t line;
            ~Account()
            {
                const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
                self->syncCalls.fetch_add(1u, std::memory_order_relaxed);
                self->syncNs.fetch_add(ns, std::memory_order_relaxed);
                std::lock_guard<std::mutex> l(self->syncSiteMutex);
                auto &e = self->syncSites[line];
                ++e.first;
                e.second += ns;
            }
        } account{this, syncStart, where.line()};
        auto *self = const_cast<Impl *>(this);
        uint64_t ticket;
        {
            std::lock_guard<std::mutex> lock(self->mutex);
            self->tasks.push_back(std::move(fn));
            ticket = ++self->tasksQueued;
            const uint32_t index = static_cast<uint32_t>(self->tasks.size() - 1u);
            const size_t at = self->queue.size();
            self->queue.resize(at + 1u + sizeof(uint32_t) + sizeof(uint32_t));
            self->queue[at] = static_cast<uint8_t>(CommandType::Task);
            const uint32_t size = sizeof(uint32_t);
            std::memcpy(self->queue.data() + at + 1u, &size, sizeof(size));
            std::memcpy(self->queue.data() + at + 5u, &index, sizeof(index));
        }
        self->wake.notify_one();
        std::unique_lock<std::mutex> lock(self->mutex);
        self->drained.wait(lock, [&]() { return self->tasksDone >= ticket || self->stop; });
    }

    // [legendia] The Vulkan pipeline cache on disk (PS2X_PIPELINE_CACHE, default cache/pipeline_cache.bin in the working
    // directory: the play folder). The driver compiles a pipeline the first time a combination of shaders and state is
    // used, about 50 ms each on the worker (sound and picture stall on loading a save and entering a battle); with
    // the cache that happens once per shader version, not every session. Saved when it has grown (checked every
    // 600 vsyncs) and at exit, through a temporary file. A seed next to it (pipeline_seed.bin: a cache warmed on this
    // machine by replaying a session, put there when the play folder is updated) is merged in, so the first session
    // with new shaders does not stall either.
    std::filesystem::path pipelineCachePath;
    size_t pipelineCacheSaved = 0;
    uint64_t pipelineCacheVsyncs = 0;
    void loadPipelineCache()
    {
        const char *e = std::getenv("PS2X_PIPELINE_CACHE");
        if (e && e[0] == '0' && e[1] == 0)
            return;
        std::error_code ec;
        pipelineCachePath = e ? std::filesystem::path(e) : std::filesystem::current_path(ec) / "cache" / "pipeline_cache.bin";
        auto readFile = [](const std::filesystem::path &path)
        {
            std::vector<uint8_t> d;
            std::ifstream in(path, std::ios::binary);
            if (in)
                d.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            return d;
        };
        std::vector<uint8_t> data = readFile(pipelineCachePath);
        const std::vector<uint8_t> seed = readFile(pipelineCachePath.parent_path() / "pipeline_seed.bin");
        if (!seed.empty())
        {
            // Both into Vulkan pipeline caches, merged; a blob from another driver or GPU makes an empty cache. Granite's
            // file is the device's pipeline cache UUID, a hash of the data, then the Vulkan data (Device::
            // get_pipeline_cache_data).
            const VolkDeviceTable &t = device->get_device_table();
            const VkDevice vkDevice = device->get_device();
            const uint8_t *uuid = device->get_gpu_properties().pipelineCacheUUID;
            constexpr size_t kHead = VK_UUID_SIZE + sizeof(Util::Hash);
            auto make = [&](const std::vector<uint8_t> &d)
            {
                VkPipelineCacheCreateInfo info = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
                if (d.size() > kHead && std::memcmp(d.data(), uuid, VK_UUID_SIZE) == 0)
                {
                    info.initialDataSize = d.size() - kHead;
                    info.pInitialData = d.data() + kHead;
                }
                VkPipelineCache c = VK_NULL_HANDLE;
                if (t.vkCreatePipelineCache(vkDevice, &info, nullptr, &c) != VK_SUCCESS)
                {
                    info.initialDataSize = 0;
                    info.pInitialData = nullptr;
                    t.vkCreatePipelineCache(vkDevice, &info, nullptr, &c);
                }
                return c;
            };
            VkPipelineCache mine = make(data), seeded = make(seed);
            if (mine != VK_NULL_HANDLE && seeded != VK_NULL_HANDLE && t.vkMergePipelineCaches(vkDevice, mine, 1, &seeded) == VK_SUCCESS)
            {
                size_t size = 0;
                if (t.vkGetPipelineCacheData(vkDevice, mine, &size, nullptr) == VK_SUCCESS && size)
                {
                    std::vector<uint8_t> merged(kHead + size);
                    if (t.vkGetPipelineCacheData(vkDevice, mine, &size, merged.data() + kHead) == VK_SUCCESS)
                    {
                        merged.resize(kHead + size);
                        std::memcpy(merged.data(), uuid, VK_UUID_SIZE);
                        Util::Hasher h;
                        h.data(merged.data() + kHead, size);
                        const Util::Hash hash = h.get();
                        std::memcpy(merged.data() + VK_UUID_SIZE, &hash, sizeof(hash));
                        data.swap(merged);
                    }
                }
            }
            if (mine != VK_NULL_HANDLE)
                t.vkDestroyPipelineCache(vkDevice, mine, nullptr);
            if (seeded != VK_NULL_HANDLE)
                t.vkDestroyPipelineCache(vkDevice, seeded, nullptr);
        }
        bool ok = device->init_pipeline_cache(data.empty() ? nullptr : data.data(), data.size());
        if (!ok && !data.empty())
            ok = device->init_pipeline_cache(nullptr, 0); // a cache from another driver or GPU: start over
        if (!ok)
        {
            pipelineCachePath.clear();
            return;
        }
        pipelineCacheSaved = seed.empty() ? device->get_pipeline_cache_size() : 0; // merged: saved at the next check
        std::fprintf(stderr, "[gs parallel] pipeline cache %s: %zu bytes (seed %zu)\n", pipelineCachePath.string().c_str(), data.size(), seed.size());
    }
    // [legendia] The PC renderer's pipeline states (GSPcBackend::WarmPipelines): pipeline_states.txt next to the cache,
    // one state per line (hex), the ones this machine's sessions have used, plus pipeline_states_seed.txt (collected by
    // replaying recordings, put there when the play folder is updated). At start every listed state's pipeline is
    // compiled in the background; the cache only makes a compile fast, the list makes it happen before the game needs it.
    void loadPipelineStates()
    {
#if PS2X_HAS_PC_RENDERER
        if (!pcBackend)
            return;
        if (pipelineCachePath.empty())
            return pcBackend->WarmPipelines({}); // (the pipelines every session needs, before the first frame)
        std::vector<uint64_t> states; // (bits 32-63: a draw variant of the state, GSPcBackend::WarmPipelines)
        for (const char *name : {"pipeline_states.txt", "pipeline_states_seed.txt"})
        {
            std::ifstream in(pipelineCachePath.parent_path() / name);
            std::string line;
            while (std::getline(in, line))
            {
                char *end = nullptr;
                const unsigned long long v = std::strtoull(line.c_str(), &end, 16);
                if (end != line.c_str())
                    states.push_back(static_cast<uint64_t>(v));
            }
        }
        pcBackend->WarmPipelines(states);
        // [legendia] The target image sizes (GSPcBackend::SetTargetImageList), one "%llx" entry per line: this machine's
        // sessions' (target_images.txt) and the recordings' (target_images_seed.txt, put there when the play folder is
        // updated, scripts/play/warm_cache.sh), so even the first scene change after an update allocates none.
        std::vector<uint64_t> images;
        for (const char *name : {"target_images.txt", "target_images_seed.txt"})
        {
            std::ifstream in(pipelineCachePath.parent_path() / name);
            std::string line;
            while (std::getline(in, line))
            {
                char *end = nullptr;
                const unsigned long long v = std::strtoull(line.c_str(), &end, 16);
                if (end != line.c_str())
                    images.push_back(static_cast<uint64_t>(v));
            }
        }
        pcBackend->SetTargetImageList(images);
#endif
    }
    void saveTargetImages()
    {
#if PS2X_HAS_PC_RENDERER
        if (pipelineCachePath.empty() || !pcBackend || !pcBackend->TargetImagesChanged())
            return;
        const std::vector<uint64_t> images = pcBackend->UsedTargetImages();
        std::error_code ec;
        std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
        const std::filesystem::path path = pipelineCachePath.parent_path() / "target_images.txt", tmp = path.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            if (!out)
                return;
            char buf[24];
            for (uint64_t v : images)
            {
                std::snprintf(buf, sizeof(buf), "%llx", static_cast<unsigned long long>(v));
                out << buf << '\n';
            }
            if (!out)
                return;
        }
        std::filesystem::rename(tmp, path, ec);
#endif
    }
    void savePipelineStates()
    {
#if PS2X_HAS_PC_RENDERER
        if (pipelineCachePath.empty() || !pcBackend || !pcBackend->PipelineStatesChanged())
            return;
        const std::vector<uint64_t> states = pcBackend->UsedPipelineStates();
        std::error_code ec;
        std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
        const std::filesystem::path path = pipelineCachePath.parent_path() / "pipeline_states.txt", tmp = path.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            if (!out)
                return;
            char buf[24];
            for (uint64_t v : states)
            {
                std::snprintf(buf, sizeof(buf), "%08llx\n", static_cast<unsigned long long>(v));
                out << buf;
            }
            if (!out)
                return;
        }
        std::filesystem::rename(tmp, path, ec);
#endif
    }
    // The save itself (variant pipelines merged in, the cache's data read out and written) runs on a thread of its own:
    // the data is the whole cache (~14 MB in the play folder), and reading and writing it on the worker took 18 ms or
    // more, a dropped frame each time the cache had grown (since the draw variants, every time variants compiled in the
    // background were ready). The state list (renderer data, a few KB) stays on the worker. At exit it is done here,
    // after the last background save.
    std::thread pipelineSaveThread;
    std::atomic<bool> pipelineSaveBusy{false};
    void savePipelineCache(bool force)
    {
        if (pipelineCachePath.empty() || !device)
            return;
        if (!force && ++pipelineCacheVsyncs % 600u != 0u)
            return;
#if PS2X_HAS_PC_RENDERER
        if (force && pcBackend)
            pcBackend->FinishPipelineWarm(); // its pipelines go into the cache saved now
#endif
        savePipelineStates();
        saveTargetImages();
        if (force)
        {
            if (pipelineSaveThread.joinable())
                pipelineSaveThread.join();
            writePipelineCache();
            return;
        }
        if (pipelineSaveBusy.load(std::memory_order_acquire))
            return;
        if (pipelineSaveThread.joinable())
            pipelineSaveThread.join(); // (finished)
        pipelineSaveBusy.store(true, std::memory_order_relaxed);
        pipelineSaveThread = std::thread([this]()
                                         {
                                             writePipelineCache();
                                             pipelineSaveBusy.store(false, std::memory_order_release);
                                         });
    }
    void writePipelineCache() // (the save thread, or the worker at exit)
    {
#if PS2X_HAS_PC_RENDERER
        if (pcBackend)
            pcBackend->MergeVariantPipelines();
#endif
        const size_t size = device->get_pipeline_cache_size();
        if (size == 0 || size == pipelineCacheSaved)
            return;
        std::vector<uint8_t> data(size);
        if (!device->get_pipeline_cache_data(data.data(), size))
            return;
        std::error_code ec;
        std::filesystem::create_directories(pipelineCachePath.parent_path(), ec);
        const std::filesystem::path tmp = pipelineCachePath.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
                return;
            out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(size));
            if (!out)
                return;
        }
        std::filesystem::rename(tmp, pipelineCachePath, ec);
        if (!ec)
            pipelineCacheSaved = size;
    }

    bool initDevice()
    {
        if (!Vulkan::Context::init_loader(nullptr))
        {
            std::fprintf(stderr, "[gs parallel] no Vulkan loader\n");
            return false;
        }
        context = Util::make_handle<Vulkan::Context>();
        // [legendia] Frame interpolation: the shadow GS's thread is Granite thread index 1.
        {
            const char *r = std::getenv("PS2X_GS_RENDERER");
            pcMode = r && std::strcmp(r, "pc") == 0;
        }
        // [legendia] The PC renderer: index 1 is the texture pack's loader thread (GSPcBackend::SetLoaderThreadIndex).
        context->set_num_thread_indices(pcMode || (legendia_interp::enabled() && !std::getenv("PS2X_INTERP_NOGS")) ? 2u : 1u);
        std::vector<const char *> instanceExt, deviceExt;
#if PS2X_HOST_SDL3
        if (presentWindow)
        {
            platform = std::make_unique<SdlPlatform>(static_cast<SDL_Window *>(presentWindow));
            instanceExt = platform->get_instance_extensions();
            deviceExt = platform->get_device_extensions();
        }
#endif
        // [legendia] The PC renderer without VK_EXT_descriptor_heap: through it, a depth view of its D32S8 images
        // (depth targets with the DATE stencil) sampled as 0 on the RX 7900 XTX (driver 2.0.416, Granite's heap path:
        // the descriptor written from the view's create info); descriptor buffers sample them right, at the same CPU cost
        // (gs_compare, runs/gsdump_song). paraLLEl-GS keeps the heap.
        if (!context->init_instance_and_device(instanceExt.data(), static_cast<uint32_t>(instanceExt.size()), deviceExt.data(),
                                               static_cast<uint32_t>(deviceExt.size()),
                                               Vulkan::CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT |
                                                   (pcMode ? 0u : Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_HEAP_BIT) |
                                                   Vulkan::CONTEXT_CREATION_ENABLE_DESCRIPTOR_BUFFER_BIT))
        {
            std::fprintf(stderr, "[gs parallel] cannot create a Vulkan device\n");
            return false;
        }
        if (platform)
        {
            wsi = std::make_unique<Vulkan::WSI>();
            wsi->set_platform(platform.get());
            // The scanout is UNORM; an sRGB backbuffer would re-encode it when blitting (too bright).
            wsi->set_backbuffer_format(Vulkan::BackbufferFormat::UNORM);
            wsi->set_extra_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            // [legendia] PS2X_GS_PRESENT=fifo|mailbox. FIFO blocks this thread at every present until the display
            // takes the image; the runtime paces the game itself, so that wait only steals time from the next frame.
            {
                const char *mode = std::getenv("PS2X_GS_PRESENT");
                const bool fifo = !mode || std::strcmp(mode, "mailbox") != 0;
                wsi->set_present_mode(fifo ? Vulkan::PresentMode::SyncToVBlank : Vulkan::PresentMode::UnlockedNoTearing);
            }
            if (!wsi->init_from_existing_context(context) || !wsi->init_device() || !wsi->init_surface_swapchain())
            {
                std::fprintf(stderr, "[gs parallel] cannot create the swapchain\n");
                return false;
            }
            device = &wsi->get_device();
            // [legendia] As the headless device: 4 frame contexts, so the CPU can record a frame while the GPU still
            // runs the previous ones (Granite's WSI default of 2 serialises CPU and GPU in heavy scenes, e.g. the field
            // outside Misty Mountains with ~1100 render passes per frame).
            device->init_frame_contexts(4);
        }
        else
        {
            ownDevice = std::make_unique<Vulkan::Device>();
            ownDevice->set_context(*context);
            ownDevice->init_frame_contexts(4);
            device = ownDevice.get();
        }
        // [legendia] PS2X_NO_FRAME_READBACK (measuring): a run without a window does not read each frame back to the CPU
        // (a copy of the whole picture and a wait for the GPU per frame, which a run with a window never does).
        readbackFrames = (!wsi && std::getenv("PS2X_NO_FRAME_READBACK") == nullptr) || std::getenv("PS2X_SCREENSHOT_EVERY") != nullptr;
        loadPipelineCache();
        if (pcMode)
            return initPc();
        ParallelGS::GSOptions opts{};
        if (const char *v = std::getenv("PS2X_GS_SSAA"))
            opts.super_sampling = static_cast<ParallelGS::SuperSampling>(std::atoi(v));
        // [legendia] With a double-resolution scanout, let render-to-texture passes keep their super samples:
        // Legendia blits its frame through a texture before scanout, which otherwise drops back to 1x.
        if (std::getenv("PS2X_GS_HIRES") && std::getenv("PS2X_GS_SSTEX"))
            opts.super_sampled_textures = true;
        // [legendia] Frame interpolation: two paraLLEl-GS instances on one device advance its frame contexts here,
        // once per vsync, after both have flushed (see GSOptions::manual_frame_contexts).
        const bool withShadow = legendia_interp::enabled() && !std::getenv("PS2X_INTERP_NOGS");
        opts.manual_frame_contexts = withShadow;
        iface = std::make_unique<ParallelGS::GSInterface>();
        if (!iface->init(device, opts))
        {
            std::fprintf(stderr, "[gs parallel] paraLLEl-GS init failed\n");
            return false;
        }
        if (withShadow)
        {
            shadow = std::make_unique<ParallelGS::GSInterface>();
            if (!shadow->init(device, opts))
            {
                std::fprintf(stderr, "[gs parallel] shadow paraLLEl-GS init failed, frame interpolation off\n");
                shadow.reset();
            }
        }
        // [legendia] PS2X_GS_PROMOTE=1: paraLLEl-GS's backbuffer promotion hack (scan out the source of an end-of-frame
        // blit instead of the blit's target), so a high-resolution scanout survives games that copy their frame.
        {
            ParallelGS::Hacks hacks{};
            hacks.backbuffer_promotion = std::getenv("PS2X_GS_PROMOTE") != nullptr;
            // [legendia] With the no-interlace patch the game's SCANMSK field copy is never shown, so it must not
            // switch paraLLEl-GS out of progressive (and high-resolution) scanout.
            hacks.ignore_complex_scanmsk = std::getenv("PS2X_PATCH_NOINTERLACE") != nullptr;
            iface->set_hacks(hacks);
            if (shadow)
                shadow->set_hacks(hacks);
        }
        std::fprintf(stderr, "[gs parallel] paraLLEl-GS on %s\n", device->get_gpu_properties().deviceName);
        return true;
    }

#if PS2X_HAS_PC_RENDERER
    // [legendia] The random-encounters-off icon (legendia/encounter_toggle.cpp): drawn over the presented frame in the
    // picture's top-right corner, so it shows whichever renderer made the frame and never enters the frame itself
    // (screenshots and picture comparisons do not see it). Sized and placed as on a 1024x768 picture: 42 pixels, 18
    // from the edges. A pass over the swapchain image (loaded), blended by the icon's alpha.
    Vulkan::Program *iconProgram = nullptr;
    Vulkan::ImageHandle iconImage;
    void drawEncounterIcon(Vulkan::CommandBuffer &cmd, int dx, int dy, int dw, int dh)
    {
        const int size = (dh * 42 + 384) / 768, margin = (dh * 18 + 384) / 768;
        if (size < 8)
            return;
        if (!iconProgram)
        {
            Vulkan::ResourceLayout vl{}, fl{};
            fl.output_mask = 0x1u;
            vl.push_constant_size = fl.push_constant_size = 16;
            fl.sets[0].sampled_image_mask = 0x1u;
            fl.sets[0].fp_mask = 0x1u;
            fl.sets[0].meta[0].array_size = 1;
            iconProgram = device->request_program(pc_copy_vert, sizeof(pc_copy_vert), overlay_icon_frag,
                                                  sizeof(overlay_icon_frag), &vl, &fl);
            const auto info = Vulkan::ImageCreateInfo::immutable_2d_image(kEncounterIconSize, kEncounterIconSize,
                                                                          VK_FORMAT_R8G8B8A8_UNORM, true);
            const Vulkan::ImageInitialData init{kEncounterIconRgba, 0, 0};
            iconImage = device->create_image(info, &init);
        }
        if (!iconProgram || !iconImage)
            return;
        const int x = dx + dw - margin - size, y = dy + margin;
        Vulkan::RenderPassInfo rp{};
        rp.num_color_attachments = 1;
        rp.color_attachments[0] = &device->get_swapchain_view();
        rp.load_attachments = 0x1u;
        rp.store_attachments = 0x1u;
        cmd.begin_render_pass(rp);
        cmd.set_opaque_state();
        cmd.set_program(iconProgram);
        cmd.set_cull_mode(VK_CULL_MODE_NONE);
        cmd.set_depth_test(false, false);
        cmd.set_blend_enable(true);
        cmd.set_blend_factors(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                              VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
        cmd.set_blend_op(VK_BLEND_OP_ADD);
        cmd.set_scissor({{x, y}, {static_cast<uint32_t>(size), static_cast<uint32_t>(size)}});
        cmd.set_texture(0, 0, iconImage->get_view(), Vulkan::StockSampler::TrilinearClamp);
        const float push[4] = {static_cast<float>(x), static_cast<float>(y), 1.0f / static_cast<float>(size),
                               1.0f / static_cast<float>(size)};
        cmd.push_constants(push, 0, sizeof(push));
        cmd.draw(3);
        cmd.end_render_pass();
    }
#endif

    // The scanout to the swapchain: cleared, then blitted at the TV picture's aspect, centred. Every mode fills the TV
    // picture (the GS spreads DISPLAY.DW over the full TV width whatever MAGH says).
    void present(const Vulkan::Image &image)
    {
#if PS2X_HOST_SDL3
        static_cast<SdlPlatform *>(platform.get())->checkResize();
#endif
        if (!wsi->begin_frame())
            return;
        auto cmd = device->request_command_buffer();
        const Vulkan::Image &target = device->get_swapchain_view().get_image();
        cmd->image_barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkClearValue black{};
        cmd->clear_image(target, black);
        cmd->image_barrier(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const float tw = static_cast<float>(target.get_width());
        const float th = static_cast<float>(target.get_height());
        // [legendia] The frame fills the TV picture: 4:3, or 16:9 with legendia.ini [graphics] widescreen = 1 (the game
        // then renders 16:9 into the same frame; PCSX2's gsaspectratio=4:3 / 16:9). Square pixels (640x448 = 1.43)
        // left bars on a 16:9 screen and made the minimap's circle wider than tall.
        static const bool s_widescreen = std::getenv("PS2X_PATCH_WIDESCREEN") != nullptr;
        float aspect = s_widescreen ? 16.0f / 9.0f : 4.0f / 3.0f;
        const int iw = static_cast<int>(image.get_width());
        const int ih = static_cast<int>(image.get_height());
        int sx0 = 0, sy0 = 0, sx1 = iw, sy1 = ih;
        // [legendia] legendia.ini [graphics] fmv_aspect, with widescreen: the movies (MOVIE.AFS, all 22 coded 640x320,
        // about 1.85:1) were made for a 4:3 TV and sit letterboxed in a 640x448 frame, so the 16:9 picture stretches
        // them sideways. 4:3 shows the movie frame as on a 4:3 TV (bars at the sides); fill shows the picture band
        // (lines 68-380 of 448; the coded picture's 4 outer lines carry block-edge grey) over the whole 16:9 screen,
        // cutting about 3.6 % off each side (the band is 1.91:1). A movie: the IPU decoded within the last half second
        // and the frame is 640 wide (the game's own frames are 512 wide). stretch (default) keeps the 16:9 stretch.
        // A letterboxed still picture (the PC renderer, Impl::letterboxPicture): 4:3 shows the frame as on a 4:3 TV;
        // fill is done where the picture is drawn.
        extern std::atomic<int> g_legendiaPicturePresents;
        const int picture = g_legendiaPicturePresents.load(std::memory_order_relaxed);
        if (picture > 0)
            g_legendiaPicturePresents.fetch_sub(1, std::memory_order_relaxed);
        if (s_widescreen && picture > 0 && fmvAspect == FmvAspect::Classic && !(frameIsMovie && iw * 4 > ih * 5))
            aspect = 4.0f / 3.0f;
        if (s_widescreen && frameIsMovie && fmvAspect != FmvAspect::Stretch && iw * 4 > ih * 5)
        {
            if (fmvAspect == FmvAspect::Classic)
                aspect = 4.0f / 3.0f;
            else
            {
                sy0 = (ih * 68 + 224) / 448;
                sy1 = (ih * 380 + 224) / 448;
                const float bandAspect = (4.0f / 3.0f) * static_cast<float>(ih) / static_cast<float>(sy1 - sy0);
                const int keepW = std::min(iw, static_cast<int>(static_cast<float>(iw) * aspect / bandAspect + 0.5f));
                sx0 = (iw - keepW) / 2;
                sx1 = sx0 + keepW;
            }
        }
        const float fitW = std::min(tw, th * aspect);
        const int dw = std::max(1, static_cast<int>(fitW + 0.5f));
        const int dh = std::max(1, static_cast<int>(fitW / aspect + 0.5f));
        const int dx = (static_cast<int>(tw) - dw) / 2;
        const int dy = (static_cast<int>(th) - dh) / 2;
        cmd->blit_image(target, image, {dx, dy, 0}, {dw, dh, 1}, {sx0, sy0, 0}, {sx1 - sx0, sy1 - sy0, 1}, 0, 0, 0, 0, 1,
                        VK_FILTER_LINEAR);
#if PS2X_HAS_PC_RENDERER
        extern bool legendiaEncounterIconVisible();
        const bool icon = legendiaEncounterIconVisible();
#else
        const bool icon = false;
#endif
        // (With the icon, its pass loads the swapchain image in the swapchain's layout: the blit is made visible to it.)
        cmd->image_barrier(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           icon ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_2_NONE,
                           icon ? (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) : 0);
#if PS2X_HAS_PC_RENDERER
        if (icon)
            drawEncounterIcon(*cmd, dx, dy, dw, dh);
#endif
        cmd->swapchain_touch_in_stages(icon ? (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
                                            : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
        device->submit(cmd);
        wsi->end_frame();
        {
            // [legendia] PS2X_PERF_LOG: the longest time between two presents and the presents later than 25 ms after
            // the one before (a frame shown twice: a hitch), per report window (ps2_runtime.cpp reads and resets).
            static std::chrono::steady_clock::time_point s_lastPresent{};
            const auto now = std::chrono::steady_clock::now();
            if (s_lastPresent.time_since_epoch().count() != 0)
            {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(now - s_lastPresent).count());
                uint64_t m = g_legendiaPresentMaxUs.load(std::memory_order_relaxed);
                while (us > m && !g_legendiaPresentMaxUs.compare_exchange_weak(m, us, std::memory_order_relaxed))
                {
                }
                // (Debug PS2X_LATE_PRESENT_US=<us>: the log line from that gap on; the count stays at 25 ms.)
                static const uint64_t s_logUs = std::getenv("PS2X_LATE_PRESENT_US") ? std::strtoull(std::getenv("PS2X_LATE_PRESENT_US"), nullptr, 10) : 25000u;
                if (us > 25000u)
                    g_legendiaPresentLate.fetch_add(1, std::memory_order_relaxed);
                if (us > s_logUs)
                {
                    static const bool s_perfLog = std::getenv("PS2X_PERF_LOG") != nullptr;
                    if (s_perfLog)
                    {
                        extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                        std::fprintf(stderr, "[perf] late present: %.1f ms after the one before, vblank %llu\n", 1e-3 * static_cast<double>(us),
                                     static_cast<unsigned long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)));
                    }
                }
            }
            s_lastPresent = now;
        }
    }

    ParallelGS::FlushStats flushTotals{};

    // [legendia] fmv_aspect (present): the setting, and whether the vsync being shown is during a movie (the vsync
    // tail's byte 10, set by RawVSync from the IPU's decode count).
    enum class FmvAspect
    {
        Stretch,
        Classic,
        Fill
    };
    const FmvAspect fmvAspect = []()
    {
        const char *v = std::getenv("PS2X_FMV_ASPECT");
        const std::string mode = v ? v : "";
        if (mode == "4:3" || mode == "43")
            return FmvAspect::Classic;
        if (mode == "stretch")
            return FmvAspect::Stretch;
        return FmvAspect::Fill;   // the default (the user's choice, 2026-12-11)
    }();
    bool frameIsMovie = false;
    void setFrameIsMovie(bool movie)
    {
        if (movie != frameIsMovie && fmvAspect != FmvAspect::Stretch)
            std::fprintf(stderr, "[gs] movie %s (fmv_aspect %s)\n", movie ? "starts" : "ends", fmvAspect == FmvAspect::Fill ? "fill" : "4:3");
        frameIsMovie = movie;
    }

    // [legendia] PS2X_GS_RENDERER=pc (legendia.ini [graphics] renderer = pc): the worker feeds the PC renderer
    // (gs_pc_backend.h, docs/plan.md phase 4) through its own GS frontend instead of paraLLEl-GS; queue, thread, swapchain
    // and presentation stay the same.
    bool pcMode = false;
    std::vector<uint8_t> pcVram;
    std::unique_ptr<struct GSRegisters> pcPriv;
    std::unique_ptr<GS> pcgs;
    GSRasterBackend *pcRaster = nullptr;
#if PS2X_HAS_PC_RENDERER
    GSPcBackend *pcBackend = nullptr;
    std::unique_ptr<GSPcBackend> pcOwned; // the renderer (worker); the frontend reaches it through pcRecording
#endif
    RecordingBackend *pcRecording = nullptr;

    // [legendia] The decode thread (see RecordingBackend): takes the producer queue (packets, vsyncs, tasks), decodes
    // the packets into renderer calls and passes those, the vsyncs and the tasks on, in order, in the render queue.
    std::thread decodeThread;
    bool decodeSplit = false; // pcMode and not PS2X_GS_NO_DECODE_THREAD=1 (the frontend on the worker, as before)
    std::mutex rmutex;
    std::condition_variable rwake, rdrained;
    GsBytes rqueue;
    std::vector<std::function<void()>> rtasks;
    // [legendia] The decode thread's recorded calls go to the worker as whole buffers (BackendBuf): copying them into
    // rqueue was ~12 % of the decode thread's work. The worker hands the emptied buffers back (rfree) for reuse.
    std::vector<GsBytes> rbufs, rfree;
    size_t rbufBytes = 0; // in rbufs (counts towards kMaxQueuedBytes)
    void rputBuf(GsBytes &buf)
    {
        std::unique_lock<std::mutex> lock(rmutex);
        if (rqueue.size() + rbufBytes >= kMaxQueuedBytes && !rstop)
            rdrained.wait(lock, [&]() { return rqueue.size() + rbufBytes < kMaxQueuedBytes || rstop; });
        const uint32_t index = static_cast<uint32_t>(rbufs.size());
        rbufBytes += buf.size();
        rbufs.push_back(std::move(buf));
        const size_t at = rqueue.size();
        rqueue.resize(at + 5u + sizeof(index));
        rqueue[at] = static_cast<uint8_t>(CommandType::BackendBuf);
        const uint32_t size = sizeof(index);
        std::memcpy(rqueue.data() + at + 1u, &size, sizeof(size));
        std::memcpy(rqueue.data() + at + 5u, &index, sizeof(index));
        if (!rfree.empty())
        {
            buf = std::move(rfree.back());
            rfree.pop_back();
        }
        else
        {
            // A new one sized for a hand-over (flushed at kWakeBytes): growing from empty reallocated and copied it
            // several times.
            buf = GsBytes();
            buf.reserve(2u * kWakeBytes);
        }
        buf.clear();
        const bool notify = renderSleeping;
        lock.unlock();
        if (notify)
            rwake.notify_one();
    }
    bool rstop = false, renderSleeping = false;
    std::atomic<uint64_t> decodePackets{0};
    std::atomic<double> decodeBytes{0.0}, decodeBusy{0.0};

    void rput(CommandType type, const void *a, size_t aSize, std::function<void()> *task = nullptr)
    {
        std::unique_lock<std::mutex> lock(rmutex);
        if (rqueue.size() + rbufBytes >= kMaxQueuedBytes && !rstop)
            rdrained.wait(lock, [&]() { return rqueue.size() + rbufBytes < kMaxQueuedBytes || rstop; });
        uint32_t index = 0;
        if (task)
        {
            index = static_cast<uint32_t>(rtasks.size());
            rtasks.push_back(std::move(*task));
            a = &index;
            aSize = sizeof(index);
        }
        const size_t at = rqueue.size();
        rqueue.resize(at + 5u + aSize);
        rqueue[at] = static_cast<uint8_t>(type);
        const uint32_t size = static_cast<uint32_t>(aSize);
        std::memcpy(rqueue.data() + at + 1u, &size, sizeof(size));
        if (aSize)
            std::memcpy(rqueue.data() + at + 5u, a, aSize);
        const bool notify = renderSleeping;
        lock.unlock();
        if (notify)
            rwake.notify_one();
    }

    void decodeLoop()
    {
        {
            extern void legendiaNameThread(const wchar_t *name);
            legendiaNameThread(L"legendia GS decode");
            extern void legendiaGsInnerFrontendThread();
            legendiaGsInnerFrontendThread();
        }
        GsBytes work, calls;
        std::vector<std::function<void()>> workTasks;
        pcRecording->out = &calls;
        auto flushCalls = [&]()
        {
            if (!calls.empty())
                rputBuf(calls); // (calls is an empty buffer again after it)
        };
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lock(mutex);
                workerSleeping = true;
                wake.wait(lock, [&]() { return !queue.empty() || stop; });
                workerSleeping = false;
                if (stop && queue.empty())
                    break;
                work.swap(queue);
                queue.clear();
                workTasks.swap(tasks);
                tasks.clear();
            }
            drained.notify_all();
            const auto busyStart = std::chrono::steady_clock::now();
            for (size_t at = 0; at < work.size();)
            {
                const auto type = static_cast<CommandType>(work[at]);
                uint32_t size;
                std::memcpy(&size, work.data() + at + 1u, sizeof(size));
                const uint8_t *payload = work.data() + at + 5u;
                at += 5u + size;
                if (type == CommandType::Model)
                {
                    pcgs->processModelPacket(payload, size);
                    decodePackets.fetch_add(1u, std::memory_order_relaxed);
                    decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + size, std::memory_order_relaxed);
                    if (calls.size() >= kWakeBytes)
                        flushCalls();
                }
                else if (type == CommandType::TransferKept)
                {
                    GsKeptPacket *k;
                    std::memcpy(&k, payload, sizeof(k));
                    {
                        const GsKeptScope scope(k);
                        pcgs->processGIFPacket(k->data.get(), k->size);
                    }
                    decodePackets.fetch_add(1u, std::memory_order_relaxed);
                    decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + k->size, std::memory_order_relaxed);
                    k->release();
                    if (calls.size() >= kWakeBytes)
                        flushCalls();
                }
                else if (type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow)
                {
                    pcgs->processGIFPacket(payload, size);
                    decodePackets.fetch_add(1u, std::memory_order_relaxed);
                    decodeBytes.store(decodeBytes.load(std::memory_order_relaxed) + size, std::memory_order_relaxed);
                    // Hand over in pieces, so the worker starts while the decode thread goes on.
                    if (calls.size() >= kWakeBytes)
                        flushCalls();
                }
                else
                {
                    flushCalls();
                    if (type == CommandType::VSync)
                        rput(type, payload, size);
                    else
                    {
                        uint32_t index;
                        std::memcpy(&index, payload, sizeof(index));
                        rput(type, nullptr, 0u, &workTasks[index]);
                    }
                }
            }
            flushCalls();
            workTasks.clear();
            work.clear();
            decodeBusy.store(decodeBusy.load(std::memory_order_relaxed) +
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - busyStart).count(),
                             std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lock(rmutex);
            rstop = true;
        }
        rwake.notify_all();
        rdrained.notify_all();
    }

    bool initPc()
    {
#if PS2X_HAS_PC_RENDERER
        // This thread's GS frontend is the renderer's, not the game's (no raw forwarding, no GS dump).
        extern void legendiaGsInnerFrontendThread();
        legendiaGsInnerFrontendThread();
        pcVram.assign(kVramBytes, 0u);
        pcPriv = std::make_unique<GSRegisters>();
        pcgs = std::make_unique<GS>();
        pcOwned = std::make_unique<GSPcBackend>(*device);
        {
            // [legendia] PS2X_PC_MODEL (the GPU model path, gs/pc/model/model_draw.h): 1 turns on every variant the
            // renderer draws from the mesh. The renderer's mesh pool is
            // new: the VU1 side's slot table starts again.
            extern std::atomic<uint32_t> g_legendiaModelPath, g_legendiaModelPoolGen;
            constexpr uint32_t kDrawn = (1u << ps2x::model::kUnlit) | (1u << ps2x::model::kSkinnedLight) | (1u << ps2x::model::kLight) |
                                        (1u << ps2x::model::kSkinnedLit) | (1u << ps2x::model::kLit) | (1u << ps2x::model::kFull) | (1u << ps2x::model::kFullSkinned);
            uint32_t mask = 0u;
            if (const char *v = std::getenv("PS2X_PC_MODEL"))
                mask = std::atoi(v) != 0 ? kDrawn : 0u;
            if (const char *v = std::getenv("PS2X_PC_MODEL_VARIANTS")) // (debug: only these, a bit per model::Variant)
                mask &= static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
            g_legendiaModelPoolGen.fetch_add(1u, std::memory_order_relaxed);
            g_legendiaModelPath.store(mask, std::memory_order_relaxed);
        }
        pcOwned->SetLoaderThreadIndex(1u);
        pcBackend = pcOwned.get();
        pcRaster = pcBackend;
        auto recording = std::make_unique<RecordingBackend>(*pcBackend);
        pcRecording = recording.get();
        pcgs->setRasterBackend(std::move(recording));
        pcgs->init(pcVram.data(), kVramBytes, pcPriv.get());
        // Its debug history (the debug panel's list of GS events) is never shown: recording it cost ~ms per frame.
        pcgs->setDebugHistoryPaused(true);
        std::fprintf(stderr, "[gs] the PC renderer on %s\n", device->get_gpu_properties().deviceName);
        loadPipelineStates();
        return true;
#else
        std::fprintf(stderr, "[gs] the PC renderer is not built in (no glslang at build time)\n");
        return false;
#endif
    }
    double pcTime[3] = {}; // PS2X_GS_PARALLEL_LOG: seconds in Scanout, Sync and presenting (pcVsync)
    void pcVsync(const uint8_t *payload)
    {
        setFrameIsMovie(payload[1024u * sizeof(uint64_t) + 10u] != 0u);
#if PS2X_HAS_PC_RENDERER
        uint64_t regs[24];
        std::memcpy(regs, payload, sizeof(regs));
        // PMODE, DISPFB1, DISPLAY1, DISPFB2, DISPLAY2 (GS privileged registers at 0x12000000 + 8 * index).
        // PS2X_GS_PARALLEL_LOG=1: the worker's load and the EE's waits every 300 vblanks.
        static const bool s_log = std::getenv("PS2X_GS_PARALLEL_LOG") != nullptr;
        // [legendia] Always: a pipeline compiled where a draw or dispatch needed it (the caller waited for the driver).
        // With the fixed-function state dynamic none should come after the start (gs/pc/core/pipeline_state.h).
        if (stats.vsyncs % 60u == 0u)
        {
            static uint64_t s_seenCount = 0, s_seenNs = 0;
            uint64_t n = 0, ns = 0;
            Vulkan::CommandBuffer::get_inline_compile_stats(n, ns);
            if (n != s_seenCount)
                std::fprintf(stderr, "[gs pc] vsync %llu: %llu pipelines compiled where drawn, %.1f ms (in all %llu, %.1f ms)\n",
                             static_cast<unsigned long long>(stats.vsyncs), static_cast<unsigned long long>(n - s_seenCount), (ns - s_seenNs) / 1e6,
                             static_cast<unsigned long long>(n), ns / 1e6);
            s_seenCount = n;
            s_seenNs = ns;
        }
        if (s_log && stats.vsyncs % 300u == 0u && stats.vsyncs)
        {
            const auto now = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(now - stats.since).count();
            // [legendia] The decode thread's load and the GIF bytes it decoded (it takes the packets, see decodeLoop).
            const double decBusy = decodeBusy.exchange(0.0), decBytes = decodeBytes.exchange(0.0);
            std::fprintf(stderr, "[gs pc] vsync %llu: worker busy %.0f%%, decode busy %.0f%%, %.1f MB/s GIF, EE waited for vsyncs %.0f ms, queue full %.0f ms; "
                                 "scanout %.0f ms, sync %.0f ms, present %.0f ms\n",
                         static_cast<unsigned long long>(stats.vsyncs), secs > 0 ? 100.0 * stats.busy / secs : 0.0,
                         secs > 0 ? 100.0 * decBusy / secs : 0.0, secs > 0 ? decBytes / secs / 1e6 : 0.0, vsyncWaitNs.exchange(0) / 1e6,
                         fullWaitNs.exchange(0) / 1e6, pcTime[0] * 1e3, pcTime[1] * 1e3, pcTime[2] * 1e3);
            pcTime[0] = pcTime[1] = pcTime[2] = 0.0;
            static const bool s_stats = std::getenv("PS2X_PC_STATS_LOG") != nullptr; // the PC renderer's counters too
            if (s_stats)
                std::fprintf(stderr, "[gs pc] stats: %s\n", pcBackend->TakeStats().c_str());
            // PS2X_PC_GPU_TIME too: the renderer's GPU time per kind of work since the last line (gpuSection), per vsync.
            static const bool s_gpu = std::getenv("PS2X_PC_GPU_TIME") != nullptr || std::getenv("PS2X_PC_GPU_FRAME") != nullptr || std::getenv("PS2X_PC_GPU_BUSY") != nullptr;
            if (s_gpu)
            {
                double total = 0.0;
                device->timestamp_log([&total](const std::string &tag, const Vulkan::TimestampIntervalReport &r)
                                      {
                                          total += r.time_per_frame_context;
                                          std::fprintf(stderr, "[gs pc] gpu %-28s %7.3f ms per vsync (%.3f intervals)\n", tag.c_str(), r.time_per_frame_context * 1e3, r.accumulations_per_frame_context);
                                      });
                std::fprintf(stderr, "[gs pc] gpu total %.3f ms per vsync\n", total * 1e3);
                device->timestamp_log_reset();
            }
            stats.busy = 0;
            stats.bytes = 0;
            stats.since = now;
        }
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        Vulkan::ImageHandle image = pcBackend->Scanout(regs[0], regs[14], regs[16], regs[18], regs[20]);
        const auto t1 = Clock::now();
        // Granite's next_frame_context (also in the swapchain's begin_frame) waits for every requested command buffer:
        // the renderer's recording goes in first, also when nothing is displayed.
        pcBackend->Sync(GSSyncReason::Finish);
        const auto t2 = Clock::now();
        pcTime[0] += std::chrono::duration<double>(t1 - t0).count();
        pcTime[1] += std::chrono::duration<double>(t2 - t1).count();
        struct PresentTime
        {
            double &acc;
            Clock::time_point t;
            ~PresentTime() { acc += std::chrono::duration<double>(Clock::now() - t).count(); }
        } presentTime_{pcTime[2], t2};
        ++stats.vsyncs;
        if (!image)
        {
            if (!wsi)
                device->next_frame_context();
            return;
        }
        if (wsi)
            present(*image);
        else
            device->next_frame_context();
        if (readbackFrames)
            publishFrame(*image, false);
#else
        (void)payload;
#endif
    }

    void vsync(const uint8_t *payload)
    {
        savePipelineCache(false);
        if (pcMode)
        {
            pcVsync(payload);
            return;
        }
        auto &priv = iface->get_priv_register_state();
        std::memcpy(&priv, payload, sizeof(priv));
        const uint8_t field = payload[sizeof(priv)];
        const bool showShadow = payload[sizeof(priv) + 1u] != 0u && shadow;
        setFrameIsMovie(payload[sizeof(priv) + 10u] != 0u);

        const ParallelGS::VSyncInfo info = makeVsyncInfo(field);
        iface->flush();
        ParallelGS::ScanoutResult result = iface->vsync(info);
        // [legendia] The shadow thread's scanout of this vsync; it waits (no open command buffer) until released at
        // the end of this function, after the present and the frame context advance.
        struct Release
        {
            Impl *self;
            ~Release()
            {
                if (!self->shadow)
                    return;
                {
                    std::lock_guard<std::mutex> lock(self->sh.mutex);
                    self->sh.released = self->mainVsyncs;
                }
                self->sh.sync.notify_all();
            }
        } release{this};
        if (shadow)
        {
            ++mainVsyncs;
            const auto w0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(sh.mutex);
            sh.sync.wait(lock, [&]() { return sh.vsyncsDone >= mainVsyncs || sh.stop; });
            mainWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count()));
            if (showShadow)
                result = sh.result;
        }
        // With manual frame contexts (two instances), advance now unless the swapchain's begin_frame does it below.
        if (shadow && (!wsi || !result.image))
            device->next_frame_context();
        ++stats.vsyncs;
        {
            // [legendia] paraLLEl-GS's own work since the last vsync (PS2X_GS_PARALLEL_LOG prints the sum).
            const ParallelGS::FlushStats f = iface->consume_flush_stats();
            flushTotals.num_primitives += f.num_primitives;
            flushTotals.num_render_passes += f.num_render_passes;
            flushTotals.num_palette_updates += f.num_palette_updates;
            flushTotals.num_copies += f.num_copies;
            flushTotals.num_copy_barriers += f.num_copy_barriers;
        }
        // PS2X_GS_PARALLEL_LOG=1: worker load every 300 vblanks.
        static const bool s_log = std::getenv("PS2X_GS_PARALLEL_LOG") != nullptr;
        if (s_log && (stats.vsyncs % 300u) == 0u)
        {
            const auto now = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(now - stats.since).count();
            std::fprintf(stderr, "[gs parallel] vsync %llu: scanout %ux%u, since last report %llu packets %.1f MB, %.1f vsync/s, busy %.0f%%\n",
                         static_cast<unsigned long long>(stats.vsyncs), result.image ? result.image->get_width() : 0u,
                         result.image ? result.image->get_height() : 0u, static_cast<unsigned long long>(stats.packets),
                         stats.bytes / 1e6, stats.reportVsyncs / std::max(secs, 1e-9), 100.0 * stats.busy / std::max(secs, 1e-9));
            {
                std::fprintf(stderr, "[gs parallel]   EE blocked: sync %llu calls %.1f ms, queue full %llu waits %.1f ms;",
                             static_cast<unsigned long long>(syncCalls.exchange(0u)), syncNs.exchange(0u) / 1e6,
                             static_cast<unsigned long long>(fullWaits.exchange(0u)), fullWaitNs.exchange(0u) / 1e6);
                std::lock_guard<std::mutex> l(syncSiteMutex);
                for (const auto &[line, e] : syncSites)
                    std::fprintf(stderr, " line %u: %llu/%.1f ms", line, static_cast<unsigned long long>(e.first), e.second / 1e6);
                std::fputc('\n', stderr);
                syncSites.clear();
            }
            {
                extern std::atomic<int64_t> g_legendiaFeedLagNs;
                extern std::atomic<uint64_t> g_legendiaFeedLagCount;
                const uint64_t fc = g_legendiaFeedLagCount.exchange(0u);
                std::fprintf(stderr, "[gs parallel]   latency: EE vblank -> feed %.1f ms, feed -> presented %.1f ms (mean); waited for the picture %.1f ms\n",
                             fc ? g_legendiaFeedLagNs.exchange(0) / 1e6 / static_cast<double>(fc) : 0.0,
                             latencyCount ? latencyNs / 1e6 / static_cast<double>(latencyCount) : 0.0, vsyncWaitNs.exchange(0u) / 1e6);
                latencyNs = 0;
                latencyCount = 0;
            }
            if (shadow)
                std::fprintf(stderr, "[gs parallel]   shadow GS thread busy %.0f%%, real GS waited for it %.1f ms\n",
                             100.0 * shadowBusyNs.exchange(0u) / 1e9 / std::max(secs, 1e-9), mainWaitNs.exchange(0u) / 1e6);
            std::fprintf(stderr, "[gs parallel]   work: %u primitives, %u render passes, %u palette updates, %u copies, %u copy barriers\n",
                         flushTotals.num_primitives, flushTotals.num_render_passes, flushTotals.num_palette_updates,
                         flushTotals.num_copies, flushTotals.num_copy_barriers);
            flushTotals = {};
            stats.packets = 0;
            stats.bytes = 0;
            stats.busy = 0;
            stats.reportVsyncs = 0;
            stats.since = now;
        }
        ++stats.reportVsyncs;
        if (!result.image)
            return;
        if (wsi)
            present(*result.image);
        {
            int64_t queuedNs;
            std::memcpy(&queuedNs, payload + sizeof(priv) + 2u, sizeof(queuedNs));
            latencyNs += std::chrono::steady_clock::now().time_since_epoch().count() - queuedNs;
            ++latencyCount;
        }
        if (readbackFrames)
            publishFrame(*result.image, showShadow);
    }

    // The CPU copy of a presented picture (Present, screenshots, PS2X_SCANOUT_DUMP).
    void publishFrame(const Vulkan::Image &image, bool shadowFlag)
    {
        const uint32_t w = image.get_width();
        const uint32_t h = image.get_height();
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4u;
        if (!readback || readback->get_create_info().size < bytes)
        {
            Vulkan::BufferCreateInfo bufinfo{};
            bufinfo.size = bytes;
            bufinfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bufinfo.domain = Vulkan::BufferDomain::CachedHost;
            readback = device->create_buffer(bufinfo);
        }
        auto cmd = device->request_command_buffer();
        cmd->copy_image_to_buffer(*readback, image, 0, {}, {w, h, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
        cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                     VK_ACCESS_2_HOST_READ_BIT);
        Vulkan::Fence fence;
        device->submit(cmd, &fence);
        fence->wait();

        const auto *src = static_cast<const uint8_t *>(device->map_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT));
        // [legendia] debug PS2X_SCANOUT_RAWHASH=1: the read-back bytes hashed as the PC renderer's [thash] "scanout"
        // (64-bit FNV over 8-byte words, folded: the low half alone does not see odd pixels), to compare the picture read here with the one the renderer made.
        static const bool s_rawHash = std::getenv("PS2X_SCANOUT_RAWHASH") != nullptr;
        if (s_rawHash)
        {
            uint64_t hh = 1469598103934665603ull;
            for (VkDeviceSize i = 0; i + 8u <= bytes; i += 8u)
            {
                uint64_t wv;
                std::memcpy(&wv, src + i, 8u);
                hh = (hh ^ wv) * 1099511628211ull;
            }
            std::fprintf(stderr, "[scanraw] vsync=%llu raw=%08llx\n", static_cast<unsigned long long>(stats.vsyncs),
                         static_cast<unsigned long long>((hh ^ (hh >> 32)) & 0xFFFFFFFFull));
        }
        const VkFormat format = image.get_format();
        std::lock_guard<std::mutex> lock(frameMutex);
        framePixels.resize(static_cast<size_t>(bytes));
        const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
        {
            // [legendia] One pass from the mapped buffer: 16 bytes (4 pixels) at a time, R and B swapped for a BGRA
            // image and alpha set to 255. It was a full copy and then a byte loop over every pixel (the vector's data
            // pointer reloaded per byte): ~18 MB per frame at scale 4, ~4.7 % of the GS worker.
            uint8_t *dst = framePixels.data();
            const size_t n = static_cast<size_t>(bytes);
            const __m128i swapRB = bgra ? _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15)
                                        : _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            const __m128i alpha = _mm_set1_epi32(static_cast<int>(0xFF000000u));
            size_t i = 0;
            for (; i + 16u <= n; i += 16u)
            {
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_or_si128(_mm_shuffle_epi8(p, swapRB), alpha));
            }
            for (; i + 4u <= n; i += 4u)
            {
                dst[i] = bgra ? src[i + 2u] : src[i];
                dst[i + 1u] = src[i + 1u];
                dst[i + 2u] = bgra ? src[i] : src[i + 2u];
                dst[i + 3u] = 0xFFu;
            }
        }
        device->unmap_host_buffer(*readback, Vulkan::MEMORY_ACCESS_READ_BIT);
        frameWidth = w;
        frameHeight = h;
        // [legendia] debug: PS2X_SCANOUT_DUMP=<first vsync>,<count> writes the presented scanout of those vsyncs
        // (worker count) as scan_<vsync>_<M|S>_<w>x<h>.rgba, S when it came from the shadow GS (interpolation).
        // An optional third number takes every n-th vsync of that range (an overview of a long recording).
        static const std::pair<uint64_t, uint64_t> s_dump = []()
        {
            unsigned long long first = 0, count = 0;
            if (const char *v = std::getenv("PS2X_SCANOUT_DUMP"))
                std::sscanf(v, "%llu,%llu", &first, &count);
            return std::pair<uint64_t, uint64_t>{first, count};
        }();
        static const uint64_t s_dumpStride = []()
        {
            unsigned long long first = 0, count = 0, stride = 1;
            if (const char *v = std::getenv("PS2X_SCANOUT_DUMP"))
                std::sscanf(v, "%llu,%llu,%llu", &first, &count, &stride);
            return static_cast<uint64_t>(stride ? stride : 1);
        }();
        // [legendia] debug: PS2X_SCANOUT_HASH=1 prints a hash of every presented scanout read back (headless), to compare
        // two builds or two settings frame by frame.
        static const bool s_scanHash = std::getenv("PS2X_SCANOUT_HASH") != nullptr;
        if (s_scanHash)
        {
            uint64_t hsh = 1469598103934665603ull;
            for (size_t i = 0; i + 8u <= framePixels.size(); i += 8u)
            {
                uint64_t wv;
                std::memcpy(&wv, framePixels.data() + i, 8u);
                hsh = (hsh ^ wv) * 1099511628211ull;
            }
            std::fprintf(stderr, "[scanhash] vsync=%llu %ux%u hash=%016llx\n", static_cast<unsigned long long>(stats.vsyncs), w, h,
                         static_cast<unsigned long long>(hsh));
        }
        // [legendia] debug PS2X_SCANOUT_RECHECK=1: the picture read back a second time once the device is idle; a
        // different result means the first read-back raced with something writing the image.
        static const bool s_recheck = std::getenv("PS2X_SCANOUT_RECHECK") != nullptr;
        if (s_recheck)
        {
            auto rawHash = [&](const Vulkan::Buffer &b)
            {
                const auto *d = static_cast<const uint8_t *>(device->map_host_buffer(b, Vulkan::MEMORY_ACCESS_READ_BIT));
                uint64_t hh = 1469598103934665603ull;
                for (VkDeviceSize i = 0; i + 8u <= bytes; i += 8u)
                {
                    uint64_t wv;
                    std::memcpy(&wv, d + i, 8u);
                    hh = (hh ^ wv) * 1099511628211ull;
                }
                device->unmap_host_buffer(b, Vulkan::MEMORY_ACCESS_READ_BIT);
                return hh;
            };
            const uint64_t first = rawHash(*readback);
            device->wait_idle();
            Vulkan::BufferCreateInfo bi{};
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.domain = Vulkan::BufferDomain::CachedHost;
            auto again = device->create_buffer(bi);
            auto c2 = device->request_command_buffer();
            c2->full_barrier();
            c2->copy_image_to_buffer(*again, image, 0, {}, {w, h, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
            c2->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
            Vulkan::Fence f2;
            device->submit(c2, &f2);
            f2->wait();
            const uint64_t second = rawHash(*again);
            std::fprintf(stderr, "[scanrecheck] vsync=%llu %s %016llx %016llx\n", static_cast<unsigned long long>(stats.vsyncs),
                         first == second ? "same" : "DIFF", static_cast<unsigned long long>(first), static_cast<unsigned long long>(second));
        }
        if (s_dump.second && stats.vsyncs >= s_dump.first && stats.vsyncs < s_dump.first + s_dump.second &&
            (stats.vsyncs - s_dump.first) % s_dumpStride == 0u)
        {
            char name[96];
            std::snprintf(name, sizeof(name), "scan_%06llu_%c_%ux%u.rgba", static_cast<unsigned long long>(stats.vsyncs),
                          shadowFlag ? 'S' : 'M', w, h);
            if (FILE *f = std::fopen(name, "wb"))
            {
                std::fwrite(framePixels.data(), 1, framePixels.size(), f);
                std::fclose(f);
            }
        }
    }

    void loop()
    {
        {
            extern void legendiaNameThread(const wchar_t *name);
            legendiaNameThread(L"legendia GS worker");
        }
        startOk = initDevice();
        {
            std::lock_guard<std::mutex> lock(mutex);
            started = true;
        }
        drained.notify_all();
        if (!startOk)
            return;
        if (shadow)
            sh.thread = std::thread([this]() { shadowLoop(); });
        decodeSplit = pcMode && !std::getenv("PS2X_GS_NO_DECODE_THREAD");
        if (decodeSplit)
            decodeThread = std::thread([this]() { decodeLoop(); });

        GsBytes work;
        std::vector<GsBytes> workBufs;
        std::vector<std::function<void()>> workTasks;
        std::vector<GSVertex> playScratch;
        for (;;)
        {
            if (decodeSplit)
            {
                // The render queue from the decode thread.
                std::unique_lock<std::mutex> lock(rmutex);
                renderSleeping = true;
                rwake.wait(lock, [&]() { return !rqueue.empty() || rstop; });
                renderSleeping = false;
                if (rstop && rqueue.empty())
                    break;
                work.swap(rqueue);
                rqueue.clear();
                workTasks.swap(rtasks);
                rtasks.clear();
                // (The emptied buffers of the last round back for the decode thread, these to play.)
                for (GsBytes &b : workBufs)
                    if (rfree.size() < 256u) // (all of them in practice: the queue limit, kMaxQueuedBytes, bounds what is in flight; freeing them cost the worker)
                    {
                        b.clear();
                        rfree.push_back(std::move(b));
                    }
                workBufs.swap(rbufs);
                rbufs.clear();
                rbufBytes = 0;
                lock.unlock();
                rdrained.notify_all();
            }
            else
            {
                std::unique_lock<std::mutex> lock(mutex);
                workerSleeping = true;
                wake.wait(lock, [&]() { return !queue.empty() || stop; });
                workerSleeping = false;
                if (stop && queue.empty())
                    break;
                work.swap(queue);
                queue.clear();
                workTasks.swap(tasks);
                tasks.clear();
                lock.unlock();
                drained.notify_all();
            }
            const auto busyStart = std::chrono::steady_clock::now();
            uint64_t finished = 0;
            for (size_t at = 0; at < work.size();)
            {
                const auto type = static_cast<CommandType>(work[at]);
                uint32_t size;
                std::memcpy(&size, work.data() + at + 1u, sizeof(size));
                const uint8_t *payload = work.data() + at + 5u;
                at += 5u + size;
                if (type == CommandType::BackendBuf)
                {
                    uint32_t index;
                    std::memcpy(&index, payload, sizeof(index));
                    RecordingBackend::play(*pcRaster, workBufs[index].data(), workBufs[index].size(), playScratch);
                }
                else if (type == CommandType::Backend)
                    RecordingBackend::play(*pcRaster, payload, size, playScratch);
                else if (type == CommandType::Model)
                {
                    if (pcMode)
                        pcgs->processModelPacket(payload, size); // (PS2X_GS_NO_DECODE_THREAD=1)
                }
                else if (type == CommandType::Transfer || type == CommandType::TransferMain || type == CommandType::TransferShadow)
                {
                    if (pcMode)
                        pcgs->processGIFPacket(payload, size); // (PS2X_GS_NO_DECODE_THREAD=1)
                    else if (type != CommandType::TransferShadow)
                        iface->gif_transfer(2u, payload, size);
                    if (shadow && type != CommandType::TransferMain)
                        shadow->gif_transfer(2u, payload, size);
                    ++stats.packets;
                    stats.bytes += size;
                }
                else if (type == CommandType::VSync)
                {
                    vsync(payload);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        --vsyncsQueued;
                        g_legendiaRendererVsyncsAhead.store(vsyncsQueued, std::memory_order_relaxed); // [legendia]
                    }
                    drained.notify_all();
                }
                else
                {
                    uint32_t index;
                    std::memcpy(&index, payload, sizeof(index));
                    workTasks[index]();
                    ++finished;
                }
            }
            if (finished)
            {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    tasksDone += finished;
                }
                drained.notify_all();
            }
            stats.busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - busyStart).count();
            work.clear();
            workTasks.clear();
        }
        if (decodeThread.joinable())
            decodeThread.join();
        savePipelineCache(true);
        if (sh.thread.joinable())
        {
            {
                std::lock_guard<std::mutex> lock(sh.mutex);
                sh.stop = true;
            }
            sh.wake.notify_all();
            sh.sync.notify_all();
            sh.thread.join();
        }
        shadow.reset();
        iface.reset();
        pcgs.reset();
        // [legendia] The PC renderer holds images and buffers of the device: gone before it. (Left to ~Impl it was
        // destroyed after the device, an access violation at almost every exit of the game.)
        pcBackend = nullptr;
        pcOwned.reset();
        readback.reset();
        device = nullptr;
        ownDevice.reset();
        wsi.reset();
        platform.reset();
    }
};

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
