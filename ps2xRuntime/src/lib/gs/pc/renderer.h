// The PC renderer: draws the GS command stream with Vulkan at a multiple of the PS2's resolution (docs/plan.md phase 4).
// GSPcBackend (runtime/gs/gs_pc_backend.h) is its public face. Its state is split by area into the *_state.h headers
// (one struct per area, its types and constants next to it), which this class derives from; it holds the member
// functions. Those are defined in the source files next to this header, one file per area (draw/, textures/, vram/,
// ...); small ones that sit on the per-primitive path stay here, so they are inlined where they are called.
#pragma once

#include "debug_tsc.h"
#include "model/model_draw.h"
#include "model/model_group.h"
#include "renderer_deps.h"
#include "core/pipeline_state.h"
#include "targets/target_state.h"
#include "draw/batch_state.h"
#include "debug/stats_state.h"
#include "core/command_state.h"
#include "debug/trace_state.h"
#include "sync/sync_state.h"
#include "core/program_state.h"
#include "vram/target_io_state.h"
#include "vram/vram_state.h"
#include "targets/image_pool_state.h"
#include "draw/fast_path_state.h"
#include "textures/texture_cache_state.h"
#include "textures/linear_images_state.h"
#include "texpack/texture_pack_state.h"
#include "textures/texture_bind_state.h"
#include "textures/named_state.h"
#include "text/text_state.h"
#include "fx/fx_state.h"
#include "vram/clut_snapshot_state.h"
#include "fx/depth_copy_state.h"
#include "draw/submit_state.h"
#include "draw/pair_state.h"
#include "pages/page_pool_state.h"
#include "pages/page_tracking_state.h"
#include "vram/transfer_state.h"

namespace ps2x::pc_renderer
{
class Renderer : public PipelineState,
                 public TargetState,
                 public BatchState,
                 public StatsState,
                 public CommandState,
                 public TraceState,
                 public SyncState,
                 public ProgramState,
                 public TargetIoState,
                 public VramState,
                 public ImagePoolState,
                 public FastPathState,
                 public TextureCacheState,
                 public LinearImageState,
                 public TexturePackState,
                 public TextureBindState,
                 public NamedState,
                 public TextState,
                 public FxState,
                 public ClutSnapshotState,
                 public DepthCopyState,
                 public SubmitState,
                 public PairState,
                 public PagePoolState,
                 public PageTrackingState,
                 public TransferState
{
public:
    const Vulkan::Buffer &deviceScratch(VkDeviceSize size);
    const ClutPlaces &clutPlaces(uint32_t fmt, bool t4);
    std::string auName(const void *res) const;
    static const char *pairWhyNot(const DrawState &b, const DrawState &a, bool adOk);
    // The pair's C for pc_draw.frag pairBlend (aBlend.y): FIX, -1 the second pass' own alpha, -2 the alpha the base
    // pass writes (C = Ad).
    static int32_t pairBlendC(uint32_t ga)
    {
        const uint32_t c = (ga >> 4) & 3u;
        return c == 2u ? static_cast<int32_t>((ga >> 8) & 0xFFu) : c == 1u ? -2 : -1;
    }
    const Vulkan::Buffer &warBuffer();
    struct EntryTime
    {
        Renderer &impl;
        bool on;
        std::chrono::steady_clock::time_point t0;
        explicit EntryTime(Renderer &i) : impl(i), on(detailStats() && i.entryDepth++ == 0)
        {
            if (on)
                t0 = std::chrono::steady_clock::now();
        }
        ~EntryTime()
        {
            if (detailStats())
                --impl.entryDepth;
            if (on)
                impl.count("time ns: renderer (all entries)",
                           static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
        }
    };

    // Debug timing (in the statistics, microseconds, inclusive of nested timed calls; with PS2X_PC_DETAIL_STATS).
    struct ScopeTime
    {
        Renderer &impl;
        const char *what;
        bool on = detailStats();
        std::chrono::steady_clock::time_point t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ScopeTime(Renderer &i, const char *w) : impl(i), what(w) {}
        ~ScopeTime()
        {
            if (on)
                impl.count(what, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
        }
    };


    Vulkan::Device &device;

    uint8_t *vram = nullptr;

    std::array<uint32_t, kPages> pageVersion{};


    explicit Renderer(Vulkan::Device &d) : device(d)
    {
        // [legendia] Draw records need two-source blending (every desktop GPU has it). Debug: PS2X_PC_NO_REC=1.
        recOk = d.get_device_features().enabled_features.dualSrcBlend == VK_TRUE && d.get_device_features().vk12_features.shaderSampledImageArrayNonUniformIndexing == VK_TRUE && !warDebug() && !g_pcEnv_PS2X_PC_NO_VERTEX_CHUNK && std::getenv("PS2X_PC_NO_REC") == nullptr;
    }

    ~Renderer()
    {
        warmStop = true;
        for (std::thread &t : warmThreads)
            t.join();
        {
            std::lock_guard<std::mutex> lock(variantMutex);
            variantStop = true;
        }
        variantCv.notify_all();
        for (std::thread &t : variantThreads)
            t.join();
        if (variantCache != VK_NULL_HANDLE)
            device.get_device_table().vkDestroyPipelineCache(device.get_device(), variantCache, nullptr);
    }

    static uint32_t pipeKey(uint32_t kind, bool blend, VkBlendFactor src, VkBlendFactor dst, VkBlendOp op, uint32_t mask, bool depthTest,
                            bool depthWrite, VkCompareOp compare, uint32_t stencil = kStencilOff, uint32_t loadIn = kLoadOwnPass)
    {
        if (!blend)
        {
            src = VK_BLEND_FACTOR_ONE;
            dst = VK_BLEND_FACTOR_ZERO;
            op = VK_BLEND_OP_ADD;
        }
        return kPipeKeyVersion | (kind & 7u) | (blend ? 1u << 3 : 0u) | ((static_cast<uint32_t>(src) & 31u) << 4) |
               ((static_cast<uint32_t>(dst) & 31u) << 9) | ((static_cast<uint32_t>(op) & 7u) << 14) | ((mask & 15u) << 17) |
               (depthTest ? 1u << 21 : 0u) | (depthWrite ? 1u << 22 : 0u) | ((static_cast<uint32_t>(compare) & 7u) << 23) | ((stencil & 3u) << 26) |
               ((loadIn & 3u) << 28);
    }

    static PassClass passClassOf(uint32_t k)
    {
        const uint32_t kind = k & 7u, loadIn = (k >> 28) & 3u;
        if (kind == kPipeDraw || ((kind == kPipeLoadColor) && loadIn == kLoadInDrawPass))
            return kPassDraw;
        if (kind == kPipeDrawDepth || kind == kPipeDrawPair || ((kind == kPipeLoadColor || kind == kPipeLoadDepth) && loadIn == kLoadInDrawDsPass))
            return kPassDrawDs;
        if (kind == kPipeCopyColor || kind == kPipeLoadColor)
            return kPassColor;
        return kPassDs;
    }

    static bool validPipeKey(uint32_t k)
    {
        const uint32_t src = (k >> 4) & 31u, dst = (k >> 9) & 31u, op = (k >> 14) & 7u;
        return (k & kPipeKeyVersion) != 0u && ((k & kPipeRec) == 0u || (k & 7u) <= kPipeDrawDepth || (k & 7u) == kPipeDrawPair) && ((k >> 28) & 3u) <= kLoadInDrawDsPass &&
               src <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA && dst <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA && op <= VK_BLEND_OP_MAX;
    }

    void applyPipe(Vulkan::CommandBuffer &c, uint32_t k, bool note = true);
    size_t warmKeys(const std::vector<uint64_t> &keys, bool wait);

    void setDrawAttribs(Vulkan::CommandBuffer &c)
    {
        c.set_vertex_attrib(0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(PcVertex, x));
        c.set_vertex_attrib(1, 0, VK_FORMAT_R32_SFLOAT, offsetof(PcVertex, z));
        c.set_vertex_attrib(2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(PcVertex, rgba));
        c.set_vertex_attrib(3, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(PcVertex, s));
        c.set_vertex_attrib(4, 0, VK_FORMAT_R32_SFLOAT, offsetof(PcVertex, fog));
    }

    // [legendia] Draw records (pc_draw.vert with PS2X_REC): each vertex' record from binding 1.
    void setRecAttribs(Vulkan::CommandBuffer &c)
    {
        setDrawAttribs(c);
        c.set_vertex_attrib(5, 1, VK_FORMAT_R32_UINT, 0);
    }

    // A state the record program can draw: its texture from the VRAM, the texture cache or a linear image (nothing
    // bound per draw), nothing read from the target (DATE, C = Ad, the blend in the shader, a native effect), one
    // pass (no second pass of Cd * C; of the failing-pixel passes only FB_ONLY), and opaque or one of the additive
    // blends.
    // `date`: also a state with DATE as a stencil test, in a batch whose every record keeps recDateStrict (the record
    // draw then goes by runs of one stencil mode: flushBatch).
    // [legendia] Cs * Ad + Cd without an alpha write (a model's light pass over its base pass, where the two cannot be
    // one draw): a record too, drawn as a run of its own with the target's alpha as the blend state's source factor,
    // the way a batch of that state alone is drawn (flushBatch adFactor). It ended the batch before and after it,
    // about 60 times a picture in a battle.
    static bool recAd(const DrawState &d)
    {
        return g_pcAdRec && d.blend && d.push.misc[2] == 2.0f && d.outMode == 2 && d.srcColor == VK_BLEND_FACTOR_ONE && d.dstColor == VK_BLEND_FACTOR_ONE &&
               d.colorOp == VK_BLEND_OP_ADD && (d.writeMask & 8u) == 0u && d.push.dest[0] == 0 && !d.failPass && !d.fx && d.stencilDate == 0u && !d.mulDst;
    }
    static bool recEligible(const DrawState &d, bool date = false)
    {
        const int tm = d.push.texMode[2];
        // (A failing-pixel pass that writes what the passing pixels write, without the depth (AFAIL FB_ONLY): the
        // batch's failing pixels are a second draw of all its records, after the first. flushBatch.)
        static const bool s_noFailRec = std::getenv("PS2X_PC_NO_FAIL_REC") != nullptr; // debug
        if (d.failPass && (s_noFailRec || d.failWriteMask != d.writeMask || d.failDepthWrite))
            return false;
        if (d.fx || d.clutSnap || (d.mulDst && !d.mulOnce) || (d.stencilDate != 0u && !date) || d.push.dest[0] != 0 || d.outMode == 5 ||
            (d.push.misc[2] == 2.0f && !recAd(d)))
            return false;
        if (tm & (16 | 32 | 512 | kClutSnapFlag | kClutVertexFlag))
            return false;
        if ((tm & 16384) ? d.push.texOffset[1] == 0 : static_cast<bool>(d.texture))
            return false;
        const int cls = g_pcRecClasses;
        if (!(cls & ((tm & 1) ? 16 : 32)) || !(cls & (d.blend ? ((d.writeMask & 8u) ? 8 : 4) : d.writeMask == 0xFu ? 1 : 2)))
            return false;
        if (!d.blend)
            return true;
        return d.colorOp == VK_BLEND_OP_ADD && (d.srcColor == VK_BLEND_FACTOR_ONE || d.srcColor == VK_BLEND_FACTOR_ZERO) &&
               (d.dstColor == VK_BLEND_FACTOR_ZERO || d.dstColor == VK_BLEND_FACTOR_ONE || d.dstColor == VK_BLEND_FACTOR_SRC_ALPHA ||
                d.dstColor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    }

    // [legendia] A record of a batch that holds a state with DATE as a stencil test: one pass, and the alpha MSB it
    // writes is one value (the stencil follows the alpha through the draw, run by run).
    static bool recDateStrict(const DrawState &d) { return !d.failPass && ((d.writeMask & 8u) == 0u || d.alphaMsb == 0 || d.alphaMsb == 1); }

    // [legendia] The highest alpha a primitive's pixels can have before the alpha test (As), from its highest vertex
    // alpha and, with texture alpha, a replacement image's alpha limit. -1: not known (the texels are not looked at:
    // measured 2026-12-13, the menu's and the battles' Cd * C textures have alpha above 0x80 anyway).
    int alphaUpperBound(const DrawState &d, int va) const
    {
        const PcPush &q = d.push;
        const int tm = q.texMode[2], tfx = q.texMode[3] & 255;
        if (!((tm & 1) && (q.alphaTest[3] & 1)))
            return va;
        if ((tm & (16 | 32 | 4096)) || !((tm & 16384) && d.replaced && !d.linear) || q.texOffset[0] < 0)
            return -1;
        const int ta = q.texOffset[0];
        return tfx == 0 ? std::min((ta * va) / 128, 255) : tfx == 2 ? std::min(ta + va, 255) : ta;
    }

    // (debug counters: what keeps a state out)
    static const char *recWhyNot(const DrawState &d)
    {
        const int tm = d.push.texMode[2];
        return d.fx ? "native effect" : d.clutSnap || (tm & (kClutSnapFlag | kClutVertexFlag)) ? "CLUT from a target copy" : d.failPass ? "failing-pixel pass"
             : d.mulDst && !d.mulOnce ? "Cd * C (two passes)" : d.stencilDate != 0u ? "DATE (stencil)" : d.push.dest[0] != 0 ? "DATE (copy)" : d.outMode == 5 ? "blend in the shader"
             : d.push.misc[2] == 2.0f ? "C = Ad" : (tm & (16 | 32 | 512)) ? "texture is a target image"
             : ((tm & 16384) ? d.push.texOffset[1] == 0 : static_cast<bool>(d.texture)) ? "texture bound per draw (replacement)"
             : d.blend && d.colorOp != VK_BLEND_OP_ADD ? "subtracting blend" : !recEligible(d) ? "other" : nullptr;
    }

    // ... and two states that can share the record pipeline: its fixed state is the depth test and the scissor.
    // [legendia] `runs`: the depth state and the scissor may differ: the record draw goes by runs of one fixed state
    // then (flushBatch). Two states taking turns that differ in the depth write or the scissor
    // ended the batch at every turn before: 60 to 120 times a picture in the battles and the menus.
    static bool recCompatible(const DrawState &a, const DrawState &b, bool runs = false)
    {
        return (runs && !g_pcEnv_PS2X_PC_NO_REC_RUNS) ||
               (a.depthTest == b.depthTest && a.depthWrite == b.depthWrite && (!a.depthTest || a.depthCompare == b.depthCompare) &&
                std::memcmp(&a.scissor, &b.scissor, sizeof(VkRect2D)) == 0);
    }

    // [legendia] A multitexture pair (pc_draw_pair.vert): the second pass' colour and S/T/Q from binding 1.
    void setPairAttribs(Vulkan::CommandBuffer &c)
    {
        setDrawAttribs(c);
        c.set_vertex_attrib(5, 1, VK_FORMAT_R8G8B8A8_UNORM, offsetof(PcVertex, rgba));
        c.set_vertex_attrib(6, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(PcVertex, s));
    }

    // The draw passes' one subpass: colour attachment 0, also input attachment 0 (the shader's subpassLoad of its own
    // pixel; Granite gives the subpass its self-dependency for the pixel barriers), and the depth-stencil if any.
    static Vulkan::RenderPassInfo::Subpass drawSubpassInfo(bool depthStencil)
    {
        Vulkan::RenderPassInfo::Subpass sp{};
        sp.num_color_attachments = 1;
        sp.color_attachments[0] = 0;
        sp.num_input_attachments = 1;
        sp.input_attachments[0] = 0;
        sp.depth_stencil_mode = depthStencil ? Vulkan::RenderPassInfo::DepthStencil::ReadWrite : Vulkan::RenderPassInfo::DepthStencil::None;
        return sp;
    }

    void warmPipelines(const std::vector<uint64_t> &keys);

    VkPipelineCache variantCacheFor(VkPipelineCache main) // (renderer thread)
    {
        if (variantCache == VK_NULL_HANDLE && main != VK_NULL_HANDLE)
        {
            const VolkDeviceTable &t = device.get_device_table();
            VkPipelineCacheCreateInfo info = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (t.vkCreatePipelineCache(device.get_device(), &info, nullptr, &variantCache) != VK_SUCCESS)
                variantCache = VK_NULL_HANDLE;
            else
            {
                t.vkMergePipelineCaches(device.get_device(), variantCache, 1, &main); // (the variants saved before)
                mainCache = main;
            }
        }
        return variantCache != VK_NULL_HANDLE ? variantCache : main;
    }

    void mergeVariantCache()
    {
        // (any thread: the cache save's; a variant counted done was compiled into variantCache, created before it)
        if (variantCacheDirty.exchange(0, std::memory_order_acq_rel) == 0 || variantCache == VK_NULL_HANDLE)
            return;
        device.get_device_table().vkMergePipelineCaches(device.get_device(), mainCache, 1, &variantCache);
    }

    void variantCompiled(uint64_t key) // (any thread)
    {
        {
            std::lock_guard<std::mutex> lock(variantMutex);
            variantDone.push_back(key);
        }
        variantCacheDirty.fetch_add(1, std::memory_order_release);
        variantDoneCount.fetch_add(1, std::memory_order_release);
    }

    // Whether the draw about to be recorded (pipeline state `k` applied) can use variant `s`; a variant not seen
    // before is queued for the background compile (or found compiled: warmed, or in the pipeline cache's program).
    bool variantReady(uint32_t k, uint32_t s);

    // The draw's variant on the command buffer (after applyPipe, before the draw): the variant when ready, else the
    // full shader.
    void applyVariant(const PcPush &p);

    [[gnu::always_inline]] void count(const std::string &what, uint64_t n = 1)
    {
        if (g_pcCountStats)
            stats[what] += n;
    }
 // open addressing by pointer
    [[gnu::always_inline]] void count(const char *literal, uint64_t n = 1)
    {
        if (g_pcCountStats) // (the check inline: the call itself cost more than the check, per primitive)
            countLiteral(literal, n);
    }

    [[gnu::noinline]] void countLiteral(const char *literal, uint64_t n);

    std::map<std::string, uint64_t> &allStats()
    {
        for (auto &e : literalStats)
            if (e.first)
            {
                stats[e.first] += e.second;
                e = {nullptr, 0};
            }
        return stats;
    }

    // PS2X_PC_DETAIL_STATS=1: the statistics that cost time on every event (names formatted per target and reason,
    // the timers below). Off, only the fixed counters are kept (a pointer and an add).
    static bool detailStats()
    {
        const bool s_on = g_pcEnv_PS2X_PC_DETAIL_STATS;
        return s_on;
    }

    // Room for n vertices; binds their buffer and returns the first vertex's index in it.
    uint32_t vertexRoom(uint32_t n, PcVertex *&dst);

    void ensureCmd()
    {
        if (!cmd)
        {
            cmd = device.request_command_buffer();
            baselineCmd = nullptr; // (a command buffer object can come back from Granite's pool with any state)
            appliedCmd = nullptr;
            static const bool s_hostBarrier = std::getenv("PS2X_PC_HOST_BARRIER") != nullptr; // debug
            if (s_hostBarrier)
                cmd->barrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_MEMORY_READ_BIT);
            if (gpuBusyOn())
                busyTs = cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        }
    }

    // PS2X_PC_GPU_BUSY (profiling): the GPU's busy time, as the sum over command buffers of the time from a timestamp
    // at its start to one at its end ("busy" in Granite's timestamp log). A command buffer runs without waiting on
    // the CPU, so this is the GPU's own work per frame, unlike "frame" (PS2X_PC_GPU_FRAME), which also counts the
    // time the GPU waits for the recording.
    static bool gpuBusyOn()
    {
        const bool s_on = g_pcEnv_PS2X_PC_GPU_BUSY;
        return s_on;
    }
 // fenced submissions by serial (while hashing)
    static std::pair<uint64_t, uint64_t> thashRange()
    {
        static const std::pair<uint64_t, uint64_t> s_range = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_PC_TARGET_HASH"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        return s_range;
    }

    bool thashDone(uint64_t serial)
    {
        for (auto &f : thashFences)
            if (f.first >= serial)
                return f.second->wait_timeout(0);
        return false;
    }

    void thashRecord();

    bool opTraceOn() const
    {
        static const std::pair<uint64_t, uint64_t> s_r = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_PC_OPTRACE"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        return s_r.second && thashScan + 1u >= s_r.first && thashScan + 1u <= s_r.second;
    }

    // Debug PS2X_PC_WAR_DEBUG=1 (with shaders built with PS2X_WAR_DEBUG): uploads (mode 9) mark the physical pages they
    // write with their generation; a draw recorded before an upload that reads a page so marked counts a violation
    // (wardbg[4096], printed at each scanout when it changed).
    static bool warDebug()
    {
        static const bool s_on = std::getenv("PS2X_PC_WAR_DEBUG") != nullptr;
        return s_on;
    }

    uint32_t warNext()
    {
        ++warGen;
        if ((warGen & 0xFFFFFu) == 0u)
            ++warGen;
        return warGen & 0xFFFFFu;
    }

    // The host wrote a physical page (index < 4096) or a CLUT slot (4200 + slot): marked with a generation of its own.
    void warStampHost(uint32_t index)
    {
        if (!warDebug())
            return;
        auto *d = static_cast<uint32_t *>(device.map_host_buffer(warBuffer(), Vulkan::MEMORY_ACCESS_WRITE_BIT));
        d[index] = warNext() | 0x80000000u;
        device.unmap_host_buffer(warBuffer(), Vulkan::MEMORY_ACCESS_WRITE_BIT);
    }

    void warReport();

    void rhashAfterBatch(const DrawKey &key, const DrawState &ds);

    void thashDumpMaybe(uint64_t scan, const ThashBuf &r, const uint8_t *d, uint32_t hsh);

    void thashPoll();

    void submitCmd(Vulkan::Fence *fence = nullptr);

    void gpuSection(const char *tag)
    {
        const bool s_on = g_pcEnv_PS2X_PC_GPU_TIME;
        if (!s_on || tag == gpuTag)
            return;
        ensureCmd();
        auto ts = cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        if (gpuTs && gpuTag)
            device.register_time_interval("pc", gpuTs, ts, gpuTag);
        gpuTs = ts;
        gpuTag = tag;
    }

    static GpuUseInfo gpuUseInfo(GpuUse u);

    void gpuUse(const void *res, GpuUse u);

    void gpuUse(const Vulkan::Image *image, GpuUse u) { gpuUse(static_cast<const void *>(image), u); }

    void gpuUse(const Vulkan::Buffer *buf, GpuUse u) { gpuUse(static_cast<const void *>(buf), u); }

    static bool auditOn()
    {
        static const bool s_on = std::getenv("PS2X_PC_SYNC_AUDIT") != nullptr;
        return s_on;
    }

    static uint32_t auStages(VkPipelineStageFlags2 f);

    static uint32_t auAccess(VkAccessFlags2 a);

    // A source scope covers the logically earlier graphics stages too; a destination scope the later ones.
    static uint32_t auSrc(uint32_t m)
    {
        const uint32_t g = m & kAuGfx;
        if (g)
            m |= (std::bit_floor(g) << 1) - 1u; // every graphics stage up to the latest in it
        return m;
    }

    static uint32_t auDst(uint32_t m)
    {
        const uint32_t g = m & kAuGfx;
        if (g)
            m |= kAuGfx & ~((g & (0u - g)) - 1u); // every graphics stage from the earliest in it
        return m;
    }
 // (PS2X_PC_SYNC_AUDIT: per scanout)
    void auditOp(const char *what, int64_t a = 0)
    {
        if (opTraceOn()) // (debug PS2X_PC_OPTRACE: every GPU operation with its target, and the draw generation)
            std::fprintf(stderr, "[op] %llu op %s fbp=%lld gen=%u\n", static_cast<unsigned long long>(thashScan + 1u), what,
                         static_cast<long long>(a), warGen & 0xFFFFFu);
        if (!auditOn())
            return;
        auCur = {++auIndex, what, a};
        for (const char *c = what; *c; ++c)
            auStreamHash = (auStreamHash ^ static_cast<uint8_t>(*c)) * 1099511628211ull;
        auStreamHash = (auStreamHash ^ static_cast<uint64_t>(a)) * 1099511628211ull;
        ++auStreamOps;
    }

    void auditBarrier(VkPipelineStageFlags2 src, VkAccessFlags2 srcA, VkPipelineStageFlags2 dst, VkAccessFlags2 dstA);

    void auditFull();

    // One access of the current operation (auditOp) to `res`.
    void auditAccess(const void *res, VkPipelineStageFlags2 stage, VkAccessFlags2 access);

    void auditAttachmentWrite(const void *res, VkPipelineStageFlags2 stage, VkAccessFlags2 access)
    {
        if (!auditOn() || !res)
            return;
        AuState &st = auStates[res];
        st.w.any = true;
        st.w.stage = auStages(stage);
        st.w.access = auAccess(access) & kAcWrites;
        st.w.chain = st.w.stage;
        st.w.available = false;
        st.w.vis.fill(0u);
        st.w.op = auCur;
    }

    void auditImage(const Vulkan::Image *img, VkPipelineStageFlags2 stage, VkAccessFlags2 access)
    {
        auditAccess(static_cast<const void *>(img), stage, access);
    }

    void auditBuffer(const Vulkan::Buffer *buf, VkPipelineStageFlags2 stage, VkAccessFlags2 access)
    {
        auditAccess(static_cast<const void *>(buf), stage, access);
    }

    static bool syncFullDebug()
    {
        const bool s_on = g_pcEnv_PS2X_PC_SYNC_FULL;
        return s_on;
    }

    // Whether the declared uses need a barrier (a draw in an open pass then ends the pass first).
    bool gpuSyncNeeded() const { return syncSrcStage != 0 || (syncFullDebug() && !syncQueued.empty()); }
 // (debug PS2X_PC_OPTRACE: the VRAM dispatch mode of the sync, -1 elsewhere)
    void gpuSync(std::source_location syncLoc = std::source_location::current());

    // A new image: Granite moves it to its layout (GENERAL) in a command buffer of its own; to us that transition is
    // a write that the first use waits for.
    Vulkan::ImageHandle createImage(const Vulkan::ImageCreateInfo &info, const Vulkan::ImageInitialData *init = nullptr)
    {
        Vulkan::ImageHandle h = device.create_image(info, init);
        if (h)
            syncStates[static_cast<const void *>(h.get())] = {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, 0, 0, {}};
        return h;
    }

    // A full barrier: every earlier access is complete and visible, nothing is tracked any more. For the rare paths
    // (growth, read-backs, debug checks) and the frame's end. Called with no uses queued.
    void gpuFullBarrier()
    {
        ensureCmd();
        cmd->full_barrier();
        auditFull();
        syncStates.clear();
        syncSrcStage = syncDstStage = 0;
        syncSrcAccess = syncDstAccess = 0;
        syncQueued.clear();
    }

    void endPass(const char *why = "pass end: other")
    {
        if (passOpen)
        {
            cmd->end_render_pass();
            appliedCmd = nullptr;
            count(why); // the stats (PS2X_PC_STATS_LOG): what ends render passes
            passOpen = false;
            passColor = passDepth = nullptr;
            passDs = nullptr;
        }
    }

    void submitAndWait();

    Vulkan::Program *drawProgram(bool dual = false);
    // A draw's variant (drawSpec and the bits below; 0: the full shader) and the shading rate that goes with it.
    static void useSpec(Vulkan::CommandBuffer &c, uint32_t s);
    // [legendia] Whether a batch is shaded once per 2 x 2 pixels (draw/batch.cpp).
    bool coarseBatch(const DrawState &ds, const std::vector<PcVertex> &verts) const;
    bool coarseState(const DrawState &ds) const;
    Vulkan::ImageHandle sceneDepthCopy(const Target &depth, const VkRect2D &r);

    Vulkan::Program *pairProgram();
    Vulkan::Program *recProgram();
    Vulkan::Program *pairRecProgram();

    Vulkan::Program *loadProgram();

    Vulkan::Program *stencilProgram();

    Vulkan::Program *depthCopyProgram();

    Vulkan::Program *vramProgram();

    // [legendia] The linear images (linBind) as one table the draws index (set 2, bindless: texture2D uLin[], sampled
    // with uLinSampler, set 1 binding 2): a draw names its image by its slot in push constants (texOffset.y = slot + 1),
    // so a batch with another image rewrites no descriptor (with a descriptor per image, the descriptor writes cost the
    // GS worker ~1.5 % of its time in a crowd). The layout as Granite's own bindless pools have it.
    static void linLayout(Vulkan::ResourceLayout &fl)
    {
        fl.sets[1].sampler_mask |= (1u << 2) | (1u << 3); // 3: nearest (replacement images in the table)
        fl.sets[1].meta[2].array_size = 1;
        fl.sets[1].meta[3].array_size = 1;
        fl.sets[2].separate_image_mask = 1u;
        fl.sets[2].meta[0].array_size = Vulkan::DescriptorSetLayout::UNSIZED_ARRAY;
        for (unsigned i = 1; i < Vulkan::VULKAN_NUM_BINDINGS; ++i)
            fl.sets[2].meta[i].array_size = 1;
        fl.bindless_set_mask |= 1u << 2;
    }

    Vulkan::Image *dummyImage()
    {
        if (!dummy)
        {
            const uint32_t px = 0xFFFFFFFFu;
            Vulkan::ImageInitialData init{&px, 0, 0};
            dummy = createImage(Vulkan::ImageCreateInfo::immutable_2d_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM), &init);
        }
        return dummy.get();
    }


    // ================================================================== VRAM <-> target conversion
    uint32_t readPixel(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const;

    void writePixel(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t v);

    static uint32_t ct16ToRgba(uint32_t c) // 5-bit channels shifted up, alpha raw bit (expanded by TEXA where used)
    {
        return ((c & 0x1Fu) << 3) | (((c >> 5) & 0x1Fu) << 11) | (((c >> 10) & 0x1Fu) << 19) | ((c & 0x8000u) ? 0x80000000u : 0u);
    }

    // A target pixel's RGBA8 / depth value from what the VRAM copy holds there, and back.
    uint32_t vramToTarget(const Target &t, uint32_t raw) const
    {
        if (t.psm == GS_PSM_CT16 || t.psm == GS_PSM_CT16S)
            return ct16ToRgba(raw);
        if (t.psm == GS_PSM_CT24)
            return raw & 0x00FFFFFFu;
        return raw;
    }

    uint32_t targetToVram(const Target &t, uint32_t px) const
    {
        if (t.psm == GS_PSM_CT16 || t.psm == GS_PSM_CT16S)
            return ((px >> 3) & 0x1Fu) | (((px >> 11) & 0x1Fu) << 5) | (((px >> 19) & 0x1Fu) << 10) | ((px & 0x80000000u) ? 0x8000u : 0u);
        return px;
    }

    double depthScale(uint32_t psm) const
    {
        return psm == GS_PSM_Z32 ? 4294967296.0 : (psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) ? 65536.0 : 16777216.0;
    }


    // The rows of a target image that hold the given pages (rectangles in target pixels).
    void pageRect(const Target &t, uint32_t page, int &x, int &y, int &w, int &h) const
    {
        const PageDims d = pageDims(t.psm);
        const uint32_t perRow = std::max<uint32_t>(1u, (t.fbw * 64u) / d.w);
        const uint32_t rel = (page + kPages - t.fbp) % kPages;
        x = static_cast<int>((rel % perRow) * d.w);
        y = static_cast<int>((rel / perRow) * d.h);
        w = static_cast<int>(d.w);
        h = static_cast<int>(d.h);
    }

    PageSet targetPages(const Target &t) const
    {
        if (t.pagesHeight == t.height)
            return t.pages;
        return pagesOf(t.fbp, t.fbw, t.psm, 0, 0, static_cast<int>(t.width), static_cast<int>(t.height));
    }

    bool loadPushFor(const Target &t, const PageSet &need, LoadPush &push, int &y0, int &y1);

    // The load as a draw in the open draw pass, the target one of its attachments (the VRAM read synchronised).
    void loadDrawInPass(const Target &t, const LoadPush &push, int y0, int y1);

    PageSet claimLoad(Target &t, const PageSet &pages);
    void countHeldElsewhere(const Target &t, const PageSet &need, const char *how);
 // flushBatch's (keeps its capacity)
    // Claimed loads done now, each as loadPages does it (in the open pass when the target is attached, else in a pass
    // of its own).
    void runLoadsNow(const std::vector<std::pair<Target *, PageSet>> &loads)
    {
        for (const auto &l : loads)
        {
            l.first->loadedPages &= ~l.second;
            loadPages(*l.first, l.second);
            count("page loads: with the batch, ahead of it");
        }
    }

    void addBatchLoad(Target &t, const PageSet &need)
    {
        if (need.none())
            return;
        // The load reads these pages from the VRAM on the GPU: transfers queued over them run before the batch
        // (flushBatch). Left queued, they ran after the load and the target's later write-back covered them: the
        // movie's frame lost its last columns while the game drew its fade into the frame's own buffer (the
        // opening movie skipped with START, 2026-12-14).
        batchReads |= need;
        for (auto &l : batchLoads)
            if (l.first == &t)
            {
                l.second |= need;
                return;
            }
        batchLoads.emplace_back(&t, need);
    }

    void loadPages(Target &t, const PageSet &pages);


    // Debug: PS2X_PC_TRACE_PAGE=n prints the draws that mark VRAM page n and the write-backs over it.
    static int tracePage()
    {
        return g_pcTracePage;
    }

    // Writes the target's GPU pages into the GPU VRAM in the GS layout (pc_vram.comp mode 1): no wait, no host copy.
    void writeBack(Target &t, const char *why = "other", const PageSet *only = nullptr);

    static ClutLoadKey clutLoadKey(const GSTex0Reg &tex0, const GSTexClutReg &texclut, uint64_t vramSerial)
    {
        const bool t4 = tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH;
        ClutLoadKey k;
        // What the load reads and where it puts it: CBP, CPSM, CSM, the entry count (T4 or not) and CSA (T4); with
        // CSM2 the buffer width and offsets too.
        k.tex0 = static_cast<uint64_t>(tex0.cbp) | (static_cast<uint64_t>(tex0.cpsm) << 16) | (static_cast<uint64_t>(tex0.csm) << 24) |
                 (static_cast<uint64_t>(t4 ? 1u : 0u) << 25) | (static_cast<uint64_t>(t4 ? (tex0.csa & 0x1Fu) : 0u) << 26);
        k.texclut = tex0.csm != 0u ? (static_cast<uint64_t>(texclut.cbw) | (static_cast<uint64_t>(texclut.cou) << 16) | (static_cast<uint64_t>(texclut.cov) << 32)) : 0u;
        k.vramSerial = vramSerial;
        return k;
    }

    void flushCluts(const char *why = "CLUT loads run: other");

    // Host-written data for one dispatch or draw: a slice of the command buffer's staging blocks (storage usable).
    BufRef transient(const void *data, VkDeviceSize size)
    {
        ensureCmd();
        const VkDeviceSize padded = (size + 15u) & ~VkDeviceSize(15);
        auto alloc = cmd->request_scratch_buffer_memory(padded);
        std::memcpy(alloc.host, data, static_cast<size_t>(size));
        if (padded > size)
            std::memset(alloc.host + size, 0, static_cast<size_t>(padded - size));
        // [legendia] One reference per block (consecutive slices mostly share one), moved in: each copy of the handle
        // was an atomic increment (and the allocation's own a decrement) on every draw's data.
        const Vulkan::Buffer *block = alloc.buffer.get();
        if (transientKeep.empty() || transientKeep.back().get() != block)
            transientKeep.push_back(std::move(alloc.buffer));
        return {block, alloc.offset, padded};
    }

    void dispatchVram(const VramPush &p, uint32_t invocations, const Vulkan::Buffer *aux, const Vulkan::Image *image,
                      const Vulkan::Buffer *descs = nullptr)
    {
        dispatchVram(p, invocations, BufRef{aux}, image, BufRef{descs});
    }

    void dispatchVram(const VramPush &p, uint32_t invocations, BufRef aux, const Vulkan::Image *image, BufRef descs, uint32_t groupsY = 1);

    // Brings host-written pages (Reset, WriteVram) of the host copy to the GPU VRAM.
    void ensureVram()
    {
        if (vramDirty.any())
        {
            endPass("pass end: VRAM upload (host pages)");
            uploadVram();
        }
    }

    // The GPU VRAM back into the host copy (targets written back first): for gs_compare and host reads.
    void readRing(uint32_t slot, uint32_t *out);

    void downloadVram();


    // Before the VRAM copy's pages are read on the CPU: every target's GPU writes there go back first.
    // [legendia] gpuAny holds every page some target has in its gpuPages (and may hold more: a write-back does not
    // take its pages out; a walk that finds none makes it exact again). Asked several thousand times a frame, by
    // every upload, CLUT load and texture bind, nearly always with the answer "none".
    void syncPagesToVram(const PageSet &pages, const char *why = "texture read")
    {
        if ((gpuAny & pages).none())
            return;
        if (detailStats())
            count(std::string("page sync walks: ") + why);
        bool found = false;
        for (auto &t : targets)
            if ((t->gpuPages & pages).any())
            {
                writeBack(*t, why, &pages);
                found = true;
            }
        if (!found)
        {
            if (detailStats())
                count(std::string("page sync walks that found no target: ") + why);
            gpuAny.reset();
            for (const auto &t : targets)
                gpuAny |= t->gpuPages;
        }
    }

    // [legendia] A draw's pages marked as written on the GPU (beside the target's own gpuPages): into gpuAny, and
    // the table of resolved states emptied when one of them reads a page (fast_path_state.h FastEntry).
    void noteGpuRect(const PageRect &r)
    {
        addRectPages(gpuAny, r);
        if (namedPages.any() && rectTouches(namedPages, r))
            namedKill(pagesOfRect(r));
        if (fastTableLive && rectTouches(fastTableTex, r))
            dropFastTable();
    }

    // The GS's texture cache (bindTexture): draws with the same texture read what the first one read until a
    // TEXFLUSH; GPU writes to pages it has not read yet go back to the VRAM first.
    static uint64_t texCacheKeyOf(const GSTex0Reg &tex)
    {
        return static_cast<uint64_t>(tex.tbp0) | (static_cast<uint64_t>(tex.tbw) << 14) | (static_cast<uint64_t>(tex.psm) << 20) |
               (static_cast<uint64_t>(tex.tw) << 26) | (static_cast<uint64_t>(tex.th) << 30);
    }
    // A texture read from a target image (bindTexture's render-to-texture rules): the cache holds one texture, so
    // another one empties it, as one read from the VRAM does (texCacheTouch). Without this a draw that reads its own
    // target kept the copy taken at its first read while other textures were read and the target was drawn on in
    // between (the battle transition's blur buffers, two halves of one image: stale streaks).
    void texCacheOther(const GSTex0Reg &tex)
    {
        if (!(texCacheValid && texCacheKey == texCacheKeyOf(tex)))
            texCacheValid = false;
    }
    void texCacheTouch(uint64_t cacheKey, const PageSet &pages)
    {
        if (texCacheValid && texCacheKey == cacheKey)
        {
            // The cache holds what was read before; pages this texture never read before are read now.
            const PageSet fresh = pages & ~texCachePages;
            if (fresh.any())
            {
                syncPagesToVram(fresh);
                texCachePages |= fresh;
            }
            count("textures from the texture cache (no write-back)");
        }
        else
        {
            syncPagesToVram(pages);
            texCacheValid = true;
            texCacheKey = cacheKey;
            texCachePages = pages;
        }
    }
    // The CLUT mirror (trClut) holds the CLUT buffer's entries in every block (the buffer loaded on the CPU).
    bool clutMirrorSame() const
    {
        if (!cpuClutKnown)
            return false;
        for (uint32_t blk = 0; blk < 16u; ++blk)
            if (cpuClutTrVer[blk] != trClutBlockVer[blk] || cpuClutTrVer[blk] == kNoVer)
                return false;
        return true;
    }
    // TEXFLUSH: the GS's texture cache is empty. A state whose texture no target has drawn on resolves as before
    // (the fast path gives the texture cache what bindTexture would, submitOne); any other resolves again.
    void texFlush()
    {
        texCacheValid = false;
        if (fastValid && !fastTableOk)
            ++resolveEpoch;
    }

    // After the VRAM copy's pages were written on the CPU: targets drop their copies of those pages.
    // (named: the named areas are seen to, namedKillWords.)
    void invalidatePages(const PageSet &pages, bool named = false)
    {
        ++resolveEpoch;
        texCacheValid = false;
        ++resolveEpoch;
        for (auto &t : targets)
            t->loadedPages &= ~pages;
        forEachPage(pages, [&](uint32_t p) { ++pageVersion[p]; });
        stampPages(pages, named); // (stampWho: the caller's)
    }

    static uint64_t poolKey(uint32_t w, uint32_t h, VkFormat f) { return (static_cast<uint64_t>(w) << 40) | (static_cast<uint64_t>(h) << 16) | f; }

    Vulkan::ImageHandle takeImage(const Vulkan::ImageCreateInfo &info);

    void returnImage(const Vulkan::ImageHandle &image)
    {
        if (image && !g_pcEnv_PS2X_PC_NO_IMAGEPOOL) // debug switch: dropped (destroyed when the GPU is done), not kept
            imagePool[poolKey(image->get_width(), image->get_height(), image->get_format())].push_back(image);
    }

    static uint64_t targetImageKey(uint32_t width, uint32_t rows, bool depth)
    {
        return static_cast<uint64_t>(width & 0xFFFFu) | (static_cast<uint64_t>(rows & 0xFFFFu) << 16) | (depth ? 1ull << 32 : 0ull);
    }

    Vulkan::ImageCreateInfo targetImageInfo(uint32_t width, uint32_t rows, bool depth) const
    {
        auto info = Vulkan::ImageCreateInfo::render_target(width * scale, rows * scale, depth ? kDepthStencilFormat : VK_FORMAT_R8G8B8A8_UNORM);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (depth ? 0u : VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
        static const bool s_storage = std::getenv("PS2X_PC_TARGET_STORAGE") != nullptr; // debug: storage usage (no colour compression on AMD)
        if (s_storage && !depth)
            info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        static const bool s_mutable = std::getenv("PS2X_PC_TARGET_MUTABLE") != nullptr; // debug: any view format (no colour compression)
        if (s_mutable)
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        return info;
    }

    void makeListedTargetImages();

    void allocateTarget(Target &t, uint32_t rows);


    // [legendia] Pages of one target's image copied into another's (the same format, another width or base: a page
    // is the same block of pixels in both): what a page load would give from the VRAM the source just wrote back, at
    // the image's scale. The water in the forest goes through a half-size blur buffer the game draws at two widths
    // (fbp 336 as 512 and as 256 pixels wide) each frame: reloaded from the VRAM at every change, the buffer kept only
    // the GS's own pixels, and at scale 4 the water showed 8x8 blocks. The first sub-pixel of each GS pixel (what
    // write-backs read) is the same either way, so the VRAM is unchanged.
    void carryPages(const Target &src, Target &dst, const PageSet &pages);


    // rows: how far down (in the buffer's own rows, from its base page) the draw reaches.
    // wantDx/wantDy >= 0: the buffer must sit at that offset in its target (a depth buffer at the colour buffer's
    // offset, so one pixel is the same pixel in both attachments): another target is made at the matching base.
    Target *resolveTarget(uint32_t fbp, uint32_t fbw, uint32_t psm, bool depth, const PageSet &touched, uint32_t rows, int32_t &dx, int32_t &dy,
                          int32_t wantDx = -1, int32_t wantDy = -1);


    // ================================================================== textures
    uint32_t expandTexa(uint32_t rgba, uint32_t psm, const GSTexaReg &texa) const
    {
        if (psm == GS_PSM_CT24)
        {
            const bool black = (rgba & 0x00FFFFFFu) == 0u;
            return (rgba & 0x00FFFFFFu) | ((texa.aem && black) ? 0u : (static_cast<uint32_t>(texa.ta0) << 24));
        }
        if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S)
        {
            const bool black = (rgba & 0x00FFFFFFu) == 0u;
            const bool stp = (rgba & 0x80000000u) != 0u;
            const uint32_t a = (texa.aem && black && !stp) ? 0u : (stp ? texa.ta1 : texa.ta0);
            return (rgba & 0x00FFFFFFu) | (a << 24);
        }
        return rgba;
    }

    uint64_t stateSignature(const GSDrawState &st) const;

    static bool is32(uint32_t psm) { return psm == GS_PSM_CT32 || psm == GS_PSM_CT24 || psm == GS_PSM_Z32 || psm == GS_PSM_Z24; }

    static bool isZ(uint32_t psm) { return (psm & 0x30u) == 0x30u; }

    void stampPages(const PageSet &pages, bool named = false)
    {
        if (pages.none())
            return;
        if (!named && !namedSettling && (namedPages & pages).any())
            namedKill(pages);
        ++vramStampNow;
        forEachPage(pages, [&](uint32_t p) { pageStamp[p] = vramStampNow; pageStampWho[p] = stampWho; });
        if ((fastDs.texFlags & kTcFlag) && !fastDs.named)
            fastValid = false; // (its entry may hold the pages as they were)
        if (fastTableLive && (fastTableTex & pages).any()) // (a texture one of the table's states reads)
            dropFastTable();
        else
            dropFastTableIf([](const DrawState &d) { return (d.texFlags & kTcFlag) != 0; });
    }

    bool tcVersionedPending() const
    {
        for (const TcReq &r : tcPending)
            if (r.hashed)
                return true;
        return false;
    }

    uint32_t tcOldestVersion(bool &any) const
    {
        any = false;
        uint32_t oldest = 0;
        for (const TcReq &r : tcPending)
            if (r.hashed && (!any || versionAge(r.version) > versionAge(oldest)))
            {
                oldest = r.version;
                any = true;
            }
        return oldest;
    }

    static uint64_t tcKey(uint32_t tbp0, uint32_t tbw, uint32_t psm)
    {
        return static_cast<uint64_t>(tbp0) | (static_cast<uint64_t>(tbw) << 14) | (static_cast<uint64_t>(psm) << 20);
    }

    static uint32_t tcBits(uint32_t psm);
 // the value's width (gs_addr.h gsLocate); 0: not cached
    // Every page the rectangle's texels can live in (gs_addr.h gsLocate: columns past the buffer width continue in the
    // next row's pages, a block offset in TBP0 carries into the next page).
    static PageSet tcPagesOf(uint32_t tbp0, uint32_t tbw, uint32_t psm, int x0, int y0, int x1, int y1)
    {
        PageSet out;
        const PageDims d = pageDims(psm);
        const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(tbw, 1u) * 64u) / d.w);
        for (uint32_t py = static_cast<uint32_t>(y0) / d.h; py <= static_cast<uint32_t>(y1 - 1) / d.h; ++py)
            for (uint32_t px = static_cast<uint32_t>(x0) / d.w; px <= static_cast<uint32_t>(x1 - 1) / d.w; ++px)
            {
                const uint32_t pg = (tbp0 >> 5) + py * perRow + px;
                out.set(pg % kPages);
                if (tbp0 & 31u)
                    out.set((pg + 1u) % kPages);
            }
        return out;
    }

    bool tcPageHashed(uint32_t p);

    // The 256-byte block (of the 16384) texel (x, y) lives in (gs_addr.h gsLocate).
    uint32_t tcBlockOf(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const;

    // Every block the rectangle's texels live in: one texel of each 8 x 8 cell (blocks are 8 x 8 texels or larger,
    // aligned to their size).
    std::vector<uint16_t> tcBlocksOf(uint32_t psm, uint32_t bp, uint32_t bw, int x0, int y0, int w, int h) const
    {
        std::vector<uint16_t> out;
        for (int cy = y0 & ~7; cy < y0 + h; cy += 8)
            for (int cx = x0 & ~7; cx < x0 + w; cx += 8)
                out.push_back(static_cast<uint16_t>(tcBlockOf(psm, bp, bw, static_cast<uint32_t>(std::max(cx, x0)) & 2047u,
                                                              static_cast<uint32_t>(std::max(cy, y0)) & 2047u)));
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    // The group's blocks' content now (false: a page the CPU does not know), once per vramStampNow.
    bool tcGroupContent(TcGroup &g, uint64_t &out);

    // The group's entry that holds what the VRAM holds now: the last one when no page was written since it was decoded
    // (or found valid), else the one decoded from the same content; kTcNone when there is none.
    uint32_t tcFind(uint32_t gi);

    uint32_t tcGroupFor(const GSTex0Reg &tex, int x0, int y0, int w, int h);

    // The draw reads the entry only when it holds every texel the draw's wrap mode can reach (`reach`: TW x TH for
    // REPEAT and CLAMP, the region otherwise): the texels Submit estimates a primitive reads are an estimate, and the
    // fast path keeps the draw state for later primitives. Otherwise the GS layout, as without the cache.
    bool tcUse(DrawState &ds, uint32_t entry, const int reach[4])
    {
        const TcEntry &e = tcEntries[entry];
        const TcGroup &g = tcGroups[e.group];
        if (g.x0 > reach[0] || g.y0 > reach[1] || g.x0 + g.w < reach[2] || g.y0 + g.h < reach[3])
        {
            count("texture cache: entry holds only the texels estimated (not used)");
            return false;
        }
        ds.push.texOffset[0] = static_cast<int32_t>(e.word);
        ds.texFlags |= kTcFlag;
        tcUsedEntry = entry;
        return true;
    }

    bool linTable();

    // The sampler of linear and replacement images: with texFilter the trilinear, anisotropic one (the constructor sets
    // how many samples), otherwise level 0 alone, bilinear.
    static Vulkan::StockSampler linSampler()
    {
        return texFilter() != 0 ? Vulkan::StockSampler::DefaultGeometryFilterWrap : Vulkan::StockSampler::LinearWrap;
    }

    // Before a draw with drawProgram or pairProgram: the current table bound (once per command buffer and table).
    void linBindTable()
    {
        if (linTableDirty)
        {
            linTableDirty = false;
            linTable();
        }
        if (!linSet && !linTable())
        {
            if (!linSet)
                return;
        }
        if (linBoundCmd != cmd.get() || linBoundSubmit != submitCount || linBoundGen != linSetGen)
        {
            cmd->set_bindless(2, linSet);
            linBoundCmd = cmd.get();
            linBoundSubmit = submitCount;
            linBoundGen = linSetGen;
        }
        cmd->set_sampler(1, 2, linSampler());
        cmd->set_sampler(1, 3, Vulkan::StockSampler::NearestWrap); // (a replacement image drawn without the bilinear filter)
    }

    // [legendia] A replacement image's slot in the table + 1 with bit 30 (pc_draw.frag replacementTexel), or 0: no
    // table, the image goes in uTex as before. Slots not used for a while are let go, unless a state still names them.
    int32_t trTableSlot(const Vulkan::ImageHandle &img)
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_TR_TABLE") != nullptr; // debug
        if (s_off || linTableBroken)
            return 0;
        auto it = trSlots.find(img.get());
        if (it != trSlots.end())
        {
            it->second.lastUse = submitCount;
            return static_cast<int32_t>((it->second.slot + 1u) | 0x40000000u);
        }
        if (trSlots.size() >= 2048u && trSlotsSwept != submitCount)
        {
            trSlotsSwept = submitCount;
            auto names = [](const DrawState &d, uint32_t slot) { return d.replaced && static_cast<uint32_t>(d.push.texOffset[1]) == ((slot + 1u) | 0x40000000u); };
            for (auto e = trSlots.begin(); e != trSlots.end();)
            {
                const uint32_t slot = e->second.slot;
                bool held = e->second.lastUse + 600u > submitCount || names(batchState, slot) || names(submitDs, slot) || names(pairState, slot);
                for (const BatchRec &r : batchRecs)
                    held = held || names(r.ds, slot) || (r.paired && names(r.pair, slot));
                if (held)
                {
                    ++e;
                    continue;
                }
                if (names(fastDs, slot))
                    fastValid = false;
                dropFastTableIf([&](const DrawState &d) { return names(d, slot); });
                linSlots[slot].reset();
                linSlotsFree.push_back(slot);
                ++namedGen;
                e = trSlots.erase(e);
                count("texture pack: table slots let go");
            }
        }
        if (linSlotsFree.empty() && linSlots.size() >= kLinMaxSlots)
            return 0;
        uint32_t slot;
        if (!linSlotsFree.empty())
        {
            slot = linSlotsFree.back();
            linSlotsFree.pop_back();
        }
        else
        {
            slot = static_cast<uint32_t>(linSlots.size());
            linSlots.emplace_back();
        }
        linSlots[slot] = img;
        trSlots[img.get()] = {slot, submitCount};
        linTableDirty = true;
        count("texture pack: table slots given");
        return static_cast<int32_t>((slot + 1u) | 0x40000000u);
    }

    // A block of 16 CLUT entries' hash (the same colours name the same image whichever buffer they come from).
    static uint64_t linPalBlockHash(const uint32_t *c)
    {
        uint64_t bh = 0xCBF29CE484222325ull;
        for (uint32_t i = 0; i < 16u; ++i)
            bh = (bh ^ c[i]) * 0x100000001B3ull;
        return bh;
    }

    bool linTexelContent(uint32_t gi, const int (&r)[4], uint64_t &out);

    static uint64_t linMix(uint64_t h, uint64_t v)
    {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        return h * 0xBF58476D1CE4E5B9ull;
    }

    void linBind(DrawState &ds, const GSTex0Reg &curTex0);

    void linApply(DrawState &ds, const LinImage &li)
    {
        ds.linMinA = li.minA;
        ds.coverA = li.coverA;
        ds.push.texOffset[1] = static_cast<int32_t>(li.slot) + 1;
        ds.replaced = true;
        ds.linear = true;
        ds.texFlags |= kTrFlag;
        ds.push.texMode[2] |= kTrFlag;
        count("linear images: draws");
    }

    Vulkan::Program *texRgbaProgram();
    Vulkan::Program *texMipProgram();
    void linMips(const Vulkan::Image &image); // its smaller levels from level 0 (written just before)

    // The queued images, made now (outside a render pass; before the decodes, which may reuse an entry's words).
    void linRun();

    void trEvict();
    void trReadsTick(); // the disc's reads since the last frame (texpack/preload.h): their images asked for ahead
    void trLearn(const texrep::Name &n); // an image a draw asked for that no read had asked for ahead
    // A draw needs the image: asked for now, or, when it was asked for ahead and has not come, waited for.
    void trNeed(const texrep::Name &n, TrImage &ti)
    {
        if (ti.state == 0)
            trRequest(n, ti);
        else if (ti.state == 1 && ti.ahead)
        {
            ti.ahead = false;
            ++trAsked;
            count("texrep: images asked ahead that a draw had to wait for");
            trLoader.hurry(n);
            trWaitFirst(n);
        }
    }

    void trWaitFirst(const texrep::Name &n)
    {
        if (trWaitLeftMs <= 0.0)
        {
            trShort = true;
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool got = trLoader.waitFor(n, t0 + std::chrono::microseconds(static_cast<int64_t>(trWaitLeftMs * 1000.0)));
        trWaitLeftMs -= std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        count(got ? "texrep: first images waited for" : "texrep: first images not ready within the wait");
        if (got)
            trTakeLoaded();
        else
            trShort = true;
    }

    void trTakeLoaded()
    {
        trDone.clear();
        trLoader.take(trDone);
        for (auto &d : trDone)
        {
            // (an image asked for ahead that no draw has waited for is not one the frame was short of)
            if (TrImage &ti = trImages[d.name]; ti.ahead)
                ti.ahead = false;
            else if (trAsked)
                --trAsked;
            trTakeOne(d);
        }
        trDone.clear();
    }

    void trTakeOne(texrep::Loader::Done &d);
    void trOpen();                                      // the pack read, the first time
    void trRequest(const texrep::Name &n, TrImage &ti); // an image of the pack asked for (ti.state 0)

    static void trStage(Vulkan::Device &dev, texrep::Loader::Done &d, unsigned threadIndex);

    uint64_t trClutHash(const GSDrawState &st);

    bool trWordKnown(uint32_t word) const
    {
        word &= 0xFFFFFu;
        return hostValid.test(word >> 11) || ((wordKnown[word >> 6] >> (word & 63u)) & 1u) != 0u;
    }

    bool trBlockKnown(uint32_t block) const
    {
        block &= 0x3FFFu;
        return hostValid.test(block >> 5) || wordKnown[block] == ~0ull;
    }

    void trClutLoad(const GSTex0Reg &tex0, const GSTexClutReg &texclut, bool allKnown = false, const PageSet *readPages = nullptr);

    void trClutUnknown(const GSTex0Reg &tex0)
    {
        const bool t4 = tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH;
        const uint32_t base = clutBase(tex0.csa, t4);
        const uint32_t n = std::min<uint32_t>(t4 ? 16u : 256u, 256u - base);
        bool changed = false;
        for (uint32_t k = 0; k < n; ++k)
        {
            if (trClutOk[base + k])
                ++trClutBlockVer[(base + k) >> 4];
            changed = changed || trClutOk[base + k];
            trClutOk[base + k] = false;
        }
        if (changed)
            ++trClutVer;
    }

    // [legendia] A load the renderer did on the CPU (loadClut): its entries are in cpuClut already, read from pages the
    // CPU knows, so every one is known. Compared and copied as a block instead of read again through the swizzle.
    void trClutFromCpu(uint32_t base, uint32_t n)
    {
        const bool same = std::memcmp(trClut.data() + base, cpuClut.data() + base, n * sizeof(uint32_t)) == 0 &&
                          std::memchr(trClutOk.data() + base, 0, n) == nullptr;
        if (same)
            return;
        std::memcpy(trClut.data() + base, cpuClut.data() + base, n * sizeof(uint32_t));
        std::memset(trClutOk.data() + base, 1, n);
        for (uint32_t k = base >> 4; k < ((base + n + 15u) >> 4) && k < 16u; ++k)
            ++trClutBlockVer[k];
        ++trClutVer;
    }

    // Whether the entries hashClut reads for this binding are known.
    bool trClutKnownFor(const GSTex0Reg &tex) const
    {
        if (!texrep::fourBit(tex.psm))
            return std::all_of(trClutOk.begin(), trClutOk.end(), [](bool b) { return b; });
        const uint32_t a = (tex.csa & 15u) << 4, b = (tex.csa & 31u) << 4;
        for (uint32_t k = 0; k < 16u; ++k)
            if (!trClutOk[a + k] || !trClutOk[(b + k) & 255u])
                return false;
        return true;
    }

    void trRemember(TrBind &b, uint64_t k1, uint64_t k2, uint64_t clut, const PageSet &pages, TrImage *image)
    {
        if (pages.count() > b.pages.size())
            return; // (a texture over many pages: worked out each time)
        b.k1 = k1;
        b.k2 = k2;
        b.npages = 0;
        b.stamp = 0;
        forEachPage(pages, [&](uint32_t p) { b.pages[b.npages++] = static_cast<uint16_t>(p); b.stamp = std::max<uint64_t>(b.stamp, pageStamp[p]); });
        b.clut = clut;
        b.image = image;
        b.valid = b.stamp != 0u;
        if (trBinds.size() > 65536u)
            trBinds.clear(); // (b is gone too; it is only remembered)
    }

    // Debug PS2X_TEX_REPLACE_TRACE=<first>,<last> (vblanks): one line per lookup in that range (texture, palette, hit).
    Vulkan::ImageHandle trLookup(const GSDrawState &st, int &maxA);

    Vulkan::ImageHandle trLookupImpl(const GSDrawState &st, int &maxA);


    void tcBind(const GSDrawState &st, DrawState &ds);

    // An entry a draw state still refers to (the batch being recorded, the primitive being submitted, the fast path's).
    bool tcHeld(uint32_t word, bool &onlyFast) const
    {
        auto holds = [&](const DrawState &d) { return (d.texFlags & kTcFlag) && !d.named && static_cast<uint32_t>(d.push.texOffset[0]) == word; };
        bool other = holds(batchState) || holds(submitDs) || (pairHeld && holds(pairState));
        for (const BatchRec &r : batchRecs) // (the batch's other records, and their pairs)
            other = other || holds(r.ds) || (r.paired && holds(r.pair));
        onlyFast = !other && fastValid && holds(fastDs);
        return other || onlyFast;
    }

    void tcDrop(uint32_t i)
    {
        TcEntry &e = tcEntries[i];
        if (!e.live)
            return;
        e.live = false;
        TcGroup &g = tcGroups[e.group];
        if (g.current == i)
            g.current = kTcNone;
        if (e.hashed)
        {
            auto it = g.byContent.find(e.content);
            if (it != g.byContent.end() && it->second == i)
                g.byContent.erase(it);
        }
    }

    // The ring's oldest entry gives its words back; false when a draw state still refers to it.
    bool tcPopOldest();

    // Room for `words` at the ring's head: the entries in the way go (oldest first, in address order after the head).
    bool tcAlloc(uint32_t words, uint32_t &at);

    void tcClear()
    {
        tcGroups.clear();
        linTexelMemo.clear();
        tcGroupsByKey.clear();
        tcEntries.clear();
        tcFree.clear();
        tcRing.clear();
        tcPending.clear();
        tcHead = 0;
        PageSet all;
        all.set();
        stampPages(all);
    }

    void tcDecodeOne(uint32_t gi, uint32_t version, uint64_t stamp, bool hashed, uint64_t content);

    void tcRunDecodes(bool versionedOnly = false);


    static std::array<int, 4> texReach(const GSDrawState &st);
    bool bindTexture(const GSDrawState &st, DrawState &ds, const Target *drawTarget);

    // ---- [legendia] Textures and palettes by name (textures/named.cpp)
    bool namedOn() const;
    uint32_t namedShapeFor(const GsKeptPacket::Patch &p);
    template <typename F>
    uint32_t namedShapeOfWords(const ShapeKey &key, F &&forWords);
    uint8_t namedPair(uint32_t a, uint32_t b);
    void namedAdd(const NamedArea &a);
    void namedDropArea(uint32_t i);
    void namedSharing(uint32_t shape, std::vector<uint32_t> &out);
    uint64_t namedStanding(uint32_t shape);
    uint64_t namedClutName(const GSTex0Reg &tex0, uint64_t &area, uint32_t *wordsShape = nullptr);
    uint64_t namedKey(const GSDrawState &st);
    NamedTex *namedFind(const GSDrawState &st, uint64_t stateGen, uint64_t &key);
    uint64_t namedSignature(const GSDrawState &st, uint64_t stateGen, const NamedTex &t);
    bool namedWants(uint64_t key);
    void namedLearn(uint64_t key, const DrawState &ds);
    void namedUse(NamedTex &t);
    void namedBind(DrawState &ds, const NamedTex &t);
    void namedBindLinear(DrawState &ds, const NamedTex &t);
    void namedKill(const PageSet &pages);
    void namedKillWords(const uint32_t *patch, uint32_t count, const PageSet &pages);
    bool namedUpload(const GsKeptPacket *k, const GsKeptPacket::Patch *p);
    bool namedLoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    void namedSettleLog(const char *why);
    void namedSettlePages(const PageSet &need, const char *why);
    void namedCarry(const NamedItem e);
    void namedSettle(const char *why);
    void namedForgetClut();
    void namedReset();
    static bool namedCheck();
    void namedCompare(const NamedTex &t, const GSDrawState &st, const DrawState &ds);
    bool modelBox(const GSDrawState &st, GSPrimGeom &g) const;
    void namedFrame();
    void clutLoadNow(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
 // by image size
    void snapDrop()
    {
        snapTargetId = 0;
        snapSrc = nullptr;
    }

    void snapMark(const Target &t, int x0, int y0, int x1, int y1)
    {
        if (snapTargetId != t.id || x1 <= x0 || y1 <= y0)
            return;
        x0 = std::max(x0, 0) >> 3;
        y0 = std::max(y0, 0) >> 3;
        x1 = std::min<int>((x1 + 7) >> 3, static_cast<int>(snapBw));
        y1 = std::min<int>((y1 + 7) >> 3, static_cast<int>(snapBh));
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
            {
                const uint32_t i = static_cast<uint32_t>(y) * snapBw + static_cast<uint32_t>(x);
                snapDirtyBits[i >> 6] |= 1ull << (i & 63u);
            }
    }

    void snapMarkPages(const Target &t, const PageSet &pages)
    {
        if (snapTargetId != t.id)
            return;
        forEachPage(pages, [&](uint32_t pg)
                    {
                        if (snapPre.test(pg) && pageStamp[pg] == snapPreStamp[pg])
                            return; // (the copy holds what the load puts there)
                        int px, py, pw, ph;
                        pageRect(t, pg, px, py, pw, ph);
                        snapMark(t, px, py, px + pw, py + ph);
                    });
    }

    bool snapClean(int x0, int y0, int x1, int y1) const
    {
        for (int y = y0 >> 3; y < ((y1 + 7) >> 3); ++y)
            for (int x = x0 >> 3; x < ((x1 + 7) >> 3); ++x)
            {
                const uint32_t i = static_cast<uint32_t>(y) * snapBw + static_cast<uint32_t>(x);
                if (snapDirtyBits[i >> 6] & (1ull << (i & 63u)))
                    return false;
            }
        return true;
    }

    // The page-local position (in blocks) of CT32 block b of a page (the GS's block table).
    static void blockPos32(uint32_t b, int &bx, int &by)
    {
        static const uint8_t kTable[4][8] = {{0, 1, 4, 5, 16, 17, 20, 21}, {2, 3, 6, 7, 18, 19, 22, 23},
                                             {8, 9, 12, 13, 24, 25, 28, 29}, {10, 11, 14, 15, 26, 27, 30, 31}};
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 8; ++x)
                if (kTable[y][x] == b)
                {
                    bx = x;
                    by = y;
                    return;
                }
        bx = by = -1;
    }

    // A full CSM1 CT32 load of a T8 CLUT whose entries a single CT32 target holds (written by the GPU, the only
    // target that did): read from a copy of that target instead of writing it back and loading through the VRAM. The
    // copy is taken when the entries' blocks were written since the last one (normally once per loop over the image).
    bool clutFromTarget(const GSTex0Reg &tex0);

    void snapTake(Target &t);

    // The 256 entries at (x, y) of a target copy into a new ring slot (pc_vram.comp mode 11): for a draw or load that
    // needs the CLUT buffer as a slot (a partial load after it, a T4 draw, a draw whose uDest holds its own copy).
    int32_t clutSnapToRing(const Vulkan::Image &image, int32_t x, int32_t y, const char *why);

    // The last nv vertices of the batch read the CLUT at (clutSnapX, clutSnapY) (kClutVertexFlag; exact in a float,
    // which the shader rounds), and the primitive's pixels count as written now for the copy (snapMark): the batch's
    // box would cover the next loads' blocks too and take a new copy at each.
    void clutPerVertex(const Target &color, int nv, int x0, int y0, int x1, int y1)
    {
        const float pos = static_cast<float>((static_cast<uint32_t>(clutSnapX) >> 3) | ((static_cast<uint32_t>(clutSnapY) >> 3) << 8));
        for (PcVertex *p = batch.data() + batch.size() - nv, *e = batch.data() + batch.size(); p != e; ++p)
            p->fog = pos;
        snapMark(color, x0, y0, x1, y1);
        count("CLUTs read from a target copy: position per primitive");
    }

    void clutSnapMaterialize(const char *why)
    {
        clutSnapActive = false;
        clutGpuSlot = clutSnapToRing(*snapImage, clutSnapX, clutSnapY, why);
        clut16 = false;
        ++resolveEpoch;
    }


    void fxReplay();


    void nativeMarker(uint64_t value);

    bool runDepthCopy(const std::vector<uint64_t> &w);


    // CLUT n of the library (CT32, CSM1, at page work - n - 1): its block address, the VRAM brought up to date.
    void fxPalette(uint32_t work, uint32_t n, int32_t &base)
    {
        const uint32_t page = (work + kPages - n - 1u) % kPages;
        PageSet p;
        p.set(page);
        syncPagesToVram(p);
        base = static_cast<int32_t>(page * 32u);
    }


    bool runFx(const std::vector<uint64_t> &w);
    struct FxPass;
    void fxDrawPages(const FxPass &pass);
    void fxDone();
    bool runStarBright(uint64_t w);
    bool runBufferMax(uint64_t w);
    bool runWobble(uint64_t w);
    bool runHaze(const std::vector<uint64_t> &w);
    bool runTint(uint64_t w);
    bool fxTables(FxGpu &gpu, uint32_t used);
    bool runMist(uint64_t w);
    bool runStarGrey(uint64_t w);
    bool runStarNorm(uint64_t w);
    bool starBright(uint32_t work, uint32_t grey);
    void starPass(const Vulkan::Image &to, const Vulkan::Image &from, const Vulkan::Image &from2, int mode, int b0, int b1, uint32_t w, uint32_t h);
    void starFlush(const char *why);
    bool mistRun(const std::vector<uint64_t> &w, const nativefx::Parsed &fx, FxGpu &gpu);
    bool mistPass(int kind);
    void mistFlat(uint32_t part);
    bool runGlow(uint64_t w, uint64_t v);
    bool runFocusSave(uint64_t w);
    void debugDumpImage(const Vulkan::Image &image, const char *name);
    bool runFocus(uint64_t w);
    bool runFreezeBlur(uint64_t w);
    bool runStarDown(uint64_t w);
    bool runStarStreaks(const std::vector<uint64_t> &w);
    bool runShadowBegin(uint64_t w);
    bool runShadowSave(uint64_t w);
    bool runShadowCast();
    bool runShadowList(bool end, bool nativeEnd = false);
    bool runShadowEnd(const std::vector<uint64_t> &w);
    bool runFieldShadow(const std::vector<uint64_t> &w);
    Target *shadowZ(const PageSet &pages, uint32_t rows, int32_t &ox, int32_t &oy);
    void shadowCopy(const Vulkan::Image &dst, const Vulkan::Image &src, const Vulkan::Image *frame, int x, int y, int w, int h, int ax, int ay);
    void z24Alpha(uint32_t base, int px0, int py0, int px1, int py1, uint32_t value = 0x80u);
    void topBytes(Target &t, const PageSet &sel);
    void topBytesSet(Target &t, const PageSet &pages, uint32_t value);
    bool clearDepthHalves(const GSDrawState &st, const GSVertex &v, int bx0, int by0, int bx1, int by1);
    bool clearDepthHalves(const GSDrawState &st, const GSVertex &v, const std::array<int, 4> *boxes, size_t boxCount);
    bool clearDepthHalvesSeries(const GSDrawState &st, const GSVertex *vertices, uint32_t count, const GSPrimGeom *geometry);
    std::vector<std::array<int, 4>> halfClearBoxes;

    Vulkan::ImageHandle scanout(uint64_t pmode, uint64_t dispfb1, uint64_t display1, uint64_t dispfb2, uint64_t display2);


    // ================================================================== drawing
    void setupBlend(const GSDrawState &st, DrawState &ds);


    void Submit(const GSPrimitiveBatch &b)
    {
        submitOne(b.state, b.stateGen, b.vertices.data(), b.vertexCount);
    }

    static Letterbox letterboxMode()
    {
        static const Letterbox s_mode = []()
        {
            if (!std::getenv("PS2X_PATCH_WIDESCREEN"))
                return Letterbox::Stretch;
            const char *v = std::getenv("PS2X_FMV_ASPECT");
            const std::string m = v ? v : "";
            // fill is the default (the user's choice, 2026-12-11); stretch only when asked for.
            return (m == "4:3" || m == "43") ? Letterbox::Classic : m == "stretch" ? Letterbox::Stretch : Letterbox::Fill;
        }();
        return s_mode;
    }

    // The vertices with the fill mapping in out (when the mode is fill); false: not such a picture (or not fill).
    bool letterboxPicture(const GSDrawState &st, const GSVertex *v, int n, GSVertex *out)
    {
        legendia_letterbox::Result r;
        const bool fill = letterboxMode() == Letterbox::Fill;
        // (The texels the check reads are made current in the VRAM copy, and the palette is the CLUT buffer's. A
        // picture that fades in from white has a palette the game draws: that one is taken from the target's image
        // (clutFromTarget) and is never in the VRAM copy, where the check read it, so the bars did not read as black
        // and the picture was shown unfilled; the user, 2026-12-19.)
        int paletteFrom = -1; // (debug log: 0 at CBP, 1 the CLUT buffer, 2 not known)
        const legendia_letterbox::Prepare prepare = [&](int x0, int y0, int x1, int y1, const uint32_t *&clut)
        {
            const GSTex0Reg &tx = st.context.tex0;
            PageSet pages = tcPagesOf(tx.tbp0, tx.tbw, tx.psm, x0, y0, x1, y1);
            pages.set((tx.cbp >> 5) % kPages);
            pages.set(((tx.cbp >> 5) + 1u) % kPages);
            namedSettlePages(pages, "letterboxed picture");
            syncPagesToVram(pages, "letterboxed picture");
            paletteFrom = clutSnapActive ? 2 : 0;
            return clutSnapActive ? legendia_letterbox::Palette::Unknown : legendia_letterbox::Palette::AtCbp;
        };
        int why = 0;
        if (!legendia_letterbox::detect(st, v, n, vram, r, fill ? out : nullptr, &prepare, &why))
        {
            // Debug PS2X_PC_LETTERBOX_LOG=1: each large 8-bit textured draw that is not taken as such a picture (the
            // step of the check that said no, and the rows it found), once per answer.
            static const bool s_log = std::getenv("PS2X_PC_LETTERBOX_LOG") != nullptr;
            if (s_log)
            {
                static std::unordered_set<uint64_t> s_seen;
                const int q[7] = {why, r.top, r.bot, r.r0, r.r1, paletteFrom, static_cast<int>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) / 1000u)};
                if (why >= 10 && s_seen.insert(fnv(fnv(1469598103934665603ull, q, sizeof(q)), &st.context.tex0, sizeof(st.context.tex0))).second)
                    std::fprintf(stderr, "[gs] picture: not taken (step %d, band rows %d-%d of %d-%d, %.2f:1; tbp %u cbp %u; palette %d)\n", why, r.top, r.bot, r.r0, r.r1, r.aspect,
                                 static_cast<unsigned>(st.context.tex0.tbp0), static_cast<unsigned>(st.context.tex0.cbp), paletteFrom);
            }
            return false;
        }
        if (g_legendiaPicturePresents.exchange(4, std::memory_order_relaxed) == 0)
            std::fprintf(stderr, "[gs] picture: letterboxed still (tbp %u cbp %u, band rows %d-%d of %d-%d, %.2f:1)\n", st.context.tex0.tbp0,
                         st.context.tex0.cbp, r.top, r.bot, r.r0, r.r1, r.aspect);
        return fill;
    }

    void submitSeries(const GSDrawState &st, uint64_t stateGen, const GSVertex *vertices, uint32_t count, uint8_t per,
                      const GSPrimGeom *geometry = nullptr, const PcVertex *preVerts = nullptr);

    // The game's text (text/text_atlas.cpp).
    using PackGlyph = TextState::PackGlyph;
    void textSeries(const GSDrawState &state, uint64_t stateGen, const GSVertex *vertices, uint32_t count, const GSPrimGeom *geometry, const PcVertex *preVerts);
    void textUpload(uint32_t known);
    uint32_t textSource(uint32_t id);
    void textPackName(uint32_t id, PackGlyph &p);
    NamedTex *textTexture(uint32_t source);
    Vulkan::Program *textCopyProgram();

    // One primitive of a series as submitOne would take it on the fast path, with the state, targets and batch of the
    // previous one (submitSeries checks those); false: not on the fast path or another alpha MSB (submitOne takes it).
    // The caller adds the vertices.
    // (See failBoxes.)
    bool overFailBoxes(size_t count, int bx0, int by0, int bx1, int by1) const
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_FAIL_BOXES") != nullptr; // debug: the order not kept
        if (s_off)
            return false;
        bool over = false;
        for (size_t i = 0; i < count; ++i)
        {
            const std::array<int32_t, 4> &b = failBoxes[i];
            over = over || (bx0 < b[2] && bx1 > b[0] && by0 < b[3] && by1 > b[1]);
        }
        return over;
    }

    [[gnu::always_inline]] bool appendToBatch(const GSDrawState &st, const GSVertex *bv, int n, const GSPrimGeom &g)
    {
        const int bx0 = g.box[0], by0 = g.box[1], bx1 = g.box[2], by1 = g.box[3];
        if (failBoxesPrior != 0u && overFailBoxes(failBoxesPrior, bx0, by0, bx1, by1))
            return false;
        if (fastDs.failPass)
            failBoxes.push_back({bx0, by0, bx1, by1});
        const GSContext &ctx = st.context;
        const bool tbv = st.prim.tme && (g.flags & GSPrimGeom::kTexBox) != 0u;
        if (st.prim.tme)
        {
            const GSTex0Reg &tx = ctx.tex0;
            const PageRect texRect = tbv ? pageRectOf(tx.tbp0 >> 5, tx.tbw, tx.psm, g.texBox[0], g.texBox[1], g.texBox[2], g.texBox[3])
                                         : pageRectOf(tx.tbp0 >> 5, tx.tbw, tx.psm, 0, 0, 1 << std::min<int>(tx.tw, 10), 1 << std::min<int>(tx.th, 10));
            if (!(fastDs.named || texRect.empty() || rectInside(texRect, fastTexRect) || rectPagesIn(texRect, fastTexPages)))
                return false;
        }
        const PageRect cr = pageRectOf(fastColor->fbp, fastColor->fbw, fastColor->psm, bx0, by0, bx1, by1);
        if (!(rectInside(cr, fastColorRect) || rectPagesIn(cr, fastColor->loadedPages)))
            return false;
        PageRect zr;
        if (fastDepth)
        {
            zr = pageRectOf(fastDepth->fbp, fastDepth->fbw, fastDepth->psm, bx0, by0, bx1, by1);
            if (!(rectInside(zr, fastDepthRect) || rectPagesIn(zr, fastDepth->loadedPages)))
                return false;
        }
        if (!namedLog.empty() && (rectTouches(namedLogPages, cr) || rectTouches(namedLogPages, zr)))
            return false; // (what was noted for those pages first: submitOne)
        // The alpha MSB (as submitOne: FBA, texture alpha, else the vertices' with flat shading's last one in all).
        int msb = -1;
        if ((fastDs.writeMask & 8u) != 0u || (fastDs.failPass && (fastDs.failWriteMask & 8u) != 0u))
        {
            if (fastDs.push.misc[1] != 0.0f)
                msb = 1;
            else if (fastDs.fx || (st.prim.tme && (fastDs.push.alphaTest[3] & 1) != 0))
                msb = 2;
            else
            {
                const int first = (st.prim.type == GS_PRIM_SPRITE && n >= 2) ? 1 : 0;
                int ones = 0, total = 0;
                for (int i = first; i < n; ++i, ++total)
                    ones += (st.prim.iip ? bv[i].a : bv[n - 1].a) >= 0x80 ? 1 : 0;
                msb = ones == 0 ? 0 : ones == total ? 1 : 2;
            }
        }
        if (msb != lastPrimMsb)
            return false;
        // Cd * C in one pass or two (as submitOne decides it per primitive: part of the state).
        if (fastDs.mulDst && fastDs.push.misc[2] == 0.0f)
        {
            int va = 0;
            for (int i = (st.prim.type == GS_PRIM_SPRITE && n >= 2) ? 1 : 0; i < n; ++i)
                va = std::max(va, static_cast<int>(bv[i].a));
            const int bound = alphaUpperBound(fastDs, va);
            if ((bound >= 0 && bound <= 128) != fastDs.mulOnce)
                return false;
        }
        texBoxValid = tbv;
        if (tbv)
            for (int c = 0; c < 4; ++c)
                texBox[c] = g.texBox[c];
        batchBox[0] = std::min(batchBox[0], bx0);
        batchBox[1] = std::min(batchBox[1], by0);
        batchBox[2] = std::max(batchBox[2], bx1);
        batchBox[3] = std::max(batchBox[3], by1);
        if (!(markEpoch == gpuMarkEpoch && markColorId == fastColor->id && rectInside(cr, markColorRect)))
        {
            addRectPages(fastColor->gpuPages, cr);
            addRectPages(feedbackStale, cr);
            noteGpuRect(cr);
            markColorRect = cr;
            markColorId = fastColor->id;
            markDepthId = 0;
            markEpoch = gpuMarkEpoch;
        }
        if (fastDepth && fastDs.depthWrite && !(markEpoch == gpuMarkEpoch && markDepthId == fastDepth->id && rectInside(zr, markDepthRect)))
        {
            addRectPages(fastDepth->gpuPages, zr);
            noteGpuRect(zr);
            markDepthRect = zr;
            markDepthId = fastDepth->id;
        }
        return true;
    }

    // geometry: the primitive's GSPrimGeom from the decode thread (SeriesGeometry); null: worked out here. preVerts:
    // its preCount vertices from the decode thread (SeriesVertices, at offset 0); null: worked out here.
    void submitOne(const GSDrawState &st, uint64_t stateGen, const GSVertex *bv, int bn, const GSPrimGeom *geometry = nullptr,
                   const PcVertex *preVerts = nullptr, int preCount = 0);

    void watchAfterDraw(const DrawKey &key, const DrawState &ds, const std::vector<PcVertex> &vv);

    void watchPrint();
 // flushBatch's vertices (see there)

    // The depth-stencil image's stencil bit 0 from the colour target's alpha MSB (pc_stencil.frag, twice with REPLACE:
    // reference 1 where alpha >= 0x80, 0 elsewhere), over the whole image: the colour and depth-stencil images hold
    // the same pixels at the same coordinates (a depth target sits at its colour target's offset; a colour target's
    // own stencil image is its size). One render pass outside the draws' (the colour image is read as a texture).
    void stencilSync(Vulkan::Image &dsImage, StencilState &state, Target &color, int32_t dx, int32_t dy);

    static uint32_t drawsPerSubmit() // PS2X_PC_DRAWS_PER_SUBMIT (debug)
    {
        return g_pcDrawsPerSubmit ? g_pcDrawsPerSubmit : kDrawsPerSubmit;
    }

    // [legendia] Multitexture pairs (pairVerts): whether a primitive in state `a` can be drawn in one draw with the
    // batch in state `b` before it (the same targets and offset checked by the caller).
    bool pairable(const DrawState &b, const DrawState &a, const Target &color)
    {
        if (g_pcEnv_PS2X_PC_NO_PAIRS || g_pcEnv_PS2X_PC_NO_VARIANTS || g_pcEnv_PS2X_PC_NO_VERTEX_CHUNK)
            return false;
        static const bool s_noAd = std::getenv("PS2X_PC_NO_PAIR_AD") != nullptr; // debug: C = Ad pairs from a copy, as before
        const char *why = pairWhyNot(b, a, !s_noAd && color.psm == GS_PSM_CT32);
        if (why && detailStats() && !b.blend && b.writeMask == 0xFu && a.blend && a.writeMask == 7u)
            count(std::string("pairs not taken: ") + why);
        return why == nullptr;
    }

    // ---- [legendia] The GPU model path (model/model_draw.h, model/model_render.cpp): a model block is drawn from its
    // mesh on the GPU by pc_model.vert. A batch then holds model instances (ModelInst) in the vertices' place, one
    // per block and pass, drawn instanced; everything else about the batch is as for vertices.
    struct ModelSub
    {
        uint8_t pass, fog, aMin, aMax; // (the range of the vertices' alpha, known without running the program)
    };
    Vulkan::BufferHandle modelPool;      // the meshes by slot (kMeshSlots x kSlotWords words)
    uint32_t *modelPoolMap = nullptr;
    model::BlockHdr modelHdr{};          // the block the next model draws belong to
    model::Extents modelExt{};
    std::vector<uint32_t> modelRows;
    bool modelValid = false;
    uint32_t modelRowBase = ~0u;         // the block's (or its material's) constant rows in batchRows (~0: not there yet)
    uint32_t modelRecord = ~0u;          // the block's record there: where its constants and its matrices are
    void modelPutRows();
    // A material's strips at once (model/model_group.h): the matrices come once per VIF1 chain, into a table here, and
    // into a batch's rows once.
    std::vector<uint32_t> modelMatrices;          // the chain's table
    struct MatrixRow
    {
        uint64_t epoch = 0;
        uint32_t row = 0;
    };
    std::vector<MatrixRow> modelMatrixRows;       // where each is in the batch's rows (epoch: modelRowsEpoch)
    uint64_t modelRowsEpoch = 1;
    const model::GroupStrip *modelStrip = nullptr; // the strip the model draws are for (nullptr: a block with its own rows)
    std::vector<model::GroupDraw> groupStrips;
    // [legendia] A pass of a model group's material, resolved: what submitOne works out for a draw in that GS state
    // (the draw state, the targets, the state's hash), kept from the first strip's draw for the group's other strips.
    // It stands while resolveEpoch and namedDrop do, as an entry of the fast path's tables does.
    struct ModelResolved
    {
        bool valid = false;
        uint64_t key = 0; // (materialKey; 0: no pass)
        DrawState ds;
        NamedTex *named = nullptr;
        Target *color = nullptr, *depth = nullptr;
        int32_t dx = 0, dy = 0;
        uint64_t hash = 0;
        PageSet texPages;
        int alphaMsb = -1;
        uint32_t stencilDate = 0;
        int32_t dest0 = 0;
        uint64_t epoch = 0, drop = 0;
    };
    // The passes resolved, by the state's signature and its texture's name (materialKey): a material comes back group
    // after group, and each of its passes is resolved once for as long as it stands.
    std::vector<ModelResolved> matPasses = std::vector<ModelResolved>(1024);
    struct StripCheck // submitOne: what a strip's first resolved pass found for its box (reset with every strip)
    {
        bool ok = false;
        Target *color = nullptr, *depth = nullptr;
        int32_t dx = 0, dy = 0;
        uint64_t buffers = 0, epoch = 0, drop = 0, serial = 0;
        int32_t box[4] = {};
        PageRect cr, zr; // the box's pages of the two targets
    };
    StripCheck stripCheck;
    bool stripCheckRes(ModelResolved &res, const GSContext &ctx, bool depthUsed, uint32_t fpsm, uint32_t zpsm, int bx0, int by0, int bx1, int by1);
    // [legendia] submitOne / stripPairAgain: a group's strip went into the batch as one instance with a pair's record,
    // its base and light pass both kept ones; the batch as it stood then. The next strip of the group is appended
    // from this while the batch stands so.
    struct StripPair
    {
        bool ok = false, baseSet = false, depthWrite = false;
        ModelResolved *base = nullptr, *light = nullptr;
        uint64_t baseKey = 0, lightKey = 0, hPair = 0, sealMix = 0;
        size_t callBase = ~size_t(0), basePos = 0, batchSize = 0, ranges = 0, recs = 0;
        uint32_t rec = 0, basePassAndFog = 0, lightPassAndFog = 0;
        int baseClass = 0, lightMsb = 0;
        decltype(GSContext::scissor) scissor{};
        decltype(GSContext::xyoffset) xyoffset{};
    };
    StripPair stripPair;
    // [legendia] A material's pair, kept from picture to picture (submitOne makes it where a group's first strip's
    // base and light pass, both kept passes, became one instance; firstPairTake draws from it): the two draw states
    // as the pair's record holds them, for one class of the strip's vertex alpha and one alpha of the light pass'
    // constant colour. With it a group's first strip goes into the batch as one instance of its material, without
    // its two passes going through submitOne (submitModelFirst holds the base pass until the next pass is seen).
    struct FirstBase
    {
        bool set = false, depthWrite = false;
        ModelResolved *res = nullptr;
        uint64_t key = 0, seq = 0;
        size_t pos = 0;
        int cls = 0;
        uint32_t passAndFog = 0;
        decltype(GSContext::scissor) scissor{};
        decltype(GSContext::xyoffset) xyoffset{};
    };
    FirstBase firstBase;
    struct FirstPair
    {
        bool valid = false, depthWrite = false, runsOk = false;
        ModelResolved *base = nullptr, *light = nullptr;
        uint64_t baseKey = 0, lightKey = 0, hBase = 0, hLight = 0, epoch = 0, drop = 0; // (the hashes without sealMix)
        int cls = 0, lightMsb = 0;
        uint32_t basePassAndFog = 0, lightPassAndFog = 0, lightA = 0;
        decltype(GSContext::scissor) scissor{};
        decltype(GSContext::xyoffset) xyoffset{};
        DrawState baseDs{}, lightDs{};
    };
    static constexpr size_t kFirstPairs = 4096;
    std::vector<FirstPair> firstPairs;
    static size_t firstPairSlot(uint64_t baseKey, int cls) { return static_cast<size_t>(((baseKey + static_cast<uint64_t>(cls)) * 0x9E3779B97F4A7C15ull) >> 52); }
    struct HeldFirst // a first strip's base pass, held for its light pass
    {
        bool on = false;
        GSDrawState st;
        uint64_t gen = 0, seq = 0, key = 0;
        uint32_t passAndFog = 0;
        ModelResolved *slot = nullptr;
        NamedTex *nt = nullptr;
        size_t call = ~size_t(0);
        size_t plan = 0;
    };
    HeldFirst heldFirst;
    uint64_t firstSeq = 0, firstSeqNow = 0; // submitModelFirst's calls, counted; the one being drawn
    bool firstPairTake(const GSDrawState &lightSt, uint32_t lightPassAndFog, ModelResolved *rl, NamedTex *lightNt);
    // (looked: the name and the key are the caller's, worked out just now)
    void submitModelFirstNow(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog, size_t call, uint64_t seq, bool looked = false, NamedTex *nt = nullptr, uint64_t key = 0);
    void modelRelease(); // the held pass drawn the general way (before anything else is done)
    size_t groupCallCur = ~size_t(0); // the group's call being drawn (groupCalls' number)
    bool stripPairAgain(size_t k);
    ModelResolved *resUse = nullptr, *resCapture = nullptr; // submitOne: the pass to draw with; where to keep what it resolves
    void submitModelFirst(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog); // a group's first strip's pass (or a block's)
    void groupCallAgain(size_t k);                // a later strip's pass
    NamedTex *materialName(const GSDrawState &st, uint64_t stateGen, uint64_t pure);
    uint64_t materialKey(uint64_t pure, const NamedTex *t);
    uint64_t stateSignaturePure(const GSDrawState &st);
    struct GroupCall // the first strip's passes, made again for the others
    {
        GSDrawState state;      // a pass
        uint64_t gen;
        uint32_t passAndFog;
        uint64_t sig;           // its state's signature (submitOne), with the CLUT it was worked out with
        int32_t clutSlot;
        bool clut16;
        NamedTex *named;        // its texture by name (then it needs no palette loaded)
        uint64_t namedAt;       // (namedGen then)
        bool plain;             // no texture
        size_t load;            // the CLUT load before it (groupLoads' number; ~0: none of the group's)
        ModelResolved *res;     // the pass as resolved (matPasses; nullptr: none kept), when its key is resKey still
        uint64_t resKey;
    };
    static constexpr int32_t kNoClutSlot = -0x40000000; // (no state is resolved with it)
    std::vector<GroupCall> groupCalls;
    std::vector<std::pair<GSTex0Reg, GSTexClutReg>> groupLoads;
    // The materials the frontend has defined (GSPcBackend::DefineModelMaterial), by its number.
    std::vector<std::vector<GSModelMaterialOp>> materialOps;
    std::vector<std::vector<uint64_t>> materialPures; // each draw's stateSignaturePure, worked out once
    const uint64_t *materialPure = nullptr;           // the pass being submitted is a known material's: its signature
    bool groupOpen = false;
    bool groupSnap = false;                        // one of the passes took its CLUT from a target copy or a pending load
    bool submitFastOnly = false, submitMissed = false; // submitOne: only a state already resolved; it was not
    void modelPoolReady();
    void modelGroup(const void *block, uint32_t bytes);
    void modelGroupStrip(size_t i);
    void noteGroupDraw(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog, ModelResolved *res, bool nameKnown, NamedTex *name);
    void noteGroupClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    bool batchModel = false;             // the batch holds model instances
    std::vector<uint32_t> batchRows, flushRows; // the batch's instance rows
    bool fastModel = false;              // the fast path's state was taken for a model draw
    const ModelSub *modelSub = nullptr;  // submitOne runs for a model draw
    bool pipeModel = false, appliedModel = false; // flushBatch draws model instances; the program applyPipe set
    Vulkan::Program *modelProgramFor(int kind); // 0 one state, 1 draw records, 2 records that may hold a pair
    Vulkan::Program *modelProgram() { return modelProgramFor(0); }
    // The instances' vertices are worked out once each by pc_model.comp (ModelChunk, common.h).
    Vulkan::Program *modelCompProg = nullptr;
    Vulkan::Program *modelComputeProgram();
    ModelChunk modelCur;                            // the chunk being filled (no buffers: none)
    std::vector<ModelChunk> modelFree, modelDone;   // to use again; full, retired with the next submission
    uint32_t modelRoom(uint32_t jobs, uint32_t rowWords, uint32_t outWords); // the first job's index in modelCur
    void modelDispatch(bool close);                 // modelCur's new jobs in a dispatch; close: the chunk is full
    // A block's base pass as the batch's last instance (its index; ~0: none) and its lowest vertex alpha: the block's
    // light pass right after it joins that instance as its pair (submitOne). recFreshAt: the batch's last range began
    // there with a record made for it.
    uint32_t modelPairAt = ~0u, recFreshAt = ~0u;
    uint8_t modelBaseAMin = 0;
    // The block's first pass (kPassXyz) wrote an alpha from 0x80 up over the block's triangles, here: where the base
    // pass then fails its alpha test (the texture's holes), a light pass with DATE on alpha under 0x80 draws nothing,
    // as the one draw of the pair does.
    struct ModelHoles
    {
        const Target *color = nullptr;
        int32_t dx = 0, dy = 0;
        VkRect2D scissor{};
    } modelHoles;
    bool modelHolesUnlit(const DrawState &light, const Target *color, int32_t dx, int32_t dy) const
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_HOLES") != nullptr; // debug
        return !s_off && pairDate(light) == 4 && modelHoles.color == color && modelHoles.dx == dx && modelHoles.dy == dy &&
               std::memcmp(&modelHoles.scissor, &light.scissor, sizeof(VkRect2D)) == 0;
    }
    bool modelPair(const DrawState &ds, uint64_t h);
    void modelBlock(const void *block, uint32_t bytes);
    void submitModel(const GSDrawState &st, uint64_t stateGen, uint32_t passAndFog);
    // The batch's geometry in one draw call: n vertices from `first`, or n instances of a strip's triangles.
    void drawGeom(Vulkan::CommandBuffer &c, size_t n, uint32_t first)
    {
        if (pipeModel)
            c.draw(3u * (model::kMaxVerts - 2u), static_cast<uint32_t>(n), 0u, first); // (first: the first job)
        else
            c.draw(static_cast<uint32_t>(n), 1u, first, 0u);
    }

    // The next n second-pass vertices have the positions of the base vertices they pair with.
    bool pairSame(const PcVertex *v, size_t n) const
    {
        const size_t at = pairFrom + pairVerts.size();
        if (at + n > batch.size())
            return false;
        for (size_t i = 0; i < n; ++i)
        {
            const PcVertex &q = batch[at + i];
            if (q.x != v[i].x || q.y != v[i].y || q.z != v[i].z)
                return false;
        }
        return true;
    }

    // The base pass' alpha test passes every pixel (a pixel it drops would leave the second pass to blend over the
    // target as it was, which the one draw cannot do): the lowest alpha its vertices and texture can give.
    // everyTexel: not counting a texture pack image's own holes as passing (those get no second pass either, so the
    // pair is right, but its one draw must keep the alpha test: BatchRec::pairHoles).
    bool pairBasePasses(bool everyTexel = false) const;
    bool pairBasePassesFor(const DrawState &base, uint32_t va, bool everyTexel = false) const; // (va: the base primitives' lowest vertex alpha)
    bool pairBasePassesFor(uint32_t va, bool everyTexel = false) const { return pairBasePassesFor(batchState, va, everyTexel); }

    // [legendia] The pair being recorded is whole (every base primitive of the batch's last range has its second
    // pass, the base pass' alpha test passes everywhere) and the record program can draw its base pass: it becomes a
    // record with its pair (drawn in one draw with the batch's other records, pairRecProgram), and the batch goes
    // on. False: left as it is (drawn as before, when the batch ends).
    bool commitPair()
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_PAIR_REC") != nullptr; // debug
        if (!pairing || s_off || !recOk || pairBroken || pairVerts.empty() || pairVerts.size() != batch.size() - pairFrom || !batchKey.depth ||
            batchRecs.size() >= 4096u || !recEligible(batchState) || !pairBasePasses())
            return false;
        if (batchRecs.empty())
        {
            batchRecs.push_back({batchState, batchKey.stateHash, batchVer});
            batchVer = kNoVersion;
            batchRanges.clear();
            batchRanges.emplace_back(0u, 0u);
        }
        uint32_t idx = batchRanges.back().second;
        bool shared = false;
        for (size_t k = 0; k + 1u < batchRanges.size(); ++k)
            shared = shared || batchRanges[k].second == idx;
        if (shared) // (the record's earlier ranges have no pair: this range takes a record of its own)
        {
            BatchRec copy = batchRecs[idx];
            idx = static_cast<uint32_t>(batchRecs.size());
            batchRecs.push_back(std::move(copy));
            batchRanges.back().second = idx;
        }
        const bool holes = !pairBasePasses(true);
        BatchRec &r = batchRecs[idx];
        r.paired = true;
        r.pairHoles = holes;
        r.pair = pairState;
        r.hash ^= 0xC2B2AE3D27D4EB4Full; // (not the base state's record: a later primitive in that state has no pair)
        batchKey.stateHash = r.hash;
        batchSecond.resize(pairFrom, PcVertex{});
        batchSecond.insert(batchSecond.end(), pairVerts.begin(), pairVerts.end());
        pairVerts.clear();
        pairing = pairHeld = false;
        fastValid = false; // (a primitive in the base state starts a range of its own; how its state resolves stands)
        count("pairs: fused as a record");
        return true;
    }
 // the pair's second pass is drawn as a batch of its own after this one
    void flushPairApart()
    {
        flushBatch(); // the base pass (pairing is off)
        batch.swap(pairVerts);
        batchState = pairState;
        batchKey.stateHash = pairHash;
        pairHeld = false; // (batchState holds it now)
        flushBatch();
    }

    void flushBatch();

    // [legendia] A transfer the CPU puts into fresh pages (transfers.cpp) does not end the batch being recorded: the
    // batch's states keep the page table version of this moment (the pages as the draws before the transfer saw
    // them; the old pages stay until every version that maps them is done), and the primitives after it go into
    // records of their own. False: the batch must be drawn first (a pair, page loads waiting, transfers queued for
    // the GPU, or the transfer writes a target's pages).
    bool sealBatch(const PageSet &writes)
    {
        static const bool s_off = std::getenv("PS2X_PC_NO_SEAL") != nullptr; // debug
        // A target's pages that matter here are the ones its image holds (written by the GPU, or loaded from the
        // VRAM: a load queued later runs before the batch's draws, and a draw before it may sample the old copy).
        // A page that is only inside the image's nominal area (the work target at page 448 is 14 pages high by its
        // scissor and so spans the texture and palette pages 451-511) has nothing of the batch's in it.
        // Debug PS2X_PC_SEAL_WIDE=1: the nominal area, as before.
        static const bool s_wide = std::getenv("PS2X_PC_SEAL_WIDE") != nullptr;
        if (batch.empty())
            return true;
        if (pairing)
            commitPair(); // (a whole pair becomes a record, and the batch can be sealed)
        const char *why = s_off ? "switched off" : (pairing || pairHeld) ? "a pair" : !batchLoads.empty() ? "page loads waiting" : vramDirty.any() ? "VRAM upload waiting"
                        : uploadPages.any() ? "transfers queued for the GPU" : nullptr;
        for (const auto &t : targets)
            if (!why && ((s_wide ? t->pages : (t->gpuPages | t->loadedPages)) & writes).any())
            {
                why = "writes a target's pages";
                if (detailStats()) // (debug: which target, and the first page written)
                {
                    uint32_t first = 0u;
                    while (first < kPages && !writes.test(first))
                        ++first;
                    char what[112];
                    std::snprintf(what, sizeof(what), "upload over a target: fbp %u fbw %u psm %x depth %d h %u, page %u", t->fbp, t->fbw, t->psm,
                                  t->depth ? 1 : 0, t->height, first);
                    count(std::string(what));
                }
            }
        if (why)
        {
            if (detailStats())
                count(std::string("uploads that ended the batch: ") + why);
            return false;
        }
        if (tableDirty)
            publishTable(); // (may draw the batch: the ring was full)
        if (batch.empty())
            return true;
        const uint32_t v = tableOffset / (kPages * 4u);
        if (batchRecs.empty())
            batchVer = batchVer == kNoVersion ? v : batchVer;
        else
            for (BatchRec &r : batchRecs)
                r.version = r.version == kNoVersion ? v : r.version;
        noteVersionUse(v);
        sealMix += 0x9E3779B97F4A7C15ull;
        fastValid = false; // (the next primitive starts a record of its own; the pages written advance resolveEpoch themselves)
        count("uploads that did not end the batch (its version sealed)");
        return true;
    }

    // (A command buffer submitted with a sealed batch still being recorded: the next one holds its versions.)
    void noteSealed()
    {
        if (batch.empty())
            return;
        if (batchVer != kNoVersion)
            noteVersionUse(batchVer);
        for (const BatchRec &r : batchRecs)
            if (r.version != kNoVersion)
                noteVersionUse(r.version);
    }

    uint32_t versionAge(uint32_t v) const { return (tableHead + kTableVersions - 1u - v) % kTableVersions; }

    void noteVersionUse(uint32_t v)
    {
        if (cmdOldestVersion == kNoVersion || versionAge(v) > versionAge(cmdOldestVersion))
            cmdOldestVersion = v;
        auNoteVersion(v);
    }

    // [legendia] When a learn takes effect: at the start of the next scanout after its copy, waiting for the copy then
    // if the GPU has not finished it (it has, normally: no wait in the crowd). Two frames lost every learn there (the
    // GPU drew on the page again first). A fixed point in the game's own stream, so which pages the CPU knows, and with them which CLUT loads and
    // uploads go by the CPU, no longer depends on when the GPU's fences are seen (before: at the first reclaim after
    // the fence signalled, so the work and the comparisons between builds varied from run to run).
    // PS2X_PC_LEARN_FRAMES=n: another delay (debug).
    static uint64_t learnFrames()
    {
        static const uint64_t s_n = []() { const char *v = std::getenv("PS2X_PC_LEARN_FRAMES"); return v ? std::max<uint64_t>(1ull, std::strtoull(v, nullptr, 10)) : 1ull; }();
        return s_n;
    }

    void learnDue();


    uint32_t clutAge(uint32_t c) const { return (clutHead + kCpuClutSlots - 1u - c) % kCpuClutSlots; }

    void noteClutUse(uint32_t c)
    {
        if (cmdOldestClut == 0xFFFFFFFFu || clutAge(c) > clutAge(cmdOldestClut))
            cmdOldestClut = c;
        if (auditOn())
            auClutUse[c] = submitCount + 1u;
    }
                 // CPU slots the queued GPU CLUT loads read
    void auNoteVersion(uint32_t v)
    {
        if (!auditOn())
            return;
        auVersionUse[v] = submitCount + 1u;
        for (uint32_t slot : auVersionSlots[v])
            auSlotUse[slot] = submitCount + 1u;
    }

    void auHostWrite(const char *what, uint32_t index, uint64_t lastUse);
 // recorded in the open command buffer
    // The pages a patch (gs_upload_patch.h) writes, or writes completely (`fills`).
    static PageSet patchPages(const uint32_t *patch, bool fills = false)
    {
        PageSet s;
        const uint32_t *bits = patch + (fills ? 16u : 0u);
        for (uint32_t i = 0; i < kPages / 32u; ++i)
            for (uint32_t b = bits[i]; b != 0u; b &= b - 1u)
                s.set(i * 32u + static_cast<uint32_t>(std::countr_zero(b)));
        return s;
    }

    // A chunk's patch on the host copy, only the pages in `mask` (all when null); the pages written.
    PageSet applyPatch(const uint32_t *patch, uint32_t size, const PageSet *mask)
    {
        ScopeTime scopeTime_(*this, "time ns: applyPatch");
        PageSet written = patchPages(patch);
        if (mask)
            written &= *mask;
        gsupload::applyPatch(reinterpret_cast<uint32_t *>(vram), patch, size, [&](uint32_t p) { return written.test(p); });
        return written;
    }

    // A logged transfer chunk on the host copy, only its pixels in the pages of `mask`.
    void applyChunk(const LoggedChunk &c, const PageSet &mask)
    {
        applyPatch(c.patch.data(), static_cast<uint32_t>(c.patch.size()), &mask);
    }

    // After a GPU write to `pages`: the CPU no longer knows them (and stops learning them; a learn cut short is tried
    // again after the next submission at the earliest, so a page the GPU keeps writing costs at most one copy and one
    // end of a render pass per submission).
    void learnWasted(PageLearn &l) const
    {
        static const bool s_backOff = []() { const char *v = std::getenv("PS2X_PC_LEARN_BACKOFF"); return !v || std::atoi(v) != 0; }();
        if (!s_backOff)
            return;
        l.wasted = std::min<uint32_t>(l.wasted + 1u, 6u);
        l.nextFrame = frameCount + (1ull << l.wasted);
    }
    void gpuWrotePages(const PageSet &pages)
    {
        hostValid &= ~pages;
        forEachPage(pages, [&](uint32_t p) { std::fill_n(wordKnown.begin() + static_cast<size_t>(p) * 32u, 32u, 0ull); });
        forEachPage(pages, [&](uint32_t p)
        {
            PageLearn &l = learning[p];
            if (l.serial != 0u || l.learnedAt != 0u)
            {
                if (l.serial != 0u || frameCount == l.learnedAt)
                    learnWasted(l);
                else
                    l.wasted = 0u;
                l.learnedAt = 0u;
            }
            if (l.serial == 0u)
                return;
            l.fails = std::min<uint32_t>(l.fails + 1u, 8u);
            l.nextTry = submitCount + 1u; // (at most one try per submission)
            l.serial = 0u;
            l.log.clear();
        });
    }

    // A transfer is about to go to pages the CPU does not know: learn them (only pages that get transfers are worth
    // the copy). The copy is recorded before this transfer and after everything before it (the queued transfers go
    // first), outside a render pass.
    void startLearning(const PageSet &pages);

    // A transfer chunk the GPU does: the host copy follows it on the pages the CPU knows; the pages being learned log
    // it.
    void gpuTransferChunk(const uint32_t *patch, uint32_t count, const PageSet &chunkPages);

    void forgetLearning(const PageSet &pages)
    {
        forEachPage(pages, [&](uint32_t p)
        {
            if (learning[p].serial != 0u)
                learnWasted(learning[p]);
            learning[p].serial = 0u;
            learning[p].log.clear();
            learning[p].fails = 0u;
            learning[p].learnedAt = 0u;
        });
    }

    // A learn copy whose command buffer finished: the page from it, the logged transfers on it again.
    void learnPage(const LearnCopy &lc);

    void reclaim(bool wait);

    // Replaced physical pages nothing can read any more back to the free list: a holder (a submission not finished,
    // the open command buffer, the queued CLUT loads) reading a version older than the first one without the page
    // keeps it.
    void freeReplaced();

    // Before a physical page or a table version is taken while none is free: the GPU work that holds them goes now.
    void drainForSpace();

    uint32_t allocSlot()
    {
        if (freeSlots.empty())
            reclaim(false);
        while (freeSlots.empty())
            drainForSpace(); // (until the holders of a replaced page are done: a wait can end at a fence before them)
        const uint32_t s = freeSlots.back();
        freeSlots.pop_back();
        return s;
    }

    void publishTable();

    void bindVram(Vulkan::CommandBuffer &c)
    {
        if (tableDirty)
            publishTable();
        noteVersionUse(tableOffset / (kPages * 4u));
        c.set_storage_buffer(0, 2, *vramGpu);
        c.set_storage_buffer(0, 8, *pageTableRing, tableOffset, kPages * 4u);
    }

    void putPage(uint32_t page, const uint32_t *patch = nullptr, uint32_t patchSize = 0);

    void createGpuResources();
                    // the chunk being queued: its first word in uploadData
    void queueUpload(const uint8_t *data, uint32_t bytes, const PageSet &pages, bool whole);
    // [legendia] The pages a primitive's state reads from the VRAM on the GPU (transfer_state.h batchReads):
    // `clutWord` is the state's tex0.w, negative when the shader reads the CLUT at CBP out of the VRAM.
    void noteBatchRead(const PageSet &texPages, int32_t clutWord)
    {
        batchReads |= texPages;
        if (clutWord < 0)
        {
            const uint32_t p = (static_cast<uint32_t>(clutWord) & 0x3FFFu) >> 5;
            batchReads.set(p % kPages);
            batchReads.set((p + 1u) % kPages);
        }
    }

    void flushUploads();

    void uploadVram();
 // copies of targets for DATE, by width and height

    // ================================================================== transfers
    void beginTransfer(const GSTransferCommand &c)
    {
        if (detailStats()) // (debug: what a frame transfers, and how many pixels)
        {
            char b[128];
            std::snprintf(b, sizeof(b), "transfer pixels: dir %u to page %u (bw %u psm %x) %ux%u", c.direction, c.bitbltbuf.dbp >> 5, c.bitbltbuf.dbw, c.bitbltbuf.dpsm,
                          c.trxreg.rrw, c.trxreg.rrh);
            count(std::string(b), static_cast<uint64_t>(c.trxreg.rrw) * c.trxreg.rrh);
        }
        // [legendia] (An upload decides per chunk, in upload(): drawn first, or the batch lives on with its page table
        // version sealed, sealBatch.)
        static const bool s_flush = std::getenv("PS2X_PC_NO_SEAL") != nullptr;
        if (c.direction != 0u || s_flush)
            flushBatch();
        ++transferId;
        transfer = c;
        cursor.begin();
        if (c.direction == 2u)
            localCopy();
        else if (c.direction == 1u)
            count("local -> host transfers (not implemented)");
    }

    uint32_t bitsPerPixel(uint32_t psm) const
    {
        switch (psm)
        {
        case GS_PSM_CT32: case GS_PSM_Z32: return 32;
        case GS_PSM_CT24: case GS_PSM_Z24: return 24;
        case GS_PSM_CT16: case GS_PSM_CT16S: case GS_PSM_Z16: case GS_PSM_Z16S: return 16;
        case GS_PSM_T8: case GS_PSM_T8H: return 8;
        default: return 4;
        }
    }

    // Host -> local: the GIF's packed pixels in a staging buffer, written in the GS layout on the GPU (mode 2).
    void upload(const uint8_t *data, uint32_t size);

    // Local -> local: read the source rectangle into a temporary buffer, then write it (modes 3 and 4).
    void localCopy();

    void loadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
};
} // namespace ps2x::pc_renderer
