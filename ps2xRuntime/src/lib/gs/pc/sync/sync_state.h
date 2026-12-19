// [legendia] Part of the PC renderer's state (renderer.h). GPU synchronisation per resource, and the hazard audit.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// ================================================================== GPU synchronisation
// Hazards are tracked per resource (the VRAM buffer, the CLUT ring, every image) instead of a full barrier around
// every pass and dispatch: each GPU operation declares what it reads and writes (gpuUse), and gpuSync() emits one
// global memory barrier for what those uses need — the unsynchronised writes they read or overwrite
// (read-after-write, write-after-write) and the reads they overwrite (write-after-read, an execution dependency) —
// from the stages that did them to the stages that use them, then records the uses. Uses that need nothing pass
// without a barrier, so independent passes overlap on the GPU (a full barrier drains the whole GPU and flushes its
// caches: with ~1700 passes and ~670 dispatches a battle frame spent ~4 ms of its 17.7 ms GPU time in them at
// scale 4). Granite adds no dependencies of its own for these images (GENERAL layout, no implicit transitions).
// Rules: every GPU access is declared, or stands between full barriers (gpuFullBarrier, which forgets every
// state: everything is visible after it); a draw in an open render pass whose uses need a barrier ends the pass
// first (barriers cannot stand inside one; flushBatch). The tracking is global (one barrier covers every write
// in its source stages), so a resource's state records which stages its last write is visible to and which stages
// are ordered after its reads since.
// PS2X_PC_SYNC_FULL=1 (debug): a full barrier for every sync instead (the old behaviour, to compare).
enum class GpuUse : uint8_t
{
    ColorTarget,      // colour attachment, loaded and stored
    DepthTarget,      // depth-stencil attachment, loaded and stored
    InputAttachment,  // the draw pass's colour attachment read by subpassLoad
    FragSampled,      // sampled in a fragment shader
    FragStorageRead,  // storage buffer read in a fragment shader
    CompSampled,      // sampled in a compute shader
    CompStorageRead,  // storage buffer read in a compute shader
    CompStorageWrite, // storage buffer written (and read) in a compute shader
    TransferRead,     // copy source
    TransferWrite,    // copy destination or clear
};

struct GpuUseInfo
{
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
    bool write;
};

inline constexpr VkAccessFlags2 kWriteAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

// The stages a use can have, each with the accesses the last write is visible to there. [legendia] Per stage:
// one barrier makes its accesses visible to all its stages, but two barriers (accesses A to stages X, B to Y) do
// not make B visible to X. One set of stages and one of accesses claimed that, and a read was left without its
// barrier (found with PS2X_PC_SYNC_AUDIT).
inline constexpr VkPipelineStageFlags2 kVisStages[] = {
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT};

inline constexpr uint32_t kVisCount = sizeof(kVisStages) / sizeof(kVisStages[0]);

struct GpuSyncState
{
    VkPipelineStageFlags2 wStage = 0; // the last write (0: none since the last full barrier)
    VkAccessFlags2 wAccess = 0;
    VkPipelineStageFlags2 rStage = 0; // the reads since the last write
    VkPipelineStageFlags2 rAfter = 0; // the stages ordered after all those reads
    std::array<VkAccessFlags2, kVisCount> vis{}; // per stage of kVisStages: the accesses that write is visible to
    bool visibleTo(VkPipelineStageFlags2 stage, VkAccessFlags2 access) const
    {
        for (uint32_t i = 0; i < kVisCount; ++i)
            if ((stage & kVisStages[i]) && (vis[i] & access) != access)
                return false;
        return true;
    }
};

struct GpuQueuedUse
{
    GpuSyncState *state;
    GpuUse use;
};

// ================================================================== sync audit (debug)
// [legendia] PS2X_PC_SYNC_AUDIT=1: an independent check of the GPU synchronisation. Every GPU access the renderer
// records (what each draw, dispatch, copy and render pass actually binds and touches, not what it declares to
// gpuUse) and every barrier go through a model of Vulkan's rules (stages expanded to the logically earlier ones
// in a source scope and the later ones in a destination scope, execution chains, availability and visibility per
// stage); an access a write or read before it is not ordered against is printed as a hazard with both operations.
// Accesses by the host and inside one render pass to its own attachments are not modelled.
// PS2X_PC_SYNC_NARROW=1 / PS2X_PC_FRAG_SHADER_ONLY=1: the tracked barriers without the attachment stages every one of
// them adds / without the wait for the pipeline's end after fragment shaders (gpuSync).
enum : uint32_t
{
    kAuVI = 1u, kAuVS = 2u, kAuEFT = 4u, kAuFS = 8u, kAuLFT = 16u, kAuCOL = 32u, kAuCS = 64u, kAuXF = 128u, kAuHOST = 256u,
    kAuGfx = 63u, kAuAll = 511u, kAuStages = 9u
};

enum : uint32_t
{
    kAcCR = 1u, kAcCW = 2u, kAcDR = 4u, kAcDW = 8u, kAcIA = 16u, kAcSR = 32u, kAcStR = 64u, kAcStW = 128u, kAcXR = 256u,
    kAcXW = 512u, kAcHR = 1024u, kAcHW = 2048u, kAcReads = 1u | 4u | 16u | 32u | 64u | 256u | 1024u, kAcWrites = 2u | 8u | 128u | 512u | 2048u
};

struct AuOp
{
    uint64_t index = 0;
    const char *what = "";
    int64_t a = 0;
};

struct AuWrite
{
    bool any = false;
    uint32_t stage = 0, access = 0, chain = 0;
    bool available = false;
    std::array<uint32_t, kAuStages> vis{};
    AuOp op;
};

struct AuRead
{
    uint32_t chain = 0;
    AuOp op;
};

struct AuState
{
    AuWrite w;
    std::array<AuRead, kAuStages> reads{}; // per stage: the latest read there since the write
    uint32_t readStages = 0;
};

inline constexpr VkPipelineStageFlags2 kAuDepthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

inline constexpr VkAccessFlags2 kAuDepthRW = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

inline constexpr VkAccessFlags2 kAuColorRW = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

struct SyncState
{

    // PS2X_PC_GPU_TIME (profiling): GPU timestamps between the kinds of work; each interval is booked to the kind
    // that started it (Granite's timestamp log, printed by gs_compare).
    Vulkan::QueryPoolHandle gpuTs;

    Vulkan::QueryPoolHandle frameTs;
 // PS2X_PC_GPU_FRAME (GSPcBackend::Sync)
    const char *gpuTag = nullptr;

    std::unordered_map<const void *, GpuSyncState> syncStates;

    std::vector<GpuQueuedUse> syncQueued;

    VkPipelineStageFlags2 syncSrcStage = 0, syncDstStage = 0;

    VkAccessFlags2 syncSrcAccess = 0, syncDstAccess = 0;

    std::unordered_map<const void *, AuState> auStates;

    uint64_t auIndex = 0, auHazards = 0;

    bool auPassLoaded = false;
 // the open draw pass has had no draw call yet
    AuOp auCur;

    uint64_t auStreamHash = 1469598103934665603ull, auStreamOps = 0;

    // The barrier the declared uses need (outside a render pass when one is needed), then the uses are recorded.
    int syncTagMode = -1;
};
} // namespace ps2x::pc_renderer
