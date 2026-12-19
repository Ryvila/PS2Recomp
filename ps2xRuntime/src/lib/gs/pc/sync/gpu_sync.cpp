// GPU synchronisation: per-resource use tracking and the barriers it needs.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

GpuUseInfo Renderer::gpuUseInfo(GpuUse u)
{
    switch (u)
    {
    case GpuUse::ColorTarget:
        return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, true};
    case GpuUse::DepthTarget:
        return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, true};
    case GpuUse::InputAttachment:
        return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT, false};
    case GpuUse::FragSampled:
        return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, false};
    case GpuUse::FragStorageRead:
        return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, false};
    case GpuUse::CompSampled:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, false};
    case GpuUse::CompStorageRead:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, false};
    case GpuUse::CompStorageWrite:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, true};
    case GpuUse::TransferRead:
        return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, false};
    case GpuUse::TransferWrite:
        return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true};
    }
    return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, true};
}

void Renderer::gpuUse(const void *res, GpuUse u)
{
    if (!res)
        return;
    const GpuUseInfo ui = gpuUseInfo(u);
    if (ui.write && res == depthCopyOf) // (the copy of the depth that soft smoke reads: sceneDepthCopy)
        depthCopyOf = nullptr;
    GpuSyncState &s = syncStates[res];
    if (s.wStage && !s.visibleTo(ui.stage, ui.access))
    {
        syncSrcStage |= s.wStage;
        syncSrcAccess |= s.wAccess;
        syncDstStage |= ui.stage;
        syncDstAccess |= ui.access;
    }
    if (ui.write && s.rStage && (s.rAfter & ui.stage) != ui.stage)
    {
        syncSrcStage |= s.rStage;
        syncDstStage |= ui.stage;
    }
    syncQueued.push_back({&s, u});
}

void Renderer::gpuSync(std::source_location syncLoc)
{
    if (gpuSyncNeeded())
    {
        ensureCmd();
        if (syncFullDebug())
        {
            cmd->full_barrier();
            auditFull();
            for (auto &kv : syncStates)
                kv.second = {};
        }
        else
        {
            // [legendia] Two timing-dependent pixel errors in replays, both gone with these two rules
            // (docs/journal/pc-renderer.md "The page pool's pixel errors"):
            // 1. A barrier that waits for fragment shaders waits for the end of the graphics pipeline (colour
            //    output) instead. In a battle a page upload (pc_vram.comp mode 9) into a pool page that draws before
            //    it read in their fragment shaders, behind a barrier with only FRAGMENT_SHADER in its source (enough
            //    by Vulkan's rules for a write after read), changed a few pixels in ~1 run of 4. The WAR detector
            //    (PS2X_PC_WAR_DEBUG with shaders built with PS2X_WAR_DEBUG) caught such draws reading pages the
            //    later upload had already written, in the same frames as the bad pixels; with this rule never. On
            //    this GPU and driver (RX 7900 XTX, AMD 2.0.416) the fragment-shader stage alone does not hold such
            //    a write back; a standalone repro (scripts/graphics/fragwar) did not show it. PS2X_PC_FRAG_SHADER_ONLY=1
            //    (debug): without it (with PS2X_PC_SYNC_NARROW, the battle error comes back).
            // 2. Every barrier also waits for the draws before it to finish their attachment writes (colour
            //    output and the fragment tests, their writes made available). Without it (rule 1 alone) one pixel
            //    of a field scene (rec_b7k vblank 2323, a wooden rail in target 224) was off in 7 of ~96 runs, with
            //    it 0 of 72. Which access needs it is not found: the sync audit sees no hazard, observing the
            //    frame (per-batch hashes) takes the error away; the barriers before VRAM dispatches (dispatchVram)
            //    and before draw passes (flushBatch) are the candidates (PS2X_PC_SYNC_ADD with their source lines).
            //    Costs nothing measurable (gs_compare battle2, GPU busy). PS2X_PC_SYNC_NARROW=1 (debug): without it.
            static const bool s_fsOnly = std::getenv("PS2X_PC_FRAG_SHADER_ONLY") != nullptr;
            if (!s_fsOnly && (syncSrcStage & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT))
                syncSrcStage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            static const bool s_narrow = std::getenv("PS2X_PC_SYNC_NARROW") != nullptr;
            if (!s_narrow)
            {
                syncSrcStage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                syncSrcAccess |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            }
            // Debug PS2X_PC_SYNC_ADD=<kind>[,<line>...]: every barrier (or those recorded at these source lines)
            // also waits for colour output (kind 1) and/or the fragment tests (kind 2), with their writes; 4 / 8:
            // the same stages without the writes (execution only).
            static const std::pair<int, std::vector<unsigned>> s_add = []()
            {
                std::pair<int, std::vector<unsigned>> r{0, {}};
                if (const char *v = std::getenv("PS2X_PC_SYNC_ADD"))
                {
                    r.first = std::atoi(v);
                    for (const char *c = std::strchr(v, ','); c; c = std::strchr(c + 1, ','))
                        r.second.push_back(static_cast<unsigned>(std::atoi(c + 1)));
                }
                return r;
            }();
            if (s_add.first && (s_add.second.empty() ||
                                std::find(s_add.second.begin(), s_add.second.end(), static_cast<unsigned>(syncLoc.line())) != s_add.second.end()))
            {
                if (s_add.first & 1)
                {
                    syncSrcStage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    syncSrcAccess |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                }
                if (s_add.first & 2)
                {
                    syncSrcStage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                    syncSrcAccess |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                }
                if (s_add.first & 4) // colour output, the stage only (execution, no writes made available)
                    syncSrcStage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                if (s_add.first & 8) // the fragment tests, the stages only
                    syncSrcStage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                if (s_add.first & 32) // host writes as a source (no-op by the spec: they are visible at submission)
                {
                    syncSrcStage |= VK_PIPELINE_STAGE_2_HOST_BIT;
                    syncSrcAccess |= VK_ACCESS_2_HOST_WRITE_BIT;
                }
                if (s_add.first & 64) // every read made visible to (memory read at the barrier's destination)
                    syncDstAccess |= VK_ACCESS_2_MEMORY_READ_BIT;
                if (s_add.first & 16) // positive control for the checkers: no writes made available (wrong on purpose)
                    syncSrcAccess = 0;
                count("sync barrier site (debug PS2X_PC_SYNC_ADD): " + std::to_string(syncLoc.line()));
            }
            cmd->barrier(syncSrcStage, syncSrcAccess, syncDstStage, syncDstAccess);
            if (opTraceOn())
                std::fprintf(stderr, "[op] %llu barrier line=%u mode=%d src=%llx/%llx dst=%llx/%llx\n", static_cast<unsigned long long>(thashScan + 1u),
                             static_cast<unsigned>(syncLoc.line()), syncTagMode, static_cast<unsigned long long>(syncSrcStage),
                             static_cast<unsigned long long>(syncSrcAccess), static_cast<unsigned long long>(syncDstStage),
                             static_cast<unsigned long long>(syncDstAccess));
            auditBarrier(syncSrcStage, syncSrcAccess, syncDstStage, syncDstAccess);
            for (auto &kv : syncStates)
            {
                GpuSyncState &s = kv.second;
                if (s.wStage && (s.wStage & ~syncSrcStage) == 0 && (s.wAccess & ~syncSrcAccess) == 0)
                {
                    for (uint32_t i = 0; i < kVisCount; ++i)
                        if (syncDstStage & kVisStages[i])
                            s.vis[i] |= syncDstAccess;
                }
                if (s.rStage && (s.rStage & ~syncSrcStage) == 0)
                    s.rAfter |= syncDstStage;
            }
        }
        count("sync barriers");
        if (detailStats())
        {
            auto stages = [](VkPipelineStageFlags2 st)
            {
                std::string r;
                if (st & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) r += "all ";
                if (st & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) r += "color ";
                if (st & (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) r += "depth ";
                if (st & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) r += "frag ";
                if (st & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) r += "comp ";
                if (st & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) r += "xfer ";
                if (!r.empty())
                    r.pop_back();
                return r;
            };
            count("sync barrier: " + stages(syncSrcStage) + " -> " + stages(syncDstStage));
        }
    }
    syncSrcStage = syncDstStage = 0;
    syncSrcAccess = syncDstAccess = 0;
    // Reads first, then writes: a write in the same operation leaves its resource with only that write pending.
    for (const GpuQueuedUse &q : syncQueued)
    {
        const GpuUseInfo ui = gpuUseInfo(q.use);
        if (!ui.write)
        {
            q.state->rStage |= ui.stage;
            q.state->rAfter = 0;
        }
    }
    for (const GpuQueuedUse &q : syncQueued)
    {
        const GpuUseInfo ui = gpuUseInfo(q.use);
        if (ui.write)
            *q.state = {ui.stage, ui.access & kWriteAccess, 0, 0, {}};
    }
    syncQueued.clear();
}
} // namespace ps2x::pc_renderer
