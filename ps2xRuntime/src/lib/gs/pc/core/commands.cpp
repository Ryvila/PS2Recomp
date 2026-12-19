// Command buffers: recording, the vertex buffers, submission, render pass ends and the image helpers.
#include "../renderer.h"

namespace ps2x::pc_renderer
{

uint32_t Renderer::vertexRoom(uint32_t n, PcVertex *&dst)
{
    if (g_pcEnv_PS2X_PC_NO_VERTEX_CHUNK)
    {
        dst = static_cast<PcVertex *>(cmd->allocate_vertex_data(0, n * sizeof(PcVertex), sizeof(PcVertex)));
        return 0u;
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n) * sizeof(PcVertex);
    if (!vtxBuf || vtxUsed + bytes > vtxSize)
    {
        Vulkan::BufferCreateInfo info{};
        info.size = std::max(kVertexBuffer, bytes);
        info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        info.domain = Vulkan::BufferDomain::Host;
        vtxBuf = device.create_buffer(info);
        vtxHost = static_cast<uint8_t *>(device.map_host_buffer(*vtxBuf, Vulkan::MEMORY_ACCESS_WRITE_BIT));
        vtxUsed = 0;
        vtxSize = info.size;
        count("vertex buffers");
    }
    const uint32_t first = static_cast<uint32_t>(vtxUsed / sizeof(PcVertex));
    dst = reinterpret_cast<PcVertex *>(vtxHost + vtxUsed);
    vtxUsed += bytes;
    cmd->set_vertex_binding(0, *vtxBuf, 0, sizeof(PcVertex));
    return first;
}

void Renderer::submitCmd(Vulkan::Fence *fence)
{
    if (busyTs)
    {
        auto ts = cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        device.register_time_interval("pc", busyTs, ts, "busy");
        busyTs.reset();
    }
    // [legendia] The page pool: the oldest table version and CPU CLUT slot this command buffer may read stay
    // until it is done (freeReplaced, publishTable, the CPU CLUT slots): its own fence, or the next fenced
    // submission's (a fence signals after everything submitted before it). A fence makes Granite hand the
    // submission to the queue at once (a vkQueueSubmit), so only the submissions that go to the queue anyway take
    // one (the mid-frame ones), and the scanout's when no submission since the last scanout did.
    // A submission with learn copies takes one too: the copies are learned when it is done, before the GPU
    // writes the pages again.
    // [legendia] The GPU's writes to the page pool made available to the host: the host writes the pool's
    // physical pages again (putPage, into pages freed once the submissions that used them are done), and a write
    // after a device write needs the device write made available to the host domain first (else a stale cache
    // line of the GPU's write can land on the host's data or be read instead of it). A fence alone does not do
    // that. Without this barrier, one rail pixel in the field (rec_b7k vsync 2323) was wrong in a few percent of
    // runs; the wide barrier hid it (docs/journal/pc-renderer.md "The page pool's pixel errors: the battle error explained, the field error not"). PS2X_PC_NO_POOL_HOST_AVAIL=1 (debug): without.
    if (poolWriteUnflushed)
    {
        static const bool s_noAvail = std::getenv("PS2X_PC_NO_POOL_HOST_AVAIL") != nullptr;
        if (!s_noAvail && learnCopies.empty())
        {
            endPass("pass end: submit");
            cmd->barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                         VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
            auditBarrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                         VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
            count("pool writes made available to the host (submissions)");
        }
        else if (s_noAvail && learnCopies.empty() && auditOn())
        {
            ++auHazards;
            count("sync audit: pool written by the GPU, not made available to the host");
            if (auHazards <= 60u)
                std::fprintf(stderr, "[syncaudit] submission %llu writes the page pool on the GPU without making it available to the host (the host writes its pages)\n",
                             static_cast<unsigned long long>(submitCount));
        }
        poolWriteUnflushed = false;
    }
    if (!learnCopies.empty())
    {
        // The learn copies are read by the CPU once the fence signals: their writes made visible to the host.
        endPass("pass end: submit");
        cmd->barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                     VK_ACCESS_2_HOST_READ_BIT);
        auditBarrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                     VK_ACCESS_2_HOST_READ_BIT);
    }
    // PS2X_PC_GPU_TIME: the open interval ends with the command buffer (one spanning a submission also counted the
    // time the GPU waited for the next recording); the next gpuSection starts a new one.
    if (g_pcEnv_PS2X_PC_GPU_TIME && gpuTs && gpuTag)
    {
        device.register_time_interval("pc", gpuTs, cmd->write_timestamp(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT), gpuTag);
        gpuTs.reset();
        gpuTag = nullptr;
    }
    Vulkan::Fence own;
    if (!fence && !learnCopies.empty())
        fence = &own;
    modelDispatch(false); // (the model instances' vertices, in a command buffer before this one)
    device.submit(cmd, fence);
    if (fence && thashRange().second)
        thashFences.push_back({submitCount, *fence});
    if (fence && auditOn())
        auFences.push_back({submitCount, *fence});
    if (fence)
        fencedSinceScanout = true;
    if (fence || cmdOldestVersion != kNoVersion || cmdOldestClut != kNoVersion || !learnCopies.empty() || !linPoolsRetire.empty() || !modelDone.empty())
    {
        retiring.push_back({fence ? *fence : Vulkan::Fence{}, cmdOldestVersion, cmdOldestClut, std::move(learnCopies)});
        retiring.back().pools.swap(linPoolsRetire);
        retiring.back().models.swap(modelDone);
    }
    cmdOldestVersion = kNoVersion;
    cmdOldestClut = kNoVersion;
    noteSealed();
    ++submitCount;
    learnCopies.clear();
}

void Renderer::submitAndWait()
{
    ScopeTime scopeTime_(*this, "time ns: submitAndWait");
    flushBatch();
    endPass("pass end: submit and wait");
    if (!cmd)
        return;
    cmd->barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                 VK_ACCESS_2_HOST_READ_BIT);
    auditBarrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                 VK_ACCESS_2_HOST_READ_BIT);
    poolWriteUnflushed = false; // (made available to the host just now)
    Vulkan::Fence fence;
    submitCmd(&fence);
    cmd.reset();
    transientKeep.clear();
    fence->wait();
}
} // namespace ps2x::pc_renderer
