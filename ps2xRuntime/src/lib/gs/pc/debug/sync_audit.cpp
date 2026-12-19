// Debugging: the synchronisation audit, every GPU access checked against the barriers recorded (PS2X_PC_AUDIT).
#include "../renderer.h"

namespace ps2x::pc_renderer
{

uint32_t Renderer::auStages(VkPipelineStageFlags2 f)
{
    uint32_t m = 0;
    if (f & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return kAuAll;
    if (f & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
        m |= kAuGfx;
    if (f & (VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
             VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT))
        m |= kAuVI;
    if (f & (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT))
        m |= kAuVS;
    if (f & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT)
        m |= kAuEFT;
    if (f & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
        m |= kAuFS;
    if (f & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
        m |= kAuLFT;
    if (f & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
        m |= kAuCOL;
    if (f & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
        m |= kAuCS;
    if (f & (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
             VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT))
        m |= kAuXF;
    if (f & VK_PIPELINE_STAGE_2_HOST_BIT)
        m |= kAuHOST;
    return m;
}

uint32_t Renderer::auAccess(VkAccessFlags2 a)
{
    uint32_t m = 0;
    if (a & VK_ACCESS_2_MEMORY_READ_BIT)
        m |= kAcReads;
    if (a & VK_ACCESS_2_MEMORY_WRITE_BIT)
        m |= kAcWrites;
    if (a & VK_ACCESS_2_SHADER_READ_BIT)
        m |= kAcSR | kAcStR;
    if (a & VK_ACCESS_2_SHADER_WRITE_BIT)
        m |= kAcStW;
    if (a & VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT) m |= kAcCR;
    if (a & VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) m |= kAcCW;
    if (a & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT) m |= kAcDR;
    if (a & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) m |= kAcDW;
    if (a & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT) m |= kAcIA;
    if (a & VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) m |= kAcSR;
    if (a & VK_ACCESS_2_SHADER_STORAGE_READ_BIT) m |= kAcStR;
    if (a & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) m |= kAcStW;
    if (a & VK_ACCESS_2_TRANSFER_READ_BIT) m |= kAcXR;
    if (a & VK_ACCESS_2_TRANSFER_WRITE_BIT) m |= kAcXW;
    if (a & VK_ACCESS_2_HOST_READ_BIT) m |= kAcHR;
    if (a & VK_ACCESS_2_HOST_WRITE_BIT) m |= kAcHW;
    return m;
}

void Renderer::auditBarrier(VkPipelineStageFlags2 src, VkAccessFlags2 srcA, VkPipelineStageFlags2 dst, VkAccessFlags2 dstA)
{
    if (!auditOn())
        return;
    auStreamHash = (auStreamHash ^ (src * 31u + dst)) * 1099511628211ull;
    const uint32_t s = auSrc(auStages(src)), d = auDst(auStages(dst)), sa = auAccess(srcA), da = auAccess(dstA);
    for (auto &kv : auStates)
    {
        AuState &st = kv.second;
        if (st.w.any && (st.w.chain & s))
        {
            if (!st.w.available && (st.w.stage & s) && (st.w.access & sa) == st.w.access)
                st.w.available = true;
            st.w.chain |= d;
            if (st.w.available)
                for (uint32_t i = 0; i < kAuStages; ++i)
                    if (d & (1u << i))
                        st.w.vis[i] |= da;
        }
        for (uint32_t i = 0; i < kAuStages; ++i)
            if ((st.readStages & (1u << i)) && (st.reads[i].chain & s))
                st.reads[i].chain |= d;
    }
}

void Renderer::auditFull()
{
    if (!auditOn())
        return;
    for (auto &kv : auStates)
    {
        AuState &st = kv.second;
        if (st.w.any)
        {
            st.w.chain = kAuAll;
            st.w.available = true;
            st.w.vis.fill(0xFFFFFFFFu);
        }
        for (uint32_t i = 0; i < kAuStages; ++i)
            st.reads[i].chain = kAuAll;
    }
}

std::string Renderer::auName(const void *res) const
{
    if (res == static_cast<const void *>(vramGpu.get()))
        return "VRAM pool";
    if (res == static_cast<const void *>(clutRing.get()))
        return "CLUT ring";
    if (res == static_cast<const void *>(readbackRing.get()))
        return "readback ring";
    for (const auto &t : targets)
        if (res == static_cast<const void *>(t->image.get()))
        {
            char b[64];
            std::snprintf(b, sizeof(b), "target %u/%u psm %x%s", t->fbp, t->fbw, t->psm, t->depth ? " (depth)" : "");
            return b;
        }
    if (res == static_cast<const void *>(feedbackCopy.get()))
        return "feedback copy";
    char b[48];
    std::snprintf(b, sizeof(b), "resource %p", res);
    return b;
}

void Renderer::auditAccess(const void *res, VkPipelineStageFlags2 stage, VkAccessFlags2 access)
{
    if (!auditOn() || !res)
        return;
    AuState &st = auStates[res];
    const uint32_t s = auStages(stage), a = auAccess(access);
    const bool write = (a & kAcWrites) != 0u;
    auto report = [&](const char *kind, const AuOp &prev)
    {
        ++auHazards;
        count(std::string("sync audit: ") + kind);
        if (auHazards <= 60u)
            std::fprintf(stderr, "[syncaudit] %s on %s: %s (%lld) #%llu after %s (%lld) #%llu\n", kind, auName(res).c_str(), auCur.what,
                         static_cast<long long>(auCur.a), static_cast<unsigned long long>(auCur.index), prev.what,
                         static_cast<long long>(prev.a), static_cast<unsigned long long>(prev.index));
    };
    if (st.w.any)
    {
        bool ok = (s & ~st.w.chain) == 0u;
        for (uint32_t i = 0; ok && i < kAuStages; ++i)
            if ((s & (1u << i)) && (a & ~st.w.vis[i]) != 0u)
                ok = false;
        if (!ok)
            report(write ? "write after write" : "read after write", st.w.op);
    }
    if (write)
        for (uint32_t i = 0; i < kAuStages; ++i)
            if ((st.readStages & (1u << i)) && (s & ~st.reads[i].chain) != 0u)
            {
                report("write after read", st.reads[i].op);
                break;
            }
    if (write)
    {
        st.w.any = true;
        st.w.stage = s;
        st.w.access = a & kAcWrites;
        st.w.chain = s;
        st.w.available = false;
        st.w.vis.fill(0u);
        st.w.op = auCur;
        st.readStages = 0;
    }
    else
        for (uint32_t i = 0; i < kAuStages; ++i)
            if (s & (1u << i))
            {
                st.reads[i].chain = s;
                st.reads[i].op = auCur;
                st.readStages |= 1u << i;
            }
}
} // namespace ps2x::pc_renderer
