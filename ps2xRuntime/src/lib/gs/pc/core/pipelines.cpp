// Pipelines: the fixed-function state keys, the warm-up, the shader variants compiled in the background, and the programs.
#include "../renderer.h"

#include "pc_copy_vert.h"
#include "pc_depthcopy_frag.h"
#include "pc_draw_dual_frag.h"
#include "pc_draw_frag.h"
#include "pc_draw_pair_frag.h"
#include "pc_draw_rec_vert.h"
#include "pc_draw_rec_frag.h"
#include "pc_draw_pairrec_vert.h"
#include "pc_draw_pairrec_frag.h"
#include "pc_draw_pair_vert.h"
#include "pc_draw_vert.h"
#include "pc_model_vert.h"
#include "pc_model_rec_vert.h"
#include "pc_model_pairrec_vert.h"
#include "pc_model_comp.h"
#include "pc_load_frag.h"
#include "pc_stencil_frag.h"
#include "pc_vram_comp.h"

namespace ps2x::pc_renderer
{

void Renderer::applyPipe(Vulkan::CommandBuffer &c, uint32_t k, bool note)
{
    if (appliedKey == k && appliedCmd == &c && baselineCmd == &c && appliedModel == pipeModel)
        return;
    appliedModel = pipeModel;
    const uint32_t kind = k & 7u;
    const bool rec = (k & kPipeRec) != 0u;
    const bool dual = isDualKey(k);
    c.set_program(rec && kind == kPipeDrawPair ? (pipeModel ? modelProgramFor(2) : pairRecProgram())
                  : rec                    ? (pipeModel ? modelProgramFor(1) : recProgram())
                  : kind <= kPipeDrawDepth ? (pipeModel ? modelProgram() : drawProgram(dual))
                  : kind == kPipeDrawPair    ? pairProgram()
                  : kind == kPipeStencilSync ? stencilProgram()
                  : kind >= kPipeLoadColor   ? loadProgram()
                                             : depthCopyProgram());
    if (baselineCmd != &c)
    {
        c.set_opaque_state();
        c.set_cull_mode(VK_CULL_MODE_NONE);
        c.set_primitive_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        c.set_dynamic_fixed_state(dynFixed);
        baselineCmd = &c;
    }
    appliedKey = k;
    appliedCmd = &c;
    const bool blend = rec || ((k >> 3) & 1u);
    c.set_blend_enable(blend);
    if (rec) // outColor + target * outFactor, all four channels (pc_draw.frag)
        c.set_blend_factors(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_SRC1_ALPHA);
    else if (dual) // the alpha as it is
        c.set_blend_factors(static_cast<VkBlendFactor>((k >> 4) & 31u), VK_BLEND_FACTOR_ONE, static_cast<VkBlendFactor>((k >> 9) & 31u),
                            VK_BLEND_FACTOR_ZERO);
    else
        c.set_blend_factors(static_cast<VkBlendFactor>((k >> 4) & 31u), VK_BLEND_FACTOR_ZERO, static_cast<VkBlendFactor>((k >> 9) & 31u),
                            VK_BLEND_FACTOR_ONE);
    c.set_blend_op(static_cast<VkBlendOp>((k >> 14) & 7u), VK_BLEND_OP_ADD);
    c.set_color_write_mask((k >> 17) & 15u);
    c.set_depth_test((k >> 21) & 1u, (k >> 22) & 1u);
    c.set_depth_compare(static_cast<VkCompareOp>((k >> 23) & 7u));
    const uint32_t stencil = (k >> 26) & 3u;
    c.set_stencil_test(stencil != kStencilOff);
    if (stencil != kStencilOff)
        c.set_stencil_ops(stencil == kStencilSet ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_EQUAL,
                          stencil == kStencilSet ? VK_STENCIL_OP_REPLACE : stencil == kStencilDateInvert ? VK_STENCIL_OP_INVERT : VK_STENCIL_OP_KEEP,
                          VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP);
    else
        c.set_stencil_ops(VK_COMPARE_OP_NEVER, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP); // as cleared
    if (note && !dynFixed && (pipeModel ? pipeUsedModel : pipeUsed).insert(k).second)
    {
        pipeUsedChanged = true;
        count("pipeline states first used (not warmed)");
    }
    const bool s_check = g_pcEnv_PS2X_PC_PIPE_CHECK;
    if (note && s_check)
    {
        // Debug: whether the pipeline of this draw already exists (warmed or compiled earlier), by the same hash
        // Granite looks it up with.
        Vulkan::DeferredPipelineCompile compile;
        c.extract_pipeline_state(compile);
        count(compile.program->get_pipeline(compile.hash).pipeline != VK_NULL_HANDLE ? "pipeline check: ready" : "pipeline check: to compile");
    }
}

void Renderer::warmPipelines(const std::vector<uint64_t> &keys)
{
    static const bool s_model = []() { const char *v = std::getenv("PS2X_PC_MODEL"); return v && std::atoi(v) != 0; }();
    // [legendia] First of all, and waited for: every pipeline class with the full shader (dynFixed, pipeline_state.h)
    // and the compute pipelines.
    if (!baseWarmed)
    {
        baseWarmed = true;
        const auto t0 = std::chrono::steady_clock::now();
        dynFixed = Vulkan::CommandBuffer::supports_dynamic_fixed_state(device) && std::getenv("PS2X_PC_NO_DYNAMIC_STATE") == nullptr;
        g_pcAdRec = dynFixed && !g_pcEnv_PS2X_PC_NO_AD_FACTOR && std::getenv("PS2X_PC_NO_AD_REC") == nullptr;
        std::vector<uint64_t> baseKeys;
        if (dynFixed)
        {
            const uint32_t v = kPipeKeyVersion;
            for (uint32_t kind : {uint32_t(kPipeDraw), uint32_t(kPipeDrawDepth), uint32_t(kPipeDrawPair)})
                for (uint32_t rec : {0u, kPipeRec})
                    baseKeys.push_back(v | kind | rec);
            for (uint32_t kind : {uint32_t(kPipeCopyColor), uint32_t(kPipeCopyDepth), uint32_t(kPipeStencilSync), uint32_t(kPipeLoadColor), uint32_t(kPipeLoadDepth)})
                baseKeys.push_back(v | kind);
            baseKeys.push_back(v | kPipeLoadColor | (kLoadInDrawPass << 28));
            baseKeys.push_back(v | kPipeLoadColor | (kLoadInDrawDsPass << 28));
            baseKeys.push_back(v | kPipeLoadDepth | (kLoadInDrawDsPass << 28));
        }
        size_t made = 0;
        {
            // [legendia] And the other compute pipelines (the VRAM program, the texture images), with the first call: each
            // was compiled where first dispatched.
            std::vector<std::thread> waitFor;
            {
                std::vector<Vulkan::Program *> programs{vramProgram(), texRgbaProgram()};
                if (s_model)
                    programs.push_back(modelComputeProgram());
                for (Vulkan::Program *prog : programs)
                {
                    auto cc = device.request_command_buffer();
                    cc->set_program(prog);
                    Vulkan::DeferredPipelineCompile compile;
                    cc->extract_pipeline_state(compile);
                    device.submit_discard(cc);
                    Vulkan::Device *dev = &device;
                    waitFor.emplace_back([dev, compile]()
                                         {
                                             Util::register_thread_index(0);
                                             Vulkan::CommandBuffer::build_compute_pipeline(dev, compile, Vulkan::CommandBuffer::CompileMode::AsyncThread);
                                         });
                }
            }
            struct JoinAll
            {
                std::vector<std::thread> &t;
                ~JoinAll()
                {
                    for (std::thread &x : t)
                        x.join();
                }
            } joinAll{waitFor};
            made = waitFor.size() + (dynFixed ? warmKeys(baseKeys, true) : 0u);
        }
        std::fprintf(stderr, "[gs pc] fixed-function state: %s; %zu pipelines ready before the first frame in %.0f ms\n",
                     dynFixed ? "dynamic (a pipeline per program and pass)" : "in the pipeline (a pipeline per state)", made,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    warmKeys(keys, false);
}

size_t Renderer::warmKeys(const std::vector<uint64_t> &keys, bool wait)
{
    static const bool s_model = []() { const char *v = std::getenv("PS2X_PC_MODEL"); return v && std::atoi(v) != 0; }();

    // The compile states are taken here (a command buffer in render passes like the real ones, on images made like
    // the targets: the same render pass compatibility, program, vertex input and state, so the same hashes), then
    // compiled on half the cores, as paraLLEl-GS warms its own pipelines (Granite: build_graphics_pipeline in
    // AsyncThread mode; the result goes into the program's pipeline table, where the draw finds it).
    // A draw variant (pc_draw.frag SPEC, drawSpec) is the key with the variant in bits 32-63.
    // [legendia] With the GPU model path on, every draw state is warmed for model instances too (kModelKey in the
    // task's key): a model block is drawn in the same states as plain vertices, with pc_model.vert in the vertex
    // shader's place, so the list of states needs no model entries of its own. (Without this each state's first
    // model batch compiled its pipeline where it was drawn: 50-120 ms each, heard as breaks in the sound.)
    std::vector<uint64_t> byKind[kPassDs + 1]; // by pass class
    for (uint64_t kvIn : keys)
    {
        uint64_t kv = kvIn & ~kModelKey;
        if (!validPipeKey(static_cast<uint32_t>(kv)))
            continue;
        if (dynFixed)
        {
            // (A listed state is its class; a class's full shader is made before the first frame, warmPipelines.)
            kv = (kv & 0xFFFFFFFF00000000ull) | pipeClass(static_cast<uint32_t>(kv));
            if (!wait && (kv >> 32) == 0u)
                continue;
        }
        const uint32_t k = static_cast<uint32_t>(kv), s = static_cast<uint32_t>(kv >> 32);
        const bool drawKind = (k & 7u) <= kPipeDrawDepth || (k & 7u) == kPipeDrawPair;
        if (s == 0u ? pipeUsed.insert(k).second : (drawKind && (s & 1u) && !g_pcEnv_PS2X_PC_NO_VARIANTS && variantUsed.insert(kv).second))
        {
            if (s != 0u)
                variantState[kv] = 1; // (compiling: ready when the warm-up has built it)
            byKind[passClassOf(k)].push_back(kv);
        }
        // (a pair of model instances exists only as a record)
        if (!s_model || !((k & 7u) <= kPipeDrawDepth || ((k & 7u) == kPipeDrawPair && (k & kPipeRec))))
            continue;
        const uint64_t mk = kv | kModelKey;
        if (s == 0u ? pipeUsedModel.insert(k).second : ((s & 1u) && !g_pcEnv_PS2X_PC_NO_VARIANTS && variantUsed.insert(mk).second))
        {
            if (s != 0u)
                variantState[mk] = 1;
            byKind[passClassOf(k)].push_back(mk);
        }
    }
    size_t total = 0;
    for (const auto &v : byKind)
        total += v.size();
    if (total == 0)
        return 0u;
    auto makeImage = [&](VkFormat format)
    {
        auto info = Vulkan::ImageCreateInfo::render_target(8, 8, format);
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      (format == VK_FORMAT_R8G8B8A8_UNORM ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0u);
        info.initial_layout = VK_IMAGE_LAYOUT_GENERAL;
        info.layout = Vulkan::ImageLayout::General;
        return device.create_image(info);
    };
    Vulkan::ImageHandle color = makeImage(VK_FORMAT_R8G8B8A8_UNORM), depth = makeImage(kDepthStencilFormat);
    std::vector<Vulkan::DeferredPipelineCompile> tasks;
    std::vector<uint64_t> taskKeys;
    tasks.reserve(total);
    Vulkan::CommandBufferHandle c = device.request_command_buffer();
    for (uint32_t pc = 0; pc <= kPassDs; ++pc)
    {
        if (byKind[pc].empty())
            continue;
        Vulkan::RenderPassInfo rp{};
        if (pc != kPassDs)
        {
            rp.num_color_attachments = 1;
            rp.color_attachments[0] = &color->get_view();
            rp.load_attachments = 1u;
            rp.store_attachments = 1u;
        }
        if (pc == kPassDrawDs || pc == kPassDs)
        {
            rp.depth_stencil = &depth->get_view();
            rp.op_flags = Vulkan::RENDER_PASS_OP_LOAD_DEPTH_STENCIL_BIT | Vulkan::RENDER_PASS_OP_STORE_DEPTH_STENCIL_BIT;
        }
        const Vulkan::RenderPassInfo::Subpass drawSubpass = drawSubpassInfo(pc == kPassDrawDs);
        if (pc == kPassDraw || pc == kPassDrawDs)
        {
            rp.subpasses = &drawSubpass;
            rp.num_subpasses = 1;
        }
        c->begin_render_pass(rp);
        appliedCmd = nullptr;
        for (uint64_t kv : byKind[pc])
        {
            const uint32_t k = static_cast<uint32_t>(kv), s = static_cast<uint32_t>((kv & ~kModelKey) >> 32);
            pipeModel = (kv & kModelKey) != 0u;
            applyPipe(*c, (s & kSpecDual) ? k | kPipeDualBits : k, false);
            if (pipeModel)
            {
                // As flushBatch binds a batch of model instances: the instance in a vertex's place, its record.
                c->allocate_vertex_data(0, sizeof(ModelJob), sizeof(ModelJob), VK_VERTEX_INPUT_RATE_INSTANCE);
                c->set_vertex_attrib(0, 0, VK_FORMAT_R32G32B32A32_UINT, 0);
                c->set_vertex_attrib(1, 0, VK_FORMAT_R32G32B32A32_UINT, 16);
                if (k & kPipeRec)
                    c->set_vertex_attrib(2, 0, VK_FORMAT_R32_UINT, 32);
            }
            else if ((k & 7u) <= kPipeDrawDepth)
            {
                c->allocate_vertex_data(0, sizeof(PcVertex), sizeof(PcVertex));
                setDrawAttribs(*c);
                if (k & kPipeRec)
                {
                    c->allocate_vertex_data(1, sizeof(uint32_t), sizeof(uint32_t));
                    setRecAttribs(*c);
                }
            }
            else if ((k & 7u) == kPipeDrawPair)
            {
                c->allocate_vertex_data(0, sizeof(PcVertex), sizeof(PcVertex));
                c->allocate_vertex_data(1, sizeof(PcVertex), sizeof(PcVertex));
                setPairAttribs(*c);
                if (k & kPipeRec)
                {
                    c->allocate_vertex_data(2, sizeof(uint32_t), sizeof(uint32_t));
                    c->set_vertex_attrib(7, 2, VK_FORMAT_R32_UINT, 0);
                }
            }
            useSpec(*c, s);
            Vulkan::DeferredPipelineCompile compile;
            c->extract_pipeline_state(compile);
            if (s != 0u)
                compile.cache = variantCacheFor(compile.cache);
            tasks.push_back(compile);
            taskKeys.push_back(kv);
        }
        c->end_render_pass();
        appliedCmd = nullptr;
        pipeModel = false;
    }
    device.submit_discard(c);
    const size_t threads = std::max<size_t>(1u, std::min<size_t>(tasks.size(), (std::thread::hardware_concurrency() + 1u) / 2u));
    auto shared = std::make_shared<std::vector<Vulkan::DeferredPipelineCompile>>(std::move(tasks));
    auto sharedKeys = std::make_shared<std::vector<uint64_t>>(std::move(taskKeys));
    auto next = std::make_shared<std::atomic<size_t>>(0u);
    Vulkan::Device *dev = &device;
    const auto t0 = std::chrono::steady_clock::now();
    auto done = std::make_shared<std::atomic<size_t>>(0u);
    std::vector<std::thread> waited;
    const size_t made = shared->size();
    for (size_t i = 0; i < threads; ++i)
        (wait ? waited : warmThreads).emplace_back([this, dev, shared, sharedKeys, next, done, threads, t0, wait]()
                                 {
                                     Util::register_thread_index(0); // as paraLLEl-GS's warm-up (logging only)
                                     for (size_t at; !warmStop && (at = next->fetch_add(1)) < shared->size();)
                                     {
                                         Vulkan::CommandBuffer::build_graphics_pipeline(dev, (*shared)[at], Vulkan::CommandBuffer::CompileMode::AsyncThread);
                                         if (((*sharedKeys)[at] & ~kModelKey) >> 32)
                                             variantCompiled((*sharedKeys)[at]);
                                     }
                                     if (done->fetch_add(1) + 1 == threads && !warmStop && !wait)
                                         std::fprintf(stderr, "[gs pc] %zu pipelines warmed in %.0f ms\n", shared->size(),
                                                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                                 });
    for (std::thread &x : waited)
        x.join();
    return made;
}

bool Renderer::variantReady(uint32_t k, uint32_t s)
{
    if (variantDoneCount.load(std::memory_order_acquire) != variantDoneSeen)
    {
        std::lock_guard<std::mutex> lock(variantMutex);
        for (uint64_t d : variantDone)
            variantState[d] = 2;
        variantDone.clear();
        variantDoneSeen = variantDoneCount.load(std::memory_order_relaxed);
    }
    const uint64_t key = static_cast<uint64_t>(pipeClass(k)) | (static_cast<uint64_t>(s) << 32) | (pipeModel ? kModelKey : 0u);
    auto it = variantState.find(key);
    if (it != variantState.end())
        return it->second == 2;
    useSpec(*cmd, s);
    Vulkan::DeferredPipelineCompile compile;
    cmd->extract_pipeline_state(compile);
    compile.cache = variantCacheFor(compile.cache);
    if (variantUsed.insert(key).second)
        pipeUsedChanged = true;
    if (compile.program->get_pipeline(compile.hash).pipeline != VK_NULL_HANDLE)
    {
        variantState[key] = 2;
        return true;
    }
    variantState[key] = 1;
    count("draw variants compiled in the background");
    {
        std::lock_guard<std::mutex> lock(variantMutex);
        variantJobs.emplace_back(key, compile);
        if (variantThreads.empty())
        {
            Vulkan::Device *dev = &device;
            variantThreads.emplace_back([this, dev]()
                                        {
                                            Util::register_thread_index(0); // (logging only, as the warm-up)
                                            for (;;)
                                            {
                                                std::pair<uint64_t, Vulkan::DeferredPipelineCompile> job;
                                                {
                                                    std::unique_lock<std::mutex> lock(variantMutex);
                                                    variantCv.wait(lock, [&] { return variantStop || !variantJobs.empty(); });
                                                    if (variantStop)
                                                        return;
                                                    job = std::move(variantJobs.front());
                                                    variantJobs.pop_front();
                                                }
                                                Vulkan::CommandBuffer::build_graphics_pipeline(dev, job.second, Vulkan::CommandBuffer::CompileMode::AsyncThread);
                                                variantCompiled(job.first);
                                            }
                                        });
        }
    }
    variantCv.notify_one();
    return false;
}

void Renderer::applyVariant(const PcPush &p)
{
    static const bool s_sync = std::getenv("PS2X_PC_VARIANTS_SYNC") != nullptr;
    const uint32_t s = g_pcEnv_PS2X_PC_NO_VARIANTS ? 0u : drawSpec(p) | (batchCoarse ? kSpecCoarse : 0u);
    if (s != 0u && (s_sync || variantReady(appliedKey, s)))
    {
        if (s_sync && variantUsed.insert(static_cast<uint64_t>(pipeClass(appliedKey)) | (static_cast<uint64_t>(s) << 32) | (pipeModel ? kModelKey : 0u)).second)
            pipeUsedChanged = true;
        useSpec(*cmd, s);
        count("draws: their variant");
    }
    else
    {
        useSpec(*cmd, 0u);
        count("draws: the full shader");
    }
}

void Renderer::countLiteral(const char *literal, uint64_t n)
{
    size_t i = (reinterpret_cast<uintptr_t>(literal) >> 3) & 511u;
    for (size_t k = 0; k < 512u; ++k, i = (i + 1u) & 511u)
    {
        auto &e = literalStats[i];
        if (e.first == literal)
        {
            e.second += n;
            return;
        }
        if (!e.first)
        {
            e = {literal, n};
            return;
        }
    }
    stats[literal] += n; // table full
}

void Renderer::useSpec(Vulkan::CommandBuffer &c, uint32_t s)
{
    if (texFilter() != 0) // (the same for every draw of a run, so a variant's name is without it)
        s |= kSpecTexLevels;
    if (softSmoke()) // (as above)
        s |= kSpecSoftSmoke;
    c.set_specialization_constant_mask(s != 0u ? 1u : 0u);
    if (s != 0u)
        c.set_specialization_constant(0, s);
    c.set_coarse_shading((s & kSpecCoarse) != 0u);
}

Vulkan::Program *Renderer::drawProgram(bool dual)
{
    Vulkan::Program *&program = dual ? this->dualProg : this->program;
    if (!program)
    {
        // The resource layouts by hand (Granite's SPIR-V reflection is not built with paraLLEl-GS): five vertex
        // inputs, the push constant block in both stages, one combined image sampler (set 0, binding 0) and one
        // colour output.
        Vulkan::ResourceLayout vl{}, fl{};
        vl.input_mask = 0x1Fu;
        vl.output_mask = 0x7u;
        vl.push_constant_size = sizeof(PcPush);
        fl.input_mask = 0x7u;
        fl.output_mask = 0x1u;
        fl.push_constant_size = sizeof(PcPush);
        fl.spec_constant_mask = 1u; // SPEC: the draw's variant (drawSpec)
        // Bindings: 1 the copy of the target (DATE), 2 the VRAM (storage), 3 the texture cache (storage, tcBuf),
        // 4 the address tables (storage). [legendia] The draw's texture (a target, a replacement or linear image) in
        // a set of its own (set 1, binding 0): a batch that changes only it rewrites one descriptor, not the dozen of
        // set 0 (a new texture per batch cost the GS worker ~3 % of its time with it in set 0).
        fl.sets[0].sampled_image_mask = 2u;
        fl.sets[0].fp_mask = 2u;
        fl.sets[1].sampled_image_mask = 1u;
        fl.sets[1].fp_mask = 1u;
        fl.sets[1].meta[0].array_size = 1;
        linLayout(fl);
        // 8: the VRAM's page table (gs_addr.h vramIndex).
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8); // 5: FxGpu, 6: GPU CLUTs
        fl.sets[0].input_attachment_mask = 1u << 7; // 7: the target's own pixel (subpassLoad)
        if (warDebug())
            fl.sets[0].storage_buffer_mask |= 1u << 9; // (debug PS2X_PC_WAR_DEBUG)
        for (int b = 0; b < 10; ++b)
            fl.sets[0].meta[b].array_size = 1;
        program = dual ? device.request_program(pc_draw_vert, sizeof(pc_draw_vert), pc_draw_dual_frag, sizeof(pc_draw_dual_frag), &vl, &fl)
                       : device.request_program(pc_draw_vert, sizeof(pc_draw_vert), pc_draw_frag, sizeof(pc_draw_frag), &vl, &fl);
    }
    return program;
}

// [legendia] The GPU model path: pc_model.vert in the vertex shader's place of drawProgram (kind 0), recProgram (1)
// and pairRecProgram (2), with the same fragment shaders and layouts. Two instance inputs, with records the instance's
// record as a third; the mesh pool (binding 13) and the batch's rows (binding 14) for the vertex stage. With a pair
// the shader works out the second pass' colour and coordinates itself (no second vertex stream).
// pc_model.comp: the model instances' vertices, once each.
Vulkan::Program *Renderer::modelComputeProgram()
{
    if (!modelCompProg)
    {
        Vulkan::ResourceLayout cl{};
        cl.push_constant_size = 8;
        cl.sets[0].storage_buffer_mask = 0xFu;
        for (int b = 0; b < 4; ++b)
            cl.sets[0].meta[b].array_size = 1;
        modelCompProg = device.request_program(pc_model_comp, sizeof(pc_model_comp), &cl);
    }
    return modelCompProg;
}

Vulkan::Program *Renderer::modelProgramFor(int kind)
{
    if (!modelProgs[kind])
    {
        Vulkan::ResourceLayout vl{}, fl{};
        vl.input_mask = kind == 0 ? 0x3u : 0x7u;
        vl.output_mask = kind == 0 ? 0x7u : kind == 1 ? 0xFu : 0x3Fu;
        vl.push_constant_size = sizeof(PcPush);
        vl.sets[0].storage_buffer_mask = 1u << 13; // the vertices pc_model.comp worked out
        for (int b = 0; b < 15; ++b)
            vl.sets[0].meta[b].array_size = 1;
        fl.input_mask = vl.output_mask;
        fl.output_mask = 0x1u;
        fl.push_constant_size = sizeof(PcPush);
        fl.spec_constant_mask = 1u;
        fl.sets[0].sampled_image_mask = 2u;
        fl.sets[0].fp_mask = 2u;
        fl.sets[1].sampled_image_mask = 1u;
        fl.sets[1].fp_mask = 1u;
        fl.sets[1].meta[0].array_size = 1;
        linLayout(fl);
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8) | (kind >= 1 ? 1u << 11 : 0u) | (kind == 2 ? 1u << 12 : 0u);
        fl.sets[0].input_attachment_mask = 1u << 7;
        if (warDebug())
            fl.sets[0].storage_buffer_mask |= 1u << 9;
        for (int b = 0; b < 15; ++b)
            fl.sets[0].meta[b].array_size = 1;
        modelProgs[kind] = kind == 0   ? device.request_program(pc_model_vert, sizeof(pc_model_vert), pc_draw_frag, sizeof(pc_draw_frag), &vl, &fl)
                           : kind == 1 ? device.request_program(pc_model_rec_vert, sizeof(pc_model_rec_vert), pc_draw_rec_frag, sizeof(pc_draw_rec_frag), &vl, &fl)
                                       : device.request_program(pc_model_pairrec_vert, sizeof(pc_model_pairrec_vert), pc_draw_pairrec_frag, sizeof(pc_draw_pairrec_frag), &vl, &fl);
    }
    return modelProgs[kind];
}

// [legendia] pc_draw with draw records: as drawProgram with the records' buffer (binding 11), the record index as a
// sixth vertex input passed on flat, and the second output of two-source blending (the same location).
Vulkan::Program *Renderer::recProgram()
{
    if (!recProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        vl.input_mask = 0x3Fu;
        vl.output_mask = 0xFu;
        vl.push_constant_size = sizeof(PcPush);
        fl.input_mask = 0xFu;
        fl.output_mask = 0x1u;
        fl.push_constant_size = sizeof(PcPush);
        fl.spec_constant_mask = 1u;
        fl.sets[0].sampled_image_mask = 2u;
        fl.sets[0].fp_mask = 2u;
        fl.sets[1].sampled_image_mask = 1u;
        fl.sets[1].fp_mask = 1u;
        fl.sets[1].meta[0].array_size = 1;
        linLayout(fl);
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8) | (1u << 11);
        fl.sets[0].input_attachment_mask = 1u << 7;
        if (warDebug())
            fl.sets[0].storage_buffer_mask |= 1u << 9;
        for (int b = 0; b < 12; ++b)
            fl.sets[0].meta[b].array_size = 1;
        recProg = device.request_program(pc_draw_rec_vert, sizeof(pc_draw_rec_vert), pc_draw_rec_frag, sizeof(pc_draw_rec_frag), &vl, &fl);
    }
    return recProg;
}

// [legendia] Draw records whose records may hold a multitexture pair: the pair program with the records' buffer
// (binding 11), the pairs' (binding 12, in place of the one pair's uniform block) and the record index as an eighth
// vertex input (binding 2).
Vulkan::Program *Renderer::pairRecProgram()
{
    if (!pairRecProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        vl.input_mask = 0xFFu;
        vl.output_mask = 0x3Fu;
        vl.push_constant_size = sizeof(PcPush);
        fl.input_mask = 0x3Fu;
        fl.output_mask = 0x1u;
        fl.push_constant_size = sizeof(PcPush);
        fl.spec_constant_mask = 1u;
        fl.sets[0].sampled_image_mask = 2u;
        fl.sets[0].fp_mask = 2u;
        fl.sets[1].sampled_image_mask = 1u;
        fl.sets[1].fp_mask = 1u;
        fl.sets[1].meta[0].array_size = 1;
        linLayout(fl);
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8) | (1u << 11) | (1u << 12);
        fl.sets[0].input_attachment_mask = 1u << 7;
        if (warDebug())
            fl.sets[0].storage_buffer_mask |= 1u << 9;
        for (int b = 0; b < 13; ++b)
            fl.sets[0].meta[b].array_size = 1;
        pairRecProg = device.request_program(pc_draw_pairrec_vert, sizeof(pc_draw_pairrec_vert), pc_draw_pairrec_frag, sizeof(pc_draw_pairrec_frag), &vl, &fl);
    }
    return pairRecProg;
}

Vulkan::Program *Renderer::pairProgram()
{
    if (!pairProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        vl.input_mask = 0x7Fu;
        vl.output_mask = 0x1Fu;
        vl.push_constant_size = sizeof(PcPush);
        fl.input_mask = 0x1Fu;
        fl.output_mask = 0x1u;
        fl.push_constant_size = sizeof(PcPush);
        fl.spec_constant_mask = 1u;
        fl.sets[0].sampled_image_mask = 2u;
        fl.sets[0].fp_mask = 2u;
        fl.sets[1].sampled_image_mask = 1u; // the base pass' texture (as drawProgram)
        fl.sets[1].fp_mask = 1u;
        fl.sets[1].meta[0].array_size = 1;
        linLayout(fl);
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8);
        fl.sets[0].input_attachment_mask = 1u << 7;
        fl.sets[0].uniform_buffer_mask = 1u << 10;
        if (warDebug())
            fl.sets[0].storage_buffer_mask |= 1u << 9;
        for (int b = 0; b < 12; ++b)
            fl.sets[0].meta[b].array_size = 1;
        pairProg = device.request_program(pc_draw_pair_vert, sizeof(pc_draw_pair_vert), pc_draw_pair_frag, sizeof(pc_draw_pair_frag), &vl, &fl);
    }
    return pairProg;
}

Vulkan::Program *Renderer::loadProgram()
{
    if (!loadProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        fl.output_mask = 0x1u;
        fl.push_constant_size = 96;
        vl.push_constant_size = 96;
        fl.sets[0].storage_buffer_mask = (1u << 2) | (1u << 4) | (1u << 8); // 8: the VRAM's page table
        for (int b = 0; b < 9; ++b)
            fl.sets[0].meta[b].array_size = 1;
        loadProg = device.request_program(pc_copy_vert, sizeof(pc_copy_vert), pc_load_frag, sizeof(pc_load_frag), &vl, &fl);
    }
    return loadProg;
}

Vulkan::Program *Renderer::stencilProgram()
{
    if (!stencilProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        fl.push_constant_size = 16;
        vl.push_constant_size = 16;
        fl.sets[0].sampled_image_mask = 1u;
        fl.sets[0].fp_mask = 1u;
        fl.sets[0].meta[0].array_size = 1;
        stencilProg = device.request_program(pc_copy_vert, sizeof(pc_copy_vert), pc_stencil_frag, sizeof(pc_stencil_frag), &vl, &fl);
    }
    return stencilProg;
}

Vulkan::Program *Renderer::depthCopyProgram()
{
    if (!depthCopyProg)
    {
        Vulkan::ResourceLayout vl{}, fl{};
        fl.output_mask = 0x1u;
        fl.push_constant_size = 112; // (the streaks' layers, pc_depthcopy.frag)
        vl.push_constant_size = 112;
        fl.sets[0].sampled_image_mask = 3u; // (uSrc2: the battles' shadows, pc_depthcopy.frag mode 6)
        fl.sets[0].fp_mask = 3u;
        fl.sets[0].meta[0].array_size = 1;
        fl.sets[0].meta[1].array_size = 1;
        depthCopyProg = device.request_program(pc_copy_vert, sizeof(pc_copy_vert), pc_depthcopy_frag, sizeof(pc_depthcopy_frag), &vl, &fl);
    }
    return depthCopyProg;
}

Vulkan::Program *Renderer::vramProgram()
{
    if (!vramProg)
    {
        Vulkan::ResourceLayout cl{};
        cl.push_constant_size = 112;
        cl.sets[0].sampled_image_mask = 1u;
        cl.sets[0].fp_mask = 1u;
        cl.sets[0].storage_buffer_mask = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 8); // 8: the page table
        if (warDebug())
            cl.sets[0].storage_buffer_mask |= 1u << 9; // (debug PS2X_PC_WAR_DEBUG)
        for (int b = 0; b < 10; ++b)
            cl.sets[0].meta[b].array_size = 1;
        vramProg = device.request_program(pc_vram_comp, sizeof(pc_vram_comp), &cl);
    }
    return vramProg;
}
} // namespace ps2x::pc_renderer
