// [legendia] Part of the PC renderer's state (renderer.h). Graphics pipelines: keys, variants, background compiles and the pipeline cache.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

enum PipeKind : uint32_t
{
    kPipeDraw = 0,         // pc_draw, colour target
    kPipeDrawDepth = 1,    // pc_draw, colour + depth-stencil target
    kPipeCopyColor = 2,    // pc_depthcopy into a colour target
    kPipeCopyDepth = 3,    // pc_depthcopy into a depth target
    kPipeStencilSync = 4,  // pc_stencil into a depth-stencil image alone (its stencil from a colour target's alpha)
    kPipeLoadColor = 5,    // pc_load into a colour target (pages from the VRAM)
    kPipeLoadDepth = 6,    // pc_load into a depth-stencil image alone (its depth from the VRAM)
    kPipeDrawPair = 7,     // [legendia] pc_draw_pair (a multitexture pair in one draw), colour + depth-stencil target
};

// The stencil of a draw (pipeline state; the reference is set per draw): off; REPLACE every pixel written (the
// reference is the alpha MSB written); DATE, a test (EQUAL to DATM) that keeps the bit; DATE that inverts the bit
// of the pixels it writes (the alpha MSB written differs from DATM).
enum StencilMode : uint32_t
{
    kStencilOff = 0,
    kStencilSet = 1,
    kStencilDate = 2,
    kStencilDateInvert = 3,
};

// A page load drawn inside an open draw pass (loadPages) instead of a pass of its own: the draw pass's render pass.
enum LoadIn : uint32_t
{
    kLoadOwnPass = 0,
    kLoadInDrawPass = 1,   // a colour-only draw pass
    kLoadInDrawDsPass = 2, // a colour + depth-stencil draw pass
};

// The key's layout (version 2, bit 31 set; the lists of earlier versions are ignored): kind 0-2, blend 3, source
// factor 4-8, destination factor 9-13, op 14-16, colour write mask 17-20, depth test 21, depth write 22, depth
// compare 23-25, stencil mode 26-27, LoadIn 28-29.
inline constexpr uint32_t kPipeKeyVersion = 1u << 31;
// [legendia] A draw pipeline (kPipeDraw, kPipeDrawDepth) of the record program (pc_draw with PS2X_REC): the state per
// primitive, two-source blending. The key's blend fields are the opaque ones and its mask is 0xF.
inline constexpr uint32_t kPipeRec = 1u << 30;
// [legendia] A blended draw that writes the alpha in the same pass (the key's blend bit with A in its colour mask; the
// passes of one output never have both): pc_draw with PS2X_DUAL.
inline constexpr uint32_t kPipeDualBits = (1u << 3) | (8u << 17);
inline bool isDualKey(uint32_t k) { return (k & 7u) <= kPipeDrawDepth && (k & kPipeRec) == 0u && (k & kPipeDualBits) == kPipeDualBits; }

// The render passes pipelines are made for: the draw passes (colour attachment also input attachment 0, with or
// without depth-stencil), a colour attachment alone, a depth-stencil attachment alone.
enum PassClass : uint32_t
{
    kPassDraw = 0,
    kPassDrawDs = 1,
    kPassColor = 2,
    kPassDs = 3,
};

struct PipelineState
{

    // ------------------------------------------------------------------ pipeline states
    // Every pipeline the renderer uses is one of its two programs with a fixed-function state: the render pass (colour,
    // colour + depth; the depth copy's colour or depth), blending (enable, colour factors and op), the colour write
    // mask and the depth test. pipeKey packs that into one number; applyPipe sets exactly it (everything else in
    // Granite's static state reset), so the same key always gives the same pipeline hash, here and in the warm-up.
    // Blend factors are canonical when blending is off (they are ignored then; left over from an earlier draw they made
    // different pipelines for the same state).
    // Depth targets and the colour targets' stencil images: depth for the GS's Z, stencil bit 0 for a colour target's
    // alpha MSB (DATE, see stencilSync).
    // PS2X_PC_D32=1 (debug): depth targets without stencil (DATE always from the copy).
    const bool depthOnly = std::getenv("PS2X_PC_D32") != nullptr;

    const VkFormat kDepthStencilFormat = depthOnly ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_D32_SFLOAT_S8_UINT;

    std::set<uint32_t> pipeUsed;
    // [legendia] The same for batches of model instances (pc_model.vert in the vertex shader's place: other
    // pipelines for the same keys). In the variant tables such a key has kModelKey set.
    std::set<uint32_t> pipeUsedModel;
    static constexpr uint64_t kModelKey = 1ull << 63;
 // the states used in this session and those warmed (the renderer's thread only)
    bool pipeUsedChanged = false;

    // Granite re-hashes the pipeline state (and looks the pipeline up) at the next draw whenever any of it changed. The
    // fixed part (opaque state, no culling, triangle lists) is set once per command buffer; afterwards only the fields
    // the key holds are set, each compared by Granite, so a draw in the same state as the one before costs nothing and
    // a draw in the same state as the last applyPipe is not even looked at (appliedKey). The fields left at the
    // opaque state's values (stencil ops with the test off) keep the hashes the warm-up computed.
    const Vulkan::CommandBuffer *baselineCmd = nullptr;

    uint32_t appliedKey = 0;
 // 0: none (a key always has the version bit)
    const Vulkan::CommandBuffer *appliedCmd = nullptr;

    std::atomic<bool> warmStop{false};

    // [legendia] The fixed-function state as dynamic state (Granite set_dynamic_fixed_state; Vulkan 1.3 and
    // VK_EXT_extended_dynamic_state3): blending, the write mask, the depth test and the stencil mode are set with
    // commands and are not part of a pipeline. A pipeline is then one program in one render pass class with one
    // vertex layout (pipeClass: the key's kind, record bit and LoadIn), 19 in all and as many again for model
    // instances: every one is compiled before the first frame (warmPipelines, the first call), so no draw state the
    // game comes up with can need a pipeline that does not exist. Variants of a class compile in the background as
    // before, with the class's full shader until they are ready. Without the extension, or PS2X_PC_NO_DYNAMIC_STATE=1:
    // a pipeline per state as before (the list of used states warmed at start, a new state compiled where drawn).
    bool dynFixed = false;
    bool baseWarmed = false;
    static constexpr uint32_t kPipeClassMask = 7u | (3u << 28) | kPipeRec | kPipeKeyVersion;
    uint32_t pipeClass(uint32_t k) const { return dynFixed ? (k & kPipeClassMask) : k; }

    std::vector<std::thread> warmThreads;

    // ------------------------------------------------------------------ draw variants
    // [legendia] pc_draw.frag in one program for every draw needs registers for its heaviest path, which lowers how many
    // fragments the GPU keeps in flight for every draw; the texture path is most of it. A draw instead uses the variant
    // of the shader its push constants need (drawSpec: the texture path and the optional parts; the compiler leaves
    // the rest out), with the same pixels. Variants are compiled on a background thread: until a draw's variant is
    // ready the draw uses the full shader (SPEC 0, the pipelines the warm-up and the cache already hold), so a new
    // variant never makes the renderer wait for the driver. Used variants join the pipeline list (bits 32-63 of a
    // state) and are warmed at start like the other states.
    // Debug: PS2X_PC_NO_VARIANTS=1 the full shader for every draw; PS2X_PC_VARIANTS_SYNC=1 each draw's variant
    // compiled where it is first used (as the other states; for comparisons).
    std::unordered_map<uint64_t, uint8_t> variantState;
 // key | variant << 32: 1 compiling, 2 ready (renderer thread)
    std::set<uint64_t> variantUsed;
                     // for the list (renderer thread)
    std::mutex variantMutex;

    std::condition_variable variantCv;

    std::deque<std::pair<uint64_t, Vulkan::DeferredPipelineCompile>> variantJobs;

    std::vector<uint64_t> variantDone;

    bool variantStop = false;

    std::atomic<uint32_t> variantDoneCount{0};

    uint32_t variantDoneSeen = 0;

    std::vector<std::thread> variantThreads;

    // Variants compile into a pipeline cache of their own (seeded from the main one, merged back into it before it is
    // saved): the driver holds a pipeline cache for the whole of a compile, so a variant compiling in the background
    // on the shared cache made the renderer's own compiles (normally a cache hit, under a millisecond) wait 50-300 ms
    // (43 stalls, 5 s in the realtime check).
    VkPipelineCache variantCache = VK_NULL_HANDLE, mainCache = VK_NULL_HANDLE;

    std::atomic<uint32_t> variantCacheDirty{0};
};
} // namespace ps2x::pc_renderer
