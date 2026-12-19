// [legendia] Part of the PC renderer's state (renderer.h). The page pool: GS memory pages in GPU slots, versions and readback.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// [legendia] The page pool: the GS VRAM's 512 logical pages of 8 KB live in physical pages of vramGpu, mapped by
// the page table (512 x u32; the shaders read every VRAM word through it, gs_addr.h vramIndex).
//
// Why: as one 4 MB buffer the VRAM made every host -> local transfer a compute dispatch between the draws, with a
// barrier against the draws that read the VRAM before it and the ones after it and an end of the render pass
// (~120 per battle frame, most of the GPU's fixed cost per frame). Pages whose content the CPU knows (hostValid:
// the host copy `vram` equals the GPU's, nothing on the GPU wrote them since) are written by the CPU instead: the
// transfer is applied to the host copy, each page it changes is copied into a fresh physical page (the pool is
// device memory the CPU can write, persistently mapped), and the page table gets a new version. The draws already
// recorded read the old physical pages through the old version; the ones after read the new ones. Host writes are
// visible to the GPU at submission, so neither needs a barrier, and the render pass stays open.
// Pages the GPU wrote (target write-backs, local -> local copies, the Z24 top byte) keep the GPU path: they are
// written in place, ordered by the hazard tracking as before, and stay so until the host copy is downloaded.
// A replaced physical page and a used table version are reused only after the GPU finished the command buffers
// that may read them (a fence per submission). PS2X_PC_NO_CPU_PAGES=1: every transfer on the GPU (as before).
inline constexpr uint32_t kPoolPages = 4096u; // 32 MB
inline constexpr uint32_t kTableVersions = 2048u;

// Physical pages replaced, with the first table version that no longer maps them: free once nothing reads an older
// version (freeReplaced).
struct Replaced
{
    uint32_t slot, version;
};
 // the next version to write
// The oldest version the open command buffer may read (kNoVersion: none): the ones it published, the current one
// when it records a draw or dispatch, an older one a CLUT read goes through. Each submission keeps its own
// (Retirement::tableUseFrom) until its fence signals; a version is written again only when nothing that may read
// it is left.
inline constexpr uint32_t kNoVersion = 0xFFFFFFFFu;

struct LearnCopy // a page copied back to learn it (gpuWrotePages)
{
    uint32_t page, entry;
    uint64_t serial;
    uint64_t at = 0;    // the submission it was recorded in
    uint64_t frame = 0; // the frame (scanouts before it) it was recorded in
};

// [legendia] The GPU model path. Jobs, their rows and their vertices: three buffers filled from the front. The jobs added since the last submission
// are worked out by one dispatch in a command buffer of its own, submitted before the one that draws them. A full
// chunk is used again when the submissions that drew from it are done (Retirement).
struct ModelChunk
{
    Vulkan::BufferHandle jobs, rows, out;
    ModelJob *jobMap = nullptr;
    uint32_t *rowMap = nullptr;
    uint32_t jobCap = 0, rowCap = 0, outCap = 0;       // jobs, words, words
    uint32_t jobsUsed = 0, rowsUsed = 0, outUsed = 0;
    uint32_t dispatched = 0;                           // jobs already in a dispatch
};

struct Retirement
{
    Vulkan::Fence fence;
    uint32_t tableUseFrom; // the oldest table version this submission may read (kNoVersion: none)
    uint32_t clutUseFrom;  // the oldest CPU CLUT slot it may read (kNoVersion: none)
    std::vector<LearnCopy> learn;
    std::vector<Vulkan::BindlessDescriptorPoolHandle> pools; // linear image tables full before this submission
    std::vector<ModelChunk> models;                          // model chunks full before this submission
};

// [legendia] CLUT loads on the CPU: a load whose entries come from pages the CPU knows (hostValid) is done on the
// host copy into a CLUT slot the CPU writes (after the GPU ring in clutRing, a ring of kCpuClutSlots retired like
// the table versions), when the CLUT buffer before it is known on the CPU too (cpuClut: every load since the reset
// was done here, or the last one replaced all 256 entries). The draws read the slot as they read a GPU slot; no
// dispatch, no barrier, no end of the render pass. Otherwise the GPU loads it (pc_vram.comp mode 7) as before.
inline constexpr uint32_t kCpuClutSlots = 4096u;
// [legendia] How many of the newest CPU CLUT slots a load's buffer is compared with before it takes a new one (clut.cpp).
inline constexpr uint32_t kClutReuseDepth = 8u;
// A CPU CLUT load remembered: what it read (clutLoadKey), its pages' newest stamp then, and the slot it filled.
struct ClutMemo
{
    uint64_t tex0 = 0, texclut = 0, stamp = 0;
    uint32_t slot = 0, gen = 0;
    bool valid = false;
};

// [legendia] Per block of cpuClut: trClut's block version at which the two blocks were last known equal (kNoVer:
// not known). A block stays equal while trClut's version is that one, since cpuClut only changes in loadClut. Kept
// per CPU slot too, so that linBind can take a slot's block hash from trClut's without reading the slot.
inline constexpr uint32_t kNoVer = 0xFFFFFFFFu;

// [legendia] Learning a page again after the GPU wrote it (a target's write-back, a local -> local copy, the Z24
// top byte): right after that write the command buffer copies the page into a host buffer (readbackRing); once its
// fence signals, that copy becomes the host copy's page, the transfers to the page since then (done on the GPU
// meanwhile, logged here) are applied to it again on the CPU, and the page is known (hostValid) as long as the GPU
// wrote nothing else there since. A transfer that writes whole pages makes them known at once (fullPages).
struct LoggedChunk
{
    std::vector<uint32_t> patch;
};

inline constexpr uint32_t kReadbackPages = 512u;

struct PageLearn
{
    uint64_t serial = 0;   // the GPU write being learned (0: none)
    bool copied = false;   // its copy is recorded
    uint32_t fails = 0;    // learns in a row cut short by another GPU write
    uint64_t nextTry = 0;  // a learn cut short is tried again from this submission on
    // A page the GPU draws on every frame (a target with the game's palettes streamed beside it) was learned every
    // frame for nothing, and the thread waited for the copy. One written again in the frame it was learned in, or
    // before that, is left alone for 2, 4, ... 64 frames (journal/pc-renderer.md "Pages learned for nothing").
    uint64_t learnedAt = 0; // the frame it was learned in, while it is known from that (0: not)
    uint64_t nextFrame = 0; // no learning before this frame
    uint32_t wasted = 0;    // learns in a row that were for nothing
    std::vector<std::shared_ptr<const LoggedChunk>> log; // transfers to the page since that write
};

struct PagePoolState
{

    Vulkan::ImageHandle dummy;

    // The GS VRAM on the GPU (the shader reads textures from it) and the page-local address tables (GSMem's).
    Vulkan::BufferHandle vramGpu, swizzleGpu;
 // 4 MB of tables (each 2 KB); 11 bits in a draw's push constants
    Vulkan::BufferHandle pageTableRing;

    uint8_t *poolMap = nullptr, *tableMap = nullptr;

    bool poolWriteUnflushed = false;
 // the open command buffer wrote the pool on the GPU (submitCmd)
    bool cpuPages = false;
 // the pool is device memory the CPU can write: transfers to known pages go by the CPU
    std::array<uint32_t, kPages> pageSlot{};

    PageSet hostValid;
 // the host copy of these pages is what the GPU's physical page holds
    std::vector<uint32_t> freeSlots;

    std::deque<Replaced> replaced;

    uint32_t tableHead = 0;

    uint32_t cmdOldestVersion = kNoVersion;

    uint32_t tableOffset = 0;
              // the current version's byte offset
    bool tableDirty = true;

    uint64_t frameCount = 0;

    std::deque<LearnCopy> learnDeferred;

    uint8_t *clutMap = nullptr;

    std::array<uint32_t, 256> cpuClut{};

    // [legendia] The CPU slots' entries in host memory too (clutMap is device memory written through a write-combined
    // mapping: reading it back costs a bus round trip per word; pairBasePasses reads them).
    std::vector<uint32_t> cpuClutCopy = std::vector<uint32_t>(static_cast<size_t>(kCpuClutSlots) * 256u, 0u);
    // [legendia] Per CPU slot the number of times a load filled it, the loads that filled any, and the loads remembered.
    std::vector<uint32_t> cpuSlotGen = std::vector<uint32_t>(kCpuClutSlots, 0u);
    uint64_t cpuSlotWrites = 0;
    std::array<ClutMemo, 64> clutMemo{};

    std::array<uint32_t, 16> cpuClutTrVer = []() { std::array<uint32_t, 16> a; a.fill(0xFFFFFFFFu); return a; }();
    std::vector<std::array<uint32_t, 16>> cpuSlotTrVer = std::vector<std::array<uint32_t, 16>>(kCpuClutSlots, cpuClutTrVer);

    bool cpuClutKnown = true;

    uint32_t clutHead = 0;
 // the next CPU CLUT slot to write
    // The oldest CPU CLUT slot the open command buffer reads (draws with it, a queued GPU load that starts from it),
    // and the oldest the queued GPU loads read: as for the table versions.
    uint32_t cmdOldestClut = 0xFFFFFFFFu, pendingCpuClutFirst = 0xFFFFFFFFu;

    // Sync audit, host side: the last submission (+1; 0: none) that may read each physical page, table version and
    // CPU CLUT slot; before the host writes one, that submission must be done (its fence, or a later one, signalled).
    std::vector<uint64_t> auSlotUse = std::vector<uint64_t>(4096), auVersionUse = std::vector<uint64_t>(2048),
                          auClutUse = std::vector<uint64_t>(4096);

    std::vector<std::array<uint32_t, 512>> auVersionSlots = std::vector<std::array<uint32_t, 512>>(2048);

    std::deque<std::pair<uint64_t, Vulkan::Fence>> auFences;
 // fenced submissions by serial
    std::unordered_map<uint32_t, std::pair<uint32_t, uint64_t>> auUploadWords;
 // queued uploads: word -> bits, transfer
    std::vector<uint32_t> auPendingClutSlots;

    std::deque<Retirement> retiring;

    Vulkan::BufferHandle readbackRing;

    const uint8_t *readbackMap = nullptr;

    uint32_t readbackHead = 0, readbackTail = 0, readbackUsed = 0;

    std::array<PageLearn, kPages> learning{};

    uint64_t learnSerial = 0;
};
} // namespace ps2x::pc_renderer
