#pragma once
// [legendia] A texture's packet kept by what it is (journal/pc-renderer.md "Textures by their version").
//
// The game sends a block's texture and palette as DMA lists that stand in the texture's file in its memory, and sends
// the same ones again every frame. DmaMirror numbers the copies of RAM pages, so a reference with the same address,
// length and version is the same bytes: the VIF1 stage keeps such an image packet once, and from then on its address is
// what goes through the stages and the queues in its place, not its bytes. The decode thread keeps the word changes it
// worked out for the packet's pixels (gs_upload_patch.h) beside it, and the renderer applies them from there.
//
// The bytes never change after the packet is made. The patches are the decode thread's; the renderer reads one only
// through a recorded call made after it was finished. `uses` counts the places the packet's address stands in (ops,
// queues, recorded calls); the VIF1 stage deletes it only at 0.
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

struct GsKeptPacket
{
    std::unique_ptr<uint8_t[]> data;
    uint32_t size = 0;
    uint64_t usedChain = 0; // (the VIF1 stage's)

    struct Patch
    {
        // What the word changes depend on beside the bytes: the transfer's registers and how far it had got.
        uint64_t bitblt = 0, trxpos = 0, trxreg = 0, start = 0;
        uint32_t at = 0, bytes = 0; // the image data in the packet
        std::vector<uint32_t> words;
        uint64_t id = 0; // names these pixels at this place (never given twice; gs/pc/textures/named.cpp)
        bool operator==(const Patch &o) const
        {
            return bitblt == o.bitblt && trxpos == o.trxpos && trxreg == o.trxreg && start == o.start && at == o.at && bytes == o.bytes;
        }
    };
    static constexpr size_t kMaxPatches = 8u; // (a packet sent to more places than this is worked out each time)
    std::vector<std::unique_ptr<Patch>> patches;

    mutable std::atomic<uint32_t> uses{0};
    void hold() const { uses.fetch_add(1u, std::memory_order_relaxed); }
    void release() const { uses.fetch_sub(1u, std::memory_order_release); }
};

// The kept packet this thread is handing on or decoding now: a callee given bytes inside it may keep its address instead
// of copying them.
extern thread_local GsKeptPacket *t_gsKeptPacket;

struct GsKeptScope
{
    GsKeptPacket *before = t_gsKeptPacket;
    explicit GsKeptScope(GsKeptPacket *p) { t_gsKeptPacket = p; }
    ~GsKeptScope() { t_gsKeptPacket = before; }
    GsKeptScope(const GsKeptScope &) = delete;
    GsKeptScope &operator=(const GsKeptScope &) = delete;
};
