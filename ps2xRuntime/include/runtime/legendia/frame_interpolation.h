#pragma once
// [legendia] Frame interpolation (legendia.ini [graphics] fps = 60, PS2X_INTERP=1).
//
// The game runs its logic and rendering at 30 Hz. Every model's transform (camera x world, or camera x bone) is
// written by the EE into the VIF1 packet as a block of 7 qwords (VU1 0x1F4: rows 0-3 local -> screen, rows 4-6 the
// light rotation). Game hooks at those writes record each block per object and frame; with the previous frame's block
// of the same object they register an in-between block for the packet address.
//
// A shadow pipeline renders the in-between picture: the DMA builds a second copy of the VIF1 chain with those blocks
// replaced, the VIF1 unpacks it into a second VU1 data memory, a second VU1 runs every program on it, and its XGKICK
// output goes to a second paraLLEl-GS. Everything else (PATH2, PATH3, register writes) reaches both GSs. The EE never
// sees the shadow: no interrupts, no GS events, no VPU_STAT. At the first vblank after a chain with in-between
// blocks the shadow GS is shown, at the next one the real picture.
#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace legendia_interp
{
    bool enabled();

    // Where a GS packet goes (thread-local, set around the code that submits it).
    enum class Target : uint8_t
    {
        Both = 0,
        Main = 1,
        Shadow = 2,
    };
    Target &target();
    struct ScopedTarget
    {
        explicit ScopedTarget(Target t) : saved(target()) { target() = t; }
        ~ScopedTarget() { target() = saved; }
        Target saved;
    };

    // Game hooks (EE thread): a 7-qword transform block was written at packetAddr for the object or bone `key`
    // (vblank: the guest vblank count, to tell 30 Hz frames from faster ones).
    void onBlock(uint32_t site, uint32_t key, uint32_t packetAddr, const uint8_t *rdram, uint64_t vblank);

    // DMA (EE thread): a VIF1 source chain starts.
    void onVif1ChainStart();
    // The in-between qword for the EE address (16-byte aligned) if one is registered for the data now in RAM.
    bool patchFor(uint32_t address, const uint8_t *ramQword, uint8_t out[16]);
    // One bit per RAM qword (bit q of word q / 64): set where patchFor may find a patch, clear where it never does. The
    // DMA scans it 64 qwords per word and calls patchFor only for the set bits (EE thread, as patchFor).
    const uint64_t *patchBits();
    // A chain that carried in-between data was queued; its id (EE thread).
    uint64_t noteShadowChain();

    // Feed thread: the VIF1 data of shadow chain `id` has been processed (VU1 runs and GS packets queued).
    void shadowChainDone(uint64_t id);
    // Feed thread: the real pipeline has processed chain `id`.
    void mainChainDone(uint64_t id);
    // Vsync (EE thread): show the shadow GS at this vblank?
    bool takeShowShadow();
}
