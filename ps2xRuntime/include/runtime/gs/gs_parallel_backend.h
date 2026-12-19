#pragma once

// [legendia] docs/plan.md phase 1b: the GS on the GPU. paraLLEl-GS (Vulkan compute, LGPLv3+, tools/parallel-gs) renders from
// the GS input stream itself: the frontend passes every GIF packet and, at each vblank, the privileged registers
// (GSRasterBackend::RawPacket / RawVSync). A worker thread owns the Vulkan device and the paraLLEl-GS instance; the
// scanout image of every vblank is read back for presentation. Selected with PS2X_GS_RENDERER=parallel.

#include "runtime/gs/gs_backend.h"

#include <memory>

class GSParallelBackend final : public GSRasterBackend
{
public:
    GSParallelBackend();
    ~GSParallelBackend() override;

    // Before Start: the host window (an SDL_Window) to present every scanout to through a Vulkan swapchain (docs/plan.md 1c).
    // Without one nothing is presented; Present() then returns CPU copies of the scanout.
    void SetPresentWindow(void *sdlWindow);
    // Starts the worker and creates the Vulkan device; false (with a message) when that fails.
    bool Start();

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &) override {}
    void LoadClut(const GSTex0Reg &, const GSTexClutReg &) override {}
    void BeginTransfer(const GSTransferCommand &) override {}
    void UploadImage(const uint8_t *, uint32_t) override {}
    void Flush() override {}
    void TextureFlush() override {}
    void Sync(GSSyncReason) override {}
    PresentationFrame Present(const GSPresentationRequest &request) override;

    bool ClearFramebuffer(const GSContext &, uint32_t) override { return false; }
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override { return {}; }

    bool WantsRawStream() const override { return true; }
    void RawPacket(const uint8_t *data, uint32_t sizeBytes) override;
    void ModelPacket(const uint8_t *data, uint32_t sizeBytes) override; // [legendia] the GPU model path
    void RawVSync(const uint64_t *privRegs1024, uint8_t field) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
