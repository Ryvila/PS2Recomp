// [legendia] Part of the PC renderer's state (renderer.h). The command buffer and the vertex buffer being written.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

inline constexpr VkDeviceSize kVertexBuffer = 4u << 20;

struct CommandState
{

    // ================================================================== Vulkan helpers
    // [legendia] The draws' vertices: in buffers of the renderer's own (4 MB, host-coherent), bound at offset 0, each
    // draw at its own first vertex. allocate_vertex_data per draw bound the vertex buffer again for every one of the
    // ~2 500 draws per frame; now once per buffer and render pass (Granite forgets the binding at a pass start, and
    // set_vertex_binding skips an unchanged one). A full buffer is let go: Granite destroys it once the frame's GPU
    // work is done. The same vertices and draws. PS2X_PC_NO_VERTEX_CHUNK=1: allocate_vertex_data per draw, as before.
    Vulkan::BufferHandle vtxBuf;

    uint8_t *vtxHost = nullptr;

    VkDeviceSize vtxUsed = 0, vtxSize = 0;

    Vulkan::QueryPoolHandle busyTs;
};
} // namespace ps2x::pc_renderer
