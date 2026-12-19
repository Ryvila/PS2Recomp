// Debugging: a watched pixel or draw printed as it changes (PS2X_PC_WATCH, PS2X_PC_PIXEL).
#include "../renderer.h"

namespace ps2x::pc_renderer
{

void Renderer::watchAfterDraw(const DrawKey &key, const DrawState &ds, const std::vector<PcVertex> &vv)
{
    const std::array<int, 3> &s_w = g_pcWatch;
    if (s_w[0] < 0 || key.color->fbp != static_cast<uint32_t>(s_w[0]))
        return;
    const int S = static_cast<int>(scale);
    const int gx = s_w[1] / S - key.dx, gy = s_w[2] / S - key.dy;
    if (gx < batchBox[0] - 1 || gx > batchBox[2] + 1 || gy < batchBox[1] - 1 || gy > batchBox[3] + 1)
        return;
    endPass("pass end: scissor/box");
    Vulkan::BufferCreateInfo info{};
    info.size = 16;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.domain = Vulkan::BufferDomain::CachedHost;
    WatchEntry e;
    e.buf = device.create_buffer(info);
    gpuFullBarrier();
    cmd->copy_image_to_buffer(*e.buf, *key.color->image, 0, {s_w[1], s_w[2], 0}, {1, 1, 1}, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
    gpuFullBarrier();
    char what[320];
    std::snprintf(what, sizeof(what),
                  "verts=%zu box %d,%d-%d,%d tex tbp=%d tbw=%d psm=%x texMode=%x/%x/%x/%x flags=%d alphaTest=%d/%d/%d/%d misc=%.0f/%.0f/%.0f/%.0f wmask=%x depth=%d test=%d/%d blend=%d dest=%d",
                  vv.size(), batchBox[0], batchBox[1], batchBox[2], batchBox[3], ds.push.tex0[0], ds.push.tex0[1], ds.push.tex0[2],
                  ds.push.texMode[0], ds.push.texMode[1], ds.push.texMode[2], ds.push.texMode[3], ds.texFlags, ds.push.alphaTest[0],
                  ds.push.alphaTest[1], ds.push.alphaTest[2], ds.push.alphaTest[3], ds.push.misc[0], ds.push.misc[1], ds.push.misc[2],
                  ds.push.misc[3], ds.writeMask, key.depth ? 1 : 0, ds.depthTest ? 1 : 0, static_cast<int>(ds.depthCompare), ds.blend ? 1 : 0,
                  ds.push.dest[0]);
    e.what = what;
    // The batch's triangles whose bounds hold the pixel centre (image coordinates), with their depths.
    const float cx = static_cast<float>(s_w[1]) + 0.5f, cy = static_cast<float>(s_w[2]) + 0.5f;
    for (size_t i = 0; i + 2 < vv.size(); i += 3)
    {
        const PcVertex &a = vv[i], &b = vv[i + 1], &c = vv[i + 2];
        if (cx < std::min({a.x, b.x, c.x}) || cx > std::max({a.x, b.x, c.x}) || cy < std::min({a.y, b.y, c.y}) || cy > std::max({a.y, b.y, c.y}))
            continue;
        char t[200];
        std::snprintf(t, sizeof(t), " | tri (%.3f,%.3f,%.8f) (%.3f,%.3f,%.8f) (%.3f,%.3f,%.8f)", a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
        e.what += t;
    }
    watchLog.push_back(std::move(e));
}

void Renderer::watchPrint()
{
    if (watchLog.empty())
        return;
    device.wait_idle();
    uint32_t last = 0xFFFFFFFFu;
    for (auto &e : watchLog)
    {
        uint32_t v = 0;
        std::memcpy(&v, device.map_host_buffer(*e.buf, Vulkan::MEMORY_ACCESS_READ_BIT), 4);
        device.unmap_host_buffer(*e.buf, Vulkan::MEMORY_ACCESS_READ_BIT);
        if (v != last || std::getenv("PS2X_PC_WATCH_ALL"))
            std::fprintf(stdout, "[pcwatch] %08x after %s\n", v, e.what.c_str());
        last = v;
    }
    watchLog.clear();
}
} // namespace ps2x::pc_renderer
