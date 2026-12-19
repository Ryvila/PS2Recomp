#version 450
#extension GL_GOOGLE_include_directive : require
// [legendia] PC renderer: a target's pages filled from the GPU VRAM by a draw into the target itself (gs/pc/
// loadPages): each image pixel takes the value of the GS pixel it lies in, as pc_vram.comp mode 6 computed it into a
// staging buffer for a copy before. As a draw the target keeps its compression (a buffer-to-image copy into a depth
// image cost the whole frame its depth compression on the RX 7900 XTX), and there is no compute pass, staging buffer
// or barrier pair around it.
//   colour: RGBA8 (CT16 expanded, CT24 with alpha 0); depth: gl_FragDepth = value / scale (the stencil is untouched).
// The pages to fill are a mask (one draw over their rows; the others are discarded).

layout(set = 0, binding = 2, std430) readonly buffer Vram { uint vram[]; };
layout(set = 0, binding = 8, std430) readonly buffer PageTable { uint pt[]; }; // [legendia] logical -> physical page
layout(set = 0, binding = 4, std430) readonly buffer Swizzle { uint swz[]; };

#include "gs_addr.h"

layout(location = 0) out vec4 outColor;

layout(push_constant, std430) uniform Push
{
    ivec4 a;       // psm, base (blocks), buffer width (64 pixels), scale S | depth << 8
    ivec4 b;       // x: the depth scale (float bits)
    uvec4 mask[4]; // the pages (512 bits)
} pc;

void main()
{
    uint psm = uint(pc.a.x), bp = uint(pc.a.y), bw = uint(max(pc.a.z, 1));
    uint S = uint(max(pc.a.w & 255, 1));
    bool depth = (pc.a.w & 256) != 0;
    uvec2 h = uvec2(gl_FragCoord.xy);
    uint x = h.x / S, y = h.y / S;
    uint ph = (psm == 0x02u || psm == 0x0Au || psm == 0x32u || psm == 0x3Au) ? 64u : 32u;
    uint page = (bp / 32u + (y / ph) * bw + x / 64u) & 511u;
    if ((pc.mask[page >> 7][(page >> 5) & 3u] & (1u << (page & 31u))) == 0u)
        discard;
    uint v = gsReadPixel(psm, bp, bw, x, y);
    if (depth)
    {
        gl_FragDepth = float(v) / intBitsToFloat(pc.b.x);
        outColor = vec4(0.0);
        return;
    }
    if (psm == 0x02u || psm == 0x0Au)
        v = ((v & 0x1Fu) << 3) | (((v >> 5) & 0x1Fu) << 11) | (((v >> 10) & 0x1Fu) << 19) | ((v & 0x8000u) != 0u ? 0x80000000u : 0u);
    else if (psm == 0x01u)
        v &= 0x00FFFFFFu;
    outColor = vec4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0;
}
