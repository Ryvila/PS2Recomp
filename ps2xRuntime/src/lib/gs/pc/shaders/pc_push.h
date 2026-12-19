// [legendia] Push constants of the PC renderer's draw program (both stages; mirrored by PcPush in gs/pc/common.h).
// [legendia] PS2X_REC (draw records, gs/pc/draw/batch.cpp): the same block is a record in a buffer, one per state of
// the batch; each primitive names its record (pc_draw.vert inRec) and the fragment shader reads it into `pc`. The
// push constants then only give the vertex shader the target's size.
#ifdef PS2X_REC
struct PcRec
#else
layout(push_constant, std430) uniform Push
#endif
{
    ivec4 texMode;      // wms, wmt, flags (1 TME, 2 FST, 4 linear, 8 fog, 16 sample the target image uTex,
                        // 32 native effect: fxEval, 64 swap the page quadrants (Z vs colour layout),
                        // 128/256 uTex is a Z24/Z32 depth image (raw values), 512 the target from its copy,
                        // 1024/2048 a triangle at scale > 1 rasterized with / without the cover shift: attributes
                        // only inside it, 4096 the CLUT from a target copy in uDest at tex0.w = x | y << 16,
                        // 8192 texels from the texture cache, 16384 uTex is a texture pack's replacement image,
                        // 32768 with 4096: the CLUT position per primitive in the vertices' fog,
                        // 524288 with 16: rows from tex0.w >> 16 on are read from the VRAM), tfx
    ivec4 texRegion;    // CLAMP minu, maxu, minv, maxv
    ivec4 alphaTest;    // atst, aref, pass (0 keep passing pixels, 1 keep failing ones, 2 no test), tcc
    ivec4 tex0;         // TBP0 (blocks), TBW, PSM, GPU CLUT slot + 1 (0: the palette uniform)
    ivec4 texInfo;      // texture width, height (texels), TEXA (ta0 | ta1 << 8 | aem << 16), FOGCOL (r | g << 8 | b << 16)
    vec4 misc;          // x: FIX / 128 (blend C = FIX; a cut-out, texMode.z 1048576: its drawn texels' lowest alpha / 128), y: FBA (alpha | 0x80), z: C = As (0), FIX (1), Ad (2),
                        // w: colour pass output mode
    ivec4 dest;         // x: DATE from the copy of the target (0 off, 1 pass when Ad < 0x80 (DATM 0), 2 pass when
                        // Ad >= 0x80; DATE is otherwise a stencil test), 3/4: a stencil pass (only the pixels written
                        // with alpha >= 0x80 / < 0x80, no colour); y, z: the copy's
                        // offset from the target (pixels); w: blend in the shader (misc.w 5):
                        // A | B << 2 | D << 4
    vec2 invTargetSize; // 2 / (width, height) of the target in pixels
    ivec2 texOffset;    // texMode.z & 16: added to the wrapped texel coordinates (one page of a target image)
}
#ifdef PS2X_REC
;
layout(push_constant, std430) uniform PushT
{
    layout(offset = 112) vec2 invTargetSize;
    layout(offset = 120) ivec2 recDraw; // x: 1 in the second draw of a run blending with Ad (pc_draw.frag mode 6 -> 7)
} pcT;
#else
pc;
#endif
