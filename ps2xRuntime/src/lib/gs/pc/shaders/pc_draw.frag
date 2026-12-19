#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_fragment_shader_barycentric : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
// [legendia] PC renderer (docs/plan.md phase 4, gs/pc/): the GS pixel pipeline up to blending, in the GS's own
// integer steps on 0..255 values.
// - Texture: texels are read from the GS VRAM in its own layout (a storage buffer kept in step with the host's copy):
//   the GS's page/block/column swizzle through address tables from GSMem (binding 4, gs_addr.h), then the CLUT (binding 6, the
//   palette of this draw) or TEXA for 24/16-bit texels; raw GS values (alpha 0x80 = 1.0). A texture that is a render
//   target in the same format is sampled from the target image (texMode.z & 16). Addressing follows CLAMP (repeat,
//   clamp, region clamp, region repeat) per texel; bilinear filtering fetches the four texels after the CLUT and weights
//   them here, so the wrap modes apply to each of them.
// - TFX (modulate, decal, highlight, highlight2) with TCC, then fog, then the alpha test.
// - Output: colour (stored as raw bytes / 255). A blended draw runs as a colour pass and an alpha pass
//   (gs/pc/). In the colour pass misc.w selects what the shader outputs for the host's Vulkan blend factors,
//   with C = As / 128 or FIX / 128 (which exceeds 1.0 above 0x80, while Vulkan clamps blend factors to [0, 1]):
//     1: Cs, alpha min(C, 1);  2: Cs * C (pre-multiplied, clamped as the GS clamps), alpha min(C, 1);
//     3: Cs * (1 - C) (clamped at 0);  4: max(C - 1, 0) in every channel (the second pass of Cd * C: dst += dst * that).
//   The alpha pass (misc.w = 0) writes only the alpha channel, As (the GS never blends alpha).
// - The alpha test's fail modes that keep part of a pixel run as a second pass with the test inverted (alphaTest.z).

layout(location = 0) noperspective in vec4 vColor;
layout(location = 1) noperspective in vec3 vSTQ;
layout(location = 2) noperspective in float vFog;
#ifdef PS2X_PAIR
// [legendia] A multitexture pair in one draw (gs/pc/, pairs; pc_draw_pair.vert): the second pass (the
// lightmap) is sampled and blended here over the first pass' colour, as the GS blends it over the pixel the first pass
// just wrote (Cd). Its texture is in the texture cache, its CLUT in the CLUT buffer; it writes RGB only.
layout(location = 3) noperspective in vec4 vColorA;
layout(location = 4) noperspective in vec3 vSTQA;
#ifdef PS2X_REC
// (Draw records: a pair per record, or none: aTex.w bit 1. pc/draw/batch.cpp.)
struct PairRec
{
    ivec4 aTexMode;
    ivec4 aRegion;
    ivec4 aTex;
    ivec4 aSize;
    ivec4 aBlend;
};
layout(set = 0, binding = 12, std430) readonly buffer PairRecs { PairRec prs[]; };
ivec4 aTexMode, aRegion, aTex, aSize, aBlend;
#else
layout(set = 0, binding = 10, std140) uniform PairA
{
    ivec4 aTexMode; // xy: CLAMP per axis, z: 2 FST, 4 bilinear, w: TFX
    ivec4 aRegion;  // as texRegion
    ivec4 aTex;     // x: tex0.w (CLUT slot + 1, CSA << 16), y: texInfo.z (TEXA, CT16 CLUT), z: the entry (texOffset.x; its
                    // linear image's slot with aTexMode.z 16384), w: TCC
    ivec4 aSize;    // xy: the texture's size, z: ATST (-1 no test), w: AREF
    ivec4 aBlend;   // x: A | B << 2 | D << 4, y: C (-1 As, -2 the first pass' alpha, else FIX), z: 1 a texture pack image (aTex.z its slot), w: its
                    // alpha limit (below 0: none)
};
#endif
#endif

#ifdef PS2X_REC
// [legendia] Draw records: the blend per primitive. The pipeline blends outColor + target * outFactor (two-source
// blending), so one draw call holds opaque primitives (factor 0), the additive blends (the factor the fixed blend
// state would have used) and any whole-byte colour mask (a masked channel: 0 + target * 1).
layout(location = 0, index = 0) out vec4 outColor;
layout(location = 0, index = 1) out vec4 outFactor;
#ifdef PS2X_PAIR
layout(location = 5) flat in uint vRec;
#else
layout(location = 3) flat in uint vRec;
#endif
#elif defined(PS2X_DUAL)
// [legendia] A blended draw that writes the alpha too, in one pass: the GS blends only the colour and writes As as it
// is, which one output cannot give (its alpha is the blend's factor). With two-source blending the factor has an output
// of its own; it was two passes over the same primitives, the second for the alpha alone.
layout(location = 0, index = 0) out vec4 outColor;
layout(location = 0, index = 1) out vec4 outFactor;
#else
layout(location = 0) out vec4 outColor;
#endif

layout(set = 1, binding = 0) uniform sampler2D uTex; // [legendia] a set of its own (gs/pc/core/pipelines.cpp drawProgram)
// [legendia] The linear images (gs/pc/textures/linear_images.cpp linBind, linLayout): a table the draw indexes by its slot (texOffset.y
// - 1, a pair's second pass aTex.z), the same for every pixel of the draw.
layout(set = 2, binding = 0) uniform texture2D uLin[];
layout(set = 1, binding = 3) uniform sampler uNearSampler;
// (Draw records: the slot differs between the primitives of one draw call.)
#ifdef PS2X_REC
// Marked as such at the combined sampler too: the sample instruction's operand needs it by the Vulkan rules, and glslang
// does not carry it over from the index.
#define LIN(s) uLin[nonuniformEXT(s)]
#define LINS(s, smp) nonuniformEXT(sampler2D(uLin[nonuniformEXT(s)], smp))
#else
#define LIN(s) uLin[s]
#define LINS(s, smp) sampler2D(uLin[s], smp)
#endif
layout(set = 1, binding = 2) uniform sampler uLinSampler;
layout(set = 0, binding = 1) uniform sampler2D uDest; // a copy of the target before the draw (native effects: other pixels)
// The target's own pixel as it is before this draw (DATE that cannot run as a stencil test, blend C = Ad, the blend in
// the shader): the colour attachment read as an input attachment in the same subpass (gs/pc/: the batch ends
// where primitives overlap, and a pixel barrier orders it after the earlier draws).
layout(input_attachment_index = 0, set = 0, binding = 7) uniform subpassInput uDestIn;
layout(set = 0, binding = 2, std430) readonly buffer Vram { uint vram[]; };      // the GS VRAM's page pool
layout(set = 0, binding = 8, std430) readonly buffer PageTable { uint pt[]; };   // [legendia] logical -> physical page
layout(set = 0, binding = 4, std430) readonly buffer Swizzle { uint swz[]; };    // page-local pixel addresses per layout
layout(set = 0, binding = 6, std430) readonly buffer GpuClut { uint gpal[]; };    // the CLUT buffer per load, 256 per slot
layout(set = 0, binding = 3, std430) readonly buffer TexCache { uint tc[]; };     // [legendia] the PC texture cache (readTexel)

#ifdef PS2X_WAR_DEBUG
layout(set = 0, binding = 9, std430) buffer WarDbg { uint wardbg[]; };
uint warDrawGen = 0u, warTexInfo = 0u;
// A physical page marked by an upload recorded after this draw: the draw reads it after that upload began writing.
// Marks: generation (20 bits), the writing mode (bits 20-23), bit 31 when the host wrote it. Counters: 4096 pool / GPU,
// 4097 pool / host, 4098 CLUT / GPU, 4099 CLUT / host; 4100 + mode for the GPU's.
#define WAR_CHECK(idx, ctr) if (warDrawGen != 0u) { uint g_ = wardbg[idx]; uint d_ = ((g_ & 0xFFFFFu) - warDrawGen) & 0xFFFFFu; if (g_ != 0u && d_ >= 1u && d_ < 0x80000u) { atomicAdd(wardbg[(ctr) + ((g_ >> 31) & 1u)], 1u); if ((g_ >> 31) == 0u) atomicAdd(wardbg[4100u + ((g_ >> 20) & 15u)], 1u); if (atomicCompSwap(wardbg[4120], 0u, 1u) == 0u) { wardbg[4121] = warDrawGen; wardbg[4122] = g_; wardbg[4123] = (idx); wardbg[4124] = uint(gl_FragCoord.x) | (uint(gl_FragCoord.y) << 16); wardbg[4125] = warTexInfo; } } }
#define WAR_READ_HOOK(slot) WAR_CHECK(slot, 4096u)
#endif
#include "gs_addr.h"

#include "pc_push.h"
#ifdef PS2X_REC
layout(set = 0, binding = 11, std430) readonly buffer Recs { PcRec recs[]; };
PcRec pc;
#endif

// [legendia] Draw variants (gs/pc/ drawSpec): SPEC 0 is the full shader, every path chosen per draw from
// the push constants. A draw's variant (bit 0 set) states which paths it takes, so the compiler leaves the others out:
// one shader for every case needs registers for the heaviest path, which lowers how many fragments the GPU runs at once
// for every draw. The same push constants give the same pixels in either. Bits 1-3, the texture: 0 none, 1 texture
// cache (raw values; CLUT from the CLUT buffer), 2 the GS layout read from a target image (texMode.z 262144), 3 the GS layout (CLUT from the CLUT
// buffer), 4 a target image, 5 a replacement image, 6 native effect (fxEval), 7 any (the CLUT from a target copy or
// the VRAM...). 16 bilinear, 32 the scaled triangle's attributes kept inside it, 64 DATE or a stencil pass (dest.x),
// 128 the target's pixel read for the blend (C = Ad, the blend in the shader), 256 fog, 512 the alpha test.
layout(constant_id = 0) const uint SPEC = 0u;
const bool SP = (SPEC & 1u) != 0u;
const uint SP_TK = (SPEC >> 1u) & 7u;
const bool SP_BIL = (SPEC & 16u) != 0u;
const bool SP_ATTR = (SPEC & 32u) != 0u;
const bool SP_DEST = (SPEC & 64u) != 0u;
const bool SP_DREAD = (SPEC & 128u) != 0u;
const bool SP_FOG = (SPEC & 256u) != 0u;
const bool SP_ATEST = (SPEC & 512u) != 0u;
// 1024: the shader runs once per 2 x 2 pixels (the pipeline's shading rate; coverage and depth stay per pixel), for
// large soft layers over each other: smoke, mist (pc/draw/batch.cpp coarseBatch). gl_FragCoord is the block's middle.
const bool SP_COARSE = (SPEC & 1024u) != 0u;
// 4096 (whatever bit 0 says): linear and replacement images have smaller levels (gs/pc/common.h texFilter) and are sampled by
// how small the texture is at the pixel. Without it level 0 alone, with the same rounding as ever.
const bool TEX_LEVELS = (SPEC & 4096u) != 0u;
// 8192 (as 4096): soft smoke (gs/pc/common.h softSmoke): draws with texMode.z 2097152 fade towards the surface behind them.
const bool SOFT_SMOKE = (SPEC & 8192u) != 0u;
#ifndef COARSE_STEP
#define COARSE_STEP 0.5 // (the derivatives are from block to block: two pixels)
#endif
const float SP_DD = SP && SP_COARSE ? COARSE_STEP : 1.0;

// The target's own pixel before the draw: the input attachment, or (texMode.z & 512) the copy of the target (blending
// with C = Ad, gs/pc/).
vec4 destPixel()
{
    if ((pc.texMode.z & 512) != 0)
        return texelFetch(uDest, ivec2(gl_FragCoord.xy), 0);
    return subpassLoad(uDestIn);
}

int wrapCoord(int c, int size, int mode, int lo, int hi)
{
    if (mode == 0) // REPEAT
        return c & (size - 1);
    if (mode == 1) // CLAMP
        return clamp(c, 0, size - 1);
    if (mode == 2) // REGION_CLAMP
        return clamp(c, lo, hi);
    return (c & lo) | hi; // REGION_REPEAT: (c & MINU) | MAXU
}

vec4 unpackRgba(uint v)
{
    return vec4(float(v & 0xFFu), float((v >> 8) & 0xFFu), float((v >> 16) & 0xFFu), float(v >> 24));
}

// One texel of TEX0 at (x, y): the raw value at its GS address (gs_addr.h), then RGBA through the CLUT (the GPU
// CLUT slot tex0.w & 0xFFFF minus 1, entries from tex0.w >> 16 (CSA)) or TEXA.
vec4 expand16T(uint v, uint texa)
{
    float ta0 = float(texa & 0xFFu), ta1 = float((texa >> 8) & 0xFFu);
    bool aem = (texa & 0x10000u) != 0u;
    vec3 rgb = vec3(float((v & 31u) << 3), float(((v >> 5) & 31u) << 3), float(((v >> 10) & 31u) << 3));
    bool stp = (v & 0x8000u) != 0u;
    float a = stp ? ta1 : ((aem && (v & 0x7FFFu) == 0u) ? 0.0 : ta0);
    return vec4(rgb, a);
}
vec4 expand16(uint v)
{
    return expand16T(v, uint(pc.texInfo.z));
}

// [legendia] texMode.z 262144 (gs/pc/textures/bind_texture.cpp, "rtt mapped"): the texture's memory is a PSMCT32
// colour target's, so the word at a GS address is that target's pixel: the page relative to the target's FBP
// (texOffset.x) and FBW (texOffset.y), the word inside the page through PSMCT32's layout the other way (swz at
// 45056). The first sub-pixel of each pixel of a scaled image, as the write-back reads it (pc_vram.comp mode 1).
// The texture may have any format and buffer width: the game reads its colour buffers as 8-bit indices, as Z32
// (blocks in another order) and in other widths, and each such read went back to the VRAM and was decoded again.
bool texMapped()
{
    return SP ? (SP_TK == 2u || (SP_TK == 7u && (pc.texMode.z & 262144) != 0)) : (pc.texMode.z & 262144) != 0;
}
uint mapRead(uint bitAddr, uint vbits)
{
    uint wi = bitAddr >> 5;
    uint rel = ((wi >> 11) - uint(pc.texOffset.x)) & 511u;
    uint fbw = uint(pc.texOffset.y);
    uint row = rel / fbw;
    uint inv = swz[45056u + (wi & 2047u)];
    ivec2 p = ivec2(int((rel - row * fbw) * 64u + (inv & 63u)), int(row * 32u + (inv >> 6)));
    // (A texel the GS does not read, the margin of a scaled image's sampling points, may lie outside the target.)
    int S = max(pc.texMode.w >> 8, 1);
    p = min(p, textureSize(uTex, 0) / S - 1);
    uvec4 c = uvec4(round(texelFetch(uTex, p * S, 0) * 255.0));
    uint word = c.r | (c.g << 8) | (c.b << 16) | (c.a << 24);
    if (vbits == 32u)
        return word;
    return (word >> (bitAddr & 31u)) & ((1u << vbits) - 1u);
}

vec4 readTexel(uint x, uint y)
{
    uint v = 0u, vbits = 0u;
    if (SP ? SP_TK == 1u : (pc.texMode.z & 8192) != 0)
    {
        // [legendia] The PC texture cache (gs/pc/, pc_vram.comp mode 10): the raw values in row order, one
        // load instead of the GS addressing. The header's words are the same for every invocation (scalar loads).
        // texMode.z 8192: the entry at texOffset.x holds every texel the draw's wrap mode can reach (gs/pc/
        // tcUse; a test per texel and a way back to the GS layout made the shader heavier for every draw).
        uint e = uint(pc.texOffset.x);
        uint h0 = tc[e], h1 = tc[e + 1u];
        vbits = tc[e + 2u];
        uint sb = vbits == 24u ? 32u : vbits;
        uint bit = ((y - (h0 >> 16)) * (h1 & 0xFFFFu) + (x - (h0 & 0xFFFFu))) * sb;
        uint word = tc[e + 3u + (bit >> 5)];
        v = sb == 32u ? word : (word >> (bit & 31u)) & ((1u << sb) - 1u);
    }
    else
    {
        uint bitAddr;
        gsLocate(uint(pc.tex0.z), uint(pc.tex0.x), uint(pc.tex0.y), x, y, bitAddr, vbits);
        if (texMapped())
            v = mapRead(bitAddr, vbits);
        else
            v = gsRead(bitAddr, vbits);
    }
    if (vbits == 8u || vbits == 4u)
    {
        uint e;
        if ((!SP || SP_TK == 7u) && (pc.texMode.z & 4096) != 0)
        {
            // [legendia] The CLUT from a copy of a CT32 target (gs/pc/vram/clut_snapshot.cpp clutFromTarget): the CSM1 16x16 load at
            // tex0.w's x | y << 16 (target pixels) in uDest, the first sub-pixel of each pixel as the write-back reads it.
            uint j = (v & 0xE7u) | ((v & 0x08u) << 1) | ((v & 0x10u) >> 1);
            int S = max(pc.texMode.w >> 8, 1);
            // 32768: the position is the primitive's, (x >> 3) | (y >> 3) << 8 in its vertices' fog (one draw call for
            // the loads of a run: the field's palette effect). vFog itself: gFog moves with the sampling point.
            uint pos = (pc.texMode.z & 32768) != 0 ? (uint(round(vFog)) & 0xFFu) << 3 | (uint(round(vFog)) >> 8) << 19 : uint(pc.tex0.w);
            ivec2 cp = ivec2(int(pos & 0xFFFFu) + int(j & 15u), int(pos >> 16) + int(j >> 4)) * S;
            uvec4 c = uvec4(round(texelFetch(uDest, cp, 0) * 255.0));
            e = c.r | (c.g << 8) | (c.b << 16) | (c.a << 24);
        }
        else if ((!SP || SP_TK == 7u) && pc.tex0.w < 0)
        {
            // The CLUT straight from the VRAM (CSM1 at CBP): T4 entries in 8 x 2, T8 in 16 x 16 with bits 3 and 4 swapped.
            uint cbp = uint(pc.tex0.w) & 0x3FFFu, cpsm = (uint(pc.tex0.w) >> 14) & 0x3Fu;
            // [legendia] Through the page table version the load was queued under (bits 20-30): transfers since may
            // have given the CLUT's pages new physical pages.
            uint drawBase = ptBase;
            ptBase = ((uint(pc.tex0.w) >> 20) & 0x7FFu) * 512u;
            uint x, y;
            if (vbits == 4u) { x = v & 7u; y = v >> 3; }
            else
            {
                uint j = (v & 0xE7u) | ((v & 0x08u) << 1) | ((v & 0x10u) >> 1);
                x = j & 15u;
                y = j >> 4;
            }
            e = gsReadPixel(cpsm, cbp, 1u, x, y);
            ptBase = drawBase;
        }
        else
        {
            uint slot = uint(pc.tex0.w) & 0xFFFFu;
#ifdef PS2X_WAR_DEBUG
            WAR_CHECK(4200u + (slot == 0u ? 0u : slot - 1u), 4098u);
#endif
            e = gpal[(slot == 0u ? 0u : slot - 1u) * 256u + ((v + (uint(pc.tex0.w) >> 16)) & 255u)];
        }
        if ((uint(pc.texInfo.z) & 0x20000u) != 0u) // a CT16 CLUT
            return expand16(e);
        return unpackRgba(e);
    }
    if (vbits == 16u)
        return expand16(v);
    if (vbits == 24u)
    {
        uint texa = uint(pc.texInfo.z);
        vec4 c = unpackRgba(v);
        c.a = ((texa & 0x10000u) != 0u && (v & 0xFFFFFFu) == 0u) ? 0.0 : float(texa & 0xFFu);
        return c;
    }
    return unpackRgba(v);
}

// Native screen effects (gs/pc/, FxGpu): the game's page-by-page palette tricks as one per-pixel program.
layout(set = 0, binding = 5, std430) readonly buffer Fx
{
    ivec4 fxHead;     // steps (bit 8: fxBufferMax is the value written, bit 9: GS pixels, bit 10: the wobble), source kind (0 colour image, 1 depth image,
                      // 2 copy of the target, 3 VRAM), swap, output
    ivec4 fxOff;      // xy: the destination buffer's offset in its target, zw: the source buffer's in its image
    ivec4 fxSrc;      // VRAM source: TBP, TBW, table base; w: depth scale (float bits)
    ivec4 fxStep[8];  // op (1 LUT source byte, 2 LUT register byte, 3 add), dst | src << 4 | byte << 8 | pal << 12, keep mask
    ivec4 fxPalBase;  // the four CLUTs' block addresses (CT32, CSM1, 16x16, read from the VRAM); fxBufferMax: x, y
                      // the buffer's page columns and rows
    uint fxTab[];     // fxHead.x bit 11: the four CLUTs' entries by index (4 x 256), read instead of the VRAM
};

uint fxLut(uint pal, uint i)
{
    if ((fxHead.x & 2048) != 0)
        return fxTab[pal * 256u + (i & 255u)];
    uint j = (i & 0xE7u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
    return gsReadPixel(0u, uint(fxPalBase[pal]), 1u, j & 15u, j >> 4);
}

uint packRgba(vec4 c)
{
    uvec4 u = uvec4(round(c * 255.0));
    return u.r | (u.g << 8) | (u.b << 16) | (u.a << 24);
}

// The source buffer's 32-bit value at buffer pixel p (sub: the position inside its S x S image pixels).
uint fxRaw(ivec2 p, ivec2 sub)
{
    int kind = fxHead.y;
    int S = max(pc.texMode.w >> 8, 1);
    if (kind == 0)
        return packRgba(texelFetch(uTex, (p + fxOff.zw) * S + sub, 0));
    if (kind == 1)
        return uint(round(float(texelFetch(uTex, (p + fxOff.zw) * S + sub, 0).r) * intBitsToFloat(fxSrc.w)));
    if (kind == 2)
        return packRgba(texelFetch(uDest, (p + fxOff.xy) * S + sub, 0));
    uint x = uint(p.x), y = uint(p.y), bp = uint(fxSrc.x), bw = uint(fxSrc.y);
    return gsReadPixel(fxSrc.z != 0 ? 0x30u : 0x00u, bp, bw, x, y);
}

// [legendia] The game's "maximum" of a buffer (FUN_0014fad0; gs/pc/fx/native_fx.cpp runBufferMax): what its folds
// leave in the pixel the game reads. Every page of the buffer is drawn over one page as a maximum, read as PSMZ32,
// and that page folded onto itself, still read as PSMZ32: the quadrants are swapped in every read, so the pixel ends
// as the maximum over all pages of ten positions inside the page, and of the difference of two more (the first fold
// reads the rows it writes: Cd - Cs, then Cd + Cs of that, is |a - b|). The GS pixels: each one's first sub-pixel.
uint fxBufferMax()
{
    const ivec2 pos[10] = ivec2[10](ivec2(0, 1), ivec2(0, 2), ivec2(0, 4), ivec2(0, 8), ivec2(1, 0), ivec2(2, 0), ivec2(4, 0),
                                    ivec2(8, 0), ivec2(16, 0), ivec2(32, 0));
    ivec3 m = ivec3(0), a = ivec3(0), b = ivec3(0);
    // (Bounded by the largest buffer there is, 512x448: a wrong value must not keep the graphics card in the loop.)
    int cols = clamp(fxPalBase.x, 0, 8), rows = clamp(fxPalBase.y, 0, 14);
    for (int ky = 0; ky < rows; ++ky)
        for (int kx = 0; kx < cols; ++kx)
        {
            ivec2 page = ivec2(kx * 64, ky * 32);
            for (int i = 0; i < 10; ++i)
            {
                uint v = fxRaw(page + pos[i], ivec2(0));
                m = max(m, ivec3(int(v & 255u), int((v >> 8) & 255u), int((v >> 16) & 255u)));
            }
            uint va = fxRaw(page + ivec2(32, 16), ivec2(0)), vb = fxRaw(page + ivec2(0, 16), ivec2(0));
            a = max(a, ivec3(int(va & 255u), int((va >> 8) & 255u), int((va >> 16) & 255u)));
            b = max(b, ivec3(int(vb & 255u), int((vb >> 8) & 255u), int((vb >> 16) & 255u)));
        }
    m = max(m, abs(a - b));
    return uint(m.r) | (uint(m.g) << 8) | (uint(m.b) << 16);
}

vec3 gSTQ; // (the texture coordinates of this pixel, set in main)
// The wobble's texel at place q of a 16 x 16 tile: the table's byte there is a palette index, and the palette was the
// tile itself (its GS pixels): entry i stood at (j & 15, j >> 4) of it, j the index with bits 3 and 4 swapped.
vec4 fxWobble(ivec2 tile, ivec2 q)
{
    uint i = gsReadPixel(0x13u, uint(fxPalBase.x), 1u, uint(q.x), uint(q.y));
    uint j = (i & 0xE7u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
    return unpackRgba(fxRaw(tile + ivec2(int(j & 15u), int(j >> 4)), ivec2(0)));
}

vec4 fxEval()
{
    if ((fxHead.x & 256) != 0)
        return unpackRgba(fxBufferMax());
    int S = max(pc.texMode.w >> 8, 1);
    ivec2 hp = ivec2(gl_FragCoord.xy);
    ivec2 gp = hp / S;
    ivec2 sub = hp - gp * S;
    ivec2 p = gp - fxOff.xy;
    if (fxHead.z != 0) // the source is read in the other layout (Z vs colour): the page's quadrants are swapped
        p = (p & ~ivec2(63, 31)) | ((p + ivec2(32, 16)) & ivec2(63, 31));
    if ((fxHead.x & 512) != 0) // every sub-pixel takes the GS pixel's value (its first sub-pixel)
        sub = ivec2(0);
    if ((fxHead.x & 1024) != 0)
    {
        // The wobble (runWobble). The game's sprite is bilinear and steps from texel centre to texel centre (the
        // pass's sprite carries the same coordinates), so a GS pixel takes one texel; the sub-pixels of a larger image
        // lie between it and its neighbours (clamped at the tile's edge), with sampleTexture's weights.
        ivec2 tile = p & ~ivec2(15);
        vec2 l = floor((gSTQ.xy - vec2(tile) - 0.5) * 16.0 + 0.03125) / 16.0;
        ivec2 i0 = ivec2(floor(l));
        vec2 f = fract(l);
        ivec2 a = clamp(i0, ivec2(0), ivec2(15)), b = clamp(i0 + 1, ivec2(0), ivec2(15));
        vec4 t00 = fxWobble(tile, a), t10 = fxWobble(tile, ivec2(b.x, a.y));
        vec4 t01 = fxWobble(tile, ivec2(a.x, b.y)), t11 = fxWobble(tile, b);
        return floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y));
    }
    uint raw = fxHead.y >= 0 ? fxRaw(p, sub) : 0u;
    uint W[4] = uint[4](0u, 0u, 0u, 0u);
    for (int i = 0; i < min(fxHead.x & 255, 8); ++i)
    {
        ivec4 s = fxStep[i];
        int d = s.y & 15, r = (s.y >> 4) & 15;
        uint sh = 8u * uint((s.y >> 8) & 15), pal = uint((s.y >> 12) & 15);
        uint v;
        if (s.x == 1)
            v = fxLut(pal, (raw >> sh) & 255u);
        else if (s.x == 2)
            v = fxLut(pal, (W[r] >> sh) & 255u);
        else
        {
            // Cs + Cd (ALPHA with FIX 0x80), clamped; the alpha written is As.
            v = W[r] & 0xFF000000u;
            for (uint c = 0u; c < 24u; c += 8u)
                v |= min(((W[d] >> c) & 255u) + ((W[r] >> c) & 255u), 255u) << c;
        }
        uint keep = uint(s.z);
        W[d] = (W[d] & keep) | (v & ~keep);
    }
    return unpackRgba(W[fxHead.w]);
}

// The image scale (docs/plan.md R5): target images hold S x S pixels per GS pixel (texMode.w bits 8..15).
int imageScale()
{
    return max(pc.texMode.w >> 8, 1);
}

// A texel of a target image: the GS texel w (wrapped) of the texture's page at texOffset, its quadrants swapped when
// the layouts differ (Z vs colour), sub the position inside its S x S pixels; a depth image gives its raw values;
// 24-bit formats take their alpha from TEXA.
vec4 targetTexel(ivec2 w, ivec2 sub)
{
    // [legendia] texMode.z 524288 (kTexRowsFlag): a row past the target's last one (tex0.w >> 16) is the memory
    // after the buffer, not part of the image: from the VRAM (its pages' GPU writes went back when the draw was set up).
    // With bit 30 of tex0.w: the GS itself reads no such row (bindTexture), and the sub-pixels that would take the
    // target's last row.
    if ((pc.texMode.z & 524288) != 0 && w.y >= int((uint(pc.tex0.w) >> 16) & 0x3FFFu))
    {
        if ((pc.tex0.w & 0x40000000) == 0)
            return readTexel(uint(w.x) & 2047u, uint(w.y) & 2047u);
        w.y = int((uint(pc.tex0.w) >> 16) & 0x3FFFu) - 1;
        sub.y = imageScale() - 1;
    }
    ivec2 c = w;
    if ((pc.texMode.z & 64) != 0)
        c = (c & ~ivec2(63, 31)) | ((c + ivec2(32, 16)) & ivec2(63, 31));
    ivec2 h = (c + pc.texOffset) * imageScale() + sub;
    uint psm = uint(pc.tex0.z);
    vec4 t;
    if ((pc.texMode.z & 384) != 0)
    {
        float d = texelFetch(uTex, h, 0).r;
        uint raw;
        if ((pc.texMode.z & 256) != 0)
            raw = d >= 1.0 ? 0xFFFFFFFFu : uint(min(floor(d * 4294967296.0 + 0.5), 4294967040.0));
        else
        {
            // Z24: the image holds 24 bits; the word's top byte (what PSMCT32 draws left there) is in the VRAM.
            raw = uint(min(floor(d * 16777216.0 + 0.5), 16777215.0));
            if (psm != 0x01u && psm != 0x31u)
                raw |= gsReadPixel(0x00u, uint(pc.tex0.x), uint(pc.tex0.y), uint(w.x), uint(w.y)) & 0xFF000000u;
        }
        t = unpackRgba(raw);
    }
    else
        t = round(texelFetch(uTex, h, 0) * 255.0);
    if (psm == 0x01u || psm == 0x31u)
    {
        uint texa = uint(pc.texInfo.z);
        bool black = t.r == 0.0 && t.g == 0.0 && t.b == 0.0;
        t.a = ((texa & 0x10000u) != 0u && black) ? 0.0 : float(texa & 0xFFu);
    }
    // [legendia] texMode.z 4194304 (kTexFoldAlphaFlag): alpha under 0x80 is read as 0x40 (the battles' shadow strip).
    if ((pc.texMode.z & 4194304) != 0 && t.a < 128.0)
        t.a = 64.0;
    return t;
}

ivec2 wrapTexel(ivec2 c)
{
    ivec2 size = pc.texInfo.xy;
    return ivec2(wrapCoord(c.x, size.x, pc.texMode.x, pc.texRegion.x, pc.texRegion.y),
                 wrapCoord(c.y, size.y, pc.texMode.y, pc.texRegion.z, pc.texRegion.w));
}

vec4 fetchTexel(ivec2 c)
{
    ivec2 w = wrapTexel(c);
    if (SP ? SP_TK == 4u : (pc.texMode.z & 16) != 0)
        return targetTexel(w, ivec2(0));
    return readTexel(uint(w.x) & 2047u, uint(w.y) & 2047u);
}

// A pixel of a scaled target image at image-pixel coordinates h (the GS texel it lies in is wrapped as the GS does).
vec4 fetchHi(ivec2 h)
{
    int S = imageScale();
    ivec2 c = ivec2(floor(vec2(h) / float(S)));
    return targetTexel(wrapTexel(c), h - c * S);
}

// The fragment's S/T/Q, colour and fog (main).
vec3 gDx, gDy; // [legendia] gSTQ's change to the next pixel (replacementTexel: how small the texture is there)
vec4 gColor;
float gFog;

// [legendia] A replacement image from a texture pack (gs/pc/texpack/replacement.cpp trLookup, texMode.z 16384) in uTex: it stands
// for the texels the GS would read, TW x TH or the region CLAMP cuts out (PCSX2's naming: REGION_CLAMP [MIN, MAX],
// REGION_REPEAT a power-of-two span at FIX). The coordinates wrap as the GS's do, in texels, and the image is sampled
// at its own resolution by the sampler (the draw's filter; REPEAT wraps in it, clamped axes stay half an image pixel
// inside the edge).
float replacementAxis(float u, int size, int mode, int lo, int hi, float imageSize)
{
    float n;
    if (mode == 0) // REPEAT
        return u / float(size);
    if (mode == 3) // REGION_REPEAT: the span MSK + 1 at FIX, repeated
        return u / float(lo + 1);
    if (mode == 1) // CLAMP
        n = u / float(size);
    else // REGION_CLAMP
        n = (u - float(lo)) / float(hi + 1 - lo);
    float e = 0.5 / imageSize;
    return clamp(n, e, 1.0 - e);
}
// [legendia] How the image's coordinates change from one pixel to the next (to d: that of S, T and Q), for the image's level
// and the anisotropic filter. Worked out from the attributes, not from neighbouring pixels' coordinates (those are moved
// per pixel in main, and jump where a clamped axis ends). FST (pictures and text in texels): none, so level 0.
vec2 axisSpan(vec2 size, int mu, int mv, vec4 region)
{
    return vec2(mu == 3 ? region.x + 1.0 : mu == 2 ? region.y + 1.0 - region.x : size.x,
                mv == 3 ? region.z + 1.0 : mv == 2 ? region.w + 1.0 - region.z : size.y);
}
vec2 coordGrad(vec3 stq, vec3 d, vec2 scale)
{
    float q = 1.0 / stq.z;
    return (d.xy - stq.xy * (q * d.z)) * q * scale;
}
// [legendia] A cut-out (texMode.z 1048576: every texel that is not wholly clear is drawn, and drawn opaque) where its texture is
// smaller than its texels: what is sampled there is an average, whose alpha says how much of the place is covered. With
// the game's limit of 0 every edge would grow by the width of the average (trees far away as solid lumps), so the limit
// moves to a little over half covered as the texture gets smaller (over: at the seam of a repeated image the opposite
// edge is mixed in by up to a half, which at exactly half left a dotted line). is: the image's size.
float cutoutAlpha(float a, vec2 gx, vec2 gy, vec2 is, float full)
{
    if (!TEX_LEVELS || (pc.texMode.z & 1048576) == 0)
        return a;
    // (misc.x: the lowest alpha a drawn texel of the game's texture has, over 128; 0 not known. gs/pc/draw/submit.cpp.)
    if (pc.misc.z != 1.0 && pc.misc.x > 0.0)
        full = min(full, pc.misc.x * 128.0);
    // Image texels per pixel, across the narrower way: a surface seen nearly from its side is averaged far along one way
    // only, which says nothing of its edge (a tree trunk lost its outermost pixels).
    vec2 a0 = gx * is, a1 = gy * is;
    float texels = abs(a0.x * a1.y - a0.y * a1.x) / max(max(length(a0), length(a1)), 1e-6);
    return a > clamp(log2(max(texels, 1.0)), 0.0, 1.0) * 0.58 * full ? a : 0.0;
}
#define SAMPLE_LEVELS(s, n) (TEX_LEVELS ? textureGrad(s, n, gx, gy) : textureLod(s, n, 0.0))
vec4 replacementTexel(vec2 uv)
{
    vec2 gx = vec2(0.0), gy = vec2(0.0);
    if (TEX_LEVELS && (pc.texMode.z & 2) == 0)
    {
        vec2 scale = vec2(pc.texInfo.xy) / axisSpan(vec2(pc.texInfo.xy), pc.texMode.x, pc.texMode.y, vec4(pc.texRegion));
        gx = coordGrad(gSTQ, gDx, scale);
        gy = coordGrad(gSTQ, gDy, scale);
    }
    if (pc.texOffset.y != 0) // a linear image, or (bit 30) a replacement image in the same table
    {
        int s = (pc.texOffset.y & 0xFFFFFF) - 1;
        bool rep = (pc.texOffset.y & 0x40000000) != 0;
#ifdef PS2X_REC
        // Not asked of the image: where one draw call's pixels have several images, the driver (RX 7900 XTX, 26.11.2)
        // answered with another pixel's, marked as non-uniform or not, and single pixels differed from run to run.
        // A linear image has the size of what the draw samples; a texture pack image's is in the record (batch.cpp).
        vec2 is = rep ? vec2(pc.tex0.x & 0xFFFF, pc.tex0.x >> 16) : axisSpan(vec2(pc.texInfo.xy), pc.texMode.x, pc.texMode.y, vec4(pc.texRegion));
#else
        vec2 is = vec2(textureSize(LIN(s), 0));
#endif
        vec2 n = vec2(replacementAxis(uv.x, pc.texInfo.x, pc.texMode.x, pc.texRegion.x, pc.texRegion.y, is.x),
                      replacementAxis(uv.y, pc.texInfo.y, pc.texMode.y, pc.texRegion.z, pc.texRegion.w, is.y));
        if (!rep)
        {
            vec4 l = round(SAMPLE_LEVELS(LINS(s, uLinSampler), n) * 255.0);
            l.a = cutoutAlpha(l.a, gx, gy, is, 128.0);
            return l;
        }
        // (The draw's filter, and its alpha no higher than the original's: as below.)
        vec4 t = (pc.texMode.z & 4) != 0 ? SAMPLE_LEVELS(LINS(s, uLinSampler), n) : textureLod(LINS(s, uNearSampler), n, 0.0);
        t = round(t * 255.0);
        if (pc.texOffset.x >= 0)
            t.a = min(t.a, float(pc.texOffset.x));
        t.a = cutoutAlpha(t.a, gx, gy, is, pc.texOffset.x >= 0 ? min(float(pc.texOffset.x), 128.0) : 128.0);
        return t;
    }
    vec2 is = vec2(textureSize(uTex, 0));
    vec2 n = vec2(replacementAxis(uv.x, pc.texInfo.x, pc.texMode.x, pc.texRegion.x, pc.texRegion.y, is.x),
                  replacementAxis(uv.y, pc.texInfo.y, pc.texMode.y, pc.texRegion.z, pc.texRegion.w, is.y));
    vec4 t = round(((pc.texMode.z & 4) != 0 ? SAMPLE_LEVELS(uTex, n) : textureLod(uTex, n, 0.0)) * 255.0);
    // Its alpha no higher than the original's (texOffset.x, texrep::clutMaxAlpha; < 0 unknown): the game's alpha
    // thresholds (test, DATE, a glow where the frame's alpha is >= 0x80) see what they see with the original.
    if (pc.texOffset.x >= 0)
        t.a = min(t.a, float(pc.texOffset.x));
    t.a = cutoutAlpha(t.a, gx, gy, is, pc.texOffset.x >= 0 ? min(float(pc.texOffset.x), 128.0) : 128.0);
    return t;
}

vec4 sampleTexture()
{
    vec2 uv;
    if ((pc.texMode.z & 2) != 0)
        uv = gSTQ.xy; // FST: texels
    else
        uv = gSTQ.xy / gSTQ.z * vec2(pc.texInfo.xy);
    if (SP ? SP_TK == 5u : (pc.texMode.z & 16384) != 0)
        return replacementTexel(uv);
    if ((SP ? SP_TK == 4u : (pc.texMode.z & 16) != 0) && imageScale() > 1)
    {
        // A target rendered at the higher resolution: sample its own pixels (that detail is what the scale adds).
        vec2 uh = uv * float(imageScale());
        if ((pc.texMode.z & 4) == 0)
            return fetchHi(ivec2(floor(uh)));
        vec2 q = uh - 0.5;
        ivec2 j0 = ivec2(floor(q));
        vec2 g = fract(q);
        vec4 h00 = fetchHi(j0), h10 = fetchHi(j0 + ivec2(1, 0));
        vec4 h01 = fetchHi(j0 + ivec2(0, 1)), h11 = fetchHi(j0 + ivec2(1, 1));
        return floor(mix(mix(h00, h10, g.x), mix(h01, h11, g.x), g.y) + 0.5);
    }
    if (SP ? !SP_BIL : (pc.texMode.z & 4) == 0)
        return fetchTexel(ivec2(floor(uv)));
    // Bilinear: the GS weights with 4 fractional bits.
    // [legendia] The position is cut to the GS's 1/16 texel with a small margin (1/512 texel) for the interpolation's
    // rounding: a sprite that steps from texel centre to texel centre lands at 2.99999 as well as 3, and then took
    // 1/16 of the texel before, which the truncation below made one step too dark.
    vec2 p = floor((uv - 0.5) * 16.0 + 0.03125) / 16.0;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = fract(p);
    if ((SP ? SP_TK == 1u : (pc.texMode.z & (8192 | 4096 | 16)) == 8192) && pc.tex0.w >= 0)
    {
        // [legendia] A paletted texture in the texture cache with its CLUT in the GPU CLUT buffer (the common case): the
        // same texels and weights as below, as straight-line code: the four indices are loaded together, then the four
        // entries (readTexel inlined four times kept each texel's loads behind its own branches).
        uint e = uint(pc.texOffset.x);
        uint h0 = tc[e], h1 = tc[e + 1u], vb = tc[e + 2u];
        if (vb == 8u || vb == 4u)
        {
            ivec2 c0 = wrapTexel(i0), c1 = wrapTexel(i0 + ivec2(1, 0));
            ivec2 c2 = wrapTexel(i0 + ivec2(0, 1)), c3 = wrapTexel(i0 + ivec2(1, 1));
            uvec4 xs = (uvec4(c0.x, c1.x, c2.x, c3.x) & 2047u) - (h0 & 0xFFFFu);
            uvec4 ys = (uvec4(c0.y, c1.y, c2.y, c3.y) & 2047u) - (h0 >> 16);
            uvec4 bit = (ys * (h1 & 0xFFFFu) + xs) * vb;
            uvec4 w = uvec4(tc[e + 3u + (bit.x >> 5)], tc[e + 3u + (bit.y >> 5)], tc[e + 3u + (bit.z >> 5)], tc[e + 3u + (bit.w >> 5)]);
            uvec4 v = (w >> (bit & 31u)) & ((1u << vb) - 1u);
            uint slot = uint(pc.tex0.w) & 0xFFFFu;
            uint base = (slot == 0u ? 0u : slot - 1u) * 256u;
            uvec4 k = (v + (uint(pc.tex0.w) >> 16)) & 255u;
            uint p0 = gpal[base + k.x], p1 = gpal[base + k.y], p2 = gpal[base + k.z], p3 = gpal[base + k.w];
            vec4 q00, q10, q01, q11;
            if ((uint(pc.texInfo.z) & 0x20000u) != 0u)
            {
                q00 = expand16(p0); q10 = expand16(p1); q01 = expand16(p2); q11 = expand16(p3);
            }
            else
            {
                q00 = unpackRgba(p0); q10 = unpackRgba(p1); q01 = unpackRgba(p2); q11 = unpackRgba(p3);
            }
            return floor(mix(mix(q00, q10, f.x), mix(q01, q11, f.x), f.y));
        }
    }
    vec4 t00 = fetchTexel(i0), t10 = fetchTexel(i0 + ivec2(1, 0));
    vec4 t01 = fetchTexel(i0 + ivec2(0, 1)), t11 = fetchTexel(i0 + ivec2(1, 1));
    return floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y));
}

#ifdef PS2X_PAIR
vec3 gSTQA;
vec3 gDxA, gDyA;
vec4 gColorA;
// One texel of the second pass' texture: wrapped, then from its texture cache entry (pc_vram.comp mode 10) through
// the CLUT or TEXA, as readTexel.
vec4 pairTexel(ivec2 c)
{
    uint x = uint(wrapCoord(c.x, aSize.x, aTexMode.x, aRegion.x, aRegion.y)) & 2047u;
    uint y = uint(wrapCoord(c.y, aSize.y, aTexMode.y, aRegion.z, aRegion.w)) & 2047u;
    uint e = uint(aTex.z);
    uint h0 = tc[e], h1 = tc[e + 1u], vbits = tc[e + 2u];
    uint sb = vbits == 24u ? 32u : vbits;
    uint bit = ((y - (h0 >> 16)) * (h1 & 0xFFFFu) + (x - (h0 & 0xFFFFu))) * sb;
    uint word = tc[e + 3u + (bit >> 5)];
    uint v = sb == 32u ? word : (word >> (bit & 31u)) & ((1u << sb) - 1u);
    uint texa = uint(aTex.y);
    if (vbits == 8u || vbits == 4u)
    {
        uint p;
        if (aTex.x < 0)
        {
            // The CLUT straight from the VRAM (its load still queued), as readTexel: CSM1 at CBP through the page table
            // version the load was queued under.
            uint cbp = uint(aTex.x) & 0x3FFFu, cpsm = (uint(aTex.x) >> 14) & 0x3Fu;
            uint drawBase = ptBase;
            ptBase = ((uint(aTex.x) >> 20) & 0x7FFu) * 512u;
            uint j = vbits == 4u ? v : ((v & 0xE7u) | ((v & 0x08u) << 1) | ((v & 0x10u) >> 1));
            p = vbits == 4u ? gsReadPixel(cpsm, cbp, 1u, v & 7u, v >> 3) : gsReadPixel(cpsm, cbp, 1u, j & 15u, j >> 4);
            ptBase = drawBase;
        }
        else
        {
            uint slot = uint(aTex.x) & 0xFFFFu;
            p = gpal[(slot == 0u ? 0u : slot - 1u) * 256u + ((v + (uint(aTex.x) >> 16)) & 255u)];
        }
        return (texa & 0x20000u) != 0u ? expand16T(p, texa) : unpackRgba(p);
    }
    if (vbits == 16u)
        return expand16T(v, texa);
    vec4 t = unpackRgba(v);
    if (vbits == 24u)
        t.a = ((texa & 0x10000u) != 0u && (v & 0xFFFFFFu) == 0u) ? 0.0 : float(texa & 0xFFu);
    return t;
}
// The second pass over the first pass' colour cd (0..255): its texture, TFX, alpha test and the GS blend
// ((A - B) * C >> 7) + D with Cd = cd, clamped. cd itself where it fails the alpha test. ad: the alpha the first pass
// writes (0..255), the second pass' Ad.
vec3 pairBlend(vec3 cd, float ad)
{
    if ((aTex.w & 4) != 0 && (ad >= 128.0) != ((aTex.w & 8) != 0)) // DATE, on the alpha the first pass writes
        return cd;
    vec4 cf = round(gColorA * 255.0);
    vec2 uv = (aTexMode.z & 2) != 0 ? gSTQA.xy : gSTQA.xy / gSTQA.z * vec2(aSize.xy);
    vec4 ct;
    if ((aTexMode.z & 16384) != 0)
    {
        // Its linear image, as replacementTexel samples one.
#ifdef PS2X_REC
        vec2 is = aBlend.z != 0 ? vec2(aTex.x & 0xFFFF, aTex.x >> 16) : axisSpan(vec2(aSize.xy), aTexMode.x, aTexMode.y, vec4(aRegion)); // (as replacementTexel)
#else
        vec2 is = vec2(textureSize(LIN(aTex.z), 0));
#endif
        vec2 n = vec2(replacementAxis(uv.x, aSize.x, aTexMode.x, aRegion.x, aRegion.y, is.x),
                      replacementAxis(uv.y, aSize.y, aTexMode.y, aRegion.z, aRegion.w, is.y));
        vec2 gx = vec2(0.0), gy = vec2(0.0);
        if (TEX_LEVELS && (aTexMode.z & 2) == 0)
        {
            vec2 scale = vec2(aSize.xy) / axisSpan(vec2(aSize.xy), aTexMode.x, aTexMode.y, vec4(aRegion));
            gx = coordGrad(gSTQA, gDxA, scale);
            gy = coordGrad(gSTQA, gDyA, scale);
        }
        if (aBlend.z == 0)
            ct = round(SAMPLE_LEVELS(LINS(aTex.z, uLinSampler), n) * 255.0);
        else
        {
            // A texture pack image, as replacementTexel: the draw's filter, its alpha no higher than the original's.
            ct = (aTexMode.z & 4) != 0 ? SAMPLE_LEVELS(LINS(aTex.z, uLinSampler), n) : textureLod(LINS(aTex.z, uNearSampler), n, 0.0);
            ct = round(ct * 255.0);
            if (aBlend.w >= 0)
                ct.a = min(ct.a, float(aBlend.w));
        }
    }
    else if ((aTexMode.z & 4) == 0)
        ct = pairTexel(ivec2(floor(uv)));
    else
    {
        vec2 p = floor((uv - 0.5) * 16.0 + 0.03125) / 16.0; // (the margin: sampleTexture)
        ivec2 i0 = ivec2(floor(p));
        vec2 f = fract(p);
        vec4 t00 = pairTexel(i0), t10 = pairTexel(i0 + ivec2(1, 0));
        vec4 t01 = pairTexel(i0 + ivec2(0, 1)), t11 = pairTexel(i0 + ivec2(1, 1));
        ct = floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y));
    }
    int tfx = aTexMode.w;
    bool tcc = (aTex.w & 1) != 0;
    vec4 c;
    if (tfx == 0)
    {
        c.rgb = min(floor(ct.rgb * cf.rgb / 128.0), 255.0);
        c.a = tcc ? min(floor(ct.a * cf.a / 128.0), 255.0) : cf.a;
    }
    else if (tfx == 1)
    {
        c.rgb = ct.rgb;
        c.a = tcc ? ct.a : cf.a;
    }
    else
    {
        c.rgb = min(floor(ct.rgb * cf.rgb / 128.0) + cf.a, 255.0);
        c.a = tcc ? (tfx == 2 ? min(ct.a + cf.a, 255.0) : ct.a) : cf.a;
    }
    int atst = aSize.z;
    if (atst >= 0)
    {
        float aref = float(aSize.w);
        bool pass = atst == 1 || (atst == 2 && c.a < aref) || (atst == 3 && c.a <= aref) || (atst == 4 && c.a == aref) ||
                    (atst == 5 && c.a >= aref) || (atst == 6 && c.a > aref) || (atst == 7 && c.a != aref);
        if (!pass)
            return cd;
    }
    int sel = aBlend.x;
    float C = aBlend.y == -2 ? ad : aBlend.y < 0 ? c.a : float(aBlend.y);
    vec3 a = (sel & 3) == 0 ? c.rgb : ((sel & 3) == 1 ? cd : vec3(0.0));
    vec3 b = ((sel >> 2) & 3) == 0 ? c.rgb : (((sel >> 2) & 3) == 1 ? cd : vec3(0.0));
    vec3 d = ((sel >> 4) & 3) == 0 ? c.rgb : (((sel >> 4) & 3) == 1 ? cd : vec3(0.0));
    return clamp(floor((a - b) * C / 128.0) + d, 0.0, 255.0);
}
#endif

#ifdef PS2X_WAR_DEBUG
// Pixel probe (debug PS2X_PC_PROBE=x,y image pixels): every fragment there appends what it computed (16 words at 16520).
void warProbe(vec4 ct, vec4 c)
{
    uvec2 fp = uvec2(gl_FragCoord.xy);
    if (wardbg[4140] == 0u || (wardbg[4141] != 0xFFFFu && (fp.x != wardbg[4141] || fp.y != wardbg[4142])) || ((warDrawGen - wardbg[4143]) & 0xFFFFFu) > wardbg[4144])
        return;
    uint n = atomicAdd(wardbg[16512], 1u);
    if (n >= 1024u)
        return;
    uint b = 16520u + n * 16u;
    uvec4 ci = uvec4(ct), cc = uvec4(c);
    wardbg[b + 0u] = warDrawGen;
    wardbg[b + 1u] = uint(pc.tex0.w);
    wardbg[b + 2u] = uint(pc.texOffset.x);
    wardbg[b + 3u] = uint(pc.texMode.z);
    wardbg[b + 4u] = ci.r | (ci.g << 8) | (ci.b << 16) | (ci.a << 24);
    wardbg[b + 5u] = cc.r | (cc.g << 8) | (cc.b << 16) | (cc.a << 24);
    wardbg[b + 6u] = floatBitsToUint(gSTQ.x);
    wardbg[b + 7u] = floatBitsToUint(gSTQ.y);
    wardbg[b + 8u] = floatBitsToUint(gSTQ.z);
    wardbg[b + 9u] = floatBitsToUint(gl_FragCoord.z);
    wardbg[b + 10u] = packUnorm4x8(gColor);
    wardbg[b + 11u] = floatBitsToUint(gl_BaryCoordNoPerspEXT.x);
    if (wardbg[4145] != 0u) // (PS2X_PC_PROBE_DEST: the target's pixel before this fragment, in place of bary.y)
    {
        uvec4 di = uvec4(round(destPixel() * 255.0));
        wardbg[b + 12u] = di.r | (di.g << 8) | (di.b << 16) | (di.a << 24);
    }
    else
        wardbg[b + 12u] = floatBitsToUint(gl_BaryCoordNoPerspEXT.y);
    wardbg[b + 13u] = uint(pc.tex0.x) | (uint(pc.tex0.z) << 16);
    wardbg[b + 14u] = uint(pc.alphaTest.w);
    wardbg[b + 15u] = uint(pc.texInfo.w);
}
#endif

void main()
{
#ifdef PS2X_REC
    pc = recs[vRec];
#ifdef PS2X_PAIR
    aTexMode = prs[vRec].aTexMode;
    aRegion = prs[vRec].aRegion;
    aTex = prs[vRec].aTex;
    aSize = prs[vRec].aSize;
    aBlend = prs[vRec].aBlend;
#endif
    // (The batch's second draw, of the failing pixels: a record without a failing-pixel pass draws nothing.)
    if (pc.alphaTest.z == 3)
        discard;
#endif
    // [legendia] SCANMSK (texMode.z 65536 / 131072): the target's even / odd GS rows are not drawn.
    if ((pc.texMode.z & 196608) != 0 && (((int(gl_FragCoord.y) / imageScale()) & 1) == 0) == ((pc.texMode.z & 65536) != 0))
        discard;
    ptBase = ((uint(pc.alphaTest.w) >> 16) & 0x7FFu) * 512u; // [legendia] the page table version of this draw
#ifdef PS2X_WAR_DEBUG
    warDrawGen = (uint(pc.texInfo.w) >> 24) | (((uint(pc.alphaTest.w) >> 1) & 0x7Fu) << 8) | ((uint(pc.alphaTest.w) >> 27) << 15); warTexInfo = uint(pc.tex0.x) | (uint(pc.tex0.z) << 16);
#endif
    gSTQ = vSTQ;
    gColor = vColor;
    gFog = vFog;
#ifdef PS2X_PAIR
    gSTQA = vSTQA;
    gColorA = vColorA;
#endif
    {
        // Scaled: the attributes are those of sub-pixel centres placed around the GS's sampling point (x +- (S-1)/2S,
        // so a GS pixel's sub-pixels stay inside the texel the GS reads). Every sub-pixel takes the values at its own
        // centre, the first one of each GS pixel too. (Until 2026-12-18 that one took the values at the GS's sampling
        // point, so that a write-back, which reads it, gave what the GS would have drawn: in the picture that was one
        // sub-pixel of S x S with the colour of a place 0.375 GS pixels away, a raster of dots wherever a texture or
        // a colour changes from pixel to pixel. What is written back is now the GS's value moved by that much.)
        // A draw whose texture is a scaled target kept that longer, for the battle transition's blur of its frozen
        // picture, which ran at the GS's resolution in the first sub-pixels; that blur is an operation on images at
        // the GS's resolution now (kOpFreezeBlur).
        int S = imageScale();
        vec3 dsx = dFdx(vSTQ) * SP_DD, dsy = dFdy(vSTQ) * SP_DD;
        gDx = dsx;
        gDy = dsy;
        vec4 dcx = dFdx(vColor) * SP_DD, dcy = dFdy(vColor) * SP_DD;
        float dfx = dFdx(vFog) * SP_DD, dfy = dFdy(vFog) * SP_DD;
#ifdef PS2X_PAIR
        vec3 dsxA = dFdx(vSTQA), dsyA = dFdy(vSTQA);
        gDxA = dsxA;
        gDyA = dsyA;
        vec4 dcxA = dFdx(vColorA), dcyA = dFdy(vColorA);
#endif
        ivec2 fp = ivec2(gl_FragCoord.xy);
        if (SP && SP_COARSE)
            fp &= ~1; // (the block's first pixel)
        vec2 o = vec2(0.0); // where the attributes are taken, from this sub-pixel's centre (image pixels)
        if (S > 1 && texMapped())
        {
            // [legendia] A mapped texture is the target's memory read in another format or width (an 8-bit index
            // that is one byte of a 32-bit pixel, Z32's block order): the texel beside the one the GS reads is
            // another channel or another place, not the picture next to it. So every sub-pixel reads the texel
            // of the GS's sampling point, as the first one does (mapRead gives that source pixel's first
            // sub-pixel): the draw is a transform of GS pixels, the same in all S x S sub-pixels. With their own
            // positions the other sub-pixels took the neighbouring bytes: the battle transition's bright-pass
            // (each page of a quarter-size buffer read as T8 through four CLUTs) left other channels' values in
            // 15 of 16 sub-pixels, which showed as a tiled star pattern once the pages stayed on the GPU.
            o = vec2(0.5 * float(S) - 0.5) - vec2(fp - (fp / S) * S);
        }
        // Triangles (texMode.z 1024 / 2048, scale > 1): the GS takes the attributes only at sample points inside the
        // triangle, but a sub-pixel near an edge (covered by the cover shift, or the first sub-pixel whose GS sample
        // point lies outside) would take them past the edge. There S/T run beyond the texture area the model maps: a
        // mirrored UV seam in a REGION_REPEAT texture fetched texels from the far side of the region (dotted dark lines
        // down Curtis' and Isabella's faces at scale 4). The point moves to the nearest point inside, by clamping its
        // barycentric coordinates with respect to the GS's triangle (the rasterized one moved back by the cover shift
        // d = S/2 - 0.5, which 1024 marks; a centred one, 2048, has d = 0).
        if ((!SP || SP_ATTR) && (pc.texMode.z & (1024 | 2048)) != 0)
        {
            vec3 b = gl_BaryCoordNoPerspEXT, bx = dFdx(b) * SP_DD, by = dFdy(b) * SP_DD;
            float d = (pc.texMode.z & 1024) != 0 ? 0.5 * float(S) - 0.5 : 0.0;
            vec3 bt = b + bx * (o.x - d) + by * (o.y - d);
            if (min(bt.x, min(bt.y, bt.z)) < -1e-4) // past the edge (not rounding on it)
            {
                vec3 bc = max(bt, vec3(0.0));
                bc /= max(bc.x + bc.y + bc.z, 1e-6);
                float det = bx.x * by.y - by.x * bx.y;
                if (abs(det) > 1e-12)
                {
                    vec2 r = (bc - bt).xy;
                    o += vec2(r.x * by.y - by.x * r.y, bx.x * r.y - r.x * bx.y) / det;
                }
            }
        }
        if (o != vec2(0.0))
        {
            gSTQ += dsx * o.x + dsy * o.y;
            gColor = clamp(gColor + dcx * o.x + dcy * o.y, 0.0, 1.0);
            gFog = clamp(gFog + dfx * o.x + dfy * o.y, 0.0, 1.0);
#ifdef PS2X_PAIR
            gSTQA += dsxA * o.x + dsyA * o.y;
            gColorA = clamp(gColorA + dcxA * o.x + dcyA * o.y, 0.0, 1.0);
#endif
        }
    }
    // DATE: the destination alpha's MSB against DATM, read from the target (input attachment) before the draw. Only
    // dest.x 1 and 2 (DATM + 1): the stencil passes (3, 4) must not read the target (it holds the alpha their draw just
    // wrote, with no pixel barrier between: reading it raced with that write, and they kept only pixels below 0x80).
    if ((!SP || SP_DEST) && (pc.dest.x == 1 || pc.dest.x == 2))
    {
        float ad = round(destPixel().a * 255.0);
        if ((ad >= 128.0) != (pc.dest.x == 2))
            discard;
    }
    vec4 cf = round(gColor * 255.0);
    vec4 c = cf;
#ifdef PS2X_WAR_DEBUG
    vec4 ct = vec4(0.0); // (the pixel probe records it)
#endif
    if (SP ? SP_TK != 0u : (pc.texMode.z & 1) != 0)
    {
#ifndef PS2X_WAR_DEBUG
        vec4
#endif
        ct = (SP ? SP_TK == 6u : (pc.texMode.z & 32) != 0) ? fxEval() : sampleTexture();
        int tfx = pc.texMode.w & 255;
        bool tcc = (pc.alphaTest.w & 1) != 0; // bits 8-15: the partial alpha FBMSK (mode 5)
        if (tfx == 0) // MODULATE
        {
            c.rgb = min(floor(ct.rgb * cf.rgb / 128.0), 255.0);
            c.a = tcc ? min(floor(ct.a * cf.a / 128.0), 255.0) : cf.a;
        }
        else if (tfx == 1) // DECAL
        {
            c.rgb = ct.rgb;
            c.a = tcc ? ct.a : cf.a;
        }
        else // HIGHLIGHT (2), HIGHLIGHT2 (3)
        {
            c.rgb = min(floor(ct.rgb * cf.rgb / 128.0) + cf.a, 255.0);
            c.a = tcc ? (tfx == 2 ? min(ct.a + cf.a, 255.0) : ct.a) : cf.a;
        }
    }
    if ((!SP || SP_FOG) && (pc.texMode.z & 8) != 0)
    {
        float f = round(gFog * 255.0);
        uint fc = uint(pc.texInfo.w);
        vec3 fogColor = vec3(float(fc & 0xFFu), float((fc >> 8) & 0xFFu), float((fc >> 16) & 0xFFu));
        c.rgb = floor((f * c.rgb + (255.0 - f) * fogColor) / 256.0);
    }
#ifdef PS2X_WAR_DEBUG
    warProbe(ct, c);
#endif
    // Alpha test (TEST ATST/AREF): 0 never, 1 always, 2 less, 3 lequal, 4 equal, 5 gequal, 6 greater, 7 notequal.
    if ((!SP || SP_ATEST) && pc.alphaTest.z != 2)
    {
        float aref = float(pc.alphaTest.y);
        int atst = pc.alphaTest.x;
        bool pass = atst == 1 || (atst == 2 && c.a < aref) || (atst == 3 && c.a <= aref) || (atst == 4 && c.a == aref) ||
                    (atst == 5 && c.a >= aref) || (atst == 6 && c.a > aref) || (atst == 7 && c.a != aref);
        if (pass == (pc.alphaTest.z == 1))
            discard;
    }
    // C of the blend: As, FIX (misc.z 1) or Ad (misc.z 2, read from the target before the draw).
    float factor = c.a / 128.0;
    if (pc.misc.z == 1.0)
        factor = pc.misc.x;
    else if ((!SP || SP_DREAD) && pc.misc.z == 2.0)
        factor = round(destPixel().a * 255.0) / 128.0;
    bool fading = false;
    if (SOFT_SMOKE && (pc.texMode.z & 2097152) != 0 && vFog > 0.0)
    {
        // How far the surface (the copy of the depth in uDest) is behind the puff, as a part of the puff's own
        // distance, times the puff's factor (primitive_geometry.cpp pcSoftSmokeFade): 0 at the surface, 1 from there on out.
        // The mean over the pixel and its neighbours: along an edge single pixels hold one surface's colour and the other's depth
        // (probably from the half-size copy of the picture the game lays over it before the smoke); judged alone they stood out
        // as a dotted line.
        ivec2 last = textureSize(uDest, 0) - 1;
        float behind = 0.0;
        for (int i = 0; i < 9; ++i)
        {
            float surface = texelFetch(uDest, clamp(ivec2(gl_FragCoord.xy) + ivec2(i % 3 - 1, i / 3 - 1), ivec2(0), last), 0).r;
            float b = clamp((gl_FragCoord.z / max(surface, 1e-9) - 1.0) * vFog, 0.0, 1.0);
            behind += b * b * (3.0 - 2.0 * b);
        }
        behind /= 9.0;
        factor *= behind;
        fading = behind < 1.0;
    }
    // FBA sets the alpha MSB of what is written (the GS blends only RGB; the alpha written is As).
    float outA = pc.misc.y != 0.0 ? float(int(c.a) | 128) : c.a;
    // The stencil passes of a draw whose written alpha MSB varies (dest.x 3: the pixels it writes with alpha >= 0x80,
    // 4: the others; colour writes off, the stencil op REPLACE with 1 or 0): the target's stencil keeps its alpha MSB
    // for DATE (gs/pc/, stencil tracking).
    if ((!SP || SP_DEST) && pc.dest.x >= 3)
    {
        if ((outA >= 128.0) != (pc.dest.x == 3))
            discard;
        outColor = vec4(0.0);
        return;
    }
    int mode = int(pc.misc.w);
#ifdef PS2X_REC
    if (mode == 6 && pcT.recDraw.x != 0)
        mode = 7;
#endif
    vec3 rgb = c.rgb;
    if (mode == 2)
        // (A puff that fades has a smooth factor; rounded down in whole steps, layer upon layer, it gave thin lines: half a
        // step less instead, what rounding down takes on average.)
        rgb = min(SOFT_SMOKE && fading ? max(c.rgb * factor - 0.5, 0.0) : floor(c.rgb * factor), 255.0);
    else if (mode == 3)
        rgb = max(floor(c.rgb * (1.0 - factor)), 0.0);
    else if (mode == 4)
        rgb = vec3(max(factor - 1.0, 0.0) * 255.0);
    else if (mode == 6 || mode == 7)
    {
        // [legendia] Cs * Ad with Ad as the blend state's source factor (Renderer::flushBatch adFactor): Cs / 128 in
        // two draws, up to 0x80 (6) and the rest (7), a little under so that rounding to nearest gives the GS's
        // rounding down at Ad = 0x80.
        vec3 part = mode == 6 ? mix(max(c.rgb - 0.47, 0.0), vec3(128.0), greaterThanEqual(c.rgb, vec3(128.0))) : max(c.rgb - 128.47, 0.0);
        outColor = vec4(part / 128.0, 0.0);
#if defined(PS2X_DUAL) || defined(PS2X_REC)
        outFactor = vec4(0.0);
#endif
        return;
    }
    else if ((!SP || SP_DREAD) && mode == 5)
    {
        // The GS's blend in full: ((A - B) * C >> 7) + D, clamped (COLCLAMP), with Cd read from the target (input attachment).
        vec3 cd = round(destPixel().rgb * 255.0);
        int sel = pc.dest.w & 63;
        vec3 a = (sel & 3) == 0 ? c.rgb : ((sel & 3) == 1 ? cd : vec3(0.0));
        vec3 b = ((sel >> 2) & 3) == 0 ? c.rgb : (((sel >> 2) & 3) == 1 ? cd : vec3(0.0));
        vec3 d = ((sel >> 4) & 3) == 0 ? c.rgb : (((sel >> 4) & 3) == 1 ? cd : vec3(0.0));
        rgb = clamp(floor((a - b) * round(factor * 128.0) / 128.0) + d, 0.0, 255.0);
        // [legendia] FBMSK bit by bit (dest.w bits 8-31: R, G, B; alphaTest.w bits 8-15: A): the masked bits keep the
        // target's.
        uint maskRgb = uint(pc.dest.w) >> 8;
        uint maskA = (uint(pc.alphaTest.w) >> 8) & 0xFFu;
        if (maskRgb != 0u || maskA != 0u)
        {
            float da = round(destPixel().a * 255.0);
            uvec3 m = uvec3(maskRgb & 0xFFu, (maskRgb >> 8) & 0xFFu, (maskRgb >> 16) & 0xFFu);
            rgb = vec3((uvec3(rgb) & ~m) | (uvec3(cd) & m));
            outA = float((uint(outA) & ~maskA) | (uint(da) & maskA));
        }
        outColor = vec4(rgb / 255.0, outA / 255.0);
        return;
    }
#ifdef PS2X_PAIR
#ifdef PS2X_REC
    if ((aTex.w & 2) != 0)
#endif
    rgb = pairBlend(rgb, outA);
#endif
#ifdef PS2X_REC
    {
        // dest.w: the record's blend (bit 14) with the fixed state's source factor (bits 0-4: ZERO 0 or ONE 1) and
        // destination factor (bits 5-9: ZERO 0, ONE 1, C 6, 1 - C 7), and its colour write mask (bits 10-13). The
        // alpha written is As (the GS blends only RGB).
        int bw = pc.dest.w;
        vec4 o0 = vec4(rgb / 255.0, outA / 255.0), o1 = vec4(0.0);
        if ((bw & 0x4000) != 0)
        {
            int d = (bw >> 5) & 31;
            // (In steps of 1/255, as the fixed blend state takes the factor from the 8-bit alpha output: the same
            // colours as the same primitive drawn alone.)
            float f = min(factor, 1.0);
            if ((bw & 31) == 0)
                o0.rgb = vec3(0.0);
            o1.rgb = vec3(d == 0 ? 0.0 : d == 1 ? 1.0 : d == 6 ? f : 1.0 - f);
        }
        bvec4 keep = equal(ivec4(bw >> 10, bw >> 11, bw >> 12, bw >> 13) & 1, ivec4(0));
        outColor = mix(o0, vec4(0.0), keep);
        outFactor = mix(o1, vec4(1.0), keep);
        return;
    }
#endif
#ifdef PS2X_DUAL
    outColor = vec4(rgb / 255.0, outA / 255.0);
    outFactor = vec4(min(factor, 1.0));
#else
    outColor = vec4(rgb / 255.0, mode != 0 ? min(factor, 1.0) : outA / 255.0);
#endif
}
