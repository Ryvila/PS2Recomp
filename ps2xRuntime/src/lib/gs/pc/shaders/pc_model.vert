#version 450
#extension GL_GOOGLE_include_directive : require
// [legendia] The GPU model path (gs/pc/model/model_draw.h): the triangles of the game's model blocks, from the
// vertices pc_model.comp worked out (the VU1 model program, once per vertex).
//
// One instance is one pass of one model block: a triangle strip of up to 24 vertices. The draw has three vertices for
// each of the strip's 22 possible triangles; a vertex here reads all three corners of its triangle, because the program
// decides per triangle: it is not drawn when one of its corners is outside the program's limits (the ADC bit VU1
// sets), and at a higher resolution the texture coordinates move by the triangle's gradient (as
// primitive_geometry.cpp does on the CPU). The outputs are pc_draw.vert's: the fragment shader is the same.

layout(location = 0) in uvec4 inA; // the instance's first vertex word in ModelVerts, -, bits, XYOFFSET (x | y << 16, 1/16 pixels)
layout(location = 1) in uvec4 inB; // target offset (x | y << 16, signed pixels), X range min | max << 16,
                                   // Y range min | max << 16 (1/16 pixels), 1 / depth scale (float bits)
// bits: vertices (0-4), variant (5-7), pass (8-9), flat shading (10), textured (11), render scale (12-15), fog (16-23),
// with its second pass in the same draw (24; PS2X_PAIR) and that pass (28-29); the full variants: the setup's ADC
// bit (25), the colour through the lights (26), back faces take that ADC bit (27)

layout(location = 0) noperspective out vec4 vColor;
layout(location = 1) noperspective out vec3 vSTQ;
layout(location = 2) noperspective out float vFog;
// PS2X_REC: the instance's draw record (several states in one draw, draw/batch.cpp), as pc_draw.vert's per vertex.
// PS2X_PAIR: the block's light pass in the same draw (a multitexture pair, as pc_draw_pair.vert): its colour and
// S/T/Q come from the same vertices, so no second vertex stream.
#ifdef PS2X_REC
layout(location = 2) in uint inRec;
#ifdef PS2X_PAIR
layout(location = 3) noperspective out vec4 vColorA;
layout(location = 4) noperspective out vec3 vSTQA;
layout(location = 5) flat out uint vRec;
#else
layout(location = 3) flat out uint vRec;
#endif
#endif

// The vertices (pc_model.comp's ModelOut): twelve words each.
layout(set = 0, binding = 13, std430) readonly buffer ModelVerts { uint mv[]; };

#include "pc_push.h"

const uint kOutWords = 12u;

// A colour byte as the float a UNORM vertex attribute gives (c / 255 rounded to nearest, which a GPU's own division
// need not give to the last bit: the plain path's colours come that way, and a last bit apart shows as a pixel one
// level off).
const uint kUnorm8[256] = uint[256](
    0x00000000u, 0x3B808081u, 0x3C008081u, 0x3C40C0C1u, 0x3C808081u, 0x3CA0A0A1u, 0x3CC0C0C1u, 0x3CE0E0E1u,
    0x3D008081u, 0x3D109091u, 0x3D20A0A1u, 0x3D30B0B1u, 0x3D40C0C1u, 0x3D50D0D1u, 0x3D60E0E1u, 0x3D70F0F1u,
    0x3D808081u, 0x3D888889u, 0x3D909091u, 0x3D989899u, 0x3DA0A0A1u, 0x3DA8A8A9u, 0x3DB0B0B1u, 0x3DB8B8B9u,
    0x3DC0C0C1u, 0x3DC8C8C9u, 0x3DD0D0D1u, 0x3DD8D8D9u, 0x3DE0E0E1u, 0x3DE8E8E9u, 0x3DF0F0F1u, 0x3DF8F8F9u,
    0x3E008081u, 0x3E048485u, 0x3E088889u, 0x3E0C8C8Du, 0x3E109091u, 0x3E149495u, 0x3E189899u, 0x3E1C9C9Du,
    0x3E20A0A1u, 0x3E24A4A5u, 0x3E28A8A9u, 0x3E2CACADu, 0x3E30B0B1u, 0x3E34B4B5u, 0x3E38B8B9u, 0x3E3CBCBDu,
    0x3E40C0C1u, 0x3E44C4C5u, 0x3E48C8C9u, 0x3E4CCCCDu, 0x3E50D0D1u, 0x3E54D4D5u, 0x3E58D8D9u, 0x3E5CDCDDu,
    0x3E60E0E1u, 0x3E64E4E5u, 0x3E68E8E9u, 0x3E6CECEDu, 0x3E70F0F1u, 0x3E74F4F5u, 0x3E78F8F9u, 0x3E7CFCFDu,
    0x3E808081u, 0x3E828283u, 0x3E848485u, 0x3E868687u, 0x3E888889u, 0x3E8A8A8Bu, 0x3E8C8C8Du, 0x3E8E8E8Fu,
    0x3E909091u, 0x3E929293u, 0x3E949495u, 0x3E969697u, 0x3E989899u, 0x3E9A9A9Bu, 0x3E9C9C9Du, 0x3E9E9E9Fu,
    0x3EA0A0A1u, 0x3EA2A2A3u, 0x3EA4A4A5u, 0x3EA6A6A7u, 0x3EA8A8A9u, 0x3EAAAAABu, 0x3EACACADu, 0x3EAEAEAFu,
    0x3EB0B0B1u, 0x3EB2B2B3u, 0x3EB4B4B5u, 0x3EB6B6B7u, 0x3EB8B8B9u, 0x3EBABABBu, 0x3EBCBCBDu, 0x3EBEBEBFu,
    0x3EC0C0C1u, 0x3EC2C2C3u, 0x3EC4C4C5u, 0x3EC6C6C7u, 0x3EC8C8C9u, 0x3ECACACBu, 0x3ECCCCCDu, 0x3ECECECFu,
    0x3ED0D0D1u, 0x3ED2D2D3u, 0x3ED4D4D5u, 0x3ED6D6D7u, 0x3ED8D8D9u, 0x3EDADADBu, 0x3EDCDCDDu, 0x3EDEDEDFu,
    0x3EE0E0E1u, 0x3EE2E2E3u, 0x3EE4E4E5u, 0x3EE6E6E7u, 0x3EE8E8E9u, 0x3EEAEAEBu, 0x3EECECEDu, 0x3EEEEEEFu,
    0x3EF0F0F1u, 0x3EF2F2F3u, 0x3EF4F4F5u, 0x3EF6F6F7u, 0x3EF8F8F9u, 0x3EFAFAFBu, 0x3EFCFCFDu, 0x3EFEFEFFu,
    0x3F008081u, 0x3F018182u, 0x3F028283u, 0x3F038384u, 0x3F048485u, 0x3F058586u, 0x3F068687u, 0x3F078788u,
    0x3F088889u, 0x3F09898Au, 0x3F0A8A8Bu, 0x3F0B8B8Cu, 0x3F0C8C8Du, 0x3F0D8D8Eu, 0x3F0E8E8Fu, 0x3F0F8F90u,
    0x3F109091u, 0x3F119192u, 0x3F129293u, 0x3F139394u, 0x3F149495u, 0x3F159596u, 0x3F169697u, 0x3F179798u,
    0x3F189899u, 0x3F19999Au, 0x3F1A9A9Bu, 0x3F1B9B9Cu, 0x3F1C9C9Du, 0x3F1D9D9Eu, 0x3F1E9E9Fu, 0x3F1F9FA0u,
    0x3F20A0A1u, 0x3F21A1A2u, 0x3F22A2A3u, 0x3F23A3A4u, 0x3F24A4A5u, 0x3F25A5A6u, 0x3F26A6A7u, 0x3F27A7A8u,
    0x3F28A8A9u, 0x3F29A9AAu, 0x3F2AAAABu, 0x3F2BABACu, 0x3F2CACADu, 0x3F2DADAEu, 0x3F2EAEAFu, 0x3F2FAFB0u,
    0x3F30B0B1u, 0x3F31B1B2u, 0x3F32B2B3u, 0x3F33B3B4u, 0x3F34B4B5u, 0x3F35B5B6u, 0x3F36B6B7u, 0x3F37B7B8u,
    0x3F38B8B9u, 0x3F39B9BAu, 0x3F3ABABBu, 0x3F3BBBBCu, 0x3F3CBCBDu, 0x3F3DBDBEu, 0x3F3EBEBFu, 0x3F3FBFC0u,
    0x3F40C0C1u, 0x3F41C1C2u, 0x3F42C2C3u, 0x3F43C3C4u, 0x3F44C4C5u, 0x3F45C5C6u, 0x3F46C6C7u, 0x3F47C7C8u,
    0x3F48C8C9u, 0x3F49C9CAu, 0x3F4ACACBu, 0x3F4BCBCCu, 0x3F4CCCCDu, 0x3F4DCDCEu, 0x3F4ECECFu, 0x3F4FCFD0u,
    0x3F50D0D1u, 0x3F51D1D2u, 0x3F52D2D3u, 0x3F53D3D4u, 0x3F54D4D5u, 0x3F55D5D6u, 0x3F56D6D7u, 0x3F57D7D8u,
    0x3F58D8D9u, 0x3F59D9DAu, 0x3F5ADADBu, 0x3F5BDBDCu, 0x3F5CDCDDu, 0x3F5DDDDEu, 0x3F5EDEDFu, 0x3F5FDFE0u,
    0x3F60E0E1u, 0x3F61E1E2u, 0x3F62E2E3u, 0x3F63E3E4u, 0x3F64E4E5u, 0x3F65E5E6u, 0x3F66E6E7u, 0x3F67E7E8u,
    0x3F68E8E9u, 0x3F69E9EAu, 0x3F6AEAEBu, 0x3F6BEBECu, 0x3F6CECEDu, 0x3F6DEDEEu, 0x3F6EEEEFu, 0x3F6FEFF0u,
    0x3F70F0F1u, 0x3F71F1F2u, 0x3F72F2F3u, 0x3F73F3F4u, 0x3F74F4F5u, 0x3F75F5F6u, 0x3F76F6F7u, 0x3F77F7F8u,
    0x3F78F8F9u, 0x3F79F9FAu, 0x3F7AFAFBu, 0x3F7BFBFCu, 0x3F7CFCFDu, 0x3F7DFDFEu, 0x3F7EFEFFu, 0x3F800000u);
float unorm8(uint c) { return uintBitsToFloat(kUnorm8[c & 255u]); }
vec4 unorm8(uvec4 c) { return vec4(unorm8(c.x), unorm8(c.y), unorm8(c.z), unorm8(c.w)); }
uvec4 unpackBytes(uint c) { return uvec4(c & 255u, (c >> 8) & 255u, (c >> 16) & 255u, c >> 24); }

void main()
{
    uint bits = inA.z;
    uint n = bits & 31u;
    uint tri = uint(gl_VertexIndex) / 3u;
    uint corner = uint(gl_VertexIndex) - tri * 3u;
    uint k = tri + 2u; // the strip vertex that completes this triangle

    // A triangle that is not drawn: all three corners at one point outside the view.
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    vColor = vec4(0.0);
    vSTQ = vec3(0.0, 0.0, 1.0);
    vFog = 0.0;
#ifdef PS2X_REC
    vRec = inRec;
#ifdef PS2X_PAIR
    vColorA = vec4(0.0);
    vSTQA = vec3(0.0, 0.0, 1.0);
#endif
#endif
    if (k >= n)
        return;
    // The triangle's three vertices as pc_model.comp left them.
    uint ob = inA.x + (k - 2u) * kOutWords;
    ivec3 xyz[3];
    uint flags[3];
    for (uint j = 0u; j < 3u; ++j)
    {
        uint o = ob + j * kOutWords;
        xyz[j] = ivec3(int(mv[o]), int(mv[o + 1u]), int(mv[o + 2u]));
        flags[j] = mv[o + 3u];
    }
    // The completing vertex' ADC bit: the mesh's own, or set by VU1 when the vertex or one of the two before it is
    // outside the limits.
    bool adc = (flags[2] & 2u) != 0u;
    bool backFaces = (bits & 0x8000000u) != 0u;
    if (adc && !backFaces)
        return;
    adc = adc || ((flags[0] | flags[1] | flags[2]) & 1u) != 0u;
    if (backFaces)
    {
        // The full variants' back faces (the passes at 0x1800): the screen-space cross product of the triangle's
        // normalised edges from the positions as XYZ2 holds them, the winding alternating along the strip; a negative
        // one replaces the vertex' ADC word with the setup's. (The program leaves z out of the strip's first two
        // vertices.)
        precise vec3 v6 = vec3(xyz[0]) / 16.0, v5 = vec3(xyz[1]) / 16.0, v4 = vec3(xyz[2]) / 16.0;
        if (k - 2u < 2u)
            v6.z = 0.0;
        if (k - 1u < 2u)
            v5.z = 0.0;
        precise vec3 e8 = v6 - v5, e7 = v6 - v4;
        precise float len8 = e8.x * e8.x + e8.y * e8.y;
        len8 = len8 + e8.z * e8.z;
        precise float len7 = e7.x * e7.x + e7.y * e7.y;
        len7 = len7 + e7.z * e7.z;
        len8 = abs(len8);
        len7 = abs(len7);
        precise float q8 = len8 == 0.0 ? 3.4028235e38 : 1.0 / sqrt(len8);
        precise float q7 = len7 == 0.0 ? 3.4028235e38 : 1.0 / sqrt(len7);
        e8 = e8 * q8;
        e7 = e7 * q7;
        precise float cz = e7.x * e8.y;
        cz = cz - e8.x * e7.y;
        if ((k & 1u) == 0u)
            cz = -cz;
        if (cz < 0.0)
            adc = (bits & 0x2000000u) != 0u;
    }
    if (adc)
        return;

    // The GS takes 16 bits of X and Y; the positions stay inside the range the CPU marked for the block.
    ivec2 lo = ivec2(inB.y & 0xFFFFu, inB.z & 0xFFFFu), hi = ivec2(inB.y >> 16, inB.z >> 16);
    vec2 g[3];
    vec3 stq[3];
    vec4 color[3];
    for (uint j = 0u; j < 3u; ++j)
    {
        uint o = ob + j * kOutWords;
        g[j] = vec2(clamp(xyz[j].xy & 0xFFFF, lo, hi)) / 16.0;
        stq[j] = uintBitsToFloat(uvec3(mv[o + 4u], mv[o + 5u], mv[o + 6u]));
        color[j] = unorm8(unpackBytes(mv[o + 7u]));
    }

#ifdef PS2X_PAIR
    bool paired = (bits & 0x1000000u) != 0u;
    vec3 stqA[3];
    vec4 colorA[3];
    for (uint j = 0u; j < 3u; ++j)
    {
        uint o = ob + j * kOutWords;
        stqA[j] = uintBitsToFloat(uvec3(mv[o + 8u], mv[o + 9u], mv[o + 10u]));
        colorA[j] = unorm8(unpackBytes(mv[o + 11u]));
    }
#endif

    float S = float((bits >> 12) & 15u);
#ifdef PS2X_PAIR
    if (S > 1.0 && paired) // (the light pass is textured)
    {
        float x1 = g[1].x - g[0].x, y1 = g[1].y - g[0].y, x2 = g[2].x - g[0].x, y2 = g[2].y - g[0].y;
        float det = x1 * y2 - x2 * y1;
        if (abs(det) > 1e-6)
        {
            float d = (0.5 * S - 0.5) / S;
            vec3 a1 = stqA[1] - stqA[0], a2 = stqA[2] - stqA[0];
            vec3 grad = ((a1 * y2 - a2 * y1) + (a2 * x1 - a1 * x2)) / det;
            for (uint j = 0u; j < 3u; ++j)
                stqA[j] -= d * grad;
        }
    }
#endif
    if (S > 1.0 && (bits & 0x800u) != 0u)
    {
        // At a higher resolution the triangle covers the sub-pixels of the GS pixels it covers, and S/T/Q move back by
        // their gradient times the pixels the raster moved (primitive_geometry.cpp, the triangle case).
        float x1 = g[1].x - g[0].x, y1 = g[1].y - g[0].y, x2 = g[2].x - g[0].x, y2 = g[2].y - g[0].y;
        float det = x1 * y2 - x2 * y1;
        if (abs(det) > 1e-6)
        {
            float d = (0.5 * S - 0.5) / S;
            vec3 a1 = stq[1] - stq[0], a2 = stq[2] - stq[0];
            vec3 grad = ((a1 * y2 - a2 * y1) + (a2 * x1 - a1 * x2)) / det;
            for (uint j = 0u; j < 3u; ++j)
                stq[j] -= d * grad;
        }
    }

    vec2 ofs = vec2(inA.w & 0xFFFFu, inA.w >> 16) / 16.0;
    vec2 target = vec2(ivec2(int(inB.x << 16) >> 16, int(inB.x) >> 16));
    vec2 pix = (g[corner] - ofs + target) * S + 0.5;
    float z = min(float(uint(xyz[corner].z)) * uintBitsToFloat(inB.w), 1.0);
#ifdef PS2X_REC
    gl_Position = vec4(pix * pcT.invTargetSize - 1.0, z, 1.0);
#else
    gl_Position = vec4(pix * pc.invTargetSize - 1.0, z, 1.0);
#endif
    vColor = (bits & 0x400u) != 0u ? color[2] : color[corner];
    vSTQ = stq[corner];
#if defined(PS2X_REC) && defined(PS2X_PAIR)
    vColorA = colorA[corner];
    vSTQA = stqA[corner];
#endif
    vFog = unorm8(bits >> 16);
}
