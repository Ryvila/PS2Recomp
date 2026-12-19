#version 450
#extension GL_GOOGLE_include_directive : require
// [legendia] A multitexture pair in one draw (gs/pc/, pairs): the game draws most of its geometry twice, a
// base pass and a lightmap pass blended over it, with the same positions. Binding 0 holds the base pass' vertices
// (as pc_draw.vert), binding 1 the lightmap pass' colour and S/T/Q (pc_draw.frag with PS2X_PAIR blends it in).

layout(location = 0) in vec2 inPos;     // target pixels
layout(location = 1) in float inZ;      // depth in [0, 1] (Z / 2^bits)
layout(location = 2) in vec4 inColor;   // RGBA8 unorm (the GS's raw bytes)
layout(location = 3) in vec3 inSTQ;     // S, T, Q; for FST: U, V in texels and Q = 1
layout(location = 4) in float inFog;    // F / 255
layout(location = 5) in vec4 inColorA;  // the second pass' colour
layout(location = 6) in vec3 inSTQA;    // the second pass' S, T, Q

layout(location = 0) noperspective out vec4 vColor;
layout(location = 1) noperspective out vec3 vSTQ;
layout(location = 2) noperspective out float vFog;
layout(location = 3) noperspective out vec4 vColorA;
layout(location = 4) noperspective out vec3 vSTQA;
#ifdef PS2X_REC
layout(location = 7) in uint inRec;     // [legendia] the primitive's draw record (pc_push.h), with its pair or none
layout(location = 5) flat out uint vRec;
#endif

#include "pc_push.h"

void main()
{
#ifdef PS2X_REC
    gl_Position = vec4(inPos * pcT.invTargetSize - 1.0, inZ, 1.0);
    vRec = inRec;
#else
    gl_Position = vec4(inPos * pc.invTargetSize - 1.0, inZ, 1.0);
#endif
    vColor = inColor;
    vSTQ = inSTQ;
    vFog = inFog;
    vColorA = inColorA;
    vSTQA = inSTQA;
}
