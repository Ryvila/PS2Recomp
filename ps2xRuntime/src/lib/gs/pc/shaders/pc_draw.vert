#version 450
#extension GL_GOOGLE_include_directive : require
// [legendia] PC renderer (docs/plan.md phase 4, gs/pc/): GS primitives' vertices, already in the target's
// pixel space (XYOFFSET removed, render scale applied on the host side). Colours, S/T/Q and fog are interpolated
// linearly in screen space and S/T divided by Q per pixel, as the GS does (noperspective). Flat shading is done on the
// host (every vertex gets the provoking vertex's colour).

layout(location = 0) in vec2 inPos;     // target pixels
layout(location = 1) in float inZ;      // depth in [0, 1] (Z / 2^bits)
layout(location = 2) in vec4 inColor;   // RGBA8 unorm (the GS's raw bytes)
layout(location = 3) in vec3 inSTQ;     // S, T, Q; for FST: U, V in texels and Q = 1
layout(location = 4) in float inFog;    // F / 255

layout(location = 0) noperspective out vec4 vColor;
layout(location = 1) noperspective out vec3 vSTQ;
layout(location = 2) noperspective out float vFog;
#ifdef PS2X_REC
layout(location = 5) in uint inRec;     // [legendia] the primitive's draw record (pc_push.h)
layout(location = 3) flat out uint vRec;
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
}
