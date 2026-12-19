#version 450
// [legendia] PC renderer: a depth-stencil image's stencil bit 0 set from a colour target's alpha MSB (the GS's
// destination alpha test, DATE: gs/pc/draw/batch.cpp stencilSync). Drawn twice over the image with the stencil op REPLACE:
// reference 1 keeping the pixels whose alpha is >= 0x80, reference 0 keeping the others (no stencil export needed,
// which not every GPU has). a.xy: the colour pixel minus this pixel (image pixels); a.z: the bit this draw keeps.

layout(set = 0, binding = 0) uniform sampler2D uColor;
layout(push_constant, std430) uniform Push
{
    ivec4 a;
} pc;

void main()
{
    float alpha = round(texelFetch(uColor, ivec2(gl_FragCoord.xy) + pc.a.xy, 0).a * 255.0);
    if ((alpha >= 128.0) != (pc.a.z != 0))
        discard;
}
