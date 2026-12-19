#version 450
// [legendia] An icon over the presented frame (gs_parallel_present.cpp, present: the random-encounters-off icon). Drawn
// with pc_copy.vert's full triangle, the scissor on the icon's rectangle; blended over the frame by its alpha.
layout(set = 0, binding = 0) uniform sampler2D icon;
layout(push_constant) uniform Push
{
    vec4 rect; // the icon's top-left corner in the target (pixels), and 1 / its width and height
} p;
layout(location = 0) out vec4 o;
void main()
{
    o = texture(icon, (gl_FragCoord.xy - p.rect.xy) * p.rect.zw);
}
