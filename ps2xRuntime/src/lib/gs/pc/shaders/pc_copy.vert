#version 450
// [legendia] PC renderer: one triangle over the whole target (the scissor picks the pixels), for passes that work per
// pixel of a target image (pc_depthcopy.frag).
void main()
{
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
