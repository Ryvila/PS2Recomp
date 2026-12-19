#version 450
// [legendia] PC renderer: the battle's depth save and restore (gs/pc/fx/fx_depth.cpp runDepthCopy, legendia/native_effects.cpp).
// The game copies its depth buffer into a colour buffer page by page (read as PSMZ32, drawn as PSMCT32 through a work
// page, alpha 0x80 from the vertex colour) and back again; as GS memory both directions keep each pixel's value at its
// own coordinates (the two layout changes of a round trip cancel). Here they are one pass per image pixel:
//   mode 0: colour = the depth's 24 bits as R, G, B, A = 0x80   (save; the source is a depth image)
//   mode 1: depth  = R, G, B of the colour as a 24-bit value     (restore; the source is a colour image; Z32: and A)
// a.xy: the source pixel minus this pixel (image pixels); a.z: mode; a.w: the depth scale's bits (24 or 32).
//
// The star effect's streaks (runStarStreaks, legendia/native_effects.cpp kOpStarStreaks), on buffers of the effect's
// own 256 x 224:
//   mode 2: five layers of the source, each shifted by tap.xy (1/16 pixel) and read with the GS's bilinear weights,
//           times its colour (tap.z: R, G, B) and its weight (tap.w / 128), summed. A layer covers the pixels its
//           shifted 256 x 224 rectangle covers. The source is an image with a.w sub-pixels per pixel, its buffer at
//           a.xy (pixels) in it.
//   mode 3: the source (256 x 224) drawn up over the frame, bilinear: this pixel is at b.xy (pixels) in an image
//           with b.z sub-pixels per pixel; one source pixel is two of the frame's.
//
// The battles' shadows (runShadowList, runShadowSave, legendia/native_effects.cpp), from one depth image into another:
//   mode 8: depth = the depth of uSrc2 (b.xy: its pixel minus this pixel); with b.z set, only where the alpha of
//           uSrc (the frame, a.xy) is under 0x80: a figure's pixels
//
// The end of the battles' shadows (runShadowEnd, legendia/native_effects.cpp kOpShadowEnd):
//   mode 9:  the shadows' layer, 256 x 224 times b.w: the shadows' colour (b.rgb) times the mask's part of 128. The
//            mask is the alpha of uSrc (the buffer at page 0, at a.xy pixels in an image with a.w sub-pixels per
//            pixel). The game's half-size draw reads the mean of 2 x 2 GS pixels (2x, 2x + 1): a layer pixel takes
//            the mean of the mask's sub-pixels it covers (2 * a.w / b.w each way). A value from 0x80 up is a
//            figure's shape and counts as the edge fade at its GS pixel (0x80 inside; down to 0 over tap[1].x from
//            the left and right of the bounds tap[0], tap[1].y from their top, tap[1].z from their bottom; 0
//            outside; all in 1/16 pixel).
//   mode 10: the layer (uSrc, a.w sub-pixels per pixel) laid over the frame, one of the layer's 256 x 224 pixels
//            over two of the frame's, bilinear at every sub-pixel: this pixel is at b.xy (pixels) in an image with
//            b.z sub-pixels per pixel. Written as layer * b.w / 128 over 128 (the blend takes it from the frame
//            times the frame's alpha, 0x80 on the ground and 0 elsewhere); tap[0].x 1: what the first draw's limit
//            of 1.0 cut off.
//
// The end of the field's shadows (runFieldShadow, legendia/native_effects.cpp kOpFieldShadow). Both small buffers
// are 256 x 256 times b.w, in the game's own orientation (mirrored both ways: the game draws the buffer down with
// its texture coordinates running backwards, and up again the same way). GS pixel g of an image is at image pixel
// (g + 0.5) * scale - 0.5; every draw is the game's sprite, bilinear.
//   mode 11: the shadows' buffer (uSrc at a.xy pixels, a.w sub-pixels per pixel; 512 x 448) drawn down: the sprite
//            (-0.5, -0.5)-(255.4375, 255.4375) with S, T from 1 to 0 over a 512 x 512 texture. The first 32 rows
//            are past the buffer's 448 rows: its last row goes on there (a clamped texture).
//   mode 12: nine draws of uSrc (the result of mode 11) one over the other, draw i shifted by tap (1/16 pixel; ten
//            x, y pairs in tap[0..4]; nine use the first four and tap[4].xy) and mixed in by its alpha: As = texel
//            alpha * vertex alpha / 128 (b.x for the first, b.y for the others), C = (Ct - C) * As / 128 + C,
//            A = As. Nothing is under the first draw.
//   mode 13: the result of mode 12 (uSrc, a.w sub-pixels per pixel) over the frame: the sprite (-0.5, -0.5)-
//            (511.4375, 447.4375) with S from 1 to 0 and T from 1 to 0.125 over the 256 x 256. This pixel is at b.xy
//            (pixels) in an image with b.z sub-pixels per pixel. Written: Ct * At / 128, which the blend takes from
//            the frame.
//
// The field's haze (runHaze, legendia/native_effects.cpp kOpHaze).
//   mode 15: the small picture, 256 x 224 at any resolution: the frame (uSrc at a.xy pixels, a.w sub-pixels per
//            pixel) drawn down, a pixel the mean of the frame's two by two pixels (the game's bilinear sprite at
//            half a texel, cut off), and moved through the wobble's table: pixel (x, y) of a 16 x 16 tile takes the
//            pixel a row up or down, or its own (two bits a place, row y of a tile in tap[y / 4][y % 4]).
//   mode 16: that (uSrc) drawn up over the frame: eight strips of S, T 0 to 32, 224 over 64 x 448 pixels each, so
//            u = x / 2, bilinear. This pixel is at b.xy (pixels) in an image with b.z sub-pixels per pixel. Only
//            where the frame's alpha is 0x80 or more (DATE): read from the frame as it was (uSrc2, 512 x 448 times
//            b.z, the frame's own pixels from its first on).
//
// The frame's tint (runTint, kOpTint).
//   mode 17: the frame as it was (uSrc, this pixel minus a.xy) times the colour b.rgb over 128, cut off.
//
// The glow (runGlow, kOpGlow). The small buffers are the game's sizes at any resolution; a.xy is where the source
// buffer starts in uSrc and tap[0].xy its size, tap[0].zw where the buffer written starts in its image.
//   mode 18: the frame (uSrc at a.xy pixels, a.w sub-pixels per pixel) drawn down to 256 x 224, a pixel the mean
//            of the frame's two by two (the game's bilinear sprite at half a texel, cut off), less b.x; with b.y
//            only where that mean's alpha is 0x80 or more (the game's alpha test), else 0.
//   mode 19: a buffer drawn down to half its size and moved by b.z / 16 pixels: the game's four sprites, one the
//            picture and three its first row, first column and first pixel drawn out over the margin; S, T twice
//            the pixel (plus tap[1].x / 16), so each pixel is the mean of two texels each way.
//   mode 20: a blur step: the buffer read b.xy pixels further on at half a texel (the mean of four), mixed half
//            and half with the pixel itself: C = Cd + ((Cs - Cd) * 0x40 >> 7).
//   mode 21: the 128 x 112 buffer (uSrc at 0, 0) and the 64 x 56 one (at 128, 0) drawn up over the frame, bilinear:
//            a quarter and an eighth of the pixel (the second from texel 1.5 on), times b.x and b.y over 128; their
//            sum, which the blend adds to the frame. This pixel is at a.xy (pixels) in an image with a.w
//            sub-pixels per pixel.
//   mode 22: the same two mixed into the frame as it was (uSrc2, the frame's own pixels from its first on), one
//            after the other: C = Cd + ((Cs - Cd) * weight >> 7).
//
// The soft focus (runFocus, kOpFocus), with the glow's modes 18 to 20 for its small buffers.
//   mode 23: the 128 x 112 buffer (uSrc at 0, 0) drawn up, bilinear at a quarter of the pixel, mixed into the frame
//            (uSrc2, this picture's first pixel at a.xy pixels in it, a.w sub-pixels per pixel) by the frame's
//            alpha: C = Cd + ((Cs - Cd) * Ad >> 7). The image written starts at the frame's first pixel.
//
// The battle transition's blur step (runFreezeBlur, kOpFreezeBlur), with mode 18 for the way down.
//   mode 18 with b.z set, mode 25 and mode 26 weight their four texels as gsBilinear does.
//   mode 25: a 256 x 224 buffer copied with a shift: each pixel the mean of the four at this pixel + b.xy - (0 or 1).
//   mode 26: the 256 x 224 buffer (uSrc) drawn up to twice its size over the picture, bilinear (S = 1 + X * 255 /
//            512, T = 1 + Y * 223 / 448), mixed into the copy of the picture (uSrc2, this pixel minus a.xy) by
//            b.x: C = Cd + ((Cs - Cd) * b.x >> 7). a.w: sub-pixels per pixel.
//
// The star effect's first step (runStarDown, kOpStarDown).
//   mode 27: the frame (uSrc; its place a.xy in GS pixels, a.w sub-pixels per pixel) down to 256 x 224 as the
//            game's twelve sprites give it, in the GS's arithmetic, a GS pixel of the frame being the mean of its
//            sub-pixels: the mean of two by two; minus the same four pixels down and right times b.x / 128; minus
//            the reading with the wrapped coordinates times b.x / 128 (the frame's last row; see native_effects.cpp).
//   mode 28: a 256 x 224 image (uSrc) laid into a target at a.xy (sub-pixels), a.w sub-pixels per pixel.
const ivec2 kStreakLast = ivec2(255, 223);

layout(set = 0, binding = 0) uniform sampler2D uSrc;
layout(set = 0, binding = 1) uniform sampler2D uSrc2;
layout(location = 0) out vec4 outColor;
layout(push_constant, std430) uniform Push
{
    ivec4 a;
    ivec4 b;
    ivec4 tap[5];
} pc;

ivec3 streakTexel(ivec2 t)
{
    t = clamp(t, ivec2(0), kStreakLast);
    return ivec3(round(texelFetch(uSrc, (t + pc.a.xy) * pc.a.w + pc.a.w / 2, 0).rgb * 255.0));
}

// A texel of one of the streaks' results kept one under the other in uSrc (`o`: where that one starts).
ivec3 streakRow(ivec2 t, ivec2 o)
{
    return ivec3(round(texelFetch(uSrc, clamp(t, ivec2(0), kStreakLast) + o, 0).rgb * 255.0));
}

// uSrc at texel-space coordinate tc (GS pixels of a buffer `scale` sub-pixels per pixel at `at` pixels in the image,
// `size` pixels large), bilinear, clamped to the buffer: 0-255 a channel. At scale 1 as the GS does it (weights of
// 4 bits, cut off); above it the sub-pixels' own weights, rounded.
vec4 fieldTexel(sampler2D src, vec2 tc, ivec2 at, ivec2 size, int scale)
{
    vec2 p = (tc + 0.5) * float(scale) - 0.5;
    if (scale == 1)
        p = floor(p * 16.0 + 0.03125) / 16.0; // (the GS's weights: 4 fractional bits, as pc_draw.frag sampleTexture)
    ivec2 i0 = ivec2(floor(p)), last = size * scale - 1;
    vec2 f = p - floor(p);
    ivec2 o = at * scale;
    vec4 t00 = texelFetch(src, o + clamp(i0, ivec2(0), last), 0), t10 = texelFetch(src, o + clamp(i0 + ivec2(1, 0), ivec2(0), last), 0);
    vec4 t01 = texelFetch(src, o + clamp(i0 + ivec2(0, 1), ivec2(0), last), 0), t11 = texelFetch(src, o + clamp(i0 + ivec2(1, 1), ivec2(0), last), 0);
    return floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y) * 255.0 + (scale == 1 ? 1.0 / 1024.0 : 0.5));
}

// Four texels (0-255 a channel) weighted as the GS's bilinear filter does it, by PCSX2's software renderer: first
// along the row, then between the rows, each step cut off (a + ((b - a) * f >> 4)). One cut-off of the whole
// weighting, as the other passes here have it, loses a quarter of what this does; in a picture that is filtered
// again every frame (the transition's blur) that is what made it 10 steps too bright after twenty rounds.
vec3 gsBilinear(vec3 t00, vec3 t10, vec3 t01, vec3 t11, vec2 f)
{
    vec3 top = t00 + floor((t10 - t00) * f.x + 1.0 / 1024.0), bottom = t01 + floor((t11 - t01) * f.x + 1.0 / 1024.0);
    return top + floor((bottom - top) * f.y + 1.0 / 1024.0);
}

// A buffer of a glow image (at `at`, `size` pixels) at texel-space coordinate tc, bilinear, clamped to the buffer:
// 0-255 a channel. gs: the GS's weights of 4 bits and its cut-off; else the weights as they are, rounded.
vec3 glowTexel(sampler2D src, vec2 tc, ivec2 at, ivec2 size, bool gs)
{
    vec2 p = gs ? floor(tc * 16.0 + 0.03125) / 16.0 : tc;
    ivec2 i0 = ivec2(floor(p)), last = size - 1;
    vec2 f = p - floor(p);
    vec3 t00 = texelFetch(src, at + clamp(i0, ivec2(0), last), 0).rgb, t10 = texelFetch(src, at + clamp(i0 + ivec2(1, 0), ivec2(0), last), 0).rgb;
    vec3 t01 = texelFetch(src, at + clamp(i0 + ivec2(0, 1), ivec2(0), last), 0).rgb, t11 = texelFetch(src, at + clamp(i0 + ivec2(1, 1), ivec2(0), last), 0).rgb;
    return floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y) * 255.0 + (gs ? 1.0 / 1024.0 : 0.5));
}

// A GS pixel of the frame (mode 27): the mean of its sub-pixels; the texture's clamp is 0..511, 0..447.
vec3 starFramePixel(ivec2 g)
{
    int S = pc.a.w;
    ivec2 o = (clamp(g, ivec2(0), ivec2(511, 447)) + pc.a.xy) * S;
    vec3 sum = vec3(0.0);
    for (int j = 0; j < S; ++j)
        for (int i = 0; i < S; ++i)
            sum += texelFetch(uSrc, o + ivec2(i, j), 0).rgb;
    return floor(sum * (255.0 / float(S * S)) + 0.5);
}

// The frame read as the GS reads a texture, bilinear: t in sixteenths of a texel, the half texel already taken off.
vec3 starFrameTexel(ivec2 t)
{
    ivec2 i0 = t >> 4;
    vec2 f = vec2(t & 15) / 16.0;
    vec3 top = mix(starFramePixel(i0), starFramePixel(i0 + ivec2(1, 0)), f.x);
    vec3 bottom = mix(starFramePixel(i0 + ivec2(0, 1)), starFramePixel(i0 + ivec2(1, 1)), f.x);
    return floor(mix(top, bottom, f.y) + 1.0 / 1024.0);
}

void main()
{
    if (pc.a.z >= 33 && pc.a.z <= 36)
    {
        // The star effect's chain on its own 256 x 224 image (gs/pc/fx/fx_star.cpp starBright, fx_screen.cpp runBufferMax,
        // runStarNorm, starFlush). uSrc: the image before the step.
        //   mode 33: the bright pass: uSrc2 the library's tables (a row each: 2, 3 and 0):
        //            rgb = table0[min(2 * min(table2[r].r + table3[g].r, 255), 255)].rgb, plus the grey b.x.
        //   mode 34: the game's "maximum" of the buffer (FUN_0014fad0; pc_draw.frag fxBufferMax says why these
        //            twelve pixels of each of the 4 x 7 pages) into one pixel, and in its alpha what the game looks
        //            up with it: table 0's alpha at the maximum's red.
        //   mode 35: the normalisation: uSrc2 that pixel. rgb = max(max(rgb - FIX, 0) - (grey * A >> 7), 0) with
        //            FIX b.x, grey b.y and A the pixel's alpha; black in the last four columns and rows; alpha A.
        //   mode 36: the image laid into a target with a.w sub-pixels per pixel at a.xy, its alpha too.
        ivec2 at = ivec2(gl_FragCoord.xy);
        if (pc.a.z == 33)
        {
            ivec4 c = ivec4(round(texelFetch(uSrc, at, 0) * 255.0));
            int s = min(int(round(texelFetch(uSrc2, ivec2(c.r, 0), 0).r * 255.0)) + int(round(texelFetch(uSrc2, ivec2(c.g, 1), 0).r * 255.0)), 255);
            ivec3 o = ivec3(round(texelFetch(uSrc2, ivec2(min(2 * s, 255), 2), 0).rgb * 255.0));
            outColor = vec4(vec3(min(o + pc.b.x, 255)) / 255.0, float(c.a) / 255.0);
        }
        else if (pc.a.z == 34)
        {
            const ivec2 pos[10] = ivec2[10](ivec2(0, 1), ivec2(0, 2), ivec2(0, 4), ivec2(0, 8), ivec2(1, 0), ivec2(2, 0), ivec2(4, 0),
                                            ivec2(8, 0), ivec2(16, 0), ivec2(32, 0));
            ivec3 m = ivec3(0), a = ivec3(0), b = ivec3(0);
            for (int ky = 0; ky < 7; ++ky)
                for (int kx = 0; kx < 4; ++kx)
                {
                    ivec2 page = ivec2(kx * 64, ky * 32);
                    for (int i = 0; i < 10; ++i)
                        m = max(m, ivec3(round(texelFetch(uSrc, page + pos[i], 0).rgb * 255.0)));
                    a = max(a, ivec3(round(texelFetch(uSrc, page + ivec2(32, 16), 0).rgb * 255.0)));
                    b = max(b, ivec3(round(texelFetch(uSrc, page + ivec2(0, 16), 0).rgb * 255.0)));
                }
            m = max(m, abs(a - b));
            outColor = vec4(vec3(m) / 255.0, texelFetch(uSrc2, ivec2(m.r, 2), 0).a);
        }
        else if (pc.a.z == 35)
        {
            ivec3 c = ivec3(round(texelFetch(uSrc, at, 0).rgb * 255.0));
            float al = texelFetch(uSrc2, ivec2(0, 0), 0).a;
            int A = int(round(al * 255.0));
            c = max(max(c - pc.b.x, 0) - ((pc.b.y * A) >> 7), 0);
            if (at.x >= 252 || at.y >= 220)
                c = ivec3(0);
            outColor = vec4(vec3(c) / 255.0, al);
        }
        else
            outColor = texelFetch(uSrc, (at - pc.a.xy) / pc.a.w, 0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z >= 30 && pc.a.z <= 32)
    {
        // The field's mist (gs/pc/fx/fx_mist.cpp mistPass, legendia/native_effects.cpp kOpMist). uSrc2: four tables
        // of 256, a row each (the library's tables 6, 7, 0x10 and 0x11). The density of a pixel: its depth's (uSrc,
        // a.w the scale's float bits) second and third bytes through tables 6 and 7, added, that through table 0x10:
        // its alpha, times the level b.x over 128.
        //   mode 30: the work buffer: R = the density, G = 0, A = table 0x10's alpha.
        //   mode 31: the frame from the work buffer (uSrc): its R, raised by a weight's part of it (b.y bit 0; the
        //            weight: table 0x11's alpha at the buffer's G with b.y bit 1, else the buffer's alpha), through
        //            table 0x11: mixed over the frame by that entry's alpha.
        //   mode 32: the frame from the depth: the density through table 0x11, mixed over the frame.
        ivec2 at = ivec2(gl_FragCoord.xy) + pc.a.xy;
        int r, a = 0;
        if (pc.a.z == 31)
        {
            ivec4 w = ivec4(round(texelFetch(uSrc, at, 0) * 255.0));
            r = w.r;
            int ad = (pc.b.y & 2) != 0 ? int(round(texelFetch(uSrc2, ivec2(w.g, 3), 0).a * 255.0)) : w.a;
            if ((pc.b.y & 1) != 0)
                r = min(r + ((r * ad) >> 7), 255);
        }
        else
        {
            uint z = uint(round(texelFetch(uSrc, at, 0).r * intBitsToFloat(pc.a.w)));
            int s = min(int(round(texelFetch(uSrc2, ivec2(int((z >> 8) & 255u), 0), 0).r * 255.0)) +
                        int(round(texelFetch(uSrc2, ivec2(int((z >> 16) & 255u), 1), 0).r * 255.0)), 255);
            a = int(round(texelFetch(uSrc2, ivec2(s, 2), 0).a * 255.0));
            r = min((pc.b.x * a) >> 7, 255);
        }
        if (pc.a.z == 30)
            outColor = vec4(float(r) / 255.0, 0.0, 0.0, float(a) / 255.0);
        else
        {
            // (As the library's pass was drawn: Cs * As cut off, the blend takes the rest from the frame.)
            vec4 e = round(texelFetch(uSrc2, ivec2(r, 3), 0) * 255.0);
            float f = e.a / 128.0;
            outColor = vec4(min(floor(e.rgb * f), 255.0) / 255.0, min(f, 1.0));
        }
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 27)
    {
        ivec2 p = ivec2(gl_FragCoord.xy);
        int strip = p.x >> 6, xr = p.x & 63;
        float k = float(pc.b.x) / 128.0;
        vec3 c = starFrameTexel(32 * p + 8);
        c = max(c - ceil(starFrameTexel(32 * p + 72) * k - 1.0 / 1024.0), 0.0);
        // (The third sprite of each strip: U from (128 * strip - 3) * 16 as 14 unsigned bits, to (128 * (strip + 1) -
        // 3) * 16 over 64 pixels: 32 a pixel, in the first strip -224 a pixel from 0x3FD0. V from 0x3FD0 or more
        // down to 0x1BD0 over 224 rows: past the clamp in every row, so the frame's last row.)
        int u = strip == 0 ? 0x3FD0 - 224 * xr : (128 * strip - 3) * 16 + 32 * xr;
        c = max(c - ceil(starFrameTexel(ivec2(u - 8, 447 * 16)) * k - 1.0 / 1024.0), 0.0);
        outColor = vec4(c / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 28)
    {
        outColor = vec4(texelFetch(uSrc, (ivec2(gl_FragCoord.xy) - pc.a.xy) / pc.a.w, 0).rgb, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 18)
    {
        int S = pc.a.w;
        ivec2 o = (2 * ivec2(gl_FragCoord.xy) + pc.a.xy) * S;
        vec4 sum = vec4(0.0);
        for (int j = 0; j < 2 * S; ++j)
            for (int i = 0; i < 2 * S; ++i)
                sum += texelFetch(uSrc, o + ivec2(i, j), 0);
        if (pc.b.z != 0)
        {
            // (b.z: the transition's blur; the four GS pixels' means weighted as the GS does it, at any resolution)
            vec3 q[4];
            for (int k = 0; k < 4; ++k)
            {
                vec3 m = vec3(0.0);
                for (int j = 0; j < S; ++j)
                    for (int i = 0; i < S; ++i)
                        m += texelFetch(uSrc, o + ivec2((k & 1) * S + i, (k >> 1) * S + j), 0).rgb;
                q[k] = floor(m * (255.0 / float(S * S)) + 0.5); // (whole steps, as the GS's texels are: the cut-offs then lose what the GS's lose)
            }
            outColor = vec4(gsBilinear(q[0], q[1], q[2], q[3], vec2(0.5)) / 255.0, 1.0);
            gl_FragDepth = gl_FragCoord.z;
            return;
        }
        sum = floor(sum * (255.0 / float(4 * S * S)) + (S == 1 ? 1.0 / 64.0 : 0.5));
        if (pc.b.y != 0 && sum.a < 127.5)
            sum.rgb = vec3(0.0);
        outColor = vec4(max(sum.rgb - float(pc.b.x), 0.0) / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 19)
    {
        vec2 p = vec2(ivec2(gl_FragCoord.xy) - pc.tap[0].zw);
        vec2 tc = max(2.0 * (p - float(pc.b.z) / 16.0), 0.0) - 0.5 + float(pc.tap[1].x) / 16.0;
        outColor = vec4(glowTexel(uSrc, tc, pc.a.xy, pc.tap[0].xy, true) / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 20)
    {
        ivec2 p = ivec2(gl_FragCoord.xy) - pc.tap[0].zw;
        vec3 cs = glowTexel(uSrc, vec2(p + pc.b.xy) - 0.5, pc.a.xy, pc.tap[0].xy, true);
        vec3 cd = round(texelFetch(uSrc, pc.a.xy + p, 0).rgb * 255.0);
        outColor = vec4((cd + floor((cs - cd) * 0.5)) / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 25)
    {
        // (The game's texture clamp starts at 1, not 0: the first column and row are never read.)
        ivec2 i0 = ivec2(gl_FragCoord.xy) + pc.b.xy - 1;
        vec3 q[4];
        for (int k = 0; k < 4; ++k)
            q[k] = round(texelFetch(uSrc, clamp(i0 + ivec2(k & 1, k >> 1), ivec2(1), ivec2(255, 223)), 0).rgb * 255.0);
        outColor = vec4(gsBilinear(q[0], q[1], q[2], q[3], vec2(0.5)) / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 26)
    {
        vec2 g = (gl_FragCoord.xy - vec2(pc.a.xy)) / float(pc.a.w) - 0.5;
        // (The GS's weights of 4 bits at every resolution, a sub-pixel's from its own place: at 4 sub-pixels a pixel
        // they are two sixteenths apart. Finer weights lose more in the cut-offs than the GS does.)
        vec2 tc = 0.5 + g * vec2(255.0 / 512.0, 223.0 / 448.0);
        vec2 p = floor(tc * 16.0 + 0.03125) / 16.0;
        ivec2 i0 = ivec2(floor(p));
        vec3 q[4];
        for (int k = 0; k < 4; ++k)
            q[k] = round(texelFetch(uSrc, clamp(i0 + ivec2(k & 1, k >> 1), ivec2(0), ivec2(255, 223)), 0).rgb * 255.0);
        vec3 cs = gsBilinear(q[0], q[1], q[2], q[3], p - floor(p));
        vec3 d = round(texelFetch(uSrc2, ivec2(gl_FragCoord.xy) - pc.a.xy, 0).rgb * 255.0);
        outColor = vec4((d + floor((cs - d) * float(pc.b.x) / 128.0)) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 23)
    {
        vec2 g = gl_FragCoord.xy / float(pc.a.w) - 0.5;
        vec3 cs = glowTexel(uSrc, g * 0.25 - 0.5, ivec2(0), ivec2(128, 112), pc.a.w == 1);
        vec4 d = round(texelFetch(uSrc2, ivec2(gl_FragCoord.xy) + pc.a.xy * pc.a.w, 0) * 255.0);
        outColor = vec4(clamp(d.rgb + floor((cs - d.rgb) * d.a / 128.0), 0.0, 255.0) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 21 || pc.a.z == 22)
    {
        bool gs = pc.a.w == 1;
        vec2 g = gl_FragCoord.xy / float(pc.a.w) - 0.5 - vec2(pc.a.xy);
        vec3 c1 = glowTexel(uSrc, g * 0.25 - 0.5, ivec2(0), ivec2(128, 112), gs);
        vec3 c2 = glowTexel(uSrc, g * 0.125 + 1.0, ivec2(128, 0), ivec2(64, 56), gs);
        gl_FragDepth = gl_FragCoord.z;
        if (pc.a.z == 21)
        {
            outColor = vec4(min(floor(c1 * float(pc.b.x) / 128.0) + floor(c2 * float(pc.b.y) / 128.0), 255.0) / 255.0, 0.0);
            return;
        }
        vec3 cd = round(texelFetch(uSrc2, ivec2(gl_FragCoord.xy) - pc.a.xy * pc.a.w, 0).rgb * 255.0);
        cd += floor((c1 - cd) * float(pc.b.x) / 128.0);
        cd += floor((c2 - cd) * float(pc.b.y) / 128.0);
        outColor = vec4(cd / 255.0, 0.0);
        return;
    }
    if (pc.a.z == 11)
    {
        vec2 g = gl_FragCoord.xy / float(pc.b.w) - 0.5;
        gl_FragDepth = gl_FragCoord.z;
        vec2 tc = (1.0 - (g + 0.5) / 255.9375) * 512.0 - 0.5;
        outColor = fieldTexel(uSrc, tc, pc.a.xy, ivec2(512, 448), pc.a.w) / 255.0;
        return;
    }
    if (pc.a.z == 12)
    {
        int L = pc.b.w;
        vec2 g = gl_FragCoord.xy / float(L) - 0.5;
        vec3 c = vec3(0.0); // (nothing is under the first draw)
        float a = 0.0;
        for (int i = 0; i < 9; ++i)
        {
            vec2 d = vec2(pc.tap[i / 2][2 * (i & 1)], pc.tap[i / 2][2 * (i & 1) + 1]) / 16.0;
            vec2 r = g + 0.5 - d;
            // (The game's sprites are 255.9375 or 256 pixels wide and high: tap[4].z, two bits a draw.)
            vec2 size = mix(vec2(255.9375), vec2(256.0), vec2((pc.tap[4].z >> (2 * i)) & 1, (pc.tap[4].z >> (2 * i + 1)) & 1));
            if (r.x < 0.0 || r.y < 0.0 || r.x >= size.x || r.y >= size.y)
                continue;
            vec4 t = fieldTexel(uSrc, r * (256.0 / size) - 0.5, ivec2(0), ivec2(256), L);
            a = floor(t.a * float(i == 0 ? pc.b.x : pc.b.y) / 128.0);
            // (As the other blended draws go, pc_draw.frag mode 2: Cs * As cut off in the shader, the rest the card's
            // blend, rounded to the nearest step; a half goes down, which is what the card's blend gave for these
            // draws in all but a few hundred pixels of a picture.)
            float al = a / 128.0;
            c = ceil(floor(t.rgb * al) + c * (1.0 - al) - 0.5);
        }
        outColor = vec4(c, a) / 255.0;
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 13)
    {
        vec2 g = gl_FragCoord.xy / float(pc.b.z) - 0.5 - vec2(pc.b.xy);
        vec2 st = vec2(1.0 - (g.x + 0.5) / 511.9375, 1.0 - 0.875 * (g.y + 0.5) / 447.9375);
        vec4 t = fieldTexel(uSrc, st * 256.0 - 0.5, ivec2(0), ivec2(256), pc.a.w);
        outColor = vec4(floor(t.rgb * t.a / 128.0) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 17)
    {
        vec3 c = round(texelFetch(uSrc, ivec2(gl_FragCoord.xy) - pc.a.xy, 0).rgb * 255.0);
        outColor = vec4(min(floor(c * vec3(pc.b.rgb) / 128.0), 255.0) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 15)
    {
        ivec2 p = ivec2(gl_FragCoord.xy), q = p & 15;
        int dy = ((pc.tap[q.y >> 2][q.y & 3] >> (2 * q.x)) & 3) - 1;
        int S = pc.a.w;
        ivec2 o = (2 * ivec2(p.x, p.y + dy) + pc.a.xy) * S;
        vec3 sum = vec3(0.0);
        for (int j = 0; j < 2 * S; ++j)
            for (int i = 0; i < 2 * S; ++i)
                sum += texelFetch(uSrc, o + ivec2(i, j), 0).rgb;
        sum *= 255.0 / float(4 * S * S);
        outColor = vec4(floor(sum + (S == 1 ? 1.0 / 64.0 : 0.5)) / 255.0, 1.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 16)
    {
        if (texelFetch(uSrc2, ivec2(gl_FragCoord.xy) - pc.b.xy * pc.b.z, 0).a * 255.0 < 127.5)
            discard;
        vec2 g = gl_FragCoord.xy / float(pc.b.z) - 0.5 - vec2(pc.b.xy);
        outColor = vec4(fieldTexel(uSrc, g * 0.5 - 0.5, ivec2(0), ivec2(256, 224), 1).rgb / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 2)
    {
        ivec2 p = ivec2(gl_FragCoord.xy);
        ivec3 sum = ivec3(0);
        for (int i = 0; i < 5; ++i)
        {
            ivec2 t = p * 16 - pc.tap[i].xy; // the texel position in 1/16 (the sprite maps one texel to one pixel)
            if (t.x < 0 || t.y < 0 || t.x >= 4096 || t.y >= 3584)
                continue;
            ivec2 i0 = t >> 4, f = t & 15;
            ivec3 top = streakTexel(i0) * (16 - f.x) + streakTexel(i0 + ivec2(1, 0)) * f.x;
            ivec3 bottom = streakTexel(i0 + ivec2(0, 1)) * (16 - f.x) + streakTexel(i0 + ivec2(1, 1)) * f.x;
            ivec3 ct = (top * (16 - f.y) + bottom * f.y) >> 8;
            ivec3 cv = ivec3(pc.tap[i].z & 255, (pc.tap[i].z >> 8) & 255, (pc.tap[i].z >> 16) & 255);
            sum += (min((ct * cv) >> 7, ivec3(255)) * pc.tap[i].w) >> 7;
        }
        outColor = vec4(vec3(min(sum, ivec3(255))) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 3)
    {
        vec2 tc = (gl_FragCoord.xy / float(pc.b.z) - vec2(pc.b.xy)) * 0.5 - 0.5;
        ivec2 i0 = ivec2(floor(tc));
        vec2 f = tc - floor(tc);
        vec3 top = mix(vec3(streakTexel(i0)), vec3(streakTexel(i0 + ivec2(1, 0))), f.x);
        vec3 bottom = mix(vec3(streakTexel(i0 + ivec2(0, 1))), vec3(streakTexel(i0 + ivec2(1, 1))), f.x);
        outColor = vec4(floor(mix(top, bottom, f.y) + 1.0 / 1024.0) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 29)
    {
        // The streaks' six directions over the frame at once: uSrc holds their results one under the other
        // (256 x 224 each), each is filtered and cut off as mode 3 does it and the sum is added. Adding them one by
        // one with a saturating add gives the same number.
        vec2 tc = (gl_FragCoord.xy / float(pc.b.z) - vec2(pc.b.xy)) * 0.5 - 0.5;
        ivec2 i0 = ivec2(floor(tc));
        vec2 f = tc - floor(tc);
        vec3 sum = vec3(0.0);
        for (int d = 0; d < 6; ++d)
        {
            ivec2 o = ivec2(0, 224 * d);
            vec3 top = mix(vec3(streakRow(i0, o)), vec3(streakRow(i0 + ivec2(1, 0), o)), f.x);
            vec3 bottom = mix(vec3(streakRow(i0 + ivec2(0, 1), o)), vec3(streakRow(i0 + ivec2(1, 1), o)), f.x);
            sum += floor(mix(top, bottom, f.y) + 1.0 / 1024.0);
        }
        outColor = vec4(min(sum, vec3(255.0)) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 9)
    {
        int S = pc.a.w, n = 2 * S / pc.b.w;
        ivec2 base = ivec2(gl_FragCoord.xy) * n;
        float sum = 0.0;
        for (int sy = 0; sy < n; ++sy)
            for (int sx = 0; sx < n; ++sx)
            {
                ivec2 h = base + ivec2(sx, sy);
                float m = round(texelFetch(uSrc, h + pc.a.xy * S, 0).a * 255.0);
                if (m >= 128.0)
                {
                    ivec2 q = (h / S) * 16;
                    float f = 0.0;
                    if (q.x >= pc.tap[0].x && q.x < pc.tap[0].z && q.y >= pc.tap[0].y && q.y < pc.tap[0].w)
                    {
                        f = 1.0;
                        if (pc.tap[1].x > 0)
                            f = min(f, float(min(q.x - pc.tap[0].x, pc.tap[0].z - q.x)) / float(pc.tap[1].x));
                        if (pc.tap[1].y > 0)
                            f = min(f, float(q.y - pc.tap[0].y) / float(pc.tap[1].y));
                        if (pc.tap[1].z > 0)
                            f = min(f, float(pc.tap[0].w - q.y) / float(pc.tap[1].z));
                    }
                    m = floor(f * 128.0 + 0.5);
                }
                sum += m;
            }
        float m = floor(sum / float(n * n) + 1.0 / 1024.0);
        outColor = vec4(floor(vec3(pc.b.rgb) * m / 128.0) / 255.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    if (pc.a.z == 10)
    {
        ivec2 last = ivec2(256, 224) * pc.a.w - 1;
        vec2 tc = (gl_FragCoord.xy / float(pc.b.z) - 0.5 - vec2(pc.b.xy)) * 0.5 * float(pc.a.w) - 0.5;
        ivec2 i0 = ivec2(floor(tc));
        vec2 f = tc - floor(tc);
        vec3 t00 = texelFetch(uSrc, clamp(i0, ivec2(0), last), 0).rgb, t10 = texelFetch(uSrc, clamp(i0 + ivec2(1, 0), ivec2(0), last), 0).rgb;
        vec3 t01 = texelFetch(uSrc, clamp(i0 + ivec2(0, 1), ivec2(0), last), 0).rgb, t11 = texelFetch(uSrc, clamp(i0 + ivec2(1, 1), ivec2(0), last), 0).rgb;
        vec3 c = floor(mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y) * 255.0 + 1.0 / 1024.0);
        c = floor(c * float(pc.b.w) / 128.0);
        outColor = vec4((pc.tap[0].x == 0 ? min(c, vec3(128.0)) : max(c - 128.0, vec3(0.0))) / 128.0, 0.0);
        gl_FragDepth = gl_FragCoord.z;
        return;
    }
    vec4 v = texelFetch(uSrc, ivec2(gl_FragCoord.xy) + pc.a.xy, 0);
    if (pc.a.z == 8)
    {
        if (pc.b.z != 0 && v.a * 255.0 >= 127.5)
            discard;
        outColor = vec4(0.0);
        gl_FragDepth = texelFetch(uSrc2, ivec2(gl_FragCoord.xy) + pc.b.xy, 0).r;
        return;
    }
    if (pc.a.z == 0)
    {
        // As the write-back reads a depth image (pc_vram.comp mode 1).
        float scale = pc.a.w == 32 ? 4294967296.0 : 16777216.0;
        float z = floor(v.r * scale + 0.5);
        uint u = pc.a.w == 32 ? (v.r >= 1.0 ? 0xFFFFFFFFu : uint(min(z, 4294967040.0))) : uint(min(z, scale - 1.0));
        outColor = vec4(float(u & 255u), float((u >> 8) & 255u), float((u >> 16) & 255u), 128.0) / 255.0;
        gl_FragDepth = gl_FragCoord.z;
    }
    else
    {
        // As a page load fills a depth image (pc_vram.comp mode 6): the value over the scale.
        uvec4 c = uvec4(round(v * 255.0));
        uint u = c.r | (c.g << 8) | (c.b << 16) | (pc.a.w == 32 ? c.a << 24 : 0u); // Z32 keeps the colour's top byte
        float scale = pc.a.w == 32 ? 4294967296.0 : 16777216.0;
        outColor = v;
        gl_FragDepth = float(u) / scale;
    }
}
