// A primitive's geometry: the pixels it can cover and the texels it reads (GSPrimGeom), and its vertices in the
// renderer's own format. The scalar functions handle any primitive; the AVX2 ones eight triangles or sprites at a time.
#pragma once

#include "../common.h"

namespace ps2x::pc_renderer
{
void pcPrimGeometry(const GSDrawState &st, const GSVertex *v, int n, uint32_t scale, GSPrimGeom &g);
void pcTexBox(const GSDrawState &st, float u0, float u1, float v0, float v1, GSPrimGeom &g, bool exactPoints = false);
// [legendia] Soft smoke (common.h softSmoke): whether a state draws puffs that may fade, and the fade of n vertices' primitive
// into its k renderer vertices (out).
bool pcSoftSmokeState(const GSDrawState &st);
void pcSoftSmokeFade(const GSDrawState &st, const GSVertex *bv, int n, PcVertex *out, int k);
int pcPrimVertices(const GSDrawState &st, const GSVertex *bv, int n, uint32_t scale, int32_t dx, int32_t dy, double zscale, PcVertex *out);
void pcSnapRects(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, const GSPrimGeom *geometry, PcVertex *out);
int pcPrimVertexCount(const GSDrawState &st, int n);
double pcStateZScale(const GSDrawState &st);
bool pcSeriesSimdCheck();
void pcSeriesSimdCount(bool same, const char *what);
bool pcTriSeriesSimd(const GSDrawState &st, uint8_t verticesPer);
void pcTriGeometry8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, GSPrimGeom *out);
void pcTriVertices8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, double zscale, const GSPrimGeom *geometry, PcVertex *o);
bool pcSpriteSeriesSimd(const GSDrawState &st, uint8_t verticesPer);
void pcSpriteGeometry8(const GSDrawState &st, const GSVertex *v, uint32_t count, GSPrimGeom *out);
void pcSpriteVertices8(const GSDrawState &st, const GSVertex *v, uint32_t count, uint32_t scale, double zscale, const GSPrimGeom *geometry, PcVertex *o);
} // namespace ps2x::pc_renderer
