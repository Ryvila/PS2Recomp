#pragma once
// [legendia] VU0 macro-mode arithmetic (COP2 in EE code) as PC arithmetic, for the game functions the recompiler's
// host_float_functions lists (recomp/legendia_ext.toml, with the reason for each): the host's SSE floats on four
// lanes instead of the exact PS2 model (ps2_softfloat.h; PS2_VADD_L etc. in ps2_runtime_macros.h). The PS2's number
// range is kept as vu_host_float.h keeps it for VU1, the way PCSX2 does: an operand with exponent 255 (an ordinary
// huge number on the PS2, Inf/NaN on the PC) is +-FLT_MAX, and a result beyond FLT_MAX is +-FLT_MAX, so the host
// never sees or makes an Inf or a NaN. Rounding toward zero, denormals as zero and results below the smallest normal
// as zero come from the EE thread's MXCSR (RZ, DAZ, FTZ: PS2Runtime). The Booth multiplier (up to one ulp low) and
// the cut guard bits of an addition are not modelled.
//
// Every other game function keeps the exact model: the game's logic depends on it (docs/journal/ee-runtime.md,
// "Curtis and Isabella did not jump down"). A function may be listed only when its results are shown not to reach
// the logic: the game's course (guest cycles at every hash point, the IOP and SPU2 state) must be the same with and
// without it (docs/journal/ee-runtime.md, "PC arithmetic in two draw functions").
#include "vu_host_float.h"

namespace ps2hf
{
    VUHF_INLINE __m128 in(__m128 v) { return vuhf::operandNoFlags(v); }
    // (Never a NaN here: the operands are finite, so the only special result is an Inf from an overflow.)
    VUHF_INLINE __m128 out(__m128 r)
    {
        return _mm_min_ps(_mm_max_ps(r, _mm_set1_ps(-3.402823466e+38f)), _mm_set1_ps(3.402823466e+38f));
    }
    VUHF_INLINE __m128 add(__m128 a, __m128 b) { return out(_mm_add_ps(in(a), in(b))); }
    VUHF_INLINE __m128 sub(__m128 a, __m128 b) { return out(_mm_sub_ps(in(a), in(b))); }
    VUHF_INLINE __m128 mul(__m128 a, __m128 b) { return out(_mm_mul_ps(in(a), in(b))); }
    // ACC + fs * ft and ACC - fs * ft; the product is brought into range before the sum, as on the PS2 (a product
    // that overflows gives +-max whatever ACC holds).
    VUHF_INLINE __m128 madd(__m128 acc, __m128 a, __m128 b) { return out(_mm_add_ps(in(acc), out(_mm_mul_ps(in(a), in(b))))); }
    VUHF_INLINE __m128 msub(__m128 acc, __m128 a, __m128 b) { return out(_mm_sub_ps(in(acc), out(_mm_mul_ps(in(a), in(b))))); }
} // namespace ps2hf

// (R, the lanes the instruction writes, is not needed: every lane is computed and the caller's blend keeps its own.)
#define PS2_VADD_H(R, a, b) ps2hf::add((__m128)(a), (__m128)(b))
#define PS2_VSUB_H(R, a, b) ps2hf::sub((__m128)(a), (__m128)(b))
#define PS2_VMUL_H(R, a, b) ps2hf::mul((__m128)(a), (__m128)(b))
#define PS2_VMADD_H(R, acc, a, b) ps2hf::madd((__m128)(acc), (__m128)(a), (__m128)(b))
#define PS2_VMSUB_H(R, acc, a, b) ps2hf::msub((__m128)(acc), (__m128)(a), (__m128)(b))
