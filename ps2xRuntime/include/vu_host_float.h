#pragma once
// [legendia] VU1 FMAC and FDIV arithmetic as PC arithmetic: the host's SSE floats on four lanes, with the PS2's number
// range kept in two places, the way PCSX2 does it:
// - Operands: an exponent-255 word (an ordinary huge number on the PS2, Inf/NaN on the PC) is clamped to +-FLT_MAX
//   and an exponent-0 word is +-0, so the host never sees Inf, NaN or a denormal.
// - Results: anything at or above FLT_MAX in magnitude is +-FLT_MAX with the overflow flag, a non-zero result below
//   the smallest normal is +-0 with the underflow flag. Both are done here, independent of MXCSR's FTZ/DAZ bits.
// Rounding is the thread's MXCSR mode (round toward zero on the EE and VU1 feed threads, as on the PS2). The PS2's
// Booth multiplier (up to one ulp low) and its cut guard bits in additions are not modelled: VU1 only transforms
// vertices for the GS, where one ulp is invisible. The bit-exact model (ps2_softfloat.h) stays the reference with
// PS2X_VU1_EXACT=1. EE FPU and VU0 macro code keep the exact model: game logic depends on it
// (docs/journal/ee-runtime.md, "Curtis and Isabella did not jump down"). The exception is the few game functions the
// recompiler's host_float_functions lists (ps2_host_float.h), whose results are shown not to change the game's course.
//
// Flags per lane, as lane masks (bit c = lane c): Z zero, S sign, U underflow, O overflow, as the VU MAC flags.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <cstring>

#include "ps2_softfloat.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define VUHF_INLINE __forceinline
#else
#define VUHF_INLINE inline __attribute__((always_inline))
#endif

namespace vuhf
{
    // PS2X_VU1_EXACT=1: the bit-exact PS2 model instead (reference and verification).
    inline bool exact()
    {
        static const bool v = [] { const char *e = std::getenv("PS2X_VU1_EXACT"); return e && e[0] == '1'; }();
        return v;
    }

    VUHF_INLINE __m128i magnitude(__m128i v) { return _mm_and_si128(v, _mm_set1_epi32(0x7FFFFFFF)); }

    // A PS2 word as a host operand: exponent 255 -> +-FLT_MAX, exponent 0 -> +-0.
    VUHF_INLINE __m128 operand(__m128 v)
    {
        const __m128i i = _mm_castps_si128(v);
        const __m128i sign = _mm_and_si128(i, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        __m128i mag = _mm_min_epi32(magnitude(i), _mm_set1_epi32(0x7F7FFFFF));
        mag = _mm_and_si128(mag, _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x007FFFFF)));
        return _mm_castsi128_ps(_mm_or_si128(sign, mag));
    }

    // operand() for arithmetic whose flags are not read, under DAZ (the EE and VU1 feed threads): the host already
    // reads an exponent-0 word as a signed zero, so only exponent 255 needs clamping. Not for flag computation:
    // isZero() would see a denormal as non-zero.
    VUHF_INLINE __m128 operandNoFlags(__m128 v)
    {
        const __m128i i = _mm_castps_si128(v);
        const __m128i sign = _mm_and_si128(i, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        return _mm_castsi128_ps(_mm_or_si128(sign, _mm_min_epi32(magnitude(i), _mm_set1_epi32(0x7F7FFFFF))));
    }

    struct Flags
    {
        uint32_t z = 0, s = 0, u = 0, o = 0;
    };

    // A host result back in the PS2 range, with its flags. `exactZero`: lanes where a zero result is exact (no
    // underflow), e.g. an exact cancellation or a zero operand.
    VUHF_INLINE __m128 finish(__m128 r, __m128i exactZero, Flags &f)
    {
        const __m128i i = _mm_castps_si128(r);
        const __m128i sign = _mm_and_si128(i, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        __m128i mag = magnitude(i);
        const __m128i over = _mm_cmpgt_epi32(mag, _mm_set1_epi32(0x7F7FFFFE)); // >= FLT_MAX, Inf (round to nearest)
        const __m128i tiny = _mm_cmpgt_epi32(_mm_set1_epi32(0x00800000), mag); // below the smallest normal, or zero
        const __m128i under = _mm_andnot_si128(exactZero, tiny);              // a lost non-zero result
        mag = _mm_min_epi32(mag, _mm_set1_epi32(0x7F7FFFFF));
        mag = _mm_andnot_si128(tiny, mag);
        f.z = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(tiny)));
        f.s = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(sign)));
        f.u = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(under)));
        f.o = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(over)));
        return _mm_castsi128_ps(_mm_or_si128(sign, mag));
    }

    VUHF_INLINE __m128i isZero(__m128 v) { return _mm_cmpeq_epi32(magnitude(_mm_castps_si128(v)), _mm_setzero_si128()); }

    // Operands must have gone through operand().
    VUHF_INLINE __m128 mul(__m128 a, __m128 b, Flags &f)
    {
        return finish(_mm_mul_ps(a, b), _mm_or_si128(isZero(a), isZero(b)), f);
    }
    // a + b for operands from operand() or earlier results. A zero sum is exact when a == -b (cancellation, which
    // also covers two zeros) or when either operand is zero (the sum is then the other one).
    VUHF_INLINE __m128 add(__m128 a, __m128 b, Flags &f)
    {
        const __m128i ai = _mm_castps_si128(a), bi = _mm_castps_si128(b);
        const __m128i cancel = _mm_cmpeq_epi32(magnitude(ai), magnitude(bi));
        const __m128i exact0 = _mm_or_si128(cancel, _mm_or_si128(isZero(a), isZero(b)));
        return finish(_mm_add_ps(a, b), exact0, f);
    }
    VUHF_INLINE __m128 sub(__m128 a, __m128 b, Flags &f)
    {
        return add(a, _mm_xor_ps(b, _mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(0x80000000u)))), f);
    }

    // FDIV unit (one lane): result and the VU's I (invalid) / D (divide by zero) status.
    struct Div
    {
        float value;
        bool invalid, divByZero;
    };
    inline float scalarOperand(float v) { return _mm_cvtss_f32(operand(_mm_set_ss(v))); }
    inline float scalarFinish(float v)
    {
        Flags f;
        return _mm_cvtss_f32(finish(_mm_set_ss(v), _mm_set1_epi32(-1), f));
    }
    inline float signedMax(bool negative) { return negative ? -3.402823466e+38f : 3.402823466e+38f; }
    // [legendia] The sign bit as a bit test: std::signbit was an out-of-line call in the FDIV path.
    inline bool negative(float v)
    {
        uint32_t w;
        std::memcpy(&w, &v, 4);
        return (w >> 31) != 0u;
    }
    // fs / ft. x / 0 = +-FLT_MAX (D), 0 / 0 = +-FLT_MAX (I).
    inline Div div(float s, float t)
    {
        s = scalarOperand(s);
        t = scalarOperand(t);
        const bool neg = negative(s) != negative(t);
        if (t == 0.0f)
            return {signedMax(neg), s == 0.0f, s != 0.0f};
        if (s == 0.0f)
            return {neg ? -0.0f : 0.0f, false, false};
        return {scalarFinish(s / t), false, false};
    }
    // sqrt(|ft|); I for a negative ft (also -0, as the PS2's FDIV unit).
    inline Div sqrt(float t)
    {
        t = scalarOperand(t);
        const bool inv = negative(t);
        return {scalarFinish(std::sqrt(std::fabs(t))), inv, false};
    }
    // fs / sqrt(|ft|) (the sign of ft does not matter). ft = 0: +-FLT_MAX with D, or I for 0 / 0.
    inline Div rsqrt(float s, float t)
    {
        s = scalarOperand(s);
        t = std::fabs(scalarOperand(t));
        if (t == 0.0f)
            return {signedMax(negative(s)), s == 0.0f, s != 0.0f};
        if (s == 0.0f)
            return {s, false, false};
        return {scalarFinish(s / std::sqrt(t)), false, false};
    }

    // The VU1 FDIV unit on raw words, for the interpreter and the compiled code alike: the host arithmetic above, or
    // the exact model with PS2X_VU1_EXACT=1. Same result type as ps2sf::div/sqrt/rsqrt.
    inline float asFloat(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }
    inline uint32_t asWord(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }
    inline ps2sf::DivResult toResult(const Div &d) { return {asWord(d.value), d.divByZero, d.invalid, false, false}; }
    inline ps2sf::DivResult fdiv(uint32_t s, uint32_t t) { return exact() ? ps2sf::div(s, t) : toResult(div(asFloat(s), asFloat(t))); }
    inline ps2sf::DivResult fsqrt(uint32_t t) { return exact() ? ps2sf::sqrt(t) : toResult(sqrt(asFloat(t))); }
    inline ps2sf::DivResult frsqrt(uint32_t s, uint32_t t) { return exact() ? ps2sf::rsqrt(s, t) : toResult(rsqrt(asFloat(s), asFloat(t))); }
    // [legendia] The host forms alone, for the generated VU1 code (attached only when exact() is off): no check of
    // the exact() static per division.
    inline ps2sf::DivResult hostFdiv(uint32_t s, uint32_t t) { return toResult(div(asFloat(s), asFloat(t))); }
    inline ps2sf::DivResult hostFsqrt(uint32_t t) { return toResult(sqrt(asFloat(t))); }
    inline ps2sf::DivResult hostFrsqrt(uint32_t s, uint32_t t) { return toResult(rsqrt(asFloat(s), asFloat(t))); }

    // One FMAC lane on raw words (the interpreter): kind 0 add, 1 sub, 2 mul, 3 madd (acc + s*t), 4 msub (acc - s*t).
    // Flags as ps2sf::vuFlags (1 Z, 2 S, 4 U, 8 O); productFlags: the product's, for madd/msub's sticky bits. The same
    // four-lane code as the compiled VU1, so both give the same bits.
    inline uint32_t fmacLane(int kind, uint32_t acc, uint32_t s, uint32_t t, uint8_t &flags, uint8_t &productFlags)
    {
        if (exact())
        {
            const ps2sf::Result r = ps2sf::vuFmacLane(kind, acc, s, t, productFlags);
            flags = ps2sf::vuFlags(r);
            return r.bits;
        }
        const __m128 hs = operand(_mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(s))));
        const __m128 ht = operand(_mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(t))));
        Flags f, pf;
        __m128 r;
        productFlags = 0u;
        if (kind == 0)
            r = add(hs, ht, f);
        else if (kind == 1)
            r = sub(hs, ht, f);
        else if (kind == 2)
            r = mul(hs, ht, f);
        else
        {
            const __m128 ha = operand(_mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(acc))));
            const __m128 p = mul(hs, ht, pf);
            r = kind == 3 ? add(ha, p, f) : sub(ha, p, f);
            productFlags = static_cast<uint8_t>((pf.z & 1u) | ((pf.s & 1u) << 1) | ((pf.u & 1u) << 2) | ((pf.o & 1u) << 3));
        }
        flags = static_cast<uint8_t>((f.z & 1u) | ((f.s & 1u) << 1) | ((f.u & 1u) << 2) | ((f.o & 1u) << 3));
        return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_castps_si128(r)));
    }
}
