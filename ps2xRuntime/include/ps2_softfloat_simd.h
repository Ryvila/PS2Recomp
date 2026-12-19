#pragma once
// [legendia] Four-lane fast paths for the PS2 arithmetic in ps2_softfloat.h (VU0 macro mode in
// ps2_runtime_macros.h, the compiled VU1 in ps2_vu1_compiled.cpp). Each function returns the result and a lane
// mask (bit i = lane i) of the lanes where that result is proven to be the PS2's; the caller takes the exact model
// (ps2_softfloat.h) for the other lanes only. None of the lanes in the mask has an overflow or an underflow, so
// their VU flags are just zero (magnitude 0) and sign. Requires the host in round-toward-zero (MXCSR RZ, as set
// for the EE thread), denormals as zero, AVX2 and FMA.
//
// Proofs (checked against the model in ps2xTest PS2FpuHardware and on billions of random operands):
// - ADD/SUB: the hardware cuts the smaller operand (exponent difference d) below bit d - 1 and then adds exactly
//   and truncates. With equal signs the cut never matters (what it removes is under half an ulp of the larger
//   operand, and a truncated sum cannot cross a kept boundary that way; checked on 10^9 operands). The host's
//   round-toward-zero sum of the cut operands is that sum whenever it is a normal number
//   below FLT_MAX (FLT_MAX is also what an overflow into exponent 255, an ordinary PS2 number, gives). A zero sum
//   of two operands with exponents of 24 or more is an exact cancellation (no non-zero sum can be that small), +0
//   on both. An operand with exponent 0 is zero: the result is the other operand, and two zeros give -0 only when
//   both are negative. Lanes with an exponent-255 operand and d of 25 or more are left to the model.
// - MUL: an operand with exponent 0 gives a zero with the sign of a xor b. Otherwise the Booth product is the exact
//   48-bit mantissa product minus 2^15 or not (bit 15 of the Booth sum against the exact product), so the PS2
//   result is the round-toward-zero host product, or that minus 1 in its bit pattern when the subtraction borrows
//   across the kept bits (the product's bits below them, 23 or 24 of them, are under 2^15). Host products with
//   exponent 1 (where the borrow could underflow), 255 or FLT_MAX are left to the model.

#include <cstdint>
#include <immintrin.h>

#include "ps2_softfloat.h"

// Inlined into every compiled VU1 instruction: the branches below then follow that instruction's own operand
// pattern (an integer ft, a zero w lane, ...), which is stable, so they are predicted well.
#if defined(_MSC_VER) && !defined(__clang__)
#define PS2SF_INLINE __forceinline
#define PS2SF_NOINLINE __declspec(noinline)
#else
#define PS2SF_NOINLINE __attribute__((noinline))
#define PS2SF_INLINE inline __attribute__((always_inline))
#endif

namespace ps2sf
{
namespace simd
{
    inline __m128i exponents(__m128i v) { return _mm_and_si128(_mm_srli_epi32(v, 23), _mm_set1_epi32(0xFF)); }

    // All bits set in lanes with exponent 1..254.
    inline __m128i ordinaryExponent(__m128i e)
    {
        return _mm_and_si128(_mm_cmpgt_epi32(e, _mm_setzero_si128()), _mm_cmpgt_epi32(_mm_set1_epi32(0xFF), e));
    }

    // All bits set in lanes holding a normal number below FLT_MAX in magnitude: |x| - 2^-126 in [0, FLT_MAX - 2^-126).
    inline __m128i normalBelowMax(__m128i ri)
    {
        const __m128i x = _mm_sub_epi32(_mm_and_si128(ri, _mm_set1_epi32(0x7FFFFFFF)), _mm_set1_epi32(0x00800000));
        return _mm_andnot_si128(_mm_cmpgt_epi32(_mm_setzero_si128(), x), _mm_cmpgt_epi32(_mm_set1_epi32(0x7F7FFFFF - 0x00800000), x));
    }

    inline uint32_t laneMask(__m128i m) { return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(m))); }

    // Lane mask (bit i = lane i) as a vector of all-ones / zero lanes.
    inline __m128i laneVector(uint32_t mask)
    {
        return _mm_setr_epi32((mask & 1u) ? -1 : 0, (mask & 2u) ? -1 : 0, (mask & 4u) ? -1 : 0, (mask & 8u) ? -1 : 0);
    }

    // All bits set in lanes whose magnitude, as bits, is in [low, high).
    PS2SF_INLINE __m128i inRange(__m128i v, int low, int high)
    {
        const __m128i x = _mm_sub_epi32(_mm_and_si128(v, _mm_set1_epi32(0x7FFFFFFF)), _mm_set1_epi32(low));
        return _mm_cmpeq_epi32(_mm_min_epu32(x, _mm_set1_epi32(high - low - 1)), x);
    }

    // a + b (a - b: pass b with its sign bits flipped). Only the lanes in `relevant` must come out right (the
    // others may be left out of okMask); the caller discards the rest. Out of line: what add() below leaves over.
    PS2SF_NOINLINE inline __m128 addGeneral(__m128i ua, __m128i ub, uint32_t &okMask, uint32_t relevant)
    {
        const __m128i zero = _mm_setzero_si128();
        const __m128i ones = _mm_set1_epi32(-1);
        const __m128i one = _mm_set1_epi32(1);
        const __m128i ea = exponents(ua), eb = exponents(ub);
        const __m128i d = _mm_sub_epi32(ea, eb);
        // Both operands ordinary and close enough: the cut sum.
        __m128i ordinary = _mm_and_si128(ordinaryExponent(ea), ordinaryExponent(eb));
        ordinary = _mm_and_si128(ordinary, _mm_cmpgt_epi32(_mm_set1_epi32(25), _mm_abs_epi32(d)));
        // With equal signs the cut never changes the truncated sum (the cut-off part is under half an ulp of the
        // larger operand), so only lanes with different signs are cut.
        const __m128i differ = _mm_srai_epi32(_mm_xor_si128(ua, ub), 31);
        __m128i ca = ua, cb = ub;
        if ((laneMask(differ) & relevant) != 0u)
        {
            cb = _mm_and_si128(ub, _mm_or_si128(_mm_sllv_epi32(ones, _mm_sub_epi32(_mm_max_epi32(d, one), one)), _mm_andnot_si128(differ, ones)));
            ca = _mm_and_si128(ua, _mm_or_si128(_mm_sllv_epi32(ones, _mm_sub_epi32(_mm_max_epi32(_mm_sub_epi32(zero, d), one), one)), _mm_andnot_si128(differ, ones)));
        }
        const __m128i sum = _mm_castps_si128(_mm_add_ps(_mm_castsi128_ps(ca), _mm_castsi128_ps(cb)));
        const uint32_t plain = laneMask(_mm_and_si128(ordinary, normalBelowMax(sum)));
        if ((plain & relevant) == relevant)
        {
            okMask = plain;
            return _mm_castsi128_ps(sum);
        }
        const __m128i signBit = _mm_set1_epi32(static_cast<int>(0x80000000u));
        const __m128i za = _mm_cmpeq_epi32(ea, zero), zb = _mm_cmpeq_epi32(eb, zero);
        const __m128i sumZero = _mm_cmpeq_epi32(_mm_and_si128(sum, _mm_set1_epi32(0x7FFFFFFF)), zero);
        const __m128i bigEnough = _mm_cmpgt_epi32(_mm_min_epi32(ea, eb), _mm_set1_epi32(23));
        const __m128i sumOk = _mm_or_si128(normalBelowMax(sum), _mm_and_si128(sumZero, bigEnough));
        // A zero operand: the other one; two zeros: -0 only when both are negative.
        const __m128i bothZero = _mm_and_si128(za, zb);
        const __m128i zeroResult = _mm_and_si128(_mm_and_si128(ua, ub), signBit);
        __m128i r = _mm_and_si128(sum, _mm_and_si128(ordinary, sumOk)); // sumZero lanes give +0 here
        r = _mm_blendv_epi8(r, ub, _mm_andnot_si128(zb, za));
        r = _mm_blendv_epi8(r, ua, _mm_andnot_si128(za, zb));
        r = _mm_blendv_epi8(r, zeroResult, bothZero);
        // Both ordinary, exponents 25 or more apart: the model returns the larger-exponent operand unchanged
        // (doAdd: the smaller one is below every kept and guard bit).
        const __m128i bothOrdinary = _mm_and_si128(ordinaryExponent(ea), ordinaryExponent(eb));
        const __m128i farApart = _mm_and_si128(bothOrdinary, _mm_cmpgt_epi32(_mm_abs_epi32(d), _mm_set1_epi32(24)));
        r = _mm_blendv_epi8(r, _mm_blendv_epi8(ub, ua, _mm_cmpgt_epi32(d, zero)), farApart);
        const __m128i ok = _mm_or_si128(_mm_or_si128(_mm_and_si128(ordinary, sumOk), farApart), _mm_or_si128(za, zb));
        okMask = laneMask(ok);
        return _mm_castsi128_ps(r);
    }

    // The common case in line: a sum that is a normal number below FLT_MAX is right for any operands (an exponent-255
    // operand leaves Inf or NaN; a zero operand is the smaller one and cut away whole; 24 or more places apart the same).
    // The smaller operand is cut whatever the signs: with equal signs it does not matter, and the signs then need no
    // branch. Zero sums, overflow and underflow go to addGeneral.
    PS2SF_INLINE __m128 add(__m128i ua, __m128i ub, uint32_t &okMask, uint32_t relevant = 0xFu)
    {
        const __m128i ones = _mm_set1_epi32(-1), one = _mm_set1_epi32(1);
        const __m128i ea = _mm_srli_epi32(_mm_add_epi32(ua, ua), 24), eb = _mm_srli_epi32(_mm_add_epi32(ub, ub), 24);
        // max(d - 1, 0) for either operand as the smaller one (16-bit saturating: the exponents are under 256).
        const __m128i cutA = _mm_subs_epu16(eb, _mm_add_epi32(ea, one)), cutB = _mm_subs_epu16(ea, _mm_add_epi32(eb, one));
        const __m128i keepA = _mm_andnot_si128(_mm_cmpgt_epi32(cutA, _mm_set1_epi32(23)), _mm_sllv_epi32(ones, cutA));
        const __m128i keepB = _mm_andnot_si128(_mm_cmpgt_epi32(cutB, _mm_set1_epi32(23)), _mm_sllv_epi32(ones, cutB));
        const __m128 sum = _mm_add_ps(_mm_castsi128_ps(_mm_and_si128(ua, keepA)), _mm_castsi128_ps(_mm_and_si128(ub, keepB)));
        okMask = laneMask(inRange(_mm_castps_si128(sum), 0x00800000, 0x7F7FFFFF));
        if ((okMask & relevant) == relevant) [[likely]]
            return sum;
        return addGeneral(ua, ub, okMask, relevant);
    }

    PS2SF_INLINE __m128 add(__m128 a, __m128 b, uint32_t &okMask, uint32_t relevant = 0xFu)
    {
        return add(_mm_castps_si128(a), _mm_castps_si128(b), okMask, relevant);
    }

    PS2SF_INLINE __m128 sub(__m128 a, __m128 b, uint32_t &okMask, uint32_t relevant = 0xFu)
    {
        return add(_mm_castps_si128(a), _mm_xor_si128(_mm_castps_si128(b), _mm_set1_epi32(static_cast<int>(0x80000000u))), okMask, relevant);
    }

    // The low 32 bits of the Booth multiplier's sum for 24-bit mantissas am, bm (ps2sf::mulMantissa, four lanes).
    // Out of line: only the rare general case needs it, and inlined it would fill the compiled traces.
#if defined(_MSC_VER) && !defined(__clang__)
    __declspec(noinline) inline __m128i boothLow(__m128i am, __m128i bm)
#else
    __attribute__((noinline)) inline __m128i boothLow(__m128i am, __m128i bm)
#endif
    {
        const __m128i zero = _mm_setzero_si128();
        const __m128i seven = _mm_set1_epi32(7);
        struct R
        {
            __m128i data, negate;
        };
        auto booth = [&](int bit) -> R
        {
            const __m128i test = _mm_and_si128(bit ? _mm_srli_epi32(bm, bit * 2 - 1) : _mm_slli_epi32(bm, 1), seven);
            __m128i x = _mm_slli_epi32(am, bit * 2);
            const __m128i dbl = _mm_or_si128(_mm_cmpeq_epi32(test, _mm_set1_epi32(3)), _mm_cmpeq_epi32(test, _mm_set1_epi32(4)));
            x = _mm_add_epi32(x, _mm_and_si128(x, dbl));
            const __m128i neg = _mm_and_si128(_mm_cmpgt_epi32(test, _mm_set1_epi32(3)), _mm_cmpgt_epi32(seven, test)); // 4..6
            const __m128i pos = _mm_set1_epi32(1 << (bit * 2));
            x = _mm_xor_si128(x, _mm_and_si128(neg, _mm_sub_epi32(zero, pos)));
            const __m128i keep = _mm_and_si128(_mm_cmpgt_epi32(test, zero), _mm_cmpgt_epi32(seven, test)); // 1..6
            x = _mm_and_si128(x, keep);
            return {x, _mm_and_si128(neg, pos)};
        };
        struct S
        {
            __m128i lo, hi;
        };
        auto add3 = [](__m128i x, __m128i y, __m128i z) -> S
        {
            const __m128i u = _mm_xor_si128(x, y);
            return {_mm_xor_si128(u, z), _mm_slli_epi32(_mm_or_si128(_mm_and_si128(u, z), _mm_and_si128(x, y)), 1)};
        };
        const R b0 = booth(0), b1 = booth(1), b2 = booth(2), b3 = booth(3), b4 = booth(4), b5 = booth(5), b6 = booth(6);
        R b7 = booth(7);
        const S t0 = add3(b1.data, b2.data, b3.data);
        S t1 = add3(_mm_and_si128(b4.data, _mm_set1_epi32(~0x7FF)), _mm_and_si128(b5.data, _mm_set1_epi32(~0xFFF)), b6.data);
        t1.hi = _mm_or_si128(t1.hi, _mm_or_si128(b6.negate, _mm_and_si128(b5.data, _mm_set1_epi32(0x800))));
        b7.data = _mm_or_si128(b7.data, _mm_add_epi32(_mm_and_si128(b5.data, _mm_set1_epi32(0x400)), b5.negate));
        const S t2 = add3(b0.data, t0.lo, t0.hi);
        const S t3 = add3(b7.data, t1.lo, t1.hi);
        const S t4 = add3(t2.hi, t3.lo, t3.hi);
        S t5 = add3(t2.lo, t4.lo, t4.hi);
        t5.hi = _mm_add_epi32(t5.hi, b7.negate);
        const __m128i mask = _mm_set1_epi32(~0x7FFF);
        return _mm_add_epi32(_mm_and_si128(t5.lo, mask), _mm_and_si128(t5.hi, mask));
    }

    // (Out of line: what mul() below leaves over.)
    PS2SF_NOINLINE inline __m128 mulGeneral(__m128 a, __m128 b, uint32_t &okMask, uint32_t relevant)
    {
        const __m128i zero = _mm_setzero_si128();
        const __m128i ua = _mm_castps_si128(a), ub = _mm_castps_si128(b);
        const __m128i ea = exponents(ua), eb = exponents(ub);
        __m128i r = _mm_castps_si128(_mm_mul_ps(a, b));
        const __m128i er = exponents(r);
        const __m128i zeroOperand = _mm_or_si128(_mm_cmpeq_epi32(ea, zero), _mm_cmpeq_epi32(eb, zero));
        __m128i ordinary = _mm_and_si128(ordinaryExponent(ea), ordinaryExponent(eb));
        // Host product with exponent 2..254 and below FLT_MAX: |r| - 2^-125 in [0, FLT_MAX - 2^-125).
        const __m128i rx = _mm_sub_epi32(_mm_and_si128(r, _mm_set1_epi32(0x7FFFFFFF)), _mm_set1_epi32(0x01000000));
        ordinary = _mm_and_si128(ordinary, _mm_andnot_si128(_mm_cmpgt_epi32(zero, rx), _mm_cmpgt_epi32(_mm_set1_epi32(0x7F7FFFFF - 0x01000000), rx)));
        // A borrow needs the exact product's bits below the kept ones (23, or 24 when the mantissa product needed
        // renormalising) to be under 2^15, which the low 32 bits of the mantissa product show. Then the Booth
        // correction (ps2sf::boothCorrection) decides: 0 when b's low 16 mantissa bits are zero; when a's are, 0
        // exactly when b's bits 1, 3, 5, 7, 9 are zero and bit 11 = bit 15 & ~(bit 14 & bit 13); otherwise the Booth
        // sum's bit 15. The branches skip what a lane pattern does not need (b's low halves zero, no small low bits,
        // no general case); inlined per instruction they follow its stable pattern.
        const __m128i mant = _mm_set1_epi32(0x7FFFFF), hidden = _mm_set1_epi32(0x800000), one = _mm_set1_epi32(1);
        const __m128i low16 = _mm_set1_epi32(0xFFFF);
        const __m128i bm = _mm_or_si128(_mm_and_si128(ub, mant), hidden);
        const __m128i bZero = _mm_cmpeq_epi32(_mm_and_si128(bm, low16), zero);
        const __m128i check = _mm_and_si128(_mm_andnot_si128(bZero, ordinary), relevant == 0xFu ? _mm_set1_epi32(-1) : laneVector(relevant));
        if (laneMask(check) != 0u)
        {
            const __m128i am = _mm_or_si128(_mm_and_si128(ua, mant), hidden);
            const __m128i fullLow = _mm_mullo_epi32(am, bm);
            const __m128i renorm = _mm_cmpeq_epi32(er, _mm_sub_epi32(_mm_add_epi32(ea, eb), _mm_set1_epi32(126)));
            const __m128i low = _mm_and_si128(fullLow, _mm_blendv_epi8(mant, _mm_set1_epi32(0xFFFFFF), renorm));
            const __m128i mayBorrow = _mm_and_si128(check, _mm_cmpgt_epi32(_mm_set1_epi32(0x8000), low));
            if (laneMask(mayBorrow) != 0u)
            {
                const __m128i aZero = _mm_cmpeq_epi32(_mm_and_si128(am, low16), zero);
                const __m128i tbit = _mm_and_si128(_mm_andnot_si128(_mm_and_si128(_mm_srli_epi32(bm, 14), _mm_srli_epi32(bm, 13)), _mm_srli_epi32(bm, 15)), one);
                const __m128i noCorr = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(bm, _mm_set1_epi32(0x2AA)), zero),
                                                     _mm_cmpeq_epi32(_mm_and_si128(_mm_srli_epi32(bm, 11), one), tbit));
                __m128i corrSet = _mm_andnot_si128(noCorr, aZero);
                const __m128i general = _mm_andnot_si128(aZero, mayBorrow);
                if (laneMask(general) != 0u)
                {
                    const __m128i corr = _mm_and_si128(_mm_xor_si128(boothLow(am, bm), fullLow), _mm_set1_epi32(0x8000));
                    corrSet = _mm_or_si128(corrSet, _mm_andnot_si128(_mm_cmpeq_epi32(corr, zero), general));
                }
                // Behind a branch, so that without a correction the product leaves straight from the multiply and
                // the checks stay off the dependency chain of the following instructions.
                const __m128i fix = _mm_and_si128(corrSet, mayBorrow);
                if (laneMask(fix) != 0u)
                    r = _mm_add_epi32(r, fix); // all ones: -1
            }
        }
        if ((laneMask(zeroOperand) & relevant) != 0u)
            r = _mm_blendv_epi8(r, _mm_and_si128(_mm_xor_si128(ua, ub), _mm_set1_epi32(static_cast<int>(0x80000000u))), zeroOperand);
        okMask = laneMask(_mm_or_si128(ordinary, zeroOperand));
        return _mm_castsi128_ps(r);
    }

    // The common case in line: a product in [2^-78, 2^127), or a zero with a zero operand, that needs no Booth correction.
    // e = |a * b - trunc(a * b)| is exact from a fused multiply-add (its unit is 2^-126 or more there), and the bits it
    // stands for are under 2^15 exactly when e < 2^(exponent(a) + exponent(b) - 31); with b's low 16 mantissa bits zero
    // there is never a correction, and b's power is then taken as 0.
    PS2SF_INLINE __m128 mul(__m128 a, __m128 b, uint32_t &okMask, uint32_t relevant = 0xFu)
    {
        const __m128i expo = _mm_set1_epi32(0x7F800000), ub = _mm_castps_si128(b);
        const __m128 r = _mm_mul_ps(a, b);
        const __m128 e = _mm_and_ps(_mm_fmsub_ps(a, b, r), _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF)));
        const __m128 pa = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(a), expo));
        const __m128i bZero = _mm_cmpeq_epi32(_mm_slli_epi32(ub, 16), _mm_setzero_si128());
        const __m128 pb = _mm_castsi128_ps(_mm_andnot_si128(bZero, _mm_and_si128(ub, expo)));
        const __m128 small = _mm_cmplt_ps(e, _mm_mul_ps(_mm_mul_ps(pa, pb), _mm_castsi128_ps(_mm_set1_epi32((127 - 31) << 23))));
        okMask = laneMask(inRange(_mm_castps_si128(r), (127 - 78) << 23, 0x7F000000));
        if ((okMask & relevant) != relevant)
        {
            const __m128 zero = _mm_setzero_ps(); // (compares a number with exponent 0 as zero: DAZ)
            okMask |= static_cast<uint32_t>(_mm_movemask_ps(_mm_and_ps(_mm_cmpeq_ps(r, zero), _mm_or_ps(_mm_cmpeq_ps(a, zero), _mm_cmpeq_ps(b, zero)))));
        }
        if ((okMask & ~static_cast<uint32_t>(_mm_movemask_ps(small)) & relevant) == relevant) [[likely]]
            return r;
        return mulGeneral(a, b, okMask, relevant);
    }

    // MAX / MIN order of the raw words (sign-magnitude) as signed integers.
    inline __m128i orderKey(__m128 x)
    {
        const __m128i xi = _mm_castps_si128(x);
        return _mm_xor_si128(xi, _mm_and_si128(_mm_srai_epi32(xi, 31), _mm_set1_epi32(0x7FFFFFFF)));
    }
    inline __m128 max(__m128 a, __m128 b) { return _mm_blendv_ps(a, b, _mm_castsi128_ps(_mm_cmpgt_epi32(orderKey(b), orderKey(a)))); }
    inline __m128 min(__m128 a, __m128 b) { return _mm_blendv_ps(a, b, _mm_castsi128_ps(_mm_cmpgt_epi32(orderKey(a), orderKey(b)))); }
}
}
