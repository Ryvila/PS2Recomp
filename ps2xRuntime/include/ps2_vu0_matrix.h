#pragma once
// [legendia] The game's matrix products as whole PC operations, with the PS2's exact results.
//
// VU0 code multiplies a 4x4 matrix by a vector with four instructions (VMULAx, VMADDAy, VMADDAz, VMADDw), and two
// matrices with four such groups in a row. The recompiler (matrix_product_fuser.cpp) emits a run of one, two or four
// groups as one call here instead of 4, 8 or 16 separately checked operations (ps2_softfloat_simd.h). The results are
// bit-identical to those: the arithmetic is the PS2's (a multiplier that can be one ulp low, an adder with cut guard
// bits), done eight lanes at a time, and what each operation used to check is checked once for the whole product:
//
// - Range: every input is zero or has a magnitude in [2^-63, 2^62), and every product is zero or at least 2^-78. Then no
//   product and no sum can overflow or underflow (a non-zero sum is a multiple of 2^-102 and below 2^126), no
//   exponent-255 number exists, and a zero product has a zero factor. The products are looked at only when an input is
//   below 2^-39 (the game's rotation matrices have such rests of 2^-43 to 2^-57 where a zero is meant). Anything else
//   takes the operation-by-operation path (ps2_vmatrix_slow).
// - MUL: the PS2's product is the truncated one, or one ulp less when the Booth sum is 2^15 low and the product's bits
//   below the kept ones are under 2^15 (ps2_softfloat_simd.h has the proof). With e = a * b - trunc(a * b), exact from
//   a fused multiply-add, that is |e| < 2^(exponent(a) + exponent(b) - 31): one comparison with the product of the two
//   exponents' powers of two. An operand b whose low 16 mantissa bits are zero never has the correction; its power is
//   set to 0 so the comparison never holds. Only when some lane's comparison holds is the Booth rule looked at.
// - ADD: the smaller operand is cut below bit d - 1 (d: the exponent difference) and the sum truncated. With equal
//   signs the cut does not change the sum, so it is always made.
//
// The order of the additions is the instructions': ((x + y) + z) + w, each rounded.
// Needs the EE thread's MXCSR: round toward zero, denormals as zero.

#include "ps2_runtime_macros.h"

// What a group leaves: the results and VU0's accumulator (the last group's sum before its fourth product).
struct Ps2Matrix1 { __m128 r0, acc; };
struct Ps2Matrix2 { __m256 r01; __m128 acc; };
struct Ps2Matrix4 { __m256 r01, r23; __m128 acc; };

// Two vectors side by side, and either of them again.
PS2SF_INLINE __m256 ps2_vrows(__m128 a, __m128 b) { return _mm256_set_m128(b, a); }
// A vector whose w is another register's (the game transforms points as x, y, z with the constant VF0's w of 1).
PS2SF_INLINE __m128 ps2_vrowXyzW(__m128 xyz, __m128 w) { return _mm_blend_ps(xyz, w, 8); }
PS2SF_INLINE __m128 ps2_vrow0(__m256 v) { return _mm256_castps256_ps128(v); }
PS2SF_INLINE __m128 ps2_vrow1(__m256 v) { return _mm256_extractf128_ps(v, 1); }

namespace ps2mat
{
    struct V4
    {
        using F = __m128;
        using I = __m128i;
        static constexpr uint32_t kAll = 0xFu;
        static PS2SF_INLINE I i(F v) { return _mm_castps_si128(v); }
        static PS2SF_INLINE F f(I v) { return _mm_castsi128_ps(v); }
        static PS2SF_INLINE I set(int v) { return _mm_set1_epi32(v); }
        static PS2SF_INLINE I zero() { return _mm_setzero_si128(); }
        static PS2SF_INLINE F mul(F a, F b) { return _mm_mul_ps(a, b); }
        static PS2SF_INLINE F add(F a, F b) { return _mm_add_ps(a, b); }
        static PS2SF_INLINE F fmsub(F a, F b, F c) { return _mm_fmsub_ps(a, b, c); }
        static PS2SF_INLINE F less(F a, F b) { return _mm_cmplt_ps(a, b); }
        static PS2SF_INLINE I band(I a, I b) { return _mm_and_si128(a, b); }
        static PS2SF_INLINE I bor(I a, I b) { return _mm_or_si128(a, b); }
        static PS2SF_INLINE I andnot(I a, I b) { return _mm_andnot_si128(a, b); }
        static PS2SF_INLINE I addi(I a, I b) { return _mm_add_epi32(a, b); }
        static PS2SF_INLINE I subi(I a, I b) { return _mm_sub_epi32(a, b); }
        static PS2SF_INLINE I subs16(I a, I b) { return _mm_subs_epu16(a, b); }
        static PS2SF_INLINE I eq(I a, I b) { return _mm_cmpeq_epi32(a, b); }
        static PS2SF_INLINE I gt(I a, I b) { return _mm_cmpgt_epi32(a, b); }
        static PS2SF_INLINE I maxi(I a, I b) { return _mm_max_epi32(a, b); }
        static PS2SF_INLINE I minu(I a, I b) { return _mm_min_epu32(a, b); }
        static PS2SF_INLINE I sllv(I a, I b) { return _mm_sllv_epi32(a, b); }
        template <int N> static PS2SF_INLINE I srl(I a) { return _mm_srli_epi32(a, N); }
        template <int L> static PS2SF_INLINE F splat(F v) { return _mm_permute_ps(v, L * 0x55); }
        static PS2SF_INLINE uint32_t mask(F v) { return static_cast<uint32_t>(_mm_movemask_ps(v)); }
        static PS2SF_INLINE F wide(__m128 v) { return v; }
        static PS2SF_INLINE I booth(I a, I b) { return ps2sf::simd::boothLow(a, b); }
        static PS2SF_INLINE I mullo(I a, I b) { return _mm_mullo_epi32(a, b); }
        static PS2SF_INLINE I xori(I a, I b) { return _mm_xor_si128(a, b); }
    };
    struct V8
    {
        using F = __m256;
        using I = __m256i;
        static constexpr uint32_t kAll = 0xFFu;
        static PS2SF_INLINE I i(F v) { return _mm256_castps_si256(v); }
        static PS2SF_INLINE F f(I v) { return _mm256_castsi256_ps(v); }
        static PS2SF_INLINE I set(int v) { return _mm256_set1_epi32(v); }
        static PS2SF_INLINE I zero() { return _mm256_setzero_si256(); }
        static PS2SF_INLINE F mul(F a, F b) { return _mm256_mul_ps(a, b); }
        static PS2SF_INLINE F add(F a, F b) { return _mm256_add_ps(a, b); }
        static PS2SF_INLINE F fmsub(F a, F b, F c) { return _mm256_fmsub_ps(a, b, c); }
        static PS2SF_INLINE F less(F a, F b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
        static PS2SF_INLINE I band(I a, I b) { return _mm256_and_si256(a, b); }
        static PS2SF_INLINE I bor(I a, I b) { return _mm256_or_si256(a, b); }
        static PS2SF_INLINE I andnot(I a, I b) { return _mm256_andnot_si256(a, b); }
        static PS2SF_INLINE I addi(I a, I b) { return _mm256_add_epi32(a, b); }
        static PS2SF_INLINE I subi(I a, I b) { return _mm256_sub_epi32(a, b); }
        static PS2SF_INLINE I subs16(I a, I b) { return _mm256_subs_epu16(a, b); }
        static PS2SF_INLINE I eq(I a, I b) { return _mm256_cmpeq_epi32(a, b); }
        static PS2SF_INLINE I gt(I a, I b) { return _mm256_cmpgt_epi32(a, b); }
        static PS2SF_INLINE I maxi(I a, I b) { return _mm256_max_epi32(a, b); }
        static PS2SF_INLINE I minu(I a, I b) { return _mm256_min_epu32(a, b); }
        static PS2SF_INLINE I sllv(I a, I b) { return _mm256_sllv_epi32(a, b); }
        template <int N> static PS2SF_INLINE I srl(I a) { return _mm256_srli_epi32(a, N); }
        template <int L> static PS2SF_INLINE F splat(F v) { return _mm256_permute_ps(v, L * 0x55); }
        static PS2SF_INLINE uint32_t mask(F v) { return static_cast<uint32_t>(_mm256_movemask_ps(v)); }
        static PS2SF_INLINE F wide(__m128 v) { return _mm256_set_m128(v, v); }
        static PS2SF_INLINE I booth(I a, I b)
        {
            return _mm256_set_m128i(ps2sf::simd::boothLow(_mm256_extracti128_si256(a, 1), _mm256_extracti128_si256(b, 1)),
                                    ps2sf::simd::boothLow(_mm256_castsi256_si128(a), _mm256_castsi256_si128(b)));
        }
        static PS2SF_INLINE I mullo(I a, I b) { return _mm256_mullo_epi32(a, b); }
        static PS2SF_INLINE I xori(I a, I b) { return _mm256_xor_si256(a, b); }
    };

    inline constexpr int kAbs = 0x7FFFFFFF;
    inline constexpr int kExponent = 0x7F800000;
    inline constexpr int kLow = (127 - 39) << 23;  // 2^-39: two such numbers have a product of 2^-78
    inline constexpr int kLowest = (127 - 63) << 23;
    inline constexpr int kLowProduct = (127 - 78) << 23;
    inline constexpr int kHigh = (127 + 62) << 23; // 2^62

    // The PS2's sum of two numbers of which neither the operands nor the result can leave the ordinary range.
    template <class V>
    PS2SF_INLINE typename V::F add(typename V::F fa, typename V::F fb)
    {
        const auto a = V::i(fa), b = V::i(fb);
        const auto one = V::set(1), ones = V::set(-1);
        const auto ea = V::template srl<24>(V::addi(a, a)), eb = V::template srl<24>(V::addi(b, b));
        // max(d - 1, 0) for either operand as the smaller one (16-bit saturating: the exponents are under 256).
        const auto cutA = V::subs16(eb, V::addi(ea, one)), cutB = V::subs16(ea, V::addi(eb, one));
        // 24 or more: nothing of the smaller operand is left (a shift would leave part of its exponent).
        const auto keepA = V::andnot(V::gt(cutA, V::set(23)), V::sllv(ones, cutA));
        const auto keepB = V::andnot(V::gt(cutB, V::set(23)), V::sllv(ones, cutB));
        return V::add(V::f(V::band(a, keepA)), V::f(V::band(b, keepB)));
    }

    // Lanes (all ones) of a * b whose product is one ulp low, among the lanes `small` (|e| under its limit). Both
    // operands are ordinary there and b's low 16 mantissa bits are not all zero. The rule is simd::mul's.
    template <class V>
    PS2SF_INLINE typename V::I borrow(typename V::F fa, typename V::F fb, typename V::I small)
    {
        const auto a = V::i(fa), b = V::i(fb);
        const auto one = V::set(1);
        const auto aZero = V::eq(V::band(a, V::set(0xFFFF)), V::zero());
        const auto tbit = V::band(V::andnot(V::band(V::template srl<14>(b), V::template srl<13>(b)), V::template srl<15>(b)), one);
        const auto none = V::band(V::eq(V::band(b, V::set(0x2AA)), V::zero()), V::eq(V::band(V::template srl<11>(b), one), tbit));
        auto low = V::andnot(none, aZero);
        const auto general = V::andnot(aZero, small);
        if (V::mask(V::f(general)) != 0u)
        {
            const auto mant = V::set(0x7FFFFF), hidden = V::set(0x800000);
            const auto am = V::bor(V::band(a, mant), hidden), bm = V::bor(V::band(b, mant), hidden);
            const auto differs = V::band(V::xori(V::booth(am, bm), V::mullo(am, bm)), V::set(0x8000));
            low = V::bor(low, V::andnot(V::eq(differs, V::zero()), general));
        }
        return V::band(low, small);
    }

    // K vectors of rows (one or two rows each) times the matrix with the columns c0..c3. False: an input is outside the
    // range, nothing is written. out[k]: the results; last: the last vector's sum before its fourth product.
    template <class V, int K>
    PS2SF_INLINE bool product(__m128 c0, __m128 c1, __m128 c2, __m128 c3, const typename V::F (&rows)[K], typename V::F (&out)[K],
                              typename V::F &last)
    {
        using F = typename V::F;
        const F c[4] = {V::wide(c0), V::wide(c1), V::wide(c2), V::wide(c3)};
        bool checkProducts;
        // The range of every input: the largest magnitude, and the smallest that is not zero (0 - 1 wraps to the top).
        {
            const __m128i abs = _mm_set1_epi32(kAbs), one = _mm_set1_epi32(1);
            const __m128i a0 = _mm_and_si128(_mm_castps_si128(c0), abs), a1 = _mm_and_si128(_mm_castps_si128(c1), abs);
            const __m128i a2 = _mm_and_si128(_mm_castps_si128(c2), abs), a3 = _mm_and_si128(_mm_castps_si128(c3), abs);
            __m128i high = _mm_max_epi32(_mm_max_epi32(a0, a1), _mm_max_epi32(a2, a3));
            __m128i low = _mm_min_epu32(_mm_min_epu32(_mm_sub_epi32(a0, one), _mm_sub_epi32(a1, one)),
                                        _mm_min_epu32(_mm_sub_epi32(a2, one), _mm_sub_epi32(a3, one)));
            for (int k = 0; k < K; ++k)
            {
                const auto r = V::band(V::i(rows[k]), V::set(kAbs));
                const auto r1 = V::subi(r, V::set(1));
                if constexpr (sizeof(F) == 32)
                {
                    high = _mm_max_epi32(high, _mm_max_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
                    low = _mm_min_epu32(low, _mm_min_epu32(_mm256_castsi256_si128(r1), _mm256_extracti128_si256(r1, 1)));
                }
                else
                {
                    high = _mm_max_epi32(high, r);
                    low = _mm_min_epu32(low, r1);
                }
            }
            const __m128i lowest = _mm_set1_epi32(kLowest - 1), bound = _mm_set1_epi32(kLow - 1);
            const __m128i ok = _mm_andnot_si128(_mm_cmpgt_epi32(high, _mm_set1_epi32(kHigh - 1)), _mm_cmpeq_epi32(_mm_min_epu32(low, lowest), lowest));
            if (_mm_movemask_ps(_mm_castsi128_ps(ok)) != 0xF) [[unlikely]]
                return false;
            checkProducts = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_min_epu32(low, bound), bound))) != 0xF;
        }
        const auto abs = V::set(kAbs), expo = V::set(kExponent);
        const F power[4] = {V::f(V::band(V::i(c[0]), expo)), V::f(V::band(V::i(c[1]), expo)), V::f(V::band(V::i(c[2]), expo)),
                            V::f(V::band(V::i(c[3]), expo))};
        const F scale = V::f(V::set((127 - 31) << 23)); // 2^-31
        F p[K][4], b[K][4], small[K][4];
        auto any = V::zero();
        for (int k = 0; k < K; ++k)
        {
            const auto r = V::i(rows[k]);
            const auto exact = V::eq(V::band(r, V::set(0xFFFF)), V::zero());
            const F limit = V::mul(V::f(V::andnot(exact, V::band(r, expo))), scale);
            b[k][0] = V::template splat<0>(rows[k]);
            b[k][1] = V::template splat<1>(rows[k]);
            b[k][2] = V::template splat<2>(rows[k]);
            b[k][3] = V::template splat<3>(rows[k]);
            const F limits[4] = {V::template splat<0>(limit), V::template splat<1>(limit), V::template splat<2>(limit), V::template splat<3>(limit)};
            for (int j = 0; j < 4; ++j)
            {
                p[k][j] = V::mul(c[j], b[k][j]);
                const F e = V::f(V::band(V::i(V::fmsub(c[j], b[k][j], p[k][j])), abs));
                small[k][j] = V::less(e, V::mul(power[j], limits[j]));
                any = V::bor(any, V::i(small[k][j]));
            }
        }
        if (checkProducts)
        {
            auto least = V::set(-1); // (unsigned; a zero product wraps to the top)
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < 4; ++j)
                    least = V::minu(least, V::subi(V::band(V::i(p[k][j]), abs), V::set(1)));
            const auto bound = V::set(kLowProduct - 1);
            if (V::mask(V::f(V::eq(V::minu(least, bound), bound))) != V::kAll) [[unlikely]]
                return false;
        }
        if (V::mask(V::f(any)) != 0u)
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < 4; ++j) // (all ones is -1: one ulp less)
                    p[k][j] = V::f(V::addi(V::i(p[k][j]), borrow<V>(c[j], b[k][j], V::i(small[k][j]))));
        F sum[K];
        for (int k = 0; k < K; ++k)
        {
            sum[k] = add<V>(add<V>(p[k][0], p[k][1]), p[k][2]);
            out[k] = add<V>(sum[k], p[k][3]);
        }
        last = sum[K - 1];
        return true;
    }
} // namespace ps2mat

// One group, operation by operation: for inputs outside the range above.
PS2_FLOAT_NOINLINE inline __m128 ps2_vmatrix_slow(__m128 c0, __m128 c1, __m128 c2, __m128 c3, __m128 row, __m128 &acc)
{
    acc = ps2_vmul(c0, _mm_permute_ps(row, 0x00));
    acc = ps2_vmadd(acc, c1, _mm_permute_ps(row, 0x55));
    acc = ps2_vmadd(acc, c2, _mm_permute_ps(row, 0xAA));
    return ps2_vmadd(acc, c3, _mm_permute_ps(row, 0xFF));
}

// The matrix with the columns c0..c3 times one, two or four vectors. Out of line: about 200 instructions that every
// matrix product of the game then shares. Arguments and results in registers.
PS2_FLOAT_NOINLINE inline Ps2Matrix1 __vectorcall ps2_vmatrix1(__m128 c0, __m128 c1, __m128 c2, __m128 c3, __m128 r0)
{
    const __m128 rows[1] = {r0};
    __m128 out[1], last;
    if (ps2mat::product<ps2mat::V4, 1>(c0, c1, c2, c3, rows, out, last)) [[likely]]
        return {out[0], last};
    Ps2Matrix1 m;
    m.r0 = ps2_vmatrix_slow(c0, c1, c2, c3, r0, m.acc);
    return m;
}

PS2_FLOAT_NOINLINE inline Ps2Matrix2 __vectorcall ps2_vmatrix2(__m128 c0, __m128 c1, __m128 c2, __m128 c3, __m256 r01)
{
    const __m256 rows[1] = {r01};
    __m256 out[1], last;
    if (ps2mat::product<ps2mat::V8, 1>(c0, c1, c2, c3, rows, out, last)) [[likely]]
        return {out[0], _mm256_extractf128_ps(last, 1)};
    Ps2Matrix2 m;
    const __m128 a = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_castps256_ps128(r01), m.acc);
    const __m128 b = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_extractf128_ps(r01, 1), m.acc);
    m.r01 = _mm256_set_m128(b, a);
    return m;
}

PS2_FLOAT_NOINLINE inline Ps2Matrix4 __vectorcall ps2_vmatrix4(__m128 c0, __m128 c1, __m128 c2, __m128 c3, __m256 r01, __m256 r23)
{
    const __m256 rows[2] = {r01, r23};
    __m256 out[2], last;
    if (ps2mat::product<ps2mat::V8, 2>(c0, c1, c2, c3, rows, out, last)) [[likely]]
        return {out[0], out[1], _mm256_extractf128_ps(last, 1)};
    Ps2Matrix4 m;
    const __m128 a = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_castps256_ps128(r01), m.acc);
    const __m128 b = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_extractf128_ps(r01, 1), m.acc);
    const __m128 c = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_castps256_ps128(r23), m.acc);
    const __m128 d = ps2_vmatrix_slow(c0, c1, c2, c3, _mm256_extractf128_ps(r23, 1), m.acc);
    m.r01 = _mm256_set_m128(b, a);
    m.r23 = _mm256_set_m128(d, c);
    return m;
}
