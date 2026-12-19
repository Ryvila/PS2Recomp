#ifndef PS2_RUNTIME_MACROS_H
#define PS2_RUNTIME_MACROS_H
#include <cstdint>
#include <cmath>
#include <cstring>
#include <bit>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(USE_SSE2NEON)
#include "sse2neon.h"
#else
#include <immintrin.h> // For SSE/AVX intrinsics
#endif

#include "ps2_runtime.h"
#include "ps2_softfloat.h"
#include "ps2_softfloat_simd.h"

static inline int32_t Ps2ExtractEpi32(__m128i v, int index)
{
    switch (index & 3)
    {
    case 0:
        return _mm_extract_epi32(v, 0);
    case 1:
        return _mm_extract_epi32(v, 1);
    case 2:
        return _mm_extract_epi32(v, 2);
    default:
        return _mm_extract_epi32(v, 3);
    }
}

static inline int64_t Ps2ExtractEpi64(__m128i v, int index)
{
    if ((index & 1) == 0)
    {
        return _mm_cvtsi128_si64(v);
    }
    else
    {
        return _mm_extract_epi64(v, 1);
    }
}

static inline uint32_t ps2_clz32(uint32_t x)
{
    return static_cast<uint32_t>(std::countl_zero(x));
}

static inline uint64_t Ps2HiLoToU64(uint64_t hi, uint64_t lo)
{
    return ((hi & 0xFFFFFFFFull) << 32) | (lo & 0xFFFFFFFFull);
}

static inline uint64_t Ps2SignExt32ToU64(uint32_t v)
{
    return (uint64_t)(int64_t)(int32_t)v;
}

// PLZCW: Count leading bits that match the sign bit, minus 1.
// For positive values: count leading zeros minus 1 (excludes sign bit).
// For negative values: count leading ones minus 1 (excludes sign bit).
// Special cases: 0x00000000 -> 31, 0xFFFFFFFF -> 31.
static inline uint32_t ps2_plzcw32(uint32_t x)
{
    if (x == 0 || x == 0xFFFFFFFF)
        return 31;
    if (x & 0x80000000u)
        x = ~x; // If sign bit set, invert to count leading ones as zeros
    return static_cast<uint32_t>(std::countl_zero(x)) - 1;
}

#define PS2_BLENDV_PS(a, b, mask) _mm_blendv_ps((a), (b), (mask))
#define PS2_MIN_EPI32(a, b) _mm_min_epi32((a), (b))
#define PS2_MAX_EPI32(a, b) _mm_max_epi32((a), (b))
#define PS2_SHUFFLE_EPI8(v, mask) _mm_shuffle_epi8((v), (mask))

#define PS2_EXTRACT_EPI32(v, i) Ps2ExtractEpi32((v), (i))
#define PS2_EXTRACT_EPI64(v, i) Ps2ExtractEpi64((v), (i))

#define PS2_EXTRACT_EPI32_0(v) Ps2ExtractEpi32((v), 0)
#define PS2_EXTRACT_EPI32_1(v) Ps2ExtractEpi32((v), 1)
#define PS2_EXTRACT_EPI32_2(v) Ps2ExtractEpi32((v), 2)
#define PS2_EXTRACT_EPI32_3(v) Ps2ExtractEpi32((v), 3)

#define PS2_EXTRACT_EPI64_0(v) Ps2ExtractEpi64((v), 0)
#define PS2_EXTRACT_EPI64_1(v) Ps2ExtractEpi64((v), 1)

// Basic MIPS arithmetic operations
#define ADD32(a, b) ((uint32_t)((a) + (b)))
#define ADD32_OV(rs, rt, result32, overflow)              \
    do                                                    \
    {                                                     \
        int32_t _a = (int32_t)(rs);                       \
        int32_t _b = (int32_t)(rt);                       \
        int32_t _r = _a + _b;                             \
        overflow = (((_a ^ _b) >= 0) && ((_a ^ _r) < 0)); \
        result32 = (uint32_t)_r;                          \
    } while (0);
#define SUB32(a, b) ((uint32_t)((a) - (b)))
#define SUB32_OV(rs, rt, result32, overflow)             \
    do                                                   \
    {                                                    \
        int32_t _a = (int32_t)(rs);                      \
        int32_t _b = (int32_t)(rt);                      \
        int32_t _r = _a - _b;                            \
        overflow = (((_a ^ _b) < 0) && ((_a ^ _r) < 0)); \
        result32 = (uint32_t)_r;                         \
    } while (0);
#define MUL32(a, b) ((uint32_t)((a) * (b)))
#define DIV32(a, b) ((uint32_t)((a) / (b)))
#define AND32(a, b) ((uint32_t)((a) & (b)))
#define OR32(a, b) ((uint32_t)((a) | (b)))
#define XOR32(a, b) ((uint32_t)((a) ^ (b)))
#define NOR32(a, b) ((uint32_t)(~((a) | (b))))
#define SLL32(a, b) ((uint32_t)((a) << (b)))
#define SRL32(a, b) ((uint32_t)((a) >> (b)))
#define SRA32(a, b) ((uint32_t)((int32_t)(a) >> (b)))
#define SLT32(a, b) ((uint32_t)((int32_t)(a) < (int32_t)(b) ? 1 : 0))
#define SLTU32(a, b) ((uint32_t)((a) < (b) ? 1 : 0))

// PS2-specific 128-bit MMI operations
#define PS2_PEXTLW(a, b) _mm_unpacklo_epi32((__m128i)(b), (__m128i)(a))
#define PS2_PEXTUW(a, b) _mm_unpackhi_epi32((__m128i)(b), (__m128i)(a))
#define PS2_PEXTLH(a, b) _mm_unpacklo_epi16((__m128i)(b), (__m128i)(a))
#define PS2_PEXTUH(a, b) _mm_unpackhi_epi16((__m128i)(b), (__m128i)(a))
#define PS2_PEXTLB(a, b) _mm_unpacklo_epi8((__m128i)(b), (__m128i)(a))
#define PS2_PEXTUB(a, b) _mm_unpackhi_epi8((__m128i)(b), (__m128i)(a))
#define PS2_PADDW(a, b) _mm_add_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PSUBW(a, b) _mm_sub_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PMAXW(a, b) PS2_MAX_EPI32((__m128i)(a), (__m128i)(b))
#define PS2_PMINW(a, b) PS2_MIN_EPI32((__m128i)(a), (__m128i)(b))
#define PS2_PADDH(a, b) _mm_add_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PSUBH(a, b) _mm_sub_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PMAXH(a, b) _mm_max_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PMINH(a, b) _mm_min_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PADDB(a, b) _mm_add_epi8((__m128i)(a), (__m128i)(b))
#define PS2_PSUBB(a, b) _mm_sub_epi8((__m128i)(a), (__m128i)(b))
#define PS2_PAND(a, b) _mm_and_si128((__m128i)(a), (__m128i)(b))
#define PS2_POR(a, b) _mm_or_si128((__m128i)(a), (__m128i)(b))
#define PS2_PXOR(a, b) _mm_xor_si128((__m128i)(a), (__m128i)(b))
#define PS2_PNOR(a, b) _mm_xor_si128(_mm_or_si128((__m128i)(a), (__m128i)(b)), _mm_set1_epi32(0xFFFFFFFF))

// PS2 float semantics (EE FPU and VU0 macro mode). The PS2 format has no Inf, NaN or denormals:
//   - exponent 255 is an ordinary exponent, so 0x7F800000 is 2^128 and the largest value is 0x7FFFFFFF;
//   - exponent 0 is zero whatever the mantissa holds;
//   - a result of 2^129 or more saturates to +-0x7FFFFFFF, one below 2^-126 becomes +-0;
//   - x/0 gives +-0x7FFFFFFF.
// The arithmetic itself (truncation, the cut addend, the Booth multiplier, the digit-recurrence divider) is
// bit-exact with the hardware: ps2_softfloat.h, with inline fast paths below. Checked against the hardware results
// in ps2autotests (tests/cpu/ee_fpu).
#if defined(_MSC_VER)
#define PS2_FLOAT_NOINLINE __declspec(noinline)
#else
#define PS2_FLOAT_NOINLINE __attribute__((noinline))
#endif

constexpr uint32_t PS2_FLOAT_MAX_BITS = 0x7FFFFFFFu;
constexpr uint32_t PS2_FLOAT_EXP_MASK = 0x7F800000u;
constexpr uint32_t PS2_FLOAT_SIGN_MASK = 0x80000000u;

// True when a host float operation cannot be trusted with x: exponent 255, or exponent 0 with a mantissa.
inline bool ps2_fspecial(float x)
{
    const uint32_t t = std::bit_cast<uint32_t>(x) & 0x7FFFFFFFu;
    return t != 0u && (t - 0x00800000u) >= 0x7F000000u;
}

inline double ps2_to_double(float x)
{
    uint32_t b = std::bit_cast<uint32_t>(x);
    const uint32_t exponent = b & PS2_FLOAT_EXP_MASK;
    if (exponent == 0u)
        return static_cast<double>(std::bit_cast<float>(b & PS2_FLOAT_SIGN_MASK));
    if (exponent == PS2_FLOAT_EXP_MASK)
        return static_cast<double>(std::bit_cast<float>(b - 0x00800000u)) * 2.0;
    return static_cast<double>(x);
}

// True when the host result r is a normal number. An exponent-255 operand always leaves exponent 255 in the host result
// of an addition, subtraction or multiplication (Inf or NaN), so this finds those operands as well.
inline bool ps2_fnormal(float r)
{
    return (std::bit_cast<uint32_t>(r) * 2u + 0x01000000u) >= 0x02000000u;
}

// [legendia] EE FPU arithmetic, bit-exact with the hardware (ps2_softfloat.h; checked against ps2autotests
// tests/cpu/ee_fpu, see ps2xTest/src/ps2_fpu_hw_tests.cpp). Each operation has an inline fast path that gives the
// same bits as the exact model, proven case by case below and checked against it on random and edge operands
// (ps2xTest PS2FpuHardware). Everything else goes to the exact model.
PS2_FLOAT_NOINLINE inline float ps2_fadd_exact(uint32_t a, uint32_t b) { return std::bit_cast<float>(ps2sf::add(a, b).bits); }
PS2_FLOAT_NOINLINE inline float ps2_fmul_exact(uint32_t a, uint32_t b) { return std::bit_cast<float>(ps2sf::mul(a, b).bits); }
template <bool Sub>
PS2_FLOAT_NOINLINE inline float ps2_fmadd_exact(uint32_t acc, uint32_t a, uint32_t b)
{
    return std::bit_cast<float>(ps2sf::mulAdd<Sub>(acc, a, b).bits);
}

// A host result in round-toward-zero that is certainly the PS2 result's range: normal, and not +-FLT_MAX, which is
// also what an overflow into exponent 255 (an ordinary PS2 number) leaves in round-toward-zero.
inline bool ps2_frz_normal(float r)
{
    return ps2_fnormal(r) && (std::bit_cast<uint32_t>(r) & 0x7FFFFFFFu) != 0x7F7FFFFFu;
}

// ADD.S. The hardware first cuts the smaller operand (exponent difference d) down to the bits from d - 1 up,
// then adds exactly and truncates. With the host in round-toward-zero (MXCSR, set by the EE thread) the host sum of
// the cut operands is that same truncated sum whenever it is a normal number below FLT_MAX; a zero sum of operands
// with exponents of 24 or more is an exact cancellation (+0 on both). d >= 25 leaves the larger operand. An
// operand with exponent 0 is zero: the result is the other operand, and two zeros give -0 only when both are
// negative. Exponent 255 and results outside those ranges go to the exact model.
inline float ps2_fadd_bits(uint32_t ua, uint32_t ub)
{
    const uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
    if (ea == 0u || eb == 0u)
        return std::bit_cast<float>(eb != 0u ? ub : ea != 0u ? ua : (ua & ub & 0x80000000u));
    if (ea == 255u || eb == 255u)
        return ps2_fadd_exact(ua, ub);
    const int d = static_cast<int>(ea) - static_cast<int>(eb);
    uint32_t ca = ua, cb = ub;
    if (d >= 25)
        return std::bit_cast<float>(ua);
    if (d <= -25)
        return std::bit_cast<float>(ub);
    // With equal signs the cut never changes the truncated sum (ps2_softfloat_simd.h); only cut when they differ.
    if (((ua ^ ub) & 0x80000000u) != 0u)
    {
        if (d > 0)
            cb &= ~0u << (d - 1);
        else if (d < 0)
            ca &= ~0u << (-d - 1);
    }
    const float r = std::bit_cast<float>(ca) + std::bit_cast<float>(cb);
    if (ps2_frz_normal(r))
        return r;
    if ((std::bit_cast<uint32_t>(r) & 0x7FFFFFFFu) == 0u && ea >= 24u && eb >= 24u)
        return 0.0f;
    return ps2_fadd_exact(ua, ub);
}

inline float ps2_fadd(float a, float b) { return ps2_fadd_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)); }

// SUB.S is ADD.S of the negated operand, including the signs of zero results.
inline float ps2_fsub(float a, float b) { return ps2_fadd_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b) ^ 0x80000000u); }

// MUL.S. An operand with exponent 0 gives a zero with the sign of a xor b. Otherwise the Booth multiplier's
// product is the exact 48-bit mantissa product or that minus 2^15, so the PS2 result is the round-toward-zero host
// product, or that minus 1 in its bit pattern when the subtraction borrows across the kept bits. A borrow needs the
// exact product's bits below the kept ones (23, or 24 when the mantissa product needed renormalising) to be under
// 2^15; only then is the Booth sum's bit 15 looked at. Exponent 255 operands and host products with exponent 1
// (where the borrow could underflow), 255 or FLT_MAX go to the exact model.
// The host product rb, less 1 when the Booth correction borrows (out of line: exact products only).
PS2_FLOAT_NOINLINE inline float ps2_fmul_borrow(uint32_t am, uint32_t bm, uint32_t rb)
{
    return std::bit_cast<float>(rb - (ps2sf::boothCorrection(am, bm) != 0u ? 1u : 0u));
}

inline float ps2_fmul(float a, float b)
{
    const float r = a * b;
    const uint32_t ua = std::bit_cast<uint32_t>(a), ub = std::bit_cast<uint32_t>(b);
    const uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
    const uint32_t rb = std::bit_cast<uint32_t>(r), er = (rb >> 23) & 0xFFu;
    if (ea - 1u < 254u && eb - 1u < 254u && er >= 2u && ps2_frz_normal(r))
    {
        const uint32_t am = (ua & 0x7FFFFFu) | 0x800000u, bm = (ub & 0x7FFFFFu) | 0x800000u;
        const uint64_t full = static_cast<uint64_t>(am) * bm;
        const uint32_t low = static_cast<uint32_t>(full) & (er == ea + eb - 126u ? 0xFFFFFFu : 0x7FFFFFu);
        if (low >= 0x8000u)
            return r;
        return ps2_fmul_borrow(am, bm, rb);
    }
    if (ea == 0u || eb == 0u)
        return std::bit_cast<float>((ua ^ ub) & 0x80000000u);
    return ps2_fmul_exact(ua, ub);
}

// MADD.S / MSUB.S: ACC +- fs*ft. A product that cannot be an overflow (operand exponents 1..254, host product
// normal below FLT_MAX) is ps2_fmul's and is then added like ADD.S; an overflowed product makes the result +-max
// whatever ACC is, which the exact model handles with everything else.
inline bool ps2_fmul_no_overflow(float a, float b, float r)
{
    const uint32_t ea = (std::bit_cast<uint32_t>(a) >> 23) & 0xFFu, eb = (std::bit_cast<uint32_t>(b) >> 23) & 0xFFu;
    return (ea == 0u || eb == 0u) || (ea != 255u && eb != 255u && ps2_frz_normal(r));
}

inline float ps2_fmadd(float acc, float a, float b)
{
    const float r = a * b;
    return ps2_fmul_no_overflow(a, b, r) ? ps2_fadd(acc, ps2_fmul(a, b))
                                         : ps2_fmadd_exact<false>(std::bit_cast<uint32_t>(acc), std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b));
}

inline float ps2_fmsub(float acc, float a, float b)
{
    const float r = a * b;
    return ps2_fmul_no_overflow(a, b, r) ? ps2_fsub(acc, ps2_fmul(a, b))
                                         : ps2_fmadd_exact<true>(std::bit_cast<uint32_t>(acc), std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b));
}

// DIV.S, SQRT.S, RSQRT.S: the hardware's digit recurrence leaves the truncated quotient or one ulp above it,
// depending on the final partial remainder, so there is no shortcut; the recurrence itself runs (25 steps).
inline float ps2_fdiv(float a, float b)
{
    return std::bit_cast<float>(ps2sf::div(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)).bits);
}

inline float ps2_fsqrt(float a)
{
    return std::bit_cast<float>(ps2sf::sqrt(std::bit_cast<uint32_t>(a)).bits);
}

inline float ps2_frsqrt(float a, float b)
{
    return std::bit_cast<float>(ps2sf::rsqrt(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)).bits);
}

// [legendia] VU0 macro-mode arithmetic (COP2 in EE code), with the same PS2 arithmetic as the FPU (ps2_softfloat.h;
// PCSX2's soft-float model applies it to the VU FMAC as well). The SIMD fast paths are in ps2_softfloat_simd.h
// (shared with the compiled VU1); when a lane does not qualify, every lane goes through the scalar function.
// Lanes outside the dest mask are computed too and discarded by the caller's blend.
// Lanes not in okMask through the scalar function; the others keep r.
template <typename Fn>
PS2_FLOAT_NOINLINE inline __m128 ps2_vlanes(__m128 a, __m128 b, __m128 r, uint32_t okMask, Fn fn)
{
    alignas(16) float la[4], lb[4], lr[4];
    _mm_store_ps(la, a);
    _mm_store_ps(lb, b);
    _mm_store_ps(lr, r);
    for (int i = 0; i < 4; ++i)
        if ((okMask & (1u << i)) == 0u)
            lr[i] = fn(la[i], lb[i]);
    return _mm_load_ps(lr);
}

PS2SF_INLINE __m128 ps2_vadd(__m128 a, __m128 b)
{
    uint32_t ok;
    const __m128 r = ps2sf::simd::add(a, b, ok);
    return ok == 0xFu ? r : ps2_vlanes(a, b, r, ok, [](float x, float y) { return ps2_fadd(x, y); });
}

PS2SF_INLINE __m128 ps2_vsub(__m128 a, __m128 b)
{
    uint32_t ok;
    const __m128 r = ps2sf::simd::sub(a, b, ok);
    return ok == 0xFu ? r : ps2_vlanes(a, b, r, ok, [](float x, float y) { return ps2_fsub(x, y); });
}

PS2SF_INLINE __m128 ps2_vmul(__m128 a, __m128 b)
{
    uint32_t ok;
    const __m128 r = ps2sf::simd::mul(a, b, ok);
    return ok == 0xFu ? r : ps2_vlanes(a, b, r, ok, [](float x, float y) { return ps2_fmul(x, y); });
}

// ACC +- fs * ft (MADD, MSUB, OPMSUB and their ACC forms).
template <bool Sub>
PS2_FLOAT_NOINLINE inline __m128 ps2_vmadd_lanes(__m128 acc, __m128 a, __m128 b);
template <bool Sub>
PS2SF_INLINE __m128 ps2_vmadd_t(__m128 acc, __m128 a, __m128 b)
{
    uint32_t ok;
    const __m128 p = ps2sf::simd::mul(a, b, ok);
    if (ok == 0xFu)
        return Sub ? ps2_vsub(acc, p) : ps2_vadd(acc, p);
    return ps2_vmadd_lanes<Sub>(acc, a, b);
}

template <bool Sub>
PS2_FLOAT_NOINLINE inline __m128 ps2_vmadd_lanes(__m128 acc, __m128 a, __m128 b)
{
    alignas(16) float lc[4], la[4], lb[4], lr[4];
    _mm_store_ps(lc, acc);
    _mm_store_ps(la, a);
    _mm_store_ps(lb, b);
    for (int i = 0; i < 4; ++i)
        lr[i] = Sub ? ps2_fmsub(lc[i], la[i], lb[i]) : ps2_fmadd(lc[i], la[i], lb[i]);
    return _mm_load_ps(lr);
}
PS2SF_INLINE __m128 ps2_vmadd(__m128 acc, __m128 a, __m128 b) { return ps2_vmadd_t<false>(acc, a, b); }
PS2SF_INLINE __m128 ps2_vmsub(__m128 acc, __m128 a, __m128 b) { return ps2_vmadd_t<true>(acc, a, b); }

// [legendia] The same operations when only the lanes in R (bit i = lane i, x = bit 0) must come out right: the
// generated code passes the instruction's dest field (vu_translator.cpp), and its blend discards the other lanes (the
// MAC/status flags read only the dest lanes too). The SIMD checks then judge only those lanes, and a lane the
// instruction does not write never sends the operation to the scalar model. The written lanes are bit-identical to
// the full forms above.
template <uint32_t R, typename Fn>
PS2SF_INLINE __m128 ps2_vfixLanes(__m128 a, __m128 b, __m128 r, uint32_t ok, Fn fn)
{
    return (ok & R) == R ? r : ps2_vlanes(a, b, r, ok | (~R & 0xFu), fn);
}

template <uint32_t R>
PS2SF_INLINE __m128 ps2_vadd_l(__m128 a, __m128 b)
{
    if constexpr (R == 0u)
        return a;
    else
    {
        uint32_t ok;
        const __m128 r = ps2sf::simd::add(a, b, ok, R);
        return ps2_vfixLanes<R>(a, b, r, ok, [](float x, float y) { return ps2_fadd(x, y); });
    }
}

template <uint32_t R>
PS2SF_INLINE __m128 ps2_vsub_l(__m128 a, __m128 b)
{
    if constexpr (R == 0u)
        return a;
    else
    {
        uint32_t ok;
        const __m128 r = ps2sf::simd::sub(a, b, ok, R);
        return ps2_vfixLanes<R>(a, b, r, ok, [](float x, float y) { return ps2_fsub(x, y); });
    }
}

template <uint32_t R>
PS2SF_INLINE __m128 ps2_vmul_l(__m128 a, __m128 b)
{
    if constexpr (R == 0u)
        return a;
    else
    {
        uint32_t ok;
        const __m128 r = ps2sf::simd::mul(a, b, ok, R);
        return ps2_vfixLanes<R>(a, b, r, ok, [](float x, float y) { return ps2_fmul(x, y); });
    }
}

// The lanes in `lanes` through the scalar madd/msub model; the others are left as acc.
template <bool Sub>
PS2_FLOAT_NOINLINE inline __m128 ps2_vmadd_someLanes(__m128 acc, __m128 a, __m128 b, uint32_t lanes)
{
    alignas(16) float lc[4], la[4], lb[4];
    _mm_store_ps(lc, acc);
    _mm_store_ps(la, a);
    _mm_store_ps(lb, b);
    for (int i = 0; i < 4; ++i)
        if (lanes & (1u << i))
            lc[i] = Sub ? ps2_fmsub(lc[i], la[i], lb[i]) : ps2_fmadd(lc[i], la[i], lb[i]);
    return _mm_load_ps(lc);
}

template <bool Sub, uint32_t R>
PS2SF_INLINE __m128 ps2_vmadd_l(__m128 acc, __m128 a, __m128 b)
{
    if constexpr (R == 0u)
        return acc;
    else
    {
        uint32_t ok;
        const __m128 p = ps2sf::simd::mul(a, b, ok, R);
        if ((ok & R) == R)
            return Sub ? ps2_vsub_l<R>(acc, p) : ps2_vadd_l<R>(acc, p);
        return ps2_vmadd_someLanes<Sub>(acc, a, b, R);
    }
}

// MAX / MINI: the raw words compared as sign-magnitude integers, as MAX.S / MIN.S.
inline __m128 ps2_vmax(__m128 a, __m128 b) { return ps2sf::simd::max(a, b); }
inline __m128 ps2_vmin(__m128 a, __m128 b) { return ps2sf::simd::min(a, b); }

// VDIV / VSQRT / VRSQRT into Q (the FDIV unit; the same recurrence as the FPU).
inline float ps2_vu_div(float fs, float ft) { return ps2_fdiv(fs, ft); }
inline float ps2_vu_sqrt(float ft) { return ps2_fsqrt(ft); }
inline float ps2_vu_rsqrt(float fs, float ft) { return ps2_frsqrt(fs, ft); }

// [legendia] VCLIPw.xyz (macro mode): judges x, y, z of fs against +|w| and -|w| of ft and shifts the six flags into
// the clip register, bit 0 = x > +|w|, 1 = x < -|w|, 2 = +y, 3 = -y, 4 = +z, 5 = -z. Compared as ordered integers like
// the VU1 interpreter's CLIP (a w with exponent 0 counts as the largest denormal).
inline uint32_t ps2_vclip(uint32_t clip, __m128 fs, __m128 ft, int wField)
{
    alignas(16) uint32_t v[4];
    alignas(16) uint32_t t[4];
    _mm_store_ps(reinterpret_cast<float *>(v), fs);
    _mm_store_ps(reinterpret_cast<float *>(t), ft);
    const uint32_t wBits = t[wField & 3];
    const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
    uint32_t flags = 0u;
    for (int i = 0; i < 3; ++i)
    {
        if (static_cast<int32_t>(v[i]) > limit)
            flags |= 1u << (2 * i);
        if (static_cast<int32_t>(v[i] ^ 0x80000000u) > limit)
            flags |= 2u << (2 * i);
    }
    return ((clip << 6) | flags) & 0xFFFFFFu;
}

// [legendia] Flags of a macro-mode FMAC result (VU0), as VU1's updateFmacFlags: per lane in dest (x = 8 ... w = 1) the
// MAC register gets Z (bits 0-3) and S (bits 4-7); status bits 0/1 = any Z/S, and the same bits are OR-ed into the
// sticky bits 6/7. Results are already normalized (denormals flushed to +-0), so zero means +-0. U/O are not tracked.
template <typename Ctx>
inline void ps2_vu0_fmac_flags(Ctx *ctx, __m128 res, uint32_t dest)
{
    if (dest == 0u)
        return;
    const __m128i bits = _mm_castps_si128(res);
    const uint32_t signLanes = static_cast<uint32_t>(_mm_movemask_ps(res));
    const uint32_t zeroLanes = static_cast<uint32_t>(_mm_movemask_ps(
        _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()))));
    // movemask: bit 0 = x; VU lane order: x = bit 3.
    static constexpr uint8_t kRev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    const uint32_t z = kRev[zeroLanes & 15u] & dest;
    const uint32_t s = kRev[signLanes & 15u] & dest;
    ctx->vu0_mac_flags = z | (s << 4);
    const uint32_t status = (z ? 1u : 0u) | (s ? 2u : 0u);
    ctx->vu0_status = static_cast<uint16_t>((ctx->vu0_status & ~0xFu) | status | (status << 6));
}

// PS2 VU (Vector Unit) operations
#define PS2_VADD(a, b) ps2_vadd((__m128)(a), (__m128)(b))
#define PS2_VSUB(a, b) ps2_vsub((__m128)(a), (__m128)(b))
#define PS2_VMUL(a, b) ps2_vmul((__m128)(a), (__m128)(b))
#define PS2_VMADD(acc, a, b) ps2_vmadd((__m128)(acc), (__m128)(a), (__m128)(b))
#define PS2_VMSUB(acc, a, b) ps2_vmsub((__m128)(acc), (__m128)(a), (__m128)(b))
// [legendia] With the lanes the instruction writes (R: bit i = lane i), see ps2_vadd_l.
#define PS2_VADD_L(R, a, b) ps2_vadd_l<(R)>((__m128)(a), (__m128)(b))
#define PS2_VSUB_L(R, a, b) ps2_vsub_l<(R)>((__m128)(a), (__m128)(b))
#define PS2_VMUL_L(R, a, b) ps2_vmul_l<(R)>((__m128)(a), (__m128)(b))
#define PS2_VMADD_L(R, acc, a, b) ps2_vmadd_l<false, (R)>((__m128)(acc), (__m128)(a), (__m128)(b))
#define PS2_VMSUB_L(R, acc, a, b) ps2_vmadd_l<true, (R)>((__m128)(acc), (__m128)(a), (__m128)(b))
#define PS2_VMAX(a, b) ps2_vmax((__m128)(a), (__m128)(b))
#define PS2_VMIN(a, b) ps2_vmin((__m128)(a), (__m128)(b))
#define PS2_VBLEND(a, b, mask) PS2_BLENDV_PS((__m128)(a), (__m128)(b), (__m128)(mask))

// Memory access helpers - Hybrid Fast/Slow Path
// Fast path: Direct RDRAM access (masked).
// Slow path: Full runtime->Load/Store

static inline bool Ps2FastRangeIsContiguous(uint32_t offset, uint32_t bytes)
{
    return offset <= (PS2_RAM_SIZE - bytes);
}

static inline uint8_t Ps2FastRead8(const uint8_t *rdram, uint32_t addr)
{
    return rdram[addr & PS2_RAM_MASK];
}

static inline uint16_t Ps2FastRead16(const uint8_t *rdram, uint32_t addr)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint16_t)))
    {
        uint8_t wrapped[sizeof(uint16_t)];
        for (uint32_t i = 0; i < sizeof(uint16_t); ++i)
        {
            wrapped[i] = rdram[(offset + i) & PS2_RAM_MASK];
        }
        uint16_t value;
        std::memcpy(&value, wrapped, sizeof(value));
        return value;
    }

    uint16_t value;
    std::memcpy(&value, rdram + offset, sizeof(value));
    return value;
}

static inline uint32_t Ps2FastRead32(const uint8_t *rdram, uint32_t addr)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint32_t)))
    {
        uint8_t wrapped[sizeof(uint32_t)];
        for (uint32_t i = 0; i < sizeof(uint32_t); ++i)
        {
            wrapped[i] = rdram[(offset + i) & PS2_RAM_MASK];
        }
        uint32_t value;
        std::memcpy(&value, wrapped, sizeof(value));
        return value;
    }

    uint32_t value;
    std::memcpy(&value, rdram + offset, sizeof(value));
    return value;
}

static inline uint64_t Ps2FastRead64(const uint8_t *rdram, uint32_t addr)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint64_t)))
    {
        uint8_t wrapped[sizeof(uint64_t)];
        for (uint32_t i = 0; i < sizeof(uint64_t); ++i)
        {
            wrapped[i] = rdram[(offset + i) & PS2_RAM_MASK];
        }
        uint64_t value;
        std::memcpy(&value, wrapped, sizeof(value));
        return value;
    }

    uint64_t value;
    std::memcpy(&value, rdram + offset, sizeof(value));
    return value;
}

static inline __m128i Ps2FastRead128(const uint8_t *rdram, uint32_t addr)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(__m128i)))
    {
        alignas(16) uint8_t wrapped[sizeof(__m128i)];
        for (uint32_t i = 0; i < sizeof(__m128i); ++i)
        {
            wrapped[i] = rdram[(offset + i) & PS2_RAM_MASK];
        }
        __m128i value;
        std::memcpy(&value, wrapped, sizeof(value));
        return value;
    }

    __m128i value;
    std::memcpy(&value, rdram + offset, sizeof(value));
    return value;
}

static inline void Ps2FastWrite8(uint8_t *rdram, uint32_t addr, uint8_t value)
{
    rdram[addr & PS2_RAM_MASK] = value;
}

static inline void Ps2FastWrite16(uint8_t *rdram, uint32_t addr, uint16_t value)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint16_t)))
    {
        uint8_t wrapped[sizeof(uint16_t)];
        std::memcpy(wrapped, &value, sizeof(value));
        for (uint32_t i = 0; i < sizeof(uint16_t); ++i)
        {
            rdram[(offset + i) & PS2_RAM_MASK] = wrapped[i];
        }
        return;
    }
    std::memcpy(rdram + offset, &value, sizeof(value));
}

static inline void Ps2FastWrite32(uint8_t *rdram, uint32_t addr, uint32_t value)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint32_t)))
    {
        uint8_t wrapped[sizeof(uint32_t)];
        std::memcpy(wrapped, &value, sizeof(value));
        for (uint32_t i = 0; i < sizeof(uint32_t); ++i)
        {
            rdram[(offset + i) & PS2_RAM_MASK] = wrapped[i];
        }
        return;
    }
    std::memcpy(rdram + offset, &value, sizeof(value));
}

static inline void Ps2FastWrite64(uint8_t *rdram, uint32_t addr, uint64_t value)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(uint64_t)))
    {
        uint8_t wrapped[sizeof(uint64_t)];
        std::memcpy(wrapped, &value, sizeof(value));
        for (uint32_t i = 0; i < sizeof(uint64_t); ++i)
        {
            rdram[(offset + i) & PS2_RAM_MASK] = wrapped[i];
        }
        return;
    }
    std::memcpy(rdram + offset, &value, sizeof(value));
}

static inline void Ps2FastWrite128(uint8_t *rdram, uint32_t addr, __m128i value)
{
    const uint32_t offset = addr & PS2_RAM_MASK;
    if (!Ps2FastRangeIsContiguous(offset, sizeof(__m128i)))
    {
        alignas(16) uint8_t wrapped[sizeof(__m128i)];
        std::memcpy(wrapped, &value, sizeof(value));
        for (uint32_t i = 0; i < sizeof(__m128i); ++i)
        {
            rdram[(offset + i) & PS2_RAM_MASK] = wrapped[i];
        }
        return;
    }
    std::memcpy(rdram + offset, &value, sizeof(value));
}

#define FAST_READ8(addr) Ps2FastRead8(rdram, (uint32_t)(addr))
#define FAST_READ16(addr) Ps2FastRead16(rdram, (uint32_t)(addr))
#define FAST_READ32(addr) Ps2FastRead32(rdram, (uint32_t)(addr))
#define FAST_READ64(addr) Ps2FastRead64(rdram, (uint32_t)(addr))
#define FAST_READ128(addr) Ps2FastRead128(rdram, (uint32_t)(addr))

#define FAST_WRITE8(addr, val) Ps2FastWrite8(rdram, (uint32_t)(addr), (uint8_t)(val))
#define FAST_WRITE16(addr, val) Ps2FastWrite16(rdram, (uint32_t)(addr), (uint16_t)(val))
#define FAST_WRITE32(addr, val) Ps2FastWrite32(rdram, (uint32_t)(addr), (uint32_t)(val))
#define FAST_WRITE64(addr, val) Ps2FastWrite64(rdram, (uint32_t)(addr), (uint64_t)(val))
#define FAST_WRITE128(addr, val) Ps2FastWrite128(rdram, (uint32_t)(addr), (val))

// [legendia] Guest memory from generated code: inline functions instead of the lambdas these macros were (READ was
// `[&]() { ... }()`). The compiler kept hundreds of those lambdas out of line, so every guest load was a call, and the
// by-reference capture took the address of everything the address expression used, the registers held in locals
// (gpr_localizer.cpp) included, which then could not stay in host registers.
// The _AT forms take the instruction's pc: it is stored to ctx only on the slow path (the runtime's Load/Store, which
// read it for exceptions and the INTC spin detector) and for the store trace, so the generated code need not store
// the pc before every load and store. RAM, then the scratchpad, are inline; everything else is a call.
extern bool g_ps2WatchEnabled; // PS2X_WATCH (ps2_runtime_debug.cpp)
void ps2WatchWrite(uint32_t addr, uint32_t size, uint64_t lo, uint64_t hi, const char *op, uint32_t pc,
                   const R5900Context *ctx);

#if defined(_MSC_VER)
#define PS2_MEM_INLINE __forceinline
#define PS2_MEM_NOINLINE __declspec(noinline)
#else
#define PS2_MEM_INLINE inline __attribute__((always_inline))
#define PS2_MEM_NOINLINE __attribute__((noinline))
#endif

#define PS2_DEFINE_READ_AT(BITS, TYPE, LOAD, FAST)                                                                   \
    struct Ps2ReadSlow##BITS##Result                                                                                 \
    {                                                                                                                \
        TYPE v;                                                                                                      \
        uint64_t blockCycles;                                                                                        \
    };                                                                                                               \
    PS2_MEM_NOINLINE inline Ps2ReadSlow##BITS##Result ps2ReadSlow##BITS(uint8_t *rdram, R5900Context *ctx,           \
                                                                       PS2Runtime *runtime, uint32_t pc,             \
                                                                       uint32_t addr, uint64_t blockCycles)          \
    {                                                                                                                \
        ctx->pc = pc;                                                                                                \
        runtime->m_eeBlockCycles = blockCycles;                                                                      \
        const TYPE v = runtime->LOAD(rdram, ctx, addr);                                                              \
        return {v, runtime->m_eeBlockCycles};                                                                        \
    }                                                                                                                \
    /* bc: the block cycles not yet charged (the generated function's local copy, gpr_localizer.cpp, or the          \
       runtime's own member): the runtime path sees and updates them (e.g. Load32's INTC_STAT spin detection). */    \
    PS2_MEM_INLINE TYPE ps2Read##BITS##At(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t pc,       \
                                          uint32_t addr, uint64_t &bc)                                               \
    {                                                                                                                \
        /* Plain RAM below 32 MB (never special, never across the end): one compare. */                              \
        if (addr <= PS2_RAM_SIZE - sizeof(TYPE))                                                                     \
        {                                                                                                            \
            TYPE v;                                                                                                  \
            std::memcpy(&v, rdram + addr, sizeof(v));                                                                \
            return v;                                                                                                \
        }                                                                                                            \
        /* [legendia] The scratchpad next (~14 million accesses per second in the crowd, after RAM the most common): it \
           went through isSpecialAddress's range checks first. Same test and result, only earlier. */                \
        if (PS2Runtime::isScratchpadFast(addr, BITS / 8u))                                                           \
        {                                                                                                            \
            TYPE v;                                                                                                  \
            std::memcpy(&v, runtime->scratchpadAt(addr), sizeof(v));                                                 \
            return v;                                                                                                \
        }                                                                                                            \
        if (!PS2Runtime::isSpecialAddress(addr))                                                                     \
            return FAST(rdram, addr);                                                                                \
        const Ps2ReadSlow##BITS##Result r = ps2ReadSlow##BITS(rdram, ctx, runtime, pc, addr, bc);                    \
        bc = r.blockCycles;                                                                                          \
        return r.v;                                                                                                  \
    }
PS2_DEFINE_READ_AT(8, uint8_t, Load8, Ps2FastRead8)
PS2_DEFINE_READ_AT(16, uint16_t, Load16, Ps2FastRead16)
PS2_DEFINE_READ_AT(32, uint32_t, Load32, Ps2FastRead32)
PS2_DEFINE_READ_AT(64, uint64_t, Load64, Ps2FastRead64)
PS2_DEFINE_READ_AT(128, __m128i, Load128, Ps2FastRead128)
#undef PS2_DEFINE_READ_AT

// The store trace's values as two 64-bit halves.
PS2_MEM_INLINE uint64_t ps2TraceLo(uint64_t v) { return v; }
PS2_MEM_INLINE uint64_t ps2TraceHi(uint64_t) { return 0u; }
PS2_MEM_INLINE uint64_t ps2TraceLo(__m128i v) { return static_cast<uint64_t>(PS2_EXTRACT_EPI64_0(v)); }
PS2_MEM_INLINE uint64_t ps2TraceHi(__m128i v) { return static_cast<uint64_t>(PS2_EXTRACT_EPI64_1(v)); }

// DRAIN: a 32-bit scratchpad store runs the completed DMAC handlers when any wait (as Store32 does).
#define PS2_DEFINE_WRITE_AT(BITS, TYPE, STORE, FAST, DRAIN)                                                          \
    PS2_MEM_NOINLINE inline uint64_t ps2WriteSlow##BITS(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime,      \
                                                        uint32_t pc, uint32_t addr, TYPE value, uint64_t blockCycles) \
    {                                                                                                                \
        ctx->pc = pc;                                                                                                \
        runtime->m_eeBlockCycles = blockCycles;                                                                      \
        runtime->STORE(rdram, ctx, addr, value);                                                                     \
        return runtime->m_eeBlockCycles;                                                                             \
    }                                                                                                                \
    PS2_MEM_INLINE void ps2Write##BITS##At(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t pc,      \
                                           uint32_t addr, TYPE value, uint64_t &bc)                                  \
    {                                                                                                                \
        /* Plain RAM below 32 MB: one compare. */                                                                    \
        if (addr <= PS2_RAM_SIZE - sizeof(TYPE))                                                                     \
        {                                                                                                            \
            if (g_ps2WatchEnabled)                                                                                   \
                ps2WatchWrite(addr, BITS / 8u, ps2TraceLo(value), ps2TraceHi(value), "WRITE" #BITS, pc, ctx);        \
            std::memcpy(rdram + addr, &value, sizeof(value));                                                        \
            return;                                                                                                  \
        }                                                                                                            \
        /* [legendia] The scratchpad before isSpecialAddress (see the read above). */                                \
        if (PS2Runtime::isScratchpadFast(addr, BITS / 8u))                                                           \
        {                                                                                                            \
            if (g_ps2WatchEnabled)                                                                                   \
                ps2WatchWrite(addr, BITS / 8u, ps2TraceLo(value), ps2TraceHi(value), "WRITE" #BITS, pc, ctx);        \
            std::memcpy(runtime->scratchpadAt(addr), &value, sizeof(value));                                         \
            if (DRAIN)                                                                                               \
                bc = runtime->drainCompletedDmacIfPendingCycles(rdram, bc);                                          \
            return;                                                                                                  \
        }                                                                                                            \
        if (!PS2Runtime::isSpecialAddress(addr))                                                                     \
        {                                                                                                            \
            if (g_ps2WatchEnabled)                                                                                   \
                ps2WatchWrite(addr, BITS / 8u, ps2TraceLo(value), ps2TraceHi(value), "WRITE" #BITS, pc, ctx);        \
            FAST(rdram, addr, value);                                                                                \
            return;                                                                                                  \
        }                                                                                                            \
        bc = ps2WriteSlow##BITS(rdram, ctx, runtime, pc, addr, value, bc);                                           \
    }
PS2_DEFINE_WRITE_AT(8, uint8_t, Store8, Ps2FastWrite8, false)
PS2_DEFINE_WRITE_AT(16, uint16_t, Store16, Ps2FastWrite16, false)
PS2_DEFINE_WRITE_AT(32, uint32_t, Store32, Ps2FastWrite32, true)
PS2_DEFINE_WRITE_AT(64, uint64_t, Store64, Ps2FastWrite64, false)
PS2_DEFINE_WRITE_AT(128, __m128i, Store128, Ps2FastWrite128, false)
#undef PS2_DEFINE_WRITE_AT

// The trace of a store to a constant address (instruction_translator's fast write), with the instruction's pc.
PS2_MEM_INLINE void ps2TraceGuestWriteAt(uint32_t pc, uint8_t *, uint32_t addr, uint32_t size, uint64_t lo, uint64_t hi,
                                         const char *op, const R5900Context *ctx)
{
    if (g_ps2WatchEnabled)
        ps2WatchWrite(addr, size, lo, hi, op, pc, ctx);
}

// [legendia] The block cycles the memory paths pass to the runtime: the runtime's own member, or the generated
// function's local copy where gpr_localizer.cpp keeps one (it redefines PS2L_BC around that function).
#ifndef PS2L_BC
#define PS2L_BC (runtime->m_eeBlockCycles)
#endif
#define READ8_AT(pc, addr) ps2Read8At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), PS2L_BC)
#define READ16_AT(pc, addr) ps2Read16At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), PS2L_BC)
#define READ32_AT(pc, addr) ps2Read32At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), PS2L_BC)
#define READ64_AT(pc, addr) ps2Read64At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), PS2L_BC)
#define READ128_AT(pc, addr) ps2Read128At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), PS2L_BC)
#define WRITE8_AT(pc, addr, val) ps2Write8At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), static_cast<uint8_t>(val), PS2L_BC)
#define WRITE16_AT(pc, addr, val) ps2Write16At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), static_cast<uint16_t>(val), PS2L_BC)
#define WRITE32_AT(pc, addr, val) ps2Write32At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), static_cast<uint32_t>(val), PS2L_BC)
#define WRITE64_AT(pc, addr, val) ps2Write64At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), static_cast<uint64_t>(val), PS2L_BC)
#define WRITE128_AT(pc, addr, val) ps2Write128At(rdram, ctx, runtime, (pc), static_cast<uint32_t>(addr), (val), PS2L_BC)
// Without a known pc (code outside the generated functions, delay slots): the pc already in ctx.
#define READ8(addr) READ8_AT(ctx->pc, addr)
#define READ16(addr) READ16_AT(ctx->pc, addr)
#define READ32(addr) READ32_AT(ctx->pc, addr)
#define READ64(addr) READ64_AT(ctx->pc, addr)
#define READ128(addr) READ128_AT(ctx->pc, addr)
#define WRITE8(addr, val) WRITE8_AT(ctx->pc, addr, val)
#define WRITE16(addr, val) WRITE16_AT(ctx->pc, addr, val)
#define WRITE32(addr, val) WRITE32_AT(ctx->pc, addr, val)
#define WRITE64(addr, val) WRITE64_AT(ctx->pc, addr, val)
#define WRITE128(addr, val) WRITE128_AT(ctx->pc, addr, val)

// Packed Compare Greater Than (PCGT)
#define PS2_PCGTW(a, b) _mm_cmpgt_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PCGTH(a, b) _mm_cmpgt_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PCGTB(a, b) _mm_cmpgt_epi8((__m128i)(a), (__m128i)(b))

// Packed Add with Signed Saturation Word (PADDSW)
inline __m128i ps2_paddsw(__m128i a, __m128i b)
{

    __m128i sum = _mm_add_epi32(a, b);
    // Check for over/underflow. Clamp to either INT32_MIN/INT32_MAX.
    __m128i overflow = _mm_and_si128(_mm_xor_si128(a, sum),
                                     _mm_xor_si128(b, sum));
    // Extract input sign.
    overflow = _mm_srai_epi32(overflow, 31);
    __m128i input_sign = _mm_srai_epi32(a, 31);
    // Select saturation value based on overflow sign.
    #if defined(__SSE4_1__)
    __m128i sat = _mm_blendv_epi8(
        _mm_set1_epi32(INT32_MAX),
        _mm_set1_epi32(INT32_MIN),
        input_sign);
    return _mm_blendv_epi8(sum, sat, overflow);
    #else
    __m128i sat = _mm_or_si128(_mm_and_si128(input_sign, _mm_set1_epi32(INT32_MIN)),
                               _mm_andnot_si128(input_sign, _mm_set1_epi32(INT32_MAX)));
    return _mm_or_si128(_mm_and_si128(overflow, sat),
                        _mm_andnot_si128(overflow, sum));
    #endif
}
#define PS2_PADDSW(a, b) ps2_paddsw((__m128i)(a), (__m128i)(b))

// Packed Subtract with Signed Saturation Word (PSUBSW)
inline __m128i ps2_psubsw(__m128i a, __m128i b)
{
    __m128i diff = _mm_sub_epi32(a, b);
    // Check for over/underflow. Clamp to either INT32_MIN/INT32_MAX.
    __m128i overflow = _mm_and_si128(_mm_xor_si128(a, b),
                                     _mm_xor_si128(a, diff));
    // Extract input sign.
    overflow = _mm_srai_epi32(overflow, 31);
    __m128i input_sign = _mm_srai_epi32(a, 31);
    // Select saturation value based on overflow sign.
    #if defined(__SSE4_1__)
    __m128i sat = _mm_blendv_epi8(
        _mm_set1_epi32(INT32_MAX),
        _mm_set1_epi32(INT32_MIN),
        input_sign);
    return _mm_blendv_epi8(diff, sat, overflow);
    #else
    __m128i sat = _mm_or_si128(_mm_and_si128(input_sign, _mm_set1_epi32(INT32_MIN)),
                               _mm_andnot_si128(input_sign, _mm_set1_epi32(INT32_MAX)));
    return _mm_or_si128(_mm_and_si128(overflow, sat),
                        _mm_andnot_si128(overflow, diff));
    #endif

}
#define PS2_PSUBSW(a, b) ps2_psubsw((__m128i)(a), (__m128i)(b))

// Packed Compare Equal (PCEQ)
#define PS2_PCEQW(a, b) _mm_cmpeq_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PCEQH(a, b) _mm_cmpeq_epi16((__m128i)(a), (__m128i)(b))
#define PS2_PCEQB(a, b) _mm_cmpeq_epi8((__m128i)(a), (__m128i)(b))

// Packed Absolute (PABS)
#define PS2_PABSW(a) _mm_abs_epi32((__m128i)(a))
#define PS2_PABSH(a) _mm_abs_epi16((__m128i)(a))
#define PS2_PABSB(a) _mm_abs_epi8((__m128i)(a))

// Packed Pack (PPAC) - Packs larger elements into smaller ones
inline __m128i ps2_paddu32(__m128i a, __m128i b)
{
    __m128i sum = _mm_add_epi32(a, b);
    __m128i overflow = _mm_cmpgt_epi32(_mm_xor_si128(a, _mm_set1_epi32(INT32_MIN)),
                                       _mm_xor_si128(sum, _mm_set1_epi32(INT32_MIN)));
    return _mm_or_si128(sum, overflow); // overflow lanes become all-1s
}
inline __m128i ps2_psubu32(__m128i a, __m128i b)
{
    __m128i diff = _mm_sub_epi32(a, b);
    // Underflow if a < b (unsigned). Clamp to 0.
    __m128i underflow = _mm_cmpgt_epi32(_mm_xor_si128(b, _mm_set1_epi32(INT32_MIN)),
                                        _mm_xor_si128(a, _mm_set1_epi32(INT32_MIN)));
    return _mm_andnot_si128(underflow, diff); // underflow lanes become 0
}

inline __m128i ps2_ppacw(__m128i rs, __m128i rt)
{
    // rs = [rs3 rs2 rs1 rs0], rt = [rt3 rt2 rt1 rt0]
    return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(rt), _mm_castsi128_ps(rs), _MM_SHUFFLE(2, 0, 2, 0)));
}
#define PS2_PPACW(a, b) ps2_ppacw((__m128i)(a), (__m128i)(b))

inline __m128i ps2_ppach(__m128i rs, __m128i rt)
{
    const __m128i mask = _mm_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13,  // from rt: halfwords 0,2,4,6
        0, 1, 4, 5, 8, 9, 12, 13); // from rs: halfwords 0,2,4,6
    __m128i lo = _mm_shuffle_epi8(rt, mask);
    __m128i hi = _mm_shuffle_epi8(rs, mask);
    return _mm_unpacklo_epi64(lo, hi);
}
#define PS2_PPACH(a, b) ps2_ppach((__m128i)(a), (__m128i)(b))

inline __m128i ps2_ppacb(__m128i rs, __m128i rt)
{
    const __m128i mask = _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14,  // from rt: bytes 0,2,4,6,8,10,12,14
        0, 2, 4, 6, 8, 10, 12, 14); // from rs
    __m128i lo = _mm_shuffle_epi8(rt, mask);
    __m128i hi = _mm_shuffle_epi8(rs, mask);
    return _mm_unpacklo_epi64(lo, hi);
}
#define PS2_PPACB(a, b) ps2_ppacb((__m128i)(a), (__m128i)(b))

// Packed Interleave (PINT)
#define PS2_PINTH(a, b) _mm_unpacklo_epi16(_mm_shuffle_epi32((__m128i)(b), _MM_SHUFFLE(3, 2, 1, 0)), _mm_shuffle_epi32((__m128i)(a), _MM_SHUFFLE(3, 2, 1, 0)))
#define PS2_PINTEH(a, b) _mm_unpackhi_epi16(_mm_shuffle_epi32((__m128i)(b), _MM_SHUFFLE(3, 2, 1, 0)), _mm_shuffle_epi32((__m128i)(a), _MM_SHUFFLE(3, 2, 1, 0)))

// Packed Multiply-Add (PMADD)
#define PS2_PMADDW(a, b) _mm_add_epi32(_mm_mullo_epi32(_mm_shuffle_epi32((__m128i)(a), _MM_SHUFFLE(1, 0, 3, 2)), _mm_shuffle_epi32((__m128i)(b), _MM_SHUFFLE(1, 0, 3, 2))), _mm_mullo_epi32(_mm_shuffle_epi32((__m128i)(a), _MM_SHUFFLE(3, 2, 1, 0)), _mm_shuffle_epi32((__m128i)(b), _MM_SHUFFLE(3, 2, 1, 0))))

// Packed Variable Shifts
#define PS2_PSLLVW(a, b) _mm_custom_sllv_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PSRLVW(a, b) _mm_custom_srlv_epi32((__m128i)(a), (__m128i)(b))
#define PS2_PSRAVW(a, b) _mm_custom_srav_epi32((__m128i)(a), (__m128i)(b))

inline __m128i _mm_custom_sllv_epi32(__m128i a, __m128i count)
{
    alignas(16) int32_t a_arr[4];
    alignas(16) int32_t count_arr[4];
    alignas(16) int32_t result[4];

    std::memcpy(a_arr, &a, sizeof(a));
    std::memcpy(count_arr, &count, sizeof(count));

    for (int i = 0; i < 4; i++)
    {
        result[i] = a_arr[i] << (count_arr[i] & 0x1F);
    }

    __m128i out;
    std::memcpy(&out, result, sizeof(out));
    return out;
}

inline __m128i _mm_custom_srlv_epi32(__m128i a, __m128i count)
{
    int32_t a_arr[4], count_arr[4], result[4];
    _mm_storeu_si128((__m128i *)a_arr, a);
    _mm_storeu_si128((__m128i *)count_arr, count);
    for (int i = 0; i < 4; i++)
    {
        result[i] = (uint32_t)a_arr[i] >> (count_arr[i] & 0x1F);
    }
    return _mm_loadu_si128((__m128i *)result);
}

inline __m128i _mm_custom_srav_epi32(__m128i a, __m128i count)
{
    int32_t a_arr[4], count_arr[4], result[4];
    _mm_storeu_si128((__m128i *)a_arr, a);
    _mm_storeu_si128((__m128i *)count_arr, count);
    for (int i = 0; i < 4; i++)
    {
        result[i] = a_arr[i] >> (count_arr[i] & 0x1F);
    }
    return _mm_loadu_si128((__m128i *)result);
}

// PMFHL function implementations
inline __m128i ps2_u64_to_epi64_pair(uint64_t value)
{
    return _mm_set1_epi64x(static_cast<long long>(value));
}

// PMFHL/PMTHL see LO and HI as 128-bit registers: pipeline 0 in bits 0-63 (lo/hi) and pipeline 1 in
// bits 64-127 (lo1/hi1). PMFHL.LW after MULTU is how EE code reads a full 64-bit product.
inline int16_t ps2_saturate_s16(uint32_t word)
{
    const int32_t value = static_cast<int32_t>(word);
    return static_cast<int16_t>(value > 0x7FFF ? 0x7FFF : (value < -0x8000 ? -0x8000 : value));
}

inline int64_t ps2_pmfhl_slw_lane(uint64_t hi, uint64_t lo)
{
    const int64_t value = static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) | static_cast<uint32_t>(lo));
    if (value >= 0x7FFFFFFFll)
        return 0x7FFFFFFFll;
    if (value <= -0x80000000ll)
        return -0x80000000ll;
    return static_cast<int32_t>(lo);
}

template <typename Ctx>
inline __m128i ps2_pmfhl(const Ctx *ctx, int mode)
{
    const uint64_t lanes[4] = {ctx->lo, ctx->hi, ctx->lo1, ctx->hi1};
    switch (mode)
    {
    case 0: // LW
        return _mm_set_epi32(static_cast<int>(static_cast<uint32_t>(lanes[3])), static_cast<int>(static_cast<uint32_t>(lanes[2])),
                             static_cast<int>(static_cast<uint32_t>(lanes[1])), static_cast<int>(static_cast<uint32_t>(lanes[0])));
    case 1: // UW
        return _mm_set_epi32(static_cast<int>(lanes[3] >> 32), static_cast<int>(lanes[2] >> 32),
                             static_cast<int>(lanes[1] >> 32), static_cast<int>(lanes[0] >> 32));
    case 2: // SLW
        return _mm_set_epi64x(ps2_pmfhl_slw_lane(ctx->hi1, ctx->lo1), ps2_pmfhl_slw_lane(ctx->hi, ctx->lo));
    case 3: // LH: halfwords 0 and 2 of LO, HI, LO1, HI1
    {
        uint16_t h[8];
        for (int i = 0; i < 4; ++i)
        {
            h[i * 2] = static_cast<uint16_t>(lanes[i]);
            h[i * 2 + 1] = static_cast<uint16_t>(lanes[i] >> 32);
        }
        return _mm_set_epi16(static_cast<short>(h[7]), static_cast<short>(h[6]), static_cast<short>(h[5]), static_cast<short>(h[4]),
                             static_cast<short>(h[3]), static_cast<short>(h[2]), static_cast<short>(h[1]), static_cast<short>(h[0]));
    }
    default: // SH: every 32-bit word of LO, HI, LO1, HI1 saturated to 16 bits
    {
        int16_t h[8];
        for (int i = 0; i < 4; ++i)
        {
            h[i * 2] = ps2_saturate_s16(static_cast<uint32_t>(lanes[i]));
            h[i * 2 + 1] = ps2_saturate_s16(static_cast<uint32_t>(lanes[i] >> 32));
        }
        return _mm_set_epi16(h[7], h[6], h[5], h[4], h[3], h[2], h[1], h[0]);
    }
    }
}

template <typename Ctx>
inline void ps2_pmthl_lw(Ctx *ctx, __m128i value)
{
    alignas(16) uint32_t words[4];
    _mm_store_si128(reinterpret_cast<__m128i *>(words), value);
    ctx->lo = (ctx->lo & 0xFFFFFFFF00000000ull) | words[0];
    ctx->hi = (ctx->hi & 0xFFFFFFFF00000000ull) | words[1];
    ctx->lo1 = (ctx->lo1 & 0xFFFFFFFF00000000ull) | words[2];
    ctx->hi1 = (ctx->hi1 & 0xFFFFFFFF00000000ull) | words[3];
}

// [legendia] MMI multiply family (PMULTH/PMADDH/PMSUBH/PHMADH/PHMSBH, PMULTW/PMADDW/PMSUBW, PMULTUW/PMADDUW).
// LO and HI are 128-bit: LO.UL[0..1] = lo, LO.UL[2..3] = lo1 (HI likewise with hi/hi1). Each instruction works on
// independent 32-bit fields (halfword forms) or two independent 64-bit lanes (word forms, fields 0 and 2); the
// previous translation summed all lanes into one value. Semantics, including the undocumented fields and the
// hardware's rounding quirk in PMADDW/PMSUBW, follow the PCSX2 interpreter (pcsx2/MMI.cpp), the reference that has
// been tested against the console.
template <typename Ctx>
inline void ps2_mmi_get(const Ctx *ctx, uint32_t lo[4], uint32_t hi[4])
{
    lo[0] = static_cast<uint32_t>(ctx->lo); lo[1] = static_cast<uint32_t>(ctx->lo >> 32);
    lo[2] = static_cast<uint32_t>(ctx->lo1); lo[3] = static_cast<uint32_t>(ctx->lo1 >> 32);
    hi[0] = static_cast<uint32_t>(ctx->hi); hi[1] = static_cast<uint32_t>(ctx->hi >> 32);
    hi[2] = static_cast<uint32_t>(ctx->hi1); hi[3] = static_cast<uint32_t>(ctx->hi1 >> 32);
}
template <typename Ctx>
inline void ps2_mmi_set(Ctx *ctx, const uint32_t lo[4], const uint32_t hi[4])
{
    ctx->lo = lo[0] | (static_cast<uint64_t>(lo[1]) << 32);
    ctx->lo1 = lo[2] | (static_cast<uint64_t>(lo[3]) << 32);
    ctx->hi = hi[0] | (static_cast<uint64_t>(hi[1]) << 32);
    ctx->hi1 = hi[2] | (static_cast<uint64_t>(hi[3]) << 32);
}
inline void ps2_mmi_halves(__m128i v, int16_t h[8]) { _mm_storeu_si128(reinterpret_cast<__m128i *>(h), v); }
inline void ps2_mmi_words(__m128i v, uint32_t w[4]) { _mm_storeu_si128(reinterpret_cast<__m128i *>(w), v); }
template <typename Ctx>
inline void ps2_mmi_rd_lohi(Ctx *ctx, int rd, const uint32_t lo[4], const uint32_t hi[4])
{
    if (rd != 0)
        ctx->r[rd] = _mm_setr_epi32(static_cast<int>(lo[0]), static_cast<int>(hi[0]), static_cast<int>(lo[2]), static_cast<int>(hi[2]));
}
inline uint32_t ps2_mmi_prod(int16_t a, int16_t b) { return static_cast<uint32_t>(static_cast<int32_t>(a) * static_cast<int32_t>(b)); }

// Mode 0 = PMULTH, 1 = PMADDH, 2 = PMSUBH: field k (LO.UL[0,1], HI.UL[0,1], LO.UL[2,3], HI.UL[2,3]) = rs.h[k]*rt.h[k].
template <int Mode, typename Ctx>
inline void ps2_mmi_pmulth_family(Ctx *ctx, int rd, int rs, int rt)
{
    int16_t a[8], b[8];
    ps2_mmi_halves(ctx->r[rs], a);
    ps2_mmi_halves(ctx->r[rt], b);
    uint32_t lo[4], hi[4];
    ps2_mmi_get(ctx, lo, hi);
    uint32_t *const field[8] = {&lo[0], &lo[1], &hi[0], &hi[1], &lo[2], &lo[3], &hi[2], &hi[3]};
    for (int k = 0; k < 8; ++k)
    {
        const uint32_t p = ps2_mmi_prod(a[k], b[k]);
        *field[k] = Mode == 0 ? p : Mode == 1 ? *field[k] + p : *field[k] - p;
    }
    ps2_mmi_set(ctx, lo, hi);
    ps2_mmi_rd_lohi(ctx, rd, lo, hi);
}

// Sub = false: PHMADH, true: PHMSBH. Word field dd (0/2 of LO, 0/2 of HI) = rs.h[n+1]*rt.h[n+1] +- rs.h[n]*rt.h[n];
// field dd+1 = the first product (PHMSBH: its complement, undocumented hardware behaviour).
template <bool Sub, typename Ctx>
inline void ps2_mmi_phmadh_family(Ctx *ctx, int rd, int rs, int rt)
{
    int16_t a[8], b[8];
    ps2_mmi_halves(ctx->r[rs], a);
    ps2_mmi_halves(ctx->r[rt], b);
    uint32_t lo[4], hi[4];
    ps2_mmi_get(ctx, lo, hi);
    uint32_t *const dst[4] = {lo, hi, lo + 2, hi + 2};
    for (int i = 0; i < 4; ++i)
    {
        const int n = i * 2;
        const uint32_t first = ps2_mmi_prod(a[n + 1], b[n + 1]);
        const uint32_t second = ps2_mmi_prod(a[n], b[n]);
        dst[i][0] = Sub ? first - second : first + second;
        dst[i][1] = Sub ? ~first : first;
    }
    ps2_mmi_set(ctx, lo, hi);
    ps2_mmi_rd_lohi(ctx, rd, lo, hi);
}

// Word forms on lane dd (0, 1) from source word ss (0, 2).
inline int64_t ps2_mmi_div_quirk(int64_t v) { return static_cast<int32_t>(v / 4294967295ll); } // the hardware's >> 32, off by one
template <typename Ctx>
inline void ps2_mmi_pmaddw(Ctx *ctx, int rd, int rs, int rt)
{
    uint32_t s[4], t[4], lo[4], hi[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    ps2_mmi_get(ctx, lo, hi);
    uint64_t loLane[2], hiLane[2];
    for (int dd = 0; dd < 2; ++dd)
    {
        const int ss = dd * 2;
        const int64_t temp = static_cast<int64_t>(static_cast<int32_t>(s[ss])) * static_cast<int32_t>(t[ss]);
        int64_t temp2 = temp + static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(hi[ss]))) << 32);
        if (ss == 0 && ((t[0] & 0x7FFFFFFFu) == 0u || (t[0] & 0x7FFFFFFFu) == 0x7FFFFFFFu) && s[0] != t[0])
            temp2 += 0x70000000;
        temp2 = ps2_mmi_div_quirk(temp2);
        loLane[dd] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(temp) + lo[ss])));
        hiLane[dd] = static_cast<uint64_t>(temp2);
    }
    ctx->lo = loLane[0]; ctx->lo1 = loLane[1]; ctx->hi = hiLane[0]; ctx->hi1 = hiLane[1];
    if (rd != 0)
        ctx->r[rd] = _mm_setr_epi32(static_cast<int>(ctx->lo), static_cast<int>(ctx->hi), static_cast<int>(ctx->lo1), static_cast<int>(ctx->hi1));
}
template <typename Ctx>
inline void ps2_mmi_pmsubw(Ctx *ctx, int rd, int rs, int rt)
{
    uint32_t s[4], t[4], lo[4], hi[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    ps2_mmi_get(ctx, lo, hi);
    uint64_t loLane[2], hiLane[2];
    for (int dd = 0; dd < 2; ++dd)
    {
        const int ss = dd * 2;
        const int64_t temp = static_cast<int64_t>(static_cast<int32_t>(s[ss])) * static_cast<int32_t>(t[ss]);
        int64_t temp2 = static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(hi[ss]))) << 32) - temp;
        temp2 = ps2_mmi_div_quirk(temp2);
        loLane[dd] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(lo[ss] - static_cast<uint32_t>(temp))));
        hiLane[dd] = static_cast<uint64_t>(temp2);
    }
    ctx->lo = loLane[0]; ctx->lo1 = loLane[1]; ctx->hi = hiLane[0]; ctx->hi1 = hiLane[1];
    if (rd != 0)
        ctx->r[rd] = _mm_setr_epi32(static_cast<int>(ctx->lo), static_cast<int>(ctx->hi), static_cast<int>(ctx->lo1), static_cast<int>(ctx->hi1));
}
// Unsigned = false: PMULTW, true: PMULTUW. LO/HI lane = sign-extended low/high word of the product; rd lane = product.
template <bool Unsigned, typename Ctx>
inline void ps2_mmi_pmultw_family(Ctx *ctx, int rd, int rs, int rt)
{
    uint32_t s[4], t[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    uint64_t prod[2];
    for (int dd = 0; dd < 2; ++dd)
    {
        const int ss = dd * 2;
        prod[dd] = Unsigned ? static_cast<uint64_t>(s[ss]) * t[ss]
                            : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(s[ss])) * static_cast<int32_t>(t[ss]));
    }
    ctx->lo = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(prod[0])));
    ctx->hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(prod[0] >> 32)));
    ctx->lo1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(prod[1])));
    ctx->hi1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(prod[1] >> 32)));
    if (rd != 0)
        ctx->r[rd] = _mm_set_epi64x(static_cast<long long>(prod[1]), static_cast<long long>(prod[0]));
}
template <typename Ctx>
inline void ps2_mmi_pmadduw(Ctx *ctx, int rd, int rs, int rt)
{
    uint32_t s[4], t[4], lo[4], hi[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    ps2_mmi_get(ctx, lo, hi);
    uint64_t acc[2];
    for (int dd = 0; dd < 2; ++dd)
    {
        const int ss = dd * 2;
        acc[dd] = (static_cast<uint64_t>(lo[ss]) | (static_cast<uint64_t>(hi[ss]) << 32)) + static_cast<uint64_t>(s[ss]) * t[ss];
    }
    ctx->lo = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(acc[0])));
    ctx->hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(acc[0] >> 32)));
    ctx->lo1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(acc[1])));
    ctx->hi1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(acc[1] >> 32)));
    if (rd != 0)
        ctx->r[rd] = _mm_set_epi64x(static_cast<long long>(acc[1]), static_cast<long long>(acc[0]));
}

// [legendia] MMI divides (PCSX2 pcsx2/MMI.cpp semantics). They write only LO/HI, never rd. PDIVW/PDIVUW divide words 0
// and 2 into the two 64-bit lanes (sign-extended quotient in LO, remainder in HI); PDIVBW divides all four words of
// rs by halfword 0 of rt into the 32-bit fields of LO and HI. 0x80000000 / -1 gives 0x80000000 remainder 0; a zero
// divisor gives LO = (rs < 0) ? 1 : -1 (PDIVUW: -1) and HI = rs.
template <bool Unsigned, typename Ctx>
inline void ps2_mmi_pdivw_family(Ctx *ctx, int rs, int rt)
{
    uint32_t s[4], t[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    int64_t lo[2], hi[2];
    for (int dd = 0; dd < 2; ++dd)
    {
        const int ss = dd * 2;
        const int32_t a = static_cast<int32_t>(s[ss]), b = static_cast<int32_t>(t[ss]);
        if (Unsigned)
        {
            if (t[ss] != 0u)
            {
                lo[dd] = static_cast<int32_t>(s[ss] / t[ss]);
                hi[dd] = static_cast<int32_t>(s[ss] % t[ss]);
            }
            else
            {
                lo[dd] = -1;
                hi[dd] = a;
            }
        }
        else if (s[ss] == 0x80000000u && t[ss] == 0xFFFFFFFFu)
        {
            lo[dd] = static_cast<int32_t>(0x80000000u);
            hi[dd] = 0;
        }
        else if (b != 0)
        {
            lo[dd] = a / b;
            hi[dd] = a % b;
        }
        else
        {
            lo[dd] = a < 0 ? 1 : -1;
            hi[dd] = a;
        }
    }
    ctx->lo = static_cast<uint64_t>(lo[0]); ctx->lo1 = static_cast<uint64_t>(lo[1]);
    ctx->hi = static_cast<uint64_t>(hi[0]); ctx->hi1 = static_cast<uint64_t>(hi[1]);
}
template <typename Ctx>
inline void ps2_mmi_pdivbw(Ctx *ctx, int rs, int rt)
{
    uint32_t s[4], t[4], lo[4], hi[4];
    ps2_mmi_words(ctx->r[rs], s);
    ps2_mmi_words(ctx->r[rt], t);
    const int32_t d = static_cast<int16_t>(t[0] & 0xFFFFu);
    for (int n = 0; n < 4; ++n)
    {
        const int32_t a = static_cast<int32_t>(s[n]);
        if (s[n] == 0x80000000u && (t[0] & 0xFFFFu) == 0xFFFFu)
        {
            lo[n] = 0x80000000u;
            hi[n] = 0u;
        }
        else if (d != 0)
        {
            lo[n] = static_cast<uint32_t>(a / d);
            hi[n] = static_cast<uint32_t>(a % d);
        }
        else
        {
            lo[n] = static_cast<uint32_t>(a < 0 ? 1 : -1);
            hi[n] = static_cast<uint32_t>(a);
        }
    }
    ps2_mmi_set(ctx, lo, hi);
}

#define PS2_PMFHL_LW(ctx) ps2_pmfhl(ctx, 0)
#define PS2_PMFHL_UW(ctx) ps2_pmfhl(ctx, 1)
#define PS2_PMFHL_SLW(ctx) ps2_pmfhl(ctx, 2)
#define PS2_PMFHL_LH(ctx) ps2_pmfhl(ctx, 3)
#define PS2_PMFHL_SH(ctx) ps2_pmfhl(ctx, 4)
#define PS2_PMTHL_LW(ctx, value) ps2_pmthl_lw(ctx, value)

// FPU (COP1) operations
#define FPU_SET_ACC(ctx, res) (ctx->f_acc = res)
#define FPU_ADD_S(a, b) ps2_fadd((float)(a), (float)(b))
#define FPU_SUB_S(a, b) ps2_fsub((float)(a), (float)(b))
#define FPU_MUL_S(a, b) ps2_fmul((float)(a), (float)(b))
#define FPU_DIV_S(a, b) ps2_fdiv((float)(a), (float)(b))
#define FPU_RSQRT_S(a, b) ps2_frsqrt((float)(a), (float)(b))
// [legendia] MAX.S / MIN.S compare the raw words as sign-magnitude integers (-0 < +0, exponent 255 is a number,
// exponent 0 words are not flushed) and return one operand unchanged (ps2autotests tests/cpu/ee_fpu/arithmetic).
inline int64_t ps2_fminmax_key(float x)
{
    const uint32_t b = std::bit_cast<uint32_t>(x);
    return (b & 0x80000000u) ? -static_cast<int64_t>(b & 0x7FFFFFFFu) - 1 : static_cast<int64_t>(b);
}
#define FPU_MAX_S(a, b) (ps2_fminmax_key((float)(a)) >= ps2_fminmax_key((float)(b)) ? (float)(a) : (float)(b))
#define FPU_MIN_S(a, b) (ps2_fminmax_key((float)(a)) <= ps2_fminmax_key((float)(b)) ? (float)(a) : (float)(b))
#define FPU_MADD_S(acc, a, b) ps2_fmadd((float)(acc), (float)(a), (float)(b))
#define FPU_MSUB_S(acc, a, b) ps2_fmsub((float)(acc), (float)(a), (float)(b))
#define FPU_SQRT_S(a) ps2_fsqrt((float)(a))
// [legendia] ABS.S/NEG.S only clear or flip the sign bit, also for exponent-255 values (host NaN patterns).
#define FPU_ABS_S(a) std::bit_cast<float>(std::bit_cast<uint32_t>((float)(a)) & 0x7FFFFFFFu)
#define FPU_MOV_S(a) ((float)(a))
#define FPU_NEG_S(a) std::bit_cast<float>(std::bit_cast<uint32_t>((float)(a)) ^ 0x80000000u)
#define FPU_ROUND_L_S(a) ((int64_t)roundf((float)(a)))
#define FPU_TRUNC_L_S(a) ((int64_t)(float)(a))
#define FPU_CEIL_L_S(a) ((int64_t)ceilf((float)(a)))
#define FPU_FLOOR_L_S(a) ((int64_t)floorf((float)(a)))
#define FPU_ROUND_W_S(a) ((int32_t)nearbyintf((float)(a)))
#define FPU_TRUNC_W_S(a) ((int32_t)(float)(a))
#define FPU_CEIL_W_S(a) ((int32_t)ceilf((float)(a)))
#define FPU_FLOOR_W_S(a) ((int32_t)floorf((float)(a)))
#define FPU_CVT_S_W(a) ((float)(int32_t)(a))
#define FPU_CVT_S_L(a) ((float)(int64_t)(a))
// [legendia] EE CVT.W.S always truncates toward zero (FCR31 rounding mode is ignored) and saturates. The PS2 has
// no NaN: an exponent-255 value is just a large number and saturates by its sign.
static inline int32_t ps2FpuCvtWS(float v)
{
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & PS2_FLOAT_EXP_MASK) == PS2_FLOAT_EXP_MASK)
        return (bits & PS2_FLOAT_SIGN_MASK) ? static_cast<int32_t>(0x80000000u) : 0x7FFFFFFF;
    if (v >= 2147483648.0f) return 0x7FFFFFFF;
    if (v <= -2147483648.0f) return static_cast<int32_t>(0x80000000u);
    return static_cast<int32_t>(v);
}
// [legendia] C.cond.S on the EE compares PS2 values: an exponent-0 value is zero, an exponent-255 value is a number
// beyond FLT_MAX, and nothing is unordered (there is no NaN). Host comparisons are right only for normal values.
inline double ps2_fcmp_value(float x)
{
    return ps2_fspecial(x) ? ps2_to_double(x) : static_cast<double>(x);
}
#define FPU_CVT_W_S(a) ps2FpuCvtWS((float)(a))
#define FPU_CVT_L_S(a) ((int64_t)(float)(a))
#define FPU_C_F_S(a, b) (0)
#define FPU_C_UN_S(a, b) (0)
#define FPU_C_EQ_S(a, b) (ps2_fcmp_value((float)(a)) == ps2_fcmp_value((float)(b)))
#define FPU_C_UEQ_S(a, b) FPU_C_EQ_S(a, b)
#define FPU_C_OLT_S(a, b) (ps2_fcmp_value((float)(a)) < ps2_fcmp_value((float)(b)))
#define FPU_C_ULT_S(a, b) FPU_C_OLT_S(a, b)
#define FPU_C_OLE_S(a, b) (ps2_fcmp_value((float)(a)) <= ps2_fcmp_value((float)(b)))
#define FPU_C_ULE_S(a, b) FPU_C_OLE_S(a, b)
#define FPU_C_SF_S(a, b) (0)
#define FPU_C_NGLE_S(a, b) (0)
#define FPU_C_SEQ_S(a, b) FPU_C_EQ_S(a, b)
#define FPU_C_NGL_S(a, b) FPU_C_EQ_S(a, b)
#define FPU_C_LT_S(a, b) FPU_C_OLT_S(a, b)
#define FPU_C_NGE_S(a, b) FPU_C_OLT_S(a, b)
#define FPU_C_LE_S(a, b) FPU_C_OLE_S(a, b)
#define FPU_C_NGT_S(a, b) FPU_C_OLE_S(a, b)

// QFSRV: Quadword Funnel Shift Right Variable
// Concatenates rs || rt (256 bits) and right-shifts by SA bits, taking lower 128 bits.
inline __m128i ps2_qfsrv(__m128i rs, __m128i rt, uint32_t sa)
{
    if (sa == 0)
        return rt;
    if (sa >= 128)
    {
        if (sa >= 256)
            return _mm_setzero_si128();
        uint32_t shift = sa - 128;
        if (shift == 0)
            return rs;
        // Shift rs right by (sa-128) bits
        uint32_t byteShift = shift / 8;
        uint32_t bitShift = shift % 8;
        // Byte shift rs right
        alignas(16) uint8_t buf[16] = {};
        alignas(16) uint8_t src[16];
        _mm_store_si128((__m128i *)src, rs);
        for (uint32_t i = 0; i + byteShift < 16; i++)
            buf[i] = src[i + byteShift];
        __m128i result = _mm_load_si128((__m128i *)buf);
        if (bitShift > 0)
            result = _mm_or_si128(_mm_srli_epi64(result, bitShift),
                                  _mm_slli_epi64(_mm_bsrli_si128(result, 8), 64 - bitShift));
        return result;
    }
    // sa is 1..127: result = (rs || rt) >> sa, lower 128 bits
    uint32_t byteShift = sa / 8;
    uint32_t bitShift = sa % 8;
    alignas(16) uint8_t combined[32];
    _mm_store_si128((__m128i *)(combined), rt);      // low 128 bits
    _mm_store_si128((__m128i *)(combined + 16), rs); // high 128 bits
    // Shift right by byteShift bytes
    alignas(16) uint8_t shifted[16];
    for (uint32_t i = 0; i < 16; i++)
        shifted[i] = (i + byteShift < 32) ? combined[i + byteShift] : 0;
    __m128i result = _mm_load_si128((__m128i *)shifted);
    if (bitShift > 0)
    {
        uint8_t extra = (byteShift + 16 < 32) ? combined[byteShift + 16] : 0;
        __m128i hi_byte = _mm_insert_epi8(_mm_setzero_si128(), extra, 15);
        alignas(16) uint8_t src32[32];
        for (uint32_t i = 0; i < 32; i++)
            src32[i] = combined[i];
        uint64_t lo0, lo1, hi0, hi1;
        std::memcpy(&lo0, src32, 8);
        std::memcpy(&lo1, src32 + 8, 8);
        std::memcpy(&hi0, src32 + 16, 8);
        std::memcpy(&hi1, src32 + 24, 8);
        // 256-bit right shift by sa bits
        uint64_t r0, r1;
        if (sa < 64)
        {
            r0 = (lo0 >> sa) | (lo1 << (64 - sa));
            r1 = (lo1 >> sa) | (hi0 << (64 - sa));
        }
        else if (sa < 128)
        {
            uint32_t s = sa - 64;
            if (s == 0)
            {
                r0 = lo1;
                r1 = hi0;
            }
            else
            {
                r0 = (lo1 >> s) | (hi0 << (64 - s));
                r1 = (hi0 >> s) | (hi1 << (64 - s));
            }
        }
        else
        {
            r0 = 0;
            r1 = 0; // handled above
        }
        result = _mm_set_epi64x((long long)r1, (long long)r0);
    }
    return result;
}
#define PS2_QFSRV(rs, rt, sa) ps2_qfsrv((__m128i)(rs), (__m128i)(rt), (uint32_t)(sa))
#define PS2_PCPYLD(rs, rt) _mm_unpacklo_epi64(rt, rs)
#define PS2_PEXEH(rs) _mm_shufflelo_epi16(_mm_shufflehi_epi16(rs, _MM_SHUFFLE(2, 3, 0, 1)), _MM_SHUFFLE(2, 3, 0, 1))
#define PS2_PEXEW(rs) _mm_shuffle_epi32(rs, _MM_SHUFFLE(2, 3, 0, 1))
#define PS2_PROT3W(rs) _mm_shuffle_epi32(rs, _MM_SHUFFLE(0, 3, 2, 1))

// Additional VU0 operations

#define GPR_U32(ctx_ptr, reg_idx) ((reg_idx == 0) ? 0U : static_cast<uint32_t>(PS2_EXTRACT_EPI32_0(ctx_ptr->r[reg_idx])))
#define GPR_S32(ctx_ptr, reg_idx) ((reg_idx == 0) ? 0 : PS2_EXTRACT_EPI32_0(ctx_ptr->r[reg_idx]))
#define GPR_U64(ctx_ptr, reg_idx) ((reg_idx == 0) ? 0ULL : static_cast<uint64_t>(PS2_EXTRACT_EPI64_0(ctx_ptr->r[reg_idx])))
#define GPR_S64(ctx_ptr, reg_idx) ((reg_idx == 0) ? 0LL : PS2_EXTRACT_EPI64_0(ctx_ptr->r[reg_idx]))
#define GPR_VEC(ctx_ptr, reg_idx) ((reg_idx == 0) ? _mm_setzero_si128() : ctx_ptr->r[reg_idx])

static inline void Ps2SetGprLow64(R5900Context *ctx, int reg, __m128i new_low)
{
    if (reg != 0)
    {
        ctx->r[reg] = _mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(ctx->r[reg]), _mm_castsi128_pd(new_low)));
    }
}

#define SET_GPR_U32(ctx_ptr, reg_idx, val)                                \
    do                                                                    \
    {                                                                     \
        if ((reg_idx) != 0)                                               \
        {                                                                 \
            __m128i _newVal = _mm_cvtsi64_si128((int64_t)(int32_t)(val)); \
                                                                          \
            Ps2SetGprLow64(ctx_ptr, reg_idx, _newVal);                    \
        }                                                                 \
    } while (0)


#define SET_GPR_ZE32(ctx_ptr, reg_idx, val)                               \
    do                                                                    \
    {                                                                     \
        if ((reg_idx) != 0)                                               \
        {                                                                 \
            __m128i _newVal = _mm_cvtsi64_si128((int64_t)(uint32_t)(val)); \
            Ps2SetGprLow64(ctx_ptr, reg_idx, _newVal);                    \
        }                                                                 \
    } while (0)

#define SET_GPR_S32(ctx_ptr, reg_idx, val)                                \
    do                                                                    \
    {                                                                     \
        if ((reg_idx) != 0)                                               \
        {                                                                 \
            __m128i _newVal = _mm_cvtsi64_si128((int64_t)(int32_t)(val)); \
            Ps2SetGprLow64(ctx_ptr, reg_idx, _newVal);                    \
        }                                                                 \
    } while (0)

#define SET_GPR_U64(ctx_ptr, reg_idx, val)                       \
    do                                                           \
    {                                                            \
        if ((reg_idx) != 0)                                      \
        {                                                        \
            __m128i _newVal = _mm_cvtsi64_si128((int64_t)(val)); \
            Ps2SetGprLow64(ctx_ptr, reg_idx, _newVal);           \
        }                                                        \
    } while (0)

#define SET_GPR_S64(ctx_ptr, reg_idx, val) SET_GPR_U64(ctx_ptr, reg_idx, val)

#define SET_GPR_VEC(ctx_ptr, reg_idx, val) \
    do                                     \
    {                                      \
        if (reg_idx != 0)                  \
            ctx_ptr->r[reg_idx] = (val);   \
    } while (0)

// [legendia] The general registers as locals in generated functions (ps2xRecomp gpr_localizer.cpp): the low 64 bits
// of register n in g[n], a local array with constant indices that the compiler keeps in host registers. The upper 64
// bits stay in ctx->r[n]. PS2L_LOAD/PS2L_STORE move the low half between them; the SET forms extend as SET_GPR_xx.
#define PS2L_U32(n) static_cast<uint32_t>(g[n])
#define PS2L_S32(n) static_cast<int32_t>(g[n])
#define PS2L_U64(n) (g[n])
#define PS2L_S64(n) static_cast<int64_t>(g[n])
#define PS2L_SET_S32(n, val) (g[n] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(val))))
#define PS2L_SET_ZE32(n, val) (g[n] = static_cast<uint64_t>(static_cast<uint32_t>(val)))
#define PS2L_SET_U64(n, val) (g[n] = static_cast<uint64_t>(static_cast<int64_t>(val)))
#define PS2L_VEC(n) _mm_insert_epi64(ctx->r[n], static_cast<int64_t>(g[n]), 0)
#define PS2L_SET_VEC(n, val) do { const __m128i _ps2lv = (val); ctx->r[n] = _ps2lv; g[n] = static_cast<uint64_t>(_mm_cvtsi128_si64(_ps2lv)); } while (0)
#define PS2L_LOAD(n) (g[n] = static_cast<uint64_t>(_mm_cvtsi128_si64(ctx->r[n])))
#define PS2L_STORE(n) _mm_storel_epi64(reinterpret_cast<__m128i *>(&ctx->r[n]), _mm_cvtsi64_si128(static_cast<int64_t>(g[n])))

// [legendia] A jump into another generated function as a tail call (PS2Runtime::eeTransferCheck/eeTransferTarget). The
// registers and block cycles are in ctx and the runtime before it (gpr_localizer.cpp stores them).
#define PS2X_TRANSFER_TO(FN, TARGET) do { if (runtime->eeTransferCheck(ctx, (TARGET))) { [[clang::musttail]] return FN(rdram, ctx, runtime); } return; } while (0)
#define PS2X_JUMP_TRANSFER(TARGET, SOURCE) do { const PS2Runtime::RecompiledFunction ps2t_fn = runtime->eeTransferTarget(rdram, ctx, (TARGET), (SOURCE)); if (ps2t_fn) { [[clang::musttail]] return ps2t_fn(rdram, ctx, runtime); } return; } while (0)

#endif // PS2_RUNTIME_MACROS_H
