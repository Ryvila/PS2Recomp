#pragma once
// [legendia] The PS2's single-precision arithmetic, bit for bit, for the EE FPU and the VU FMAC/FDIV units.
//
// The PS2 is not IEEE 754: no Inf/NaN/denormals (exponent 255 is an ordinary number, exponent 0 is zero), results
// are truncated, an addition first cuts the smaller operand's bits off below one guard bit, the multiplier is a
// Booth multiplier that drops low partial-product bits (so 1.0 * x can come out 1 ulp below x, and a * b != b * a),
// and division and square root use a radix-2 SRT-style digit recurrence.
//
// Ported from PCSX2 (pcsx2/PS2Float.cpp, PR 12001 "Soft-Float", commit 0392a64e, GPL-3.0+; Booth multiplier and
// divider after Goatman13's work). Verified here against ps2autotests tests/cpu/ee_fpu (results from a real PS2,
// see ps2xTest/src/ps2_fpu_hw_tests.cpp).
//
// Every function takes and returns raw bits. ps2sf_* also report overflow/underflow for the VU flags.

#include <bit>
#include <cstdint>
#include <utility>

namespace ps2sf
{
    constexpr uint32_t kSign = 0x80000000u;
    constexpr uint32_t kMax = 0x7FFFFFFFu;

    struct Result
    {
        uint32_t bits;
        bool overflow;
        bool underflow;
    };

    inline uint32_t exponentOf(uint32_t x) { return (x >> 23) & 0xFFu; }
    inline uint32_t mantissaOf(uint32_t x) { return x & 0x7FFFFFu; }
    inline bool isZeroExp(uint32_t x) { return (x & 0x7F800000u) == 0u; }

    // Booth radix-4 multiplier with the PS2's dropped partial-product bits (PCSX2 PS2Float.cpp MulMantissa).
    inline uint64_t mulMantissa(uint32_t a, uint32_t b)
    {
        struct Recode
        {
            uint32_t data, negate;
        };
        auto booth = [](uint32_t x, uint32_t y, uint32_t bit) -> Recode
        {
            const uint32_t test = (bit ? y >> (bit * 2 - 1) : y << 1) & 7u;
            x <<= (bit * 2);
            x += (test == 3 || test == 4) ? x : 0u;
            const uint32_t neg = (test >= 4 && test <= 6) ? ~0u : 0u;
            const uint32_t pos = 1u << (bit * 2);
            x ^= (neg & (0u - pos));
            x &= (test >= 1 && test <= 6) ? ~0u : 0u;
            return {x, neg & pos};
        };
        struct Sum
        {
            uint32_t lo, hi;
        };
        auto add3 = [](uint32_t x, uint32_t y, uint32_t z) -> Sum
        {
            const uint32_t u = x ^ y;
            return {u ^ z, ((u & z) | (x & y)) << 1};
        };
        const uint64_t full = static_cast<uint64_t>(a) * b;
        const Recode b0 = booth(a, b, 0), b1 = booth(a, b, 1), b2 = booth(a, b, 2), b3 = booth(a, b, 3);
        const Recode b4 = booth(a, b, 4), b5 = booth(a, b, 5), b6 = booth(a, b, 6);
        Recode b7 = booth(a, b, 7);
        const Sum t0 = add3(b1.data, b2.data, b3.data);
        Sum t1 = add3(b4.data & ~0x7FFu, b5.data & ~0xFFFu, b6.data);
        t1.hi |= b6.negate | (b5.data & 0x800u); // a few adds get skipped; squeeze them back in
        b7.data |= (b5.data & 0x400u) + b5.negate;
        const Sum t2 = add3(b0.data, t0.lo, t0.hi);
        const Sum t3 = add3(b7.data, t1.lo, t1.hi);
        const Sum t4 = add3(t2.hi, t3.lo, t3.hi);
        Sum t5 = add3(t2.lo, t4.lo, t4.hi);
        t5.hi += b7.negate;
        t5.lo &= ~0x7FFFu;
        t5.hi &= ~0x7FFFu;
        const uint32_t ps2lo = t5.lo + t5.hi;
        return full - ((ps2lo ^ static_cast<uint32_t>(full)) & 0x8000u);
    }

    // Bit 15 of (exact mantissa product) - (Booth product), 0 or 0x8000: the only way the two differ. It depends on
    // the low 16 bits of each 24-bit mantissa alone. When those of b (ft) are all zero it is 0. When those of a (fs)
    // are, it is 0 exactly when b's bits 1, 3, 5, 7, 9 are zero and bit 11 = bit 15 & ~(bit 14 & bit 13). Both rules
    // and the dependence were checked exhaustively against the multiplier (ps2xTest PS2FpuHardware).
    inline bool boothLowZeroRule(uint32_t bm)
    {
        const uint32_t t = (bm >> 15) & ~((bm >> 14) & (bm >> 13)) & 1u;
        return !((bm & 0x2AAu) == 0u && ((bm >> 11) & 1u) == t);
    }

    inline uint32_t boothCorrection(uint32_t am, uint32_t bm)
    {
        if ((bm & 0xFFFFu) == 0u)
            return 0u;
        if ((am & 0xFFFFu) == 0u)
            return boothLowZeroRule(bm) ? 0x8000u : 0u;
        const uint64_t full = static_cast<uint64_t>(am) * bm;
        return static_cast<uint32_t>(full - mulMantissa(am, bm)) & 0x8000u;
    }

    // Both operands normal (exponent != 0).
    inline Result doAdd(uint32_t self, uint32_t other)
    {
        int selfExp = static_cast<int>(exponentOf(self));
        int diff = selfExp - static_cast<int>(exponentOf(other));
        if (diff < 0)
        {
            std::swap(self, other);
            selfExp = static_cast<int>(exponentOf(self));
            diff = -diff;
        }
        if (diff >= 25)
            return {self, false, false};
        constexpr int kGuard = 6;
        const int32_t sign1 = static_cast<int32_t>(self) >> 31;
        const int32_t m1 = static_cast<int32_t>(((mantissaOf(self) | 0x800000u) ^ static_cast<uint32_t>(sign1)) - static_cast<uint32_t>(sign1));
        const int32_t sign2 = static_cast<int32_t>(other) >> 31;
        const int32_t m2 = static_cast<int32_t>(((mantissaOf(other) | 0x800000u) ^ static_cast<uint32_t>(sign2)) - static_cast<uint32_t>(sign2));
        const int32_t man = (m1 * (1 << kGuard)) + ((m2 * (1 << kGuard)) >> diff);
        int32_t absMan = man < 0 ? -man : man;
        if (absMan == 0)
            return {0u, false, false};
        int rawExp = selfExp - kGuard;
        // Normalise: shift left in byte steps (PCSX2's normalizeAmounts[CountLeadingSignBits]) then right to bit 23.
        static constexpr int kNormalize[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8,
                                             8, 16, 16, 16, 16, 16, 16, 16, 16, 24, 24, 24, 24, 24, 24, 24, 24};
        const int lead = std::countl_zero(static_cast<uint32_t>(absMan));
        const int amount = kNormalize[lead];
        rawExp -= amount;
        absMan <<= amount;
        const uint32_t top = static_cast<uint32_t>(absMan) >> 23;
        const int msb = top ? 31 - std::countl_zero(top) : -1;
        rawExp += msb;
        absMan >>= msb;
        if (rawExp > 255)
            return {man < 0 ? 0xFFFFFFFFu : kMax, true, false};
        if (rawExp < 1)
            return {man < 0 ? kSign : 0u, false, true};
        return {(static_cast<uint32_t>(man) & kSign) | (static_cast<uint32_t>(rawExp) << 23) | (static_cast<uint32_t>(absMan) & 0x7FFFFFu),
                false, false};
    }

    // |a| compared with |b| as integers (the sign rule for a zero operand).
    inline bool absGreaterOrEqual(uint32_t a, uint32_t b) { return (a & kMax) >= (b & kMax); }

    inline Result add(uint32_t a, uint32_t b)
    {
        const bool za = isZeroExp(a), zb = isZeroExp(b);
        if (za || zb)
        {
            const bool sign = absGreaterOrEqual(a, b) ? (a >> 31) != 0 : (b >> 31) != 0;
            const uint32_t s = sign ? kSign : 0u;
            if (za && !zb)
                return {s | (b & kMax), false, false};
            if (!za && zb)
                return {s | (a & kMax), false, false};
            return {((a & b) & kSign), false, false}; // -0 only when both are negative
        }
        const int diff = static_cast<int>(exponentOf(a)) - static_cast<int>(exponentOf(b));
        if (diff > 0 && diff < 25)
            b &= 0xFFFFFFFFu << (diff - 1);
        else if (diff < 0 && diff > -25)
            a &= 0xFFFFFFFFu << (-diff - 1);
        return doAdd(a, b);
    }

    inline Result sub(uint32_t a, uint32_t b)
    {
        const bool za = isZeroExp(a), zb = isZeroExp(b);
        if (za || zb)
        {
            const bool sign = absGreaterOrEqual(a, b) ? (a >> 31) != 0 : (b >> 31) == 0;
            const uint32_t s = sign ? kSign : 0u;
            if (za && !zb)
                return {s | (b & kMax), false, false};
            if (!za && zb)
                return {s | (a & kMax), false, false};
            return {((a & ~b) & kSign), false, false}; // -0 only for -0 - +0
        }
        const int diff = static_cast<int>(exponentOf(a)) - static_cast<int>(exponentOf(b));
        if (diff > 0 && diff < 25)
            b &= 0xFFFFFFFFu << (diff - 1);
        else if (diff < 0 && diff > -25)
            a &= 0xFFFFFFFFu << (-diff - 1);
        return doAdd(a, b ^ kSign);
    }

    inline Result mul(uint32_t a, uint32_t b)
    {
        const uint32_t sign = (a ^ b) & kSign;
        if (isZeroExp(a) || isZeroExp(b))
            return {sign, false, false};
        int e = static_cast<int>(exponentOf(a) + exponentOf(b)) - 127;
        uint32_t m = static_cast<uint32_t>(mulMantissa(mantissaOf(a) | 0x800000u, mantissaOf(b) | 0x800000u) >> 23);
        if (m > 0xFFFFFFu)
        {
            m >>= 1;
            ++e;
        }
        if (e > 255)
            return {sign | kMax, true, false};
        if (e < 1)
            return {sign, false, true};
        return {sign | (static_cast<uint32_t>(e) << 23) | (m & 0x7FFFFFu), false, false};
    }

    // ACC + fs*ft (Sub: ACC - fs*ft). A product that overflowed gives +-max whatever ACC is: + for madd of a
    // positive product (or msub of a negative one). accOverflow: ACC itself came from an overflow (VU only; the
    // EE FPU never carries it), then ACC is the result unless the product overflowed too.
    template <bool Sub>
    inline Result mulAdd(uint32_t acc, uint32_t s, uint32_t t, bool accOverflow = false)
    {
        const Result product = mul(s, t);
        Result r = Sub ? sub(acc, product.bits) : add(acc, product.bits);
        const bool productNegative = (product.bits >> 31) != 0;
        const bool roundToMax = Sub ? productNegative : !productNegative;
        if (!accOverflow)
        {
            if (product.overflow)
                r = {roundToMax ? kMax : 0xFFFFFFFFu, true, false};
        }
        else if (!product.overflow)
            r = {acc, true, false};
        else
            r = {roundToMax ? kMax : 0xFFFFFFFFu, true, false};
        return r;
    }

    // VU MAC flag bits of one lane for a result: 1 zero (also on underflow), 2 sign, 4 underflow, 8 overflow.
    inline uint8_t vuFlags(const Result &r)
    {
        uint8_t f = (r.bits >> 31) ? 2u : 0u;
        if ((r.bits & kMax) == 0u)
            f |= 1u;
        if (r.underflow)
            f |= 5u;
        if (r.overflow)
            f |= 8u;
        return f;
    }

    // MAX / MIN order: the raw words as sign-magnitude integers (-0 < +0; exponent 255 is a number).
    inline int64_t orderKey(uint32_t x) { return (x & kSign) ? -static_cast<int64_t>(x & kMax) - 1 : static_cast<int64_t>(x); }
    inline uint32_t maxBits(uint32_t a, uint32_t b) { return orderKey(a) >= orderKey(b) ? a : b; }
    inline uint32_t minBits(uint32_t a, uint32_t b) { return orderKey(a) <= orderKey(b) ? a : b; }

    // One VU FMAC lane. Kind: 0 add, 1 sub, 2 mul, 3 madd (acc + s*t), 4 msub (acc - s*t). productFlags: the
    // product's VU flags for the sticky bits of madd/msub (0 for the others).
    inline Result vuFmacLane(int kind, uint32_t acc, uint32_t s, uint32_t t, uint8_t &productFlags)
    {
        productFlags = 0u;
        switch (kind)
        {
        case 0: return add(s, t);
        case 1: return sub(s, t);
        case 2: return mul(s, t);
        default:
            productFlags = static_cast<uint8_t>(vuFlags(mul(s, t)) & 0xFu);
            return kind == 3 ? mulAdd<false>(acc, s, t) : mulAdd<true>(acc, s, t);
        }
    }

    struct Csa
    {
        uint32_t sum, carry;
    };
    inline Csa csa(uint32_t a, uint32_t b, uint32_t c)
    {
        const uint32_t u = a ^ b;
        return {u ^ c, ((a & b) | (u & c)) << 1};
    }
    // Branch-free: the digit depends on the data, so branches would be mispredicted at every step.
    inline int quotientSelect(Csa current)
    {
        const uint32_t mask = (1u << 24) - 1u; // binary point between bits 24 and 25; bit 23 is or'd, not added
        const int32_t test = static_cast<int32_t>(((current.sum & ~mask) + current.carry) | (current.sum & mask));
        return static_cast<int>(test >= (1 << 23)) - static_cast<int>(test < static_cast<int32_t>(~0u << 24)); // >= 0.25: 1, < -0.5: -1
    }

    // One step of the digit recurrence: subtract (digit 1), add (digit -1) or keep (digit 0) `operand`, then the
    // next digit from the new remainder (or from the unchanged one after a 0 digit).
    inline int recurrenceStep(Csa &current, int qbit, uint32_t operand)
    {
        const uint32_t pos = 0u - static_cast<uint32_t>(qbit > 0);
        const uint32_t neg = 0u - static_cast<uint32_t>(qbit < 0);
        const uint32_t addend = (~operand & pos) | (operand & neg);
        current.carry += pos & 1u;
        const Csa next = csa(current.sum, current.carry, addend);
        const uint32_t moved = pos | neg;
        const Csa chosen = {(next.sum & moved) | (current.sum & ~moved), (next.carry & moved) | (current.carry & ~moved)};
        const int digit = quotientSelect(chosen);
        current.sum = next.sum << 1;
        current.carry = next.carry << 1;
        return digit;
    }

    struct DivResult
    {
        uint32_t bits;
        bool divByZero, invalid, overflow, underflow;
    };

    inline DivResult divRecurrence(uint32_t a, uint32_t b, uint32_t sign);

    inline DivResult div(uint32_t a, uint32_t b)
    {
        const uint32_t sign = (a ^ b) & kSign;
        const bool za = isZeroExp(a), zb = isZeroExp(b);
        if (za && !zb)
            return {sign, false, false, false, false};
        if (!za && zb)
            return {sign | kMax, true, false, false, false};
        if (za && zb)
            return {sign | kMax, false, true, false, false};
        // The recurrence is the expensive part and the same divisions recur (1/w and normalisations across a
        // model's vertices: about 70 % hits in the town square), so its results are remembered per thread. The
        // cache only returns what the recurrence computed for exactly these operands.
        struct DivMemo
        {
            uint64_t key;
            uint32_t bits;
            uint32_t flags; // 1 valid, 2 overflow, 4 underflow
        };
        thread_local DivMemo memo[4096];
        const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
        DivMemo &slot = memo[static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ull) >> 52)];
        if ((slot.flags & 1u) != 0u && slot.key == key)
            return {slot.bits, false, false, (slot.flags & 2u) != 0u, (slot.flags & 4u) != 0u};
        const DivResult result = divRecurrence(a, b, sign);
        slot = {key, result.bits, 1u | (result.overflow ? 2u : 0u) | (result.underflow ? 4u : 0u)};
        return result;
    }

    // The digit recurrence of div() for two normal operands.
    inline DivResult divRecurrence(uint32_t a, uint32_t b, uint32_t sign)
    {
        const uint32_t am = (mantissaOf(a) | 0x800000u) << 2;
        const uint32_t bm = (mantissaOf(b) | 0x800000u) << 2;
        Csa current = {am, 0u};
        uint32_t quotient = 0;
        int qbit = 1;
        for (int i = 0; i < 25; ++i)
        {
            quotient = (quotient << 1) + static_cast<uint32_t>(qbit);
            qbit = recurrenceStep(current, qbit, bm);
        }
        int e = static_cast<int>(exponentOf(a)) - static_cast<int>(exponentOf(b)) + 126;
        if (quotient >= (1u << 24))
        {
            ++e;
            quotient >>= 1;
        }
        if (e > 255)
            return {sign | kMax, false, false, true, false};
        if (e < 1)
            return {sign, false, false, false, true};
        return {(quotient & 0x7FFFFFu) | (static_cast<uint32_t>(e) << 23) | sign, false, false, false, false};
    }

    // sqrt(|a|), never negative; invalid for a negative operand.
    inline DivResult sqrt(uint32_t a)
    {
        const bool negative = (a >> 31) != 0;
        if (isZeroExp(a))
            return {0u, false, negative, false, false};
        uint32_t m = (mantissaOf(a) | 0x800000u) << 1;
        if (!(a & 0x800000u)) // exponent odd after removing the bias
            m <<= 1;
        Csa current = {m, 0u};
        uint32_t quotient = 0;
        int qbit = 1;
        for (int i = 0; i < 25; ++i)
        {
            // Adding n to the root adds n * (2*root + n) to root^2, which is what comes off the remainder.
            const uint32_t adjust = quotient + (static_cast<uint32_t>(qbit) << (24 - i));
            quotient += static_cast<uint32_t>(qbit) << (25 - i);
            qbit = recurrenceStep(current, qbit, adjust);
        }
        const uint32_t e = (exponentOf(a) + 127u) >> 1;
        return {((quotient >> 2) & 0x7FFFFFu) | (e << 23), false, negative, false, false};
    }

    // fs / sqrt(|ft|): the root is a PS2 float first, then divided.
    inline DivResult rsqrt(uint32_t a, uint32_t b)
    {
        const DivResult root = sqrt(b & kMax);
        DivResult q = div(a, root.bits);
        q.invalid = q.invalid || root.invalid;
        return q;
    }
}
