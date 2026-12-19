// [legendia] EE FPU arithmetic against real PS2 results (ps2autotests tests/cpu/ee_fpu/{arithmetic,muldiv,sqrt},
// converted by scripts/tests/gen_fpu_vectors.py into ps2_fpu_hw_vectors.inc), and the inline fast paths of
// ps2_runtime_macros.h against the exact model in ps2_softfloat.h.
#include "MiniTest.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <xmmintrin.h>

namespace
{
    struct FpuVector
    {
        const char *op;
        uint32_t acc, fs, ft, result, accAfter;
    };

    const FpuVector kFpuVectors[] = {
#include "ps2_fpu_hw_vectors.inc"
    };

    float F(uint32_t u) { return std::bit_cast<float>(u); }
    uint32_t U(float f) { return std::bit_cast<uint32_t>(f); }

    // The EE thread's MXCSR: round toward zero, flush and treat denormals as zero.
    struct EeMxcsr
    {
        unsigned saved = _mm_getcsr();
        EeMxcsr() { _mm_setcsr((saved & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u); }
        ~EeMxcsr() { _mm_setcsr(saved); }
    };

    bool run(const FpuVector &v, uint32_t &result, uint32_t &accAfter)
    {
        const std::string op = v.op;
        float acc = F(v.acc);
        const float fs = F(v.fs), ft = F(v.ft);
        float fd = 0.0f;
        if (op == "add") fd = FPU_ADD_S(fs, ft);
        else if (op == "sub") fd = FPU_SUB_S(fs, ft);
        else if (op == "mul") fd = FPU_MUL_S(fs, ft);
        else if (op == "div") fd = FPU_DIV_S(fs, ft);
        else if (op == "sqrt") fd = FPU_SQRT_S(fs);
        else if (op == "rsqrt") fd = FPU_RSQRT_S(fs, ft);
        else if (op == "max") fd = FPU_MAX_S(fs, ft);
        else if (op == "min") fd = FPU_MIN_S(fs, ft);
        else if (op == "abs") fd = FPU_ABS_S(fs);
        else if (op == "neg") fd = FPU_NEG_S(fs);
        else if (op == "mov") fd = FPU_MOV_S(fs);
        else if (op == "adda") fd = acc = FPU_ADD_S(fs, ft);
        else if (op == "suba") fd = acc = FPU_SUB_S(fs, ft);
        else if (op == "mula") fd = acc = FPU_MUL_S(fs, ft);
        else if (op == "madd") fd = FPU_MADD_S(acc, fs, ft);
        else if (op == "msub") fd = FPU_MSUB_S(acc, fs, ft);
        else if (op == "madda") fd = acc = FPU_MADD_S(acc, fs, ft);
        else if (op == "msuba") fd = acc = FPU_MSUB_S(acc, fs, ft);
        else return false;
        result = U(fd);
        // The test prints ACC as ACC + (-0 * +0), i.e. through an addition.
        accAfter = U(FPU_ADD_S(acc, F(0x80000000u)));
        return true;
    }

    uint32_t pick(std::mt19937_64 &rng, int mode)
    {
        const uint64_t r = rng();
        const uint32_t sign = (r >> 63) ? 0x80000000u : 0u;
        switch (mode)
        {
        case 0: return static_cast<uint32_t>(r);
        case 1: return sign | (static_cast<uint32_t>(100 + (r >> 40) % 56) << 23) | (static_cast<uint32_t>(r) & 0x7FFFFFu);
        case 2: return sign | (static_cast<uint32_t>(120 + (r >> 40) % 16) << 23) |
                       ((static_cast<uint32_t>(r) & 0x7FFFFFu) & ~((1u << ((r >> 32) % 24)) - 1u));
        case 3: return sign | (static_cast<uint32_t>(((r >> 40) % 2) ? 1 + (r >> 41) % 30 : 225 + (r >> 41) % 31) << 23) |
                       (static_cast<uint32_t>(r) & 0x7FFFFFu);
        default: return sign | (static_cast<uint32_t>(127 + (r >> 40) % 4) << 23) | (static_cast<uint32_t>(r) & 0x7FFFFFu);
        }
    }
}

void register_ps2_fpu_hw_tests()
{
    MiniTest::Case("PS2FpuHardware", [](TestCase &tc)
    {
        tc.Run("EE FPU results match the PS2 hardware results from ps2autotests", [](TestCase &t)
        {
            EeMxcsr mxcsr;
            for (const FpuVector &v : kFpuVectors)
            {
                uint32_t result = 0, accAfter = 0;
                t.IsTrue(run(v, result, accAfter), std::string("unknown op ") + v.op);
                const bool fma = std::string(v.op) == "madd" || std::string(v.op) == "msub";
                char text[160];
                std::snprintf(text, sizeof(text), "%s acc=%08x fs=%08x ft=%08x: got %08x want %08x", v.op, v.acc, v.fs, v.ft, result, v.result);
                t.IsTrue(result == v.result && (!fma || accAfter == v.accAfter), text);
            }
        });

        tc.Run("the Booth correction shortcuts match the multiplier", [](TestCase &t)
        {
            // Every b low half with a's low half zero (the table), and random a with b's low half zero (always 0),
            // and random pairs (the general case), against the Booth multiplier itself.
            const auto direct = [](uint32_t am, uint32_t bm)
            {
                const uint64_t full = static_cast<uint64_t>(am) * bm;
                return static_cast<uint32_t>(full - ps2sf::mulMantissa(am, bm)) & 0x8000u;
            };
            std::mt19937_64 rng(77);
            int failures = 0;
            for (uint32_t x = 0; x < 65536u; ++x)
            {
                const uint32_t am = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7F0000u);
                const uint32_t bm = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7F0000u) | x;
                failures += ps2sf::boothCorrection(am, bm) != direct(am, bm);
                const uint32_t am2 = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7FFFFFu) | x;
                const uint32_t bm2 = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7F0000u);
                failures += ps2sf::boothCorrection(am2, bm2) != direct(am2, bm2);
            }
            for (int i = 0; i < 1000000; ++i)
            {
                const uint32_t am = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7FFFFFu);
                const uint32_t bm = 0x800000u | (static_cast<uint32_t>(rng()) & 0x7FFFFFu);
                failures += ps2sf::boothCorrection(am, bm) != direct(am, bm);
            }
            t.Equals(failures, 0, "boothCorrection differs from the Booth multiplier");
        });

        tc.Run("inline fast paths give the exact model's bits (random and edge operands)", [](TestCase &t)
        {
            EeMxcsr mxcsr;
            std::mt19937_64 rng(20261130);
            int failures = 0;
            for (int i = 0; i < 4000000 && failures < 10; ++i)
            {
                uint32_t a = pick(rng, static_cast<int>(rng() % 5));
                uint32_t b = pick(rng, static_cast<int>(rng() % 5));
                const uint32_t c = pick(rng, static_cast<int>(rng() % 5));
                if ((i & 7) == 0)
                    b = (b & 0x807FFFFFu) | ((a & 0x7F800000u) + (static_cast<uint32_t>(rng() % 51) << 23) - (25u << 23));
                if ((i & 15) == 1)
                    b = (a ^ 0x80000000u) ^ static_cast<uint32_t>(rng() & 0xFFu);
                // Zero words (exponent 0, any mantissa) and 1.0 (exact products) on the way.
                const uint64_t z = rng();
                if ((z & 7) == 0)
                    a &= 0x807FFFFFu & static_cast<uint32_t>(z >> 8);
                if (((z >> 3) & 7) == 0)
                    b &= 0x807FFFFFu & static_cast<uint32_t>(z >> 16);
                if (((z >> 13) & 15) == 0)
                    a = (a & 0x80000000u) | 0x3F800000u;
                const bool ok = U(ps2_fadd(F(a), F(b))) == ps2sf::add(a, b).bits &&
                                U(ps2_fsub(F(a), F(b))) == ps2sf::sub(a, b).bits &&
                                U(ps2_fmul(F(a), F(b))) == ps2sf::mul(a, b).bits &&
                                U(ps2_fmadd(F(c), F(a), F(b))) == ps2sf::mulAdd<false>(c, a, b).bits &&
                                U(ps2_fmsub(F(c), F(a), F(b))) == ps2sf::mulAdd<true>(c, a, b).bits;
                if (!ok)
                {
                    ++failures;
                    char text[96];
                    std::snprintf(text, sizeof(text), "fast path differs: acc=%08x a=%08x b=%08x", c, a, b);
                    t.IsTrue(false, text);
                }
            }
            t.IsTrue(failures == 0, "fast paths match the exact model");
        });
    });
}
