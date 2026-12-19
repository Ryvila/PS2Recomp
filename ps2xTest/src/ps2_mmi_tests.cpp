// [legendia] EE MMI multiply and divide instructions against real PS2 results (ps2autotests
// tests/cpu/ee_simd/muldiv, converted by scripts/tests/gen_mmi_vectors.py into ps2_mmi_hw_vectors.inc).
#include "MiniTest.h"
#include "ps2_runtime_macros.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace
{
    struct MmiVector
    {
        const char *op;
        bool writesRd;
        uint32_t rdIn[4], rs[4], rt[4], rdOut[4];
        uint64_t hi, hi1, lo, lo1;
    };

    const MmiVector kMmiVectors[] = {
#include "ps2_mmi_hw_vectors.inc"
    };

    // The fields the helpers use (R5900Context has the same names).
    struct MmiCtx
    {
        __m128i r[32];
        uint64_t hi, lo, hi1, lo1;
    };

    __m128i load(const uint32_t w[4]) { return _mm_setr_epi32(int(w[0]), int(w[1]), int(w[2]), int(w[3])); }

    bool run(MmiCtx &c, const std::string &op)
    {
        constexpr int rd = 1, rs = 2, rt = 3;
        if (op == "phmadh") ps2_mmi_phmadh_family<false>(&c, rd, rs, rt);
        else if (op == "phmsbh") ps2_mmi_phmadh_family<true>(&c, rd, rs, rt);
        else if (op == "pmulth") ps2_mmi_pmulth_family<0>(&c, rd, rs, rt);
        else if (op == "pmaddh") ps2_mmi_pmulth_family<1>(&c, rd, rs, rt);
        else if (op == "pmsubh") ps2_mmi_pmulth_family<2>(&c, rd, rs, rt);
        else if (op == "pmultw") ps2_mmi_pmultw_family<false>(&c, rd, rs, rt);
        else if (op == "pmultuw") ps2_mmi_pmultw_family<true>(&c, rd, rs, rt);
        else if (op == "pmaddw") ps2_mmi_pmaddw(&c, rd, rs, rt);
        else if (op == "pmsubw") ps2_mmi_pmsubw(&c, rd, rs, rt);
        else if (op == "pmadduw") ps2_mmi_pmadduw(&c, rd, rs, rt);
        else if (op == "pdivw") ps2_mmi_pdivw_family<false>(&c, rs, rt);
        else if (op == "pdivuw") ps2_mmi_pdivw_family<true>(&c, rs, rt);
        else if (op == "pdivbw") ps2_mmi_pdivbw(&c, rs, rt);
        else return false;
        return true;
    }

    std::string describe(const MmiVector &v, const uint32_t rd[4], const MmiCtx &c)
    {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s rs=%08x_%08x_%08x_%08x rt=%08x_%08x_%08x_%08x: rd %08x %08x %08x %08x H %016llx %016llx L %016llx %016llx",
                      v.op, v.rs[3], v.rs[2], v.rs[1], v.rs[0], v.rt[3], v.rt[2], v.rt[1], v.rt[0], rd[3], rd[2], rd[1], rd[0],
                      static_cast<unsigned long long>(c.hi), static_cast<unsigned long long>(c.hi1),
                      static_cast<unsigned long long>(c.lo), static_cast<unsigned long long>(c.lo1));
        return buf;
    }
}

void register_ps2_mmi_tests()
{
    MiniTest::Case("PS2Mmi", [](TestCase &tc)
    {
        tc.Run("MMI multiply/divide results match the PS2 hardware results from ps2autotests", [](TestCase &t)
        {
            for (const MmiVector &v : kMmiVectors)
            {
                MmiCtx c{};
                c.r[1] = load(v.rdIn);
                c.r[2] = load(v.rs);
                c.r[3] = load(v.rt);
                c.hi = 0x0123456789ABCDEFull;
                c.lo = 0x123456789ABCDEF0ull;
                c.hi1 = 0x23456789ABCDEF01ull;
                c.lo1 = 0x456789ABCDEF0123ull;
                t.IsTrue(run(c, v.op), std::string("unknown op ") + v.op);
                uint32_t rd[4];
                _mm_storeu_si128(reinterpret_cast<__m128i *>(rd), c.r[1]);
                bool ok = c.hi == v.hi && c.hi1 == v.hi1 && c.lo == v.lo && c.lo1 == v.lo1;
                if (v.writesRd)
                    ok = ok && std::memcmp(rd, v.rdOut, sizeof(rd)) == 0;
                else
                    ok = ok && std::memcmp(rd, v.rdIn, sizeof(rd)) == 0; // divides leave rd alone
                t.IsTrue(ok, describe(v, rd, c));
            }
        });
    });
}
