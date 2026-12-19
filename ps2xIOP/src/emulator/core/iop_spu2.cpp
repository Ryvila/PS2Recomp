#include <cstdio>
#include <cstdlib>
#include "iop_spu2.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include <emmintrin.h>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kRamMask = IopSpu2::kRamWords - 1u;

        // Core-relative register offsets (bytes).
        constexpr uint32_t kRegPmon = 0x180u;
        constexpr uint32_t kRegVmixL = 0x188u;
        constexpr uint32_t kRegVmixR = 0x190u;
        constexpr uint32_t kRegMmix = 0x198u;
        constexpr uint32_t kRegAttr = 0x19Au;
        constexpr uint32_t kRegIrqaHi = 0x19Cu;
        constexpr uint32_t kRegIrqaLo = 0x19Eu;
        constexpr uint32_t kRegKonLo = 0x1A0u;
        constexpr uint32_t kRegKonHi = 0x1A2u;
        constexpr uint32_t kRegKoffLo = 0x1A4u;
        constexpr uint32_t kRegKoffHi = 0x1A6u;
        constexpr uint32_t kRegTsaHi = 0x1A8u;
        constexpr uint32_t kRegTsaLo = 0x1AAu;
        constexpr uint32_t kRegStd = 0x1ACu;
        constexpr uint32_t kRegAdmas = 0x1B0u;
        constexpr uint32_t kRegVoiceAddr = 0x1C0u;
        constexpr uint32_t kRegVoiceAddrEnd = kRegVoiceAddr + IopSpu2::kVoicesPerCore * 12u;
        constexpr uint32_t kRegEndxLo = 0x340u;
        constexpr uint32_t kRegEndxHi = 0x342u;
        constexpr uint32_t kRegStatx = 0x344u;

        // Global block at 0x760: per-core volumes 0x28 bytes apart, then SPDIF/IRQ info.
        constexpr uint32_t kGlobalBase = 0x760u;
        constexpr uint32_t kCoreVolumeStride = 0x28u;
        constexpr uint32_t kRegMvolL = 0x00u;
        constexpr uint32_t kRegMvolR = 0x02u;
        constexpr uint32_t kRegAvolL = 0x08u;
        constexpr uint32_t kRegAvolR = 0x0Au;
        constexpr uint32_t kRegBvolL = 0x0Cu;
        constexpr uint32_t kRegBvolR = 0x0Eu;
        constexpr uint32_t kRegEvolL = 0x04u;
        constexpr uint32_t kRegEvolR = 0x06u;
        // Reverb volumes and coefficients (in the 0x760 block, per core).
        constexpr uint32_t kRegIirVol = 0x14u;
        constexpr uint32_t kRegComb1Vol = 0x16u;
        constexpr uint32_t kRegComb2Vol = 0x18u;
        constexpr uint32_t kRegComb3Vol = 0x1Au;
        constexpr uint32_t kRegComb4Vol = 0x1Cu;
        constexpr uint32_t kRegWallVol = 0x1Eu;
        constexpr uint32_t kRegApf1Vol = 0x20u;
        constexpr uint32_t kRegApf2Vol = 0x22u;
        constexpr uint32_t kRegInCoefL = 0x24u;
        constexpr uint32_t kRegInCoefR = 0x26u;
        // Reverb work area and buffer offsets (32-bit, high half first, in the core's register block).
        constexpr uint32_t kRegEsa = 0x2E0u;
        constexpr uint32_t kRegApf1Size = 0x2E4u;
        constexpr uint32_t kRegApf2Size = 0x2E8u;
        constexpr uint32_t kRegSameLDst = 0x2ECu;
        constexpr uint32_t kRegSameRDst = 0x2F0u;
        constexpr uint32_t kRegComb1LSrc = 0x2F4u;
        constexpr uint32_t kRegComb1RSrc = 0x2F8u;
        constexpr uint32_t kRegComb2LSrc = 0x2FCu;
        constexpr uint32_t kRegComb2RSrc = 0x300u;
        constexpr uint32_t kRegSameLSrc = 0x304u;
        constexpr uint32_t kRegSameRSrc = 0x308u;
        constexpr uint32_t kRegDiffLDst = 0x30Cu;
        constexpr uint32_t kRegDiffRDst = 0x310u;
        constexpr uint32_t kRegComb3LSrc = 0x314u;
        constexpr uint32_t kRegComb3RSrc = 0x318u;
        constexpr uint32_t kRegComb4LSrc = 0x31Cu;
        constexpr uint32_t kRegComb4RSrc = 0x320u;
        constexpr uint32_t kRegDiffLSrc = 0x324u; // core 1 has DIFF_L_SRC and DIFF_R_SRC swapped (as PCSX2 maps them)
        constexpr uint32_t kRegDiffRSrc = 0x328u;
        constexpr uint32_t kRegApf1LDst = 0x32Cu;
        constexpr uint32_t kRegApf1RDst = 0x330u;
        constexpr uint32_t kRegApf2LDst = 0x334u;
        constexpr uint32_t kRegApf2RDst = 0x338u;
        constexpr uint32_t kRegEea = 0x33Cu; // high half only
        constexpr uint32_t kRegVmixElLo = 0x18Cu;
        constexpr uint32_t kRegVmixErLo = 0x194u;
        constexpr uint16_t kAttrEffectEnable = 0x0080u;

        // The 39-tap half-band filter the reverb's 48 kHz <-> 24 kHz resampling uses (no$psx / PCSX2); the upsampling
        // filter is the same doubled.
        constexpr uint32_t kReverbTaps = 39u;
        constexpr int16_t kReverbFilter[kReverbTaps] = {
            -1, 0, 2, 0, -10, 0, 35, 0, -103, 0, 266, 0, -616, 0, 1332, 0, -2960, 0, 10246, 16384,
            10246, 0, -2960, 0, 1332, 0, -616, 0, 266, 0, -103, 0, 35, 0, -10, 0, 2, 0, -1};
        // [legendia] The upsampling taps, doubled and clamped to 16 bits, computed once instead of per sample.
        constexpr std::array<int32_t, kReverbTaps> kReverbFilterUp = []()
        {
            std::array<int32_t, kReverbTaps> up{};
            for (uint32_t i = 0; i < kReverbTaps; ++i)
                up[i] = std::clamp(kReverbFilter[i] * 2, -0x8000, 0x7FFF);
            return up;
        }();

        // [legendia] The filters as 16-bit taps padded to 40 for pmaddwd (five 8-lane products); the 40th multiplies the
        // ring entry after the window by zero. The sums are those of the scalar loop (no product pair reaches 2^31).
        alignas(16) constexpr std::array<int16_t, 40> kReverbDownTaps = []()
        {
            std::array<int16_t, 40> taps{};
            for (uint32_t i = 0; i < kReverbTaps; ++i)
                taps[i] = kReverbFilter[i];
            return taps;
        }();
        alignas(16) constexpr std::array<int16_t, 40> kReverbUpTaps = []()
        {
            std::array<int16_t, 40> taps{};
            for (uint32_t i = 0; i < kReverbTaps; ++i)
                taps[i] = static_cast<int16_t>(kReverbFilterUp[i]);
            return taps;
        }();
        inline int32_t dot40(const int16_t *x, const int16_t *taps)
        {
            __m128i acc = _mm_setzero_si128();
            for (uint32_t j = 0; j < 40u; j += 8u)
                acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x + j)),
                                                        _mm_load_si128(reinterpret_cast<const __m128i *>(taps + j))));
            acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0x4E));
            acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0xB1));
            return _mm_cvtsi128_si32(acc);
        }

        // [legendia] a % d for any 32-bit a and d >= 1 without a division (Lemire, Kaser, Kurz: "Faster remainder by
        // direct computation", 2019), with mul = ~0 / d + 1. The reverb takes 14 remainders per sample and core by the
        // same divisor, which changes only when the game moves the work area.
        inline uint32_t fastMod(uint32_t a, uint64_t mul, uint32_t d)
        {
            const uint64_t low = mul * a;
            return static_cast<uint32_t>((static_cast<unsigned __int128>(low) * d) >> 64u);
        }
        constexpr uint32_t kRegIrqInfo = 0x7C2u;

        constexpr uint16_t kAttrIrqEnable = 0x0040u;
        constexpr uint16_t kAttrCoreEnable = 0x8000u;
        constexpr uint16_t kStatxDmaReady = 0x0080u;

        constexpr uint8_t kFlagLoopEnd = 0x01u;
        constexpr uint8_t kFlagLoopRepeat = 0x02u;
        constexpr uint8_t kFlagLoopStart = 0x04u;

        constexpr int32_t kFilterPositive[5] = {0, 60, 115, 98, 122};
        constexpr int32_t kFilterNegative[5] = {0, 0, -52, -55, -60};

        int32_t clamp16(int32_t value)
        {
            return std::clamp(value, -0x8000, 0x7FFF);
        }

        // Voice and master volume registers. With bit 15 clear the register is a fixed volume (a 15-bit signed half);
        // with it set the volume sweeps from wherever it stands, at a rate and in a mode the register gives (bit 14
        // exponential, bit 13 decrease, bit 12 negative phase, bits 6-0 the ADSR's rate encoding). The timing is the
        // envelope's (documented for the PS1 SPU, which the SPU2 keeps) and matches PCSX2's V_VolumeSlide.
        int32_t fixedVolume(uint16_t value)
        {
            return static_cast<int16_t>(static_cast<uint16_t>(value << 1u));
        }

        void setVolume(uint16_t reg, int32_t &value, uint32_t &counter)
        {
            if ((reg & 0x8000u) == 0u)
                value = fixedVolume(reg);
            counter = 0u;
        }

        void tickVolume(uint16_t reg, int32_t &value, uint32_t &counter)
        {
            if ((reg & 0x8000u) == 0u)
                return;
            const bool exponential = (reg & 0x4000u) != 0u;
            const bool decrease = (reg & 0x2000u) != 0u;
            const bool negative = (reg & 0x1000u) != 0u;
            const int32_t shift = static_cast<int32_t>((reg >> 2u) & 0x1Fu);
            const uint32_t stepBits = reg & 3u;

            int32_t step = 7 - static_cast<int32_t>(stepBits);
            if (decrease)
                step = ~step;
            uint32_t counterStep = 0x8000u >> std::max(0, shift - 11);
            int32_t level = static_cast<int32_t>(static_cast<uint32_t>(step) << std::max(0, 11 - shift));
            if (exponential)
            {
                if (!decrease && value > 0x6000)
                    counterStep >>= 2u;
                if (decrease)
                    level = static_cast<int16_t>((level * value) >> 15);
            }
            // Only the all-ones rate never moves.
            if (stepBits != 3u || shift != 0x1F)
                counterStep = std::max<uint32_t>(1u, counterStep);
            counter += counterStep;
            // In negative phase an increase heads for -0x8000 and a decrease towards 0 (not for exponential decrease).
            if (!(exponential && decrease) && negative)
                level = -level;
            if (counter < 0x8000u)
                return;
            counter = 0u;
            if (!decrease)
            {
                value = std::clamp(value + level, -0x8000, 0x7FFF);
                return;
            }
            int32_t low = negative ? -0x8000 : 0;
            int32_t high = negative ? 0 : 0x7FFF;
            if (exponential)
            {
                low = 0;
                high = 0x7FFF;
            }
            value = std::clamp(value + level, low, high);
        }

        uint32_t combineAddress(uint16_t hi, uint16_t lo)
        {
            return ((static_cast<uint32_t>(hi) << 16u) | lo) & kRamMask;
        }
    }

    namespace
    {
        // [legendia] debug: PS2X_SPU2_STEP_LOG=1 logs every event that changes a sounding voice's output
        // discontinuously (key on over a playing voice, end-of-sample stop, volume or envelope writes) when the
        // step it causes is audible, with the output frame it happened at.
        uint64_t g_spu2Frame = 0u;
        // [legendia] The debug switches are read once at start into plain globals: a function-local static costs a
        // guard check on every use, and some of these sit in the per-voice, per-sample mixing loop.
        const bool g_spu2StepLog = std::getenv("PS2X_SPU2_STEP_LOG") != nullptr;
        const bool g_spu2ReverbLog = std::getenv("PS2X_SPU2_REVERB_LOG") != nullptr;
        const bool g_spu2GlitchLog = std::getenv("PS2X_SPU2_GLITCH_LOG") != nullptr;
        // [legendia] Deferred mixing (IopSpu2::generate); PS2X_SPU2_DEFER=0 mixes every frame when it is due, as before.
        const bool g_spu2Defer = []()
        {
            const char *v = std::getenv("PS2X_SPU2_DEFER");
            return v == nullptr || v[0] != '0';
        }();
        // PS2X_SPU2_DEFER_LOG=1: share of frames mixed deferred, every 10 s of output.
        const bool g_spu2DeferLog = std::getenv("PS2X_SPU2_DEFER_LOG") != nullptr;
        uint64_t g_spu2DeferredFrames = 0u, g_spu2DirectFrames = 0u, g_spu2Runs = 0u;
        uint64_t g_spu2ByVoiceFrames = 0u, g_spu2ActiveVoiceFrames = 0u, g_spu2FxFrames = 0u, g_spu2Armed = 0u;
        std::FILE *g_spu2SplitVoices = nullptr, *g_spu2SplitInput = nullptr;
        const bool g_spu2Split = []()
        {
            const char *p = std::getenv("PS2X_SPU2_SPLIT");
            if (!p || !*p)
                return false;
            g_spu2SplitVoices = std::fopen((std::string(p) + "_voices.raw").c_str(), "wb");
            g_spu2SplitInput = std::fopen((std::string(p) + "_input.raw").c_str(), "wb");
            return g_spu2SplitVoices && g_spu2SplitInput;
        }();
        inline bool stepLogEnabled()
        {
            return g_spu2StepLog;
        }
        void logStep(const char *what, uint32_t core, uint32_t voice, int32_t before, int32_t after, uint32_t extra)
        {
            if (std::abs(after - before) < 2000)
                return;
            std::fprintf(stderr, "[spu2 step] f=%llu %s c%u v%u %d -> %d (%05x)\n", static_cast<unsigned long long>(g_spu2Frame),
                         what, core, voice, before, after, extra);
        }
    }

    namespace
    {
        // The SPU's 4-point "Gaussian" interpolation table: 256 phases x 4 taps, each row summing to ~0x7F80. Built
        // with the generator Near derived from nocash's and Ryphecha's measurements (also in PCSX2's
        // interpolate_table.h); e.g. phase 0 is {0x12C7, 0x59B3, 0x1307, -1} and phase 128 {0x19C, 0x3DEF, 0x3E4C, 0x1A8}.
        using GaussTable = std::array<std::array<int16_t, 4>, 256>;
        GaussTable buildGaussTable()
        {
            constexpr double pi = 3.14159265358979323846;
            double table[512] = {};
            for (uint32_t n = 0; n < 512u; ++n)
            {
                const double k = 0.5 + n;
                const double sv = std::sin(pi * k * 2.048 / 1024.0);
                const double t = (std::cos(pi * k * 2.000 / 1023.0) - 1.0) * 0.50;
                const double u = (std::cos(pi * k * 4.000 / 1023.0) - 1.0) * 0.08;
                table[511u - n] = sv * (t + u + 1.0) / k;
            }
            double sum = 0.0;
            for (const double v : table)
                sum += v;
            const double scale = 0x7F80 * 128 / sum;
            for (double &v : table)
                v *= scale;
            GaussTable result{};
            for (uint32_t phase = 0; phase < 256u; ++phase)
            {
                const double phaseSum = table[phase] + table[phase + 256u] + table[511u - phase] + table[255u - phase];
                const double diff = (phaseSum - 0x7F80) / 4.0;
                result[255u - phase][0] = static_cast<int16_t>(std::round(table[phase] - diff));
                result[255u - phase][1] = static_cast<int16_t>(std::round(table[phase + 256u] - diff));
                result[255u - phase][2] = static_cast<int16_t>(std::round(table[511u - phase] - diff));
                result[255u - phase][3] = static_cast<int16_t>(std::round(table[255u - phase] - diff));
            }
            return result;
        }

        const GaussTable &gaussTable()
        {
            static const GaussTable s_table = buildGaussTable();
            return s_table;
        }
    }

    void decodeAdpcmBlock(const uint16_t *block, int16_t *out, AdpcmHistory &history)
    {
        const uint8_t header = static_cast<uint8_t>(block[0] & 0xFFu);
        uint32_t shift = header & 0x0Fu;
        if (shift > 12u)
            shift = 9u; // reserved shifts behave like 9 on hardware
        const uint32_t filter = std::min<uint32_t>((header >> 4u) & 0x07u, 4u);
        const int32_t positive = kFilterPositive[filter];
        const int32_t negative = kFilterNegative[filter];

        for (uint32_t i = 0; i < 28u; ++i)
        {
            const uint16_t word = block[1u + i / 4u];
            const uint16_t nibble = static_cast<uint16_t>((word >> ((i & 3u) * 4u)) & 0x0Fu);
            int32_t sample = static_cast<int16_t>(static_cast<uint16_t>(nibble << 12u)) >> shift;
            sample += (history.prev1 * positive + history.prev2 * negative + 32) >> 6;
            sample = clamp16(sample);
            history.prev2 = history.prev1;
            history.prev1 = sample;
            out[i] = static_cast<int16_t>(sample);
        }
    }

    IopSpu2::IopSpu2(std::span<uint8_t> iopRam)
        : m_iopRam(iopRam), m_ram(kRamWords)
    {
        reset();
    }

    void IopSpu2::reset()
    {
        std::fill(m_ram.begin(), m_ram.end(), uint16_t{0});
        m_cores = {};
        m_globals = {};
        m_irqInfo = 0u;
        m_admaFrame = 0u;
        m_mixCycles = 0u;
        m_events = 0u;
        m_pendingFrames = 0u;
        m_deferLimit = 0u;
        m_lazy = false;
        m_pendingOut = nullptr;
    }

    uint32_t IopSpu2::takeEvents() noexcept
    {
        const uint32_t events = m_events;
        m_events = 0u;
        return events;
    }

    int32_t IopSpu2::globalVolume(uint32_t reg) const
    {
        const Core &core = m_cores[reg >= kCoreVolumeStride ? 1u : 0u];
        return (reg % kCoreVolumeStride) == kRegMvolL ? core.masterLeft : core.masterRight;
    }

    void IopSpu2::tickVolumes(Core &core, uint32_t coreIndex)
    {
        const uint32_t volumes = kCoreVolumeStride * coreIndex;
        tickVolume(m_globals[(volumes + kRegMvolL) / 2u], core.masterLeft, core.masterLeftCounter);
        tickVolume(m_globals[(volumes + kRegMvolR) / 2u], core.masterRight, core.masterRightCounter);
    }

    int32_t IopSpu2::plainVolume(uint32_t reg) const
    {
        return static_cast<int16_t>(m_globals[reg / 2u]);
    }

    uint16_t IopSpu2::read16(uint32_t phys)
    {
        const uint32_t offset = (phys - kBase) & ~1u;
        if (m_pendingFrames != 0u && offset < kGlobalBase)
        {
            // [legendia] A voice's own state needs only that voice mixed up to now; its other registers hold what was
            // written (mixing never changes them).
            const uint32_t reg = offset & 0x3FFu;
            if (reg < kRegPmon)
            {
                const uint32_t field = reg & 0x0Fu;
                if (field == 0x0Au || field == 0x0Cu || field == 0x0Eu)
                    catchUpVoice(offset >> 10u, reg >> 4u);
            }
            else if (reg >= kRegVoiceAddr && reg < kRegVoiceAddrEnd)
                catchUpVoice(offset >> 10u, (reg - kRegVoiceAddr) / 12u);
            else
                catchUp();
        }
        else if (offset < kGlobalBase || offset == kRegIrqInfo)
            catchUp();
        // [legendia] The other global registers read back what was written (mixing never changes them).
        if (offset < kGlobalBase)
            return readCore(offset >> 10u, offset & 0x3FFu);
        if (offset == kRegIrqInfo)
        {
            // libsd's handler reads which core fired; the bits clear once read.
            const uint16_t info = m_irqInfo;
            m_irqInfo = 0u;
            return info;
        }
        return m_globals[(offset - kGlobalBase) / 2u];
    }

    void IopSpu2::write16(uint32_t phys, uint16_t value)
    {
        const uint32_t offset = (phys - kBase) & ~1u;
        // [legendia] A voice's volumes, ADSR and envelope concern only that voice and cannot widen what it reaches
        // (canDefer, voicesFirst), so only that voice is mixed up to now first; anything else catches up the whole mix.
        const uint32_t field = offset & 0x0Fu;
        if (m_pendingFrames != 0u && offset < kGlobalBase && (offset & 0x3FFu) < kRegPmon &&
            (field == 0x00u || field == 0x02u || field == 0x06u || field == 0x08u || field == 0x0Au))
            catchUpVoice(offset >> 10u, (offset & 0x3FFu) >> 4u);
        else
            catchUp();
        if (offset < kGlobalBase)
        {
            writeCore(offset >> 10u, offset & 0x3FFu, value);
            return;
        }
        const uint32_t global = offset - kGlobalBase;
        m_globals[global / 2u] = value;
        for (uint32_t c = 0; c < 2u; ++c)
        {
            if (global == kCoreVolumeStride * c + kRegMvolL)
                setVolume(value, m_cores[c].masterLeft, m_cores[c].masterLeftCounter);
            else if (global == kCoreVolumeStride * c + kRegMvolR)
                setVolume(value, m_cores[c].masterRight, m_cores[c].masterRightCounter);
        }
    }

    uint16_t IopSpu2::readCore(uint32_t coreIndex, uint32_t reg)
    {
        Core &core = m_cores[coreIndex];
        if (reg < kRegPmon)
        {
            const Voice &voice = core.voices[reg >> 4u];
            switch (reg & 0x0Fu)
            {
            case 0x0A:
                return static_cast<uint16_t>(voice.envelope);
            // [legendia] The current volumes read back in full (0..0x7FFF, twice the register's scale): PCSX2's saved
            // states show it, and the game's driver halves them itself.
            case 0x0C:
                return static_cast<uint16_t>(voice.volumeLeft);
            case 0x0E:
                return static_cast<uint16_t>(voice.volumeRight);
            default:
                return core.regs[reg / 2u];
            }
        }
        if (reg >= kRegVoiceAddr && reg < kRegVoiceAddrEnd)
        {
            const Voice &voice = core.voices[(reg - kRegVoiceAddr) / 12u];
            uint32_t address = 0u;
            switch ((reg - kRegVoiceAddr) % 12u)
            {
            case 0:
            case 2:
                address = voice.startAddress;
                break;
            case 4:
            case 6:
                address = voice.loopAddress;
                break;
            default:
                address = voice.blockAddress;
                break;
            }
            return ((reg - kRegVoiceAddr) % 4u) == 0u ? static_cast<uint16_t>(address >> 16u)
                                                     : static_cast<uint16_t>(address);
        }
        switch (reg)
        {
        case kRegAttr:
            return core.attr;
        case kRegIrqaHi:
            return static_cast<uint16_t>(core.irqAddress >> 16u);
        case kRegIrqaLo:
            return static_cast<uint16_t>(core.irqAddress);
        case kRegTsaHi:
            return static_cast<uint16_t>(core.transferAddress >> 16u);
        case kRegTsaLo:
            return static_cast<uint16_t>(core.transferAddress);
        case kRegStd:
        {
            const uint16_t value = m_ram[core.transferAddress];
            core.transferAddress = (core.transferAddress + 1u) & kRamMask;
            return value;
        }
        case kRegAdmas:
            return core.admas;
        case kRegEndxLo:
            return static_cast<uint16_t>(core.endFlags);
        case kRegEndxHi:
            return static_cast<uint16_t>(core.endFlags >> 16u);
        case kRegStatx:
            return core.statx;
        default:
            return core.regs[reg / 2u];
        }
    }

    void IopSpu2::writeCore(uint32_t coreIndex, uint32_t reg, uint16_t value)
    {
        Core &core = m_cores[coreIndex];
        core.regs[reg / 2u] = value;
        if (reg < kRegPmon)
        {
            Voice &voice = core.voices[reg >> 4u];
            switch (reg & 0x0Fu)
            {
            case 0x00:
                voice.volumeLeftReg = value;
                if (stepLogEnabled() && voice.phase != Phase::Off)
                {
                    int32_t after = voice.volumeLeft;
                    uint32_t unused = 0u;
                    setVolume(value, after, unused);
                    logStep("voll", coreIndex, reg >> 4u, (voice.lastOutput * voice.volumeLeft) >> 15,
                            (voice.lastOutput * after) >> 15, value);
                }
                setVolume(value, voice.volumeLeft, voice.volumeLeftCounter);
                break;
            case 0x02:
                voice.volumeRightReg = value;
                if (stepLogEnabled() && voice.phase != Phase::Off)
                {
                    int32_t after = voice.volumeRight;
                    uint32_t unused = 0u;
                    setVolume(value, after, unused);
                    logStep("volr", coreIndex, reg >> 4u, (voice.lastOutput * voice.volumeRight) >> 15,
                            (voice.lastOutput * after) >> 15, value);
                }
                setVolume(value, voice.volumeRight, voice.volumeRightCounter);
                break;
            case 0x04:
                voice.pitch = std::min<uint16_t>(value, 0x3FFFu);
                break;
            case 0x06:
                voice.adsr1 = value;
                break;
            case 0x08:
                voice.adsr2 = value;
                break;
            case 0x0A:
                if (stepLogEnabled() && voice.phase != Phase::Off && voice.envelope != 0)
                    logStep("envx", coreIndex, reg >> 4u, (voice.lastOutput * voice.volumeLeft) >> 15,
                            ((voice.lastOutput * (value & 0x7FFF) / voice.envelope) * voice.volumeLeft) >> 15, value);
                voice.envelope = value & 0x7FFF;
                break;
            default:
                break;
            }
            return;
        }
        if (reg >= kRegVoiceAddr && reg < kRegVoiceAddrEnd)
        {
            Voice &voice = core.voices[(reg - kRegVoiceAddr) / 12u];
            const uint32_t field = (reg - kRegVoiceAddr) % 12u;
            const bool high = (field % 4u) == 0u;
            const auto merge = [&](uint32_t current)
            {
                return high ? combineAddress(value, static_cast<uint16_t>(current))
                            : combineAddress(static_cast<uint16_t>(current >> 16u), value);
            };
            if (field < 4u)
            {
                voice.startAddress = merge(voice.startAddress);
            }
            else if (field < 8u)
            {
                // A loop address set by the driver wins over loop-start flags in the sample data.
                voice.loopAddress = merge(voice.loopAddress);
                voice.customLoop = true;
            }
            else
            {
                voice.nextAddress = merge(voice.nextAddress);
                voice.blockAddress = voice.nextAddress;
                voice.fresh = true;
            }
            return;
        }

        switch (reg)
        {
        case kRegAttr:
            core.attr = value;
            // libsd resets a core by clearing ATTR and then waits for STATX to read idle.
            if ((value & kAttrCoreEnable) == 0u)
                core.statx = 0u;
            if ((value & kAttrIrqEnable) == 0u)
                m_irqInfo = static_cast<uint16_t>(m_irqInfo & ~(4u << coreIndex));
            break;
        case kRegIrqaHi:
            core.irqAddress = combineAddress(value, static_cast<uint16_t>(core.irqAddress));
            break;
        case kRegIrqaLo:
            core.irqAddress = combineAddress(static_cast<uint16_t>(core.irqAddress >> 16u), value);
            break;
        case kRegKonLo:
            keyOn(core, value);
            break;
        case kRegKonHi:
            keyOn(core, static_cast<uint32_t>(value & 0xFFu) << 16u);
            break;
        case kRegKoffLo:
            keyOff(core, value);
            break;
        case kRegKoffHi:
            keyOff(core, static_cast<uint32_t>(value & 0xFFu) << 16u);
            break;
        case kRegTsaHi:
            core.transferAddress = combineAddress(value, static_cast<uint16_t>(core.transferAddress));
            break;
        case kRegTsaLo:
            core.transferAddress = combineAddress(static_cast<uint16_t>(core.transferAddress >> 16u), value);
            break;
        case kRegStd:
            m_ram[core.transferAddress] = value;
            checkIrqAll(core.transferAddress, 1u);
            core.transferAddress = (core.transferAddress + 1u) & kRamMask;
            break;
        case kRegAdmas:
            core.admas = value;
            if ((value & (1u << coreIndex)) == 0u)
                core.adma.active = false;
            break;
        case kRegEndxLo:
        case kRegEndxHi:
            core.endFlags = 0u;
            break;
        default:
            break;
        }
    }

    void IopSpu2::keyOn(Core &core, uint32_t mask)
    {
        static const bool s_log = std::getenv("PS2X_SPU_LOG") != nullptr; // [legendia] debug
        for (uint32_t i = 0; i < kVoicesPerCore; ++i)
        {
            if ((mask & (1u << i)) == 0u)
                continue;
            Voice &voice = core.voices[i];
            if (s_log)
            {
                const uint32_t ci = static_cast<uint32_t>(&core - m_cores.data());
                const uint32_t vmixL = core.regs[kRegVmixL / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixL / 2u + 1u]) << 16u);
                const uint32_t vmixR = core.regs[kRegVmixR / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixR / 2u + 1u]) << 16u);
                const uint32_t volumes = kCoreVolumeStride * ci;
                std::fprintf(stderr, "[spu2] kon c%u v%u ssa=%05x pitch=%04x vol=%04x/%04x adsr=%04x/%04x t=%llu vmix=%d/%d mmix=%04x mvol=%04x/%04x attr=%04x\n",
                             ci, i, voice.startAddress, voice.pitch, voice.volumeLeftReg, voice.volumeRightReg, voice.adsr1, voice.adsr2,
                             static_cast<unsigned long long>(g_spu2Frame), (vmixL >> i) & 1, (vmixR >> i) & 1, core.regs[kRegMmix / 2u], m_globals[(volumes + kRegMvolL) / 2u],
                             m_globals[(volumes + kRegMvolR) / 2u], core.attr);
            }
            if (stepLogEnabled() && voice.phase != Phase::Off)
                logStep("kon", static_cast<uint32_t>(&core - m_cores.data()), i,
                        (voice.lastOutput * std::max(std::abs(voice.volumeLeft), std::abs(voice.volumeRight))) >> 15, 0,
                        voice.startAddress);
            voice.phase = Phase::Attack;
            voice.envelope = 0;
            voice.envelopeCounter = 0u;
            voice.nextAddress = voice.startAddress;
            voice.blockAddress = voice.startAddress;
            voice.customLoop = false;
            voice.fresh = true;
            voice.blockFlags = 0u;
            voice.pitchCounter = 0u;
            voice.sampleIndex = 28u;
            voice.history = {};
            voice.previous = 0;
            voice.current = 0;
            voice.recent = {};
            core.endFlags &= ~(1u << i);
        }
    }

    void IopSpu2::keyOff(Core &core, uint32_t mask)
    {
        for (uint32_t i = 0; i < kVoicesPerCore; ++i)
        {
            if ((mask & (1u << i)) != 0u && core.voices[i].phase != Phase::Off)
            {
                core.voices[i].phase = Phase::Release;
                core.voices[i].envelopeCounter = 0u;
            }
        }
    }

    void IopSpu2::checkIrq(uint32_t coreIndex, uint32_t start, uint32_t count)
    {
        Core &core = m_cores[coreIndex];
        if ((core.attr & kAttrIrqEnable) == 0u || (m_irqInfo & (4u << coreIndex)) != 0u)
            return;
        const uint32_t distance = (core.irqAddress - start) & kRamMask;
        if (distance >= count)
            return;
        m_irqInfo = static_cast<uint16_t>(m_irqInfo | (4u << coreIndex));
        m_events |= EventIrq;
    }

    void IopSpu2::checkIrqAll(uint32_t start, uint32_t count)
    {
        // Either core's IRQ address matches accesses made on behalf of both cores.
        checkIrq(0u, start, count);
        checkIrq(1u, start, count);
    }

    void IopSpu2::loadBlock(uint32_t coreIndex, Voice &voice, uint32_t voiceIndex)
    {
        Core &core = m_cores[coreIndex];
        if (!voice.fresh)
        {
            if ((voice.blockFlags & kFlagLoopEnd) != 0u)
            {
                core.endFlags |= 1u << voiceIndex;
                voice.nextAddress = voice.loopAddress;
                if ((voice.blockFlags & kFlagLoopRepeat) == 0u)
                {
                    // End without repeat: the voice is silenced at once, not released.
                    if (stepLogEnabled())
                        logStep("end", coreIndex, voiceIndex,
                                (voice.lastOutput * std::max(std::abs(voice.volumeLeft), std::abs(voice.volumeRight))) >> 15, 0,
                                voice.blockAddress);
                    voice.phase = Phase::Off;
                    voice.envelope = 0;
                }
            }
            else
            {
                voice.nextAddress = (voice.blockAddress + 8u) & kRamMask;
            }
        }
        voice.fresh = false;
        voice.blockAddress = voice.nextAddress & kRamMask & ~7u;

        uint16_t block[8];
        for (uint32_t i = 0; i < 8u; ++i)
            block[i] = m_ram[(voice.blockAddress + i) & kRamMask];
        voice.blockFlags = static_cast<uint8_t>(block[0] >> 8u);
        if ((voice.blockFlags & kFlagLoopStart) != 0u && !voice.customLoop)
            voice.loopAddress = voice.blockAddress;
        checkIrqAll(voice.blockAddress, 8u);
        decodeAdpcmBlock(block, voice.samples.data(), voice.history);
        voice.sampleIndex = 0u;
    }

    bool IopSpu2::startDma(uint32_t coreIndex, uint32_t madr, uint32_t bytes, bool toSpu)
    {
        catchUp();
        Core &core = m_cores[coreIndex & 1u];
        madr &= 0x1FFFFFu;
        if (toSpu && (core.admas & (1u << coreIndex)) != 0u)
        {
            core.adma = {true, madr, bytes};
            return false;
        }

        const uint32_t available = madr < m_iopRam.size() ? static_cast<uint32_t>(m_iopRam.size()) - madr : 0u;
        const uint32_t words = std::min(bytes, available) / 2u;
        uint8_t *iop = m_iopRam.data() + madr;
        for (uint32_t i = 0; i < words; ++i)
        {
            const uint32_t address = (core.transferAddress + i) & kRamMask;
            if (toSpu)
                std::memcpy(&m_ram[address], iop + i * 2u, 2u);
            else
                std::memcpy(iop + i * 2u, &m_ram[address], 2u);
        }
        checkIrqAll(core.transferAddress, words);
        core.transferAddress = (core.transferAddress + words) & kRamMask;
        // libsd's DMA handler spins until the core reports the transfer drained.
        core.statx |= kStatxDmaReady;
        return true;
    }

    void IopSpu2::pullAdmaBlock(uint32_t coreIndex)
    {
        Core &core = m_cores[coreIndex];
        core.inputLeft.fill(0);
        core.inputRight.fill(0);
        if ((core.admas & (1u << coreIndex)) == 0u || !core.adma.active)
            return;

        // Each block is 256 left samples followed by 256 right samples.
        constexpr uint32_t kBlockBytes = kAdmaBlockFrames * 4u;
        const uint32_t bytes = std::min(core.adma.remaining, kBlockBytes);
        const uint32_t address = core.adma.address;
        const auto copy = [&](uint32_t offset, std::array<int16_t, kAdmaBlockFrames> &target)
        {
            const uint32_t length = std::min<uint32_t>(bytes > offset ? bytes - offset : 0u, kBlockBytes / 2u);
            if (address + offset + length <= m_iopRam.size())
                std::memcpy(target.data(), m_iopRam.data() + address + offset, length);
        };
        copy(0u, core.inputLeft);
        copy(kBlockBytes / 2u, core.inputRight);

        // Mirror the block into the core's input area so IRQ addresses there fire like on hardware.
        const uint32_t base = 0x2000u + coreIndex * 0x400u + core.admaHalf * 0x100u;
        std::memcpy(&m_ram[base], core.inputLeft.data(), kBlockBytes / 2u);
        std::memcpy(&m_ram[base + 0x200u], core.inputRight.data(), kBlockBytes / 2u);
        checkIrqAll(base, 0x100u);
        checkIrqAll(base + 0x200u, 0x100u);
        core.admaHalf ^= 1u;

        core.adma.address += bytes;
        core.adma.remaining -= bytes;
        if (core.adma.remaining == 0u)
        {
            core.adma.active = false;
            core.statx |= kStatxDmaReady;
            m_events |= coreIndex == 0u ? EventDmaDone0 : EventDmaDone1;
        }
    }

    uint32_t IopSpu2::reverbRegister(const Core &core, uint32_t coreIndex, uint32_t reg) const
    {
        if (coreIndex == 1u && (reg == kRegDiffLSrc || reg == kRegDiffRSrc))
            reg = reg == kRegDiffLSrc ? kRegDiffRSrc : kRegDiffLSrc;
        return (static_cast<uint32_t>(core.regs[reg / 2u]) << 16u) | core.regs[reg / 2u + 1u];
    }

    void IopSpu2::setupReverb(const Core &core, uint32_t coreIndex, ReverbRun &run) const
    {
        run = {};
        const uint32_t start = ((static_cast<uint32_t>(core.regs[kRegEsa / 2u]) << 16u) | core.regs[kRegEsa / 2u + 1u]) & 0x3FFFFFu;
        const uint32_t end = ((static_cast<uint32_t>(core.regs[kRegEea / 2u]) << 16u) | 0xFFFFu) & 0x3FFFFFu;
        if (start >= end)
            return;
        run.active = true;
        run.enabled = (core.attr & kAttrEffectEnable) != 0u;
        run.start = start;
        run.size = end - start + 1u;
        run.modMul = ~0ull / run.size + 1u;
        const auto reg = [&](uint32_t r) { return reverbRegister(core, coreIndex, r); };
        const auto vol = [&](uint32_t r) { return static_cast<int32_t>(static_cast<int16_t>(m_globals[(kCoreVolumeStride * coreIndex + r) / 2u])); };
        run.inCoef[0] = vol(kRegInCoefL);
        run.inCoef[1] = vol(kRegInCoefR);
        run.iir = vol(kRegIirVol);
        run.wall = vol(kRegWallVol);
        run.comb[0] = vol(kRegComb1Vol);
        run.comb[1] = vol(kRegComb2Vol);
        run.comb[2] = vol(kRegComb3Vol);
        run.comb[3] = vol(kRegComb4Vol);
        run.apf1 = vol(kRegApf1Vol);
        run.apf2 = vol(kRegApf2Vol);
        for (uint32_t ch = 0; ch < 2u; ++ch)
        {
            const bool right = ch != 0u;
            const uint32_t sameDst = reg(right ? kRegSameRDst : kRegSameLDst);
            const uint32_t diffDst = reg(right ? kRegDiffRDst : kRegDiffLDst);
            const uint32_t apf1Dst = reg(right ? kRegApf1RDst : kRegApf1LDst);
            const uint32_t apf2Dst = reg(right ? kRegApf2RDst : kRegApf2LDst);
            const uint32_t offsets[kReverbAccesses] = {
                reg(right ? kRegSameRSrc : kRegSameLSrc), sameDst, sameDst - 1u,
                reg(right ? kRegDiffLSrc : kRegDiffRSrc), diffDst, diffDst - 1u,
                reg(right ? kRegComb1RSrc : kRegComb1LSrc), reg(right ? kRegComb2RSrc : kRegComb2LSrc),
                reg(right ? kRegComb3RSrc : kRegComb3LSrc), reg(right ? kRegComb4RSrc : kRegComb4LSrc),
                apf1Dst - reg(kRegApf1Size), apf1Dst, apf2Dst - reg(kRegApf2Size), apf2Dst};
            std::memcpy(run.offset[ch], offsets, sizeof(offsets));
        }
    }

    // The SPU2 reverb, as the PS1 SPU's (documented by no$psx and drhell) and implemented by PCSX2's DoReverb: the wet
    // mix is downsampled to 24 kHz and runs through two IIR "same/diff side" reflections, four comb taps and two
    // all-pass filters whose delay lines live in SPU RAM between ESA and EEA; the output is upsampled back to 48 kHz.
    // [legendia] Rewritten for the PC with the same results: the setup comes decoded from setupReverb, the work-area
    // positions step instead of taking 14 remainders, and the 39-tap resampling filters run as SSE2 multiply-adds.
    void IopSpu2::doReverb(Core &core, uint32_t coreIndex, ReverbRun &run, int32_t inLeft, int32_t inRight, int32_t &outLeft,
                           int32_t &outRight)
    {
        outLeft = 0;
        outRight = 0;
        if (!run.active)
            return;

        {
            // [legendia] debug: PS2X_SPU2_REVERB_LOG=1 prints each core's reverb setup every 10 s of output.
            if (g_spu2ReverbLog && (m_mixCycles % 480000u) < 2u)
                std::fprintf(stderr, "[spu2 reverb] c%u fx=%d esa=%05x eea=%05x in=%04x/%04x iir=%04x wall=%04x comb=%04x,%04x,%04x,%04x apf=%04x,%04x evol=%04x/%04x mmix=%04x\n",
                             coreIndex, (core.attr & kAttrEffectEnable) ? 1 : 0, run.start, run.start + run.size - 1u, m_globals[(kCoreVolumeStride * coreIndex + kRegInCoefL) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegInCoefR) / 2u], m_globals[(kCoreVolumeStride * coreIndex + kRegIirVol) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegWallVol) / 2u], m_globals[(kCoreVolumeStride * coreIndex + kRegComb1Vol) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegComb2Vol) / 2u], m_globals[(kCoreVolumeStride * coreIndex + kRegComb3Vol) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegComb4Vol) / 2u], m_globals[(kCoreVolumeStride * coreIndex + kRegApf1Vol) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegApf2Vol) / 2u], m_globals[(kCoreVolumeStride * coreIndex + kRegEvolL) / 2u],
                             m_globals[(kCoreVolumeStride * coreIndex + kRegEvolR) / 2u], core.regs[kRegMmix / 2u]);
        }
        const uint32_t pos = core.reverbPos;
        core.reverbDown[0][pos] = core.reverbDown[0][pos | 64u] = static_cast<int16_t>(clamp16(inLeft));
        core.reverbDown[1][pos] = core.reverbDown[1][pos | 64u] = static_cast<int16_t>(clamp16(inRight));

        // This sample works on one channel (left on even samples); its accesses sit at (base + offset) mod size in
        // the work area, base advancing every other sample. (base + offset) wraps in 32 bits first, so a step that
        // wraps it restarts at 0.
        const uint32_t ch = m_mixCycles & 1u;
        const uint32_t base = m_mixCycles >> 1u;
        uint32_t *const p = run.pos[ch];
        const uint32_t *const off = run.offset[ch];
        if (run.posValid[ch] && run.posBase[ch] + 1u == base)
        {
            for (uint32_t k = 0; k < kReverbAccesses; ++k)
            {
                const uint32_t next = p[k] + 1u;
                p[k] = (base + off[k] == 0u || next == run.size) ? 0u : next;
            }
        }
        else if (!run.posValid[ch] || run.posBase[ch] != base)
        {
            for (uint32_t k = 0; k < kReverbAccesses; ++k)
                p[k] = fastMod(base + off[k], run.modMul, run.size);
        }
        run.posValid[ch] = true;
        run.posBase[ch] = base;
        uint32_t a[kReverbAccesses];
        for (uint32_t k = 0; k < kReverbAccesses; ++k)
            a[k] = (run.start + p[k]) & kRamMask;
        const uint32_t sameSrc = a[0], sameDst = a[1], samePrv = a[2], diffSrc = a[3], diffDst = a[4], diffPrv = a[5];
        const uint32_t comb1 = a[6], comb2 = a[7], comb3 = a[8], comb4 = a[9];
        const uint32_t apf1Src = a[10], apf1Dst = a[11], apf2Src = a[12], apf2Dst = a[13];
        const auto mem = [&](uint32_t address) { return static_cast<int32_t>(static_cast<int16_t>(m_ram[address])); };
        const auto mul = [](int32_t x, int32_t y) { return (x * y) >> 15; };

        // Downsample this channel (the ring holds the newest 64 input samples twice, so the window never wraps).
        const int32_t down = clamp16(dot40(&core.reverbDown[ch][(pos - kReverbTaps) & 63u], kReverbDownTaps.data()) >> 15);

        const int32_t in = mul(run.inCoef[ch], down);
        const int32_t same = mul(run.iir, in + mul(run.wall, mem(sameSrc)) - mem(samePrv)) + mem(samePrv);
        const int32_t diff = mul(run.iir, in + mul(run.wall, mem(diffSrc)) - mem(diffPrv)) + mem(diffPrv);
        int32_t output = mul(run.comb[0], mem(comb1)) + mul(run.comb[1], mem(comb2)) + mul(run.comb[2], mem(comb3)) +
                         mul(run.comb[3], mem(comb4));
        const int32_t apf1 = output - mul(run.apf1, mem(apf1Src));
        output = mem(apf1Src) + mul(run.apf1, apf1);
        const int32_t apf2 = output - mul(run.apf2, mem(apf2Src));
        output = mem(apf2Src) + mul(run.apf2, apf2);

        // The effect always runs; it only writes its delay lines back (and can hit the IRQ address) when enabled.
        if (run.enabled)
        {
            m_ram[sameDst] = static_cast<uint16_t>(clamp16(same));
            m_ram[diffDst] = static_cast<uint16_t>(clamp16(diff));
            m_ram[apf1Dst] = static_cast<uint16_t>(clamp16(apf1));
            m_ram[apf2Dst] = static_cast<uint16_t>(clamp16(apf2));
            // Each access is one word: it hits a core's armed IRQ address when it is that address (as checkIrq).
            for (uint32_t c = 0; c < 2u; ++c)
            {
                if ((m_cores[c].attr & kAttrIrqEnable) == 0u || (m_irqInfo & (4u << c)) != 0u)
                    continue;
                const uint32_t irq = m_cores[c].irqAddress & kRamMask;
                for (uint32_t k = 0; k < kReverbAccesses; ++k)
                    if (a[k] == irq)
                    {
                        m_irqInfo = static_cast<uint16_t>(m_irqInfo | (4u << c));
                        m_events |= EventIrq;
                        break;
                    }
            }
        }
        output = clamp16(output);

        core.reverbUp[ch][pos] = core.reverbUp[ch][pos | 64u] = static_cast<int16_t>(output);
        core.reverbUp[ch ^ 1u][pos] = core.reverbUp[ch ^ 1u][pos | 64u] = 0;
        core.reverbPos = (pos + 1u) & 63u;

        // Upsample both channels (each holds a sample every other slot, hence the doubled filter).
        const uint32_t index = (core.reverbPos - kReverbTaps) & 63u;
        outLeft = clamp16(dot40(&core.reverbUp[0][index], kReverbUpTaps.data()) >> 15);
        outRight = clamp16(dot40(&core.reverbUp[1][index], kReverbUpTaps.data()) >> 15);
    }

    // [legendia] The chip mixes one frame every 768 IOP cycles, and the IOP runs in slices of a few hundred cycles, so
    // frames used to be mixed one at a time between slices of IOP code, which evicts the mixer's state (48 voices,
    // reverb rings, filter tables) each time. The IOP only sees the mixer through its registers and SPU RAM (read16,
    // write16, DMA: all call catchUp first), AutoDMA pulls (the first frame of a 256-frame block reads IOP RAM and can
    // finish a DMA) and the SPU2 interrupt. A frame that is not a pull and cannot raise the interrupt can therefore be
    // mixed later, with the frames after it, giving the same samples and the same state when the IOP next looks:
    // Legendia's driver polls the voices every ~96 frames, so the mixer runs in batches of that size.
    void IopSpu2::generate(uint32_t frames, std::vector<int16_t> &out)
    {
        if (frames == 0u)
            return;
        if (m_pendingOut != nullptr && m_pendingOut != &out)
            catchUp();
        if (g_spu2Defer && canDefer(frames))
        {
            m_pendingOut = &out;
            m_pendingFrames += frames;
            return;
        }
        catchUp();
        if (g_spu2DeferLog)
            g_spu2DirectFrames += frames;
        mixFrames(frames, out);
    }

    void IopSpu2::catchUpSlow()
    {
        const uint32_t frames = m_pendingFrames;
        m_pendingFrames = 0u;
        if (g_spu2DeferLog)
        {
            g_spu2DeferredFrames += frames;
            ++g_spu2Runs;
            const uint64_t total = g_spu2DeferredFrames + g_spu2DirectFrames;
            if (total >= 480000u)
            {
                std::fprintf(stderr, "[spu2 defer] frames=%llu deferred=%.1f%% runs=%llu (%.1f frames each) byvoice=%.1f%% voices=%.1f fx=%.1f%% armed=%.1f%%\n",
                             static_cast<unsigned long long>(total), 100.0 * static_cast<double>(g_spu2DeferredFrames) / static_cast<double>(total),
                             static_cast<unsigned long long>(g_spu2Runs),
                             static_cast<double>(g_spu2DeferredFrames) / static_cast<double>(g_spu2Runs),
                             100.0 * static_cast<double>(g_spu2ByVoiceFrames) / static_cast<double>(total),
                             static_cast<double>(g_spu2ActiveVoiceFrames) / static_cast<double>(total),
                             50.0 * static_cast<double>(g_spu2FxFrames) / static_cast<double>(total),
                             50.0 * static_cast<double>(g_spu2Armed) / static_cast<double>(total));
                g_spu2DeferredFrames = g_spu2DirectFrames = g_spu2Runs = 0u;
                g_spu2ByVoiceFrames = g_spu2ActiveVoiceFrames = g_spu2FxFrames = g_spu2Armed = 0u;
            }
        }
        if (m_lazy)
        {
            m_lazy = false;
            lazyZero(frames);
            for (uint32_t c = 0; c < 2u; ++c)
                for (uint32_t i = 0; i < kVoicesPerCore; ++i)
                    advanceVoice(c, i, frames);
            mixFrames(frames, *m_pendingOut, true);
            return;
        }
        mixFrames(frames, *m_pendingOut);
    }

    void IopSpu2::catchUpVoice(uint32_t coreIndex, uint32_t voiceIndex)
    {
        if (!m_lazy)
        {
            catchUp();
            return;
        }
        lazyZero(m_pendingFrames);
        advanceVoice(coreIndex, voiceIndex, m_pendingFrames);
    }

    void IopSpu2::lazyZero(uint32_t to)
    {
        if (to <= m_lazyZeroed)
            return;
        for (uint32_t row = 0; row < 8u; ++row)
        {
            int32_t *const sums = m_voiceSums.data() + static_cast<size_t>(row) * m_lazyStride;
            std::fill(sums + m_lazyZeroed, sums + to, 0);
        }
        m_lazyZeroed = to;
    }

    void IopSpu2::advanceVoice(uint32_t coreIndex, uint32_t voiceIndex, uint32_t to)
    {
        uint32_t &done = m_voiceDone[coreIndex][voiceIndex];
        if (done >= to)
            return;
        const Core &core = m_cores[coreIndex];
        const uint32_t bit = 1u << voiceIndex;
        const auto routed = [&](uint32_t reg) { return ((core.regs[reg / 2u] | (static_cast<uint32_t>(core.regs[reg / 2u + 1u]) << 16u)) & bit) != 0u; };
        const uint32_t stride = m_lazyStride;
        int32_t *const sums = m_voiceSums.data() + static_cast<size_t>(coreIndex) * 4u * stride + done;
        mixVoice<false>(coreIndex, voiceIndex, to - done, routed(kRegVmixL) ? sums : nullptr,
                        routed(kRegVmixR) ? sums + stride : nullptr, routed(kRegVmixElLo) ? sums + 2u * stride : nullptr,
                        routed(kRegVmixErLo) ? sums + 3u * stride : nullptr);
        done = to;
    }

    // Whether the `frames` frames after those already pending can be mixed later. Conservative: a frame is mixed when
    // due if it is the first of an AutoDMA block (the pull), or if, from the state after the last mixed frame, any
    // access the pending frames could make might hit an armed IRQ address: a voice reads at most the blocks its
    // pitch can reach, forward from its current block, its next address or its loop address (a loop end jumps to the
    // latter, and a loop start inside the window moves it within the window); the reverb reads and writes anywhere
    // in its work area.
    // [legendia] The answer only grows more restrictive with more frames, and nothing it reads changes while frames are
    // pending (anything that could calls catchUp first), so a run checks once whether the rest of the AutoDMA block is
    // safe and then only counts; when it is not, each call checks as before.
    bool IopSpu2::canDefer(uint32_t frames)
    {
        const uint32_t first = (m_admaFrame + m_pendingFrames) % kAdmaBlockFrames;
        if (first == 0u || first + frames > kAdmaBlockFrames)
            return false;
        if (g_spu2StepLog || g_spu2GlitchLog || g_spu2Split || g_spu2ReverbLog)
            return false;
        const uint32_t total = m_pendingFrames + frames;
        if (m_pendingFrames == 0u)
        {
            const uint32_t whole = kAdmaBlockFrames - first;
            m_deferLimit = deferSafe(whole) ? whole : 0u;
            m_lazy = m_deferLimit != 0u && voicesFirst(whole);
            if (m_lazy)
            {
                m_lazyStride = whole;
                m_lazyZeroed = 0u;
                m_voiceSums.resize(static_cast<size_t>(whole) * 8u);
                for (auto &core : m_voiceDone)
                    core.fill(0u);
            }
        }
        if (total <= m_deferLimit)
            return true;
        return deferSafe(total);
    }

    bool IopSpu2::deferSafe(uint64_t total) const
    {
        uint32_t armed[2];
        uint32_t armedCount = 0u;
        for (uint32_t c = 0; c < 2u; ++c)
            if ((m_cores[c].attr & kAttrIrqEnable) != 0u && (m_irqInfo & (4u << c)) == 0u)
                armed[armedCount++] = m_cores[c].irqAddress & kRamMask;
        if (armedCount == 0u)
            return true;

        const auto hits = [&](uint32_t base, uint32_t words)
        {
            for (uint32_t k = 0; k < armedCount; ++k)
                if (((armed[k] - base) & kRamMask) < words)
                    return true;
            return false;
        };
        for (uint32_t c = 0; c < 2u; ++c)
        {
            const Core &core = m_cores[c];
            if ((core.attr & kAttrEffectEnable) != 0u)
            {
                const uint32_t start = ((static_cast<uint32_t>(core.regs[kRegEsa / 2u]) << 16u) | core.regs[kRegEsa / 2u + 1u]) & 0x3FFFFFu;
                const uint32_t end = ((static_cast<uint32_t>(core.regs[kRegEea / 2u]) << 16u) | 0xFFFFu) & 0x3FFFFFu;
                if (start < end && (end - start >= kRamMask || hits(start & kRamMask, end - start + 1u)))
                    return false;
            }
            for (const Voice &voice : core.voices)
            {
                if (voice.phase == Phase::Off)
                    continue;
                const uint64_t samples = (static_cast<uint64_t>(voice.pitchCounter) + total * voice.pitch) >> 12u;
                const uint64_t blocks = (samples + 27u) / 28u + 2u;
                if (blocks * 8u >= kRamWords)
                    return false;
                const uint32_t words = static_cast<uint32_t>(blocks * 8u);
                if (hits(voice.blockAddress & ~7u, words) || hits(voice.nextAddress & kRamMask & ~7u, words) ||
                    hits(voice.loopAddress & kRamMask & ~7u, words))
                    return false;
            }
        }
        return true;
    }

    // [legendia] Voices first. Frame by frame, each frame walks all 48 voices (their state, sample blocks and the
    // Gaussian table pulled into the cache again every frame). A voice depends on nothing another voice or the core
    // mix does within a run of frames except through SPU RAM: an AutoDMA pull (the first frame of a block) writes the
    // input area, and the reverb writes its work area when the effect is on. Without those, each voice can run over all
    // the frames at once and its contributions be summed per frame (integer sums: the order of the voices does not
    // change them), and the core mix then runs frame by frame as before. An access that hits an armed IRQ address only
    // sets the core's IRQ bit and the event, which nothing in the mix reads and which the IOP sees after the run, so the
    // order of the accesses within a run does not matter. Checked here conservatively: the blocks a voice can reach in
    // `frames` frames, from its current block, its next address or its loop address.
    bool IopSpu2::voicesFirst(uint32_t frames) const
    {
        if (frames < 2u || m_admaFrame + frames > kAdmaBlockFrames)
            return false;
        if (g_spu2StepLog || g_spu2GlitchLog || g_spu2Split || g_spu2ReverbLog)
            return false;
        // Ranges a voice must not read: the work areas the reverb writes and, when the run pulls an AutoDMA block, the
        // input areas of both cores (0x2000-0x27FF).
        uint32_t base[3], words[3];
        uint32_t count = 0u;
        if (m_admaFrame == 0u)
        {
            base[count] = 0x2000u;
            words[count++] = 0x800u;
        }
        for (uint32_t c = 0; c < 2u; ++c)
        {
            const Core &core = m_cores[c];
            if ((core.attr & kAttrEffectEnable) != 0u)
            {
                const uint32_t start = ((static_cast<uint32_t>(core.regs[kRegEsa / 2u]) << 16u) | core.regs[kRegEsa / 2u + 1u]) & 0x3FFFFFu;
                const uint32_t end = ((static_cast<uint32_t>(core.regs[kRegEea / 2u]) << 16u) | 0xFFFFu) & 0x3FFFFFu;
                if (start < end)
                {
                    if (end - start >= kRamMask)
                        return false;
                    base[count] = start & kRamMask;
                    words[count++] = end - start + 1u;
                }
            }
        }
        if (count == 0u)
            return true;
        // [a, a + n) and [b, b + m) overlap, modulo the RAM size.
        const auto overlaps = [&](uint32_t a, uint32_t n)
        {
            for (uint32_t k = 0; k < count; ++k)
                if (((base[k] - a) & kRamMask) < n || ((a - base[k]) & kRamMask) < words[k])
                    return true;
            return false;
        };
        for (const Core &core : m_cores)
            for (const Voice &voice : core.voices)
            {
                if (voice.phase == Phase::Off)
                    continue;
                const uint64_t samples = (static_cast<uint64_t>(voice.pitchCounter) + static_cast<uint64_t>(frames) * voice.pitch) >> 12u;
                const uint64_t blocks = (samples + 27u) / 28u + 2u;
                if (blocks * 8u >= kRamWords)
                    return false;
                const uint32_t n = static_cast<uint32_t>(blocks * 8u);
                if (overlaps(voice.blockAddress & ~7u, n) || overlaps(voice.nextAddress & kRamMask & ~7u, n) ||
                    overlaps(voice.loopAddress & kRamMask & ~7u, n))
                    return false;
            }
        return true;
    }

    // [legendia] One voice over `frames` frames, exactly as the chip runs it frame by frame, its contributions added to
    // the routed sums (null when the voice is not routed there). Its state lives in locals for the run: the sums are
    // int32 like many of the voice's fields, so stores to them would otherwise force the state back to memory every
    // frame. The envelope's rate, step and timing depend only on the phase and the ADSR registers (and, for the
    // exponential modes, the level), so they are worked out when the phase changes instead of every frame.
    template <bool kDebug>
    void IopSpu2::mixVoice(uint32_t coreIndex, uint32_t voiceIndex, uint32_t frames, int32_t *dryL, int32_t *dryR,
                           int32_t *wetL, int32_t *wetR)
    {
        Voice &voice = m_cores[coreIndex].voices[voiceIndex];
        const uint16_t volumeLeftReg = voice.volumeLeftReg;
        const uint16_t volumeRightReg = voice.volumeRightReg;
        const bool sweeps = ((volumeLeftReg | volumeRightReg) & 0x8000u) != 0u;
        if (voice.phase == Phase::Off && !sweeps)
            return; // nothing of it changes in these frames
        const GaussTable &gauss = gaussTable();

        int32_t volumeLeft = voice.volumeLeft;
        int32_t volumeRight = voice.volumeRight;
        uint32_t volumeLeftCounter = voice.volumeLeftCounter;
        uint32_t volumeRightCounter = voice.volumeRightCounter;
        const uint32_t pitch = voice.pitch;
        uint32_t pitchCounter = voice.pitchCounter;
        Phase phase = voice.phase;
        int32_t envelope = voice.envelope;
        uint32_t envelopeCounter = voice.envelopeCounter;
        uint32_t sampleIndex = voice.sampleIndex;
        int32_t r0 = voice.recent[0], r1 = voice.recent[1], r2 = voice.recent[2], r3 = voice.recent[3];
        int32_t previous = voice.previous;
        int32_t current = voice.current;
        int32_t interpolated = voice.interpolated;
        int32_t lastOutput = voice.lastOutput;
        bool lastOutputValid = voice.lastOutputValid;

        const uint16_t adsr1 = voice.adsr1;
        const uint16_t adsr2 = voice.adsr2;
        const int32_t sustainLevel = static_cast<int32_t>(((adsr1 & 0x0Fu) + 1u) * 0x800u);
        // The phase's envelope rate: timing as documented for the PS1 SPU, which the SPU2 voices keep, split into what
        // depends on the level (exponential modes) and what does not.
        uint32_t rateCycles = 0u;
        int32_t rateStep = 0;
        bool exponentialIncrease = false;
        bool exponentialDecrease = false;
        const auto setRate = [&]()
        {
            uint32_t rate = 0u;
            bool decrease = false;
            bool exponential = false;
            switch (phase)
            {
            case Phase::Attack:
                rate = (adsr1 >> 8u) & 0x7Fu;
                exponential = (adsr1 & 0x8000u) != 0u;
                break;
            case Phase::Decay:
                rate = ((adsr1 >> 4u) & 0x0Fu) << 2u;
                decrease = true;
                exponential = true;
                break;
            case Phase::Sustain:
                rate = (adsr2 >> 6u) & 0x7Fu;
                decrease = (adsr2 & 0x4000u) != 0u;
                exponential = (adsr2 & 0x8000u) != 0u;
                break;
            case Phase::Release:
                rate = (adsr2 & 0x1Fu) << 2u;
                decrease = true;
                exponential = (adsr2 & 0x0020u) != 0u;
                break;
            case Phase::Off:
                break;
            }
            const int32_t shift = static_cast<int32_t>(rate >> 2u);
            const int32_t stepBits = static_cast<int32_t>(rate & 3u);
            const int32_t step = decrease ? (-8 + stepBits) : (7 - stepBits);
            rateCycles = 1u << std::min(std::max(0, shift - 11), 30);
            rateStep = static_cast<int32_t>(static_cast<uint32_t>(step) << std::max(0, 11 - shift));
            exponentialIncrease = exponential && !decrease;
            exponentialDecrease = exponential && decrease;
        };
        setRate();

        for (uint32_t frame = 0; frame < frames; ++frame)
        {
            // The hardware clocks volume sweeps every sample, silent voices included.
            if (sweeps)
            {
                tickVolume(volumeLeftReg, volumeLeft, volumeLeftCounter);
                tickVolume(volumeRightReg, volumeRight, volumeRightCounter);
            }
            if (phase == Phase::Off)
            {
                if (!sweeps)
                    break;
                continue;
            }

            pitchCounter += pitch;
            while (pitchCounter >= 0x1000u && phase != Phase::Off)
            {
                pitchCounter -= 0x1000u;
                previous = current;
                if (sampleIndex >= 28u)
                {
                    // loadBlock can end the voice (and its debug log reads the output and volumes).
                    voice.phase = phase;
                    voice.envelope = envelope;
                    voice.volumeLeft = volumeLeft;
                    voice.volumeRight = volumeRight;
                    voice.lastOutput = lastOutput;
                    loadBlock(coreIndex, voice, voiceIndex);
                    phase = voice.phase;
                    envelope = voice.envelope;
                    sampleIndex = 0u;
                }
                current = voice.samples[sampleIndex++];
                r0 = r1;
                r1 = r2;
                r2 = r3;
                r3 = current;
            }
            if (phase == Phase::Off)
                continue;

            // 4-point Gaussian interpolation over the last four samples at the pitch counter's phase (bits 4-11), as
            // the hardware does; it trails the newest sample by a fixed delay.
            const auto &taps = gauss[(pitchCounter & 0x0FF0u) >> 4u];
            const int32_t sample = ((taps[0] * r0) >> 15) + ((taps[1] * r1) >> 15) + ((taps[2] * r2) >> 15) + ((taps[3] * r3) >> 15);
            interpolated = sample;
            const int32_t value = (sample * envelope) >> 15;
            if constexpr (kDebug)
            {
                // [legendia] debug: PS2X_SPU2_GLITCH_LOG=1 logs a voice whose output jumps by more than 16000 between
                // two output samples (the clicks in the mix), with its decoder state.
                static int s_glitches = 0;
                if (g_spu2GlitchLog && s_glitches < 60 && std::abs(value - lastOutput) > 16000 && lastOutputValid)
                {
                    ++s_glitches;
                    std::fprintf(stderr, "[spu2 glitch] c%u v%u out %d -> %d prev=%d cur=%d frac=%u env=%d phase=%d pitch=%04x blk=%05x flags=%02x idx=%u loop=%05x samples=%d,%d,%d,%d hist=%d,%d\n",
                                 coreIndex, voiceIndex, lastOutput, value, previous, current, pitchCounter, envelope,
                                 static_cast<int>(phase), pitch, voice.blockAddress, voice.blockFlags, sampleIndex,
                                 voice.loopAddress, voice.samples[0], voice.samples[1], voice.samples[2], voice.samples[3],
                                 voice.history.prev1, voice.history.prev2);
                }
            }
            lastOutput = value;
            lastOutputValid = true;

            // Envelope.
            if (phase == Phase::Decay && envelope <= sustainLevel)
            {
                phase = Phase::Sustain;
                envelopeCounter = 0u;
                setRate();
            }
            uint32_t cycles = rateCycles;
            if (exponentialIncrease && envelope > 0x6000)
                cycles *= 4u;
            if (++envelopeCounter >= cycles)
            {
                const int32_t step = exponentialDecrease ? (rateStep * envelope) >> 15 : rateStep;
                envelopeCounter = 0u;
                envelope = std::clamp(envelope + step, 0, 0x7FFF);
                if (phase == Phase::Attack && envelope >= 0x7FFF)
                {
                    phase = Phase::Decay;
                    envelopeCounter = 0u;
                    setRate();
                }
                else if (phase == Phase::Decay && envelope <= sustainLevel)
                {
                    phase = Phase::Sustain;
                    envelopeCounter = 0u;
                    setRate();
                }
                else if (phase == Phase::Release && envelope == 0)
                {
                    phase = Phase::Off;
                }
            }

            if (dryL)
                dryL[frame] += (value * volumeLeft) >> 15;
            if (dryR)
                dryR[frame] += (value * volumeRight) >> 15;
            if (wetL)
                wetL[frame] += (value * volumeLeft) >> 15;
            if (wetR)
                wetR[frame] += (value * volumeRight) >> 15;
        }

        voice.volumeLeft = volumeLeft;
        voice.volumeRight = volumeRight;
        voice.volumeLeftCounter = volumeLeftCounter;
        voice.volumeRightCounter = volumeRightCounter;
        voice.pitchCounter = pitchCounter;
        voice.phase = phase;
        voice.envelope = envelope;
        voice.envelopeCounter = envelopeCounter;
        voice.sampleIndex = sampleIndex;
        voice.recent = {r0, r1, r2, r3};
        voice.previous = previous;
        voice.current = current;
        voice.interpolated = interpolated;
        voice.lastOutput = lastOutput;
        voice.lastOutputValid = lastOutputValid;
    }

    void IopSpu2::mixCoreVoices(uint32_t coreIndex, uint32_t frames, uint32_t stride)
    {
        const Core &core = m_cores[coreIndex];
        const uint32_t vmixL = core.regs[kRegVmixL / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixL / 2u + 1u]) << 16u);
        const uint32_t vmixR = core.regs[kRegVmixR / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixR / 2u + 1u]) << 16u);
        const uint32_t vmixEL = core.regs[kRegVmixElLo / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixElLo / 2u + 1u]) << 16u);
        const uint32_t vmixER = core.regs[kRegVmixErLo / 2u] | (static_cast<uint32_t>(core.regs[kRegVmixErLo / 2u + 1u]) << 16u);
        int32_t *const sums = m_voiceSums.data() + static_cast<size_t>(coreIndex) * 4u * stride;
        for (uint32_t i = 0; i < kVoicesPerCore; ++i)
        {
            const uint32_t bit = 1u << i;
            int32_t *const dryL = (vmixL & bit) ? sums : nullptr;
            int32_t *const dryR = (vmixR & bit) ? sums + stride : nullptr;
            int32_t *const wetL = (vmixEL & bit) ? sums + 2u * stride : nullptr;
            int32_t *const wetR = (vmixER & bit) ? sums + 3u * stride : nullptr;
            if (g_spu2GlitchLog)
                mixVoice<true>(coreIndex, i, frames, dryL, dryR, wetL, wetR);
            else
                mixVoice<false>(coreIndex, i, frames, dryL, dryR, wetL, wetR);
        }
    }

    // [legendia] The frames of a run: the voices first over all of them when voicesFirst allows it (else each core's
    // voices frame by frame right before that core's mix, the chip's order), then the core mix frame by frame. The
    // core's volumes and routing cannot change within a run and are read once.
    void IopSpu2::mixFrames(uint32_t frames, std::vector<int16_t> &out, bool presummed)
    {
        const size_t outBase = out.size();
        out.resize(outBase + static_cast<size_t>(frames) * 2u);
        int16_t *const dst = out.data() + outBase;
        const bool byVoice = presummed || voicesFirst(frames);
        if (g_spu2DeferLog)
        {
            if (byVoice)
                g_spu2ByVoiceFrames += frames;
            for (const Core &c : m_cores)
            {
                for (const Voice &v : c.voices)
                    g_spu2ActiveVoiceFrames += v.phase != Phase::Off ? frames : 0u;
                g_spu2FxFrames += (c.attr & kAttrEffectEnable) ? frames : 0u;
            }
            for (uint32_t c = 0; c < 2u; ++c)
                g_spu2Armed += ((m_cores[c].attr & kAttrIrqEnable) != 0u && (m_irqInfo & (4u << c)) == 0u) ? frames : 0u;
        }
        const uint32_t stride = presummed ? m_lazyStride : byVoice ? frames : 1u;
        if (!presummed)
            m_voiceSums.assign(static_cast<size_t>(stride) * 8u, 0);
        if (byVoice && !presummed)
        {
            mixCoreVoices(0u, frames, stride);
            mixCoreVoices(1u, frames, stride);
        }

        struct CoreRun
        {
            uint16_t mmix;
            uint16_t wetMask;
            int32_t bvolL, bvolR, avolL, avolR, evolL, evolR;
        };
        CoreRun runs[2];
        ReverbRun reverb[2];
        for (uint32_t c = 0; c < 2u; ++c)
        {
            const uint32_t volumes = kCoreVolumeStride * c;
            const uint16_t mmix = m_cores[c].regs[kRegMmix / 2u];
            // Wet path into the reverb: MMIX's odd bits (core 0 has no external input to route).
            runs[c] = {mmix, c == 0u ? static_cast<uint16_t>(mmix & 0x0FF0u) : mmix,
                       plainVolume(volumes + kRegBvolL), plainVolume(volumes + kRegBvolR),
                       plainVolume(volumes + kRegAvolL), plainVolume(volumes + kRegAvolR),
                       static_cast<int16_t>(m_globals[(volumes + kRegEvolL) / 2u]),
                       static_cast<int16_t>(m_globals[(volumes + kRegEvolR) / 2u])};
            setupReverb(m_cores[c], c, reverb[c]);
        }

        for (uint32_t frame = 0; frame < frames; ++frame, ++g_spu2Frame)
        {
            if (m_admaFrame == 0u)
            {
                pullAdmaBlock(0u);
                pullAdmaBlock(1u);
            }

            int32_t external[2] = {0, 0};
            int32_t result[2] = {0, 0};
            const uint32_t at = byVoice ? frame : 0u;
            for (uint32_t coreIndex = 0; coreIndex < 2u; ++coreIndex)
            {
                Core &core = m_cores[coreIndex];
                const CoreRun &run = runs[coreIndex];
                int32_t *const sums = m_voiceSums.data() + static_cast<size_t>(coreIndex) * 4u * stride;
                if (!byVoice)
                {
                    std::fill(sums, sums + 4, 0);
                    mixCoreVoices(coreIndex, 1u, 1u);
                }
                const int32_t dryL = sums[at];
                const int32_t dryR = sums[stride + at];
                const int32_t wetL = sums[2u * stride + at];
                const int32_t wetR = sums[3u * stride + at];

                tickVolumes(core, coreIndex);
                const uint16_t mmix = run.mmix;
                const int32_t inputL = (core.inputLeft[m_admaFrame] * run.bvolL) >> 15;
                const int32_t inputR = (core.inputRight[m_admaFrame] * run.bvolR) >> 15;
                const int32_t extL = (external[0] * run.avolL) >> 15;
                const int32_t extR = (external[1] * run.avolR) >> 15;

                int32_t left = 0;
                int32_t right = 0;
                if (mmix & 0x0800u)
                    left += clamp16(dryL);
                if (mmix & 0x0400u)
                    right += clamp16(dryR);
                if (mmix & 0x0080u)
                    left += inputL;
                if (mmix & 0x0040u)
                    right += inputR;
                if (mmix & 0x0008u)
                    left += extL;
                if (mmix & 0x0004u)
                    right += extR;

                {
                    const uint16_t wetMask = run.wetMask;
                    int32_t tl = 0;
                    int32_t tr = 0;
                    if (wetMask & 0x0020u)
                        tl += inputL;
                    if (wetMask & 0x0010u)
                        tr += inputR;
                    if (wetMask & 0x0200u)
                        tl += clamp16(wetL);
                    if (wetMask & 0x0100u)
                        tr += clamp16(wetR);
                    if (wetMask & 0x0002u)
                        tl += extL;
                    if (wetMask & 0x0001u)
                        tr += extR;
                    int32_t reverbL = 0;
                    int32_t reverbR = 0;
                    doReverb(core, coreIndex, reverb[coreIndex], tl, tr, reverbL, reverbR);
                    left += (reverbL * run.evolL) >> 15;
                    right += (reverbR * run.evolR) >> 15;
                }

                // Core 0's output feeds core 1's external input; core 1's output is the DAC.
                const int32_t masteredL = clamp16((clamp16(left) * core.masterLeft) >> 15);
                const int32_t masteredR = clamp16((clamp16(right) * core.masterRight) >> 15);
                external[0] = masteredL;
                external[1] = masteredR;
                result[0] = masteredL;
                result[1] = masteredR;
            }

            {
                // [legendia] debug: PS2X_SPU2_SPLIT=<prefix> writes the voices (dry, both cores) and the streamed
                // input (AutoDMA, both cores) as raw 48 kHz stereo int16 files <prefix>_voices.raw / _input.raw,
                // to tell which source a defect in the mix comes from.
                if (g_spu2Split)
                {
                    int16_t v[2] = {0, 0}, in[2] = {0, 0};
                    int32_t vl = 0, vr = 0;
                    for (uint32_t c = 0; c < 2u; ++c)
                        for (uint32_t i = 0; i < kVoicesPerCore; ++i)
                        {
                            const Voice &voice = m_cores[c].voices[i];
                            if (voice.phase == Phase::Off)
                                continue;
                            const int32_t s = voice.interpolated;
                            const int32_t value = (s * voice.envelope) >> 15;
                            vl += (value * voice.volumeLeft) >> 15;
                            vr += (value * voice.volumeRight) >> 15;
                        }
                    v[0] = static_cast<int16_t>(clamp16(vl));
                    v[1] = static_cast<int16_t>(clamp16(vr));
                    in[0] = static_cast<int16_t>(clamp16(m_cores[0].inputLeft[m_admaFrame] + m_cores[1].inputLeft[m_admaFrame]));
                    in[1] = static_cast<int16_t>(clamp16(m_cores[0].inputRight[m_admaFrame] + m_cores[1].inputRight[m_admaFrame]));
                    std::fwrite(v, sizeof(v), 1, g_spu2SplitVoices);
                    std::fwrite(in, sizeof(in), 1, g_spu2SplitInput);
                }
            }
            dst[frame * 2u] = static_cast<int16_t>(result[0]);
            dst[frame * 2u + 1u] = static_cast<int16_t>(result[1]);
            m_admaFrame = (m_admaFrame + 1u) % kAdmaBlockFrames;
            ++m_mixCycles;
        }
    }
}
