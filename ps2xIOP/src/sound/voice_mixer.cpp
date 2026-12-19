#include "voice_mixer.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace ps2x::iop::sound
{
    // ---- Envelope ----------------------------------------------------------------------------------------------------

    void Envelope::enter(Phase phase)
    {
        m_phase = phase;
        m_counter = 0u;
        uint32_t rate = 0u;
        bool decrease = false, exponential = false;
        switch (phase)
        {
        case Phase::Attack:
            rate = (m_adsr1 >> 8u) & 0x7Fu;
            exponential = (m_adsr1 & 0x8000u) != 0u;
            break;
        case Phase::Decay:
            rate = ((m_adsr1 >> 4u) & 0x0Fu) << 2u;
            decrease = exponential = true;
            break;
        case Phase::Sustain:
            rate = (m_adsr2 >> 6u) & 0x7Fu;
            decrease = (m_adsr2 & 0x4000u) != 0u;
            exponential = (m_adsr2 & 0x8000u) != 0u;
            break;
        case Phase::Release:
            rate = (m_adsr2 & 0x1Fu) << 2u;
            decrease = true;
            exponential = (m_adsr2 & 0x20u) != 0u;
            break;
        case Phase::Off:
            break;
        }
        const int32_t shift = static_cast<int32_t>(rate >> 2u);
        const int32_t fraction = static_cast<int32_t>(rate & 3u);
        m_period = 1u << std::max(0, shift - 11);
        m_step = (decrease ? fraction - 8 : 7 - fraction) * (1 << std::max(0, 11 - shift));
        m_slowTop = exponential && !decrease;
        m_proportional = exponential && decrease;
    }

    void Envelope::start(uint16_t adsr1, uint16_t adsr2)
    {
        m_adsr1 = adsr1;
        m_adsr2 = adsr2;
        m_level = 0;
        enter(Phase::Attack);
    }

    void Envelope::release()
    {
        if (m_phase != Phase::Off)
            enter(Phase::Release);
    }

    void Envelope::setReleaseSettings(uint16_t adsr2)
    {
        m_adsr2 = adsr2;
        if (m_phase == Phase::Sustain || m_phase == Phase::Release)
        {
            const uint32_t counter = m_counter;
            enter(m_phase);
            m_counter = counter;
        }
    }

    uint32_t Envelope::render(float *gain, uint32_t frames)
    {
        const int32_t sustainLevel = static_cast<int32_t>(((m_adsr1 & 0x0Fu) + 1u) * 0x800u);
        for (uint32_t i = 0; i < frames; ++i)
        {
            if (m_phase == Phase::Off)
                return i;
            gain[i] = static_cast<float>(m_level) * (1.0f / 32768.0f);
            if (m_phase == Phase::Decay && m_level <= sustainLevel)
                enter(Phase::Sustain);
            const uint32_t period = m_slowTop && m_level > 0x6000 ? m_period * 4u : m_period;
            if (++m_counter < period)
                continue;
            m_counter = 0u;
            m_level = std::clamp(m_level + (m_proportional ? (m_step * m_level) >> 15 : m_step), 0, 0x7FFF);
            if (m_phase == Phase::Attack && m_level == 0x7FFF)
                enter(Phase::Decay);
            else if (m_phase == Phase::Decay && m_level <= sustainLevel)
                enter(Phase::Sustain);
            else if (m_phase == Phase::Release && m_level == 0)
                m_phase = Phase::Off;
        }
        return frames;
    }

    // ---- Glide -------------------------------------------------------------------------------------------------------

    void Glide::mix(const float *in, float *out, uint32_t frames)
    {
        uint32_t i = 0;
        if (moving())
        {
            const float direction = m_target > m_value ? m_step : -m_step;
            const float needed = m_step > 0.0f ? std::fabs(m_target - m_value) / m_step : 0.0f;
            const uint32_t count = needed >= static_cast<float>(frames) ? frames : static_cast<uint32_t>(needed);
            const float start = m_value;
            for (; i < count; ++i)
                out[i] += in[i] * (start + direction * static_cast<float>(i));
            m_value = count == frames ? start + direction * static_cast<float>(frames) : m_target;
        }
        const float value = m_value;
        if (value == 0.0f)
            return;
        for (; i < frames; ++i)
            out[i] += in[i] * value;
    }

    // ---- SampleReader ------------------------------------------------------------------------------------------------

    namespace
    {
        // The chip's interpolation curve, from Near's generator (after nocash's and Ryphecha's measurements): 256
        // phases of four taps, oldest sample first, each row summing to 0x7F80 / 0x8000.
        struct alignas(16) InterpolationTable
        {
            float taps[256][4];
            InterpolationTable()
            {
                constexpr double pi = 3.14159265358979323846;
                double curve[512];
                double sum = 0.0;
                for (uint32_t n = 0; n < 512u; ++n)
                {
                    const double k = 0.5 + n;
                    const double s = std::sin(pi * k * 2.048 / 1024.0);
                    const double t = (std::cos(pi * k * 2.000 / 1023.0) - 1.0) * 0.50;
                    const double u = (std::cos(pi * k * 4.000 / 1023.0) - 1.0) * 0.08;
                    curve[511u - n] = s * (t + u + 1.0) / k;
                    sum += curve[511u - n];
                }
                for (double &v : curve)
                    v *= 0x7F80 * 128 / sum;
                for (uint32_t phase = 0; phase < 256u; ++phase)
                {
                    const double row[4] = {curve[phase], curve[phase + 256u], curve[511u - phase], curve[255u - phase]};
                    const double excess = (row[0] + row[1] + row[2] + row[3] - 0x7F80) / 4.0;
                    for (uint32_t i = 0; i < 4u; ++i)
                        taps[255u - phase][i] = static_cast<float>((row[i] - excess) / 32768.0);
                }
            }
        };
        const InterpolationTable g_interpolation;
    }

    void SampleReader::start(std::shared_ptr<const Bank> bank, const Sample *sample)
    {
        m_bank = std::move(bank);
        m_sample = sample;
        m_position = 0u;
        m_fraction = 0u;
        m_passedEnd = false;
    }

    uint32_t SampleReader::render(uint32_t pitch, float *out, uint32_t frames)
    {
        if (m_sample == nullptr)
            return 0u;
        const Sample &sample = *m_sample;
        // After k samples have been taken the taps are samples k-4..k-1, which start at pcm[k] (four zeros lead).
        const int16_t *const pcm = sample.pcm.data();
        const uint32_t last = sample.loopLength != 0u ? sample.wrapAt + Sample::kLead - 1u : sample.length;
        uint32_t position = m_position, fraction = m_fraction, i = 0;
        for (; i < frames; ++i)
        {
            fraction += pitch;
            position += fraction >> 12u;
            fraction &= 0xFFFu;
            if (position > last)
            {
                if (sample.loopLength == 0u)
                    break;
                position -= sample.loopLength;
            }
            const __m128 taps = _mm_load_ps(g_interpolation.taps[fraction >> 4u]);
            const __m128i four = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pcm + position));
            const __m128 in = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(four, four), 16));
            __m128 sum = _mm_mul_ps(taps, in);
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
            out[i] = _mm_cvtss_f32(sum);
        }
        m_passedEnd = m_passedEnd || position > sample.length;
        m_position = position;
        m_fraction = fraction;
        return i;
    }

    // ---- Reverb ------------------------------------------------------------------------------------------------------

    namespace
    {
        // Every other tap of the chip's 39-tap half-band filter (the others are 0, the middle one 1/2).
        alignas(16) constexpr float kHalfBand[20] = {
            -1 / 32768.0f, 2 / 32768.0f, -10 / 32768.0f, 35 / 32768.0f, -103 / 32768.0f, 266 / 32768.0f, -616 / 32768.0f,
            1332 / 32768.0f, -2960 / 32768.0f, 10246 / 32768.0f, 10246 / 32768.0f, -2960 / 32768.0f, 1332 / 32768.0f,
            -616 / 32768.0f, 266 / 32768.0f, -103 / 32768.0f, 35 / 32768.0f, -10 / 32768.0f, 2 / 32768.0f, -1 / 32768.0f};

        inline float halfBand(const float *in)
        {
            __m128 sum = _mm_setzero_ps();
            for (uint32_t i = 0; i < 20u; i += 4u)
                sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(in + i), _mm_load_ps(kHalfBand + i)));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            return _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1)));
        }

        inline float clip(float value)
        {
            return std::clamp(value, -32768.0f, 32767.0f);
        }
    }

    void Reverb::configure(const ReverbPreset &preset, bool crossed)
    {
        constexpr uint32_t kWordsPerUnit = 4u;
        const auto gain = [&](size_t i) { return static_cast<float>(static_cast<int16_t>(preset.words[i])) / 32768.0f; };
        const auto offset = [&](size_t i) { return preset.words[i] * kWordsPerUnit; };
        const uint32_t size = std::max(preset.units, 8u) * kWordsPerUnit;
        m_memory.assign(size, 0.0f);
        m_base = 0u;
        m_silent = true;
        m_reflection = gain(2);
        m_combGain = {gain(3), gain(4), gain(5), gain(6)};
        m_wall = gain(7);
        m_pass1 = gain(8);
        m_pass2 = gain(9);
        for (uint32_t c = 0; c < 2u; ++c)
        {
            Channel &channel = m_channels[c];
            channel = {};
            const auto at = [&](uint32_t value) { return (value + size) % size; };
            const uint32_t sameOut = offset(10u + c), crossOut = offset(18u + c);
            const uint32_t pass1 = offset(26u + c), pass2 = offset(28u + c);
            channel.sameIn = at(offset(16u + c));
            channel.sameOut = at(sameOut);
            channel.samePrevious = at(sameOut - 1u);
            // Each side's second reflection comes from the other side (the chip's second core has the two swapped).
            channel.crossIn = at(offset(24u + (crossed ? c ^ 1u : c)));
            channel.crossOut = at(crossOut);
            channel.crossPrevious = at(crossOut - 1u);
            channel.comb = {at(offset(12u + c)), at(offset(14u + c)), at(offset(20u + c)), at(offset(22u + c))};
            channel.pass1In = at(pass1 - offset(0));
            channel.pass1Out = at(pass1);
            channel.pass2In = at(pass2 - offset(1));
            channel.pass2Out = at(pass2);
            channel.inGain = gain(30u + c);
        }
    }

    float Reverb::step(Channel &channel, float in)
    {
        float *const memory = m_memory.data();
        const uint32_t size = static_cast<uint32_t>(m_memory.size());
        const auto cell = [&](uint32_t offset) -> float &
        {
            const uint32_t at = m_base + offset;
            return memory[at >= size ? at - size : at];
        };
        in *= channel.inGain;
        const float samePrevious = cell(channel.samePrevious), crossPrevious = cell(channel.crossPrevious);
        const float same = m_reflection * (in + m_wall * cell(channel.sameIn) - samePrevious) + samePrevious;
        const float cross = m_reflection * (in + m_wall * cell(channel.crossIn) - crossPrevious) + crossPrevious;
        float out = 0.0f;
        for (uint32_t i = 0; i < 4u; ++i)
            out += m_combGain[i] * cell(channel.comb[i]);
        const float delayed1 = cell(channel.pass1In);
        const float pass1 = out - m_pass1 * delayed1;
        out = delayed1 + m_pass1 * pass1;
        const float delayed2 = cell(channel.pass2In);
        const float pass2 = out - m_pass2 * delayed2;
        out = delayed2 + m_pass2 * pass2;
        cell(channel.sameOut) = clip(same);
        cell(channel.crossOut) = clip(cross);
        cell(channel.pass1Out) = clip(pass1);
        cell(channel.pass2Out) = clip(pass2);
        return clip(out);
    }

    void Reverb::render(const Block &inLeft, const Block &inRight, Block &outLeft, Block &outRight, float gainLeft, float gainRight)
    {
        if (m_memory.empty())
            return;
        if (gainLeft == 0.0f && gainRight == 0.0f && m_gainLeft == 0.0f && m_gainRight == 0.0f)
        {
            // Not heard: nothing to work out. What was in the delay lines is forgotten.
            if (!m_silent)
            {
                std::fill(m_memory.begin(), m_memory.end(), 0.0f);
                for (Channel &channel : m_channels)
                {
                    channel.even.fill(0.0f);
                    channel.odd.fill(0.0f);
                    channel.wet.fill(0.0f);
                }
                m_silent = true;
            }
            return;
        }
        m_silent = false;
        Channel &left = m_channels[0], &right = m_channels[1];
        const auto scroll = [](Line &line) { std::copy(line.end() - kHistory, line.end(), line.begin()); };
        for (Channel *channel : {&left, &right})
        {
            const Block &in = channel == &left ? inLeft : inRight;
            scroll(channel->even);
            scroll(channel->odd);
            scroll(channel->wet);
            for (uint32_t k = 0; k < kHalf; ++k)
            {
                channel->even[kHistory + k] = clip(in[k * 2u]);
                channel->odd[kHistory + k] = clip(in[k * 2u + 1u]);
            }
        }
        // The left channel is worked out on even frames, the right one on odd frames.
        const uint32_t size = static_cast<uint32_t>(m_memory.size());
        for (uint32_t k = 0; k < kHalf; ++k)
        {
            const uint32_t at = kHistory + k;
            left.wet[at] = step(left, clip(halfBand(&left.odd[k]) + 0.5f * left.even[at - 10u]));
            right.wet[at] = step(right, clip(halfBand(&right.even[k + 1u]) + 0.5f * right.odd[at - 10u]));
            m_base = m_base + 1u == size ? 0u : m_base + 1u;
        }
        const float stepLeft = (gainLeft - m_gainLeft) / kBlockFrames, stepRight = (gainRight - m_gainRight) / kBlockFrames;
        for (uint32_t k = 0; k < kHalf; ++k)
        {
            const uint32_t at = kHistory + k;
            const float t = static_cast<float>(k * 2u);
            outLeft[k * 2u] += 2.0f * halfBand(&left.wet[k + 1u]) * (m_gainLeft + stepLeft * t);
            outLeft[k * 2u + 1u] += left.wet[at - 9u] * (m_gainLeft + stepLeft * (t + 1.0f));
            outRight[k * 2u] += right.wet[at - 10u] * (m_gainRight + stepRight * t);
            outRight[k * 2u + 1u] += 2.0f * halfBand(&right.wet[k + 1u]) * (m_gainRight + stepRight * (t + 1.0f));
        }
        m_gainLeft = gainLeft;
        m_gainRight = gainRight;
    }
}
