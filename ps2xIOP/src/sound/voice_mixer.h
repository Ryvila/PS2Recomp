#pragma once

#include "sound_bank.h"
#include "sound_tables.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2x::iop::sound
{
    inline constexpr uint32_t kSampleRate = 48000u;
    inline constexpr uint32_t kBlockFrames = 96u; // 2 ms: the synth's control period
    using Block = std::array<float, kBlockFrames>;

    // The loudness curve of a note: attack, decay, sustain and release with the rates the instruments were made for
    // (the 16-bit ADSR settings of the PlayStation sound chips).
    class Envelope
    {
    public:
        enum class Phase : uint8_t
        {
            Off,
            Attack,
            Decay,
            Sustain,
            Release,
        };

        void start(uint16_t adsr1, uint16_t adsr2);
        void release();
        void setReleaseSettings(uint16_t adsr2);
        void stop() { m_phase = Phase::Off; m_level = 0; }
        [[nodiscard]] bool off() const noexcept { return m_phase == Phase::Off; }
        [[nodiscard]] int32_t level() const noexcept { return m_level; } // 0..0x7FFF
        // Writes the gain (0..1) of the next frames; returns how many of them sound.
        uint32_t render(float *gain, uint32_t frames);

    private:
        void enter(Phase phase);

        Phase m_phase = Phase::Off;
        uint16_t m_adsr1 = 0, m_adsr2 = 0;
        int32_t m_level = 0;
        uint32_t m_counter = 0;
        uint32_t m_period = 1; // frames per step
        int32_t m_step = 0;
        bool m_slowTop = false;      // exponential attack: a quarter of the speed near the top
        bool m_proportional = false; // exponential decay: the step shrinks with the level
    };

    // A gain that glides to its target at a given speed.
    class Glide
    {
    public:
        void set(float value) { m_value = m_target = value; m_step = 0.0f; }
        void moveTo(float target, float stepPerFrame) { m_target = target; m_step = stepPerFrame; }
        [[nodiscard]] float value() const noexcept { return m_value; }
        [[nodiscard]] bool moving() const noexcept { return m_value != m_target; }
        // Adds in * gain to out.
        void mix(const float *in, float *out, uint32_t frames);

    private:
        float m_value = 0.0f, m_target = 0.0f, m_step = 0.0f;
    };

    // Reads a sample at a pitch with the sound chip's 4-point interpolation (its "Gaussian" curve shapes the treble of
    // every instrument, so it is part of how the game sounds).
    class SampleReader
    {
    public:
        void start(std::shared_ptr<const Bank> bank, const Sample *sample);
        void stop() { m_bank.reset(); m_sample = nullptr; }
        // Returns how many frames were written before a one-shot sample ended.
        uint32_t render(uint32_t pitch, float *out, uint32_t frames);
        // The end marker has been passed (looped samples: at least once).
        [[nodiscard]] bool passedEnd() const noexcept { return m_passedEnd; }

    private:
        std::shared_ptr<const Bank> m_bank; // keeps the sample alive
        const Sample *m_sample = nullptr;
        uint32_t m_position = 0; // samples taken
        uint32_t m_fraction = 0; // 1/4096 sample
        bool m_passedEnd = false;
    };

    // The reverb of the sound chip with one of Sony's presets: two reflections, four combs and two all-passes at 24 kHz
    // in stereo, between half-band filters.
    class Reverb
    {
    public:
        void configure(const ReverbPreset &preset, bool crossed);
        // Adds the reverb of the input to the output; gains glide over the block.
        void render(const Block &inLeft, const Block &inRight, Block &outLeft, Block &outRight, float gainLeft, float gainRight);

    private:
        static constexpr uint32_t kHalf = kBlockFrames / 2u;
        static constexpr uint32_t kHistory = 20u;
        using Line = std::array<float, kHistory + kHalf>;
        struct Channel
        {
            // Offsets into the delay memory.
            uint32_t sameIn = 0, sameOut = 0, samePrevious = 0, crossIn = 0, crossOut = 0, crossPrevious = 0;
            std::array<uint32_t, 4> comb{};
            uint32_t pass1In = 0, pass1Out = 0, pass2In = 0, pass2Out = 0;
            float inGain = 0.0f;
            Line even{}, odd{}; // input by parity of the frame
            Line wet{};         // output at 24 kHz
        };
        float step(Channel &channel, float in);

        std::array<Channel, 2> m_channels;
        std::vector<float> m_memory;
        uint32_t m_base = 0;
        float m_reflection = 0.0f, m_wall = 0.0f, m_pass1 = 0.0f, m_pass2 = 0.0f;
        std::array<float, 4> m_combGain{};
        float m_gainLeft = 0.0f, m_gainRight = 0.0f;
        bool m_silent = true;
    };
}
