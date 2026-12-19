#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace ps2x::iop::sound
{
    class Synth;

    // The game's list of up to 16 running sound effects, sent every frame: each entry is one note or one sequence, with
    // its volume, pan and pitch. The entries are matched to synth channels by their id.
    class EffectSlots
    {
    public:
        static constexpr uint32_t kEntries = 16u;
        static constexpr uint32_t kEntryBytes = 32u;

        EffectSlots(Synth &synth) : m_synth(synth) { reset(); }
        void reset();
        void apply(std::span<const uint8_t> list); // kEntries * kEntryBytes

    private:
        static constexpr uint32_t kNoSequence = 0xFFFFFFFFu;
        enum class Action : uint8_t
        {
            None,
            Start,
            Update,
            Stop,
        };
        struct Effect
        {
            uint32_t id = 0; // 0 = free
            Action action = Action::None;
            uint32_t sequence = kNoSequence; // else a single note
            uint8_t bank = 0, program = 0, key = 0, modulation = 0, volume = 0, pan = 0;
            int16_t bend = 0;
            uint8_t voice = 0; // which of the effect channels it has
        };

        static Effect read(const uint8_t *entry);
        void stop(uint32_t voice);
        void start(const Effect &effect);
        void update(const Effect &effect);

        Synth &m_synth;
        std::array<Effect, 32> m_slots{};
        // Channels are handed out in the order they were given back.
        std::array<uint8_t, 16> m_free{};
        uint32_t m_freeCount = 0;
    };
}
