#include "effect_slots.h"

#include "synth.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr uint32_t kNoteChannels = 0x30u;     // a channel each
        constexpr uint32_t kSequenceChannels = 0x40u; // four channels each
        constexpr uint32_t kSequenceParts = 4u;
        constexpr uint32_t kPriority = 0x7Fu;
    }

    void EffectSlots::reset()
    {
        m_slots.fill({});
        m_freeCount = 0u;
        for (uint8_t voice = 1u; voice < kEntries; ++voice) // 0 is the spare one, for a sixteenth effect
            m_free[m_freeCount++] = voice;
    }

    EffectSlots::Effect EffectSlots::read(const uint8_t *entry)
    {
        const auto word = [entry](size_t offset) { uint32_t v; std::memcpy(&v, entry + offset, sizeof(v)); return v; };
        Effect effect;
        effect.id = word(0u) == 0xFFFFFFFFu ? 0u : word(0u);
        switch (word(8u))
        {
        case 1u:
        case 2u:
        case 3u:
        case 4u:
        case 10u: effect.action = Action::Start; break;
        case 5u:
        case 11u: effect.action = Action::Update; break;
        case 0x11u: effect.action = Action::Stop; break;
        default: break;
        }
        effect.sequence = word(16u);
        effect.bank = entry[21];
        effect.program = entry[22];
        effect.key = entry[23];
        effect.modulation = entry[25];
        effect.volume = entry[26];
        effect.pan = entry[27];
        std::memcpy(&effect.bend, entry + 30, sizeof(effect.bend));
        return effect;
    }

    void EffectSlots::stop(uint32_t voice)
    {
        m_synth.control(kNoteChannels + voice, 0x78u, 0x7Fu);
        m_synth.stopSequence(voice);
        for (uint32_t i = 0; i < kSequenceParts; ++i)
            m_synth.control(kSequenceChannels + voice * kSequenceParts + i, 0x78u, 0x7Fu);
    }

    void EffectSlots::update(const Effect &effect)
    {
        if (effect.sequence != kNoSequence)
        {
            for (uint32_t i = 0; i < kSequenceParts; ++i)
                m_synth.control(kSequenceChannels + effect.voice * kSequenceParts + i, 0x07u, effect.volume);
            return;
        }
        const uint32_t channel = kNoteChannels + effect.voice;
        m_synth.control(channel, 0x07u, effect.volume);
        m_synth.control(channel, 0x0Au, effect.pan);
        m_synth.midi(channel, 0xE0u, static_cast<uint8_t>(effect.bend & 0x7F), static_cast<uint8_t>((effect.bend >> 7) & 0x7F));
        m_synth.control(channel, 0x1Bu, 0u);
        m_synth.control(channel, 0x01u, effect.modulation);
    }

    void EffectSlots::start(const Effect &effect)
    {
        stop(effect.voice);
        update(effect);
        if (effect.sequence == kNoSequence)
        {
            const uint32_t channel = kNoteChannels + effect.voice;
            m_synth.control(channel, 0x00u, effect.bank);
            m_synth.midi(channel, 0xC0u, effect.program, 0u);
            m_synth.control(channel, 0x5Bu, 0x7Fu);
            m_synth.midi(channel, 0x90u, effect.key, 0x7Fu);
            return;
        }
        const uint32_t base = kSequenceChannels + effect.voice * kSequenceParts;
        m_synth.playSequence(static_cast<uint8_t>(base), effect.sequence, effect.voice, kPriority);
        for (uint32_t i = 0; i < kSequenceParts; ++i)
        {
            m_synth.midi(base + i, 0xE0u, 0x7Fu, 0x3Fu);
            m_synth.control(base + i, 0x07u, 0x7Fu);
            m_synth.control(base + i, 0x0Bu, 0x7Fu);
            m_synth.control(base + i, 0x00u, effect.bank);
        }
    }

    void EffectSlots::apply(std::span<const uint8_t> list)
    {
        if (list.size() < kEntries * kEntryBytes)
            return;
        std::array<Effect, kEntries> entries;
        for (uint32_t i = 0; i < kEntries; ++i)
            entries[i] = read(list.data() + i * kEntryBytes);

        // Effects that left the list give their channel back; what they play goes on by itself.
        for (Effect &slot : m_slots)
            if (slot.id != 0u && std::none_of(entries.begin(), entries.end(), [&](const Effect &e) { return e.id == slot.id; }))
            {
                slot.id = 0u;
                if (slot.voice != 0u)
                    m_free[m_freeCount++] = slot.voice;
            }
        for (Effect &entry : entries)
        {
            if (entry.id == 0u)
                continue;
            const auto same = std::find_if(m_slots.begin(), m_slots.end(), [&](const Effect &s) { return s.id == entry.id; });
            if (same != m_slots.end())
            {
                entry.voice = same->voice;
                *same = entry;
                continue;
            }
            const auto free = std::find_if(m_slots.rbegin(), m_slots.rend(), [](const Effect &s) { return s.id == 0u; });
            if (free == m_slots.rend())
                continue;
            entry.voice = 0u;
            if (m_freeCount != 0u)
            {
                entry.voice = m_free[0];
                std::copy(m_free.begin() + 1, m_free.begin() + m_freeCount, m_free.begin());
                --m_freeCount;
            }
            stop(entry.voice);
            *free = entry;
        }
        for (const Effect &slot : m_slots)
        {
            if (slot.id == 0u)
                continue;
            switch (slot.action)
            {
            case Action::Start: start(slot); break;
            case Action::Update: update(slot); break;
            case Action::Stop: stop(slot.voice); break;
            case Action::None: break;
            }
        }
    }
}
