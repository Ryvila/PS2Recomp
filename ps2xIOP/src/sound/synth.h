#pragma once

#include "voice_mixer.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace ps2x::iop::sound
{
    // The two voice groups ("cores" in the instrument data), each with its own reverb.
    struct SynthOutput
    {
        struct Group
        {
            Block dryLeft{}, dryRight{}, wetLeft{}, wetRight{};
        };
        std::array<Group, 2> groups;
    };

    // The game's instrument synthesizer: 24 banks, 8 ports of 16 MIDI channels, 2 x 24 voices and a player for short
    // sequences. It behaves as KORG's driver module does (how notes are stolen, released and linked, the curves, the
    // order of things within a 2 ms tick), written for a program that mixes its own voices.
    class Synth
    {
    public:
        static constexpr uint32_t kBanks = 24u;
        static constexpr uint32_t kPorts = 8u;
        static constexpr uint32_t kChannels = kPorts * 16u;
        static constexpr uint32_t kGroups = 2u;
        static constexpr uint32_t kVoices = 24u;

        Synth(const SynthTables &tables, const ReverbPresets &presets);

        void reset();

        // One 2 ms control tick, then the 2 ms of sound after it.
        void tick(uint64_t time); // in samples, for the log
        void render(SynthOutput &out);
        void renderReverb(uint32_t group, const Block &inLeft, const Block &inRight, Block &outLeft, Block &outRight);

        // Banks.
        void setBankSamples(uint32_t bank, std::span<const uint8_t> file, uint32_t address);
        void setBankPrograms(uint32_t bank, std::span<const uint8_t> file);
        void unloadBank(uint32_t bank);

        // Channels.
        void midi(uint32_t channel, uint8_t status, uint8_t data1, uint8_t data2);
        void control(uint32_t channel, uint8_t controller, uint8_t value) { midi(channel, 0xB0u, controller, value); }
        void resetChannel(uint32_t port, uint32_t channel);
        void setPriority(uint32_t channel, uint8_t priority) { m_channels[channel].priority = priority; }
        void allNotesOffPort(uint32_t port);
        void setPortVolume(uint32_t port, uint8_t volume);
        void setStereo(bool stereo);

        // Reverb of a group.
        void setReverbType(uint32_t group, int32_t type);
        void setReverbDepth(uint32_t group, uint8_t depth);

        // Sequences.
        void addSequence(uint32_t id, uint16_t division, std::vector<uint8_t> events);
        void removeSequence(uint32_t id);
        void playSequence(uint8_t channelBase, uint32_t id, uint32_t handle, uint32_t priority);
        void stopSequence(uint32_t handle);
        [[nodiscard]] uint8_t sequenceState(uint32_t handle) const;

        [[nodiscard]] uint32_t activeVoices() const;

    private:
        static constexpr uint8_t kPlaying = 1u, kReleasing = 2u, kPending = 8u;
        static constexpr uint32_t kFreeRank = 0xFFFFu;

        struct Channel
        {
            uint8_t port = 0;
            uint8_t program = 0;
            int32_t bend = 0; // in 1/256 semitones
            int8_t transpose = 0, fine = 0;
            uint8_t bendRange = 2, modulationRange = 2;
            uint8_t bankSelect = 0, bank = 0;
            uint8_t portamento = 0;
            uint8_t volume = 0x7F, expression = 0x7F;
            int8_t pan = 0;
            uint8_t reverbSend = 0;
            int32_t gain = 0x7FFF;
            int32_t lfoRate = 0, lfoDepth = 0;
            int32_t glideCountdown = 0;
            uint8_t lastKey = 0, glideFrom = 0;
            uint8_t rpnHigh = 0xFF, rpnLow = 0xFF, nrpnHigh = 0xFF, nrpnLow = 0xFF;
            uint8_t priority = 0;
            uint8_t fastRelease = 0x26;
            bool invert = false, releaseOneShots = false;
        };

        struct Voice;
        // A note as one voice plays it. Two-layer notes are two voices that know each other.
        struct Note
        {
            uint8_t channel = 0, key = 0, velocity = 0;
            std::shared_ptr<const Bank> bank;
            const Layer *layer = nullptr;
            const Program *program = nullptr;
            Voice *partner = nullptr;
            bool invert = false;
        };
        struct Voice
        {
            uint8_t group = 0, index = 0;
            uint8_t state = 0;
            uint32_t rank = kFreeRank;
            Note note, pending;
            const Sample *sample = nullptr;
            bool keyOn = false, keyOff = false;
            bool reverb = false;

            int32_t noteGain = 0;
            int32_t basePitch = 0, glide = 0, glideStep = 0;
            int16_t lfoPhase = 0, lfoValue = 0;
            int32_t lfoPitch = 0;
            int32_t envelopeLevel = 0, envelopeStart = 0, envelopePosition = 0, envelopeSegment = 0, envelopePitch = 0;
            int8_t pitchCountdown = 0;
            uint32_t pitch = 0;

            uint16_t adsr2 = 0;
            Envelope envelope;
            SampleReader reader;
            Glide left, right;
        };
        using Group = std::array<Voice, kVoices>;

        struct Sequence
        {
            uint16_t division = 0;
            std::vector<uint8_t> events;
        };
        struct SequencePlayer
        {
            bool playing = false;
            uint8_t channelBase = 0, status = 0;
            uint16_t channels = 0;
            uint32_t handle = 0;
            uint32_t rank = 0;
            std::shared_ptr<const Sequence> sequence;
            int32_t tempo = 500000, countdown = 0, remainder = 0, loopCount = 0;
            size_t position = 0, loopPosition = 0;
        };

        // Notes.
        void noteOn(uint32_t channel, uint8_t key, uint8_t velocity);
        void noteOff(uint32_t channel, uint8_t key);
        void allNotesOff(uint32_t channel);
        void stopExclusive(uint32_t channel, uint8_t exclusive);
        Voice *takeVoice(uint32_t group);
        void steal(Voice &voice);
        void release(Voice &voice);
        void releasePitchEnvelope(Voice &voice);
        void fastRelease(Voice &voice, uint16_t adsr2, uint8_t setting);
        void cancelPending(Voice &voice);
        void age(uint32_t group);
        void unage(uint32_t group, uint32_t rank);
        void finish(Voice &voice, uint8_t states);

        // Within a tick.
        void freeFinishedVoices();
        void startPendingVoices();
        void start(Voice &voice);
        void modulate(Voice &voice);
        void runLfo(Voice &voice);
        void runPitchEnvelope(Voice &voice);
        void runPortamento(Voice &voice);
        void updatePitch(Voice &voice);
        void runSequence(SequencePlayer &player);
        void sequenceEvent(SequencePlayer &player);

        // Channels.
        void dataEntry(Channel &channel, uint8_t value);
        void updateGain(uint32_t channel);
        void updatePan(uint32_t channel);
        void targetGains(const Voice &voice, int32_t &left, int32_t &right) const;
        void glideTo(Glide &glide, int32_t target, bool invert) const;

        const SynthTables &m_tables;
        const ReverbPresets &m_presets;
        std::array<std::shared_ptr<Bank>, kBanks> m_banks;
        std::array<Channel, kChannels> m_channels;
        std::array<uint8_t, kPorts> m_portVolume{};
        std::array<Group, kGroups> m_groups;
        std::map<uint32_t, std::shared_ptr<const Sequence>> m_sequences;
        std::array<SequencePlayer, 16> m_players;
        std::array<Reverb, kGroups> m_reverbs;
        std::array<int32_t, kGroups> m_reverbType{};
        std::array<uint8_t, kGroups> m_reverbDepth{}, m_reverbPan{};
        uint64_t m_time = 0;
        int16_t m_random = 0;
        bool m_stereo = true;
    };
}
