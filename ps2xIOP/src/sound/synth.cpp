#include "synth.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr float kGainScale = 2.0f / 32768.0f; // voice gains are 0..0x3FFF
        constexpr int64_t kPitchMax = 0x3FFF;
        constexpr uint16_t kReleaseMask = 0xFFC0u;
        constexpr uint8_t kQuickRelease = 0x26u;

        // PS2X_SPU_LOG=1: every note as a voice starts it, in the old sound model's format.
        const bool g_noteLog = std::getenv("PS2X_SPU_LOG") != nullptr;

        uint32_t variableLength(const std::vector<uint8_t> &data, size_t &position)
        {
            uint32_t value = 0u;
            while (position < data.size())
            {
                const uint8_t byte = data[position++];
                value = (value << 7u) | (byte & 0x7Fu);
                if ((byte & 0x80u) == 0u)
                    break;
            }
            return value;
        }
    }

    Synth::Synth(const SynthTables &tables, const ReverbPresets &presets) : m_tables(tables), m_presets(presets)
    {
        reset();
    }

    void Synth::reset()
    {
        for (auto &bank : m_banks)
            bank = std::make_shared<Bank>();
        for (uint32_t i = 0; i < kChannels; ++i)
        {
            m_channels[i] = {};
            m_channels[i].port = static_cast<uint8_t>(i / 16u);
        }
        m_portVolume.fill(0x7Fu);
        for (uint32_t g = 0; g < kGroups; ++g)
            for (uint32_t v = 0; v < kVoices; ++v)
            {
                Voice &voice = m_groups[g][v];
                voice = {};
                voice.group = static_cast<uint8_t>(g);
                voice.index = static_cast<uint8_t>(v);
            }
        m_sequences.clear();
        m_players = {};
        m_reverbs = {};
        m_reverbType.fill(-1);
        m_reverbDepth.fill(0u);
        m_reverbPan.fill(0x40u);
        m_random = 0;
        m_stereo = true;
    }

    uint32_t Synth::activeVoices() const
    {
        uint32_t count = 0u;
        for (const Group &group : m_groups)
            for (const Voice &voice : group)
                count += voice.envelope.off() ? 0u : 1u;
        return count;
    }

    // ---- Banks -------------------------------------------------------------------------------------------------------

    void Synth::setBankSamples(uint32_t bank, std::span<const uint8_t> file, uint32_t address)
    {
        if (bank < kBanks && !m_banks[bank]->hasSamples)
            (void)m_banks[bank]->loadSamples(file, address);
    }

    void Synth::setBankPrograms(uint32_t bank, std::span<const uint8_t> file)
    {
        if (bank < kBanks && !m_banks[bank]->hasPrograms)
            (void)m_banks[bank]->loadPrograms(file);
    }

    void Synth::unloadBank(uint32_t bank)
    {
        if (bank >= kBanks)
            return;
        const std::shared_ptr<Bank> old = std::exchange(m_banks[bank], std::make_shared<Bank>());
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if ((voice.state & kPending) != 0u && voice.pending.bank == old)
                    cancelPending(voice);
                if ((voice.state & kPlaying) != 0u && voice.note.bank == old)
                    steal(voice); // it fades quickly; the voice keeps the old samples alive until then
            }
    }

    // ---- Notes -------------------------------------------------------------------------------------------------------

    // A voice's rank decides who is stolen: the channel's priority, then whether the voice is already fading, then its
    // age in its group. New notes take the voice with the highest rank.
    void Synth::age(uint32_t group)
    {
        for (Voice &voice : m_groups[group])
            if (voice.state != 0u)
                ++voice.rank;
    }

    void Synth::unage(uint32_t group, uint32_t rank)
    {
        const int32_t gone = static_cast<int32_t>(rank & 0x7Fu);
        for (Voice &voice : m_groups[group])
            if (static_cast<int8_t>(voice.rank) > gone)
                --voice.rank;
    }

    void Synth::cancelPending(Voice &voice)
    {
        voice.state &= static_cast<uint8_t>(~kPending);
        unage(voice.group, voice.rank);
        voice.rank = kFreeRank;
        if (voice.pending.partner != nullptr)
            voice.pending.partner->pending.partner = nullptr;
        voice.pending = {};
    }

    void Synth::releasePitchEnvelope(Voice &voice)
    {
        const Program &program = *voice.note.program;
        if (!program.envelopeRelease)
            return;
        voice.envelopePosition = 0;
        voice.envelopeSegment = 4;
        voice.envelopeStart = program.releaseFromLevel ? m_tables.level[program.envelope[4].from] : voice.envelopeLevel;
    }

    void Synth::release(Voice &voice)
    {
        voice.state = kReleasing;
        voice.rank |= 0x80u;
        releasePitchEnvelope(voice);
        voice.keyOff = true;
    }

    void Synth::fastRelease(Voice &voice, uint16_t adsr2, uint8_t setting)
    {
        voice.adsr2 = static_cast<uint16_t>((adsr2 & kReleaseMask) | setting);
        voice.envelope.setReleaseSettings(voice.adsr2);
    }

    void Synth::steal(Voice &voice)
    {
        if (Voice *const partner = voice.note.partner)
        {
            partner->note.partner = nullptr;
            voice.note.partner = nullptr;
            steal(*partner);
        }
        if (voice.note.layer != nullptr)
            fastRelease(voice, voice.note.layer->adsr2, m_channels[voice.note.channel].fastRelease);
        voice.state = static_cast<uint8_t>((voice.state & ~kPlaying) | kReleasing);
        voice.rank |= 0x80u;
        voice.keyOff = true;
    }

    Synth::Voice *Synth::takeVoice(uint32_t group)
    {
        Group &voices = m_groups[group];
        for (Voice &voice : voices)
            if (voice.state == 0u)
                return &voice;
        Voice *highest = &voices[0];
        for (Voice &voice : voices)
            if (voice.rank >= highest->rank)
                highest = &voice;
        if ((highest->state & kPending) != 0u)
            cancelPending(*highest);
        steal(*highest);
        return highest;
    }

    void Synth::stopExclusive(uint32_t channel, uint8_t exclusive)
    {
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if ((voice.state & kPlaying) != 0u)
                {
                    if (voice.note.channel != channel || voice.note.layer->exclusiveGroup != exclusive)
                        continue;
                    release(voice);
                    fastRelease(voice, voice.note.layer->adsr2, kQuickRelease);
                }
                else if ((voice.state & kPending) != 0u && voice.pending.channel == channel &&
                         voice.pending.layer->exclusiveGroup == exclusive)
                    cancelPending(voice);
            }
    }

    void Synth::noteOn(uint32_t channelIndex, uint8_t key, uint8_t velocity)
    {
        const Channel &channel = m_channels[channelIndex];
        if (channel.bank >= kBanks)
            return;
        const std::shared_ptr<Bank> bank = m_banks[channel.bank];
        if (!bank->usable() || channel.program >= bank->programs.size())
            return;
        const Program &program = bank->programs[channel.program];
        const uint16_t splitIndex = program.split[key & 0x7Fu];
        if (splitIndex >= bank->splits.size())
            return;
        const std::array<Layer, 2> &split = bank->splits[splitIndex];
        if (split[0].sample == 0u && split[1].sample == 0u)
            return;
        for (const Layer &layer : split)
            if (layer.exclusiveGroup != 0u)
                stopExclusive(channelIndex, layer.exclusiveGroup);

        std::array<Voice *, 2> taken{};
        for (size_t i = 0; i < split.size(); ++i)
        {
            if (split[i].sample == 0u || split[i].sample >= bank->samples.size())
                continue;
            Voice *const voice = takeVoice(split[i].core);
            voice->rank = (static_cast<uint32_t>(channel.priority) << 8u) | 1u;
            voice->state |= kPending;
            voice->pending = {static_cast<uint8_t>(channelIndex), key, velocity, bank, &split[i], &program, nullptr, channel.invert};
            taken[i] = voice;
        }
        if (taken[0] == taken[1])
            taken[0] = nullptr; // the second layer had to take the first one's voice
        for (size_t i = 0; i < taken.size(); ++i)
            if (taken[i] != nullptr)
            {
                taken[i]->pending.partner = taken[i ^ 1u];
                age(taken[i]->group);
            }
    }

    void Synth::noteOff(uint32_t channelIndex, uint8_t key)
    {
        const auto mayRelease = [this](const Voice &voice)
        { return m_channels[voice.note.channel].releaseOneShots || !voice.note.layer->oneShot; };
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if (voice.state == kPlaying && voice.note.channel == channelIndex && voice.note.key == key)
                {
                    bool released = false;
                    Voice *const partner = voice.note.partner;
                    if (partner != nullptr && partner->state == kPlaying && mayRelease(*partner))
                    {
                        release(*partner);
                        released = true;
                    }
                    if (mayRelease(voice))
                    {
                        release(voice);
                        released = true;
                    }
                    if (released)
                        return;
                }
                if ((voice.state & kPending) != 0u && voice.pending.channel == channelIndex && voice.pending.key == key &&
                    !voice.pending.layer->oneShot)
                {
                    Voice *const partner = voice.pending.partner;
                    cancelPending(voice);
                    if (partner != nullptr && !partner->pending.layer->oneShot)
                        cancelPending(*partner);
                    return;
                }
            }
    }

    void Synth::allNotesOff(uint32_t channelIndex)
    {
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if (voice.state == 0u)
                    continue;
                if ((voice.state & kPending) != 0u && voice.pending.channel == channelIndex)
                {
                    cancelPending(voice);
                    continue;
                }
                if (voice.note.layer == nullptr || voice.note.channel != channelIndex)
                    continue;
                fastRelease(voice, voice.note.layer->adsr2, kQuickRelease);
                if ((voice.state & kPlaying) != 0u)
                {
                    voice.state = kReleasing;
                    voice.keyOff = true;
                }
            }
    }

    void Synth::allNotesOffPort(uint32_t port)
    {
        for (uint32_t i = 0; i < 16u; ++i)
            allNotesOff(port * 16u + i);
    }

    // ---- The 2 ms tick -----------------------------------------------------------------------------------------------

    void Synth::tick(uint64_t time)
    {
        m_time = time;
        freeFinishedVoices();
        startPendingVoices();
        for (Group &group : m_groups)
            for (Voice &voice : group)
                if (voice.state != 0u && voice.note.layer != nullptr)
                    modulate(voice);
        for (Channel &channel : m_channels)
            if (channel.glideCountdown > 0 && --channel.glideCountdown == 0)
                channel.glideFrom = channel.lastKey;
        m_random = static_cast<int16_t>(m_random * 5 + 1);
        for (SequencePlayer &player : m_players)
            if (player.playing)
                runSequence(player);
    }

    void Synth::finish(Voice &voice, uint8_t states)
    {
        if (voice.note.partner != nullptr)
            voice.note.partner->note.partner = nullptr;
        voice.note = {};
        voice.sample = nullptr;
        voice.envelope.stop();
        voice.reader.stop();
        voice.state &= static_cast<uint8_t>(~states);
        unage(voice.group, voice.rank);
        if (voice.state == 0u)
            voice.rank = kFreeRank;
    }

    void Synth::freeFinishedVoices()
    {
        constexpr int32_t kQuiet[kGroups] = {1, 0x101};
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if ((voice.state & (kPlaying | kReleasing)) == 0u)
                    continue;
                if (voice.note.layer != nullptr && voice.note.layer->oneShot && voice.reader.passedEnd())
                    finish(voice, kPlaying | kReleasing);
                else if ((voice.state & kReleasing) != 0u && voice.envelope.level() < kQuiet[voice.group])
                    finish(voice, kReleasing);
            }
    }

    void Synth::startPendingVoices()
    {
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                if (voice.state != kPending)
                    continue;
                // The two voices of a note start together, once both are free.
                if (Voice *const partner = voice.pending.partner)
                {
                    if (partner->state != kPending)
                        continue;
                    start(*partner);
                }
                start(voice);
            }
        for (Group &group : m_groups)
            for (Voice &voice : group)
            {
                // The game's driver drops a note whose voice was stolen in the tick before: the stop wins, and the voice
                // is silent until the note ends.
                if (voice.keyOff)
                    voice.envelope.release();
                else if (voice.keyOn)
                {
                    voice.envelope.start(voice.note.layer->adsr1, voice.adsr2);
                    voice.reader.start(voice.note.bank, voice.sample);
                }
                voice.keyOn = voice.keyOff = false;
            }
    }

    void Synth::start(Voice &voice)
    {
        voice.state = kPlaying;
        voice.note = std::exchange(voice.pending, {});
        voice.keyOn = true;
        const Note &note = voice.note;
        const Layer &layer = *note.layer;
        const Program &program = *note.program;
        Channel &channel = m_channels[note.channel];
        voice.sample = &note.bank->samples[layer.sample];
        const Sample &sample = *voice.sample;

        // Pitch in 1/256 semitones.
        int32_t semitones = layer.coarse;
        int32_t fine = layer.fine - sample.fine;
        if (layer.keyFollow)
        {
            semitones += note.key - sample.baseKey + program.transpose + channel.transpose;
            fine += program.fine + channel.fine;
        }
        voice.basePitch = semitones * 0x100 + fine * 4;
        const int32_t glideTime = m_tables.portamento[channel.portamento & 0x7Fu];
        channel.lastKey = note.key;
        channel.glideCountdown = 4;
        voice.glide = glideTime != 0 ? (channel.glideFrom - note.key) * 0x100 : 0;
        voice.glideStep = glideTime != 0 ? voice.glide * -12 / glideTime : 0;
        runPortamento(voice);

        if (program.lfoKeySync)
            voice.lfoPhase = static_cast<int16_t>(m_tables.lfoStart[program.lfoWave]);
        else if (note.partner != nullptr)
            voice.lfoPhase = 0;
        runLfo(voice);

        voice.envelopePosition = 0;
        voice.envelopeSegment = 0;
        voice.envelopeStart = m_tables.level[program.envelope[0].from];
        runPitchEnvelope(voice);
        updatePitch(voice);
        voice.pitchCountdown = 6;

        const auto volume = [this](uint8_t v) { return static_cast<int32_t>(m_tables.volume[v & 0x7Fu]); };
        voice.noteGain = ((volume(note.velocity) * volume(layer.volume)) >> 15) * volume(program.volume) >> 15;
        int32_t left = 0, right = 0;
        targetGains(voice, left, right);
        const float scale = note.invert ? -kGainScale : kGainScale;
        voice.left.set(static_cast<float>(left) * scale);
        voice.right.set(static_cast<float>(right) * scale);
        voice.reverb = (channel.reverbSend & 0x40u) != 0u;
        voice.adsr2 = layer.adsr2;

        if (g_noteLog && !voice.keyOff)
            std::fprintf(stderr, "[spu2] kon c%u v%u ssa=%05x pitch=%04x vol=%04x/%04x adsr=%04x/%04x t=%llu ch=%u key=%u\n", voice.group,
                         voice.index, sample.address / 2u, voice.pitch, static_cast<uint32_t>(left), static_cast<uint32_t>(right),
                         layer.adsr1, layer.adsr2, static_cast<unsigned long long>(m_time), note.channel, note.key);
    }

    // Pitch modulation runs every sixth tick of a voice (12 ms).
    void Synth::modulate(Voice &voice)
    {
        if (--voice.pitchCountdown > 0)
            return;
        runLfo(voice);
        runPitchEnvelope(voice);
        runPortamento(voice);
        updatePitch(voice);
        voice.pitchCountdown = 6;
    }

    void Synth::runPortamento(Voice &voice)
    {
        if (voice.glide == 0)
            return;
        const int32_t next = voice.glide + voice.glideStep;
        voice.glide = voice.glideStep == 0 || (next ^ voice.glide) < 0 ? 0 : next;
    }

    void Synth::runLfo(Voice &voice)
    {
        const Channel &channel = m_channels[voice.note.channel];
        const int32_t p = voice.lfoPhase;
        const int32_t size = p < 0 ? -p : p;
        // Sample and hold takes a new random value when the phase comes round.
        const bool next = p >= 0 && ((p + channel.lfoRate) & 0x8000) != 0;
        int32_t value = 0;
        switch (voice.note.program->lfoWave)
        {
        case 0: value = -p; break;
        case 1: value = p; break;
        case 2: value = p > 0 ? 0x7FFF : -0x7FFF; break;
        case 3: value = (size - 0x4000) * 2; break;
        case 4: value = ((0x7FFF - size) * p) >> 13; break;
        case 5: value = next ? m_random : voice.lfoValue; break;
        case 8: value = (-p >> 1) + 0x4000; break;
        case 9: value = (p >> 1) + 0x4000; break;
        case 10: value = p > 0 ? 0x7FFF : 0; break;
        case 11: value = size; break;
        case 12: value = (((0x7FFF - size) * p) >> 14) + 0x4000; break;
        case 13: value = next ? (m_random >> 1) + 0x4000 : voice.lfoValue; break;
        default: break;
        }
        voice.lfoValue = static_cast<int16_t>(value);
        voice.lfoPhase = static_cast<int16_t>(p + channel.lfoRate);
        voice.lfoPitch = (value * channel.lfoDepth) >> 15;
    }

    void Synth::runPitchEnvelope(Voice &voice)
    {
        constexpr int32_t kRelease = 4, kDone = 5;
        const Program &program = *voice.note.program;
        if (voice.envelopeSegment < kDone)
        {
            const Program::EnvelopePoint &segment = program.envelope[static_cast<size_t>(voice.envelopeSegment)];
            const int32_t target = m_tables.level[segment.to];
            voice.envelopeLevel = (((target - voice.envelopeStart) * voice.envelopePosition) >> 15) + voice.envelopeStart;
            const int32_t position = voice.envelopePosition + m_tables.envelopeRate[segment.rate];
            voice.envelopePosition = position;
            if ((position & 0x8000) != 0)
            {
                // A held note repeats segments 2 and 3; after the release the envelope stays at its end.
                voice.envelopePosition = 0;
                if (voice.envelopeSegment == kRelease)
                {
                    voice.envelopeSegment = kDone;
                    voice.envelopeStart = target;
                }
                else
                {
                    voice.envelopeSegment = voice.envelopeSegment == 3 ? 2 : voice.envelopeSegment + 1;
                    voice.envelopeStart = m_tables.level[program.envelope[static_cast<size_t>(voice.envelopeSegment)].from];
                }
            }
        }
        else
            voice.envelopeLevel = voice.envelopeStart;
        voice.envelopePitch = (voice.envelopeLevel * m_tables.envelopeDepth[program.envelopeDepth]) >> 15;
    }

    void Synth::updatePitch(Voice &voice)
    {
        const int32_t x = std::clamp(voice.basePitch + voice.glide + voice.lfoPitch + voice.envelopePitch +
                                         m_channels[voice.note.channel].bend + 0x8000,
                                     0, 0xFFFF);
        const int64_t ratio = (static_cast<int64_t>(m_tables.semitone[static_cast<size_t>(x >> 8)]) * voice.sample->rate) >> 15;
        const int64_t pitch = (ratio * m_tables.fine[static_cast<size_t>(x & 0xFE) / 2u]) >> 15;
        voice.pitch = static_cast<uint32_t>(std::clamp<int64_t>(pitch, 0, kPitchMax));
    }

    // ---- Channels ----------------------------------------------------------------------------------------------------

    void Synth::targetGains(const Voice &voice, int32_t &left, int32_t &right) const
    {
        constexpr int32_t kCentre = 0x40;
        const Channel &channel = m_channels[voice.note.channel];
        const int32_t pan = m_stereo ? std::clamp(voice.note.layer->pan + channel.pan + kCentre, 0, 0x7F) : kCentre;
        const int32_t gain = (voice.noteGain * channel.gain) >> 15;
        left = (gain * m_tables.pan[static_cast<size_t>(pan)]) >> 16;
        right = (gain * m_tables.pan[static_cast<size_t>(pan) + 128u]) >> 16;
    }

    // Volume changes glide, faster the further they go (the driver's table, in the sound chip's rate encoding).
    void Synth::glideTo(Glide &glide, int32_t target, bool invert) const
    {
        const float scale = invert ? -kGainScale : kGainScale;
        const int32_t now = static_cast<int32_t>(glide.value() / scale);
        if (now == target)
        {
            glide.set(static_cast<float>(target) * scale);
            return;
        }
        const size_t distance = static_cast<size_t>(std::clamp((now - target + 0x4000) >> 8, 0, 127));
        const uint32_t rate = m_tables.glideRate[m_tables.glideIndex[distance] & 31u];
        const int32_t shift = static_cast<int32_t>((rate >> 2u) & 0x1Fu);
        const bool falls = (rate & 0x2000u) != 0u;
        const float size = static_cast<float>((falls ? 8u : 7u) - (rate & 3u));
        const float perFrame = shift < 11 ? size * static_cast<float>(1 << (11 - shift)) : size / static_cast<float>(1 << (shift - 11));
        glide.moveTo(static_cast<float>(target) * scale, perFrame / 32768.0f);
    }

    void Synth::updatePan(uint32_t channelIndex)
    {
        for (Group &group : m_groups)
            for (Voice &voice : group)
                if (voice.note.layer != nullptr && voice.note.channel == channelIndex)
                {
                    int32_t left = 0, right = 0;
                    targetGains(voice, left, right);
                    glideTo(voice.left, left, voice.note.invert);
                    glideTo(voice.right, right, voice.note.invert);
                }
    }

    void Synth::updateGain(uint32_t channelIndex)
    {
        Channel &channel = m_channels[channelIndex];
        const auto volume = [this](uint8_t v) { return static_cast<int32_t>(m_tables.volume[v & 0x7Fu]); };
        channel.gain = ((volume(m_portVolume[channel.port]) * volume(channel.expression)) >> 15) * volume(channel.volume) >> 15;
        updatePan(channelIndex);
    }

    void Synth::setPortVolume(uint32_t port, uint8_t volume)
    {
        if (port >= kPorts)
            return;
        m_portVolume[port] = volume & 0x7Fu;
        for (uint32_t i = 0; i < 16u; ++i)
            updateGain(port * 16u + i);
    }

    void Synth::setStereo(bool stereo)
    {
        m_stereo = stereo;
        for (uint32_t i = 0; i < kChannels; ++i)
            updatePan(i);
    }

    // The driver refuses a port's first channel here.
    void Synth::resetChannel(uint32_t port, uint32_t channel)
    {
        if (port >= kPorts || channel == 0u || channel > 15u)
            return;
        Channel &c = m_channels[port * 16u + channel];
        c = {};
        c.port = static_cast<uint8_t>(port);
    }

    void Synth::midi(uint32_t channelIndex, uint8_t status, uint8_t data1, uint8_t data2)
    {
        if (channelIndex >= kChannels)
            return;
        Channel &channel = m_channels[channelIndex];
        switch (status & 0xF0u)
        {
        case 0x80u:
            noteOff(channelIndex, data1);
            return;
        case 0x90u:
            if (data2 != 0u)
                noteOn(channelIndex, data1, data2);
            else
                noteOff(channelIndex, data1);
            return;
        case 0xC0u:
            channel.program = data1;
            channel.bank = channel.bankSelect;
            return;
        case 0xE0u:
            channel.bend = (((data1 | (data2 << 7u)) - 0x2000) * channel.bendRange) >> 5;
            return;
        case 0xB0u:
            break;
        default:
            return;
        }
        const uint8_t value = data2;
        // A registered and an unregistered parameter number are never selected at the same time (bit 7 = not selected).
        const auto selectParameter = [value](uint8_t &set, uint8_t &other, uint8_t &offHigh, uint8_t &offLow)
        {
            set = value;
            other &= 0x7Fu;
            offHigh |= 0x80u;
            offLow |= 0x80u;
        };
        switch (data1)
        {
        case 0x00u: channel.bankSelect = value; break;
        case 0x01u: channel.lfoDepth = channel.modulationRange * 2 * value; break;
        case 0x05u: channel.portamento = value & 0x7Fu; break;
        case 0x06u: dataEntry(channel, value); break;
        case 0x07u:
            channel.volume = value;
            updateGain(channelIndex);
            break;
        case 0x0Au:
            channel.pan = static_cast<int8_t>(value - 0x40);
            updatePan(channelIndex);
            break;
        case 0x0Bu:
            channel.expression = value;
            updateGain(channelIndex);
            break;
        case 0x12u: channel.transpose = static_cast<int8_t>(value - 0x40); break;
        case 0x13u: channel.fine = static_cast<int8_t>(value - 0x40); break;
        case 0x1Bu: channel.lfoRate = value * value; break;
        case 0x57u: channel.releaseOneShots = value >= 0x40u; break;
        case 0x58u: channel.invert = value >= 0x40u; break;
        case 0x59u: channel.priority = value & 0x7Fu; break;
        case 0x5Bu: channel.reverbSend = value; break;
        case 0x5Fu: channel.fastRelease = value & 0x2Fu; break;
        case 0x62u: selectParameter(channel.nrpnLow, channel.nrpnHigh, channel.rpnHigh, channel.rpnLow); break;
        case 0x63u: selectParameter(channel.nrpnHigh, channel.nrpnLow, channel.rpnHigh, channel.rpnLow); break;
        case 0x64u: selectParameter(channel.rpnLow, channel.rpnHigh, channel.nrpnHigh, channel.nrpnLow); break;
        case 0x65u: selectParameter(channel.rpnHigh, channel.rpnLow, channel.nrpnHigh, channel.nrpnLow); break;
        case 0x78u: allNotesOff(channelIndex); break;
        case 0x79u:
        {
            const uint8_t port = channel.port;
            channel = {};
            channel.port = port;
            updateGain(channelIndex);
            break;
        }
        default: break;
        }
    }

    void Synth::dataEntry(Channel &channel, uint8_t value)
    {
        if ((channel.nrpnHigh & 0x80u) == 0u)
        {
            const uint32_t group = (channel.nrpnLow >> 4u) & 1u;
            if (channel.nrpnHigh == 2u)
                setReverbType(group, value);
            else if (channel.nrpnHigh == 3u)
            {
                if ((channel.nrpnLow & 0x0Fu) == 0u)
                    setReverbDepth(group, value);
                else if ((channel.nrpnLow & 0x0Fu) == 1u)
                    m_reverbPan[group] = value & 0x7Fu;
                // 2 and 3 set the delay and feedback of the echo types only, which the game does not use.
            }
        }
        if (channel.rpnHigh != 0u)
            return;
        switch (channel.rpnLow)
        {
        case 0u: channel.bendRange = std::min<uint8_t>(value, 24u); break;
        case 1u: channel.fine = static_cast<int8_t>(value - 0x40); break;
        case 2u: channel.transpose = static_cast<int8_t>(std::clamp(value - 0x40, -24, 24)); break;
        default: break;
        }
    }

    void Synth::setReverbType(uint32_t group, int32_t type)
    {
        type = std::clamp(type, 0, 9);
        if (group >= kGroups || m_reverbType[group] == type)
            return;
        m_reverbType[group] = type;
        // The second group's chip registers have the two crossed reflections swapped.
        m_reverbs[group].configure(m_presets.presets[static_cast<size_t>(type)], group == 0u);
    }

    void Synth::setReverbDepth(uint32_t group, uint8_t depth)
    {
        if (group < kGroups)
            m_reverbDepth[group] = depth & 0x7Fu;
    }

    // ---- Sequences ---------------------------------------------------------------------------------------------------

    void Synth::addSequence(uint32_t id, uint16_t division, std::vector<uint8_t> events)
    {
        if (id != 0u)
            m_sequences.try_emplace(id, std::make_shared<const Sequence>(Sequence{division, std::move(events)}));
    }

    void Synth::removeSequence(uint32_t id)
    {
        m_sequences.erase(id);
    }

    void Synth::playSequence(uint8_t channelBase, uint32_t id, uint32_t handle, uint32_t priority)
    {
        for (uint32_t i = 0; i < 16u; ++i)
        {
            midi(channelBase + i, 0xB0u, 0u, 0u);
            midi(channelBase + i, 0xC0u, 0u, 0u);
        }
        const auto found = m_sequences.find(id);
        if (found == m_sequences.end())
            return;
        SequencePlayer *free = nullptr;
        for (SequencePlayer &player : m_players)
            if (!player.playing)
            {
                free = &player;
                break;
            }
        if (free == nullptr)
        {
            // The oldest of the least important ones makes room.
            free = &*std::max_element(m_players.begin(), m_players.end(),
                                      [](const SequencePlayer &a, const SequencePlayer &b) { return a.rank < b.rank; });
            stopSequence(free->handle);
        }
        *free = {};
        free->playing = true;
        free->channelBase = channelBase;
        free->handle = handle;
        free->rank = priority << 8u;
        free->sequence = found->second;
        (void)variableLength(found->second->events, free->position); // the first event is played without its delay
        for (SequencePlayer &player : m_players)
            ++player.rank;
    }

    void Synth::stopSequence(uint32_t handle)
    {
        for (SequencePlayer &player : m_players)
            if (player.playing && player.handle == handle)
            {
                for (uint32_t i = 0; i < 16u; ++i)
                    if ((player.channels & (1u << i)) != 0u && player.channelBase + i < kChannels)
                        allNotesOff(player.channelBase + i);
                player.playing = false;
                return;
            }
    }

    uint8_t Synth::sequenceState(uint32_t handle) const
    {
        for (const SequencePlayer &player : m_players)
            if (player.playing && player.handle == handle)
                return 1u;
        return 0u;
    }

    void Synth::runSequence(SequencePlayer &player)
    {
        const std::shared_ptr<const Sequence> sequence = player.sequence;
        const int32_t time = 2000 * sequence->division + player.remainder;
        player.remainder = time % player.tempo;
        const int32_t elapsed = time / player.tempo;
        if (elapsed <= 0)
            return;
        player.countdown -= elapsed;
        while (player.countdown < 0)
        {
            sequenceEvent(player);
            if (player.position >= sequence->events.size())
            {
                player.playing = false;
                return;
            }
            player.countdown += static_cast<int32_t>(variableLength(sequence->events, player.position));
        }
    }

    void Synth::sequenceEvent(SequencePlayer &player)
    {
        const std::vector<uint8_t> &events = player.sequence->events;
        size_t &at = player.position;
        const auto next = [&]() -> uint8_t { return at < events.size() ? events[at++] : uint8_t{0}; };
        uint8_t status = next();
        if (status == 0xFFu)
        {
            const uint8_t type = next();
            const uint32_t length = variableLength(events, at);
            if (type == 0x51u && at + 3u <= events.size())
            {
                const int32_t tempo = (events[at] << 16) | (events[at + 1u] << 8) | events[at + 2u];
                player.tempo = std::max(tempo, 1);
                at += 3u;
            }
            else
                at += length;
            return;
        }
        if (status == 0xF0u || status == 0xF7u)
        {
            const uint32_t length = variableLength(events, at);
            at += length;
            return;
        }
        uint8_t data1 = 0u;
        if ((status & 0x80u) != 0u)
        {
            player.status = status;
            data1 = next();
        }
        else
        {
            data1 = status;
            status = player.status;
        }
        const uint8_t data2 = (status & 0xF0u) != 0xC0u ? next() : uint8_t{0};
        if ((status & 0xF0u) == 0xB0u)
        {
            if (data1 == 0x26u)
                player.loopCount = data2 & 0x7F;
            if (data1 == 99u && data2 < 2u)
            {
                if (data2 == 0u)
                    player.loopPosition = at;
                else if (player.loopCount == 0 || --player.loopCount > 0)
                    at = player.loopPosition;
                return;
            }
        }
        if ((status & 0xF0u) == 0x90u && data2 != 0u)
            player.channels |= static_cast<uint16_t>(1u << (status & 0x0Fu));
        midi(player.channelBase + (status & 0x0Fu), status, data1, data2);
    }

    // ---- Sound -------------------------------------------------------------------------------------------------------

    void Synth::render(SynthOutput &out)
    {
        alignas(16) Block samples, gain;
        for (uint32_t g = 0; g < kGroups; ++g)
        {
            SynthOutput::Group &sum = out.groups[g];
            sum.dryLeft.fill(0.0f);
            sum.dryRight.fill(0.0f);
            sum.wetLeft.fill(0.0f);
            sum.wetRight.fill(0.0f);
            for (Voice &voice : m_groups[g])
            {
                if (voice.envelope.off())
                    continue;
                uint32_t frames = voice.reader.render(voice.pitch, samples.data(), kBlockFrames);
                const bool ended = frames < kBlockFrames;
                frames = voice.envelope.render(gain.data(), frames);
                for (uint32_t i = 0; i < frames; ++i)
                    samples[i] *= gain[i];
                std::fill(samples.begin() + frames, samples.end(), 0.0f);
                if (voice.reverb)
                {
                    Glide left = voice.left, right = voice.right;
                    left.mix(samples.data(), sum.wetLeft.data(), kBlockFrames);
                    right.mix(samples.data(), sum.wetRight.data(), kBlockFrames);
                }
                voice.left.mix(samples.data(), sum.dryLeft.data(), kBlockFrames);
                voice.right.mix(samples.data(), sum.dryRight.data(), kBlockFrames);
                if (ended)
                    voice.envelope.stop();
            }
        }
    }

    void Synth::renderReverb(uint32_t group, const Block &inLeft, const Block &inRight, Block &outLeft, Block &outRight)
    {
        const int32_t depth = m_tables.volume[m_reverbDepth[group]];
        const uint32_t pan = m_reverbPan[group];
        const float left = static_cast<float>((depth * m_tables.pan[pan]) >> 15) / 32768.0f;
        const float right = static_cast<float>((depth * m_tables.pan[pan + 128u]) >> 15) / 32768.0f;
        m_reverbs[group].render(inLeft, inRight, outLeft, outRight, left, right);
    }
}
