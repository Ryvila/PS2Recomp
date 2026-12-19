#include "sound_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr size_t kSettingsBytes = 64u;

        // Positions in the settings words.
        enum Setting : size_t
        {
            kStereo = 0,
            kMasterVolume = 1,
            kStreamReverb = 2,
            kReverbType0 = 4,
            kReverbDepth0 = 5,
            kReverbType1 = 6,
            kReverbDepth1 = 7,
            kPortVolume0 = 8,
        };

        inline float clip(float value)
        {
            return std::clamp(value, -32768.0f, 32767.0f);
        }
    }

    SoundEngine::SoundEngine(Output output) : m_output(std::move(output)), m_queue(kQueueSize)
    {
        m_thread = std::thread([this]() { run(); });
    }

    SoundEngine::~SoundEngine()
    {
        m_quit.store(true);
        m_target.store(UINT64_MAX);
        m_target.notify_all();
        m_thread.join();
    }

    // ---- Game side ---------------------------------------------------------------------------------------------------

    void SoundEngine::send(Command command)
    {
        const uint32_t head = m_head.load(std::memory_order_relaxed);
        for (uint32_t tail = m_tail.load(std::memory_order_acquire); head - tail >= kQueueSize; tail = m_tail.load(std::memory_order_acquire))
        {
            // Full: the thread has to reach these commands first, which it only does up to a settled time.
            m_target.store(std::max(m_target.load(std::memory_order_relaxed), command.time), std::memory_order_release);
            m_target.notify_one();
            m_tail.wait(tail, std::memory_order_acquire);
        }
        m_queue[head % kQueueSize] = std::move(command);
        m_head.store(head + 1u, std::memory_order_release);
    }

    void SoundEngine::advanceTo(uint64_t time)
    {
        m_sentTime = time;
        m_target.store(time, std::memory_order_release);
        m_target.notify_one();
        // A computer that cannot keep up must not let the sound fall ever further behind.
        for (uint64_t done = m_done.load(std::memory_order_acquire); done + kMaxLag < time; done = m_done.load(std::memory_order_acquire))
            m_done.wait(done, std::memory_order_acquire);
    }

    void SoundEngine::waitUntilDone()
    {
        for (uint64_t done = m_done.load(std::memory_order_acquire); done + kBlockFrames <= m_sentTime; done = m_done.load(std::memory_order_acquire))
            m_done.wait(done, std::memory_order_acquire);
    }

    // ---- Sound thread ------------------------------------------------------------------------------------------------

    void SoundEngine::run()
    {
#if defined(_WIN32)
        ::SetThreadDescription(::GetCurrentThread(), L"legendia sound");
        ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        for (;;)
        {
            const uint64_t target = m_target.load(std::memory_order_acquire);
            if (m_quit.load(std::memory_order_relaxed))
                return;
            if (m_position + kBlockFrames > target)
            {
                m_target.wait(target, std::memory_order_acquire);
                continue;
            }
            while (m_position + kBlockFrames <= target)
            {
                renderBlock();
                m_position += kBlockFrames;
            }
            m_done.store(m_position, std::memory_order_release);
            m_done.notify_one();
        }
    }

    void SoundEngine::renderBlock()
    {
        uint32_t tail = m_tail.load(std::memory_order_relaxed);
        const uint32_t head = m_head.load(std::memory_order_acquire);
        const uint32_t first = tail;
        for (; tail != head && m_queue[tail % kQueueSize].time <= m_position; ++tail)
        {
            Command &command = m_queue[tail % kQueueSize];
            execute(command);
            command.data.reset();
            command.piece.reset();
            command.driver.reset();
        }
        if (tail != first)
        {
            m_tail.store(tail, std::memory_order_release);
            m_tail.notify_one();
        }
        Block left{}, right{};
        float masterGain = 0.0f;
        if (m_game)
        {
            Game &game = *m_game;
            while (m_nextSongTick <= m_position)
            {
                game.song.tick();
                m_nextSongTick += kSongTickFrames;
            }
            game.synth.tick(m_position);
            game.synth.render(game.sum);

            // Streams join the voices of the group they play through; the first group plays into the second one.
            std::array<std::array<Block, 2>, 2> streams{};
            for (Stream &stream : m_streams)
                if (stream.running)
                    mixStream(stream, streams);
            for (uint32_t g = 0; g < Synth::kGroups; ++g)
            {
                SynthOutput::Group &sum = game.sum.groups[g];
                for (uint32_t i = 0; i < kBlockFrames; ++i)
                {
                    left[i] = clip(left[i]) + clip(sum.dryLeft[i]) + streams[g][0][i];
                    right[i] = clip(right[i]) + clip(sum.dryRight[i]) + streams[g][1][i];
                }
                if (g == 1u && game.streamReverb) // the driver only sends the right side
                    for (uint32_t i = 0; i < kBlockFrames; ++i)
                        sum.wetRight[i] += streams[g][1][i];
                game.synth.renderReverb(g, sum.wetLeft, sum.wetRight, left, right);
            }
            masterGain = game.masterGain;
        }
        for (uint32_t i = 0; i < kBlockFrames; ++i)
        {
            m_block[m_blockFrames * 2u] = static_cast<int16_t>(std::lrintf(clip(left[i]) * masterGain));
            m_block[m_blockFrames * 2u + 1u] = static_cast<int16_t>(std::lrintf(clip(right[i]) * masterGain));
            ++m_blockFrames;
        }
        if (m_blockFrames == kOutputFrames)
        {
            m_output(m_block.data(), m_blockFrames);
            m_blockFrames = 0u;
        }
    }

    bool SoundEngine::take(Stream &stream)
    {
        while (!stream.pieces.empty())
        {
            const StreamPiece &piece = *stream.pieces.front();
            if (stream.position * piece.channels < piece.samples.size())
            {
                const int16_t *const in = piece.samples.data() + stream.position * piece.channels;
                stream.previous = stream.current;
                stream.current = {static_cast<float>(in[0]), static_cast<float>(in[piece.channels - 1u])};
                ++stream.position;
                return true;
            }
            stream.pieces.pop_front();
            stream.position = 0u;
        }
        return false;
    }

    void SoundEngine::mixStream(Stream &stream, std::array<std::array<Block, 2>, 2> &out)
    {
        if (m_position < stream.startAt)
            return;
        if (stream.pieces.empty())
        {
            stream.running = false;
            return;
        }
        // Values of a piece that may be used up within this block.
        const std::shared_ptr<const StreamPiece> piece = stream.pieces.front();
        const double step = static_cast<double>(piece->rate) / kSampleRate;
        const uint32_t channels = piece->channels;
        std::array<Block, 2> &target = out[piece->group & 1u];
        std::array<std::array<float, 2>, 2> gain = stream.gain, change{};
        for (size_t c = 0; c < 2u; ++c)
            for (size_t side = 0; side < 2u; ++side)
                change[c][side] = (piece->gain[c][side] - gain[c][side]) / kBlockFrames;
        stream.gain = piece->gain;
        for (uint32_t i = 0; i < kBlockFrames; ++i)
        {
            for (stream.fraction += step; stream.fraction >= 1.0; stream.fraction -= 1.0)
                if (!take(stream))
                {
                    stream.running = false;
                    return;
                }
            const float t = static_cast<float>(stream.fraction);
            for (size_t c = 0; c < channels; ++c)
            {
                const float value = stream.previous[c] + (stream.current[c] - stream.previous[c]) * t;
                for (size_t side = 0; side < 2u; ++side)
                    target[side][i] += value * (gain[c][side] + change[c][side] * static_cast<float>(i));
            }
        }
    }

    void SoundEngine::Game::apply(const uint8_t *data, bool force)
    {
        Settings next;
        std::memcpy(next.data(), data, kSettingsBytes);
        const auto changed = [&](size_t i) { return force || next[i] != settings[i]; };
        if (changed(kStereo) && next[kStereo] < 2u)
            synth.setStereo(next[kStereo] != 0u);
        for (uint32_t group = 0; group < Synth::kGroups; ++group)
        {
            if (changed(kReverbType0 + group * 2u))
                synth.setReverbType(group, static_cast<int32_t>(next[kReverbType0 + group * 2u]));
            synth.setReverbDepth(group, static_cast<uint8_t>(next[kReverbDepth0 + group * 2u]));
        }
        for (uint32_t port = 0; port < Synth::kPorts; ++port)
            if (changed(kPortVolume0 + port))
                synth.setPortVolume(port, static_cast<uint8_t>(next[kPortVolume0 + port]));
        streamReverb = next[kStreamReverb] >= 0x40u;
        masterGain = static_cast<float>(std::min(next[kMasterVolume] & 0x1FFu, 0x7Fu) << 8u) / 32768.0f;
        settings = next;
    }

    void SoundEngine::Game::defaults(uint8_t reverbSend)
    {
        static constexpr Settings kDefaultSettings = {1u, 0u, 0u, 0u, 5u, 0u, 5u, 0u};
        for (uint32_t i = 0; i < Synth::kChannels; ++i)
            synth.control(i, 0x5Bu, reverbSend);
        apply(reinterpret_cast<const uint8_t *>(kDefaultSettings.data()), true);
    }

    void SoundEngine::Game::start()
    {
        for (uint32_t i = 0; i < Synth::kChannels; ++i)
        {
            const uint32_t port = i / 16u;
            synth.resetChannel(port, i % 16u);
            synth.setPriority(i, port < 4u ? 0u : 0x7Fu);
            if (port < 4u)
            {
                synth.control(i, 0x64u, 0u);
                synth.control(i, 0x65u, 0u);
                synth.control(i, 0x06u, port < 2u ? 2u : 0x20u); // pitch bend range
            }
        }
        effects.reset();
        song.reset();
        defaults(0x7Fu);
    }

    void SoundEngine::execute(const Command &command)
    {
        if (command.op == Command::Op::Reset)
        {
            m_game.reset();
            m_streams = {};
            return;
        }
        if (command.op == Command::Op::Load)
        {
            m_game = std::make_unique<Game>(command.driver);
            m_nextSongTick = m_position;
            return;
        }
        if (!m_game)
            return;
        Synth &synth = m_game->synth;
        switch (command.op)
        {
        case Command::Op::Reset:
        case Command::Op::Load: break;
        case Command::Op::Start: m_game->start(); break;
        case Command::Op::Shutdown: m_game->defaults(0u); break;
        case Command::Op::Settings: m_game->apply(command.data->data(), false); break;
        case Command::Op::Frame:
            m_game->apply(command.data->data(), false);
            m_game->effects.apply(std::span<const uint8_t>(*command.data).subspan(kSettingsBytes));
            break;
        case Command::Op::LoadSong: m_game->song.load(*command.data); break;
        case Command::Op::PlaySong: m_game->song.play(); break;
        case Command::Op::StopSong: m_game->song.stop(); break;
        case Command::Op::UnloadBank: synth.unloadBank(command.a); break;
        case Command::Op::BankSamples: synth.setBankSamples(command.a, *command.data, command.b); break;
        case Command::Op::BankPrograms: synth.setBankPrograms(command.a, *command.data); break;
        case Command::Op::AddSequence: synth.addSequence(command.a, static_cast<uint16_t>(command.b), *command.data); break;
        case Command::Op::RemoveSequence: synth.removeSequence(command.a); break;
        case Command::Op::PlaySequence: synth.playSequence(static_cast<uint8_t>(command.a), command.b, command.c, command.d); break;
        case Command::Op::StopSequence: synth.stopSequence(command.a); break;
        case Command::Op::Stream:
        {
            Stream &stream = m_streams[command.a % kStreams];
            if (!stream.running)
            {
                stream = {};
                stream.running = true;
                stream.startAt = command.time + kStreamDelay;
            }
            stream.pieces.push_back(command.piece);
            break;
        }
        }
    }
}
