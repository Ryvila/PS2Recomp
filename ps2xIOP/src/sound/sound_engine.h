#pragma once

#include "effect_slots.h"
#include "song_player.h"
#include "sound_tables.h"
#include "synth.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace ps2x::iop::sound
{
    using Bytes = std::shared_ptr<const std::vector<uint8_t>>;

    // A piece of streamed sound (speech, film sound): interleaved 16-bit samples at the stream's own rate.
    struct StreamPiece
    {
        std::vector<int16_t> samples;
        uint32_t channels = 1;
        uint32_t rate = kSampleRate;
        uint32_t group = 1; // which output it goes through
        std::array<std::array<float, 2>, 2> gain{}; // [channel][left, right]
    };

    // The data of the PS2 driver modules the engine works with.
    struct DriverData
    {
        SynthTables tables;
        ReverbPresets presets;
    };

    struct Command
    {
        enum class Op : uint8_t
        {
            Reset,          // everything silent and forgotten
            Load,           // driver: the sound modules are there
            Start,          // the game opens the sound system
            Shutdown,       //                 ... closes it
            Settings,       // data: 16 words
            Frame,          // data: settings and the effect list
            LoadSong,       // data: MIDI file
            PlaySong,       //
            StopSong,       //
            UnloadBank,     // a = bank
            BankSamples,    // a = bank, b = address; data: file
            BankPrograms,   // a = bank; data: file
            AddSequence,    // a = id, b = division; data: events
            RemoveSequence, // a = id
            PlaySequence,   // a = first channel, b = id, c = handle, d = priority
            StopSequence,   // a = handle
            Stream,         // a = stream; piece
        };
        uint64_t time = 0;
        Op op = Op::Reset;
        uint32_t a = 0, b = 0, c = 0, d = 0;
        Bytes data;
        std::shared_ptr<const StreamPiece> piece;
        std::shared_ptr<const DriverData> driver;
    };

    // The whole sound of the game on a thread of its own. The game side sends small commands stamped with the game's
    // time (in samples); the thread works out the sound up to the time it has been told, 2 ms at a time, so what is
    // heard depends only on the commands and never on how the two threads happen to run.
    class SoundEngine
    {
    public:
        using Output = std::function<void(const int16_t *samples, size_t frames)>;

        explicit SoundEngine(Output output);
        ~SoundEngine();

        SoundEngine(const SoundEngine &) = delete;
        SoundEngine &operator=(const SoundEngine &) = delete;

        // Game side (one thread).
        void send(Command command);
        void advanceTo(uint64_t time); // everything before this time is settled
        void waitUntilDone();          // until the sound has reached the time of the last advanceTo
        [[nodiscard]] uint64_t time() const noexcept { return m_sentTime; }

        // After waitUntilDone, until the next advanceTo.
        [[nodiscard]] uint64_t renderedTo() const noexcept { return m_done.load(std::memory_order_acquire); }
        [[nodiscard]] uint32_t songState() const { return m_game ? m_game->song.state() : 0u; }
        [[nodiscard]] uint8_t sequenceState(uint32_t handle) const { return m_game ? m_game->synth.sequenceState(handle) : uint8_t{0}; }

    private:
        static constexpr uint32_t kQueueSize = 4096u;
        static constexpr uint32_t kOutputFrames = 480u;
        static constexpr uint32_t kSongTickFrames = kSampleRate / SongPlayer::kTicksPerSecond;
        static constexpr uint64_t kMaxLag = 4800u;
        static constexpr uint32_t kStreams = 16u;
        // A stream starts this long after its first piece, so a late piece does not leave a gap (one comes every 480 frames).
        // With 600 a stream is as far from the sound effects as with the PS2's driver, whose own distance varies by some
        // hundred frames (measured on the mixed sound).
        static constexpr uint32_t kStreamDelay = 600u;

        using Settings = std::array<uint32_t, 16>;
        struct Game
        {
            std::shared_ptr<const DriverData> driver;
            Synth synth{driver->tables, driver->presets};
            SongPlayer song{synth};
            EffectSlots effects{synth};
            Settings settings{};
            float masterGain = 0.0f;
            bool streamReverb = false;
            SynthOutput sum;

            explicit Game(std::shared_ptr<const DriverData> data) : driver(std::move(data)) {}
            void start();
            void defaults(uint8_t reverbSend);
            void apply(const uint8_t *data, bool force);
        };
        struct Stream
        {
            std::deque<std::shared_ptr<const StreamPiece>> pieces;
            size_t position = 0;   // in the first piece
            double fraction = 0.0; // between the last two samples taken
            std::array<float, 2> previous{}, current{};
            std::array<std::array<float, 2>, 2> gain{};
            uint64_t startAt = 0;
            bool running = false;
        };

        void run();
        void renderBlock();
        void execute(const Command &command);
        void mixStream(Stream &stream, std::array<std::array<Block, 2>, 2> &out);
        [[nodiscard]] static bool take(Stream &stream);

        Output m_output;
        std::unique_ptr<Game> m_game; // from Load on
        std::array<Stream, kStreams> m_streams;
        std::array<int16_t, kOutputFrames * 2u> m_block{};
        uint32_t m_blockFrames = 0;
        uint64_t m_position = 0, m_nextSongTick = 0;

        std::vector<Command> m_queue;
        alignas(64) std::atomic<uint32_t> m_head{0}; // written by the game side
        std::atomic<uint64_t> m_target{0};
        uint64_t m_sentTime = 0;
        alignas(64) std::atomic<uint32_t> m_tail{0}; // written by the sound thread
        std::atomic<uint64_t> m_done{0};
        std::atomic<bool> m_quit{false};
        std::thread m_thread;
    };
}
