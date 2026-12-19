#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ps2x::iop::sound
{
    class Synth;

    // Plays the game's background music: a MIDI file whose tracks each play their own channel (tracks 0-31 on the
    // synth's first two ports), with the markers DO and LOOP around the repeated part.
    class SongPlayer
    {
    public:
        static constexpr uint32_t kTicksPerSecond = 200u;

        explicit SongPlayer(Synth &synth) : m_synth(synth) {}

        void reset();
        void load(std::vector<uint8_t> file);
        void play();
        void stop();
        void tick(); // every 5 ms
        [[nodiscard]] uint32_t state() const noexcept { return static_cast<uint32_t>(m_state); }

    private:
        // The numbers are what the game sees when it asks.
        enum class State : uint32_t
        {
            Empty = 0,
            Playing = 1,
            Ending = 3,
            Stopped = 4,
        };
        struct Track
        {
            bool playing = false;
            size_t start = 0, position = 0, loopPosition = 0;
            uint32_t time = 0, nextEvent = 0; // 1/1000 MIDI ticks
            uint32_t step = 0;                // per tick of this track, i.e. 10 ms
        };

        void setUpChannels();
        void runTrack(uint32_t index);
        void event(uint32_t index);
        void meta(Track &track);
        uint8_t next(Track &track) { return track.position < m_file.size() ? m_file[track.position++] : endOfFile(track); }
        uint8_t endOfFile(Track &track);
        uint32_t delta(Track &track);
        void endTrack(Track &track);

        Synth &m_synth;
        std::vector<uint8_t> m_file;
        std::array<Track, 32> m_tracks{};
        uint32_t m_trackCount = 0, m_ended = 0;
        uint32_t m_division = 0;
        bool m_odd = false; // even and odd tracks take turns
        State m_state = State::Empty;
    };
}
