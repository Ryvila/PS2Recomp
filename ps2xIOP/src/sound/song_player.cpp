#include "song_player.h"

#include "synth.h"

#include <algorithm>
#include <utility>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr uint32_t kPorts = 2u;
        constexpr uint32_t kDefaultDivision = 480u;

        uint32_t bigEndian(const std::vector<uint8_t> &data, size_t at, uint32_t bytes)
        {
            uint32_t value = 0u;
            for (uint32_t i = 0; i < bytes; ++i)
                value = (value << 8u) | (at + i < data.size() ? data[at + i] : 0u);
            return value;
        }
    }

    void SongPlayer::reset()
    {
        m_file.clear();
        m_trackCount = 0u;
        m_odd = false;
        m_state = State::Empty;
    }

    void SongPlayer::load(std::vector<uint8_t> file)
    {
        m_file = std::move(file);
        m_trackCount = std::min<uint32_t>(bigEndian(m_file, 10u, 2u), static_cast<uint32_t>(m_tracks.size()));
        m_division = bigEndian(m_file, 12u, 2u);
        m_ended = 0u;
        size_t chunk = 14u;
        for (uint32_t i = 0; i < m_trackCount; ++i)
        {
            m_tracks[i] = {};
            m_tracks[i].start = chunk + 9u; // behind the chunk's header and the first event's delay, which is 0
            chunk += 8u + bigEndian(m_file, chunk + 4u, 4u);
        }
        m_state = State::Stopped;
    }

    void SongPlayer::setUpChannels()
    {
        for (uint32_t port = 0; port < kPorts; ++port)
            m_synth.allNotesOffPort(port);
        for (uint32_t i = 0; i < kPorts * 16u; ++i)
        {
            m_synth.resetChannel(i / 16u, i % 16u);
            m_synth.setPriority(i, static_cast<uint8_t>(0x10u + (i / 16u) * 0x10u));
            m_synth.control(i, 0x5Bu, 0x7Fu);
            m_synth.control(i, 0x5Fu, 0x26u);
            constexpr std::pair<uint8_t, uint8_t> kParameters[] = {{0u, 2u}, {1u, 0x40u}, {2u, 0x40u}}; // bend range, tuning
            for (const auto &[parameter, value] : kParameters)
            {
                m_synth.control(i, 0x64u, parameter);
                m_synth.control(i, 0x65u, 0u);
                m_synth.control(i, 0x06u, value);
            }
            m_synth.control(i, 0x57u, 0x7Fu);
        }
    }

    void SongPlayer::play()
    {
        if (m_state != State::Stopped)
            return;
        setUpChannels();
        for (uint32_t i = 0; i < m_trackCount; ++i)
        {
            Track &track = m_tracks[i];
            track = {true, track.start, track.start, 0u, 0u, 0u, 0u};
        }
        if (m_division == 0u)
            m_division = kDefaultDivision;
        m_state = State::Playing;
    }

    void SongPlayer::stop()
    {
        for (Track &track : m_tracks)
            track.playing = false;
        m_state = State::Ending;
    }

    void SongPlayer::tick()
    {
        if (m_state == State::Ending)
        {
            for (uint32_t port = 0; port < kPorts; ++port)
                m_synth.allNotesOffPort(port);
            m_state = State::Stopped;
            return;
        }
        if (m_state != State::Playing)
            return;
        m_odd = !m_odd;
        for (uint32_t i = m_odd ? 1u : 0u; i < m_trackCount; i += 2u)
            runTrack(i);
    }

    void SongPlayer::runTrack(uint32_t index)
    {
        Track &track = m_tracks[index];
        track.time += track.step;
        while (track.playing && track.nextEvent <= track.time)
        {
            event(index);
            track.nextEvent += delta(track) * 1000u;
        }
        if (track.time < track.nextEvent)
        {
            track.nextEvent -= track.time;
            track.time = 0u;
        }
    }

    uint32_t SongPlayer::delta(Track &track)
    {
        uint32_t value = 0u;
        for (;;)
        {
            const uint8_t byte = next(track);
            value = (value << 7u) | (byte & 0x7Fu);
            if ((byte & 0x80u) == 0u)
                return value;
        }
    }

    void SongPlayer::event(uint32_t index)
    {
        Track &track = m_tracks[index];
        const uint8_t status = next(track);
        switch (status & 0xF0u)
        {
        case 0xA0u:
        case 0xB0u:
        case 0xE0u:
        {
            const uint8_t data1 = next(track), data2 = next(track);
            m_synth.midi(index, status & 0xF0u, data1, data2);
            break;
        }
        case 0xC0u:
        case 0xD0u:
            m_synth.midi(index, status & 0xF0u, next(track), 0u);
            break;
        case 0xF0u:
            if (status == 0xFFu)
                meta(track);
            break;
        default:
            m_synth.midi(index, 0x90u, status, next(track)); // a note: its key, then the velocity (0 = off)
            break;
        }
    }

    void SongPlayer::meta(Track &track)
    {
        constexpr uint32_t kLoop = 0x4C4F4F50u, kDo = 0x444Fu; // "LOOP", "DO"
        const uint8_t type = next(track);
        const uint8_t length = next(track);
        switch (type)
        {
        case 0x51u:
        {
            const uint32_t tempo = std::max(bigEndian(m_file, track.position, 3u), 1u);
            track.position += 3u;
            track.step = (60000000u / tempo * m_division * 5000u / 60000u) * 2u;
            break;
        }
        case 0x2Fu:
            endTrack(track);
            break;
        case 0x20u:
        case 0x21u:
            ++track.position;
            break;
        case 0x06u:
        {
            const uint32_t marker = length <= 4u ? bigEndian(m_file, track.position, length) : 0u;
            track.position += length;
            if (marker == kLoop)
                track.position = track.loopPosition;
            else if (marker == kDo)
                track.loopPosition = track.position;
            break;
        }
        case 0x01u:
            track.position += length;
            break;
        default:
            break;
        }
    }

    void SongPlayer::endTrack(Track &track)
    {
        track.playing = false;
        if (++m_ended == m_trackCount)
            m_state = State::Ending;
    }

    // A file that ends without an end marker.
    uint8_t SongPlayer::endOfFile(Track &track)
    {
        if (track.playing)
            endTrack(track);
        return 0u;
    }
}
