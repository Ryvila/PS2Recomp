#pragma once

#include "service_context.h"
#include "sound_engine.h"

#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace ps2x::iop::sound
{
    // The IOP end of CRI's streaming library (speech and film sound): the EE decodes the sound and hands over pieces of
    // it in IOP memory, this side uses them at the stream's pace and gives them back. Two mailboxes ("DTX") exchange
    // the lists of pieces and the stream commands with the EE once per video frame.
    class CriStreams
    {
    public:
        CriStreams(ServiceContext &context, SoundEngine &engine) : m_context(context), m_engine(engine) {}

        void reset();
        // A request of RPC service 0x90000200; results are written into the words.
        void call(uint32_t function, std::vector<uint32_t> &words);
        void exchange();                   // once per video frame
        void pull(uint64_t time, uint32_t frames); // takes the sound for the next frames

    private:
        static constexpr uint32_t kMailboxes = 2u; // 0: pieces, 1: stream commands
        static constexpr uint32_t kMaxRecords = 0x80u;

        struct Piece
        {
            uint32_t address = 0, size = 0;
        };
        // A sound channel's pieces: filled ones waiting to be heard, and used ones on their way back.
        struct Buffer
        {
            bool used = false;
            bool joins = false; // neighbouring pieces are handled as one
            std::deque<Piece> filled, empty;
            void put(std::deque<Piece> &list, Piece piece) const;
            [[nodiscard]] uint32_t available() const;
        };
        // Links a buffer here with the EE's buffer object.
        struct Link
        {
            bool used = false;
            uint16_t tag = 0;
            uint32_t buffer = 0;
            bool reportsEmpty = true;
            uint32_t eeHandle = 0;
        };
        struct Stream
        {
            bool used = false, playing = false, flushing = false;
            uint32_t maxChannels = 0, channels = 0;
            std::array<uint32_t, 2> buffers{};
            uint32_t rate = kSampleRate, remainder = 0;
            int32_t volume = 0xFF;
            std::array<int32_t, 2> pan{};
            uint32_t group = 1;
        };
        struct Mailbox
        {
            bool open = false, waiting = false;
            uint32_t eeAddress = 0, address = 0, size = 0;
            uint32_t number = 0;
        };

        void receivePieces(const Mailbox &box);
        void sendPieces(const Mailbox &box);
        void receiveCommands(const Mailbox &box);
        void streamCommand(Stream &stream, uint32_t command, uint32_t a, uint32_t b);
        void takeSamples(Buffer &buffer, uint32_t count, int16_t *out, uint32_t stride);
        [[nodiscard]] static float gain(int32_t volume, int32_t pan);
        template <typename T, size_t N>
        static T *object(std::array<T, N> &objects, uint32_t handle);

        ServiceContext &m_context;
        SoundEngine &m_engine;
        std::array<Mailbox, kMailboxes> m_mailboxes{};
        std::array<Buffer, 64> m_buffers;
        std::array<Link, 32> m_links{};
        std::array<Stream, 16> m_streams{};
        bool m_paused = false;
    };
}
