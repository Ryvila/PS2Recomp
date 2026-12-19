#include "cri_streams.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr uint32_t kRecordBytes = 16u;
        constexpr uint32_t kFirstRecord = 16u;
        constexpr uint32_t kMasterFrames = kSampleRate;
    }

    template <typename T, size_t N>
    T *CriStreams::object(std::array<T, N> &objects, uint32_t handle)
    {
        return handle != 0u && handle <= N && objects[handle - 1u].used ? &objects[handle - 1u] : nullptr;
    }

    void CriStreams::reset()
    {
        m_mailboxes = {};
        m_buffers.fill({});
        m_links = {};
        m_streams = {};
        m_paused = false;
    }

    void CriStreams::Buffer::put(std::deque<Piece> &list, Piece piece) const
    {
        if (piece.size == 0u)
            return;
        if (joins && !list.empty() && list.back().address + list.back().size == piece.address)
            list.back().size += piece.size;
        else
            list.push_back(piece);
    }

    uint32_t CriStreams::Buffer::available() const
    {
        uint32_t size = 0u;
        for (const Piece &piece : filled)
            size += piece.size;
        return size / sizeof(int16_t);
    }

    // ---- Requests ----------------------------------------------------------------------------------------------------

    void CriStreams::call(uint32_t function, std::vector<uint32_t> &words)
    {
        words.resize(std::max<size_t>(words.size(), 8u));
        const auto create = [&words](auto &objects) -> decltype(&objects[0])
        {
            for (size_t i = 0; i < objects.size(); ++i)
                if (!objects[i].used)
                {
                    objects[i] = {};
                    objects[i].used = true;
                    words[0] = static_cast<uint32_t>(i + 1u);
                    return &objects[i];
                }
            words[0] = 0u;
            return nullptr;
        };
        switch (function)
        {
        case 2u: // open a mailbox: id, EE address, IOP address, size
        {
            const uint32_t id = words[0];
            if (id >= kMailboxes || words[3] < 64u || m_mailboxes[id].open)
            {
                words[0] = 0u;
                break;
            }
            m_mailboxes[id] = {true, true, words[1], detail::IopMemory::physicalAddress(words[2]), words[3], 0u};
            const std::vector<uint8_t> zero(words[3], 0u);
            (void)m_context.memory.writeRam(m_mailboxes[id].address, zero.data(), zero.size());
            words[0] = id + 1u;
            break;
        }
        case 3u:
            if (words[0] - 1u < kMailboxes)
                m_mailboxes[words[0] - 1u] = {};
            break;
        case 0x400u: // link a buffer with the EE's: buffer, which pieces go back, the EE's handle
        {
            const std::array<uint32_t, 4> arguments = {words[0], words[1], words[2], words[3]};
            if (Link *const link = create(m_links))
            {
                link->buffer = arguments[1];
                link->reportsEmpty = arguments[2] == 1u;
                link->eeHandle = arguments[3];
            }
            break;
        }
        case 0x401u:
            if (Link *const link = object(m_links, words[0]))
                *link = {};
            break;
        case 0x402u:
            if (Link *const link = object(m_links, words[0]))
                link->tag = static_cast<uint16_t>(words[1]);
            break;
        case 0x408u: // a stream: channels, output, buffers
        {
            const std::array<uint32_t, 4> arguments = {words[0], words[1], words[2], words[3]};
            if (Stream *const stream = create(m_streams))
            {
                stream->maxChannels = stream->channels = std::clamp(arguments[0], 1u, 2u);
                stream->buffers = {arguments[2], arguments[3]};
            }
            break;
        }
        case 0x409u:
            if (Stream *const stream = object(m_streams, words[0]))
                *stream = {};
            break;
        case 0x422u: // a buffer: mode, work area, size
        {
            const bool joins = words[0] == 1u;
            if (Buffer *const buffer = create(m_buffers))
                buffer->joins = joins;
            break;
        }
        case 0x423u:
            if (Buffer *const buffer = object(m_buffers, words[0]))
                *buffer = {};
            break;
        case 0x425u:
            if (Buffer *const buffer = object(m_buffers, words[0]))
            {
                buffer->filled.clear();
                buffer->empty.clear();
            }
            break;
        case 0x403u: // library start and end
        case 0x404u:
        case 0x40Au:
        case 0x40Bu:
        case 0x40Cu:
        case 0x40Du:
            break;
        default:
        {
            char text[64];
            std::snprintf(text, sizeof(text), "[sound] stream request %#x is not implemented", function);
            m_context.warn(text);
            words[0] = 0u;
            break;
        }
        }
    }

    // ---- Mailboxes ---------------------------------------------------------------------------------------------------

    void CriStreams::exchange()
    {
        for (Stream &stream : m_streams)
            if (stream.used && stream.flushing)
                for (uint32_t i = 0; i < stream.maxChannels; ++i)
                    if (Buffer *const buffer = object(m_buffers, stream.buffers[i]))
                    {
                        for (const Piece &piece : buffer->filled)
                            buffer->put(buffer->empty, piece);
                        buffer->filled.clear();
                    }
        for (uint32_t id = 0; id < kMailboxes; ++id)
        {
            Mailbox &box = m_mailboxes[id];
            if (!box.open)
                continue;
            const uint32_t numberAt = box.address + box.size - 4u;
            if (box.waiting)
            {
                const uint32_t number = m_context.memory.read32(numberAt);
                if (static_cast<int32_t>(number) <= static_cast<int32_t>(box.number))
                    continue; // the EE has not answered yet
                if (id == 0u)
                    receivePieces(box);
                else
                    receiveCommands(box);
                box.number = number;
            }
            if (id == 0u)
                sendPieces(box);
            else
                m_context.memory.write32(box.address, 0u);
            m_context.memory.write32(numberAt, ++box.number);
            std::vector<uint8_t> data(box.size);
            (void)m_context.memory.readRam(box.address, data.data(), data.size());
            m_context.rpc.sendEeData(box.eeAddress, std::move(data));
            box.waiting = true;
        }
    }

    void CriStreams::receivePieces(const Mailbox &box)
    {
        const uint32_t count = std::min(m_context.memory.read32(box.address), kMaxRecords);
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t record = box.address + kFirstRecord + i * kRecordBytes;
            const Link *const link = object(m_links, m_context.memory.read32(record + 4u));
            Buffer *const buffer = link ? object(m_buffers, link->buffer) : nullptr;
            if (buffer != nullptr)
                buffer->put(buffer->filled, {detail::IopMemory::physicalAddress(m_context.memory.read32(record + 8u)),
                                             m_context.memory.read32(record + 12u)});
        }
    }

    void CriStreams::sendPieces(const Mailbox &box)
    {
        const uint32_t capacity = std::min(kMaxRecords, (box.size - kFirstRecord - 4u) / kRecordBytes);
        uint32_t count = 0u;
        for (const Link &link : m_links)
        {
            Buffer *const buffer = link.used ? object(m_buffers, link.buffer) : nullptr;
            if (buffer == nullptr)
                continue;
            std::deque<Piece> &pieces = link.reportsEmpty ? buffer->empty : buffer->filled;
            for (; !pieces.empty() && count < capacity; pieces.pop_front(), ++count)
            {
                const uint32_t record = box.address + kFirstRecord + count * kRecordBytes;
                const uint32_t line = link.reportsEmpty ? 0u : 1u;
                m_context.memory.write32(record, (static_cast<uint32_t>(link.tag) << 16u) | (line << 8u));
                m_context.memory.write32(record + 4u, link.eeHandle);
                m_context.memory.write32(record + 8u, pieces.front().address);
                m_context.memory.write32(record + 12u, pieces.front().size);
            }
        }
        m_context.memory.write32(box.address, count);
    }

    void CriStreams::receiveCommands(const Mailbox &box)
    {
        const uint32_t count = std::min(m_context.memory.read32(box.address), (box.size - kFirstRecord) / kRecordBytes);
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t record = box.address + kFirstRecord + i * kRecordBytes;
            const uint32_t command = m_context.memory.read16(record);
            const uint32_t a = m_context.memory.read32(record + 8u), b = m_context.memory.read32(record + 12u);
            if (command == 11u)
                m_paused = (a & 0xFFu) != 0u;
            else if (Stream *const stream = object(m_streams, m_context.memory.read32(record + 4u)))
                streamCommand(*stream, command, a, b);
        }
    }

    void CriStreams::streamCommand(Stream &stream, uint32_t command, uint32_t a, uint32_t b)
    {
        switch (command)
        {
        case 0u: stream.playing = true; break;
        case 1u: stream.playing = false; break;
        case 2u: stream.playing = a == 1u; break;
        case 3u:
            if (!stream.playing)
                stream.channels = std::clamp(a, 1u, stream.maxChannels);
            break;
        case 4u: stream.rate = std::clamp(a, 1000u, 96000u); break;
        case 5u: stream.volume = std::clamp(static_cast<int32_t>(b), 0, 0xFF); break;
        case 8u: stream.flushing = (a & 0xFFu) == 1u; break;
        case 9u:
            if (a < stream.pan.size())
                stream.pan[a] = std::clamp(static_cast<int32_t>(b), -15, 15);
            break;
        case 10u: stream.group = a == 1u ? 0u : 1u; break;
        default: break;
        }
    }

    // ---- Sound -------------------------------------------------------------------------------------------------------

    float CriStreams::gain(int32_t volume, int32_t pan)
    {
        // A quarter circle: full at the stream's own side, about 3/4 in the middle.
        static constexpr std::array<uint8_t, 31> kPan = {255, 254, 253, 251, 249, 246, 242, 238, 232, 227, 220, 213, 206, 198, 189, 180,
                                                         170, 160, 149, 138, 127, 115, 103, 91, 78, 65, 53, 39, 26, 13, 0};
        return static_cast<float>(volume) / 255.0f * static_cast<float>(kPan[static_cast<size_t>(pan + 15)]) / 255.0f;
    }

    void CriStreams::takeSamples(Buffer &buffer, uint32_t count, int16_t *out, uint32_t stride)
    {
        const uint8_t *const ram = m_context.memory.ram().data();
        while (count != 0u && !buffer.filled.empty())
        {
            Piece &piece = buffer.filled.front();
            const uint32_t here = std::min<uint32_t>(count, piece.size / sizeof(int16_t));
            if (piece.address + here * sizeof(int16_t) <= detail::IopMemory::RamSize)
                for (uint32_t i = 0; i < here; ++i)
                    std::memcpy(out + i * stride, ram + piece.address + i * sizeof(int16_t), sizeof(int16_t));
            out += static_cast<size_t>(here) * stride;
            count -= here;
            uint32_t used = here * static_cast<uint32_t>(sizeof(int16_t));
            if (piece.size - used < sizeof(int16_t))
                used = piece.size;
            buffer.put(buffer.empty, {piece.address, used});
            piece.address += used;
            piece.size -= used;
            if (piece.size == 0u)
                buffer.filled.pop_front();
        }
    }

    void CriStreams::pull(uint64_t time, uint32_t frames)
    {
        if (m_paused)
            return;
        for (size_t index = 0; index < m_streams.size(); ++index)
        {
            Stream &stream = m_streams[index];
            if (!stream.used || !stream.playing)
                continue;
            std::array<Buffer *, 2> buffers{};
            uint32_t available = UINT32_MAX;
            for (uint32_t c = 0; c < stream.channels; ++c)
            {
                buffers[c] = object(m_buffers, stream.buffers[c]);
                available = std::min(available, buffers[c] ? buffers[c]->available() : 0u);
            }
            const uint64_t due = static_cast<uint64_t>(frames) * stream.rate + stream.remainder;
            uint32_t count = static_cast<uint32_t>(due / kMasterFrames);
            stream.remainder = static_cast<uint32_t>(due % kMasterFrames);
            if (available < count)
            {
                count = available;
                stream.remainder = 0u;
            }
            if (count == 0u)
                continue;
            auto piece = std::make_shared<StreamPiece>();
            piece->channels = stream.channels;
            piece->rate = stream.rate;
            piece->group = stream.group;
            piece->samples.resize(static_cast<size_t>(count) * stream.channels);
            for (uint32_t c = 0; c < stream.channels; ++c)
            {
                takeSamples(*buffers[c], count, piece->samples.data() + c, stream.channels);
                piece->gain[c] = {gain(stream.volume, stream.pan[c]), gain(stream.volume, -stream.pan[c])};
            }
            Command command;
            command.time = time;
            command.op = Command::Op::Stream;
            command.a = static_cast<uint32_t>(index);
            command.piece = std::move(piece);
            m_engine.send(std::move(command));
        }
    }
}
