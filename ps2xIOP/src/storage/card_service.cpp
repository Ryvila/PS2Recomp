#include "card_service.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace ps2x::iop::storage
{
    namespace
    {
        constexpr uint32_t kCardService = 0x80000400u;
        constexpr uint32_t kRequestBytes = 0x440u;

        enum Function : uint32_t
        {
            kInformation = 0x01u,
            kOpenFile = 0x02u,
            kCloseFile = 0x03u,
            kSeekFile = 0x04u,
            kReadFile = 0x05u,
            kWriteFile = 0x06u,
            kFlushFile = 0x0Au,
            kEnterDirectory = 0x0Cu,
            kList = 0x0Du,
            kChangeEntry = 0x0Eu,
            kDelete = 0x0Fu,
            kFormat = 0x10u,
            kUnformat = 0x11u,
            kFreeEntries = 0x12u,
            kSetPriority = 0x14u,
            kStart = 0xFEu,
        };

        constexpr size_t kNameAt = 0x14u;
        constexpr uint32_t kPs2Card = 2u;

        // How long the PS2 took (measured with the game's own modules; IOP cycles): the game's saving and loading take the
        // time they did, and recordings stay in step.
        constexpr uint64_t kShortTime = 1'229u, kLookTime = 3'595'000u, kSearchTime = 20'000u, kCloseTime = 2'700u;
        constexpr uint64_t kReadTimePerByte = 13u;
        constexpr uint64_t kTimePerBlock = 480'000u; // erasing and writing one of the card's blocks

        constexpr uint32_t kListEntryBytes = 0x40u;

        std::vector<uint8_t> listEntry(const CardEntry &entry)
        {
            std::vector<uint8_t> bytes(kListEntryBytes, 0u);
            std::memcpy(bytes.data(), entry.created.data(), 8u);
            std::memcpy(bytes.data() + 8u, entry.modified.data(), 8u);
            std::memcpy(bytes.data() + 0x10u, &entry.size, 4u);
            std::memcpy(bytes.data() + 0x14u, &entry.mode, 2u);
            std::memcpy(bytes.data() + 0x18u, &entry.attributes, 4u);
            std::memcpy(bytes.data() + 0x20u, entry.name.data(), entry.name.size());
            return bytes;
        }

        CardEntry listEntry(const std::vector<uint8_t> &bytes)
        {
            CardEntry entry;
            std::memcpy(entry.created.data(), bytes.data(), 8u);
            std::memcpy(entry.modified.data(), bytes.data() + 8u, 8u);
            std::memcpy(&entry.size, bytes.data() + 0x10u, 4u);
            std::memcpy(&entry.mode, bytes.data() + 0x14u, 2u);
            std::memcpy(&entry.attributes, bytes.data() + 0x18u, 4u);
            std::memcpy(entry.name.data(), bytes.data() + 0x20u, entry.name.size());
            return entry;
        }
    }

    CardService::CardService(ServiceContext &context, const std::filesystem::path &file) : m_context(context), m_path(file)
    {
    }

    void CardService::install()
    {
        m_context.rpc.addNativeServer(kCardService, kRequestBytes, [this](const Request &r) { request(r); });
    }

    void CardService::reset()
    {
        ++m_boot;
        m_files.forget();
        m_card.save();
        m_nothing.forget();
    }

    CardFileSystem &CardService::slot(uint32_t port, uint32_t slot)
    {
        // Opened at the first request: a run that never asks for the card does not touch the file.
        if (!m_card.isOpen() && !m_path.empty())
        {
            if (!m_card.open(m_path))
                m_context.warn("[card] the first slot is empty");
            m_path.clear();
        }
        return port == 0u && slot == 0u ? m_files : m_nothing;
    }

    void CardService::answer(const Request &request, std::vector<uint8_t> reply, uint64_t time)
    {
        m_context.schedule(time, [this, boot = m_boot, token = request.token, reply = std::move(reply)]()
        {
            if (boot != m_boot)
                return;
            // The game must not be told that something is saved before it is. The file's thread has had the time the PS2's
            // card took; it nearly always is done long before.
            m_card.waitUntilWritten();
            m_context.rpc.completeNative(token, reply);
        });
    }

    int32_t CardService::information(const std::vector<uint32_t> &words)
    {
        CardFileSystem &files = slot(words[1], words[2]);
        const int32_t result = files.check();
        std::vector<uint32_t> record(0x30u, 0u);
        if (result != kNoCard)
        {
            record[0] = words[5] != 0u ? kPs2Card : 0u;
            record[1] = words[4] != 0u ? files.freeClusters() : 0u;
            record[0x24] = words[3] != 0u && files.formatted() ? 1u : 0u;
        }
        std::vector<uint8_t> bytes(record.size() * 4u);
        std::memcpy(bytes.data(), record.data(), bytes.size());
        m_context.rpc.sendEeData(words[7], std::move(bytes));
        return result;
    }

    void CardService::request(const Request &request)
    {
        std::vector<uint8_t> bytes(kRequestBytes + 1u, 0u);
        (void)m_context.memory.readRam(request.send, bytes.data(), std::min<size_t>(request.sendSize, kRequestBytes));
        std::vector<uint32_t> words(16u);
        std::memcpy(words.data(), bytes.data(), words.size() * 4u);
        const std::string name(reinterpret_cast<const char *>(bytes.data() + kNameAt));
        const auto send = [this](uint32_t address, std::vector<uint8_t> data) { m_context.rpc.sendEeData(address, std::move(data)); };

        int32_t result = 0;
        uint64_t time = kShortTime;
        switch (request.fno)
        {
        case kStart:
        {
            const uint32_t reply[3] = {0u, 0x210u, 0x226u}; // the versions of the game's two card modules
            std::vector<uint8_t> data(sizeof(reply));
            std::memcpy(data.data(), reply, sizeof(reply));
            answer(request, std::move(data), kShortTime);
            return;
        }
        case kInformation:
            result = information(words);
            if (result == kCardChanged || result == kNotFormatted)
                time = kLookTime;
            break;
        case kOpenFile:
            result = slot(words[0], words[1]).open(name, words[2]);
            time = kSearchTime;
            break;
        case kCloseFile:
            result = m_files.close(words[0]);
            time = kCloseTime;
            break;
        case kFlushFile:
            result = m_files.flush(words[0]);
            time = kCloseTime;
            break;
        case kSeekFile:
            result = m_files.seek(words[0], static_cast<int32_t>(words[4]), words[5]);
            break;
        case kReadFile:
        {
            std::vector<uint8_t> data;
            result = m_files.read(words[0], words[3], data);
            time = kShortTime + data.size() * kReadTimePerByte;
            if (!data.empty())
                send(words[6], std::move(data));
            // The PS2 sends the ends that do not fill a cache line apart, in a record the game's library copies from.
            send(words[7], std::vector<uint8_t>(0xC0u, 0u));
            break;
        }
        case kWriteFile:
        {
            // The first bytes, up to a cache line, come with the request; the rest is in the game's memory.
            const uint32_t first = std::min<uint32_t>(words[5], 0x40u), rest = words[3];
            std::vector<uint8_t> data(first + size_t{rest});
            std::memcpy(data.data(), bytes.data() + 0x20u, first);
            if (rest != 0u && !m_context.host.readGuest(words[6], data.data() + first, rest))
            {
                m_context.warn("[card] a write from outside the game's memory was refused");
                result = kDenied;
                break;
            }
            result = m_files.write(words[0], data.data(), static_cast<uint32_t>(data.size()));
            break;
        }
        case kEnterDirectory:
        {
            std::string current;
            result = slot(words[0], words[1]).enter(name, current);
            if (result == 0 && words[4] != 0u)
            {
                std::vector<uint8_t> data(0x400u, 0u);
                std::memcpy(data.data(), current.data(), std::min(current.size(), data.size() - 1u));
                send(words[4], std::move(data));
            }
            time = kSearchTime;
            break;
        }
        case kList:
        {
            std::vector<CardEntry> entries;
            result = slot(words[0], words[1]).list(name, words[2] != 0u, static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(words[3]), 0)),
                                                   entries);
            std::vector<uint8_t> data;
            data.reserve(entries.size() * kListEntryBytes);
            for (const CardEntry &entry : entries)
            {
                const std::vector<uint8_t> one = listEntry(entry);
                data.insert(data.end(), one.begin(), one.end());
            }
            send(words[4], std::move(data));
            time = kSearchTime;
            break;
        }
        case kChangeEntry:
        {
            std::vector<uint8_t> data(kListEntryBytes, 0u);
            if (m_context.host.readGuest(words[4], data.data(), data.size()))
                result = slot(words[0], words[1]).change(name, listEntry(data), words[2]);
            else
                result = kDenied;
            time = kSearchTime;
            break;
        }
        case kDelete:
            if (words[2] != 0u)
            {
                m_context.warn("[card] bringing back a deleted file is not implemented");
                result = kNoEntry;
                break;
            }
            result = slot(words[0], words[1]).remove(name);
            time = kSearchTime;
            break;
        case kFormat:
            result = slot(words[1], words[2]).format();
            break;
        case kUnformat:
            result = slot(words[1], words[2]).unformat();
            break;
        case kFreeEntries:
            result = slot(words[0], words[1]).freeEntries(name);
            time = kSearchTime;
            break;
        case kSetPriority:
            break;
        default:
        {
            char text[64];
            std::snprintf(text, sizeof(text), "[card] unknown request 0x%x", request.fno);
            m_context.warn(text);
            break;
        }
        }
        time += m_files.takeWrittenBlocks() * kTimePerBlock;
        m_card.save();
        std::vector<uint8_t> reply(4u);
        std::memcpy(reply.data(), &result, reply.size());
        answer(request, std::move(reply), time);
    }
}
