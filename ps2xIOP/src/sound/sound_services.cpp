#include "sound_services.h"

#include "emulator/iop_emulator_const.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr uint32_t kGameService = 0x00020000u;
        constexpr uint32_t kSynthService = 0x90000300u;
        constexpr uint32_t kSynthListService = 0x90000301u;
        constexpr uint32_t kStreamService = 0x90000200u;
        constexpr uint32_t kEeFileService = 0x90000302u; // the EE's: hands out the file being loaded, piece by piece

        constexpr uint64_t kCyclesPerSample = kIopClockHz / kSampleRate;
        constexpr uint32_t kTickFrames = 480u;
        constexpr uint64_t kMillisecond = kIopClockHz / 1000u;

        constexpr uint32_t kPieceBytes = 0x8000u;
        constexpr uint32_t kSongBufferBytes = 0x18000u;
        constexpr uint32_t kCacheBytes = 0x42000u;
        constexpr size_t kFrameBytes = 64u + EffectSlots::kEntries * EffectSlots::kEntryBytes;

        // How long the PS2 driver worked on a file, per byte (measured): it copied everything byte by byte, and sent
        // samples on to sound memory. The game's loading times, and recordings made with them, are kept.
        constexpr uint64_t kCopyTime = 21u;
        constexpr uint64_t kSampleTime = 27u;
        constexpr uint64_t kCommitTime = 14u; // a bank that already is in IOP memory

        // The synth's answers.
        constexpr uint32_t kBadFile = static_cast<uint32_t>(-6), kBadBank = static_cast<uint32_t>(-7);
        constexpr uint32_t kSamplesLoaded = static_cast<uint32_t>(-10), kUnknownSequence = static_cast<uint32_t>(-16);

        uint32_t bigEndian(std::span<const uint8_t> data, size_t at, uint32_t bytes)
        {
            uint32_t value = 0u;
            for (uint32_t i = 0; i < bytes; ++i)
                value = (value << 8u) | (at + i < data.size() ? data[at + i] : 0u);
            return value;
        }

        std::vector<uint8_t> bytesOf(std::span<const uint32_t> words)
        {
            std::vector<uint8_t> bytes(words.size_bytes());
            std::memcpy(bytes.data(), words.data(), bytes.size());
            return bytes;
        }
    }

    SoundServices::SoundServices(ServiceContext context, SoundEngine::Output output, bool exact)
        : m_context(std::move(context)), m_engine(std::move(output)), m_streams(m_context, m_engine), m_exact(exact)
    {
    }

    void SoundServices::install()
    {
        detail::IopRpcBridge &rpc = m_context.rpc;
        rpc.addNativeServer(kGameService, 0x400u, [this](const Request &request) { gameRequest(request); });
        rpc.addNativeServer(kSynthService, 0x400u, [this](const Request &request) { synthRequest(request); });
        rpc.addNativeServer(kSynthListService, 0x400u, [this](const Request &request)
        {
            m_context.warn("[sound] synth command lists are not implemented");
            reply(request, 0u);
        });
        rpc.addNativeServer(kStreamService, 0x100u, [this](const Request &request) { streamRequest(request); });
    }

    // ---- Time --------------------------------------------------------------------------------------------------------

    uint64_t SoundServices::now() const
    {
        return m_timeBase + m_context.cycles() / kCyclesPerSample;
    }

    void SoundServices::later(uint64_t delay, std::function<void()> event)
    {
        m_context.schedule(delay, [this, boot = m_boot, event = std::move(event)]()
        {
            if (boot == m_boot)
                event();
        });
    }

    void SoundServices::reset()
    {
        ++m_boot;
        // The engine's time goes on; the IOP's clock starts over.
        m_timeBase = (std::max(m_engine.time(), m_lastCommand) + kTickFrames) / kTickFrames * kTickFrames;
        m_lastCommand = m_timeBase;
        m_engine.advanceTo(m_timeBase);
        Command command;
        command.time = m_timeBase;
        m_engine.send(std::move(command));

        m_streams.reset();
        m_driver = std::make_shared<DriverData>();
        m_haveTables = m_havePresets = m_framesRunning = false;
        m_songBuffer = m_cache = 0u;
        m_cacheEntry = {};
        m_cacheFilled = false;
        m_songState = {};
        m_synthQueue.clear();
        m_synthBusy = false;
        m_transfer.reset();
        m_eeClient = m_pieceBuffer = 0u;
        m_banks = {};
        m_sequences.clear();
        m_sequenceStates = {};
        later(kTickFrames * kCyclesPerSample, [this]() { every10ms(); });
    }

    void SoundServices::every10ms()
    {
        const uint64_t time = now() / kTickFrames * kTickFrames;
        m_streams.pull(time, kTickFrames);
        m_engine.advanceTo(time);
        if (m_exact)
            m_engine.waitUntilDone();
        const uint64_t next = (time + kTickFrames - m_timeBase) * kCyclesPerSample;
        later(next - m_context.cycles(), [this]() { every10ms(); });
    }

    void SoundServices::everyFrame()
    {
        m_streams.exchange();
        const uint64_t cycles = m_context.cycles();
        const uint64_t phase = (cycles + kVblankPeriodCycles - kVblankEndPhaseCycles) % kVblankPeriodCycles;
        later(kVblankPeriodCycles - phase, [this]() { everyFrame(); });
    }

    void SoundServices::send(Command::Op op, uint32_t a, uint32_t b, uint32_t c, uint32_t d, Bytes data)
    {
        Command command;
        command.time = now();
        command.op = op;
        command.a = a;
        command.b = b;
        command.c = c;
        command.d = d;
        command.data = std::move(data);
        m_lastCommand = command.time;
        m_engine.send(std::move(command));
    }

    void SoundServices::synchronize()
    {
        m_engine.advanceTo(now());
        m_engine.waitUntilDone();
    }

    bool SoundServices::isPending(const Expected &expected) const
    {
        return expected.time != 0u && expected.time + kBlockFrames > m_engine.renderedTo();
    }

    Bytes SoundServices::copyRam(uint32_t address, size_t size) const
    {
        auto data = std::make_shared<std::vector<uint8_t>>(size);
        (void)m_context.memory.readRam(detail::IopMemory::physicalAddress(address), data->data(), size);
        return data;
    }

    void SoundServices::reply(const Request &request, uint32_t word)
    {
        m_context.rpc.completeNative(request.token, bytesOf(std::span<const uint32_t>(&word, 1u)));
    }

    // ---- Modules -----------------------------------------------------------------------------------------------------

    bool SoundServices::loadModule(const std::string &path, std::span<const uint8_t> image)
    {
        std::string name = path.substr(path.find_last_of("/\\:") + 1u);
        name = name.substr(0u, name.find('.'));
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        const bool libsd = name == "LIBSD", korg = name == "KORGIVAG", game = name == "IXAUDIO";
        if (!libsd && !korg && !game)
            return false;
        if (libsd)
            m_havePresets = m_driver->presets.read(image);
        if (korg)
            m_haveTables = m_driver->tables.read(image);
        if ((libsd && !m_havePresets) || (korg && !m_haveTables))
            m_context.warn("[sound] " + path + " is not the version this program knows: no sound");
        if (korg && m_haveTables && m_havePresets)
        {
            Command command;
            command.time = now();
            command.op = Command::Op::Load;
            command.driver = m_driver;
            m_lastCommand = command.time;
            m_engine.send(std::move(command));
        }
        if (game && !m_framesRunning)
        {
            m_framesRunning = true;
            everyFrame();
        }
        return true;
    }

    // ---- Game sounds and music ---------------------------------------------------------------------------------------

    void SoundServices::startSystem()
    {
        if (m_songBuffer == 0u)
        {
            m_songBuffer = detail::IopMemory::physicalAddress(m_context.memory.allocate(kSongBufferBytes + kCacheBytes, 256u));
            m_cache = m_songBuffer + kSongBufferBytes;
        }
        send(Command::Op::Start);
    }

    void SoundServices::loadSong(uint32_t arguments)
    {
        constexpr uint32_t kMidiHeader = 14u, kMidiMagic = 0x4D546864u; // "MThd"
        const uint32_t address = detail::IopMemory::physicalAddress(m_context.memory.read32(arguments + 12u));
        const std::span<const uint8_t> ram = m_context.memory.ram();
        if (address >= ram.size())
            return;
        const std::span<const uint8_t> file = ram.subspan(address);
        if (bigEndian(file, 0u, 4u) != kMidiMagic)
            return;
        size_t size = kMidiHeader;
        for (uint32_t track = bigEndian(file, 10u, 2u); track > 0u && size < file.size(); --track)
            size += 8u + bigEndian(file, size + 4u, 4u);
        send(Command::Op::LoadSong, 0u, 0u, 0u, 0u, copyRam(address, std::min(size, file.size())));
        m_songState = {now(), 4u};
    }

    uint64_t SoundServices::commitCache()
    {
        const std::span<const uint8_t> ram = m_context.memory.ram();
        const auto file = [&](uint32_t pointer, size_t (*sizeOf)(std::span<const uint8_t>)) -> Bytes
        {
            const uint32_t address = detail::IopMemory::physicalAddress(pointer);
            if (address >= ram.size())
                return std::make_shared<std::vector<uint8_t>>();
            return copyRam(address, std::min(sizeOf(ram.subspan(address)), ram.size() - address));
        };
        const uint32_t bank = m_cacheEntry[0];
        if (bank >= m_banks.size())
            return 0u;
        const Bytes samples = file(m_cacheEntry[1], Bank::sampleFileSize), programs = file(m_cacheEntry[3], Bank::programFileSize);
        send(Command::Op::UnloadBank, bank);
        send(Command::Op::BankSamples, bank, m_cacheEntry[5], 0u, 0u, samples);
        send(Command::Op::BankPrograms, bank, 0u, 0u, 0u, programs);
        m_banks[bank] = {true, true};
        return (samples->size() + programs->size()) * kCommitTime;
    }

    void SoundServices::gameRequest(const Request &request)
    {
        constexpr uint64_t kStopTime = 5u * kMillisecond; // the PS2's player needed up to its next tick
        uint32_t result = 0u;
        switch (request.fno)
        {
        case 0x0001u: startSystem(); break;
        case 0x0002u: send(Command::Op::Shutdown); break;
        case 0x0003u: break;
        case 0x1022u:
        case 0x10FFu:
            send(Command::Op::Settings, 0u, 0u, 0u, 0u, copyRam(request.send, 64u));
            result = 1u;
            break;
        case 0x2004u: result = m_songBuffer; break;
        case 0x2006u:
            loadSong(request.send);
            result = 1u;
            break;
        case 0x2009u:
        case 0x2013u: break;
        case 0x2011u:
            synchronize();
            if ((isPending(m_songState) ? m_songState.value : m_engine.songState()) == 4u)
            {
                send(Command::Op::PlaySong);
                m_songState = {now(), 1u};
            }
            break;
        case 0x2012u:
            send(Command::Op::StopSong);
            m_songState = {now() + kStopTime / kCyclesPerSample, 4u};
            later(kStopTime, [this, request]() { reply(request, 1u); });
            return;
        case 0x2015u:
            synchronize();
            result = isPending(m_songState) ? m_songState.value : m_engine.songState();
            break;
        case 0x5004u: result = m_cache; break;
        case 0x5009u: m_cacheFilled = false; break;
        case 0x5031u:
        {
            const uint32_t end = ((m_cacheEntry[2] + 0x3Fu) & ~0x3Fu) + m_cacheEntry[4] + 0x3Fu;
            if (m_cache != 0u && (end & ~0x3Fu) < kCacheBytes)
            {
                for (uint32_t i = 0; i < m_cacheEntry.size(); ++i)
                    m_cacheEntry[i] = m_context.memory.read32(request.send + i * 4u);
                m_cacheFilled = true;
                result = 1u;
            }
            break;
        }
        case 0x5006u:
            if (m_cacheFilled)
            {
                later(commitCache(), [this, request]() { reply(request, 1u); });
                return;
            }
            break;
        default:
            if ((request.fno & 0xFF00u) == 0xFF00u)
            {
                send(Command::Op::Frame, 0u, 0u, 0u, 0u, copyRam(request.send, kFrameBytes));
                break;
            }
            char text[64];
            std::snprintf(text, sizeof(text), "[sound] game request %#x is not implemented", request.fno);
            m_context.warn(text);
            break;
        }
        reply(request, result);
    }

    // ---- Instruments and sequences -----------------------------------------------------------------------------------

    void SoundServices::synthRequest(const Request &request)
    {
        SynthRequest item{request, std::vector<uint32_t>(std::max<size_t>(request.sendSize / 4u, 4u))};
        for (uint32_t i = 0; i < std::min<size_t>(item.words.size(), 0x100u); ++i)
            item.words[i] = i < request.sendSize / 4u ? m_context.memory.read32(request.send + i * 4u) : 0u;
        m_synthQueue.push_back(std::move(item));
        if (!m_synthBusy)
            nextSynthRequest();
    }

    void SoundServices::finishSynthRequest(uint32_t result)
    {
        m_synthQueue.front().words[0] = result;
        finishSynthRequest();
    }

    // The answer is the request itself, with the result in its first word.
    void SoundServices::finishSynthRequest()
    {
        const SynthRequest request = std::move(m_synthQueue.front());
        m_synthQueue.pop_front();
        m_synthBusy = false;
        m_context.rpc.completeNative(request.rpc.token, bytesOf(request.words));
        if (!m_synthQueue.empty() && !m_synthBusy)
            nextSynthRequest();
    }

    void SoundServices::nextSynthRequest()
    {
        m_synthBusy = true;
        const std::vector<uint32_t> &words = m_synthQueue.front().words;
        switch (m_synthQueue.front().rpc.fno)
        {
        case 0x00u: connect(); return;
        case 0x0Au: finishSynthRequest(0u); return; // sound hardware setup
        case 0x11u:
            if (words[0] < m_banks.size())
            {
                m_banks[words[0]] = {};
                send(Command::Op::UnloadBank, words[0]);
            }
            finishSynthRequest();
            return;
        case 0x2Au:
        {
            const bool known = m_sequences.erase(words[0]) != 0u;
            send(Command::Op::RemoveSequence, words[0]);
            finishSynthRequest(known ? 0u : kUnknownSequence);
            return;
        }
        case 0x2Bu:
        {
            const bool known = m_sequences.count(words[1]) != 0u;
            send(Command::Op::PlaySequence, words[0], words[1], words[2], words[3]);
            if (known)
                m_sequenceStates[words[2] & 0xFFu] = {now(), 1u};
            finishSynthRequest(known ? 0u : kUnknownSequence);
            return;
        }
        case 0x2Cu:
            send(Command::Op::StopSequence, words[1]);
            m_sequenceStates[words[1] & 0xFFu] = {now(), 0u};
            finishSynthRequest();
            return;
        case 0x36u: loadPrograms(); return;
        case 0x37u: loadSequence(); return;
        case 0x3Cu: loadSamples(); return;
        case 0x3Fu:
        {
            synchronize();
            const Expected &expected = m_sequenceStates[words[0] & 0xFFu];
            finishSynthRequest(isPending(expected) ? expected.value : m_engine.sequenceState(words[0]));
            return;
        }
        default:
        {
            char text[64];
            std::snprintf(text, sizeof(text), "[sound] synth request %#x is not implemented", m_synthQueue.front().rpc.fno);
            m_context.warn(text);
            finishSynthRequest();
            return;
        }
        }
    }

    // Waits for the EE's file service, which the game starts after asking for this.
    void SoundServices::connect()
    {
        constexpr uint64_t kRetryTime = 10u * kMillisecond;
        if (m_eeClient == 0u)
        {
            m_eeClient = detail::IopMemory::physicalAddress(m_context.memory.allocate(0x40u, 64u));
            m_pieceBuffer = detail::IopMemory::physicalAddress(m_context.memory.allocate(kPieceBytes, 64u));
        }
        const auto retry = [this, boot = m_boot](bool bound)
        {
            if (boot != m_boot)
                return;
            if (bound)
                finishSynthRequest(0u);
            else
                later(kRetryTime, [this]() { connect(); });
        };
        if (!m_context.rpc.bindEeServer(m_eeClient, kEeFileService, retry))
            retry(false);
    }

    void SoundServices::startTransfer(std::function<size_t(std::span<const uint8_t>)> neededSize, uint64_t timePerByte,
                                      std::function<void(bool)> done)
    {
        m_transfer = Transfer{{}, std::move(neededSize), std::move(done), timePerByte};
        continueTransfer();
    }

    void SoundServices::continueTransfer()
    {
        Transfer &transfer = *m_transfer;
        const size_t needed = transfer.neededSize(transfer.data);
        if (needed == 0u || needed <= transfer.data.size())
        {
            if (needed != 0u)
                transfer.data.resize(needed);
            transfer.done(needed != 0u);
            return;
        }
        const bool sent = m_context.rpc.callEeServer(m_eeClient, 0u, {kPieceBytes}, m_pieceBuffer, kPieceBytes, [this, boot = m_boot]()
        {
            if (boot != m_boot || !m_transfer)
                return;
            const std::span<const uint8_t> piece = m_context.memory.ram().subspan(m_pieceBuffer, kPieceBytes);
            const size_t before = m_transfer->data.size();
            m_transfer->data.insert(m_transfer->data.end(), piece.begin(), piece.end());
            const size_t wanted = std::min(m_transfer->neededSize(m_transfer->data), m_transfer->data.size());
            later((std::max(wanted, before) - before) * m_transfer->timePerByte, [this]() { continueTransfer(); });
        });
        if (!sent)
        {
            m_context.warn("[sound] a file was asked for before the game's file service was there");
            transfer.done(false);
        }
    }

    void SoundServices::loadSamples()
    {
        const uint32_t bank = m_synthQueue.front().words[0], address = m_synthQueue.front().words[1];
        if (bank >= m_banks.size())
            return finishSynthRequest(kBadBank);
        if (m_banks[bank].samples)
            return finishSynthRequest(kSamplesLoaded);
        startTransfer(Bank::sampleFileSize, kSampleTime, [this, bank, address](bool valid)
        {
            if (valid)
            {
                m_banks[bank].samples = true;
                send(Command::Op::BankSamples, bank, address, 0u, 0u, std::make_shared<std::vector<uint8_t>>(std::move(m_transfer->data)));
            }
            m_transfer.reset();
            finishSynthRequest(valid ? 0u : kBadFile);
        });
    }

    void SoundServices::loadPrograms()
    {
        const uint32_t bank = m_synthQueue.front().words[0];
        if (bank >= m_banks.size() || m_banks[bank].programs)
            return finishSynthRequest();
        startTransfer(Bank::programFileSize, kCopyTime, [this, bank](bool valid)
        {
            if (valid)
            {
                m_banks[bank].programs = true;
                send(Command::Op::BankPrograms, bank, 0u, 0u, 0u, std::make_shared<std::vector<uint8_t>>(std::move(m_transfer->data)));
            }
            m_transfer.reset();
            finishSynthRequest();
        });
    }

    void SoundServices::loadSequence()
    {
        constexpr size_t kHeaders = 14u + 8u; // a MIDI file with one track
        const uint32_t id = m_synthQueue.front().words[0];
        if (id == 0u || m_sequences.count(id) != 0u)
            return finishSynthRequest();
        const auto neededSize = [](std::span<const uint8_t> data) { return data.size() < kHeaders ? kHeaders : kHeaders + bigEndian(data, 18u, 4u); };
        startTransfer(neededSize, kCopyTime, [this, id](bool valid)
        {
            if (valid)
            {
                const std::vector<uint8_t> &file = m_transfer->data;
                m_sequences.insert(id);
                send(Command::Op::AddSequence, id, bigEndian(file, 12u, 2u), 0u, 0u,
                     std::make_shared<std::vector<uint8_t>>(file.begin() + kHeaders, file.end()));
            }
            m_transfer.reset();
            finishSynthRequest();
        });
    }

    // ---- Streams -----------------------------------------------------------------------------------------------------

    void SoundServices::streamRequest(const Request &request)
    {
        std::vector<uint32_t> words(std::min(request.sendSize, 0x100u) / 4u);
        for (uint32_t i = 0; i < words.size(); ++i)
            words[i] = m_context.memory.read32(request.send + i * 4u);
        m_streams.call(request.fno, words);
        m_context.rpc.completeNative(request.token, bytesOf(words));
    }
}
