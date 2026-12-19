#pragma once

#include "cri_streams.h"
#include "service_context.h"
#include "sound_engine.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace ps2x::iop::sound
{
    // The sound side of the game's IOP, as C++ services in place of the game's three sound modules (LIBSD, KORGIVAG and
    // IXAUDIO): answers their RPC requests, loads instrument banks from the EE, and passes what is to be heard on to the
    // sound engine.
    class SoundServices
    {
    public:
        // `exact` (verification runs): the sound is never behind the game, so its checksum can be compared.
        SoundServices(ServiceContext context, SoundEngine::Output output, bool exact);

        void install(); // once: registers the RPC services
        void reset();   // the IOP was rebooted
        // Takes a module off the loader's hands. False: not a sound module.
        [[nodiscard]] bool loadModule(const std::string &path, std::span<const uint8_t> image);

    private:
        using Request = detail::IopRpcBridge::NativeRequest;

        // A synth request taken off the RPC buffer.
        struct SynthRequest
        {
            Request rpc;
            std::vector<uint32_t> words;
        };
        // A file on its way from the EE in pieces.
        struct Transfer
        {
            std::vector<uint8_t> data;
            std::function<size_t(std::span<const uint8_t>)> neededSize; // 0: not the expected file
            std::function<void(bool valid)> done;
            uint64_t timePerByte = 0;
        };
        struct BankState
        {
            bool samples = false, programs = false;
        };
        // What a just sent command changes before the engine has come to it.
        struct Expected
        {
            uint64_t time = 0;
            uint32_t value = 0;
        };

        // Game sounds and music (the game's own module).
        void gameRequest(const Request &request);
        void startSystem();
        void loadSong(uint32_t arguments);
        [[nodiscard]] uint64_t commitCache(); // returns how long it took the PS2
        // Instruments and sequences (KORG's module).
        void synthRequest(const Request &request);
        void nextSynthRequest();
        void finishSynthRequest(uint32_t result);
        void finishSynthRequest();
        void connect();
        void loadSamples();
        void loadPrograms();
        void loadSequence();
        void startTransfer(std::function<size_t(std::span<const uint8_t>)> neededSize, uint64_t timePerByte, std::function<void(bool)> done);
        void continueTransfer();
        // Streams.
        void streamRequest(const Request &request);

        void every10ms();
        void everyFrame();
        [[nodiscard]] uint64_t now() const;
        void send(Command::Op op, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0, Bytes data = {});
        void synchronize();
        [[nodiscard]] bool isPending(const Expected &expected) const;
        [[nodiscard]] Bytes copyRam(uint32_t address, size_t size) const;
        void later(uint64_t delay, std::function<void()> event);
        void reply(const Request &request, uint32_t word);

        ServiceContext m_context;
        SoundEngine m_engine;
        CriStreams m_streams;
        bool m_exact = false;

        uint64_t m_timeBase = 0;     // the engine's time when the IOP started
        uint64_t m_lastCommand = 0;
        uint32_t m_boot = 0;         // events of an earlier boot are void
        std::shared_ptr<DriverData> m_driver;
        bool m_haveTables = false, m_havePresets = false;
        bool m_framesRunning = false;

        uint32_t m_songBuffer = 0, m_cache = 0;
        std::array<uint32_t, 8> m_cacheEntry{};
        bool m_cacheFilled = false;
        Expected m_songState;

        std::deque<SynthRequest> m_synthQueue;
        bool m_synthBusy = false;
        std::optional<Transfer> m_transfer;
        uint32_t m_eeClient = 0, m_pieceBuffer = 0;
        std::array<BankState, Synth::kBanks> m_banks{};
        std::set<uint32_t> m_sequences;
        std::array<Expected, 256> m_sequenceStates{};
    };
}
