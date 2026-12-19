#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ps2x::iop::sound
{
    // A decoded instrument sample. The PCM starts with four zeros (the interpolation looks four samples back); a looped
    // sample holds its loop twice (the ADPCM decoder's state differs on the second pass, and repeats from there) and a
    // few samples of the next pass, so playback never has to look anywhere else.
    struct Sample
    {
        static constexpr uint32_t kLead = 4u;

        std::vector<int16_t> pcm;
        uint32_t length = 0;     // samples up to the end marker, first pass
        uint32_t wrapAt = 0;     // looped: where to jump back...
        uint32_t loopLength = 0; // ...by this much; 0 = one shot
        uint32_t address = 0;    // where the PS2 driver keeps it in sound memory (identifies it in logs)
        int32_t rate = 0;        // pitch at the base key, 0x1000 = 48 kHz
        int32_t baseKey = 0;
        int32_t fine = 0;

        // Decodes PS-ADPCM up to its end marker (or the end of the data).
        void decode(std::span<const uint8_t> adpcm);
    };

    struct Layer
    {
        uint16_t sample = 0; // 0 = none
        uint16_t adsr1 = 0, adsr2 = 0;
        uint8_t volume = 0;
        int8_t pan = 0;
        int8_t coarse = 0, fine = 0;
        bool keyFollow = false;
        uint8_t exclusiveGroup = 0;
        bool oneShot = false;
        uint8_t core = 0;
    };

    struct Program
    {
        static constexpr uint16_t kNoSplit = 0xFFFFu;

        struct EnvelopePoint
        {
            uint8_t from = 0, to = 0, rate = 0; // indexes into the level and rate tables
        };

        int8_t transpose = 0, fine = 0;
        uint8_t volume = 0;
        uint8_t lfoWave = 0;
        bool lfoKeySync = false;
        uint8_t envelopeDepth = 0;
        bool envelopeRelease = false;  // the pitch envelope has a release part...
        bool releaseFromLevel = false; // ...starting at its own level instead of the current one
        std::array<EnvelopePoint, 5> envelope{};
        std::array<uint16_t, 128> split{}; // by key
    };

    // One instrument bank: a sample file ("VSFp") and a program file ("PRJp"), loaded separately.
    struct Bank
    {
        std::vector<Sample> samples;
        std::vector<std::array<Layer, 2>> splits;
        std::vector<Program> programs;
        bool hasSamples = false, hasPrograms = false;

        [[nodiscard]] bool usable() const noexcept { return hasSamples && hasPrograms; }
        [[nodiscard]] bool loadSamples(std::span<const uint8_t> file, uint32_t address);
        [[nodiscard]] bool loadPrograms(std::span<const uint8_t> file);

        // The size a file turns out to have, as far as the part read so far tells: more than data.size() while more is
        // needed, 0 for something else than such a file.
        [[nodiscard]] static size_t sampleFileSize(std::span<const uint8_t> data);
        [[nodiscard]] static size_t programFileSize(std::span<const uint8_t> data);
    };
}
