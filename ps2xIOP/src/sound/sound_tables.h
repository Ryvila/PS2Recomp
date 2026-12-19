#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace ps2x::iop::sound
{
    // [legendia] The synth's response curves. They are data of the game's own driver module (KORGIVAG.IRX) and of
    // Sony's LIBSD.IRX, so they are read from the images the game loads instead of being part of this program.
    struct SynthTables
    {
        std::array<int16_t, 128> level{};         // pitch envelope levels, -32767..32767 around 64
        std::array<int16_t, 128> volume{};        // MIDI volume -> gain, 0..32767
        std::array<int16_t, 256> pan{};           // left gain by pan position, then right
        std::array<int32_t, 256> semitone{};      // pitch ratio by semitone, 32768 at 128
        std::array<uint16_t, 128> fine{};         // pitch ratio by 1/128 semitone
        std::array<int16_t, 128> envelopeDepth{}; // pitch envelope depth
        std::array<uint16_t, 16> lfoStart{};      // LFO start phase by waveform
        std::array<int16_t, 128> envelopeRate{};
        std::array<int16_t, 128> portamento{};
        std::array<uint16_t, 32> glideRate{};  // volume glide speeds
        std::array<uint8_t, 128> glideIndex{}; // which speed, by distance to the target

        // False when the image is not the driver this was written for.
        [[nodiscard]] bool read(std::span<const uint8_t> korgIrx);
    };

    // One of LIBSD's reverb settings: the size of the delay memory and the 32 words from FB_SRC_A to IN_COEF_R.
    struct ReverbPreset
    {
        uint32_t units = 0; // 8-byte units
        std::array<uint16_t, 32> words{};
    };

    struct ReverbPresets
    {
        std::array<ReverbPreset, 10> presets{};
        [[nodiscard]] bool read(std::span<const uint8_t> libsdIrx);
    };
}
