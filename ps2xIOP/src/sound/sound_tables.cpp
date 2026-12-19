#include "sound_tables.h"

#include <cstring>

namespace ps2x::iop::sound
{
    namespace
    {
        template <typename T>
        T get(std::span<const uint8_t> data, size_t offset)
        {
            T value{};
            if (offset + sizeof(T) <= data.size())
                std::memcpy(&value, data.data() + offset, sizeof(T));
            return value;
        }

        // The one loadable segment of an IRX (an ELF file); module addresses are offsets into it.
        std::span<const uint8_t> irxSegment(std::span<const uint8_t> image)
        {
            if (image.size() < 0x34u || std::memcmp(image.data(), "\x7f" "ELF", 4u) != 0)
                return {};
            const uint32_t table = get<uint32_t>(image, 0x1Cu);
            const uint32_t entrySize = get<uint16_t>(image, 0x2Au);
            const uint32_t count = get<uint16_t>(image, 0x2Cu);
            for (uint32_t i = 0; i < count; ++i)
            {
                const size_t at = static_cast<size_t>(table) + i * entrySize;
                const uint32_t offset = get<uint32_t>(image, at + 4u);
                const uint32_t size = get<uint32_t>(image, at + 16u);
                if (get<uint32_t>(image, at) == 1u && static_cast<size_t>(offset) + size <= image.size())
                    return image.subspan(offset, size);
            }
            return {};
        }

        template <typename A>
        bool table(std::span<const uint8_t> segment, size_t offset, A &out)
        {
            if (offset + sizeof(out) > segment.size())
                return false;
            std::memcpy(out.data(), segment.data() + offset, sizeof(out));
            return true;
        }
    }

    bool SynthTables::read(std::span<const uint8_t> korgIrx)
    {
        const std::span<const uint8_t> s = irxSegment(korgIrx);
        const bool complete = table(s, 0xC4C0u, level) && table(s, 0xC5C0u, volume) && table(s, 0xC6C0u, pan) &&
                              table(s, 0xC8C0u, semitone) && table(s, 0xCCC0u, fine) && table(s, 0xCDC0u, envelopeDepth) &&
                              table(s, 0xCFC0u, lfoStart) && table(s, 0xCFE0u, envelopeRate) &&
                              table(s, 0xD0E0u, portamento) && table(s, 0xDB9Cu, glideRate) && table(s, 0xDBDCu, glideIndex);
        return complete && level[64] == 0 && volume[0] == 0 && volume[127] == 32767 && semitone[128] == 32768 &&
               semitone[140] == 65536 && fine[0] == 32768u && lfoStart[0] == 0x8001u;
    }

    bool ReverbPresets::read(std::span<const uint8_t> libsdIrx)
    {
        constexpr size_t kSizes = 0x4A98u, kWords = 0x4AC0u, kStride = 0x44u;
        const std::span<const uint8_t> s = irxSegment(libsdIrx);
        if (kWords + presets.size() * kStride > s.size())
            return false;
        for (size_t i = 0; i < presets.size(); ++i)
        {
            presets[i].units = get<uint32_t>(s, kSizes + i * 4u);
            std::memcpy(presets[i].words.data(), s.data() + kWords + i * kStride + 4u, sizeof(presets[i].words));
        }
        return presets[1].units == 1240u && presets[5].units == 5564u && presets[5].words[30] == 0x8000u;
    }
}
