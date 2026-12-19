#include "sound_bank.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::sound
{
    namespace
    {
        constexpr uint32_t kSampleMagic = 0x70465356u;  // "VSFp"
        constexpr uint32_t kProgramMagic = 0x704A5250u; // "PRJp"
        constexpr size_t kSampleHeader = 0x18u, kSampleRecord = 0x28u;
        constexpr size_t kProgramHeader = 0x20u, kSection = 0x10u, kSplitSize = 0x30u, kLayerSize = 0x10u, kProgramSize = 0x180u;
        constexpr size_t kBlockBytes = 16u, kBlockSamples = 28u;

        template <typename T>
        T get(std::span<const uint8_t> data, size_t offset)
        {
            T value{};
            if (offset + sizeof(T) <= data.size())
                std::memcpy(&value, data.data() + offset, sizeof(T));
            return value;
        }

        struct AdpcmState
        {
            int32_t last = 0, beforeLast = 0;
        };

        void decodeBlock(const uint8_t *block, int16_t *out, AdpcmState &state)
        {
            static constexpr int32_t kFirst[5] = {0, 60, 115, 98, 122};
            static constexpr int32_t kSecond[5] = {0, 0, -52, -55, -60};
            const uint32_t range = block[0] & 0x0Fu;
            const uint32_t shift = range > 12u ? 9u : range;
            const uint32_t filter = std::min<uint32_t>((block[0] >> 4u) & 7u, 4u);
            for (uint32_t i = 0; i < kBlockSamples; ++i)
            {
                const uint32_t nibble = (block[2u + i / 2u] >> ((i & 1u) * 4u)) & 0x0Fu;
                const int32_t residual = static_cast<int16_t>(static_cast<uint16_t>(nibble << 12u)) >> shift;
                const int32_t value = std::clamp(residual + ((state.last * kFirst[filter] + state.beforeLast * kSecond[filter]) >> 6),
                                                 -0x8000, 0x7FFF);
                state.beforeLast = state.last;
                state.last = value;
                out[i] = static_cast<int16_t>(value);
            }
        }
    }

    void Sample::decode(std::span<const uint8_t> adpcm)
    {
        constexpr uint8_t kEnd = 1u, kRepeat = 2u, kLoopStart = 4u;
        const size_t available = adpcm.size() / kBlockBytes;
        size_t blocks = 0, loopBlock = 0;
        bool repeats = false;
        while (blocks < available)
        {
            const uint8_t flags = adpcm[blocks * kBlockBytes + 1u];
            if ((flags & kLoopStart) != 0u)
                loopBlock = blocks;
            ++blocks;
            if ((flags & kEnd) != 0u)
            {
                repeats = (flags & kRepeat) != 0u;
                break;
            }
        }
        const size_t loopBlocks = repeats ? blocks - loopBlock : 0u;
        length = static_cast<uint32_t>(blocks * kBlockSamples);
        loopLength = static_cast<uint32_t>(loopBlocks * kBlockSamples);

        // The decoder's two last samples carry over the loop's end into its start, so a pass through the loop sounds
        // as the pass before it only once that state is the same at the start of both. The loop is decoded pass after
        // pass until it is (or a limit), and the reader wraps inside the last one. Stopping at the second pass, as
        // before, repeated a pass that the SPU2 plays once: a loop of one block without data after a note keeps the
        // filter ringing for a few passes and is then silent, and the repeated second pass was a steady tone of
        // 48000 / 28 Hz times the pitch (the victory tune after a battle, a high tone for half a second, 2026-12-19).
        constexpr size_t kMaxPasses = 256u, kMaxExtraSamples = 1u << 16u;
        pcm.assign(kLead + length, 0);
        AdpcmState state;
        for (size_t i = 0; i < blocks; ++i)
            decodeBlock(adpcm.data() + i * kBlockBytes, pcm.data() + kLead + i * kBlockSamples, state);
        size_t passes = 0;
        if (loopLength != 0u)
        {
            AdpcmState before;
            do
            {
                before = state;
                const size_t at = pcm.size();
                pcm.resize(at + loopLength);
                for (size_t i = 0; i < loopBlocks; ++i)
                    decodeBlock(adpcm.data() + (loopBlock + i) * kBlockBytes, pcm.data() + at + i * kBlockSamples, state);
                ++passes;
            } while ((state.last != before.last || state.beforeLast != before.beforeLast) && passes < kMaxPasses &&
                     (passes + 1u) * loopLength <= kMaxExtraSamples);
        }
        wrapAt = length + static_cast<uint32_t>(passes) * loopLength;
        pcm.resize(kLead + wrapAt + kLead, 0);
        if (loopLength != 0u)
            std::copy_n(pcm.data() + kLead + wrapAt - loopLength, kLead, pcm.data() + kLead + wrapAt);
    }

    size_t Bank::sampleFileSize(std::span<const uint8_t> data)
    {
        if (data.size() < kSampleHeader)
            return kSampleHeader;
        if (get<uint32_t>(data, 0u) != kSampleMagic)
            return 0u;
        size_t at = kSampleHeader;
        for (int32_t left = get<int32_t>(data, 8u); left > 0; --left)
        {
            if (at + kSampleRecord > data.size())
                return at + kSampleRecord;
            at += kSampleRecord + static_cast<size_t>(std::max(get<int32_t>(data, at + 0x14u), 0));
        }
        return at;
    }

    bool Bank::loadSamples(std::span<const uint8_t> file, uint32_t address)
    {
        if (file.size() < kSampleHeader || get<uint32_t>(file, 0u) != kSampleMagic)
            return false;
        samples.clear();
        size_t at = kSampleHeader;
        for (int32_t left = get<int32_t>(file, 8u); left > 0 && at + kSampleRecord <= file.size(); --left)
        {
            Sample &sample = samples.emplace_back();
            sample.baseKey = get<int8_t>(file, at + 0x0Au);
            sample.fine = get<int8_t>(file, at + 0x0Bu);
            sample.rate = get<int32_t>(file, at + 0x0Cu);
            sample.address = address;
            const size_t size = static_cast<size_t>(std::max(get<int32_t>(file, at + 0x14u), 0));
            at += kSampleRecord;
            const size_t here = std::min(size, file.size() - at);
            sample.decode(file.subspan(at, here));
            at += here;
            address += static_cast<uint32_t>(size);
        }
        hasSamples = true;
        return true;
    }

    size_t Bank::programFileSize(std::span<const uint8_t> data)
    {
        if (data.size() < kProgramHeader + kSection)
            return kProgramHeader + kSection;
        if (get<uint32_t>(data, 0u) != kProgramMagic)
            return 0u;
        const size_t second = kProgramHeader + kSection +
                              static_cast<size_t>(std::max(get<int32_t>(data, kProgramHeader + 8u), 0)) * kSplitSize;
        if (second + kSection > data.size())
            return second + kSection;
        return second + kSection + static_cast<size_t>(std::max(get<int32_t>(data, second + 8u), 0)) * kProgramSize;
    }

    bool Bank::loadPrograms(std::span<const uint8_t> file)
    {
        if (file.size() < kProgramHeader + kSection || get<uint32_t>(file, 0u) != kProgramMagic)
            return false;
        splits.clear();
        programs.clear();
        size_t at = kProgramHeader;
        int32_t count = get<int32_t>(file, at + 8u);
        at += kSection;
        for (; count > 0 && at + kSplitSize <= file.size(); --count, at += kSplitSize)
        {
            std::array<Layer, 2> &split = splits.emplace_back();
            for (size_t i = 0; i < split.size(); ++i)
            {
                const size_t l = at + i * kLayerSize;
                Layer &layer = split[i];
                layer.sample = get<uint16_t>(file, l);
                layer.adsr1 = get<uint16_t>(file, l + 2u);
                layer.adsr2 = get<uint16_t>(file, l + 4u);
                layer.volume = static_cast<uint8_t>(file[l + 6u] & 0x7Fu);
                layer.pan = static_cast<int8_t>(file[l + 7u] - 0x40u);
                layer.coarse = static_cast<int8_t>(file[l + 8u]);
                layer.fine = static_cast<int8_t>(file[l + 9u]);
                layer.keyFollow = file[l + 0x0Au] != 0u;
                layer.exclusiveGroup = file[l + 0x0Bu];
                layer.oneShot = file[l + 0x0Cu] != 0u;
                layer.core = file[l + 0x0Du] & 1u;
            }
        }
        if (at + kSection <= file.size())
        {
            count = get<int32_t>(file, at + 8u);
            at += kSection;
            for (; count > 0 && at + kProgramSize <= file.size(); --count, at += kProgramSize)
            {
                const uint8_t *p = file.data() + at;
                Program &program = programs.emplace_back();
                program.transpose = static_cast<int8_t>(p[0x10]);
                program.fine = static_cast<int8_t>(p[0x11]);
                program.volume = p[0x13] & 0x7Fu;
                program.lfoWave = p[0x18] & 0x0Fu;
                program.lfoKeySync = (p[0x18] & 0x80u) != 0u;
                // The pitch envelope: four segments (the last two repeat) and the release. Levels and the depth are
                // stored around 0 and looked up around 64.
                const auto centred = [p](size_t offset) { return static_cast<uint8_t>((p[offset] + 0x40u) & 0x7Fu); };
                program.envelopeDepth = centred(0x23u);
                program.envelopeRelease = p[0x27] != 0u;
                program.envelope[0] = {centred(0x20u), centred(0x21u), static_cast<uint8_t>(p[0x22] & 0x7Fu)};
                program.envelope[1] = {centred(0x24u), centred(0x25u), static_cast<uint8_t>(p[0x26] & 0x7Fu)};
                program.envelope[2] = {centred(0x28u), centred(0x29u), static_cast<uint8_t>(p[0x2A] & 0x7Fu)};
                program.envelope[3] = {centred(0x2Cu), centred(0x2Du), static_cast<uint8_t>(p[0x2E] & 0x7Fu)};
                program.envelope[4] = {centred(0x30u), centred(0x31u), static_cast<uint8_t>(p[0x32] & 0x7Fu)};
                program.releaseFromLevel = program.envelope[4].from != 0u;
                for (size_t key = 0; key < program.split.size(); ++key)
                    program.split[key] = get<uint16_t>(file, at + 0x40u + key * 2u);
            }
        }
        hasPrograms = true;
        return true;
    }
}
