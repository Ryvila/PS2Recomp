#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ps2x::iop::detail
{
    struct AdpcmHistory
    {
        int32_t prev1 = 0;
        int32_t prev2 = 0;
    };

    // PS-ADPCM block: 8 little-endian halfwords; the first holds shift/filter (low byte) and loop flags
    // (high byte), the other seven pack 28 4-bit samples.
    void decodeAdpcmBlock(const uint16_t *block, int16_t *out, AdpcmHistory &history);

    // SPU2 (0x1F900000-0x1F9007FF): two cores of 24 ADPCM voices, 2 MB sound RAM, AutoDMA PCM input
    // and DMA channels 4/7. The disc's own libsd drives it, so voices, streams and IRQs behave as the
    // drivers expect. The reverb runs as PCSX2's does (see doReverb).
    class IopSpu2
    {
    public:
        static constexpr uint32_t kBase = 0x1F900000u;
        static constexpr uint32_t kEnd = 0x1F900800u;
        static constexpr uint32_t kRamWords = 0x100000u; // 2 MB of 16-bit words
        static constexpr uint32_t kCyclesPerSample = 768u; // 36.864 MHz IOP clock / 48 kHz
        static constexpr uint32_t kSampleRate = 48000u;
        static constexpr uint32_t kVoicesPerCore = 24u;
        static constexpr uint32_t kAdmaBlockFrames = 256u;
        static constexpr int kIrq = 9;

        enum Event : uint32_t
        {
            EventIrq = 1u,
            EventDmaDone0 = 2u,
            EventDmaDone1 = 4u,
        };

        explicit IopSpu2(std::span<uint8_t> iopRam);

        void reset();
        [[nodiscard]] static bool contains(uint32_t phys) noexcept { return phys >= kBase && phys < kEnd; }
        [[nodiscard]] uint16_t read16(uint32_t phys);
        void write16(uint32_t phys, uint16_t value);

        // Starts DMA channel 4 (core 0) or 7 (core 1). Returns false for AutoDMA, which drains at the
        // playback rate and reports completion through takeEvents().
        bool startDma(uint32_t core, uint32_t madr, uint32_t bytes, bool toSpu);
        void stopAutoDma(uint32_t core) noexcept
        {
            catchUp();
            m_cores[core & 1u].adma.active = false;
        }
        [[nodiscard]] bool autoDmaActive(uint32_t core) const noexcept { return m_cores[core & 1u].adma.active; }
        [[nodiscard]] uint32_t autoDmaAddress(uint32_t core) const noexcept { return m_cores[core & 1u].adma.address; }

        // Frames until an AutoDMA core pulls its next 256-frame block; DMA completions only happen there.
        [[nodiscard]] uint32_t framesUntilBlock() const noexcept
        {
            return kAdmaBlockFrames - (m_admaFrame + m_pendingFrames) % kAdmaBlockFrames;
        }
        // Appends `frames` interleaved stereo samples. [legendia] Frames the IOP cannot observe yet may be mixed later,
        // in one run (see canDefer); everything that can observe them calls catchUp() first.
        void generate(uint32_t frames, std::vector<int16_t> &out);
        [[nodiscard]] uint32_t takeEvents() noexcept;
        // [legendia] Mixes the deferred frames now (into the vector given to generate).
        void catchUp()
        {
            if (m_pendingFrames != 0u)
                catchUpSlow();
        }
        [[nodiscard]] uint32_t pendingFrames() const noexcept { return m_pendingFrames; }

        [[nodiscard]] std::span<uint16_t> ram() noexcept
        {
            catchUp();
            return m_ram;
        }

    private:
        enum class Phase : uint8_t
        {
            Off,
            Attack,
            Decay,
            Sustain,
            Release,
        };

        struct Voice
        {
            uint16_t volumeLeftReg = 0u;
            uint16_t volumeRightReg = 0u;
            int32_t volumeLeft = 0;
            int32_t volumeRight = 0;
            uint32_t volumeLeftCounter = 0u; // volume sweep timing (bit 15 of the volume register)
            uint32_t volumeRightCounter = 0u;
            uint16_t pitch = 0u;
            uint16_t adsr1 = 0u;
            uint16_t adsr2 = 0u;
            int32_t envelope = 0;
            uint32_t envelopeCounter = 0u;
            Phase phase = Phase::Off;

            uint32_t startAddress = 0u;
            uint32_t loopAddress = 0u;
            uint32_t nextAddress = 0u;
            uint32_t blockAddress = 0u;
            bool customLoop = false;
            bool fresh = true;
            uint8_t blockFlags = 0u;

            uint32_t pitchCounter = 0u;
            uint32_t sampleIndex = 28u;
            std::array<int16_t, 28> samples{};
            AdpcmHistory history;
            std::array<int32_t, 4> recent{}; // the last four decoded samples, oldest first (interpolation taps)
            int32_t interpolated = 0;        // the interpolated sample of the current output frame
            int32_t previous = 0;
            int32_t current = 0;
            int32_t lastOutput = 0; // [legendia] debug (PS2X_SPU2_GLITCH_LOG)
            bool lastOutputValid = false;
        };

        struct AutoDma
        {
            bool active = false;
            uint32_t address = 0u;
            uint32_t remaining = 0u;
        };

        struct Core
        {
            std::array<Voice, kVoicesPerCore> voices{};
            std::array<uint16_t, 0x200> regs{};
            uint32_t irqAddress = 0u;
            uint32_t transferAddress = 0u;
            uint32_t endFlags = 0u;
            uint16_t attr = 0u;
            uint16_t admas = 0u;
            uint16_t statx = 0u;
            AutoDma adma;
            std::array<int16_t, kAdmaBlockFrames> inputLeft{};
            std::array<int16_t, kAdmaBlockFrames> inputRight{};
            uint32_t admaHalf = 0u;
            int32_t masterLeft = 0; // MVOL as it currently stands (it can sweep like a voice volume)
            int32_t masterRight = 0;
            uint32_t masterLeftCounter = 0u;
            uint32_t masterRightCounter = 0u;
            // Reverb: it runs at 24 kHz per channel (left on one output sample, right on the next); these rings feed
            // the 39-tap down- and upsampling filters around it.
            std::array<std::array<int16_t, 128>, 2> reverbDown{};
            std::array<std::array<int16_t, 128>, 2> reverbUp{};
            uint32_t reverbPos = 0u;
        };

        // [legendia] One mix run's reverb setup per core. Registers cannot change within a run (every write catches up
        // first), so they are decoded once per run instead of every sample; the 14 work-area positions per channel step
        // by one every other sample instead of being taken modulo the work area's size each time.
        static constexpr uint32_t kReverbAccesses = 14u;
        struct ReverbRun
        {
            bool active = false;  // ESA < EEA: the reverb runs
            bool enabled = false; // the effect writes its delay lines back
            uint32_t start = 0u;
            uint32_t size = 0u;
            uint64_t modMul = 0u;
            int32_t inCoef[2] = {};
            int32_t iir = 0;
            int32_t wall = 0;
            int32_t comb[4] = {};
            int32_t apf1 = 0;
            int32_t apf2 = 0;
            uint32_t offset[2][kReverbAccesses] = {}; // register offsets per channel (left on even samples)
            uint32_t pos[2][kReverbAccesses] = {};    // (base + offset) mod size, for posBase
            uint32_t posBase[2] = {};
            bool posValid[2] = {};
        };

        // presummed: the run's voices are already in m_voiceSums (rows m_lazyStride apart; see m_lazy).
        void mixFrames(uint32_t frames, std::vector<int16_t> &out, bool presummed = false);
        [[nodiscard]] bool canDefer(uint32_t frames);
        [[nodiscard]] bool deferSafe(uint64_t total) const;
        void catchUpSlow();
        // [legendia] Voices first: whether the next `frames` frames can mix each voice over all of them before the
        // per-frame core mix (mixCoreVoices fills m_voiceSums), with the same result as frame by frame.
        [[nodiscard]] bool voicesFirst(uint32_t frames) const;
        // [legendia] A core's voices over `frames` frames into m_voiceSums (rows `stride` apart), one voice at a time.
        void mixCoreVoices(uint32_t coreIndex, uint32_t frames, uint32_t stride);
        template <bool kDebug>
        void mixVoice(uint32_t coreIndex, uint32_t voiceIndex, uint32_t frames, int32_t *dryL, int32_t *dryR, int32_t *wetL,
                      int32_t *wetR);

        [[nodiscard]] uint16_t readCore(uint32_t core, uint32_t reg);
        void writeCore(uint32_t core, uint32_t reg, uint16_t value);
        void keyOn(Core &core, uint32_t mask);
        void keyOff(Core &core, uint32_t mask);
        void checkIrq(uint32_t core, uint32_t start, uint32_t count);
        void checkIrqAll(uint32_t start, uint32_t count);
        void loadBlock(uint32_t coreIndex, Voice &voice, uint32_t voiceIndex);
        void pullAdmaBlock(uint32_t coreIndex);
        // MVOL uses the voice volume format (15-bit, optional sweep); AVOL/BVOL are plain signed 16-bit.
        [[nodiscard]] int32_t globalVolume(uint32_t reg) const;
        void tickVolumes(Core &core, uint32_t coreIndex);
        // Runs the core's reverb for one output sample on the wet mix and returns the reverb output (before EVOL).
        void doReverb(Core &core, uint32_t coreIndex, ReverbRun &run, int32_t inLeft, int32_t inRight, int32_t &outLeft,
                      int32_t &outRight);
        void setupReverb(const Core &core, uint32_t coreIndex, ReverbRun &run) const;
        [[nodiscard]] uint32_t reverbRegister(const Core &core, uint32_t coreIndex, uint32_t reg) const;
        [[nodiscard]] int32_t plainVolume(uint32_t reg) const;

        std::span<uint8_t> m_iopRam;
        std::vector<uint16_t> m_ram;
        std::array<Core, 2> m_cores{};
        std::array<uint16_t, 0x50> m_globals{}; // 0x760-0x7FF
        uint16_t m_irqInfo = 0u;
        uint32_t m_admaFrame = 0u;
        uint32_t m_mixCycles = 0u; // output samples mixed so far (PCSX2's "Cycles"): the reverb's clock
        uint32_t m_events = 0u;
        // [legendia] Deferred mixing: frames due but not mixed yet, and the vector they are appended to.
        uint32_t m_pendingFrames = 0u;
        // [legendia] While frames are pending: how many in all this run can take without another check (see canDefer).
        uint32_t m_deferLimit = 0u;
        // [legendia] Lazy voices. When a deferred run can mix its voices first (voicesFirst over the rest of the AutoDMA
        // block), a read of one voice's state (envelope, current volume, addresses: libsd polls them voice by voice)
        // mixes only that voice up to the pending frames; the other voices and the core mix wait for catchUp.
        // m_voiceDone counts each voice's frames already in m_voiceSums, m_lazyZeroed the frames whose sums are cleared.
        bool m_lazy = false;
        uint32_t m_lazyStride = 0u;
        uint32_t m_lazyZeroed = 0u;
        std::array<std::array<uint32_t, kVoicesPerCore>, 2> m_voiceDone{};
        void catchUpVoice(uint32_t coreIndex, uint32_t voiceIndex);
        void advanceVoice(uint32_t coreIndex, uint32_t voiceIndex, uint32_t to);
        void lazyZero(uint32_t to);
        std::vector<int16_t> *m_pendingOut = nullptr;
        // [legendia] mixCoreVoices' sums per frame: [core][dry L, dry R, wet L, wet R][frame].
        std::vector<int32_t> m_voiceSums;
    };
}
