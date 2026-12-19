#include "ps2_audio_stream.h"

#include "ps2_host_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

Spu2FrameRing::Spu2FrameRing(size_t capacityFrames, size_t prebufferFrames, size_t maxLatencyFrames, size_t targetLatencyFrames)
    : m_samples((capacityFrames + 1u) * 2u),
      m_capacity(capacityFrames + 1u),
      m_prebuffer(std::min(prebufferFrames, capacityFrames)),
      m_maxLatency(std::min(maxLatencyFrames, capacityFrames)),
      m_targetLatency(std::min(targetLatencyFrames, capacityFrames))
{
}

size_t Spu2FrameRing::available() const noexcept
{
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    return (write + m_capacity - read) % m_capacity;
}

size_t Spu2FrameRing::push(const int16_t *samples, size_t frames)
{
    const size_t write = m_writeIndex.load(std::memory_order_relaxed);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    const size_t free = m_capacity - 1u - (write + m_capacity - read) % m_capacity;
    const size_t count = std::min(frames, free);
    for (size_t i = 0; i < count;)
    {
        const size_t index = (write + i) % m_capacity;
        const size_t run = std::min(count - i, m_capacity - index);
        std::memcpy(&m_samples[index * 2u], samples + i * 2u, run * 2u * sizeof(int16_t));
        i += run;
    }
    m_writeIndex.store((write + count) % m_capacity, std::memory_order_release);
    return count;
}

size_t Spu2FrameRing::pop(int16_t *out, size_t frames)
{
    size_t read = m_readIndex.load(std::memory_order_relaxed);
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    size_t queued = (write + m_capacity - read) % m_capacity;

    if (m_starving && queued < m_prebuffer)
    {
        std::memset(out, 0, frames * 2u * sizeof(int16_t));
        return 0u;
    }
    m_starving = false;

    if (queued > m_maxLatency)
    {
        m_latencyDroppedFrames.fetch_add(queued - m_maxLatency, std::memory_order_relaxed);
        read = (read + queued - m_maxLatency) % m_capacity;
        queued = m_maxLatency;
    }

    // Playback rate: 1.0 while the queue is within 10% of the target, otherwise up to 5% faster (queue long) or
    // slower (queue short). [legendia] The rate follows the fill level averaged over ~0.3 s, not the level of each
    // callback: the IOP mixes in bursts (per EE frame and IOP slice), so the level swings around the target even when
    // audio comes at exactly 48 kHz, and a rate taken from it jumped by half a percent at every crossing of the dead
    // band, several times a second (a wavering pitch; worse when the game ran a few percent slow). It rises from the
    // band's edge without a step and changes by at most 2% per second, so a change of rate is a slow glide.
    double ratio = 1.0;
    if (m_targetLatency != 0u)
    {
        constexpr double kDeadBand = 0.1;
        constexpr double kMaxDeviation = 0.05;
        const double target = static_cast<double>(m_targetLatency);
        const double n = static_cast<double>(frames);
        if (m_fillAvg < 0.0)
            m_fillAvg = static_cast<double>(queued);
        else
            m_fillAvg += (static_cast<double>(queued) - m_fillAvg) * std::min(1.0, n / (3.0 * target)); // target = 0.1 s
        const double deviation = std::clamp((m_fillAvg - target) / target, -1.0, 1.0);
        const double beyond = deviation > kDeadBand ? deviation - kDeadBand : deviation < -kDeadBand ? deviation + kDeadBand : 0.0;
        const double wanted = 1.0 + beyond / (1.0 - kDeadBand) * kMaxDeviation;
        const double maxStep = 0.02 * n / (10.0 * target);
        m_ratio += std::clamp(wanted - m_ratio, -maxStep, maxStep);
        ratio = m_ratio;
    }

    size_t produced = 0u;
    double phase = (ratio == 1.0) ? 0.0 : m_phase;
    while (produced < frames)
    {
        const size_t base = static_cast<size_t>(phase);
        const double frac = phase - static_cast<double>(base);
        if (base >= queued || (frac > 0.0 && base + 1u >= queued))
            break;
        const size_t index0 = (read + base) % m_capacity;
        const size_t index1 = (read + base + 1u) % m_capacity;
        for (size_t channel = 0; channel < 2u; ++channel)
        {
            const int16_t s0 = m_samples[index0 * 2u + channel];
            const int16_t s1 = (frac > 0.0) ? m_samples[index1 * 2u + channel] : s0;
            out[produced * 2u + channel] = static_cast<int16_t>(std::lrint(s0 + (s1 - s0) * frac));
        }
        ++produced;
        phase += ratio;
    }
    {
        const uint32_t ppm = static_cast<uint32_t>(std::lrint(ratio * 1e6));
        uint32_t lo = m_rateMinPpm.load(std::memory_order_relaxed);
        while (ppm < lo && !m_rateMinPpm.compare_exchange_weak(lo, ppm, std::memory_order_relaxed))
        {
        }
        uint32_t hi = m_rateMaxPpm.load(std::memory_order_relaxed);
        while (ppm > hi && !m_rateMaxPpm.compare_exchange_weak(hi, ppm, std::memory_order_relaxed))
        {
        }
        m_rateTravelPpm.fetch_add(static_cast<uint64_t>(std::llround(std::fabs(ratio - m_lastRatio) * 1e6)),
                                  std::memory_order_relaxed);
        m_lastRatio = ratio;
    }
    if (ratio < 1.0)
        m_slowFrames.fetch_add(produced, std::memory_order_relaxed);
    else if (ratio > 1.0)
        m_fastFrames.fetch_add(produced, std::memory_order_relaxed);
    size_t consumed = static_cast<size_t>(phase);
    if (consumed > queued)
        consumed = queued;
    m_phase = (ratio == 1.0) ? 0.0 : phase - static_cast<double>(consumed);
    m_readIndex.store((read + consumed) % m_capacity, std::memory_order_release);

    if (produced < frames)
    {
        std::memset(out + produced * 2u, 0, (frames - produced) * 2u * sizeof(int16_t));
        m_starving = true;
        m_phase = 0.0;
        m_ratio = 1.0;
        m_fillAvg = -1.0;
        m_underruns.fetch_add(1u, std::memory_order_relaxed);
    }
    return produced;
}

namespace
{
    constexpr unsigned int kSpu2SampleRate = 48000u;
    // 250 ms of headroom, playback (re)starts when the queue is at its 100 ms target (it started at 40 ms and played
    // up to 2 % slow until it was filled: one pause of the boot's then emptied it, the underrun in the first seconds),
    // playback rate held around 100 ms of queue, and never more
    // than 200 ms behind the game. A 5% rate swing covers the few percent the IOP's emulated 48 kHz
    // drifts from the device (fast at the title, slow when the EE misses vblanks) without cutting audio.
    constexpr size_t kRingFrames = kSpu2SampleRate / 4u;
    constexpr size_t kPrebufferFrames = kSpu2SampleRate / 10u;
    constexpr size_t kTargetLatencyFrames = kSpu2SampleRate / 10u;
    constexpr size_t kMaxLatencyFrames = kSpu2SampleRate / 5u;

}

namespace
{
    // PS2X_AUDIO_CAPTURE=<file.wav> records the SPU2 mix as the runtime produces it, independent
    // of the host device, so audio regressions can be compared offline. [legendia] PS2X_AUDIO_CAPTURE_OUT=<file.wav>
    // records what the host device is given (after the ring: underruns, latency skips, rate changes).
    class Spu2WavCapture
    {
    public:
        explicit Spu2WavCapture(const char *envName = "PS2X_AUDIO_CAPTURE")
        {
            const char *path = std::getenv(envName);
            if (!path || !*path)
                return;
            m_file = std::fopen(path, "wb");
            if (!m_file)
            {
                std::fprintf(stderr, "[audio] PS2X_AUDIO_CAPTURE: cannot open '%s' for writing\n", path);
                return;
            }
            writeHeader();
        }

        ~Spu2WavCapture()
        {
            if (m_file)
                std::fclose(m_file);
        }

        void append(const int16_t *samples, size_t frames)
        {
            if (!m_file || frames == 0u)
                return;
            std::fwrite(samples, sizeof(int16_t) * 2u, frames, m_file);
            m_dataBytes += static_cast<uint32_t>(frames * sizeof(int16_t) * 2u);
            // Keep the header valid so a killed process still leaves a playable file.
            writeHeader();
            std::fseek(m_file, 0, SEEK_END);
        }

    private:
        static void put32(uint8_t *p, uint32_t v)
        {
            p[0] = static_cast<uint8_t>(v);
            p[1] = static_cast<uint8_t>(v >> 8u);
            p[2] = static_cast<uint8_t>(v >> 16u);
            p[3] = static_cast<uint8_t>(v >> 24u);
        }

        void writeHeader()
        {
            uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ',
                             16, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 16, 0,
                             'd', 'a', 't', 'a', 0, 0, 0, 0};
            put32(h + 4, 36u + m_dataBytes);
            put32(h + 24, kSpu2SampleRate);
            put32(h + 28, kSpu2SampleRate * 4u);
            put32(h + 40, m_dataBytes);
            std::fseek(m_file, 0, SEEK_SET);
            std::fwrite(h, 1, sizeof(h), m_file);
        }

        std::FILE *m_file = nullptr;
        uint32_t m_dataBytes = 0u;
    };
}

namespace
{
    // raylib audio callbacks carry no user pointer.
    std::atomic<Spu2FrameRing *> g_activeRing{nullptr};

#if !defined(PLATFORM_VITA)
    void fillHostAudio(void *buffer, unsigned int frames)
    {
        Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
        if (!ring)
        {
            std::memset(buffer, 0, static_cast<size_t>(frames) * 2u * sizeof(int16_t));
            return;
        }
        ring->pop(static_cast<int16_t *>(buffer), frames);
        static Spu2WavCapture s_outCapture("PS2X_AUDIO_CAPTURE_OUT");
        s_outCapture.append(static_cast<const int16_t *>(buffer), frames);
    }
#endif
}

namespace
{
    std::atomic<uint64_t> g_pushedFrames{0};
}

uint64_t spu2AudioPushedFrames()
{
    return g_pushedFrames.load(std::memory_order_relaxed);
}

uint64_t spu2AudioUnderruns()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->underruns() : 0u;
}

Spu2FrameRing::RateStats Spu2FrameRing::takeRateStats() noexcept
{
    RateStats r;
    r.minPpm = m_rateMinPpm.exchange(1000000u, std::memory_order_relaxed);
    r.maxPpm = m_rateMaxPpm.exchange(1000000u, std::memory_order_relaxed);
    r.travelPpm = m_rateTravelPpm.exchange(0u, std::memory_order_relaxed);
    return r;
}

Spu2FrameRing::RateStats spu2AudioRateStats()
{
    Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->takeRateStats() : Spu2FrameRing::RateStats{1000000u, 1000000u, 0u};
}

uint64_t spu2AudioSlowFrames()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->slowFrames() : 0u;
}

uint64_t spu2AudioFastFrames()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->fastFrames() : 0u;
}

uint64_t spu2AudioLatencyDroppedFrames()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->latencyDroppedFrames() : 0u;
}

struct Spu2AudioOutput::Impl
{
    Spu2FrameRing ring{kRingFrames, kPrebufferFrames, kMaxLatencyFrames, kTargetLatencyFrames};
    bool started = false;
    bool unavailable = false;
#if !defined(PLATFORM_VITA)
    AudioStream stream{};
#endif

    void start()
    {
#if defined(PLATFORM_VITA)
        unavailable = true;
#else
        // The device is opened with the window; until then audio is dropped, like on a muted TV.
        if (!IsAudioDeviceReady())
            return;
        stream = LoadAudioStream(kSpu2SampleRate, 16u, 2u);
        if (!IsAudioStreamValid(stream))
        {
            unavailable = true;
            return;
        }
        g_activeRing.store(&ring, std::memory_order_release);
        SetAudioStreamCallback(stream, &fillHostAudio);
        PlayAudioStream(stream);
        // [legendia] PS2X_AUDIO_MUTE=1 (legendia.ini [audio] mute, test runs): volume 0; the stream is consumed
        // exactly as with sound. PS2X_AUDIO_VOLUME ([audio] volume): the volume in percent.
        if (std::getenv("PS2X_AUDIO_MUTE"))
            SetAudioStreamVolume(stream, 0.0f);
        else if (const char *volume = std::getenv("PS2X_AUDIO_VOLUME"))
            SetAudioStreamVolume(stream, std::clamp(static_cast<float>(std::atof(volume)), 0.0f, 100.0f) / 100.0f);
        started = true;
#endif
    }

    ~Impl()
    {
#if !defined(PLATFORM_VITA)
        if (started)
        {
            StopAudioStream(stream);
            g_activeRing.store(nullptr, std::memory_order_release);
            UnloadAudioStream(stream);
        }
#endif
    }
};

Spu2AudioOutput::Spu2AudioOutput() : m_impl(std::make_unique<Impl>())
{
}

Spu2AudioOutput::~Spu2AudioOutput() = default;

void Spu2AudioOutput::submit(const int16_t *samples, size_t frames)
{
    static Spu2WavCapture capture;
    capture.append(samples, frames);
    if (!m_impl->started && !m_impl->unavailable)
        m_impl->start();
    if (m_impl->started)
    {
        g_pushedFrames.fetch_add(frames, std::memory_order_relaxed);
        m_impl->ring.push(samples, frames);
    }
}
