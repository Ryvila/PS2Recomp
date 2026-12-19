#include "ps2_runtime.h"
#include "runtime/ps2_vu1.h"
#include "vu/ps2_vu1_detail.h"
#include <atomic>
extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug; // [legendia] EeScheduler.cpp
// [legendia] PS2X_VU1_DEPS=<from vblank>,<to vblank>: per VU1 program in the window, what it reads before writing
// and what it writes (registers, VU1 data memory lanes), to vu1deps.bin (interpreter only; see ps2_vu1_detail.h).
namespace
{
#pragma pack(push, 1)
    struct Vu1DepsRecord
    {
        uint8_t kind;
        uint8_t clipW, clipRbw, pad;
        uint16_t startPc, endPc, top, itop;
        uint32_t vblank, cycles, kicks;
        uint16_t viW, viRbw;
        uint8_t accW, accRbw;
        uint8_t vfW[32], vfRbw[32];
        uint8_t memW[1024], memRbw[1024];
    };
#pragma pack(pop)
    Vu1DepsTracker g_vu1DepsStore;
    bool vu1DepsBegin()
    {
        static const char *s_env = std::getenv("PS2X_VU1_DEPS");
        if (!s_env)
            return false;
        static uint64_t s_from = 0, s_to = 0;
        static bool s_parsed = false;
        if (!s_parsed)
        {
            s_parsed = true;
            s_from = std::strtoull(s_env, nullptr, 10);
            const char *c = std::strchr(s_env, ',');
            s_to = c ? std::strtoull(c + 1, nullptr, 10) : s_from + 60u;
        }
        const uint64_t v = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (v < s_from || v >= s_to)
            return false;
        std::memset(&g_vu1DepsStore, 0, sizeof(g_vu1DepsStore));
        g_vu1Deps = &g_vu1DepsStore;
        return true;
    }
    void vu1DepsEnd(uint8_t kind, uint32_t startPc, const VU1State &st, uint32_t top, uint32_t itop, uint64_t cycles)
    {
        static FILE *s_f = std::fopen("vu1deps.bin", "wb");
        g_vu1Deps = nullptr;
        if (!s_f)
            return;
        Vu1DepsRecord r{};
        const Vu1DepsTracker &t = g_vu1DepsStore;
        r.kind = kind;
        r.clipW = t.clipW;
        r.clipRbw = t.clipRbw;
        r.startPc = static_cast<uint16_t>(startPc);
        r.endPc = static_cast<uint16_t>(st.pc);
        r.top = static_cast<uint16_t>(top);
        r.itop = static_cast<uint16_t>(itop);
        r.vblank = static_cast<uint32_t>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed));
        r.cycles = static_cast<uint32_t>(cycles);
        r.kicks = t.kicks;
        r.viW = t.viW;
        r.viRbw = t.viRbw;
        r.accW = t.accW;
        r.accRbw = t.accRbw;
        std::memcpy(r.vfW, t.vfW, 32);
        std::memcpy(r.vfRbw, t.vfRbw, 32);
        std::memcpy(r.memW, t.memW, 1024);
        std::memcpy(r.memRbw, t.memRbw, 1024);
        std::fwrite(&r, sizeof(r), 1, s_f);
        std::fflush(s_f);
    }
}

#include <cfenv>
#include <xmmintrin.h>
#include "ps2_log.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_cpu_backend.h"
#if PS2X_HAS_PARALLEL_GS
#include "runtime/gs/gs_parallel_backend.h"
#endif
#if PS2X_HOST_SDL3
#include "runtime/host/host_sdl3.h"
#endif
#include "runtime/ee_scheduler.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/legendia/shadow_pipeline.h"
#include "ThreadNaming.h"
#include "Kernel/Stubs/Audio.h"
#include "Kernel/Stubs/GS.h"
#include "Kernel/Stubs/MPEG.h"
#include "ps2_host_backend.h"
#include "rlgl.h" // [legendia] screenshot capture
#include "ps2x/iop/host_pad.h"
#include "ps2x/iop/host_clock.h"
std::atomic<uint64_t> g_legendiaPresentedFrames{0}; // [legendia] presented frame counter for debug logs
// [legendia] Set while generated code unwinds after an EE checkpoint (a yield), cleared by the scheduler before it
// re-enters guest code. dispatchGuestBranch must not mistake a callee that yielded at its own entry PC (a loop
// whose head is the first instruction, e.g. the game's memcpy at 0x131b60) for a stub that returned without
// setting pc: doing so dropped the rest of the loop (copies stopped after a few KB).
bool g_legendiaEeYield = false;
void legendiaClearEeYield() noexcept { g_legendiaEeYield = false; }
#include "ps2_iop_host.h"
#include "ps2_audio_stream.h"
#include "ps2x/iop/iop_subsystem.h"

#include <iostream>
#include <stdexcept>
#include <fstream>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <mutex>
#include <immintrin.h>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
namespace texrep { void noteDiscRead(unsigned lsn, unsigned sectors); } // [legendia] gs/pc/texpack/preload.h
uint32_t legendiaVu1StatusObservableMask(); // [legendia] vu/ps2_vu1_compiled.cpp

// [legendia] PS2X_VU1_TIME=<from>,<to>: host time inside VU1 programs (MSCAL and MSCNT, with their XGKICKs into the GS
// frontend) between those vblanks, printed once <to> is reached. A replay runs the same programs every time, so this
// measures the VU1 code alone, steadier than vblanks/s.
namespace
{
    std::pair<uint64_t, uint64_t> vu1TimeRange()
    {
        static const std::pair<uint64_t, uint64_t> r = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_VU1_TIME"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        return r;
    }
    uint64_t s_vu1TimeNs = 0u, s_vu1TimePrograms = 0u;
    bool s_vu1TimePrinted = false;
    std::chrono::steady_clock::time_point vu1TimeBegin()
    {
        const auto r = vu1TimeRange();
        if (r.second == 0u)
            return {};
        const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
        if (vb >= r.first && vb < r.second)
            return std::chrono::steady_clock::now();
        if (vb >= r.second && !s_vu1TimePrinted)
        {
            s_vu1TimePrinted = true;
            std::fprintf(stderr, "[vu1time] vblank %llu..%llu: %.1f ms in %llu programs\n", static_cast<unsigned long long>(r.first),
                         static_cast<unsigned long long>(r.second), static_cast<double>(s_vu1TimeNs) / 1e6,
                         static_cast<unsigned long long>(s_vu1TimePrograms));
        }
        return {};
    }
    void vu1TimeEnd(std::chrono::steady_clock::time_point t0)
    {
        if (t0 == std::chrono::steady_clock::time_point{})
            return;
        s_vu1TimeNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        ++s_vu1TimePrograms;
    }
}

namespace ps2_stubs
{
    void resetSifState();
}

#define ELF_MAGIC 0x464C457F // "\x7FELF" in little endian
#define ET_EXEC 2            // Executable file
#define EM_MIPS 8            // MIPS architecture
#define PT_LOAD 1            // Loadable segment

static constexpr int FB_WIDTH = 640;
static constexpr int FB_HEIGHT = 512;
static constexpr int DEFAULT_DISPLAY_HEIGHT = 448;
static constexpr uint32_t DEFAULT_FB_SIZE = FB_WIDTH * FB_HEIGHT * 4;
static constexpr uint32_t DEFAULT_FB_ADDR = (PS2_RAM_SIZE - DEFAULT_FB_SIZE - 0x10000u);
#if defined(PLATFORM_VITA)
static constexpr int HOST_WINDOW_WIDTH = 960;
static constexpr int HOST_WINDOW_HEIGHT = 544;
#else
static constexpr int HOST_WINDOW_WIDTH = FB_WIDTH;
static constexpr int HOST_WINDOW_HEIGHT = DEFAULT_DISPLAY_HEIGHT;
#endif
struct ElfHeader
{
    uint32_t magic;
    uint8_t elf_class;
    uint8_t endianness;
    uint8_t version;
    uint8_t os_abi;
    uint8_t abi_version;
    uint8_t padding[7];
    uint16_t type;
    uint16_t machine;
    uint32_t version2;
    uint32_t entry;
    uint32_t phoff;
    uint32_t shoff;
    uint32_t flags;
    uint16_t ehsize;
    uint16_t phentsize;
    uint16_t phnum;
    uint16_t shentsize;
    uint16_t shnum;
    uint16_t shstrndx;
};

struct ProgramHeader
{
    uint32_t type;
    uint32_t offset;
    uint32_t vaddr;
    uint32_t paddr;
    uint32_t filesz;
    uint32_t memsz;
    uint32_t flags;
    uint32_t align;
};

namespace
{
    constexpr uint32_t kGuestHeapDefaultBase = 0x00100000u;
    constexpr uint32_t kGuestHeapDefaultAlignment = 16u;
    constexpr uint32_t kGuestHeapSafetyPad = 0x1000u;
    constexpr uint32_t kGuestHeapHardLimit = 0x01F00000u;

    constexpr uint32_t COP0_CAUSE_EXCCODE_MASK = 0x0000007Cu;
    constexpr uint32_t COP0_CAUSE_BD = 0x80000000u;
    constexpr uint32_t COP0_STATUS_EXL = 0x00000002u;
    constexpr uint32_t COP0_STATUS_BEV = 0x00400000u;
    constexpr uint32_t EXCEPTION_VECTOR_GENERAL = 0x80000080u;
    constexpr uint32_t EXCEPTION_VECTOR_TLB_REFILL = 0x80000000u;
    constexpr uint32_t EXCEPTION_VECTOR_BOOT = 0xBFC00200u;

    struct DispatchHistory
    {
        std::array<uint32_t, 64> pcs{};
        uint32_t next = 0u;
        bool wrapped = false;
    };

    // [legendia] Not thread_local: only the EE thread dispatches (generated code, the scheduler), and a thread_local
    // cost a TLS lookup on every inter-function call (pushDispatchPc). It is diagnostics only (missing functions).
    DispatchHistory g_dispatchHistory;

    bool computeFileCrc32(const std::string &path, uint32_t &crcOut)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
        {
            return false;
        }

        static const std::array<uint32_t, 256> table = []
        {
            std::array<uint32_t, 256> values{};
            for (uint32_t i = 0; i < values.size(); ++i)
            {
                uint32_t value = i;
                for (uint32_t bit = 0; bit < 8; ++bit)
                {
                    value = (value & 1u) ? (0xEDB88320u ^ (value >> 1u)) : (value >> 1u);
                }
                values[i] = value;
            }
            return values;
        }();

        uint32_t crc = 0xFFFFFFFFu;
        std::array<uint8_t, 16 * 1024> buffer{};
        while (file.good())
        {
            file.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize count = file.gcount();
            for (std::streamsize i = 0; i < count; ++i)
            {
                crc = table[(crc ^ buffer[static_cast<size_t>(i)]) & 0xFFu] ^ (crc >> 8u);
            }
        }
        if (file.bad())
        {
            return false;
        }
        crcOut = ~crc;
        return true;
    }

    void pushDispatchPc(uint32_t pc)
    {
        DispatchHistory &h = g_dispatchHistory;
        h.pcs[h.next] = pc;
        h.next = (h.next + 1u) % static_cast<uint32_t>(h.pcs.size());
        if (h.next == 0u)
        {
            h.wrapped = true;
        }
    }

    std::string formatDispatchHistory()
    {
        const DispatchHistory &h = g_dispatchHistory;
        const uint32_t count = h.wrapped ? static_cast<uint32_t>(h.pcs.size()) : h.next;
        if (count == 0u)
        {
            return "(empty)";
        }

        std::ostringstream oss;
        bool first = true;
        for (uint32_t i = 0u; i < count; ++i)
        {
            const uint32_t idx = (h.next + h.pcs.size() - count + i) % static_cast<uint32_t>(h.pcs.size());
            if (!first)
            {
                oss << " -> ";
            }
            first = false;
            oss << "0x" << std::hex << h.pcs[idx];
        }
        return oss.str();
    }

    uint32_t selectExceptionVector(const R5900Context *ctx, bool tlbRefill)
    {
        if (ctx->cop0_status & COP0_STATUS_BEV)
        {
            return EXCEPTION_VECTOR_BOOT;
        }
        return tlbRefill ? EXCEPTION_VECTOR_TLB_REFILL : EXCEPTION_VECTOR_GENERAL;
    }

    void seedVu0IdleSuccess(R5900Context *ctx)
    {
        if (!ctx)
        {
            return;
        }

        ctx->vu0_clip_flags = 0;
        ctx->vu0_clip_flags2 = 0;
        ctx->vu0_mac_flags = 0;
        ctx->vu0_status = 0;
        ctx->vu0_q = 1.0f;
        ctx->vu0_r = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));
        ctx->vu0_vpu_stat = 0;
        ctx->vu0_vpu_stat2 = 0;
    }

    void copyVu0ContextToState(const R5900Context *ctx, VU1State &state)
    {
        std::memset(&state, 0, sizeof(state));

        for (uint32_t i = 0; i < 32u; ++i)
        {
            _mm_storeu_ps(state.vf[i], ctx->vu0_vf[i]);
        }
        for (uint32_t i = 0; i < 16u; ++i)
        {
            state.vi[i] = static_cast<int16_t>(ctx->vi[i]);
        }

        _mm_storeu_ps(state.acc, ctx->vu0_acc);
        state.q = ctx->vu0_q;
        state.p = ctx->vu0_p;
        state.i = ctx->vu0_i;
        alignas(16) uint32_t rWords[4]{};
        _mm_storeu_si128(reinterpret_cast<__m128i *>(rWords), _mm_castps_si128(ctx->vu0_r));
        state.r = 0x3F800000u | (rWords[0] & 0x007FFFFFu);
        state.pc = ctx->vu0_pc;
        state.mac = ctx->vu0_mac_flags;
        state.clip = ctx->vu0_clip_flags;
        state.status = ctx->vu0_status;
        state.itop = ctx->vu0_itop;
        state.dBitEnabled = (ctx->vu0_fbrst & (1u << 2)) != 0u;
        state.tBitEnabled = (ctx->vu0_fbrst & (1u << 3)) != 0u;

        state.vf[0][0] = 0.0f;
        state.vf[0][1] = 0.0f;
        state.vf[0][2] = 0.0f;
        state.vf[0][3] = 1.0f;
        state.vi[0] = 0;
    }

    void copyVu0StateToContext(const VU1State &state, R5900Context *ctx)
    {
        for (uint32_t i = 0; i < 32u; ++i)
        {
            ctx->vu0_vf[i] = _mm_loadu_ps(state.vf[i]);
        }
        for (uint32_t i = 0; i < 16u; ++i)
        {
            ctx->vi[i] = static_cast<uint16_t>(state.vi[i]);
        }

        ctx->vu0_acc = _mm_loadu_ps(state.acc);
        ctx->vu0_q = state.q;
        ctx->vu0_p = state.p;
        ctx->vu0_i = state.i;
        ctx->vu0_r = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(state.r)));
        ctx->vu0_mac_flags = state.mac;
        ctx->vu0_clip_flags = state.clip;
        ctx->vu0_clip_flags2 = state.clip;
        ctx->vu0_status = static_cast<uint16_t>(state.status);
        ctx->vu0_itop = state.itop;
        ctx->vu0_pc = state.pc;
        ctx->vu0_tpc = state.pc;
        ctx->vu0_vpu_stat = (ctx->vu0_vpu_stat & 0xFF00u) | (state.stoppedByD ? (1u << 1) : 0u) | (state.stoppedByT ? (1u << 2) : 0u);
        ctx->vu0_vpu_stat2 = 0;

        ctx->vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
        ctx->vi[0] = 0;
    }

    void raiseCop0Exception(R5900Context *ctx, uint32_t exceptionCode, bool tlbRefill = false)
    {
        if (ctx->in_delay_slot)
        {
            ctx->cop0_epc = ctx->branch_pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~COP0_CAUSE_EXCCODE_MASK) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK) |
                              COP0_CAUSE_BD;
        }
        else
        {
            ctx->cop0_epc = ctx->pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~(COP0_CAUSE_EXCCODE_MASK | COP0_CAUSE_BD)) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK);
        }

        ctx->cop0_status |= COP0_STATUS_EXL;
        ctx->pc = selectExceptionVector(ctx, tlbRefill);
        ctx->in_delay_slot = false;
    }

    std::filesystem::path normalizeAbsolutePath(const std::filesystem::path &path)
    {
        if (path.empty())
        {
            return {};
        }

#if defined(PLATFORM_VITA)
        const std::string generic = path.generic_string();
        const std::size_t colon = generic.find(':');
        if (colon != std::string::npos && colon != 0u)
        {
            const std::size_t slash = generic.find_first_of("/\\");
            if (slash == std::string::npos || colon < slash)
            {
                return path.lexically_normal();
            }
        }
#endif

        std::error_code ec;
        const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
        if (ec)
        {
            return path.lexically_normal();
        }
        return absolute.lexically_normal();
    }

    PS2Runtime::IoPaths &runtimeIoPaths()
    {
        static PS2Runtime::IoPaths paths = []()
        {
            PS2Runtime::IoPaths defaults;
            std::error_code ec;
            const std::filesystem::path cwd = std::filesystem::current_path(ec);
            defaults.elfDirectory = ec ? std::filesystem::path(".") : cwd.lexically_normal();
            defaults.hostRoot = defaults.elfDirectory;
            defaults.cdRoot = defaults.elfDirectory;
            defaults.mcRoot = defaults.elfDirectory / "mc0";
            return defaults;
        }();

        return paths;
    }

    std::string readGuestPrintableString(const uint8_t *rdram, uint32_t addr, size_t maxLen)
    {
        std::string out;
        if (!rdram || maxLen == 0)
        {
            return out;
        }

        out.reserve(std::min<size_t>(maxLen, 64));
        for (size_t i = 0; i < maxLen; ++i)
        {
            const char ch = static_cast<char>(rdram[(addr + static_cast<uint32_t>(i)) & PS2_RAM_MASK]);
            if (ch == '\0')
            {
                break;
            }
            if (ch >= 0x20 && ch < 0x7F)
            {
                out.push_back(ch);
            }
            else
            {
                out.push_back('.');
            }
        }
        return out;
    }
}

// [legendia] docs/plan.md 1c: with the SDL3 host, the GPU GS presents to its own swapchain (g_gpuPresents) and the software
// GS shows its frames with SDL's renderer. The latest latched frame is kept for screenshots.
static bool g_gpuPresents = false;
static std::vector<uint8_t> g_lastFrame;
static uint32_t g_lastFrameWidth = 0u, g_lastFrameHeight = 0u;

static void ShowFrame(Texture2D &tex, const uint8_t *rgba, uint32_t width, uint32_t height)
{
#if PS2X_HOST_SDL3
    (void)tex;
    if (rgba && width && height)
    {
        g_lastFrame.assign(rgba, rgba + static_cast<size_t>(width) * height * 4u);
        g_lastFrameWidth = width;
        g_lastFrameHeight = height;
    }
    if (!g_gpuPresents)
        host::presentCpuFrame(rgba, width, height);
#else
    (void)width;
    (void)height;
    UpdateTexture(tex, rgba);
#endif
}

static void UploadFrame(Texture2D &tex, PS2Runtime *rt, uint32_t &outWidth, uint32_t &outHeight)
{
    static uint64_t s_lastPresentationTick = std::numeric_limits<uint64_t>::max();
    static bool s_hasLatchedInitialFrame = false;
    static uint32_t s_lastDisplayFbp = std::numeric_limits<uint32_t>::max();
    static uint32_t s_lastSourceFbp = std::numeric_limits<uint32_t>::max();
    static bool s_lastPreferred = false;
    static uint32_t s_lastWidth = 0u;
    static uint32_t s_lastHeight = 0u;
    static bool s_hasUploadedFrame = false;
    static std::vector<uint8_t> s_scratch;
    static std::vector<uint8_t> s_uploadBuffer(DEFAULT_FB_SIZE, 0u);

    const uint64_t currentTick = rt->eeScheduler().currentVSyncTick();
    // PS2X_PERF_LOG=1 prints guest vblanks/s against host frames/s every 5 s, so a
    // scripted run's log shows where the game drops below full speed. The same line counts
    // all-black frames latched for display (a black flash a player reports is one of these)
    // and the host audio ring's underruns and latency drops (audible as skips or crackle).
    static const bool s_perfLog = std::getenv("PS2X_PERF_LOG") != nullptr;
    static uint32_t s_blackFrames = 0u;
    static uint64_t s_lastBlackTick = 0u;
    static uint32_t s_lastBlackDisplayFbp = 0u;
    static uint32_t s_lastBlackSourceFbp = 0u;
    {
        if (s_perfLog)
        {
            static auto s_lastReport = std::chrono::steady_clock::now();
            static uint64_t s_lastTick = currentTick;
            static uint32_t s_hostFrames = 0u;
            static uint64_t s_lastUnderruns = 0u;
            static uint64_t s_lastAudioDrops = 0u;
            static uint64_t s_lastPushed = 0u;
            ++s_hostFrames;
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - s_lastReport).count();
            // PS2X_PERF_INTERVAL=<seconds> shortens the window (to see where in a slow stretch the time goes).
            static const double s_interval = []
            {
                const char *v = std::getenv("PS2X_PERF_INTERVAL");
                const double d = v ? std::atof(v) : 0.0;
                return d > 0.0 ? d : 5.0;
            }();
            if (elapsed >= s_interval)
            {
                const uint64_t underruns = spu2AudioUnderruns();
                const uint64_t audioDrops = spu2AudioLatencyDroppedFrames();
                const uint64_t pushed = spu2AudioPushedFrames();
                const uint64_t slowFrames = spu2AudioSlowFrames();
                const uint64_t fastFrames = spu2AudioFastFrames();
                static uint64_t s_lastSlow = 0, s_lastFast = 0;
                const Spu2FrameRing::RateStats rate = spu2AudioRateStats();
                std::fprintf(stderr,
                             "[perf] vsync=%llu guest_vps=%.1f host_fps=%.1f black_frames=%u last_black(tick=%llu dispfbp=0x%x srcfbp=0x%x) audio_rate=%.0f audio_underruns=+%llu audio_dropped_frames=+%llu audio_slow=%.0f%% audio_fast=%.0f%% audio_rate_range=%.2f..%.2f%% audio_rate_travel=%.1f%%/s\n",
                             static_cast<unsigned long long>(currentTick),
                             static_cast<double>(currentTick - s_lastTick) / elapsed,
                             static_cast<double>(s_hostFrames) / elapsed,
                             s_blackFrames,
                             static_cast<unsigned long long>(s_lastBlackTick),
                             s_lastBlackDisplayFbp,
                             s_lastBlackSourceFbp,
                             static_cast<double>(pushed - s_lastPushed) / elapsed,
                             static_cast<unsigned long long>(underruns - s_lastUnderruns),
                             static_cast<unsigned long long>(audioDrops - s_lastAudioDrops),
                             100.0 * static_cast<double>(slowFrames - s_lastSlow) / (48000.0 * elapsed),
                             100.0 * static_cast<double>(fastFrames - s_lastFast) / (48000.0 * elapsed),
                             (static_cast<double>(rate.minPpm) - 1e6) / 1e4, (static_cast<double>(rate.maxPpm) - 1e6) / 1e4,
                             static_cast<double>(rate.travelPpm) / 1e4 / elapsed);
                {
                    // [legendia] How often the EE dispatcher is re-entered by a C++ throw (thread switches, waits,
                    // interrupt handler invocations), per second.
                    extern std::atomic<uint64_t> g_legendiaEeThrows[5];
                    static uint64_t s_lastThrows[5] = {};
                    uint64_t now5[5];
                    for (int i = 0; i < 5; ++i)
                        now5[i] = g_legendiaEeThrows[i].load(std::memory_order_relaxed);
                    std::fprintf(stderr, "[perf] ee_throws/s start=%.0f switch=%.0f invoke=%.0f invokeseq=%.0f block=%.0f\n",
                                 (now5[0] - s_lastThrows[0]) / elapsed, (now5[1] - s_lastThrows[1]) / elapsed,
                                 (now5[2] - s_lastThrows[2]) / elapsed, (now5[3] - s_lastThrows[3]) / elapsed,
                                 (now5[4] - s_lastThrows[4]) / elapsed);
                    for (int i = 0; i < 5; ++i)
                        s_lastThrows[i] = now5[i];
                }
                {
                    // [legendia] The checkpoint's room (ps2_memory.h): full decisions and rooms opened per second, and
                    // folds that checkpointFast refused (a bug in the room if ever above 0).
                    extern std::atomic<uint64_t> g_eeCpSlowCount, g_eeCpArmCount, g_eeCpFoldFailCount;
                    static uint64_t s_last[3] = {};
                    const uint64_t now3[3] = {g_eeCpSlowCount.load(std::memory_order_relaxed),
                                              g_eeCpArmCount.load(std::memory_order_relaxed),
                                              g_eeCpFoldFailCount.load(std::memory_order_relaxed)};
                    {
                        // [legendia] Hitches as the player sees them (gs_parallel_backend.cpp present()).
                        extern std::atomic<uint64_t> g_legendiaPresentMaxUs, g_legendiaPresentLate;
                        static uint64_t s_lastLate = 0;
                        const uint64_t late = g_legendiaPresentLate.load(std::memory_order_relaxed);
                        std::fprintf(stderr, "[perf] present max_ms=%.1f late25=+%llu\n",
                                     1e-3 * static_cast<double>(g_legendiaPresentMaxUs.exchange(0, std::memory_order_relaxed)),
                                     static_cast<unsigned long long>(late - s_lastLate));
                        s_lastLate = late;
                    }
                    std::fprintf(stderr, "[perf] ee_cp/s slow=%.0f rooms=%.0f fold_fail=+%llu\n",
                                 (now3[0] - s_last[0]) / elapsed, (now3[1] - s_last[1]) / elapsed,
                                 static_cast<unsigned long long>(now3[2] - s_last[2]));
                    for (int i = 0; i < 3; ++i)
                        s_last[i] = now3[i];
                }
                s_lastSlow = slowFrames;
                s_lastFast = fastFrames;
                s_lastReport = now;
                s_lastTick = currentTick;
                s_hostFrames = 0u;
                s_blackFrames = 0u;
                s_lastUnderruns = underruns;
                s_lastAudioDrops = audioDrops;
                s_lastPushed = pushed;
            }
        }
    }
    const bool needsLatch = !s_hasLatchedInitialFrame || currentTick != s_lastPresentationTick;
    if (needsLatch)
    {
        rt->gsUnsynced().latchHostPresentationFrame();
        s_lastPresentationTick = currentTick;
        s_hasLatchedInitialFrame = true;
    }
    else if (s_hasUploadedFrame)
    {
        outWidth = (s_lastWidth != 0u) ? s_lastWidth : FB_WIDTH;
        outHeight = (s_lastHeight != 0u) ? s_lastHeight : DEFAULT_DISPLAY_HEIGHT;
        return;
    }

    s_scratch.clear();
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    bool usedPreferredDisplaySource = false;
    if (!rt->gsUnsynced().copyLatchedHostPresentationFrame(s_scratch,
                                                   width,
                                                   height,
                                                   &displayFbp,
                                                   &sourceFbp,
                                                   &usedPreferredDisplaySource))
    {
        // [legendia] With the GPU GS presenting itself there is never a latched CPU frame: this ran every guest vblank,
        // filling and copying two 1.3 MB magenta images that nothing shows (2.8 % of the main thread). The image is
        // made once, and with the GPU presenting it is passed on once (the screenshot copy keeps it).
        static std::vector<uint8_t> s_blank;
        static bool s_blankShown = false;
        if (s_blank.empty())
        {
            Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, MAGENTA);
            s_blank.assign(static_cast<const uint8_t *>(blank.data),
                           static_cast<const uint8_t *>(blank.data) + static_cast<size_t>(FB_WIDTH) * FB_HEIGHT * 4u);
            UnloadImage(blank);
        }
        if (!(g_gpuPresents && s_blankShown))
            ShowFrame(tex, s_blank.data(), FB_WIDTH, FB_HEIGHT);
        s_blankShown = true;
        outWidth = FB_WIDTH;
        outHeight = DEFAULT_DISPLAY_HEIGHT;
        s_lastWidth = outWidth;
        s_lastHeight = outHeight;
        s_hasUploadedFrame = true;
        return;
    }

    if (s_perfLog && needsLatch && !s_scratch.empty() && width != 0u && height != 0u)
    {
        bool allBlack = true;
        const size_t rowBytes = static_cast<size_t>(width) * 4u;
        for (uint32_t y = 0; y < height && allBlack; ++y)
        {
            const uint8_t *row = s_scratch.data() + static_cast<size_t>(y) * rowBytes;
            if (static_cast<size_t>(y) * rowBytes + rowBytes > s_scratch.size())
                break;
            for (uint32_t x = 0; x < width; ++x)
            {
                if (row[x * 4u] != 0u || row[x * 4u + 1u] != 0u || row[x * 4u + 2u] != 0u)
                {
                    allBlack = false;
                    break;
                }
            }
        }
        if (allBlack)
        {
            ++s_blackFrames;
            s_lastBlackTick = currentTick;
            s_lastBlackDisplayFbp = displayFbp;
            s_lastBlackSourceFbp = sourceFbp;
        }
    }

    PS2_IF_AGRESSIVE_LOGS({
        static uint32_t s_uploadDebugCount = 0u;
        if (s_uploadDebugCount < 128u ||
            displayFbp != s_lastDisplayFbp ||
            sourceFbp != s_lastSourceFbp ||
            usedPreferredDisplaySource != s_lastPreferred ||
            width != s_lastWidth ||
            height != s_lastHeight)
        {
            std::cout << "[frame:upload] idx=" << s_uploadDebugCount
                      << " tick=" << currentTick
                      << " displayFbp=" << displayFbp
                      << " sourceFbp=" << sourceFbp
                      << " size=" << width << "x" << height
                      << " preferred=" << static_cast<uint32_t>(usedPreferredDisplaySource ? 1u : 0u)
                      << std::endl;
        }
        ++s_uploadDebugCount;
    });
    s_lastDisplayFbp = displayFbp;
    s_lastSourceFbp = sourceFbp;
    s_lastPreferred = usedPreferredDisplaySource;
    s_lastWidth = width;
    s_lastHeight = height;

    std::fill(s_uploadBuffer.begin(), s_uploadBuffer.end(), 0u);
    if (!s_scratch.empty() && width != 0u && height != 0u)
    {
        const uint32_t copyWidth = std::min<uint32_t>(width, FB_WIDTH);
        const uint32_t copyHeight = std::min<uint32_t>(height, FB_HEIGHT);
        const size_t srcRowBytes = static_cast<size_t>(width) * 4u;
        const size_t dstRowBytes = static_cast<size_t>(FB_WIDTH) * 4u;
        const size_t copyRowBytes = static_cast<size_t>(copyWidth) * 4u;
        for (uint32_t y = 0; y < copyHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * srcRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * dstRowBytes;
            if (srcOffset + copyRowBytes > s_scratch.size() ||
                dstOffset + copyRowBytes > s_uploadBuffer.size())
            {
                break;
            }
            std::memcpy(s_uploadBuffer.data() + dstOffset, s_scratch.data() + srcOffset, copyRowBytes);
        }
    }

#if PS2X_HOST_SDL3
    ShowFrame(tex, s_scratch.data(), width, height); // the latched frame at its own size
#else
    ShowFrame(tex, s_uploadBuffer.data(), width, height);
#endif
    outWidth = width;
    outHeight = height;
    s_hasUploadedFrame = true;
}

// [legendia] IOP thread (PS2X_IOP_THREAD=1). The IOP used to run inside the EE thread at every batch of EE time
// (EeScheduler::flushIopCycles), in lockstep: its work and its cache misses were the EE thread's. Here each batch runs
// on its own thread while the EE goes on with the next one, deterministically:
// - The batch's input is fixed when it is handed over: the EE time granted and the vblank the IOP sees.
// - What the IOP sends to the EE meanwhile (SIF0 entries with their DMAC interrupt, SIF register writes) is kept in
//   order by the host adapter and applied on the EE thread at the next sync point, as is the run-ahead time the batch
//   returns. A sync point is the next batch, or any EE call into the IOP (the wrappers below call iopSync first).
// - So the IOP's state seen by any EE call is exactly the serial one; only its effects reach the EE up to one batch
//   later. The batch is larger than the serial one (the thread hand-over is paid per batch).
// The thread spins briefly for the next batch, then sleeps on the counter (WaitOnAddress), so it takes no core idle.
namespace
{
    thread_local bool t_onIopWorker = false;
    thread_local uint64_t t_iopWorkerVsync = 0u;

}

bool ps2OnIopWorkerThread() noexcept
{
    return t_onIopWorker;
}

struct PS2Runtime::IopWorker
{
    explicit IopWorker(PS2Runtime &runtime) : rt(runtime)
    {
        thread = std::thread([this]() { loop(); });
    }
    ~IopWorker()
    {
        stop.store(true, std::memory_order_seq_cst);
        posted.fetch_add(1u, std::memory_order_seq_cst);
        posted.notify_all();
        if (thread.joinable())
            thread.join();
    }

    void loop()
    {
        extern void legendiaNameThread(const wchar_t *name);
        legendiaNameThread(L"legendia IOP");
        t_onIopWorker = true;
        // Pauses before sleeping (PS2X_IOP_THREAD_SPIN, measurement): a short spin catches a batch handed over soon
        // after the last one without a wake-up; longer would keep a core busy between batches.
        static const int s_spin = []() { const char *v = std::getenv("PS2X_IOP_THREAD_SPIN"); return v ? std::atoi(v) : 2000; }();
        uint32_t seen = 0u;
        for (;;)
        {
            uint32_t p = posted.load(std::memory_order_acquire);
            for (int i = 0; p == seen && i < s_spin; ++i)
            {
                _mm_pause();
                p = posted.load(std::memory_order_acquire);
            }
            while (p == seen)
            {
                sleeping.store(true, std::memory_order_seq_cst);
                if (posted.load(std::memory_order_seq_cst) == seen)
                    posted.wait(seen, std::memory_order_seq_cst);
                sleeping.store(false, std::memory_order_relaxed);
                p = posted.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire))
                return;
            seen = p;
            {
                std::lock_guard<std::mutex> lock(runMutex);
                t_iopWorkerVsync = jobVsync;
                rt.runIopBatch(jobCycles);
                jobAhead = rt.m_iopSubsystem->takeRunAheadEeCycles();
                ++batches;
            }
            done.store(seen, std::memory_order_release);
        }
    }

    PS2Runtime &rt;
    std::thread thread;
    std::atomic<uint32_t> posted{0u};
    std::atomic<uint32_t> done{0u};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> stop{false};
    std::mutex runMutex; // held while a batch runs: readers on other threads (debug panel, dumps) take it
    // Written by the EE before posting, read by the worker after.
    uint64_t jobCycles = 0u;
    uint64_t jobVsync = 0u;
    // Written by the worker before `done`, read by the EE after.
    uint64_t jobAhead = 0u;
    uint64_t batches = 0u;
    // EE side.
    bool inFlight = false;
    uint64_t aheadCollected = 0u;
    uint64_t waits = 0u;
    uint64_t serialBatches = 0u, serialCycles = 0u, threadBatches = 0u, threadCycles = 0u, reportedAt = 0u;
};

void PS2Runtime::iopSync() const noexcept
{
    iopQuiesce();
    if (m_iopWorker && !t_onIopWorker)
        m_iopHost->flushDeferred();
}

void PS2Runtime::iopQuiesce() const noexcept
{
    IopWorker *w = m_iopWorker.get();
    if (!w || t_onIopWorker)
        return;
    if (w->inFlight)
    {
        const uint32_t target = w->posted.load(std::memory_order_relaxed);
        if (w->done.load(std::memory_order_acquire) != target)
        {
            ++w->waits;
            for (uint32_t i = 0; w->done.load(std::memory_order_acquire) != target; ++i)
            {
                if (i < 4000u)
                    _mm_pause();
                else
                    std::this_thread::yield();
            }
        }
        w->inFlight = false;
        w->aheadCollected += w->jobAhead;
    }
}

uint64_t PS2Runtime::iopViewVSyncTick() const noexcept
{
    if (t_onIopWorker)
        return t_iopWorkerVsync;
    return m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
}

PS2Runtime::PS2Runtime()
{
    m_iopHost = std::make_unique<PS2IopHostAdapter>(*this);
    m_iopSubsystem = std::make_unique<ps2x::iop::IopSubsystem>(*m_iopHost);
    if (const char *v = std::getenv("PS2X_IOP_THREAD"); v && v[0] == '1')
    {
        m_iopWorker = std::make_unique<IopWorker>(*this);
        std::fprintf(stderr, "[iop thread] on, batch %llu EE cycles\n", static_cast<unsigned long long>(EeScheduler::s_iopBatchEeCycles));
    }

    m_eeScheduler = std::make_unique<EeScheduler>(*this);

    // Assign rather than memset: R5900Context's constructor zeroes itself and
    // then applies the COP0 reset values, which a memset here would discard.
    m_cpuContext = R5900Context{};

    // R0 is always zero in MIPS
    m_cpuContext.r[0] = _mm_set1_epi32(0);
    m_cpuContext.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
    m_cpuContext.vu0_q = 1.0f;
    m_cpuContext.vu0_r = _mm_castsi128_ps(_mm_set1_epi32(0x3F800000));

    // Stack pointer (SP) and global pointer (GP) will be set by the loaded ELF

    m_loadedModules.clear();
    m_guestHeapBlocks.clear();
    m_guestHeapBase = kRuntimeHeapBase;
    m_guestHeapEnd = kRuntimeHeapBase;
    m_guestHeapLimit = kRuntimeHeapEnd;
    m_guestHeapSuggestedBase = kGuestHeapDefaultBase;
    m_guestHeapConfigured = false;
    m_gameHeapBase = kGuestHeapDefaultBase;
    m_gameHeapLimit = kGuestHeapHardLimit;
    m_gameHeapConfigured = false;
    m_asyncCallbackStackFloor = kRuntimeCallbackStackBase;
    m_asyncCallbackStackTop = kRuntimeCallbackStackEnd;
}

void PS2Runtime::setDebugUiCallbacks(DebugUiCallback initCallback,
                                     DebugUiCallback drawCallback,
                                     DebugUiCallback shutdownCallback,
                                     void *userData)
{
    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }

    m_debugUiInitCallback = initCallback;
    m_debugUiDrawCallback = drawCallback;
    m_debugUiShutdownCallback = shutdownCallback;
    m_debugUiUserData = userData;
}

PS2Runtime::~PS2Runtime()
{
    try
    {
        requestStop();
        m_iopWorker.reset();
        m_iopSubsystem.reset();
        m_iopHost.reset();
#if defined(PLATFORM_VITA)
        m_audioBackend.stopAll();
        m_audioBackend.setAudioReady(false);
#else
        if (IsAudioDeviceReady())
        {
            CloseAudioDevice();
            m_audioBackend.setAudioReady(false);
        }
#endif
        if (m_debugUiInitialized && m_debugUiShutdownCallback)
        {
            m_debugUiShutdownCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = false;
        }

        if (IsWindowReady())
        {
            CloseWindow();
        }

        m_loadedModules.clear();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: unknown" << std::endl;
    }
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModule(std::string_view path, const void *arguments, uint32_t argumentSize)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModule(path, arguments, argumentSize);
}

ps2x::iop::ModuleLoadResult PS2Runtime::loadIopModuleBuffer(uint32_t guestAddress, const void *arguments, uint32_t argumentSize)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->loadModuleBuffer(guestAddress, arguments, argumentSize);
}

bool PS2Runtime::stopIopModule(int32_t moduleId, int32_t *result)
{
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, m_memory.getRDRAM());
    return m_iopSubsystem->stopModule(moduleId, result);
}

ps2x::iop::RpcAbi PS2Runtime::selectIopRpcAbi(const ps2x::iop::RpcAbiRequest &request) const
{
    iopSync();
    return m_iopSubsystem->selectRpcAbi(request);
}

int32_t PS2Runtime::findIopModuleByAddress(uint32_t iopAddress) const noexcept
{
    iopSync();
    return m_iopSubsystem->findModuleByAddress(iopAddress);
}

bool PS2Runtime::canBindIopRpc(uint32_t sid) const noexcept
{
    iopSync();
    return m_iopSubsystem->canBindRpc(sid);
}

ps2x::iop::RpcResult PS2Runtime::handleIopRpc(uint8_t *rdram, R5900Context *ctx, ps2x::iop::RpcRequest request)
{
    iopSync();
    auto scope = m_iopHost->enterCall(ctx, rdram);
    request.callToken = scope.token();
    return m_iopSubsystem->handleRpc(request);
}

void PS2Runtime::notifyIopSifTransfer(uint8_t *rdram, const ps2x::iop::SifTransfer &transfer)
{
    {
        // [legendia] PS2X_RPC_LOG_FROM=<vblank>: EE -> IOP SIF DMA transfers from that vblank on.
        static const uint64_t s_from = std::getenv("PS2X_RPC_LOG_FROM") ? std::strtoull(std::getenv("PS2X_RPC_LOG_FROM"), nullptr, 10) : UINT64_MAX;
        const uint64_t vb = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
        if (vb >= s_from && transfer.phase == ps2x::iop::SifTransferPhase::AfterCopy)
            std::fprintf(stderr, "[sif ee->iop] vblank=%llu src=0x%x dst=0x%x size=0x%x kind=%d\n", static_cast<unsigned long long>(vb),
                         transfer.sourceAddress, transfer.destinationAddress, transfer.size, static_cast<int>(transfer.kind));
    }
    iopSync();
    auto scope = m_iopHost->enterCall(nullptr, rdram);
    m_iopSubsystem->onSifTransfer(transfer);
    // [legendia] IOP thread: a request now waits at the IOP, so the next batches run serially (advanceIopEeCycles).
    if (m_iopWorker && m_eeScheduler && m_iopSubsystem->sifBusy())
        m_eeScheduler->setIopBatchEeCycles(EeScheduler::kIopBatchEeCycles);
}

void PS2Runtime::advanceIopEeCycles(uint64_t eeCycles, bool eeIdle) noexcept
{
    if (IopWorker *w = m_iopWorker.get())
    {
        iopSync();
        if (const uint64_t tick = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u; tick / 600u != w->reportedAt)
        {
            // Every 600 vblanks: how the EE's time was split between batches on the IOP thread and batches run here.
            w->reportedAt = tick / 600u;
            const double total = static_cast<double>(w->serialCycles + w->threadCycles);
            std::fprintf(stderr, "[iop thread] vblank=%llu on thread %.1f%% of IOP time (%llu batches), here %.1f%% (%llu batches), EE waited %llu times\n",
                         static_cast<unsigned long long>(tick), total > 0.0 ? 100.0 * w->threadCycles / total : 0.0,
                         static_cast<unsigned long long>(w->threadBatches), total > 0.0 ? 100.0 * w->serialCycles / total : 0.0,
                         static_cast<unsigned long long>(w->serialBatches), static_cast<unsigned long long>(w->waits));
            w->serialBatches = w->serialCycles = w->threadBatches = w->threadCycles = w->waits = 0u;
        }
        // The batch runs here, on the EE thread and exactly as without the thread (the serial batch size), when the
        // EE is waiting on the IOP anyway: it is idle, or a request it sent is still with the IOP's servers (an RPC,
        // a CD read). Handed over, the reply would reach the EE a batch later; thousands of such round trips made
        // the loads take longer. Also when the IOP reboot is pending: the reset reinitialises services that call
        // EE-side code (mcserv's sceMcInit through the host), which only the EE thread may run.
        if (eeIdle || m_iopRebootPendingCycles != 0u || m_iopSubsystem->sifBusy())
        {
            runIopBatch(eeCycles);
            w->aheadCollected += m_iopSubsystem->takeRunAheadEeCycles();
            ++w->serialBatches;
            w->serialCycles += eeCycles;
            if (m_eeScheduler)
                m_eeScheduler->setIopBatchEeCycles(m_iopSubsystem->sifBusy() ? EeScheduler::kIopBatchEeCycles : EeScheduler::s_iopBatchEeCycles);
            return;
        }
        ++w->threadBatches;
        w->threadCycles += eeCycles;
        if (m_eeScheduler)
            m_eeScheduler->setIopBatchEeCycles(EeScheduler::s_iopBatchEeCycles);
        w->jobCycles = eeCycles;
        w->jobVsync = m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0u;
        w->inFlight = true;
        w->posted.fetch_add(1u, std::memory_order_seq_cst);
        if (w->sleeping.load(std::memory_order_seq_cst))
            w->posted.notify_one();
        return;
    }
    runIopBatch(eeCycles);
}

void PS2Runtime::runIopBatch(uint64_t eeCycles) noexcept
{
    // [legendia] An IOP reboot (the EE's SIF RESET command) takes time: the IOP runs nothing until it is done,
    // then boots fresh (its sifcmd raises SMFLAG again only then, after the EE has cleared it).
    if (m_iopRebootPendingCycles != 0u)
    {
        if (eeCycles < m_iopRebootPendingCycles)
        {
            m_iopRebootPendingCycles -= eeCycles;
            return;
        }
        eeCycles -= m_iopRebootPendingCycles;
        m_iopRebootPendingCycles = 0u;
        m_iopSubsystem->reset();
    }
    m_iopSubsystem->runEeCycles(eeCycles);
}

void PS2Runtime::scheduleIopReboot(uint64_t eeCycles) noexcept
{
    iopSync();
    m_iopRebootPendingCycles = std::max<uint64_t>(eeCycles, 1u);
}

uint64_t PS2Runtime::takeIopRunAheadEeCycles() noexcept
{
    if (IopWorker *w = m_iopWorker.get())
    {
        // What the batches finished so far returned (collected at the sync points); the batch in flight's comes later.
        const uint64_t ahead = w->aheadCollected;
        w->aheadCollected = 0u;
        return ahead;
    }
    return m_iopSubsystem->takeRunAheadEeCycles();
}

bool PS2Runtime::iopSifBusy() const noexcept
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->sifBusy();
}

bool PS2Runtime::takeIopResetRequest() noexcept
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->takeResetRequest();
}

void PS2Runtime::resetIop()
{
    iopSync();
    m_iopSubsystem->reset();
}

ps2x::iop::DebugSnapshot PS2Runtime::iopDebugSnapshot() const
{
    // Read from the debug panel's thread: not a sync point, so it waits only for the batch in flight to end.
    std::unique_lock<std::mutex> lock;
    if (m_iopWorker)
        lock = std::unique_lock<std::mutex>(m_iopWorker->runMutex);
    return m_iopSubsystem->debugSnapshot();
}

uint32_t PS2Runtime::allocateIopMemory(uint32_t size, uint32_t alignment)
{
    iopSync();
    return m_iopSubsystem ? m_iopSubsystem->allocateMemory(size, alignment) : 0u;
}

bool PS2Runtime::freeIopMemory(uint32_t address)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->freeMemory(address);
}

bool PS2Runtime::readIopMemory(uint32_t address, void *destination, size_t size) const
{
    iopQuiesce(); // also the hash and dump points: they must not change when the IOP's effects reach the EE
    return m_iopSubsystem && m_iopSubsystem->readMemory(address, destination, size);
}

bool PS2Runtime::writeIopMemory(uint32_t address, const void *source, size_t size)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->writeMemory(address, source, size);
}

bool PS2Runtime::zeroIopMemory(uint32_t address, size_t size)
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->zeroMemory(address, size);
}

bool PS2Runtime::isIopMemoryRange(uint32_t address, size_t size) const
{
    iopSync();
    return m_iopSubsystem && m_iopSubsystem->isMemoryRange(address, size);
}

uint8_t *g_legendiaRdramForDebug = nullptr; // [legendia] debug (PS2X_WATCH_STACK)
bool PS2Runtime::syncCoreSubsystems()
{
    uint8_t *const rdram = m_memory.getRDRAM();
    g_legendiaRdramForDebug = rdram;
    uint8_t *const gsVram = m_memory.getGSVRAM();
    if (!rdram || !gsVram)
    {
        return false;
    }

    if (m_boundRdram == rdram && m_boundGSVram == gsVram)
    {
        return true;
    }

    m_gs.init(gsVram, static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &m_memory.gs());
    legendia_shadow::start(m_gs, m_memory, m_memory.getVU1Code()); // [legendia] frame interpolation
    m_gifArbiter.setProcessPacketFn([this](const uint8_t *data, uint32_t size)
                                    {
                                        // [legendia] PS2X_RAM_HASH_EVERY also hashes the stream of GIF packets the GS gets (PATH1-3,
                                        // in arrival order), so runs can be compared on their graphics input too.
                                        extern uint64_t g_legendiaGsStreamHash;
                                        static const bool s_hash = std::getenv("PS2X_RAM_HASH_EVERY") != nullptr;
                                        if (s_hash && legendia_interp::target() != legendia_interp::Target::Shadow)
                                        {
                                            uint64_t h = g_legendiaGsStreamHash;
                                            for (uint32_t i = 0; i < size; ++i)
                                                h = (h ^ data[i]) * 1099511628211ull;
                                            g_legendiaGsStreamHash = h;
                                        }
                                        m_memory.checkFeedOwner("GS packet");
                                        m_gs.processGIFPacket(data, size); });
    m_memory.setGifArbiter(&m_gifArbiter);
    m_memory.setGifModelCallback([this](const uint8_t *data, uint32_t size, const uint8_t *packet, uint32_t packetBytes)
                                 {
                                     m_memory.checkFeedOwner("GS model packet");
                                     m_gs.processModelPacket(data, size, packet, packetBytes); });
    m_memory.setVu1ModelCallback([this](bool strips, const uint8_t *data, uint32_t n)
                                 { m_vu1.modelItem(strips, data, n, m_memory.getVU1Data(), &m_memory); });
    m_memory.setVu1WatchCallback([this](bool lights)
                                 { m_vu1.modelTouched(lights); });
    // [legendia] VU1 runs a microprogram until its E bit. The budget only guards against runaway programs;
    // 65536 cut off long ones (e.g. the battle's 4 KB program at 0x2088), losing the rest of their output.
    static constexpr uint32_t kVu1CycleBudget = 4u * 1024u * 1024u;
    m_memory.setVu1MscalCallback([this](uint32_t startPC, uint32_t top, uint32_t itop)
                                 {
                                     // [legendia] On the feed thread the EE context is not touched: FBRST comes from when the
                                     // job was queued, and the gate only queues jobs whose VPU_STAT effect is nil (D/T stops off,
                                     // D/T bits clear), so the write-back below is skipped there.
                                     const bool onFeed = m_memory.onFeedThread();
                                     R5900Context *cpuContext = nullptr;
                                     if (!onFeed)
                                     {
                                         cpuContext = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                                         if (!cpuContext)
                                             cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onFeed ? m_memory.feedJobFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     const uint64_t cyclesBefore = m_vu1.state().cycles;
                                     extern uint64_t g_legendiaVu1KickHash;
                                     // [legendia] PS2X_VU1_VERIFY=1: run the program first on copies (interpreter state and VU
                                     // data memory, XGKICK packets hashed instead of sent), then for real, and compare.
                                     // The candidate is the compiled path (stage 2 traces, handing over to the interpreter
                                     // with the timing graph); the reference is the plain interpreter.
                                     static const bool s_verify = std::getenv("PS2X_VU1_VERIFY") != nullptr;
                                     // [legendia] PS2X_VU1_COMPILED=0 runs every program in the interpreter.
                                     static const bool s_compiled = !(std::getenv("PS2X_VU1_COMPILED") && std::getenv("PS2X_VU1_COMPILED")[0] == '0');
                                     struct Vu1Result
                                     {
                                         VU1State state{};
                                         uint64_t cycles = 0u;
                                         uint64_t kick = 0u;
                                         std::vector<uint8_t> mem;
                                     };
                                     Vu1Result candidateResult;
                                     if (s_verify)
                                     {
                                         extern bool g_legendiaVu1SuppressKick;
                                         auto candidate = std::make_unique<VU1Interpreter>(m_vu1);
                                         candidate->setTimingMemo(true); // the candidate under test: compiled traces + timing graph
                                         candidate->setCompiled(s_compiled);
                                         candidateResult.mem.assign(m_memory.getVU1Data(), m_memory.getVU1Data() + PS2_VU1_DATA_SIZE);
                                         g_legendiaVu1KickHash = 0u;
                                         g_legendiaVu1SuppressKick = true;
                                         candidate->execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE, candidateResult.mem.data(), PS2_VU1_DATA_SIZE,
                                                            m_gs, &m_memory, startPC, top, itop, kVu1CycleBudget);
                                         g_legendiaVu1SuppressKick = false;
                                         candidateResult.state = candidate->state();
                                         candidateResult.cycles = candidate->state().cycles - cyclesBefore;
                                         candidateResult.kick = g_legendiaVu1KickHash;
                                     }
                                     g_legendiaVu1KickHash = 0u;
                                     // [legendia] PS2X_VU1_MEMO=0 turns the timing graph off (the verify reference always runs without it).
                                     static const bool s_memo = !(std::getenv("PS2X_VU1_MEMO") && std::getenv("PS2X_VU1_MEMO")[0] == '0');
                                     m_vu1.setTimingMemo(s_memo && !s_verify);
                                     const bool deps = vu1DepsBegin();
                                     m_vu1.setCompiled(s_compiled && !s_verify && !deps);
                                     const bool shadow = legendia_shadow::active() && !std::getenv("PS2X_INTERP_NOVU1");
                                     if (shadow && m_memory.consumeShadowResync())
                                         legendia_shadow::syncState(m_vu1.state()); // before this program
                                     {
                                         legendia_interp::ScopedTarget target(shadow ? legendia_interp::Target::Main
                                                                                     : legendia_interp::Target::Both);
                                         const auto t0 = vu1TimeBegin();
                                         const uint64_t depsCycles0 = m_vu1.state().cycles;
                                         m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                       m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                       m_gs, &m_memory, startPC, top, itop, kVu1CycleBudget);
                                         vu1TimeEnd(t0);
                                         if (deps)
                                             vu1DepsEnd(0u, startPC, m_vu1.state(), top, itop, m_vu1.state().cycles - depsCycles0);
                                     }
                                     if (shadow)
                                         runVu1Shadow(startPC, top, itop, false);
                                     if (s_verify)
                                     {
                                         static uint64_t s_checked = 0u, s_bad = 0u;
                                         const VU1State &r = m_vu1.state();
                                         const VU1State &c = candidateResult.state;
                                         const char *what = nullptr;
                                         if (std::memcmp(r.vf, c.vf, sizeof(r.vf)) != 0) what = "vf";
                                         else if (std::memcmp(r.vi, c.vi, sizeof(r.vi)) != 0) what = "vi";
                                         else if (std::memcmp(r.acc, c.acc, sizeof(r.acc)) != 0) what = "acc";
                                         else if (std::memcmp(&r.q, &c.q, 4) != 0 || std::memcmp(&r.p, &c.p, 4) != 0 || std::memcmp(&r.i, &c.i, 4) != 0) what = "q/p/i";
                                         else if (r.mac != c.mac || r.clip != c.clip || ((r.status ^ c.status) & legendiaVu1StatusObservableMask()) != 0u) what = "flags";
                                         else if (r.pc != c.pc) what = "end pc";
                                         else if (m_vu1.state().cycles - cyclesBefore != candidateResult.cycles) what = "cycles";
                                         else if (std::memcmp(m_memory.getVU1Data(), candidateResult.mem.data(), PS2_VU1_DATA_SIZE) != 0) what = "VU data memory";
                                         else if (g_legendiaVu1KickHash != candidateResult.kick) what = "XGKICK packets";
                                         ++s_checked;
                                         if (what && s_bad++ < 20)
                                             std::cerr << "[vu1 verify] MISMATCH (" << what << ") program #" << s_checked << " start=0x" << std::hex << startPC << std::dec << std::endl;
                                         if ((s_checked % 20000u) == 0u)
                                             std::cerr << "[vu1 verify] checked=" << s_checked << " mismatches=" << s_bad << std::endl;
                                     }
                                     {
                                         // [legendia] PS2X_VU1_TRACE=<n>: one line per VU1 program for the first n programs
                                         // (start, cycles, end pc, hashes of registers, VU data memory and XGKICK packets),
                                         // to compare interpreter changes and recompiled programs exactly.
                                         static const uint64_t s_traceMax = std::getenv("PS2X_VU1_TRACE") ? std::strtoull(std::getenv("PS2X_VU1_TRACE"), nullptr, 10) : 0u;
                                         static uint64_t s_traced = 0u;
                                         static FILE *s_trace = s_traceMax ? std::fopen("vu1trace.txt", "w") : nullptr;
                                         if (s_trace && s_traced < s_traceMax)
                                         {
                                             auto fnv = [](const void *data, size_t size, uint64_t h)
                                             {
                                                 const uint8_t *p = static_cast<const uint8_t *>(data);
                                                 for (size_t i = 0; i < size; ++i)
                                                     h = (h ^ p[i]) * 1099511628211ull;
                                                 return h;
                                             };
                                             const VU1State &st = m_vu1.state();
                                             uint64_t regs = 1469598103934665603ull;
                                             regs = fnv(st.vf, sizeof(st.vf), regs);
                                             regs = fnv(st.vi, sizeof(st.vi), regs);
                                             regs = fnv(st.acc, sizeof(st.acc), regs);
                                             regs = fnv(&st.q, sizeof(st.q), regs);
                                             regs = fnv(&st.p, sizeof(st.p), regs);
                                             regs = fnv(&st.i, sizeof(st.i), regs);
                                             regs = fnv(&st.mac, sizeof(st.mac), regs);
                                             regs = fnv(&st.clip, sizeof(st.clip), regs);
                                             regs = fnv(&st.status, sizeof(st.status), regs);
                                             const uint64_t mem = fnv(m_memory.getVU1Data(), PS2_VU1_DATA_SIZE, 1469598103934665603ull);
                                             std::fprintf(s_trace, "%llu start=%04x cycles=%llu end=%04x regs=%016llx mem=%016llx kick=%016llx\n",
                                                          static_cast<unsigned long long>(s_traced), startPC,
                                                          static_cast<unsigned long long>(st.cycles - cyclesBefore), st.pc,
                                                          static_cast<unsigned long long>(regs), static_cast<unsigned long long>(mem),
                                                          static_cast<unsigned long long>(g_legendiaVu1KickHash));
                                             if (++s_traced == s_traceMax)
                                                 std::fflush(s_trace);
                                         }
                                     }
                                     {
                                         static int s_vu1Log = 0; // [legendia] debug trace
                                         static const bool s_vu1LogOn = std::getenv("PS2X_VU1_LOG") != nullptr; // [legendia] not per program
                                         if (s_vu1LogOn && s_vu1Log++ < 64)
                                             std::cerr << "[vu1:mscal] start=0x" << std::hex << startPC << " top=0x" << top
                                                       << " itop=0x" << itop << " endPc=0x" << m_vu1.state().pc << std::dec
                                                       << " cycles=" << (m_vu1.state().cycles - cyclesBefore)
                                                       << " ebit=" << m_vu1.state().ebit << " D=" << m_vu1.state().stoppedByD
                                                       << " T=" << m_vu1.state().stoppedByT << std::endl;
                                     }
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                         (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                         (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                         (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    m_memory.setVu1MscntCallback([this](uint32_t top, uint32_t itop)
                                 {
                                     // [legendia] On the feed thread the EE context is not touched: FBRST comes from when the
                                     // job was queued, and the gate only queues jobs whose VPU_STAT effect is nil (D/T stops off,
                                     // D/T bits clear), so the write-back below is skipped there.
                                     const bool onFeed = m_memory.onFeedThread();
                                     R5900Context *cpuContext = nullptr;
                                     if (!onFeed)
                                     {
                                         cpuContext = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                                         if (!cpuContext)
                                             cpuContext = &m_cpuContext;
                                     }
                                     const uint32_t fbrst = onFeed ? m_memory.feedJobFbrst() : cpuContext->vu0_fbrst;
                                     m_vu1.state().dBitEnabled = (fbrst & (1u << 10)) != 0u;
                                     m_vu1.state().tBitEnabled = (fbrst & (1u << 11)) != 0u;
                                     // [legendia] MSCNT continues the stopped program; it runs through the compiled traces
                                     // too (when the pipeline is empty) and PS2X_VU1_VERIFY checks it in lockstep like MSCAL.
                                     static const bool s_verify = std::getenv("PS2X_VU1_VERIFY") != nullptr;
                                     static const bool s_compiled = !(std::getenv("PS2X_VU1_COMPILED") && std::getenv("PS2X_VU1_COMPILED")[0] == '0');
                                     static const bool s_memo = !(std::getenv("PS2X_VU1_MEMO") && std::getenv("PS2X_VU1_MEMO")[0] == '0');
                                     extern uint64_t g_legendiaVu1KickHash;
                                     extern bool g_legendiaVu1SuppressKick;
                                     const uint64_t cyclesBefore = m_vu1.state().cycles;
                                     std::unique_ptr<VU1Interpreter> candidate;
                                     std::vector<uint8_t> candidateMem;
                                     uint64_t candidateKick = 0u;
                                     if (s_verify)
                                     {
                                         candidate = std::make_unique<VU1Interpreter>(m_vu1);
                                         candidate->setTimingMemo(true);
                                         candidate->setCompiled(s_compiled);
                                         candidateMem.assign(m_memory.getVU1Data(), m_memory.getVU1Data() + PS2_VU1_DATA_SIZE);
                                         g_legendiaVu1KickHash = 0u;
                                         g_legendiaVu1SuppressKick = true;
                                         candidate->resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE, candidateMem.data(), PS2_VU1_DATA_SIZE,
                                                           m_gs, &m_memory, top, itop, kVu1CycleBudget);
                                         g_legendiaVu1SuppressKick = false;
                                         candidateKick = g_legendiaVu1KickHash;
                                     }
                                     g_legendiaVu1KickHash = 0u;
                                     m_vu1.setTimingMemo(s_memo && !s_verify);
                                     const bool deps = vu1DepsBegin();
                                     m_vu1.setCompiled(s_compiled && !s_verify && !deps);
                                     const bool shadow = legendia_shadow::active() && !std::getenv("PS2X_INTERP_NOVU1");
                                     if (shadow && m_memory.consumeShadowResync())
                                         legendia_shadow::syncState(m_vu1.state());
                                     {
                                         legendia_interp::ScopedTarget target(shadow ? legendia_interp::Target::Main
                                                                                     : legendia_interp::Target::Both);
                                         const auto t0 = vu1TimeBegin();
                                         const uint64_t depsCycles0 = m_vu1.state().cycles;
                                         const uint32_t depsPc = m_vu1.state().pc;
                                         m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                                      m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                                      m_gs, &m_memory, top, itop, kVu1CycleBudget);
                                         vu1TimeEnd(t0);
                                         if (deps)
                                             vu1DepsEnd(1u, depsPc, m_vu1.state(), top, itop, m_vu1.state().cycles - depsCycles0);
                                     }
                                     if (shadow)
                                         runVu1Shadow(0u, top, itop, true);
                                     if (candidate)
                                     {
                                         static uint64_t s_checked = 0u, s_bad = 0u;
                                         const VU1State &r = m_vu1.state();
                                         const VU1State &c = candidate->state();
                                         const char *what = nullptr;
                                         if (std::memcmp(r.vf, c.vf, sizeof(r.vf)) != 0) what = "vf";
                                         else if (std::memcmp(r.vi, c.vi, sizeof(r.vi)) != 0) what = "vi";
                                         else if (std::memcmp(r.acc, c.acc, sizeof(r.acc)) != 0) what = "acc";
                                         else if (std::memcmp(&r.q, &c.q, 4) != 0 || std::memcmp(&r.p, &c.p, 4) != 0 || std::memcmp(&r.i, &c.i, 4) != 0) what = "q/p/i";
                                         else if (r.mac != c.mac || r.clip != c.clip || ((r.status ^ c.status) & legendiaVu1StatusObservableMask()) != 0u) what = "flags";
                                         else if (r.pc != c.pc || r.stoppedByD != c.stoppedByD || r.stoppedByT != c.stoppedByT) what = "end pc";
                                         else if (r.cycles - cyclesBefore != c.cycles - cyclesBefore) what = "cycles";
                                         else if (std::memcmp(m_memory.getVU1Data(), candidateMem.data(), PS2_VU1_DATA_SIZE) != 0) what = "VU data memory";
                                         else if (g_legendiaVu1KickHash != candidateKick) what = "XGKICK packets";
                                         ++s_checked;
                                         if (what && s_bad++ < 20)
                                             std::cerr << "[vu1 mscnt verify] MISMATCH (" << what << ") program #" << s_checked << " pc=0x" << std::hex << r.pc << std::dec << std::endl;
                                         if ((s_checked % 20000u) == 0u)
                                             std::cerr << "[vu1 mscnt verify] checked=" << s_checked << " mismatches=" << s_bad << std::endl;
                                     }
                                     if (cpuContext)
                                         cpuContext->vu0_vpu_stat =
                                         (cpuContext->vu0_vpu_stat & ~0x0600u) |
                                         (m_vu1.state().stoppedByD ? 0x0200u : 0u) |
                                         (m_vu1.state().stoppedByT ? 0x0400u : 0u); });
    // [legendia] The VIF1/GIF feed (VIF1, VU1, PATH1-3 and the GS frontend) on its own thread, on unless
    // PS2X_VU1_THREAD=0 (PS2Memory::syncFeed). A job may run asynchronously only when its effect on the EE context is known in
    // advance: VU1 D/T stops disabled in FBRST and the D/T bits of VPU_STAT clear (then a program leaves them
    // clear). Off while PS2X_VU1_VERIFY runs (the verifier uses global hashes serially).
    m_memory.setFeedGate([this](uint32_t &fbrst)
                         {
                             R5900Context *ctx = m_eeScheduler ? m_eeScheduler->currentContext() : nullptr;
                             if (!ctx)
                                 ctx = &m_cpuContext;
                             fbrst = ctx->vu0_fbrst;
                             return (fbrst & 0x0C00u) == 0u && (ctx->vu0_vpu_stat & 0x0600u) == 0u; });
    {
        const char *v = std::getenv("PS2X_VU1_THREAD");
        if (!(v && v[0] == '0') && std::getenv("PS2X_VU1_VERIFY") == nullptr) // on unless PS2X_VU1_THREAD=0
            m_memory.startFeedThread();
    }
    resetIop();
    m_vu0.reset();
    m_vu1.reset();

    m_boundRdram = rdram;
    m_boundGSVram = gsVram;
    return true;
}

namespace
{
    // [legendia] Pad recording and replay, keyed by the guest vblank at which the game reads the pad, so a replay
    // feeds the game the same input at the same game time whatever the host speed.
    //   PS2X_PAD_RECORD=<file>  writes "<vblank> <buttons> <rx> <ry> <lx> <ly> [<poll>]" (hex) whenever what the game
    //                           reads changes (from boot; start from the same memory card to replay it). <poll> is the
    //                           pad read within that vblank (written when not 0): the IOP's pad driver can read more
    //                           than once per vblank, and a change between two reads must replay at the same read.
    //   PS2X_PAD_REPLAY=<file>  the game reads the recorded state instead of the host's until the recording's last
    //                           line, then the host's input (and PS2X_AUTOPAD/PADCTL) again.
    // A recording with the header line "# reads=game" was made with the pad looked at when the game reads it
    // (ps2x/iop/host_pad.h padReadsByGame), and plays back that way; one without it was made with one look a vblank
    // by the pad driver, and plays back that way. PS2X_PAD_READS=vblank|game (debug) chooses otherwise.
    PS2Runtime *g_padRecordRuntime = nullptr;
    std::mutex g_padRecordMutex;
    std::FILE *g_padRecordFile = nullptr;
    uint64_t g_padRecordLast = UINT64_MAX;
    struct PadReplayEntry
    {
        uint64_t vblank;
        uint32_t poll; // read within the vblank (older recordings: the entry's order within its vblank)
        ps2x::iop::HostPadState state;
    };
    std::vector<PadReplayEntry> g_padReplay;
    size_t g_padReplayIndex = 0;
    bool g_padReplayByGame = false; // the recording's header says so
    bool g_padReplayEnded = false;
    uint64_t g_padPollVblank = UINT64_MAX; // the vblank of the last pad read, and the reads within it
    uint32_t g_padPollIndex = 0;

    bool padEntryDue(const PadReplayEntry &e, uint64_t vblank, uint32_t poll)
    {
        return e.vblank < vblank || (e.vblank == vblank && e.poll <= poll);
    }

    uint64_t packPad(const ps2x::iop::HostPadState &s)
    {
        return s.buttons | (uint64_t(s.rx) << 16) | (uint64_t(s.ry) << 24) | (uint64_t(s.lx) << 32) | (uint64_t(s.ly) << 40);
    }

    void padRecordHook(ps2x::iop::HostPadState &state)
    {
        const uint64_t vblank = g_padRecordRuntime->iopViewVSyncTick(); // [legendia] the IOP's view (IOP thread)
        std::lock_guard<std::mutex> lock(g_padRecordMutex);
        if (vblank != g_padPollVblank)
        {
            g_padPollVblank = vblank;
            g_padPollIndex = 0u;
        }
        else
            ++g_padPollIndex;
        if (!g_padReplay.empty() && !g_padReplayEnded)
        {
            while (g_padReplayIndex + 1 < g_padReplay.size() && padEntryDue(g_padReplay[g_padReplayIndex + 1], vblank, g_padPollIndex))
                ++g_padReplayIndex;
            if (vblank >= g_padReplay.back().vblank)
            {
                g_padReplayEnded = true;
                std::fprintf(stderr, "[pad replay] vblank %llu: end of the recording, host input from here\n",
                             static_cast<unsigned long long>(vblank));
            }
            else if (padEntryDue(g_padReplay[g_padReplayIndex], vblank, g_padPollIndex))
                state = g_padReplay[g_padReplayIndex].state;
            else
                state = ps2x::iop::HostPadState{};
        }
        if (g_padRecordFile)
        {
            const uint64_t packed = packPad(state);
            if (packed != g_padRecordLast)
            {
                g_padRecordLast = packed;
                std::fprintf(g_padRecordFile, "%llu %04x %02x %02x %02x %02x", static_cast<unsigned long long>(vblank),
                             state.buttons, state.rx, state.ry, state.lx, state.ly);
                if (g_padPollIndex != 0u)
                    std::fprintf(g_padRecordFile, " %x", g_padPollIndex);
                std::fputc('\n', g_padRecordFile);
                std::fflush(g_padRecordFile);
            }
        }
    }

    // [legendia] Emulated RTC (ps2x/iop/host_clock.h): the start time plus guest vblanks at 60000/1001 Hz.
    std::time_t g_rtcStart = 0;
    std::time_t guestClock()
    {
        const uint64_t vblanks = g_padRecordRuntime ? g_padRecordRuntime->iopViewVSyncTick() : 0u;
        return g_rtcStart + static_cast<std::time_t>(vblanks * 1001u / 60000u);
    }

    void setupPadRecording(PS2Runtime *runtime)
    {
        g_padRecordRuntime = runtime;
        // The RTC's start: a replay's recorded one, else PS2X_RTC_START=<unix seconds>, else the host clock now.
        g_rtcStart = std::time(nullptr);
        if (const char *v = std::getenv("PS2X_RTC_START"); v && *v)
            g_rtcStart = static_cast<std::time_t>(std::strtoll(v, nullptr, 10));
        if (const char *path = std::getenv("PS2X_PAD_REPLAY"); path && path[0])
        {
            if (std::FILE *f = std::fopen(path, "r"))
            {
                char line[128];
                while (std::fgets(line, sizeof(line), f))
                {
                    long long rtc = 0;
                    if (std::strncmp(line, "# reads=game", 12) == 0)
                    {
                        g_padReplayByGame = true;
                        continue;
                    }
                    if (std::sscanf(line, "# rtc=%lld", &rtc) == 1)
                    {
                        g_rtcStart = static_cast<std::time_t>(rtc);
                        continue;
                    }
                    unsigned long long v = 0;
                    unsigned int b = 0, rx = 0, ry = 0, lx = 0, ly = 0, poll = 0;
                    const int fields = line[0] != '#' ? std::sscanf(line, "%llu %x %x %x %x %x %x", &v, &b, &rx, &ry, &lx, &ly, &poll) : 0;
                    if (fields >= 6)
                    {
                        // Without a poll field: the entry's order within its vblank (older recordings).
                        if (fields < 7)
                        {
                            poll = 0u;
                            for (auto it = g_padReplay.rbegin(); it != g_padReplay.rend() && it->vblank == v; ++it)
                                poll = std::max(poll, it->poll + 1u);
                        }
                        ps2x::iop::HostPadState st;
                        st.buttons = static_cast<uint16_t>(b);
                        st.rx = static_cast<uint8_t>(rx);
                        st.ry = static_cast<uint8_t>(ry);
                        st.lx = static_cast<uint8_t>(lx);
                        st.ly = static_cast<uint8_t>(ly);
                        g_padReplay.push_back({v, poll, st});
                    }
                }
                std::fclose(f);
            }
            std::fprintf(stderr, "[pad replay] %zu entries from %s, last at vblank %llu\n", g_padReplay.size(), path,
                         static_cast<unsigned long long>(g_padReplay.empty() ? 0 : g_padReplay.back().vblank));
        }
        bool byGame = g_padReplay.empty() || g_padReplayByGame;
        if (const char *v = std::getenv("PS2X_PAD_READS"); v && v[0])
            byGame = v[0] == 'g';
        ps2x::iop::setPadReadsByGame(byGame);
        std::fprintf(stderr, "[pad] the input is looked at %s\n", byGame ? "when the game reads it" : "once a vblank");
        if (const char *path = std::getenv("PS2X_PAD_RECORD"); path && path[0])
        {
            g_padRecordFile = std::fopen(path, "w");
            if (g_padRecordFile)
                std::fprintf(g_padRecordFile, "# legendia pad recording: vblank buttons rx ry lx ly\n# rtc=%lld\n%s",
                             static_cast<long long>(g_rtcStart), byGame ? "# reads=game\n" : "");
            std::fprintf(stderr, "[pad record] %s %s\n", g_padRecordFile ? "writing" : "cannot write", path);
        }
        if (g_padRecordFile || !g_padReplay.empty())
            ps2x::iop::setHostPadHook(&padRecordHook);
        ps2x::iop::setGuestClock(&guestClock);
        ps2x::iop::setDiscReadHook(&texrep::noteDiscRead); // [legendia] (gs/pc/texpack/preload.h)
        std::fprintf(stderr, "[rtc] start=%lld\n", static_cast<long long>(g_rtcStart));
    }
}

// [legendia] The EE pad stubs (Kernel/Stubs/Pad.cpp) read the host pad too; they go through the same recording.
void legendiaApplyPadHook(ps2x::iop::HostPadState &state)
{
    if (g_padRecordFile || !g_padReplay.empty())
        padRecordHook(state);
}

bool PS2Runtime::initialize(const char *title)
{
    try
    {
        setupPadRecording(this); // [legendia]
        if (!m_memory.initialize())
        {
            std::cerr << "Failed to initialize PS2 memory" << std::endl;
            return false;
        }

        if (!syncCoreSubsystems())
        {
            std::cerr << "Failed to bind runtime core subsystems" << std::endl;
            return false;
        }
#if defined(PLATFORM_VITA)
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title); // raylib vita does not support audio
#else
        // [legendia] PS2X_HEADLESS=1: hidden window and muted audio for automated test runs.
        const char *headlessEnv = std::getenv("PS2X_HEADLESS");
        const bool headless = headlessEnv && headlessEnv[0] != '\0' && headlessEnv[0] != '0';
#if PS2X_HOST_SDL3
        // [legendia] docs/plan.md 1c: the window and input are SDL3's (the GPU GS presents to its own swapchain on it);
        // raylib is only the audio device here.
        if (!host::init(title, HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, headless))
            return false;
#else
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | (headless ? FLAG_WINDOW_HIDDEN : 0));
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title);
        SetExitKey(KEY_NULL); // [legendia] Esc is mapped to Circle; don't let raylib close the window on it
#endif
        InitAudioDevice();
        if (headless)
            SetMasterVolume(0.0f);
        m_audioBackend.setAudioReady(IsAudioDeviceReady());
#endif
#if PS2X_HOST_SDL3
        // [legendia] The debug UI (rlImGui) draws into raylib's window, which the SDL3 host does not have; it is not
        // available here until it is moved to Dear ImGui's SDL3/Vulkan backends (docs/journal/graphics.md
        // "Phase 1c: own Vulkan swapchain, SDL3 host").
        if (m_debugUiInitCallback)
            std::fprintf(stderr, "[host] debug UI not available with the SDL3 host\n");
        if (false)
#else
        SetTargetFPS(60);
        if (m_debugUiInitCallback)
#endif
        {
            m_debugUiInitCallback(*this, m_debugUiUserData);
            m_debugUiInitialized = true;
        }

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed to initialize PS2 runtime: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "Failed to initialize PS2 runtime: unknown exception" << std::endl;
    }

    return false;
}

bool PS2Runtime::loadELF(const std::string &elfPath)
{
    configureIoPathsFromElf(elfPath);

    std::ifstream file(elfPath, std::ios::binary);
    if (!file)
    {
        std::cerr << "Failed to open ELF file: " << elfPath << std::endl;
        return false;
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < static_cast<std::streamoff>(sizeof(ElfHeader)))
    {
        std::cerr << "ELF file is too small: " << elfPath << std::endl;
        return false;
    }
    file.seekg(0, std::ios::beg);

    ElfHeader header{};
    if (!file.read(reinterpret_cast<char *>(&header), sizeof(header)))
    {
        std::cerr << "Failed to read ELF header from: " << elfPath << std::endl;
        return false;
    }

    if (header.magic != ELF_MAGIC)
    {
        std::cerr << "Invalid ELF magic number" << std::endl;
        return false;
    }

    if (header.elf_class != 1u || header.endianness != 1u)
    {
        std::cerr << "Unsupported ELF format (expected 32-bit little-endian)." << std::endl;
        return false;
    }

    if (header.machine != EM_MIPS || header.type != ET_EXEC)
    {
        std::cerr << "Not a MIPS executable ELF file" << std::endl;
        return false;
    }

    if (header.phnum != 0u && header.phentsize < sizeof(ProgramHeader))
    {
        std::cerr << "Unsupported ELF program-header entry size: " << header.phentsize << std::endl;
        return false;
    }

    const uint64_t programHeaderTableEnd =
        static_cast<uint64_t>(header.phoff) +
        static_cast<uint64_t>(header.phnum) * static_cast<uint64_t>(header.phentsize);
    if (programHeaderTableEnd > static_cast<uint64_t>(fileSize))
    {
        std::cerr << "ELF program-header table is out of range." << std::endl;
        return false;
    }

    m_cpuContext.pc = header.entry;
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);

    uint32_t maxLoadedRdramEnd = kGuestHeapDefaultBase;
    uint32_t moduleBase = std::numeric_limits<uint32_t>::max();
    uint32_t moduleEnd = 0u;
    bool loadedAnySegment = false;

    for (uint16_t i = 0; i < header.phnum; i++)
    {
        const uint64_t phOffset =
            static_cast<uint64_t>(header.phoff) +
            static_cast<uint64_t>(i) * static_cast<uint64_t>(header.phentsize);
        if (phOffset + sizeof(ProgramHeader) > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF program header " << i << " is out of range." << std::endl;
            return false;
        }

        ProgramHeader ph{};
        file.seekg(static_cast<std::streamoff>(phOffset), std::ios::beg);
        if (!file.read(reinterpret_cast<char *>(&ph), sizeof(ph)))
        {
            std::cerr << "Failed to read ELF program header " << i << std::endl;
            return false;
        }

        if (ph.type != PT_LOAD || ph.memsz == 0u)
        {
            continue;
        }

        if (ph.filesz > ph.memsz)
        {
            std::cerr << "ELF segment " << i << " has filesz > memsz." << std::endl;
            return false;
        }

        const uint64_t segmentFileEnd = static_cast<uint64_t>(ph.offset) + static_cast<uint64_t>(ph.filesz);
        if (segmentFileEnd > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF segment " << i << " exceeds file bounds." << std::endl;
            return false;
        }

        const bool scratch =
            ph.vaddr >= PS2_SCRATCHPAD_BASE &&
            ph.vaddr < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE);

        uint32_t physAddr = 0u;
        try
        {
            physAddr = m_memory.translateAddress(ph.vaddr);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Failed to translate ELF segment " << i
                      << " virtual address 0x" << std::hex << ph.vaddr
                      << std::dec << ": " << e.what() << std::endl;
            return false;
        }
        const uint64_t regionSize = scratch ? static_cast<uint64_t>(PS2_SCRATCHPAD_SIZE)
                                            : static_cast<uint64_t>(PS2_RAM_SIZE);
        const uint64_t segmentMemEnd = static_cast<uint64_t>(physAddr) + static_cast<uint64_t>(ph.memsz);
        if (segmentMemEnd > regionSize)
        {
            std::cerr << "ELF segment " << i << " exceeds "
                      << (scratch ? "scratchpad" : "RDRAM")
                      << " bounds (vaddr=0x" << std::hex << ph.vaddr
                      << " memsz=0x" << ph.memsz << std::dec << ")." << std::endl;
            return false;
        }

        uint8_t *destBase = scratch ? m_memory.getScratchpad() : m_memory.getRDRAM();
        if (!destBase)
        {
            std::cerr << "ELF segment " << i << " has no destination memory backing." << std::endl;
            return false;
        }

        uint8_t *dest = destBase + physAddr;
        if (ph.filesz > 0u)
        {
            file.seekg(static_cast<std::streamoff>(ph.offset), std::ios::beg);
            ps2GuestHostWillWrite(dest, ph.filesz); // [legendia] DmaMirror
            if (!file.read(reinterpret_cast<char *>(dest), ph.filesz))
            {
                std::cerr << "Failed to read ELF segment " << i << " payload." << std::endl;
                return false;
            }
        }

        if (ph.memsz > ph.filesz)
        {
            std::memset(dest + ph.filesz, 0, ph.memsz - ph.filesz);
        }

        RUNTIME_LOG("Loading segment: 0x" << std::hex << ph.vaddr
                                          << " - 0x" << (static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz))
                                          << " (filesz: 0x" << ph.filesz
                                          << ", memsz: 0x" << ph.memsz << ")"
                                          << std::dec << std::endl);

        if (!scratch)
        {
            maxLoadedRdramEnd = std::max(maxLoadedRdramEnd, static_cast<uint32_t>(segmentMemEnd));
        }

        if (ph.flags & 0x1u) // PF_X
        {
            const uint64_t execEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.filesz);
            if (execEnd <= std::numeric_limits<uint32_t>::max())
            {
                m_memory.registerCodeRegion(ph.vaddr, static_cast<uint32_t>(execEnd));
            }
        }

        loadedAnySegment = true;
        moduleBase = std::min(moduleBase, ph.vaddr);
        const uint64_t segmentVirtualEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz);
        const uint32_t clampedVirtualEnd =
            (segmentVirtualEnd > std::numeric_limits<uint32_t>::max())
                ? std::numeric_limits<uint32_t>::max()
                : static_cast<uint32_t>(segmentVirtualEnd);
        moduleEnd = std::max(moduleEnd, clampedVirtualEnd);
    }

    if (!loadedAnySegment)
    {
        std::cerr << "ELF contains no loadable PT_LOAD segments." << std::endl;
        return false;
    }

    if (maxLoadedRdramEnd > PS2_RAM_SIZE)
    {
        maxLoadedRdramEnd = PS2_RAM_SIZE;
    }

    const uint32_t paddedEnd = (maxLoadedRdramEnd > (PS2_RAM_SIZE - kGuestHeapSafetyPad))
                                   ? PS2_RAM_SIZE
                                   : (maxLoadedRdramEnd + kGuestHeapSafetyPad);
    const uint32_t suggestedHeapBase = alignGuestHeapValue(paddedEnd, kGuestHeapDefaultAlignment);
    {
        std::lock_guard<std::mutex> lock(m_guestHeapMutex);
        if (!m_gameHeapConfigured)
        {
            // The game's heap until its crt0 calls SetupHeap: right after the loaded ELF.
            const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
            m_guestHeapSuggestedBase = std::min(suggestedHeapBase, hardLimit);
            m_gameHeapBase = m_guestHeapSuggestedBase;
            m_gameHeapLimit = hardLimit;
        }
    }

    LoadedModule module;
    module.name = elfPath.substr(elfPath.find_last_of("/\\") + 1);
    module.baseAddress = (moduleBase == std::numeric_limits<uint32_t>::max()) ? 0x00100000u : moduleBase;
    module.size = (moduleEnd > module.baseAddress) ? static_cast<size_t>(moduleEnd - module.baseAddress) : 0u;
    module.active = true;

    m_loadedModules.push_back(module);

    uint32_t elfCrc32 = 0u;
    const bool elfCrc32Valid = computeFileCrc32(elfPath, elfCrc32);
    if (!elfCrc32Valid)
    {
        std::cerr << "[ps2xIOP] failed to compute ELF CRC32 for '" << elfPath << "'" << std::endl;
    }
    ps2x::iop::GameIdentity identity;
    identity.elfName = module.name;
    identity.entryPoint = m_cpuContext.pc;
    identity.crc32 = elfCrc32;
    std::string romError;
    if (!m_romDevice.configure(identity, &romError))
    {
        std::cerr << "[ROM0] failed to configure profile: " << romError << std::endl;
        return false;
    }

    iopSync();
    m_iopSubsystem->reset();

    ps2_game_overrides::applyMatching(*this,
                                      elfPath,
                                      m_cpuContext.pc,
                                      elfCrc32,
                                      elfCrc32Valid);

    RUNTIME_LOG("ELF file loaded successfully. Entry point: 0x" << std::hex << m_cpuContext.pc << std::dec);
    return true;
}

const PS2Runtime::IoPaths &PS2Runtime::getIoPaths()
{
    return runtimeIoPaths();
}

void PS2Runtime::setIoPaths(const IoPaths &paths)
{
    IoPaths normalized = paths;
    normalized.elfPath = normalizeAbsolutePath(normalized.elfPath);
    normalized.elfDirectory = normalizeAbsolutePath(normalized.elfDirectory);
    normalized.hostRoot = normalizeAbsolutePath(normalized.hostRoot);
    normalized.cdRoot = normalizeAbsolutePath(normalized.cdRoot);
    normalized.mcRoot = normalizeAbsolutePath(normalized.mcRoot);
    normalized.cdImage = normalizeAbsolutePath(normalized.cdImage);

    if (normalized.elfDirectory.empty() && !normalized.elfPath.empty())
    {
        normalized.elfDirectory = normalized.elfPath.parent_path();
    }

    if (normalized.hostRoot.empty())
    {
        normalized.hostRoot = normalized.elfDirectory;
    }
    if (normalized.cdRoot.empty())
    {
        normalized.cdRoot = normalized.elfDirectory;
    }
    if (normalized.mcRoot.empty())
    {
        normalized.mcRoot = normalized.elfDirectory / "mc0";
    }

    runtimeIoPaths() = normalized;
}

void PS2Runtime::configureIoPathsFromElf(const std::string &elfPath)
{
    IoPaths paths = runtimeIoPaths();
    paths.elfPath = normalizeAbsolutePath(std::filesystem::path(elfPath));
    if (!paths.elfPath.empty())
    {
        paths.elfDirectory = paths.elfPath.parent_path();
    }

    if (!paths.elfDirectory.empty())
    {
        paths.hostRoot = paths.elfDirectory;
        paths.cdRoot = paths.elfDirectory;
        paths.mcRoot = paths.elfDirectory / "mc0";
    }
    // [legendia] PS2X_MC_DIR=<dir>/mc0: memory card 0 there (card 1 beside it), so scripted test runs neither read
    // nor write the player's cards next to the ELF.
    if (const char *mcDir = std::getenv("PS2X_MC_DIR"); mcDir && mcDir[0] != '\0')
        paths.mcRoot = std::filesystem::path(mcDir);

    setIoPaths(paths);
}

namespace
{
    bool generatedFunctionTableSlot(uint32_t address, uint32_t &slot)
    {
        if ((address & 3u) != 0u || g_ps2RecompiledFunctionTableSlotCount == 0u)
        {
            return false;
        }

        if (address < g_ps2RecompiledFunctionTableBase || address >= g_ps2RecompiledFunctionTableEnd)
        {
            return false;
        }

        const uint32_t offset = address - g_ps2RecompiledFunctionTableBase;
        slot = offset >> 2;
        return slot < g_ps2RecompiledFunctionTableSlotCount;
    }
}

extern bool g_ps2FunctionReplaced;
bool PS2Runtime::replaceFunction(uint32_t address, RecompiledFunction func)
{
    uint32_t slot = 0u;
    if (!generatedFunctionTableSlot(address, slot))
    {
        std::cerr << "[function-table] cannot replace guest PC 0x" << std::hex << address
                  << ": outside generated dense table [0x" << g_ps2RecompiledFunctionTableBase
                  << ", 0x" << g_ps2RecompiledFunctionTableEnd << ")"
                  << std::dec << std::endl;
        return false;
    }

    g_ps2RecompiledFunctionTable[slot] = func;
    g_ps2DirectCallsOff = true; // [legendia] see callDirect
    g_ps2FunctionReplaced = true; // [legendia] see eeTransferCheck
    return true;
}

// [legendia] A native function at a guest address the generated code has no entry for: where a thread goes on after
// a checkpoint inside a function taken over as PC code (legendia/model_draw.cpp). Unlike replaceFunction it changes
// no entry of the game's, so the direct calls stay.
bool PS2Runtime::addNativeEntry(uint32_t address, RecompiledFunction func)
{
    uint32_t slot = 0u;
    if (!generatedFunctionTableSlot(address, slot) || g_ps2RecompiledFunctionTable[slot] != nullptr)
        return false;
    g_ps2RecompiledFunctionTable[slot] = func;
    return true;
}

bool PS2Runtime::registerFunction(uint32_t address, RecompiledFunction func)
{
    return replaceFunction(address, func);
}

bool PS2Runtime::hasFunction(uint32_t address) const
{
    uint32_t slot = 0u;
    return generatedFunctionTableSlot(address, slot) && g_ps2RecompiledFunctionTable[slot] != nullptr;
}

const char *describeGuestBranchKind(PS2Runtime::GuestBranchKind kind)
{
    switch (kind)
    {
    case PS2Runtime::GuestBranchKind::DirectJump:
        return "DirectJump";
    case PS2Runtime::GuestBranchKind::DirectCall:
        return "DirectCall";
    case PS2Runtime::GuestBranchKind::IndirectJump:
        return "IndirectJump";
    case PS2Runtime::GuestBranchKind::IndirectCall:
        return "IndirectCall";
    case PS2Runtime::GuestBranchKind::Return:
        return "Return";
    default:
        return "Unknown";
    }
}

PS2Runtime::RecompiledFunction PS2Runtime::lookupFunction(uint32_t address)
{
    pushDispatchPc(address);

    uint32_t slot = 0u;
    if (generatedFunctionTableSlot(address, slot))
    {
        RecompiledFunction fn = g_ps2RecompiledFunctionTable[slot];
        if (fn != nullptr)
        {
            return fn;
        }
    }

    std::cerr << "Error: No exact recompiled function for guest PC 0x" << std::hex << address
              << " tableBase=0x" << g_ps2RecompiledFunctionTableBase
              << " tableEnd=0x" << g_ps2RecompiledFunctionTableEnd
              << " codeRegion=" << (m_memory.isCodeAddress(address) ? "yes" : "no")
              << " trace=" << formatDispatchHistory()
              << std::dec << std::endl;

    static RecompiledFunction missingFunction = [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t badPc = ctx->pc;
        runtime->reportMissingFunction(rdram,
                                       ctx,
                                       badPc,
                                       0u,
                                       PS2Runtime::GuestBranchKind::IndirectJump,
                                       "dispatch");
    };

    return missingFunction;
}

void PS2Runtime::setMissingFunctionPolicy(MissingFunctionPolicy policy)
{
    m_missingFunctionPolicy.store(static_cast<uint32_t>(policy), std::memory_order_release);
}

PS2Runtime::MissingFunctionPolicy PS2Runtime::missingFunctionPolicy() const
{
    return static_cast<MissingFunctionPolicy>(m_missingFunctionPolicy.load(std::memory_order_acquire));
}

void PS2Runtime::resetMissingFunctionReportOnce()
{
    m_missingFunctionReports.store(0u, std::memory_order_release);
}

void PS2Runtime::reportMissingFunction(uint8_t *rdram,
                                       R5900Context *ctx,
                                       uint32_t targetPc,
                                       uint32_t sourcePc,
                                       GuestBranchKind kind,
                                       const char *debugName)
{
    const MissingFunctionPolicy policy = missingFunctionPolicy();
    // One line per distinct failure is what a play log needs; a game that keeps hitting missing
    // targets after the first would otherwise hide every later one, so report the first few.
    constexpr uint32_t kMaxMissingFunctionReports = 16u;
    const uint32_t reportIndex = m_missingFunctionReports.fetch_add(1u, std::memory_order_acq_rel);
    const bool firstReport = reportIndex < kMaxMissingFunctionReports;
    const bool breakOnce = reportIndex == 0u;

    const uint32_t pc = ctx->pc;
    const uint32_t ra = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0));
    const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0));
    const uint32_t gp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[28], 0));
    const uint32_t a0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0));
    const uint32_t a1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0));
    const uint32_t a2 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0));
    const uint32_t a3 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0));
    const uint32_t s0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[16], 0));
    const uint32_t s1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[17], 0));
    const uint32_t v0 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0));
    const uint32_t v1 = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0));

    auto readGuestU32At = [rdram](uint32_t addr, uint32_t &out) -> bool
    {
        // TODO this !rdram exist only because of test fix those test later
        if (!rdram || addr > PS2_RAM_SIZE - sizeof(uint32_t))
        {
            out = 0u;
            return false;
        }

        std::memcpy(&out, rdram + addr, sizeof(uint32_t));
        return true;
    };

    auto readGuestU32Offset = [&readGuestU32At](uint32_t base, uint32_t offset, uint32_t &out) -> bool
    {
        if (base > PS2_RAM_SIZE - sizeof(uint32_t) || offset > PS2_RAM_SIZE - sizeof(uint32_t) - base)
        {
            out = 0u;
            return false;
        }

        return readGuestU32At(base + offset, out);
    };

    uint32_t a0Word0 = 0u;
    uint32_t a0Word4 = 0u;
    uint32_t a0Word8 = 0u;
    uint32_t a0WordC = 0u;
    const bool a0Readable =
        readGuestU32Offset(a0, 0x00u, a0Word0) &&
        readGuestU32Offset(a0, 0x04u, a0Word4) &&
        readGuestU32Offset(a0, 0x08u, a0Word8) &&
        readGuestU32Offset(a0, 0x0cu, a0WordC);

    uint32_t s0Word0 = 0u;
    uint32_t s0Word4 = 0u;
    uint32_t s0Word8 = 0u;
    uint32_t s0WordC = 0u;
    const bool s0Readable =
        readGuestU32Offset(s0, 0x00u, s0Word0) &&
        readGuestU32Offset(s0, 0x04u, s0Word4) &&
        readGuestU32Offset(s0, 0x08u, s0Word8) &&
        readGuestU32Offset(s0, 0x0cu, s0WordC);

    uint32_t recordWord0 = 0u;
    uint32_t recordWord4 = 0u;
    uint32_t recordWord8 = 0u;
    uint32_t recordWordC = 0u;
    const bool recordReadable =
        s0Readable && s0Word4 != 0u &&
        readGuestU32Offset(s0Word4, 0x00u, recordWord0) &&
        readGuestU32Offset(s0Word4, 0x04u, recordWord4) &&
        readGuestU32Offset(s0Word4, 0x08u, recordWord8) &&
        readGuestU32Offset(s0Word4, 0x0cu, recordWordC);

    uint32_t vtableSlot0 = 0u;
    uint32_t vtableSlot4 = 0u;
    uint32_t vtableSlot8 = 0u;
    uint32_t vtableSlotC = 0u;
    const bool vtableReadable =
        a0Readable && a0Word0 != 0u &&
        readGuestU32Offset(a0Word0, 0x00u, vtableSlot0) &&
        readGuestU32Offset(a0Word0, 0x04u, vtableSlot4) &&
        readGuestU32Offset(a0Word0, 0x08u, vtableSlot8) &&
        readGuestU32Offset(a0Word0, 0x0cu, vtableSlotC);

    if (firstReport)
    {
        std::ostringstream oss;
        oss << "[guest-branch:missing-target] kind=" << describeGuestBranchKind(kind)
            << " op=" << (debugName ? debugName : "<unknown>")
            << " source=0x" << std::hex << sourcePc
            << " target=0x" << targetPc
            << " pc=0x" << pc
            << " ra=0x" << ra
            << " sp=0x" << sp
            << " gp=0x" << gp
            << " a0=0x" << a0
            << " a1=0x" << a1
            << " a2=0x" << a2
            << " a3=0x" << a3
            << " s0=0x" << s0
            << " s1=0x" << s1
            << " v0=0x" << v0
            << " v1=0x" << v1
            << " a0Readable=" << (a0Readable ? "yes" : "no")
            << " a0[0]=0x" << a0Word0
            << " a0[4]=0x" << a0Word4
            << " a0[8]=0x" << a0Word8
            << " a0[c]=0x" << a0WordC
            << " s0Readable=" << (s0Readable ? "yes" : "no")
            << " s0[0]=0x" << s0Word0
            << " s0[4]=0x" << s0Word4
            << " s0[8]=0x" << s0Word8
            << " s0[c]=0x" << s0WordC
            << " recordReadable=" << (recordReadable ? "yes" : "no")
            << " record[0]=0x" << recordWord0
            << " record[4]=0x" << recordWord4
            << " record[8]=0x" << recordWord8
            << " record[c]=0x" << recordWordC
            << " vtableReadable=" << (vtableReadable ? "yes" : "no")
            << " vtbl[0]=0x" << vtableSlot0
            << " vtbl[4]=0x" << vtableSlot4
            << " vtbl[8]=0x" << vtableSlot8
            << " vtbl[c]=0x" << vtableSlotC
            << " codeRegion=" << (m_memory.isCodeAddress(targetPc) ? "yes" : "no")
            << " policy=" << static_cast<uint32_t>(policy)
            << " trace=" << formatDispatchHistory()
            << std::dec;

        static std::mutex s_missingFunctionLogMutex;
        {
            std::lock_guard<std::mutex> lock(s_missingFunctionLogMutex);
            std::cerr << oss.str() << std::endl;
        }
    }

    if (breakOnce && policy == MissingFunctionPolicy::BreakOnce)
    {
#if defined(_MSC_VER)
        __debugbreak();
#endif // TODO others breakpoints
    }

    if (ctx)
    {
        ctx->pc = targetPc;
    }

    if (policy == MissingFunctionPolicy::Stop)
    {
        requestStop();
    }
}

// [legendia] Any of the call debug hooks set (read once at startup).
bool g_legendiaBranchDebug = std::getenv("PS2X_FUNC_HIST") || std::getenv("PS2X_FUNC_NEW_FROM") ||
                             std::getenv("PS2X_FUNC_HITS") || std::getenv("PS2X_CALL_LOG");
// [legendia] PS2Runtime::callDirect goes through dispatchGuestBranch when a debug hook is on (they live there) or a
// table entry was replaced (replaceFunction: the generated code's direct call would miss the replacement).
bool g_ps2DirectCallsOff = g_legendiaBranchDebug;
bool g_ps2FunctionReplaced = false;

void PS2Runtime::dispatchGuestBranchDebug(uint8_t *rdram, R5900Context *ctx, uint32_t targetPc, uint32_t sourcePc, bool isCall)

    {
    {
        // [legendia] debug: PS2X_FUNC_HIST=<from vblank>,<to vblank> counts calls per function (and the caller of each)
        // in that window and prints the 60 most called when it ends: what the game does while it waits.
        static const std::pair<uint64_t, uint64_t> s_hist = []()
        {
            unsigned long long a = 0, b = 0;
            const char *v = std::getenv("PS2X_FUNC_HIST");
            if (v && std::sscanf(v, "%llu,%llu", &a, &b) == 2)
                return std::pair<uint64_t, uint64_t>{a, b};
            return std::pair<uint64_t, uint64_t>{0, 0};
        }();
        // [legendia] debug: PS2X_FUNC_NEW_FROM=<vblank> logs every function called for the first time after that vblank
        // (target, caller, a0-a3): the code a stuck event would have started.
        static const long long s_newFrom = []() { const char *v = std::getenv("PS2X_FUNC_NEW_FROM"); return v ? std::atoll(v) : -1LL; }();
        if (s_newFrom >= 0 && isCall && m_eeScheduler)
        {
            static std::unordered_set<uint32_t> s_seen;
            if (s_seen.insert(targetPc).second && static_cast<long long>(m_eeScheduler->currentVSyncTick()) >= s_newFrom)
                std::fprintf(stderr, "[func new] v=%llu %08x from %08x a0=%08x a1=%08x a2=%08x a3=%08x\n",
                             static_cast<unsigned long long>(m_eeScheduler->currentVSyncTick()), targetPc, sourcePc,
                             static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0)), static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0)),
                             static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0)), static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0)));
        }
        if (s_hist.second > s_hist.first && isCall && m_eeScheduler)
        {
            static std::unordered_map<uint64_t, uint64_t> s_counts;
            static bool s_printed = false;
            const uint64_t tick = m_eeScheduler->currentVSyncTick();
            if (tick >= s_hist.first && tick < s_hist.second)
                ++s_counts[(static_cast<uint64_t>(targetPc) << 32) | sourcePc];
            else if (tick >= s_hist.second && !s_printed)
            {
                s_printed = true;
                std::vector<std::pair<uint64_t, uint64_t>> v(s_counts.begin(), s_counts.end());
                std::sort(v.begin(), v.end(), [](const auto &x, const auto &y) { return x.second > y.second; });
                std::fprintf(stderr, "[func hist] vblank %llu..%llu: %zu call sites\n", static_cast<unsigned long long>(s_hist.first),
                             static_cast<unsigned long long>(s_hist.second), v.size());
                for (size_t i = 0; i < v.size(); ++i)
                    std::fprintf(stderr, "[func hist] %08x from %08x n=%llu\n", static_cast<uint32_t>(v[i].first >> 32),
                                 static_cast<uint32_t>(v[i].first), static_cast<unsigned long long>(v[i].second));
            }
        }
    }
    // [legendia] debug: PS2X_FUNC_HITS=<from vblank>,<to vblank> counts the calls to each function in that range and
    // writes func_hits.txt (target, count) at the end (comparing which code runs in two runs).
    {
        static const std::pair<uint64_t, uint64_t> s_hitRange = []()
        {
            unsigned long long a = 0, b = 0;
            if (const char *v = std::getenv("PS2X_FUNC_HITS"))
                std::sscanf(v, "%llu,%llu", &a, &b);
            return std::pair<uint64_t, uint64_t>{a, b};
        }();
        if (s_hitRange.second != 0u && isCall)
        {
            static std::unordered_map<uint32_t, uint64_t> s_hits;
            static bool s_written = false;
            const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
            if (vb >= s_hitRange.first && vb < s_hitRange.second)
                ++s_hits[targetPc];
            else if (vb >= s_hitRange.second && !s_written)
            {
                s_written = true;
                if (std::FILE *f = std::fopen("func_hits.txt", "w"))
                {
                    for (const auto &kv : s_hits)
                        std::fprintf(f, "%06x %llu\n", kv.first, static_cast<unsigned long long>(kv.second));
                    std::fclose(f);
                }
            }
        }
    }
    {
        // [legendia] debug: PS2X_CALL_LOG=<hex addr>,... logs a0-a3/sp and the call site of calls to those functions
        // (from vblank PS2X_CALL_LOG_FROM on, at most PS2X_CALL_LOG_MAX lines, default 2000).
        static const std::vector<uint32_t> s_callLog = []()
        {
            std::vector<uint32_t> out;
            const char *v = std::getenv("PS2X_CALL_LOG");
            for (const char *p = v; p && *p;)
            {
                char *end = nullptr;
                const unsigned long a = std::strtoul(p, &end, 16);
                if (end == p)
                    break;
                out.push_back(static_cast<uint32_t>(a));
                p = (*end == ',') ? end + 1 : end;
            }
            return out;
        }();
        if (!s_callLog.empty() && isCall &&
            std::find(s_callLog.begin(), s_callLog.end(), targetPc) != s_callLog.end())
        {
            static const long long s_from = []() { const char *v = std::getenv("PS2X_CALL_LOG_FROM"); return v ? std::atoll(v) : 0LL; }();
            static const int s_max = []() { const char *v = std::getenv("PS2X_CALL_LOG_MAX"); return v ? std::atoi(v) : 2000; }();
            static std::atomic<int> s_lines{0};
            if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) >= s_from && s_lines.fetch_add(1) < s_max)
                std::cerr << "[call] v=" << (m_eeScheduler ? m_eeScheduler->currentVSyncTick() : 0) << " vb=" << g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) << " 0x" << std::hex << targetPc << " from 0x" << sourcePc << " a0=0x" << static_cast<uint64_t>(_mm_extract_epi64(ctx->r[4], 0))
                          << " a1=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0)) << " a2=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[6], 0)) << " a3=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[7], 0))
                          << " v0=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0)) << " sp=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)) << std::dec
                          << " f0=" << ctx->f[0] << " f12=" << ctx->f[12] << " f13=" << ctx->f[13] << " f14=" << ctx->f[14] << " f15=" << ctx->f[15]
                          << " f16=" << ctx->f[16] << " f20=" << ctx->f[20] << " f21=" << ctx->f[21] << std::endl;
            // PS2X_CALL_LOG_VEC: also print the four words at a0-a3 (when they point into RAM), as hex and as float.
            static const bool s_vec = std::getenv("PS2X_CALL_LOG_VEC") != nullptr;
            if (s_vec && s_lines.load() <= s_max)
                for (int r = 4; r <= 7; ++r)
                {
                    const uint32_t addr = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[r], 0)) & 0x1FFFFFFCu;
                    if (addr + 16u > PS2_RAM_SIZE)
                        continue;
                    uint32_t w[4];
                    std::memcpy(w, rdram + addr, sizeof(w));
                    char line[192];
                    std::snprintf(line, sizeof(line), "[call]   a%d -> %08x %08x %08x %08x (%g %g %g %g)\n", r - 4, w[0], w[1], w[2], w[3],
                                  std::bit_cast<float>(w[0]), std::bit_cast<float>(w[1]), std::bit_cast<float>(w[2]), std::bit_cast<float>(w[3]));
                    std::cerr << line;
                }
            // [legendia] PS2X_CALL_LOG_STACK=<n>: a guest backtrace, the first n words on the stack (from sp, 2 KB up)
            // that look like return addresses: in the game's code, right after a jal or jalr (+8: the delay slot).
            // Finds the callers through function pointers, which static call graphs cannot see.
            static const int s_stack = []() { const char *v = std::getenv("PS2X_CALL_LOG_STACK"); return v ? std::atoi(v) : 0; }();
            if (s_stack > 0 && s_lines.load() <= s_max)
            {
                const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)) & 0x1FFFFFF0u;
                std::string out = "[call]   stack:";
                int found = 0;
                for (uint32_t a = sp; a + 4u <= PS2_RAM_SIZE && a < sp + 2048u && found < s_stack; a += 4u)
                {
                    uint32_t v;
                    std::memcpy(&v, rdram + a, sizeof(v));
                    if (v < 0x100008u || v >= 0x400000u || (v & 3u) != 0u)
                        continue;
                    uint32_t w;
                    std::memcpy(&w, rdram + (v - 8u), sizeof(w));
                    const bool jal = (w >> 26) == 3u;
                    const bool jalr = (w >> 26) == 0u && (w & 63u) == 9u;
                    if (!jal && !jalr)
                        continue;
                    char item[32];
                    std::snprintf(item, sizeof(item), " 0x%x", v - 8u);
                    out += item;
                    ++found;
                }
                std::cerr << out << std::endl;
            }
        }
    }

    }

    // Every inter-function transfer is also a deterministic EE safe point.
    // Backward edges inside generated functions use eeCheckpointDue(), while
    // this charge bounds straight-line call chains that have no local loop.

void PS2Runtime::dispatchGuestBranchDebugReturn(R5900Context *ctx, uint32_t targetPc, uint32_t fallthroughPc)
{
    {
        // [legendia] debug: PS2X_CALL_LOG_RET=1 also logs v0 when a logged function returns normally.
        static const bool s_logRet = std::getenv("PS2X_CALL_LOG_RET") != nullptr;
        static const char *s_list = std::getenv("PS2X_CALL_LOG");
        if (s_logRet && s_list && !g_legendiaEeYield && ctx->pc == fallthroughPc)
        {
            char key[16];
            std::snprintf(key, sizeof(key), "%x", targetPc);
            const char *hit = std::strstr(s_list, key);
            if (hit && (hit == s_list || hit[-1] == ',') && (hit[std::strlen(key)] == ',' || hit[std::strlen(key)] == '\0'))
                std::cerr << "[ret] 0x" << std::hex << targetPc << " v0=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0)) << std::dec
                          << " f0=" << ctx->f[0] << " f16=" << ctx->f[16] << " f20=" << ctx->f[20] << std::endl;
        }
    }

}

// [legendia] See the declaration (ps2_runtime.h): a jump to another function, run as a tail call by the caller.
PS2Runtime::RecompiledFunction PS2Runtime::eeTransferTarget(uint8_t *rdram, R5900Context *ctx, uint32_t targetPc,
                                                            uint32_t sourcePc)
{
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebug(rdram, ctx, targetPc, sourcePc, false);
    if (!m_eeScheduler) // (a replaced function needs no detour: the target is looked up in the table below)
    {
        (void)dispatchGuestBranch(rdram, ctx, targetPc, sourcePc, 0u, GuestBranchKind::IndirectJump, "JR");
        return nullptr;
    }
    ctx->pc = targetPc;
    if (eeCheckpointDue(0u)) // (sets g_legendiaEeYield when due)
        return nullptr;
    RecompiledFunction fn = nullptr;
    uint32_t slot = 0u;
    if (generatedFunctionTableSlot(targetPc, slot))
        fn = g_ps2RecompiledFunctionTable[slot];
    if (fn == nullptr)
    {
        // (As dispatchGuestBranch: reported, and the loop decides.)
        reportMissingFunction(rdram, ctx, targetPc, sourcePc, GuestBranchKind::IndirectJump, "JR");
        g_legendiaEeYield = true;
    }
    return fn;
}

bool PS2Runtime::dispatchGuestBranch(uint8_t *rdram,
                                     R5900Context *ctx,
                                     uint32_t targetPc,
                                     uint32_t sourcePc,
                                     uint32_t fallthroughPc,
                                     GuestBranchKind kind,
                                     const char *debugName)
{
    ctx->pc = targetPc;
    const bool isCall = (kind == GuestBranchKind::DirectCall || kind == GuestBranchKind::IndirectCall);
    // [legendia] The debug hooks (call histograms, call logs) live in dispatchGuestBranchDebug: here only a flag read
    // once at startup. Their function-local statics made this hot function check guard variables and set up an
    // exception frame on every inter-function transfer.
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebug(rdram, ctx, targetPc, sourcePc, isCall);

    if (m_eeScheduler && eeCheckpointDue(0u)) // [legendia] (sets g_legendiaEeYield when due)
        return false;

    if (!isCall)
    {
        if (!hasFunction(targetPc))
        {
            reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);
        }

        ctx->pc = targetPc;
        // [legendia] A jump to another function is not a return: every caller unwinds to the scheduler, which goes on at
        // ctx->pc. Without the flag a caller whose callee started at the same address took ctx->pc == entryPc for "the
        // callee returned without setting pc" and went on at its own fall-through with the inner frame's registers:
        // the equipment menu's object tree (0x2e8e80 calls a child's method 0x3144c0, which tail-jumps to 0x2e8e80
        // for its own children) came back to 0x3053ac with s0/sp of the inner call and jumped to 0.
        g_legendiaEeYield = true;
        return false;
    }

    // [legendia] One table lookup for the call (it was hasFunction, then lookupFunction).
    RecompiledFunction targetFn = nullptr;
    {
        uint32_t slot = 0u;
        if (generatedFunctionTableSlot(targetPc, slot))
            targetFn = g_ps2RecompiledFunctionTable[slot];
    }
    if (targetFn == nullptr)
    {
        reportMissingFunction(rdram, ctx, targetPc, sourcePc, kind, debugName);

        const MissingFunctionPolicy policy = missingFunctionPolicy();

        if (policy == MissingFunctionPolicy::SkipCallDebug && isCall)
        {
            ctx->pc = fallthroughPc;
            return true;
        }

        if (policy == MissingFunctionPolicy::ContinueToTarget)
        {
            ctx->pc = targetPc;
            // if you need the app to keep open to open debug pannel change this to false
            return false;
        }

        return false;
    }

    pushDispatchPc(targetPc);
    const uint32_t entryPc = ctx->pc;
    try
    {
        targetFn(rdram, ctx, this);
    }
    catch (const EeDispatcherBlock &)
    {
        // [legendia] See EeDispatcherBlock: the callers return as from a checkpoint.
        g_legendiaEeYield = true;
        return false;
    }
    if (g_legendiaBranchDebug)
        dispatchGuestBranchDebugReturn(ctx, targetPc, fallthroughPc);

    if (isStopRequested() || ctx->pc == 0u)
    {
        return false;
    }

    if (g_legendiaEeYield)
    {
        // [legendia] The callee yielded; keep unwinding so the scheduler resumes it at ctx->pc.
        return false;
    }

    if (ctx->pc == entryPc)
    {
        ctx->pc = fallthroughPc;
    }

    return ctx->pc == fallthroughPc;
}

void PS2Runtime::SignalException(R5900Context *ctx, PS2Exception exception)
{
    if (exception == EXCEPTION_INTEGER_OVERFLOW)
    {
        HandleIntegerOverflow(ctx);
        return;
    }

    raiseCop0Exception(ctx, static_cast<uint32_t>(exception),
                       exception == EXCEPTION_TLB_REFILL);
}

void PS2Runtime::executeVU0Microprogram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    (void)rdram;

    uint8_t *const vu0Code = m_memory.getVU0Code();
    uint8_t *const vu0Data = m_memory.getVU0Data();
    const uint32_t startPC = address & ~0x7u;

    if (!vu0Code || !vu0Data || startPC + 8u > PS2_VU0_CODE_SIZE)
    {
        seedVu0IdleSuccess(ctx);
        return;
    }

    m_vu0.reset();
    copyVu0ContextToState(ctx, m_vu0.state());
    // [legendia] VU0 micro programs run through the same precompiled traces as VU1 (PS2X_VU1_COMPILED=0: interpreter).
    // PS2X_VU1_VERIFY=1 checks them in lockstep too: the compiled candidate runs first on copies, then the plain
    // interpreter for real, and registers, flags, end pc, cycles and VU0 data memory are compared.
    static const bool s_verify = std::getenv("PS2X_VU1_VERIFY") != nullptr;
    static const bool s_compiled = !(std::getenv("PS2X_VU1_COMPILED") && std::getenv("PS2X_VU1_COMPILED")[0] == '0');
    std::unique_ptr<VU1Interpreter> candidate;
    std::vector<uint8_t> candidateMem;
    if (s_verify)
    {
        candidate = std::make_unique<VU1Interpreter>(m_vu0);
        candidate->setCompiled(s_compiled);
        candidateMem.assign(vu0Data, vu0Data + PS2_VU0_DATA_SIZE);
        candidate->execute(vu0Code, PS2_VU0_CODE_SIZE, candidateMem.data(), PS2_VU0_DATA_SIZE,
                           m_gs, &m_memory, startPC, 0u, ctx->vu0_itop, 1u << 20);
    }
    m_vu0.setCompiled(s_compiled && !s_verify);
    m_vu0.execute(vu0Code, PS2_VU0_CODE_SIZE,
                  vu0Data, PS2_VU0_DATA_SIZE,
                  m_gs, &m_memory,
                  startPC, 0u, ctx->vu0_itop, 1u << 20); // [legendia] was 4096: long VU0 programs were cut off
    if (candidate)
    {
        static uint64_t s_checked = 0u, s_bad = 0u;
        const VU1State &r = m_vu0.state();
        const VU1State &c = candidate->state();
        const char *what = nullptr;
        if (std::memcmp(r.vf, c.vf, sizeof(r.vf)) != 0) what = "vf";
        else if (std::memcmp(r.vi, c.vi, sizeof(r.vi)) != 0) what = "vi";
        else if (std::memcmp(r.acc, c.acc, sizeof(r.acc)) != 0) what = "acc";
        else if (std::memcmp(&r.q, &c.q, 4) != 0 || std::memcmp(&r.p, &c.p, 4) != 0 || std::memcmp(&r.i, &c.i, 4) != 0 || r.r != c.r) what = "q/p/i/r";
        else if (r.mac != c.mac || r.clip != c.clip || ((r.status ^ c.status) & legendiaVu1StatusObservableMask()) != 0u) what = "flags";
        else if (r.pc != c.pc || r.stoppedByD != c.stoppedByD || r.stoppedByT != c.stoppedByT) what = "end pc";
        else if (r.cycles != c.cycles) what = "cycles";
        else if (std::memcmp(vu0Data, candidateMem.data(), PS2_VU0_DATA_SIZE) != 0) what = "VU0 data memory";
        ++s_checked;
        if (what && s_bad++ < 20)
            std::cerr << "[vu0 verify] MISMATCH (" << what << ") program #" << s_checked << " start=0x" << std::hex << startPC << std::dec << std::endl;
        if ((s_checked % 20000u) == 0u || (s_checked & (s_checked - 1u)) == 0u)
            std::cerr << "[vu0 verify] checked=" << s_checked << " mismatches=" << s_bad << std::endl;
    }
    copyVu0StateToContext(m_vu0.state(), ctx);
}

void PS2Runtime::vu0StartMicroProgram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    // VCALLMS and VCALLMSR both route here.
    executeVU0Microprogram(rdram, ctx, address);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx)
{
    handleSyscall(rdram, ctx, 0);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx, uint32_t encodedSyscallId)
{
    if (ctx->in_delay_slot)
    {
        throw std::runtime_error("Attempted to execute a syscall inside a branch delay slot! "
                                 "This breaks the atomic basic block model and is structurally unsupported by the emulator.");
    }

    const uint32_t syscallId = (encodedSyscallId != 0u)
                                   ? encodedSyscallId
                                   : static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0)); // $v1 / $3 is the EE kernel syscall number

    // [legendia] A SYSCALL instruction in the game's own code (not a libkernel thunk, which the recompiler charges):
    // the BIOS exception vector, dispatcher and ERET cost 66 EE cycles (see the thunks in control_flow_emitter.cpp);
    // the syscall's own body is charged by its implementation (chargeBiosSyscall). The SIF syscalls (0x6B, 0x76-0x7A)
    // charge their whole cost themselves, since their thunks charge nothing.
    {
        const int32_t n = static_cast<int32_t>(syscallId);
        const int32_t a = n < 0 ? -n : n;
        if (a != 0x6B && (a < 0x76 || a > 0x7A))
            eeChargeCycles(66u);
    }
    if (ps2_syscalls::dispatchNumericSyscall(syscallId, rdram, ctx, this))
    {
        return;
    }

    // God help you
    ps2_syscalls::TODO(rdram, ctx, this, encodedSyscallId);
}

void PS2Runtime::handleBreak(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_BREAKPOINT);
}

void PS2Runtime::drainCompletedDmacHandlers(uint8_t *rdram)
{
    // [legendia] Called after every Store32 and at the scheduler's checkpoints: no lock and no allocation unless DMAC
    // causes are waiting. Each nesting level has its own buffer (a handler dispatch does not drain, but stay safe).
    static thread_local std::vector<uint32_t> s_buffers[4];
    static thread_local int s_depth = 0;
    if (s_depth >= 4)
        return;
    std::vector<uint32_t> &causes = s_buffers[s_depth];
    if (!m_memory.consumeCompletedDmacCauses(causes))
        return;
    struct Depth
    {
        Depth() { ++s_depth; }
        ~Depth() { --s_depth; }
    } depth;
    for (uint32_t cause : causes)
        ps2_syscalls::dispatchDmacHandlersForCause(rdram, this, cause);
}

void PS2Runtime::handleTrap(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_TRAP);
}

void PS2Runtime::handleTLBR(uint8_t *rdram, R5900Context *ctx)
{
    uint32_t vpn = 0;
    uint32_t pfn = 0;
    uint32_t mask = 0;
    bool valid = false;

    const uint32_t index = ctx->cop0_index & 0x3Fu;
    if (!m_memory.tlbRead(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Preserve low ASID bits in EntryHi.
    ctx->cop0_entryhi = (ctx->cop0_entryhi & 0x00000FFFu) | (vpn & 0xFFFFF000u);
    ctx->cop0_entrylo0 = (ctx->cop0_entrylo0 & ~0x03FFFFC2u) |
                         ((pfn & 0x000FFFFFu) << 6) |
                         (valid ? 0x2u : 0u);
    ctx->cop0_pagemask = mask & 0x01FFE000u;
}

void PS2Runtime::handleTLBWI(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t index = ctx->cop0_index & 0x3Fu;
    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
    }
}

void PS2Runtime::handleTLBWR(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t entryCount = static_cast<uint32_t>(m_memory.tlbEntryCount());
    if (entryCount == 0)
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    const uint32_t wired = std::min(ctx->cop0_wired, entryCount - 1);
    uint32_t random = ctx->cop0_random % entryCount;
    if (random < wired)
    {
        random = wired;
    }

    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(random, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Keep COP0 bookkeeping in sync with the selected slot.
    ctx->cop0_index = (ctx->cop0_index & ~0x3Fu) | (random & 0x3Fu);
    ctx->cop0_random = (random <= wired) ? (entryCount - 1) : (random - 1);
}

void PS2Runtime::handleTLBP(uint8_t *rdram, R5900Context *ctx)
{
    const int32_t index = m_memory.tlbProbe(ctx->cop0_entryhi & 0xFFFFF000u);
    if (index >= 0)
    {
        ctx->cop0_index = (ctx->cop0_index & ~0x8000003Fu) |
                          (static_cast<uint32_t>(index) & 0x3Fu);
    }
    else
    {
        // MIPS sets probe failure bit (P) in Index[31].
        ctx->cop0_index |= 0x80000000u;
    }
}

void PS2Runtime::clearLLBit(R5900Context *ctx)
{
    // LL/SC reservation is tracked separately from COP0 Status.
    ctx->llbit = 0;
    ctx->lladdr = 0;
}

uint32_t PS2Runtime::alignGuestHeapValue(uint32_t value, uint32_t alignment)
{
    if (alignment == 0)
    {
        return value;
    }

    const uint32_t mask = alignment - 1u;
    if (value > (std::numeric_limits<uint32_t>::max() - mask))
    {
        return std::numeric_limits<uint32_t>::max();
    }
    return (value + mask) & ~mask;
}

bool PS2Runtime::isGuestHeapAlignmentValid(uint32_t alignment)
{
    return alignment != 0u && (alignment & (alignment - 1u)) == 0u;
}

uint32_t PS2Runtime::normalizeGuestHeapAlignment(uint32_t alignment)
{
    if (!isGuestHeapAlignmentValid(alignment))
    {
        return kGuestHeapDefaultAlignment;
    }
    return std::max(alignment, kGuestHeapDefaultAlignment);
}

uint32_t PS2Runtime::clampGuestHeapBase(uint32_t guestBase) const
{
    uint32_t normalized = guestBase;
    if (normalized >= PS2_RAM_SIZE)
    {
        normalized &= PS2_RAM_MASK;
    }
    const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    return std::min(normalized, hardLimit);
}

uint32_t PS2Runtime::clampGuestHeapLimit(uint32_t guestLimit) const
{
    uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    {
        // [legendia] never let the guest heap grow into the (possibly relocated) callback stack area.
        std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
        hardLimit = std::min(hardLimit, m_asyncCallbackStackFloor);
    }
    if (guestLimit == 0u || guestLimit > hardLimit)
    {
        return hardLimit;
    }
    return guestLimit;
}

void PS2Runtime::resetGuestHeapLocked(uint32_t guestBase, uint32_t guestLimit)
{
    // [legendia] The runtime's allocator always manages its own region (kRuntimeHeapBase..kRuntimeHeapEnd), never
    // the game's heap.
    (void)guestBase;
    (void)guestLimit;
    uint32_t base = kRuntimeHeapBase;
    uint32_t limit = kRuntimeHeapEnd;
    if (base == 0u)
    {
        const uint32_t fallbackBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
        base = alignGuestHeapValue(clampGuestHeapBase(fallbackBase), kGuestHeapDefaultAlignment);
    }

    if (limit <= base)
    {
        base = alignGuestHeapValue(clampGuestHeapBase(m_guestHeapSuggestedBase), kGuestHeapDefaultAlignment);
        limit = clampGuestHeapLimit(0u);
    }

    if (limit <= base)
    {
        base = 0u;
        limit = 0u;
    }

    m_guestHeapBlocks.clear();
    if (limit > base)
    {
        m_guestHeapBlocks.push_back({base, limit - base, true});
    }

    m_guestHeapBase = base;
    m_guestHeapEnd = base;
    m_guestHeapLimit = limit;
    m_guestHeapConfigured = true;
}

void PS2Runtime::ensureGuestHeapInitializedLocked()
{
    if (m_guestHeapConfigured)
    {
        return;
    }

    const uint32_t suggested = (m_guestHeapSuggestedBase == 0u) ? kGuestHeapDefaultBase : m_guestHeapSuggestedBase;
    resetGuestHeapLocked(suggested, clampGuestHeapLimit(0u));
}

int32_t PS2Runtime::findGuestHeapBlockIndexLocked(uint32_t guestAddr) const
{
    const uint32_t normalizedAddr = guestAddr & PS2_RAM_MASK;
    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock &block = m_guestHeapBlocks[i];
        if (!block.free && block.addr == normalizedAddr)
        {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

uint32_t PS2Runtime::allocateGuestBlockLocked(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    if (size > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock block = m_guestHeapBlocks[i];
        if (!block.free)
        {
            continue;
        }

        const uint64_t blockStart = block.addr;
        const uint64_t blockEnd = blockStart + static_cast<uint64_t>(block.size);
        const uint32_t alignedAddr = alignGuestHeapValue(block.addr, normalizedAlignment);
        if (alignedAddr < block.addr)
        {
            continue;
        }

        const uint64_t alignedStart = alignedAddr;
        if (alignedStart > blockEnd)
        {
            continue;
        }

        const uint64_t allocEnd = alignedStart + static_cast<uint64_t>(allocSize);
        if (allocEnd > blockEnd)
        {
            continue;
        }

        const uint32_t prefixSize = static_cast<uint32_t>(alignedStart - blockStart);
        const uint32_t suffixSize = static_cast<uint32_t>(blockEnd - allocEnd);

        std::vector<GuestHeapBlock> replacement;
        replacement.reserve(3);
        if (prefixSize > 0u)
        {
            replacement.push_back({block.addr, prefixSize, true});
        }
        replacement.push_back({alignedAddr, allocSize, false});
        if (suffixSize > 0u)
        {
            replacement.push_back({static_cast<uint32_t>(allocEnd), suffixSize, true});
        }

        m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
        m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i),
                                 replacement.begin(),
                                 replacement.end());

        m_guestHeapEnd = std::max(m_guestHeapEnd, static_cast<uint32_t>(allocEnd));
        return alignedAddr;
    }

    return 0u;
}

void PS2Runtime::coalesceGuestHeapLocked()
{
    if (m_guestHeapBlocks.empty())
    {
        return;
    }

    size_t i = 1;
    while (i < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &prev = m_guestHeapBlocks[i - 1];
        GuestHeapBlock &curr = m_guestHeapBlocks[i];
        const uint64_t prevEnd = static_cast<uint64_t>(prev.addr) + static_cast<uint64_t>(prev.size);
        if (prev.free && curr.free && prevEnd == curr.addr)
        {
            prev.size += curr.size;
            m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
}

void PS2Runtime::freeGuestBlockLocked(uint32_t guestAddr)
{
    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return;
    }

    m_guestHeapBlocks[static_cast<size_t>(index)].free = true;
    coalesceGuestHeapLocked();
}

void PS2Runtime::configureGuestHeap(uint32_t guestBase, uint32_t guestLimit)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    uint32_t normalizedBase = alignGuestHeapValue(clampGuestHeapBase(guestBase), kGuestHeapDefaultAlignment);
    if (normalizedBase == 0u)
    {
        normalizedBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
    }
    m_guestHeapSuggestedBase = normalizedBase;
    // [legendia] SetupHeap describes the game's heap (reported back by SetupHeap/EndOfHeap; the game's own
    // newlib malloc grows it with sbrk). The runtime's own allocator keeps its separate region.
    m_gameHeapBase = normalizedBase;
    m_gameHeapLimit = (guestLimit > normalizedBase && guestLimit <= PS2_RAM_SIZE) ? guestLimit : kGuestHeapHardLimit;
    m_gameHeapConfigured = true;
}

uint32_t PS2Runtime::guestMalloc(uint32_t size, uint32_t alignment)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    return allocateGuestBlockLocked(size, alignment);
}

uint32_t PS2Runtime::guestCalloc(uint32_t count, uint32_t size, uint32_t alignment)
{
    if (count == 0u || size == 0u)
    {
        return 0u;
    }
    if (count > (std::numeric_limits<uint32_t>::max() / size))
    {
        return 0u;
    }

    const uint32_t totalSize = count * size;
    const uint32_t guestAddr = guestMalloc(totalSize, alignment);
    if (guestAddr != 0u)
    {
        uint8_t *rdram = m_memory.getRDRAM();
        if (rdram)
        {
            uint32_t physAddr = guestAddr & PS2_RAM_MASK;
            if (physAddr + totalSize <= PS2_RAM_SIZE)
                std::memset(rdram + physAddr, 0, totalSize);
        }
    }

    return guestAddr;
}

uint32_t PS2Runtime::guestRealloc(uint32_t guestAddr, uint32_t newSize, uint32_t alignment)
{
    if (guestAddr == 0u)
    {
        return guestMalloc(newSize, alignment);
    }
    if (newSize == 0u)
    {
        guestFree(guestAddr);
        return 0u;
    }

    if (newSize > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t requestedSize = alignGuestHeapValue(newSize, kGuestHeapDefaultAlignment);

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();

    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return 0u;
    }

    const size_t blockIndex = static_cast<size_t>(index);
    const uint32_t oldAddr = m_guestHeapBlocks[blockIndex].addr;
    const uint32_t oldSize = m_guestHeapBlocks[blockIndex].size;

    if (requestedSize <= oldSize)
    {
        if (requestedSize < oldSize)
        {
            const uint32_t tailAddr = oldAddr + requestedSize;
            const uint32_t tailSize = oldSize - requestedSize;
            m_guestHeapBlocks[blockIndex].size = requestedSize;
            m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u),
                                     GuestHeapBlock{tailAddr, tailSize, true});
            coalesceGuestHeapLocked();
        }
        return oldAddr;
    }

    if (blockIndex + 1u < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &next = m_guestHeapBlocks[blockIndex + 1u];
        const uint64_t blockEnd = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].addr) +
                                  static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size);
        if (next.free && blockEnd == next.addr)
        {
            const uint64_t combined = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size) +
                                      static_cast<uint64_t>(next.size);
            if (combined >= requestedSize)
            {
                const uint32_t extraNeeded = requestedSize - m_guestHeapBlocks[blockIndex].size;
                m_guestHeapBlocks[blockIndex].size = requestedSize;
                if (next.size == extraNeeded)
                {
                    m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u));
                }
                else
                {
                    next.addr += extraNeeded;
                    next.size -= extraNeeded;
                }
                m_guestHeapEnd = std::max(m_guestHeapEnd, oldAddr + requestedSize);
                return oldAddr;
            }
        }
    }

    const uint32_t newAddr = allocateGuestBlockLocked(newSize, normalizedAlignment);
    if (newAddr == 0u)
    {
        return 0u;
    }

    uint8_t *rdram = m_memory.getRDRAM();
    if (rdram)
    {
        const uint32_t copyBytes = std::min(oldSize, newSize);
        uint32_t dstPhys = newAddr & PS2_RAM_MASK;
        uint32_t srcPhys = oldAddr & PS2_RAM_MASK;
        if (dstPhys + copyBytes <= PS2_RAM_SIZE && srcPhys + copyBytes <= PS2_RAM_SIZE)
            std::memmove(rdram + dstPhys, rdram + srcPhys, copyBytes);
    }

    freeGuestBlockLocked(oldAddr);
    return newAddr;
}

void PS2Runtime::guestFree(uint32_t guestAddr)
{
    if (guestAddr == 0u)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    freeGuestBlockLocked(guestAddr);
}

uint32_t PS2Runtime::guestHeapBase() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_gameHeapConfigured ? m_gameHeapBase : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::guestHeapEnd() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_gameHeapConfigured ? m_gameHeapBase : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::guestHeapLimit() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_gameHeapConfigured ? m_gameHeapLimit : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::reserveAsyncCallbackStack(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
    uint32_t top = m_asyncCallbackStackTop;
    if (top > PS2_RAM_SIZE)
    {
        top = PS2_RAM_SIZE;
    }
    top &= ~(kGuestHeapDefaultAlignment - 1u);

    if (top <= allocSize)
    {
        return 0u;
    }

    uint32_t base = top - allocSize;
    base &= ~(normalizedAlignment - 1u);
    if (base < m_asyncCallbackStackFloor || base >= top)
    {
        return 0u;
    }

    m_asyncCallbackStackTop = base;
    return top - 0x10u;
}

void PS2Runtime::excludeAsyncCallbackStackRange(uint32_t base, uint32_t end)
{
    std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
    if (end <= m_asyncCallbackStackFloor || base >= m_asyncCallbackStackTop)
    {
        return;
    }
    // [legendia] When the guest main stack swallows (almost) the whole callback area — e.g. crt0's
    // SetupThread(-1, 0x100000) puts a 1 MiB stack at 0x1F00000-0x2000000 — carve the callback stacks
    // from the BOTTOM of the guest stack range. Everything below the stack can be game heap (Legendia
    // memsets 0x4E9B80-0x1F00000 at boot), while a 1 MiB main stack never gets near its bottom.
    constexpr uint32_t kMinCallbackArea = 0x40000u;
    const uint32_t alignedBase = base & ~(kGuestHeapDefaultAlignment - 1u);
    if (base < m_asyncCallbackStackFloor || alignedBase - m_asyncCallbackStackFloor < kMinCallbackArea)
    {
        const uint32_t stackSize = end - alignedBase;
        if (stackSize >= kMinCallbackArea * 2u)
        {
            const uint32_t areaSize = std::min<uint32_t>(kMinCallbackArea, stackSize / 4u);
            m_asyncCallbackStackFloor = alignedBase;
            m_asyncCallbackStackTop = alignedBase + areaSize;
            std::cerr << "[runtime] guest stack 0x" << std::hex << base << "-0x" << end
                      << " overlaps the async callback stack area; using its bottom 0x" << m_asyncCallbackStackFloor
                      << "-0x" << m_asyncCallbackStackTop << " for callback stacks" << std::dec << std::endl;
            return;
        }
        std::cerr << "[runtime] stack range 0x" << std::hex << base << "-0x" << end
                  << " covers the async callback stack area starting at 0x" << m_asyncCallbackStackFloor
                  << std::dec << "; callbacks may corrupt it" << std::endl;
        return;
    }
    m_asyncCallbackStackTop = alignedBase;
}

uint8_t PS2Runtime::Load8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read8(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint16_t PS2Runtime::Load16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read16(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint32_t PS2Runtime::Load32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        uint32_t value = m_memory.read32(vaddr);
        {
            // [legendia] The frame clock (legendia/fps60.cpp): in the frame end's wait VBLANK_START reads as "a
            // frame tick has passed since the wait began". Only for the wait loops' own reads (the lw of sceGsSyncV's
            // two loops, FUN_00114B70 at 0x114BB0 and FUN_00114C00 at 0x114C50): an interrupt handler or another
            // thread that runs during the wait reads the register as it is.
            extern bool g_legendiaFrameWait;
            extern uint64_t g_legendiaFrameTicks, g_legendiaFrameWaitFrom;
            if (g_legendiaFrameWait && (vaddr & 0x1FFFFFFFu) == 0x1000F000u && (ctx->pc == 0x114BB0u || ctx->pc == 0x114C50u))
                value = (value & ~4u) | (g_legendiaFrameTicks > g_legendiaFrameWaitFrom ? 4u : 0u);
        }
        // [legendia] INTC_STAT spin detection, as PCSX2's default speedhack (Speedhacks.IntcStat): a loop that only
        // polls INTC_STAT (e.g. sceGsSyncV at 0x114C00 waiting for VBLANK_START) sees nothing change until the next
        // scheduled event, so its EE time jumps there instead of spinning. The loop's observable behaviour is the
        // same; it just costs the host one read per event instead of one per few guest cycles.
        if ((vaddr & 0x1FFFFFFFu) == 0x1000F000u && m_eeScheduler)
        {
            constexpr uint64_t kSpinWindowCycles = 256u;
            const uint64_t now = m_eeScheduler->guestCycle() + m_eeBlockCycles;
            if (ctx->pc == m_intcSpinPc && value == m_intcSpinValue && now - m_intcSpinCycle <= kSpinWindowCycles)
            {
                m_eeBlockCycles += m_eeScheduler->rawCyclesToNextDeadline(m_eeBlockCycles);
            }
            m_intcSpinPc = ctx->pc;
            m_intcSpinValue = value;
            m_intcSpinCycle = m_eeScheduler->guestCycle() + m_eeBlockCycles;
        }
        return value;
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint64_t PS2Runtime::Load64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read64(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

__m128i PS2Runtime::Load128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read128(vaddr);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return _mm_setzero_si128();
    }
}

void PS2Runtime::Store8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint8_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 1u, value, 0u, "WRITE8", ctx);
    try
    {
        m_memory.write8(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint16_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 2u, value, 0u, "WRITE16", ctx);
    try
    {
        m_memory.write16(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint32_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 4u, value, 0u, "WRITE32", ctx);
    try
    {
        m_memory.write32(vaddr, value);
        drainCompletedDmacHandlers(rdram);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint64_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 8u, value, 0u, "WRITE64", ctx);
    try
    {
        m_memory.write64(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store128(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, __m128i value)
{
    alignas(16) uint64_t _parts[2];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(_parts), value);
    ps2TraceGuestWrite(rdram, vaddr, 16u, _parts[0], _parts[1], "WRITE128", ctx);
    try
    {
        m_memory.write128(vaddr, value);
    }
    catch (const std::exception &)
    {
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::kickGifDmaChainFromMMIO(uint8_t *rdram,
                                         R5900Context *ctx,
                                         uint32_t dPcrValue,
                                         uint32_t dStatValue,
                                         uint32_t tadr,
                                         uint32_t chcr)
{
    constexpr uint32_t D_PCR = 0x1000E020u;
    constexpr uint32_t D_STAT = 0x1000E010u;
    constexpr uint32_t GIF_TADR = 0x1000A030u;
    constexpr uint32_t GIF_CHCR = 0x1000A000u;

    ps2TraceGuestWrite(rdram, D_PCR, 4u, dPcrValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_PCR, dPcrValue);
    ps2TraceGuestWrite(rdram, D_STAT, 4u, dStatValue, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(D_STAT, dStatValue);
    ps2TraceGuestWrite(rdram, GIF_TADR, 4u, tadr, 0u, "WRITE32", ctx);
    m_memory.writeIORegister(GIF_TADR, tadr);
    ps2TraceGuestWrite(rdram, GIF_CHCR, 4u, chcr, 0u, "WRITE32", ctx);
    if (m_memory.tryProcessNativeGifImageUploadChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    if (m_memory.tryProcessNativeGifPackedChain(m_gs, tadr, chcr))
    {
        drainCompletedDmacHandlers(rdram);
        return;
    }
    m_memory.writeIORegister(GIF_CHCR, chcr);
    m_memory.processPendingTransfers();
    drainCompletedDmacHandlers(rdram);
}

void PS2Runtime::requestStop()
{
    m_stopRequested.store(true, std::memory_order_relaxed);
    if (m_eeScheduler)
    {
        m_eeScheduler->requestStop();
    }
}

bool PS2Runtime::isStopRequested() const
{
    return m_stopRequested.load(std::memory_order_relaxed);
}

EeScheduler &PS2Runtime::eeScheduler()
{
    return *m_eeScheduler;
}

const EeScheduler &PS2Runtime::eeScheduler() const
{
    return *m_eeScheduler;
}

void PS2Runtime::postEeEvent(EeEvent event)
{
    m_eeScheduler->postEvent(event);
}

// [legendia] While > 0, checkpoints never yield (legendia/pc_settings/ calls game functions from a hook, whose C++
// caller must see them return; the cycles stay pending for the next checkpoint after the call).
int g_legendiaNoYield = 0;
EeCpTrace *g_eeCpTrace = nullptr;

bool PS2Runtime::eeCheckpointDueSlow(uint32_t cycles) noexcept
{
    if (g_legendiaNoYield > 0)
    {
        m_eeBlockCycles += cycles;
        return false;
    }
    extern std::atomic<uint64_t> g_eeCpSlowCount;
    g_eeCpSlowCount.store(g_eeCpSlowCount.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
    // [legendia] The places of a function's checkpoints, noted while it runs (legendia/model_draw.cpp): the room
    // stays closed meanwhile, so every one of them comes here.
    EeCpTrace *const trace = g_eeCpTrace;
    if (trace != nullptr)
    {
        trace->sum += cycles + m_eeBlockCycles;
        if (trace->n < EeCpTrace::kMax)
            trace->at[trace->n] = trace->sum;
        ++trace->n;
    }
    const bool due = m_eeScheduler->checkpointDue(cycles + takeEeBlockCycles());
    if (due)
        g_legendiaEeYield = true; // [legendia] the generated caller returns now
    else if (trace == nullptr)
        m_eeScheduler->armCheckpointRoom(); // [legendia] the next checkpoints inline (ps2_memory.h)
    return due;
}

[[noreturn]] void PS2Runtime::eeWaitVSyncTicks(uint32_t ticks, uint32_t resumePc)
{
    const uint64_t currentTick = m_eeScheduler->currentVSyncTick();
    const uint64_t waitTicks = std::max<uint64_t>(1u, ticks);
    m_eeScheduler->waitVSync(currentTick + waitTicks - 1u,
                             0,
                             [resumePc](R5900Context &context)
                             {
                                 context.pc = resumePc;
                             });
}

void PS2Runtime::addEeExitHandler(int threadId, uint32_t function, uint32_t argument)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    m_eeExitHandlers[threadId].push_back({function, argument});
}

std::vector<PS2Runtime::EeExitHandlerRegistration> PS2Runtime::takeEeExitHandlers(int threadId)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    auto it = m_eeExitHandlers.find(threadId);
    if (it == m_eeExitHandlers.end())
    {
        return {};
    }
    auto handlers = std::move(it->second);
    m_eeExitHandlers.erase(it);
    return handlers;
}

void PS2Runtime::removeEeExitHandlers(int threadId)
{
    std::lock_guard lock(m_eeKernelStateMutex);
    m_eeExitHandlers.erase(threadId);
}

bool PS2Runtime::findEeSyscallOverride(uint32_t syscallNumber, uint32_t &handler) const
{
    std::lock_guard lock(m_eeKernelStateMutex);
    const auto it = m_eeSyscallOverrides.find(syscallNumber);
    if (it == m_eeSyscallOverrides.end())
    {
        return false;
    }
    handler = it->second;
    return true;
}

void PS2Runtime::setEeSyscallOverride(uint8_t *rdram, uint32_t syscallNumber, uint32_t handler)
{
    constexpr uint32_t kTableBase = 0x80011F80u & 0x1FFFFFFFu;
    constexpr uint32_t kMirrorLimit = 0x00080000u;
    const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(syscallNumber)) * 4;
    const int64_t address = static_cast<int64_t>(kTableBase) + offset;

    std::lock_guard lock(m_eeKernelStateMutex);
    if (handler == 0u)
    {
        m_eeSyscallOverrides.erase(syscallNumber);
    }
    else
    {
        m_eeSyscallOverrides[syscallNumber] = handler;
    }
    if (!rdram || address < 0 || address + 4 > kMirrorLimit)
    {
        return;
    }
    const uint32_t guestAddress = static_cast<uint32_t>(address);
    std::memcpy(rdram + guestAddress, &handler, sizeof(handler));
    if (handler == 0u)
    {
        m_eeSyscallMirrorAddresses.erase(guestAddress);
    }
    else
    {
        m_eeSyscallMirrorAddresses.insert(guestAddress);
    }
}

void PS2Runtime::initializeEeKernelState(uint8_t *rdram)
{
    if (!rdram)
    {
        return;
    }
    constexpr uint32_t kTableGuestBase = 0x80011F80u;
    constexpr uint32_t kTableBase = kTableGuestBase & 0x1FFFFFFFu;
    constexpr uint32_t kMirrorLimit = 0x00080000u;
    constexpr uint32_t kProbeBase = 0x000002F0u;

    std::lock_guard lock(m_eeKernelStateMutex);
    for (const uint32_t address : m_eeSyscallMirrorAddresses)
    {
        const uint32_t zero = 0u;
        std::memcpy(rdram + address, &zero, sizeof(zero));
    }
    m_eeSyscallMirrorAddresses.clear();
    const uint32_t high = kTableGuestBase >> 16;
    const uint32_t low = kTableGuestBase & 0xFFFFu;
    std::memcpy(rdram + kProbeBase, &high, sizeof(high));
    std::memcpy(rdram + kProbeBase + 8u, &low, sizeof(low));
    m_eeSyscallMirrorAddresses.insert(kProbeBase);
    m_eeSyscallMirrorAddresses.insert(kProbeBase + 8u);

    for (const auto &[syscallNumber, handler] : m_eeSyscallOverrides)
    {
        const int64_t offset = static_cast<int64_t>(static_cast<int32_t>(syscallNumber)) * 4;
        const int64_t address = static_cast<int64_t>(kTableBase) + offset;
        if (address < 0 || address + 4 > kMirrorLimit)
        {
            continue;
        }
        const uint32_t guestAddress = static_cast<uint32_t>(address);
        std::memcpy(rdram + guestAddress, &handler, sizeof(handler));
        m_eeSyscallMirrorAddresses.insert(guestAddress);
    }
}

void PS2Runtime::HandleIntegerOverflow(R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_INTEGER_OVERFLOW);
}

void legendiaNameThread(const wchar_t *name); // below

void PS2Runtime::run()
{
    legendiaNameThread(L"legendia main/host"); // [legendia] the window, input and presentation
    m_stopRequested.store(false, std::memory_order_relaxed);
    ps2_stubs::resetSifState();
    resetIop();
    ps2_stubs::resetAudioStubState();
    ps2_stubs::resetMpegStubState();
    initializeEeKernelState(m_memory.getRDRAM());
    m_cpuContext.r[4] = _mm_setzero_si128();
    m_cpuContext.r[5] = _mm_setzero_si128();
    m_cpuContext.r[29] = _mm_set_epi64x(0, static_cast<int64_t>(PS2_RAM_SIZE - 0x10u));
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);
    m_debugRa.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)), std::memory_order_relaxed);
    m_debugSp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[29], 0)), std::memory_order_relaxed);
    m_debugGp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[28], 0)), std::memory_order_relaxed);

    RUNTIME_LOG("Starting execution at address 0x" << std::hex << m_cpuContext.pc << std::dec);

    // A blank image to use as a framebuffer
#if PS2X_HOST_SDL3
    Texture2D frameTex{}; // not used: the SDL3 host shows frames itself (ShowFrame)
#else
    Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, BLANK);
    Texture2D frameTex = LoadTextureFromImage(blank);
    UnloadImage(blank);
#endif

    std::atomic<bool> gameThreadFinished{false};

    // Rasterize on a GS thread so the EE keeps running while primitives are drawn; PS2X_GS_ASYNC=0 keeps
    // drawing on the game thread.
    {
        const char *asyncSetting = std::getenv("PS2X_GS_ASYNC");
        const char *renderer = std::getenv("PS2X_GS_RENDERER");
        bool parallelGs = false;
#if PS2X_HAS_PARALLEL_GS
        // [legendia] docs/plan.md phase 1b: paraLLEl-GS on the GPU is the default renderer (verified against PCSX2 over the
        // story, docs/journal/graphics.md "Phase 1b: paraLLEl-GS in the game"); PS2X_GS_RENDERER=software selects the software GS, which stays as the reference.
        // PS2X_GS_VERIFY (batch lockstep) and the PS2X_GS_* raster debug tools apply to the software GS only.
        const bool wantSoftware = (renderer && std::strcmp(renderer, "software") == 0) || std::getenv("PS2X_GS_VERIFY");
        if (!wantSoftware)
        {
            auto backend = std::make_unique<GSParallelBackend>();
#if PS2X_HOST_SDL3
            const bool present = !host::headless() && host::window();
            if (present)
                backend->SetPresentWindow(host::window());
#else
            const bool present = false;
#endif
            if (backend->Start())
            {
                m_gs.setRasterBackend(std::move(backend));
                parallelGs = true;
                g_gpuPresents = present;
            }
            else
                std::fprintf(stderr, "[gs] paraLLEl-GS unavailable, using the software GS\n");
        }
#else
        (void)renderer;
#endif
        if (!parallelGs && (!asyncSetting || asyncSetting[0] != '0'))
        {
            auto backend = std::make_unique<GSCpuBackend>();
            backend->SetAsync(true);
            backend->SetDisplayRegisters(&m_memory.gs());
            m_gs.setRasterBackend(std::move(backend));
        }
    }

    std::thread gameThread([&]()
                           {
        ThreadNaming::SetCurrentThreadName("GameThread");
        // [legendia] The EE FPU rounds every result toward zero and has no denormals (PCSX2: EE rounding
        // "Chop", FTZ/DAZ). Host round-to-nearest left values one ULP high, e.g. 1.0f where the game expects
        // 0.99999994f, which changes thresholds in game logic. MXCSR is per thread and all guest EE code runs here.
        _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x6000u /* RZ */ | 0x8000u /* FTZ */ | 0x0040u /* DAZ */);
        std::fesetround(FE_TOWARDZERO);
        try
        {
            m_eeScheduler->reset(m_memory.getRDRAM(), m_cpuContext);
            m_eeScheduler->run();
            uint32_t pc = m_debugPc.load(std::memory_order_relaxed);
            RUNTIME_LOG("Game thread returned. PC=0x" << std::hex << pc
                      << " RA=0x" << static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)) << std::dec << std::endl);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Error during program execution: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::cerr << "Error during program execution: unknown exception" << std::endl;
        }
        gameThreadFinished.store(true, std::memory_order_release); });

    uint64_t tick = 0;
    while (!isStopRequested() && !gameThreadFinished.load(std::memory_order_acquire))
    {
        PS2_IF_AGRESSIVE_LOGS({
            tick++;
            if ((tick % 120) == 0)
            {
                uint64_t curDma = m_memory.dmaStartCount();
                uint64_t curGif = m_memory.gifCopyCount();
                uint64_t curGs = m_memory.gsWriteCount();
                uint64_t curVif = m_memory.vifWriteCount();
                const GSRegisters &gs = m_memory.gs();
                const uint32_t dbgPc = m_debugPc.load(std::memory_order_relaxed);
                const uint32_t dbgRa = m_debugRa.load(std::memory_order_relaxed);
                const uint32_t dbgSp = m_debugSp.load(std::memory_order_relaxed);
                const uint32_t dbgGp = m_debugGp.load(std::memory_order_relaxed);
                const auto eeSnapshot = m_eeScheduler->snapshot();

                RUNTIME_LOG("[run:tick] tick=" << tick
                                               << " pc=0x" << std::hex << dbgPc
                                               << " ra=0x" << dbgRa
                                               << " sp=0x" << dbgSp
                                               << " gp=0x" << dbgGp
                                               << " dispfb1=0x" << gs.dispfb1
                                               << " display1=0x" << gs.display1
                                               << std::dec
                                               << " activeThreads=" << eeSnapshot.threads.size()
                                               << " dma=" << curDma
                                               << " gif=" << curGif
                                               << " gsw=" << curGs
                                               << " vif=" << curVif
                                               << std::endl);

            }
        });
        uint32_t presentWidth = FB_WIDTH;
        uint32_t presentHeight = DEFAULT_DISPLAY_HEIGHT;
#if PS2X_HOST_SDL3
        // [legendia] debug: PS2X_CLOSE_AT=<vblank> closes the game there as the window's close button does (the whole
        // shutdown runs; PS2X_BENCH ends the process without it).
        static const unsigned long long s_closeAt = []() { const char *v = std::getenv("PS2X_CLOSE_AT"); return v ? std::strtoull(v, nullptr, 10) : ~0ull; }();
        static bool s_inputQuit = false; // (the window was closed during the fast input fetch below)
        const auto refreshHostPad = [this]()
        {
            uint8_t padData[32] = {};
            m_padBackend.readState(0, 0, padData, sizeof(padData));
            ps2x::iop::HostPadState host;
            host.buttons = static_cast<uint16_t>(padData[2] | (padData[3] << 8));
            host.rx = padData[4];
            host.ry = padData[5];
            host.lx = padData[6];
            host.ly = padData[7];
            // Debug PS2X_PAD_LAT_LOG=1 (host_pad.h setPadLatencyMark): a new right stick value every 137 ms, each
            // noted with the time it was due, as a press that happened then and is seen when this loop next looks.
            static const bool s_lat = std::getenv("PS2X_PAD_LAT_LOG") != nullptr;
            if (s_lat)
            {
                static const auto s_t0 = std::chrono::steady_clock::now();
                static int64_t s_step = -1;
                const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - s_t0).count();
                const int64_t step = ns / 137000000ll;
                const uint8_t value = static_cast<uint8_t>(0x70u + (step % 32));
                static int64_t s_looks = 0, s_looksAt = 0;
                ++s_looks;
                if (ns - s_looksAt >= 5000000000ll)
                {
                    std::fprintf(stderr, "[pad lat] the host loop looked at the input %.0f times a second\n", static_cast<double>(s_looks) * 1e9 / static_cast<double>(ns - s_looksAt));
                    s_looks = 0;
                    s_looksAt = ns;
                }
                if (step != s_step)
                {
                    s_step = step;
                    ps2x::iop::setPadLatencyMark(value, std::chrono::duration_cast<std::chrono::nanoseconds>(s_t0.time_since_epoch()).count() + step * 137000000ll);
                }
                host.rx = value;
            }
            ps2x::iop::setHostPadState(host);
        };
        if (!host::pumpEvents() || s_inputQuit || g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) >= s_closeAt)
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
        UploadFrame(frameTex, this, presentWidth, presentHeight);
        {
            // The host loop runs at 60 Hz (raylib's SetTargetFPS did this before); the GPU GS presents on its own
            // thread at every guest vblank.
            static auto s_next = std::chrono::steady_clock::now();
            s_next += std::chrono::microseconds(16667);
            const auto now = std::chrono::steady_clock::now();
            static const bool s_unpaced = std::getenv("PS2X_UNPACED") && std::getenv("PS2X_UNPACED")[0] != '0'; // [legendia]
            if (s_next > now && !s_unpaced)
            {
                // [legendia] The player's input is fetched every 2 ms while this loop waits for its next turn (it was
                // once per turn, so a press was up to 16.7 ms old before anything could look at it).
                static const bool s_slowInput = std::getenv("PS2X_INPUT_60HZ") != nullptr; // debug: as before
                while (!s_slowInput && !s_inputQuit)
                {
                    const auto t = std::chrono::steady_clock::now();
                    if (s_next - t <= std::chrono::microseconds(2500))
                        break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (!host::pumpEvents())
                        s_inputQuit = true;
                    refreshHostPad();
                }
                std::this_thread::sleep_until(s_next);
            }
            else if (now - s_next > std::chrono::milliseconds(100))
                s_next = now;
        }
#else
        UploadFrame(frameTex, this, presentWidth, presentHeight);

        BeginDrawing();
        ClearBackground(BLACK);
        const float srcWidth = static_cast<float>(std::max<uint32_t>(1u, presentWidth));
        const float srcHeight = static_cast<float>(std::max<uint32_t>(1u, presentHeight));
        const float screenWidth = static_cast<float>(GetScreenWidth());
        const float screenHeight = static_cast<float>(GetScreenHeight());
        // [legendia] The GS always spreads DISPLAY.DW (2560 clocks) over the full TV width, whatever MAGH says:
        // a 512-wide mode (MAGH=4) fills the screen just like 640 (MAGH=3). Present every mode at 640 logical width.
        const float logicalWidth = std::max(srcWidth, 640.0f);
        const float scale = std::min(screenWidth / logicalWidth, screenHeight / srcHeight);
        const float dstWidth = logicalWidth * scale;
        const float dstHeight = srcHeight * scale;
        const Rectangle srcRect{0.0f, 0.0f, srcWidth, srcHeight};
        const Rectangle dstRect{
            (screenWidth - dstWidth) * 0.5f,
            (screenHeight - dstHeight) * 0.5f,
            dstWidth,
            dstHeight};
        DrawTexturePro(frameTex, srcRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        if (m_debugUiInitialized && m_debugUiDrawCallback)
        {
            m_debugUiDrawCallback(*this, m_debugUiUserData);
        }
        EndDrawing();
#endif

        {
            // [legendia] PS2X_SCREENSHOT_EVERY=N saves shot_<frame>.png every N presented frames (working directory).
            static const int s_shotEvery = []()
            {
                const char *value = std::getenv("PS2X_SCREENSHOT_EVERY");
                return value ? std::atoi(value) : 0;
            }();
            static uint64_t s_presentedFrames = 0;
            ++s_presentedFrames;
            g_legendiaPresentedFrames.store(s_presentedFrames, std::memory_order_relaxed);
            {
                // [legendia] Feed the host keyboard/gamepad to the IOP's emulated DualShock 2 (SIO2 port 0).
                // PS2X_AUTOPAD=<frame>:<hexmask>:<frames>,... presses the DualShock buttons in <hexmask>
                // (e.g. 8 = START, 4000 = CROSS) at presented frame <frame> for <frames> frames, for scripted tests.
                static const std::vector<std::array<uint64_t, 3>> s_autopad = []()
                {
                    std::vector<std::array<uint64_t, 3>> out;
                    const char *v = std::getenv("PS2X_AUTOPAD");
                    std::string str = v ? v : "";
                    size_t start = 0;
                    while (start < str.size())
                    {
                        size_t comma = str.find(',', start);
                        const std::string item = str.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                        unsigned long long f = 0, m = 0, n = 0;
                        if (std::sscanf(item.c_str(), "%llu:%llx:%llu", &f, &m, &n) == 3)
                            out.push_back({f, m, n});
                        if (comma == std::string::npos)
                            break;
                        start = comma + 1;
                    }
                    return out;
                }();
                // [legendia] PS2X_AUTOPAD_VSYNC=1 counts the script in guest vblanks instead of presented frames, so the
                // same presses land at the same game time whatever the emulation speed (repeatable benchmarks).
                static const bool s_autopadVsync = std::getenv("PS2X_AUTOPAD_VSYNC") != nullptr;
                const uint64_t padClock = s_autopadVsync ? m_eeScheduler->currentVSyncTick() : s_presentedFrames;
                uint16_t scripted = 0;
                for (const auto &press : s_autopad)
                    if (padClock >= press[0] && padClock < press[0] + press[2])
                        scripted = static_cast<uint16_t>(scripted | static_cast<uint16_t>(press[1]));
                {
                    // [legendia] PS2X_BENCH=<a>,<b>: host seconds from guest vblank a to b, printed, then the runner exits.
                    static const std::array<uint64_t, 2> s_bench = []()
                    {
                        std::array<uint64_t, 2> r{0u, 0u};
                        if (const char *v = std::getenv("PS2X_BENCH"))
                        {
                            unsigned long long a = 0, b = 0;
                            if (std::sscanf(v, "%llu,%llu", &a, &b) == 2)
                                r = {a, b};
                        }
                        return r;
                    }();
                    static std::chrono::steady_clock::time_point s_benchStart{};
                    static bool s_benchStarted = false;
                    if (s_bench[1] > s_bench[0])
                    {
                        const uint64_t tick = m_eeScheduler->currentVSyncTick();
                        if (!s_benchStarted && tick >= s_bench[0])
                        {
                            s_benchStarted = true;
                            s_benchStart = std::chrono::steady_clock::now();
                        }
                        else if (s_benchStarted && tick >= s_bench[1])
                        {
                            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_benchStart).count();
                            std::fprintf(stderr, "[bench] vblank %llu..%llu: %.2f s, %.2f vblank/s\n", static_cast<unsigned long long>(s_bench[0]),
                                         static_cast<unsigned long long>(tick), secs, static_cast<double>(tick - s_bench[0]) / secs);
                            // The vblank's marker (vsyncTick, [gshash]) may still be in the feed queue: let it run first,
                            // so the last hash line is printed as with the synchronous feed.
                            const auto waitStart = std::chrono::steady_clock::now();
                            while (m_memory.gs().vsyncTick.load(std::memory_order_acquire) < tick &&
                                   std::chrono::steady_clock::now() - waitStart < std::chrono::seconds(10))
                                std::this_thread::yield();
                            m_memory.syncFeed(PS2Memory::FeedSync::Sync);
                            std::fflush(stderr);
                            std::_Exit(0);
                        }
                    }
                }
                {
                    // [legendia] PS2X_PADCTL=<file>: live pad control for driving a headless run from outside. The file
                    // holds lines "<hexmask> <vblanks>" (0 = release); they run one after another from the moment the
                    // file is seen, and the runner deletes it once read. Checked every 10 presented frames.
                    static const char *s_padCtl = std::getenv("PS2X_PADCTL");
                    static std::vector<std::pair<uint16_t, uint64_t>> s_ctlQueue;
                    static uint64_t s_ctlUntil = 0;
                    static uint16_t s_ctlMask = 0;
                    const uint64_t tick = m_eeScheduler->currentVSyncTick();
                    if (s_padCtl && (s_presentedFrames % 10u) == 0u)
                    {
                        std::FILE *f = std::fopen(s_padCtl, "rb");
                        if (f)
                        {
                            // A file starting with "dump" writes EE RAM to <file>.ram instead (debug).
                            char head[5] = {};
                            if (std::fread(head, 1, 4, f) == 4 && std::strcmp(head, "dump") == 0)
                            {
                                std::fclose(f);
                                std::remove(s_padCtl);
                                if (std::FILE *o = std::fopen((std::string(s_padCtl) + ".ram").c_str(), "wb"))
                                {
                                    std::fwrite(m_memory.getRDRAM(), 1, PS2_RAM_SIZE, o);
                                    std::fclose(o);
                                }
                                std::fprintf(stderr, "[padctl] vblank %llu: RAM dumped\n", static_cast<unsigned long long>(tick));
                                f = nullptr;
                            }
                            else
                                std::rewind(f);
                        }
                        if (f)
                        {
                            unsigned int m = 0;
                            unsigned long long n = 0;
                            while (std::fscanf(f, "%x %llu", &m, &n) == 2)
                                s_ctlQueue.emplace_back(static_cast<uint16_t>(m), n);
                            std::fclose(f);
                            std::remove(s_padCtl);
                            std::fprintf(stderr, "[padctl] vblank %llu: %zu steps queued\n", static_cast<unsigned long long>(tick),
                                         s_ctlQueue.size());
                        }
                    }
                    if (tick >= s_ctlUntil)
                    {
                        s_ctlMask = 0;
                        if (!s_ctlQueue.empty())
                        {
                            s_ctlMask = s_ctlQueue.front().first;
                            s_ctlUntil = tick + s_ctlQueue.front().second;
                            s_ctlQueue.erase(s_ctlQueue.begin());
                        }
                    }
                    scripted = static_cast<uint16_t>(scripted | s_ctlMask);
                }
                extern void legendiaSetScriptedPadPress(uint16_t pressedMask);
                legendiaSetScriptedPadPress(scripted);
                refreshHostPad();
            }
            {
                // [legendia] PS2X_DUMP_RAM_WHEN=<hexaddr>:<hexvalue> dumps ram_dump.bin + spr_dump.bin once the
                // 32-bit guest word at <hexaddr> equals <hexvalue> (checked once per presented frame).
                static bool s_dumped = false;
                static const char *s_cond = std::getenv("PS2X_DUMP_RAM_WHEN") ? std::getenv("PS2X_DUMP_RAM_WHEN")
                                            : (std::getenv("PS2X_DUMP_RAM_AT_FRAME") ? "0:ffffffff" : nullptr);
                if (s_cond && !s_dumped)
                {
                    const char *colon = std::strchr(s_cond, ':');
                    if (colon)
                    {
                        const uint32_t addr = static_cast<uint32_t>(std::strtoul(s_cond, nullptr, 16)) & PS2_RAM_MASK;
                        const uint32_t want = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 16));
                        uint32_t have = 0;
                        std::memcpy(&have, m_memory.getRDRAM() + addr, 4);
                        if (have == want ||
                            (std::getenv("PS2X_DUMP_RAM_AT_FRAME") && s_presentedFrames == std::strtoull(std::getenv("PS2X_DUMP_RAM_AT_FRAME"), nullptr, 10)))
                        {
                            s_dumped = true;
                            if (FILE *f = std::fopen("ram_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getRDRAM(), 1, PS2_RAM_SIZE, f);
                                std::fclose(f);
                            }
                            if (m_boundGSVram)
                                if (FILE *f = std::fopen("vram_dump.bin", "wb"))
                                {
                                    std::fwrite(m_boundGSVram, 1, PS2_GS_VRAM_SIZE, f);
                                    std::fclose(f);
                                }
                            m_memory.syncFeed(PS2Memory::FeedSync::Sync);
                            if (FILE *f = std::fopen("vu1_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getVU1Data(), 1, PS2_VU1_DATA_SIZE, f);
                                std::fclose(f);
                            }
                            if (FILE *f = std::fopen("vu1code_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getVU1Code(), 1, PS2_VU1_CODE_SIZE, f);
                                std::fclose(f);
                            }
                            if (FILE *f = std::fopen("spr_dump.bin", "wb"))
                            {
                                std::fwrite(m_memory.getScratchpad(), 1, PS2_SCRATCHPAD_SIZE, f);
                                std::fclose(f);
                            }
                            if (m_iopSubsystem) // [legendia] IOP RAM (2 MB) for driver state comparisons
                            {
                                std::vector<uint8_t> iop(0x200000u);
                                std::unique_lock<std::mutex> iopLock; // this thread is not a sync point
                                if (m_iopWorker)
                                    iopLock = std::unique_lock<std::mutex>(m_iopWorker->runMutex);
                                if (m_iopSubsystem->readMemory(0u, iop.data(), iop.size()))
                                    if (FILE *f = std::fopen("iop_dump.bin", "wb"))
                                    {
                                        std::fwrite(iop.data(), 1, iop.size(), f);
                                        std::fclose(f);
                                    }
                            }
                            if (m_eeScheduler) // [legendia] EE thread/semaphore state next to the RAM dump
                            {
                                const EeKernelSnapshot snap = m_eeScheduler->snapshot();
                                if (FILE *f = std::fopen("threads.txt", "w"))
                                {
                                    std::fprintf(f, "running=%d eeCycle=%llu\n", snap.runningThreadId, static_cast<unsigned long long>(snap.eeCycle));
                                    for (const EeThreadSnapshot &t : snap.threads)
                                        std::fprintf(f, "thread %d pc=0x%x ra=0x%x sp=0x%x entry=0x%x prio=%d/%d status=%d wait=%d waitId=%d suspend=%d wakeups=%u depth=%u\n",
                                                     t.id, t.pc, t.ra, t.sp, t.entry, t.currentPriority, t.initialPriority, static_cast<int>(t.status),
                                                     static_cast<int>(t.waitReason), t.waitId, t.suspendCount, t.wakeupCount, t.invocationDepth);
                                    for (const EeSemaphoreSnapshot &sem : snap.semaphores)
                                        std::fprintf(f, "sema %d count=%d max=%d\n", sem.id, sem.count, sem.maxCount);
                                    std::fclose(f);
                                }
                            }
                            std::cerr << "[dump] RAM dumped at presented frame " << s_presentedFrames << std::endl;
                        }
                    }
                }
            }
            if ((s_presentedFrames % 60u) == 0u)
            {
                extern void legendiaDumpGsPrimStats(uint64_t frame);
                legendiaDumpGsPrimStats(s_presentedFrames);
            }
            // [legendia] PS2X_SCREENSHOT_VSYNC=1: every N guest vblanks instead, named shot_vNNNNNN.png by vblank, so
            // shots of scripted runs line up with PS2X_AUTOPAD_VSYNC whatever the emulation speed.
            static const bool s_shotVsync = std::getenv("PS2X_SCREENSHOT_VSYNC") != nullptr;
            static uint64_t s_lastShotTick = 0;
            const uint64_t shotTick = m_eeScheduler->currentVSyncTick();
            // PS2X_SCREENSHOT_FROM=<vblank>: no shots before that vblank (dense shots of one moment).
            static const uint64_t s_shotFrom = []() { const char *v = std::getenv("PS2X_SCREENSHOT_FROM"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
            const bool shotDue = s_shotEvery > 0 && shotTick >= s_shotFrom &&
                                 (s_shotVsync ? (shotTick / static_cast<uint64_t>(s_shotEvery) != s_lastShotTick / static_cast<uint64_t>(s_shotEvery))
                                              : (s_presentedFrames % static_cast<uint64_t>(s_shotEvery)) == 0u);
            if (s_shotVsync)
                s_lastShotTick = shotTick;
            if (shotDue)
            {
                char name[64];
                if (s_shotVsync)
                    std::snprintf(name, sizeof(name), "shot_v%06llu.png", static_cast<unsigned long long>(shotTick));
                else
                    std::snprintf(name, sizeof(name), "shot_%06llu.png", static_cast<unsigned long long>(s_presentedFrames));
#if PS2X_HOST_SDL3
                // The latest latched frame at its own size (the window shows it scaled to 640 logical width).
                if (!g_lastFrame.empty())
                {
                    Image shot{g_lastFrame.data(), static_cast<int>(g_lastFrameWidth), static_cast<int>(g_lastFrameHeight), 1,
                               PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
                    ExportImage(shot, name);
                }
#else
                // TakeScreenshot() scales by the monitor DPI and reads past the real framebuffer; read it 1:1 instead.
                const int w = GetRenderWidth();
                const int h = GetRenderHeight();
                unsigned char *pixels = rlReadScreenPixels(w, h);
                Image shot{pixels, w, h, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
                ExportImage(shot, name);
                RL_FREE(pixels);
#endif
            }
        }

#if !PS2X_HOST_SDL3
        if (WindowShouldClose())
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
#endif
    }

    requestStop();
    if (gameThread.joinable())
    {
        gameThread.join();
    }

    if (m_debugUiInitialized && m_debugUiShutdownCallback)
    {
        m_debugUiShutdownCallback(*this, m_debugUiUserData);
        m_debugUiInitialized = false;
    }
#if PS2X_HOST_SDL3
    // The GS backend (and its swapchain on the window) goes before the window.
    m_memory.stopFeedThread();
    m_gs.setRasterBackend(nullptr);
    host::shutdown();
#else
    UnloadTexture(frameTex);
    CloseWindow();
#endif

    RUNTIME_LOG("[run] exiting loop");
}


struct LegendiaWriterMap
{
    uint32_t start = 0, end = 0;
    std::vector<uint32_t> pcs, ras;
};
static LegendiaWriterMap &legendiaWriterMap()
{
    static LegendiaWriterMap m = []()
    {
        LegendiaWriterMap r;
        if (const char *v = std::getenv("PS2X_WRITER_MAP"))
        {
            unsigned long a = 0, b = 0;
            if (std::sscanf(v, "%lx,%lx", &a, &b) == 2 && b > a)
            {
                r.start = static_cast<uint32_t>(a) & ~3u;
                r.end = static_cast<uint32_t>(b);
                r.pcs.assign((r.end - r.start) / 4u + 1u, 0u);
                r.ras.assign(r.pcs.size(), 0u);
            }
        }
        return r;
    }();
    return m;
}
// Writes the writer map (u32 start, u32 end, then u32 pc and u32 ra per word); nothing without PS2X_WRITER_MAP.
void legendiaWriterMapDump(const char *path)
{
    auto &m = legendiaWriterMap();
    if (m.pcs.empty())
        return;
    if (std::FILE *f = std::fopen(path, "wb"))
    {
        const uint32_t hdr[2] = {m.start, m.end};
        std::fwrite(hdr, 4, 2, f);
        for (size_t i = 0; i < m.pcs.size(); ++i)
        {
            const uint32_t w[2] = {m.pcs[i], m.ras[i]};
            std::fwrite(w, 4, 2, f);
        }
        std::fclose(f);
    }
}

// Returns the pc (and ra) of the last store to that word, 0 when untracked.
uint32_t legendiaWriterOf(uint32_t addr, uint32_t *ra)
{
    auto &m = legendiaWriterMap();
    const uint32_t p = addr & PS2_RAM_MASK;
    if (m.pcs.empty() || p < m.start || p >= m.end)
    {
        if (ra)
            *ra = 0;
        return 0;
    }
    if (ra)
        *ra = m.ras[(p - m.start) >> 2];
    return m.pcs[(p - m.start) >> 2];
}

// [legendia] Frame interpolation (legendia/frame_interpolation.h): the shadow VU1 runs the same program on the shadow data memory
// (the in-between transform blocks) after the real one; its XGKICK packets go only to the shadow GS. It never touches
// VPU_STAT or the EE.
void PS2Runtime::runVu1Shadow(uint32_t startPC, uint32_t top, uint32_t itop, bool resume)
{
    // On the shadow thread (legendia/shadow_pipeline.h), with the D/T bits the real program ran with.
    legendia_shadow::run(startPC, top, itop, resume, m_vu1.state().dBitEnabled, m_vu1.state().tBitEnabled);
}

// [legendia] A name for the current thread (Windows thread description): per-thread measurements tell the EE thread,
// the VU1/feed thread and the GS worker apart by it (scripts/perf/sampler/threadtimes).
#if defined(_WIN32)
extern "C" __declspec(dllimport) long __stdcall SetThreadDescription(void *thread, const wchar_t *description);
extern "C" __declspec(dllimport) void *__stdcall GetCurrentThread();
#endif
void legendiaNameThread(const wchar_t *name)
{
#if defined(_WIN32)
    SetThreadDescription(GetCurrentThread(), name);
#else
    (void)name;
#endif
}

// [legendia] PS2X_WATCH, read once; the generated code's stores test it inline (ps2_runtime_macros.h).
bool g_ps2WatchEnabled = std::getenv("PS2X_WATCH") != nullptr;
bool legendiaWatchHit(uint32_t guestAddr, uint32_t size, uint64_t valueLo, uint64_t valueHi, const char *op, uint32_t pc, uint32_t ra);
void ps2WatchWrite(uint32_t addr, uint32_t size, uint64_t lo, uint64_t hi, const char *op, uint32_t pc, const R5900Context *ctx)
{
    const bool hit = legendiaWatchHit(addr, size, lo, hi, op, pc, ctx ? static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[31])) : 0u);
    // [legendia] debug: PS2X_WATCH_STACK=<hex address> (with PS2X_WATCH covering it): at a store to exactly that address,
    // also the words on the guest stack that look like return addresses (code range, word aligned), nearest first: who
    // called the function that stores. From PS2X_WATCH_FROM on.
    static const uint32_t s_stackAddr = []() { const char *v = std::getenv("PS2X_WATCH_STACK"); return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : 0u; }();
    extern uint8_t *g_legendiaRdramForDebug;
    if (hit && s_stackAddr && (addr & 0x1FFFFFFFu) == s_stackAddr && ctx && g_legendiaRdramForDebug)
    {
        static const long long s_from = []() { const char *v = std::getenv("PS2X_WATCH_FROM"); return v ? std::atoll(v) : 0LL; }();
        if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) >= s_from)
        {
            const uint32_t sp = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx->r[29])) & 0x1FFFFFFFu;
            std::cerr << "[watch]   stack from 0x" << std::hex << sp << ":";
            int shown = 0;
            for (uint32_t a = sp & ~3u; a + 4u <= PS2_RAM_SIZE && a < sp + 0x800u && shown < 40; a += 4u)
            {
                uint32_t w;
                std::memcpy(&w, g_legendiaRdramForDebug + a, 4);
                if (w >= 0x100000u && w < 0x3A0000u && (w & 3u) == 0u)
                {
                    std::cerr << " +0x" << (a - sp) << "=0x" << w;
                    ++shown;
                }
            }
            std::cerr << std::dec << std::endl;
        }
    }
}

// [legendia] debug: guest store watchpoints (see ps2TraceGuestWrite)
bool legendiaWatchHit(uint32_t guestAddr, uint32_t size, uint64_t valueLo, uint64_t valueHi, const char *op, uint32_t pc, uint32_t ra)
{
    static std::vector<uint32_t> s_addrs = []()
    {
        std::vector<uint32_t> out;
        const char *v = std::getenv("PS2X_WATCH");
        std::string str = v ? v : "";
        size_t start = 0;
        while (start < str.size())
        {
            size_t comma = str.find(',', start);
            out.push_back(static_cast<uint32_t>(std::strtoul(str.substr(start, comma - start).c_str(), nullptr, 16)));
            if (comma == std::string::npos)
                break;
            start = comma + 1;
        }
        return out;
    }();
    // [legendia] debug: PS2X_WRITER_MAP=<start hex>,<end hex> (with PS2X_WATCH set, e.g. to 0): remembers which
    // instruction (pc, ra) last stored each word of that RAM range; legendiaWriterOf reads it (VIF1 tag dump).
    {
        auto &m = legendiaWriterMap();
        if (!m.pcs.empty())
        {
            const uint32_t p = guestAddr & PS2_RAM_MASK;
            for (uint32_t a = p & ~3u; a < p + size; a += 4u)
                if (a >= m.start && a < m.end)
                {
                    m.pcs[(a - m.start) >> 2] = pc;
                    m.ras[(a - m.start) >> 2] = ra;
                }
        }
    }
    static std::atomic<int> s_hits{0};
    auto norm = [](uint32_t x) -> uint32_t
    {
        const uint32_t p = x & 0x1FFFFFFFu;
        if ((x & 0xF0000000u) == 0x70000000u || (p >= 0x10000000u && p < 0x10004000u && (x & 0xF0000000u) == 0x70000000u))
            return 0x70000000u | (x & 0x3FFFu); // scratchpad
        return x & PS2_RAM_MASK;
    };
    const uint32_t a = norm(guestAddr);
    for (uint32_t base : s_addrs)
    {
        const uint32_t b = norm(base);
        if (a + size > b && a < b + 0xE0u)
        {
            // PS2X_WATCH_FROM=<vblank> starts logging later, PS2X_WATCH_MAX=<n> raises the 400 hit cap.
            static const long long s_watchFrom = []() { const char *v = std::getenv("PS2X_WATCH_FROM"); return v ? std::atoll(v) : 0LL; }();
            static const int s_watchMax = []() { const char *v = std::getenv("PS2X_WATCH_MAX"); return v ? std::atoi(v) : 400; }();
            extern std::atomic<uint64_t> g_legendiaPresentedFrames;
            if (static_cast<long long>(g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed)) < s_watchFrom)
                return true;
            if (s_hits.fetch_add(1) < s_watchMax)
                std::cerr << "[watch] vb=" << g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed) << " pc=0x" << std::hex << pc << " ra=0x" << ra << " " << op << " addr=0x" << guestAddr << " (+0x" << (a - b)
                          << ") lo=0x" << valueLo << " hi=0x" << valueHi << std::dec << std::endl;
            return true;
        }
    }
    return false;
}
