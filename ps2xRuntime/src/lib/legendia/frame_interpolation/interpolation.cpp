// [legendia] Frame interpolation, see runtime/legendia/frame_interpolation.h.
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/ps2_memory.h"

#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

std::atomic<uint64_t> g_shadowBusyNs{0}; // time the shadow thread worked (legendia/frame_interpolation/shadow_pipeline.cpp), PS2X_INTERP_LOG
std::atomic<uint64_t> g_shadowFullWaitNs{0}, g_shadowQueueMax{0}; // feed thread waiting for the shadow thread's queue

namespace legendia_interp
{
    namespace
    {
        constexpr uint32_t kRows = 7u;

        struct Block
        {
            uint64_t frame = 0;
            float m[kRows][4]{};
        };
        struct Patch
        {
            uint64_t frame = 0;
            uint8_t real[16]{};
            uint8_t interp[16]{};
        };

        // All EE thread (game hooks and the DMA run there).
        uint64_t s_chains = 0;    // VIF1 chains started; the frame label of the blocks written before the next one
        uint64_t s_hookFrame = ~0ull;
        uint64_t s_frameVsync[2] = {0, 0}; // vblank of the current and previous frame's first block
        bool s_frameSmooth = false;        // the previous frame lasted at least two vblanks (30 Hz logic)
        std::unordered_map<uint64_t, Block> s_blocks;      // (site, ordinal, key) -> last block
        std::unordered_map<uint64_t, uint32_t> s_ordinals; // (site, key) -> blocks seen this frame
        std::unordered_map<uint32_t, Patch> s_patches;     // packet qword address -> in-between data
        // One bit per RAM qword: a patch may exist there (the DMA checks every qword of the chain; the bit spares the
        // map lookup for all but the few thousand patched ones).
        std::vector<uint64_t> s_patchBits(PS2_RAM_SIZE / 16u / 64u, 0u);
        inline void setBit(uint32_t a) { s_patchBits[(a >> 4) >> 6] |= 1ull << ((a >> 4) & 63u); }
        inline void clearBit(uint32_t a) { s_patchBits[(a >> 4) >> 6] &= ~(1ull << ((a >> 4) & 63u)); }
        inline bool testBit(uint32_t a) { return (s_patchBits[(a >> 4) >> 6] >> ((a >> 4) & 63u)) & 1u; }
        uint64_t s_lastShown = 0;

        std::atomic<uint64_t> s_shadowDone{0};
        std::atomic<uint64_t> s_mainDone{0}; // the last chain with in-between data the real pipeline has processed
        uint64_t s_skipped = 0;
        uint64_t s_waitNs = 0; // vsync time spent waiting for the shadow thread

        // PS2X_INTERP_LOG=1: per hook site, blocks seen / blended / refused (no previous, cut, not 30 Hz), and
        // qwords replaced in the chains, every 300 chains.
        struct SiteStats
        {
            uint64_t blocks = 0, blended = 0, noPrev = 0, cut = 0, notSmooth = 0;
        } s_site[4];
        uint64_t s_applied = 0, s_rejected = 0;

        float readFloat(const uint8_t *rdram, uint32_t address)
        {
            float f;
            std::memcpy(&f, rdram + (address & (PS2_RAM_SIZE - 1u)), sizeof(f));
            return f;
        }

        void newFrame(uint64_t frame, uint64_t now)
        {
            s_hookFrame = frame;
            s_ordinals.clear();
            s_frameVsync[1] = s_frameVsync[0];
            s_frameVsync[0] = now;
            s_frameSmooth = now - s_frameVsync[1] >= 2u;
            for (auto it = s_patches.begin(); it != s_patches.end();)
            {
                if (it->second.frame + 1u < frame)
                {
                    clearBit(it->first);
                    it = s_patches.erase(it);
                }
                else
                    ++it;
            }
            if ((frame & 63u) == 0u)
                for (auto it = s_blocks.begin(); it != s_blocks.end();)
                    it = it->second.frame + 2u < frame ? s_blocks.erase(it) : std::next(it);
        }

        // A cut (camera jump, teleport, first frame of a scene): the transform changed too much to blend.
        bool isCut(const Block &a, const Block &b)
        {
            float scale = 1.0f, diff = 0.0f;
            for (uint32_t r = 0; r < 4u; ++r)
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    scale = std::max(scale, std::max(std::fabs(a.m[r][c]), std::fabs(b.m[r][c])));
                    diff = std::max(diff, std::fabs(a.m[r][c] - b.m[r][c]));
                }
            return diff > 0.25f * scale;
        }
    }

    bool enabled()
    {
        static const bool s_on = []()
        {
            const char *v = std::getenv("PS2X_INTERP");
            return v && v[0] != '0';
        }();
        return s_on;
    }

    Target &target()
    {
        static thread_local Target t = Target::Both;
        return t;
    }

    void onBlock(uint32_t site, uint32_t key, uint32_t packetAddr, const uint8_t *rdram, uint64_t vblank)
    {
        if (!enabled())
            return;
        if (s_hookFrame != s_chains)
            newFrame(s_chains, vblank);
        const uint64_t siteKey = (static_cast<uint64_t>(site) << 32) | key;
        const uint32_t ordinal = s_ordinals[siteKey]++;
        const uint64_t blockKey = (static_cast<uint64_t>(site) << 56) | (static_cast<uint64_t>(ordinal & 0xFFFFFFu) << 32) | key;

        static int s_trace = []() { const char *v = std::getenv("PS2X_INTERP_TRACE"); return v ? std::atoi(v) : 0; }();
        if (s_trace > 0 && s_hookFrame > 1000u)
        {
            --s_trace;
            std::fprintf(stderr, "[interp] frame %llu site %u key 0x%x packet 0x%x\n", static_cast<unsigned long long>(s_hookFrame), site, key,
                         packetAddr);
        }
        Block cur;
        cur.frame = s_hookFrame;
        bool finite = true;
        for (uint32_t r = 0; r < kRows; ++r)
            for (uint32_t c = 0; c < 4u; ++c)
            {
                cur.m[r][c] = readFloat(rdram, packetAddr + r * 16u + c * 4u);
                finite = finite && std::isfinite(cur.m[r][c]);
            }
        Block &prev = s_blocks[blockKey];
        const bool havePrev = prev.frame + 1u == cur.frame;
        SiteStats &st = s_site[site & 3u];
        ++st.blocks;
        if (!havePrev)
            ++st.noPrev;
        else if (!s_frameSmooth)
            ++st.notSmooth;
        else if (finite && isCut(prev, cur))
            ++st.cut;
        // PS2X_INTERP_SITES=<mask>: debug, blend only these hook sites (bit 1 rigid models, 2 bones, 3 map sections).
        static const uint32_t s_sites = []() { const char *v = std::getenv("PS2X_INTERP_SITES"); return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : ~0u; }();
        if (havePrev && finite && s_frameSmooth && !isCut(prev, cur) && (s_sites & (1u << site)) != 0u)
        {
            ++st.blended;
            for (uint32_t r = 0; r < kRows; ++r)
            {
                const uint32_t at = (packetAddr + r * 16u) & (PS2_RAM_SIZE - 1u) & ~15u;
                setBit(at);
                Patch &p = s_patches[at];
                p.frame = cur.frame;
                std::memcpy(p.real, &cur.m[r][0], 16u);
                float mid[4];
                for (uint32_t c = 0; c < 4u; ++c)
                    mid[c] = 0.5f * (prev.m[r][c] + cur.m[r][c]);
                std::memcpy(p.interp, mid, 16u);
            }
        }
        prev = cur;
    }

    void onVif1ChainStart()
    {
        if (!enabled())
            return;
        ++s_chains;
        static const bool s_log = std::getenv("PS2X_INTERP_LOG") != nullptr;
        if (s_log && (s_chains % 300u) == 0u)
        {
            static auto s_since = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            const double secs = std::chrono::duration<double>(now - s_since).count();
            s_since = now;
            std::fprintf(stderr, "[interp] chain %llu: qwords replaced %llu, refused %llu, pictures late %llu, shadow thread busy %.0f%%, vsync waited %.0f ms;",
                         static_cast<unsigned long long>(s_chains), static_cast<unsigned long long>(s_applied),
                         static_cast<unsigned long long>(s_rejected), static_cast<unsigned long long>(s_skipped),
                         100.0 * g_shadowBusyNs.exchange(0u) / 1e9 / std::max(secs, 1e-9), s_waitNs / 1e6);
            std::fprintf(stderr, " feed waited for the shadow queue %.0f ms, queue max %llu;", g_shadowFullWaitNs.exchange(0u) / 1e6,
                         static_cast<unsigned long long>(g_shadowQueueMax.exchange(0u)));
            s_waitNs = 0;
            for (uint32_t i = 1; i < 4u; ++i)
                std::fprintf(stderr, " site %u: blocks %llu blended %llu noprev %llu cut %llu not30 %llu;", i,
                             static_cast<unsigned long long>(s_site[i].blocks), static_cast<unsigned long long>(s_site[i].blended),
                             static_cast<unsigned long long>(s_site[i].noPrev), static_cast<unsigned long long>(s_site[i].cut),
                             static_cast<unsigned long long>(s_site[i].notSmooth));
            std::fputc('\n', stderr);
            s_applied = s_rejected = 0;
            for (auto &x : s_site)
                x = {};
        }
    }

    bool patchFor(uint32_t address, const uint8_t *ramQword, uint8_t out[16])
    {
        address &= PS2_RAM_SIZE - 1u;
        if (!testBit(address))
            return false;
        auto it = s_patches.find(address);
        if (it == s_patches.end())
            return false;
        if (it->second.frame + 1u < s_chains || std::memcmp(it->second.real, ramQword, 16u) != 0)
        {
            ++s_rejected;
            return false;
        }
        ++s_applied;
        std::memcpy(out, it->second.interp, 16u);
        return true;
    }

    const uint64_t *patchBits()
    {
        return s_patchBits.data();
    }

    uint64_t noteShadowChain()
    {
        return s_chains;
    }

    void shadowChainDone(uint64_t id)
    {
        uint64_t seen = s_shadowDone.load(std::memory_order_relaxed);
        while (seen < id && !s_shadowDone.compare_exchange_weak(seen, id, std::memory_order_release))
        {
        }
    }

    void mainChainDone(uint64_t id)
    {
        uint64_t seen = s_mainDone.load(std::memory_order_relaxed);
        while (seen < id && !s_mainDone.compare_exchange_weak(seen, id, std::memory_order_release))
        {
        }
    }

    bool takeShowShadow()
    {
        if (!enabled())
            return false;
        // The real picture of the newest chain is in the real GS once the feed thread has processed it: show its
        // in-between picture at this vblank (the real one follows at the next). The shadow thread works in parallel;
        // when it is behind, wait briefly, and drop this one in-between picture rather than show it after the real one.
        const uint64_t latest = s_mainDone.load(std::memory_order_acquire);
        if (latest <= s_lastShown)
            return false;
        s_lastShown = latest;
        const auto waitStart = std::chrono::steady_clock::now();
        struct Account
        {
            std::chrono::steady_clock::time_point start;
            ~Account() { s_waitNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()); }
        } account{waitStart};
        const auto deadline = waitStart + std::chrono::milliseconds(8);
        while (s_shadowDone.load(std::memory_order_acquire) < latest)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                ++s_skipped;
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }
}
