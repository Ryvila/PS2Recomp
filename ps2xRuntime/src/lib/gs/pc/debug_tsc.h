// [legendia] Debug (PS2X_PC_TSC=1): the GS worker's time by part, each part's own time without the parts it calls,
// printed every 300 pictures. A time-stamp read at each end of a part; off, it is one test of a constant.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <intrin.h>

namespace ps2x::pc_renderer
{
struct PcTsc
{
    enum Kind { kPlay, kSeries, kModelFirst, kModelLater, kModelData, kFlush, kBind, kTarget, kLoad, kWriteBack, kTransfer, kClut, kScanout, kEffect, kKinds };
    static inline const bool on = std::getenv("PS2X_PC_TSC") != nullptr;
    static inline uint64_t own[kKinds] = {}, calls[kKinds] = {};
    static inline uint64_t inner[64] = {}; // per depth: the time of the parts called from the open one
    static inline int depth = 0;
    int kind;
    uint64_t t0;
    explicit PcTsc(int k) : kind(k), t0(on ? __rdtsc() : 0u)
    {
        if (on && depth < 63)
            inner[++depth] = 0u;
    }
    ~PcTsc()
    {
        if (!on || depth <= 0)
            return;
        const uint64_t all = __rdtsc() - t0;
        own[kind] += all - inner[depth];
        ++calls[kind];
        inner[--depth] += all;
    }
    static void picture()
    {
        if (!on)
            return;
        static uint64_t s_n = 0, s_t = __rdtsc();
        static auto s_c = std::chrono::steady_clock::now();
        if (++s_n % 300u != 0u)
            return;
        static const char *const names[kKinds] = {"other calls", "series", "model first strips", "model later strips", "model data", "flushBatch", "bindTexture", "resolveTarget",
                                                 "loadPages", "writeBack", "transfers", "palette loads", "scanout", "native effects"};
        const uint64_t t = __rdtsc();
        const auto c = std::chrono::steady_clock::now();
        const double ns = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(c - s_c).count()) / static_cast<double>(t - s_t);
        std::fprintf(stderr, "[pc tsc] us a picture:");
        double sum = 0.0;
        for (int k = 0; k < kKinds; ++k)
        {
            const double us = static_cast<double>(own[k]) * ns / 300e3;
            sum += us;
            std::fprintf(stderr, " %s %.0f (%llu);", names[k], us, static_cast<unsigned long long>(calls[k] / 300u));
            own[k] = calls[k] = 0u;
        }
        std::fprintf(stderr, " sum %.0f\n", sum);
        s_t = t;
        s_c = c;
    }
};
} // namespace ps2x::pc_renderer
