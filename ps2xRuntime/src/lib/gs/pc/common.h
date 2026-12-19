// The PC renderer's shared definitions: GS page geometry and page sets, the debug and tuning switches read from the
// environment, the push constant and vertex layouts shared with the shaders, and the render scale.
#pragma once

#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_types.h"

#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace ps2x::pc_renderer
{
constexpr uint32_t kPages = 512u;      // 4 MB of GS VRAM in 8 KB pages
constexpr uint32_t kTargetRows = 2048; // the most rows a target image grows to (the GS addresses 2048)

struct PageDims
{
    uint32_t w, h;
};
[[gnu::always_inline]] inline PageDims pageDims(uint32_t psm)
{
    switch (psm)
    {
    case GS_PSM_CT32:
    case GS_PSM_CT24:
    case GS_PSM_Z32:
    case GS_PSM_Z24:
    case GS_PSM_T8H:
    case GS_PSM_T4HL:
    case GS_PSM_T4HH:
        return {64, 32};
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        return {64, 64};
    case GS_PSM_T8:
        return {128, 64};
    case GS_PSM_T4:
        return {128, 128};
    default:
        return {64, 32};
    }
}
inline bool isDepthPsm(uint32_t psm) { return (psm & 0x30u) == 0x30u; }

using PageSet = std::bitset<kPages>;

// [legendia] A run of pages [start, start + len) of a set, by its 64-bit words: a rectangle of a buffer is one run per
// row of pages, and a draw asks about its rectangle several times (the pages loaded, the pages noted, the pages
// written). Bit by bit those loops were a quarter of submitOne's time. The words are the bitset's own storage when it
// holds bit i in word i / 64 (checked once at start: g_pageWords); else bit by bit. PS2X_PC_PAGE_BITS=1 (debug): always
// bit by bit.
typedef uint64_t __attribute__((may_alias)) PageWord;
inline const bool g_pageWords = []
{
    if (sizeof(PageSet) != 64u || std::getenv("PS2X_PC_PAGE_BITS") != nullptr)
        return false;
    PageSet t;
    t.set(70);
    t.set(511);
    uint64_t w[8];
    std::memcpy(w, &t, 64);
    return w[1] == (1ull << 6) && w[7] == (1ull << 63) && w[0] == 0u && w[2] == 0u;
}();
// what: 0 some page of the run is in s, 1 every page is, 2 the run's pages are added (returns true).
template <int what>
[[gnu::always_inline]] inline bool pageRunPart(PageSet &s, uint32_t start, uint32_t len)
{
    // (start + len <= kPages, len > 0)
    PageWord *const w = reinterpret_cast<PageWord *>(&s);
    const uint32_t last = start + len - 1u, a = start >> 6, b = last >> 6;
    const uint64_t lo = ~0ull << (start & 63u), hi = ~0ull >> (63u - (last & 63u));
    for (uint32_t k = a; k <= b; ++k)
    {
        const uint64_t m = (k == a ? lo : ~0ull) & (k == b ? hi : ~0ull);
        if (what == 0)
        {
            if ((w[k] & m) != 0u)
                return true;
        }
        else if (what == 1)
        {
            if ((w[k] & m) != m)
                return false;
        }
        else
            w[k] |= m;
    }
    return what != 0;
}
template <int what>
[[gnu::always_inline]] inline bool pageRun(PageSet &s, uint32_t start, uint32_t len)
{
    start %= kPages;
    if (len == 0u)
        return what != 0;
    if (g_pageWords && ((start ^ (start + len - 1u)) >> 6) == 0u) [[likely]] // (within one word: most runs)
    {
        PageWord &w = reinterpret_cast<PageWord *>(&s)[start >> 6];
        const uint64_t m = (~0ull >> (64u - len)) << (start & 63u);
        if (what == 0)
            return (w & m) != 0u;
        if (what == 1)
            return (w & m) == m;
        w |= m;
        return true;
    }
    if (!g_pageWords)
    {
        for (uint32_t i = 0; i < len; ++i)
        {
            const uint32_t p = (start + i) % kPages;
            if (what == 0 && s[p])
                return true;
            if (what == 1 && !s[p])
                return false;
            if (what == 2)
                s[p] = true;
        }
        return what != 0;
    }
    if (len >= kPages)
        return pageRunPart<what>(s, 0u, kPages);
    if (start + len <= kPages)
        return pageRunPart<what>(s, start, len);
    // (past the last page: the rest from page 0)
    const bool first = pageRunPart<what>(s, start, kPages - start);
    if (what == 0 ? first : !first)
        return first;
    return pageRunPart<what>(s, 0u, start + len - kPages);
}

// [legendia] The debug switches, read once at startup: a function-local static costs a thread-safe guard check
// (through thread-local storage) on every use, and these sit in the per-primitive and per-draw paths.
inline const bool g_pcEnv_PS2X_PC_NO_VERTEX_CHUNK = std::getenv("PS2X_PC_NO_VERTEX_CHUNK") != nullptr;
inline const bool g_pcEnv_PS2X_PC_BARRIER_ALL = std::getenv("PS2X_PC_BARRIER_ALL") != nullptr;
inline const bool g_pcEnv_PS2X_PC_BARRIER_EVERY = std::getenv("PS2X_PC_BARRIER_EVERY") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_ZCLEAR_BARRIER = std::getenv("PS2X_PC_NO_ZCLEAR_BARRIER") != nullptr;
inline const bool g_pcEnv_PS2X_PC_CLUT_CHECK = std::getenv("PS2X_PC_CLUT_CHECK") != nullptr;
inline const bool g_pcEnv_PS2X_PC_CLUT_FLUSH = std::getenv("PS2X_PC_CLUT_FLUSH") != nullptr;
// debug: the whole-buffer operations (nativefx::kOpEnd) are not drawn natively; their recorded draws are replayed
// (a stream whose begin markers were left plain, PS2X_GSFX_PLAIN_BEGIN: the reference for the native passes).
// The value is a sum: 1 the star bright-pass, 2 the buffer maximum.
inline const int g_pcEnv_PS2X_PC_NO_NATIVE_OPS = std::getenv("PS2X_PC_NO_NATIVE_OPS") ? std::atoi(std::getenv("PS2X_PC_NO_NATIVE_OPS")) : 0;
inline const bool g_pcEnv_PS2X_PC_DETAIL_STATS = std::getenv("PS2X_PC_DETAIL_STATS") != nullptr;
// [legendia] Debug: which states may be draw records (renderer.h recEligible): 1 opaque with every channel written,
// 2 opaque with a colour mask, 4 blended, 8 blended with alpha written, 16 textured, 32 untextured. Default all.
inline const int g_pcRecClasses = []() { const char *v = std::getenv("PS2X_PC_REC_CLASSES"); return v ? std::atoi(v) : 63; }();
// [legendia] The renderer's counters (count) are kept only when something reads them: PS2X_PC_STATS_LOG (with
// PS2X_GS_PARALLEL_LOG), PS2X_PC_DETAIL_STATS, or a tool that asks (GSPcBackend::SetCountStats, gs_compare). Kept on
// every draw in play they were ~1 % of the worker thread for numbers nobody printed.
inline bool g_pcCountStats = std::getenv("PS2X_PC_STATS_LOG") != nullptr || g_pcEnv_PS2X_PC_DETAIL_STATS;
inline const bool g_pcEnv_PS2X_PC_FAIL_BARRIER = std::getenv("PS2X_PC_FAIL_BARRIER") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NAMED_COARSE_GPU = std::getenv("PS2X_PC_NAMED_COARSE_GPU") != nullptr; // debug: a noted transfer believes gpuAny as it is
inline const bool g_pcEnv_PS2X_PC_NAMED_SETTLE_ALL = std::getenv("PS2X_PC_NAMED_SETTLE_ALL") != nullptr; // debug: every unnamed textured draw has the noted transfers carried out
inline const bool g_pcEnv_PS2X_PC_NO_MODEL_RESOLVED = std::getenv("PS2X_PC_NO_MODEL_RESOLVED") != nullptr; // debug: a group's later strips resolve each pass again
// [legendia] Records blending with C = Ad as runs of a batch (Renderer::recAd): set when the fixed state is dynamic
// (core/pipelines.cpp), since a run changes the blend state inside the batch's draw. PS2X_PC_NO_AD_REC=1 (debug): such a
// state is a batch of its own, as before.
inline bool g_pcAdRec = false;
inline const bool g_pcEnv_PS2X_PC_NO_AD_REUSE = std::getenv("PS2X_PC_NO_AD_REUSE") != nullptr; // debug: every draw that reads Ad from a copy makes its own
inline const bool g_pcEnv_PS2X_PC_NO_AD_FACTOR = std::getenv("PS2X_PC_NO_AD_FACTOR") != nullptr; // debug: a blend with C = Ad reads Ad from a copy of the target (as before)
inline const long long g_pcGlowDump = []() { const char *e = std::getenv("PS2X_PC_GLOW_DUMP"); return e ? std::atoll(e) : -1ll; }(); // debug: runGlow, runFocus
inline const bool g_pcEnv_PS2X_PC_NO_HALF_CLEAR = std::getenv("PS2X_PC_NO_HALF_CLEAR") != nullptr; // debug: the depth cleared by halves as the game's draws (submitOne)
inline const bool g_pcEnv_PS2X_PC_NO_ROW_CLAMP = std::getenv("PS2X_PC_NO_ROW_CLAMP") != nullptr; // debug: the row past a target always from the VRAM (bindTexture)
inline const bool g_pcEnv_PS2X_PC_NO_DATE_COPY = std::getenv("PS2X_PC_NO_DATE_COPY") != nullptr; // debug: DATE as a stencil test syncs the stencil when it does not follow (as before)
inline const bool g_pcEnv_PS2X_PC_NO_DATE_VARIES = std::getenv("PS2X_PC_NO_DATE_VARIES") != nullptr; // debug: DATE on a draw whose written alpha MSB varies reads a copy of the target (as before)
inline const bool g_pcEnv_PS2X_PC_NO_REC_RUNS = std::getenv("PS2X_PC_NO_REC_RUNS") != nullptr; // debug: a batch's records share the depth state and the scissor (as before)
inline const bool g_pcEnv_PS2X_PC_NO_REC_DATE = std::getenv("PS2X_PC_NO_REC_DATE") != nullptr; // debug: a draw with DATE as a stencil test is no record (a batch of its own, as before)
inline const bool g_pcEnv_PS2X_PC_NO_REC_STENCIL = std::getenv("PS2X_PC_NO_REC_STENCIL") != nullptr; // debug: a record draw that writes alpha is never followed by the stencil
inline const bool g_pcEnv_PS2X_PC_GPU_BUSY = std::getenv("PS2X_PC_GPU_BUSY") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_CLUT_SNAP = std::getenv("PS2X_PC_NO_CLUT_SNAP") != nullptr; // [legendia] CLUTs from targets through the VRAM
inline const bool g_pcEnv_PS2X_PC_NO_CLUT_VERTEX = std::getenv("PS2X_PC_NO_CLUT_VERTEX") != nullptr; // [legendia] the CLUT position per draw, not per primitive
inline const bool g_pcEnv_PS2X_PC_GPU_FRAME = std::getenv("PS2X_PC_GPU_FRAME") != nullptr;
inline const bool g_pcEnv_PS2X_PC_GPU_TIME = std::getenv("PS2X_PC_GPU_TIME") != nullptr;
inline bool gpuTimePerKind() // PS2X_PC_GPU_TIME=2
{
    static const bool s_on = std::atoi(std::getenv("PS2X_PC_GPU_TIME")) >= 2;
    return s_on;
}
inline const bool g_pcEnv_PS2X_PC_LOAD_CHECK = std::getenv("PS2X_PC_LOAD_CHECK") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_ATTR_CLAMP = std::getenv("PS2X_PC_NO_ATTR_CLAMP") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_BATCH_LOADS = std::getenv("PS2X_PC_NO_BATCH_LOADS") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_CLUT_DEDUPE = std::getenv("PS2X_PC_NO_CLUT_DEDUPE") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_DIRECT_CLUT = std::getenv("PS2X_PC_NO_DIRECT_CLUT") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_FASTPATH = std::getenv("PS2X_PC_NO_FASTPATH") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_FAST_TABLE = std::getenv("PS2X_PC_NO_FAST_TABLE") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_IMAGEPOOL = std::getenv("PS2X_PC_NO_IMAGEPOOL") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_MIDSUBMIT = std::getenv("PS2X_PC_NO_MIDSUBMIT") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_ONEPAGE = std::getenv("PS2X_PC_NO_ONEPAGE") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_RTT_ALIGNED = std::getenv("PS2X_PC_NO_RTT_ALIGNED") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_RTT_DIRECT = std::getenv("PS2X_PC_NO_RTT_DIRECT") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_STENCIL_DATE = std::getenv("PS2X_PC_NO_STENCIL_DATE") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_TEXBOX = std::getenv("PS2X_PC_NO_TEXBOX") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_FEEDBACK_KEEP = std::getenv("PS2X_PC_NO_FEEDBACK_KEEP") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_RTT_MAPPED = std::getenv("PS2X_PC_NO_RTT_MAPPED") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_REGION_TEXBOX = std::getenv("PS2X_PC_NO_REGION_TEXBOX") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_LINEAR_IMAGES = std::getenv("PS2X_PC_NO_LINEAR_IMAGES") != nullptr; // [legendia] bilinear draws through the GS's four texel reads (no linear images)
// [legendia] A PCSX2 replacement pack folder (texpack/texture_pack.h). Read at first use, not at static initialisation:
// main sets it from legendia.ini ([graphics] texture_pack) after the statics are initialised.
// [legendia] An environment variable's text, kept: a copy, since the pointer getenv gives is only good until the
// environment is next changed (the settings set variables after these are read; under Wine's C library the text read
// before that was gone, and PS2X_TEX_REPLACE_LOG wrote no file on a Steam Deck).
inline const char *envKept(const char *name)
{
    const char *v = std::getenv(name);
    if (!v)
        return nullptr;
    char *copy = new char[std::strlen(v) + 1u];
    std::strcpy(copy, v);
    return copy;
}
inline const char *texReplaceFolder()
{
    static const char *folder = envKept("PS2X_TEX_REPLACE");
    return folder;
}
#define g_pcEnv_PS2X_TEX_REPLACE texReplaceFolder()
// [legendia] Textures far away and at a slant (legendia.ini [graphics] texture_filter, PS2X_PC_TEX_FILTER; read at first use
// as above): 0 one image at every distance, as on the PS2; 1 smaller levels of each image (mipmaps), blended; 2-16 and
// anisotropic filtering with that many samples at most. Only perspective textures: pictures and text keep their texels.
inline int texFilter()
{
    static const int v = [] { const char *e = std::getenv("PS2X_PC_TEX_FILTER"); return e ? std::clamp(std::atoi(e), 0, 16) : 0; }();
    return v;
}
// [legendia] Soft smoke (legendia.ini [graphics] soft_smoke, PS2X_PC_SOFT_SMOKE; read at first use as above): puffs of smoke
// and dust fade out towards the surface behind them, as a modern PC game draws them. The game's puffs are flat pictures
// that face the camera, and the ground cuts them off along a straight line.
inline bool softSmoke()
{
    static const bool v = [] { const char *e = std::getenv("PS2X_PC_SOFT_SMOKE"); return e && std::atoi(e) != 0; }();
    return v;
}
inline const bool g_pcEnv_PS2X_TEX_REPLACE_NO_STAGE = std::getenv("PS2X_TEX_REPLACE_NO_STAGE") != nullptr; // tests: copy the images on the GS worker (the old path)
// [legendia] How long the renderer may wait per frame for replacements seen for the first time (ms; 0: never). A picture
// that appears (a portrait in a menu) is then drawn from its first frame with the pack's image, not the original for a
// frame and then the replacement; past the budget the original is drawn until the image is there, as before.
inline const double g_pcEnv_PS2X_TEX_REPLACE_WAIT_MS = std::getenv("PS2X_TEX_REPLACE_WAIT_MS") ? std::atof(std::getenv("PS2X_TEX_REPLACE_WAIT_MS")) : 4.0;
// [legendia] How long the picture before may stay when a frame was drawn without a replacement it had asked for (ms; 0:
// such a frame is shown as it is).
// (the images' smaller levels are made every session and not kept on disk: for comparing with the kept ones)
inline const bool g_pcEnv_PS2X_TEX_REPLACE_NO_KEEP = std::getenv("PS2X_TEX_REPLACE_NO_KEEP") != nullptr;
// (no image is asked for ahead of its draw, and nothing is learned: texpack/preload.h)
inline const bool g_pcEnv_PS2X_TEX_REPLACE_NO_AHEAD = std::getenv("PS2X_TEX_REPLACE_NO_AHEAD") != nullptr;
inline const int g_pcEnv_PS2X_TEX_REPLACE_THREADS = std::getenv("PS2X_TEX_REPLACE_THREADS") ? std::atoi(std::getenv("PS2X_TEX_REPLACE_THREADS")) : 0; // (0: by the cores)
inline const double g_pcEnv_PS2X_TEX_REPLACE_HOLD_MS = std::getenv("PS2X_TEX_REPLACE_HOLD_MS") ? std::atof(std::getenv("PS2X_TEX_REPLACE_HOLD_MS")) : 50.0;
inline const bool g_pcEnv_PS2X_TEX_REPLACE_SYNC = std::getenv("PS2X_TEX_REPLACE_SYNC") != nullptr; // tests: load a replacement at once (no loader thread)
inline const uint64_t g_pcEnv_PS2X_TEX_REPLACE_BUDGET = std::getenv("PS2X_TEX_REPLACE_BUDGET_MB") ? std::strtoull(std::getenv("PS2X_TEX_REPLACE_BUDGET_MB"), nullptr, 10) << 20 : 4096ull << 20; // the replacement images' GPU memory
inline const char *const g_pcEnv_PS2X_TEX_REPLACE_LOG = envKept("PS2X_TEX_REPLACE_LOG"); // the names seen, with hit or miss, one line each
inline const bool g_pcEnv_PS2X_PC_NO_TEXCACHE = std::getenv("PS2X_PC_NO_TEXCACHE") != nullptr; // debug: every texel from the GS layout
inline const bool g_pcEnv_PS2X_PC_NO_PAGE_CARRY = std::getenv("PS2X_PC_NO_PAGE_CARRY") != nullptr; // [legendia] debug: another layout's pages through the VRAM (resolveTarget)
inline const bool g_pcEnv_PS2X_PC_NO_VARIANTS = std::getenv("PS2X_PC_NO_VARIANTS") != nullptr; // debug: pc_draw.frag in full for every draw
inline const bool g_pcEnv_PS2X_PC_NO_PAIRS = std::getenv("PS2X_PC_NO_PAIRS") != nullptr; // debug: multitexture pairs as two draws
inline const bool g_pcEnv_PS2X_PC_TEXCACHE_DEFER = std::getenv("PS2X_PC_TEXCACHE_DEFER") != nullptr; // debug: decodes only where a pass ends anyway
inline const bool g_pcEnv_PS2X_PC_NO_LEARN = std::getenv("PS2X_PC_NO_LEARN") != nullptr;       // debug: pages the GPU wrote stay unknown
inline const bool g_pcEnv_PS2X_PC_NO_CPU_CLUT = std::getenv("PS2X_PC_NO_CPU_CLUT") != nullptr; // debug: every CLUT load on the GPU
inline const bool g_pcEnv_PS2X_PC_NO_FBMSK_BITS = std::getenv("PS2X_PC_NO_FBMSK_BITS") != nullptr; // debug: as before (the byte only)
inline const bool g_pcEnv_PS2X_PC_NO_TRICOVER = std::getenv("PS2X_PC_NO_TRICOVER") != nullptr;
inline const bool g_pcEnv_PS2X_PC_NO_UPLOAD_BATCH = std::getenv("PS2X_PC_NO_UPLOAD_BATCH") != nullptr;
// debug: every batch runs the queued GPU transfers first, and a transfer over a queued one always waits for it
inline const bool g_pcEnv_PS2X_PC_UPLOAD_FLUSH_ALWAYS = std::getenv("PS2X_PC_UPLOAD_FLUSH_ALWAYS") != nullptr;
inline const bool g_pcEnv_PS2X_PC_PIPE_CHECK = std::getenv("PS2X_PC_PIPE_CHECK") != nullptr;
inline const bool g_pcEnv_PS2X_PC_SYNC_FULL = std::getenv("PS2X_PC_SYNC_FULL") != nullptr;
inline const int g_pcTracePage = []() { const char *v = std::getenv("PS2X_PC_TRACE_PAGE"); return v ? std::atoi(v) : -1; }();
inline const std::pair<int, int> g_pcPixel = []()
{
    int x = -1, y = -1;
    if (const char *e = std::getenv("PS2X_PC_PIXEL"))
        std::sscanf(e, "%d,%d", &x, &y);
    return std::pair<int, int>{x, y};
}();
// (PS2X_PC_PIXEL_SCAN=n: only in scan-out n, counted as the [thash] lines count them: with PS2X_PC_TARGET_HASH on.)
inline const long long g_pcPixelScan = []() { const char *v = std::getenv("PS2X_PC_PIXEL_SCAN"); return v ? std::atoll(v) : -1ll; }();
inline const std::array<int, 3> g_pcWatch = []()
{
    std::array<int, 3> w{-1, -1, -1};
    if (const char *e = std::getenv("PS2X_PC_WATCH"))
        std::sscanf(e, "%d,%d,%d", &w[0], &w[1], &w[2]);
    return w;
}();
inline const uint32_t g_pcDrawsPerSubmit = []() { const char *v = std::getenv("PS2X_PC_DRAWS_PER_SUBMIT"); return v ? static_cast<uint32_t>(std::max(1, std::atoi(v))) : 0u; }();
inline const int g_pcDestCopy = []() { const char *v = std::getenv("PS2X_PC_DEST_COPY"); return v ? std::atoi(v) : 3; }();
inline const int g_pcDestCopyFbp = []() { const char *v = std::getenv("PS2X_PC_DEST_COPY_FBP"); return v ? std::atoi(v) : -1; }();

// Pages of a buffer (base page, width in 64-pixel units, format) covered by the pixel rectangle [x0,x1) x [y0,y1).
inline PageSet pagesOf(uint32_t basePage, uint32_t bw, uint32_t psm, int x0, int y0, int x1, int y1)
{
    PageSet out;
    if (x1 <= x0 || y1 <= y0)
        return out;
    const PageDims d = pageDims(psm);
    // [legendia] Power-of-two page sizes: unsigned shifts, the same values as the divisions.
    const uint32_t ws = static_cast<uint32_t>(__builtin_ctz(d.w)), hs = static_cast<uint32_t>(__builtin_ctz(d.h));
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(bw, 1u) * 64u) >> ws);
    x0 = std::max(x0, 0);
    y0 = std::max(y0, 0);
    if (x1 <= x0 || y1 <= y0)
        return out;
    const uint32_t px0 = static_cast<uint32_t>(x0) >> ws, px1 = std::min((static_cast<uint32_t>(x1 - 1) >> ws) + 1u, perRow);
    if (px1 <= px0)
        return out;
    for (uint32_t py = static_cast<uint32_t>(y0) >> hs; py <= static_cast<uint32_t>(y1 - 1) >> hs; ++py)
        pageRun<2>(out, basePage + py * perRow + px0, px1 - px0);
    return out;
}

// The same pages as a rectangle of the buffer's page grid: columns [px0, px1), rows [py0, py1). Comparing two of them
// is a few integer tests where a PageSet is 512 bits to build (Submit: most primitives fall inside the pages the
// previous ones already resolved, loaded or marked).
struct PageRect
{
    uint32_t base = 0, bw = 0, psm = 0;
    int px0 = 0, py0 = 0, px1 = 0, py1 = 0;
    bool empty() const { return px1 <= px0 || py1 <= py0; }
};
// [legendia] Inline (per primitive, several times): the result stays in registers instead of a returned struct that
// the caller reloads in pieces (a store-forwarding stall right after the call).
[[gnu::always_inline]] inline PageRect pageRectOf(uint32_t basePage, uint32_t bw, uint32_t psm, int x0, int y0, int x1, int y1)
{
    PageRect r;
    r.base = basePage;
    r.bw = bw;
    r.psm = psm;
    if (x1 <= x0 || y1 <= y0)
        return r;
    const PageDims d = pageDims(psm);
    // [legendia] Page sizes are powers of two and the coordinates here are not negative: shifts instead of integer
    // divisions by a variable (three calls per triangle in Submit, four divisions each).
    const uint32_t ws = static_cast<uint32_t>(__builtin_ctz(d.w)), hs = static_cast<uint32_t>(__builtin_ctz(d.h));
    const int perRow = static_cast<int>(std::max<uint32_t>(1u, (std::max<uint32_t>(bw, 1u) * 64u) >> ws));
    x0 = std::max(x0, 0);
    y0 = std::max(y0, 0);
    if (x1 <= x0 || y1 <= y0)
        return r;
    r.px0 = static_cast<int>(static_cast<uint32_t>(x0) >> ws);
    r.px1 = std::min(static_cast<int>(static_cast<uint32_t>(x1 - 1) >> ws) + 1, perRow);
    r.py0 = static_cast<int>(static_cast<uint32_t>(y0) >> hs);
    r.py1 = static_cast<int>(static_cast<uint32_t>(y1 - 1) >> hs) + 1;
    return r;
}
// a's pages are among b's (the same buffer grid).
[[gnu::always_inline]] inline bool rectInside(const PageRect &a, const PageRect &b)
{
    return a.base == b.base && a.bw == b.bw && a.psm == b.psm && !b.empty() && a.px0 >= b.px0 && a.py0 >= b.py0 && a.px1 <= b.px1 &&
           a.py1 <= b.py1;
}
inline PageSet pagesOfRect(const PageRect &r)
{
    PageSet out;
    if (r.empty())
        return out;
    const PageDims d = pageDims(r.psm);
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(r.bw, 1u) * 64u) >> __builtin_ctz(d.w));
    for (int py = r.py0; py < r.py1; ++py)
        pageRun<2>(out, r.base + static_cast<uint32_t>(py) * perRow + static_cast<uint32_t>(r.px0), static_cast<uint32_t>(r.px1 - r.px0));
    return out;
}

// [legendia] f(page) for each page in s, in order, by its 64-bit words (a scan of 512 bits with test() per page cost
// more than the work for the few pages set: forgetLearning per upload). The words are read from the bitset's storage
// when it holds them in the usual layout (bit i in word i / 64, checked once), else bit by bit.
inline bool pageSetWordsOk()
{
    static const bool ok = []
    {
        if (sizeof(PageSet) != 64u)
            return false;
        PageSet t;
        t.set(70);
        t.set(511);
        uint64_t w[8];
        std::memcpy(w, &t, 64);
        return w[1] == (1ull << 6) && w[7] == (1ull << 63) && w[0] == 0u && w[2] == 0u;
    }();
    return ok;
}
template <typename F>
inline void forEachPage(const PageSet &s, F &&f)
{
    if (pageSetWordsOk())
    {
        uint64_t w[8];
        std::memcpy(w, &s, 64);
        for (uint32_t k = 0; k < 8u; ++k)
            for (uint64_t b = w[k]; b != 0u; b &= b - 1u)
                f(k * 64u + static_cast<uint32_t>(std::countr_zero(b)));
        return;
    }
    for (uint32_t p = 0; p < kPages; ++p)
        if (s[p])
            f(p);
}
// [legendia] r's pages all in s, and r's pages added to s, page by page: building the 512-bit set of a few pages and
// combining it whole read the set right after its piecewise stores (a store-forwarding stall per primitive, Submit).
inline bool rectPagesIn(const PageRect &r, const PageSet &s)
{
    if (r.empty())
        return true;
    const PageDims d = pageDims(r.psm);
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(r.bw, 1u) * 64u) >> __builtin_ctz(d.w));
    for (int py = r.py0; py < r.py1; ++py)
        if (!pageRun<1>(const_cast<PageSet &>(s), r.base + static_cast<uint32_t>(py) * perRow + static_cast<uint32_t>(r.px0), static_cast<uint32_t>(r.px1 - r.px0)))
            return false;
    return true;
}
inline void addRectPages(PageSet &s, const PageRect &r)
{
    if (r.empty())
        return;
    const PageDims d = pageDims(r.psm);
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(r.bw, 1u) * 64u) >> __builtin_ctz(d.w));
    for (int py = r.py0; py < r.py1; ++py)
        pageRun<2>(s, r.base + static_cast<uint32_t>(py) * perRow + static_cast<uint32_t>(r.px0), static_cast<uint32_t>(r.px1 - r.px0));
}
// [legendia] Some page of r is in s.
inline bool rectTouches(const PageSet &s, const PageRect &r)
{
    if (r.empty())
        return false;
    const PageDims d = pageDims(r.psm);
    const uint32_t perRow = std::max<uint32_t>(1u, (std::max<uint32_t>(r.bw, 1u) * 64u) >> __builtin_ctz(d.w));
    for (int py = r.py0; py < r.py1; ++py)
        if (pageRun<0>(const_cast<PageSet &>(s), r.base + static_cast<uint32_t>(py) * perRow + static_cast<uint32_t>(r.px0), static_cast<uint32_t>(r.px1 - r.px0)))
            return true;
    return false;
}

// [legendia] A CLUT entry's alpha as the shader expands it (pc_draw.frag expand16), by the draw's texInfo.z.
inline int clutEntryAlpha(uint32_t c, uint32_t texa)
{
    if (texa & 0x20000u) // a CT16 CLUT
        return (c & 0x8000u) ? static_cast<int>((texa >> 8) & 0xFFu) : ((texa & 0x10000u) && (c & 0x7FFFu) == 0u) ? 0 : static_cast<int>(texa & 0xFFu);
    return static_cast<int>(c >> 24);
}

// Where a 4-bit texture's CLUT load puts its 16 entries in the 256 the renderer keeps: CSA in blocks of 16. CSA has 5
// bits; 16-31 are the upper halves of a 16-bit CLUT, which the renderer does not keep apart: they fall on the block
// 16 lower, as every reader does (& 255). Without that a load with such a CSA wrote past the CLUT's arrays.
inline uint32_t clutBase(uint32_t csa, bool t4) { return t4 ? (csa & 15u) * 16u : 0u; }

inline uint64_t fnv(uint64_t h, const void *data, size_t n)
{
    // Word by word (the batch key is hashed for every primitive): multiply-xorshift per 8 bytes, then the tail.
    const auto *p = static_cast<const uint8_t *>(data);
    while (n >= 8u)
    {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        p += 8;
        n -= 8u;
    }
    while (n--)
        h = (h ^ *p++) * 1099511628211ull;
    return h;
}

// Push constants (mirror of shaders/pc_push.h).
struct PcPush
{
    int32_t texMode[4];
    int32_t texRegion[4];
    int32_t alphaTest[4];
    int32_t tex0[4];
    int32_t texInfo[4];
    float misc[4];
    int32_t dest[4];
    float invTargetSize[2];
    int32_t texOffset[2]; // texMode.z & 16: added to the wrapped texel coordinates (a single page of a target)
};
static_assert(sizeof(PcPush) == 128, "push layout");
// [legendia] texMode.z, SCANMSK: the target image's even / odd GS rows are not drawn (pc_draw.frag).
inline constexpr int kRowMaskEven = 65536, kRowMaskOdd = 131072;
// [legendia] texMode.z: the texture's memory is a PSMCT32 colour target's (bindTexture, "rtt mapped"): each texel's
// word is read from the target image at its GS address (texOffset: the target's FBP in pages and its FBW), whatever
// format and buffer width the texture has.
inline constexpr int kTexMapFlag = 262144;
// [legendia] texMode.z with 16 (bindTexture, "rtt direct"): the texture has rows past the target's last one (tex0.w
// >> 16, GS rows); texels there are read from the VRAM, as the GS reads the memory after the buffer.
inline constexpr int kTexRowsFlag = 524288;
// [legendia] texMode.z with texFilter: a cut-out (leaves, grass: alpha test "greater than 0", no blending), whose edge in a
// texture's smaller levels lies where half of it is covered (pc_draw.frag cutoutAlpha).
inline constexpr int kCutoutFlag = 1048576;
// [legendia] texMode.z with softSmoke: puffs that fade towards the surface behind them (pcSoftSmokeState). Their vertices'
// fog holds how fast (pcSoftSmokeFade), and uDest is a copy of the scene's depth.
inline constexpr int kSoftSmokeFlag = 2097152;
// [legendia] texMode.z with 16 (a target as the texture): a texel's alpha under 0x80 is read as 0x40. The battles'
// shadow strip (gs/pc/fx/fx_shadow.cpp runShadowCast): the game writes that into the frame's alpha before the strip
// reads it; here the texels take it as they are read.
inline constexpr int kTexFoldAlphaFlag = 4194304;
// [legendia] The variant of pc_draw.frag a draw's push constants need (pc_draw.frag SPEC): the texture path and the
// optional parts it takes. 0 never (bit 0 is set): 0 is the full shader.
inline uint32_t drawSpec(const PcPush &p)
{
    const uint32_t tm = static_cast<uint32_t>(p.texMode[2]);
    uint32_t kind;
    if (!(tm & 1u))
        kind = 0u;
    else if (tm & 32u)
        kind = 6u;
    else if (tm & 16384u)
        kind = 5u;
    else if (tm & 16u)
        kind = 4u;
    else if ((tm & 4096u) || p.tex0[3] < 0)
        kind = 7u;
    else if (tm & static_cast<uint32_t>(kTexMapFlag))
        kind = 2u;
    else if (tm & 8192u)
        kind = 1u;
    else
        kind = 3u;
    return 1u | (kind << 1) | ((kind != 0u && (tm & 4u)) ? 16u : 0u) | ((tm & (1024u | 2048u)) ? 32u : 0u) | (p.dest[0] != 0 ? 64u : 0u) |
           ((p.misc[3] == 5.0f || p.misc[2] == 2.0f) ? 128u : 0u) | ((tm & 8u) ? 256u : 0u) | (p.alphaTest[2] != 2 ? 512u : 0u);
}

// [legendia] Bits of a variant that are not read from the push constants: the fragment shader once per 2 x 2 pixels
// (pc_draw.frag SP_COARSE), and the program with two-source blending (PS2X_DUAL; only its place in the variant tables).
inline constexpr uint32_t kSpecCoarse = 1024u, kSpecDual = 2048u, kSpecTexLevels = 4096u, kSpecSoftSmoke = 8192u;

struct PcVertex
{
    float x, y, z;
    uint32_t rgba;
    float s, t, q;
    float fog;
};
static_assert(sizeof(PcVertex) == 32, "vertex layout");

// [legendia] The GPU model path (model/model_draw.h): one pass of one model block in a batch of model instances, in a
// vertex's place (pc_model.vert reads it per instance).
struct ModelInst
{
    uint32_t meshBase; // the mesh's first word in the pool
    uint32_t rowBase;  // the block's record in the batch's rows (Renderer::modelPutRows)
    uint32_t bits;     // vertices (0-4), variant (5-7), pass (8-9), flat (10), textured (11), scale (12-15), fog (16-23)
    uint32_t xyoffset; // XYOFFSET x | y << 16
    uint32_t target;   // the target's offset in the window, x | y << 16 (signed 16 bits each)
    uint32_t rangeX;   // min | max << 16, GS units
    uint32_t rangeY;
    float zinv;        // 1 / the depth scale
};
static_assert(sizeof(ModelInst) == sizeof(PcVertex), "an instance takes a vertex's place in the batch");

// The instance as the GPU takes it (a job): pc_model.comp works out its vertices once, into `outBase` of the chunk's
// vertex buffer, and pc_model.vert draws its triangles from them (the first nine words are its instance attributes).
struct ModelJob
{
    uint32_t outBase; // the instance's first word in the chunk's vertices (kModelOutWords a vertex)
    uint32_t rowFirst; // the batch's first row in the chunk's rows (the rows' numbers in a record count from it)
    uint32_t bits, xyoffset, target, rangeX, rangeY; // as ModelInst
    float zinv;
    uint32_t rec;      // the instance's draw record (a batch of several states)
    uint32_t meshBase; // the mesh's first word in the pool
    uint32_t rowBase;  // the block's record in the chunk's rows
    uint32_t pad;
};
static_assert(sizeof(ModelJob) == 48, "pc_model.comp kJobWords");
constexpr uint32_t kModelOutWords = 12u; // pc_model.comp kOutWords

// docs/plan.md R5: target images are `scale` times the GS's resolution in each direction (PS2X_PC_SCALE = 1, 2 or 4;
// legendia.ini resolution).
inline uint32_t pcScale()
{
    static const uint32_t s_scale = []
    {
        const char *v = std::getenv("PS2X_PC_SCALE");
        const int s = v ? std::atoi(v) : 1;
        return static_cast<uint32_t>(s >= 4 ? 4 : s >= 2 ? 2 : 1);
    }();
    return s_scale;
}
} // namespace ps2x::pc_renderer
