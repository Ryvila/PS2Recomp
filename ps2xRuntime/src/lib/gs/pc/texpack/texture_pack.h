// [legendia] Texture replacement packs made for PCSX2 (its hardware renderer's "replacements" folder).
//
// A replacement is named after the texture as PCSX2's texture cache hashes it (GSTextureCache::HashCacheKey::Create,
// GSTextureReplacements::CreateTextureName): XXH3-64 of the texture's data in GS memory, XXH3-64 of its palette as 32-bit
// colours, the region the CLAMP register restricts it to, and PSM/TW/TH (TEXA for 16/24-bit formats). This file computes
// the same names from our GS memory copy, so a pack made in PCSX2 finds its textures here. It reads nothing but the
// GS memory, the registers and the palette, as PCSX2 does.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <vector>

#define XXH_INLINE_ALL
#define XXH_STATIC_LINKING_ONLY
#include "../third_party/xxhash.h"

#include "mip_chain.h"
#include "runtime/gs/gs_upload_patch.h"

bool legendiaDecodePng(const std::string &path, std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height, std::string &why);

namespace texrep
{
    struct Name
    {
        uint64_t tex = 0, clut = 0;
        uint32_t rw = 0, rh = 0; // the region's size (0: none on that axis)
        uint32_t bits = 0;       // PSM | TW << 6 | TH << 10 | TA0 << 15 | AEM << 23 | TA1 << 24 (bit 14 unused)
        bool operator==(const Name &o) const { return tex == o.tex && clut == o.clut && rw == o.rw && rh == o.rh && bits == o.bits; }
    };
    struct NameHash
    {
        size_t operator()(const Name &n) const
        {
            uint64_t h = n.tex * 0x9E3779B97F4A7C15ull ^ n.clut;
            h ^= (static_cast<uint64_t>(n.rw) << 32 | n.rh) * 0xC2B2AE3D27D4EB4Full;
            h ^= static_cast<uint64_t>(n.bits) * 0x165667B19E3779F9ull;
            return static_cast<size_t>(h ^ (h >> 29));
        }
    };

    inline bool palettized(uint32_t psm) { return psm == 0x13u || psm == 0x14u || psm == 0x1Bu || psm == 0x24u || psm == 0x2Cu; }
    inline bool fourBit(uint32_t psm) { return psm == 0x14u || psm == 0x24u || psm == 0x2Cu; }

    // PCSX2's GSLocalMemory psm table: the block size and the mask of the bits the format holds.
    inline void blockSize(uint32_t psm, int &bx, int &by)
    {
        switch (psm)
        {
        case 0x02u: case 0x0Au: case 0x32u: case 0x3Au: bx = 16; by = 8; break; // 16-bit
        case 0x13u: bx = 16; by = 16; break;                                     // T8
        case 0x14u: bx = 32; by = 16; break;                                     // T4
        default: bx = 8; by = 8; break;                                          // 32-bit layouts (T8H, T4HL, T4HH too)
        }
    }
    inline bool fullMask(uint32_t psm) // fmsk == 0xFFFFFFFF
    {
        return !(psm == 0x01u || psm == 0x02u || psm == 0x0Au || psm == 0x1Bu || psm == 0x24u || psm == 0x2Cu || psm == 0x31u ||
                 psm == 0x32u || psm == 0x3Au);
    }

    // The region (GSTextureCache::SourceRegion::Create): x0, x1 per axis, 0/0 when the axis has none.
    struct Region
    {
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
        bool hasX() const { return x0 != 0 || x1 != 0; }
        bool hasY() const { return y0 != 0 || y1 != 0; }
    };
    inline Region regionOf(uint32_t tw, uint32_t th, uint64_t clamp)
    {
        Region r;
        auto axis = [](uint32_t mode, uint32_t lo, uint32_t hi, uint32_t size, int &o0, int &o1)
        {
            if (mode == 2u && hi >= lo) // REGION_CLAMP
            {
                const uint32_t w = hi - lo + 1u;
                if (w < (1u << size) || hi >= (1u << size))
                {
                    o0 = static_cast<int>(lo);
                    o1 = static_cast<int>(hi) + 1;
                }
            }
            else if (mode == 3u && lo != 0u) // REGION_REPEAT: lo = MSK, hi = FIX
            {
                const uint32_t w = ((lo | hi) - hi) + 1u;
                if (w < (1u << size) || (hi != 0u && w <= (1u << size)))
                {
                    o0 = static_cast<int>(hi);
                    o1 = static_cast<int>(lo | hi) + 1;
                }
            }
        };
        axis(static_cast<uint32_t>(clamp & 3u), static_cast<uint32_t>((clamp >> 4) & 0x3FFu), static_cast<uint32_t>((clamp >> 14) & 0x3FFu), tw, r.x0, r.x1);
        axis(static_cast<uint32_t>((clamp >> 2) & 3u), static_cast<uint32_t>((clamp >> 24) & 0x3FFu), static_cast<uint32_t>((clamp >> 34) & 0x3FFu), th, r.y0, r.y1);
        return r;
    }
    // The texels the hash covers (SourceRegion::GetRect), in texture coordinates.
    inline void hashRect(uint32_t tw, uint32_t th, const Region &r, int &x0, int &y0, int &x1, int &y1)
    {
        x0 = r.hasX() ? r.x0 : 0;
        y0 = r.hasY() ? r.y0 : 0;
        x1 = r.hasX() ? r.x1 : static_cast<int>(1u << tw);
        y1 = r.hasY() ? r.y1 : static_cast<int>(1u << th);
    }

    // Every 256-byte block the hash reads (hashTexture's block grid over the rectangle): f(block address).
    template <typename F>
    inline void forEachHashBlock(uint32_t tbp0, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, const Region &r, F &&f)
    {
        const uint32_t *swz = gsupload::swizzleTables().data();
        const gsupload::Locator loc(psm);
        int bsx, bsy;
        blockSize(psm, bsx, bsy);
        int x0, y0, x1, y1;
        hashRect(tw, th, r, x0, y0, x1, y1);
        const int bx0 = x0 & ~(bsx - 1), by0 = y0 & ~(bsy - 1);
        const int bx1 = (x1 + bsx - 1) & ~(bsx - 1), by1 = (y1 + bsy - 1) & ~(bsy - 1);
        for (int y = by0; y < by1; y += bsy)
            for (int x = bx0; x < bx1; x += bsx)
                f((loc.bitAddr(swz, tbp0, tbw, static_cast<uint32_t>(x) & 2047u, static_cast<uint32_t>(y) & 2047u) >> 11) & 0x3FFFu);
    }

    // XXH3-64 of the texture (GSTextureCache.cpp HashTextureLevel): whole blocks as they lie in memory, or, for small
    // textures, regions and formats that do not fill their 32 bits, the texels expanded row by row (indices as bytes,
    // colours as 32-bit RGBA with TEXA). Only CT32 and the palettized formats are expanded here (the other formats
    // return false).
    // Whether PCSX2 hashes the texels expanded row by row (else the blocks as they lie in memory).
    inline bool hashExpanded(uint32_t psm, uint32_t tw, uint32_t th, const Region &r)
    {
        int bsx, bsy;
        blockSize(psm, bsx, bsy);
        int x0, y0, x1, y1;
        hashRect(tw, th, r, x0, y0, x1, y1);
        return x1 - x0 < bsx || y1 - y0 < bsy || !fullMask(psm) || r.x1 > 0 || r.y0 > 0;
    }

    // XXH3-64 of the blocks the texture's hash reads, as they lie in memory, in forEachHashBlock's order: the name's
    // hash when not hashExpanded, and otherwise a cheap check of whether those texels can have changed.
    inline uint64_t hashBlocks(const uint8_t *vram, uint32_t tbp0, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, const Region &r)
    {
        XXH3_state_t st;
        XXH3_64bits_reset(&st);
        forEachHashBlock(tbp0, tbw, psm, tw, th, r, [&](uint32_t block) { XXH3_64bits_update(&st, vram + static_cast<size_t>(block) * 256u, 256u); });
        return XXH3_64bits_digest(&st);
    }

    // The texels expanded row by row (hashExpanded's case).
    inline bool hashTexture(const uint8_t *vram, uint32_t tbp0, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, const Region &r,
                            uint64_t &out, std::vector<uint8_t> &scratch)
    {
        if (!hashExpanded(psm, tw, th, r))
        {
            out = hashBlocks(vram, tbp0, tbw, psm, tw, th, r);
            return true;
        }
        const uint32_t *swz = gsupload::swizzleTables().data();
        const gsupload::Locator loc(psm);
        int x0, y0, x1, y1;
        hashRect(tw, th, r, x0, y0, x1, y1);
        const int w = x1 - x0, h = y1 - y0;
        if (w <= 0 || h <= 0)
            return false;
        XXH3_state_t st;
        XXH3_64bits_reset(&st);
        {
            const bool pal = palettized(psm);
            if (!pal && psm != 0x00u)
                return false;
            const size_t row = static_cast<size_t>(w) * (pal ? 1u : 4u);
            scratch.resize(row * static_cast<size_t>(h));
            const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
            const uint32_t mask = loc.vbits >= 32u ? 0xFFFFFFFFu : ((1u << loc.vbits) - 1u);
            uint8_t *d = scratch.data();
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                {
                    const uint32_t a = loc.bitAddr(swz, tbp0, tbw, static_cast<uint32_t>(x) & 2047u, static_cast<uint32_t>(y) & 2047u);
                    const uint32_t v = (words[a >> 5] >> (a & 31u)) & mask;
                    if (pal)
                        *d++ = static_cast<uint8_t>(v);
                    else
                    {
                        std::memcpy(d, &v, 4);
                        d += 4;
                    }
                }
            XXH3_64bits_update(&st, scratch.data(), scratch.size());
        }
        out = XXH3_64bits_digest(&st);
        return true;
    }

    // XXH3-64 of the palette as PCSX2 holds it (GSClut::Read32): the entries in index order as 32-bit colours; a 16-bit
    // CLUT expanded with TEXA (GSClut::Expand16), a CT32 T8 one with CSA's clamp (ReadCLUT_T32_I8). `clut` holds the
    // CLUT buffer's 256 entries in index order (CT32 values, or CT16 values in the low half).
    inline uint64_t hashClut(const uint32_t *clut, uint32_t psm, uint32_t cpsm, uint32_t csa, uint32_t ta0, uint32_t ta1, bool aem)
    {
        std::array<uint32_t, 256> c{};
        const bool t4 = fourBit(psm);
        const uint32_t n = t4 ? 16u : 256u;
        if (cpsm == 0x00u || cpsm == 0x01u)
        {
            if (t4)
                for (uint32_t k = 0; k < 16u; ++k)
                    c[k] = clut[((csa & 15u) << 4) + k];
            else
            {
                const uint32_t off = (csa & 15u) << 4;
                for (uint32_t i = 0; i < 256u; i += 16u)
                    for (uint32_t k = 0; k < 16u; ++k)
                        c[i + k] = clut[std::min(i + off, 240u) + k];
            }
        }
        else
        {
            const uint32_t base = (csa & 31u) << 4;
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint32_t v = clut[(base + k) & 255u] & 0xFFFFu;
                uint32_t a = (v & 0x8000u) ? (ta1 << 24) : (ta0 << 24);
                if (aem && v == 0u)
                    a = 0u;
                c[k] = ((v & 0x1Fu) << 3) | ((v & 0x3E0u) << 6) | ((v & 0x7C00u) << 9) | a;
            }
        }
        return XXH3_64bits(c.data(), n * 4u);
    }

    // [legendia] Which palette indices the texels of a rectangle hold (texture coordinates, a palettized format): what
    // the texture really reads of its palette. A palette's unused entries say nothing of the texture (one clear
    // entry no texel points at made a solid wall a cut-out: usedMinAlpha's callers).
    inline void usedIndices(const uint8_t *vram, uint32_t tbp0, uint32_t tbw, uint32_t psm, int x0, int y0, int x1, int y1, std::array<bool, 256> &used)
    {
        const uint32_t *swz = gsupload::swizzleTables().data();
        const gsupload::Locator loc(psm);
        const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
        const uint32_t mask = loc.vbits >= 8u ? 0xFFu : ((1u << loc.vbits) - 1u);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
            {
                const uint32_t a = loc.bitAddr(swz, tbp0, tbw, static_cast<uint32_t>(x) & 2047u, static_cast<uint32_t>(y) & 2047u);
                used[(words[a >> 5] >> (a & 31u)) & mask] = true;
            }
    }
    // [legendia] The lowest alpha among the palette entries the original's texels use (the region hashRect reads; the
    // palette as hashClut reads it). 0: the texture has a clear texel. covered: the lowest among those that are not
    // clear (-1: none), what a drawn texel of a cut-out has at least (pc_draw.frag cutoutAlpha).
    inline int usedMinAlpha(const uint8_t *vram, uint32_t tbp0, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, const Region &r, const uint32_t *clut,
                            uint32_t cpsm, uint32_t csa, uint32_t ta0, uint32_t ta1, bool aem, int *covered = nullptr)
    {
        std::array<bool, 256> used{};
        int x0, y0, x1, y1;
        hashRect(tw, th, r, x0, y0, x1, y1);
        usedIndices(vram, tbp0, tbw, psm, x0, y0, x1, y1, used);
        const bool t4 = fourBit(psm);
        const uint32_t n = t4 ? 16u : 256u;
        uint32_t lo = 255u, cov = 256u;
        for (uint32_t i = 0; i < n; ++i)
        {
            if (!used[i])
                continue;
            uint32_t a;
            if (cpsm == 0x00u || cpsm == 0x01u)
                a = clut[t4 ? ((csa & 15u) << 4) + i : std::min((i & ~15u) + ((csa & 15u) << 4), 240u) + (i & 15u)] >> 24;
            else
            {
                const uint32_t v = clut[(((csa & 31u) << 4) + i) & 255u] & 0xFFFFu;
                a = aem && v == 0u ? 0u : (v & 0x8000u) ? ta1 : ta0;
            }
            lo = std::min(lo, a & 255u);
            if ((a & 255u) != 0u)
                cov = std::min(cov, a & 255u);
        }
        if (covered)
            *covered = cov == 256u ? -1 : static_cast<int>(cov);
        return static_cast<int>(lo);
    }

    // [legendia] The highest alpha the original texture can give (PS2 scale, 0x80 = 1.0): of its palette as hashClut
    // reads it (every entry, as PCSX2 names it), or of its texels for CT32 (the region hashRect reads). A pack's image
    // is limited to it (pc_draw.frag replacementTexel): upscaled packs overshoot (leaves up to 146 where the game's
    // are 0x80), and the game's alpha thresholds (alpha test, DATE, a glow added where the frame's alpha is >= 0x80)
    // must see what they see with the original. -1: not known (no limit).
    // lowest: the palette's lowest alpha, the same way (Renderer::pairBasePassesFor).
    inline int clutMaxAlpha(const uint32_t *clut, uint32_t psm, uint32_t cpsm, uint32_t csa, uint32_t ta0, uint32_t ta1, bool aem, int *lowest = nullptr)
    {
        const bool t4 = fourBit(psm);
        const uint32_t n = t4 ? 16u : 256u;
        uint32_t m = 0, lo = 255u;
        auto add = [&](uint32_t a) { m = std::max(m, a); lo = std::min(lo, a & 255u); };
        if (cpsm == 0x00u || cpsm == 0x01u)
        {
            const uint32_t off = (csa & 15u) << 4;
            for (uint32_t i = 0; i < n; i += 16u)
                for (uint32_t k = 0; k < 16u; ++k)
                    add(clut[t4 ? off + k : std::min(i + off, 240u) + k] >> 24);
        }
        else
        {
            const uint32_t base = (csa & 31u) << 4;
            for (uint32_t k = 0; k < n; ++k)
            {
                const uint32_t v = clut[(base + k) & 255u] & 0xFFFFu;
                add(aem && v == 0u ? 0u : (v & 0x8000u) ? ta1 : ta0);
            }
        }
        if (lowest)
            *lowest = static_cast<int>(lo);
        return static_cast<int>(m & 255u);
    }
    inline int texelMaxAlpha(const uint8_t *vram, uint32_t tbp0, uint32_t tbw, uint32_t psm, uint32_t tw, uint32_t th, const Region &r)
    {
        if (psm != 0x00u)
            return -1;
        const uint32_t *swz = gsupload::swizzleTables().data();
        const gsupload::Locator loc(psm);
        int x0, y0, x1, y1;
        hashRect(tw, th, r, x0, y0, x1, y1);
        const uint32_t *words = reinterpret_cast<const uint32_t *>(vram);
        uint32_t m = 0;
        for (int y = y0; y < y1 && m < 255u; ++y)
            for (int x = x0; x < x1; ++x)
                m = std::max(m, words[loc.bitAddr(swz, tbp0, tbw, static_cast<uint32_t>(x) & 2047u, static_cast<uint32_t>(y) & 2047u) >> 5] >> 24);
        return static_cast<int>(m);
    }

    inline uint32_t nameBits(uint32_t psm, uint32_t tw, uint32_t th, uint32_t ta0, uint32_t ta1, bool aem)
    {
        uint32_t b = (psm & 63u) | ((tw & 15u) << 6) | ((th & 15u) << 10);
        const bool fmt = psm == 0x01u || psm == 0x02u || psm == 0x0Au; // (psm.pal == 0 && psm.fmt > 0)
        if (fmt)
            b |= ((ta0 & 255u) << 15) | (aem ? 1u << 23 : 0u) | ((ta1 & 255u) << 24);
        return b;
    }

    // A file name of a pack: the forms GSTextureReplacements::ParseReplacementName accepts (without the extension).
    inline bool parseName(const std::string &s, Name &n)
    {
        unsigned long long a = 0, b = 0, rr = 0;
        unsigned rw = 0, rh = 0, bits = 0;
        char tail = 0;
        n = Name{};
        auto done = [&](uint32_t b2) { n.bits = b2 & ~(1u << 14); return true; };
        if (std::sscanf(s.c_str(), "%llx-%llx-r%ux%u-%x%c", &a, &b, &rw, &rh, &bits, &tail) == 6 && tail == '.')
        {
            n.tex = a; n.clut = b; n.rw = rw; n.rh = rh;
            return done(bits);
        }
        if (std::sscanf(s.c_str(), "%llx-r%ux%u-%x%c", &a, &rw, &rh, &bits, &tail) == 5 && tail == '.')
        {
            n.tex = a; n.rw = rw; n.rh = rh;
            return done(bits);
        }
        if (std::sscanf(s.c_str(), "%llx-%llx-r%llx-%x%c", &a, &b, &rr, &bits, &tail) == 5 && tail == '.')
        {
            n.tex = a; n.clut = b;
            n.rw = static_cast<uint32_t>(static_cast<int16_t>((rr >> 16) & 0xFFFFu) - static_cast<int16_t>(rr & 0xFFFFu));
            n.rh = static_cast<uint32_t>(static_cast<int16_t>(rr >> 48) - static_cast<int16_t>((rr >> 32) & 0xFFFFu));
            return done(bits);
        }
        if (std::sscanf(s.c_str(), "%llx-r%llx-%x%c", &a, &rr, &bits, &tail) == 4 && tail == '.')
        {
            n.tex = a;
            n.rw = static_cast<uint32_t>(static_cast<int16_t>((rr >> 16) & 0xFFFFu) - static_cast<int16_t>(rr & 0xFFFFu));
            n.rh = static_cast<uint32_t>(static_cast<int16_t>(rr >> 48) - static_cast<int16_t>((rr >> 32) & 0xFFFFu));
            return done(bits);
        }
        if (std::sscanf(s.c_str(), "%llx-%llx-%x%c", &a, &b, &bits, &tail) == 4 && tail == '.')
        {
            n.tex = a; n.clut = b;
            return done(bits);
        }
        if (std::sscanf(s.c_str(), "%llx-%x%c", &a, &bits, &tail) == 3 && tail == '.')
        {
            n.tex = a;
            return done(bits);
        }
        return false;
    }
    inline std::string formatName(const Name &n)
    {
        char b[96];
        const bool pal = palettized(n.bits & 63u);
        if (n.rw || n.rh)
        {
            if (pal)
                std::snprintf(b, sizeof(b), "%llx-%llx-r%ux%u-%08x", static_cast<unsigned long long>(n.tex), static_cast<unsigned long long>(n.clut), n.rw, n.rh, n.bits);
            else
                std::snprintf(b, sizeof(b), "%llx-r%ux%u-%08x", static_cast<unsigned long long>(n.tex), n.rw, n.rh, n.bits);
        }
        else if (pal)
            std::snprintf(b, sizeof(b), "%llx-%llx-%08x", static_cast<unsigned long long>(n.tex), static_cast<unsigned long long>(n.clut), n.bits);
        else
            std::snprintf(b, sizeof(b), "%llx-%08x", static_cast<unsigned long long>(n.tex), n.bits);
        return b;
    }

    // The pack: every image file under the folder whose name parses, by name (the first one found wins, as PCSX2's
    // directory scan keeps the first).
    struct Pack
    {
        std::unordered_map<Name, std::string, NameHash> files;
        size_t scanned = 0, unparsed = 0;
        void load(const std::string &dir)
        {
            std::error_code ec;
            for (auto it = std::filesystem::recursive_directory_iterator(dir, std::filesystem::directory_options::skip_permission_denied, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
            {
                if (!it->is_regular_file(ec))
                    continue;
                std::string ext = it->path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ext != ".dds" && ext != ".png")
                    continue;
                ++scanned;
                Name n;
                if (!parseName(it->path().stem().string() + ".", n))
                {
                    ++unparsed;
                    continue;
                }
                files.emplace(n, it->path().string());
            }
        }
    };

    // A replacement image as the GPU takes it: the format (a VkFormat value), the size and the levels' data.
    struct Image
    {
        uint32_t vkFormat = 0, width = 0, height = 0, levels = 0;
        std::vector<uint8_t> data;   // the levels one after another
        std::vector<size_t> offsets; // where each level starts in data
        int minAlpha = 0;            // [legendia] no texel of level 0 has a lower alpha (imageMinAlpha)
        size_t bytes() const { return data.size(); }
    };
    // [legendia] A lower bound of the alpha of an image's level 0, for the alpha tests that must be known to pass
    // (Renderer::pairBasePasses). Block formats: from each block's alpha endpoints (every texel lies between them),
    // without decoding the texels. BC7: modes 0-3 have no alpha (255); 4 and 5 hold it apart, or with a rotation in
    // a colour channel's place; 6 and 7 with the colour.
    inline int imageMinAlpha(const Image &img)
    {
        if (img.levels == 0 || img.offsets.empty())
            return 0;
        const uint8_t *d = img.data.data() + img.offsets[0];
        const size_t size = (img.offsets.size() > 1 ? img.offsets[1] : img.data.size()) - img.offsets[0];
        int m = 255;
        if (img.vkFormat == 37u || img.vkFormat == 44u)
        {
            for (size_t i = 3; i < size && m > 0; i += 4)
                m = std::min<int>(m, d[i]);
            return m;
        }
        auto bits = [](const uint8_t *b, uint32_t at, uint32_t n)
        {
            uint32_t v = 0;
            for (uint32_t i = 0; i < n; ++i)
                v |= static_cast<uint32_t>((b[(at + i) >> 3] >> ((at + i) & 7u)) & 1u) << i;
            return static_cast<int>(v);
        };
        if (img.vkFormat == 133u) // BC1 with the 1-bit alpha: colour0 <= colour1 and an index 3 is a clear texel
        {
            for (size_t o = 0; o + 8 <= size; o += 8)
            {
                const uint32_t c0 = d[o] | (d[o + 1] << 8), c1 = d[o + 2] | (d[o + 3] << 8);
                if (c0 > c1)
                    continue;
                for (uint32_t i = 0; i < 16u; ++i)
                    if (((d[o + 4 + (i >> 2)] >> ((i & 3u) * 2u)) & 3u) == 3u)
                        return 0;
            }
            return 255;
        }
        if (img.vkFormat == 137u) // BC3: a0, a1 and 3-bit indices; with a0 <= a1 the indices 6 and 7 are 0 and 255
        {
            for (size_t o = 0; o + 16 <= size && m > 0; o += 16)
            {
                const int a0 = d[o], a1 = d[o + 1];
                m = std::min(m, std::min(a0, a1));
                if (a0 <= a1)
                    for (uint32_t i = 0; i < 16u; ++i)
                        if (bits(d + o, 16u + i * 3u, 3) == 6)
                            m = 0;
            }
            return m;
        }
        if (img.vkFormat == 145u)
        {
            auto e5 = [](int v) { return (v << 3) | (v >> 2); };
            auto e6 = [](int v) { return (v << 2) | (v >> 4); };
            auto e7 = [](int v) { return (v << 1) | (v >> 6); };
            for (size_t o = 0; o + 16 <= size && m > 0; o += 16)
            {
                const uint8_t *b = d + o;
                int mode = 0;
                while (mode < 8 && !((b[0] >> mode) & 1))
                    ++mode;
                if (mode == 4)
                {
                    const int rot = bits(b, 5, 2);
                    if (rot == 0)
                        m = std::min(m, std::min(e6(bits(b, 38, 6)), e6(bits(b, 44, 6))));
                    else
                    {
                        const uint32_t at = 8u + static_cast<uint32_t>(rot - 1) * 10u; // (R, G or B in alpha's place)
                        m = std::min(m, std::min(e5(bits(b, at, 5)), e5(bits(b, at + 5u, 5))));
                    }
                }
                else if (mode == 5)
                {
                    const int rot = bits(b, 6, 2);
                    if (rot == 0)
                        m = std::min(m, std::min(bits(b, 50, 8), bits(b, 58, 8)));
                    else
                    {
                        const uint32_t at = 8u + static_cast<uint32_t>(rot - 1) * 14u;
                        m = std::min(m, std::min(e7(bits(b, at, 7)), e7(bits(b, at + 7u, 7))));
                    }
                }
                else if (mode == 6)
                    m = std::min(m, std::min((bits(b, 49, 7) << 1) | bits(b, 63, 1), (bits(b, 56, 7) << 1) | bits(b, 64, 1)));
                else if (mode == 7)
                    for (uint32_t k = 0; k < 4u; ++k)
                        m = std::min(m, e6((bits(b, 74u + k * 5u, 5) << 1) | bits(b, 94u + k, 1)));
                else if (mode == 8)
                    return 0; // (a reserved block: decoded as zeros)
            }
            return m;
        }
        return 0;
    }
    // DDS files as the packs have them: BC1 (DXT1), BC3 (DXT5), BC7 (DX10 98/99), 32-bit RGBA or BGRA.
    inline bool loadDds(const std::string &path, Image &img, std::string &why)
    {
        // The whole file in one read (an iterator over the stream took a call per byte: 17 ms for a 2048 x 2048 image).
        std::vector<uint8_t> b;
        {
            const std::filesystem::path p(path);
            std::error_code ec;
            const uintmax_t size = std::filesystem::file_size(p, ec);
            std::ifstream f(p, std::ios::binary);
            if (ec || !f)
            {
                why = "cannot open";
                return false;
            }
            b.resize(static_cast<size_t>(size));
            f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(b.size()));
            b.resize(static_cast<size_t>(std::max<std::streamsize>(f.gcount(), 0)));
        }
        auto u32 = [&](size_t o) { uint32_t v = 0; if (o + 4 <= b.size()) std::memcpy(&v, b.data() + o, 4); return v; };
        if (b.size() < 128 || u32(0) != 0x20534444u)
        {
            why = "not a DDS file";
            return false;
        }
        img.height = u32(12);
        img.width = u32(16);
        const uint32_t mips = std::max<uint32_t>(u32(28), 1u);
        const uint32_t pfFlags = u32(80), fourcc = u32(84), rgbBits = u32(88), rMask = u32(92), aMask = u32(104);
        size_t off = 128;
        uint32_t blockBytes = 0; // 0: not block compressed
        if (pfFlags & 4u)
        {
            if (fourcc == 0x31545844u) // DXT1
            {
                img.vkFormat = 133; // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
                blockBytes = 8;
            }
            else if (fourcc == 0x35545844u || fourcc == 0x34545844u) // DXT5 (DXT4: premultiplied, taken as is)
            {
                img.vkFormat = 137; // VK_FORMAT_BC3_UNORM_BLOCK
                blockBytes = 16;
            }
            else if (fourcc == 0x30315844u) // DX10
            {
                const uint32_t dxgi = u32(128);
                off = 148;
                if (dxgi == 98u || dxgi == 99u) // BC7 (the sRGB variant's values taken as they are: the GS has no gamma)
                {
                    img.vkFormat = 145; // VK_FORMAT_BC7_UNORM_BLOCK
                    blockBytes = 16;
                }
                else if (dxgi == 77u || dxgi == 78u)
                {
                    img.vkFormat = 137;
                    blockBytes = 16;
                }
                else if (dxgi == 71u || dxgi == 72u)
                {
                    img.vkFormat = 133;
                    blockBytes = 8;
                }
                else if (dxgi == 28u || dxgi == 29u)
                    img.vkFormat = 37; // VK_FORMAT_R8G8B8A8_UNORM
                else if (dxgi == 87u || dxgi == 91u)
                    img.vkFormat = 44; // VK_FORMAT_B8G8R8A8_UNORM
                else
                {
                    why = "DXGI format " + std::to_string(dxgi);
                    return false;
                }
            }
            else
            {
                why = "FourCC not handled";
                return false;
            }
        }
        else if ((pfFlags & 0x40u) && rgbBits == 32u && (pfFlags & 1u) && aMask == 0xFF000000u)
            img.vkFormat = rMask == 0x00FF0000u ? 44u : 37u;
        else
        {
            why = "pixel format not handled";
            return false;
        }
        if (img.width == 0 || img.height == 0 || img.width > 16384 || img.height > 16384)
        {
            why = "size";
            return false;
        }
        img.levels = 0;
        img.offsets.clear();
        size_t total = 0;
        uint32_t w = img.width, h = img.height;
        for (uint32_t l = 0; l < mips; ++l)
        {
            const size_t sz = blockBytes ? static_cast<size_t>((w + 3u) / 4u) * ((h + 3u) / 4u) * blockBytes : static_cast<size_t>(w) * h * 4u;
            if (off + total + sz > b.size())
                break;
            img.offsets.push_back(total);
            total += sz;
            ++img.levels;
            if (w == 1u && h == 1u)
                break;
            w = std::max(w >> 1, 1u);
            h = std::max(h >> 1, 1u);
        }
        if (img.levels == 0)
        {
            why = "truncated";
            return false;
        }
        b.erase(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(off)); // (the levels, in the buffer they were read into)
        b.resize(total);
        img.data = std::move(b);
        img.minAlpha = imageMinAlpha(img);
        return true;
    }

    // PNG files (most packs dumped by PCSX2 are PNG): 8-bit RGBA, one level, as an uncompressed DDS would give
    // (texpack/png_decode.cpp, through raylib's stb_image).
    inline bool loadPng(const std::string &path, Image &img, std::string &why)
    {
        uint32_t w = 0, h = 0;
        if (!legendiaDecodePng(path, img.data, w, h, why))
            return false;
        img.vkFormat = 37; // VK_FORMAT_R8G8B8A8_UNORM
        img.width = w;
        img.height = h;
        img.levels = 1;
        img.offsets.assign(1, 0);
        return true;
    }
    inline bool loadImageFile(const std::string &path, Image &img, std::string &why)
    {
        std::string ext = std::filesystem::path(path).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext != ".png")
            return loadDds(path, img, why);
        const bool ok = loadPng(path, img, why);
        if (ok)
            img.minAlpha = imageMinAlpha(img);
        return ok;
    }

    // Reads the files on its own threads (the renderer's thread only takes the finished images): requests in, images
    // out, in the order they finish. `ready` tells the renderer without a lock that something finished.
    class Loader
    {
    public:
        struct Done
        {
            Name name;
            bool ok = false;
            Image img;
            std::string why;
            float msQueued = 0, msRead = 0, msPrepare = 0; // waiting for a loader thread; the file(s) and levels; `prepare` (PS2X_TEX_REPLACE_LOG)
            std::chrono::steady_clock::time_point asked{};
            bool kept = false;           // its smaller levels were read from the kept file (loadPrepared), not made
            size_t bytes = 0;            // the image's size (img.data may be let go once `gpu` holds it)
            std::shared_ptr<void> gpu;   // what `prepare` made of it on the loader thread (the renderer's upload)
        };
        // Run on the loader thread for each image read (set before the first request): the renderer prepares its
        // upload there (the copy into a staging buffer), so its own thread only records the transfer.
        std::function<void(Done &)> prepare;
        bool mips = false; // an image with one level gets its smaller ones (mip_chain.h; set before the first request)
        unsigned threadCount = 0; // the loader threads (0: by the cores; set before the first request)
        std::string cacheFolder; // where those levels are kept between sessions (loadPrepared; set before the first request)
        ~Loader()
        {
            {
                std::lock_guard<std::mutex> g(mu);
                stop = true;
            }
            cv.notify_all();
            for (std::thread &t : threads)
                t.join();
        }
        // `first`: before what is already asked for (an image a draw waits for goes before those asked for ahead).
        void request(const Name &n, const std::string &path, bool first = true)
        {
            {
                std::lock_guard<std::mutex> g(mu);
                // A few threads, so a screen of new images is read side by side (a file's read waits on the disk, and a
                // new image's levels on the processor): half of the cores, at least two and at most four (threadCount).
                if (threads.empty())
                    for (unsigned i = 0, n = threadCount ? threadCount : std::clamp(std::thread::hardware_concurrency() / 2u, 2u, 4u); i < n; ++i)
                        threads.emplace_back([this] { run(); });
                if (first)
                    in.push_front({n, path, std::chrono::steady_clock::now()});
                else
                    in.push_back({n, path, std::chrono::steady_clock::now()});
            }
            cv.notify_one();
        }
        // An image asked for ahead that a draw now waits for: before the others, when it has not been started.
        void hurry(const Name &n)
        {
            std::lock_guard<std::mutex> g(mu);
            for (auto it = in.begin(); it != in.end(); ++it)
                if (it->name == n)
                {
                    Job job = std::move(*it);
                    in.erase(it);
                    in.push_front(std::move(job));
                    return;
                }
        }
        std::atomic<uint32_t> ready{0};
        // [legendia] Waits (at most until `until`) for the image `n` to be done; true when it is (take it with take).
        bool waitFor(const Name &n, std::chrono::steady_clock::time_point until)
        {
            std::unique_lock<std::mutex> g(mu);
            return doneCv.wait_until(g, until, [&]
            {
                for (const Done &d : done)
                    if (d.name == n)
                        return true;
                return false;
            });
        }
        void take(std::vector<Done> &out)
        {
            std::lock_guard<std::mutex> g(mu);
            for (auto &d : done)
                out.push_back(std::move(d));
            done.clear();
            ready.store(0, std::memory_order_relaxed);
        }
    private:
        void run()
        {
            for (;;)
            {
                Job job;
                {
                    std::unique_lock<std::mutex> g(mu);
                    cv.wait(g, [&] { return stop || !in.empty(); });
                    if (stop)
                        return;
                    job = std::move(in.front());
                    in.pop_front();
                }
                Done d;
                auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b)
                { return std::chrono::duration<float, std::milli>(b - a).count(); };
                const auto t0 = std::chrono::steady_clock::now();
                d.name = job.name;
                d.asked = job.asked;
                d.msQueued = ms(job.asked, t0);
                d.ok = loadPrepared(job.path, mips, cacheFolder, d.img, d.why, d.kept);
                if (!d.ok)
                    d.why = job.path + ": " + d.why;
                d.bytes = d.img.bytes();
                const auto t1 = std::chrono::steady_clock::now();
                d.msRead = ms(t0, t1);
                if (d.ok && prepare)
                    prepare(d);
                d.msPrepare = ms(t1, std::chrono::steady_clock::now());
                {
                    std::lock_guard<std::mutex> g(mu);
                    done.push_back(std::move(d));
                    ready.fetch_add(1, std::memory_order_release);
                }
                doneCv.notify_all();
            }
        }
        std::mutex mu;
        std::condition_variable cv;
        std::condition_variable doneCv;
        struct Job
        {
            Name name;
            std::string path;
            std::chrono::steady_clock::time_point asked;
        };
        std::deque<Job> in;
        std::vector<Done> done;
        std::vector<std::thread> threads;
        bool stop = false;
    };
} // namespace texrep
