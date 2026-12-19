#pragma once
// [legendia] Host -> local transfers as word patches (the PC renderer's page pool, gs/pc/).
//
// A transfer chunk's pixels written into the GS VRAM, worked out on the CPU as the words it changes: the same addresses
// and bits as the GPU's write (gs_addr.h gsLocate / gsWrite, pc_vram.comp mode 2). The patch is a block of 32-bit words:
//   [0, 16)   the pages it writes (bit p of word p / 32),
//   [16, 32)  the pages it writes completely (every bit of every word: their old content does not matter),
//   then runs of consecutive words inside one page, page by page in ascending order:
//     header  word index (bits 0-19) | kRunFull (bit 31: every bit of every word of the run is written),
//     count   the run's words (1 .. 2048),
//     count values, then (not kRunFull) count bit masks (the values are 0 outside them).
// The renderer applies it to its host copy of the VRAM: copies for the full runs, a masked merge for the others. The decode thread (gs_parallel_detail.h, RecordingBackend) builds the
// list while it records the transfer, so the GS worker only applies it; without the decode thread the renderer builds
// it itself. Both cut the transfer into chunks with the same cursor (TransferCursor), so the chunks are the same.
#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <immintrin.h>

#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_memory.h"

namespace gsupload
{
    constexpr uint32_t kPatchHeader = 32u;
    constexpr uint32_t kRunFull = 0x80000000u;
    inline bool patchWrites(const uint32_t *patch, uint32_t page) { return (patch[page >> 5] >> (page & 31u)) & 1u; }
    inline bool patchFills(const uint32_t *patch, uint32_t page) { return (patch[16u + (page >> 5)] >> (page & 31u)) & 1u; }
    // Each run of a patch of `size` words: f(first word, count, values, masks or null when full).
    template <typename F>
    inline void forEachRun(const uint32_t *patch, uint32_t size, F &&f)
    {
        for (uint32_t i = kPatchHeader; i + 2u <= size;)
        {
            const uint32_t head = patch[i], n = patch[i + 1u];
            const bool full = (head & kRunFull) != 0u;
            const uint32_t *v = patch + i + 2u;
            f(head & 0xFFFFFu, n, v, full ? nullptr : v + n);
            i += 2u + (full ? n : 2u * n);
        }
    }
    // The patch on the 4 MB at `words`, only the runs in pages `pages` accepts.
    template <typename Pages>
    inline void applyPatch(uint32_t *words, const uint32_t *patch, uint32_t size, Pages &&pages)
    {
        forEachRun(patch, size, [&](uint32_t w, uint32_t n, const uint32_t *v, const uint32_t *m)
        {
            if (!pages(w >> 11))
                return;
            uint32_t *d = words + w;
            if (!m)
                std::memcpy(d, v, static_cast<size_t>(n) * 4u);
            else
                for (uint32_t k = 0; k < n; ++k)
                    d[k] = (d[k] & ~m[k]) | v[k];
        });
    }

    inline uint32_t bitsPerPixel(uint32_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32: case GS_PSM_Z32: return 32;
        case GS_PSM_CT24: case GS_PSM_Z24: return 24;
        case GS_PSM_CT16: case GS_PSM_CT16S: case GS_PSM_Z16: case GS_PSM_Z16S: return 16;
        case GS_PSM_T8: case GS_PSM_T8H: return 8;
        default: return 4;
        }
    }

    // One call's chunk of a transfer: pixels [start, start + pixels) of the rectangle, packed from `data` (`used`
    // bytes of it).
    struct Chunk
    {
        const uint8_t *data = nullptr;
        uint32_t size = 0, used = 0, bpp = 0;
        uint64_t start = 0, pixels = 0;
        bool valid = false; // false: nothing to write
    };

    // Where a transfer has got to between calls, and the bytes of a pixel split over two calls.
    struct TransferCursor
    {
        uint32_t trxX = 0, trxY = 0;
        std::vector<uint8_t> carry;
        std::vector<uint8_t> buf; // carry + data, when there was a carry
        void begin()
        {
            trxX = trxY = 0;
            carry.clear();
        }
        // The next chunk of a host -> local transfer (direction 0) from `data`, and the cursor after it.
        Chunk next(const GSTransferCommand &t, const uint8_t *data, uint32_t size)
        {
            Chunk c;
            const uint32_t w = t.trxreg.rrw, h = t.trxreg.rrh;
            if (w == 0u || h == 0u)
                return c;
            const uint32_t bpp = bitsPerPixel(t.bitbltbuf.dpsm);
            if (!carry.empty())
            {
                buf = carry;
                buf.insert(buf.end(), data, data + size);
                data = buf.data();
                size = static_cast<uint32_t>(buf.size());
                carry.clear();
            }
            const uint64_t total = static_cast<uint64_t>(w) * h;
            const uint64_t start = static_cast<uint64_t>(trxY) * w + trxX;
            if (start >= total)
                return c;
            const uint32_t bytesPer = bpp / 8u;
            uint64_t pixels = bpp == 4u ? static_cast<uint64_t>(size) * 2u : size / bytesPer;
            pixels = std::min<uint64_t>(pixels, total - start);
            const uint32_t used = bpp == 4u ? static_cast<uint32_t>((pixels + 1u) / 2u) : static_cast<uint32_t>(pixels * bytesPer);
            if (bpp != 4u && used < size && start + pixels < total)
                carry.assign(data + used, data + size);
            const uint64_t end = start + pixels;
            trxX = static_cast<uint32_t>(end % w);
            trxY = static_cast<uint32_t>(end / w);
            c.data = data;
            c.size = size;
            c.used = used;
            c.bpp = bpp;
            c.start = start;
            c.pixels = pixels;
            c.valid = true;
            return c;
        }
    };

    // The page-local pixel address tables per layout (GSMem's), as the renderer's GPU buffer holds them.
    inline const std::vector<uint32_t> &swizzleTables()
    {
        static const std::vector<uint32_t> t = []
        {
            GSMem::InitLookupTables();
            std::vector<uint32_t> v(45056u);
            auto fill = [&](uint32_t base, const auto &table, uint32_t w, uint32_t h)
            {
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                        v[base + y * w + x] = table[0][y][x];
            };
            fill(0u, GSMem::PageTableC32, 64, 32);
            fill(2048u, GSMem::PageTableZ32, 64, 32);
            fill(4096u, GSMem::PageTableC16, 64, 64);
            fill(8192u, GSMem::PageTableC16S, 64, 64);
            fill(12288u, GSMem::PageTableZ16, 64, 64);
            fill(16384u, GSMem::PageTableZ16S, 64, 64);
            fill(20480u, GSMem::PageTableP8, 128, 64);
            fill(28672u, GSMem::PageTableP4, 128, 128);
            return v;
        }();
        return t;
    }

    // gs_addr.h gsLocate: a pixel's bit address in the 4 MB and its width in bits.
    struct Locator
    {
        uint32_t pws = 6u, phs = 5u, bits = 32u, bitoff = 0u, tbase = 0u, vbits = 32u;
        explicit Locator(uint32_t psm)
        {
            switch (psm)
            {
            case 0x01u: vbits = 24u; break;
            case 0x02u: phs = 6u; bits = 16u; vbits = 16u; tbase = 4096u; break;
            case 0x0Au: phs = 6u; bits = 16u; vbits = 16u; tbase = 8192u; break;
            case 0x13u: pws = 7u; phs = 6u; bits = 8u; vbits = 8u; tbase = 20480u; break;
            case 0x14u: pws = 7u; phs = 7u; bits = 4u; vbits = 4u; tbase = 28672u; break;
            case 0x1Bu: bitoff = 24u; vbits = 8u; break;
            case 0x24u: bitoff = 24u; vbits = 4u; break;
            case 0x2Cu: bitoff = 28u; vbits = 4u; break;
            case 0x30u: tbase = 2048u; break;
            case 0x31u: tbase = 2048u; vbits = 24u; break;
            case 0x32u: phs = 6u; bits = 16u; vbits = 16u; tbase = 12288u; break;
            case 0x3Au: phs = 6u; bits = 16u; vbits = 16u; tbase = 16384u; break;
            default: break;
            }
        }
        uint32_t bitAddr(const uint32_t *swz, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) const
        {
            bw = std::max<uint32_t>(bw, 1u);
            const uint32_t ppps = pws + phs;
            const uint32_t page = (bp >> 5) + (y >> phs) * ((bw << 6) >> pws) + (x >> pws);
            const uint32_t pixel = (page << ppps) + ((bp & 31u) << (ppps - 5u)) +
                                   swz[tbase + ((y & ((1u << phs) - 1u)) << pws) + (x & ((1u << pws) - 1u))];
            return (pixel * bits + bitoff) & 0x1FFFFFFu;
        }
    };

    // The patch of a chunk (pc_vram.comp mode 2 on the CPU): the pixels into a scratch copy of each page they touch
    // (later pixels over earlier ones; the 64-word blocks touched are noted), then each page's written words as runs.
    class PatchBuilder
    {
    public:
        PatchBuilder() { pageIndex.fill(-1); }
        void build(const GSTransferCommand &t, const Chunk &c, std::vector<uint32_t> &out)
        {
            out.assign(kPatchHeader, 0u);
            if (!c.valid || c.pixels == 0u)
                return;
            const GSBitBltBuf &bb = t.bitbltbuf;
            const uint32_t psm = bb.dpsm, bp = bb.dbp, bw = std::max<uint32_t>(bb.dbw, 1u);
            const int32_t dsax = t.trxpos.dsax, dsay = t.trxpos.dsay;
            const uint32_t w = t.trxreg.rrw;
            const Locator loc(psm);
            const uint32_t *swz = swizzleTables().data();
            const uint32_t bpp = c.bpp;
            const bool rows = (bpp == 32u || bpp == 16u || bpp == 8u || bpp == 4u) && loc.bits == bpp && loc.bitoff == 0u &&
                              loc.vbits == bpp && dsax >= 0 && dsay >= 0 && static_cast<int64_t>(dsax) + w <= 2048;
            if (rows)
            {
                switch (bpp)
                {
                case 32u: rowsOf<32u>(loc, swz, bp, bw, dsax, dsay, w, t.trxreg.rrh, c); break;
                case 16u: rowsOf<16u>(loc, swz, bp, bw, dsax, dsay, w, t.trxreg.rrh, c); break;
                case 8u: rowsOf<8u>(loc, swz, bp, bw, dsax, dsay, w, t.trxreg.rrh, c); break;
                default: rowsOf<4u>(loc, swz, bp, bw, dsax, dsay, w, t.trxreg.rrh, c); break;
                }
            }
            else
            {
                const uint32_t vmask = loc.vbits >= 32u ? 0xFFFFFFFFu : ((1u << loc.vbits) - 1u);
                const uint32_t pmask = bpp >= 32u ? 0xFFFFFFFFu : ((1u << bpp) - 1u);
                uint32_t col = static_cast<uint32_t>(c.start % w), row = static_cast<uint32_t>(c.start / w);
                uint64_t bit = 0;
                for (uint64_t i = 0; i < c.pixels; ++i, bit += bpp)
                {
                    const uint32_t x = static_cast<uint32_t>(dsax + static_cast<int64_t>(col)) & 2047u;
                    const uint32_t y = static_cast<uint32_t>(dsay + static_cast<int64_t>(row)) & 2047u;
                    if (++col == w)
                    {
                        col = 0;
                        ++row;
                    }
                    uint64_t raw = 0;
                    std::memcpy(&raw, c.data + (bit >> 3), static_cast<size_t>(((bit & 7u) + bpp + 7u) / 8u));
                    const uint32_t a = loc.bitAddr(swz, bp, bw, x, y);
                    const uint32_t word = a >> 5, sh = a & 31u;
                    const uint32_t m = vmask << sh;
                    Scratch &sc = scratchOf(word >> 11);
                    const uint32_t wi = word & 2047u;
                    sc.val[wi] = (sc.val[wi] & ~m) | ((static_cast<uint32_t>(raw >> (bit & 7u)) & pmask) << sh & m);
                    sc.mask[wi] |= m;
                    sc.blocks |= 1u << (wi >> 6);
                }
            }
            finish(out);
        }

    private:
        struct Scratch
        {
            uint32_t val[2048];
            uint32_t mask[2048]; // 0 outside the blocks noted, between builds; not kept for the blocks in `full`
            uint32_t blocks;     // the 64-word blocks with written words
            uint32_t full;       // the blocks written whole (by tileOf: every bit of their 64 words)
        };
        std::vector<std::unique_ptr<Scratch>> pool;
        std::array<int32_t, 512> pageIndex{}; // page -> its scratch in pool (-1: none)
        std::vector<uint32_t> touched;        // the pages with a scratch, in the order touched
        struct Run
        {
            uint32_t word, n;
            bool full;
        };
        std::vector<Run> runs;
        Scratch &scratchOf(uint32_t page)
        {
            int32_t &i = pageIndex[page];
            if (i < 0)
            {
                i = static_cast<int32_t>(touched.size());
                touched.push_back(page);
                if (pool.size() <= static_cast<size_t>(i))
                {
                    pool.push_back(std::make_unique<Scratch>());
                    std::memset(pool.back()->mask, 0, sizeof(Scratch::mask));
                }
                pool[static_cast<size_t>(i)]->blocks = 0u;
                pool[static_cast<size_t>(i)]->full = 0u;
            }
            return *pool[static_cast<size_t>(i)];
        }
        // A format whose pixel fills its bits exactly (BPP bits, no offset): the page geometry.
        struct Geometry
        {
            uint32_t pws, phs, ppps, pwm, phm, perRow, blockOff, bp, bw;
            int32_t dsax, dsay;
            uint32_t w;
            uint64_t start;
            const uint32_t *tab;
            const Chunk *c;
            uint32_t pixelOf(uint32_t x, uint32_t y) const // (x, y) in GS coordinates, inside the page row's range
            {
                return (((bp >> 5) + (y >> phs) * perRow + (x >> pws)) << ppps) + blockOff + tab[((y & phm) << pws) + (x & pwm)];
            }
            uint64_t bitOf(uint32_t row, uint32_t col, uint32_t bpp) const // the source bit of transfer pixel (col, row)
            {
                return (static_cast<uint64_t>(row) * w + col - start) * bpp;
            }
        };
        // A block's words from the pixels: for word k, its pixels (perWord of them, lowest bits first) as (yy << 8) | xx
        // inside the block. The same for every block of a page (blocks are permuted, not their insides).
        struct Gather
        {
            uint32_t tbase = 0xFFFFFFFFu, bw = 0, bh = 0;
            std::vector<uint16_t> at;
            // The block's bytes as 16-byte shuffles (tileOf): output group `out` ORs pshufb(staged group `src`, ctl) over
            // its entries. The staged block is row-major (one byte per pixel for 4 bits, else the pixel's bytes); the
            // output is the 64 words in order (for 4 bits one byte per pixel, packed in pairs after).
            struct Shuf
            {
                alignas(16) uint8_t ctl[16];
                uint8_t out, src;
            };
            std::vector<Shuf> plan;
            uint32_t per = 0; // the entries of every output group, when the same for all (else 0)
        };
        std::array<Gather, 16> gathers; // (one per page layout: tbase / 2048 differs for each)
        template <uint32_t BPP>
        const Gather &gatherOf(const Geometry &g, uint32_t tbase)
        {
            Gather &gt = gathers[(tbase >> 11) & 15u];
            if (gt.tbase == tbase)
                return gt;
            constexpr uint32_t perWord = 32u / BPP;
            gt.tbase = tbase;
            gt.bw = BPP == 32u ? 8u : BPP == 4u ? 32u : 16u;
            gt.bh = BPP == 32u || BPP == 16u ? 8u : 16u;
            gt.at.assign(64u * perWord, 0xFFFFu);
            const uint32_t origin = g.tab[0];
            bool ok = true;
            for (uint32_t yy = 0; yy < gt.bh; ++yy)
                for (uint32_t xx = 0; xx < gt.bw; ++xx)
                {
                    const uint32_t p = g.tab[(yy << g.pws) + xx] - origin; // (block 0 holds the page's top-left corner)
                    ok = ok && p < gt.at.size() && gt.at[p] == 0xFFFFu;
                    if (p < gt.at.size())
                        gt.at[p] = static_cast<uint16_t>((yy << 8) | xx);
                }
            if (!ok)
                gt.bw = 0u; // (not one block's pixels: pixel by pixel)
            gt.plan.clear();
            gt.per = 0u;
            if (ok)
            {
                constexpr uint32_t e = BPP == 4u ? 1u : BPP / 8u; // staged bytes per pixel
                const uint32_t n = 64u * perWord * e;               // the block's staged (and output) bytes
                std::vector<uint16_t> from(n);
                for (uint32_t i = 0; i < 64u * perWord; ++i)
                    for (uint32_t b = 0; b < e; ++b)
                        from[i * e + b] = static_cast<uint16_t>(((gt.at[i] >> 8) * gt.bw + (gt.at[i] & 0xFFu)) * e + b);
                for (uint32_t o = 0; o < n / 16u; ++o)
                {
                    uint32_t done = 0u; // the output bytes of the group placed so far (bit per byte)
                    while (done != 0xFFFFu)
                    {
                        const uint32_t src = from[o * 16u + static_cast<uint32_t>(std::countr_one(done))] / 16u;
                        typename Gather::Shuf sh{};
                        sh.out = static_cast<uint8_t>(o);
                        sh.src = static_cast<uint8_t>(src);
                        for (uint32_t i = 0; i < 16u; ++i)
                        {
                            const uint32_t f = from[o * 16u + i];
                            sh.ctl[i] = f / 16u == src ? static_cast<uint8_t>(f & 15u) : 0x80u;
                            if (f / 16u == src)
                                done |= 1u << i;
                        }
                        gt.plan.push_back(sh);
                    }
                }
                gt.per = static_cast<uint32_t>(gt.plan.size()) / (n / 16u);
                for (uint32_t i = 0; i < gt.plan.size(); ++i)
                    if (gt.plan[i].out != i / gt.per)
                        gt.per = 0u;
            }
            return gt;
        }
        template <uint32_t BPP>
        static uint32_t pixelValue(const uint8_t *data, uint64_t bit)
        {
            if constexpr (BPP == 32u)
            {
                uint32_t v;
                std::memcpy(&v, data + (bit >> 3), 4);
                return v;
            }
            else if constexpr (BPP == 16u)
            {
                uint16_t h16;
                std::memcpy(&h16, data + (bit >> 3), 2);
                return h16;
            }
            else if constexpr (BPP == 8u)
                return data[bit >> 3];
            else
                return (data[bit >> 3] >> (bit & 4u)) & 0xFu;
        }
        // Pixels (col .. col + n - 1) of transfer row `row`, one by one.
        template <uint32_t BPP>
        void pixelsOf(const Geometry &g, uint32_t row, uint32_t col, uint32_t n)
        {
            constexpr uint32_t perWord = 32u / BPP;
            constexpr uint32_t vmask = BPP == 32u ? 0xFFFFFFFFu : ((1u << BPP) - 1u);
            const uint32_t y = static_cast<uint32_t>(g.dsay + static_cast<int64_t>(row)) & 2047u;
            const uint32_t rowPage = (g.bp >> 5) + (y >> g.phs) * g.perRow;
            const uint32_t *rowTab = g.tab + ((y & g.phm) << g.pws);
            uint32_t x = static_cast<uint32_t>(g.dsax) + col;
            uint64_t bit = g.bitOf(row, col, BPP);
            uint32_t curPage = 0xFFFFFFFFu;
            Scratch *sc = nullptr;
            for (uint32_t i = 0; i < n; ++i, ++x, bit += BPP)
            {
                const uint32_t pixel = ((rowPage + (x >> g.pws)) << g.ppps) + g.blockOff + rowTab[x & g.pwm];
                const uint32_t word = (perWord == 1u ? pixel : pixel / perWord) & 0xFFFFFu;
                const uint32_t page = word >> 11, wi = word & 2047u;
                if (page != curPage)
                {
                    sc = &scratchOf(page);
                    curPage = page;
                }
                sc->blocks |= 1u << (wi >> 6);
                const uint32_t v = pixelValue<BPP>(g.c->data, bit);
                if constexpr (BPP == 32u)
                {
                    sc->val[wi] = v;
                    sc->mask[wi] = 0xFFFFFFFFu;
                }
                else
                {
                    const uint32_t sh = (pixel % perWord) * BPP;
                    const uint32_t m = vmask << sh;
                    sc->val[wi] = (sc->val[wi] & ~m) | (v << sh);
                    sc->mask[wi] |= m;
                }
            }
        }
        // The block at GS (bx, by) on the block grid, from the chunk's pixels inside it: the rows of the chunk that cross
        // it staged row-major (with which bytes they cover, unless they cover the whole block), shuffled into the
        // block's 64 words with the gather's plan, and merged into the scratch page under the covered bits. `lo`/`hi`:
        // the chunk's columns in a transfer row (lo(row), hi(row)), `rowA`/`rowB` its rows [rowA, rowB).
        template <uint32_t BPP, typename Cols>
        void tileOf(const Geometry &g, const Gather &gt, uint32_t bx, uint32_t by, uint32_t rowA, uint32_t rowB, bool inner, Cols &&cols)
        {
            constexpr uint32_t perWord = 32u / BPP;
            constexpr uint32_t e = BPP == 4u ? 1u : BPP / 8u;
            const uint32_t bwB = gt.bw, bhB = gt.bh, rowBytes = bwB * e;
            const uint32_t gx0 = static_cast<uint32_t>(g.dsax), gy0 = static_cast<uint32_t>(g.dsay);
            // The rows crossing the block and each one's columns inside it (block coordinates).
            const uint32_t yA = std::max(by, gy0 + rowA) - by, yB = std::min(by + bhB, gy0 + rowB) - by;
            uint8_t xa[16], xb[16];
            uint32_t covered = 0;
            if (inner)
            {
                // (every row of the block whole in the chunk)
                std::memset(xa, 0, sizeof xa);
                std::memset(xb, static_cast<int>(bwB), sizeof xb);
                covered = bwB * bhB;
            }
            for (uint32_t yy = yA; !inner && yy < yB; ++yy)
            {
                uint32_t lo, hi;
                cols(by + yy - gy0, lo, hi);
                const uint32_t a = std::max(bx, gx0 + lo), b = std::min(bx + bwB, gx0 + hi);
                xa[yy] = static_cast<uint8_t>(a < b ? a - bx : 0u);
                xb[yy] = static_cast<uint8_t>(a < b ? b - bx : 0u);
                covered += xb[yy] - xa[yy];
            }
            if (covered == 0u)
                return;
            const uint32_t pixel = g.pixelOf(bx, by);
            if (pixel % (64u * perWord) != 0u || covered < (BPP == 32u ? 48u : 32u))
            {
                // (few pixels, or a block not on a block address: pixel by pixel)
                for (uint32_t yy = yA; yy < yB; ++yy)
                    if (xb[yy] > xa[yy])
                        pixelsOf<BPP>(g, by + yy - gy0, bx + xa[yy] - gx0, xb[yy] - xa[yy]);
                return;
            }
            const bool full = covered == bwB * bhB;
            alignas(32) uint8_t st[512 + 32];
            alignas(32) uint8_t cv[512 + 32];
            const uint32_t n = rowBytes * bhB;
            if (!full)
                std::memset(cv, 0, n);
            const uint8_t *data = g.c->data;
            const uint32_t size = g.c->size;
            // The staged block's 16-byte groups: in the chunk's own rows for a whole block of 8 bits or more (nothing to
            // stage), else in st.
            const uint8_t *rowAt[16]; // (direct: each row's first byte in the chunk)
            constexpr uint32_t groupsPerRow = BPP == 8u ? 1u : 2u;
            const bool direct = full && BPP != 4u;
            for (uint32_t yy = yA; direct && yy < yB; ++yy)
                rowAt[yy] = data + (g.bitOf(by + yy - gy0, bx - gx0, BPP) >> 3);
            for (uint32_t yy = yA; !direct && yy < yB; ++yy)
            {
                const uint32_t a = xa[yy], cnt = xb[yy] - a;
                if (cnt == 0u)
                    continue;
                const uint64_t bit = g.bitOf(by + yy - gy0, bx + a - gx0, BPP);
                uint8_t *d = st + yy * rowBytes + a * e;
                if constexpr (BPP == 4u)
                {
                    if ((bit & 7u) == 0u && (bit >> 3) + 16u <= size)
                    {
                        // 32 pixels from 16 bytes, low nibble first (the bytes past the row are not covered, or
                        // staged over by the next row).
                        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + (bit >> 3)));
                        const __m128i m = _mm_set1_epi8(0x0F);
                        const __m128i l = _mm_and_si128(v, m), h = _mm_and_si128(_mm_srli_epi16(v, 4), m);
                        _mm_storeu_si128(reinterpret_cast<__m128i *>(d), _mm_unpacklo_epi8(l, h));
                        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + 16), _mm_unpackhi_epi8(l, h));
                    }
                    else
                        for (uint32_t i = 0; i < cnt; ++i)
                            d[i] = static_cast<uint8_t>(pixelValue<4u>(data, bit + 4u * i));
                    if (!full)
                        std::memset(cv + yy * rowBytes + a, 0x0F, cnt);
                }
                else
                {
                    const uint8_t *src = data + (bit >> 3);
                    if (cnt == bwB && rowBytes == 32u)
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
                    else if (cnt == bwB && rowBytes == 16u)
                        _mm_storeu_si128(reinterpret_cast<__m128i *>(d), _mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
                    else
                        std::memcpy(d, src, static_cast<size_t>(cnt) * e);
                    if (!full)
                        std::memset(cv + yy * rowBytes + a * e, 0xFF, static_cast<size_t>(cnt) * e);
                }
            }
            const uint32_t word0 = (pixel / perWord) & 0xFFFFFu;
            const uint32_t wi0 = word0 & 2047u;
            Scratch &sc = scratchOf(word0 >> 11);
            // The shuffles: staged bytes -> the words' bytes (and the covered bits the same way). A whole block of 8 bits
            // or more goes straight into the scratch page.
            alignas(32) uint8_t vo[512];
            alignas(32) uint8_t mo[512];
            uint8_t *const vdst = full && BPP != 4u ? reinterpret_cast<uint8_t *>(sc.val + wi0) : vo;
            auto shuffles = [&](auto perC, auto groupAt)
            {
                const typename Gather::Shuf *sh = gt.plan.data(), *end = sh + gt.plan.size();
                while (sh != end)
                {
                    const uint32_t o = sh->out;
                    const uint32_t k = decltype(perC)::value != 0 ? decltype(perC)::value : 16u;
                    __m128i acc = _mm_setzero_si128(), accm = _mm_setzero_si128();
                    for (uint32_t j = 0; j < k && sh != end && sh->out == o; ++j, ++sh)
                    {
                        const __m128i c = _mm_load_si128(reinterpret_cast<const __m128i *>(sh->ctl));
                        acc = _mm_or_si128(acc, _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(groupAt(sh->src))), c));
                        if (!full)
                            accm = _mm_or_si128(accm, _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i *>(cv + sh->src * 16u)), c));
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(vdst + o * 16u), acc);
                    if (!full)
                        _mm_store_si128(reinterpret_cast<__m128i *>(mo + o * 16u), accm);
                }
            };
            auto run = [&](auto groupAt)
            {
                if (gt.per == 2u)
                    shuffles(std::integral_constant<uint32_t, 2u>{}, groupAt);
                else if (gt.per == 4u)
                    shuffles(std::integral_constant<uint32_t, 4u>{}, groupAt);
                else
                    shuffles(std::integral_constant<uint32_t, 0u>{}, groupAt);
            };
            if (direct)
                run([&](uint32_t i) { return rowAt[i / groupsPerRow] + (i % groupsPerRow) * 16u; });
            else
                run([&](uint32_t i) -> const uint8_t * { return st + i * 16u; });
            alignas(32) uint32_t V[64];
            const uint32_t *M = reinterpret_cast<const uint32_t *>(mo);
            if constexpr (BPP == 4u)
            {
                // Pairs of pixels into bytes (low nibble first; the bytes not staged hold anything, so 4 bits of each).
                uint32_t *const pdst = full ? sc.val + wi0 : V;
                const __m128i k = _mm_set1_epi16(0x1001), lo4 = _mm_set1_epi8(0x0F);
                for (uint32_t i = 0; i < 16u; ++i)
                {
                    const __m128i a0 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(vo + i * 32u)), lo4);
                    const __m128i a1 = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(vo + i * 32u + 16u)), lo4);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(pdst) + i, _mm_packus_epi16(_mm_maddubs_epi16(a0, k), _mm_maddubs_epi16(a1, k)));
                    if (!full)
                    {
                        const __m128i b0 = _mm_load_si128(reinterpret_cast<const __m128i *>(mo + i * 32u));
                        const __m128i b1 = _mm_load_si128(reinterpret_cast<const __m128i *>(mo + i * 32u + 16u));
                        _mm_store_si128(reinterpret_cast<__m128i *>(mo) + i, _mm_packus_epi16(_mm_maddubs_epi16(b0, k), _mm_maddubs_epi16(b1, k)));
                    }
                }
            }
            else if (!full)
                std::memcpy(V, vo, 256);
            if (full)
                sc.full |= 1u << (wi0 >> 6); // (its masks are not written: finish takes a whole block as one full run)
            else
                for (uint32_t i = 0; i < 8u; ++i)
                {
                    __m256i *pv = reinterpret_cast<__m256i *>(sc.val + wi0) + i, *pm = reinterpret_cast<__m256i *>(sc.mask + wi0) + i;
                    const __m256i m = _mm256_load_si256(reinterpret_cast<const __m256i *>(M) + i);
                    const __m256i v = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(V) + i), m);
                    _mm256_storeu_si256(pv, _mm256_or_si256(_mm256_andnot_si256(m, _mm256_loadu_si256(pv)), v));
                    _mm256_storeu_si256(pm, _mm256_or_si256(_mm256_loadu_si256(pm), m));
                }
            sc.blocks |= 1u << (wi0 >> 6);
        }
        // The chunk: block by block over the block grid where no two pixels of the transfer share a place (inside the
        // buffer's width, no wrap of the 4 MB), so the order the pixels are written in does not matter; pixel by pixel
        // in the transfer's order elsewhere.
        template <uint32_t BPP>
        void rowsOf(const Locator &loc, const uint32_t *swz, uint32_t bp, uint32_t bw, int32_t dsax, int32_t dsay, uint32_t w,
                    uint32_t h, const Chunk &c)
        {
            Geometry g{};
            g.pws = loc.pws;
            g.phs = loc.phs;
            g.ppps = loc.pws + loc.phs;
            g.pwm = (1u << loc.pws) - 1u;
            g.phm = (1u << loc.phs) - 1u;
            g.perRow = (bw << 6) >> loc.pws;
            g.blockOff = (bp & 31u) << (g.ppps - 5u);
            g.bp = bp;
            g.bw = bw;
            g.dsax = dsax;
            g.dsay = dsay;
            g.w = w;
            g.start = c.start;
            g.tab = swz + loc.tbase;
            g.c = &c;
            const uint64_t end = c.start + c.pixels;
            const uint32_t row0 = static_cast<uint32_t>(c.start / w), col0 = static_cast<uint32_t>(c.start % w);
            const uint32_t rowEnd = static_cast<uint32_t>(end / w), colEnd = static_cast<uint32_t>(end % w);
            const bool whole = static_cast<uint64_t>(dsax) + w <= static_cast<uint64_t>(bw) * 64u && static_cast<uint64_t>(dsay) + h <= 2048u &&
                               (static_cast<uint64_t>(bp) * 256u + static_cast<uint64_t>(bw) * 64u * (static_cast<uint64_t>(dsay) + h) * BPP / 8u) <= (4u << 20);
            const Gather *gt = whole ? &gatherOf<BPP>(g, loc.tbase) : nullptr;
            if (gt && gt->bw != 0u)
            {
                const uint32_t rowB = colEnd != 0u ? rowEnd + 1u : rowEnd; // the rows [row0, rowB) hold pixels of the chunk
                auto cols = [&](uint32_t row, uint32_t &lo, uint32_t &hi)
                {
                    lo = row == row0 ? col0 : 0u;
                    hi = row == rowEnd ? colEnd : w;
                };
                const uint32_t gyA = static_cast<uint32_t>(dsay) + row0, gyB = static_cast<uint32_t>(dsay) + rowB;
                const uint32_t gxA = static_cast<uint32_t>(dsax), gxB = static_cast<uint32_t>(dsax) + w;
                // The rows whole in the chunk: [fullA, rowEnd) in GS rows [gfA, gfB).
                const uint32_t gfA = static_cast<uint32_t>(dsay) + row0 + (col0 != 0u ? 1u : 0u), gfB = static_cast<uint32_t>(dsay) + rowEnd;
                for (uint32_t by = gyA - gyA % gt->bh; by < gyB; by += gt->bh)
                {
                    const bool rowsWhole = by >= gfA && by + gt->bh <= gfB;
                    for (uint32_t bx = gxA - gxA % gt->bw; bx < gxB; bx += gt->bw)
                        tileOf<BPP>(g, *gt, bx, by, row0, rowB, rowsWhole && bx >= gxA && bx + gt->bw <= gxB, cols);
                }
                return;
            }
            if (row0 == rowEnd)
            {
                pixelsOf<BPP>(g, row0, col0, colEnd - col0);
                return;
            }
            uint32_t row = row0;
            if (col0 != 0u)
            {
                pixelsOf<BPP>(g, row, col0, w - col0);
                ++row;
            }
            for (; row < rowEnd; ++row)
                pixelsOf<BPP>(g, row, 0u, w);
            if (colEnd != 0u)
                pixelsOf<BPP>(g, rowEnd, 0u, colEnd);
        }
        void finish(std::vector<uint32_t> &out)
        {
            std::vector<uint32_t> order(touched);
            std::sort(order.begin(), order.end());
            for (const uint32_t page : order)
            {
                Scratch &sc = *pool[static_cast<size_t>(pageIndex[page])];
                out[page >> 5] |= 1u << (page & 31u);
                // The runs: consecutive written words, over the noted blocks in order.
                runs.clear();
                bool fills = sc.blocks == 0xFFFFFFFFu;
                for (uint32_t blocks = sc.blocks; blocks != 0u; blocks &= blocks - 1u)
                {
                    const uint32_t b = static_cast<uint32_t>(std::countr_zero(blocks));
                    if ((sc.full >> b) & 1u)
                    {
                        if (!runs.empty() && runs.back().full && runs.back().word + runs.back().n == b * 64u)
                            runs.back().n += 64u;
                        else
                            runs.push_back({b * 64u, 64u, true});
                        continue;
                    }
                    // The block's written words (mask not 0) and wholly written words (mask all ones) as bits, then
                    // the runs of written words (one run with the last one when it ends right before, unless that one
                    // is full and this one not).
                    uint64_t written = 0u, whole = 0u;
                    for (uint32_t i = 0; i < 8u; ++i)
                    {
                        const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sc.mask + b * 64u) + i);
                        const uint32_t zero = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(m, _mm256_setzero_si256()))));
                        const uint32_t ones = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(m, _mm256_set1_epi32(-1)))));
                        written |= static_cast<uint64_t>(~zero & 0xFFu) << (i * 8u);
                        whole |= static_cast<uint64_t>(ones) << (i * 8u);
                    }
                    fills = fills && whole == ~0ull;
                    for (uint64_t rest = written; rest != 0u;)
                    {
                        const uint32_t at = static_cast<uint32_t>(std::countr_zero(rest));
                        const uint32_t len = static_cast<uint32_t>(std::countr_one(rest >> at));
                        const uint64_t bits = (len == 64u ? ~0ull : ((1ull << len) - 1u)) << at;
                        const bool full = (whole & bits) == bits;
                        const uint32_t wi = b * 64u + at;
                        // (not onto a full run: a whole block's run has no masks kept)
                        if (!runs.empty() && runs.back().word + runs.back().n == wi && (full || !runs.back().full))
                        {
                            runs.back().n += len;
                            runs.back().full = runs.back().full && full;
                        }
                        else
                            runs.push_back({wi, len, full});
                        rest &= ~bits;
                    }
                }
                size_t at = out.size(), need = 0;
                for (const Run &r : runs)
                    need += 2u + (r.full ? r.n : 2u * r.n);
                out.resize(at + need);
                uint32_t *o = out.data() + at;
                for (const Run &r : runs)
                {
                    *o++ = ((page << 11) + r.word) | (r.full ? kRunFull : 0u);
                    *o++ = r.n;
                    if (r.full)
                    {
                        std::memcpy(o, sc.val + r.word, static_cast<size_t>(r.n) * 4u);
                        o += r.n;
                    }
                    else
                    {
                        for (uint32_t k = 0; k < r.n; ++k)
                            o[k] = sc.val[r.word + k] & sc.mask[r.word + k];
                        std::memcpy(o + r.n, sc.mask + r.word, static_cast<size_t>(r.n) * 4u);
                        o += 2u * r.n;
                    }
                }
                if (fills)
                    out[16u + (page >> 5)] |= 1u << (page & 31u);
                for (uint32_t blocks = sc.blocks; blocks != 0u; blocks &= blocks - 1u)
                    std::memset(sc.mask + static_cast<uint32_t>(std::countr_zero(blocks)) * 64u, 0, 256u);
                pageIndex[page] = -1;
            }
            touched.clear();
        }
    };
}
