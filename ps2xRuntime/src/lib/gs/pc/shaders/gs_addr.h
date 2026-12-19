// [legendia] GS VRAM addressing on the GPU (GSMem::PixelStorageTraits::Address): where pixel (x, y) of a buffer in
// format psm lives in the 4 MB VRAM, as a bit address and a width in bits. Page-local addresses come from GSMem's
// tables (buffer swz[], offsets as in gs/pc/core/gpu_resources.cpp createGpuResources). The including shader declares
// `vram[]` (the page pool as 32-bit words), `pt[]` (the page table) and `swz[]`; define GS_VRAM_WRITE before including
// for gsWrite.
// [legendia] The VRAM's 512 pages of 8 KB live in a pool of physical pages (gs/pc/, "page pool"): pt[]
// maps a logical page to its physical page; a word index into the GS's 4 MB becomes one into the pool.
// ptBase: the first entry of the table version to use (pc_vram.comp mode 7 binds every version and reads each CLUT
// load through the version current when it was queued; elsewhere the bound version, 0).
uint ptBase = 0u;
#ifndef WAR_READ_HOOK
#define WAR_READ_HOOK(slot)
#endif
#ifndef WAR_WRITE_HOOK
#define WAR_WRITE_HOOK(slot)
#endif
uint vramIndex(uint wi)
{
    return (pt[ptBase + ((wi >> 11) & 511u)] << 11) | (wi & 2047u);
}

void gsLocate(uint psm, uint bp, uint bw, uint x, uint y, out uint bitAddr, out uint vbits)
{
    // Page width and height are powers of two (64 or 128, 32 to 128): shifts and masks instead of divisions (a GPU
    // divides integers in tens of instructions; this runs per texel).
    uint pws = 6u, phs = 5u, bits = 32u, bitoff = 0u, tbase = 0u;
    vbits = 32u;
    if (psm == 0x01u) { vbits = 24u; }                                                       // CT24
    else if (psm == 0x02u) { phs = 6u; bits = 16u; vbits = 16u; tbase = 4096u; }            // CT16
    else if (psm == 0x0Au) { phs = 6u; bits = 16u; vbits = 16u; tbase = 8192u; }            // CT16S
    else if (psm == 0x13u) { pws = 7u; phs = 6u; bits = 8u; vbits = 8u; tbase = 20480u; }   // T8
    else if (psm == 0x14u) { pws = 7u; phs = 7u; bits = 4u; vbits = 4u; tbase = 28672u; }   // T4
    else if (psm == 0x1Bu) { bitoff = 24u; vbits = 8u; }                                    // T8H
    else if (psm == 0x24u) { bitoff = 24u; vbits = 4u; }                                    // T4HL
    else if (psm == 0x2Cu) { bitoff = 28u; vbits = 4u; }                                    // T4HH
    else if (psm == 0x30u || psm == 0x31u) { tbase = 2048u; vbits = psm == 0x31u ? 24u : 32u; } // Z32, Z24
    else if (psm == 0x32u) { phs = 6u; bits = 16u; vbits = 16u; tbase = 12288u; }           // Z16
    else if (psm == 0x3Au) { phs = 6u; bits = 16u; vbits = 16u; tbase = 16384u; }           // Z16S
    bw = max(bw, 1u);
    uint ppps = pws + phs; // pixels per page = 2^ppps
    uint page = (bp >> 5) + (y >> phs) * ((bw << 6) >> pws) + (x >> pws);
    uint pixel = (page << ppps) + ((bp & 31u) << (ppps - 5u)) + swz[tbase + ((y & ((1u << phs) - 1u)) << pws) + (x & ((1u << pws) - 1u))];
    bitAddr = (pixel * bits + bitoff) & 0x1FFFFFFu; // 4 MB = 2^25 bits
}

uint gsRead(uint bitAddr, uint vbits)
{
    uint wiR = vramIndex(bitAddr >> 5);
    WAR_READ_HOOK(wiR >> 11);
    uint word = vram[wiR];
    if (vbits == 32u)
        return word;
    return (word >> (bitAddr & 31u)) & ((1u << vbits) - 1u);
}

uint gsReadPixel(uint psm, uint bp, uint bw, uint x, uint y)
{
    uint a, b;
    gsLocate(psm, bp, bw, x, y, a, b);
    return gsRead(a, b);
}

#ifdef GS_VRAM_WRITE
// Pixels narrower than a word share it with others written by other invocations: clear and set their own bits
// atomically (the bit ranges are disjoint, so the two atomics of different invocations commute).
void gsWrite(uint bitAddr, uint vbits, uint v)
{
    uint wi = vramIndex(bitAddr >> 5);
    WAR_WRITE_HOOK(wi >> 11);
    if (vbits == 32u)
    {
        vram[wi] = v;
        return;
    }
    uint sh = bitAddr & 31u;
    uint m = ((1u << vbits) - 1u) << sh;
    atomicAnd(vram[wi], ~m);
    atomicOr(vram[wi], (v << sh) & m);
}

void gsWritePixel(uint psm, uint bp, uint bw, uint x, uint y, uint v)
{
    uint a, b;
    gsLocate(psm, bp, bw, x, y, a, b);
    gsWrite(a, b, v);
}
#endif
