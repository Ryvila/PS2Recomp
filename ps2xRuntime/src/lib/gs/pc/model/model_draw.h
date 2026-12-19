// [legendia] The GPU model path (journal/vu1.md "The model blocks carry their own GS state"): what a model block is on
// its way from the VU1 side to the renderer.
//
// A block of the game's model program (model_program_ref.h) becomes a command of its own in the GS stream instead of
// the GIF packet VU1 kicks: the block's mesh (its vertices in model space, kept on the GPU by a slot number), its
// instance rows (matrices, bones, constants, lights), and the packet's own sections in their order: the register
// writes as GIF bytes, and each primitive section as a draw of the mesh with one of the program's passes. The
// renderer's vertex shader (pc_model.vert) does what the model program did.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace ps2x::model
{
constexpr uint32_t kMaxVerts = 24u;                         // (the block has room for 24: 0x15D + 6 n <= 0x1ED)
constexpr uint32_t kVertexWords = 24u;                      // six qwords a vertex
constexpr uint32_t kSlotWords = kMaxVerts * kVertexWords;   // a mesh slot in the GPU pool
constexpr uint32_t kMeshSlots = 16384u;                     // 37.7 MB of pool
constexpr uint32_t kSlotIdleVblanks = 8u;                   // a slot is given a new mesh only after this long unused

// The instance rows (vec4 each), in the order the shader reads them.
enum Row : uint32_t
{
    kRowBlock = 0u,   // the block's qwords 0x1ED..0x1FA (14 rows)
    kRowColMax = 14u, // vf20
    kRowLimit = 15u,  // vf22
    kRowC23 = 16u,    // vf23
    kRowC18 = 17u,
    kRowC16 = 18u,
    kRowC15 = 19u,
    kRowLight = 20u,  // VU memory 1014..1020 (7 rows)
    kRowConst = 27u,  // the colour of a pass of positions alone: the RGBAQ the packet wrote before it (bytes as integers)
    kRowsPlain = 28u,
    kRowBone = 28u,   // the block's qwords 0..0x37 (56 rows)
    kRowsSkinned = 28u + 56u,
};

enum Pass : uint8_t
{
    kPassBase = 0, // ST from the vertex, the computed colour
    kPassLight = 1, // coordinates from the normal, the block's constant colour
    kPassFifth = 2, // (the full variants) coordinates from the screen position and the normal, the constant colour
    kPassXyz = 3,   // (the full variants) positions alone, untextured, in the colour the packet's register writes set
    kPassScreen = 4 // (the full variants, header bit 4: the program's part at 0x1AD0) texel coordinates from the screen
                    // position and the light pass's pair, in the colour the packet's register writes set
};
// A pass in an instance's bits (pc_model.comp): bits 8-9, and bit 30 for the passes from 4 on (bit 10 is taken).
inline uint32_t passBits(uint32_t pass) { return ((pass & 3u) << 8) | ((pass & 4u) << 28); }

// Variants as model_program_ref.h's RefVariant.
enum Variant : uint8_t
{
    kUnlit = 0,
    kSkinnedLight = 1,
    kLight = 2,
    kSkinnedLit = 3,
    kLit = 4,
    kFull = 5,
    kFullSkinned = 6,
};

struct BlockHdr
{
    uint32_t slot;    // the mesh's slot (set when the command is sent)
    uint8_t n;        // vertices
    uint8_t variant;
    uint8_t define;   // the mesh's words follow at meshAt (the slot's first use, or a new mesh in it)
    uint8_t sections;
    uint16_t rows;
    uint16_t meshAt;  // bytes from the command's start
    uint16_t vi1;     // the setup's ADC word (the full variants' back faces take it)
    uint8_t flags;    // kHdrLit, kHdrBackFaces (the full variants)
    uint8_t pad;
    uint32_t bytes;   // the command without the mesh
};
static_assert(sizeof(BlockHdr) == 20);

constexpr uint8_t kHdrLit = 1u;       // the full variants: the colour through the lights (flags & 1)
constexpr uint8_t kHdrBackFaces = 2u; // the full variants: a strip triangle facing away takes vi1 as its ADC word

constexpr uint32_t kSectionState = 0u; // (kind << 24) | qwords, then the GIF bytes
constexpr uint32_t kSectionDraw = 1u;  // (kind << 24) | pass, then the primitive tag's low 64 bits

constexpr uint32_t kMaxCommandBytes = sizeof(BlockHdr) + kRowsSkinned * 16u + 0x130u * 16u + 128u + kSlotWords * 4u;

// A word as the VU reads a float (model_program_ref.h detail::f).
inline uint32_t vuFloatWord(uint32_t w)
{
    if ((w & 0x7F800000u) == 0x7F800000u)
        return (w & 0x80000000u) | 0x7F7FFFFFu;
    if ((w & 0x7F800000u) == 0u)
        return w & 0x80000000u;
    return w;
}
inline float vuFloat(uint32_t w)
{
    w = vuFloatWord(w);
    float v;
    std::memcpy(&v, &w, 4);
    return v;
}

// A block's mesh as the command carries it: the vertices' words, the floats as the VU reads them.
inline void meshWords(const uint32_t (*in)[4], uint32_t n, uint32_t *m)
{
    for (uint32_t k = 0; k < n; ++k)
    {
        const uint32_t *v = in[0x15Du + 6u * k];
        uint32_t *o = m + k * kVertexWords;
        std::memcpy(o, v, kVertexWords * 4u);
        for (int c : {0, 1, 2, 4, 5, 6, 12, 13, 16, 17, 18, 19})
            o[c] = vuFloatWord(o[c]);
    }
}

// The block's variant has bones (as buildCommand chooses it): it reads each vertex's weights and indices.
inline bool blockSkinned(const uint32_t (*in)[4])
{
    const uint32_t flags = in[0x1F1][1] & 0xFFFFu, h3 = in[0x1F1][0] & 0xFFFFu;
    if (flags & 2u)
        return false;
    if (flags & (4u | 8u))
        return true;
    if (flags & (0x10u | 0x20u))
        return false;
    return (h3 & 1u) != 0u;
}

// The command for the block `in` as it is when the model program starts (mem: the whole VU1 data memory, top: the
// block's first qword in it; vf, vi: the registers the setup programs left). Returns the command's size with the mesh
// at the end, or 0: a block this path does not draw (the caller lets VU1's packet through as before).
// handled: a bit per Variant the caller wants drawn this way. meshKnownN: the caller has the mesh's words already when
// the block has this many vertices (they are then not written after the command; the size returned counts them still).
inline uint32_t buildCommand(const uint32_t (*in)[4], const uint32_t (*mem)[4], uint32_t top, const float (*vf)[4], const int32_t *vi,
                             uint32_t handled, uint8_t *out, uint32_t meshKnownN = 0u)
{
    const uint32_t flags = in[0x1F1][1] & 0xFFFFu, h3 = in[0x1F1][0] & 0xFFFFu;
    const uint32_t n = in[0x15C][0] & 0xFFFFu;
    if (n < 3u || n > kMaxVerts)
        return 0u;
    // (the program tests the flags in this order: 2, 4, 8, 0x10, 0x20)
    const uint8_t variant = (flags & 2u) ? kUnlit : (flags & 4u) ? kSkinnedLit : (flags & 8u) ? kSkinnedLight : (flags & 0x10u) ? kLit
                          : (flags & 0x20u) ? kLight : (h3 & 1u) ? kFullSkinned : kFull;
    if (((handled >> variant) & 1u) == 0u)
        return 0u;
    const bool skinned = variant == kSkinnedLit || variant == kSkinnedLight || variant == kFullSkinned;
    const bool pass2 = variant == kSkinnedLight || variant == kLight;
    const uint32_t offBase = in[0x1F3][1] & 0xFFFFu, offLight = in[0x1F3][2] & 0xFFFFu, offX = in[0x1F3][0] & 0xFFFFu;
    // The full variants' passes (model_program_ref.h modelProgramRefFull): header words 5 and 6 choose the packets.
    // With header bit 4 (h3 & 4) the first packet is the pass at 0x1AD0: two registers a vertex (UV, XYZ2).
    const bool full = variant == kFull || variant == kFullSkinned;
    const uint32_t h5 = in[0x1F1][2] & 0xFFFFu, h6 = in[0x1F1][3] & 0xFFFFu;
    const bool fullOne = full && (h6 & 2u) != 0u; // one packet at the first offset, no back faces
    const bool screen = full && (h3 & 4u) != 0u;
    // (the one packet is made before that pass; the fifth pair is overwritten by it. PS2X_PC_MODEL_NO_SCREEN=1,
    // debug: such a block is VU1's, as before 2026-12-19)
    static const bool s_noScreen = std::getenv("PS2X_PC_MODEL_NO_SCREEN") != nullptr;
    if (screen && (fullOne || h5 == 2u || s_noScreen))
        return 0u;

    BlockHdr h{};
    h.n = static_cast<uint8_t>(n);
    h.variant = variant;
    h.rows = static_cast<uint16_t>(skinned ? kRowsSkinned : kRowsPlain);
    h.vi1 = static_cast<uint16_t>(vi[1] & 0xFFFF);
    h.flags = static_cast<uint8_t>(full ? (((flags & 1u) ? kHdrLit : 0u) | (((h3 & 2u) && !fullOne) ? kHdrBackFaces : 0u)) : 0u);
    uint32_t at = sizeof(BlockHdr);
    auto rowFloat = [&](const uint32_t *q) {
        uint32_t w[4] = {vuFloatWord(q[0]), vuFloatWord(q[1]), vuFloatWord(q[2]), vuFloatWord(q[3])};
        std::memcpy(out + at, w, 16);
        at += 16u;
    };
    auto rowRaw = [&](const void *q) {
        std::memcpy(out + at, q, 16);
        at += 16u;
    };
    for (uint32_t i = 0x1EDu; i <= 0x1FAu; ++i)
    {
        if (i == 0x1EEu || i == 0x1F1u || i == 0x1F3u) // integers: the light pass's colour, the header, the offsets
            rowRaw(in[i]);
        else
            rowFloat(in[i]);
    }
    for (int r : {20, 22, 23, 18, 16, 15})
        rowFloat(reinterpret_cast<const uint32_t *>(vf[r]));
    for (uint32_t i = 1014u; i <= 1020u; ++i)
        rowFloat(mem[i]);
    const uint32_t constAt = at; // (kRowConst, filled in below)
    {
        const uint32_t zero[4] = {0u, 0u, 0u, 0u};
        rowRaw(zero);
    }
    bool rgbaqSeen = false;
    if (skinned)
        for (uint32_t i = 0; i < 56u; ++i)
            rowFloat(mem[(top + i) & 0x3FFu]);

    // The packet: the block from 0x38 with the patch list applied, walked tag by tag. The list is not written into a
    // copy of the packet (4.7 KB a block, of which the walk reads the list's few qwords): patched[] says which of the
    // list's qwords stands at a place of it (the last one written there; 0: none).
    uint8_t patched[0x124];
    std::memset(patched, 0, sizeof(patched));
    auto pkt = [&](uint32_t i) { const uint32_t p = patched[i - 0x38u]; return p ? in[0x11Fu + p] : in[i]; };
    for (uint32_t i = 0x120u; i < 0x200u; ++i)
    {
        const uint32_t idx = in[i][3] & 0xFFFFu;
        if (idx == 0x7FFFu)
            break;
        // (A patch outside the packet would change what the program itself reads, and a list without its end mark
        // runs on past the block: neither is a block this path builds.)
        if (idx < 0x38u || idx >= 0x15Cu || i == 0x1FFu)
            return 0u;
        patched[idx - 0x38u] = static_cast<uint8_t>(i - 0x11Fu); // (at most 0xE0)
    }
    uint32_t sections = 0u, draws = 0u;
    uint32_t stateAt = 0u, stateQ = 0u; // the state section being collected: its header's place, its qwords
    auto endState = [&]() {
        if (stateQ != 0u)
        {
            const uint32_t w = (kSectionState << 24) | stateQ;
            std::memcpy(out + stateAt, &w, 4);
            ++sections;
            stateQ = 0u;
        }
    };
    for (uint32_t i = 0x38u;;)
    {
        if (i >= 0x15Cu)
            return 0u;
        const uint32_t *t = pkt(i);
        const uint64_t lo = t[0] | (static_cast<uint64_t>(t[1]) << 32), hi = t[2] | (static_cast<uint64_t>(t[3]) << 32);
        const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu), flg = static_cast<uint32_t>((lo >> 58) & 3u);
        const uint32_t nreg = static_cast<uint32_t>((lo >> 60) & 15u);
        const bool eop = ((lo >> 15) & 1u) != 0u;
        if (flg == 0u && nreg == 1u && (hi & 15u) == 0xEu)
        {
            // register writes (A+D): as they are
            if (i + 1u + nloop > 0x15Cu)
                return 0u;
            if (stateQ == 0u)
            {
                stateAt = at;
                at += 4u;
            }
            std::memcpy(out + at, t, 16);
            at += 16u;
            for (uint32_t k = 0; k < nloop; ++k)
            {
                const uint32_t *q = pkt(i + 1u + k);
                std::memcpy(out + at, q, 16);
                at += 16u;
                if ((q[2] & 0xFFu) == 0x01u) // RGBAQ
                {
                    const uint32_t c = q[0];
                    const uint32_t row[4] = {c & 0xFFu, (c >> 8) & 0xFFu, (c >> 16) & 0xFFu, c >> 24};
                    std::memcpy(out + constAt, row, 16);
                    rgbaqSeen = true;
                }
            }
            stateQ += 1u + nloop;
            i += 1u + nloop;
        }
        else if (flg == 0u && nreg == 3u && (hi & 0xFFFu) == 0x512u && nloop == n && ((lo >> 46) & 1u) != 0u)
        {
            // ST, RGBAQ, XYZ2 for each vertex under a primitive tag: one of the program's passes, a triangle strip
            // with S/T/Q
            const uint32_t prim = static_cast<uint32_t>((lo >> 47) & 0x7FFu);
            if ((prim & 7u) != 4u || (prim & 0x100u) != 0u)
                return 0u;
            uint8_t pass;
            if (full)
            {
                if (!screen && i + 1u == offX && (fullOne || h6 != 0u))
                    pass = kPassBase;
                else if (!fullOne && i + 1u == offBase)
                    pass = kPassBase;
                else if (!fullOne && i + 1u == offLight && (h5 == 1u || h5 == 2u))
                    pass = h5 == 1u ? kPassLight : kPassFifth;
                else
                    return 0u;
            }
            else if (i + 1u == offBase)
                pass = kPassBase;
            else if (pass2 && i + 1u == offLight)
                pass = kPassLight;
            else
                return 0u;
            if (i + 1u + 3u * n > 0x15Cu)
                return 0u;
            endState();
            const uint32_t w = (kSectionDraw << 24) | pass;
            std::memcpy(out + at, &w, 4);
            std::memcpy(out + at + 4u, &lo, 8);
            at += 12u;
            ++sections;
            ++draws;
            i += 1u + 3u * n;
        }
        else if (flg == 0u && nreg == 2u && (hi & 0xFFu) == 0x53u && nloop == n && ((lo >> 46) & 1u) != 0u && screen && i + 1u == offX && rgbaqSeen)
        {
            // UV, XYZ2 (header bit 4, the pass at 0x1AD0): textured by texel coordinates, in the colour the packet's
            // own RGBAQ write left in the register.
            const uint32_t prim = static_cast<uint32_t>((lo >> 47) & 0x7FFu);
            if ((prim & 7u) != 4u || (prim & 0x110u) != 0x110u || draws != 0u || i + 1u + 2u * n > 0x15Cu)
                return 0u;
            endState();
            const uint32_t w = (kSectionDraw << 24) | kPassScreen;
            std::memcpy(out + at, &w, 4);
            std::memcpy(out + at + 4u, &lo, 8);
            at += 12u;
            ++sections;
            ++draws;
            i += 1u + 2u * n;
        }
        else if (flg == 0u && nreg == 1u && (hi & 15u) == 0x5u && nloop == n && ((lo >> 46) & 1u) != 0u && full && !fullOne && !screen && h6 != 0u && h5 != 0u &&
                 i + 1u == offX && rgbaqSeen)
        {
            // XYZ2 alone (the full variants' first packet with h5 set): untextured, in the colour the packet's own
            // RGBAQ write left in the register. (No pass of the block before it writes vertex colours.)
            const uint32_t prim = static_cast<uint32_t>((lo >> 47) & 0x7FFu);
            if ((prim & 7u) != 4u || (prim & 0x10u) != 0u || draws != 0u || i + 1u + n > 0x15Cu)
                return 0u;
            endState();
            const uint32_t w = (kSectionDraw << 24) | kPassXyz;
            std::memcpy(out + at, &w, 4);
            std::memcpy(out + at + 4u, &lo, 8);
            at += 12u;
            ++sections;
            ++draws;
            i += 1u + n;
        }
        else
            return 0u;
        if (eop)
            break;
    }
    endState();
    if (draws == 0u || sections > 255u)
        return 0u;
    h.sections = static_cast<uint8_t>(sections);
    h.bytes = at;
    h.meshAt = static_cast<uint16_t>(at);
    std::memcpy(out, &h, sizeof(h));
    if (meshKnownN != n)
        meshWords(in, n, reinterpret_cast<uint32_t *>(out + at)); // (at is a multiple of 4)
    return at + n * kVertexWords * 4u;
}

inline uint64_t meshHash(const uint8_t *words, uint32_t bytes)
{
    uint64_t a = 0x9E3779B97F4A7C15ull ^ bytes, b = 0xC2B2AE3D27D4EB4Full;
    for (uint32_t i = 0; i + 16u <= bytes; i += 16u)
    {
        uint64_t w[2];
        std::memcpy(w, words + i, 16);
        a = (a ^ w[0]) * 0xFF51AFD7ED558CCDull;
        a ^= a >> 29;
        b = (b ^ w[1]) * 0xC4CEB9FE1A85EC53ull;
        b ^= b >> 32;
    }
    return a ^ (b * 0x9FB21C651E98DF25ull);
}

// What the CPU needs to know of a block's vertices without running the program: the range of their screen positions
// (GS units of 1/16, over every vertex, the ones outside the program's limits too) and of their alpha.
struct Extents
{
    int32_t minX, minY, maxX, maxY;
    float uvMin[2], uvMax[2]; // the base pass's texture coordinates (S/Q, T/Q); uvMin > uvMax: not known
    uint8_t aMin, aMax;
};
constexpr uint32_t kExtentsBytes = 40u; // their place in the block the frontend hands the renderer
static_assert(sizeof(Extents) <= kExtentsBytes);

// Positions as the program computes them (the order of the sums differs a little between the variants and from the
// GPU's; the range is widened by one unit, and the shader keeps its positions inside it).
inline void blockExtentsRef(const BlockHdr &h, const uint32_t *rows, const uint32_t *mesh, Extents &e)
{
    auto row = [&](uint32_t r, int c) {
        float v;
        std::memcpy(&v, rows + r * 4u + c, 4);
        return v;
    };
    const bool skinned = h.rows == kRowsSkinned;
    const float colScaleA = row(kRowBlock + 5u, 3), alphaScale = row(kRowBlock + 0u, 3), colMaxA = row(kRowColMax, 3);
    int32_t minX = 65535, minY = 65535, maxX = 0, maxY = 0;
    int aMin = 255, aMax = 0;
    // The base pass's coordinates are the mesh's plus the block's offset (times Q, which the GS divides out again).
    const float uvOff[2] = {row(kRowBlock + 3u, 0), row(kRowBlock + 3u, 1)};
    float uvMin[2] = {1e30f, 1e30f}, uvMax[2] = {-1e30f, -1e30f};
    bool uvOk = true;
    for (uint32_t k = 0; k < h.n; ++k)
    {
        const uint32_t *v = mesh + k * kVertexWords;
        for (int c = 0; c < 2; ++c)
        {
            float t;
            std::memcpy(&t, v + 12 + c, 4);
            t += uvOff[c];
            uvOk = uvOk && t > -1e6f && t < 1e6f; // (false for a NaN)
            uvMin[c] = std::min(uvMin[c], t);
            uvMax[c] = std::max(uvMax[c], t);
        }
        float pos[3];
        std::memcpy(pos, v, 12);
        float p[4];
        if (skinned)
        {
            float w[4];
            std::memcpy(w, v + 16, 16);
            const uint32_t idx[4] = {v[20] & 0xFFFFu, v[21] & 0xFFFFu, v[22] & 0xFFFFu, v[23] & 0xFFFFu};
            const int bones = idx[3] != 0x6F9u ? (idx[2] != 0x6F9u ? 4 : 2) : 3;
            for (int c = 0; c < 4; ++c)
            {
                float acc = 0.0f;
                for (int b = 0; b < bones; ++b)
                {
                    if (idx[b] + 3u >= 56u)
                        continue; // (a matrix outside the block: weight 0 in the game's data)
                    const uint32_t base = kRowBone + idx[b];
                    acc += row(base, c) * (pos[0] * w[b]) + row(base + 1u, c) * (pos[1] * w[b]) + row(base + 2u, c) * (pos[2] * w[b]) +
                           row(base + 3u, c) * w[b];
                }
                p[c] = acc;
            }
        }
        else
            for (int c = 0; c < 4; ++c)
                p[c] = row(kRowBlock + 7u, c) * pos[0] + row(kRowBlock + 8u, c) * pos[1] + row(kRowBlock + 9u, c) * pos[2] + row(kRowBlock + 10u, c);
        const float q = 1.0f / p[3];
        const float x = p[0] * q * 16.0f, y = p[1] * q * 16.0f;
        const int32_t xi = x >= 0.0f ? (x < 65535.0f ? static_cast<int32_t>(x) : 65535) : 0; // (NaN: 0)
        const int32_t yi = y >= 0.0f ? (y < 65535.0f ? static_cast<int32_t>(y) : 65535) : 0;
        // (a vertex the program may put anywhere: behind the eye or past the limits; its triangles are not drawn,
        // or it is one of the range's ends)
        minX = std::min(minX, xi);
        maxX = std::max(maxX, xi);
        minY = std::min(minY, yi);
        maxY = std::max(maxY, yi);
        float a = static_cast<float>(static_cast<int32_t>(v[11])) * colScaleA * alphaScale;
        if (a > colMaxA)
            a = colMaxA;
        const int ai = a >= 0.0f ? (a < 2147483520.0f ? (static_cast<int32_t>(a) & 255) : 255) : 0;
        aMin = std::min(aMin, ai);
        aMax = std::max(aMax, ai);
    }
    e.minX = std::max(0, minX - 1);
    e.minY = std::max(0, minY - 1);
    e.maxX = std::min(65535, maxX + 1);
    e.maxY = std::min(65535, maxY + 1);
    for (int c = 0; c < 2; ++c)
    {
        e.uvMin[c] = uvOk ? uvMin[c] : 1.0f;
        e.uvMax[c] = uvOk ? uvMax[c] : 0.0f;
    }
    e.aMin = static_cast<uint8_t>(std::max(0, aMin - 1));
    e.aMax = static_cast<uint8_t>(std::min(255, aMax + 1));
}

// What blockExtents reads of a mesh, worked out once when the mesh comes to its slot (the mesh itself is 96 bytes a
// vertex, of which a block's screen range needs 12): the positions as three rows padded with the first vertex, the
// ranges of the coordinates and the alpha over all vertices, and for the skinned variants the weights and bones.
struct MeshExtents
{
    alignas(32) float x[kMaxVerts], y[kMaxVerts], z[kMaxVerts];
    float uvMin[2], uvMax[2];
    int32_t aMin, aMax;
    alignas(32) float w[kMaxVerts][4];
    uint8_t bone[kMaxVerts][4]; // 0xFF: outside the block (weight 0 in the game's data)
    uint8_t bones[kMaxVerts];
};

inline void meshExtents(uint32_t n, const uint32_t *mesh, MeshExtents &m)
{
    for (int c = 0; c < 2; ++c)
    {
        m.uvMin[c] = 1e30f;
        m.uvMax[c] = -1e30f;
    }
    m.aMin = INT32_MAX;
    m.aMax = INT32_MIN;
    for (uint32_t k = 0; k < kMaxVerts; ++k)
    {
        const uint32_t *v = mesh + (k < n ? k : 0u) * kVertexWords;
        std::memcpy(&m.x[k], v, 4);
        std::memcpy(&m.y[k], v + 1, 4);
        std::memcpy(&m.z[k], v + 2, 4);
        if (k >= n)
            continue;
        for (int c = 0; c < 2; ++c)
        {
            float t;
            std::memcpy(&t, v + 12 + c, 4);
            m.uvMin[c] = std::min(m.uvMin[c], t);
            m.uvMax[c] = std::max(m.uvMax[c], t);
        }
        m.aMin = std::min(m.aMin, static_cast<int32_t>(v[11]));
        m.aMax = std::max(m.aMax, static_cast<int32_t>(v[11]));
        std::memcpy(m.w[k], v + 16, 16);
        const uint32_t i2 = v[22] & 0xFFFFu, i3 = v[23] & 0xFFFFu;
        m.bones[k] = static_cast<uint8_t>(i3 != 0x6F9u ? (i2 != 0x6F9u ? 4 : 2) : 3);
        for (int b = 0; b < 4; ++b)
        {
            const uint32_t i = v[20 + b] & 0xFFFFu;
            m.bone[k][b] = static_cast<uint8_t>(i + 3u >= 56u ? 0xFFu : i);
        }
    }
}

// The matrices as they stand in a block's own rows.
inline void blockMatrices(const BlockHdr &h, const uint32_t *rowWords, const float **mats)
{
    const float *rows = reinterpret_cast<const float *>(rowWords);
    if (h.rows != kRowsSkinned)
        mats[0] = rows + (kRowBlock + 7u) * 4u;
    else
        for (uint32_t b = 0; b < 8u; ++b)
            mats[b] = rows + (kRowBone + 7u * b) * 4u;
}

// blockExtentsRef's result, from those values, eight vertices at a time. (A sum with the block's offset keeps the
// order of what is added to it, so the range's ends are the ends' sums; the same for the alpha's factors.)
// False: not worked out this way (an alpha past 255), blockExtentsRef has to.
// mats: the strip's matrices (four rows first), the skinned variants' eight or the block's own.
inline bool blockExtents(const BlockHdr &h, const uint32_t *rowWords, const float *const *mats, const MeshExtents &m, Extents &e)
{
    const float *rows = reinterpret_cast<const float *>(rowWords);
    auto row = [&](uint32_t r, int c) { return rows[r * 4u + c]; };
    const uint32_t n = h.n;
    if (n == 0u)
        return false;
    const float colScaleA = row(kRowBlock + 5u, 3), alphaScale = row(kRowBlock + 0u, 3), colMaxA = row(kRowColMax, 3);
    auto alpha = [&](int32_t v)
    {
        const float a = static_cast<float>(v) * colScaleA * alphaScale;
        return a > colMaxA ? colMaxA : a;
    };
    const float a0 = alpha(m.aMin), a1 = alpha(m.aMax);
    if (!(a0 < 256.0f) || !(a1 < 256.0f))
        return false;
    const int i0 = a0 >= 0.0f ? static_cast<int>(a0) : 0, i1 = a1 >= 0.0f ? static_cast<int>(a1) : 0;
    e.aMin = static_cast<uint8_t>(std::max(0, std::min(i0, i1) - 1));
    e.aMax = static_cast<uint8_t>(std::min(255, std::max(i0, i1) + 1));
    float lo[2], hi[2];
    bool uvOk = true;
    for (int c = 0; c < 2; ++c)
    {
        lo[c] = m.uvMin[c] + row(kRowBlock + 3u, c);
        hi[c] = m.uvMax[c] + row(kRowBlock + 3u, c);
        uvOk = uvOk && lo[c] > -1e6f && hi[c] < 1e6f;
    }
    for (int c = 0; c < 2; ++c)
    {
        e.uvMin[c] = uvOk ? lo[c] : 1.0f;
        e.uvMax[c] = uvOk ? hi[c] : 0.0f;
    }
    // p.x, p.y and p.w of every vertex, then the screen position as the program's divide gives it.
    const __m256 one = _mm256_set1_ps(1.0f), sixteen = _mm256_set1_ps(16.0f), zero = _mm256_setzero_ps(), top = _mm256_set1_ps(65535.0f);
    __m256 minX = top, minY = top, maxX = zero, maxY = zero;
    auto take = [&](__m256 px, __m256 py, __m256 pw)
    {
        const __m256 q = _mm256_div_ps(one, pw);
        // (a value that is not a number becomes 0: the second operand of max)
        const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(px, q), sixteen), zero), top);
        const __m256 y = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(py, q), sixteen), zero), top);
        minX = _mm256_min_ps(minX, x);
        maxX = _mm256_max_ps(maxX, x);
        minY = _mm256_min_ps(minY, y);
        maxY = _mm256_max_ps(maxY, y);
    };
    if (h.rows == kRowsSkinned)
    {
        alignas(32) float px[kMaxVerts], py[kMaxVerts], pw[kMaxVerts];
        for (uint32_t k = 0; k < n; ++k)
        {
            __m128 acc = _mm_setzero_ps();
            for (uint32_t b = 0; b < m.bones[k]; ++b)
            {
                if (m.bone[k][b] == 0xFFu)
                    continue;
                const float *r = mats[m.bone[k][b] / 7u] + (m.bone[k][b] % 7u) * 4u;
                const float w = m.w[k][b];
                const __m128 s = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(r), _mm_set1_ps(m.x[k] * w)), _mm_mul_ps(_mm_loadu_ps(r + 4), _mm_set1_ps(m.y[k] * w))),
                                                       _mm_mul_ps(_mm_loadu_ps(r + 8), _mm_set1_ps(m.z[k] * w))),
                                            _mm_mul_ps(_mm_loadu_ps(r + 12), _mm_set1_ps(w)));
                acc = _mm_add_ps(acc, s);
            }
            alignas(16) float p[4];
            _mm_store_ps(p, acc);
            px[k] = p[0];
            py[k] = p[1];
            pw[k] = p[3];
        }
        for (uint32_t k = n; k < ((n + 7u) & ~7u); ++k)
        {
            px[k] = px[0];
            py[k] = py[0];
            pw[k] = pw[0];
        }
        for (uint32_t k = 0; k < n; k += 8u)
            take(_mm256_load_ps(px + k), _mm256_load_ps(py + k), _mm256_load_ps(pw + k));
    }
    else
    {
        __m256 col[4][4]; // [row][x, y, -, w]
        for (int r = 0; r < 4; ++r)
            for (int c : {0, 1, 3})
                col[r][c] = _mm256_set1_ps(mats[0][r * 4 + c]);
        for (uint32_t k = 0; k < n; k += 8u)
        {
            const __m256 x = _mm256_load_ps(m.x + k), y = _mm256_load_ps(m.y + k), z = _mm256_load_ps(m.z + k);
            auto at = [&](int c)
            { return _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(col[0][c], x), _mm256_mul_ps(col[1][c], y)), _mm256_mul_ps(col[2][c], z)), col[3][c]); };
            take(at(0), at(1), at(3));
        }
    }
    auto ends = [](__m256 v, bool max)
    {
        const __m128 a = _mm256_castps256_ps128(v), b = _mm256_extractf128_ps(v, 1);
        __m128 m4 = max ? _mm_max_ps(a, b) : _mm_min_ps(a, b);
        m4 = max ? _mm_max_ps(m4, _mm_movehl_ps(m4, m4)) : _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = max ? _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1)) : _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        return _mm_cvttss_si32(m4);
    };
    e.minX = std::max(0, ends(minX, false) - 1);
    e.minY = std::max(0, ends(minY, false) - 1);
    e.maxX = std::min(65535, ends(maxX, true) + 1);
    e.maxY = std::min(65535, ends(maxY, true) + 1);
    return true;
}
} // namespace ps2x::model
