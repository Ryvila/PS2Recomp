#ifndef PS2_VU1_DETAIL_H
#define PS2_VU1_DETAIL_H

#include <cstdint>

// Instruction field extraction helpers
static inline uint8_t DEST(uint32_t i) { return (uint8_t)((i >> 21) & 0xF); }
static inline uint8_t FT(uint32_t i) { return (uint8_t)((i >> 16) & 0x1F); }
static inline uint8_t FS(uint32_t i) { return (uint8_t)((i >> 11) & 0x1F); }
static inline uint8_t FD(uint32_t i) { return (uint8_t)((i >> 6) & 0x1F); }
static inline uint8_t BC(uint32_t i) { return (uint8_t)(i & 0x3); }

// Lower instruction field helpers
static inline uint8_t LIT(uint32_t i) { return (uint8_t)((i >> 16) & 0x1F); }
static inline uint8_t LIS(uint32_t i) { return (uint8_t)((i >> 11) & 0x1F); }
static inline uint8_t LID(uint32_t i) { return (uint8_t)((i >> 6) & 0x1F); }
static inline uint8_t VIT(uint32_t i) { return (uint8_t)((i >> 16) & 0xF); }
static inline uint8_t VIS(uint32_t i) { return (uint8_t)((i >> 11) & 0xF); }
static inline uint8_t VID(uint32_t i) { return (uint8_t)((i >> 6) & 0xF); }
static inline int16_t IMM11(uint32_t i) { return (int16_t)(int32_t)((int32_t)(i << 21) >> 21); }
static inline int16_t IMM15(uint32_t i)
{
    uint32_t lo11 = i & 0x7FF;
    uint32_t hi4 = (i >> 21) & 0xF;
    uint32_t raw = (hi4 << 11) | lo11;
    return (int16_t)(int32_t)((int32_t)(raw << 17) >> 17);
}

// [legendia] PS2X_VU1_DEPS=<from vblank>,<to vblank>: what each VU1 program reads before writing it and what it
// writes (registers and VU1 data memory, lane by lane), to see how programs depend on each other (interpreter only).
struct Vu1DepsTracker
{
    uint8_t memW[1024], memRbw[1024]; // lanes (bit c: component c, x = 0) per qword
    uint8_t vfW[32], vfRbw[32];       // VfAccess lanes
    uint16_t viW, viRbw;
    uint8_t accW, accRbw;
    bool clipW, clipRbw;
    uint32_t kicks;
};
extern Vu1DepsTracker *g_vu1Deps;
inline void vu1DepsRead(uint32_t addrBytes, uint32_t bytes, uint8_t lanes = 0xFu)
{
    Vu1DepsTracker *t = g_vu1Deps;
    if (!t)
        return;
    for (uint32_t q = addrBytes / 16u; q < (addrBytes + bytes + 15u) / 16u; ++q)
        t->memRbw[q & 0x3FFu] |= static_cast<uint8_t>(lanes & ~t->memW[q & 0x3FFu]);
}
inline void vu1DepsWrite(uint32_t addrBytes, uint8_t lanes)
{
    if (Vu1DepsTracker *t = g_vu1Deps)
        t->memW[(addrBytes / 16u) & 0x3FFu] |= lanes;
}
// dest field (x = 8 .. w = 1) to memory lanes (x = bit 0)
inline uint8_t vu1DestLanes(uint8_t dest)
{
    return static_cast<uint8_t>(((dest >> 3) & 1u) | (((dest >> 2) & 1u) << 1) | (((dest >> 1) & 1u) << 2) | ((dest & 1u) << 3));
}

#endif
