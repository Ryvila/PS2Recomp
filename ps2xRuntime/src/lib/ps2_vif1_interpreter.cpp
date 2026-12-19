// Based on Blackline Interactive implementation
#include "runtime/legendia/shadow_pipeline.h"
#include <memory>
#include <algorithm>
#include "runtime/ps2_memory.h"
#include "runtime/gs/gs_kept_packet.h"
#include <cstring>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include <immintrin.h>

enum VIFCmd : uint8_t
{
    VIF_NOP = 0x00,
    VIF_STCYCL = 0x01,
    VIF_OFFSET = 0x02,
    VIF_BASE = 0x03,
    VIF_ITOP = 0x04,
    VIF_STMOD = 0x05,
    VIF_MSKPATH3 = 0x06,
    VIF_MARK = 0x07,
    VIF_FLUSHE = 0x10,
    VIF_FLUSH = 0x11,
    VIF_FLUSHA = 0x13,
    VIF_MSCAL = 0x14,
    VIF_MSCALF = 0x15,
    VIF_MSCNT = 0x17,
    VIF_STMASK = 0x20,
    VIF_STROW = 0x30,
    VIF_STCOL = 0x31,
    VIF_MPG = 0x4A,
    VIF_DIRECT = 0x50,
    VIF_DIRECTHL = 0x51,
};

namespace
{
    constexpr uint8_t kGifFmtImage = 2u;

    uint32_t pendingGifImageQwc(const uint8_t *data, uint32_t sizeBytes)
    {
        if (!data || sizeBytes < 16u)
            return 0u;

        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            uint64_t tagLo = 0u;
            std::memcpy(&tagLo, data + offset, sizeof(tagLo));
            offset += 16u;

            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t payloadBytes = 0u;
            if (flg == 0u) // PACKED
            {
                payloadBytes = static_cast<uint64_t>(nloop) * nreg * 16ull;
            }
            else if (flg == 1u) // REGLIST, padded to a quadword
            {
                payloadBytes = static_cast<uint64_t>(nloop) * nreg * 8ull;
                payloadBytes = (payloadBytes + 15ull) & ~15ull;
            }
            else if (flg == kGifFmtImage || flg == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
            {
                payloadBytes = static_cast<uint64_t>(nloop) * 16ull;
                const uint64_t availableBytes = sizeBytes - offset;
                if (payloadBytes > availableBytes)
                {
                    return static_cast<uint32_t>((payloadBytes - availableBytes) / 16ull);
                }
            }
            else
            {
                return 0u;
            }

            if (payloadBytes > static_cast<uint64_t>(sizeBytes - offset))
                return 0u;
            offset += static_cast<uint32_t>(payloadBytes);
        }

        return 0u;
    }
}

void PS2Memory::processVIF0Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF0Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF0Data(const uint8_t *data, uint32_t sizeBytes)
{
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;
    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd = 0u;
        std::memcpy(&cmd, data + pos, sizeof(cmd));
        pos += 4u;

        const uint8_t opcode = static_cast<uint8_t>((cmd >> 24) & 0x7Fu);
        const uint16_t imm = static_cast<uint16_t>(cmd & 0xFFFFu);
        const uint8_t num = static_cast<uint8_t>((cmd >> 16) & 0xFFu);
        const bool irq = (cmd & 0x80000000u) != 0u;

        vif0_regs.code = cmd;
        vif0_regs.num = num;
        if (irq)
            vif0_regs.stat |= (1u << 11);

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif0_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            vif0_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif0_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif0_regs.mark = imm;
            vif0_regs.stat |= (1u << 6);
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4u > sizeBytes)
                break;
            std::memcpy(&vif0_regs.mask, data + pos, sizeof(vif0_regs.mask));
            pos += 4u;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.row, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.col, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            const uint32_t destAddr = static_cast<uint32_t>(imm & 0x1FFu) * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            uint32_t copyBytes = 0u;
            if (m_vu0Code && destAddr < PS2_VU0_CODE_SIZE && mpgBytes > 0u)
            {
                copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU0_CODE_SIZE)
                    copyBytes = PS2_VU0_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    std::memcpy(m_vu0Code + destAddr, data + pos, copyBytes);
                    markVU0CodeModified();
                }
            }

            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if ((opcode & 0x60u) == 0x60u)
        {
            const uint8_t vn = static_cast<uint8_t>((opcode >> 2) & 0x3u);
            const uint8_t vl = static_cast<uint8_t>(opcode & 0x3u);
            const int components = static_cast<int>(vn) + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3u) ? 4 : 16;
                break;
            default:
                break;
            }
            const int bitsPerVector = (vl == 3u && vn == 3u) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = static_cast<uint32_t>((bitsPerVector + 7) / 8);
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            uint32_t cl = vif0_regs.cycle & 0xFFu;
            uint32_t wl = (vif0_regs.cycle >> 8) & 0xFFu;
            // [legendia] CL=0 is valid: every write is a fill write (ROW/COL/mask) and no data is read.
            if (wl == 0u)
                wl = 1u;
            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }
            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3u) & ~3u;

            if (m_vu0Data && pos + totalBytes <= sizeBytes && vl == 0u)
            {
                uint32_t vuAddr = static_cast<uint32_t>(imm & 0x3FFu);
                if ((imm & 0x8000u) != 0u)
                    vuAddr = (vuAddr + (vif0_regs.tops & 0x3FFu)) & 0x3FFu;
                const uint8_t *srcBase = data + pos;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);
                    uint32_t destVec = (cl >= wl) ? ((vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu)
                                                  : ((vuAddr + writeIndex) & 0x3FFu);
                    const uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU0_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }
                    if (!sourceAvailable || srcIndex >= sourceVectorCount)
                        continue;
                    const uint8_t *srcVec = srcBase + srcIndex * bytesPerVector;
                    ++srcIndex;
                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu0Data + destOff, sizeof(lanes));
                    const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint32_t scalar = 0u;
                        std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                        lanes[c] = scalar;
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_vu0Data + destOff), _mm_loadu_si128(reinterpret_cast<const __m128i *>(lanes)));
                }
            }
            pos += totalBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            break;
        }
    }
}

void PS2Memory::processVIF1Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF1Data(m_rdram + srcPhys, sizeBytes);
}


namespace
{
    // [legendia] VIF1 UNPACK writes, one instantiation per (VN, VL, mask enable, MODE): the per-vector work keeps only
    // what depends on the data. Ref=true is the original form (cycle position and block by % and /), kept as the
    // reference for PS2X_VIF_VERIFY.
    template <int VN, int VL, bool Mask, int Mode, bool Ref>
    void vifUnpackWrites(uint8_t *vu1Data, VIFRegisters &regs, const uint8_t *data, uint32_t sizeBytes, uint32_t pos,
                         const uint8_t *srcBase, uint32_t writeVectorCount, uint32_t sourceVectorCount,
                         uint32_t bytesPerVector, uint32_t cl, uint32_t wl, uint32_t vuAddr, bool zeroExtend)
    {
        constexpr int kComponents = VN + 1;
        constexpr int kBitsPerComponent = VL == 0 ? 32 : VL == 1 ? 16 : VL == 2 ? 8 : (VN == 3 ? 4 : 16);
        (void)kBitsPerComponent;
        uint32_t cycleCounter = 0u, blockCounter = 0u;
        (void)cycleCounter;
        (void)blockCounter;
        uint32_t srcIndex = 0u;
        for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
        {
            uint32_t cyclePos, block;
            if constexpr (Ref)
            {
                cyclePos = writeIndex % wl;
                block = writeIndex / wl;
            }
            else
            {
                cyclePos = cycleCounter;
                block = blockCounter;
                if (++cycleCounter == wl)
                {
                    cycleCounter = 0u;
                    ++blockCounter;
                }
            }
            const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);

            uint32_t destVec = 0;
            if (cl >= wl)
            {
                destVec = (vuAddr + block * cl + cyclePos) & 0x3FFu;
            }
            else
            {
                destVec = (vuAddr + writeIndex) & 0x3FFu;
            }

            uint32_t destOff = destVec * 16u;
            if (destOff + 16u > PS2_VU1_DATA_SIZE)
            {
                if (sourceAvailable && srcIndex < sourceVectorCount)
                    ++srcIndex;
                continue;
            }

            uint32_t lanes[4] = {0u, 0u, 0u, 0u};
            std::memcpy(lanes, vu1Data + destOff, sizeof(lanes));
            uint32_t decompressed[4] = {lanes[0], lanes[1], lanes[2], lanes[3]};
            bool decoded = false;

            const uint8_t *srcVec = nullptr;
            if (sourceAvailable && srcIndex < sourceVectorCount)
            {
                srcVec = srcBase + srcIndex * bytesPerVector;
                ++srcIndex;
                decoded = true;
            }

            auto extend16 = [&](uint16_t raw) -> uint32_t
            {
                if (zeroExtend)
                    return static_cast<uint32_t>(raw);
                return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
            };

            auto extend8 = [&](uint8_t raw) -> uint32_t
            {
                if (zeroExtend)
                    return static_cast<uint32_t>(raw);
                return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
            };

            bool handledFormat = true;
            if (!decoded)
            {
                handledFormat = false;
            }
            else if (VL == 0u)
            {
                if (kComponents == 1)
                {
                    uint32_t scalar = 0;
                    std::memcpy(&scalar, srcVec, sizeof(scalar));
                    decompressed[0] = scalar;
                    decompressed[1] = scalar;
                    decompressed[2] = scalar;
                    decompressed[3] = scalar;
                }
                else
                {
                    const uint32_t limit = static_cast<uint32_t>(kComponents);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint32_t scalar = 0;
                        std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                        decompressed[c] = scalar;
                    }
                }
            }
            else if (VL == 1u)
            {
                if (kComponents == 1)
                {
                    uint16_t raw = 0;
                    std::memcpy(&raw, srcVec, sizeof(raw));
                    const uint32_t scalar = extend16(raw);
                    decompressed[0] = scalar;
                    decompressed[1] = scalar;
                    decompressed[2] = scalar;
                    decompressed[3] = scalar;
                }
                else
                {
                    const uint32_t limit = static_cast<uint32_t>(kComponents);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint16_t raw = 0;
                        std::memcpy(&raw, srcVec + c * 2u, sizeof(raw));
                        decompressed[c] = extend16(raw);
                    }
                }
            }
            else if (VL == 2u)
            {
                if (kComponents == 1)
                {
                    const uint32_t scalar = extend8(srcVec[0]);
                    decompressed[0] = scalar;
                    decompressed[1] = scalar;
                    decompressed[2] = scalar;
                    decompressed[3] = scalar;
                }
                else
                {
                    const uint32_t limit = static_cast<uint32_t>(kComponents);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        decompressed[c] = extend8(srcVec[c]);
                    }
                }
            }
            else if (VL == 3u && VN == 3u)
            {
                // V4-5: packed color-like format in a single 16-bit value.
                uint16_t packed = 0;
                std::memcpy(&packed, srcVec, sizeof(packed));
                decompressed[0] = packed & 0x1Fu;
                decompressed[1] = (packed >> 5) & 0x1Fu;
                decompressed[2] = (packed >> 10) & 0x1Fu;
                decompressed[3] = (packed >> 15) & 0x01u;
            }
            else
            {
                handledFormat = false;
            }

            // [legendia] Hardware Z/W behaviour for V2/V3 (matches PCSX2 newVif, tested on PS2):
            // V2 writes Z=X and W=Y (W=0 when the UNPACK data starts 16-byte aligned);
            // V3 writes W from the next element in the stream.
            if (decoded && handledFormat && VL != 3u)
            {
                const uint32_t elemBytes = static_cast<uint32_t>(kBitsPerComponent / 8);
                if (kComponents == 2)
                {
                    decompressed[2] = decompressed[0];
                    decompressed[3] = ((pos & 0xFu) == 0u) ? 0u : decompressed[1];
                }
                else if (kComponents == 3)
                {
                    const uint8_t *nextElem = srcVec + 3u * elemBytes;
                    if (nextElem + elemBytes <= data + sizeBytes)
                    {
                        if (VL == 0u) { uint32_t v = 0; std::memcpy(&v, nextElem, 4); decompressed[3] = v; }
                        else if (VL == 1u) { uint16_t v = 0; std::memcpy(&v, nextElem, 2); decompressed[3] = extend16(v); }
                        else { decompressed[3] = extend8(*nextElem); }
                    }
                }
            }

            // Unknown compressed format fallback: preserve legacy raw-copy behavior.
            if (!handledFormat && decoded && !Mask && (regs.mode == 0u || regs.mode == 3u))
            {
                uint32_t copyBytes = (bytesPerVector < 16u) ? bytesPerVector : 16u;
                std::memcpy(vu1Data + destOff, srcVec, copyBytes);
                continue;
            }

            const bool canAdd = (VL != 3u || VN != 3u);
            const uint32_t mode = Ref ? (regs.mode & 3u) : static_cast<uint32_t>(Mode);
            const uint32_t colIdx = (cyclePos > 3u) ? 3u : cyclePos;
            const uint32_t maskCycle = (cyclePos > 3u) ? 3u : cyclePos;

            for (uint32_t field = 0u; field < 4u; ++field)
            {
                uint32_t maskSpec = 0u;
                if (Mask)
                {
                    const uint32_t shift = ((maskCycle * 4u) + field) * 2u;
                    maskSpec = (regs.mask >> shift) & 0x3u;
                }

                // In fill-write cycles with suspended source reads, treat raw-data selections as row-fill.
                if (!decoded && maskSpec == 0u)
                    maskSpec = 1u;

                uint32_t writeVal = lanes[field];
                if (maskSpec == 0u)
                {
                    if (handledFormat)
                    {
                        writeVal = decompressed[field];
                        if (canAdd && (mode == 1u || mode == 2u))
                        {
                            writeVal = writeVal + regs.row[field];
                            if (mode == 2u)
                                regs.row[field] = writeVal;
                        }
                    }
                }
                else if (maskSpec == 1u)
                {
                    writeVal = regs.row[field];
                }
                else if (maskSpec == 2u)
                {
                    writeVal = regs.col[colIdx];
                }
                else
                {
                    continue; // write-protect
                }

                lanes[field] = writeVal;
            }

            std::memcpy(vu1Data + destOff, lanes, sizeof(lanes));
        }
    }

    // [legendia] The UNPACK writes rewritten for the PC: each vector decoded in one go (SSE4.1 sign/zero extension,
    // shuffles for V2/V3), and the mask's field selections (data, ROW, COL, protect) worked out once per UNPACK as lane
    // masks instead of per field. Same bytes and ROW as vifUnpackWrites (the reference, checked by PS2X_VIF_VERIFY);
    // the formats it does not decode (VL=3 other than V4-5) stay on vifUnpackWrites.
    // Rec: the writes go to vu1Data[writeIndex * 16] in write order (the feed's VIF1 stage, ps2_memory.h StagedJob)
    // instead of into VU1 memory; write-protected fields come out 0 (stage B keeps VU1 memory's value there). Never
    // used where the old contents matter otherwise (V3 with no next element).
    template <int VN, int VL, bool Mask, int Mode, bool Rec = false>
    void vifUnpackSimd(uint8_t *vu1Data, VIFRegisters &regs, const uint8_t *data, uint32_t sizeBytes, uint32_t pos,
                       const uint8_t *srcBase, uint32_t writeVectorCount, uint32_t sourceVectorCount,
                       uint32_t bytesPerVector, uint32_t cl, uint32_t wl, uint32_t vuAddr, bool zeroExtend)
    {
        constexpr int kComponents = VN + 1;
        constexpr uint32_t kElemBytes = VL == 0 ? 4u : VL == 1 ? 2u : 1u;
        constexpr bool kCanAdd = !(VL == 3 && VN == 3);
        constexpr bool kAdd = kCanAdd && (Mode == 1 || Mode == 2);
        const uint8_t *const dataEnd = data + sizeBytes;
        const bool v2Aligned = (pos & 0xFu) == 0u;
        __m128i row = _mm_loadu_si128(reinterpret_cast<const __m128i *>(regs.row));
        // Per cycle position 0..3 (later positions use 3): lanes taking data, ROW and COL.
        __m128i selData[4], selRow[4], selCol[4], colv[4];
        if constexpr (Mask)
        {
            for (uint32_t mc = 0; mc < 4u; ++mc)
            {
                alignas(16) int32_t d[4], r[4], c[4];
                for (uint32_t f = 0; f < 4u; ++f)
                {
                    const uint32_t spec = (regs.mask >> (((mc * 4u) + f) * 2u)) & 0x3u;
                    d[f] = spec == 0u ? -1 : 0;
                    r[f] = spec == 1u ? -1 : 0;
                    c[f] = spec == 2u ? -1 : 0;
                }
                selData[mc] = _mm_load_si128(reinterpret_cast<const __m128i *>(d));
                selRow[mc] = _mm_load_si128(reinterpret_cast<const __m128i *>(r));
                selCol[mc] = _mm_load_si128(reinterpret_cast<const __m128i *>(c));
                colv[mc] = _mm_set1_epi32(static_cast<int32_t>(regs.col[mc]));
            }
        }
        auto decode = [&](const uint8_t *src, __m128i old) -> __m128i
        {
            __m128i v;
            if constexpr (VL == 0)
            {
                if constexpr (VN == 0)
                {
                    uint32_t s;
                    std::memcpy(&s, src, 4);
                    v = _mm_set1_epi32(static_cast<int32_t>(s));
                }
                else if constexpr (VN == 1)
                    v = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
                else if constexpr (VN == 2)
                {
                    alignas(16) uint32_t t[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(t, src, 12);
                    v = _mm_load_si128(reinterpret_cast<const __m128i *>(t));
                }
                else
                    v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
            }
            else if constexpr (VL == 1)
            {
                uint64_t t = 0;
                std::memcpy(&t, src, kComponents * 2);
                const __m128i raw = _mm_cvtsi64_si128(static_cast<long long>(t));
                v = zeroExtend ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
                if constexpr (VN == 0)
                    v = _mm_shuffle_epi32(v, 0);
            }
            else if constexpr (VL == 2)
            {
                uint32_t t = 0;
                std::memcpy(&t, src, kComponents);
                const __m128i raw = _mm_cvtsi32_si128(static_cast<int32_t>(t));
                v = zeroExtend ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
                if constexpr (VN == 0)
                    v = _mm_shuffle_epi32(v, 0);
            }
            else // V4-5
            {
                uint16_t p;
                std::memcpy(&p, src, 2);
                v = _mm_setr_epi32(p & 0x1F, (p >> 5) & 0x1F, (p >> 10) & 0x1F, (p >> 15) & 0x1);
            }
            if constexpr (VL != 3 && VN == 1) // V2: Z = X, W = Y (0 when the data starts 16-byte aligned)
            {
                v = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 1, 0));
                if (v2Aligned)
                    v = _mm_blend_epi16(v, _mm_setzero_si128(), 0xC0);
            }
            else if constexpr (VL != 3 && VN == 2) // V3: W from the next element in the stream, if there is one
            {
                const uint8_t *next = src + 3u * kElemBytes;
                int32_t w = _mm_extract_epi32(old, 3);
                if (next + kElemBytes <= dataEnd)
                {
                    if constexpr (VL == 0)
                        std::memcpy(&w, next, 4);
                    else if constexpr (VL == 1)
                    {
                        uint16_t h;
                        std::memcpy(&h, next, 2);
                        w = zeroExtend ? static_cast<int32_t>(h) : static_cast<int32_t>(static_cast<int16_t>(h));
                    }
                    else
                        w = zeroExtend ? static_cast<int32_t>(*next) : static_cast<int32_t>(static_cast<int8_t>(*next));
                }
                v = _mm_insert_epi32(v, w, 3);
            }
            return v;
        };
        uint32_t cyclePos = 0u, block = 0u, srcIndex = 0u;
        const bool clGeWl = cl >= wl;
        for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
        {
            const uint32_t cp = cyclePos;
            const uint32_t destVec = clGeWl ? ((vuAddr + block * cl + cp) & 0x3FFu) : ((vuAddr + writeIndex) & 0x3FFu);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                ++block;
            }
            const bool decoded = (clGeWl || cp < cl) && srcIndex < sourceVectorCount;
            uint8_t *dst = Rec ? vu1Data + writeIndex * 16u : vu1Data + destVec * 16u;
            const __m128i old = Rec ? _mm_setzero_si128() : _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst));
            __m128i value = _mm_setzero_si128();
            if (decoded)
            {
                value = decode(srcBase + srcIndex * bytesPerVector, old);
                ++srcIndex;
                if constexpr (kAdd)
                    value = _mm_add_epi32(value, row);
            }
            __m128i out;
            if constexpr (!Mask)
            {
                out = decoded ? value : row; // a fill write without data writes ROW
                if constexpr (Mode == 2 && kCanAdd)
                    if (decoded)
                        row = value;
            }
            else
            {
                const uint32_t mc = cp > 3u ? 3u : cp;
                // A fill write without data: the data selections write ROW.
                const __m128i toRow = decoded ? selRow[mc] : _mm_or_si128(selRow[mc], selData[mc]);
                out = _mm_blendv_epi8(old, row, toRow);
                out = _mm_blendv_epi8(out, colv[mc], selCol[mc]);
                if (decoded)
                {
                    out = _mm_blendv_epi8(out, value, selData[mc]);
                    if constexpr (Mode == 2 && kCanAdd)
                        row = _mm_blendv_epi8(row, value, selData[mc]);
                }
            }
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), out);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i *>(regs.row), row);
    }

    using VifUnpackFn = void (*)(uint8_t *, VIFRegisters &, const uint8_t *, uint32_t, uint32_t, const uint8_t *, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool);
    template <int VN, int VL, bool Mask, int Mode>
    constexpr VifUnpackFn vifUnpackEntry()
    {
        if constexpr (VL == 3 && VN != 3)
            return &vifUnpackWrites<VN, VL, Mask, Mode, false>;
        else
            return &vifUnpackSimd<VN, VL, Mask, Mode>;
    }
    template <size_t... I>
    constexpr std::array<VifUnpackFn, sizeof...(I)> vifUnpackTable(std::index_sequence<I...>)
    {
        // index = (vn << 3 | vl << 1 | mask) << 2 | mode
        return {vifUnpackEntry<(I >> 5) & 3, (I >> 3) & 3, ((I >> 2) & 1) != 0, I & 3>()...};
    }
    constexpr auto kVifUnpack = vifUnpackTable(std::make_index_sequence<128>{});
    template <int VN, int VL, bool Mask, int Mode>
    constexpr VifUnpackFn vifUnpackRecEntry()
    {
        if constexpr (VL == 3 && VN != 3)
            return nullptr; // the reference path: written directly
        else
            return &vifUnpackSimd<VN, VL, Mask, Mode, true>;
    }
    template <size_t... I>
    constexpr std::array<VifUnpackFn, sizeof...(I)> vifUnpackRecTable(std::index_sequence<I...>)
    {
        return {vifUnpackRecEntry<(I >> 5) & 3, (I >> 3) & 3, ((I >> 2) & 1) != 0, I & 3>()...};
    }
    constexpr auto kVifUnpackRec = vifUnpackRecTable(std::make_index_sequence<128>{});
    template <size_t... I>
    constexpr std::array<VifUnpackFn, sizeof...(I)> vifUnpackRefTable(std::index_sequence<I...>)
    {
        // index = vn << 3 | vl << 1 | mask; MODE from the registers at run time
        return {&vifUnpackWrites<(I >> 3) & 3, (I >> 1) & 3, (I & 1) != 0, 0, true>...};
    }
    constexpr auto kVifUnpackRef = vifUnpackRefTable(std::make_index_sequence<32>{});
}

// [legendia] A PATH2 packet from DIRECT/DIRECTHL: submitted, or on the feed's VIF1 stage an op for stage B (copied
// into the op when it is a temporary packet, else pointing into the job's data).
void PS2Memory::vif1SubmitPath2(const uint8_t *data, uint32_t size, bool directHl, bool temporary)
{
    if (!m_vifOps)
    {
        submitGifPacket(GifPathId::Path2, data, size, true, directHl);
        return;
    }
    VifOp op;
    op.type = temporary ? kOpGif2Inline : kOpGif2;
    op.flag = directHl ? 1u : 0u;
    op.n = size;
    if (temporary)
        std::memcpy(emitVifOp(*m_vifOps, op, size), data, size);
    else
    {
        op.ptr = data;
        emitVifOp(*m_vifOps, op);
    }
}

// [legendia] A model block's head at `pos` (ps2_memory.h DmaBytes::kSpanModelHead) as one op for stage B. Its values
// stand in the transfer as three UNPACKs without a mask (V4-32 of six to 0x1ED, V4-8 unsigned of one to 0x1F3, S-32 of
// one to the end mark, all from TOPS), which write what the op writes when the write cycle has no skips or fills
// and the addition mode is off. False: the bytes are decoded as VIF (the same result).
bool PS2Memory::vifModelHead(const uint8_t *data, uint32_t sizeBytes, uint32_t pos)
{
    static const bool s_off = std::getenv("PS2X_MODEL_HEAD_DECODE") != nullptr; // (debug: always decoded as VIF)
    uint32_t w[2], tail[4];
    if (s_off || static_cast<uint64_t>(pos) + DmaBytes::kModelHeadBytes > sizeBytes)
    {
        ++m_vifModelHeadStats[1];
        return false;
    }
    std::memcpy(w, data + pos, 8);
    std::memcpy(tail, data + pos + 104u, 16);
    const uint32_t cl = vif1_regs.cycle & 0xFFu, wlRaw = (vif1_regs.cycle >> 8) & 0xFFu, wl = wlRaw == 0u ? 1u : wlRaw;
    if (w[0] != 0u || w[1] != 0x6C0681EDu || tail[0] != 0x6E01C1F3u || (tail[2] & 0xFFFF8000u) != 0x60018000u || cl != wl || (vif1_regs.mode & 3u) != 0u ||
        !m_vu1Data)
    {
        ++m_vifModelHeadStats[1];
        return false;
    }
    const uint32_t tops = vif1_regs.tops & 0x3FFu;
    VifOp op;
    op.type = kOpModelHead;
    op.a = static_cast<uint16_t>(tops);
    op.b = tail[1];
    op.c = ((tail[2] & 0x3FFu) + tops) & 0x3FFu;
    op.n = 6u;
    uint8_t *out = emitVifOp(*m_vifOps, op, 104u);
    std::memcpy(out, data + pos + 8u, 96u);
    std::memcpy(out + 96u, &tail[3], 4);
    std::memset(out + 100u, 0, 4);
    // (the registers as the three commands leave them)
    vif1_regs.code = tail[2];
    vif1_regs.num = 1u;
    if (!m_vifLearn.sawCycle)
        m_vifLearn.needCycle = true;
    ++m_vifModelHeadStats[0];
    return true;
}

void PS2Memory::processVIF1Data(const uint8_t *data, uint32_t sizeBytes)
{
    checkFeedOwner("VIF1 data");
    {
        // [legendia] debug: PS2X_VIF_DUMP=N writes the raw stream of processVIF1Data call N..N+3 to vif_dump_<n>.bin
        static long s_vifCall = 0;
        static const long s_dumpFrom = []()
        {
            const char *v = std::getenv("PS2X_VIF_DUMP");
            return v ? std::atol(v) : -1L;
        }();
        const long n = s_vifCall++;
        // PS2X_VIF_HASH_LOG=1: a line per call with a hash of its bytes (to find where two runs' transfers part).
        static const bool s_hashLog = std::getenv("PS2X_VIF_HASH_LOG") != nullptr;
        if (s_hashLog)
        {
            uint64_t h = 0xCBF29CE484222325ull;
            for (uint32_t i = 0; i + 8u <= sizeBytes; i += 8u)
            {
                uint64_t w;
                std::memcpy(&w, data + i, 8);
                h = (h ^ w) * 0x100000001B3ull;
                h ^= h >> 29;
            }
            std::fprintf(stderr, "[vifhash] %ld %u %016llx\n", n, sizeBytes, static_cast<unsigned long long>(h));
        }
        if (s_dumpFrom >= 0 && n >= s_dumpFrom && n < s_dumpFrom + 4)
        {
            char name[64];
            std::snprintf(name, sizeof(name), "vif_dump_%ld.bin", n);
            if (FILE *f = std::fopen(name, "wb"))
            {
                std::fwrite(data, 1, sizeBytes, f);
                std::fclose(f);
            }
        }
    }
    if (sizeBytes == 0u)
        return;

    // [legendia] PS2X_VIF_SEQ_LOG, read once per call: a function-local static with an initialiser is a thread-safe-init
    // check (a TLS read) wherever it is named, which inside the loop was one per VIF command.
    static const long s_vifFrom = []()
    {
        const char *v = std::getenv("PS2X_VIF_SEQ_LOG");
        return v ? std::atol(v) : -1L;
    }();
    const long vifFrom = s_vifFrom;
    static const bool s_vifVerifyInit = std::getenv("PS2X_VIF_VERIFY") != nullptr;
    const bool s_vifVerify = s_vifVerifyInit; // (a local: the UNPACK below tests it)
    uint32_t pos = m_vifStart;

    while (pos + 4 <= sizeBytes && pos < m_vifLimit)
    {
        // [legendia] Model strips (gs/pc/model/model_item.h).
        if (pos == m_vifItemOff)
        {
            if (m_vifLearn.active)
                vifPacketLearned(data, sizeBytes, pos);
            const uint32_t len = m_vifItemSpans[m_vifItemSpan].len;
            vifModelItem(data + pos, len);
            pos += len;
            vifNextItem(m_vifItemSpan + 1u);
            continue;
        }
        // [legendia] A packet stage A knows by its version and left out of these bytes (vifTransferBytes).
        if (pos == m_vifLeftOff)
        {
            if (m_vifLearn.active)
                vifPacketLearned(data, sizeBytes, pos);
            if (m_vif1PendingPath2ImageQwc != 0u || !vifLeftOut(data, sizeBytes, pos))
                vifBringBack(data, sizeBytes, pos);
            continue;
        }
        // [legendia] The packet cache (ps2_memory.h VifPacket): a tag's data that starts here, at a command.
        if (m_vifSpans && m_vifOps)
        {
            if (m_vifLearn.active && pos >= m_vifLearn.end)
                vifPacketLearned(data, sizeBytes, pos);
            while (m_vifSpanAt < m_vifSpanCount && m_vifSpans[m_vifSpanAt].off < pos)
                ++m_vifSpanAt;
            if (m_vifSpanAt < m_vifSpanCount && m_vifSpans[m_vifSpanAt].off == pos && !m_vifLearn.active && m_vif1PendingPath2ImageQwc == 0u && !s_vifVerify)
            {
                const DmaBytes::Span &sp = m_vifSpans[m_vifSpanAt++];
                if (sp.kind == DmaBytes::kSpanModelHead)
                {
                    if (vifModelHead(data, sizeBytes, pos))
                    {
                        pos += DmaBytes::kModelHeadBytes;
                        continue;
                    }
                }
                else if (const VifPacket *hit = vifPacketAt(sp, data, sizeBytes, pos))
                {
                    vifEmitCached(hit);
                    pos += hit->len;
                    continue;
                }
            }
        }
        if (m_vif1PendingPath2ImageQwc != 0u && m_vif1PendingPath2ImageRaw)
        {
            while (m_vifLeftOff != 0xFFFFFFFFu)
                vifBringBack(data, sizeBytes, pos);
            const uint32_t availableQw = (sizeBytes - pos) / 16u;
            if (availableQw == 0u)
            {
                break;
            }

            const uint32_t chunkQw = std::min<uint32_t>(m_vif1PendingPath2ImageQwc, availableQw);
            std::vector<uint8_t> imagePacket(16u + static_cast<size_t>(chunkQw) * 16u, 0u);
            const uint64_t imageTag =
                static_cast<uint64_t>(chunkQw & 0x7FFFu) |
                ((m_vif1PendingPath2ImageQwc == chunkQw) ? (1ull << 15) : 0ull) |
                (static_cast<uint64_t>(kGifFmtImage) << 58);
            std::memcpy(imagePacket.data(), &imageTag, sizeof(imageTag));
            std::memcpy(imagePacket.data() + 16u, data + pos, static_cast<size_t>(chunkQw) * 16u);
            vif1SubmitPath2(imagePacket.data(), static_cast<uint32_t>(imagePacket.size()), m_vif1PendingPath2DirectHl, true);

            pos += chunkQw * 16u;
            m_vif1PendingPath2ImageQwc -= chunkQw;
            if (m_vif1PendingPath2ImageQwc == 0u)
            {
                m_vif1PendingPath2DirectHl = false;
            }
            continue;
        }

        uint32_t cmd;
        memcpy(&cmd, data + pos, 4);
        pos += 4;

        uint8_t opcode = (cmd >> 24) & 0x7F;
        static uint32_t s_recentCmd[8] = {}, s_recentPos[8] = {}; // [legendia] debug ring
        static uint32_t s_recentIdx = 0;
        s_recentCmd[s_recentIdx & 7] = cmd;
        s_recentPos[s_recentIdx & 7] = pos - 4;
        ++s_recentIdx;
        uint16_t imm = cmd & 0xFFFF;
        uint8_t num = (cmd >> 16) & 0xFF;
        const bool irq = (cmd & 0x80000000u) != 0u;
        // [legendia] A command whose data runs into a packet that was left out (the game's never do: a left out packet
        // is commands of its own): the bytes are put back first.
        // [legendia] An image packet left out, and this the DIRECT whose data it is: only its address goes on.
        GsKeptPacket *const keptLeft = m_vifLeftOff == pos && (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL) && m_vif1PendingPath2ImageQwc == 0u &&
                                               m_vifLefts[m_vifLeftAt].gif && m_vifLefts[m_vifLeftAt].gif->size == (imm == 0u ? 65536u : imm) * 16u
                                           ? m_vifLefts[m_vifLeftAt].gif
                                           : nullptr;
        while (m_vifLeftOff != 0xFFFFFFFFu && !keptLeft)
        {
            uint32_t need = 0u;
            if ((opcode & 0x60u) == 0x60u)
            {
                const uint32_t vn = (opcode >> 2) & 3u, vl = opcode & 3u;
                need = (num == 0u ? 256u : num) * (vl == 3u ? (vn == 3u ? 2u : (vn + 1u) * 2u) : (vn + 1u) * (4u >> vl)) + (vn == 2u ? 4u : 0u);
            }
            else if (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL)
                need = (imm == 0u ? 65536u : imm) * 16u;
            else if (opcode == VIF_MPG)
                need = (num == 0u ? 256u : num) * 8u;
            else if (opcode == VIF_STMASK || opcode == VIF_STROW || opcode == VIF_STCOL)
                need = 16u;
            if (need <= m_vifLeftOff - pos)
                break;
            vifBringBack(data, sizeBytes, pos);
        }
        {
            extern void legendiaCountEvent(const char *kind, uint32_t value);
            extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
            if (g_legendiaPrimStats)
                legendiaCountEvent("VIF1 op", opcode); // [legendia] debug stats
            static long s_vifSeq = 0;
            if (vifFrom >= 0 && opcode != 0)
            {
                const long n = s_vifSeq++;
                if (n >= vifFrom && n < vifFrom + 200)
                    std::cerr << "[vif1:seq] #" << n << " op=0x" << std::hex << static_cast<uint32_t>(opcode) << " num=0x"
                              << static_cast<uint32_t>((cmd >> 16) & 0xFF) << " imm=0x" << (cmd & 0xFFFF) << std::dec << std::endl;
            }
        }

        // Track most-recent command for VIFn_CODE emulation.
        vif1_regs.code = cmd;
        vif1_regs.num = num;
        if (irq)
            vif1_regs.stat |= (1u << 11); // INT

        if (opcode == VIF_NOP)
        {
            continue;
        }
        // (An UNPACK before the rest: nearly every command is one. No other command has these bits.)
        else if ((opcode & 0x60) == 0x60)
        {
            uint8_t vn = (opcode >> 2) & 0x3;
            uint8_t vl = opcode & 0x3;
            const bool maskEnable = (opcode & 0x10u) != 0u;
            int components = vn + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3) ? 4 : 16;
                break;
            default:
                break;
            }
            int bitsPerVector = (vl == 3 && vn == 3) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = (bitsPerVector + 7) / 8;
            // UNPACK semantics: NUM is 8-bit and NUM==0 means 256 vectors (writes).
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            // (the packet cache: this packet reads MASK / CYCLE as they were before it)
            if (maskEnable && !m_vifLearn.sawMask)
                m_vifLearn.needMask = true;
            if (!m_vifLearn.sawCycle)
                m_vifLearn.needCycle = true;

            // STCYCL controls write cycles for UNPACK.
            uint32_t cl = vif1_regs.cycle & 0xFFu;
            uint32_t wl = (vif1_regs.cycle >> 8) & 0xFFu;
            // [legendia] CL=0 is valid: every write is a fill write (ROW/COL/mask) and no data is read.
            if (wl == 0u)
                wl = 1u;

            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }

            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3) & ~3u;

            uint32_t vuAddr = (uint32_t)imm & 0x3FFu;
            if ((imm & 0x8000u) != 0u)
                vuAddr = (vuAddr + (vif1_regs.tops & 0x3FFu)) & 0x3FFu;

            const bool zeroExtend = (imm & 0x4000u) != 0u;

            if (m_vu1Data && pos + totalBytes <= sizeBytes) // [legendia] 0-byte (pure fill) UNPACKs still write
            {
                const uint8_t *srcBase = data + pos;
                const uint32_t unpackMode = vif1_regs.mode & 3u;
                const uint32_t fmt = (static_cast<uint32_t>(vn) << 3) | (static_cast<uint32_t>(vl) << 1) | (maskEnable ? 1u : 0u);
                // [legendia] PS2X_VIF_VERIFY=1: the reference form (Ref) runs on copies first; VU memory and ROW must
                // come out the same.
                static uint64_t s_vifChecked = 0, s_vifMismatches = 0;
                if (m_vifOps)
                {
                    // [legendia] The feed's VIF1 stage: the writes as an op for stage B, unless the result needs VU1
                    // memory's old contents beyond write-protected fields: then B runs everything before it and the
                    // UNPACK is written here directly (below).
                    const VifUnpackFn rec = kVifUnpackRec[(fmt << 2) | unpackMode];
                    const uint32_t elemBytes = vl == 0 ? 4u : vl == 1 ? 2u : 1u;
                    const bool v3NoNext = vn == 2u && vl != 3u && sourceVectorCount != 0u &&
                                          static_cast<size_t>(pos) + static_cast<size_t>(sourceVectorCount) * bytesPerVector + elemBytes > sizeBytes;
                    if (rec && !v3NoNext && !s_vifVerify)
                    {
                        uint32_t keep = 0u;
                        if (maskEnable)
                            for (uint32_t i = 0; i < 16u; ++i)
                                if (((vif1_regs.mask >> (i * 2u)) & 3u) == 3u)
                                    keep |= 1u << i;
                        VifOp op;
                        op.type = kOpUnpack;
                        op.a = static_cast<uint16_t>(vuAddr);
                        op.b = keep;
                        op.c = cl | (wl << 8);
                        op.n = writeVectorCount;
                        uint8_t *out = emitVifOp(*m_vifOps, op, static_cast<size_t>(writeVectorCount) * 16u);
                        rec(out, vif1_regs, data, sizeBytes, pos, srcBase, writeVectorCount, sourceVectorCount, bytesPerVector,
                            cl, wl, vuAddr, zeroExtend);
                        pos += totalBytes;
                        if (pos > sizeBytes)
                            break;
                        continue;
                    }
                    vifStageFlush();
                }
                std::vector<uint8_t> refMem;
                VIFRegisters refRegs{};
                if (s_vifVerify)
                {
                    refMem.assign(m_vu1Data, m_vu1Data + PS2_VU1_DATA_SIZE);
                    refRegs = vif1_regs;
                    kVifUnpackRef[fmt](refMem.data(), refRegs, data, sizeBytes, pos, srcBase, writeVectorCount,
                                       sourceVectorCount, bytesPerVector, cl, wl, vuAddr, zeroExtend);
                }
                if (m_vu1DataShadow && legendia_shadow::active())
                {
                    // [legendia] Frame interpolation: the same UNPACK into the shadow VU1's memory (on the shadow
                    // thread), with the in-between transform qwords of this chain in place, and a copy of the registers.
                    static thread_local std::vector<uint8_t> slice;
                    slice.assign(data + pos, data + pos + totalBytes);
                    if (m_vif1ShadowPatches)
                    {
                        const auto &patches = *m_vif1ShadowPatches;
                        auto it = std::lower_bound(patches.begin(), patches.end(), pos >= 15u ? pos - 15u : 0u,
                                                   [](const ShadowPatch &p, uint32_t at) { return p.offset < at; });
                        for (; it != patches.end() && it->offset < pos + totalBytes; ++it)
                            for (uint32_t b = 0; b < 16u; ++b)
                            {
                                const uint32_t at = it->offset + b;
                                if (at >= pos && at < pos + totalBytes)
                                    slice[at - pos] = it->data[b];
                            }
                    }
                    legendia_shadow::unpack(kVifUnpack[(fmt << 2) | unpackMode], vif1_regs, slice.data(), totalBytes, writeVectorCount,
                                            sourceVectorCount, bytesPerVector, cl, wl, vuAddr, zeroExtend);
                }
                if (writeVectorCount != 0u) // (the GPU model path's watch, as in applyVifOps)
                    vu1WatchWrite(vuAddr, cl >= wl && wl != 0u ? ((writeVectorCount - 1u) / wl) * cl + wl : writeVectorCount);
                kVifUnpack[(fmt << 2) | unpackMode](m_vu1Data, vif1_regs, data, sizeBytes, pos, srcBase, writeVectorCount,
                                                    sourceVectorCount, bytesPerVector, cl, wl, vuAddr, zeroExtend);
                if (s_vifVerify)
                {
                    ++s_vifChecked;
                    if (std::memcmp(refMem.data(), m_vu1Data, PS2_VU1_DATA_SIZE) != 0 ||
                        std::memcmp(refRegs.row, vif1_regs.row, sizeof(refRegs.row)) != 0)
                    {
                        if (s_vifMismatches++ < 20)
                            std::fprintf(stderr, "[vif verify] MISMATCH unpack cmd 0x%08x vn=%u vl=%u mask=%u mode=%u cl=%u wl=%u num=%u\n",
                                         cmd, vn, vl, maskEnable ? 1u : 0u, unpackMode, cl, wl, writeVectorCount);
                    }
                    if ((s_vifChecked % 200000u) == 0u)
                        std::fprintf(stderr, "[vif verify] checked=%llu mismatches=%llu\n",
                                     static_cast<unsigned long long>(s_vifChecked), static_cast<unsigned long long>(s_vifMismatches));
                }
            }
            pos += totalBytes;

            if (pos > sizeBytes)
                break;
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif1_regs.cycle = imm;
            m_vifLearn.sawCycle = true;
            continue;
        }
        else if (opcode == VIF_OFFSET)
        {
            // VIF double-buffer setup. OFFSET clears DBF and resets TOPS to BASE.
            // Do not rewrite BASE from the previous TOPS value.
            vif1_regs.ofst = imm & 0x3FFu;
            vif1_regs.tops = vif1_regs.base & 0x3FFu;
            vif1_regs.stat &= ~(1u << 7); // clear DBF
            continue;
        }
        else if (opcode == VIF_BASE)
        {
            // BASE only updates the base register. TOPS changes on OFFSET/MSCAL.
            vif1_regs.base = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            // ITOP VIFcode writes pending ITOPS; VU XITOP observes it after MSCAL/MSCNT.
            vif1_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif1_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MSKPATH3)
        {
            // VIF command docs: MSKPATH3 uses IMMEDIATE bit 15.
            if (m_vifOps)
            {
                VifOp op;
                op.type = kOpMaskPath3;
                op.flag = (imm & 0x8000u) != 0u ? 1u : 0u;
                emitVifOp(*m_vifOps, op);
                continue;
            }
            const bool wasMasked = m_path3Masked;
            m_path3Masked = (imm & 0x8000u) != 0u;
            if (wasMasked && !m_path3Masked)
                flushMaskedPath3Packets();
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif1_regs.mark = imm;
            vif1_regs.stat |= (1u << 6); // MRK
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_MSCAL || opcode == VIF_MSCALF)
        {
            uint32_t startPC = (uint32_t)imm * 8u;

            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vifOps)
            {
                VifOp op;
                op.type = kOpMscal;
                op.b = startPC;
                op.c = runTop;
                op.n = runItop;
                emitVifOp(*m_vifOps, op);
            }
            else if (m_vu1MscalCallback)
                m_vu1MscalCallback(startPC, runTop, runItop);
            continue;
        }
        else if (opcode == VIF_MSCNT)
        {
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            if (m_vifOps)
            {
                VifOp op;
                op.type = kOpMscnt;
                op.c = runTop;
                op.n = runItop;
                emitVifOp(*m_vifOps, op);
            }
            else if (m_vu1MscntCallback)
                m_vu1MscntCallback(runTop, runItop);
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4 > sizeBytes)
                break;
            uint32_t maskValue = 0;
            std::memcpy(&maskValue, data + pos, sizeof(maskValue));
            vif1_regs.mask = maskValue;
            m_vifLearn.sawMask = true;
            pos += 4;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.row, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.col, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            uint32_t destAddr = (uint32_t)imm * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            if (m_vu1Code && destAddr < PS2_VU1_CODE_SIZE && mpgBytes > 0)
            {
                uint32_t copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU1_CODE_SIZE)
                    copyBytes = PS2_VU1_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    if (m_vifOps)
                    {
                        VifOp op;
                        op.type = kOpMpg;
                        op.ptr = data + pos;
                        op.b = destAddr;
                        op.n = copyBytes;
                        emitVifOp(*m_vifOps, op);
                    }
                    else
                    {
                        vu1WatchAll();
                        std::memcpy(m_vu1Code + destAddr, data + pos, copyBytes);
                        markVU1CodeModified();
                    }
                }
            }
            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if (keptLeft)
        {
            gifKeptEmit(keptLeft, opcode == VIF_DIRECTHL);
            m_vifSpanAt = m_vifLefts[m_vifLeftAt].span + 1u;
            ++m_vifLeftAt;
            m_vifLeftOff = m_vifLeftAt < m_vifLefts.size() ? m_vifSpanBuf[m_vifLefts[m_vifLeftAt].span].off : 0xFFFFFFFFu;
            continue;
        }
        else if (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL)
        {
            uint32_t qwCount = imm;
            if (qwCount == 0)
                qwCount = 65536;
            const uint32_t availableQw = (sizeBytes - pos) / 16u;
            const bool truncated = qwCount > availableQw;
            if (qwCount > availableQw)
                qwCount = availableQw;

            // [legendia] A texture's image data, all of one reference the DMA mirror has numbered: kept and sent by its
            // address from now on.
            if (m_vifSpans && m_vifOps && !truncated && qwCount >= 16u && m_vif1PendingPath2ImageQwc == 0u)
            {
                while (m_vifSpanAt < m_vifSpanCount && m_vifSpans[m_vifSpanAt].off < pos)
                    ++m_vifSpanAt;
                if (m_vifSpanAt < m_vifSpanCount && m_vifSpans[m_vifSpanAt].off == pos && m_vifSpans[m_vifSpanAt].len == qwCount * 16u &&
                    m_vifSpans[m_vifSpanAt].kind == 0u)
                    if (GsKeptPacket *kept = gifKeptFor(m_vifSpans[m_vifSpanAt], data + pos))
                    {
                        gifKeptEmit(kept, opcode == VIF_DIRECTHL);
                        pos += qwCount * 16u;
                        continue;
                    }
            }

            if (qwCount > 0)
            {
                const bool directHl = (opcode == VIF_DIRECTHL);
                uint32_t payloadPos = pos;
                uint32_t payloadQw = qwCount;
                // [legendia] An IMAGE tag sent in an earlier DIRECT takes its data from this DIRECT's payload
                // (e.g. Legendia's movie strips: DIRECT 6 = A+D + IMAGE tag, then DIRECT 0x500 = pixels).
                if (m_vif1PendingPath2ImageQwc != 0u && !m_vif1PendingPath2ImageRaw)
                {
                    const uint32_t imageQw = std::min<uint32_t>(m_vif1PendingPath2ImageQwc, payloadQw);
                    std::vector<uint8_t> imagePacket(16u + static_cast<size_t>(imageQw) * 16u, 0u);
                    const uint64_t imageTag =
                        static_cast<uint64_t>(imageQw & 0x7FFFu) |
                        ((m_vif1PendingPath2ImageQwc == imageQw) ? (1ull << 15) : 0ull) |
                        (static_cast<uint64_t>(kGifFmtImage) << 58);
                    std::memcpy(imagePacket.data(), &imageTag, sizeof(imageTag));
                    std::memcpy(imagePacket.data() + 16u, data + payloadPos, static_cast<size_t>(imageQw) * 16u);
                    vif1SubmitPath2(imagePacket.data(), static_cast<uint32_t>(imagePacket.size()), m_vif1PendingPath2DirectHl, true);
                    m_vif1PendingPath2ImageQwc -= imageQw;
                    if (m_vif1PendingPath2ImageQwc == 0u)
                        m_vif1PendingPath2DirectHl = false;
                    payloadPos += imageQw * 16u;
                    payloadQw -= imageQw;
                }

                if (payloadQw > 0u)
                {
                    vif1SubmitPath2(data + payloadPos, payloadQw * 16, directHl, false);

                    const uint32_t pendingImageQw = pendingGifImageQwc(data + payloadPos, payloadQw * 16u);
                    if (pendingImageQw != 0u)
                    {
                        m_vif1PendingPath2ImageQwc = pendingImageQw;
                        m_vif1PendingPath2DirectHl = directHl;
                        // Only a DIRECT cut short by the end of the transfer continues raw.
                        m_vif1PendingPath2ImageRaw = truncated;
                    }
                }
            }

            pos += qwCount * 16;
            if (truncated)
            {
                pos = sizeBytes;
                break;
            }
            continue;
        }
        else
        {
            // [legendia] debug: PS2X_VIF_DUMP_BAD=1 dumps the stream at the first unknown VIFcode
            static int s_badDumps = 0;
            if (std::getenv("PS2X_VIF_DUMP_BAD") && s_badDumps < 2)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "vif_bad_%d.bin", s_badDumps++);
                if (FILE *f = std::fopen(name, "wb"))
                {
                    std::fwrite(data, 1, sizeBytes, f);
                    std::fclose(f);
                }
                std::fprintf(stderr, "[vif-bad] %s: unknown cmd 0x%08x at pos 0x%x; recent:", name, cmd, pos - 4);
                for (uint32_t k = 8; k > 0; --k)
                {
                    const uint32_t i = (s_recentIdx - k) & 7;
                    std::fprintf(stderr, " [0x%x:%08x]", s_recentPos[i], s_recentCmd[i]);
                }
                std::fputc(10, stderr);
            }
            continue;
        }
    }
    if (m_vifLearn.active)
        vifPacketLearned(data, sizeBytes, pos);
    if (m_vifSpans)
    {
        ++m_vifChain;
        static const bool s_log = std::getenv("PS2X_VIF_PACKET_LOG") != nullptr;
        static uint64_t s_calls = 0;
        if (s_log && (++s_calls % 600u) == 0u)
        {
            std::fprintf(stderr, "[vif packets] hits=%llu (%llu bytes) learned=%llu not usable=%llu keys=%zu held=%zu KB\n",
                         (unsigned long long)m_vifPacketStats[0], (unsigned long long)m_vifPacketStats[3], (unsigned long long)m_vifPacketStats[1],
                         (unsigned long long)m_vifPacketStats[2], m_vifPackets.size(), m_vifPacketBytes >> 10);
            m_vifPacketStats[0] = m_vifPacketStats[1] = m_vifPacketStats[2] = m_vifPacketStats[3] = 0u;
            std::fprintf(stderr, "[vif packets] model block heads: as one op=%llu decoded as VIF=%llu\n", (unsigned long long)m_vifModelHeadStats[0],
                         (unsigned long long)m_vifModelHeadStats[1]);
            m_vifModelHeadStats[0] = m_vifModelHeadStats[1] = 0u;
            std::fprintf(stderr, "[vif packets] known by version, bytes not read=%llu (%llu bytes) decoded alone=%llu brought back=%llu\n", (unsigned long long)m_vifLeftStats[0],
                         (unsigned long long)m_vifLeftStats[1], (unsigned long long)m_vifLeftStats[2], (unsigned long long)m_vifLeftStats[3]);
            for (uint64_t &v : m_vifLeftStats)
                v = 0u;
            std::fprintf(stderr, "[vif packets] image packets sent by address=%llu (%llu bytes) kept anew=%llu held=%zu KB\n", (unsigned long long)m_gifKeptStats[0],
                         (unsigned long long)m_gifKeptStats[1], (unsigned long long)m_gifKeptStats[2], m_gifKeptBytes >> 10);
            for (uint64_t &v : m_gifKeptStats)
                v = 0u;
            // (stage B's counts, read without a lock: for the log only)
            std::fprintf(stderr, "[vif packets] meshes held=%llu replaced unwritten=%llu written: program=%llu unpack=%llu next mesh=%llu unstaged=%llu EE=%llu flush=%llu at once=%llu\n",
                         (unsigned long long)m_vu1MeshStats[0], (unsigned long long)m_vu1MeshStats[1], (unsigned long long)m_vu1MeshStats[2],
                         (unsigned long long)m_vu1MeshStats[3], (unsigned long long)m_vu1MeshStats[4], (unsigned long long)m_vu1MeshStats[5],
                         (unsigned long long)m_vu1MeshStats[6], (unsigned long long)m_vu1MeshStats[7], (unsigned long long)m_vu1MeshStats[9]);
            for (uint64_t &v : m_vu1MeshStats)
                v = 0u;
            // (This map is stage B's: read here only when the log is on, and only roughly right.)
            std::string progs;
            for (const auto &kv : m_vu1MeshPrograms)
                progs += " 0x" + std::to_string(kv.first & 0x7FFFFFFFu) + (kv.first >> 31 ? "(late)" : "") + ":" + std::to_string(kv.second);
            std::fprintf(stderr, "[vif packets] programs (start address, decimal) that had held meshes written:%s\n", progs.c_str());
        }
    }
}
