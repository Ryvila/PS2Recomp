// [legendia] The VIF1 chain of a 3D frame put together the PC's way (journal/ee-runtime.md "The VIF1 chain in a loop of
// its own").
//
// The general walk (ps2_io_registers.cpp, writeIORegister) does every channel, the scratchpad, interrupts, stalls, the debug
// switches and frame interpolation, with its state on the stack. Of a crowd frame's 27,000 tags all but the last are
// plain CNT, REF, NEXT, CALL and RET tags in RAM: this loop takes those, with its state in registers, and stops before
// the first tag that is anything else, which the general walk then takes. The transfer is the same, byte for byte and
// span for span. PS2X_VIF1_CHAIN_FAST=0: the general walk for every tag, as before.
//
// A list CALLed before in the same chain (a material's registers, called from every block drawn with it: of a crowd
// frame's 2,850 CALLs 2,150 go to 220 lists) is not walked again: the bytes it gave stand in the transfer already, and
// the transfer refers to them there. The EE does not run while the chain is walked, so the list is the same.
#include "runtime/ps2_memory.h"
#include "runtime/ps2_dma_mirror.h"
#include "gs/pc/model/model_item.h"

#include <cstring>
#include <immintrin.h>

void PS2Memory::walkVif1Chain(Vif1Walk &walk, DmaBytes &out, uint64_t kick)
{
    static const bool s_lists = []() { const char *v = std::getenv("PS2X_DMA_CALL_LISTS"); return !v || std::atoi(v) != 0; }();
    if (m_calledLists.empty())
        m_calledLists.resize(kCalledLists);
    const uint8_t *const ram = m_rdram;
    DmaMirror &mirror = *m_dmaMirror;
    uint32_t tagAddr = walk.tagAddr, asr0 = walk.asr0, asr1 = walk.asr1, asp = walk.asp, tags = walk.tags, upper = walk.lastTagUpper;
    uint32_t copied = 0u;
    CalledList *open = nullptr; // the list being walked for the first time in this chain
    size_t openRefs = 0u;
    // The room every step below may use: 48 bytes of tags, 128 of data, and 32 that a copy may write past its end.
    constexpr size_t kRoom = 256u;
    // n bytes (at most 136) in 32-byte pieces: reads and writes up to 31 bytes more (inside RAM: kLast).
    constexpr uint32_t kLast = PS2_RAM_SIZE - 256u;
    auto copy = [](uint8_t *d, const uint8_t *s, uint32_t n)
    {
        for (uint32_t o = 0; o < n; o += 32u)
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + o), _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + o)));
    };
    // A REF's data, or data behind its tag too long for the copy above.
    auto data = [&](uint32_t src, uint32_t bytes)
    {
        if (bytes >= 64u)
            out.noteSpan(src, bytes); // (the VIF1 stage's packet cache)
        if (bytes < kMirrorMinBytes)
        {
            copy(out.room(kRoom), ram + src, bytes);
            out.took(bytes);
            copied += bytes;
            return;
        }
        uint64_t version = 0u;
        if (const uint8_t *ref = mirror.lookup(src, bytes, kick, version))
        {
            out.spanIsRef(version);
            out.appendRef(ref, bytes);
            return;
        }
        out.append(ram + src, bytes);
        copied += bytes;
    };
    while (tags < walk.maxTags && tagAddr <= kLast)
    {
        const uint8_t *const tp = ram + tagAddr;
        uint64_t tag;
        std::memcpy(&tag, tp, 8);
        const uint32_t lo = static_cast<uint32_t>(tag), addr = static_cast<uint32_t>(tag >> 32), bytes = (lo & 0xFFFFu) * 16u, id = lo >> 28;
        if (id == 3u) // REF
        {
            if (addr > kLast || bytes > kLast - addr)
                break;
            // A model block's head (ps2_memory.h DmaBytes::kSpanModelHead): three tags in one step, as in the general walk.
            uint32_t w[12];
            if (bytes == 96u && walk.modelHead &&
                (std::memcpy(w, tp, sizeof(w)), w[2] == 0u && w[3] == 0x6C0681EDu && w[4] == 0x10000000u && w[6] == 0x6E01C1F3u &&
                                                    (w[8] & 0xFFFF0000u) == 0x30000000u && (w[10] & 0xFFFF8000u) == 0x60018000u))
            {
                const uint32_t mesh = w[9], meshBytes = (w[8] & 0xFFFFu) * 16u;
                if (mesh > kLast || meshBytes > kLast - mesh)
                    break;
                out.noteModelHead(addr);
                uint8_t *const d = out.room(kRoom);
                std::memcpy(d, w + 2, 8);
                copy(d + 8, ram + addr, 96u);
                std::memcpy(d + 104, w + 6, 8);
                std::memcpy(d + 112, w + 10, 8);
                out.took(120u);
                copied += 96u;
                if (meshBytes != 0u)
                    data(mesh, meshBytes);
                tagAddr += 48u;
                tags += 3u;
                upper = w[8] >> 16;
                continue;
            }
            std::memcpy(out.room(kRoom), tp + 8, 8);
            out.took(8u);
            if (bytes != 0u)
                data(addr, bytes);
            tagAddr += 16u;
            ++tags;
            upper = lo >> 16;
            continue;
        }
        // The data stands behind the tag.
        if (id != 1u && id != 2u && id != 5u && id != 6u)
            break; // (END, REFE, REFS, an interrupt bit: the general walk's)
        if (bytes > kLast - tagAddr || ((id == 2u || id == 5u) && addr > kLast) || (id == 6u && asp == 0u))
            break;
        uint32_t mark;
        if (id == 1u && (std::memcpy(&mark, tp + 8, 4), mark == ps2x::model::kItemMark))
        {
            takeModelItem(tagAddr, out, kick);
            ++tags;
            upper = lo >> 16;
            tagAddr += 16u + bytes;
            continue;
        }
        if (bytes < kMirrorMinBytes)
        {
            copy(out.room(kRoom), tp + 8, 8u + bytes);
            out.took(8u + bytes);
            copied += bytes;
        }
        else
        {
            std::memcpy(out.room(kRoom), tp + 8, 8);
            out.took(8u);
            data(tagAddr + 16u, bytes);
        }
        ++tags;
        upper = lo >> 16;
        const uint32_t after = tagAddr + 16u + bytes;
        if (id == 1u) // CNT
            tagAddr = after;
        else if (id == 2u) // NEXT
            tagAddr = addr;
        else if (id == 5u) // CALL
        {
            open = nullptr;
            tagAddr = addr;
            if (asp != 0u)
            {
                if (asp == 1u)
                    asr1 = after;
                asp = 2u;
                continue;
            }
            CalledList &l = m_calledLists[((addr >> 4) * 0x9E3779B1u) >> 22]; // (10 bits: kCalledLists)
            if (l.chain == kick && l.ea == addr)
            {
                out.repeat(l.at, l.bytes, l.from, l.span, l.spans);
                tags += l.tags;
                upper = l.lastTagUpper;
                asr0 = after; // (as the CALL and the RET leave it)
                tagAddr = after;
                ++walk.repeated;
                continue;
            }
            asr0 = after;
            asp = 1u;
            if (!s_lists)
                continue;
            open = &l;
            l.chain = 0u;
            l.ea = addr;
            l.at = out.ownedSize();
            l.from = static_cast<uint32_t>(out.size());
            l.span = static_cast<uint32_t>(out.spanCount());
            l.tags = tags;
            openRefs = out.refCount();
        }
        else // RET
        {
            tagAddr = asp == 2u ? asr1 : asr0;
            --asp;
            if (open)
            {
                CalledList &l = *open;
                open = nullptr;
                l.bytes = static_cast<uint32_t>(out.ownedSize() - l.at);
                l.spans = static_cast<uint32_t>(out.spanCount()) - l.span;
                l.tags = tags - l.tags;
                l.lastTagUpper = upper;
                if (out.refCount() == openRefs) // (a reference among its bytes: walked each time)
                    l.chain = kick;
            }
        }
    }
    mirror.countCopy(copied);
    walk.tagAddr = tagAddr;
    walk.asr0 = asr0;
    walk.asr1 = asr1;
    walk.asp = asp;
    walk.tags = tags;
    walk.lastTagUpper = upper;
}
