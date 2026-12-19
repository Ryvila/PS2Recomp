// [legendia] PC Settings: our texts written into guest memory, and the help registry.
#include "texts.h"

namespace legendia::pc_settings
{
    void writeTexts(uint8_t *rdram, PS2Runtime *runtime)
    {
        if (s_textAt[0] != 0u)
            return;
        uint32_t bytes = 0;
        for (const char *t : kTexts)
            bytes += static_cast<uint32_t>((std::strlen(t) + 1u) * 2u + 2u) & ~3u;
        uint32_t at = runtime->guestMalloc(bytes + 16u, 16u);
        for (uint32_t n = 0; n < kTxtCount; ++n)
        {
            s_textAt[n] = at;
            for (const char *c = kTexts[n]; *c; ++c)
            {
                const uint8_t ch = static_cast<uint8_t>(*c);
                wr16(rdram, at, ch == ' ' ? 0x3000u : static_cast<uint16_t>(0xFF00u + (ch - 0x20u)));
                at += 2u;
            }
            wr16(rdram, at, 0u);
            at = (at + 2u + 3u) & ~3u;
        }
    }

    void setRegistryValue(uint8_t *rdram, uint32_t registry, uint32_t key, uint32_t value)
    {
        const uint32_t base = rd32(rdram, registry);
        for (uint32_t i = 0; i < 16u; ++i)
            if (rd32(rdram, base + i * 0x10u + 4u) == key)
            {
                wr32(rdram, base + i * 0x10u + 0xCu, value);
                return;
            }
    }
} // namespace legendia::pc_settings
