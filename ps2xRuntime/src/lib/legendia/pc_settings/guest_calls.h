#pragma once
// [legendia] PC Settings: EE RAM access and calls of the game's own (recompiled) functions from a hook.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

extern int g_legendiaNoYield; // ps2_runtime.cpp

namespace legendia::pc_settings
{
    // Guest memory (EE RAM) without the generated code's access checks.
    inline uint32_t rd32(const uint8_t *rdram, uint32_t address)
    {
        uint32_t value = 0;
        std::memcpy(&value, rdram + (address & (PS2_RAM_SIZE - 4u)), 4);
        return value;
    }

    inline uint16_t rd16(const uint8_t *rdram, uint32_t address)
    {
        uint16_t value = 0;
        std::memcpy(&value, rdram + (address & (PS2_RAM_SIZE - 2u)), 2);
        return value;
    }

    inline void wr32(uint8_t *rdram, uint32_t address, uint32_t value)
    {
        std::memcpy(rdram + (address & (PS2_RAM_SIZE - 4u)), &value, 4);
    }

    inline void wr16(uint8_t *rdram, uint32_t address, uint16_t value)
    {
        std::memcpy(rdram + (address & (PS2_RAM_SIZE - 2u)), &value, 2);
    }

    // ---- Calling the game's functions from a hook -------------------------------------------------------------
    // The context is saved and restored around the calls; the callee runs on the guest stack below the hooked
    // function's, returns to kReturnPc and never yields (g_legendiaNoYield), so the C++ caller sees it finish.
    constexpr uint32_t kReturnPc = 0x00000008u;

    inline uint64_t arg(int32_t v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); }

    // Two ints in one register (the game's packed positions: x low, y high).
    inline uint64_t xy(int32_t x, int32_t y) { return static_cast<uint64_t>(static_cast<uint32_t>(x)) | (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 32); }

    class GuestCalls
    {
    public:
        GuestCalls(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
            : m_rdram(rdram), m_ctx(ctx), m_runtime(runtime), m_saved(*ctx)
        {
            // 0x400 bytes of scratch (structs passed by pointer) below the current stack, the callee's stack below.
            m_scratch = (GPR_U32(ctx, 29) - 0x400u) & ~0xFu;
            m_scratchUsed = 0;
        }
        ~GuestCalls() { *m_ctx = m_saved; }

        // Guest memory for a struct passed by pointer (16-byte aligned), valid while this object lives.
        uint32_t scratch(uint32_t bytes)
        {
            const uint32_t at = m_scratch + m_scratchUsed;
            m_scratchUsed += (bytes + 15u) & ~15u;
            return at;
        }

        void resetScratch() { m_scratchUsed = 0; }

        // Integer arguments in a0-a3, t0-t3 (64-bit registers: a 32-bit value is passed sign-extended, see arg()).
        uint32_t call(uint32_t function, std::initializer_list<uint64_t> args, std::initializer_list<float> fargs = {})
        {
            static const int kArgRegs[8] = {4, 5, 6, 7, 8, 9, 10, 11};
            int i = 0;
            for (const uint64_t a : args)
            {
                SET_GPR_U64(m_ctx, kArgRegs[i], a);
                ++i;
            }
            int f = 12;
            for (const float a : fargs)
                m_ctx->f[f++] = a;
            SET_GPR_U32(m_ctx, 29, m_scratch - 0x40u);
            SET_GPR_U32(m_ctx, 31, kReturnPc);
            m_ctx->pc = function;
            PS2Runtime::RecompiledFunction fn = m_runtime->lookupFunction(function);
            ++g_legendiaNoYield;
            try
            {
                fn(m_rdram, m_ctx, m_runtime);
            }
            catch (...)
            {
                std::fprintf(stderr, "[pcsettings] call 0x%x: exception\n", function);
            }
            --g_legendiaNoYield;
            if (m_ctx->pc != kReturnPc)
                std::fprintf(stderr, "[pcsettings] call 0x%x did not return (pc 0x%x)\n", function, m_ctx->pc);
            return GPR_U32(m_ctx, 2);
        }

    private:
        uint8_t *m_rdram;
        R5900Context *m_ctx;
        PS2Runtime *m_runtime;
        R5900Context m_saved;
        uint32_t m_scratch;
        uint32_t m_scratchUsed;
    };
} // namespace legendia::pc_settings
