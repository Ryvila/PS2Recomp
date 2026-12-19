#pragma once
// [legendia] Frame interpolation's shadow pipeline on its own thread (see legendia/frame_interpolation.h).
//
// The shadow VU1 used to run after every real program on the VIF1 feed thread, which doubled that thread's work and
// made it the bottleneck (the battle intro fell to 48 vblanks/s). Now the feed thread only posts the shadow's work, in
// stream order, to a worker that owns the shadow VU1 and its data memory: its UNPACKs, its program runs, the GS
// packets both GSs get (so the shadow GS sees them in the same order relative to the shadow VU1's output) and the end
// of each chain. The worker sends everything to the shadow GS.
#include <cstdint>
#include <functional>

#include "runtime/ps2_memory.h"

class GS;
class PS2Memory;
class VU1Interpreter;
struct VU1State;

namespace legendia_shadow
{
    struct Context
    {
        uint8_t *mem;          // the shadow VU1's data memory
        VU1Interpreter *vu;    // the shadow VU1
        GS *gs;
        PS2Memory *memory;
        uint8_t *code;         // VU1 code memory (shared with the real VU1)
    };

    // Starts the worker (frame interpolation with a shadow GS only). Returns whether the pipeline runs.
    bool start(GS &gs, PS2Memory &memory, uint8_t *vuCode);
    bool active();

    // Queues work for the worker, in order.
    void post(std::function<void(Context &)> work);

    // An UNPACK into the shadow VU1's memory (feed thread): collected and sent with the next program run (or any other
    // queued work), so the feed thread posts one job per program instead of one per UNPACK.
    using UnpackFn = void (*)(uint8_t *, VIFRegisters &, const uint8_t *, uint32_t, uint32_t, const uint8_t *, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool);
    void unpack(UnpackFn fn, const VIFRegisters &regs, const uint8_t *src, uint32_t bytes, uint32_t writeVectorCount,
                uint32_t sourceVectorCount, uint32_t bytesPerVector, uint32_t cl, uint32_t wl, uint32_t vuAddr, bool zeroExtend);

    // Sends what this thread has collected (end of a feed job).
    void flush();

    // A GS packet for both GSs (backend, any thread): queued so the shadow GS gets it in stream order.
    void passThrough(const uint8_t *data, uint32_t sizeBytes);

    // A VIF1 chain starts (feed thread): the shadow memory takes the real VU1's data memory.
    void chainStart(const uint8_t *realVuData);
    // Before the first program of a chain (feed thread): the shadow VU1 takes the real one's registers.
    void syncState(const VU1State &state);
    // A program (MSCAL: resume = false) or its continuation (MSCNT) on the shadow VU1.
    void run(uint32_t startPC, uint32_t top, uint32_t itop, bool resume, bool dBit, bool tBit);
    // The shadow work of chain `id` is all queued (feed thread).
    void chainEnd(uint64_t id);
}
