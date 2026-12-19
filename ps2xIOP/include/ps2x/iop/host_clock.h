#pragma once

#include <ctime>

// [legendia] The PS2's real-time clock, emulated: one start time (the host's clock when the game starts, or the
// time stored in a pad recording when one is replayed) plus the guest time since then. Everything the game can read
// as a date (sceCdReadClock on the EE and the IOP, memory card stamps) comes from here, so a replay sees the same
// dates and the clock runs in guest time, not host time. The runtime installs the source; without one it is the
// host clock.
namespace ps2x::iop
{
    using GuestClockFn = std::time_t (*)();
    void setGuestClock(GuestClockFn fn) noexcept;
    std::time_t guestNow() noexcept;

    // [legendia] Told of every read of the disc as it is asked for (the first sector and how many), on the thread
    // that reads: the runtime starts loading what the game showed after that read the last time (a texture pack's
    // images, gs/pc/texpack/preload.cpp). Must return at once.
    using DiscReadFn = void (*)(unsigned lsn, unsigned sectors);
    void setDiscReadHook(DiscReadFn fn) noexcept;
    void discReadHook(unsigned lsn, unsigned sectors) noexcept; // (the drive's call)
}
