#pragma once

#include <cstdint>

// [legendia] Host input for the emulated DualShock 2 on SIO2 port 0.
// The runtime fills this once per frame from the keyboard/gamepad; the IOP pad emulation reads it on every poll.
namespace ps2x::iop
{
    struct HostPadState
    {
        uint16_t buttons = 0xFFFFu; // active low, DualShock 2 order (byte 0 = SELECT..LEFT, byte 1 = L2..SQUARE)
        uint8_t rx = 0x80u;
        uint8_t ry = 0x80u;
        uint8_t lx = 0x80u;
        uint8_t ly = 0x80u;
    };

    void setHostPadState(const HostPadState &state) noexcept;
    HostPadState hostPadState() noexcept;

    // [legendia] Called with the state on every read by the emulated pad, i.e. what the game sees at that moment;
    // the runtime records it there or replaces it with a recording (PS2X_PAD_RECORD / PS2X_PAD_REPLAY).
    using HostPadHook = void (*)(HostPadState &state);
    void setHostPadHook(HostPadHook hook) noexcept;

    // [legendia] The vibration the game asks for, as it stands now: the small motor (on or off) and the large one's
    // strength (0-255). The pad service sets it when the game does; the host's window loop gives it to the PC's
    // controller. Nothing the game reads depends on it.
    struct HostPadRumble
    {
        bool small = false;
        uint8_t large = 0u;
    };
    void setHostPadRumble(HostPadRumble rumble) noexcept;
    HostPadRumble hostPadRumble() noexcept;

    // [legendia] The pad read when the game reads it. A PS2's pad driver looks at the controller once a vblank and
    // leaves the state in a buffer, which the game reads when its frame gets there: up to a vblank old, and at 120
    // pictures a second two frames read the same state. With this on, the game's own read (its scePad2Read) is the
    // moment the player's input is looked at, and the state goes straight into the buffer the game is about to read.
    // Off: once a vblank, as a recording made that way needs to play back as it was.
    void setPadReadsByGame(bool on) noexcept;
    bool padReadsByGame() noexcept;
    struct PadReadNow
    {
        uint32_t eeAddress = 0u; // the buffer of the game's this state goes into
        const uint8_t *bytes = nullptr;
        uint32_t size = 0u;
    };
    // The pad service's answer (EE thread): false when there is nothing to write (no open port, or the mode is off).
    void setPadReader(bool (*reader)(void *self, PadReadNow &out), void *self) noexcept;
    bool padReadNow(PadReadNow &out) noexcept;

    // [legendia] Debug (PS2X_PAD_LAT_LOG=1): how old the player's input is when the game reads it. The host loop moves
    // the right stick a little (inside the game's dead zone) at times of its own and notes when each value was due;
    // the game's read prints the age of every new value it sees.
    void setPadLatencyMark(uint8_t value, int64_t dueNs) noexcept;
    int64_t padLatencyMark(uint8_t value) noexcept; // 0: not noted
}
