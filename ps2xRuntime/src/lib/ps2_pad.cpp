#include "runtime/ps2_pad.h"
#include "ps2_host_backend.h"
#include "runtime/host/host_sdl3.h" // [legendia] PS2X_* input macros (SDL3 host or raylib)
#include <cstring>
#include <atomic>

namespace
{
    constexpr uint8_t kPadAnalogMarker = 0x73;
    constexpr uint8_t kPadStickCenter = 0x80;

    constexpr uint16_t PAD_LEFT = 0x0080u;
    constexpr uint16_t PAD_DOWN = 0x0040u;
    constexpr uint16_t PAD_RIGHT = 0x0020u;
    constexpr uint16_t PAD_UP = 0x0010u;
    constexpr uint16_t PAD_START = 0x0008u;
    constexpr uint16_t PAD_R3 = 0x0004u;
    constexpr uint16_t PAD_L3 = 0x0002u;
    constexpr uint16_t PAD_SELECT = 0x0001u;
    constexpr uint16_t PAD_SQUARE = 0x8000u;
    constexpr uint16_t PAD_CROSS = 0x4000u;
    constexpr uint16_t PAD_CIRCLE = 0x2000u;
    constexpr uint16_t PAD_TRIANGLE = 0x1000u;
    constexpr uint16_t PAD_R1 = 0x0800u;
    constexpr uint16_t PAD_L1 = 0x0400u;
    constexpr uint16_t PAD_R2 = 0x0200u;
    constexpr uint16_t PAD_L2 = 0x0100u;
}

// [legendia] Scripted presses (PS2X_AUTOPAD), merged into every pad read; set by the present loop.
static std::atomic<uint16_t> g_legendiaScriptedPress{0};
void legendiaSetScriptedPadPress(uint16_t pressedMask) { g_legendiaScriptedPress.store(pressedMask, std::memory_order_relaxed); }

bool PSPadBackend::readState(int /*port*/, int /*slot*/, uint8_t *data, size_t size)
{
    if (!data || size < 32)
        return false;

    std::memset(data, 0, 32);
    data[0] = 0x01;
    data[1] = kPadAnalogMarker;
    data[2] = 0xFF;
    data[3] = 0xFF;
    data[4] = data[5] = data[6] = data[7] = kPadStickCenter;

    uint16_t btns = 0xFFFFu;
    constexpr int kGamepad = 0;
    const bool useGamepad = PS2X_IS_GAMEPAD_AVAILABLE(kGamepad);
    auto clearBit = [&btns](uint16_t mask)
    { btns &= ~mask; };

    if (useGamepad)
    {
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_UP))
            clearBit(PAD_UP);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_DOWN))
            clearBit(PAD_DOWN);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_LEFT))
            clearBit(PAD_LEFT);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_RIGHT))
            clearBit(PAD_RIGHT);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_DOWN))
            clearBit(PAD_CROSS);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_RIGHT))
            clearBit(PAD_CIRCLE);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_LEFT))
            clearBit(PAD_SQUARE);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_UP))
            clearBit(PAD_TRIANGLE);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_1))
            clearBit(PAD_L1);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_1))
            clearBit(PAD_R1);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_2))
            clearBit(PAD_L2);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_2))
            clearBit(PAD_R2);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_MIDDLE_RIGHT))
            clearBit(PAD_START);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_MIDDLE_LEFT))
            clearBit(PAD_SELECT);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_LEFT_THUMB))
            clearBit(PAD_L3);
        if (PS2X_IS_GAMEPAD_BUTTON_DOWN(kGamepad, GAMEPAD_BUTTON_RIGHT_THUMB))
            clearBit(PAD_R3);

        float lx = PS2X_GET_GAMEPAD_AXIS(kGamepad, GAMEPAD_AXIS_LEFT_X);
        float ly = PS2X_GET_GAMEPAD_AXIS(kGamepad, GAMEPAD_AXIS_LEFT_Y);
        float rx = PS2X_GET_GAMEPAD_AXIS(kGamepad, GAMEPAD_AXIS_RIGHT_X);
        float ry = PS2X_GET_GAMEPAD_AXIS(kGamepad, GAMEPAD_AXIS_RIGHT_Y);
        data[6] = static_cast<uint8_t>(128 + lx * 127);
        data[7] = static_cast<uint8_t>(128 + ly * 127);
        data[4] = static_cast<uint8_t>(128 + rx * 127);
        data[5] = static_cast<uint8_t>(128 + ry * 127);
    }
    else
    {
        if (PS2X_IS_KEY_DOWN(KEY_UP) || PS2X_IS_KEY_DOWN(KEY_W))
            clearBit(PAD_UP);
        if (PS2X_IS_KEY_DOWN(KEY_DOWN) || PS2X_IS_KEY_DOWN(KEY_S))
            clearBit(PAD_DOWN);
        if (PS2X_IS_KEY_DOWN(KEY_LEFT) || PS2X_IS_KEY_DOWN(KEY_A))
            clearBit(PAD_LEFT);
        if (PS2X_IS_KEY_DOWN(KEY_RIGHT) || PS2X_IS_KEY_DOWN(KEY_D))
            clearBit(PAD_RIGHT);
        if (PS2X_IS_KEY_DOWN(KEY_X) || PS2X_IS_KEY_DOWN(KEY_SPACE))
            clearBit(PAD_CROSS);
        if (PS2X_IS_KEY_DOWN(KEY_C) || PS2X_IS_KEY_DOWN(KEY_ESCAPE))
            clearBit(PAD_CIRCLE);
        if (PS2X_IS_KEY_DOWN(KEY_Z) || PS2X_IS_KEY_DOWN(KEY_KP_0))
            clearBit(PAD_SQUARE);
        if (PS2X_IS_KEY_DOWN(KEY_V) || PS2X_IS_KEY_DOWN(KEY_KP_1))
            clearBit(PAD_TRIANGLE);
        if (PS2X_IS_KEY_DOWN(KEY_Q))
            clearBit(PAD_L1);
        if (PS2X_IS_KEY_DOWN(KEY_E))
            clearBit(PAD_R1);
        if (PS2X_IS_KEY_DOWN(KEY_LEFT_SHIFT))
            clearBit(PAD_L2);
        if (PS2X_IS_KEY_DOWN(KEY_RIGHT_SHIFT))
            clearBit(PAD_R2);
        if (PS2X_IS_KEY_DOWN(KEY_ENTER))
            clearBit(PAD_START);
        if (PS2X_IS_KEY_DOWN(KEY_TAB))
            clearBit(PAD_SELECT);
    }

    btns &= static_cast<uint16_t>(~g_legendiaScriptedPress.load(std::memory_order_relaxed));
    data[2] = static_cast<uint8_t>(btns & 0xFF);
    data[3] = static_cast<uint8_t>(btns >> 8);
    return true;
}
