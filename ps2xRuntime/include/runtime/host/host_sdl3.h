#pragma once

// [legendia] docs/plan.md phase 1c: the desktop host on SDL3 (window, events, keyboard, gamepad) instead of raylib, so the
// GPU GS (paraLLEl-GS) can present to its own Vulkan swapchain. Keys, gamepad buttons and axes are named with raylib's
// constants (KEY_*, GAMEPAD_BUTTON_*, GAMEPAD_AXIS_*) so the pad code reads the same on every platform; see the
// PS2X_* input macros below.

#include <cstdint>

namespace host
{
    // Creates the window (hidden when headless) and initialises SDL video, events and gamepads.
    bool init(const char *title, int width, int height, bool headless);
    void shutdown();
    // Pumps window and input events; false once the window was closed.
    bool pumpEvents();
    // The SDL_Window (for the Vulkan surface), or null.
    void *window();
    bool headless();
    // Window client size in pixels.
    void windowSize(int &width, int &height);
    // [legendia] The window's size after the player changed it (false while it is as it opened), for legendia.ini.
    bool userWindowSize(int &width, int &height);
    // [legendia] The primary display before a window exists: the usable area a window's client fits in (without the
    // taskbar and the window's frame) and the whole screen.
    bool displaySize(int &usableWidth, int &usableHeight, int &screenWidth, int &screenHeight);

    bool isWindowReady();
    bool isKeyDown(int raylibKey);
    bool isKeyPressed(int raylibKey); // went down since the previous pumpEvents
    bool isGamepadAvailable(int index);
    bool isGamepadButtonDown(int index, int raylibButton);
    float getGamepadAxisMovement(int index, int raylibAxis);

    // Software GS: shows an RGBA8 frame with SDL's renderer (the GPU GS presents itself). Scales like the raylib host:
    // every mode at 640 logical width, aspect kept, centred.
    void presentCpuFrame(const uint8_t *rgba, uint32_t width, uint32_t height);
}

#if PS2X_HOST_SDL3
#define PS2X_IS_KEY_DOWN host::isKeyDown
#define PS2X_IS_KEY_PRESSED host::isKeyPressed
#define PS2X_IS_GAMEPAD_AVAILABLE host::isGamepadAvailable
#define PS2X_IS_GAMEPAD_BUTTON_DOWN host::isGamepadButtonDown
#define PS2X_GET_GAMEPAD_AXIS host::getGamepadAxisMovement
#define PS2X_IS_WINDOW_READY host::isWindowReady
#else
#define PS2X_IS_KEY_DOWN IsKeyDown
#define PS2X_IS_KEY_PRESSED IsKeyPressed
#define PS2X_IS_GAMEPAD_AVAILABLE IsGamepadAvailable
#define PS2X_IS_GAMEPAD_BUTTON_DOWN IsGamepadButtonDown
#define PS2X_GET_GAMEPAD_AXIS GetGamepadAxisMovement
#define PS2X_IS_WINDOW_READY IsWindowReady
#endif
