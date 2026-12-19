// [legendia] docs/plan.md phase 1c: desktop host on SDL3 (see host_sdl3.h).
#include <cstdlib>
#include "runtime/host/host_sdl3.h"

#include "raylib.h" // key, gamepad button and axis constants only

#include <SDL3/SDL.h>

#include "ps2x/iop/host_pad.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>

namespace
{
    SDL_Window *g_window = nullptr;
    SDL_Renderer *g_renderer = nullptr; // software GS presentation only
    SDL_Texture *g_texture = nullptr;
    int g_textureW = 0, g_textureH = 0;
    bool g_headless = false;
    SDL_Gamepad *g_gamepad = nullptr;

    // [legendia] The vibration the game asks for (ps2x/iop/host_pad.h), given to the controller when it changes. SDL
    // wants an end time for a vibration, so one that goes on is given again before it ends: if the game stops running,
    // the controller stops by itself. The PS2's large motor is the PC controller's low one, its small motor the
    // high one. Not while a recording plays (PS2X_PAD_REPLAY): the player is not playing then.
    constexpr uint32_t kRumbleMs = 400u, kRumbleAgainMs = 200u;
    uint32_t g_rumbleSent = 0u; // large in bits 0-7, small in bit 8
    uint64_t g_rumbleAt = 0u;   // SDL_GetTicks at the last send

    void sendRumble(bool again)
    {
        static const bool s_off = []() { const char *r = std::getenv("PS2X_PAD_REPLAY"); return r && r[0]; }();
        const ps2x::iop::HostPadRumble want = s_off ? ps2x::iop::HostPadRumble{} : ps2x::iop::hostPadRumble();
        const uint32_t v = static_cast<uint32_t>(want.large) | (want.small ? 0x100u : 0u);
        const uint64_t now = SDL_GetTicks();
        if (!g_gamepad || (v == g_rumbleSent && !again && (v == 0u || now - g_rumbleAt < kRumbleAgainMs)))
            return;
        SDL_RumbleGamepad(g_gamepad, static_cast<Uint16>(want.large * 257u), want.small ? 0xFFFFu : 0u, v == 0u ? 0u : kRumbleMs);
        g_rumbleSent = v;
        g_rumbleAt = now;
    }

    // Input as of the last pumpEvents, read from any thread (the pad code runs on the host loop and the EE thread).
    struct Snapshot
    {
        std::array<bool, SDL_SCANCODE_COUNT> keys{};
        std::array<bool, SDL_SCANCODE_COUNT> pressed{};
        bool gamepad = false;
        std::array<bool, SDL_GAMEPAD_BUTTON_COUNT> buttons{};
        std::array<float, SDL_GAMEPAD_AXIS_COUNT> axes{};
    };
    std::mutex g_inputMutex;
    Snapshot g_input;

    SDL_Scancode scancodeFor(int key)
    {
        if (key >= KEY_A && key <= KEY_Z)
            return static_cast<SDL_Scancode>(SDL_SCANCODE_A + (key - KEY_A));
        if (key >= KEY_ONE && key <= KEY_NINE)
            return static_cast<SDL_Scancode>(SDL_SCANCODE_1 + (key - KEY_ONE));
        if (key >= KEY_F1 && key <= KEY_F12)
            return static_cast<SDL_Scancode>(SDL_SCANCODE_F1 + (key - KEY_F1));
        if (key >= KEY_KP_1 && key <= KEY_KP_9)
            return static_cast<SDL_Scancode>(SDL_SCANCODE_KP_1 + (key - KEY_KP_1));
        switch (key)
        {
        case KEY_ZERO: return SDL_SCANCODE_0;
        case KEY_KP_0: return SDL_SCANCODE_KP_0;
        case KEY_SPACE: return SDL_SCANCODE_SPACE;
        case KEY_ESCAPE: return SDL_SCANCODE_ESCAPE;
        case KEY_ENTER: return SDL_SCANCODE_RETURN;
        case KEY_TAB: return SDL_SCANCODE_TAB;
        case KEY_BACKSPACE: return SDL_SCANCODE_BACKSPACE;
        case KEY_RIGHT: return SDL_SCANCODE_RIGHT;
        case KEY_LEFT: return SDL_SCANCODE_LEFT;
        case KEY_DOWN: return SDL_SCANCODE_DOWN;
        case KEY_UP: return SDL_SCANCODE_UP;
        case KEY_LEFT_SHIFT: return SDL_SCANCODE_LSHIFT;
        case KEY_RIGHT_SHIFT: return SDL_SCANCODE_RSHIFT;
        case KEY_LEFT_CONTROL: return SDL_SCANCODE_LCTRL;
        case KEY_RIGHT_CONTROL: return SDL_SCANCODE_RCTRL;
        case KEY_LEFT_ALT: return SDL_SCANCODE_LALT;
        case KEY_RIGHT_ALT: return SDL_SCANCODE_RALT;
        default: return SDL_SCANCODE_UNKNOWN;
        }
    }
}

// [legendia] legendia/pc_settings/: writes the window's size to legendia.ini (after the player changed it).
void legendiaRememberWindow();

namespace host
{
    namespace
    {
        int g_openedW = 0, g_openedH = 0; // [legendia] the window's size as it opened
        int g_userW = 0, g_userH = 0;     // and after the player changed it (0: unchanged)
    }
    bool userWindowSize(int &width, int &height)
    {
        if (g_userW <= 0 || g_userH <= 0)
            return false;
        width = g_userW;
        height = g_userH;
        return true;
    }
    bool displaySize(int &usableWidth, int &usableHeight, int &screenWidth, int &screenHeight)
    {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
            return false;
        const SDL_DisplayID display = SDL_GetPrimaryDisplay();
        SDL_Rect usable{}, bounds{};
        const bool ok = SDL_GetDisplayUsableBounds(display, &usable) && SDL_GetDisplayBounds(display, &bounds);
        if (ok)
        {
            usableWidth = usable.w - 16;  // window frame (as init)
            usableHeight = usable.h - 48; // title bar and frame
            screenWidth = bounds.w;
            screenHeight = bounds.h;
        }
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        return ok;
    }

    bool init(const char *title, int width, int height, bool headless)
    {
        g_headless = headless;
        std::fprintf(stderr, "[host] starting SDL (video, gamepad)\n");
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
        {
            std::fprintf(stderr, "[host] SDL_Init failed: %s\n", SDL_GetError());
            return false;
        }
        std::fprintf(stderr, "[host] SDL started (video driver %s)\n", SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "none");
        SDL_WindowFlags flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN;
        if (headless)
            flags |= SDL_WINDOW_HIDDEN;
        // [legendia] legendia.ini [graphics] window = WIDTHxHEIGHT (PS2X_WINDOW_SIZE), fullscreen = 1 (PS2X_FULLSCREEN).
        if (const char *size = std::getenv("PS2X_WINDOW_SIZE"))
        {
            int w = 0, h = 0;
            if (std::sscanf(size, "%dx%d", &w, &h) == 2 && w >= 320 && h >= 224)
            {
                width = w;
                height = h;
            }
        }
        // A window as large as the screen (window = 2560x1440 on a 2560x1440 display) covers the taskbar and looks
        // like fullscreen. Shrink it to the usable area, keeping its proportions; fullscreen = 1 or F11 gives the whole
        // screen.
        SDL_Rect usable{};
        bool haveUsable = false;
        if (!headless)
        {
            haveUsable = SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &usable);
            if (haveUsable)
            {
                const int maxW = usable.w - 16; // window frame
                const int maxH = usable.h - 48; // title bar and frame
                if (maxW > 0 && maxH > 0 && (width > maxW || height > maxH))
                {
                    const double scale = std::min(static_cast<double>(maxW) / width, static_cast<double>(maxH) / height);
                    width = static_cast<int>(width * scale);
                    height = static_cast<int>(height * scale);
                }
            }
        }
        if (std::getenv("PS2X_FULLSCREEN") && !headless)
            flags |= SDL_WINDOW_FULLSCREEN;
        g_window = SDL_CreateWindow(title, width, height, flags);
        g_openedW = width;
        g_openedH = height;
        if (!g_window)
        {
            std::fprintf(stderr, "[host] SDL_CreateWindow failed: %s\n", SDL_GetError());
            return false;
        }
        std::fprintf(stderr, "[host] window %dx%d\n", width, height);
        // Center the window with its frame inside the usable area (SDL centers the client area on the whole screen,
        // which can put the title bar above the top edge).
        if (haveUsable && (flags & SDL_WINDOW_FULLSCREEN) == 0)
        {
            int top = 0, left = 0, bottom = 0, right = 0;
            if (SDL_GetWindowBordersSize(g_window, &top, &left, &bottom, &right))
            {
                const int x = usable.x + std::max(0, (usable.w - width - left - right) / 2) + left;
                const int y = usable.y + std::max(0, (usable.h - height - top - bottom) / 2) + top;
                SDL_SetWindowPosition(g_window, x, y);
            }
        }
        return true;
    }

    void shutdown()
    {
        if (g_texture)
            SDL_DestroyTexture(g_texture);
        if (g_renderer)
            SDL_DestroyRenderer(g_renderer);
        if (g_gamepad)
        {
            SDL_RumbleGamepad(g_gamepad, 0u, 0u, 0u);
            SDL_CloseGamepad(g_gamepad);
        }
        if (g_window)
            SDL_DestroyWindow(g_window);
        g_texture = nullptr;
        g_renderer = nullptr;
        g_gamepad = nullptr;
        g_window = nullptr;
        SDL_Quit();
    }

    bool pumpEvents()
    {
        bool alive = true;
        SDL_Event e;
        std::array<bool, SDL_SCANCODE_COUNT> pressed{};
        while (SDL_PollEvent(&e))
        {
            switch (e.type)
            {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                if (alive && !g_headless)
                    legendiaRememberWindow();
                alive = false;
                break;
            case SDL_EVENT_WINDOW_RESIZED:
                // [legendia] The size the player gives the window is kept for the next start (not fullscreen's).
                if (g_window && !g_headless && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) == 0 &&
                    (e.window.data1 != g_openedW || e.window.data2 != g_openedH || g_userW != 0))
                {
                    g_userW = e.window.data1;
                    g_userH = e.window.data2;
                }
                break;
            case SDL_EVENT_KEY_DOWN:
                if (!e.key.repeat && e.key.scancode < SDL_SCANCODE_COUNT)
                    pressed[e.key.scancode] = true;
                // [legendia] F11 switches between window and fullscreen.
                if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F11 && g_window && !g_headless)
                    SDL_SetWindowFullscreen(g_window, (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) == 0);
                break;
            case SDL_EVENT_GAMEPAD_ADDED:
                if (!g_gamepad)
                {
                    g_gamepad = SDL_OpenGamepad(e.gdevice.which);
                    g_rumbleSent = 0u;
                }
                break;
            case SDL_EVENT_GAMEPAD_REMOVED:
                if (g_gamepad && SDL_GetGamepadID(g_gamepad) == e.gdevice.which)
                {
                    SDL_CloseGamepad(g_gamepad);
                    g_gamepad = nullptr;
                }
                break;
            default:
                break;
            }
        }

        sendRumble(false);

        Snapshot s;
        int count = 0;
        const bool *keys = SDL_GetKeyboardState(&count);
        for (int i = 0; i < std::min<int>(count, SDL_SCANCODE_COUNT); ++i)
            s.keys[i] = keys[i];
        s.pressed = pressed;
        if (g_gamepad)
        {
            s.gamepad = true;
            for (int b = 0; b < SDL_GAMEPAD_BUTTON_COUNT; ++b)
                s.buttons[b] = SDL_GetGamepadButton(g_gamepad, static_cast<SDL_GamepadButton>(b));
            for (int a = 0; a < SDL_GAMEPAD_AXIS_COUNT; ++a)
                s.axes[a] = static_cast<float>(SDL_GetGamepadAxis(g_gamepad, static_cast<SDL_GamepadAxis>(a))) / 32767.0f;
        }
        {
            std::lock_guard<std::mutex> lock(g_inputMutex);
            g_input = s;
        }
        return alive;
    }

    void *window() { return g_window; }
    bool headless() { return g_headless; }

    void windowSize(int &width, int &height)
    {
        width = height = 0;
        if (g_window)
            SDL_GetWindowSizeInPixels(g_window, &width, &height);
    }

    bool isWindowReady() { return g_window != nullptr; }

    bool isKeyDown(int key)
    {
        const SDL_Scancode sc = scancodeFor(key);
        std::lock_guard<std::mutex> lock(g_inputMutex);
        return sc != SDL_SCANCODE_UNKNOWN && g_input.keys[sc];
    }

    bool isKeyPressed(int key)
    {
        const SDL_Scancode sc = scancodeFor(key);
        std::lock_guard<std::mutex> lock(g_inputMutex);
        return sc != SDL_SCANCODE_UNKNOWN && g_input.pressed[sc];
    }

    bool isGamepadAvailable(int index)
    {
        std::lock_guard<std::mutex> lock(g_inputMutex);
        return index == 0 && g_input.gamepad;
    }

    bool isGamepadButtonDown(int index, int button)
    {
        std::lock_guard<std::mutex> lock(g_inputMutex);
        if (index != 0 || !g_input.gamepad)
            return false;
        switch (button)
        {
        case GAMEPAD_BUTTON_LEFT_FACE_UP: return g_input.buttons[SDL_GAMEPAD_BUTTON_DPAD_UP];
        case GAMEPAD_BUTTON_LEFT_FACE_DOWN: return g_input.buttons[SDL_GAMEPAD_BUTTON_DPAD_DOWN];
        case GAMEPAD_BUTTON_LEFT_FACE_LEFT: return g_input.buttons[SDL_GAMEPAD_BUTTON_DPAD_LEFT];
        case GAMEPAD_BUTTON_LEFT_FACE_RIGHT: return g_input.buttons[SDL_GAMEPAD_BUTTON_DPAD_RIGHT];
        case GAMEPAD_BUTTON_RIGHT_FACE_DOWN: return g_input.buttons[SDL_GAMEPAD_BUTTON_SOUTH];
        case GAMEPAD_BUTTON_RIGHT_FACE_RIGHT: return g_input.buttons[SDL_GAMEPAD_BUTTON_EAST];
        case GAMEPAD_BUTTON_RIGHT_FACE_LEFT: return g_input.buttons[SDL_GAMEPAD_BUTTON_WEST];
        case GAMEPAD_BUTTON_RIGHT_FACE_UP: return g_input.buttons[SDL_GAMEPAD_BUTTON_NORTH];
        case GAMEPAD_BUTTON_LEFT_TRIGGER_1: return g_input.buttons[SDL_GAMEPAD_BUTTON_LEFT_SHOULDER];
        case GAMEPAD_BUTTON_RIGHT_TRIGGER_1: return g_input.buttons[SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER];
        case GAMEPAD_BUTTON_LEFT_TRIGGER_2: return g_input.axes[SDL_GAMEPAD_AXIS_LEFT_TRIGGER] > 0.5f;
        case GAMEPAD_BUTTON_RIGHT_TRIGGER_2: return g_input.axes[SDL_GAMEPAD_AXIS_RIGHT_TRIGGER] > 0.5f;
        case GAMEPAD_BUTTON_MIDDLE_LEFT: return g_input.buttons[SDL_GAMEPAD_BUTTON_BACK];
        case GAMEPAD_BUTTON_MIDDLE_RIGHT: return g_input.buttons[SDL_GAMEPAD_BUTTON_START];
        case GAMEPAD_BUTTON_LEFT_THUMB: return g_input.buttons[SDL_GAMEPAD_BUTTON_LEFT_STICK];
        case GAMEPAD_BUTTON_RIGHT_THUMB: return g_input.buttons[SDL_GAMEPAD_BUTTON_RIGHT_STICK];
        default: return false;
        }
    }

    float getGamepadAxisMovement(int index, int axis)
    {
        std::lock_guard<std::mutex> lock(g_inputMutex);
        if (index != 0 || !g_input.gamepad)
            return 0.0f;
        switch (axis)
        {
        case GAMEPAD_AXIS_LEFT_X: return g_input.axes[SDL_GAMEPAD_AXIS_LEFTX];
        case GAMEPAD_AXIS_LEFT_Y: return g_input.axes[SDL_GAMEPAD_AXIS_LEFTY];
        case GAMEPAD_AXIS_RIGHT_X: return g_input.axes[SDL_GAMEPAD_AXIS_RIGHTX];
        case GAMEPAD_AXIS_RIGHT_Y: return g_input.axes[SDL_GAMEPAD_AXIS_RIGHTY];
        case GAMEPAD_AXIS_LEFT_TRIGGER: return g_input.axes[SDL_GAMEPAD_AXIS_LEFT_TRIGGER] * 2.0f - 1.0f;
        case GAMEPAD_AXIS_RIGHT_TRIGGER: return g_input.axes[SDL_GAMEPAD_AXIS_RIGHT_TRIGGER] * 2.0f - 1.0f;
        default: return 0.0f;
        }
    }

    void presentCpuFrame(const uint8_t *rgba, uint32_t width, uint32_t height)
    {
        if (!g_window || g_headless || !rgba || width == 0u || height == 0u)
            return;
        if (!g_renderer)
        {
            g_renderer = SDL_CreateRenderer(g_window, nullptr);
            if (!g_renderer)
                return;
        }
        if (!g_texture || g_textureW != static_cast<int>(width) || g_textureH != static_cast<int>(height))
        {
            if (g_texture)
                SDL_DestroyTexture(g_texture);
            g_texture = SDL_CreateTexture(g_renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING,
                                          static_cast<int>(width), static_cast<int>(height));
            g_textureW = static_cast<int>(width);
            g_textureH = static_cast<int>(height);
        }
        SDL_UpdateTexture(g_texture, nullptr, rgba, static_cast<int>(width * 4u));
        int w = 0, h = 0;
        SDL_GetRenderOutputSize(g_renderer, &w, &h);
        // The GS spreads DISPLAY.DW over the full TV width whatever MAGH says: every mode at 640 logical width.
        const float logicalW = std::max(static_cast<float>(width), 640.0f);
        const float scale = std::min(static_cast<float>(w) / logicalW, static_cast<float>(h) / static_cast<float>(height));
        const SDL_FRect dst{(w - logicalW * scale) * 0.5f, (h - height * scale) * 0.5f, logicalW * scale, height * scale};
        SDL_SetRenderDrawColor(g_renderer, 0, 0, 0, 255);
        SDL_RenderClear(g_renderer);
        SDL_RenderTexture(g_renderer, g_texture, nullptr, &dst);
        SDL_RenderPresent(g_renderer);
    }
}
