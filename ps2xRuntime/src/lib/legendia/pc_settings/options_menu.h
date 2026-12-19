#pragma once
// [legendia] PC Settings: the game's own Options list (Reset to Default, Return to Title Screen).

#include "settings_screen.h"

namespace legendia::pc_settings
{
    // ---- The game's own Options list (FUN_003775F0, FUN_003780A0) -----------------------------------------------
    // Its last two rows were Reset to Previous Settings (row 10, FUN_00378AB0) and Reset to Default Settings (row 11,
    // FUN_00378860). Row 10 now resets to the defaults, and row 11 returns to the title screen (in the game, opened
    // from the camp menu: FUN_00307B70), after a question; on the title screen's Options it is blank and skipped.
    constexpr uint32_t kOptCursor = 0x1B8u, kOptResetDefault = 0x378860u;

    constexpr uint32_t kNoNextMode = 0x1692A0u; // FUN_001692A0: the mode byte (gp - 0x79C4) = 2, no next mode
    constexpr uint32_t kFree = 0x101440u;     // the game's free (a thunk to FUN_001008D0)
    constexpr uint32_t kStopThread = 0x152120u; // FUN_00152120(thread, 1): asks a thread to stop (its +0x1F2)
    constexpr uint32_t kFieldTask = 0x3D2580u, kMapTask = 0x3D25A0u; // the field's and the map's task vtables

    struct OptList
    {
        uint32_t list = 0;
        bool inGame = false;
        bool prompt = false;
        int choice = 1; // 0 yes, 1 no
        Prompt ask;
    };

    inline OptList s_opt;

    inline bool s_optInGame = false;     // the Options screen being built was opened in the game

    inline bool s_optInner = false;      // our call of the list's update runs the game's own

    // Back to the title screen: the boot task (FUN_00204690) shows the logos and the opening movie before the title;
    // their tasks (FUN_002045B0, FUN_002073A0) are then replaced by a task whose thread does not exist, so the waits
    // for them end at once (FUN_001521C0 finds no thread).
    inline bool s_endGame = false;    // the game's task starts no mode when it runs next; menus see Back

    inline bool s_endPending = false; // the mode is still to be asked to end

    inline int s_menuQuiet = 0;       // the mode's 30 Hz frames since a menu read its buttons

    // Asks the field or the map to end, with no next mode, as the game's own script command for the title does.
    void endModeToTitle(GuestCalls &g, uint8_t *rdram, uint32_t gp);

    inline bool s_skipToTitle = false;

    inline int s_optRowIcon = 0; // the Options rows' icons made so far in its build

    inline uint32_t s_noTask = 0; // the stand-in task Return to Title gives the boot logos and the movie

    void returnToTitle(GuestCalls &g, uint8_t *rdram, uint32_t list, uint32_t bird);

    void updateOptions(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list);
} // namespace legendia::pc_settings
