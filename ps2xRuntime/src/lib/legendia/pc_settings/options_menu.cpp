// [legendia] PC Settings: the game's own Options list, and the way back to the title screen.
#include "options_menu.h"

#include <algorithm>
#include <cstdio>

namespace legendia::pc_settings
{
    void endModeToTitle(GuestCalls &g, uint8_t *rdram, uint32_t gp)
    {
        // The running mode: the field's or the map's task, found through its own thread (the game's threads: 64 at
        // 0x407160, 0x210 bytes: +0x1F0 alive, +0x1F2 asked to stop, +0x200 id = the slot's address, +0x1C0 the task its
        // owner set; a task's +0 is its own thread). Other threads point at the mode's task too ("AppCell deamon", the
        // area loader, lives on across modes) and are left alone.
        uint32_t thread = 0, vt = 0;
        for (uint32_t i = 0; i < 64u && !thread; ++i)
        {
            const uint32_t t = 0x407160u + i * 0x210u;
            const uint32_t task = rdram[t + 0x1F0u] ? rd32(rdram, t + 0x1C0u) : 0u;
            const uint32_t v = task ? rd32(rdram, task + 0x10u) : 0u;
            if ((v == kFieldTask || v == kMapTask) && rd32(rdram, task) == t)
                thread = t, vt = v;
        }
        if (vt == kFieldTask)
        {
            // The field, as the game's own script command for the title does (FUN_001DC480 with 0): no next mode
            // (FUN_001692A0: the mode byte at gp - 0x79C4 = 2), then the field is asked to end (bit 0 of +0x21 of the
            // struct at gp - 0x7920, which its loop FUN_00168810 checks every frame); it ends with its own clean-up.
            g.call(kNoNextMode, {});
            const uint32_t town = rd32(rdram, (gp - 0x7920u) & (PS2_RAM_SIZE - 1u));
            rdram[(town + 0x21u) & (PS2_RAM_SIZE - 1u)] |= 1u;
            std::fprintf(stderr, "[pcsettings] the field is asked to end\n");
        }
        else if (vt == kMapTask)
        {
            // The map: its loop (FUN_00168F00) checks its thread's stop request (FUN_00165430) every frame and then
            // ends the map itself (FUN_00207BE0).
            g.call(kStopThread, {rd32(rdram, thread + 0x200u), 1u});
            std::fprintf(stderr, "[pcsettings] the map is asked to end\n");
        }
        s_endPending = false;
    }

    void returnToTitle(GuestCalls &g, uint8_t *rdram, uint32_t list, uint32_t bird)
    {
        g.call(rd32(rdram, rd32(rdram, list) + 0x20u), {list, 0u}); // close the list, as Back does
        wr16(rdram, bird + 4u, static_cast<uint16_t>((rd16(rdram, bird + 4u) & ~1u) | 2u)); // the screen sees Back
        // The running mode is asked to end (endModeToTitle) once the camp menu is closed (closed with Back, see
        // FUN_002ED0E0) and, on a map, the map plays again (its end, FUN_00207BE0, starts only from state 7). The game's own task (FUN_00169370) then runs again and starts the next mode by the mode
        // byte at gp - 0x79C4; with 2 it starts none (set as it begins, after the mode's own end chose the next
        // one), so the scheduler (FUN_00164F80) goes back to the boot task, which ends at the title screen.
        s_endGame = true;
        s_endPending = true;
        s_menuQuiet = 0;
        // The stand-in task for the boot logos and the movie, freed again at the title menu (hooks.cpp, 0x37AB3C).
        // Kept, this block stayed in the middle of the game's heap: after a map, it split the free memory so the next
        // area's 3.6 MB file buffer (FUN_001F8530) no longer fit, and the screen stayed black at the area change.
        s_noTask = g.call(kMalloc, {16u});
        if (s_noTask)
        {
            wr32(rdram, s_noTask, 0xFFFFFFFFu);
            s_skipToTitle = true;
        }
        std::fprintf(stderr, "[pcsettings] return to the title screen\n");
    }

    void updateOptions(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list)
    {
        GuestCalls g(rdram, ctx, runtime);
        const uint32_t bird = rd32(rdram, list + 4u);
        const uint32_t buttons = bird ? rd16(rdram, bird + 4u) & 0xFFu : 0u;
        const bool confirm = (buttons & 1u) != 0, back = (buttons & 2u) != 0;
        const bool up = (buttons & 4u) != 0, down = (buttons & 8u) != 0;
        const bool left = (buttons & 0x10u) != 0, right = (buttons & 0x20u) != 0;
        if (s_opt.prompt && bird)
        {
            if (left || right)
            {
                const int n = std::clamp(s_opt.choice + (right ? 1 : -1), 0, 1);
                if (n == s_opt.choice)
                    g.call(kSound, {kSoundBuzz});
                s_opt.choice = n;
            }
            g.call(kBirdTo, {bird, xy(s_opt.ask.bird[s_opt.choice][0], s_opt.ask.bird[s_opt.choice][1])});
            g.call(rd32(rdram, rd32(rdram, bird) + 0x10u), {bird});
            if (back || (confirm && s_opt.choice == 1))
                s_opt.prompt = false;
            else if (confirm)
            {
                s_opt.prompt = false;
                refreshPrompt(g, rdram, s_opt.ask, false, s_opt.choice);
                returnToTitle(g, rdram, list, bird);
                return;
            }
            refreshPrompt(g, rdram, s_opt.ask, s_opt.prompt, s_opt.choice);
            setRegistryValue(rdram, rd32(rdram, list + 0x200u), 0x18u, helpValue(kTxtOptHelpReturnQuestion, 0x0F052Bu));
            return;
        }
        if (bird)
        {
            const int cur = static_cast<int32_t>(rd32(rdram, list + kOptCursor));
            // Not in the game: row 11 is blank; moving onto it goes past it (the game wraps from 11).
            if (!s_opt.inGame && ((down && cur == 10) || (up && cur == 0)))
                wr32(rdram, list + kOptCursor, 11u);
            if (confirm && cur == 10)
            {
                g.call(kOptResetDefault, {list});
                wr16(rdram, bird + 4u, static_cast<uint16_t>(rd16(rdram, bird + 4u) & ~1u));
            }
            else if (confirm && cur == 11 && s_opt.inGame)
            {
                s_opt.prompt = true;
                s_opt.choice = 1;
                wr16(rdram, bird + 4u, static_cast<uint16_t>(rd16(rdram, bird + 4u) & ~1u));
            }
        }
        s_optInner = true;
        g.call(0x3780A0u, {list});
        s_optInner = false;
        if (s_opt.list != list) // closed (Back)
            return;
        refreshPrompt(g, rdram, s_opt.ask, s_opt.prompt, s_opt.choice);
        const int cur = static_cast<int32_t>(rd32(rdram, list + kOptCursor));
        if (s_opt.prompt)
        {
            g.call(kBirdTo, {bird, xy(s_opt.ask.bird[s_opt.choice][0], s_opt.ask.bird[s_opt.choice][1])});
            setRegistryValue(rdram, rd32(rdram, list + 0x200u), 0x18u, helpValue(kTxtOptHelpReturnQuestion, 0x0F052Bu));
        }
        else if (cur == 10)
            setRegistryValue(rdram, rd32(rdram, list + 0x200u), 0x18u, helpValue(kTxtOptHelpResetDefault, 0x0F052Bu));
        else if (cur == 11)
            setRegistryValue(rdram, rd32(rdram, list + 0x200u), 0x18u, helpValue(kTxtOptHelpReturnTitle, 0x0F052Bu));
    }
} // namespace legendia::pc_settings
