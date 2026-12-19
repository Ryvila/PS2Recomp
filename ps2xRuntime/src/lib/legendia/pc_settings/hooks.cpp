// [legendia] PC Settings: an entry under Options in the title menu that opens a settings screen in the game's own
// style (the Options screen's list, rows, cursor and help bar) for the PC version's settings in legendia.ini. The
// changes are written to legendia.ini and take effect after a restart, which the screen offers when it closes.
//
// The title menu (FUN_0037A970, class AttractLauncher) gets a fourth item: game hooks widen its cursor's range from
// 0-2 to 0-3 and create the item as the game creates the other three (FUN_0037AB50). Confirming it opens the
// Options screen (FUN_003251F0) marked as the PC screen, whose list builds and runs PC rows instead of the game's.
// The texts are the game's own format (UTF-16, full-width letters) in runtime memory (PS2Runtime::guestMalloc, never
// the game's heap); the text lookup (FUN_00281F50) returns them for ids in kTextBase's range.
//
// This file: the game hooks that tie it together (title menu, Options screen, texts, help bar).
#include "options_menu.h"

#include <cstdlib>

#include "runtime/ee_scheduler.h"

uint32_t legendiaFrameTicks(); // fps60.cpp
void legendiaMenuFrameSeen(); // fps60.cpp

namespace legendia::pc_settings
{
namespace
{
    bool enabled()
    {
        static const bool s_on = std::getenv("PS2X_NO_PC_SETTINGS") == nullptr;
        return s_on;
    }

    // ---- The title menu -----------------------------------------------------------------------------------------
    constexpr uint32_t kTitleItems = 4u; // New Game, Continue, Options, PC Settings

    constexpr int32_t kTitleShift = 25;  // the items move up by half their step (50)

    bool s_openPc = false;               // the confirm handler opens the Options screen as the PC screen

    bool s_buildingPc = false;           // the PC screen's constructor runs

    uint32_t s_pcScreen = 0;             // the PC screen (FUN_003251F0's object)

    uint32_t s_pcList = 0;               // its list (FUN_003771C0's object)
}

} // namespace legendia::pc_settings

using namespace legendia::pc_settings;

// Game hooks (legendia/game_patches.cpp: legendiaGameHook); function hooks have bit 31 set.
bool legendiaPcSettingsHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    switch (address)
    {
    case 0x80281F50u: // FUN_00281F50(table, id, bank): the game's text by id
    {
        const uint32_t id = GPR_U32(ctx, 5);
        uint32_t text = ~0u;
        if (id - kTextBase < kTxtCount)
            text = id - kTextBase;
        else if (s_helpSubstId != 0u && id == s_helpSubstId)
            text = s_helpText;
        if (text < kTxtCount)
        {
            writeTexts(rdram, runtime);
            SET_GPR_U32(ctx, 2, s_textAt[text]);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    }
    case 0x802FE9D0u: // FUN_002FE9D0(bar): the help bar's update
    {
        const uint32_t bar = GPR_U32(ctx, 4);
        const uint32_t value = registryValue(rdram, rd32(rdram, bar + 0x3Cu), 0x18u);
        if (value & kHelpFlag)
        {
            const uint32_t text = (value >> 24) & 0x7Fu;
            if (s_helpBar != bar || s_helpText != text)
                wr32(rdram, bar + 0x40u, ~0u); // rebuild
            s_helpBar = bar;
            s_helpText = text;
            s_helpSubstId = rd32(rdram, 0x3BC854u + (value & 0xFFu) * 12u);
        }
        else if (s_helpBar == bar)
        {
            wr32(rdram, bar + 0x40u, ~0u); // back to the game's text
            s_helpBar = 0;
            s_helpText = ~0u;
            s_helpSubstId = 0;
        }
        return true;
    }
    default:
        break;
    }
    if (!enabled())
        return false;
    switch (address)
    {
    case 0x37AB3Cu: // FUN_0037AB00 (the title menu's items), after the third: s0 = the menu
    {
        s_skipToTitle = false; // at the title screen
        GuestCalls calls(rdram, ctx, runtime);
        if (s_noTask) // the boot logos and the movie are past: their stand-in task goes back to the heap
        {
            calls.call(kFree, {s_noTask});
            s_noTask = 0;
        }
        calls.call(0x37AB50u, {GPR_U32(ctx, 16), 3u, textId(kTxtPcSettings)});
        return true;
    }
    case 0x37AE48u: // FUN_0037ADA0 (the menu's update): the cursor is on none of items 0-2; s0 = the menu
    {
        const uint32_t menu = GPR_U32(ctx, 16);
        if (static_cast<int16_t>(rd16(rdram, menu + 0x38u)) == 3)
        {
            wr32(rdram, menu + 0x3Cu, 3u);
            setRegistryValue(rdram, rd32(rdram, menu + 0x88u), 0x18u, helpValue(kTxtPcSettingsHelp, 0x0F0503u));
        }
        return true;
    }
    // FUN_0037AB50 (an item): its y is 0x42 - 50 * index (the text) and 0x40 - 50 * index (the frame). With a fourth
    // item all move up by half a step, so the four are centred where the three were.
    case 0x37AC00u: // subu v1, v0, s5
        SET_GPR_S32(ctx, 3, static_cast<int32_t>(GPR_U32(ctx, 3)) + kTitleShift);
        return true;
    case 0x37ACECu: // subu v0, v0, s5
        SET_GPR_S32(ctx, 2, static_cast<int32_t>(GPR_U32(ctx, 2)) + kTitleShift);
        return true;
    case 0x37AEB8u: // FUN_0037ADA0: the bird's y, 0x38 - 50 * index
        SET_GPR_S32(ctx, 2, static_cast<int32_t>(GPR_U32(ctx, 2)) + kTitleShift);
        return true;
    case 0x37AF5Cu: // the cursor went above the first item: to the last
        SET_GPR_S32(ctx, 2, static_cast<int32_t>(kTitleItems - 1u));
        return true;
    case 0x37AF64u: // slti at, v0, 3: the cursor is below the last item
        SET_GPR_U32(ctx, 1, static_cast<int16_t>(GPR_U32(ctx, 2)) < static_cast<int32_t>(kTitleItems) ? 1u : 0u);
        return true;
    case 0x37B024u: // FUN_0037AFC0 (the items' colours): slti v1, s1, 3
        SET_GPR_U32(ctx, 3, static_cast<int16_t>(GPR_U32(ctx, 17)) < static_cast<int32_t>(kTitleItems) ? 1u : 0u);
        return true;
    case 0x802EF7C0u: // FUN_002EF7C0(screen, buttons): the title menu's confirm
    {
        const uint32_t screen = GPR_U32(ctx, 4);
        const uint32_t menu = rd32(rdram, rd32(rdram, screen + 0x18u) + 0x58u);
        if ((GPR_U32(ctx, 5) & 3u) == 1u && rd32(rdram, menu + 0x3Cu) == 3u)
        {
            s_openPc = true;
            wr32(rdram, menu + 0x3Cu, 2u); // opens the Options screen, as the PC screen
        }
        return true;
    }
    case 0x803251F0u: // FUN_003251F0(screen, ...): the Options screen's constructor
        s_optInGame = GPR_U32(ctx, 31) == 0x307FC0u; // called from the camp menu (FUN_00307B70)
        s_buildingPc = s_openPc;
        s_openPc = false;
        if (s_buildingPc)
            s_pcScreen = GPR_U32(ctx, 4);
        return true;
    case 0x803775F0u: // FUN_003775F0(list): the Options list's rows are built
        if (GPR_U32(ctx, 4) == s_opt.list && s_opt.list != 0u)
        {
            GuestCalls g(rdram, ctx, runtime); // the question first (drawn over the rows), then the game's rows
            writeTexts(rdram, runtime);
            buildPrompt(g, rdram, s_opt.list, s_opt.ask, kTxtReturnQuestion, kTxtYes, kTxtNo);
            return true;
        }
        if (GPR_U32(ctx, 4) == s_pcList && s_pcList != 0u)
        {
            if (!s_pc.built)
                buildList(rdram, ctx, runtime, s_pcList);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    case 0x377650u: // FUN_003775F0, after its copy of the rows' text ids (sp + 0x280, 23 ids; s2 = the list)
        if (GPR_U32(ctx, 18) == s_opt.list && s_opt.list != 0u)
        {
            const uint32_t ids = GPR_U32(ctx, 29) + 0x280u;
            wr32(rdram, ids + 21u * 4u, textId(kTxtResetDefault));                          // was Reset to Previous
            wr32(rdram, ids + 22u * 4u, textId(s_opt.inGame ? kTxtReturnTitle : kTxtBlank)); // was Reset to Default
            s_optRowIcon = 0;
        }
        return true;
    case 0x37772Cu: // FUN_003775F0, a row's icon made (s3, FUN_00327CB0; rows in order)
        // On the title screen the last row is empty (no Return to Title Screen): its icon is moved out of sight.
        if (GPR_U32(ctx, 18) == s_opt.list && s_opt.list != 0u && s_optRowIcon++ == 11 && !s_opt.inGame &&
            GPR_U32(ctx, 19) != 0u)
        {
            const uint32_t icon = GPR_U32(ctx, 19);
            wr16(rdram, icon + 0x14u, static_cast<uint16_t>(static_cast<int16_t>(rd16(rdram, icon + 0x14u)) + static_cast<int>(kHiddenDx)));
        }
        return true;
    case 0x803780A0u: // FUN_003780A0(list): the Options list's update
        if (GPR_U32(ctx, 4) == s_opt.list && s_opt.list != 0u && !s_optInner)
        {
            updateOptions(rdram, ctx, runtime, s_opt.list);
            ctx->pc = GPR_U32(ctx, 31);
            return true;
        }
        if (GPR_U32(ctx, 4) == s_pcList && s_pcList != 0u)
        {
            updateList(rdram, ctx, runtime, s_pcList);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    case 0x80377440u: // FUN_00377440(list, flags): the Options list's destructor
        if (GPR_U32(ctx, 4) == s_opt.list && s_opt.list != 0u)
            s_opt = OptList{};
        if (GPR_U32(ctx, 4) == s_pcList && s_pcList != 0u)
        {
            s_pcList = 0;
            s_pcScreen = 0;
            s_pc = PcScreen{};
        }
        return true;
    case 0x803771C0u: // FUN_003771C0(list): the Options list's constructor
        if (s_buildingPc)
        {
            s_pcList = GPR_U32(ctx, 4);
            s_buildingPc = false;
            std::fprintf(stderr, "[pcsettings] PC screen %x, list %x\n", s_pcScreen, s_pcList);
        }
        else
        {
            s_opt = OptList{};
            s_opt.list = GPR_U32(ctx, 4);
            s_opt.inGame = s_optInGame;
        }
        return true;
    case 0x8020CF20u: // FUN_0020CF20(map): a map's frame
    case 0x80168030u: // FUN_00168030(game): the field's frame
        // Counted in the game's 30 Hz frames: counted in drawn frames the wait was a quarter as long at 120, and
        // the field was ended while the camp menu was still closing, which left its picture behind the title.
        if (s_endPending && (s_menuQuiet += static_cast<int>(legendiaFrameTicks())) > 30 &&
            (address == 0x80168030u || static_cast<int16_t>(rd16(rdram, GPR_U32(ctx, 4))) == 7))
        {
            GuestCalls g(rdram, ctx, runtime);
            endModeToTitle(g, rdram, GPR_U32(ctx, 28));
        }
        return true;
    case 0x802ED0E0u: // FUN_002ED0E0(out, bird): a menu's buttons (the bird's +4)
        legendiaMenuFrameSeen(); // (the frame clock draws menu pages 60 times a second, legendia/fps60.cpp)
        // On the way to the title screen the camp menu is closed as the player closes it, with Back.
        if (s_endGame)
        {
            s_menuQuiet = 0;
            wr16(rdram, GPR_U32(ctx, 4), 2u);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    case 0x80169370u: // FUN_00169370(task): the game's task starts the next mode (gp - 0x79C4: 0 field, 1 map, 2 none)
        if (s_endGame)
        {
            s_endGame = false;
            rdram[(GPR_U32(ctx, 28) - 0x79C4u) & (PS2_RAM_SIZE - 1u)] = 2u;
            std::fprintf(stderr, "[pcsettings] the game's task starts no mode\n");
        }
        return true;
    case 0x802045B0u: // FUN_002045B0(n): a boot logo's task
    case 0x802073A0u: // FUN_002073A0(): the movie's task
        if (s_skipToTitle && s_noTask)
        {
            SET_GPR_U32(ctx, 2, s_noTask);
            ctx->pc = GPR_U32(ctx, 31);
        }
        return true;
    default:
        return false;
    }
}
