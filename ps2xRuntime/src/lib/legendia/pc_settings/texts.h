#pragma once
// [legendia] PC Settings: our texts in the game's text format, and the help bar that shows them.

#include "guest_calls.h"

namespace legendia::pc_settings
{
    // ---- Texts --------------------------------------------------------------------------------------------------
    // Ids kTextBase + n name the texts below; FUN_00281F50 returns their guest address.
    constexpr uint32_t kTextBase = 0x0EC00000u;

#define PC_TEXTS(X)                                                                                                    \
    X(PcSettings, "PC Settings")                                                                                       \
    X(PcSettingsHelp, "Change the settings of the PC version.")                                                        \
    X(ScreenMode, "Screen Mode")                                                                                       \
    X(Resolution, "Resolution")                                                                                        \
    X(Widescreen, "Widescreen")                                                                                        \
    X(WidescreenHud, "Widescreen HUD")                                                                                 \
    X(Movies, "Movies")                                                                                                \
    X(Sharp, "Sharp Picture")                                                                                          \
    X(FrameRate, "Frame Rate")                                                                                         \
    X(Renderer, "Renderer")                                                                                            \
    X(TexturePack, "Texture Pack")                                                                                     \
    X(SmoothTextures, "Smooth Textures")                                                                               \
    X(SoftSmoke, "Soft Smoke")                                                                                         \
    X(FastLoading, "Fast Loading")                                                                                     \
    X(Qol, "Quality of Life")                                                                                          \
    X(Volume, "Volume")                                                                                                \
    X(ResetDefault, "Reset to Default Settings")                                                                       \
    X(Window, "Window")                                                                                                \
    X(Fullscreen, "Fullscreen")                                                                                        \
    X(Res1, "1x")                                                                                                      \
    X(Res2, "2x")                                                                                                      \
    X(Res4, "4x")                                                                                                      \
    X(Off, "Off")                                                                                                      \
    X(On, "On")                                                                                                        \
    X(Stretch, "Stretch")                                                                                              \
    X(Ratio43, "4:3")                                                                                                  \
    X(Fill, "Fill")                                                                                                    \
    X(Fps30, "30")                                                                                                     \
    X(Fps60, "60")                                                                                                     \
    X(Fps120, "120")                                                                                                   \
    X(RendererPc, "PC")                                                                                                \
    X(RendererParallel, "Parallel")                                                                                    \
    X(Restart, "Restart")                                                                                              \
    X(Later, "Later")                                                                                                  \
    X(RestartQuestion, "Restart the game now?")                                                                        \
    X(HelpScreenMode, "PC SETTINGS: Play in a window or in fullscreen.")                                               \
    X(HelpResolution, "PC SETTINGS: The resolution the game is drawn at.")                                             \
    X(HelpWidescreen, "PC SETTINGS: A 16:9 picture instead of 4:3.")                                                   \
    X(HelpWidescreenHud, "PC SETTINGS: In 16:9, menus and text keep their 4:3 shape.")                                 \
    X(HelpMovies, "PC SETTINGS: How movies are shown in 16:9.")                                                        \
    X(HelpSharp, "PC SETTINGS: The full picture, without the PS2's blur.")                                             \
    X(HelpSharpForced, "PC SETTINGS: Always on at 2x and 4x resolution.")                                              \
    X(HelpFrameRate, "PC SETTINGS: The game runs at 30, 60 or 120 frames per second.")                               \
    X(HelpRenderer, "PC SETTINGS: PC is the PC renderer; Parallel draws like the PS2.")                                \
    X(HelpTexturePack, "PC SETTINGS: HD textures from the texturepack folder.")                                        \
    X(HelpTexturePackNone, "PC SETTINGS: No texture pack in the texturepack folder.")                                  \
    X(HelpTexturePackRenderer, "PC SETTINGS: Texture packs need the PC renderer.")                                     \
    X(HelpSmoothTextures, "PC SETTINGS: Less flicker in surfaces far away.")                                           \
    X(HelpSmoothTexturesRenderer, "PC SETTINGS: Smooth textures need the PC renderer.")                                \
    X(HelpSoftSmoke, "PC SETTINGS: Smoke fades softly where it meets the ground.")                                     \
    X(HelpSoftSmokeRenderer, "PC SETTINGS: Soft smoke needs the PC renderer.")                                         \
    X(HelpFastLoading, "PC SETTINGS: Load without the disc's waiting times.")                                          \
    X(HelpQol, "PC SETTINGS: Select turns random encounters on and off.")                                              \
    X(HelpVolume, "PC SETTINGS: The volume of all sound.")                                                             \
    X(HelpResetDefault, "PC SETTINGS: Set everything back to the defaults.")                                           \
    X(HelpRestart, "PC SETTINGS: Restart the game now to use the new settings?")                                    \
    X(ReturnTitle, "Return to Title Screen")                                                                           \
    X(ReturnQuestion, "Return to the title screen?")                                                                   \
    X(Yes, "Yes")                                                                                                      \
    X(No, "No")                                                                                                        \
    X(Blank, " ")                                                                                                      \
    X(OptHelpResetDefault, "OPTIONS: Set all settings back to their defaults.")                                        \
    X(OptHelpReturnTitle, "OPTIONS: Quit to the title screen to load a saved game.")                                   \
    X(OptHelpReturnQuestion, "OPTIONS: Progress since the last save will be lost.")
    enum Text : uint32_t
    {
#define PC_TEXT_ENUM(name, text) kTxt##name,
        PC_TEXTS(PC_TEXT_ENUM)
#undef PC_TEXT_ENUM
        kTxtCount
    };

    inline const char *const kTexts[kTxtCount] = {
#define PC_TEXT_STRING(name, text) text,
        PC_TEXTS(PC_TEXT_STRING)
#undef PC_TEXT_STRING
    };

    inline uint32_t s_textAt[kTxtCount] = {};

    static_assert(kTxtCount <= 128, "help values hold a text number in 7 bits (helpValue)");

    constexpr uint32_t textId(Text t) { return kTextBase + t; }

    // The game's text format: UTF-16, the letters full width (U+FF01-FF5E), the space U+3000, ended by 0.
    void writeTexts(uint8_t *rdram, PS2Runtime *runtime);

    // ---- The help bar -------------------------------------------------------------------------------------------
    // The help bar (FUN_002FE9D0) shows the texts of kind (value & 0xFF) of the help registry's key 0x18 (FUN_002EF2C0,
    // set with FUN_002EF2F0), from the table at 0x3BC850 (12 bytes a kind: title id, help id, style); the bar of
    // buttons below reads the value's bytes 1 and 2 (the Options list: 0x3E11 on a setting, 0x0F05 otherwise; the
    // title menu 0x0F05). helpValue(n, game value) shows our text n (in its top byte, unused by the game) in kind's
    // style with the game's buttons: the bar is made to rebuild, and the lookup of kind's help id returns text n.
    constexpr uint32_t kHelpFlag = 0x80000000u;

    constexpr uint32_t helpValue(uint32_t text, uint32_t gameValue) { return kHelpFlag | (text << 24) | (gameValue & 0xFFFFFFu); }

    inline uint32_t s_helpSubstId = 0;   // the game's text id replaced, 0 = none

    inline uint32_t s_helpText = ~0u;    // our text shown by the bar

    inline uint32_t s_helpBar = 0;       // that bar

    inline uint32_t registryValue(uint8_t *rdram, uint32_t registry, uint32_t key)
    {
        const uint32_t base = rd32(rdram, registry);
        for (uint32_t i = 0; i < 16u; ++i)
            if (rd32(rdram, base + i * 0x10u + 4u) == key)
                return rd32(rdram, base + i * 0x10u + 0xCu);
        return 0u;
    }

    void setRegistryValue(uint8_t *rdram, uint32_t registry, uint32_t key, uint32_t value);
} // namespace legendia::pc_settings
