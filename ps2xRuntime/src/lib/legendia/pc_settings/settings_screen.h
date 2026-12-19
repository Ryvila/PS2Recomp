#pragma once
// [legendia] PC Settings: the PC screen, built and run as the game builds and runs its Options list.

#include "ini_settings.h"
#include "texts.h"

namespace legendia::pc_settings
{
    // ---- The PC screen's list -----------------------------------------------------------------------------------
    // Built and run as the Options list (FUN_003775F0, FUN_003780A0) builds and runs its rows, with the same parts:
    // the row's icon (FUN_00327CB0, 0x10213), its label (FUN_00326B10), a framed box per choice (FUN_00326980:
    // 0x10269 normal, 0x10268 chosen, 0x10260 chosen on the cursor's row), a slider (FUN_00301D20) between MIN and
    // MAX, and the panel (0x101BD). Our rows' parts are only held here; the list owns them (its child list).
    enum RowKind
    {
        kChoice,
        kSlider,
        kButton
    };

    struct RowDef
    {
        RowKind kind;
        Text label;
        Text help;
        int setting;
        int count;
        Text options[4];
        int values[4]; // the setting's value of each box
    };

    inline const RowDef kRows[] = {
        {kChoice, kTxtScreenMode, kTxtHelpScreenMode, kSetScreen, 2, {kTxtWindow, kTxtFullscreen}, {0, 1}},
        {kChoice, kTxtResolution, kTxtHelpResolution, kSetRes, 3, {kTxtRes1, kTxtRes2, kTxtRes4}, {0, 1, 2}},
        {kChoice, kTxtWidescreen, kTxtHelpWidescreen, kSetWide, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtWidescreenHud, kTxtHelpWidescreenHud, kSetHud, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtMovies, kTxtHelpMovies, kSetMovies, 3, {kTxtStretch, kTxtRatio43, kTxtFill}, {0, 1, 2}},
        {kChoice, kTxtSharp, kTxtHelpSharp, kSetSharp, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtFrameRate, kTxtHelpFrameRate, kSetFps, 3, {kTxtFps30, kTxtFps60, kTxtFps120}, {0, 1, 2}},
        {kChoice, kTxtRenderer, kTxtHelpRenderer, kSetRenderer, 2, {kTxtRendererPc, kTxtRendererParallel}, {0, 1}},
        {kChoice, kTxtTexturePack, kTxtHelpTexturePack, kSetPack, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtSmoothTextures, kTxtHelpSmoothTextures, kSetFilter, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtSoftSmoke, kTxtHelpSoftSmoke, kSetSmoke, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtFastLoading, kTxtHelpFastLoading, kSetFast, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kChoice, kTxtQol, kTxtHelpQol, kSetQol, 2, {kTxtOn, kTxtOff}, {1, 0}},
        {kSlider, kTxtVolume, kTxtHelpVolume, kSetVolume, 0, {}, {}},
        {kButton, kTxtResetDefault, kTxtHelpResetDefault, -1, 0, {}, {}},
    };

    constexpr int kRowCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

    constexpr int kFirstButton = 14;

    constexpr int kVolumeSteps = 10;

    struct RowParts
    {
        std::vector<uint32_t> tinted; // the row's texts and boxes, faded while the row cannot be changed
        bool shownDim = false;
        uint32_t frame[4] = {};
        uint32_t slider = 0, sliderFrame = 0;
        int birdX = 0, birdY = 0;
        uint32_t shownStyle[4] = {};
        uint32_t shownSliderStyle = 0;
        int shownFill = -1;
    };

    // A question: a panel with two boxes over a list, moved off the screen while hidden.
    struct Prompt
    {
        uint32_t parts[8] = {};
        int pos[8][2] = {};
        int n = 0;
        uint32_t frame[2] = {};
        uint32_t shownStyle[2] = {};
        int bird[2][2] = {};
        bool shown = false;
    };

    struct PcScreen
    {
        bool built = false;
        RowParts rows[kRowCount];
        int cur = 0;
        Values val, loaded;
        // The restart question.
        bool prompt = false;
        int promptChoice = 0; // 0 restart, 1 later
        Prompt ask;
    };

    inline PcScreen s_pc;

    [[noreturn]] void restartGame();

    constexpr uint32_t kStyleNormal = 0x10269u, kStyleChosen = 0x10268u, kStyleFocus = 0x10260u;

    constexpr uint32_t kHiddenDx = 4000u;

    // The scale a start with these values draws at.
    inline int effectiveScale(const Values &v)
    {
        static const int kScale[3] = {1, 2, 4};
        return kScale[std::clamp(v.v[kSetRes], 0, 2)];
    }

    bool rowEnabled(int r, const Values &v);

    // The value a row shows (the sharp picture is always on at 2x and 4x).
    inline int shownValue(int r, const Values &v)
    {
        if (kRows[r].setting == kSetSharp && effectiveScale(v) != 1)
            return 1;
        return v.v[kRows[r].setting];
    }

    Text rowHelp(int r, const Values &v);

    // Game functions the list uses.
    constexpr uint32_t kMalloc = 0x101420u, kAddChild = 0x238910u, kRelease = 0x164B90u, kStyle = 0x2EC040u,
                       kLabel = 0x326B10u, kMeasure = 0x2EEA50u, kFrame = 0x326980u, kIcon = 0x327CB0u,
                       kNewSlider = 0x301D20u, kSetFrameStyle = 0x326AE0u, kBirdTo = 0x2ED0F0u, kSound = 0x2EB260u;

    constexpr uint64_t kTagDefault = 0x746C7561666564ull; // "default"

    constexpr uint32_t kSoundBuzz = 0x16Eu;

    struct Builder
    {
        uint8_t *rdram;
        GuestCalls &g;
        uint32_t list;
        uint32_t rect(int x, int y, int w, int h)
        {
            const uint32_t at = g.scratch(16);
            wr32(rdram, at, static_cast<uint32_t>(x));
            wr32(rdram, at + 4u, static_cast<uint32_t>(y));
            wr32(rdram, at + 8u, static_cast<uint32_t>(w));
            wr32(rdram, at + 12u, static_cast<uint32_t>(h));
            return at;
        }
        uint32_t style(int n)
        {
            const uint32_t at = g.scratch(48);
            g.call(kStyle, {at, arg(n)});
            return at;
        }
        // Adds a part to the list; keep: the list's reference only (the part lives as long as the list).
        uint32_t add(uint32_t part)
        {
            if (part)
            {
                g.call(kAddChild, {list + 0xCu, part});
                g.call(kRelease, {part});
            }
            return part;
        }
        uint32_t label(Text t, int x, int y, int w, int h, int styleNo)
        {
            const uint32_t obj = g.call(kMalloc, {200u});
            if (!obj)
                return 0;
            return add(g.call(kLabel, {obj, textId(t), rect(x, y, w, h), style(styleNo)}));
        }
        uint32_t gameLabel(uint32_t id, int x, int y, int w, int h, int styleNo)
        {
            const uint32_t obj = g.call(kMalloc, {200u});
            if (!obj)
                return 0;
            return add(g.call(kLabel, {obj, id, rect(x, y, w, h), style(styleNo)}));
        }
        uint32_t frame(uint32_t styleId, int x, int y, int w, int h)
        {
            const uint32_t obj = g.call(kMalloc, {0x38u});
            if (!obj)
                return 0;
            return add(g.call(kFrame, {obj, styleId, rect(x, y, w, h)}));
        }
        // A text centred in a box (as the Options list centres its choices).
        uint32_t centred(Text t, int x, int y, int w, int h, int styleNo = 4)
        {
            const uint32_t st = style(styleNo);
            const uint32_t size = g.scratch(16);
            g.call(kMeasure, {size, textId(t), st});
            const int tw = static_cast<int32_t>(rd32(rdram, size)), th = static_cast<int32_t>(rd32(rdram, size + 4u));
            return label(t, x + (w - tw) / 2 - 1, y - (h - th) / 2, tw, th, styleNo);
        }
    };

    // A part's colour (RGBA at +0x1C, 0x80 = full, as the game's sprites): a row that cannot be changed is drawn
    // half transparent.
    constexpr uint32_t kColourFull = 0x80808080u, kColourDim = 0x38808080u;

    inline bool rowCanDim(int r)
    {
        const int st = kRows[r].setting;
        return st == kSetHud || st == kSetMovies || st == kSetSharp || st == kSetPack || st == kSetFilter || st == kSetSmoke;
    }

    void showPrompt(uint8_t *rdram, Prompt &q, bool show);

    // Shown or hidden, the chosen box focused.
    void refreshPrompt(GuestCalls &g, uint8_t *rdram, Prompt &q, bool active, int choice);

    // The question's panel over a list (its parts added to the list first, so drawn over the rows added after).
    void buildPrompt(GuestCalls &g, uint8_t *rdram, uint32_t list, Prompt &q, Text question, Text yes, Text no);

    void buildList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list);

    // The parts' looks from the values: the chosen box of each row, the slider's fill.
    void refresh(GuestCalls &g, uint8_t *rdram);

    // A value's step left (-1) or right (+1); false at the end (the game buzzes).
    bool step(int r, int dir);

    void updateList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list);
} // namespace legendia::pc_settings
