// [legendia] PC Settings: the PC screen's rows, the restart question and the cursor.
#include "settings_screen.h"

#include <algorithm>
#include <cstdio>

namespace legendia::pc_settings
{
    bool rowEnabled(int r, const Values &v)
    {
        switch (kRows[r].setting)
        {
        case kSetHud:
        case kSetMovies:
            return v.v[kSetWide] != 0;
        case kSetSharp:
            return effectiveScale(v) == 1;
        case kSetPack:
            return s_packAvailable && v.v[kSetRenderer] == 0;
        case kSetFilter:
        case kSetSmoke:
            return v.v[kSetRenderer] == 0;
        default:
            return true;
        }
    }

    Text rowHelp(int r, const Values &v)
    {
        if (kRows[r].setting == kSetSharp && effectiveScale(v) != 1)
            return kTxtHelpSharpForced;
        if (kRows[r].setting == kSetPack && !s_packAvailable)
            return kTxtHelpTexturePackNone;
        if (kRows[r].setting == kSetPack && v.v[kSetRenderer] != 0)
            return kTxtHelpTexturePackRenderer;
        if (kRows[r].setting == kSetFilter && v.v[kSetRenderer] != 0)
            return kTxtHelpSmoothTexturesRenderer;
        if (kRows[r].setting == kSetSmoke && v.v[kSetRenderer] != 0)
            return kTxtHelpSoftSmokeRenderer;
        return kRows[r].help;
    }

    void showPrompt(uint8_t *rdram, Prompt &q, bool show)
    {
        for (int i = 0; i < q.n; ++i)
            if (q.parts[i])
            {
                wr16(rdram, q.parts[i] + 0x14u, static_cast<uint16_t>(q.pos[i][0] + (show ? 0 : static_cast<int>(kHiddenDx))));
                wr16(rdram, q.parts[i] + 0x16u, static_cast<uint16_t>(q.pos[i][1]));
            }
        q.shown = show;
    }

    void refreshPrompt(GuestCalls &g, uint8_t *rdram, Prompt &q, bool active, int choice)
    {
        if (q.shown != active)
            showPrompt(rdram, q, active);
        for (int k = 0; k < 2; ++k)
        {
            const uint32_t st = active && choice == k ? kStyleFocus : kStyleNormal;
            if (q.frame[k] && st != q.shownStyle[k])
            {
                g.call(kSetFrameStyle, {q.frame[k], st});
                q.shownStyle[k] = st;
            }
        }
    }

    void buildPrompt(GuestCalls &g, uint8_t *rdram, uint32_t list, Prompt &q, Text question, Text yes, Text no)
    {
        Builder b{rdram, g, list};
        const int x0 = static_cast<int32_t>(rd32(rdram, list + 0x1D0u));
        const int innerH = static_cast<int32_t>(rd32(rdram, list + 0x1DCu));
        const int labelH = static_cast<int32_t>(rd32(rdram, 0x3BD45Cu));
        const int boxW = static_cast<int32_t>(rd32(rdram, list + 0x1E8u)), boxH = static_cast<int32_t>(rd32(rdram, list + 0x1ECu));
        q = Prompt{};
        g.resetScratch();
        const int pw = 300, ph = 84;
        const int px = x0 + (static_cast<int32_t>(rd32(rdram, list + 0x1D8u)) - pw) / 2;
        const int py = static_cast<int32_t>(rd32(rdram, list + 0x1D4u)) - (innerH - ph) / 2;
        const int bx = px + (pw - 2 * boxW - 8) / 2, by = py - 46;
        int n = 0;
        q.parts[n] = b.label(question, px + 16, py - 12, pw - 32, labelH, 4);
        q.pos[n][0] = px + 16; q.pos[n][1] = py - 12; ++n;
        for (int k = 0; k < 2; ++k)
        {
            g.resetScratch();
            const int cx = bx + k * (boxW + 8);
            q.parts[n] = b.centred(k == 0 ? yes : no, cx, by, boxW, boxH);
            q.pos[n][0] = q.parts[n] ? static_cast<int16_t>(rd16(rdram, q.parts[n] + 0x14u)) : 0;
            q.pos[n][1] = q.parts[n] ? static_cast<int16_t>(rd16(rdram, q.parts[n] + 0x16u)) : 0;
            ++n;
            g.resetScratch();
            q.frame[k] = q.parts[n] = b.frame(kStyleNormal, cx, by, boxW, boxH);
            q.pos[n][0] = cx; q.pos[n][1] = by; ++n;
            q.bird[k][0] = cx - 17;
            q.bird[k][1] = by - 1;
        }
        g.resetScratch();
        q.parts[n] = b.frame(0x101BDu, px, py, pw, ph);
        q.pos[n][0] = px; q.pos[n][1] = py; ++n;
        q.n = n;
        q.shown = true;
        showPrompt(rdram, q, false);
    }

    void buildList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list)
    {
        GuestCalls g(rdram, ctx, runtime);
        Builder b{rdram, g, list};
        s_pc = PcScreen{};
        s_pc.loaded = loadValues();
        s_pc.val = s_pc.loaded;
        writeTexts(rdram, runtime);

        const int x0 = static_cast<int32_t>(rd32(rdram, list + 0x1D0u));
        int y = static_cast<int32_t>(rd32(rdram, list + 0x1D4u));
        const int innerH = static_cast<int32_t>(rd32(rdram, list + 0x1DCu));
        const int labelW = static_cast<int32_t>(rd32(rdram, list + 0x1E0u)) + 0x34;
        const int labelH = static_cast<int32_t>(rd32(rdram, 0x3BD45Cu));
        const int boxW = static_cast<int32_t>(rd32(rdram, list + 0x1E8u)), boxH = static_cast<int32_t>(rd32(rdram, list + 0x1ECu));
        const int sliderW = static_cast<int32_t>(rd32(rdram, list + 0x1F8u)), sliderH = static_cast<int32_t>(rd32(rdram, list + 0x1FCu));
        const int pitch = innerH / kRowCount;       // (the Options list: 28)
        const int gap = innerH - pitch * kRowCount; // before the buttons

        // The restart question first (drawn over the rows); hidden until asked.
        buildPrompt(g, rdram, list, s_pc.ask, kTxtRestartQuestion, kTxtRestart, kTxtLater);

        for (int r = 0; r < kRowCount; ++r)
        {
            const RowDef &d = kRows[r];
            RowParts &p = s_pc.rows[r];
            if (r == kFirstButton)
                y -= gap;
            g.resetScratch();
            const uint32_t icon = g.call(kMalloc, {0x50u});
            if (icon)
                p.tinted.push_back(b.add(g.call(kIcon, {icon, 0x10213u, xy(x0, y - 7), kTagDefault})));
            p.birdX = x0 + 3;
            p.birdY = y - 8;
            g.resetScratch();
            p.tinted.push_back(b.label(d.label, x0 + 12, y, labelW, labelH, 4));
            int bx = x0 + 12 + labelW - 0x40;
            const int by = y - 1;
            if (d.kind == kChoice)
            {
                // Four choices share the width of three.
                const int w = d.count > 3 ? (3 * boxW + 2 * 8 - (d.count - 1) * 8) / d.count : boxW;
                for (int k = 0; k < d.count; ++k)
                {
                    g.resetScratch();
                    p.tinted.push_back(b.centred(d.options[k], bx, by, w, boxH));
                    p.frame[k] = b.frame(kStyleNormal, bx, by, w, boxH);
                    p.tinted.push_back(p.frame[k]);
                    p.shownStyle[k] = kStyleNormal;
                    bx += w + 8;
                }
            }
            else if (d.kind == kSlider)
            {
                g.resetScratch();
                const int minW = static_cast<int32_t>(rd32(rdram, 0x3DAF20u)), minH = static_cast<int32_t>(rd32(rdram, 0x3DAF24u));
                const int maxW = static_cast<int32_t>(rd32(rdram, 0x3DAF28u)), maxH = static_cast<int32_t>(rd32(rdram, 0x3DAF2Cu));
                const int minX = bx + 4, maxX = bx + (sliderW - maxW) - 2;
                b.gameLabel(0x163u, minX, by - (sliderH - minH) / 2, minW, minH, 8);
                g.resetScratch();
                b.gameLabel(0x162u, maxX, by - (sliderH - maxH) / 2, maxW, maxH, 8);
                g.resetScratch();
                const int barX = minX + minW + 2, barY = by - (sliderH - 16) / 2;
                const uint32_t obj = g.call(kMalloc, {0x50u});
                if (obj)
                {
                    const uint32_t sl = g.call(kNewSlider, {obj, xy(barX, barY), arg(maxX - barX - 4), 0u});
                    g.call(rd32(rdram, rd32(rdram, sl) + 0x4Cu), {sl});
                    p.slider = sl;
                    b.add(sl + 0xCu);
                }
                p.sliderFrame = b.frame(kStyleNormal, bx, by, sliderW, sliderH);
                p.shownSliderStyle = kStyleNormal;
            }
            y -= pitch;
        }
        g.resetScratch();
        {
            const uint32_t obj = g.call(kMalloc, {0x38u});
            if (obj)
                b.add(g.call(kFrame, {obj, 0x101BDu, list + 0x1C0u}));
        }
        s_pc.built = true;
    }

    void refresh(GuestCalls &g, uint8_t *rdram)
    {
        refreshPrompt(g, rdram, s_pc.ask, s_pc.prompt, s_pc.promptChoice);
        for (int r = 0; r < kRowCount; ++r)
        {
            const RowDef &d = kRows[r];
            RowParts &p = s_pc.rows[r];
            const bool focus = r == s_pc.cur && !s_pc.prompt;
            const bool dim = !rowEnabled(r, s_pc.val);
            if (rowCanDim(r) && dim != p.shownDim)
            {
                for (const uint32_t part : p.tinted)
                    if (part)
                        wr32(rdram, part + 0x1Cu, dim ? kColourDim : kColourFull);
                p.shownDim = dim;
            }
            if (d.kind == kChoice)
            {
                const int value = shownValue(r, s_pc.val);
                for (int k = 0; k < d.count; ++k)
                {
                    uint32_t st = kStyleNormal;
                    if (d.values[k] == value)
                        st = focus && rowEnabled(r, s_pc.val) ? kStyleFocus : kStyleChosen;
                    if (p.frame[k] && st != p.shownStyle[k])
                    {
                        g.call(kSetFrameStyle, {p.frame[k], st});
                        p.shownStyle[k] = st;
                    }
                }
            }
            else if (d.kind == kSlider)
            {
                const uint32_t st = focus ? kStyleFocus : kStyleNormal;
                if (p.sliderFrame && st != p.shownSliderStyle)
                {
                    g.call(kSetFrameStyle, {p.sliderFrame, st});
                    p.shownSliderStyle = st;
                }
                // The fill, every frame as FUN_003786B0 does.
                const int fill = s_pc.val.v[d.setting];
                if (p.slider)
                {
                    const float f = static_cast<float>(fill) / kVolumeSteps;
                    uint32_t bits;
                    std::memcpy(&bits, &f, 4);
                    wr32(rdram, rd32(rdram, p.slider + 0x48u) + 0x24u, bits);
                    p.shownFill = fill;
                }
            }
        }
    }

    bool step(int r, int dir)
    {
        const RowDef &d = kRows[r];
        int &v = s_pc.val.v[d.setting];
        if (d.kind == kSlider)
        {
            const int n = std::clamp(v + dir, 0, kVolumeSteps);
            if (n == v)
                return false;
            v = n;
            return true;
        }
        int k = -1;
        for (int i = 0; i < d.count; ++i)
            if (d.values[i] == v)
                k = i;
        const int nk = k < 0 ? (dir > 0 ? 0 : d.count - 1) : k + dir;
        if (nk < 0 || nk >= d.count)
            return false;
        v = d.values[nk];
        return true;
    }

    void updateList(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t list)
    {
        GuestCalls g(rdram, ctx, runtime);
        const uint32_t bird = rd32(rdram, list + 4u);
        if (!s_pc.built)
            return;
        if (!bird)
        {
            refresh(g, rdram);
            return;
        }
        const uint32_t buttons = rd16(rdram, bird + 4u) & 0xFFu;
        const bool confirm = (buttons & 1u) != 0, back = (buttons & 2u) != 0;
        const bool up = (buttons & 4u) != 0, down = (buttons & 8u) != 0;
        const bool left = (buttons & 0x10u) != 0, right = (buttons & 0x20u) != 0;
        Text help = rowHelp(s_pc.cur, s_pc.val);
        if (s_pc.prompt)
        {
            if (left || right)
            {
                const int n = std::clamp(s_pc.promptChoice + (right ? 1 : -1), 0, 1);
                if (n == s_pc.promptChoice)
                    g.call(kSound, {kSoundBuzz});
                s_pc.promptChoice = n;
            }
            g.call(kBirdTo, {bird, xy(s_pc.ask.bird[s_pc.promptChoice][0], s_pc.ask.bird[s_pc.promptChoice][1])});
            g.call(rd32(rdram, rd32(rdram, bird) + 0x10u), {bird});
            help = kTxtHelpRestart;
            if (back)
                s_pc.prompt = false; // back to the list
            else if (confirm)
            {
                saveValues(s_pc.val, s_pc.loaded);
                s_pc.loaded = s_pc.val;
                s_pc.prompt = false;
                refresh(g, rdram);
                g.call(rd32(rdram, rd32(rdram, list) + 0x20u), {list, 0u}); // close, as Back does
                // The screen (FUN_00325430) reads the same buttons once the list is closed: confirm there opens
                // Adjust Screen, Back leaves. Seen as Back, as when nothing was changed.
                wr16(rdram, bird + 4u, static_cast<uint16_t>((rd16(rdram, bird + 4u) & ~1u) | 2u));
                if (s_pc.promptChoice == 0)
                    restartGame();
                return;
            }
        }
        else
        {
            bool moved = false;
            if (up)
            {
                s_pc.cur = s_pc.cur > 0 ? s_pc.cur - 1 : kRowCount - 1;
                moved = true;
            }
            if (down)
            {
                s_pc.cur = s_pc.cur < kRowCount - 1 ? s_pc.cur + 1 : 0;
                moved = true;
            }
            g.call(kBirdTo, {bird, xy(s_pc.rows[s_pc.cur].birdX, s_pc.rows[s_pc.cur].birdY)});
            g.call(rd32(rdram, rd32(rdram, bird) + 0x10u), {bird});
            const RowDef &d = kRows[s_pc.cur];
            if (back)
            {
                if (s_pc.val == s_pc.loaded)
                {
                    g.call(rd32(rdram, rd32(rdram, list) + 0x20u), {list, 0u});
                    return;
                }
                s_pc.prompt = true;
                s_pc.promptChoice = 0;
            }
            else if (confirm)
            {
                if (s_pc.cur == kFirstButton)
                    s_pc.val = Values{};
                else
                    g.call(kSound, {kSoundBuzz});
            }
            else if (!moved && (left || right) && d.kind != kButton)
            {
                if (!rowEnabled(s_pc.cur, s_pc.val) || !step(s_pc.cur, right ? 1 : -1))
                    g.call(kSound, {kSoundBuzz});
            }
            help = s_pc.prompt ? kTxtHelpRestart : rowHelp(s_pc.cur, s_pc.val);
        }
        const bool onSetting = !s_pc.prompt && kRows[s_pc.cur].kind != kButton;
        setRegistryValue(rdram, rd32(rdram, list + 0x200u), 0x18u, helpValue(help, onSetting ? 0x3E112Bu : 0x0F052Bu));
        refresh(g, rdram);
    }
} // namespace legendia::pc_settings
