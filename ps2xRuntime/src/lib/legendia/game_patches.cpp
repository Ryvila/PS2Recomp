// [legendia] Optional game patches (legendia.ini), applied to EE RAM at every vblank as PCSX2 applies its
// "continuous" pnach patches. Only data writes live here; patches that change game code need the recompiler.
//
// The codes are PCSX2's extended codes from its patch database (patches.zip, SLUS-21201_43AB7214.pnach):
//   0aaaaaaa 000000vv  8-bit write     1aaaaaaa 0000vvvv  16-bit write     2aaaaaaa vvvvvvvv  32-bit write
//   Daaaaaaa 0000vvvv  apply the next line only if the 16-bit value at a is vvvv
//   Ennnvvvv taaaaaaa  apply the next nnn lines only if the 16-bit value at a is (t = 0) / is not (t = 1) vvvv
#include <unordered_map>
#include <atomic>
#include <cstdint>
#include <set>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/legendia/frame_interpolation.h"
#include "runtime/ee_scheduler.h"

extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug; // the vblank number (for the debug log)

namespace
{
    struct Code
    {
        uint32_t first;
        uint32_t second;
    };

    // [No-Interlacing] (PCSX2 patch database): the game builds its frame in the buffer at FBP 0xE0 and then draws
    // a field-resolution copy into FBP 0 for the TV, blended with the previous frame (ALPHA FIX ~0x40/0x60 from
    // 0x3DB094/0x3DB095, written into the copy packet at 0x3EF570 by 0x137810): that copy is the game's soft
    // "post-process blur" and its motion blur; DISPFB (sceGsDispEnv at 0x3F9740, +0x10) points the
    // display at FBP 0. The patch points it at the unblurred frame instead (0x1000 -> 0x10E0: FBW 8, FBP 0xE0).
    const std::vector<Code> kNoInterlace = {
        {0xD03F9750u, 0x00001000u},
        {0x103F9750u, 0x000010E0u},
    };

    // [Widescreen 16:9] (PCSX2 patch database; the 2D fixes by Arapapa). Data: the camera's aspect (0x3DAFA0 = 0.65)
    // and field of view (0x3BFAB0 = 2.3). The code changes are game hooks (legendiaGameHook below); the patch's own
    // code caves at 0xC0000/0xC0020 do the same multiplications.
    const std::vector<Code> kWidescreen = {
        {0x203DAFA0u, 0x3F266666u},
        {0x203BFAB0u, 0x40133333u},
    };

    uint16_t read16(const uint8_t *rdram, uint32_t address)
    {
        uint16_t value = 0;
        std::memcpy(&value, rdram + (address & (PS2_RAM_SIZE - 1u) & ~1u), sizeof(value));
        return value;
    }

    uint32_t read32(const uint8_t *rdram, uint32_t address)
    {
        uint32_t value = 0;
        std::memcpy(&value, rdram + (address & (PS2_RAM_SIZE - 1u) & ~3u), sizeof(value));
        return value;
    }

    void write(uint8_t *rdram, uint32_t address, uint32_t value, uint32_t bytes)
    {
        address &= (PS2_RAM_SIZE - 1u);
        if (address + bytes > PS2_RAM_SIZE)
            return;
        std::memcpy(rdram + address, &value, bytes);
    }

    void run(uint8_t *rdram, const std::vector<Code> &codes)
    {
        size_t skip = 0;
        for (size_t i = 0; i < codes.size(); ++i)
        {
            if (skip > 0)
            {
                --skip;
                continue;
            }
            const uint32_t type = codes[i].first >> 28;
            const uint32_t address = codes[i].first & 0x0FFFFFFFu;
            const uint32_t value = codes[i].second;
            switch (type)
            {
            case 0x0:
                write(rdram, address, value & 0xFFu, 1u);
                break;
            case 0x1:
                write(rdram, address, value & 0xFFFFu, 2u);
                break;
            case 0x2:
                write(rdram, address, value, 4u);
                break;
            case 0xD:
                if (read16(rdram, address) != (value & 0xFFFFu))
                    skip = 1;
                break;
            case 0xE:
            {
                const uint32_t lines = (codes[i].first >> 16) & 0xFFFu;
                const uint16_t wanted = static_cast<uint16_t>(codes[i].first & 0xFFFFu);
                const bool notEqual = (value >> 28) != 0u;
                const bool equal = read16(rdram, value & 0x0FFFFFFFu) == wanted;
                if (equal == notEqual)
                    skip = lines;
                break;
            }
            default:
                break;
            }
        }
    }
}

bool legendiaWidescreen()
{
    static const bool s_widescreen = std::getenv("PS2X_PATCH_WIDESCREEN") != nullptr;
    return s_widescreen;
}

// [legendia] legendia.ini [graphics] widescreen_hud (with widescreen): the game's flat HUD at its 4:3 width. The
// picture is stretched to 16:9, so a 2D element drawn at the PS2's 512-pixel width shows a third wider than on a 4:3
// TV; the widescreen patch already narrows the text (0x238DB0). Each element is narrowed where the game builds it.
bool legendiaWidescreenHud()
{
    static const bool s_hud = legendiaWidescreen() && std::getenv("PS2X_PATCH_WIDESCREEN_HUD") != nullptr;
    return s_hud;
}

namespace
{
    // The text window (FUN_0023A780: the 9-slice frame behind the dialogue text, 24 vertices). Each vertex is put
    // together at batch+0x1200 (ST, colour, position) and added with FUN_0015C3B0; the position's x (at +0x1220) is
    // relative to the screen's centre (the box spans -245..246), so x * 0.75 narrows the frame about the centre, where
    // the text already is. The stores of x (swc1 $f1, 0x1220(base)): the first eight with base s4, the rest s0.
    constexpr uint32_t kTextWindowX[] = {0x23A8C4u, 0x23A918u, 0x23A970u, 0x23A9C8u, 0x23AA28u, 0x23AA88u, 0x23AAE0u, 0x23AB3Cu,
                                         0x23ABACu, 0x23AC04u, 0x23AC5Cu, 0x23ACB4u, 0x23AD14u, 0x23AD74u, 0x23ADD0u, 0x23AE2Cu,
                                         0x23AE94u, 0x23AEECu, 0x23AF44u, 0x23AFA0u, 0x23B000u, 0x23B064u, 0x23B0C0u, 0x23B118u};

    // The 2D picture (FUN_00239D00: a textured quad, 4 vertices, x and x + width from the object at +0x14/+0x18,
    // relative to the centre). The stores of x: bases s1, s1, s1, s0.
    constexpr uint32_t kPictureX[] = {0x239DECu, 0x239E58u, 0x239EC4u, 0x239F38u};

    // The 2D strip (FUN_0023B800: 8 vertices, e.g. the line under an area's name). The stores of x and their bases.
    constexpr uint32_t kStripX[] = {0x23B964u, 0x23B9C8u, 0x23BA28u, 0x23BA90u, 0x23BAF8u, 0x23BB68u, 0x23BBCCu, 0x23BC34u};
    constexpr int kStripBase[] = {20, 20, 20, 17, 17, 17, 17, 16}; // s4, s1, s0

    // x * 0.75 for the vertex just stored at base + 0x1220.
    void narrowX(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, int base)
    {
        const uint32_t at = GPR_U32(ctx, base) + 0x1220u;
        uint32_t bits = READ32(at);
        float x = 0.0f;
        std::memcpy(&x, &bits, 4);
        x = FPU_MUL_S(x, 0.75f);
        std::memcpy(&bits, &x, 4);
        WRITE32(at, bits);
    }

    // Only the dialogue's. Both draw functions are the virtual draw of the game's 2D classes, used by the menus, the
    // logos and the field's marks too.
    // - The text window frame: the dialogue is a window drawn by FUN_001EC150 (the window with its opening zoom; it
    //   calls its child's draw at 0x1EC288, so a child's saved return address is 0x1EC290), with the frame as that
    //   child, while the game's text mode (u16 at 0x3DB098) is 0x20, the mode in which the widescreen patch narrows
    //   the text (0x238DB0). FUN_001EC150 also shows a box in the menus (text mode 0x12); its text is not narrowed,
    //   so neither is its box.
    // - The "next" mark: a picture in a window of its own (layer 19; the dialogue's is layer 18). The dialogue's
    //   update FUN_0027E6D0 (dialogue object in s0) moves it every frame (its bobbing) through its position setter
    //   (jalr at 0x27EC94, the mark in a0), which tells which picture it is. It is narrowed only when a dialogue frame
    //   was drawn in the same frame's layer 18 (the windows are drawn layer by layer from FUN_001EBB60, a0 = layer),
    //   or when the dialogue moved it in one of the last two frames: a skit's dialogue has no frame (the text over a
    //   dark band), and its mark stayed a third too wide (user's round 2026-12-11_222157).
    // PS2X_HUD_LOG=1 (debug): each window made (its maker), and each window and frame drawn, once per kind.
    bool hudLog()
    {
        static const bool s = std::getenv("PS2X_HUD_LOG") != nullptr;
        return s;
    }
    uint64_t hudVblank()
    {
        return ::g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
    }
    uint32_t s_markObject = 0;      // the picture the dialogue last moved
    uint32_t s_markAge = 99;        // layer-18 passes since the dialogue last moved it
    bool s_dialogueFrameDrawn = false; // a dialogue frame was drawn since layer 18 began
    bool s_narrowPicture = false;      // the picture being drawn is the mark
    uint32_t s_mapWindow = 0;          // the minimap's window (FUN_002948C0, the controller's +0x48)
    uint32_t s_drawnWindow = 0;        // the window FUN_001EC150 is drawing (0: none)
    // The choice prompt (e.g. on the world map at an area's entrance: the area's name, a line, and "Enter"/"Cancel"
    // with the buttons' pictures): a window in layer 19 at the screen's left edge (-256, -172), made by FUN_00284470
    // (the object in s4, the window at +0) with its matrix set once (0x284930). Its text is narrowed by the
    // widescreen patch (about the window's origin, the left edge), its pictures and its line are not; narrowing the
    // window's matrix would narrow the text twice. So while it is drawn, the pictures' and the strip's x * 0.75 (local
    // to the window, so about the left edge as the text): as on the PS2 in 4:3.
    // (The window's place is checked too, as its memory may later hold another window.)
    uint32_t s_promptWindow = 0;
    // The skit notice (the field's upper right: the place's name, the "Skit!" bubble and the face): built the same
    // way by FUN_00210D10 (the object in s2, the window at +0, layer 19, at (236, 204), matrix set at 0x211068). Its
    // text is narrowed about the window's origin too, so its pictures are narrowed the same way (x * 0.75 locally).
    uint32_t s_skitWindow = 0;
    // The choice box (a shop's Buy/Sell/Leave, the bakery's Bake/Instructions/Cancel, a dialogue's choices): built
    // by FUN_0027F5C0 with two windows at the screen's centre, the box (the object's +8, built from 0x27FDD8; its
    // frame is the window's child, narrowed like the dialogue's) and the cursor (+4, built from 0x27FCEC): the
    // highlight bar under the chosen row (a frame and a strip through the tint container FUN_002389B0) and the bird.
    // The rows' text is narrowed by the widescreen patch about the centre, the cursor's window was not, so the bar
    // stuck out of the box on the right. Its pieces are narrowed about the centre too (x * 0.75), in text mode 0x20.
    uint32_t s_choiceCursorWindow = 0;
    bool drawingChoiceCursor(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        return s_choiceCursorWindow != 0 && s_drawnWindow == s_choiceCursorWindow && READ16(0x3DB098u) == 0x0020u;
    }
    // The message box ("Acquired Basket!", "Acquired a recipe for Toast!": a line across the screen's middle with
    // the bobbing "next" mark under it): the class FUN_00284C70 builds (its update FUN_00285040), one window in
    // layer 19 at the screen's centre, built from 0x284EBC, holding a tint container with the frame (496 wide,
    // -248..248), the text (centred, narrowed by the widescreen patch) and the mark's picture. Its frame and mark
    // were not narrowed: the box spanned the whole 16:9 screen (the user, 2026-12-14). Narrowed about the centre
    // (x * 0.75) like the dialogue's, in text mode 0x20.
    uint32_t s_messageWindow = 0;
    bool drawingMessageBox(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        return s_messageWindow != 0 && s_drawnWindow == s_messageWindow && READ16(0x3DB098u) == 0x0020u;
    }
    // The boot logos (namco, MelFes, Sofdec/ADX): FUN_00204240 shows each as one picture over the whole screen
    // (512x512 from x = -256, in a window of layer 17 whose origin is the screen's centre; the picture made at
    // 0x2042FC, kept at +0x24 of the logo's object). The picture keeps covering the whole screen, but its texture
    // coordinate u is widened about the picture's middle (by 1/0.75): the logo gets its 4:3 proportions and the
    // texture's clamped edge (the logo's plain background) fills the sides. u of the left vertices is the picture's
    // +0x24, of the right ones +0x2C; the draw has just stored it at base + 0x1200 when x is stored.
    uint32_t s_logoPicture = 0;
    bool s_logoDrawing = false;
    float s_logoUMiddle = 0.0f;

    // The message box at boot ("Checking memory card...", made by FUN_003054C0): the class built by FUN_00357DF0
    // (also the menus' panels, which are not narrowed), whose window
    // (FUN_001EBEA0 called from 0x357E38, layer a1) holds the frame, the text and the gauge. Its text is drawn in
    // text mode 0x12, which the widescreen patch leaves wide, so the whole window is narrowed: while FUN_001EC150
    // draws it (the window's matrix is set at 0x1EC17C from +0x10), m00 and the translation x (+0x40, the box's left
    // edge, relative to the screen's centre) are * 0.75, and put back after the child's draw (0x1EC290). Windows
    // constructed from anywhere else leave the set (the memory is reused). Not in text mode 0x20 (its text is narrowed
    // already) nor when the window opens with its zoom (flag 2: no matrix at +0x10 is used).
    // The title screen's two windows are narrowed the same way: the logo (layer 14, built at 0x204CE4) and "PRESS
    // START BUTTON" with the copyright (layer 15, 0x204D64), both pictures only, origin at the screen's centre; the
    // title screen runs in text mode 0x20, which does not matter here (no text). Its background is drawn otherwise
    // and keeps covering the whole screen.
    // The marks over a character's head (the speech bubble with "...", "?", "!", the sweat drop and the like): each
    // a window in layer 0 made at 0x21B7BC (from FUN_0021B4xx, the caller's return address 0x21B538), placed at the
    // character's projected place, holding two pictures (the bubble, 45 wide about the window's origin, and the
    // sign in it, 32 wide); the window's m00 is its pop-in scale (0.7 .. 1.0). Drawn 4/3 too wide in widescreen
    // (the user, 2026-12-14). Narrowed the same way, but about the window's own origin: m00 * 0.75 only, the
    // translation (the place over the head, from the widescreen projection) is kept.
    // The set is a map from the window's address, without a size limit: a scene makes dozens of head marks (83 in
    // five minutes of the Bouncers' scene), their memory is seldom reused by another maker, and a table of 16 was
    // full after the first few, so the later marks stayed wide (the user, 2026-12-14). An entry goes when a window
    // is constructed at its address from anywhere else; the constructor is not a hot path.
    // The overview maps in the story scenes (Jay's "Vaclav's main force is camped in this area"): event pictures.
    // The event command FUN_001DA7E0 puts a picture object (FUN_002189B0: a0 = object, a1 = the file, 0x10000 + the entry of MAP.AFS;
    // object +4 = its window, layer 17, made at 0x218B74) in one of four slots at *(0x3DB2D0) + 0x58. A map is
    // three of them: the land (entry 710, the whole Legacy, or 711, the mainland; 384 wide about the screen's
    // centre), the mark that points at a place (709) and the paper behind (781, a small picture with the colour
    // running from dark at the left to light at the right, stretched over the whole screen). In widescreen the
    // land and the mark are 4/3 too wide (the user, 2026-12-15): their windows are narrowed about the screen's
    // centre like a box window (m00 and the translation x * 0.75 for the draw), and the paper keeps covering the
    // whole width. A scene may lay more over the land (708: the red route of Vaclav's army with its labels, drawn
    // for the land's place; left wide at first, it sat too far right, the user, 2026-12-15), so the rule is by
    // what is shown, not by a list: while a land picture is in a slot, every event picture but the paper is
    // narrowed. The slots are read at the draw, so nothing
    // goes stale; the file of each object is noted at its constructor (every object passes it).
    std::unordered_map<uint32_t, uint32_t> s_eventPictureFile; // picture object -> its entry of MAP.AFS
    bool isMapPieceWindow(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t window)
    {
        (void)ctx;
        (void)runtime;
        static const bool s_off = std::getenv("PS2X_HUD_NO_MAP_PICTURES") != nullptr;
        const uint32_t holder = READ32(0x3DB2D0u);
        if (s_off || holder == 0u || s_eventPictureFile.empty())
            return false;
        // (A file number is the archive, 1 = MAP.AFS, in the upper half and the entry in the lower.)
        const uint32_t kLand = 0x10000u + 710u, kMainland = 0x10000u + 711u, kPaper = 0x10000u + 781u;
        bool land = false;
        uint32_t mine = 0;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            const uint32_t object = READ32(holder + 0x58u + i * 4u);
            if (object == 0u)
                continue;
            const auto it = s_eventPictureFile.find(object);
            if (it == s_eventPictureFile.end())
                continue;
            if (it->second == kLand || it->second == kMainland)
                land = true;
            if (READ32(object + 4u) == window)
                mine = it->second;
        }
        return land && mine != 0u && mine != kPaper;
    }

    // The town plans (entries 782-786 of MAP.AFS, five variants of one plan that differ in where the "you are
    // here" figure stands): one event picture over the whole screen (512 wide from x = -256), the paper, its frame
    // and the plan all in the one image, so there is no paper behind to leave wide. Outside the frame the image
    // has a plain band (about 203,175,144, 7 pixels, the same left and right). The picture is narrowed to its 4:3
    // width about the screen's centre and the sides are filled with one colour of that band (the user's choice,
    // 2026-12-15; drawing the texture's clamped edge column out to the sides, as the boot logos do, left faint
    // horizontal stripes, because that column's colour changes from row to row).
    // The picture's draw FUN_00239D00 is a triangle strip (FUN_001602C0(batch, 4): the primitive, not a count) of
    // four vertices, each built at batch + 0x1200 (ST, colour, position: 0x30 bytes) and copied into the batch's
    // vertex buffer by FUN_0015C3B0 (batch + [+0x1250] * 0x900 + [+0x1254] * 0x30; +0x1254 and +0x1258 count them;
    // the buffer is handed on at 48). The strip is made longer here, in the same buffer: four vertices before the
    // picture's (the left side, x from the picture's old left edge to its new one) and four after (the right
    // side), all with the one texture coordinate of a band texel (3.5 of 512 from the left, half way down), so a
    // side is one colour whatever the filter, and from a texture pack's image when one replaces the picture. Where
    // a side meets the picture two vertices share their places, so the joining triangles have no area.
    // The picture is the object's +8.
    bool isTownPlanPicture(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t picture)
    {
        (void)ctx;
        (void)runtime;
        static const bool s_off = std::getenv("PS2X_HUD_NO_MAP_PICTURES") != nullptr;
        const uint32_t holder = READ32(0x3DB2D0u);
        if (s_off || holder == 0u || s_eventPictureFile.empty())
            return false;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            const uint32_t object = READ32(holder + 0x58u + i * 4u);
            if (object == 0u || READ32(object + 8u) != picture)
                continue;
            const auto it = s_eventPictureFile.find(object);
            return it != s_eventPictureFile.end() && it->second >= 0x10000u + 782u && it->second <= 0x10000u + 786u;
        }
        return false;
    }

    bool s_townDrawing = false; // FUN_00239D00 is drawing a town plan: narrowed, with the sides added
    uint32_t s_townPicture = 0; // (that picture: s0 holds the batch from the last vertex on)
    float readFloat(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t at)
    {
        (void)ctx;
        (void)runtime;
        const uint32_t bits = READ32(at);
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    // One side of a town plan: a quad from x0 to x1 over the picture's height, appended to the batch's strip.
    void addTownSide(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t batch, uint32_t picture, float x0, float x1)
    {
        const float l = readFloat(rdram, ctx, runtime, picture + 0x24u), t = readFloat(rdram, ctx, runtime, picture + 0x28u);
        const float r = readFloat(rdram, ctx, runtime, picture + 0x2Cu), b = readFloat(rdram, ctx, runtime, picture + 0x30u);
        const float u = l + (r - l) * (3.5f / 512.0f), v = t + (b - t) * 0.5f;
        const float top = static_cast<float>(static_cast<int16_t>(READ16(picture + 0x16u)));
        const float bottom = static_cast<float>(static_cast<int16_t>(READ16(picture + 0x16u)) - static_cast<int16_t>(READ16(picture + 0x1Au)));
        const uint32_t z = READ32(GPR_U32(ctx, 28) - 0x77C0u);
        const float xs[4] = {x0, x0, x1, x1}, ys[4] = {top, bottom, top, bottom};
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t count = READ32(batch + 0x1254u);
            const uint32_t at = batch + READ32(batch + 0x1250u) * 0x900u + count * 0x30u;
            uint32_t bits = 0;
            std::memcpy(&bits, &u, 4);
            WRITE32(at + 0x00u, bits);
            std::memcpy(&bits, &v, 4);
            WRITE32(at + 0x04u, bits);
            WRITE32(at + 0x08u, READ32(batch + 0x1208u));
            WRITE32(at + 0x0Cu, READ32(batch + 0x120Cu));
            for (uint32_t k = 0; k < 16u; k += 4u)
                WRITE32(at + 0x10u + k, READ32(batch + 0x1210u + k)); // (the colour, set for the whole picture)
            std::memcpy(&bits, &xs[i], 4);
            WRITE32(at + 0x20u, bits);
            std::memcpy(&bits, &ys[i], 4);
            WRITE32(at + 0x24u, bits);
            WRITE32(at + 0x28u, z);
            WRITE32(at + 0x2Cu, 0u);
            WRITE32(batch + 0x1254u, count + 1u);
            WRITE32(batch + 0x1258u, READ32(batch + 0x1258u) + 1u);
        }
    }

    struct BoxWindow
    {
        bool anyMode = false;    // a title window or a head mark: narrowed in any text mode
        bool keepOrigin = false; // a head mark: the translation x is not scaled
    };
    std::unordered_map<uint32_t, BoxWindow> s_boxWindows;
    bool s_boxNarrowedKeepOrigin = false;
    uint32_t s_boxNarrowed = 0;        // the box window narrowed for this draw (0: none)
    uint32_t s_boxSaved[2] = {};       // its m00 and translation x as they were

    bool isBoxWindow(uint32_t window, bool textNarrowed)
    {
        const auto it = s_boxWindows.find(window);
        if (it == s_boxWindows.end())
            return false;
        s_boxNarrowedKeepOrigin = it->second.keepOrigin;
        return it->second.anyMode || !textNarrowed;
    }

    void scaleFloat(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t at, float k)
    {
        (void)ctx;
        uint32_t bits = READ32(at);
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        v = FPU_MUL_S(v, k);
        std::memcpy(&bits, &v, 4);
        WRITE32(at, bits);
    }

    // NOW LOADING: one sprite drawn by FUN_001500F0 (only through FUN_001509A0, from the loading loop FUN_00165C90),
    // its corner (x, y) in a float pair at a1 = s0, offset by the GS's 1792 at 0x15014C. The far corner is x plus the
    // texture's width (0x1503D0, stored at 0x1503E8). Both narrowed about
    // the screen's centre (x 256 + 1792: the frame is 512 wide, fbw 8).

    // A texture pack's buttons (the PC renderer's replacement pack, e.g. the HD remaster's UI/Buttons) are drawn for
    // a stretched widescreen picture: each button 0.75 of its width, at the texture's left edge. In the prompt the
    // picture's left edge is then narrowed and its width kept: the button lands where and as wide as the 4:3 one.
    bool texturePackButtons()
    {
        static const bool s_pack = []
        {
            const char *pack = std::getenv("PS2X_TEX_REPLACE");
            const char *renderer = std::getenv("PS2X_GS_RENDERER");
            return pack != nullptr && *pack != 0 && renderer != nullptr && std::string(renderer) == "pc";
        }();
        return s_pack;
    }
    float s_pictureShift = 0.0f; // the prompt's picture with a texture pack: x - 0.25 * its left edge

    bool drawingSkitNotice(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        return s_skitWindow != 0 && s_drawnWindow == s_skitWindow && READ32(s_skitWindow + 0x40u) == 0x436C0000u &&
               READ32(s_skitWindow + 0x44u) == 0x434C0000u; // 236, 204
    }

    bool drawingPrompt(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        return s_promptWindow != 0 && s_drawnWindow == s_promptWindow && READ32(s_promptWindow + 0x40u) == 0xC3800000u &&
               READ32(s_promptWindow + 0x44u) == 0xC32C0000u; // -256, -172
    }

    bool hudX(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        // The minimap: windows (drawn by FUN_001EC150 with their own matrix at +0x10) whose pieces are drawn relative
        // to their origin, the map's centre: the map (tiles, ring, circle mask, marks; the controller's +0x48) and two
        // more at the same place in other layers (+0x60, +0x64: the player's arrow, its view, the mark under the map;
        // these are then scaled by the game's own 0.88 in x). The controller's update FUN_002948C0 (controller in s0)
        // rebuilds each window's matrix every frame (FUN_00130740: identity with the position in row 3), so after it
        // the x row's scale (m00, at window + 0x10) * 0.75 narrows the window about its centre, whatever draws each
        // piece; a piece's own rotation comes first (v * R * W), so the narrowing stays along the screen's x.
        // The clock in the upper left corner is built the same way: its controller's update FUN_00214130 rebuilds
        // four windows at one place (the controller's +0x38, +0x44, +0x3C, +0x40: the face, the numbers, the hands)
        // with FUN_00130740; the hooks follow each `lw v1, window(s0)` after the build.
        if (address == 0x294998u || address == 0x294A20u || address == 0x294BE4u || // lw v1, 0x48/0x60/0x64(s0)
            address == 0x214480u || address == 0x21450Cu || address == 0x214594u || address == 0x214758u) // clock
        {
            if (address == 0x294998u)
                s_mapWindow = GPR_U32(ctx, 3);
            const uint32_t m00 = GPR_U32(ctx, 3) + 0x10u;
            uint32_t bits = READ32(m00);
            float x = 0.0f;
            std::memcpy(&x, &bits, 4);
            x = FPU_MUL_S(x, 0.75f);
            std::memcpy(&bits, &x, 4);
            WRITE32(m00, bits);
            return true;
        }
        // The map's tiles are clipped by a clipping container in the map window (FUN_00239490, drawn while
        // FUN_001EC150 draws that window: 0x1EC27C loads the window's child, the child's draw returns to 0x1EC290). It
        // projects its rectangle through the window's matrix (FUN_00238CB0 -> x, y, w, h floats at sp+0x88) and sets
        // the scissor from it. The widescreen patch alone already makes that 0.75 of its 4:3 width (90 of 120
        // pixels, so the stretched map is cut on its sides), the width the narrowed map needs; the narrowed matrix
        // would narrow it once more (67 pixels, cutting the map's soft edge), so it is widened back about its centre.
        if (address == 0x239F54u) // FUN_00239D00, after its fourth vertex is in the buffer (s0 = the batch)
        {
            if (s_townDrawing)
            {
                s_townDrawing = false;
                const uint32_t batch = GPR_U32(ctx, 16);
                const float right = readFloat(rdram, ctx, runtime, batch + 0x1220u); // (the last vertex: the narrowed right edge)
                addTownSide(rdram, ctx, runtime, batch, s_townPicture, right, FPU_DIV_S(right, 0.75f));
            }
            return true;
        }
        if (address == 0x2189B0u) // FUN_002189B0, an event picture's constructor (a0 = object, a1 = its file)
        {
            if (s_eventPictureFile.size() > 256u)
                s_eventPictureFile.clear();
            s_eventPictureFile[GPR_U32(ctx, 4)] = GPR_U32(ctx, 5);
            if (hudLog())
                std::fprintf(stderr, "[hud] v%llu event picture %08x file %u\n", (unsigned long long)hudVblank(), GPR_U32(ctx, 4), GPR_U32(ctx, 5));
            return true;
        }
        if (address == 0x1EBEA0u) // the window constructor (a0 = window), after its first instruction
        {
            const uint32_t window = GPR_U32(ctx, 4);
            const uint32_t ra = GPR_U32(ctx, 31);
            if (hudLog())
                std::fprintf(stderr, "[hud] v%llu window %08x made from %08x (a1 %u) sp+60 %08x mode %04x\n", (unsigned long long)hudVblank(), window, ra, GPR_U32(ctx, 5), READ32(GPR_U32(ctx, 29) + 0x60u), READ16(0x3DB098u));
            const bool title = ra == 0x204CECu || ra == 0x204D6Cu;
            if (ra == 0x27FCF4u)
                s_choiceCursorWindow = window;
            else if (window == s_choiceCursorWindow)
                s_choiceCursorWindow = 0; // the memory holds another window now
            if (ra == 0x284EC4u)
                s_messageWindow = window;
            else if (window == s_messageWindow)
                s_messageWindow = 0;
            // A box only when FUN_00357DF0 was called from FUN_003054C0 (its return address, saved at FUN_00357DF0's
            // sp + 0x30, is sp + 0x60 here, after the constructor's addiu sp, -0x30): the same class makes the menus'
            // whole-screen panels (from FUN_00305050), which stay wide.
            const bool box = ra == 0x357E40u && READ32(GPR_U32(ctx, 29) + 0x60u) == 0x3054DCu;
            const bool headMark = ra == 0x21B7C4u;
            if (box || title || headMark)
                s_boxWindows[window] = BoxWindow{title || headMark, headMark};
            else
                s_boxWindows.erase(window);
            return true;
        }
        if (address == 0x1EC168u) // FUN_001EC150: lhu v0, 0x6E(s0) (the window has a child to draw)
        {
            const uint32_t window = GPR_U32(ctx, 16);
            bool narrow = false;
            if (s_boxNarrowed == 0 && (GPR_U32(ctx, 2) & 2u) == 0u)
            {
                if (isMapPieceWindow(rdram, ctx, runtime, window))
                {
                    narrow = true;
                    s_boxNarrowedKeepOrigin = false;
                }
                else
                    narrow = isBoxWindow(window, READ16(0x3DB098u) == 0x0020u);
            }
            if (narrow)
            {
                s_boxNarrowed = window;
                s_boxSaved[0] = READ32(window + 0x10u);
                s_boxSaved[1] = READ32(window + 0x40u);
                scaleFloat(rdram, ctx, runtime, window + 0x10u, 0.75f);
                if (!s_boxNarrowedKeepOrigin)
                    scaleFloat(rdram, ctx, runtime, window + 0x40u, 0.75f);
            }
            return true;
        }
        if (address == 0x1EC27Cu)
        {
            s_drawnWindow = GPR_U32(ctx, 16);
            if (hudLog())
            {
                static std::set<uint64_t> seen;
                const uint32_t w = s_drawnWindow;
                if (seen.insert((hudVblank() >> 6 << 50) ^ (uint64_t(READ32(w + 0x10u)) << 3) ^ (uint64_t(READ32(w + 0x5Cu)) << 7) ^ (uint64_t(w) << 32) | (uint64_t(READ16(0x3DB098u)) << 16) | READ16(w + 0x6Eu)).second)
                    std::fprintf(stderr, "[hud] v%llu window %08x drawn: mode %04x flags %04x m00 %08x alpha %08x x %08x y %08x\n", (unsigned long long)hudVblank(), w, READ16(0x3DB098u), READ16(w + 0x6Eu), READ32(w + 0x10u), READ32(w + 0x5Cu), READ32(w + 0x40u), READ32(w + 0x44u));
            }
            return true;
        }
        if (address == 0x1EC290u)
        {
            if (s_boxNarrowed != 0 && s_boxNarrowed == s_drawnWindow)
            {
                WRITE32(s_boxNarrowed + 0x10u, s_boxSaved[0]);
                WRITE32(s_boxNarrowed + 0x40u, s_boxSaved[1]);
                s_boxNarrowed = 0;
            }
            s_drawnWindow = 0;
            return true;
        }
        if (address == 0x2394BCu) // FUN_00239490: addiu v0, sp, 0x88 (the projected rectangle is in place)
        {
            if (s_mapWindow != 0 && s_drawnWindow == s_mapWindow)
            {
                const uint32_t sp = GPR_U32(ctx, 29);
                float x = 0.0f, w = 0.0f;
                uint32_t bits = READ32(sp + 0x88u);
                std::memcpy(&x, &bits, 4);
                bits = READ32(sp + 0x90u);
                std::memcpy(&w, &bits, 4);
                const float wide = FPU_DIV_S(w, 0.75f);
                x = FPU_SUB_S(x, FPU_MUL_S(FPU_SUB_S(wide, w), 0.5f));
                std::memcpy(&bits, &x, 4);
                WRITE32(sp + 0x88u, bits);
                std::memcpy(&bits, &wide, 4);
                WRITE32(sp + 0x90u, bits);
            }
            return true;
        }
        if (address == 0x150150u || address == 0x1503E8u) // FUN_001500F0: x of NOW LOADING's near / far corner
        {
            const uint32_t at = GPR_U32(ctx, 16);
            uint32_t bits = READ32(at);
            float x = 0.0f;
            std::memcpy(&x, &bits, 4);
            if (address == 0x150150u)
            {
                x = FPU_ADD_S(2048.0f, FPU_MUL_S(FPU_SUB_S(x, 2048.0f), 0.75f));
            }
            else
            {
                const float width = static_cast<float>(static_cast<int16_t>(READ16(READ32(GPR_U32(ctx, 17)) + 0x46u)));
                x = FPU_SUB_S(x, FPU_MUL_S(width, 0.25f)); // narrowed left + width * 0.75
            }
            std::memcpy(&bits, &x, 4);
            WRITE32(at, bits);
            return true;
        }
        if (address == 0x204304u) // FUN_00204240: sw v0, 0x24(s1): v0 = the logo's picture
        {
            s_logoPicture = GPR_U32(ctx, 2);
            return true;
        }
        if (address == 0x211070u) // FUN_00210D10, after the skit notice's matrix: s2 = the object, the window at +0
        {
            s_skitWindow = READ32(GPR_U32(ctx, 18));
            return true;
        }
        if (address == 0x284938u) // FUN_00284470, after the prompt window's matrix: s4 = the object, the window at +0
        {
            s_promptWindow = READ32(GPR_U32(ctx, 20));
            return true;
        }
        if (address >= kStripX[0] && address <= kStripX[7])
        {
            for (size_t i = 0; i < 8; ++i)
                if (kStripX[i] == address)
                {
                    if (hudLog())
                    {
                        static std::set<uint64_t> seenS;
                        const int sb = kStripBase[i];
                        const uint32_t xbits = READ32(GPR_U32(ctx, sb) + 0x1220u);
                        float xf = 0.0f;
                        std::memcpy(&xf, &xbits, 4);
                        if (seenS.insert((hudVblank() >> 6 << 40) ^ (uint64_t(i) << 60) ^ (uint64_t(s_drawnWindow) << 32) ^ xbits).second)
                            std::fprintf(stderr, "[hud] v%llu strip corner %zu x %.2f (window %08x, mode %04x)\n", (unsigned long long)hudVblank(), i, xf, s_drawnWindow, READ16(0x3DB098u));
                    }
                    if (drawingPrompt(rdram, ctx, runtime) || drawingChoiceCursor(rdram, ctx, runtime))
                        narrowX(rdram, ctx, runtime, kStripBase[i]);
                    return true;
                }
            return false;
        }
        if (address == 0x1EBB78u) // FUN_001EBB60: s0 = 0x4A57E0 + layer * 4
        {
            if (GPR_U32(ctx, 16) == 0x4A57E0u + 18u * 4u)
            {
                s_dialogueFrameDrawn = false;
                if (s_markAge < 99u)
                    ++s_markAge;
            }
            return true;
        }
        if (address == 0x27EC90u) // FUN_0027E6D0, before the mark's position setter: a0 = the mark
        {
            s_markObject = GPR_U32(ctx, 4);
            s_markAge = 0;
            return true;
        }
        if (address >= kTextWindowX[0] && address <= kTextWindowX[23])
        {
            for (size_t i = 0; i < 24; ++i)
                if (kTextWindowX[i] == address)
                {
                    // (FUN_0023A780 keeps ra at sp+0x70)
                    if (hudLog())
                    {
                        static std::set<uint64_t> seenX;
                        const int xb = i < 8 ? 20 : 16;
                        const uint32_t xbits = READ32(GPR_U32(ctx, xb) + 0x1220u);
                        float xf = 0.0f;
                        std::memcpy(&xf, &xbits, 4);
                        if (seenX.insert((hudVblank() >> 6 << 40) ^ (uint64_t(i) << 60) ^ (uint64_t(s_drawnWindow) << 32) ^ xbits ^ (uint64_t(READ32(GPR_U32(ctx, 29) + 0x70u)) << 8)).second)
                            std::fprintf(stderr, "[hud] v%llu frame corner %zu x %.2f (window %08x, m00 %08x, wx %08x, mode %04x, ra %08x, frame %08x)\n", (unsigned long long)hudVblank(), i, xf, s_drawnWindow, s_drawnWindow ? READ32(s_drawnWindow + 0x10u) : 0u, s_drawnWindow ? READ32(s_drawnWindow + 0x40u) : 0u, READ16(0x3DB098u), READ32(GPR_U32(ctx, 29) + 0x70u), GPR_U32(ctx, 4));
                    }
                    if (hudLog() && i == 0)
                    {
                        static std::set<uint64_t> seen;
                        if (seen.insert((uint64_t(READ32(GPR_U32(ctx, 29) + 0x70u)) << 32) | (uint64_t(READ16(0x3DB098u)) << 16) | (s_drawnWindow & 0xFFFFu)).second)
                            std::fprintf(stderr, "[hud] frame drawn: ra %08x mode %04x in window %08x\n", READ32(GPR_U32(ctx, 29) + 0x70u), READ16(0x3DB098u), s_drawnWindow);
                    }
                    if (READ16(0x3DB098u) == 0x0020u && READ32(GPR_U32(ctx, 29) + 0x70u) == 0x1EC290u)
                    {
                        s_dialogueFrameDrawn = true;
                        narrowX(rdram, ctx, runtime, i < 8 ? 20 : 16); // s4, s0
                    }
                    else if (drawingChoiceCursor(rdram, ctx, runtime) || // the choice box's highlight bar
                             drawingMessageBox(rdram, ctx, runtime))
                        narrowX(rdram, ctx, runtime, i < 8 ? 20 : 16);
                    return true;
                }
        }
        else if (address >= kPictureX[0] && address <= kPictureX[3])
        {
            for (size_t i = 0; i < 4; ++i)
                if (kPictureX[i] == address)
                {
                    if (hudLog())
                    {
                        static std::set<uint64_t> seenP;
                        const int pb = i < 3 ? 17 : 16;
                        const uint32_t xbits = READ32(GPR_U32(ctx, pb) + 0x1220u);
                        float xf = 0.0f;
                        std::memcpy(&xf, &xbits, 4);
                        if (seenP.insert((hudVblank() >> 6 << 40) ^ (uint64_t(i) << 60) ^ (uint64_t(s_drawnWindow) << 32) ^ xbits).second)
                            std::fprintf(stderr, "[hud] v%llu picture corner %zu x %.2f (window %08x, mode %04x, picture %08x)\n", (unsigned long long)hudVblank(), i, xf, s_drawnWindow, READ16(0x3DB098u), GPR_U32(ctx, 16));
                    }
                    // (FUN_00239D00: the picture is in s0 until the last vertex, which reuses s0 for the batch)
                    if (i == 0)
                    {
                        const bool prompt = drawingPrompt(rdram, ctx, runtime);
                        s_narrowPicture = ((s_dialogueFrameDrawn || s_markAge <= 2u) && GPR_U32(ctx, 16) == s_markObject && READ16(0x3DB098u) == 0x0020u) ||
                                          (prompt && !texturePackButtons()) || drawingSkitNotice(rdram, ctx, runtime) ||
                                          drawingChoiceCursor(rdram, ctx, runtime) || drawingMessageBox(rdram, ctx, runtime);
                        s_logoDrawing = s_logoPicture != 0 && GPR_U32(ctx, 16) == s_logoPicture;
                        // (A town plan: its 12 vertices must fit before the buffer is handed on at 48.)
                        const uint32_t batch = GPR_U32(ctx, 17);
                        s_townDrawing = !s_logoDrawing && !s_narrowPicture && READ32(batch + 0x1254u) + 12u < 0x30u &&
                                        isTownPlanPicture(rdram, ctx, runtime, GPR_U32(ctx, 16));
                        if (s_townDrawing)
                        {
                            s_townPicture = GPR_U32(ctx, 16);
                            const float left = readFloat(rdram, ctx, runtime, batch + 0x1220u);
                            addTownSide(rdram, ctx, runtime, batch, GPR_U32(ctx, 16), left, FPU_MUL_S(left, 0.75f));
                        }
                        if (s_logoDrawing)
                        {
                            float l = 0.0f, r = 0.0f;
                            uint32_t bits = READ32(GPR_U32(ctx, 16) + 0x24u);
                            std::memcpy(&l, &bits, 4);
                            bits = READ32(GPR_U32(ctx, 16) + 0x2Cu);
                            std::memcpy(&r, &bits, 4);
                            s_logoUMiddle = FPU_MUL_S(FPU_ADD_S(l, r), 0.5f);
                        }
                        s_pictureShift = 0.0f;
                        if (prompt && texturePackButtons())
                        {
                            float left = 0.0f;
                            const uint32_t bits = READ32(GPR_U32(ctx, 17) + 0x1220u);
                            std::memcpy(&left, &bits, 4);
                            s_pictureShift = FPU_MUL_S(left, 0.25f);
                        }
                    }
                    if (s_logoDrawing)
                    {
                        const int base = i < 3 ? 17 : 16;
                        const uint32_t at = GPR_U32(ctx, base) + 0x1200u;
                        uint32_t bits = READ32(at);
                        float u = 0.0f;
                        std::memcpy(&u, &bits, 4);
                        u = FPU_ADD_S(s_logoUMiddle, FPU_MUL_S(FPU_SUB_S(u, s_logoUMiddle), 4.0f / 3.0f));
                        std::memcpy(&bits, &u, 4);
                        WRITE32(at, bits);
                    }
                    else if (s_narrowPicture || s_townDrawing)
                        narrowX(rdram, ctx, runtime, i < 3 ? 17 : 16); // s1, s0
                    else if (s_pictureShift != 0.0f)
                    {
                        const int base = i < 3 ? 17 : 16; // (in a variable: GPR_U32 is a macro)
                        const uint32_t at = GPR_U32(ctx, base) + 0x1220u;
                        uint32_t bits = READ32(at);
                        float x = 0.0f;
                        std::memcpy(&x, &bits, 4);
                        x = FPU_SUB_S(x, s_pictureShift);
                        std::memcpy(&bits, &x, 4);
                        WRITE32(at, bits);
                    }
                    return true;
                }
        }
        return false;
    }
}

// Game hooks (recomp game_hooks): called after the instruction at `address`, so the patch adjusts its result.
static uint32_t s_rigidPacket = 0; // frame interpolation, see 0x145CBC

void legendiaGameHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
{
    // The models, taken where the game draws them (legendia/model_draw.cpp): first, it is the call made most.
    extern bool legendiaModelDrawHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    if (legendiaModelDrawHook(address, rdram, ctx, runtime))
        return;
    // The text, the same way (legendia/text_draw.cpp).
    extern bool legendiaTextDrawHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    if (legendiaTextDrawHook(address, rdram, ctx, runtime))
        return;
    // The effects (legendia/native_effects.cpp).
    extern bool legendiaFxTakeHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    if (legendiaFxTakeHook(address, rdram, ctx, runtime))
        return;
    // PC Settings in the title menu (legendia/pc_settings/).
    extern bool legendiaPcSettingsHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    if (legendiaPcSettingsHook(address, rdram, ctx, runtime))
        return;
    // Random encounters on/off with Select (legendia/encounter_toggle.cpp).
    extern bool legendiaEncounterHook(uint32_t address, uint8_t *rdram, R5900Context *ctx);
    if (legendiaEncounterHook(address, rdram, ctx))
        return;
    // 60 fps game logic (legendia/fps60.cpp).
    extern bool legendiaFps60Hook(uint32_t address, uint8_t *rdram, R5900Context *ctx);
    if (legendiaFps60Hook(address, rdram, ctx))
        return;
    // Native screen effects (legendia/native_effects.cpp): markers around the effect library's packets.
    extern bool legendiaGsfxHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    if (legendiaGsfxHook(address, rdram, ctx, runtime))
        return;
    // Frame interpolation (legendia/frame_interpolation.h): the transform blocks the VU1 packets carry.
    switch (address)
    {
    case 0x166780u:
    {
        // FUN_001664d0 (boot: loads six files) waits for each with while (FUN_00196460(i) != 3) FUN_0019a080(); the
        // body only runs the CRI servers, which poll the CD read. Nothing changes until an event (the IOP's SIF
        // reply, a timer, a vblank), but each turn cost the host more than its EE time (the reads of the IPU and
        // DMAC registers), more so at 60 fps (EE clock x3): the boot ran at ~48 vblanks/s and the sound underran.
        // As the INTC_STAT spin detection: a turn that sees the same state as the previous one skips its EE time
        // to the next deadline. v0: FUN_00196460's state; the reader's word index and the stream's state byte.
        static uint64_t s_sig = 0, s_cycle = 0;
        const uint32_t state = GPR_U32(ctx, 2);
        const uint32_t handle = READ32(0x3910A8u);
        const uint64_t sig = static_cast<uint64_t>(state) | (static_cast<uint64_t>(READ32(0x3910A4u)) << 8) |
                             (static_cast<uint64_t>(handle ? READ8(handle + 1u) : 0u) << 40);
        EeScheduler &sched = runtime->eeScheduler();
        const uint64_t now = sched.guestCycle();
        if (state != 3u && sig == s_sig && now - s_cycle < 2000000u)
            runtime->eeChargeCycles(static_cast<uint32_t>(std::min<uint64_t>(sched.rawCyclesToNextDeadline(runtime->m_eeBlockCycles), 0xFFFFFFFFull)));
        s_sig = sig;
        s_cycle = sched.guestCycle();
        return;
    }
    case 0x145CBCu: // FUN_00145BA0 (rigid model), after the last sqc2 of rows 0-3: v0 is the packet block (the pointer
                    // the game keeps in its scratchpad state, *($gp-0x7AA0)+0x30).
        s_rigidPacket = GPR_U32(ctx, 2);
        return;
    case 0x145CD4u: // after the light rotation (rows 4-6, 0x130190) is written too: the object is its world matrix, s0.
        if (legendia_interp::enabled())
            legendia_interp::onBlock(1u, GPR_U32(ctx, 16), s_rigidPacket, rdram, runtime->eeScheduler().currentVSyncTick());
        return;
    case 0x146568u: // FUN_00146320 (skeleton), after addiu a3,a3,1: the block of bone a3-1 is at v1; the bone is its
                    // matrix, a1 + 64 * (a3 - 1).
        if (legendia_interp::enabled())
            legendia_interp::onBlock(2u, GPR_U32(ctx, 5) + 64u * (GPR_U32(ctx, 7) - 1u), GPR_U32(ctx, 3), rdram,
                                     runtime->eeScheduler().currentVSyncTick());
        return;
    case 0x143E98u: // FUN_001434D0 (map sections): camera x section matrix, rows 0-3 at v0 (= *($gp-0x7AC4)),
                    // after its last sqc2. The sections come in the same order every frame; the order is the key.
        if (legendia_interp::enabled())
            legendia_interp::onBlock(3u, 0u, GPR_U32(ctx, 2), rdram, runtime->eeScheduler().currentVSyncTick());
        return;
    default:
        break;
    }
    if (!legendiaWidescreen())
        return;
    if (legendiaWidescreenHud() && hudX(address, rdram, ctx, runtime))
        return;
    switch (address)
    {
    // The water ripple over the screen at a random encounter (and other screen ripples of the effect at
    // 0x273900): a 33 x 33 grid of the frame (FUN_00274420, in 1/16 pixels of the 512 x 448 frame) whose vertices
    // FUN_002746E0 pushes along their direction from the ripple's centre by a sine of their distance. FUN_002745A0
    // computes the direction and distance per vertex (dx at 0x274610, the unit vector x 16 at 0x27467C) in the
    // frame's pixels; the frame is shown stretched 4/3 wide, so the rings were ovals. The distance and direction are
    // taken in the screen's proportions (dx x 4/3), and the push's x goes back into the frame's pixels (x 0.75).
    case 0x274610u: // sub.s f0,f0,f12: dx
        ctx->f[0] = FPU_MUL_S(ctx->f[0], 4.0f / 3.0f);
        break;
    case 0x27467Cu: // lwc1 f0,0(sp): the direction's x (x 16)
        ctx->f[0] = FPU_MUL_S(ctx->f[0], 0.75f);
        break;
    case 0x1E89BCu: // lui v0,0xBF80 (-1.0): 2D popup characters on the right, -0.75
        SET_GPR_S32(ctx, 2, static_cast<int32_t>(0xBF400000u));
        break;
    case 0x1E8A60u: // after mov.s f13,f12 / mov.s f14,f12: popup characters on the left, f12 *= 0.75
        ctx->f[12] = FPU_MUL_S(ctx->f[12], 0.75f);
        break;
    case 0x238DB0u: // mul.s f0,f1,f4: font width, scaled while the game's text mode (u16 at 0x3DB098) is 0x20
        if (read16(rdram, 0x3DB098u) == 0x0020u)
            ctx->f[0] = FPU_MUL_S(ctx->f[0], 0.75f);
        break;
    case 0x2AB0D4u: // lui v0,0x424C (51.0): battle portrait, 38.25
        SET_GPR_S32(ctx, 2, static_cast<int32_t>(0x42190000u));
        break;
    case 0x2AB118u: // lui v1,0x424C: battle portrait, 38.25
        SET_GPR_S32(ctx, 3, static_cast<int32_t>(0x42190000u));
        break;
    default:
        break;
    }
}

// Called on the EE thread at every VBlankStart.
void legendiaApplyGamePatches(uint8_t *rdram)
{
    static const bool s_noInterlace = std::getenv("PS2X_PATCH_NOINTERLACE") != nullptr;
    if (!rdram)
        return;
    if (s_noInterlace)
        run(rdram, kNoInterlace);
    if (legendiaWidescreen())
        run(rdram, kWidescreen);
}
