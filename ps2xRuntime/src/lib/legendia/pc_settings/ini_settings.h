#pragma once
// [legendia] PC Settings: the settings as the menu's values, read from and written to legendia.ini.

#include <cctype>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

extern std::string g_legendiaIniPath;                     // main.cpp: the legendia.ini read at start
extern std::vector<std::string> g_legendiaSettingsOptions; // main.cpp: the options it set

namespace legendia::pc_settings
{
    // ---- The settings (legendia.ini) ----------------------------------------------------------------------------
    // The rows' values as choice indices; read from and written to legendia.ini (main.cpp reads it at start).
    enum Setting
    {
        kSetScreen,   // graphics.fullscreen: 0 window, 1 fullscreen
        kSetRes,      // graphics.resolution: 0 = 1, 1 = 2, 2 = 4
        kSetWide,     // graphics.widescreen: 0 off, 1 on
        kSetHud,      // graphics.widescreen_hud
        kSetMovies,   // graphics.letterbox: 0 stretch, 1 4:3, 2 fill
        kSetSharp,    // graphics.no_interlace
        kSetFps,      // graphics.fps: 0 = 30, 1 = 60, 2 = 120
        kSetRenderer, // graphics.renderer: 0 pc, 1 parallel, 2 other (software; no box chosen)
        kSetPack,     // graphics.texture_pack: 0 none, 1 the pack
        kSetFilter,   // graphics.texture_filter: 0 off, 1 on (16; another number in the ini counts as on and stays)
        kSetSmoke,    // graphics.soft_smoke: 0 off, 1 on
        kSetFast,     // loading.fast
        kSetQol,      // gameplay.qol: 0 off (default), 1 on (legendia/encounter_toggle.cpp)
        kSetVolume,   // audio.volume / 10 (0-10; 0 = audio.mute)
        kSetCount
    };

    struct Values
    {
        int v[kSetCount] = {0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 10}; // the defaults (main.cpp, legendia.ini's comments)
        bool operator==(const Values &o) const { return std::memcmp(v, o.v, sizeof(v)) == 0; }
    };

    inline std::string lower(std::string t)
    {
        for (char &c : t)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return t;
    }

    inline std::string trim(const std::string &t)
    {
        const size_t a = t.find_first_not_of(" \t\r\n");
        if (a == std::string::npos)
            return {};
        const size_t b = t.find_last_not_of(" \t\r\n");
        return t.substr(a, b - a + 1);
    }

    inline std::filesystem::path iniPath()
    {
        return std::filesystem::path(g_legendiaIniPath);
    }

    // The ini as lines, and the value of section.key (the line's text after '=', comments cut).
    std::vector<std::string> readIni();

    bool iniKey(const std::string &line, std::string &section, std::string &key, std::string &value);

    inline std::string iniValue(const std::vector<std::string> &lines, const char *name)
    {
        std::string section, key, value, found;
        for (const auto &l : lines)
            if (iniKey(l, section, key, value) && key == name)
                found = value;
        return found;
    }

    // The texture pack folder: "texturepack" next to legendia.ini (unpack the pack's archive there).
    inline std::filesystem::path packFolder() { return iniPath().parent_path() / "texturepack"; }

    // Whether a folder holds a replacement image (any .dds/.png below it; stops at the first).
    bool hasImages(const std::filesystem::path &dir);

    inline std::string s_packValue;   // texture_pack as the ini had it (kept when the pack stays on)

    inline bool s_packAvailable = false;

    Values loadValues();

    // Writes the values into legendia.ini: each key's line gets the new value (the rest of the file, comments
    // included, stays as it is); a key the file lacks is added at the end of its section.
    // Sets keys ("section.key", value) in legendia.ini: a key's line keeps its place (and the file its other lines and
    // comments); a missing key goes to the end of its section. Written to a .tmp file, then renamed over the ini.
    bool writeIniKeys(const std::vector<std::pair<std::string, std::string>> &set);

    // Writes the settings that differ from loaded (the file's other lines and values stay as they are).
    bool saveValues(const Values &val, const Values &loaded);
} // namespace legendia::pc_settings
