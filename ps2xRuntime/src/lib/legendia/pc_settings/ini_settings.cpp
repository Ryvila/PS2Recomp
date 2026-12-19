// [legendia] PC Settings: reading and writing legendia.ini.
#include "ini_settings.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "ps2_runtime.h"
#if PS2X_HOST_SDL3
#include "runtime/host/host_sdl3.h"
#endif

namespace legendia::pc_settings
{
    std::vector<std::string> readIni()
    {
        std::vector<std::string> lines;
        std::ifstream in(iniPath());
        std::string line;
        while (std::getline(in, line))
        {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            lines.push_back(line);
        }
        return lines;
    }

    bool iniKey(const std::string &line, std::string &section, std::string &key, std::string &value)
    {
        std::string t = trim(line);
        if (t.empty() || t[0] == ';' || t[0] == '#')
            return false;
        if (t.front() == '[' && t.back() == ']')
        {
            section = lower(t.substr(1, t.size() - 2));
            return false;
        }
        const size_t eq = t.find('=');
        if (eq == std::string::npos)
            return false;
        key = section + "." + lower(trim(t.substr(0, eq)));
        value = t.substr(eq + 1);
        const size_t comment = value.find_first_of(";#");
        if (comment != std::string::npos)
            value.erase(comment);
        value = trim(value);
        return true;
    }

    bool hasImages(const std::filesystem::path &dir)
    {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec))
            return false;
        size_t seen = 0;
        for (auto it = std::filesystem::recursive_directory_iterator(dir, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator() && seen < 200000u; it.increment(ec), ++seen)
        {
            std::string ext = lower(it->path().extension().string());
            if ((ext == ".dds" || ext == ".png") && it->is_regular_file(ec))
                return true;
        }
        return false;
    }

    Values loadValues()
    {
        const std::vector<std::string> ini = readIni();
        Values r;
        auto num = [&](const char *k, int def) { const std::string v = iniValue(ini, k); return v.empty() ? def : std::atoi(v.c_str()); };
        r.v[kSetScreen] = num("graphics.fullscreen", 0) != 0;
        const int res = num("graphics.resolution", 1);
        r.v[kSetRes] = res >= 4 ? 2 : (res >= 2 ? 1 : 0);
        r.v[kSetWide] = num("graphics.widescreen", 0) != 0;
        r.v[kSetHud] = num("graphics.widescreen_hud", 0) != 0;
        std::string lb = lower(iniValue(ini, "graphics.letterbox"));
        if (lb.empty())
            lb = lower(iniValue(ini, "graphics.fmv_aspect"));
        r.v[kSetMovies] = lb == "4:3" ? 1 : (lb == "stretch" ? 0 : 2);   // fill when the line is missing
        r.v[kSetSharp] = num("graphics.no_interlace", 0) != 0;
        const int fps = num("graphics.fps", 30);
        r.v[kSetFps] = fps > 60 ? 2 : (fps >= 60 ? 1 : 0);
        const std::string rd = lower(iniValue(ini, "graphics.renderer"));
        r.v[kSetRenderer] = rd == "pc" ? 0 : ((rd.empty() || rd == "parallel") ? 1 : 2);
        s_packValue = iniValue(ini, "graphics.texture_pack");
        r.v[kSetPack] = !s_packValue.empty();
        r.v[kSetFilter] = num("graphics.texture_filter", 0) != 0;
        r.v[kSetSmoke] = num("graphics.soft_smoke", 0) != 0;
        r.v[kSetFast] = num("loading.fast", 0) != 0;
        r.v[kSetQol] = num("gameplay.qol", 0) != 0;
        const int vol = std::clamp(num("audio.volume", 100), 0, 100);
        r.v[kSetVolume] = num("audio.mute", 0) != 0 ? 0 : (vol + 5) / 10;
        std::filesystem::path pack(s_packValue);
        if (!s_packValue.empty() && pack.is_relative())
            pack = iniPath().parent_path() / pack;
        s_packAvailable = hasImages(packFolder()) || (!s_packValue.empty() && hasImages(pack));
        return r;
    }

    bool writeIniKeys(const std::vector<std::pair<std::string, std::string>> &set)
    {
        if (set.empty())
            return true;
        std::vector<std::string> lines = readIni();
        for (const auto &[name, value] : set)
        {
            std::string section, key, old;
            bool done = false;
            size_t sectionEnd = std::string::npos; // the line after the section's last key
            const std::string wantSection = name.substr(0, name.find('.'));
            for (size_t i = 0; i < lines.size(); ++i)
            {
                const std::string before = section;
                const bool isKey = iniKey(lines[i], section, key, old);
                if (section == wantSection && isKey)
                    sectionEnd = i + 1;
                else if (before != section && section == wantSection)
                    sectionEnd = i + 1;
                const bool match = isKey && (key == name || (name == "graphics.letterbox" && key == "graphics.fmv_aspect"));
                if (match)
                {
                    const size_t eq = lines[i].find('=');
                    lines[i] = lines[i].substr(0, eq + 1) + (value.empty() ? "" : " " + value);
                    done = true;
                }
            }
            if (done)
                continue;
            const std::string line = name.substr(name.find('.') + 1) + " = " + value;
            if (sectionEnd == std::string::npos)
            {
                lines.push_back("[" + wantSection + "]");
                lines.push_back(line);
            }
            else
                lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(sectionEnd), line);
        }
        const std::filesystem::path path = iniPath();
        const std::filesystem::path tmp = path.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
                return false;
            for (const auto &l : lines)
                out << l << "\r\n";
            if (!out)
                return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec)
        {
            std::fprintf(stderr, "[pcsettings] cannot write %s: %s\n", path.string().c_str(), ec.message().c_str());
            return false;
        }
        std::fprintf(stderr, "[pcsettings] saved %s\n", path.string().c_str());
        return true;
    }

    bool saveValues(const Values &val, const Values &loaded)
    {
        static const char *const kResolution[3] = {"1", "2", "4"};
        static const char *const kMovies[3] = {"stretch", "4:3", "fill"};
        static const char *const kFps[3] = {"30", "60", "120"};
        std::vector<std::pair<std::string, std::string>> set = {
            {"graphics.fullscreen", val.v[kSetScreen] ? "1" : "0"},
            {"graphics.resolution", kResolution[val.v[kSetRes]]},
            {"graphics.widescreen", val.v[kSetWide] ? "1" : "0"},
            {"graphics.widescreen_hud", val.v[kSetHud] ? "1" : "0"},
            {"graphics.letterbox", kMovies[val.v[kSetMovies]]},
            {"graphics.no_interlace", val.v[kSetSharp] ? "1" : "0"},
            {"graphics.fps", kFps[val.v[kSetFps]]},
            {"graphics.texture_filter", val.v[kSetFilter] ? "16" : "0"},
            {"graphics.soft_smoke", val.v[kSetSmoke] ? "1" : "0"},
            {"loading.fast", val.v[kSetFast] ? "1" : "0"},
            {"gameplay.qol", val.v[kSetQol] ? "1" : "0"},
            {"audio.volume", std::to_string(val.v[kSetVolume] == 0 ? 0 : val.v[kSetVolume] * 10)},
            {"audio.mute", val.v[kSetVolume] == 0 ? "1" : "0"},
        };
        if (val.v[kSetRenderer] != 2)
            set.push_back({"graphics.renderer", val.v[kSetRenderer] == 0 ? "pc" : "parallel"});
        set.push_back({"graphics.texture_pack", val.v[kSetPack] ? (s_packValue.empty() ? std::string("texturepack") : s_packValue) : std::string()});
        {
            static const struct
            {
                const char *key;
                int setting;
            } kKeySetting[] = {{"graphics.fullscreen", kSetScreen}, {"graphics.resolution", kSetRes},
                               {"graphics.widescreen", kSetWide},   {"graphics.widescreen_hud", kSetHud},
                               {"graphics.letterbox", kSetMovies},  {"graphics.no_interlace", kSetSharp},
                               {"graphics.fps", kSetFps},           {"loading.fast", kSetFast},
                               {"audio.volume", kSetVolume},        {"audio.mute", kSetVolume},
                               {"graphics.renderer", kSetRenderer}, {"graphics.texture_pack", kSetPack},
                               {"gameplay.qol", kSetQol},           {"graphics.texture_filter", kSetFilter},
                               {"graphics.soft_smoke", kSetSmoke}};
            std::erase_if(set, [&](const auto &kv) {
                for (const auto &ks : kKeySetting)
                    if (kv.first == ks.key)
                        return val.v[ks.setting] == loaded.v[ks.setting];
                return false;
            });
        }
        return writeIniKeys(set);
    }
} // namespace legendia::pc_settings

// host_sdl3.cpp (the window closes) and restartGame: the size the player gave the window, for the next start.
void legendiaRememberWindow()
{
#if PS2X_HOST_SDL3
    int w = 0, h = 0;
    if (host::userWindowSize(w, h))
        legendia::pc_settings::writeIniKeys({{"graphics.window", std::to_string(w) + "x" + std::to_string(h)}});
#endif
}
