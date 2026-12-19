#include "ps2_runtime.h"
#include "games_database.h"
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
#include "ps2_debug_panel.h"
#endif

#ifdef _DEBUG
#include "ps2_log.h"
#endif
#include "runtime/host/host_sdl3.h" // [legendia] host::displaySize (the window's default size)

#include <iostream>
#include <string>
#include <filesystem>
#include <exception>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <cctype>
#include <cstdio>

extern std::string g_legendiaIniPath;                      // [legendia] defined below
extern std::vector<std::string> g_legendiaSettingsOptions;
// [legendia] The program on its own (legendia/stand_alone.cpp).
void legendiaDebugFile();
void legendiaLibraryFolder();
std::filesystem::path legendiaProgramPath(const char *argv0);
void legendiaStandAlone(const std::filesystem::path &folder);
void legendiaStandAloneRecord();
void legendiaStandAloneEnd();
namespace texrep // (lib/gs/pc/texpack/mip_chain.h)
{
    std::string mipCacheFolder();
    size_t preparePack(const std::string &packFolder, const std::string &cacheFolder, void (*progress)(size_t, size_t));
}

#if defined(__ANDROID__)
#include <android/log.h>
#include <unistd.h>
#include <thread>
#include <cstdio>
#include <cstring>
#endif

namespace
{
#if defined(__ANDROID__)
    int g_logcatPipeFds[2]{-1, -1};
    std::thread g_logcatThread;

    void stopLogcatRedirect()
    {
        std::fflush(stdout);
        std::fflush(stderr);
        close(STDOUT_FILENO);
        close(STDERR_FILENO);
        if (g_logcatPipeFds[1] >= 0)
        {
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
        }
        if (g_logcatThread.joinable())
        {
            g_logcatThread.join();
        }
    }

    void redirectStdioToLogcat()
    {
        if (pipe(g_logcatPipeFds) != 0)
        {
            return;
        }

        setvbuf(stdout, nullptr, _IOLBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
        dup2(g_logcatPipeFds[1], STDOUT_FILENO);
        dup2(g_logcatPipeFds[1], STDERR_FILENO);

        g_logcatThread = std::thread([]()
                                     {
                                         FILE *reader = fdopen(g_logcatPipeFds[0], "r");
                                         if (!reader)
                                         {
                                             return;
                                         }
                                         char line[1024];
                                         while (fgets(line, sizeof(line), reader))
                                         {
                                             size_t len = std::strlen(line);
                                             if (len > 0 && line[len - 1] == '\n')
                                             {
                                                 line[len - 1] = '\0';
                                             }
                                             __android_log_write(ANDROID_LOG_INFO, "ps2x", line);
                                         }
                                         fclose(reader);
                                         g_logcatPipeFds[0] = -1;
                                     });
        if (std::atexit(stopLogcatRedirect) != 0)
        {
            close(STDOUT_FILENO);
            close(STDERR_FILENO);
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
            if (g_logcatThread.joinable())
            {
                g_logcatThread.join();
            }
        }
    }
#endif

    void setupTerminateLogger() // to help on release build crashs
    {
        std::set_terminate([]()
                           {
                               std::cerr << "[terminate] unhandled exception" << std::endl;
                               const std::exception_ptr ep = std::current_exception();
                               if (ep)
                               {
                                   try
                                   {
                                       std::rethrow_exception(ep);
                                   }
                                   catch (const std::system_error &e)
                                   {
                                       std::cerr << "[terminate] std::system_error code=" << e.code().value()
                                                 << " category=" << e.code().category().name()
                                                 << " message=" << e.what() << std::endl;
                                   }
                                   catch (const std::exception &e)
                                   {
                                       std::cerr << "[terminate] std::exception: " << e.what() << std::endl;
                                   }
                                   catch (...)
                                   {
                                       std::cerr << "[terminate] non-std exception" << std::endl;
                                   }
                               }
                               std::abort(); });
    }

    std::string normalizeGameId(const std::string &folderName)
    {
        std::string result = folderName;

        size_t underscore = result.find('_');
        if (underscore != std::string::npos)
            result[underscore] = '-';

        size_t dot = result.find('.');
        if (dot != std::string::npos)
            result.erase(dot, 1);

        std::ranges::transform(result, result.begin(), [](unsigned char character)
                               { return static_cast<char>(std::toupper(character)); });

        return result;
    }

    // [legendia] legendia.ini: the player's settings, next to the exe or in the folder above it (the play folder
    // keeps the exe in bin\). Each setting becomes the runtime's own option (an environment variable) unless that is
    // already set, so test scripts keep working. Unknown keys are reported and ignored.
    //   [game]     data = <folder with SLUS_212.01>      (used when no ELF is given on the command line; relative to
    //                                                       the ini's folder; an install's is "data", next to the ini)
    //   [graphics] resolution = 1|2|4                     (2/4: double/quadruple internal resolution, 4x/16x SSAA;
    //                                                       turns no_interlace on)
    //              window = WIDTHxHEIGHT, fullscreen = 0|1 (the window's start size; empty: as large as fits;
    //                                                       the size the player drags it to is written back here)
    //              antialiasing = 1|2|4|8|16              (super-sampling factor; resolution 2 needs at least 4)
    //              widescreen = 0|1                       (16:9: PCSX2's widescreen patch, picture shown 16:9)
    //              widescreen_hud = 0|1                   (with widescreen: the game's flat HUD drawn at its 4:3 width,
    //                                                       centred, instead of stretched; legendia/game_patches.cpp)
    //              letterbox = stretch|4:3|fill           (with widescreen, the movies and the letterboxed still pictures:
    //                                                       stretched to 16:9 as the rest, as on a 4:3 TV, or the picture
    //                                                       band over the screen (fill, the default); the older name
    //                                                       fmv_aspect works too)
    //              no_interlace = 0|1                     (shows the full frame instead of the blurred field copy)
    //              renderer = parallel|pc|software        (the GS renderer; pc is docs/plan.md phase 4)
    //              model_path = 0|1|2                     (renderer = pc: 1 = model blocks drawn from meshes on the GPU,
    //                                                       2 = and VU1's model program not run for them, the default)
    //              texture_filter = 0|1|2|4|8|16          (renderer = pc: 0 one image at every distance, as on the PS2; 1 smaller
    //                                                       images far away (mipmaps); 2-16 and sharper at a slant, anisotropic)
    //              soft_smoke = 0|1                       (renderer = pc: 1 smoke and dust fade out towards the surface behind
    //                                                       them instead of being cut off by it, as on the PS2)
    //              texture_pack = <folder>                (a PCSX2 replacement pack, e.g. texturepack/SLUS-21201/replacements;
    //                                                       relative to the ini's folder; renderer = pc only)
    //   [loading]  fast = 0|1                             (1: the disc drive answers without seek/read time)
    //   [recording] record = 0|1                          (Play.bat: 1 records each session in recordings)
    std::filesystem::path g_settingsDataFolder;

    void setOption(const char *name, const std::string &value)
    {
        if (std::getenv(name))
            return;
        g_legendiaSettingsOptions.push_back(name);
#if defined(_WIN32)
        _putenv_s(name, value.c_str());
#else
        setenv(name, value.c_str(), 0);
#endif
    }

    std::string trimmed(std::string text)
    {
        const size_t comment = text.find_first_of(";#");
        if (comment != std::string::npos)
            text.erase(comment);
        const size_t first = text.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            return {};
        const size_t last = text.find_last_not_of(" \t\r\n");
        return text.substr(first, last - first + 1);
    }

    void applySettings(const char *argv0)
    {
        std::vector<std::filesystem::path> candidates;
        std::error_code error;
        const std::filesystem::path exe = legendiaProgramPath(argv0);
        if (!error && !exe.empty())
        {
            candidates.push_back(exe.parent_path() / "legendia.ini");
            candidates.push_back(exe.parent_path().parent_path() / "legendia.ini");
        }
        candidates.push_back(std::filesystem::current_path(error) / "legendia.ini");
        std::filesystem::path file;
        for (const auto &candidate : candidates)
        {
            if (std::filesystem::is_regular_file(candidate, error))
            {
                file = candidate;
                break;
            }
        }
        // [legendia] PC Settings (legendia/pc_settings/) writes here; without a file, next to the exe (or here).
        g_legendiaIniPath = (file.empty() ? candidates.front() : file).string();
        if (file.empty())
            return;
        // [legendia] The file is the program's own (next to it, or one folder above): its folder is the game folder.
        if (!exe.empty() && (file == candidates[0] || file == candidates[1]))
            legendiaStandAlone(file.parent_path());
        bool record = false;
        std::ifstream in(file);
        std::string line;
        std::string section;
        int resolution = 1;
        int antialiasing = 1;
        int modelPath = 2;
        while (std::getline(in, line))
        {
            line = trimmed(line);
            if (line.empty())
                continue;
            if (line.front() == '[' && line.back() == ']')
            {
                section = line.substr(1, line.size() - 2);
                std::ranges::transform(section, section.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                continue;
            }
            const size_t equals = line.find('=');
            if (equals == std::string::npos)
                continue;
            std::string key = trimmed(line.substr(0, equals));
            const std::string value = trimmed(line.substr(equals + 1));
            std::ranges::transform(key, key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            const std::string name = section + "." + key;
            if (name == "game.data")
            {
                // (a relative folder is the ini's: "data = data" lets the whole game folder be moved or copied)
                g_settingsDataFolder = std::filesystem::path(value);
                if (!value.empty() && g_settingsDataFolder.is_relative())
                    g_settingsDataFolder = file.parent_path() / g_settingsDataFolder;
            }
            else if (name == "graphics.resolution")
                resolution = std::atoi(value.c_str());
            else if (name == "graphics.antialiasing")
                antialiasing = std::atoi(value.c_str());
            else if (name == "graphics.widescreen")
            {
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_PATCH_WIDESCREEN", "1");
            }
            else if (name == "graphics.model_path")
            {
                // The GPU model path (docs/plan.md): 1 = model blocks drawn from meshes on the GPU, 2 = and the VU1 model
                // program not run for them (the default since 2026-12-17, also without the key). Set below.
                if (!value.empty())
                    modelPath = std::atoi(value.c_str());
            }
            else if (name == "graphics.widescreen_hud")
            {
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_PATCH_WIDESCREEN_HUD", "1");
            }
            else if (name == "graphics.fmv_aspect" || name == "graphics.letterbox")
            {
                if (!value.empty())
                    setOption("PS2X_FMV_ASPECT", value);
            }
            else if (name == "graphics.window")
            {
                if (!value.empty())
                    setOption("PS2X_WINDOW_SIZE", value);
            }
            else if (name == "graphics.fullscreen")
            {
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_FULLSCREEN", "1");
            }
            else if (name == "graphics.fps")
            {
                // [legendia] 60: the game logic at 60 Hz (legendia/fps60.cpp). Frame interpolation (legendia/frame_interpolation.h,
                // PS2X_INTERP) is parked, see docs/journal/game.md
                // "60 frames/s: interpolated in-between frames with a shadow chain".
                // Above 60 (120): the frame clock on top of it (PS2X_FPS, legendia/fps60.cpp).
                const int fps = std::atoi(value.c_str());
                if (fps >= 60)
                    setOption("PS2X_FPS60", "1");
                if (fps > 60 && fps <= 480)
                    setOption("PS2X_FPS", std::to_string(fps));
            }
            else if (name == "graphics.renderer")
            {
                // [legendia] parallel (paraLLEl-GS, default), pc (the PC renderer, docs/plan.md phase 4), software.
                if (!value.empty())
                    setOption("PS2X_GS_RENDERER", value);
            }
            else if (name == "graphics.texture_pack")
            {
                // [legendia] texpack/texture_pack.h: the PC renderer replaces textures named as PCSX2 names them.
                if (!value.empty())
                {
                    std::filesystem::path pack(value);
                    if (pack.is_relative())
                        pack = file.parent_path() / pack;
                    setOption("PS2X_TEX_REPLACE", pack.lexically_normal().string());
                }
            }
            else if (name == "graphics.texture_filter")
            {
                // [legendia] Textures far away and at a slant (gs/pc/common.h texFilter).
                if (!value.empty())
                    setOption("PS2X_PC_TEX_FILTER", value);
            }
            else if (name == "graphics.soft_smoke")
            {
                // [legendia] Smoke and dust that fade towards the surface behind them (gs/pc/common.h softSmoke).
                if (!value.empty())
                    setOption("PS2X_PC_SOFT_SMOKE", value);
            }
            else if (name == "audio.mute")
            {
                // [legendia] The sound off (volume 0; the audio runs on exactly as with sound).
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_AUDIO_MUTE", "1");
            }
            else if (name == "audio.volume")
            {
                // [legendia] The sound's volume in percent (0-100).
                if (!value.empty())
                    setOption("PS2X_AUDIO_VOLUME", value);
            }
            else if (name == "graphics.no_interlace")
            {
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_PATCH_NOINTERLACE", "1");
            }
            else if (name == "game.ee_clock")
            {
                // [legendia] The game code's clock as a multiple of the PS2's (EeScheduler::eeClockScaled).
                if (!value.empty())
                    setOption("PS2X_EE_CLOCK", value);
            }
            else if (name == "loading.fast")
            {
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_CD_FAST", "1");
            }
            else if (name == "gameplay.qol")
            {
                // [legendia] Quality of life: conveniences of the later releases (legendia/encounter_toggle.cpp).
                if (std::atoi(value.c_str()) != 0)
                    setOption("PS2X_QOL", "1");
            }
            else if (name == "recording.record")
            {
                // (whether the session is recorded in recordings: by the start program or Play.bat, or below)
                record = std::atoi(value.c_str()) != 0;
            }
            else
                std::cerr << "[settings] unknown setting " << name << " in " << file.string() << std::endl;
        }
        if (record)
            legendiaStandAloneRecord();
        // [legendia] Without data = (or with a folder that is not there any more, a game folder that was moved): the
        // data folder an install has next to the file.
        if (std::error_code ec; g_settingsDataFolder.empty() || !std::filesystem::exists(g_settingsDataFolder / "SLUS_212.01", ec))
            if (std::filesystem::exists(file.parent_path() / "data" / "SLUS_212.01", ec))
                g_settingsDataFolder = file.parent_path() / "data";
        // [legendia] The window: without window = in legendia.ini, as large as fits the screen above the taskbar, in the
        // picture's shape (16:9 with widescreen, 4:3 without).
        {
            int usableW = 0, usableH = 0, screenW = 0, screenH = 0;
#if PS2X_HOST_SDL3
            const bool haveDisplay = host::displaySize(usableW, usableH, screenW, screenH) && usableW > 0 && usableH > 0;
#else
            const bool haveDisplay = false;
#endif
            if (haveDisplay && !std::getenv("PS2X_WINDOW_SIZE"))
            {
                const bool wide = std::getenv("PS2X_PATCH_WIDESCREEN") != nullptr;
                const int aw = wide ? 16 : 4, ah = wide ? 9 : 3;
                int w = usableW, h = usableW * ah / aw;
                if (h > usableH)
                {
                    h = usableH;
                    w = usableH * aw / ah;
                }
                setOption("PS2X_WINDOW_SIZE", std::to_string(w) + "x" + std::to_string(h));
            }
            (void)screenW;
            (void)screenH;
        }
        if (const char *renderer = std::getenv("PS2X_GS_RENDERER"); renderer && std::string(renderer) == "pc")
        {
            if (modelPath >= 1)
                setOption("PS2X_PC_MODEL", "1");
            if (modelPath >= 2)
                setOption("PS2X_PC_MODEL_SKIP", "1");
        }
        int ssaa = 1;
        for (const int allowed : {1, 2, 4, 8, 16})
            if (antialiasing >= allowed)
                ssaa = allowed;
        if (resolution >= 2)
        {
            ssaa = std::max(ssaa, 4);
            setOption("PS2X_GS_HIRES", "1");
            if (resolution >= 4)
            {
                ssaa = 16; // 4x4 ordered samples, one per output pixel
                setOption("PS2X_GS_HIRES4", "1");
            }
            // [legendia] The PC renderer (renderer = pc) draws its targets at that scale itself (docs/plan.md R5).
            setOption("PS2X_PC_SCALE", resolution >= 4 ? "4" : "2");
            // paraLLEl-GS scans out at twice the resolution from 4x super samples; it needs the game's full frame on
            // screen (the TV field copy shown without no_interlace is drawn with SCANMSK and has no super samples).
            setOption("PS2X_PATCH_NOINTERLACE", "1");
        }
        if (ssaa > 1)
            setOption("PS2X_GS_SSAA", std::to_string(ssaa));
        std::cerr << "[settings] " << file.string() << ": resolution " << (resolution >= 4 ? 4 : (resolution >= 2 ? 2 : 1)) << ", super-sampling " << ssaa
                  << "x, fast loading " << (std::getenv("PS2X_CD_FAST") ? "on" : "off") << ", widescreen "
                  << (std::getenv("PS2X_PATCH_WIDESCREEN") ? "on" : "off") << ", letterbox "
                  << (std::getenv("PS2X_FMV_ASPECT") ? std::getenv("PS2X_FMV_ASPECT") : "stretch") << ", no interlace "
                  << (std::getenv("PS2X_PATCH_NOINTERLACE") ? "on" : "off") << ", fps " << (std::getenv("PS2X_FPS60") ? (std::getenv("PS2X_FPS") ? std::getenv("PS2X_FPS") : "60") : "30") << ", model path "
                  << (std::getenv("PS2X_PC_MODEL_SKIP") ? "2" : (std::getenv("PS2X_PC_MODEL") ? "1" : "0")) << ", texture pack "
                  << (std::getenv("PS2X_TEX_REPLACE") ? std::getenv("PS2X_TEX_REPLACE") : "none") << ", sound "
                  << (std::getenv("PS2X_AUDIO_MUTE") ? "off" : (std::getenv("PS2X_AUDIO_VOLUME") ? std::getenv("PS2X_AUDIO_VOLUME") : "100")) << ", window "
                  << (std::getenv("PS2X_WINDOW_SIZE") ? std::getenv("PS2X_WINDOW_SIZE") : "default") << std::endl;
    }

    std::filesystem::path getExecutablePath(int argc, char *argv[])
    {
        if (argc >= 2 && argv[1] && argv[1][0] != '\0')
        {
            std::cout << "Using argv boot path" << std::endl;
            return std::filesystem::path(argv[1]);
        }
        if (!g_settingsDataFolder.empty())
            return g_settingsDataFolder / "SLUS_212.01";
#if defined(PS2X_DEFAULT_BOOT_ELF)
        std::cout << "Using default boot file" << std::endl;
        const std::filesystem::path configuredPath = std::filesystem::path(PS2X_DEFAULT_BOOT_ELF);
#if defined(PLATFORM_VITA)
        return configuredPath;
#endif
        if (configuredPath.is_absolute())
        {
            return configuredPath;
        }
        return (std::filesystem::current_path() / configuredPath).lexically_normal();
#else
        throw std::runtime_error("Unable to determine executable path. Pass the guest ELF as argv[1] or define PS2X_DEFAULT_BOOT_ELF.");
#endif
    }
}

// [legendia] The settings file applySettings read (PC Settings writes it) and the options it set (cleared when the
// PC Settings screen restarts the game; legendia/pc_settings/, restartGame).
std::string g_legendiaIniPath;
std::vector<std::string> g_legendiaSettingsOptions;

int main(int argc, char *argv[])
{
#if defined(__ANDROID__)
    redirectStdioToLogcat();
#endif
    setupTerminateLogger();
    legendiaDebugFile();
    legendiaLibraryFolder();
    applySettings(argc >= 1 ? argv[0] : nullptr);
    // [legendia] --prepare-texture-pack: the smaller levels of every image of the texture pack legendia.ini names are
    // made and kept now (texpack/mip_chain.h), so no session has to make them while the game runs. The start program
    // runs this when it installs a pack. No window; the progress goes to the log.
    if (argc >= 2 && argv[1] && std::string(argv[1]) == "--prepare-texture-pack")
    {
        const char *pack = std::getenv("PS2X_TEX_REPLACE");
        const std::string folder = texrep::mipCacheFolder();
        if (!pack || !pack[0] || folder.empty())
        {
            std::fprintf(stderr, "[texrep] no texture pack to prepare (%s)\n", !pack || !pack[0] ? "legendia.ini names none" : "the cache folder cannot be made");
            return 1;
        }
        const size_t made = texrep::preparePack(pack, folder, [](size_t done, size_t total)
                                                { std::fprintf(stderr, "[texrep] prepared %zu of %zu\n", done, total); });
        std::fprintf(stderr, "[texrep] the pack is prepared (%zu images' levels made now)\n", made);
        legendiaStandAloneEnd();
        return 0;
    }

    try
    {
        std::filesystem::path pathObj = getExecutablePath(argc, argv);

        std::string filePathStr = pathObj.string();
        std::string elfName = pathObj.filename().string();
        std::string normalizedId = normalizeGameId(elfName);

        std::string windowTitle = "PS2-Recomp | ";
        const char *gameName = getGameName(normalizedId);

#if !defined(PLATFORM_VITA)
        if (gameName)
        {
            windowTitle += std::string(gameName) + " | " + elfName;
        }
        else
#endif
        {
            windowTitle += elfName;
        }
        windowTitle = "Tales of Legendia"; // [legendia] the window and the taskbar show the game's name, not the file's

        PS2Runtime runtime;
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
        // This hook is to prevent leak rlimgui deps to recompiler etc
        PS2DebugPanel debugPanel;
        runtime.setDebugUiCallbacks(
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->initialize();
            },
            [](PS2Runtime &rt, void *userData)
            {
                static_cast<PS2DebugPanel *>(userData)->draw(rt);
            },
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->shutdown();
            },
            &debugPanel);
#endif
        if (!runtime.initialize(windowTitle.c_str()))
        {
            std::cerr << "Failed to initialize PS2 runtime" << std::endl;
            return 1;
        }

        if (!runtime.loadELF(filePathStr))
        {
            std::cerr << "Failed to load ELF file: " << filePathStr << std::endl;
            return 1;
        }

        runtime.run();
        legendiaStandAloneEnd();

#ifdef _DEBUG
        ps2_log::print_saved_location();
#endif
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(0);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[main] fatal exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[main] fatal exception: unknown" << std::endl;
    }

    std::cout.flush();
    std::cerr.flush();
    std::_Exit(1);
}
