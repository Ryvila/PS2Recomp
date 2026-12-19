// [legendia] PC Settings: restarting the game so the new settings take effect.
#include "settings_screen.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

void legendiaRememberWindow();
void legendiaStandAloneEnd();

namespace legendia::pc_settings
{
    // The PC screen's Restart: the settings in legendia.ini take effect at start. The game ends here, from the title
    // menu, as PS2X_BENCH ends a run (the memory card and the pad recording are written as they go). Started from
    // Play.bat (LEGENDIA_LAUNCHER set) the launcher starts the game again on exit code 77, so a new recording begins
    // as at any start; otherwise the game starts itself again, without the options main.cpp set from the old file.
    [[noreturn]] void restartGame()
    {
        legendiaRememberWindow();
        std::fprintf(stderr, "[pcsettings] restart\n");
        std::fflush(stdout);
        std::fflush(stderr);
        if (std::getenv("LEGENDIA_LAUNCHER"))
            std::_Exit(77);
        legendiaStandAloneEnd(); // (a session the program records itself: its log into the recording)
#if defined(_WIN32)
        for (const std::string &name : g_legendiaSettingsOptions)
            _putenv_s(name.c_str(), "");
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        std::wstring cmd = GetCommandLineW();
        if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi))
        {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        else
            std::fprintf(stderr, "[pcsettings] restart failed (%lu)\n", static_cast<unsigned long>(GetLastError()));
        std::fflush(stderr);
#endif
        std::_Exit(0);
    }
} // namespace legendia::pc_settings
