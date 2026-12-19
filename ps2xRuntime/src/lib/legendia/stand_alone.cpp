// [legendia] The game's program on its own: started by a double click, a shortcut or another program's library (Steam),
// with nothing set up for it. The game folder is where legendia.ini is, next to the program. From there it finds its
// saves, writes its log, keeps its caches and, when legendia.ini asks for it, records the session, as the start
// program and Play.bat set up for it before. What those set themselves (an environment variable, a redirected
// output) is left as it is, so they and the test scripts work as before.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#endif

extern std::vector<std::string> g_legendiaSettingsOptions; // (cleared when PC Settings starts the game again)

namespace
{
namespace fs = std::filesystem;

void setEnv(const char *name, const std::string &value)
{
    g_legendiaSettingsOptions.push_back(name);
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

bool isSet(const char *name)
{
    const char *v = std::getenv(name);
    return v && v[0] != '\0';
}

// Whether the program was given somewhere to write (a console, a file, a pipe).
bool hasOutput()
{
#if defined(_WIN32)
    const HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    return h != nullptr && h != INVALID_HANDLE_VALUE && GetFileType(h) != FILE_TYPE_UNKNOWN;
#else
    return true;
#endif
}

// A session's log goes into its recording when the session ends, or, if it ended without saying so, when the next one
// starts: the folder is noted in recordings/.log_of while log.txt is that session's.
void keepLog(const fs::path &folder)
{
    std::error_code ec;
    const fs::path note = folder / "recordings" / ".log_of";
    if (FILE *f = std::fopen(note.string().c_str(), "rb"))
    {
        char name[64] = {};
        const size_t n = std::fread(name, 1, sizeof(name) - 1u, f);
        std::fclose(f);
        std::string rec(name, n);
        while (!rec.empty() && (rec.back() == '\n' || rec.back() == '\r' || rec.back() == ' '))
            rec.pop_back();
        const fs::path to = folder / "recordings" / rec;
        if (!rec.empty() && rec.find_first_of("/\\.") == std::string::npos && fs::is_directory(to, ec))
            fs::copy_file(folder / "log.txt", to / "log.txt", fs::copy_options::overwrite_existing, ec);
        fs::remove(note, ec);
    }
}

fs::path g_folder;
bool g_ownLog = false;
} // namespace

// The folder of the dynamic libraries (bin, next to the program), told to Windows before the first of them is needed
// (they are loaded when first called: the build's /DELAYLOAD). Without such a folder they are next to the program.
void legendiaLibraryFolder()
{
#if defined(_WIN32)
    wchar_t path[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (n == 0u || n >= std::size(path))
        return;
    std::error_code ec;
    const fs::path bin = fs::path(path).parent_path() / "bin";
    if (fs::is_directory(bin, ec))
        SetDllDirectoryW(bin.c_str());
#endif
}

#if defined(_WIN32)
// A crash is written to the log: the exception, where it was (the module and the offset in it), and the address read
// or written for an access violation.
LONG WINAPI crashToLog(EXCEPTION_POINTERS *info)
{
    const EXCEPTION_RECORD *rec = info ? info->ExceptionRecord : nullptr;
    if (rec)
    {
        HMODULE module = nullptr;
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCWSTR>(rec->ExceptionAddress), &module) && module)
            GetModuleFileNameA(module, name, sizeof(name));
        std::fprintf(stderr, "[crash] exception 0x%08lx at %p (%s + 0x%llx)", rec->ExceptionCode, rec->ExceptionAddress, name,
                     static_cast<unsigned long long>(static_cast<const char *>(rec->ExceptionAddress) - reinterpret_cast<const char *>(module)));
        if (rec->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && rec->NumberParameters >= 2)
            std::fprintf(stderr, ", %s address 0x%llx", rec->ExceptionInformation[0] ? "writing" : "reading",
                         static_cast<unsigned long long>(rec->ExceptionInformation[1]));
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

// debug.txt next to the program: lines NAME=value (names beginning with PS2X_; # starts a comment) that are set as
// environment variables, for a measurement where there is no command line to type them on (a Steam Deck). Many of
// them are read before main, so the program starts itself again with them set, waits, and ends with that one's exit
// code. Called first in main.
void legendiaDebugFile()
{
#if defined(_WIN32)
    if (std::getenv("LEGENDIA_DEBUG_FILE"))
        return;
    wchar_t path[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (n == 0u || n >= std::size(path))
        return;
    std::FILE *f = _wfopen((fs::path(path).parent_path() / "debug.txt").c_str(), L"r");
    if (!f)
        return;
    char line[1024];
    bool any = false;
    while (std::fgets(line, sizeof(line), f))
    {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
            s.pop_back();
        const size_t eq = s.find('=');
        if (s.rfind("PS2X_", 0) != 0 || eq == std::string::npos)
            continue;
        SetEnvironmentVariableA(s.substr(0, eq).c_str(), s.substr(eq + 1).c_str());
        any = true;
    }
    std::fclose(f);
    if (!any)
        return;
    SetEnvironmentVariableA("LEGENDIA_DEBUG_FILE", "1");
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring command = GetCommandLineW();
    if (!CreateProcessW(path, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi))
        return;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    ExitProcess(code);
#endif
}

// The program's own path (argv[0] may be a bare name).
std::filesystem::path legendiaProgramPath(const char *argv0)
{
#if defined(_WIN32)
    wchar_t path[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (n != 0u && n < std::size(path))
        return fs::path(path);
#endif
    std::error_code ec;
    return fs::absolute(argv0 ? argv0 : "", ec);
}

// Called once legendia.ini is found next to the program (or one folder above it): the game folder.
void legendiaStandAlone(const std::filesystem::path &folder)
{
    std::error_code ec;
    g_folder = folder;
    fs::current_path(folder, ec); // (the caches and what else is kept "here" belong to the game folder)
    if (!isSet("PS2X_MC_DIR"))
        setEnv("PS2X_MC_DIR", (folder / "mc0").string());
    if (!hasOutput())
    {
        keepLog(folder);
        const std::string log = (folder / "log.txt").string();
        // Emptied first, then both streams opened to add at the end: they are two writers on one file, and one that
        // wrote from its own place would write over the other's lines.
        if (std::FILE *empty = std::fopen(log.c_str(), "w"))
            std::fclose(empty);
        if (std::freopen(log.c_str(), "a", stdout))
        {
            g_ownLog = true;
            (void)std::freopen(log.c_str(), "a", stderr);
            // Unbuffered: the log is what there is to go by when the program ends without saying so (line buffering
            // is whole-buffer buffering in the Microsoft C library, and a crash loses the buffer).
            std::setvbuf(stdout, nullptr, _IONBF, 0);
            std::setvbuf(stderr, nullptr, _IONBF, 0);
#if defined(_WIN32)
            SetUnhandledExceptionFilter(crashToLog);
#endif
        }
    }
}

// [recording] record = 1 and nobody recording already (the start program and Play.bat set PS2X_PAD_RECORD): the memory
// card as it is now and the pad's input go to recordings/<date_time>, as they make it.
void legendiaStandAloneRecord()
{
    if (g_folder.empty() || isSet("PS2X_PAD_RECORD") || isSet("PS2X_PAD_REPLAY") || isSet("LEGENDIA_LAUNCHER"))
        return;
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H%M%S", &local);
    std::error_code ec;
    const fs::path rec = g_folder / "recordings" / stamp;
    fs::create_directories(rec, ec);
    if (ec)
        return;
    const char *mc = std::getenv("PS2X_MC_DIR");
    const fs::path card = mc ? fs::path(mc) : g_folder / "mc0";
    if (fs::is_directory(card, ec))
        fs::copy(card, rec / "mc0", fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    const fs::path image = fs::path(card).concat(".ps2"); // (the card itself; the folder is its backup and seed)
    if (fs::is_regular_file(image, ec))
        fs::copy_file(image, rec / "mc0.ps2", fs::copy_options::overwrite_existing, ec);
    setEnv("PS2X_PAD_RECORD", (rec / "pad.txt").string());
    if (g_ownLog)
        if (FILE *f = std::fopen((g_folder / "recordings" / ".log_of").string().c_str(), "wb"))
        {
            std::fputs(stamp, f);
            std::fclose(f);
        }
}

// The session ends in a way the program knows of (the window closed, PC Settings' restart): its log into its recording.
void legendiaStandAloneEnd()
{
    if (!g_ownLog || g_folder.empty())
        return;
    std::fflush(stdout);
    std::fflush(stderr);
    keepLog(g_folder);
}
