#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ps2x::iop::detail
{
    class IopMemory;

    // [legendia] The libraries IopEmulator::dispatchImport handles itself, classified once when a stub is decoded
    // (case-insensitive, as the name compares it replaced), so a call compares an enum instead of up to twenty
    // strings. Other: a library only the guest exports (resolved through the export tables).
    enum class IopImportLib : uint8_t
    {
        Other,
        Sysmem,
        Cdvdman,
        Loadcore,
        Thbase, // also "threadman"
        Thsemap,
        Thevent,
        Thmsgbx,
        Thfpool, // also "thvpool"
        Sifcmd,
        Intrman,
        Secrman,
        Modload,
        Ioman,
        Sifman,
        Vblank,
        Timrman,
        Dmacman,
        Stdio,
        Sysclib,
        Heaplib,
    };
    [[nodiscard]] IopImportLib classifyImportLibrary(std::string_view library) noexcept;

    struct IopImportCall
    {
        std::string library;
        uint16_t ordinal = 0;
        uint16_t version = 0;
        IopImportLib lib = IopImportLib::Other;
        uint32_t stub = 0; // physical address of the stub (resolveDecoded's cache key)
    };

    class IopImportRegistry
    {
    public:
        explicit IopImportRegistry(IopMemory &memory) noexcept;

        void reset();
        [[nodiscard]] std::optional<IopImportCall> decode(uint32_t pc) const;
        [[nodiscard]] bool registerExportTable(uint32_t address);
        [[nodiscard]] bool releaseExportTable(uint32_t address);
        [[nodiscard]] uint32_t findTable(std::string_view library, std::optional<uint16_t> version = std::nullopt) const;
        [[nodiscard]] uint32_t resolve(std::string_view library, uint16_t ordinal, std::optional<uint16_t> version = std::nullopt) const;
        // [legendia] resolve() for a call decode() returned, cached with the stub until the export tables change.
        [[nodiscard]] uint32_t resolveDecoded(const IopImportCall &call) const;
        [[nodiscard]] int32_t setRebootTimeLibraryHandlingMode(uint32_t address, uint32_t mode);
        void eraseRange(uint32_t base, uint32_t size);
        void forgetDecodedStubs() noexcept;

    private:
        struct ExportLibrary
        {
            uint32_t tableAddress = 0;
            uint16_t version = 0;
            std::string name;
            std::vector<uint32_t> functions;
        };

        struct DecodedStub
        {
            uint32_t table = 0;
            uint64_t name = 0;
            IopImportCall call;
            uint64_t resolvedGeneration = ~0ull; // m_exportGeneration when resolvedTarget was looked up
            uint32_t resolvedTarget = 0;
        };

        [[nodiscard]] const ExportLibrary *findLibrary(std::string_view name, std::optional<uint16_t> version) const;
        [[nodiscard]] std::optional<IopImportCall> scanImportTable(uint32_t physicalPc, uint32_t delay) const;
        [[nodiscard]] uint64_t readLibraryName(uint32_t table) const;

        IopMemory &m_memory;
        std::map<uint32_t, ExportLibrary> m_libraries;
        // Import stubs are hit on every HLE call; re-scanning backwards for the table header each time dominated the IOP.
        mutable std::unordered_map<uint32_t, DecodedStub> m_decodedStubs;
        uint64_t m_exportGeneration = 0; // bumped whenever m_libraries changes
    };
}
