#pragma once

#include "memory_card.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ps2x::iop::storage
{
    // What a card operation answers; zero or more is success. The numbers are the PS2 library's.
    enum CardError : int32_t
    {
        kCardChanged = -1, // a card that was not there before: look again
        kNotFormatted = -2,
        kCardFull = -3,
        kNoEntry = -4,
        kDenied = -5,
        kNotEmpty = -6,
        kTooManyFiles = -7,
        kNoCard = -11,     // the answer when the card is looked at
        kNoAnswer = -12,   // the answer to everything else
        kNotChecked = -13, // the card has not been looked at yet
    };

    // Entry modes, as a directory stores them, and the flags a file is opened with.
    enum CardMode : uint32_t
    {
        kRead = 0x0001u,
        kWrite = 0x0002u,
        kExecute = 0x0004u,
        kFile = 0x0010u,
        kDirectory = 0x0020u,
        kMakeDirectory = 0x0040u, // opening only
        kClosed = 0x0080u,        // written and closed
        kCreate = 0x0200u,        // opening only
        kSavedByPs2 = 0x0400u,
        kHidden = 0x2000u,
        kExists = 0x8000u,
    };

    using CardTime = std::array<uint8_t, 8>; // 0, second, minute, hour, day, month, year (2 bytes)

    // An entry as the game's list and change calls know it.
    struct CardEntry
    {
        CardTime created{}, modified{};
        uint32_t size = 0;
        uint16_t mode = 0;
        uint32_t attributes = 0;
        std::array<char, 32> name{};
    };

    // The file system on the card: directories of 512-byte entries, and files as chains of 1 kB clusters in an allocation
    // table. It picks the same clusters and directory places as the PS2's own program, so cards stay the same.
    class CardFileSystem
    {
    public:
        static constexpr uint32_t kMaxOpen = 3u;

        explicit CardFileSystem(MemoryCard &card) : m_card(card) {}

        void forget(); // the console was restarted

        [[nodiscard]] int32_t check(); // looks at the card: kCardChanged the first time, then 0 (or kNotFormatted)
        [[nodiscard]] bool formatted() const noexcept { return m_state == State::Ready; }
        [[nodiscard]] uint32_t freeClusters();
        [[nodiscard]] int32_t format();
        [[nodiscard]] int32_t unformat();

        [[nodiscard]] int32_t open(std::string_view path, uint32_t flags);
        [[nodiscard]] int32_t close(uint32_t file);
        [[nodiscard]] int32_t flush(uint32_t file);
        [[nodiscard]] int32_t seek(uint32_t file, int32_t offset, uint32_t origin);
        [[nodiscard]] int32_t read(uint32_t file, uint32_t size, std::vector<uint8_t> &data);
        [[nodiscard]] int32_t write(uint32_t file, const uint8_t *data, uint32_t size);

        [[nodiscard]] int32_t remove(std::string_view path);
        [[nodiscard]] int32_t change(std::string_view path, const CardEntry &to, uint32_t what);
        [[nodiscard]] int32_t enter(std::string_view path, std::string &current); // the current directory
        [[nodiscard]] int32_t freeEntries(std::string_view path);
        // Lists up to `count` entries that match the last part of `path`, or goes on where the last call stopped.
        [[nodiscard]] int32_t list(std::string_view path, bool goOn, uint32_t count, std::vector<CardEntry> &entries);

        // How many blocks of the card were written since the last call.
        [[nodiscard]] uint32_t takeWrittenBlocks() noexcept { return std::exchange(m_writtenBlocks, 0u); }

    private:
        enum class State
        {
            Unknown,
            NotFormatted,
            Ready
        };

        // Where an entry is: in the directory that starts at `cluster`, number `index`.
        struct Place
        {
            uint32_t cluster = 0, index = 0;
            bool operator==(const Place &) const = default;
        };
        // An entry's 512 bytes on the card.
        struct Entry
        {
            uint8_t bytes[512];
            [[nodiscard]] uint32_t mode() const noexcept;
            [[nodiscard]] uint32_t size() const noexcept;    // bytes; of a directory, entries
            [[nodiscard]] uint32_t cluster() const noexcept; // the first one
            [[nodiscard]] Place parent() const noexcept;     // of a "." entry: where its directory's entry is
            [[nodiscard]] std::string_view name() const noexcept;
            [[nodiscard]] bool is(uint32_t modes) const noexcept { return (mode() & modes) == modes; }
            void setMode(uint32_t mode) noexcept;
            void setSize(uint32_t size) noexcept;
            void setCluster(uint32_t cluster) noexcept;
            void setIndex(uint32_t index) noexcept;
            void setCreated(const CardTime &time) noexcept;
            void setModified(const CardTime &time) noexcept;
            void setName(std::string_view name) noexcept;
        };
        struct OpenFile
        {
            bool open = false, reads = false, writes = false, changed = false;
            uint32_t position = 0, size = 0, first = 0;
            uint32_t cluster = 0, clusterNumber = 0; // the one last used
            Place place, directory;                  // its entry, and its directory's
        };
        struct Found
        {
            int32_t error = 0;      // a CardError, or 0
            bool exists = false;    // else only its directory is there
            Place place;            // the entry's, or its directory's
            uint32_t freeIndex = 0; // the first unused place in its directory
        };
        struct Listing
        {
            bool valid = false;
            uint32_t cluster = 0, size = 0, next = 0;
            std::string pattern;
        };

        [[nodiscard]] int32_t mount();
        void finishInterruptedWrite();
        [[nodiscard]] int32_t ready() const noexcept;
        void commit();

        [[nodiscard]] uint32_t tableCluster(uint32_t cluster) const noexcept;
        [[nodiscard]] uint32_t link(uint32_t cluster) const noexcept;
        void setLink(uint32_t cluster, uint32_t value);
        [[nodiscard]] std::optional<uint32_t> allocate();
        void release(uint32_t first);
        [[nodiscard]] std::optional<uint32_t> follow(uint32_t first, uint32_t steps) const noexcept;

        [[nodiscard]] const Entry *entry(Place place) const noexcept;
        [[nodiscard]] Entry *entryForChange(Place place);
        [[nodiscard]] Place placeOf(uint32_t directoryCluster) const noexcept;
        [[nodiscard]] Found find(std::string_view path) const;
        [[nodiscard]] bool isOpenAt(Place place, bool forWriting) const noexcept;
        [[nodiscard]] int32_t erase(Place place);

        [[nodiscard]] OpenFile *opened(uint32_t file) noexcept;
        void updateEntry(OpenFile &file);
        [[nodiscard]] std::optional<uint32_t> clusterAt(OpenFile &file) const noexcept;
        [[nodiscard]] int32_t extend(OpenFile &file);
        [[nodiscard]] static CardTime now();

        MemoryCard &m_card;
        State m_state = State::Unknown;
        uint32_t m_data = 0, m_dataClusters = 0, m_root = 0; // where files are, how many clusters, the root's first
        std::array<uint32_t, 32> m_tableIndex{};
        uint32_t m_searchFrom = 0; // no unused cluster before this one
        std::optional<uint32_t> m_free;
        Place m_current;
        std::array<OpenFile, kMaxOpen> m_files{};
        Listing m_listing;
        uint32_t m_writtenBlocks = 0;
    };
}
