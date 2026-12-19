#include "card_file_system.h"

#include "emulator/core/iop_mc_format.h"
#include "ps2x/iop/host_clock.h"

#include <algorithm>
#include <cstring>
#include <ctime>

namespace ps2x::iop::storage
{
    namespace
    {
        constexpr uint32_t kClusterSize = MemoryCard::kClusterSize;
        constexpr uint32_t kEntrySize = 512u, kEntriesPerCluster = kClusterSize / kEntrySize;
        constexpr uint32_t kLinksPerCluster = kClusterSize / 4u;

        // The allocation table: the next cluster of the chain with bit 31, the chain's end, or (bit 31 clear) unused.
        constexpr uint32_t kUsed = 0x80000000u, kEnd = 0xFFFFFFFFu, kLinkMask = 0x7FFFFFFFu;
        constexpr uint32_t kNoCluster = 0xFFFFFFFFu; // an empty file's first

        constexpr uint32_t kModeBitsToKeep = 0x1800u; // the PocketStation and PS1 flags a program may give
        constexpr uint32_t kAllRights = kRead | kWrite | kExecute;
        constexpr uint32_t kNewDirectory = kExists | kSavedByPs2 | kDirectory | kAllRights;
        constexpr uint32_t kNewFile = kExists | kSavedByPs2 | kFile | kAllRights;

        constexpr std::string_view kMagic = "Sony PS2 Memory Card Format ";

        uint32_t get32(const uint8_t *at) noexcept
        {
            uint32_t value;
            std::memcpy(&value, at, 4u);
            return value;
        }

        void put32(uint8_t *at, uint32_t value) noexcept { std::memcpy(at, &value, 4u); }

        bool legalName(std::string_view path) noexcept
        {
            return !path.empty() && std::none_of(path.begin(), path.end(), [](char c)
                                                 { return c == '?' || c == '*' || static_cast<unsigned char>(c) < 0x20u; });
        }

        std::string_view lastPart(std::string_view path) noexcept { return path.substr(path.find_last_of('/') + 1u); }

        bool isSelfOrParent(std::string_view name) noexcept { return name == "." || name == ".."; }

        bool matches(std::string_view name, std::string_view pattern) noexcept
        {
            while (!pattern.empty())
            {
                if (pattern.front() == '*')
                {
                    pattern.remove_prefix(1u);
                    for (size_t skip = 0; skip <= name.size(); ++skip)
                        if (matches(name.substr(skip), pattern))
                            return true;
                    return false;
                }
                if (name.empty())
                    return pattern.find_first_not_of('?') == std::string_view::npos;
                if (pattern.front() != '?' && pattern.front() != name.front())
                    return false;
                pattern.remove_prefix(1u);
                name.remove_prefix(1u);
            }
            return name.empty();
        }
    }

    // ---- An entry ----------------------------------------------------------------------------------------------------

    uint32_t CardFileSystem::Entry::mode() const noexcept { return get32(bytes) & 0xFFFFu; }
    uint32_t CardFileSystem::Entry::size() const noexcept { return get32(bytes + 4u); }
    uint32_t CardFileSystem::Entry::cluster() const noexcept { return get32(bytes + 0x10u); }
    CardFileSystem::Place CardFileSystem::Entry::parent() const noexcept { return {cluster(), get32(bytes + 0x14u)}; }
    std::string_view CardFileSystem::Entry::name() const noexcept
    {
        const std::string_view all(reinterpret_cast<const char *>(bytes + 0x40u), 32u);
        return all.substr(0u, all.find('\0'));
    }
    void CardFileSystem::Entry::setMode(uint32_t mode) noexcept
    {
        bytes[0] = static_cast<uint8_t>(mode);
        bytes[1] = static_cast<uint8_t>(mode >> 8u);
    }
    void CardFileSystem::Entry::setSize(uint32_t size) noexcept { put32(bytes + 4u, size); }
    void CardFileSystem::Entry::setCluster(uint32_t cluster) noexcept { put32(bytes + 0x10u, cluster); }
    void CardFileSystem::Entry::setIndex(uint32_t index) noexcept { put32(bytes + 0x14u, index); }
    void CardFileSystem::Entry::setCreated(const CardTime &time) noexcept { std::memcpy(bytes + 8u, time.data(), time.size()); }
    void CardFileSystem::Entry::setModified(const CardTime &time) noexcept { std::memcpy(bytes + 0x18u, time.data(), time.size()); }
    void CardFileSystem::Entry::setName(std::string_view name) noexcept
    {
        std::memset(bytes + 0x40u, 0, 32u);
        std::memcpy(bytes + 0x40u, name.data(), std::min<size_t>(name.size(), 32u));
    }

    CardTime CardFileSystem::now()
    {
        const std::time_t time = guestNow();
        std::tm local{};
#ifdef _WIN32
        localtime_s(&local, &time);
#else
        localtime_r(&time, &local);
#endif
        const int year = local.tm_year + 1900;
        return {0u,
                static_cast<uint8_t>(local.tm_sec),
                static_cast<uint8_t>(local.tm_min),
                static_cast<uint8_t>(local.tm_hour),
                static_cast<uint8_t>(local.tm_mday),
                static_cast<uint8_t>(local.tm_mon + 1),
                static_cast<uint8_t>(year),
                static_cast<uint8_t>(year >> 8)};
    }

    // ---- The card ----------------------------------------------------------------------------------------------------

    void CardFileSystem::forget()
    {
        commit();
        m_state = State::Unknown;
        m_files = {};
        m_listing = {};
        m_current = {};
    }

    int32_t CardFileSystem::check()
    {
        if (!m_card.isOpen())
            return kNoCard;
        if (m_state != State::Unknown)
            return 0;
        const int32_t result = mount();
        m_state = result == 0 ? State::Ready : State::NotFormatted;
        return result == 0 ? kCardChanged : result;
    }

    int32_t CardFileSystem::ready() const noexcept
    {
        if (!m_card.isOpen())
            return kNoAnswer;
        return m_state == State::Ready ? 0 : m_state == State::NotFormatted ? kNotFormatted : kNotChecked;
    }

    int32_t CardFileSystem::mount()
    {
        const uint8_t *const header = m_card.cluster(0u);
        if (std::memcmp(header, kMagic.data(), kMagic.size()) != 0)
            return kNotFormatted;
        const uint32_t clusters = get32(header + 0x30u);
        m_data = get32(header + 0x34u);
        const uint32_t dataClusters = get32(header + 0x38u);
        m_root = get32(header + 0x3Cu);
        for (uint32_t i = 0; i < m_tableIndex.size(); ++i)
            m_tableIndex[i] = get32(header + 0x50u + i * 4u);
        if (get32(header + 0x28u) != (MemoryCard::kPagesPerCluster << 16u | MemoryCard::kPageSize) || clusters > MemoryCard::kClusters ||
            m_data >= clusters || dataClusters > clusters - m_data)
            return kNotFormatted;
        // Of 8192 clusters a program is given 8000 and the root's: the rest are spare, for blocks that go bad.
        m_dataClusters = std::min(dataClusters, clusters / 1000u * 1000u + 1u);
        for (uint32_t cluster = 0; cluster < m_dataClusters; cluster += kLinksPerCluster)
            if (tableCluster(cluster) >= MemoryCard::kClusters)
                return kNotFormatted;
        finishInterruptedWrite();
        const Entry *const self = entry({m_root, 0u}), *const up = entry({m_root, 1u});
        if (self == nullptr || up == nullptr || self->name() != "." || up->name() != "..")
            return kNotFormatted;
        m_searchFrom = 0u;
        m_free.reset();
        m_current = {m_root, 0u};
        return 0;
    }

    // The PS2 keeps a copy of a block while it writes it. A card taken out in the middle of that has the copy in its first
    // backup block and the block's number in both first pages of the second one.
    void CardFileSystem::finishInterruptedWrite()
    {
        constexpr uint32_t kErased = 0xFFFFFFFFu;
        const uint8_t *const header = m_card.cluster(0u);
        const uint32_t copy = get32(header + 0x40u), note = get32(header + 0x44u);
        constexpr uint32_t kBlocks = MemoryCard::kClusters / MemoryCard::kClustersPerBlock;
        if (copy >= kBlocks || note >= kBlocks)
            return;
        const uint8_t *const pages = m_card.cluster(note * MemoryCard::kClustersPerBlock);
        const uint32_t first = get32(pages), second = get32(pages + MemoryCard::kPageSize);
        if (first == kErased && second == kErased)
            return;
        const uint32_t target = first & kLinkMask;
        if (first != kErased && second != kErased && target < kBlocks)
            for (uint32_t i = 0; i < MemoryCard::kClustersPerBlock; ++i)
                std::memcpy(m_card.change(target * MemoryCard::kClustersPerBlock + i), m_card.cluster(copy * MemoryCard::kClustersPerBlock + i),
                            kClusterSize);
        for (uint32_t i = 0; i < MemoryCard::kClustersPerBlock; ++i)
            std::memset(m_card.change(note * MemoryCard::kClustersPerBlock + i), 0xFF, kClusterSize);
        commit();
    }

    void CardFileSystem::commit()
    {
        if (m_card.isOpen())
            m_writtenBlocks += m_card.commit();
    }

    uint32_t CardFileSystem::freeClusters()
    {
        if (m_state != State::Ready)
            return 0u;
        if (!m_free)
        {
            uint32_t count = 0;
            for (uint32_t cluster = m_searchFrom; cluster < m_dataClusters; ++cluster)
                count += (link(cluster) & kUsed) == 0u ? 1u : 0u;
            m_free = count;
        }
        return *m_free;
    }

    int32_t CardFileSystem::format()
    {
        if (const int32_t state = ready(); state != 0 && state != kNotFormatted)
            return state;
        std::vector<uint8_t> image;
        std::string error;
        if (!detail::buildMemoryCardImage({}, image, error))
            return kNotFormatted;
        m_files = {};
        m_listing = {};
        m_card.replace(image);
        m_state = mount() == 0 ? State::Ready : State::NotFormatted;
        if (m_state != State::Ready)
            return kNotFormatted;
        const CardTime time = now();
        for (uint32_t index = 0; index < 2u; ++index)
            if (Entry *const e = entryForChange({m_root, index}))
            {
                e->setCreated(time);
                e->setModified(time);
            }
        commit();
        return 0;
    }

    int32_t CardFileSystem::unformat()
    {
        if (const int32_t state = ready(); state != 0 && state != kNotFormatted)
            return state;
        m_files = {};
        m_listing = {};
        for (uint32_t cluster = 0; cluster < MemoryCard::kClusters; ++cluster)
            std::memset(m_card.change(cluster), 0xFF, kClusterSize);
        m_state = State::Unknown;
        commit();
        return 0;
    }

    // ---- Clusters ----------------------------------------------------------------------------------------------------

    uint32_t CardFileSystem::tableCluster(uint32_t cluster) const noexcept
    {
        const uint32_t table = cluster / kLinksPerCluster;
        const uint32_t index = m_tableIndex[(table / kLinksPerCluster) % m_tableIndex.size()];
        return index < MemoryCard::kClusters ? get32(m_card.cluster(index) + table % kLinksPerCluster * 4u) : kNoCluster;
    }

    uint32_t CardFileSystem::link(uint32_t cluster) const noexcept
    {
        return cluster < m_dataClusters ? get32(m_card.cluster(tableCluster(cluster)) + cluster % kLinksPerCluster * 4u) : kEnd;
    }

    void CardFileSystem::setLink(uint32_t cluster, uint32_t value)
    {
        put32(m_card.change(tableCluster(cluster)) + cluster % kLinksPerCluster * 4u, value);
    }

    std::optional<uint32_t> CardFileSystem::allocate()
    {
        for (uint32_t cluster = m_searchFrom; cluster < m_dataClusters; ++cluster)
        {
            if ((link(cluster) & kUsed) != 0u)
                continue;
            setLink(cluster, kEnd);
            m_searchFrom = cluster;
            m_free.reset();
            return cluster;
        }
        return std::nullopt;
    }

    void CardFileSystem::release(uint32_t first)
    {
        // The links stay readable, as the PS2 leaves them; only the mark that they are used goes.
        for (uint32_t cluster = first; cluster < m_dataClusters;)
        {
            const uint32_t next = link(cluster);
            if ((next & kUsed) == 0u)
                break;
            setLink(cluster, next & kLinkMask);
            m_searchFrom = std::min(m_searchFrom, cluster);
            cluster = next & kLinkMask;
        }
        m_free.reset();
    }

    std::optional<uint32_t> CardFileSystem::follow(uint32_t first, uint32_t steps) const noexcept
    {
        uint32_t cluster = first;
        for (; steps != 0u; --steps)
        {
            const uint32_t next = link(cluster);
            if (next == kEnd || (next & kUsed) == 0u)
                return std::nullopt;
            cluster = next & kLinkMask;
        }
        return cluster < m_dataClusters ? std::optional(cluster) : std::nullopt;
    }

    // ---- Entries -----------------------------------------------------------------------------------------------------

    const CardFileSystem::Entry *CardFileSystem::entry(Place place) const noexcept
    {
        static_assert(sizeof(Entry) == kEntrySize && alignof(Entry) == 1u);
        const std::optional<uint32_t> cluster = follow(place.cluster, place.index / kEntriesPerCluster);
        return cluster ? reinterpret_cast<const Entry *>(m_card.cluster(m_data + *cluster)) + place.index % kEntriesPerCluster : nullptr;
    }

    CardFileSystem::Entry *CardFileSystem::entryForChange(Place place)
    {
        const std::optional<uint32_t> cluster = follow(place.cluster, place.index / kEntriesPerCluster);
        return cluster ? reinterpret_cast<Entry *>(m_card.change(m_data + *cluster)) + place.index % kEntriesPerCluster : nullptr;
    }

    // Where a directory's own entry is: its first one (".") says it.
    CardFileSystem::Place CardFileSystem::placeOf(uint32_t directoryCluster) const noexcept
    {
        const Entry *const self = entry({directoryCluster, 0u});
        return self != nullptr ? self->parent() : Place{m_root, 0u};
    }

    CardFileSystem::Found CardFileSystem::find(std::string_view path) const
    {
        Found found;
        found.place = m_current;
        if (!path.empty() && path.front() == '/')
        {
            path.remove_prefix(1u);
            found.place = {m_root, 0u};
        }
        while (true)
        {
            const Entry *const directory = entry(found.place);
            if (directory == nullptr || !directory->is(kExists))
            {
                found.error = kNoEntry;
                return found;
            }
            if (path.empty())
            {
                found.exists = true;
                return found;
            }
            if (!directory->is(kDirectory) || !directory->is(kRead | kExecute))
            {
                found.error = directory->is(kDirectory) ? kDenied : kNoEntry;
                return found;
            }
            const size_t slash = path.find('/');
            const std::string_view name = path.substr(0u, slash);
            path = slash == std::string_view::npos ? std::string_view{} : path.substr(slash + 1u);
            if (isSelfOrParent(name))
            {
                if (name == "..")
                    found.place = placeOf(found.place.cluster);
                continue;
            }
            const uint32_t first = directory->cluster(), count = directory->size();
            found.freeIndex = count;
            bool exists = false;
            for (uint32_t index = 0; index < count && !exists; ++index)
            {
                const Entry *const e = entry({first, index});
                if (e == nullptr)
                    break;
                if (!e->is(kExists))
                    found.freeIndex = std::min(found.freeIndex, index);
                else if (e->name() == name)
                {
                    if (e->is(kHidden))
                    {
                        found.error = kDenied;
                        return found;
                    }
                    found.place = {first, index};
                    exists = true;
                }
            }
            if (!exists)
            {
                if (slash != std::string_view::npos)
                    found.error = kNoEntry;
                return found;
            }
        }
    }

    bool CardFileSystem::isOpenAt(Place place, bool forWriting) const noexcept
    {
        return std::any_of(m_files.begin(), m_files.end(), [&](const OpenFile &file)
                           { return file.open && file.place == place && (!forWriting || file.writes); });
    }

    int32_t CardFileSystem::erase(Place place)
    {
        const Entry *const e = entry(place);
        if (e == nullptr || isSelfOrParent(e->name()))
            return kNoEntry;
        if (isOpenAt(place, false))
            return kDenied;
        const uint32_t first = e->cluster();
        entryForChange(place)->setMode(e->mode() & ~static_cast<uint32_t>(kExists));
        commit();
        release(first);
        return 0;
    }

    // ---- Files -------------------------------------------------------------------------------------------------------

    CardFileSystem::OpenFile *CardFileSystem::opened(uint32_t file) noexcept
    {
        return file < m_files.size() && m_files[file].open ? &m_files[file] : nullptr;
    }

    int32_t CardFileSystem::open(std::string_view path, uint32_t flags)
    {
        if (const int32_t state = ready(); state != 0)
            return state;
        if (!legalName(path))
            return kNoEntry;
        if ((flags & kCreate) != 0u)
            flags |= kWrite;
        const auto slot = std::find_if(m_files.begin(), m_files.end(), [](const OpenFile &file) { return !file.open; });
        if (slot == m_files.end())
            return kTooManyFiles;

        const Found found = find(path);
        if (found.error != 0)
            return found.error;
        const bool makeDirectory = (flags & kMakeDirectory) != 0u, create = (flags & kCreate) != 0u;
        OpenFile file;
        file.reads = (flags & kRead) != 0u;
        file.writes = (flags & kWrite) != 0u;
        uint32_t index = found.freeIndex;
        if (found.exists)
        {
            if (makeDirectory)
                return kNoEntry;
            const Entry &e = *entry(found.place);
            if ((file.writes && !e.is(kWrite)) || (file.reads && !e.is(kRead)) || e.is(kDirectory) ||
                (file.writes && isOpenAt(found.place, true)))
                return kDenied;
            file.place = found.place;
            file.directory = placeOf(found.place.cluster);
            if (!create)
            {
                file.first = file.cluster = e.cluster();
                file.size = e.size();
                file.open = true;
                *slot = file;
                return static_cast<int32_t>(slot - m_files.begin());
            }
            // An old file is replaced: its clusters and its place are free again.
            if (const int32_t error = erase(found.place); error != 0)
                return error;
            commit();
            index = found.place.index;
            for (uint32_t i = 0; i < index; ++i)
                if (const Entry *const other = entry({found.place.cluster, i}); other != nullptr && !other->is(kExists))
                    index = i;
        }
        else
        {
            if (!makeDirectory && !create)
                return kNoEntry;
            if (makeDirectory && found.place != Place{m_root, 0u})
                return kDenied; // directories in the root only
            file.directory = found.place;
        }

        const uint32_t directoryCluster = entry(file.directory)->cluster();
        const uint32_t entries = entry(file.directory)->size();
        const bool grows = index == entries;
        if (grows)
        {
            if (entries % kEntriesPerCluster == 0u)
            {
                // The directory's last cluster is full: one more.
                const std::optional<uint32_t> last = follow(directoryCluster, entries / kEntriesPerCluster - 1u);
                if (!last)
                    return kNoEntry;
                if (link(*last) == kEnd)
                {
                    const std::optional<uint32_t> added = allocate();
                    if (!added)
                        return kCardFull;
                    setLink(*last, *added | kUsed);
                }
            }
            commit();
        }
        std::optional<uint32_t> first;
        if (makeDirectory && !(first = allocate()))
            return kCardFull;

        const CardTime time = now();
        file.place = {directoryCluster, index};
        Entry *const e = entryForChange(file.place);
        if (e == nullptr)
            return kNoEntry;
        std::memset(e->bytes, 0, sizeof(e->bytes));
        e->setName(lastPart(path));
        e->setCreated(time);
        e->setModified(time);
        e->setMode((makeDirectory ? kNewDirectory : kNewFile) | (flags & kModeBitsToKeep));
        e->setCluster(makeDirectory ? *first : kNoCluster);
        if (makeDirectory)
        {
            e->setSize(2u);
            uint8_t *const cluster = m_card.change(m_data + *first);
            std::memset(cluster, 0, kClusterSize);
            Entry &self = reinterpret_cast<Entry *>(cluster)[0], &up = reinterpret_cast<Entry *>(cluster)[1];
            self.setMode(kNewDirectory);
            self.setCreated(time);
            self.setModified(time);
            self.setCluster(file.place.cluster);
            self.setIndex(file.place.index);
            self.setName(".");
            // ".." repeats what the directory above says of itself.
            const Entry &above = *entry({directoryCluster, 0u});
            CardTime aboveTime;
            std::memcpy(aboveTime.data(), above.bytes + 8u, aboveTime.size());
            up.setMode(kNewDirectory);
            up.setCreated(aboveTime);
            up.setModified(aboveTime);
            up.setCluster(above.parent().cluster);
            up.setIndex(above.parent().index);
            up.setName("..");
        }
        Entry *const directory = entryForChange(file.directory);
        directory->setModified(time);
        if (grows)
            directory->setSize(entries + 1u);
        commit();
        if (makeDirectory)
            return 0;
        file.first = file.cluster = kNoCluster;
        file.changed = file.open = true;
        *slot = file;
        return static_cast<int32_t>(slot - m_files.begin());
    }

    // The entry's size, first cluster and time; "closed" is missing while the file is being written.
    void CardFileSystem::updateEntry(OpenFile &file)
    {
        const CardTime time = now();
        if (Entry *const e = entryForChange(file.place))
        {
            e->setMode(file.changed ? e->mode() & ~static_cast<uint32_t>(kClosed) : e->mode() | kClosed);
            e->setModified(time);
            e->setCluster(file.first);
            e->setSize(file.size);
        }
        if (Entry *const directory = entryForChange(file.directory))
            directory->setModified(time);
    }

    int32_t CardFileSystem::flush(uint32_t number)
    {
        OpenFile *const file = opened(number);
        if (file == nullptr)
            return kDenied;
        if (const int32_t state = ready(); state != 0)
            return state;
        commit();
        if (file->changed)
        {
            file->changed = false;
            updateEntry(*file);
            commit();
        }
        return 0;
    }

    int32_t CardFileSystem::close(uint32_t number)
    {
        const int32_t result = flush(number);
        if (OpenFile *const file = opened(number))
            file->open = false;
        return result;
    }

    int32_t CardFileSystem::seek(uint32_t number, int32_t offset, uint32_t origin)
    {
        OpenFile *const file = opened(number);
        if (file == nullptr)
            return kDenied;
        if (const int32_t state = ready(); state != 0)
            return state;
        const int64_t from = origin == 0u ? 0 : origin == 2u ? file->size : file->position;
        file->position = static_cast<uint32_t>(std::max<int64_t>(from + offset, 0));
        return static_cast<int32_t>(file->position);
    }

    std::optional<uint32_t> CardFileSystem::clusterAt(OpenFile &file) const noexcept
    {
        const uint32_t number = file.position / kClusterSize;
        if (file.first == kNoCluster)
            return std::nullopt;
        if (file.cluster == kNoCluster || number < file.clusterNumber)
        {
            file.cluster = file.first;
            file.clusterNumber = 0u;
        }
        const std::optional<uint32_t> cluster = follow(file.cluster, number - file.clusterNumber);
        if (cluster)
        {
            file.cluster = *cluster;
            file.clusterNumber = number;
        }
        return cluster;
    }

    // Gives the file clusters up to its position.
    int32_t CardFileSystem::extend(OpenFile &file)
    {
        if (file.first == kNoCluster)
        {
            const std::optional<uint32_t> first = allocate();
            if (!first)
                return kCardFull;
            file.first = file.cluster = *first;
            file.clusterNumber = 0u;
            updateEntry(file);
            commit();
        }
        uint32_t cluster = file.first;
        for (uint32_t steps = file.position / kClusterSize; steps != 0u; --steps)
        {
            if (link(cluster) == kEnd)
            {
                const std::optional<uint32_t> added = allocate();
                if (!added)
                    return kCardFull;
                setLink(cluster, *added | kUsed);
            }
            cluster = link(cluster) & kLinkMask;
        }
        return 0;
    }

    int32_t CardFileSystem::read(uint32_t number, uint32_t size, std::vector<uint8_t> &data)
    {
        OpenFile *const file = opened(number);
        if (file == nullptr || !file->reads)
            return kDenied;
        if (const int32_t state = ready(); state != 0)
            return state;
        data.clear();
        uint32_t left = file->position < file->size ? std::min(size, file->size - file->position) : 0u;
        while (left != 0u)
        {
            const std::optional<uint32_t> cluster = clusterAt(*file);
            if (!cluster)
            {
                file->open = false;
                return kCardFull; // the file ends before its size: the PS2 answers this
            }
            const uint32_t offset = file->position % kClusterSize, piece = std::min(left, kClusterSize - offset);
            const uint8_t *const from = m_card.cluster(m_data + *cluster) + offset;
            data.insert(data.end(), from, from + piece);
            file->position += piece;
            left -= piece;
        }
        return static_cast<int32_t>(data.size());
    }

    int32_t CardFileSystem::write(uint32_t number, const uint8_t *data, uint32_t size)
    {
        OpenFile *const file = opened(number);
        if (file == nullptr || !file->writes)
            return kDenied;
        if (const int32_t state = ready(); state != 0)
            return state;
        if (size != 0u && !file->changed)
        {
            file->changed = true;
            updateEntry(*file);
            commit();
        }
        for (uint32_t done = 0; done < size;)
        {
            std::optional<uint32_t> cluster = clusterAt(*file);
            if (!cluster)
            {
                if (const int32_t error = extend(*file); error != 0)
                {
                    commit();
                    file->open = false;
                    return error;
                }
                cluster = clusterAt(*file);
                if (!cluster)
                    return kDenied;
            }
            const uint32_t offset = file->position % kClusterSize, piece = std::min(size - done, kClusterSize - offset);
            std::memcpy(m_card.change(m_data + *cluster) + offset, data + done, piece);
            file->position += piece;
            file->size = std::max(file->size, file->position);
            done += piece;
        }
        updateEntry(*file);
        return static_cast<int32_t>(size);
    }

    // ---- Directories -------------------------------------------------------------------------------------------------

    int32_t CardFileSystem::remove(std::string_view path)
    {
        if (const int32_t state = ready(); state != 0)
            return state;
        if (!legalName(path))
            return kNoEntry;
        if (isSelfOrParent(lastPart(path)))
            return kDenied;
        const Found found = find(path);
        if (found.error != 0)
            return found.error;
        if (!found.exists || found.place == Place{m_root, 0u})
            return kNoEntry;
        const Entry &e = *entry(found.place);
        if (!e.is(kWrite))
            return kDenied;
        if (e.is(kDirectory))
            for (uint32_t index = 2u; index < e.size(); ++index)
                if (const Entry *const inside = entry({e.cluster(), index}); inside != nullptr && inside->is(kExists))
                    return kNotEmpty;
        const int32_t result = erase(found.place);
        commit();
        return result;
    }

    int32_t CardFileSystem::change(std::string_view path, const CardEntry &to, uint32_t what)
    {
        constexpr uint32_t kSetCreated = 1u, kSetModified = 2u, kSetMode = 4u | 0x200u, kSetAttributes = 8u, kSetName = 0x10u;
        constexpr uint32_t kSettableMode = 0x180Fu;
        if (const int32_t state = ready(); state != 0)
            return state;
        if (path.empty())
            return kNoEntry;
        if (isSelfOrParent(lastPart(path)))
            return kDenied;
        const Found found = find(path);
        if (found.error != 0)
            return found.error;
        if (!found.exists)
            return kNoEntry;
        if (found.place.cluster == m_root && found.place.index < 2u)
            return kDenied;
        const std::string_view all(to.name.data(), to.name.size()), name = all.substr(0u, all.find('\0'));
        if ((what & kSetName) != 0u)
        {
            if (isSelfOrParent(name) || !legalName(name) || name.find('/') != std::string_view::npos || found.place.index < 2u)
                return kNoEntry;
            const uint32_t count = entry(placeOf(found.place.cluster))->size();
            for (uint32_t index = 0; index < count; ++index)
                if (const Entry *const other = entry({found.place.cluster, index});
                    other != nullptr && other->is(kExists) && other->name() == name)
                    return kNoEntry;
        }
        Entry &e = *entryForChange(found.place);
        if ((what & kSetAttributes) != 0u)
            put32(e.bytes + 0x20u, to.attributes);
        if ((what & kSetMode) != 0u && e.is(kDirectory))
            e.setMode((e.mode() & ~kSettableMode) | (to.mode & kSettableMode));
        if ((what & kSetCreated) != 0u)
            e.setCreated(to.created);
        if ((what & kSetModified) != 0u)
            e.setModified(to.modified);
        if ((what & kSetName) != 0u)
            e.setName(name.substr(0u, 31u));
        commit();
        return 0;
    }

    int32_t CardFileSystem::enter(std::string_view path, std::string &current)
    {
        if (const int32_t state = ready(); state != 0)
            return state;
        if (!legalName(path))
            return kNoEntry;
        const Found found = find(path);
        if (found.error != 0)
            return found.error;
        if (!found.exists)
            return kNoEntry;
        if (!entry(found.place)->is(kDirectory))
            return kNotEmpty; // the PS2's answer to a file
        m_current = found.place;
        current.clear();
        const Place root = {m_root, 0u};
        for (Place place = m_current; place != root && current.size() < 0x300u; place = placeOf(place.cluster))
        {
            const Entry *const directory = entry(place);
            if (directory == nullptr)
                break;
            current = "/" + std::string(directory->name()) + current;
        }
        if (current.empty())
            current = "/";
        return 0;
    }

    int32_t CardFileSystem::freeEntries(std::string_view path)
    {
        if (const int32_t state = ready(); state != 0)
            return state;
        if (path.empty())
            return kNoEntry;
        const Found found = find(path);
        if (found.error != 0)
            return found.error;
        if (!found.exists)
            return kNoEntry;
        const Entry &e = *entry(found.place);
        uint32_t count = e.size() % kEntriesPerCluster;
        for (uint32_t index = 0; index < e.size(); ++index)
            if (const Entry *const inside = entry({e.cluster(), index}); inside != nullptr && !inside->is(kExists))
                ++count;
        return static_cast<int32_t>(count);
    }

    int32_t CardFileSystem::list(std::string_view path, bool goOn, uint32_t count, std::vector<CardEntry> &entries)
    {
        if (const int32_t state = ready(); state != 0)
            return state;
        if (path.empty())
            return kNoEntry;
        if (!goOn)
        {
            m_listing = {};
            const size_t slash = path.find_last_of('/');
            const std::string_view directory =
                slash == std::string_view::npos ? std::string_view{} : path.substr(0u, std::max<size_t>(slash, 1u));
            const Found found = find(directory);
            if (found.error != 0)
                return found.error;
            if (!found.exists || !entry(found.place)->is(kDirectory))
                return kNoEntry;
            const Entry &e = *entry(found.place);
            m_listing.valid = true;
            m_listing.cluster = e.cluster();
            m_listing.size = e.size();
            // The root's "." and ".." are not shown.
            m_listing.next = found.place == Place{m_root, 0u} ? 2u : 0u;
            m_listing.pattern = lastPart(path);
        }
        if (!m_listing.valid)
            return kNoEntry;
        uint32_t listed = 0;
        while (listed < count && m_listing.next < m_listing.size)
        {
            const uint32_t index = m_listing.next;
            const Entry *e = entry({m_listing.cluster, index});
            if (e == nullptr)
                return kNoEntry;
            ++m_listing.next;
            if (!e->is(kExists) || e->is(kHidden) || !matches(e->name(), m_listing.pattern))
                continue;
            CardEntry out;
            const std::string_view name = index == 0u ? "." : index == 1u ? ".." : e->name();
            std::copy(name.begin(), name.end(), out.name.begin());
            if (index < 2u)
            {
                // "." and ".." are shown with what the directories' own entries say.
                Place place = placeOf(m_listing.cluster);
                if (index == 1u)
                    place = placeOf(place.cluster);
                if ((e = entry(place)) == nullptr)
                    return kNoEntry;
            }
            std::memcpy(out.created.data(), e->bytes + 8u, out.created.size());
            std::memcpy(out.modified.data(), e->bytes + 0x18u, out.modified.size());
            out.size = e->is(kDirectory) ? 0u : e->size();
            out.mode = static_cast<uint16_t>(e->mode());
            out.attributes = get32(e->bytes + 0x20u);
            entries.push_back(out);
            ++listed;
        }
        return static_cast<int32_t>(listed);
    }
}
