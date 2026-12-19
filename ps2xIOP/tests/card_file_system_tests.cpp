// The memory card's file system (src/storage) against a plain model of what the card should hold: thousands of random
// operations, every file read back, the free space accounted for, and the card file opened again from the disk.
#include "storage/card_file_system.h"
#include "storage/memory_card.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace ps2x::iop::storage;

namespace
{
    using Bytes = std::vector<uint8_t>;
    using Directory = std::map<std::string, Bytes>;
    using Model = std::map<std::string, Directory>;

    int g_failures = 0;
    void check(bool good, const char *what, int line)
    {
        if (!good && ++g_failures <= 20)
            std::printf("line %d: %s\n", line, what);
    }
#define CHECK(x) check((x), #x, __LINE__)

    Bytes readAll(CardFileSystem &files, const std::string &path)
    {
        Bytes all, piece;
        const int32_t file = files.open(path, kRead);
        CHECK(file >= 0);
        if (file < 0)
            return all;
        do
        {
            CHECK(files.read(static_cast<uint32_t>(file), 700u, piece) == static_cast<int32_t>(piece.size()));
            all.insert(all.end(), piece.begin(), piece.end());
        } while (!piece.empty());
        CHECK(files.close(static_cast<uint32_t>(file)) == 0);
        return all;
    }

    void compare(CardFileSystem &files, const Model &model)
    {
        for (const auto &[directory, contents] : model)
        {
            std::vector<CardEntry> entries;
            CHECK(files.list("/" + directory + "/*", false, 100u, entries) == static_cast<int32_t>(contents.size() + 2u));
            for (const auto &[name, bytes] : contents)
            {
                CHECK(readAll(files, "/" + directory + "/" + name) == bytes);
                entries.clear();
                CHECK(files.list("/" + directory + "/" + name, false, 1u, entries) == 1 && entries[0].size == bytes.size());
            }
        }
        std::vector<CardEntry> entries;
        CHECK(files.list("/*", false, 1000u, entries) == static_cast<int32_t>(model.size()));
    }

    bool write(CardFileSystem &files, const std::string &path, const Bytes &bytes, std::mt19937 &random)
    {
        const int32_t file = files.open(path, kCreate | kWrite);
        if (file < 0)
            return false;
        for (size_t at = 0; at < bytes.size();)
        {
            const auto size = static_cast<uint32_t>(std::min<size_t>(bytes.size() - at, 1u + random() % 5000u));
            if (files.write(static_cast<uint32_t>(file), bytes.data() + at, size) != static_cast<int32_t>(size))
                return false; // (the file is closed)
            at += size;
        }
        return files.close(static_cast<uint32_t>(file)) == 0;
    }
}

int main(int argc, char **argv)
{
    namespace fs = std::filesystem;
    const fs::path folder = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path();
    const fs::path path = folder / "card_test.ps2";
    fs::remove(path);
    {
        // A blank card, as a new one is: not formatted until the game does it.
        std::ofstream blank(path, std::ios::binary);
        const std::vector<char> erased(MemoryCard::kFileSize, static_cast<char>(0xFF));
        blank.write(erased.data(), static_cast<std::streamsize>(erased.size()));
    }
    std::mt19937 random(20261217u);
    Model model;
    uint32_t empty = 0;
    {
        MemoryCard card;
        CardFileSystem files(card);
        CHECK(files.check() == kNoCard);
        CHECK(card.open(path));
        CHECK(files.open("/X", kRead) == kNotChecked);
        CHECK(files.check() == kNotFormatted);
        CHECK(files.open("/X", kRead) == kNotFormatted);
        CHECK(files.format() == 0);
        CHECK(files.check() == 0 && files.formatted());
        empty = files.freeClusters();
        CHECK(empty == 8000u);



        for (int step = 0; step < 3000; ++step)
        {
            const std::string directory = "SAVE" + std::to_string(random() % 25u), name = "file" + std::to_string(random() % 9u);
            const std::string full = "/" + directory + "/" + name;
            switch (random() % 8u)
            {
            case 0:
            case 1:
                CHECK(files.open("/" + directory, kMakeDirectory) == (model.count(directory) != 0u ? kNoEntry : 0));
                model[directory];
                break;
            case 2:
            case 3:
            case 4: // a new file, or an old one replaced
            {
                Bytes bytes(random() % (random() % 4u == 0u ? 60000u : 3000u));
                for (uint8_t &b : bytes)
                    b = static_cast<uint8_t>(random());
                if (model.count(directory) == 0u)
                    CHECK(files.open(full, kCreate | kWrite) == kNoEntry);
                else if (write(files, full, bytes, random))
                    model[directory][name] = bytes;
                else
                    CHECK(false);
                break;
            }
            case 5: // a piece of an old file rewritten, sometimes past its end
                if (model.count(directory) != 0u && model[directory].count(name) != 0u)
                {
                    Bytes &bytes = model[directory][name];
                    const int32_t file = files.open(full, kRead | kWrite);
                    const size_t at = random() % (bytes.size() + 1u);
                    Bytes piece(random() % 3000u, static_cast<uint8_t>(step));
                    CHECK(file >= 0 && files.seek(static_cast<uint32_t>(file), static_cast<int32_t>(at), 0u) == static_cast<int32_t>(at));
                    CHECK(files.write(static_cast<uint32_t>(file), piece.data(), static_cast<uint32_t>(piece.size())) == static_cast<int32_t>(piece.size()));
                    CHECK(files.close(static_cast<uint32_t>(file)) == 0);
                    bytes.resize(std::max(bytes.size(), at + piece.size()));
                    std::copy(piece.begin(), piece.end(), bytes.begin() + static_cast<std::ptrdiff_t>(at));
                }
                break;
            case 6:
            {
                const bool there = model.count(directory) != 0u && model[directory].count(name) != 0u;
                CHECK(files.remove(full) == (there ? 0 : kNoEntry));
                if (there)
                    model[directory].erase(name);
                break;
            }
            default:
            {
                const bool there = model.count(directory) != 0u;
                const bool full = there && !model[directory].empty();
                CHECK(files.remove("/" + directory) == (!there ? kNoEntry : full ? kNotEmpty : 0));
                if (there && !full)
                    model.erase(directory);
                break;
            }
            }
            if (step % 7 == 0)
                card.save();
            if (step % 250 == 0)
                compare(files, model);
        }
        compare(files, model);


        // Renaming, the current directory, too many open files.
        const auto &[directory, contents] = *model.begin();
        CardEntry to;
        std::copy_n("RENAMED", 8, to.name.begin());
        CHECK(files.change("/" + directory, to, 0x10u) == 0);
        auto node = model.extract(model.begin());
        node.key() = "RENAMED";
        model.insert(std::move(node));
        std::string now;
        CHECK(files.enter("/RENAMED", now) == 0 && now == "/RENAMED");
        CHECK(files.open("here", kCreate | kWrite) == 0 && files.close(0u) == 0);
        model["RENAMED"]["here"] = {};
        CHECK(files.enter("..", now) == 0 && now == "/");
        CHECK(files.enter("/RENAMED/here", now) == kNotEmpty);
        for (int32_t i = 0; i < 4; ++i)
            CHECK(files.open("/RENAMED/here", kRead) == (i < 3 ? i : kTooManyFiles));
        CHECK(files.remove("/RENAMED/here") == kDenied);
        for (uint32_t i = 0; i < 3u; ++i)
            CHECK(files.close(i) == 0);
        CHECK(files.close(0u) == kDenied);

        // A full card: the write is refused, what was there stays, and the space comes back.
        CHECK(files.open("/BIG", kMakeDirectory) == 0);
        Bytes big(size_t{files.freeClusters()} * 1024u + 1u, 7u);
        CHECK(!write(files, "/BIG/big", big, random));
        compare(files, [&] { Model m = model; m["BIG"]["big"] = readAll(files, "/BIG/big"); return m; }());
        CHECK(files.remove("/BIG/big") == 0 && files.remove("/BIG") == 0);
        compare(files, model);
        card.save();
        card.waitUntilWritten();
    }
    {
        // The card file, opened again.
        MemoryCard card;
        CardFileSystem files(card);
        CHECK(card.open(path));
        CHECK(files.check() == kCardChanged);
        compare(files, model);
        for (const auto &[directory, contents] : model)
        {
            for (const auto &[name, bytes] : contents)
                CHECK(files.remove("/" + directory + "/" + name) == 0);
            CHECK(files.remove("/" + directory) == 0);
        }
        // No cluster was lost: everything is free but what the root directory has grown to (25 + 2 entries at most).
        CHECK(files.freeClusters() <= empty && files.freeClusters() + 14u >= empty);

        // A write that was interrupted on a PS2 is finished: block 100 gets the copy.
        for (uint32_t i = 0; i < 8u; ++i)
            std::fill_n(card.change(1023u * 8u + i), 1024u, static_cast<uint8_t>(0x40u + i));
        std::fill_n(card.change(1022u * 8u), 1024u, uint8_t{0});
        *reinterpret_cast<uint32_t *>(card.change(1022u * 8u)) = 0x80000000u | 100u;
        card.commit();
        files.forget();
        CHECK(files.check() == kCardChanged);
        CHECK(card.cluster(800u)[0] == 0x40u && card.cluster(807u)[1023] == 0x47u && card.cluster(1022u * 8u)[0] == 0xFFu);
        CHECK(files.unformat() == 0 && files.check() == kNotFormatted);
    }
    CHECK(!fs::exists(path.string() + ".new"));
    std::printf("card file system: %d failures\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
