#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ps2x::iop::detail
{
    // [legendia] A formatted 8 MB PS2 memory card in PCSX2's raw layout (16384 pages of 512 bytes + 16 spare bytes
    // with ECC), holding the save directories found in `folder` (one level: <folder>/<save dir>/<files>), as the
    // memory card folder the old HLE libmc wrote. An empty or missing folder gives an empty formatted card.
    // Returns false (with `error`) when the saves do not fit or a file cannot be read.
    bool buildMemoryCardImage(const std::filesystem::path &folder, std::vector<uint8_t> &image, std::string &error);

    // Makes the card file at `path` if there is none: formatted, with the saves of the folder of the same name without .ps2
    // (the folder stays as it was). False: it could not be made.
    bool createMemoryCardFile(const std::filesystem::path &path);

    // ECC of one 512-byte page as the card stores it in the first 12 spare bytes (3 per 128-byte chunk).
    void memoryCardPageEcc(const uint8_t *page, uint8_t ecc[12]);
}
