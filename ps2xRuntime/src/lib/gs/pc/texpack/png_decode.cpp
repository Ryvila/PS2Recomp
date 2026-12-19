// [legendia] PNG files in texture packs (texpack/texture_pack.h): decoded to 8-bit RGBA with raylib's image loader (stb_image),
// in its own file so that raylib.h stays out of the renderer. Runs on the pack's loader thread; touches no GL state.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "raylib.h"

bool legendiaDecodePng(const std::string &path, std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height, std::string &why)
{
    // Read here (wide paths on Windows), then decode from memory.
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f)
    {
        why = "cannot open";
        return false;
    }
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 8 || std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) != 0)
    {
        why = "not a PNG file";
        return false;
    }
    Image im = LoadImageFromMemory(".png", b.data(), static_cast<int>(b.size()));
    if (!im.data || im.width <= 0 || im.height <= 0)
    {
        if (im.data)
            UnloadImage(im);
        why = "PNG not decoded";
        return false;
    }
    if (im.format != PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
        ImageFormat(&im, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
    if (im.format != PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 || im.width > 16384 || im.height > 16384)
    {
        UnloadImage(im);
        why = "PNG format or size";
        return false;
    }
    width = static_cast<uint32_t>(im.width);
    height = static_cast<uint32_t>(im.height);
    const auto *p = static_cast<const uint8_t *>(im.data);
    rgba.assign(p, p + static_cast<size_t>(width) * height * 4u);
    UnloadImage(im);
    return true;
}
