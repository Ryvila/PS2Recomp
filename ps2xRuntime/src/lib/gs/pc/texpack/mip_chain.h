#pragma once
// [legendia] The smaller levels (mipmaps) of a texture pack's image, in the image's own format.

#include <cstddef>
#include <cstdint>
#include <string>

namespace texrep
{
    struct Image;

    // Adds the levels below level 0 to an image that has only that one (the packs' files do), each half the size of the
    // one before, down to 4 texels on the shorter side. A block compressed image (BC1, BC3, BC7) gets its levels block
    // compressed too, so they cost a third of its memory. Takes several cores for a large image. Called where the file
    // was read (the loader thread); minAlpha is kept a lower bound for every level.
    void buildMips(Image &img);

    // An image of a pack ready for the GPU: the file's image (loadImageFile) and, with `mips`, its smaller levels. The
    // levels are made once (buildMips) and kept in `cacheFolder` (a file per image, next to the pipeline cache), so
    // later sessions only read them; a kept file is used when it is of this image (the hash of the image's data) and
    // of this version of the packing (kMipCacheVersion in mip_chain.cpp). An empty cacheFolder keeps nothing.
    // `kept`: the levels were read, not made.
    bool loadPrepared(const std::string &path, bool mips, const std::string &cacheFolder, Image &img, std::string &why, bool &kept);
    // Where the levels are kept: cache/texpack in the working folder (the game folder; made when missing). Empty
    // when it cannot be made.
    std::string mipCacheFolder();
    // Makes and keeps the levels of every image of a pack (what a session otherwise does for each image the first
    // time it is drawn), on most of the cores. `progress(done, total)` is called now and then. Returns the images
    // whose levels were made now.
    size_t preparePack(const std::string &packFolder, const std::string &cacheFolder, void (*progress)(size_t, size_t));

    // One block of 4 x 4 texels as RGBA8, rows one after another (scripts/tests/mip_chain checks them).
    void decodeBlock(uint32_t vkFormat, const uint8_t *block, uint8_t rgba[64]);
    void encodeBlock(uint32_t vkFormat, const uint8_t rgba[64], uint8_t *block);
} // namespace texrep
