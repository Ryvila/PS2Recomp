#pragma once
// [legendia] The smaller levels (mipmaps) of a texture pack's image, in the image's own format.

#include <cstddef>
#include <cstdint>

namespace texrep
{
    struct Image;

    // Adds the levels below level 0 to an image that has only that one (the packs' files do), each half the size of the
    // one before, down to 4 texels on the shorter side. A block compressed image (BC1, BC3, BC7) gets its levels block
    // compressed too, so they cost a third of its memory. Takes several cores for a large image. Called where the file
    // was read (the loader thread); minAlpha is kept a lower bound for every level.
    void buildMips(Image &img);

    // One block of 4 x 4 texels as RGBA8, rows one after another (scripts/tests/mip_chain checks them).
    void decodeBlock(uint32_t vkFormat, const uint8_t *block, uint8_t rgba[64]);
    void encodeBlock(uint32_t vkFormat, const uint8_t rgba[64], uint8_t *block);
} // namespace texrep
