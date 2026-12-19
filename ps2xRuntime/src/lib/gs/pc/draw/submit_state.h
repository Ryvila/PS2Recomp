// [legendia] Part of the PC renderer's state (renderer.h). Submitting primitives and flushing batches.
#pragma once

#include "../renderer_deps.h"

namespace ps2x::pc_renderer
{

// [legendia] A series from the frontend (GSRasterBackend::SubmitSeries): its primitives in order, the state taken
// by reference instead of a copy per primitive.
// [legendia] A series takes its primitives as a run where it can: after a primitive has gone into the batch on the
// fast path's state, the next ones of the series (the same GS state, nothing in between) need only what can
// differ per primitive: their pages among the resolved and loaded ones, the alpha MSB they write, the batch's
// bounds and the written-page marks. Their vertices (the decode thread's) go into the batch as one copy per run.
// Everything else (the state, the targets, the batch key) is the previous primitive's, so the result is the same
// as submitOne's for each; any primitive that does not fit goes through submitOne.
// [legendia] letterbox (legendia.ini [graphics] letterbox, formerly fmv_aspect), with widescreen: the still pictures
// the game shows letterboxed, as its movies (the land on the cliff before the city: a 512x512 T8 texture whose
// top and bottom rows are black, one sprite over the whole frame, the text box drawn over it after). The bars are
// in the texture, so the picture is known by its content: a textured sprite covering the scissor whose texture
// rows above and below a band of about 1.6-2.6:1 (as on a 4:3 TV) are all black. fill: the sprite samples only the
// band, at the picture's own aspect on the 16:9 screen (the band over the frame's height, ~2 % cut off each side,
// as the movies' fill); the text box and everything else stay as they are. 4:3: the present shows the frame 4:3
// while such a picture is up (g_legendiaPicturePresents, as the movies). Logged once per picture ([gs] picture).
enum class Letterbox
{
    Stretch,
    Classic,
    Fill
};

// Debug: PS2X_PC_WATCH=fbp,x,y (x, y in image pixels of the scaled target at that FBP): after every draw into that
// target whose rectangle holds the pixel, its value is read back; Sync prints the ones that changed it.
struct WatchEntry
{
    Vulkan::BufferHandle buf;
    std::string what;
};

inline constexpr uint32_t kDrawsPerSubmit = 64;

struct SubmitState
{

    bool lastPrimAppended = false;
 // submitOne's last primitive went into the batch (lastPrimMsb: the alpha MSB it wrote)
    int lastPrimMsb = -1;

    std::vector<WatchEntry> watchLog;

    std::vector<PcVertex> flushVerts;
};
} // namespace ps2x::pc_renderer
