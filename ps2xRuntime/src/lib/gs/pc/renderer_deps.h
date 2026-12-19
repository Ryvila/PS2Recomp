#pragma once
// [legendia] The includes and declarations every part of the PC renderer's state needs.

#include "common.h"
#include "geometry/primitive_geometry.h"
#include "texpack/texture_pack.h"
#include "texpack/preload.h"

#include "runtime/gs/gs_letterbox.h"
#include "runtime/gs/gs_pc_backend.h"
#include "runtime/gs/gs_upload_patch.h"
#include "runtime/gs/ps2_gs_memory.h"

#include "buffer.hpp"
#include "command_buffer.hpp"
#include "device.hpp"
#include "image.hpp"
#include "shader.hpp"
#include "texture/texture_format.hpp"
#include "thread_id.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <immintrin.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

// Presents left that show a letterboxed still picture (Renderer::letterboxPicture; the present's 4:3).
extern std::atomic<int> g_legendiaPicturePresents;
// The vsync count, for debug lines (ps2_runtime.cpp).
extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;

