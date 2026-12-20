// [legendia] What the files VU1Interpreter is written in share (the list stands at the top of ps2_vu1_core.cpp).
#pragma once

#include "../gs/pc/model/model_draw.h"
#include "../gs/pc/model/model_group.h"
#include "../gs/pc/model/model_item.h"
#include <atomic>
#include <unordered_map>
#include <vector>
#include "runtime/legendia/frame_interpolation.h"
#include <iostream>
#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "vu_host_float.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <ps2_log.h>

namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }
}

std::shared_ptr<Vu1Compiled> legendiaMakeVu1Compiled(); // [legendia] ps2_vu1_compiled.cpp

namespace
{
    // [legendia] Reset the XGKICK transfer without clearing its 64 KB packet buffer: only bytes already copied in
    // the current transfer are ever read, so the old contents are never observed.
    template <typename Xgkick>
    void resetXgkickFields(Xgkick &x)
    {
        x.sourceAddress = 0;
        x.totalBytes = 0;
        x.copiedBytes = 0;
        x.currentTagEnd = 0;
        x.cycleCredit = 0;
        x.issueCycle = 0;
        x.active = false;
        x.currentTagEop = false;
        x.model = false;
    }
}

extern std::atomic<uint64_t> g_legendiaModelStats[8]; // ps2_vu1_model.cpp
void modelLog(bool kick);                              // ps2_vu1_model.cpp (PS2X_PC_MODEL_LOG)
extern uint32_t g_legendiaVu1ProgStart;                // ps2_vu1_core.cpp
extern uint64_t g_legendiaVu1KickHash;
extern bool g_legendiaVu1SuppressKick;
