#pragma once

#include "emulator/core/iop_memory.h"
#include "emulator/services/iop_rpc.h"
#include "ps2x/iop/iop_host.h"

#include <cstdint>
#include <functional>
#include <string>

namespace ps2x::iop
{
    // What the C++ services (sound, controller, memory card) use of the rest of the IOP.
    struct ServiceContext
    {
        detail::IopMemory &memory;
        detail::IopRpcBridge &rpc;
        IopHost &host;
        std::function<void(uint64_t delayCycles, std::function<void()> event)> schedule;
        std::function<uint64_t()> cycles;
        std::function<void(const std::string &message)> warn;
    };
}
