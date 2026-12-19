#pragma once

#include "service_context.h"
#include "ps2x/iop/host_pad.h"

#include <array>
#include <cstdint>
#include <vector>

namespace ps2x::iop::input
{
    // The controller, as a C++ service in place of the game's pad modules (SIO2D, DBCMAN, DS2U_D): the player's input goes
    // to the game's memory once per frame, and the game's questions about the controller are answered.
    class PadService
    {
    public:
        explicit PadService(ServiceContext &context) : m_context(context) {}

        void install(); // once: registers the RPC services
        // The game is about to read port 0's state (host_pad.h padReadsByGame): the player's input as it is now.
        bool readNow(PadReadNow &out);
        void reset();   // the console was restarted

    private:
        using Request = detail::IopRpcBridge::NativeRequest;
        static constexpr uint32_t kPorts = 2u;

        // A port the game reads: where its two buffers are.
        struct Port
        {
            bool open = false;
            std::array<uint32_t, 2> buffers{};
        };

        void request(const Request &request);
        void set(const Request &request);
        void connect();
        void sendStates();
        void everyFrame();
        void later(uint64_t delay, std::function<void()> event);

        ServiceContext &m_context;
        std::array<Port, kPorts> m_ports;
        uint32_t m_states = 0;      // the game's table of which ports have a controller
        uint32_t m_frame = 0;       // states sent so far
        std::vector<uint8_t> m_readState; // readNow's
        uint32_t m_boot = 0;        // events of an earlier boot are void
        bool m_starting = false, m_connected = false;
    };
}
