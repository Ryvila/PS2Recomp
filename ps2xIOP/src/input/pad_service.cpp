#include "pad_service.h"

#include "emulator/iop_emulator_const.h"
#include "ps2x/iop/host_pad.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ps2x::iop::input
{
    namespace
    {
        constexpr uint32_t kPadService = 0x80001300u;
        constexpr uint32_t kSetServices[] = {0x8000131Cu, 0x8000131Eu, 0x8000131Fu};

        enum Function : uint32_t
        {
            kOpen = 0x80001301u,
            kClose = 0x80001302u,
            kDevice = 0x80001303u,
            kStateTable = 0x80001304u,
            kSetLater = 0x80001317u,
            kSet = 0x80001319u,
            kGet = 0x8000131Au,
            kVersion = 0x80001363u,
        };
        enum Property : uint32_t
        {
            kButtonMask = 0x01020002u,
            kPadId = 0x01010002u,
            kPadState = 0x0101800Cu,
            kVibrationMode = 0x01038002u,
            kVibration = 0x0103400Bu,
        };

        // A request, and its answer: the same words with the results filled in.
        constexpr uint32_t kMessageBytes = 0x90u;
        using Message = std::array<uint32_t, kMessageBytes / 4u>;
        constexpr size_t kResult = 0x23u;
        constexpr uint32_t kGood = 1u, kNotOpen = static_cast<uint32_t>(-22), kNoPad = static_cast<uint32_t>(-23);
        constexpr uint32_t kNoDevice = static_cast<uint32_t>(-12);

        constexpr uint32_t kPadPort = 0u; // the controller is in the first port
        constexpr uint32_t kTableBytes = 0x80u, kStateBytes = 0x80u;

        // The PS2's pad program needs this many frames to find the controller.
        constexpr uint64_t kFramesToConnect = 26u;
        constexpr uint64_t kAnswerTime = 218u; // measured
        constexpr uint64_t kReadTime = 2451u; // into the frame

        Message messageOf(const detail::IopMemory &memory, const detail::IopRpcBridge::NativeRequest &request)
        {
            Message message{};
            (void)memory.readRam(request.send, message.data(), std::min<size_t>(request.sendSize, sizeof(message)));
            return message;
        }

        std::vector<uint8_t> bytesOf(const Message &message)
        {
            std::vector<uint8_t> bytes(sizeof(message));
            std::memcpy(bytes.data(), message.data(), bytes.size());
            return bytes;
        }

        // What a DualShock 2 says with everything turned on: buttons, sticks, and how hard each button is pressed.
        std::vector<uint8_t> stateOf(const HostPadState &pad, uint32_t count)
        {
            // Right, left, up, down, triangle, circle, cross, square, L1, R1, L2, R2.
            static constexpr uint16_t kPressureOrder[12] = {0x0020u, 0x0080u, 0x0010u, 0x0040u, 0x1000u, 0x2000u,
                                                            0x4000u, 0x8000u, 0x0400u, 0x0800u, 0x0100u, 0x0200u};
            constexpr size_t kButtons = 0x1Cu, kSticks = 0x1Eu, kPressures = 0x22u, kMask = 0x2Eu, kCount = 0x7Cu;
            std::vector<uint8_t> state(kStateBytes, 0u);
            state[0] = 1u;
            state[1] = 0x16u;
            state[2] = 0x12u;
            state[3] = 4u;
            state[4] = 1u;
            state[kButtons] = static_cast<uint8_t>(pad.buttons);
            state[kButtons + 1u] = static_cast<uint8_t>(pad.buttons >> 8u);
            state[kSticks] = pad.rx;
            state[kSticks + 1u] = pad.ry;
            state[kSticks + 2u] = pad.lx;
            state[kSticks + 3u] = pad.ly;
            for (size_t i = 0; i < std::size(kPressureOrder); ++i)
                state[kPressures + i] = (pad.buttons & kPressureOrder[i]) == 0u ? 0xFFu : 0u;
            std::fill_n(state.begin() + kMask, 4u, uint8_t{0xFFu});
            std::memcpy(state.data() + kCount, &count, sizeof(count));
            return state;
        }
    }

    void PadService::install()
    {
        m_context.rpc.addNativeServer(kPadService, kMessageBytes, [this](const Request &r) { request(r); });
        for (const uint32_t service : kSetServices)
            m_context.rpc.addNativeServer(service, kMessageBytes, [this](const Request &r) { set(r); });
        setPadReader([](void *self, PadReadNow &out) { return static_cast<PadService *>(self)->readNow(out); }, this);
    }

    void PadService::reset()
    {
        ++m_boot;
        m_ports = {};
        m_states = m_frame = 0u;
        m_starting = m_connected = false;
        setHostPadRumble({});
    }

    void PadService::later(uint64_t delay, std::function<void()> event)
    {
        m_context.schedule(delay, [this, boot = m_boot, event = std::move(event)]()
        {
            if (boot == m_boot)
                event();
        });
    }

    void PadService::request(const Request &request)
    {
        Message message = messageOf(m_context.memory, request);
        switch (request.fno)
        {
        case kVersion:
            message[0] = 0x310u;
            break;
        case kStateTable:
            m_states = message[1];
            message[0] = 1u;
            sendStates();
            break;
        case kOpen:
        {
            const uint32_t port = message[2];
            message[9] = port;
            if (port >= kPorts)
                break;
            m_ports[port] = {true, {message[10], message[11]}};
            if (!m_starting)
            {
                m_starting = true;
                const uint64_t now = m_context.cycles(), frame = now / kVblankPeriodCycles;
                later((frame + kFramesToConnect) * kVblankPeriodCycles + kReadTime - now, [this]() { connect(); });
            }
            else if (m_connected && port == kPadPort)
                sendStates();
            break;
        }
        case kClose:
            if (message[0] < kPorts)
                m_ports[message[0]] = {};
            message[1] = 1u;
            break;
        case kDevice:
            message[1] = m_connected && message[0] == kPadPort ? 0u : kNoDevice;
            break;
        case kGet:
        {
            const uint32_t port = message[0];
            message[kResult] = port >= kPorts || !m_ports[port].open ? kNotOpen : !m_connected || port != kPadPort ? kNoPad : kGood;
            if (message[kResult] != kGood)
                break;
            const auto answer = [&message](uint32_t value, uint32_t size)
            {
                message[2] = size;
                std::memcpy(&message[3], &value, size);
            };
            switch (message[1])
            {
            case kPadState:
                answer(1u, 1u); // ready
                break;
            case kVibrationMode:
                answer(3u, 1u); // both motors
                break;
            case kPadId:
                answer(0x79u, 4u);
                break;
            case kButtonMask:
                answer(0xFFFFFFFFu, 4u);
                break;
            default:
            {
                char text[80];
                std::snprintf(text, sizeof(text), "[pad] the game asked for an unknown property 0x%08x", message[1]);
                m_context.warn(text);
                break;
            }
            }
            break;
        }
        case kSetLater:
            message[1] = 0u;
            break;
        case kSet:
            set(request);
            return;
        default:
        {
            char text[80];
            std::snprintf(text, sizeof(text), "[pad] unknown request 0x%08x", request.fno);
            m_context.warn(text);
            break;
        }
        }
        later(kAnswerTime, [this, token = request.token, message]() { m_context.rpc.completeNative(token, bytesOf(message)); });
    }

    // What the game sets is the vibration and settings that always are on. The vibration's message: the port, the
    // property, the bytes that follow (0x28), then how many bytes say which motors (1) and how many hold their values
    // (2), the values and the motors. The values are packed bit by bit in the motors' order: one bit for the small
    // motor (on or off), eight for the large one's strength. The game times a vibration itself, by setting 0 at
    // its end; the PC's controller gets the values from the host's window loop (ps2x/iop/host_pad.h).
    void PadService::set(const Request &request)
    {
        Message message = messageOf(m_context.memory, request);
        if (message[1] == kVibration && message[0] == kPadPort && message[4] >= 2u)
        {
            const uint32_t bits = message[5] & 0x1FFu;
            setHostPadRumble({(bits & 1u) != 0u, static_cast<uint8_t>(bits >> 1u)});
            // Debug PS2X_PAD_VIB_LOG=1: each change of the vibration, with the pad state's number (one a frame).
            static const bool s_log = std::getenv("PS2X_PAD_VIB_LOG") != nullptr;
            static uint32_t s_last = 0u;
            if (s_log && bits != s_last)
                std::fprintf(stderr, "[pad vib] state %u: small %u large %u\n", m_frame, bits & 1u, bits >> 1u);
            s_last = bits;
        }
        message[kResult] = kGood;
        later(kAnswerTime, [this, token = request.token, message]() { m_context.rpc.completeNative(token, bytesOf(message)); });
    }

    void PadService::sendStates()
    {
        if (m_states == 0u)
            return;
        std::vector<uint8_t> table(kTableBytes, 0u);
        table[kPadPort * 4u] = m_connected && m_ports[kPadPort].open ? 1u : 0u;
        m_context.rpc.sendEeData(m_states, std::move(table));
    }

    void PadService::connect()
    {
        m_connected = true;
        sendStates();
        if (m_ports[kPadPort].open)
            m_context.rpc.sendEeData(m_ports[kPadPort].buffers[0], std::vector<uint8_t>(kStateBytes, 0u));
        later(kVblankPeriodCycles, [this]() { everyFrame(); });
    }

    bool PadService::readNow(PadReadNow &out)
    {
        const Port &port = m_ports[kPadPort];
        if (!padReadsByGame() || !m_connected || !port.open)
            return false;
        const HostPadState pad = hostPadState();
        ++m_frame;
        m_readState = stateOf(pad, m_frame);
        out.eeAddress = port.buffers[m_frame % 2u];
        out.bytes = m_readState.data();
        out.size = static_cast<uint32_t>(m_readState.size());
        return true;
    }

    void PadService::everyFrame()
    {
        // One look at the player's input per frame: recordings count on it.
        // (Not when the game's own read looks at the input: readNow.)
        if (padReadsByGame())
        {
            later(kVblankPeriodCycles, [this]() { everyFrame(); });
            return;
        }
        const HostPadState pad = hostPadState();
        if (const Port &port = m_ports[kPadPort]; port.open)
        {
            // The game reads the buffer with the higher count, never the one being written.
            ++m_frame;
            m_context.rpc.sendEeData(port.buffers[m_frame % 2u], stateOf(pad, m_frame));
        }
        later(kVblankPeriodCycles, [this]() { everyFrame(); });
    }
}
