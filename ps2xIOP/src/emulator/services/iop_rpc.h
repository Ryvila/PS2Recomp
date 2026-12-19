#pragma once

#include "ps2x/iop/iop_types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <vector>

namespace ps2x::iop
{
    class IopHost;
}

namespace ps2x::iop::detail
{
    struct IopCpuState;
    class IopKernel;
    class IopMemory;

    class IopGuestExecutor
    {
    public:
        virtual ~IopGuestExecutor() = default;

        [[nodiscard]] virtual uint32_t executeGuestFunction(uint32_t address,
                                                            uint32_t a0,
                                                            uint32_t a1,
                                                            uint32_t a2,
                                                            uint32_t a3,
                                                            uint32_t gp) = 0;
        [[nodiscard]] virtual uint32_t executeGuestFunctionWithBudget(uint32_t address,
                                                                      uint32_t a0,
                                                                      uint32_t a1,
                                                                      uint32_t a2,
                                                                      uint32_t a3,
                                                                      uint32_t gp,
                                                                      uint32_t instructionBudget)
        {
            return executeGuestFunction(address, a0, a1, a2, a3, gp);
        }
    };

    class IopRpcBridge
    {
    public:
        IopRpcBridge(IopHost &host, IopMemory &memory, IopKernel &kernel) noexcept;

        void reset();
        [[nodiscard]] bool dispatchSifManImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] bool dispatchSifCmdImport(uint16_t ordinal, IopCpuState &cpu);
        [[nodiscard]] RpcResult handleRpc(const RpcRequest &request, IopGuestExecutor &executor);
        void onSifTransfer(const SifTransfer &transfer);
        // [legendia] An EE -> IOP SIF command packet arrived at `iopAddress` (sifcmd's receive buffer).
        void onEePacket(uint32_t iopAddress);
        // [legendia] sceSifRpcLoop moved the thread's pc itself (into a server function, or kept it on the stub
        // while it sleeps): the emulator must not return to $ra. Cleared by the read.
        [[nodiscard]] bool takeJumpToGuest() noexcept;
        // [legendia] EE requests queued or running on IOP servers (the EE is waiting for their replies).
        [[nodiscard]] bool sifBusy() const noexcept { return m_outstanding > 0; }
        // [legendia] The EE sent the RESET command (sceSifResetIop): the IOP reboots once the EE's DMA call returns.
        [[nodiscard]] bool takeResetRequest() noexcept { const bool r = m_resetRequested; m_resetRequested = false; return r; }
        void removeServersInRange(uint32_t base, uint32_t size);

        [[nodiscard]] bool hasServer(uint32_t sid) const noexcept;
        // Priority of the thread that registered the server, or -1 if it was registered outside a thread.
        [[nodiscard]] int serverPriority(uint32_t sid) const noexcept;
        [[nodiscard]] size_t serverCount() const noexcept { return m_servers.size(); }
        // [legendia] Runs an IOP guest function (an RPC end function) soon, as the SIF interrupt would.
        std::function<void(uint32_t function, uint32_t gp, uint32_t argument)> scheduleGuestCallback;

        // [legendia] RPC servers of the IOP's ROM modules (cdvdfsv, FILEIO) are C++, like sifcmd itself: no IOP
        // thread runs them. A request's send data is in IOP RAM at `send` (the server's buffer, where the EE's
        // DMA put it); the handler finishes it now or later with completeNative. They are registered at every
        // IOP boot, before any game module, as the ROM modules are.
        struct NativeRequest
        {
            uint32_t token = 0, sid = 0, fno = 0, send = 0, sendSize = 0, recvSize = 0, receive = 0;
        };
        static constexpr uint32_t kNativeReplyBytes = 0xC0u; // the longest answer
        using NativeHandler = std::function<void(const NativeRequest &request)>;
        void addNativeServer(uint32_t sid, uint32_t bufferSize, NativeHandler handler);
        // Answers a native request with up to its recvSize bytes (copied to the EE's receive buffer).
        void completeNative(uint32_t token, const std::vector<uint8_t> &reply);
        // IOP -> EE data (a DMA into EE memory), queued in order before later replies and commands.
        void sendEeData(uint32_t eeAddress, std::vector<uint8_t> data);
        // [legendia] Calls from C++ services to the game's servers on the EE, through a client structure (0x28 bytes) in
        // IOP RAM. `done` runs when the answer is there; false (and no call of `done`): not possible now.
        [[nodiscard]] bool bindEeServer(uint32_t client, uint32_t sid, std::function<void(bool bound)> done);
        [[nodiscard]] bool callEeServer(uint32_t client, uint32_t fno, const std::vector<uint32_t> &arguments, uint32_t receive,
                                        uint32_t receiveSize, std::function<void()> done);
        // PS2X_IOP_TRACE=1: the pad's and the memory card's requests, their answers and the data sent to the EE, with the
        // IOP's time, to compare the services with the game's own modules.
        const uint64_t *traceClock = nullptr;

        // An IOP -> EE SIF command (header cid/opt plus payload words from offset 0x10).
        void sendEeCommand(uint32_t cid, uint32_t opt, const std::vector<uint8_t> &payload);

    private:
        struct RpcServer
        {
            uint32_t sid = 0;
            uint32_t serverData = 0;
            uint32_t function = 0;
            uint32_t gp = 0;
            uint32_t buffer = 0;
            uint32_t callback = 0;
            uint32_t callbackBuffer = 0;
            uint32_t queue = 0;
            int priority = -1;
        };

        // [legendia] sifcmd over the SIF hardware.
        struct Request
        {
            uint32_t recId = 0, pktAddr = 0, rpcId = 0, client = 0, fno = 0, sendSize = 0;
            uint32_t receive = 0, recvSize = 0, rmode = 0, server = 0;
        };
        struct Queue
        {
            int thread = 0;
            std::deque<Request> requests;
        };
        struct ActiveRequest
        {
            uint32_t queue = 0;
            bool running = false;
            Request request;
        };
        struct IopClient
        {
            int thread = 0;
            uint32_t endFunction = 0, endParam = 0, gp = 0;
            std::function<void()> done; // a C++ caller's
        };
        void sendBind(uint32_t client, uint32_t sid, uint32_t mode, IopClient waiting);
        void sendCall(uint32_t client, uint32_t fno, uint32_t mode, std::vector<uint8_t> data, uint32_t receive, uint32_t receiveSize,
                      IopClient waiting);
        struct NativeServerDef
        {
            uint32_t sid = 0, bufferSize = 0;
            NativeHandler handler;
        };
        struct NativeServer
        {
            NativeHandler handler;
            uint32_t replyArea = 0;
        };
        void registerNativeServers();
        std::vector<NativeServerDef> m_nativeDefs;
        std::unordered_map<uint32_t, NativeServer> m_nativeServers; // by sid
        std::unordered_map<uint32_t, Request> m_nativePending;      // by token
        uint32_t m_nextNativeToken = 1;
        void initSifCmd();
        uint32_t nextPacketSlot();
        void sendToEe(std::vector<uint8_t> packet, uint32_t extraSource, uint32_t extraSize, uint32_t extraDest);
        void sendToEe(std::vector<uint8_t> packet, std::vector<uint8_t> extra, uint32_t extraDest);
        [[nodiscard]] std::vector<uint8_t> copyRam(uint32_t address, uint32_t size) const;
        void replyToEe(const Request &request, uint32_t result);
        void trace(const char *what, uint32_t sid, uint32_t number, const uint8_t *data, size_t size) const;
        [[nodiscard]] const RpcServer *serverByData(uint32_t serverData) const;
        uint32_t m_recvBuffer = 0, m_packetPool = 0, m_nextSlot = 0, m_eeBuffer = 0, m_nextRpcId = 1;
        std::array<uint32_t, 32> m_sregs{};
        std::unordered_map<uint32_t, Queue> m_queues;
        std::unordered_map<int, ActiveRequest> m_active;
        std::unordered_map<uint32_t, IopClient> m_iopClients;
        int m_outstanding = 0;
        bool m_jumpToGuest = false;
        bool m_resetRequested = false;

        IopHost &m_host;
        IopMemory &m_memory;
        IopKernel &m_kernel;
        std::unordered_map<uint32_t, RpcServer> m_servers;
        // [legendia] IOP clients bound to EE-side servers (IOP -> EE RPC): client data address -> sid.
        std::unordered_map<uint32_t, uint32_t> m_eeClients;
        uint32_t m_nextDmaId = 1u;
        bool m_sifInitialized = false;
    };
}
