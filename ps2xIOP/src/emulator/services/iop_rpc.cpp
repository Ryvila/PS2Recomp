#include <string>
#include <cstdio>
#include <iostream>
#include <cstdlib>
#include "iop_rpc.h"

#include "../core/iop_cpu.h"
#include "../iop_emulator_const.h"
#include "../core/iop_kernel.h"
#include "../core/iop_memory.h"
#include "ps2x/iop/iop_host.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>

namespace ps2x::iop::detail
{
    IopRpcBridge::IopRpcBridge(IopHost &host, IopMemory &memory, IopKernel &kernel) noexcept
        : m_host(host), m_memory(memory), m_kernel(kernel)
    {
    }

    void IopRpcBridge::reset()
    {
        m_servers.clear();
        m_nativeServers.clear();
        m_nativePending.clear();
        m_eeClients.clear();
        m_nextDmaId = 1u;
        // [legendia] On hardware the IOP kernel initialises SIF at boot, before any game module starts;
        // dbcman checks sceSifCheckInit and takes a different path ("yet sif hasn't been init") otherwise.
        m_sifInitialized = true;
        initSifCmd();
    }

    bool IopRpcBridge::dispatchSifManImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        switch (ordinal)
        {
        case 4: // sceSifDma2Init
        case 5: // sceSifInit
            m_sifInitialized = true;
            setV0(0u);
            return true;
        case 7: // sceSifSetDma
        {
            constexpr uint32_t kDescriptorSize = 16u;
            constexpr uint32_t kMaxDescriptors = 32u;
            const uint32_t descriptorAddress = cpu.gpr[4];
            const uint32_t descriptorCount = cpu.gpr[5];
            if (descriptorAddress == 0u || descriptorCount == 0u || descriptorCount > kMaxDescriptors)
            {
                setV0(0u);
                return true;
            }

            struct PendingTransfer
            {
                uint32_t source = 0u;
                uint32_t destination = 0u;
                uint32_t size = 0u;
            };

            std::array<uint32_t, kMaxDescriptors * 4u> descriptorWords{};
            const size_t descriptorBytes = static_cast<size_t>(descriptorCount) * kDescriptorSize;
            if (!m_memory.readRam(descriptorAddress, descriptorWords.data(), descriptorBytes))
            {
                setV0(0u);
                return true;
            }

            std::array<PendingTransfer, kMaxDescriptors> pending{};
            uint32_t pendingCount = 0u;
            uint32_t largestTransfer = 0u;
            for (uint32_t i = 0u; i < descriptorCount; ++i)
            {
                const uint32_t source = descriptorWords[i * 4u + 0u];
                const uint32_t destination = descriptorWords[i * 4u + 1u];
                const int32_t signedSize = static_cast<int32_t>(descriptorWords[i * 4u + 2u]);
                if (signedSize <= 0)
                    continue;

                const uint32_t size = static_cast<uint32_t>(signedSize);
                if (!m_memory.ownsRamRange(source, size))
                {
                    setV0(0u);
                    return true;
                }
                pending[pendingCount++] = {source, destination, size};
                {
                    static int s_dmaLog = 0; // [legendia] debug
                    static const bool s_padLog = std::getenv("PS2X_PAD_LOG") != nullptr;
                    if (s_padLog && s_dmaLog++ < 60)
                        std::cerr << "[iop-sifdma] src=0x" << std::hex << source << " dst=0x" << destination << " size=0x" << size << std::dec << std::endl;
                }
                largestTransfer = std::max(largestTransfer, size);
            }

            // IOP-side sceSifSetDma sends IOP RAM to the EE. Validate all EE
            // destinations before committing any write so a bad chain cannot
            // partially update guest memory, but maybe we could skip this check if we trust the EE-side SIF driver to validate the chain ?!
            // TODO check later
            // [legendia] A range check only: the destinations' contents were read into a scratch buffer and discarded.
            (void)largestTransfer;
            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                if (!m_host.guestRangeValid(transfer.destination, transfer.size))
                {
                    setV0(0u);
                    return true;
                }
            }

            // [legendia] SIF0: the entries reach the EE in order with sifcmd's command packets (IopHost::sif0Send),
            // while the EE's channel 5 is armed.
            std::vector<SifChunk> chunks;
            for (uint32_t i = 0u; i < pendingCount; ++i)
            {
                const PendingTransfer &transfer = pending[i];
                SifChunk chunk;
                chunk.eeAddress = transfer.destination;
                chunk.data.resize(transfer.size);
                if (!m_memory.readRam(transfer.source, chunk.data.data(), transfer.size))
                {
                    setV0(0u);
                    return true;
                }
                trace("data", 0u, chunk.eeAddress, chunk.data.data(), chunk.data.size());
                chunks.push_back(std::move(chunk));
            }
            m_host.sif0Send(std::move(chunks));

            const uint32_t dmaId = m_nextDmaId++;
            if (m_nextDmaId == 0u || m_nextDmaId > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            {
                m_nextDmaId = 1u;
            }
            setV0(dmaId);
            return true;
        }
        case 8: // sceSifDmaStat
            setV0(0xFFFFFFFFu);
            return true;
        case 29: // sceSifCheckInit
            setV0(m_sifInitialized ? 1u : 0u);
            return true;
        default:
            setV0(0u);
            return true;
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // [legendia] sifcmd/sifrpc as the IOP ROM module does it, over the SIF hardware (IopHost::sif0Send, sifGetReg/
    // sifSetReg, and EE -> IOP packets arriving through onSifTransfer with INT_O). Packet layouts follow the game's
    // EE libsif (runs/sif_protocol.md): header {psize | dsize << 8, dest, cid, opt}, then
    //   BIND  {rec_id, pkt_addr, rpc_id, client, sid}                                                   (0x24)
    //   CALL  {rec_id, pkt_addr, rpc_id, client, rpc_number, send_size, receive, recv_size, rmode, server} (0x38)
    //   END   {rec_id, pkt_addr, rpc_id, client, cid, server, buff, cbuff}                               (0x30)
    //   OTHER {rec_id, pkt_addr, rpc_id, receive, src, dest, size}                                       (0x2c)
    // Servers run in their module's own thread (sceSifRpcLoop); IOP clients sleep until the EE's END arrives.
    // ---------------------------------------------------------------------------------------------------------------
    namespace
    {
        constexpr uint32_t kCmdChangeSaddr = 0x80000000u;
        constexpr uint32_t kCmdSetSreg = 0x80000001u;
        constexpr uint32_t kCmdInitCmd = 0x80000002u;
        constexpr uint32_t kCmdRpcEnd = 0x80000008u;
        constexpr uint32_t kCmdRpcBind = 0x80000009u;
        constexpr uint32_t kCmdRpcCall = 0x8000000Au;
        constexpr uint32_t kCmdRpcOtherData = 0x8000000Cu;
        constexpr uint32_t kSifStatSifInit = 0x10000u;
        constexpr uint32_t kSifStatCmdInit = 0x20000u;
        constexpr uint32_t kSifStatBootEnd = 0x40000u;
        constexpr uint32_t kRecvBufferSize = 0x80u;
        constexpr uint32_t kPacketSlots = 32u;
        constexpr uint32_t kPacketSlotSize = 0x40u;

        void put32(std::vector<uint8_t> &packet, size_t offset, uint32_t value)
        {
            std::memcpy(packet.data() + offset, &value, sizeof(value));
        }

        std::vector<uint8_t> makePacket(uint32_t size, uint32_t cid, uint32_t extraSize, uint32_t extraDest)
        {
            std::vector<uint8_t> packet(size, 0u);
            put32(packet, 0x0u, (size & 0xFFu) | (extraSize << 8u));
            put32(packet, 0x4u, extraDest);
            put32(packet, 0x8u, cid);
            return packet;
        }
    }

    void IopRpcBridge::initSifCmd()
    {
        // The ROM sifcmd's receive buffer and its packet slots live in IOP RAM like the module's own data.
        m_recvBuffer = IopMemory::physicalAddress(m_memory.allocate(kRecvBufferSize, 64u));
        m_packetPool = IopMemory::physicalAddress(m_memory.allocate(kPacketSlots * kPacketSlotSize, 64u));
        m_nextSlot = 0u;
        m_eeBuffer = 0u;
        m_sregs.fill(0u);
        m_nextRpcId = 1u;
        m_queues.clear();
        m_active.clear();
        m_iopClients.clear();
        m_outstanding = 0;
        m_jumpToGuest = false;
        m_host.sifSetReg(2u, m_recvBuffer);
        m_host.sifSetReg(4u, kSifStatSifInit | kSifStatCmdInit | kSifStatBootEnd);
        registerNativeServers();
    }

    void IopRpcBridge::trace(const char *what, uint32_t sid, uint32_t number, const uint8_t *data, size_t size) const
    {
        static const bool s_on = std::getenv("PS2X_IOP_TRACE") != nullptr;
        if (!s_on || traceClock == nullptr || (sid != 0u && sid != 0x80000400u && (sid & 0xFFFFFF00u) != 0x80001300u))
            return;
        std::string line;
        char text[64];
        for (size_t i = 0; i + 4u <= std::min<size_t>(size, 0x200u); i += 4u)
        {
            uint32_t value = 0u;
            std::memcpy(&value, data + i, sizeof(value));
            std::snprintf(text, sizeof(text), " %x", value);
            line += text;
        }
        std::fprintf(stderr, "[io] %llu %s %x %x size=%zx:%s\n", static_cast<unsigned long long>(*traceClock), what, sid, number, size, line.c_str());
    }

    void IopRpcBridge::addNativeServer(uint32_t sid, uint32_t bufferSize, NativeHandler handler)
    {
        m_nativeDefs.push_back({sid, bufferSize, std::move(handler)});
        registerNativeServers();
    }

    void IopRpcBridge::registerNativeServers()
    {
        if (m_recvBuffer == 0u)
            return; // before the first boot
        for (const NativeServerDef &def : m_nativeDefs)
        {
            if (m_nativeServers.count(def.sid) != 0u)
                continue;
            // The ROM module's server data, receive buffer and reply area live in IOP RAM like its other data.
            RpcServer server;
            server.sid = def.sid;
            server.serverData = IopMemory::physicalAddress(m_memory.allocate(0x44u, 16u));
            server.buffer = IopMemory::physicalAddress(m_memory.allocate(std::max<uint32_t>(def.bufferSize, 16u), 64u));
            m_servers[def.sid] = server;
            NativeServer native;
            native.handler = def.handler;
            native.replyArea = IopMemory::physicalAddress(m_memory.allocate(kNativeReplyBytes, 64u));
            m_nativeServers[def.sid] = std::move(native);
        }
    }

    void IopRpcBridge::completeNative(uint32_t token, const std::vector<uint8_t> &reply)
    {
        const auto it = m_nativePending.find(token);
        if (it == m_nativePending.end())
            return;
        const Request request = it->second;
        m_nativePending.erase(it);
        const RpcServer *server = serverByData(request.server);
        const auto native = server ? m_nativeServers.find(server->sid) : m_nativeServers.end();
        uint32_t result = 0u;
        if (native != m_nativeServers.end() && !reply.empty())
        {
            const size_t size = std::min<size_t>({reply.size(), static_cast<size_t>(request.recvSize), size_t{kNativeReplyBytes}});
            (void)m_memory.writeRam(native->second.replyArea, reply.data(), size);
            result = native->second.replyArea;
        }
        replyToEe(request, result);
    }

    void IopRpcBridge::sendEeData(uint32_t eeAddress, std::vector<uint8_t> data)
    {
        if (data.empty())
            return;
        SifChunk chunk;
        chunk.eeAddress = eeAddress;
        chunk.data = std::move(data);
        trace("data", 0u, eeAddress, chunk.data.data(), chunk.data.size());
        m_host.sif0Send({std::move(chunk)});
    }

    void IopRpcBridge::sendEeCommand(uint32_t cid, uint32_t opt, const std::vector<uint8_t> &payload)
    {
        std::vector<uint8_t> packet = makePacket(static_cast<uint32_t>(0x10u + payload.size()), cid, 0u, 0u);
        put32(packet, 0xCu, opt);
        std::copy(payload.begin(), payload.end(), packet.begin() + 0x10);
        sendToEe(std::move(packet), 0u, 0u, 0u);
    }

    uint32_t IopRpcBridge::nextPacketSlot()
    {
        const uint32_t slot = m_packetPool + (m_nextSlot % kPacketSlots) * kPacketSlotSize;
        ++m_nextSlot;
        return slot;
    }

    std::vector<uint8_t> IopRpcBridge::copyRam(uint32_t address, uint32_t size) const
    {
        const uint32_t physical = IopMemory::physicalAddress(address);
        if (physical >= IopMemory::RamSize)
            return {};
        const uint8_t *const from = m_memory.ram().data() + physical;
        return {from, from + std::min<uint32_t>(size, IopMemory::RamSize - physical)};
    }

    void IopRpcBridge::sendToEe(std::vector<uint8_t> packet, uint32_t extraSource, uint32_t extraSize, uint32_t extraDest)
    {
        sendToEe(std::move(packet), extraSize != 0u && extraDest != 0u ? copyRam(extraSource, extraSize) : std::vector<uint8_t>{},
                 extraSize != 0u ? extraDest : 0u);
    }

    void IopRpcBridge::sendToEe(std::vector<uint8_t> packet, std::vector<uint8_t> extra, uint32_t extraDest)
    {
        std::vector<SifChunk> chunks;
        if (extraDest != 0u)
        {
            SifChunk data;
            data.eeAddress = extraDest;
            data.data = std::move(extra);
            chunks.push_back(std::move(data));
        }
        SifChunk command;
        command.eeAddress = m_eeBuffer;
        command.data = std::move(packet);
        command.interrupt = true;
        chunks.push_back(std::move(command));
        m_host.sif0Send(std::move(chunks));
    }

    void IopRpcBridge::sendBind(uint32_t client, uint32_t sid, uint32_t mode, IopClient waiting)
    {
        const uint32_t slot = nextPacketSlot();
        const uint32_t rpcId = m_nextRpcId++;
        m_memory.write32(client + 0x00u, slot);
        m_memory.write32(client + 0x04u, rpcId);
        m_memory.write32(client + 0x0Cu, mode);
        m_memory.write32(client + 0x10u, sid);
        m_memory.write32(client + 0x24u, 0u);
        std::vector<uint8_t> packet = makePacket(0x24u, kCmdRpcBind, 0u, 0u);
        put32(packet, 0x10u, ((m_nextSlot - 1u) % kPacketSlots) << 16u | 5u);
        put32(packet, 0x14u, slot);
        put32(packet, 0x18u, rpcId);
        put32(packet, 0x1Cu, client);
        put32(packet, 0x20u, sid);
        m_iopClients[client] = std::move(waiting);
        sendToEe(std::move(packet), 0u, 0u, 0u);
    }

    void IopRpcBridge::sendCall(uint32_t client, uint32_t fno, uint32_t mode, std::vector<uint8_t> data, uint32_t receive, uint32_t receiveSize,
                                IopClient waiting)
    {
        const uint32_t server = m_memory.read32(client + 0x24u), eeBuffer = m_memory.read32(client + 0x14u);
        const uint32_t sendSize = static_cast<uint32_t>(data.size());
        const uint32_t slot = nextPacketSlot();
        const uint32_t rpcId = m_nextRpcId++;
        m_memory.write32(client + 0x00u, slot);
        m_memory.write32(client + 0x04u, rpcId);
        m_memory.write32(client + 0x0Cu, mode);
        m_memory.write32(client + 0x10u, fno);
        m_memory.write32(client + 0x1Cu, waiting.endFunction);
        m_memory.write32(client + 0x20u, waiting.endParam);
        std::vector<uint8_t> packet = makePacket(0x38u, kCmdRpcCall, sendSize, eeBuffer);
        put32(packet, 0x10u, ((m_nextSlot - 1u) % kPacketSlots) << 16u | 5u);
        put32(packet, 0x14u, slot);
        put32(packet, 0x18u, rpcId);
        put32(packet, 0x1Cu, client);
        put32(packet, 0x20u, fno);
        put32(packet, 0x24u, sendSize);
        put32(packet, 0x28u, receive);
        put32(packet, 0x2Cu, receiveSize);
        put32(packet, 0x30u, (mode & 1u) == 0u || waiting.endFunction != 0u ? 1u : 0u);
        put32(packet, 0x34u, server);
        m_iopClients[client] = std::move(waiting);
        sendToEe(std::move(packet), std::move(data), sendSize != 0u ? eeBuffer : 0u);
    }

    bool IopRpcBridge::bindEeServer(uint32_t client, uint32_t sid, std::function<void(bool)> done)
    {
        if (m_eeBuffer == 0u)
            return false;
        IopClient waiting;
        waiting.done = [this, client, done = std::move(done)]() { done(m_memory.read32(client + 0x24u) != 0u); };
        sendBind(client, sid, 0u, std::move(waiting));
        return true;
    }

    bool IopRpcBridge::callEeServer(uint32_t client, uint32_t fno, const std::vector<uint32_t> &arguments, uint32_t receive,
                                    uint32_t receiveSize, std::function<void()> done)
    {
        if (m_eeBuffer == 0u || client == 0u || m_memory.read32(client + 0x24u) == 0u)
            return false;
        std::vector<uint8_t> data(arguments.size() * 4u);
        for (size_t i = 0; i < arguments.size(); ++i)
            put32(data, i * 4u, arguments[i]);
        IopClient waiting;
        waiting.done = std::move(done);
        sendCall(client, fno, 0u, std::move(data), receive, receiveSize, std::move(waiting));
        return true;
    }

    void IopRpcBridge::onEePacket(uint32_t iopAddress)
    {
        const uint32_t base = IopMemory::physicalAddress(iopAddress);
        if (base + 0x10u > IopMemory::RamSize)
            return;
        const auto word = [&](uint32_t offset) { return m_memory.read32(base + offset); };
        const uint32_t cid = word(0x8u);
        static const bool s_log = std::getenv("PS2X_SIF_LOG") != nullptr;
        if (s_log)
            std::cerr << "[sif ee->iop] cid=0x" << std::hex << cid << " w4=0x" << word(0x10u) << " w5=0x" << word(0x14u)
                      << " w6=0x" << word(0x18u) << " w7=0x" << word(0x1Cu) << " w8=0x" << word(0x20u) << std::dec << std::endl;
        switch (cid)
        {
        case kCmdChangeSaddr:
            m_eeBuffer = word(0x10u);
            break;
        case kCmdSetSreg:
            m_sregs[word(0x10u) & 31u] = word(0x14u);
            break;
        case kCmdInitCmd:
            m_eeBuffer = word(0x10u);
            if (word(0xCu) == 1u)
            {
                // sceSifInitRpc on the EE: the IOP's RPC layer answers by setting software register 0.
                std::vector<uint8_t> packet = makePacket(0x18u, kCmdSetSreg, 0u, 0u);
                put32(packet, 0x10u, 0u);
                put32(packet, 0x14u, 1u);
                sendToEe(std::move(packet), 0u, 0u, 0u);
            }
            break;
        case 0x80000003u: // RESET (sceSifResetIop; the packet carries the IOP image's path)
            m_resetRequested = true;
            break;
        case kCmdRpcBind:
        {
            // An EE client binds an IOP server: answer with the server's data and buffers (or 0: not registered).
            const uint32_t sid = word(0x20u);
            const auto server = m_servers.find(sid);
            std::vector<uint8_t> packet = makePacket(0x30u, kCmdRpcEnd, 0u, 0u);
            put32(packet, 0x10u, word(0x10u));
            put32(packet, 0x14u, word(0x14u));
            put32(packet, 0x18u, word(0x18u));
            put32(packet, 0x1Cu, word(0x1Cu));
            put32(packet, 0x20u, kCmdRpcBind);
            if (server != m_servers.end())
            {
                put32(packet, 0x24u, server->second.serverData);
                put32(packet, 0x28u, server->second.buffer);
                put32(packet, 0x2Cu, server->second.callbackBuffer);
            }
            sendToEe(std::move(packet), 0u, 0u, 0u);
            break;
        }
        case kCmdRpcCall:
        {
            // An EE client calls an IOP server: its send data is already in the server's buffer (the packet's
            // extra data). Queue the request and wake the server's thread (sceSifRpcLoop).
            Request request;
            request.recId = word(0x10u);
            request.pktAddr = word(0x14u);
            request.rpcId = word(0x18u);
            request.client = word(0x1Cu);
            request.fno = word(0x20u);
            request.sendSize = word(0x24u);
            request.receive = word(0x28u);
            request.recvSize = word(0x2Cu);
            request.rmode = word(0x30u);
            request.server = word(0x34u);
            const RpcServer *server = serverByData(request.server);
            if (server == nullptr)
            {
                if (s_log)
                    std::cerr << "[sif] call to unknown IOP server data 0x" << std::hex << request.server << std::dec << std::endl;
                break;
            }
            trace("call", server->sid, request.fno, m_memory.ram().data() + IopMemory::physicalAddress(server->buffer), request.sendSize);
            if (const auto native = m_nativeServers.find(server->sid); native != m_nativeServers.end())
            {
                // A ROM module's server: the C++ service takes the request (its send data is in the buffer).
                NativeRequest call;
                call.token = m_nextNativeToken++;
                call.sid = server->sid;
                call.fno = request.fno;
                call.send = server->buffer;
                call.sendSize = request.sendSize;
                call.recvSize = request.recvSize;
                call.receive = request.receive;
                m_nativePending[call.token] = request;
                ++m_outstanding;
                if (s_log)
                    std::cerr << "[sif] native sid=0x" << std::hex << server->sid << " fno=0x" << request.fno << std::dec
                              << " token=" << call.token << std::endl;
                const NativeHandler handler = native->second.handler;
                handler(call);
                break;
            }
            Queue &queue = m_queues[server->queue];
            if (s_log)
                std::cerr << "[sif] queue sid=0x" << std::hex << server->sid << " qd=0x" << server->queue << std::dec << " thread=" << queue.thread
                          << " pending=" << queue.requests.size() << std::endl;
            queue.requests.push_back(request);
            ++m_outstanding;
            if (queue.thread != 0)
                m_kernel.wakeThread(queue.thread);
            break;
        }
        case kCmdRpcEnd:
        {
            // The EE answered an IOP client: a bind gives the EE server and its buffers; a call's or a
            // get-other-data's data is already in place. Run the end function and wake a waiting thread.
            const uint32_t client = word(0x1Cu);
            const uint32_t replyTo = word(0x20u);
            const auto it = m_iopClients.find(client);
            if (replyTo == kCmdRpcBind && client != 0u)
            {
                m_memory.write32(client + 0x24u, word(0x24u));
                m_memory.write32(client + 0x14u, word(0x28u));
                m_memory.write32(client + 0x18u, word(0x2Cu));
            }
            if (it != m_iopClients.end())
            {
                const IopClient waiting = it->second;
                m_iopClients.erase(it);
                if (replyTo == kCmdRpcCall && waiting.endFunction != 0u && scheduleGuestCallback)
                    scheduleGuestCallback(waiting.endFunction, waiting.gp, waiting.endParam);
                if (s_log)
                    std::cerr << "[sif] end -> wake iop thread " << waiting.thread << " endfn=0x" << std::hex << waiting.endFunction << std::dec << std::endl;
                if (waiting.thread != 0)
                    m_kernel.wakeThread(waiting.thread);
                if (waiting.done)
                    waiting.done();
            }
            else if (s_log)
                std::cerr << "[sif] end for unknown iop client 0x" << std::hex << client << std::dec << std::endl;
            break;
        }
        default:
            if (s_log)
                std::cerr << "[sif] unhandled EE command 0x" << std::hex << cid << std::dec << std::endl;
            break;
        }
    }

    const IopRpcBridge::RpcServer *IopRpcBridge::serverByData(uint32_t serverData) const
    {
        for (const auto &[sid, server] : m_servers)
            if (server.serverData == serverData)
                return &server;
        return nullptr;
    }

    void IopRpcBridge::replyToEe(const Request &request, uint32_t result)
    {
        --m_outstanding;
        const uint32_t replySize = result != 0u ? request.recvSize : 0u;
        if (const RpcServer *const server = serverByData(request.server))
            trace("reply", server->sid, request.fno, m_memory.ram().data() + IopMemory::physicalAddress(result), replySize);
        if (request.rmode != 0u)
        {
            std::vector<uint8_t> packet = makePacket(0x30u, kCmdRpcEnd, replySize, request.receive);
            put32(packet, 0x10u, request.recId);
            put32(packet, 0x14u, request.pktAddr);
            put32(packet, 0x18u, request.rpcId);
            put32(packet, 0x1Cu, request.client);
            put32(packet, 0x20u, kCmdRpcCall);
            put32(packet, 0x24u, request.server);
            sendToEe(std::move(packet), result, replySize, request.receive);
            return;
        }
        // No reply command (rmode 0): the result data, then the client's packet with rec_id and rpc_id cleared,
        // which is what the EE's sceSifCheckStatRpc looks at. No interrupt.
        std::vector<SifChunk> chunks;
        if (replySize != 0u && request.receive != 0u)
        {
            SifChunk extra;
            extra.eeAddress = request.receive;
            const uint32_t physical = IopMemory::physicalAddress(result);
            if (physical < IopMemory::RamSize)
            {
                const uint32_t size = std::min<uint32_t>(replySize, IopMemory::RamSize - physical);
                extra.data.assign(m_memory.ram().data() + physical, m_memory.ram().data() + physical + size);
            }
            chunks.push_back(std::move(extra));
        }
        SifChunk cleared;
        cleared.eeAddress = request.pktAddr;
        cleared.data = makePacket(0x30u, kCmdRpcEnd, 0u, 0u);
        put32(cleared.data, 0x1Cu, request.client);
        put32(cleared.data, 0x20u, kCmdRpcCall);
        put32(cleared.data, 0x24u, request.server);
        chunks.push_back(std::move(cleared));
        m_host.sif0Send(std::move(chunks));
    }

    bool IopRpcBridge::takeJumpToGuest() noexcept
    {
        const bool jump = m_jumpToGuest;
        m_jumpToGuest = false;
        return jump;
    }

    bool IopRpcBridge::dispatchSifCmdImport(uint16_t ordinal, IopCpuState &cpu)
    {
        const auto setV0 = [&](uint32_t value)
        {
            cpu.gpr[2] = value;
        };
        static const bool s_log = std::getenv("PS2X_SIF_LOG") != nullptr;
        switch (ordinal)
        {
        case 4: // sceSifInitCmd
        case 5:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 14: // sceSifInitRpc
            setV0(0);
            return true;
        case 15: // sceSifBindRpc(client, sid, mode)
        {
            const uint32_t client = cpu.gpr[4];
            const uint32_t sid = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            if (client == 0u || m_eeBuffer == 0u)
            {
                setV0(static_cast<uint32_t>(-1));
                return true;
            }
            IopClient waiting;
            waiting.thread = (mode & 1u) == 0u ? m_kernel.currentThreadId() : 0;
            if (s_log)
                std::cerr << "[sif iop->ee] bind client=0x" << std::hex << client << " sid=0x" << sid << std::dec
                          << " thread=" << waiting.thread << std::endl;
            sendBind(client, sid, mode, waiting);
            setV0(0);
            if (waiting.thread != 0)
                m_kernel.sleepCurrent(cpu);
            return true;
        }
        case 16: // sceSifCallRpc(client, fno, mode, send, ssize, recv, rsize, endfunc, endparam)
        {
            const uint32_t client = cpu.gpr[4];
            const uint32_t fno = cpu.gpr[5];
            const uint32_t mode = cpu.gpr[6];
            const uint32_t send = cpu.gpr[7];
            const uint32_t sp = cpu.gpr[29];
            const uint32_t sendSize = m_memory.read32(sp + 0x10u);
            const uint32_t receive = m_memory.read32(sp + 0x14u);
            const uint32_t receiveSize = m_memory.read32(sp + 0x18u);
            const uint32_t endFunction = m_memory.read32(sp + 0x1Cu);
            const uint32_t endParam = m_memory.read32(sp + 0x20u);
            const uint32_t server = client != 0u ? m_memory.read32(client + 0x24u) : 0u;
            if (client == 0u || server == 0u || m_eeBuffer == 0u)
            {
                setV0(static_cast<uint32_t>(-1));
                return true;
            }
            const bool wait = (mode & 1u) == 0u;
            IopClient waiting;
            waiting.thread = wait ? m_kernel.currentThreadId() : 0;
            waiting.endFunction = endFunction;
            waiting.endParam = endParam;
            waiting.gp = cpu.gpr[28];
            if (s_log)
                std::cerr << "[sif iop->ee] call client=0x" << std::hex << client << " fno=0x" << fno << " ssize=0x" << sendSize
                          << " rsize=0x" << receiveSize << std::dec << " thread=" << waiting.thread << std::endl;
            sendCall(client, fno, mode, copyRam(send, sendSize), receive, receiveSize, waiting);
            setV0(0);
            if (waiting.thread != 0)
                m_kernel.sleepCurrent(cpu);
            return true;
        }
        case 17: // sceSifRegisterRpc(sd, sid, func, buff, cfunc, cbuff, qd)
        {
            RpcServer server;
            server.serverData = cpu.gpr[4];
            server.sid = cpu.gpr[5];
            server.function = cpu.gpr[6];
            server.gp = cpu.gpr[28];
            server.buffer = cpu.gpr[7];
            const uint32_t stackPointer = cpu.gpr[29];
            server.callback = m_memory.read32(stackPointer + 16u);
            server.callbackBuffer = m_memory.read32(stackPointer + 20u);
            server.queue = m_memory.read32(stackPointer + 24u);
            server.priority = m_kernel.currentPriority();
            m_servers[server.sid] = server;
            if (s_log)
                std::cerr << "[sif] iop register sid=0x" << std::hex << server.sid << " fn=0x" << server.function
                          << " queue=0x" << server.queue << std::dec << std::endl;
            if (server.serverData != 0u)
            {
                m_memory.write32(server.serverData + 0x00u, server.sid);
                m_memory.write32(server.serverData + 0x04u, server.function);
                m_memory.write32(server.serverData + 0x08u, server.buffer);
            }
            setV0(server.serverData);
            return true;
        }
        case 18:
            setV0(0);
            return true;
        case 19: // sceSifSetRpcQueue(qd, thread)
            m_queues[cpu.gpr[4]].thread = static_cast<int>(cpu.gpr[5]);
            setV0(cpu.gpr[4]);
            return true;
        case 20:
        case 21:
            setV0(0);
            return true;
        case 22: // sceSifRpcLoop(qd)
        {
            // Runs in the server's own thread: answer the request whose function just returned (it returns to
            // this import stub, $v0 = its result), then start the next one or sleep until a request arrives.
            const int thread = m_kernel.currentThreadId();
            auto active = m_active.find(thread);
            uint32_t qd = cpu.gpr[4];
            if (active != m_active.end())
            {
                qd = active->second.queue;
                if (active->second.running)
                {
                    if (s_log)
                        std::cerr << "[sif] rpcloop reply thread=" << thread << " fno=0x" << std::hex << active->second.request.fno
                                  << " result=0x" << cpu.gpr[2] << std::dec << std::endl;
                    active->second.running = false;
                    replyToEe(active->second.request, cpu.gpr[2]);
                }
            }
            Queue &queue = m_queues[qd];
            if (queue.thread == 0)
                queue.thread = thread;
            ActiveRequest &state = m_active[thread];
            state.queue = qd;
            if (!queue.requests.empty())
            {
                state.request = queue.requests.front();
                queue.requests.pop_front();
                const RpcServer *server = serverByData(state.request.server);
                if (server != nullptr && server->function != 0u)
                {
                    if (s_log)
                        std::cerr << "[sif] rpcloop start thread=" << thread << " sid=0x" << std::hex << server->sid << " fno=0x"
                                  << state.request.fno << std::dec << std::endl;
                    state.running = true;
                    cpu.gpr[4] = state.request.fno;
                    cpu.gpr[5] = server->buffer;
                    cpu.gpr[6] = state.request.sendSize;
                    cpu.gpr[28] = server->gp;
                    cpu.gpr[31] = cpu.pc; // back to this stub when the function returns
                    cpu.pc = server->function;
                    cpu.branchPending = false;
                    m_jumpToGuest = true;
                    return true;
                }
                replyToEe(state.request, 0u);
            }
            // Nothing to do: sleep; the thread runs this stub again when woken (pc stays here).
            m_kernel.sleepCurrent(cpu);
            m_jumpToGuest = true;
            return true;
        }
        case 23: // sceSifGetOtherData(rd, src, dest, size, mode)
        {
            const uint32_t rd = cpu.gpr[4];
            const uint32_t source = cpu.gpr[5];
            const uint32_t destination = cpu.gpr[6];
            const uint32_t size = cpu.gpr[7];
            const uint32_t mode = m_memory.read32(cpu.gpr[29] + 0x10u);
            if (rd == 0u || m_eeBuffer == 0u)
            {
                setV0(static_cast<uint32_t>(-1));
                return true;
            }
            const uint32_t slot = nextPacketSlot();
            const uint32_t rpcId = m_nextRpcId++;
            m_memory.write32(rd + 0x00u, slot);
            m_memory.write32(rd + 0x04u, rpcId);
            m_memory.write32(rd + 0x0Cu, mode);
            std::vector<uint8_t> packet = makePacket(0x2Cu, kCmdRpcOtherData, 0u, 0u);
            put32(packet, 0x10u, ((m_nextSlot - 1u) % kPacketSlots) << 16u | 5u);
            put32(packet, 0x14u, slot);
            put32(packet, 0x18u, rpcId);
            put32(packet, 0x1Cu, rd);
            put32(packet, 0x20u, source);
            put32(packet, 0x24u, destination);
            put32(packet, 0x28u, size);
            IopClient waiting;
            waiting.thread = (mode & 1u) == 0u ? m_kernel.currentThreadId() : 0;
            m_iopClients[rd] = waiting;
            sendToEe(std::move(packet), 0u, 0u, 0u);
            setV0(0);
            if (waiting.thread != 0)
                m_kernel.sleepCurrent(cpu);
            return true;
        }
        case 24: // sceSifRemoveRpc(sd, qd)
        {
            const uint32_t serverData = cpu.gpr[4];
            for (auto server = m_servers.begin(); server != m_servers.end(); ++server)
            {
                if (server->second.serverData == serverData)
                {
                    m_servers.erase(server);
                    break;
                }
            }
            setV0(0);
            return true;
        }
        case 25: // sceSifRemoveRpcQueue(qd)
            m_queues.erase(cpu.gpr[4]);
            setV0(0);
            return true;
        case 26:
        case 27:
        case 28:
        case 29:
            setV0(0);
            return true;
        default:
            return false;
        }
    }

    RpcResult IopRpcBridge::handleRpc(const RpcRequest &request, IopGuestExecutor &executor)
    {
        RpcResult result{};
        const auto serverIt = m_servers.find(request.sid);
        if (serverIt == m_servers.end() || serverIt->second.function == 0u)
            return result;

        RpcServer &server = serverIt->second;
        if (request.send.size != 0u && server.buffer != 0u)
        {
            const uint32_t copySize = std::min<uint32_t>(request.send.size, IopMemory::RamSize - std::min(server.buffer, IopMemory::RamSize));
            if (copySize != 0u)
            {
                std::vector<uint8_t> payload(copySize);
                if (m_host.readGuest(request.send.address, payload.data(), payload.size()))
                    (void)m_memory.writeRam(server.buffer, payload.data(), payload.size());
            }
        }

        uint32_t returnPointer = executor.executeGuestFunctionWithBudget(server.function,
                                                               request.function,
                                                               server.buffer,
                                                               request.send.size,
                                                               0u,
                                                               server.gp, kMaxRpcInstructions);
        if (returnPointer == 0u)
            returnPointer = server.buffer;
        if (request.receive.address != 0u && request.receive.size != 0u && returnPointer != 0u)
        {
            const uint32_t physical = IopMemory::physicalAddress(returnPointer);
            if (physical < IopMemory::RamSize)
            {
                const uint32_t copySize = std::min<uint32_t>(request.receive.size, IopMemory::RamSize - physical);
                (void)m_host.writeGuest(request.receive.address, m_memory.ram().data() + physical, copySize);
                if (copySize < request.receive.size)
                    (void)m_host.zeroGuest(request.receive.address + copySize, request.receive.size - copySize);
            }
        }

        result.handled = true;
        result.resultAddress = request.receive.address;
        result.serverDispatchPolicy = ServerDispatchPolicy::Suppress;
        result.signalNowaitCompletion = true;
        result.signalCompletion = true;
        return result;
    }

    void IopRpcBridge::onSifTransfer(const SifTransfer &transfer)
    {
        // The EE SIF transport owns the actual directional memory movement. [legendia] An entry with INT_O (0x04)
        // interrupts the IOP: a command packet has arrived in sifcmd's receive buffer.
        if (transfer.kind == SifTransferKind::SetDma && transfer.phase == SifTransferPhase::AfterCopy &&
            (transfer.attributes & 0x04u) != 0u)
            onEePacket(transfer.destinationAddress);
    }

    void IopRpcBridge::removeServersInRange(uint32_t base, uint32_t size)
    {
        for (auto server = m_servers.begin(); server != m_servers.end();)
        {
            const uint32_t function = IopMemory::physicalAddress(server->second.function);
            if (function >= base && function < base + size)
                server = m_servers.erase(server);
            else
                ++server;
        }
    }

    int IopRpcBridge::serverPriority(uint32_t sid) const noexcept
    {
        const auto server = m_servers.find(sid);
        return server != m_servers.end() ? server->second.priority : -1;
    }

    bool IopRpcBridge::hasServer(uint32_t sid) const noexcept
    {
        const auto server = m_servers.find(sid);
        return server != m_servers.end() && server->second.function != 0u;
    }
}
