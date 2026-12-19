#pragma once

#include "card_file_system.h"
#include "memory_card.h"
#include "service_context.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace ps2x::iop::storage
{
    // The memory card, as a C++ service in place of the game's card modules (MCMAN, MCSERV): answers the game's requests
    // with the card file in the first slot; the second is empty. An answer to a request that changes the card is given
    // when the change is in the file.
    class CardService
    {
    public:
        CardService(ServiceContext &context, const std::filesystem::path &file);

        void install(); // once: registers the RPC service
        void reset();   // the console was restarted

    private:
        using Request = detail::IopRpcBridge::NativeRequest;

        void request(const Request &request);
        [[nodiscard]] int32_t information(const std::vector<uint32_t> &words);
        [[nodiscard]] CardFileSystem &slot(uint32_t port, uint32_t slot);
        void answer(const Request &request, std::vector<uint8_t> reply, uint64_t time);

        ServiceContext &m_context;
        std::filesystem::path m_path;
        MemoryCard m_card, m_empty;
        CardFileSystem m_files{m_card}, m_nothing{m_empty};
        uint32_t m_boot = 0; // events of an earlier boot are void
    };
}
