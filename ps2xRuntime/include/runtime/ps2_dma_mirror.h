#pragma once
// [legendia] A copy of EE RAM pages that VIF1 DMA chains read unchanged, frame after frame (the models' REF data:
// ~96 % of the ~5.7 MB a crowd frame sends). A chain refers to the copy instead of copying the bytes on the EE thread;
// the feed thread puts the chain together. The page in RAM is read-only while its copy is valid: a write (any thread,
// any code) faults, the handler makes the page writable again and the copy invalid (later chains copy as before).
// The copy itself is rewritten only when no chain still waiting for the feed refers to it. So every chain sees the
// bytes RAM held when it was started, as when they were copied then.
//
// A page the game keeps writing (a texture's first page, which also holds a counter of the game's) is not made
// read-only again and again: it is "hot", left writable, and a lookup compares the bytes it asks for with the copy
// (at most one page's worth at each end of a texture) and copies them anew when they differ. So a range has the same
// version as long as its own bytes are the same, whatever else the game writes on its pages.
//
// OS calls that write guest RAM (file reads into it) do not fault but fail on a read-only page: they call
// hostWillWrite first (ps2GuestHostWillWrite).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

class DmaMirror
{
public:
    static constexpr uint32_t kPageShift = 12u;
    static constexpr uint32_t kPageSize = 1u << kPageShift;

    ~DmaMirror();
    // Over ram (page aligned, size a multiple of the page size). False: not available (the chains copy).
    bool init(uint8_t *ram, size_t size);
    void shutdown();

    // EE thread. The copy of [phys, phys + n) for the chain started as kick when every page of it holds what RAM
    // holds now (pages that qualify are copied now), else nullptr.
    // version: a number for what these bytes are: the same range with the same version holds the same bytes.
    const uint8_t *lookup(uint32_t phys, uint32_t n, uint64_t kick, uint64_t &version);
    // The chains up to kick have been run (feed order; every earlier chain too).
    void done(uint64_t kick) { m_done.store(kick, std::memory_order_release); }
    // Before an OS call writes [p, p + n) (if inside RAM).
    void hostWillWrite(const void *p, size_t n);
    // The fault handler: 0 not in RAM, 1 a page this made read-only (writable again), 2 a page already writable.
    int onWriteFault(uintptr_t addr);

    struct Stats
    {
        uint64_t refBytes = 0, copyBytes = 0, refreshes = 0, faults = 0;
    };
    Stats takeStats();
    void countCopy(uint32_t n) { m_stats.copyBytes += n; }

private:
    enum : uint8_t
    {
        kNone = 0,
        kRefreshing = 1,
        kValid = 2,
        kHot = 3, // writable; the copy is compared at each lookup (EE thread)
    };
    // A page becomes hot at this many writes to it while it was read-only. (At the first: a texture's list is called
    // up to 30 times in one chain, and a list whose first call was copied is copied at every call.)
    static constexpr uint32_t kHotFaults = 1u;
    bool refresh(uint32_t page, uint64_t kick);
    bool hot(uint32_t page, uint32_t from, uint32_t to, uint64_t kick);
    void unprotect(uint32_t page);

    uint8_t *m_ram = nullptr;
    uint8_t *m_copy = nullptr;
    size_t m_size = 0;
    uint32_t m_pages = 0;
    std::unique_ptr<std::atomic<uint8_t>[]> m_state;
    std::unique_ptr<std::atomic<uint32_t>[]> m_faults;
    std::unique_ptr<std::atomic<uint64_t>[]> m_faultKick;
    struct PageUse
    {
        uint64_t last = 0;    // the last chain that refers to the page's copy
        uint64_t version = 0; // which of all the copies made (m_refreshCount) the page holds
    };
    std::unique_ptr<PageUse[]> m_use; // (EE thread)
    uint64_t m_refreshCount = 0;
    std::unique_ptr<uint8_t[]> m_hotChanged; // a hot page: up at a lookup that found other bytes, down at one that did not
    std::unique_ptr<uint8_t[]> m_seen;     // chains that copied the page since it was last valid (EE thread)
    std::atomic<uint64_t> m_done{0};
    std::atomic<uint64_t> m_kickNow{0};
    std::atomic<uint64_t> m_faultCount{0};
    Stats m_stats;
    void *m_handler = nullptr;
};

// [legendia] Before an OS call (fread, ReadFile) writes guest memory at p: a no-op unless p is in EE RAM.
void ps2GuestHostWillWrite(const void *p, size_t n);
// [legendia] EE RAM, page aligned and zeroed (VirtualAlloc on Windows).
uint8_t *ps2AllocGuestRam(size_t size);
void ps2FreeGuestRam(uint8_t *p);
