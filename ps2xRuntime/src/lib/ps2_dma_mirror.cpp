// [legendia] See ps2_dma_mirror.h.
#include "runtime/ps2_dma_mirror.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace
{
    std::atomic<DmaMirror *> g_mirror{nullptr};

#ifdef _WIN32
    LONG CALLBACK mirrorFaultHandler(EXCEPTION_POINTERS *e)
    {
        const EXCEPTION_RECORD *r = e->ExceptionRecord;
        if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 || r->ExceptionInformation[0] != 1)
            return EXCEPTION_CONTINUE_SEARCH;
        DmaMirror *m = g_mirror.load(std::memory_order_acquire);
        if (!m)
            return EXCEPTION_CONTINUE_SEARCH;
        const uintptr_t addr = static_cast<uintptr_t>(r->ExceptionInformation[1]);
        // A page found already writable (another thread got there first) is retried once; the same address faulting
        // again so is not a page this made read-only: let it crash.
        static thread_local uintptr_t s_retried = 0;
        const int r2 = m->onWriteFault(addr);
        if (r2 == 0 || (r2 == 2 && s_retried == addr))
        {
            s_retried = 0;
            return EXCEPTION_CONTINUE_SEARCH;
        }
        s_retried = r2 == 2 ? addr : 0;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
#endif
}

DmaMirror::~DmaMirror()
{
    shutdown();
}

bool DmaMirror::init(uint8_t *ram, size_t size)
{
#ifdef _WIN32
    if (!ram || size == 0u || (reinterpret_cast<uintptr_t>(ram) & (kPageSize - 1u)) != 0u || (size & (kPageSize - 1u)) != 0u)
        return false;
    m_copy = static_cast<uint8_t *>(VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!m_copy)
        return false;
    m_ram = ram;
    m_size = size;
    m_pages = static_cast<uint32_t>(size >> kPageShift);
    m_state.reset(new std::atomic<uint8_t>[m_pages]);
    m_faults.reset(new std::atomic<uint32_t>[m_pages]);
    m_faultKick.reset(new std::atomic<uint64_t>[m_pages]);
    m_use.reset(new PageUse[m_pages]);
    m_seen.reset(new uint8_t[m_pages]);
    m_hotChanged.reset(new uint8_t[m_pages]);
    for (uint32_t p = 0; p < m_pages; ++p)
    {
        m_state[p].store(kNone, std::memory_order_relaxed);
        m_faults[p].store(0u, std::memory_order_relaxed);
        m_faultKick[p].store(0u, std::memory_order_relaxed);
        m_seen[p] = 0u;
        m_hotChanged[p] = 0u;
    }
    g_mirror.store(this, std::memory_order_release);
    m_handler = AddVectoredExceptionHandler(1, mirrorFaultHandler);
    if (!m_handler)
    {
        g_mirror.store(nullptr, std::memory_order_release);
        VirtualFree(m_copy, 0, MEM_RELEASE);
        m_copy = nullptr;
        return false;
    }
    return true;
#else
    (void)ram;
    (void)size;
    return false;
#endif
}

void DmaMirror::shutdown()
{
#ifdef _WIN32
    if (!m_copy)
        return;
    for (uint32_t p = 0; p < m_pages; ++p)
        if (m_state[p].exchange(kNone) != kNone)
            unprotect(p);
    if (g_mirror.load() == this)
        g_mirror.store(nullptr, std::memory_order_release);
    if (m_handler)
        RemoveVectoredExceptionHandler(m_handler);
    m_handler = nullptr;
    VirtualFree(m_copy, 0, MEM_RELEASE);
    m_copy = nullptr;
#endif
}

void DmaMirror::unprotect(uint32_t page)
{
#ifdef _WIN32
    DWORD old = 0;
    VirtualProtect(m_ram + (static_cast<size_t>(page) << kPageShift), kPageSize, PAGE_READWRITE, &old);
#else
    (void)page;
#endif
}

bool DmaMirror::refresh(uint32_t page, uint64_t kick)
{
#ifdef _WIN32
    if (m_seen[page] < 255u)
        ++m_seen[page];
    const uint32_t f = m_faults[page].load(std::memory_order_relaxed);
    if (m_seen[page] < 2u && f == 0u)
        return false; // (a page read once is not worth a protection change; one that has had a copy before is)
    if (m_done.load(std::memory_order_acquire) < m_use[page].last)
        return false; // a chain waiting for the feed still reads the copy as it is
    if (f != 0u && kick - m_faultKick[page].load(std::memory_order_relaxed) < (8ull << std::min(f, 24u)))
    {
        // Written since: wait longer after each write before it is made read-only again. Written often: hot until
        // then (the page is writable now; a write from here on is seen by the comparison at the next lookup).
        if (f < kHotFaults)
            return false;
        uint8_t expect = kNone;
        if (!m_state[page].compare_exchange_strong(expect, kHot, std::memory_order_acq_rel))
            return false;
        std::memcpy(m_copy + (static_cast<size_t>(page) << kPageShift), m_ram + (static_cast<size_t>(page) << kPageShift), kPageSize);
        m_use[page].version = ++m_refreshCount;
        m_hotChanged[page] = 0u;
        ++m_stats.refreshes;
        return true;
    }
    // Read-only first, then the copy: a write after this point faults and leaves the state kNone.
    m_state[page].store(kRefreshing, std::memory_order_seq_cst);
    DWORD old = 0;
    uint8_t *ram = m_ram + (static_cast<size_t>(page) << kPageShift);
    if (!VirtualProtect(ram, kPageSize, PAGE_READONLY, &old))
    {
        m_state[page].store(kNone, std::memory_order_seq_cst);
        return false;
    }
    std::memcpy(m_copy + (static_cast<size_t>(page) << kPageShift), ram, kPageSize);
    uint8_t expect = kRefreshing;
    if (!m_state[page].compare_exchange_strong(expect, kValid, std::memory_order_acq_rel))
        return false;
    m_seen[page] = 0u;
    m_use[page].version = ++m_refreshCount;
    ++m_stats.refreshes;
    return true;
#else
    (void)page;
    (void)kick;
    return false;
#endif
}

// The bytes [from, to) of the hot page `page` are in its copy as RAM holds them now. False: they are not, and cannot
// be put there (a chain still reads the copy, or they change at nearly every lookup: such a range is copied by the
// chain as before, without a version).
bool DmaMirror::hot(uint32_t page, uint32_t from, uint32_t to, uint64_t kick)
{
    // The time a written page waits is over: read-only again (refresh), with a new version, since the copy is made
    // of the whole page and the bytes outside [from, to) were not compared.
    const uint32_t f = m_faults[page].load(std::memory_order_relaxed);
    if (kick - m_faultKick[page].load(std::memory_order_relaxed) >= (8ull << std::min(f, 24u)) && m_done.load(std::memory_order_acquire) >= m_use[page].last)
    {
        uint8_t expect = kHot;
        if (m_state[page].compare_exchange_strong(expect, kNone, std::memory_order_acq_rel))
        {
            m_seen[page] = 2u;
            return refresh(page, kick);
        }
        return false;
    }
    if (std::memcmp(m_ram + from, m_copy + from, to - from) == 0)
    {
        if (m_hotChanged[page] != 0u)
            --m_hotChanged[page];
        return true;
    }
    if (m_hotChanged[page] > 16u || m_done.load(std::memory_order_acquire) < m_use[page].last)
    {
        m_hotChanged[page] = static_cast<uint8_t>(std::min<uint32_t>(m_hotChanged[page] + 4u, 255u));
        return false;
    }
    m_hotChanged[page] = static_cast<uint8_t>(m_hotChanged[page] + 4u);
    std::memcpy(m_copy + from, m_ram + from, to - from);
    m_use[page].version = ++m_refreshCount;
    ++m_stats.refreshes;
    return true;
}

const uint8_t *DmaMirror::lookup(uint32_t phys, uint32_t n, uint64_t kick, uint64_t &version)
{
    if (!m_copy || n == 0u || static_cast<size_t>(phys) + n > m_size)
        return nullptr;
    m_kickNow.store(kick, std::memory_order_relaxed);
    const uint32_t p0 = phys >> kPageShift, p1 = (phys + n - 1u) >> kPageShift;
    // (Every page is asked, also after one has failed: the others are then ready at the next lookup.)
    bool all = true;
    for (uint32_t p = p0; p <= p1; ++p)
    {
        const uint8_t st = m_state[p].load(std::memory_order_acquire);
        if (st == kValid)
            continue;
        const uint32_t from = std::max(phys, p << kPageShift), to = std::min(phys + n, (p + 1u) << kPageShift);
        if (!(st == kHot ? hot(p, from, to, kick) : refresh(p, kick)))
            all = false;
    }
    if (!all)
        return nullptr;
    // (The newest copy among the pages: every copy made gets a higher number than all before it, so the number is
    // the same only when none of the pages was copied again.)
    version = 0u;
    for (uint32_t p = p0; p <= p1; ++p)
    {
        m_use[p].last = kick;
        version = std::max(version, m_use[p].version);
    }
    m_stats.refBytes += n;
    return m_copy + phys;
}

int DmaMirror::onWriteFault(uintptr_t addr)
{
    const uintptr_t base = reinterpret_cast<uintptr_t>(m_ram);
    if (!m_copy || addr < base || addr - base >= m_size)
        return 0;
    const uint32_t p = static_cast<uint32_t>((addr - base) >> kPageShift);
    const bool wasProtected = m_state[p].exchange(kNone, std::memory_order_acq_rel) != kNone;
    if (wasProtected)
    {
        m_faults[p].fetch_add(1u, std::memory_order_relaxed);
        m_faultKick[p].store(m_kickNow.load(std::memory_order_relaxed), std::memory_order_relaxed);
        m_faultCount.fetch_add(1u, std::memory_order_relaxed);
    }
    unprotect(p);
    return wasProtected ? 1 : 2;
}

void DmaMirror::hostWillWrite(const void *ptr, size_t n)
{
    const uintptr_t base = reinterpret_cast<uintptr_t>(m_ram), a = reinterpret_cast<uintptr_t>(ptr);
    if (!m_copy || n == 0u || a + n <= base || a >= base + m_size)
        return;
    const uintptr_t lo = std::max(a, base), hi = std::min(a + n, base + m_size);
    for (uint32_t p = static_cast<uint32_t>((lo - base) >> kPageShift); p <= static_cast<uint32_t>((hi - 1u - base) >> kPageShift); ++p)
    {
        if (m_state[p].load(std::memory_order_acquire) == kHot)
            continue; // (writable, and compared at its next lookup)
        if (m_state[p].exchange(kNone, std::memory_order_acq_rel) != kNone)
        {
            m_faults[p].fetch_add(1u, std::memory_order_relaxed);
            m_faultKick[p].store(m_kickNow.load(std::memory_order_relaxed), std::memory_order_relaxed);
            unprotect(p);
        }
    }
}

DmaMirror::Stats DmaMirror::takeStats()
{
    Stats s = m_stats;
    s.faults = m_faultCount.exchange(0u, std::memory_order_relaxed);
    m_stats = Stats{};
    return s;
}

void ps2GuestHostWillWrite(const void *p, size_t n)
{
    if (DmaMirror *m = g_mirror.load(std::memory_order_acquire))
        m->hostWillWrite(p, n);
}

uint8_t *ps2AllocGuestRam(size_t size)
{
#ifdef _WIN32
    return static_cast<uint8_t *>(VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    return static_cast<uint8_t *>(std::aligned_alloc(DmaMirror::kPageSize, (size + DmaMirror::kPageSize - 1u) & ~size_t(DmaMirror::kPageSize - 1u)));
#endif
}

void ps2FreeGuestRam(uint8_t *p)
{
    if (!p)
        return;
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}
