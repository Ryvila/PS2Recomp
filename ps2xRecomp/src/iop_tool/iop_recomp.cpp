// Static recompiler for the IOP's modules (R3000A / MIPS I) to C++, straight from the IRX files on the disc.
//
// usage: ps2_iop_recomp -o <out.inc> <irx file or folder> [...]
//   A folder stands for every *.IRX in it and in its direct subfolders. The output (iop_native.inc) is derived from
//   the game: keep it out of git.
//
// Each module's whole code section is translated so that it runs at any load address: Sony's relocatable IRX format
// only puts addresses into the code through relocations, and the four kinds the game's modules use are applied
// symbolically, exactly as IopModuleLoader applies them (base = the module's load address):
//   R_MIPS_32  word + base
//   R_MIPS_26  jump field = (field * 4 + base) / 4
//   R_MIPS_HI16 / R_MIPS_LO16  a LO16 relocates every HI16 still pending to ((hi << 16) + lo + base + 0x8000) >> 16,
//              and itself to (lo + base) & 0xFFFF
// The runtime registers a module's translation when the IRX it loads has the same FNV-1a hash as the file translated
// here, at whatever base the module got.
//
// Block starts: the entry, every branch and jump target, the instruction after every branch's delay slot, the one
// after every instruction that is not translated, and every R_MIPS_32-relocated word that points into the code
// (function and jump tables). Blocks are grouped into regions, about one function each (RegionEmitter): one C++
// function per region, its blocks labels in it, the guest registers in local variables throughout. A region is entered
// at a block start or right after a hardware access (a switch at its top), so the code after an exit to the runtime
// continues translated.
//
// Semantics mirror IopCpuCore::executeInstruction exactly: delayed loads (committed after the next instruction unless
// that one writes the same register; LWL/LWR merge into the pending value), branch delay slots, JALR's write order.
// Anything that can raise an exception (overflow, misalignment), touch memory other than RAM, or use
// COP0/SYSCALL/BREAK leaves the region before that instruction with the CPU state the interpreter would have.
//
// This is the C++ port of the former scripts/build/iop_recomp.py (so the build needs no Python). Its output is the
// script's, except that the blocks a region still needs are generated in ascending order (the script took them in
// Python's set order); that only changes the order of switch cases and the numbering of exit labels.

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    constexpr int kMaxBlock = 64;
    constexpr int kMaxRegion = 2048;
    constexpr uint32_t kJrRa = 0x03E00008u;

    std::string F(const char *fmt, ...)
    {
        va_list ap;
        va_start(ap, fmt);
        va_list ap2;
        va_copy(ap2, ap);
        const int n = std::vsnprintf(nullptr, 0, fmt, ap);
        va_end(ap);
        std::string s(static_cast<size_t>(n), '\0');
        std::vsnprintf(s.data(), s.size() + 1, fmt, ap2);
        va_end(ap2);
        return s;
    }

    uint64_t fnv1a64(const std::vector<uint8_t> &d)
    {
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : d)
            h = (h ^ b) * 1099511628211ull;
        return h;
    }

    int64_t s16(int64_t v)
    {
        v &= 0xFFFF;
        return (v & 0x8000) ? v - 0x10000 : v;
    }

    struct Fields
    {
        uint32_t op, rs, rt, rd, sa, fn, imm;
        int64_t simm;
    };

    Fields fields(uint32_t w)
    {
        return {w >> 26, (w >> 21) & 31u, (w >> 16) & 31u, (w >> 11) & 31u, (w >> 6) & 31u, w & 63u, w & 0xFFFFu, s16(w)};
    }

    bool isBranch(uint32_t w)
    {
        const Fields f = fields(w);
        return (f.op == 0 && (f.fn == 0x08 || f.fn == 0x09)) ||
               (f.op == 1 && (f.rt == 0x00 || f.rt == 0x01 || f.rt == 0x10 || f.rt == 0x11)) || (f.op >= 2 && f.op <= 7);
    }

    bool translatable(uint32_t w)
    {
        const Fields f = fields(w);
        if (f.op == 0)
        {
            static const std::set<uint32_t> fns = {0x00, 0x02, 0x03, 0x04, 0x06, 0x07, 0x08, 0x09, 0x10, 0x11, 0x12, 0x13, 0x18,
                                                   0x19, 0x1A, 0x1B, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B};
            return fns.count(f.fn) != 0;
        }
        if (f.op == 1)
            return f.rt == 0x00 || f.rt == 0x01 || f.rt == 0x10 || f.rt == 0x11;
        static const std::set<uint32_t> ops = {0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
                                               0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x28, 0x29, 0x2A, 0x2B, 0x2E};
        return ops.count(f.op) != 0;
    }

    // Extra IOP cycles of MULT/MULTU (7) and DIV/DIVU (40), as iopMultDivPenalty in iop_emulator.cpp.
    int multDivPenalty(uint32_t w)
    {
        if (w >> 26)
            return 0;
        switch (w & 63u)
        {
        case 0x18:
        case 0x19:
            return 7;
        case 0x1A:
        case 0x1B:
            return 40;
        default:
            return 0;
        }
    }

    // The registers instruction w reads or writes (conservatively, every register field): a load still pending into
    // one of them must not be committed before w runs. Bit 0 is never set (a load into r0 is dropped).
    uint32_t hazardMask(uint32_t w)
    {
        const Fields f = fields(w);
        uint32_t mask = (1u << f.rs) | (1u << f.rt);
        if (f.op == 0)
        {
            mask |= 1u << f.rd;
            if (f.fn == 0x09)
                mask |= 1u << (f.rd ? f.rd : 31u);
        }
        else if (f.op == 3 || (f.op == 1 && (f.rt == 0x10 || f.rt == 0x11)))
            mask |= 1u << 31;
        return mask & 0xFFFFFFFEu;
    }

    // A code address: the module base plus an offset.
    std::string A(int64_t off)
    {
        return F("(B + 0x%Xu)", static_cast<uint32_t>(off & 0xFFFFFFFF));
    }

    enum class Rel : char
    {
        None,
        R32,
        R26,
        Hi,
        Lo
    };

    struct Kind
    {
        Rel t = Rel::None;
        int64_t v = 0;
    };

    uint32_t rd32(const std::vector<uint8_t> &d, size_t o)
    {
        if (o + 4 > d.size())
            throw std::runtime_error("read past the end of the file");
        return d[o] | (d[o + 1] << 8) | (d[o + 2] << 16) | (static_cast<uint32_t>(d[o + 3]) << 24);
    }

    uint16_t rd16(const std::vector<uint8_t> &d, size_t o)
    {
        if (o + 2 > d.size())
            throw std::runtime_error("read past the end of the file");
        return static_cast<uint16_t>(d[o] | (d[o + 1] << 8));
    }

    // An IRX file: its code section (offsets relative to the load base) and the relocations that touch it.
    struct Irx
    {
        std::string name;
        uint64_t hash = 0;
        uint32_t entry = 0;
        uint32_t textSize = 0;
        std::vector<uint32_t> words;
        std::map<uint32_t, uint32_t> image;
        std::map<uint32_t, Kind> kind;
        std::set<int64_t> codePointers;

        explicit Irx(const fs::path &path)
        {
            name = path.filename().string();
            name = name.substr(0, name.find(';'));
            std::ifstream in(path, std::ios::binary);
            std::vector<uint8_t> d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            hash = fnv1a64(d);
            if (d.size() < 0x34 || d[0] != 0x7F || d[1] != 'E' || d[2] != 'L' || d[3] != 'F')
                throw std::runtime_error(path.string() + ": not an ELF");
            entry = rd32(d, 0x18);
            const uint32_t shoff = rd32(d, 0x20);
            const uint16_t shentsize = rd16(d, 0x2E), shnum = rd16(d, 0x30);
            struct Sec
            {
                uint32_t type, flags, addr, off, size, info;
            };
            std::vector<Sec> secs;
            for (uint32_t i = 0; i < shnum; ++i)
            {
                const size_t b = shoff + static_cast<size_t>(i) * shentsize;
                secs.push_back({rd32(d, b + 4), rd32(d, b + 8), rd32(d, b + 12), rd32(d, b + 16), rd32(d, b + 20), rd32(d, b + 28)});
            }
            uint64_t textEnd = 0;
            for (const Sec &s : secs)
            {
                if (s.type == 1 && (s.flags & 2)) // PROGBITS, ALLOC: copied to base + addr
                    for (uint32_t i = 0; i < s.size - s.size % 4; i += 4)
                        image[s.addr + i] = rd32(d, static_cast<size_t>(s.off) + i);
                if (s.type == 1 && (s.flags & 4))
                    textEnd = std::max<uint64_t>(textEnd, static_cast<uint64_t>(s.addr) + s.size);
            }
            textSize = static_cast<uint32_t>((textEnd + 3) & ~3ull);
            words.resize(textSize / 4);
            for (size_t i = 0; i < words.size(); ++i)
                words[i] = imageAt(static_cast<uint32_t>(4 * i));
            // Relocations, in the loader's order (sections by index, entries in order).
            std::vector<uint32_t> pendingHi;
            for (const Sec &s : secs)
            {
                if (s.type != 9) // SHT_REL (the game's modules use no RELA)
                    continue;
                for (uint32_t j = 0; j < s.size - s.size % 8; j += 8)
                {
                    const uint32_t rOff = rd32(d, static_cast<size_t>(s.off) + j);
                    const uint32_t rInfo = rd32(d, static_cast<size_t>(s.off) + j + 4);
                    const uint32_t t = rInfo & 0xFF;
                    if (rInfo >> 8)
                        throw std::runtime_error("symbol relocation in " + name);
                    const uint32_t word = imageAt(rOff);
                    if (t == 2)
                    {
                        kind[rOff] = {Rel::R32, 0};
                        if (word < textSize && word % 4 == 0)
                            codePointers.insert(word / 4);
                    }
                    else if (t == 4)
                        kind[rOff] = {Rel::R26, 0};
                    else if (t == 5)
                        pendingHi.push_back(rOff);
                    else if (t == 6)
                    {
                        const int64_t lo = s16(word);
                        for (uint32_t h : pendingHi)
                            kind[h] = {Rel::Hi, s16(imageAt(h)) * 65536 + lo};
                        pendingHi.clear();
                        kind[rOff] = {Rel::Lo, lo};
                    }
                    else if (t != 0)
                        throw std::runtime_error(F("relocation type %u in %s", t, name.c_str()));
                }
            }
            if (!pendingHi.empty())
                throw std::runtime_error("HI16 without LO16 in " + name);
        }

        uint32_t imageAt(uint32_t a) const
        {
            auto it = image.find(a);
            return it == image.end() ? 0u : it->second;
        }

        Kind kindAt(int64_t off) const
        {
            auto it = kind.find(static_cast<uint32_t>(off));
            return it == kind.end() ? Kind{} : it->second;
        }

        int64_t n() const { return static_cast<int64_t>(words.size()); }

        // Translatable as relocated: the instruction kind and its relocation must agree.
        bool ok(int64_t i) const
        {
            const uint32_t w = words[i];
            if (!translatable(w))
                return false;
            const Rel k = kindAt(4 * i).t;
            const uint32_t op = w >> 26;
            if (k == Rel::R32)
                return false;
            if (k == Rel::Hi && op != 0x0F)
                return false;
            if (k == Rel::R26 && op != 2 && op != 3)
                return false;
            if ((op == 2 || op == 3) && k != Rel::R26)
                return false;
            if (k == Rel::Lo)
            {
                static const std::set<uint32_t> loOps = {0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x20, 0x21, 0x22,
                                                         0x23, 0x24, 0x25, 0x26, 0x28, 0x29, 0x2A, 0x2B, 0x2E};
                if (!loOps.count(op))
                    return false;
            }
            return true;
        }

        // Static target offset of a J/JAL at index i (relocated: the field is an offset from the base).
        int64_t target26(int64_t i) const { return static_cast<int64_t>(words[i] & 0x03FFFFFFu) << 2; }

        bool isStubPair(int64_t i) const
        {
            return words[i] == kJrRa && i + 1 < n() && (words[i + 1] >> 16) == 0x2400;
        }

        std::vector<int64_t> leaders() const
        {
            std::set<int64_t> L = {0};
            if (entry < textSize)
                L.insert(entry / 4);
            for (int64_t i = 0; i < n(); ++i)
            {
                const uint32_t w = words[i];
                if (isBranch(w))
                {
                    L.insert(i + 2);
                    const Fields f = fields(w);
                    if (f.op == 2 || f.op == 3)
                    {
                        if (kindAt(4 * i).t == Rel::R26)
                            L.insert(target26(i) / 4);
                    }
                    else if (f.op != 0)
                        L.insert(i + 1 + f.simm);
                }
                else if (!ok(i))
                    L.insert(i + 1);
            }
            L.insert(codePointers.begin(), codePointers.end());
            std::vector<int64_t> out;
            for (int64_t x : L)
                if (x >= 0 && x < n())
                    out.push_back(x);
            return out;
        }

        // Where regions start: the entry, every JAL target and every code pointer that follows a return or a jump (a
        // function in an export or callback table; a pointer into the middle of a function, a jump table's case, is not).
        std::set<int64_t> functionStarts() const
        {
            std::set<int64_t> starts = {0};
            if (entry < textSize)
                starts.insert(entry / 4);
            for (int64_t i = 0; i < n(); ++i)
                if ((words[i] >> 26) == 3 && kindAt(4 * i).t == Rel::R26)
                    starts.insert(target26(i) / 4);
            for (int64_t p : codePointers)
                if (p >= 2 && (words[p - 2] == kJrRa || (words[p - 2] >> 26) == 2))
                    starts.insert(p);
            std::set<int64_t> out;
            for (int64_t x : starts)
                if (x >= 0 && x < n())
                    out.insert(x);
            return out;
        }
    };

    constexpr int kNone = -1; // no load pending

    // A region (about one function: from a function start to the next) as one C++ function. Its blocks are labels:
    // a branch to a block of the region is a goto, to a block of another region of the module a tail call into that
    // region, and a register target (JR/JALR) is looked up in the runtime's address table. The registers live in local
    // variables through the whole region, loaded where it is entered and stored where it leaves. Instructions and cycles
    // are counted per block, and the caller's limit (slice budget, next DMA interrupt) is checked where a block ends, as
    // PCSX2's IOP recompiler tests its events after each block. A region is entered at a block start, or right after a
    // hardware access (the runtime's checks run between the two).
    //
    // The instruction translator works one guest instruction at a time, the registers in local variables (R<n>) and
    // the load delay resolved at translation (after instruction k it is known which register a load still has pending,
    // its value in pv).
    class RegionEmitter
    {
    public:
        struct Entry
        {
            int64_t i;
            int k, pen, pend;
        };

        RegionEmitter(const Irx &mod, int64_t rs, int64_t re, const std::function<bool(int64_t)> &genOk,
                      const std::function<std::pair<int64_t, std::string>(int64_t)> &regionOf, std::string fname)
            : m(mod), rs_(rs), re_(re), genOk(genOk), regionOf(regionOf), fname(std::move(fname))
        {
        }

        const Irx &m;
        int64_t rs_, re_;
        std::function<bool(int64_t)> genOk;
        std::function<std::pair<int64_t, std::string>(int64_t)> regionOf;
        std::string fname;

        std::vector<std::string> lines;
        std::optional<int64_t> staticTarget; // the branch being translated: its target's offset when static
        int pend = kNone;                    // the register a load still has pending here (value in pv)
        std::set<int> written;               // registers written (stored back where the code leaves)
        std::set<int> used;                  // registers held in locals
        bool lastIo = false;                 // the instruction just translated may access hardware

        std::map<int64_t, std::vector<std::string>> blocks; // block start index -> lines
        std::vector<Entry> entries;                         // (index, position in its block, MULT/DIV cycles before it, pending load)
        struct Key
        {
            std::string pc, kind;
            int pend, j, cyc;
            bool operator<(const Key &o) const { return std::tie(pc, kind, pend, j, cyc) < std::tie(o.pc, o.kind, o.pend, o.j, o.cyc); }
        };
        std::map<Key, int> stubNames;  // key -> label number
        std::map<int, Key> stubUsed;   // label number -> key (emitted)
        std::set<int64_t> want;        // block starts a goto needs
        bool hasXfer = false;
        std::vector<int> pens = {0};

        void emit(const std::string &s) { lines.push_back("    " + s); }

        std::string r(uint32_t n)
        {
            if (n == 0)
                return "0u";
            used.insert(static_cast<int>(n));
            return F("R%u", n);
        }

        // A goto to a shared exit to the runtime: pc and the branch state (kind none: plain; delay: before the delay
        // slot, the branch ran; resolved: after it, pc is `tk ? tg : pc`), the load still pending, and j instructions
        // and cyc cycles past what the block counters hold.
        std::string leave(const std::string &pc, const char *kind, int pendReg, int j, int cyc, bool use = true)
        {
            const Key key{pc, kind, pendReg, j, cyc};
            auto it = stubNames.find(key);
            int id;
            if (it == stubNames.end())
            {
                id = static_cast<int>(stubNames.size());
                stubNames.emplace(key, id);
            }
            else
                id = it->second;
            if (use)
                stubUsed[id] = key;
            return F("goto X%d_", id);
        }

        std::string exitBefore(int k, int64_t off, bool inDelay, bool reg = true)
        {
            return leave(A(off), inDelay ? "delay" : "none", pend, k, k + pens[k], reg);
        }

        std::string exitAfterIo(int k, int64_t off, bool inDelay)
        {
            return leave(A(off + 4), inDelay ? "resolved" : "none", pend, k, k + pens[k]);
        }

        // After a hardware access the runtime checks interrupts, DMA and the limit before the next instruction (the
        // region left for that). c.io runs the same checks from here and the code goes straight on when they pass (the
        // counters as the exit and the entry after it have them: the exit counts k instructions, the entry there
        // subtracts the same k); otherwise it leaves as before. Not in a delay slot (the branch state goes with it).
        std::string afterIo(int k, int64_t off, bool inDelay)
        {
            const std::string lv = exitAfterIo(k, off, inDelay);
            if (inDelay)
                return lv + ";";
            const int c = k + pens[k];
            return F("{ if (!c.io || !c.io(c, %s, n + %du, cy + %du, %du)) %s; L = c.lim; }", A(off + 4).c_str(), k, c,
                     pend == kNone ? 0 : pend, lv.c_str());
        }

        void instr(int k, int64_t off, uint32_t w, bool inDelay)
        {
            const Fields f = fields(w);
            const uint32_t op = f.op, rs = f.rs, rt = f.rt, rd = f.rd, sa = f.sa, fn = f.fn;
            const Kind kind = m.kindAt(off);
            std::string simmE, immE, hiE;
            // Immediates as the relocated instruction has them.
            if (kind.t == Rel::Lo)
            {
                const uint32_t v = static_cast<uint32_t>(kind.v & 0xFFFFFFFF);
                simmE = F("static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(B + 0x%Xu))))", v);
                immE = F("static_cast<uint32_t>(static_cast<uint16_t>(B + 0x%Xu))", v);
            }
            else if (kind.t == Rel::Hi)
                hiE = F("(((B + 0x%Xu) >> 16) << 16)", static_cast<uint32_t>((kind.v + 0x8000) & 0xFFFFFFFF));
            else
            {
                simmE = F("0x%08Xu", static_cast<uint32_t>(f.simm & 0xFFFFFFFF));
                immE = F("0x%04Xu", f.imm);
            }
            if (kind.t == Rel::R32)
                throw std::runtime_error(F("R_MIPS_32 on an executed instruction at %s+%llx", m.name.c_str(), static_cast<long long>(off)));
            staticTarget.reset();
            if (op == 1 || (op >= 4 && op <= 7))
                staticTarget = (off + 4 + f.simm * 4) & 0xFFFFFFFF;
            else if (op == 2 || op == 3)
                staticTarget = m.target26(off / 4);
            const std::string ex = exitBefore(k, off, inDelay, false);
            std::vector<std::string> body, pre;
            int wrote = 0;
            std::optional<std::pair<uint32_t, std::string>> load;
            const char *exs = ex.c_str();

            auto wr = [&](uint32_t reg, const std::string &expr) {
                if (reg != 0)
                {
                    body.push_back(r(reg) + " = " + expr + ";");
                    wrote = static_cast<int>(reg);
                }
            };
            auto ea = [&]() { return "(" + r(rs) + " + " + simmE + ")"; };

            if (op == 0)
            {
                switch (fn)
                {
                case 0x00: wr(rd, F("%s << %u", r(rt).c_str(), sa)); break;
                case 0x02: wr(rd, F("%s >> %u", r(rt).c_str(), sa)); break;
                case 0x03: wr(rd, F("static_cast<uint32_t>(static_cast<int32_t>(%s) >> %u)", r(rt).c_str(), sa)); break;
                case 0x04: { auto a = r(rt), b = r(rs); wr(rd, F("%s << (%s & 31u)", a.c_str(), b.c_str())); break; }
                case 0x06: { auto a = r(rt), b = r(rs); wr(rd, F("%s >> (%s & 31u)", a.c_str(), b.c_str())); break; }
                case 0x07: { auto a = r(rt), b = r(rs); wr(rd, F("static_cast<uint32_t>(static_cast<int32_t>(%s) >> (%s & 31u))", a.c_str(), b.c_str())); break; }
                case 0x08: body.push_back(F("tk = true; tg = %s;", r(rs).c_str())); break;
                case 0x09:
                    wr(rd ? rd : 31, A(off + 8));
                    body.push_back(F("tk = true; tg = %s;", r(rs).c_str()));
                    break;
                case 0x10: wr(rd, "s.hi"); break;
                case 0x11: body.push_back(F("s.hi = %s;", r(rs).c_str())); break;
                case 0x12: wr(rd, "s.lo"); break;
                case 0x13: body.push_back(F("s.lo = %s;", r(rs).c_str())); break;
                case 0x18:
                {
                    auto a = r(rs), b = r(rt);
                    body.push_back(F("{ const int64_t p = static_cast<int64_t>(static_cast<int32_t>(%s)) * static_cast<int64_t>(static_cast<int32_t>(%s)); "
                                     "s.lo = static_cast<uint32_t>(p); s.hi = static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32u); }",
                                     a.c_str(), b.c_str()));
                    break;
                }
                case 0x19:
                {
                    auto a = r(rs), b = r(rt);
                    body.push_back(F("{ const uint64_t p = static_cast<uint64_t>(%s) * %s; s.lo = static_cast<uint32_t>(p); s.hi = static_cast<uint32_t>(p >> 32u); }",
                                     a.c_str(), b.c_str()));
                    break;
                }
                case 0x1A: { auto a = r(rs), b = r(rt); body.push_back(F("iopnDiv(s, %s, %s);", a.c_str(), b.c_str())); break; }
                case 0x1B: { auto a = r(rs), b = r(rt); body.push_back(F("iopnDivu(s, %s, %s);", a.c_str(), b.c_str())); break; }
                case 0x20:
                {
                    auto a = r(rs), b = r(rt);
                    pre.push_back(F("if (iopnAddOverflows(%s, %s)) %s;", a.c_str(), b.c_str(), exs));
                    wr(rd, a + " + " + b);
                    break;
                }
                case 0x21: { auto a = r(rs), b = r(rt); wr(rd, a + " + " + b); break; }
                case 0x22:
                {
                    auto a = r(rs), b = r(rt);
                    pre.push_back(F("if (iopnSubOverflows(%s, %s)) %s;", a.c_str(), b.c_str(), exs));
                    wr(rd, a + " - " + b);
                    break;
                }
                case 0x23: { auto a = r(rs), b = r(rt); wr(rd, a + " - " + b); break; }
                case 0x24: { auto a = r(rs), b = r(rt); wr(rd, a + " & " + b); break; }
                case 0x25: { auto a = r(rs), b = r(rt); wr(rd, a + " | " + b); break; }
                case 0x26: { auto a = r(rs), b = r(rt); wr(rd, a + " ^ " + b); break; }
                case 0x27: { auto a = r(rs), b = r(rt); wr(rd, "~(" + a + " | " + b + ")"); break; }
                case 0x2A: { auto a = r(rs), b = r(rt); wr(rd, F("static_cast<int32_t>(%s) < static_cast<int32_t>(%s) ? 1u : 0u", a.c_str(), b.c_str())); break; }
                case 0x2B: { auto a = r(rs), b = r(rt); wr(rd, a + " < " + b + " ? 1u : 0u"); break; }
                default: break;
                }
            }
            else if (op == 1)
            {
                const std::string tgt = A(off + 4 + f.simm * 4);
                const std::string cond = F((rt == 0x00 || rt == 0x10) ? "static_cast<int32_t>(%s) < 0" : "static_cast<int32_t>(%s) >= 0", r(rs).c_str());
                if (rt == 0x10 || rt == 0x11)
                    wr(31, A(off + 8));
                body.push_back("tk = " + cond + "; tg = " + tgt + ";");
            }
            else if (op == 2 || op == 3)
            {
                if (kind.t != Rel::R26)
                    throw std::runtime_error(F("J/JAL without R_MIPS_26 at %s+%llx", m.name.c_str(), static_cast<long long>(off)));
                if (op == 3)
                    wr(31, A(off + 8));
                // Interpreter: ((pc + 4) & 0xF0000000) | (field << 2), the field relocated to (field * 4 + base) / 4.
                body.push_back(F("tk = true; tg = ((%s + 4u) & 0xF0000000u) | (((B + 0x%Xu) >> 2 & 0x03FFFFFFu) << 2);", A(off).c_str(),
                                 static_cast<uint32_t>(m.target26(off / 4))));
            }
            else if (op >= 4 && op <= 7)
            {
                const std::string tgt = A(off + 4 + f.simm * 4);
                // As the script did: every condition's operands are named (it built all four), so rt is held in a local
                // for BLEZ/BGTZ too when it is not r0.
                const std::string a = r(rs), b = r(rt);
                std::string cond;
                if (op == 4)
                    cond = a + " == " + b;
                else if (op == 5)
                    cond = a + " != " + b;
                else if (op == 6)
                    cond = "static_cast<int32_t>(" + a + ") <= 0";
                else
                    cond = "static_cast<int32_t>(" + a + ") > 0";
                body.push_back("tk = " + cond + "; tg = " + tgt + ";");
            }
            else if (op == 0x08)
            {
                auto a = r(rs);
                pre.push_back(F("if (iopnAddOverflows(%s, %s)) %s;", a.c_str(), simmE.c_str(), exs));
                wr(rt, a + " + " + simmE);
            }
            else if (op == 0x09)
                wr(rt, r(rs) + " + " + simmE);
            else if (op == 0x0A)
                wr(rt, F("static_cast<int32_t>(%s) < static_cast<int32_t>(%s) ? 1u : 0u", r(rs).c_str(), simmE.c_str()));
            else if (op == 0x0B)
                wr(rt, r(rs) + " < " + simmE + " ? 1u : 0u");
            else if (op == 0x0C)
                wr(rt, r(rs) + " & " + immE);
            else if (op == 0x0D)
                wr(rt, r(rs) + " | " + immE);
            else if (op == 0x0E)
                wr(rt, r(rs) + " ^ " + immE);
            else if (op == 0x0F)
                wr(rt, kind.t == Rel::Hi ? hiE : F("0x%08Xu", (f.imm << 16) & 0xFFFFFFFFu));
            else if (op == 0x20 || op == 0x24)
            {
                pre.push_back(F("const uint32_t ea = %s; const bool io = !iopnRam(ea, 1u); if (io && !c.mmio) %s;", ea().c_str(), exs));
                load.emplace(rt, op == 0x20 ? "static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(io ? m.read8(ea) : iopnL8(ram, ea))))"
                                            : "static_cast<uint32_t>(io ? m.read8(ea) : iopnL8(ram, ea))");
            }
            else if (op == 0x21 || op == 0x25)
            {
                pre.push_back(F("const uint32_t ea = %s; if (ea & 1u) %s; const bool io = !iopnRam(ea, 2u); if (io && !c.mmio) %s;", ea().c_str(), exs, exs));
                load.emplace(rt, op == 0x21 ? "static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(io ? m.read16(ea) : iopnL16(ram, ea))))"
                                            : "static_cast<uint32_t>(io ? m.read16(ea) : iopnL16(ram, ea))");
            }
            else if (op == 0x23)
            {
                pre.push_back(F("const uint32_t ea = %s; if (ea & 3u) %s; const bool io = !iopnRam(ea, 4u); if (io && !c.mmio) %s;", ea().c_str(), exs, exs));
                load.emplace(rt, "(io ? m.read32(ea) : iopnL32(ram, ea))");
            }
            else if (op == 0x22 || op == 0x26)
            {
                pre.push_back(F("const uint32_t ea = %s; const bool io = !iopnRam(ea & ~3u, 4u); if (io && !c.mmio) %s;", ea().c_str(), exs));
                const std::string old = (pend == static_cast<int>(rt) && rt != 0) ? std::string("pv") : r(rt);
                load.emplace(rt, F("%s(%s, m.read32(ea & ~3u), ea)", op == 0x22 ? "iopnLwl" : "iopnLwr", old.c_str()));
            }
            else if (op == 0x28)
            {
                pre.push_back(F("const uint32_t ea = %s; const bool io = !iopnRam(ea, 1u); if (io && !c.mmio) %s;", ea().c_str(), exs));
                auto v = r(rt);
                body.push_back(F("if (!io && wram) [[likely]] iopnS8(wram, ea, static_cast<uint8_t>(%s)); else IOPN_STORE8(ea, static_cast<uint8_t>(%s));", v.c_str(), v.c_str()));
            }
            else if (op == 0x29)
            {
                pre.push_back(F("const uint32_t ea = %s; if (ea & 1u) %s; const bool io = !iopnRam(ea, 2u); if (io && !c.mmio) %s;", ea().c_str(), exs, exs));
                auto v = r(rt);
                body.push_back(F("if (!io && wram) [[likely]] iopnS16(wram, ea, static_cast<uint16_t>(%s)); else IOPN_STORE16(ea, static_cast<uint16_t>(%s));", v.c_str(), v.c_str()));
            }
            else if (op == 0x2B)
            {
                pre.push_back(F("const uint32_t ea = %s; if (ea & 3u) %s; const bool io = !iopnRam(ea, 4u); if (io && !c.mmio) %s;", ea().c_str(), exs, exs));
                auto v = r(rt);
                body.push_back(F("if (!io && wram) [[likely]] iopnS32(wram, ea, %s); else IOPN_STORE32(ea, %s);", v.c_str(), v.c_str()));
            }
            else if (op == 0x2A || op == 0x2E)
            {
                pre.push_back(F("const uint32_t ea = %s; const bool io = !iopnRam(ea & ~3u, 4u); if (io && !c.mmio) %s;", ea().c_str(), exs));
                body.push_back(F("IOPN_STORE32(ea & ~3u, %s(m.read32(ea & ~3u), %s, ea));", op == 0x2A ? "iopnSwl" : "iopnSwr", r(rt).c_str()));
            }
            else
                throw std::runtime_error(F("untranslatable reached instr(): %08x", w));
            if (kind.t == Rel::Hi && op != 0x0F)
                throw std::runtime_error(F("HI16 on a non-LUI at %s+%llx", m.name.c_str(), static_cast<long long>(off)));
            if (kind.t == Rel::R26 && op != 2 && op != 3)
                throw std::runtime_error(F("R_MIPS_26 on a non-jump at %s+%llx", m.name.c_str(), static_cast<long long>(off)));

            // Every pre line leaves through ex: when there is one, that exit is used.
            if (!pre.empty())
                exitBefore(k, off, inDelay);
            emit(F("{ // +%05X: %08X", static_cast<uint32_t>(off), w));
            bool io = false;
            for (const std::string &p : pre)
            {
                emit("    " + p);
                if (p.find("const bool io") != std::string::npos)
                    io = true;
            }
            if (io)
                emit(F("    if (io) IOPR_TOTALS(%du, %du);", k, k + pens[k]));
            if (load)
                emit("    const uint32_t lv = " + load->second + ";");
            for (const std::string &b : body)
                emit("    " + b);
            lastIo = io;
            // The load delay, known here: the previous instruction's load lands now unless this one wrote that register.
            if (wrote)
                written.insert(wrote);
            if (pend != kNone && pend != wrote)
            {
                emit("    " + r(static_cast<uint32_t>(pend)) + " = pv;");
                written.insert(pend);
            }
            pend = kNone;
            if (load && load->first != 0)
            {
                emit("    pv = lv;");
                pend = static_cast<int>(load->first);
                used.insert(pend);
            }
            if (io)
                // A hardware access may change interrupt or DMA state: leave right after it, as the interpreter checks.
                emit("    if (io) " + afterIo(k + 1, off, inDelay));
            emit("}");
        }

        void countBlock(int k) { emit(F("n += %du; cy += %du;", k, k + pens[k])); }

        // Continue at instruction ti (pendReg: the load pending there) after the block was counted and the limit checked.
        void transfer(int64_t ti, int pendReg, const char *kind, int64_t fall)
        {
            const bool resolved = std::string(kind) == "resolved";
            const std::string lv = leave(resolved ? A(4 * fall) : A(4 * ti), kind, pendReg, 0, 0);
            const bool inRange = ti >= 0 && ti < m.n();
            if (inRange && m.isStubPair(ti) && pendReg == kNone && resolved)
            {
                importCall(ti, fall, lv);
                return;
            }
            if (!inRange || !genOk(ti) || (pendReg != kNone && ((hazardMask(m.words[ti]) >> pendReg) & 1u)))
            {
                emit(lv + ";");
                return;
            }
            if (pendReg != kNone)
            {
                // The load lands after ti's first instruction, which neither reads nor writes its register: commit it now.
                emit(F("R%d = pv;", pendReg));
                written.insert(pendReg);
            }
            const auto [rs, fn] = regionOf(ti);
            if (rs == rs_)
            {
                emit(F("goto L%lld;", static_cast<long long>(ti)));
                want.insert(ti);
            }
            else
            {
                hasXfer = true;
                emit(F("if (c.chainOn) { xf = &%s; xe = %lldu; xpc = %s; goto xfer; }", fn.c_str(), static_cast<long long>(ti - rs), A(4 * ti).c_str()));
                emit(lv + ";");
            }
        }

        // A branch (JAL) to an import stub: the runtime runs the import from here (c.imp, IopEmulator's importInline)
        // when its loop and step() would go straight to it, with the same checks in the same order, and the code goes on
        // at the return address (1), in the region at the export it jumped to (2), or leaves after it (3); 0: it did not
        // run, the region leaves at the stub as before. The registers go through the CPU state around the call (@STORE@,
        // @LOAD@: the region's written and used registers, filled in by output()).
        void importCall(int64_t ti, int64_t fall, const std::string &lv)
        {
            hasXfer = true;
            emit("if (c.imp)");
            emit("{");
            emit("    @STORE@");
            emit(F("    s.pc = %s; s.branchPending = false; s.branchTarget = 0u; s.pendingLoad = false;", A(4 * ti).c_str()));
            emit(F("    const uint32_t ir_ = c.imp(c, %s, %s, n, cy);", A(4 * ti).c_str(), A(4 * fall).c_str()));
            emit("    if (ir_ != 0u)");
            emit("    {");
            emit("        n += 1u; cy += 1u;");
            emit("        @LOAD@");
            emit("        if (ir_ == 3u) { c.n = n; c.cy = cy; return 1u; }");
            emit("        if (ir_ == 2u) { xf = c.xfn; xe = c.xe; xpc = s.pc; goto xfer; }");
            emit("        L = c.lim;");
            transfer(fall, kNone, "none", fall);
            emit("    }");
            emit("}");
            emit(lv + ";");
        }

        void endFall(int k, int64_t i)
        {
            countBlock(k);
            emit("if (cy >= L) " + leave(A(4 * i), "none", pend, 0, 0) + ";");
            transfer(i, pend, "none", i);
        }

        void endBranch(int k, int64_t fall, std::optional<int64_t> target)
        {
            countBlock(k);
            emit("if (cy >= L) " + leave(A(4 * fall), "resolved", pend, 0, 0) + ";");
            if (!target)
            {
                // A register target (JR/JALR, always taken): the block there, looked up in the runtime's address table.
                const std::string lv = leave(A(4 * fall), "resolved", pend, 0, 0);
                hasXfer = true;
                const int p = pend;
                emit("{");
                emit("    const uint32_t ph_ = tg & ::ps2x::iop::detail::IopMemory::PhysicalMask;");
                emit("    if (c.chainOn && ph_ < ::ps2x::iop::detail::IopMemory::RamSize && (ph_ & 3u) == 0u)");
                emit("    {");
                emit("        const ::ps2x::iop::detail::IopBlockHead *h_ = static_cast<const ::ps2x::iop::detail::IopBlockHead *>(c.table[ph_ >> 2u]);");
                std::string cond = "h_ && h_->address == tg && h_->pend == 0u && h_->guard != 0x03E00008u && m.read32(tg) == h_->guard";
                if (p != kNone)
                    cond += F(" && ((h_->hazard >> %du) & 1u) == 0u", p);
                emit("        if (" + cond + ")");
                emit("        {");
                if (p != kNone)
                {
                    emit(F("            R%d = pv;", p));
                    written.insert(p);
                }
                emit("            xf = h_->fn; xe = h_->start; xpc = tg; c.base = h_->base;");
                emit("            goto xfer;");
                emit("        }");
                emit("    }");
                emit("    " + lv + ";");
                emit("}");
                return;
            }
            emit("if (tk)");
            emit("{");
            transfer(*target / 4, pend, "resolved", fall);
            emit("}");
            transfer(fall, pend, "resolved", fall);
        }

        void genBlock(int64_t start)
        {
            lines.clear();
            pend = kNone;
            pens = {0};
            int64_t i = start;
            int k = 0;
            bool inDelay = false, prevIo = false;
            std::optional<int64_t> branchTarget;
            const std::set<int64_t> &lset = *leaderSet;
            while (true)
            {
                const int64_t off = 4 * i;
                if (i >= m.n())
                {
                    endFall(k, i);
                    break;
                }
                const uint32_t w = m.words[i];
                if (k > 0 && !inDelay && (lset.count(i) || k >= kMaxBlock))
                {
                    endFall(k, i);
                    break;
                }
                const bool isb = isBranch(w);
                const bool stub = k > 0 && !inDelay && m.isStubPair(i);
                if (!m.ok(i) || (inDelay && isb) || stub || (isb && i + 1 >= m.n()))
                {
                    if (k == 0)
                        throw std::runtime_error(F("empty block at %s+%llx", m.name.c_str(), static_cast<long long>(off)));
                    emit(leave(A(off), inDelay ? "delay" : "none", pend, k, k + pens[k]) + ";");
                    break;
                }
                if (!inDelay && (k == 0 || prevIo))
                {
                    lines.push_back(F("L%lld:", static_cast<long long>(i)));
                    entries.push_back({i, k, pens[k], pend});
                }
                pens.push_back(pens.back() + multDivPenalty(w));
                lastIo = false;
                instr(k, off, w, inDelay);
                prevIo = lastIo;
                ++k;
                if (inDelay)
                {
                    endBranch(k, i + 1, branchTarget);
                    break;
                }
                if (isb)
                {
                    inDelay = true;
                    branchTarget = staticTarget;
                }
                ++i;
            }
            blocks[start] = lines;
        }

        const std::set<int64_t> *leaderSet = nullptr;

        static std::string join(const std::vector<std::string> &v, const char *sep)
        {
            std::string s;
            for (size_t i = 0; i < v.size(); ++i)
                s += (i ? sep : "") + v[i];
            return s;
        }

        static void replaceAll(std::string &s, const std::string &from, const std::string &to)
        {
            for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size()))
                s.replace(p, from.size(), to);
        }

        std::vector<std::string> output() const
        {
            std::vector<std::string> out = {F("static uint32_t %s(IopNativeContext &c, uint32_t e)", fname.c_str()), "{", "    IOPR_PROLOGUE();"};
            if (hasXfer)
            {
                out.push_back("    ::ps2x::iop::detail::IopNativeFn xf = nullptr;");
                out.push_back("    uint32_t xe = 0u, xpc = 0u;");
            }
            std::vector<std::string> decl, st, ld, stores;
            for (int r_ : used)
            {
                decl.push_back(F("R%d = g[%d]", r_, r_));
                ld.push_back(F("R%d = g[%d];", r_, r_));
            }
            for (int r_ : written)
            {
                st.push_back(F("g[%d] = R%d;", r_, r_));
                stores.push_back(F("    g[%d] = R%d;", r_, r_));
            }
            if (!used.empty())
                out.push_back("    uint32_t " + join(decl, ", ") + ";");
            out.push_back("    switch (e)");
            out.push_back("    {");
            for (const Entry &en : entries)
            {
                std::string adj;
                if (en.k)
                    adj += F(" n -= %du; cy -= %du;", en.k, en.k + en.pen);
                if (en.pend != kNone)
                    adj += " pv = s.pendingLoadValue;";
                out.push_back(F("    case %lldu:%s goto L%lld;", static_cast<long long>(en.i - rs_), adj.c_str(), static_cast<long long>(en.i)));
            }
            out.push_back("    default: return 0u;");
            out.push_back("    }");
            const std::string st_ = join(st, " "), ld_ = join(ld, " ");
            for (const auto &[start, bl] : blocks)
                for (std::string l : bl)
                {
                    replaceAll(l, "@STORE@", st_);
                    replaceAll(l, "@LOAD@", ld_);
                    out.push_back(l);
                }
            for (const auto &[id, key] : stubUsed)
            {
                std::string s;
                if (key.kind == "none")
                    s = F("s.pc = %s; s.branchPending = false; s.branchTarget = 0u;", key.pc.c_str());
                else if (key.kind == "delay")
                    s = F("s.pc = %s; s.branchPending = tk; s.branchTarget = tk ? tg : 0u;", key.pc.c_str());
                else
                    s = F("s.pc = tk ? tg : %s; s.branchPending = false; s.branchTarget = tk ? tg : 0u;", key.pc.c_str());
                out.push_back(F("X%d_:", id));
                out.push_back(F("    %s lp = %du; xj = %du; xc = %du; goto leave;", s.c_str(), key.pend == kNone ? 0 : key.pend, key.j, key.cyc));
            }
            if (hasXfer)
            {
                out.push_back("xfer:");
                out.insert(out.end(), stores.begin(), stores.end());
                out.push_back("    IOPR_XFER();");
            }
            out.push_back("leave:");
            out.insert(out.end(), stores.begin(), stores.end());
            out.push_back("    IOPR_LEAVE();");
            out.push_back("}");
            out.push_back("");
            return out;
        }
    };

    bool isIrx(const fs::path &p)
    {
        std::string e = p.filename().string();
        e = e.substr(0, e.find(';'));
        if (e.size() < 4)
            return false;
        e = e.substr(e.size() - 4);
        std::transform(e.begin(), e.end(), e.begin(), [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
        return e == ".IRX";
    }

    // Every *.IRX in a folder and in its direct subfolders, sorted by the path below the folder ('\' between parts).
    std::vector<fs::path> irxIn(const fs::path &dir)
    {
        std::vector<std::pair<std::string, fs::path>> found;
        for (const auto &e : fs::directory_iterator(dir))
        {
            if (e.is_regular_file() && isIrx(e.path()))
                found.emplace_back(e.path().filename().string(), e.path());
            else if (e.is_directory())
                for (const auto &s : fs::directory_iterator(e.path()))
                    if (s.is_regular_file() && isIrx(s.path()))
                        found.emplace_back(e.path().filename().string() + "\\" + s.path().filename().string(), s.path());
        }
        std::sort(found.begin(), found.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        std::vector<fs::path> out;
        for (auto &f : found)
            out.push_back(f.second);
        return out;
    }

    int run(int argc, char **argv)
    {
        std::string outPath;
        std::vector<fs::path> inputs;
        for (int a = 1; a < argc; ++a)
        {
            const std::string s = argv[a];
            if (s == "-o" && a + 1 < argc)
                outPath = argv[++a];
            else if (fs::is_directory(s))
            {
                auto v = irxIn(s);
                inputs.insert(inputs.end(), v.begin(), v.end());
            }
            else
                inputs.emplace_back(s);
        }
        if (outPath.empty() || inputs.empty())
        {
            std::fprintf(stderr, "usage: ps2_iop_recomp -o <out.inc> <irx file or folder> [...]\n");
            return 2;
        }
        std::vector<std::string> out = {"// Generated by ps2_iop_recomp (PS2Recomp ps2xRecomp/src/iop_tool) from the game's IRX files. Do not edit; do not commit.", ""};
        struct Table
        {
            std::string name, cname;
            uint64_t hash;
            uint32_t textSize;
            size_t n;
        };
        std::vector<Table> tables;
        size_t totalEntries = 0, totalRegions = 0;
        for (const fs::path &path : inputs)
        {
            const Irx mod(path);
            const std::vector<int64_t> leaders = mod.leaders();
            const std::set<int64_t> lset(leaders.begin(), leaders.end());
            std::string cname = mod.name;
            for (char &ch : cname)
                if (!std::isalnum(static_cast<unsigned char>(ch)))
                    ch = '_';
            const int64_t n = mod.n();
            auto genOk = [&mod, n](int64_t li) {
                const uint32_t w = mod.words[li];
                return mod.ok(li) && !mod.isStubPair(li) && !(isBranch(w) && li + 1 >= n);
            };
            // Regions: from each function start to the next, split at a leader where one grows past kMaxRegion.
            const std::set<int64_t> fstarts = mod.functionStarts();
            std::vector<int64_t> rstarts;
            for (int64_t li : leaders)
                if (fstarts.count(li) || rstarts.empty() || li - rstarts.back() >= kMaxRegion)
                    rstarts.push_back(li);
            std::vector<std::string> rnames;
            for (int64_t rs : rstarts)
                rnames.push_back(F("iopr_%s_%05llx", cname.c_str(), static_cast<long long>(4 * rs)));
            auto regionOf = [&rstarts, &rnames](int64_t i) {
                const size_t j = static_cast<size_t>(std::upper_bound(rstarts.begin(), rstarts.end(), i) - rstarts.begin()) - 1;
                return std::make_pair(rstarts[j], rnames[j]);
            };
            std::vector<RegionEmitter> emitters;
            for (size_t ri = 0; ri < rstarts.size(); ++ri)
            {
                const int64_t rs = rstarts[ri];
                const int64_t re = ri + 1 < rstarts.size() ? rstarts[ri + 1] : n;
                RegionEmitter em(mod, rs, re, genOk, regionOf, rnames[ri]);
                em.leaderSet = &lset;
                std::vector<int64_t> todo;
                for (int64_t li : leaders)
                    if (rs <= li && li < re && genOk(li))
                        todo.push_back(li);
                std::set<int64_t> done;
                while (!todo.empty())
                {
                    const int64_t li = todo.back();
                    todo.pop_back();
                    if (done.count(li))
                        continue;
                    done.insert(li);
                    em.genBlock(li);
                    for (int64_t t : em.want) // ascending
                        if (!done.count(t))
                            todo.push_back(t);
                    em.want.clear();
                }
                if (!em.blocks.empty())
                    emitters.push_back(std::move(em));
            }
            std::vector<std::tuple<int64_t, int64_t, uint32_t, int, std::string>> entries;
            out.push_back("// " + mod.name);
            for (const RegionEmitter &em : emitters)
                out.push_back(F("static uint32_t %s(IopNativeContext &c, uint32_t e);", em.fname.c_str()));
            out.push_back("");
            for (const RegionEmitter &em : emitters)
            {
                const auto o = em.output();
                out.insert(out.end(), o.begin(), o.end());
                for (const auto &en : em.entries)
                    entries.emplace_back(4 * en.i, en.i - em.rs_, en.pend == kNone ? hazardMask(mod.words[en.i]) : 0u,
                                         en.pend == kNone ? 0 : en.pend, em.fname);
            }
            std::sort(entries.begin(), entries.end());
            totalRegions += emitters.size();
            totalEntries += entries.size();
            out.push_back(F("static const IopNativeBlock iopnTable_%s[] = {", cname.c_str()));
            for (const auto &[o, e, hz, pd, fn] : entries)
                out.push_back(F("    {0x%05llXu, %lldu, 0x%08Xu, %du, &%s},", static_cast<long long>(o), static_cast<long long>(e), hz, pd, fn.c_str()));
            out.push_back("};");
            out.push_back("");
            tables.push_back({mod.name, cname, mod.hash, mod.textSize, entries.size()});
            std::printf("%-12s text %6x (%5lld instructions): %4zu regions, %5zu entry points\n", mod.name.c_str(), mod.textSize,
                        static_cast<long long>(n), emitters.size(), entries.size());
        }
        out.push_back("static const IopNativeModule kIopNativeModules[] = {");
        for (const Table &t : tables)
            out.push_back(F("    {\"%s\", 0x%016llXULL, 0x%05Xu, iopnTable_%s, %zuu},", t.name.c_str(), static_cast<unsigned long long>(t.hash),
                            t.textSize, t.cname.c_str(), t.n));
        out.push_back("};");
        const fs::path op(outPath);
        if (op.has_parent_path())
            fs::create_directories(op.parent_path());
        std::ofstream f(op, std::ios::binary);
        for (const std::string &l : out)
            f << l << '\n';
        if (!f)
        {
            std::fprintf(stderr, "could not write %s\n", outPath.c_str());
            return 1;
        }
        std::printf("%zu modules, %zu regions, %zu entry points -> %s\n", tables.size(), totalRegions, totalEntries, outPath.c_str());
        return 0;
    }
} // namespace

int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "ps2_iop_recomp: %s\n", e.what());
        return 1;
    }
}
