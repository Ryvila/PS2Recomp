// [legendia] The EE's general registers as local variables in the generated code.
//
// The translators emit every register access as GPR_xx(ctx, n) / SET_GPR_xx(ctx, n, v): a load from, or a 128-bit
// read-modify-write of, ctx->r[n] in memory at every instruction. Guest memory is written through a uint8_t pointer,
// which may alias anything, so the compiler could never keep a register's value in a host register across a guest
// store: the generated code ran on memory the way an interpreter does.
//
// This pass rewrites a finished function so that the low 64 bits of each register it uses only as 64-bit (every
// instruction but the 128-bit loads/stores and MMI) live in a local array g[32] with constant indices, which the
// compiler turns into host registers. The upper 64 bits stay in ctx (nothing here changes them). ctx->r is made
// current only where something else can see it:
//   - at the top of the function every used register is loaded (every entry from the dispatcher passes there,
//     before the resume switch);
//   - before every call that receives ctx and can read or change registers (dispatchGuestBranch, stubs and syscalls,
//     direct calls to generated functions, game hooks, runtime handlers) the registers that can differ from ctx there
//     are stored (written since they were last loaded: spillDirtySets), and after it the used ones are loaded again;
//   - before every return and at the end of the function the same: the ones that can differ are stored.
// Everything else that receives ctx reads only other state (pc, FPU, VU0, LL bit, exceptions) or guest memory, which
// was checked for each kind; a function that passes ctx to anything not known here, or touches ctx->r directly, is left
// as it was. Guest-visible behaviour is unchanged: the same values reach memory and ctx at every point another piece of
// code can look.
#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace ps2recomp
{
    namespace
    {
        bool isIdentChar(char c)
        {
            return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
        }

        // The callee name of the call whose argument list contains position `pos`: the token before the innermost
        // unmatched '(' to the left (with ->, :: and . kept, e.g. "runtime->Load32"). Empty when there is none.
        std::string enclosingCallName(const std::string &s, size_t pos, size_t *parenOut)
        {
            int depth = 0;
            for (size_t i = pos; i-- > 0;)
            {
                const char c = s[i];
                if (c == ')')
                    ++depth;
                else if (c == '(')
                {
                    if (depth == 0)
                    {
                        size_t end = i;
                        size_t b = end;
                        while (b > 0)
                        {
                            const char p = s[b - 1];
                            if (isIdentChar(p) || p == ':' || p == '.')
                                --b;
                            else if (p == '>' && b >= 2 && s[b - 2] == '-')
                                b -= 2;
                            else
                                break;
                        }
                        if (parenOut)
                            *parenOut = i;
                        return s.substr(b, end - b);
                    }
                    --depth;
                }
                else if (c == ';' || c == '{' || c == '}')
                    return std::string();
            }
            return std::string();
        }

        bool startsWith(const std::string &s, const char *p)
        {
            return s.rfind(p, 0) == 0;
        }

        enum class CtxUse
        {
            Gpr,       // GPR_xx / SET_GPR_xx(ctx, n...)
            Safe,      // reads or writes no general register
            Boundary,  // may read or write any register: store before, load after
            Unknown,
        };

        // [legendia] The block cycles (cycle accounting of the generated code, PS2Runtime::m_eeBlockEighths and
        // m_eeBlockCycles) as locals too: true when every runtime call in the body is one handled here, with no
        // cycle operation between a store and its load on one line; then the body is rewritten (see localizeGprs).
        bool cyclesLocalizable(const std::string &body)
        {
            static const std::set<std::string> known = {
                "runtime->eeEndBlock", "runtime->eeAddCycles8", "runtime->eeChargeCycles", "runtime->eeCheckpointDue",
                "runtime->dispatchGuestBranch", "runtime->callDirect", "runtime->Load8", "runtime->Load16", "runtime->Load32", "runtime->Load64",
                "runtime->Load128", "runtime->Store8", "runtime->Store16", "runtime->Store32", "runtime->Store64",
                "runtime->Store128", "runtime->SignalException", "runtime->clearLLBit", "runtime->setLLBit"};
            for (size_t p = body.find("runtime->"); p != std::string::npos; p = body.find("runtime->", p + 9))
            {
                size_t e = p + 9;
                while (e < body.size() && isIdentChar(body[e]))
                    ++e;
                const std::string name = body.substr(p, e - p);
                if (!known.count(name) && !startsWith(name, "runtime->handle"))
                    return false;
            }
            size_t lineStart = 0;
            while (lineStart < body.size())
            {
                size_t lineEnd = body.find('\n', lineStart);
                if (lineEnd == std::string::npos)
                    lineEnd = body.size();
                const std::string line = body.substr(lineStart, lineEnd - lineStart);
                lineStart = lineEnd + 1;
                const size_t sp = line.find("PS2L_SPILL();");
                if (sp == std::string::npos)
                    continue;
                const size_t rl = line.find("PS2L_RELOAD();", sp);
                const size_t ee = line.find("runtime->ee", sp);
                if (ee != std::string::npos && (rl == std::string::npos || ee < rl))
                    return false;
            }
            return true;
        }

        void replaceAll(std::string &s, const std::string &from, const std::string &to)
        {
            for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size()))
                s.replace(p, from.size(), to);
        }

        // Every call NAME(...) in s wrapped as WRAP_OPEN NAME(...) ")": a runtime path that reads or changes the block
        // cycles gets them handed over (the local stored before, loaded after).
        bool wrapCalls(std::string &s, const std::string &name, const std::string &open)
        {
            for (size_t p = s.find(name + "("); p != std::string::npos; p = s.find(name + "(", p + open.size() + name.size() + 1))
            {
                if (p > 0 && isIdentChar(s[p - 1]))
                    continue;
                int depth = 0;
                size_t close = std::string::npos;
                for (size_t i = p + name.size(); i < s.size(); ++i)
                {
                    if (s[i] == '(')
                        ++depth;
                    else if (s[i] == ')' && --depth == 0)
                    {
                        close = i;
                        break;
                    }
                    else if (s[i] == '\n')
                        return false;
                }
                if (close == std::string::npos)
                    return false;
                s.insert(close + 1, ")");
                s.insert(p, open);
            }
            return true;
        }

        CtxUse classify(const std::string &name)
        {
            static const char *gpr[] = {"SET_GPR_U32", "SET_GPR_S32", "SET_GPR_ZE32", "SET_GPR_U64", "SET_GPR_S64",
                                        "SET_GPR_VEC", "GPR_U32",     "GPR_S32",      "GPR_U64",     "GPR_S64",
                                        "GPR_VEC"};
            for (const char *g : gpr)
                if (name == g)
                    return CtxUse::Gpr;
            // Guest memory, exceptions (pc and COP0 only), the LL bit, VU0 flags, the FPU accumulator, and the store
            // trace (debug: PS2X_WATCH prints $ra from ctx, which can be older than the local copy).
            if (startsWith(name, "runtime->Load") || startsWith(name, "runtime->Store") ||
                name == "runtime->SignalException" || name == "runtime->clearLLBit" || name == "runtime->setLLBit" ||
                name == "ps2_vu0_fmac_flags" || name == "FPU_SET_ACC" || name == "ps2TraceGuestWrite" ||
                name == "ps2TraceGuestWriteAt")
                return CtxUse::Safe;
            if (name == "runtime->dispatchGuestBranch" || name == "runtime->callDirect" || startsWith(name, "ps2_stubs::") ||
                startsWith(name, "ps2_syscalls::") || name == "legendiaGameHook" || startsWith(name, "runtime->handle"))
                return CtxUse::Boundary;
            // A generated function called directly: NAME(rdram, ctx, runtime).
            if (!name.empty() && name.find("->") == std::string::npos && name.find("::") == std::string::npos &&
                (startsWith(name, "FUN_") || startsWith(name, "entry_") || startsWith(name, "caseD_") ||
                 startsWith(name, "orphan_") || startsWith(name, "LAB_") || startsWith(name, "ps2_default_") ||
                 name.find("_0x") != std::string::npos))
                return CtxUse::Boundary;
            return CtxUse::Unknown;
        }

        // runtime-> calls without ctx that are known to touch no register (cycle accounting and checkpoints, which
        // are noexcept and only advance time).
        bool isSafeRuntimeCallWithoutCtx(const std::string &name)
        {
            return name == "runtime->eeAddCycles8" || name == "runtime->eeEndBlock" ||
                   name == "runtime->eeCheckpointDue" || name == "runtime->eeChargeCycles";
        }

        const char *localMacroFor(const std::string &name)
        {
            if (name == "GPR_U32") return "PS2L_U32(";
            if (name == "GPR_S32") return "PS2L_S32(";
            if (name == "GPR_U64") return "PS2L_U64(";
            if (name == "GPR_S64") return "PS2L_S64(";
            if (name == "SET_GPR_U32") return "PS2L_SET_S32("; // SET_GPR_U32 sign-extends like SET_GPR_S32
            if (name == "SET_GPR_S32") return "PS2L_SET_S32(";
            if (name == "SET_GPR_ZE32") return "PS2L_SET_ZE32(";
            if (name == "SET_GPR_U64") return "PS2L_SET_U64(";
            if (name == "SET_GPR_S64") return "PS2L_SET_U64(";
            // 128-bit uses: the low half from the local, the high half from ctx (a write sets both).
            if (name == "GPR_VEC") return "PS2L_VEC(";
            if (name == "SET_GPR_VEC") return "PS2L_SET_VEC(";
            return nullptr;
        }

        // [legendia] Which locals can differ from their home in ctx at a point: written since they were last loaded
        // (PS2L_RELOAD makes every local equal to ctx again). Bit n of g, f, v: g[n], ps2l_f[n], ps2l_vf[n].
        struct Dirty
        {
            uint32_t g = 0, f = 0, v = 0;
            bool acc = false, fcr = false;
            bool merge(const Dirty &o)
            {
                const Dirty before = *this;
                g |= o.g;
                f |= o.f;
                v |= o.v;
                acc = acc || o.acc;
                fcr = fcr || o.fcr;
                return g != before.g || f != before.f || v != before.v || acc != before.acc || fcr != before.fcr;
            }
        };

        // One thing in a line of the rewritten body that matters for Dirty, at its position.
        struct DirtyEvent
        {
            enum Kind
            {
                Write,  // a local written: kind 0 g, 1 f, 2 v, 3 acc, 4 fcr31; index
                Spill,  // "PS2L_SPILL()"
                Reload, // "PS2L_RELOAD()"
                Goto,   // goto label
                Open,   // '{' (cond: the block may be skipped)
                Close,  // '}'
            } kind;
            size_t pos;
            int local = 0, index = 0;
            bool cond = false;
            std::string label;
        };

        // A use of an FPU/VU0 local counts as a read only when it certainly is one: not assigned to (=, op=, ++, --),
        // its address not taken (except as memcpy's source), and inside no call other than the by-value helpers.
        bool fieldUseIsRead(const std::string &line, size_t start, size_t end)
        {
            size_t q = end;
            while (q < line.size() && line[q] == ' ')
                ++q;
            if (q < line.size())
            {
                const char c = line[q];
                const char n = q + 1 < line.size() ? line[q + 1] : '\0';
                if (c == '=' && n != '=')
                    return false;
                if ((c == '+' || c == '-') && n == c)
                    return false;
                if (std::strchr("+-*/|&^%", c) && n == '=')
                    return false;
                if ((c == '<' || c == '>') && n == c && q + 2 < line.size() && line[q + 2] == '=')
                    return false;
            }
            size_t b = start;
            while (b > 0 && line[b - 1] == ' ')
                --b;
            if (b >= 2 && (line.compare(b - 2, 2, "++") == 0 || line.compare(b - 2, 2, "--") == 0))
                return false;
            size_t paren = 0;
            const std::string call = enclosingCallName(line, start, &paren);
            if (b > 0 && line[b - 1] == '&')
            {
                // std::memcpy(dst, &local, n): the local is the source (the second argument).
                if (call != "std::memcpy" && call != "memcpy")
                    return false;
                int depth = 0;
                int commas = 0;
                for (size_t i = paren + 1; i < b - 1; ++i)
                {
                    if (line[i] == '(')
                        ++depth;
                    else if (line[i] == ')')
                        --depth;
                    else if (line[i] == ',' && depth == 0)
                        ++commas;
                }
                return commas == 1;
            }
            if (call.empty())
                return true;
            return startsWith(call, "FPU_") || startsWith(call, "PS2_V") || startsWith(call, "_mm_") ||
                   startsWith(call, "ps2_") || startsWith(call, "std::bit_cast") || call == "static_cast" ||
                   call == "reinterpret_cast";
        }

        // The events of one line, in order. False when the line has a shape not handled here.
        bool lineEvents(const std::string &line, const bool fieldOn[4], std::vector<DirtyEvent> &ev)
        {
            ev.clear();
            // The code part: string and character literals and // comments blanked out.
            std::string code = line;
            for (size_t i = 0; i < code.size(); ++i)
            {
                if (code[i] == '"' || code[i] == '\'')
                {
                    const char quote = code[i];
                    size_t j = i + 1;
                    while (j < code.size() && code[j] != quote)
                        j += code[j] == '\\' ? 2 : 1;
                    if (j >= code.size())
                        return false;
                    for (size_t k = i + 1; k < j; ++k)
                        code[k] = ' ';
                    i = j;
                }
                else if (code[i] == '/' && i + 1 < code.size() && code[i + 1] == '/')
                {
                    code.resize(i);
                    break;
                }
            }
            static const char *gprWrites[] = {"PS2L_SET_S32(", "PS2L_SET_ZE32(", "PS2L_SET_U64(", "PS2L_SET_VEC("};
            for (const char *w : gprWrites)
            {
                const size_t wl = std::strlen(w);
                for (size_t p = code.find(w); p != std::string::npos; p = code.find(w, p + wl))
                {
                    if (p > 0 && isIdentChar(code[p - 1]))
                        continue;
                    size_t d = p + wl;
                    while (d < code.size() && std::isdigit(static_cast<unsigned char>(code[d])))
                        ++d;
                    if (d == p + wl)
                        return false;
                    const int r = std::stoi(code.substr(p + wl, d - (p + wl)));
                    if (r < 0 || r > 31)
                        return false;
                    DirtyEvent e{DirtyEvent::Write, p};
                    e.local = 0;
                    e.index = r;
                    ev.push_back(e);
                }
            }
            static const char *fields[] = {"ps2l_f[", "ps2l_vf[", "ps2l_acc", "ps2l_fcr31"};
            for (int k = 0; k < 4; ++k)
            {
                if (!fieldOn[k])
                    continue;
                const std::string f = fields[k];
                for (size_t p = code.find(f); p != std::string::npos; p = code.find(f, p + f.size()))
                {
                    if (p > 0 && isIdentChar(code[p - 1]))
                        continue;
                    size_t end = p + f.size();
                    int index = 0;
                    if (k < 2)
                    {
                        size_t d = end;
                        while (d < code.size() && std::isdigit(static_cast<unsigned char>(code[d])))
                            ++d;
                        if (d == end || d >= code.size() || code[d] != ']')
                            return false;
                        index = std::stoi(code.substr(end, d - end));
                        if (index < 0 || index > 31)
                            return false;
                        end = d + 1;
                    }
                    else if (end < code.size() && isIdentChar(code[end]))
                        continue;
                    if (fieldUseIsRead(code, p, end))
                        continue;
                    DirtyEvent e{DirtyEvent::Write, p};
                    e.local = 1 + k;
                    e.index = index;
                    ev.push_back(e);
                }
            }
            for (const char *m : {"PS2L_SPILL()", "PS2L_RELOAD()"})
                for (size_t p = code.find(m); p != std::string::npos; p = code.find(m, p + 1))
                    ev.push_back({m[5] == 'S' ? DirtyEvent::Spill : DirtyEvent::Reload, p});
            for (size_t p = code.find("goto "); p != std::string::npos; p = code.find("goto ", p + 5))
            {
                if (p > 0 && isIdentChar(code[p - 1]))
                    continue;
                size_t b = p + 5, e = b;
                while (e < code.size() && isIdentChar(code[e]))
                    ++e;
                if (e == b || e >= code.size() || code[e] != ';')
                    return false;
                DirtyEvent g{DirtyEvent::Goto, p};
                g.label = code.substr(b, e - b);
                ev.push_back(g);
            }
            for (size_t i = 0; i < code.size(); ++i)
            {
                if (code[i] == '{')
                {
                    // A plain block (after nothing, ';', '{' or '}') always runs; any other may be skipped.
                    size_t b = i;
                    while (b > 0 && code[b - 1] == ' ')
                        --b;
                    DirtyEvent e{DirtyEvent::Open, i};
                    e.cond = !(b == 0 || code[b - 1] == ';' || code[b - 1] == '{' || code[b - 1] == '}');
                    ev.push_back(e);
                }
                else if (code[i] == '}')
                    ev.push_back({DirtyEvent::Close, i});
            }
            std::sort(ev.begin(), ev.end(), [](const DirtyEvent &a, const DirtyEvent &b) { return a.pos < b.pos; });
            return true;
        }

        // The label a line defines ("label_x:"), or empty.
        std::string lineLabel(const std::string &line)
        {
            size_t b = 0;
            while (b < line.size() && line[b] == ' ')
                ++b;
            size_t e = b;
            while (e < line.size() && isIdentChar(line[e]))
                ++e;
            if (e == b || e >= line.size() || line[e] != ':' || (e + 1 < line.size() && line[e + 1] == ':'))
                return std::string();
            const std::string name = line.substr(b, e - b);
            if (name == "default" || name == "public" || name == "private" || name == "protected")
                return std::string();
            for (size_t i = e + 1; i < line.size(); ++i)
                if (line[i] != ' ')
                    return std::string();
            return name;
        }

        // [legendia] The stores at each PS2L_SPILL() narrowed to the locals that can be dirty there (a forward
        // may-analysis over the labels and gotos of the body, to a fixed point): a register the function only read,
        // or that was not written since the last load, already has its value in ctx. Every path is over-approximated
        // (a goto or return does not end the state, a block that may be skipped keeps it, a load inside such a block or
        // inside a preprocessor branch does not clear it). Returns, in order, the dirty set at every PS2L_SPILL() of
        // body and, last, at its end; false when the body has a shape not handled here.
        bool spillDirtySets(const std::string &body, const bool fieldOn[4], std::vector<Dirty> &atSpills)
        {
            std::vector<std::string> lines;
            for (size_t ls = 0; ls < body.size();)
            {
                size_t le = body.find('\n', ls);
                if (le == std::string::npos)
                    le = body.size();
                lines.push_back(body.substr(ls, le - ls));
                ls = le + 1;
            }
            std::vector<std::vector<DirtyEvent>> events(lines.size());
            std::vector<std::string> labels(lines.size());
            std::vector<int> pp(lines.size(), 0); // +1 #if, -1 #endif, 2 #else/#elif
            for (size_t i = 0; i < lines.size(); ++i)
            {
                size_t b = 0;
                while (b < lines[i].size() && lines[i][b] == ' ')
                    ++b;
                if (b < lines[i].size() && lines[i][b] == '#')
                {
                    const std::string d = lines[i].substr(b);
                    if (startsWith(d, "#if"))
                        pp[i] = 1;
                    else if (startsWith(d, "#endif"))
                        pp[i] = -1;
                    else if (startsWith(d, "#el"))
                        pp[i] = 2;
                    else
                        return false;
                    continue;
                }
                if (!lineEvents(lines[i], fieldOn, events[i]))
                    return false;
                labels[i] = lineLabel(lines[i]);
            }
            std::map<std::string, Dirty> in;
            for (int round = 0;; ++round)
            {
                if (round > 64)
                    return false;
                bool changed = false;
                atSpills.clear();
                Dirty s;
                std::vector<bool> blocks; // the open blocks: true when it may be skipped
                int condBlocks = 0, ppDepth = 0;
                for (size_t i = 0; i < lines.size(); ++i)
                {
                    if (pp[i] == 1)
                        ++ppDepth;
                    else if (pp[i] == -1)
                        --ppDepth;
                    if (pp[i] != 0)
                        continue;
                    if (!labels[i].empty())
                        s.merge(in[labels[i]]);
                    for (const DirtyEvent &e : events[i])
                    {
                        switch (e.kind)
                        {
                        case DirtyEvent::Write:
                            if (e.local == 0)
                                s.g |= 1u << e.index;
                            else if (e.local == 1)
                                s.f |= 1u << e.index;
                            else if (e.local == 2)
                                s.v |= 1u << e.index;
                            else if (e.local == 3)
                                s.acc = true;
                            else
                                s.fcr = true;
                            break;
                        case DirtyEvent::Spill:
                            atSpills.push_back(s);
                            break;
                        case DirtyEvent::Reload:
                            if (condBlocks == 0 && ppDepth == 0)
                                s = Dirty{};
                            break;
                        case DirtyEvent::Goto:
                            changed = in[e.label].merge(s) || changed;
                            break;
                        case DirtyEvent::Open:
                            blocks.push_back(e.cond);
                            condBlocks += e.cond ? 1 : 0;
                            break;
                        case DirtyEvent::Close:
                            if (blocks.empty())
                                return false;
                            condBlocks -= blocks.back() ? 1 : 0;
                            blocks.pop_back();
                            break;
                        }
                    }
                }
                if (!blocks.empty() || ppDepth != 0)
                    return false;
                atSpills.push_back(s); // the end of the body
                if (!changed)
                    return true;
            }
        }
    }

    // Returns the function unchanged when it cannot be rewritten safely.
    std::string localizeGprs(const std::string &fn, const std::string &functionName, bool *localized)
    {
        if (localized)
            *localized = false;
        const std::string sig = "(uint8_t* rdram, R5900Context* ctx, PS2Runtime *runtime) {\n";
        const size_t sigPos = fn.find(sig);
        if (sigPos == std::string::npos)
            return fn;
        const size_t bodyStart = sigPos + sig.size();
        const size_t bodyEnd = fn.rfind("}\n");
        if (bodyEnd == std::string::npos || bodyEnd < bodyStart)
            return fn;
        const std::string body = fn.substr(bodyStart, bodyEnd - bodyStart);
        if (body.find("ctx->r[") != std::string::npos || body.find("ctx->r ") != std::string::npos ||
            body.find("PS2L_") != std::string::npos || body.find(" g[") != std::string::npos)
            return fn;

        // Pass 1: every use of ctx and every runtime-> call.
        struct GprRef
        {
            size_t nameStart; // start of the macro name
            size_t argStart;  // just after "(" (where "ctx" is)
            size_t indexEnd;  // just after the register number
            std::string name;
            int reg;
        };
        std::vector<GprRef> refs;
        std::set<int> used, written, vec;
        for (size_t p = body.find("ctx"); p != std::string::npos; p = body.find("ctx", p + 3))
        {
            if ((p > 0 && isIdentChar(body[p - 1])) || (p + 3 < body.size() && isIdentChar(body[p + 3])))
                continue;
            if (body.compare(p + 3, 2, "->") == 0)
                continue; // a field (ctx->r was excluded above)
            size_t paren = 0;
            const std::string name = enclosingCallName(body, p, &paren);
            const CtxUse use = classify(name);
            if (use == CtxUse::Unknown)
                return fn;
            if (use != CtxUse::Gpr)
                continue;
            // NAME(ctx, <digits> , or )
            if (paren + 1 != p)
                return fn;
            size_t q = p + 3;
            if (q >= body.size() || body[q] != ',')
                return fn;
            ++q;
            while (q < body.size() && body[q] == ' ')
                ++q;
            size_t d = q;
            while (d < body.size() && std::isdigit(static_cast<unsigned char>(body[d])))
                ++d;
            if (d == q || d >= body.size() || (body[d] != ',' && body[d] != ')'))
                return fn; // not a literal register number
            const int reg = std::stoi(body.substr(q, d - q));
            if (reg < 0 || reg > 31)
                return fn;
            refs.push_back({paren - name.size(), paren + 1, d, name, reg});
            if (reg == 0)
                continue;
            if (name == "GPR_VEC" || name == "SET_GPR_VEC")
                vec.insert(reg);
            used.insert(reg);
            if (startsWith(name, "SET_"))
                written.insert(reg);
        }
        for (size_t p = body.find("runtime->"); p != std::string::npos; p = body.find("runtime->", p + 9))
        {
            if (p > 0 && isIdentChar(body[p - 1]))
                continue;
            size_t e = p + 9;
            while (e < body.size() && isIdentChar(body[e]))
                ++e;
            const std::string name = body.substr(p, e - p);
            if (isSafeRuntimeCallWithoutCtx(name))
                continue;
            const CtxUse use = classify(name);
            if (use == CtxUse::Safe || use == CtxUse::Boundary)
                continue; // these receive ctx and were seen above (or, for Load/Store, read memory only)
            return fn;
        }
        // [legendia] A register also used as 128 bits stays local too: PS2L_VEC combines the local low half with the high
        // half in ctx, PS2L_SET_VEC writes both (ctx->r keeps the high half current at every point).
        std::set<int> local(used.begin(), used.end());
        (void)vec;
        std::set<int> localWritten;
        for (int r : written)
            if (local.count(r))
                localWritten.insert(r);

        // Pass 2: the register macros of the local registers.
        std::string out;
        out.reserve(body.size() + body.size() / 8);
        size_t last = 0;
        for (const GprRef &ref : refs)
        {
            if (!local.count(ref.reg))
                continue;
            const char *macro = localMacroFor(ref.name);
            if (!macro)
                return fn;
            out.append(body, last, ref.nameStart - last);
            out += macro;
            out += std::to_string(ref.reg);
            last = ref.indexEnd; // keeps ", value)" or ")"
        }
        out.append(body, last, std::string::npos);

        // Pass 2b: the FPU and VU0 registers (ctx->f[n], ctx->vu0_vf[n], ctx->vu0_acc, ctx->fcr31) as locals in the
        // same way, each kind only when every use of it has a literal index. Nothing that receives ctx without being a
        // boundary reads them (the VU0 flag helper writes vu0_mac_flags, FPU_SET_ACC writes f_acc, neither is local).
        struct FieldKind
        {
            const char *field;
            const char *local;
            bool indexed;
        };
        static const FieldKind kinds[] = {{"ctx->f[", "ps2l_f[", true},
                                          {"ctx->vu0_vf[", "ps2l_vf[", true},
                                          {"ctx->vu0_acc", "ps2l_acc", false},
                                          {"ctx->fcr31", "ps2l_fcr31", false}};
        std::set<int> fieldUsed[4];
        bool fieldOn[4] = {false, false, false, false};
        for (int k = 0; k < 4; ++k)
        {
            const std::string field = kinds[k].field;
            bool ok = true, any = false;
            for (size_t p = out.find(field); p != std::string::npos; p = out.find(field, p + field.size()))
            {
                if (p > 0 && isIdentChar(out[p - 1]))
                    continue;
                size_t q = p + field.size();
                if (kinds[k].indexed)
                {
                    size_t d = q;
                    while (d < out.size() && std::isdigit(static_cast<unsigned char>(out[d])))
                        ++d;
                    if (d == q || d >= out.size() || out[d] != ']')
                    {
                        ok = false;
                        break;
                    }
                    const int idx = std::stoi(out.substr(q, d - q));
                    if (idx < 0 || idx > 31)
                    {
                        ok = false;
                        break;
                    }
                    fieldUsed[k].insert(idx);
                }
                else if (q < out.size() && isIdentChar(out[q]))
                    continue; // a longer field name
                any = true;
            }
            if (ok && any)
            {
                fieldOn[k] = true;
                std::string replaced;
                size_t from = 0;
                for (size_t p = out.find(field); p != std::string::npos; p = out.find(field, p + field.size()))
                {
                    if (p > 0 && isIdentChar(out[p - 1]))
                        continue;
                    if (!kinds[k].indexed && p + field.size() < out.size() && isIdentChar(out[p + field.size()]))
                        continue;
                    replaced.append(out, from, p - from);
                    replaced += kinds[k].local;
                    from = p + field.size();
                }
                replaced.append(out, from, std::string::npos);
                out.swap(replaced);
            }
            else
                fieldUsed[k].clear();
        }
        if (local.empty() && !fieldOn[0] && !fieldOn[1] && !fieldOn[2] && !fieldOn[3])
            return fn;

        // Pass 3: line by line, the stores before and loads after the calls, the stores before every return.
        std::string res;
        res.reserve(out.size() + out.size() / 4);
        size_t lineStart = 0;
        int boundaries = 0;
        while (lineStart < out.size())
        {
            size_t lineEnd = out.find('\n', lineStart);
            if (lineEnd == std::string::npos)
                lineEnd = out.size();
            std::string line = out.substr(lineStart, lineEnd - lineStart);
            lineStart = lineEnd + 1;

            // A boundary call in this line?
            size_t callAt = std::string::npos;
            std::string callName;
            for (size_t p = line.find("ctx"); p != std::string::npos; p = line.find("ctx", p + 3))
            {
                if ((p > 0 && isIdentChar(line[p - 1])) || (p + 3 < line.size() && isIdentChar(line[p + 3])))
                    continue;
                if (line.compare(p + 3, 2, "->") == 0)
                    continue;
                size_t paren = 0;
                const std::string name = enclosingCallName(line, p, &paren);
                if (classify(name) == CtxUse::Boundary)
                {
                    if (callAt != std::string::npos)
                        return fn; // two calls in one line: not a shape handled here
                    callAt = paren - name.size();
                    callName = name;
                }
            }
            if (callAt != std::string::npos)
            {
                ++boundaries;
                // The call's closing parenthesis.
                int depth = 0;
                size_t close = std::string::npos;
                for (size_t i = callAt + callName.size(); i < line.size(); ++i)
                {
                    if (line[i] == '(')
                        ++depth;
                    else if (line[i] == ')' && --depth == 0)
                    {
                        close = i;
                        break;
                    }
                }
                if (close == std::string::npos)
                    return fn;
                const std::string call = line.substr(callAt, close + 1 - callAt);
                const std::string before = line.substr(0, callAt);
                const std::string after = line.substr(close + 1);
                // Shape 1: "<indent>if (!CALL) {"
                size_t ind = 0;
                while (ind < before.size() && before[ind] == ' ')
                    ++ind;
                const std::string indent = before.substr(0, ind);
                const std::string pre = before.substr(ind);
                if (pre == "if (!" && after == ") {")
                {
                    line = indent + "PS2L_SPILL(); ps2l_ok = " + call + "; PS2L_RELOAD();\n" + indent + "if (!ps2l_ok) {";
                }
                // Shape 2: "<indent>[(void)]CALL;<rest>"
                else if ((pre.empty() || pre == "(void)") && !after.empty() && after[0] == ';')
                {
                    line = indent + "PS2L_SPILL(); " + pre + call + "; PS2L_RELOAD();" + after.substr(1);
                }
                else
                    return fn;
            }

            // [legendia] The tail calls into another function (PS2X_TRANSFER_TO, PS2X_JUMP_TRANSFER) store them too.
            for (const char *t : {"PS2X_TRANSFER_TO(", "PS2X_JUMP_TRANSFER("})
            {
                const size_t tp = line.find(t);
                if (tp != std::string::npos && (tp == 0 || !isIdentChar(line[tp - 1])))
                    line.insert(tp, "PS2L_SPILL(); ");
            }
            // Every return stores the written registers first.
            std::string fixed;
            size_t from = 0;
            for (size_t p = line.find("return;"); p != std::string::npos; p = line.find("return;", p + 7))
            {
                if (p > 0 && isIdentChar(line[p - 1]))
                    continue;
                fixed.append(line, from, p - from);
                fixed += "{ PS2L_SPILL(); return; }";
                from = p + 7;
            }
            fixed.append(line, from, std::string::npos);
            res += fixed;
            res += '\n';
        }

        // [legendia] The block cycles as locals (ps2l_bc, ps2l_e8), handed to the runtime wherever it reads or changes
        // them: with the registers at every boundary and return (PS2L_SPILL / PS2L_RELOAD), around the checkpoint, the
        // runtime's loads and stores and exceptions (PS2L_CYC*), and through the memory paths' slow and DMAC paths
        // (PS2L_BC, ps2_runtime_macros.h). Every block's end was a load and two stores in the runtime object.
        // PS2X_RECOMP_NO_LOCAL_CYCLES=1 leaves them in the runtime.
        static const bool s_noLocalCycles = std::getenv("PS2X_RECOMP_NO_LOCAL_CYCLES") != nullptr;
        bool cycles = !s_noLocalCycles && cyclesLocalizable(res);
        if (cycles)
        {
            std::string body = res;
            replaceAll(body, "runtime->eeEndBlock(", "PS2L_END_BLOCK(");
            replaceAll(body, "runtime->eeAddCycles8(", "PS2L_ADD8(");
            replaceAll(body, "runtime->eeChargeCycles(", "PS2L_CHARGE(");
            replaceAll(body, "runtime->eeCheckpointDue(", "PS2L_CHECKPOINT(");
            bool ok = true;
            static const char *loads[][2] = {{"runtime->Load8", "uint8_t"}, {"runtime->Load16", "uint16_t"},
                                             {"runtime->Load32", "uint32_t"}, {"runtime->Load64", "uint64_t"}};
            for (const auto &l : loads)
                ok = ok && wrapCalls(body, l[0], std::string("PS2L_CYCV(") + l[1] + ", ");
            ok = ok && wrapCalls(body, "runtime->Load128", "PS2L_CYCQ(");
            for (const char *st : {"runtime->Store8", "runtime->Store16", "runtime->Store32", "runtime->Store64", "runtime->Store128",
                                   "runtime->SignalException"})
                ok = ok && wrapCalls(body, st, "PS2L_CYC0(");
            if (ok)
                res.swap(body);
            else
                cycles = false;
        }

        // The function, with its load at the top and the store at the end; the store and load sets as macros.
        std::string spill, reload;
        for (int r : localWritten)
            spill += " PS2L_STORE(" + std::to_string(r) + ");";
        for (int r : local)
            reload += " PS2L_LOAD(" + std::to_string(r) + ");";
        // The FPU and VU0 locals: stored and loaded whole (every used one counts as written).
        for (int k = 0; k < 4; ++k)
        {
            if (!fieldOn[k])
                continue;
            const std::string field = kinds[k].field, localName = kinds[k].local;
            if (kinds[k].indexed)
            {
                for (int i : fieldUsed[k])
                {
                    const std::string f = field + std::to_string(i) + "]", l = localName + std::to_string(i) + "]";
                    spill += " " + f + " = " + l + ";";
                    reload += " " + l + " = " + f + ";";
                }
            }
            else
            {
                spill += " " + field + " = " + localName + ";";
                reload += " " + localName + " = " + field + ";";
            }
        }
        if (cycles)
        {
            spill += " runtime->m_eeBlockCycles = ps2l_bc; runtime->m_eeBlockEighths = ps2l_e8;";
            reload += " ps2l_bc = runtime->m_eeBlockCycles; ps2l_e8 = runtime->m_eeBlockEighths;";
        }
        std::string result = fn.substr(0, sigPos);
        // The declaration line starts before sigPos: put the macros in front of it.
        const size_t declStart = fn.rfind('\n', sigPos) == std::string::npos ? 0 : fn.rfind('\n', sigPos) + 1;
        result = fn.substr(0, declStart);
        result += "#define PS2L_SPILL() do {" + spill + " } while (0)\n";
        result += "#define PS2L_RELOAD() do {" + reload + " } while (0)\n";
        if (cycles)
        {
            result += "#define PS2L_END_BLOCK(n) (ps2l_t8 = ps2l_e8 + (n), ps2l_e8 = 0u, ps2l_bc += ps2l_t8 >= 8u ? ps2l_t8 >> 3u : 1u, (void)0)\n";
            result += "#define PS2L_ADD8(n) (ps2l_e8 += (n), (void)0)\n";
            result += "#define PS2L_CHARGE(n) (ps2l_bc += (n), (void)0)\n";
            result += "#define PS2L_CHECKPOINT(...) (runtime->m_eeBlockCycles = ps2l_bc, ps2l_ck = runtime->eeCheckpointDue(__VA_ARGS__), "
                      "ps2l_bc = runtime->m_eeBlockCycles, ps2l_ck)\n";
            result += "#define PS2L_CYCV(T, E) (runtime->m_eeBlockCycles = ps2l_bc, ps2l_cv = static_cast<uint64_t>(E), "
                      "ps2l_bc = runtime->m_eeBlockCycles, static_cast<T>(ps2l_cv))\n";
            result += "#define PS2L_CYCQ(E) (runtime->m_eeBlockCycles = ps2l_bc, ps2l_cq = (E), ps2l_bc = runtime->m_eeBlockCycles, ps2l_cq)\n";
            result += "#define PS2L_CYC0(E) (runtime->m_eeBlockCycles = ps2l_bc, (E), ps2l_bc = runtime->m_eeBlockCycles, (void)0)\n";
            result += "#pragma push_macro(\"PS2L_BC\")\n#undef PS2L_BC\n#define PS2L_BC ps2l_bc\n";
        }
        result += fn.substr(declStart, bodyStart - declStart);
        result += "    uint64_t g[32]; // [legendia] registers " + std::to_string(local.size()) + " local (gpr_localizer.cpp)\n";
        result += "    bool ps2l_ok = false;\n    (void)ps2l_ok;\n";
        if (cycles)
            result += "    uint64_t ps2l_bc = 0, ps2l_cv = 0;\n    uint32_t ps2l_e8 = 0, ps2l_t8 = 0;\n    bool ps2l_ck = false;\n"
                      "    __m128i ps2l_cq = _mm_setzero_si128();\n    (void)ps2l_cv; (void)ps2l_t8; (void)ps2l_ck; (void)ps2l_cq;\n";
        if (fieldOn[0])
            result += "    float ps2l_f[32];\n";
        if (fieldOn[1])
            result += "    __m128 ps2l_vf[32];\n";
        if (fieldOn[2])
            result += "    __m128 ps2l_acc;\n";
        if (fieldOn[3])
            result += "    uint32_t ps2l_fcr31;\n";
        result += "    PS2L_RELOAD();\n";
        // [legendia] Each PS2L_SPILL() stores only the locals that can be dirty there (spillDirtySets).
        // PS2X_RECOMP_FULL_SPILL=1 keeps the whole set at every one.
        static const bool s_fullSpill = std::getenv("PS2X_RECOMP_FULL_SPILL") != nullptr;
        std::vector<Dirty> dirty;
        if (!s_fullSpill && spillDirtySets(res, fieldOn, dirty))
        {
            const std::string cyclesStore = cycles ? " runtime->m_eeBlockCycles = ps2l_bc; runtime->m_eeBlockEighths = ps2l_e8;" : "";
            auto storesFor = [&](const Dirty &d)
            {
                std::string st;
                for (int r : localWritten)
                    if (d.g & (1u << r))
                        st += " PS2L_STORE(" + std::to_string(r) + ");";
                for (int k = 0; k < 4; ++k)
                {
                    if (!fieldOn[k])
                        continue;
                    if (kinds[k].indexed)
                    {
                        const uint32_t bits = k == 0 ? d.f : d.v;
                        for (int i : fieldUsed[k])
                            if (bits & (1u << i))
                                st += std::string(" ") + kinds[k].field + std::to_string(i) + "] = " + kinds[k].local +
                                      std::to_string(i) + "];";
                    }
                    else if (k == 2 ? d.acc : d.fcr)
                        st += std::string(" ") + kinds[k].field + " = " + kinds[k].local + ";";
                }
                return "do {" + st + cyclesStore + " } while (0)";
            };
            std::string narrowed;
            narrowed.reserve(res.size() + res.size() / 4);
            size_t from = 0, n = 0;
            for (size_t p = res.find("PS2L_SPILL()"); p != std::string::npos; p = res.find("PS2L_SPILL()", p + 12))
            {
                narrowed.append(res, from, p - from);
                narrowed += storesFor(dirty[n++]);
                from = p + 12;
            }
            narrowed.append(res, from, std::string::npos);
            if (n + 1 == dirty.size())
            {
                result += narrowed;
                result += "    " + storesFor(dirty.back()) + ";\n";
            }
            else
            {
                result += res;
                result += "    PS2L_SPILL();\n";
            }
        }
        else
        {
            result += res;
            result += "    PS2L_SPILL();\n";
        }
        result += fn.substr(bodyEnd); // "}\n" and anything after
        result += "#undef PS2L_SPILL\n#undef PS2L_RELOAD\n";
        if (cycles)
            result += "#undef PS2L_END_BLOCK\n#undef PS2L_ADD8\n#undef PS2L_CHARGE\n#undef PS2L_CHECKPOINT\n#undef PS2L_CYCV\n#undef PS2L_CYCQ\n"
                      "#undef PS2L_CYC0\n#pragma pop_macro(\"PS2L_BC\")\n";
        (void)functionName;
        (void)boundaries;
        if (localized)
            *localized = true;
        return result;
    }
}
