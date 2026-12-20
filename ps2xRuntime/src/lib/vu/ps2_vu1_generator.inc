// [legendia] VU1 recompiler, traces written out as C++ (stage 3 and on), the built-in native traces attached, and the static closure of a
// microprogram image generated without running the game.
// Included inside struct Vu1Compiled (ps2_vu1_compiled.cpp); moved out of that file unchanged.

    // ---------------------------------------------------------------- stage 3: traces as C++
    // [legendia] PS2X_VU1_GEN=<dir> writes every compiled trace as a C++ function that calls the same ops with the
    // same (now constant) fields, in the same order, with a compiler barrier between ops so values still pass through
    // memory as in the op loop (no fusing or reordering across ops under /fp:fast). Copied to src/lib/vu/generated/
    // and rebuilt, the functions replace the op loop for traces whose (image hash, key) match.
    // PS2X_VU1_NATIVE=0 ignores them.
    static const char *fnName(Fn f)
    {
        static const std::unordered_map<Fn, const char *> names = []()
        {
            std::unordered_map<Fn, const char *> m;
#define VU1N(fn) m[&fn] = #fn;
#define VU1N_F(F, T, A) m[&opFmac<F, T, A>] = "opFmac<" #F "," #T "," #A ">";
#define VU1N_FT(F) VU1N_F(F, T_BC, false) VU1N_F(F, T_Q, false) VU1N_F(F, T_I, false) VU1N_F(F, T_VEC, false) \
                   VU1N_F(F, T_BC, true) VU1N_F(F, T_Q, true) VU1N_F(F, T_I, true) VU1N_F(F, T_VEC, true)
            VU1N_FT(F_ADD) VU1N_FT(F_SUB) VU1N_FT(F_MADD) VU1N_FT(F_MSUB) VU1N_FT(F_MUL) VU1N_FT(F_OPMSUB) VU1N_FT(F_OPMULA)
            m[&opMaxMin<true, T_BC>] = "opMaxMin<true,T_BC>";
            m[&opMaxMin<false, T_BC>] = "opMaxMin<false,T_BC>";
            m[&opMaxMin<true, T_Q>] = "opMaxMin<true,T_Q>";
            m[&opMaxMin<false, T_Q>] = "opMaxMin<false,T_Q>";
            m[&opMaxMin<true, T_I>] = "opMaxMin<true,T_I>";
            m[&opMaxMin<false, T_I>] = "opMaxMin<false,T_I>";
            m[&opMaxMin<true, T_VEC>] = "opMaxMin<true,T_VEC>";
            m[&opMaxMin<false, T_VEC>] = "opMaxMin<false,T_VEC>";
            m[&opFtoi<0>] = "opFtoi<0>";
            m[&opFtoi<1>] = "opFtoi<1>";
            m[&opFtoi<2>] = "opFtoi<2>";
            m[&opFtoi<3>] = "opFtoi<3>";
            m[&opItof<0>] = "opItof<0>";
            m[&opItof<1>] = "opItof<1>";
            m[&opItof<2>] = "opItof<2>";
            m[&opItof<3>] = "opItof<3>";
            VU1N(opAbs) VU1N(opCAcc) VU1N(opCFlagConst) VU1N(opCFlagRing) VU1N(opCQ) VU1N(opCStore) VU1N(opCVf)
            VU1N(opCVf4) VU1N(opCVi) VU1N(opClip) VU1N(opDIV) VU1N(opFCAND) VU1N(opFCEQ) VU1N(opFCGET) VU1N(opFCOR)
            VU1N(opFCSET) VU1N(opFMAND) VU1N(opFMEQ) VU1N(opFMOR) VU1N(opFSAND) VU1N(opFSEQ) VU1N(opFSOR)
            VU1N(opFlushKick) VU1N(opIADD) VU1N(opIADDI) VU1N(opIADDIU) VU1N(opIAND) VU1N(opIB) VU1N(opILW)
            VU1N(opILWR) VU1N(opIOR) VU1N(opISUB) VU1N(opISUBIU) VU1N(opISW) VU1N(opISWR) VU1N(opJR) VU1N(opLQ)
            VU1N(opLQD) VU1N(opLQI) VU1N(opMFIR) VU1N(opMOVE) VU1N(opMR32) VU1N(opMTIR) VU1N(opProgress) VU1N(opRSQRT)
            VU1N(opSQ) VU1N(opSQD) VU1N(opSQI) VU1N(opSQRT) VU1N(opSetI) VU1N(opTick) VU1N(opTickEnter) VU1N(opViConst)
            VU1N(opXGKICK) VU1N(opXITOP) VU1N(opXTOP)
#undef VU1N_FT
#undef VU1N_F
#undef VU1N
            return m;
        }();
        const auto it = names.find(f);
        return it == names.end() ? nullptr : it->second;
    }

    static std::string hexKey(uint64_t hash, const std::string &key)
    {
        static const char *digits = "0123456789abcdef";
        std::string out;
        out.reserve(17 + key.size() * 2);
        for (int i = 60; i >= 0; i -= 4)
            out.push_back(digits[(hash >> i) & 15u]);
        out.push_back('_');
        for (unsigned char c : key)
        {
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 15u]);
        }
        return out;
    }

    using NativeFn = void (*)(Exec &);
    struct NativeEntry
    {
        const char *key;
        NativeFn fn;
    };
#include "ps2_vu1_native5.inc"
#if __has_include("generated/vu1_native.inc")
#define VU1_NATIVE_BUILT 1
#define VU1_BARRIER() // [legendia] no longer a compiler barrier: with /fp:precise and no contraction, values may stay in registers across ops
#include "generated/vu1_native.inc"
#undef VU1_BARRIER
#ifndef VU1_NATIVE_STATUS_LIVE
#define VU1_NATIVE_STATUS_LIVE 0xFFFu // [legendia] traces generated before the status liveness: all of it is computed
#endif
#else
#define VU1_NATIVE_BUILT 0
#endif

    void attachNative(Trace &t, const std::string &key)
    {
        // [legendia] The generated traces carry the PC arithmetic (stage 5); the exact model runs the op loop.
        static const bool useNative = !(std::getenv("PS2X_VU1_NATIVE") && std::getenv("PS2X_VU1_NATIVE")[0] == '0') && !vuhf::exact();
#if VU1_NATIVE_BUILT
        static const std::unordered_map<std::string, NativeFn> table = []()
        {
            std::unordered_map<std::string, NativeFn> m;
            for (const NativeEntry &e : kNativeTraces)
                m.emplace(e.key, e.fn);
            return m;
        }();
        if (useNative && codeBytes == 0x4000u) // generated code assumes VU1's 16 KB (ps2_vu1_native5.inc)
        {
            const auto it = table.find(hexKey(curHash, key));
            if (it != table.end())
                t.native = it->second;
            else if (unitName[2] == '1')
            {
                // [legendia] Always said: VU1 code outside the statically translated set (an image the game loads
                // later, or an entry not found statically) runs translated at run time. Once per image, so the log
                // shows it without anyone having to ask for it (PS2X_VU1_IMAGE_DIR keeps the image itself).
                static std::unordered_set<uint64_t> s_reported;
                if (s_reported.size() < 64u && s_reported.insert(curHash).second)
                    std::fprintf(stderr, "[vu1] code outside the static translation: image %016llx, first trace %s "
                                         "(translated at run time; PS2X_VU1_IMAGE_DIR=<dir> saves the image)\n",
                                 static_cast<unsigned long long>(curHash), key.c_str());
            }
        }
#else
        (void)useNative;
#endif
        static const char *genDir = std::getenv("PS2X_VU1_GEN");
        if (genDir && !t.native)
        {
            // [legendia] A static closure generates its traces at its end, after the status liveness over all of them.
            if (genDeferred)
                genPending.push_back({&t, hexKey(curHash, key)});
            else
                generate(t, hexKey(curHash, key), genDir);
        }
    }
    std::vector<std::pair<Trace *, std::string>> genPending; // traces of the running static closure, to generate
    uint32_t genStatusLive = 0u;                             // status bits live at any program entry (all closures)
    uint32_t genSelfLoops = 0u;                              // [legendia] generated traces that loop on themselves

    // Generated traces so far (this run plus the built-in ones are distinct keys), written out whole on each new one.
    std::vector<std::pair<std::string, std::string>> genFns; // key, body
    bool genDeferred = false;                                // a static closure writes once at its end
    // [legendia] Stage 4: the generated function is the trace's own code, not a replay of the op loop. Cycles are
    // constants (c0 + k): the cycle counter is only written where hardware outside the VU reads it (PATH1 steps of
    // a running XGKICK, starting one, the end of the trace). Delayed results inside the trace go to local cells chosen
    // here (an op issued at cycle k writes cell k+1 or k+4, a commit at cycle k reads cell k), so they stay in
    // registers; only cells that cross the trace boundary use the ring: results still in flight when the trace
    // starts (cycles 0..4 when the entry state has pending writes) and results landing after its last cycle.
    // Each op is called through its template with those cells (FixA), the same code the op loop runs (RingA).
    // One trace's code for a generated function: its ops on the register locals, delayed results in cells named
    // <pfx>L<k> (or the ring where they cross the trace boundary), fallback ops between @SPILL@ and @RELOAD@ (filled in
    // by the caller with the function's registers), and the cycle counter written after the last op (unless the
    // trace ends draining an XGKICK, which writes it). ok false: an op has no native form (the trace stays on the
    // op loop).
    struct GenBody
    {
        std::string text;
        std::set<int> vfUsed, viUsed, vfWritten, viWritten;
        std::set<uint32_t> locals;
        bool flushes = false;
        bool ok = false;
    };
    GenBody genBody(const Trace &t, const std::string &pfx)
    {
        GenBody g;
        // Static cycle of every op, the trace's last cycle, and whether it ends by draining an XGKICK.
        std::vector<uint32_t> at(t.ops.size());
        uint32_t k = 0;
        for (size_t i = 0; i < t.ops.size(); ++i)
        {
            const Op &o = t.ops[i];
            at[i] = k;
            if (o.fn == opTick)
                k += o.imm;
            else if (o.fn == opTickEnter)
                k += o.imm + 1u;
            else if (o.fn == opFlushKick)
                g.flushes = true;
        }
        const uint32_t kEnd = k;
        const bool entryPending = !t.entry.pend.empty();
        auto cell = [&](uint32_t c) -> std::string
        {
            char b[64];
            if ((entryPending && c <= 4u) || c > kEnd)
                std::snprintf(b, sizeof(b), "&x.ring[(c0 + %uu) & 7u]", c);
            else
            {
                g.locals.insert(c);
                std::snprintf(b, sizeof(b), "&%sL%u", pfx.c_str(), c);
            }
            return b;
        };
        // [legendia] Stage 5 (ps2_vu1_native5.inc): every op as its own code on register locals; an op emit5 does
        // not handle runs its template on the state spilled to VU1State (marked here, filled in by the caller).
        Emit5 e;
        std::string &body = e.out;
        char line[512];
        // PATH1 steps not yet emitted: how many, and the cycle of the last one.
        // kickDeferred: a vu1KickStore since the last vu1Kick may have left counted cycles uncopied.
        uint32_t kickSteps = 0, kickLast = 0;
        bool kickDeferred = false;
        auto flushKick = [&]()
        {
            if (!kickSteps && !kickDeferred)
                return;
            std::snprintf(line, sizeof(line), "    vu1Kick(x, c0 + %uu, %uu);\n", kickLast, kickSteps);
            body += line;
            kickSteps = 0;
            kickDeferred = false;
        };
        for (size_t i = 0; i < t.ops.size(); ++i)
        {
            const Op &o = t.ops[i];
            const uint32_t c = at[i];
            if (o.fn == opTick || o.fn == opTickEnter)
            {
                if (o.imm)
                {
                    kickSteps += o.imm; // as vu1Ticks: cycles c + 1 .. c + imm
                    kickLast = c + o.imm;
                }
                continue;
            }
            if (o.fn == opProgress)
            {
                ++kickSteps;
                kickLast = c;
                continue;
            }
            // Ops that write VU data memory, or start or finish a transfer, see PATH1 where the cycle-by-cycle steps
            // would have left it (an op without a native form, which runs the op loop, too: below).
            if (o.fn == opCStore && kickSteps)
            {
                std::snprintf(line, sizeof(line), "    vu1KickStore(x, c0 + %uu, %uu, %s);\n", kickLast, kickSteps, cellRef(cell(c)).c_str());
                body += line;
                kickSteps = 0;
                kickDeferred = true;
            }
            if (o.fn == opFlushKick || o.fn == opXGKICK)
                flushKick();
            if (o.fn == opFlushKick)
            {
                std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n    opFlushKick(x, Op{});\n", c);
                body += line;
                continue;
            }
            const char *name = fnName(o.fn);
            if (!name)
                return g; // an op without a name: this trace stays on the op loop
            if (o.fn == opXGKICK)
            {
                std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n", c);
                body += line;
            }
            const std::string n = cell(c), a1 = cell(c + 1u), a4 = cell(c + 4u);
            if (emit5(e, o, n, a1, a4))
                continue;
            std::string tmpl = name;
            const size_t lt = tmpl.find('<');
            tmpl.insert(lt == std::string::npos ? tmpl.size() : lt, "_");
            e.usesFallback = true;
            e.resetNrm(); // the op loop may write any register or cell
            flushKick();
            body += "@SPILL@\n";
            std::snprintf(line, sizeof(line), "    %s(x, Op{nullptr, %u, %u, %u, %u, %u, %u, %u, %u, %uu}, FixA{%s, %s, %s, SC});\n",
                          tmpl.c_str(), o.a, o.b, o.c, o.d, o.e, o.vfm, o.vim, o.bk, o.imm, n.c_str(), a1.c_str(), a4.c_str());
            body += line;
            body += "@RELOAD@\n";
        }
        if (kickSteps)
        {
            std::snprintf(line, sizeof(line), "    vu1KickCount(x, c0 + %uu, %uu);\n", kickLast, kickSteps);
            body += line;
        }
        // The cycle counter after the last op (opFlushKick wrote it already).
        if (!g.flushes)
        {
            std::snprintf(line, sizeof(line), "    x.vu.m_cycle = c0 + %uu;\n", kEnd);
            body += line;
        }
        g.text = std::move(body);
        g.vfUsed = e.vfUsed;
        g.viUsed = e.viUsed;
        g.vfWritten = e.vfWritten;
        g.viWritten = e.viWritten;
        g.ok = true;
        return g;
    }

    // [legendia] The trace a statically known exit continues in (X_COND direction k, X_CONT k = 0), from the image's
    // traces: the same lookup key run() uses (keyOf of the exit pc and the exit state). nullptr when not compiled.
    const Trace *genSuccessor(const Trace &t, int k) const
    {
        if (!cur || !(t.exit == X_COND || (t.exit == X_CONT && k == 0)))
            return nullptr;
        State s = t.exitState;
        const auto it = cur->traces.find(keyOf(t.nextPc[k], s));
        return it == cur->traces.end() ? nullptr : it->second.get();
    }

    // [legendia] Stage 6: a trace and the traces it loops through as one function. The members are the traces that
    // reach the trace and are reached from it through statically known exits (its strongly connected component in
    // the graph of X_COND/X_CONT successors; a self-loop is a component of one). Each member is a block; an exit into
    // another member jumps there (goto) as long as run() would have started that trace next (its own check: the
    // budget end and PS2X_VU1_CMAXTRACES), so the registers stay in locals and run()'s dispatch is gone for the loop.
    // Any other exit writes the registers back and returns; when it leaves from a member other than the entry,
    // x.endPath names the branch directions from the entry to that member, which run() follows (next[k], looked up
    // as usual) before it handles the exit. The ops of every block, their order and their cycles are those of the
    // separate traces; results crossing a block boundary go through the ring at c0 + k as between two calls.
    void generate(const Trace &t, const std::string &key, const char *dir)
    {
        auto &fns = genFns;
        char line[512];
        // Members: reachable from t (breadth first, bounded) and reaching t back.
        std::vector<const Trace *> members{&t};
        {
            auto succs = [&](const Trace &a)
            {
                std::vector<const Trace *> v;
                for (int k = 0; k < 2; ++k)
                    if (const Trace *s = genSuccessor(a, k))
                        v.push_back(s);
                return v;
            };
            auto reaches = [&](const Trace *from, const Trace *to)
            {
                std::vector<const Trace *> stack{from};
                std::set<const Trace *> seen{from};
                while (!stack.empty() && seen.size() < 256u)
                {
                    const Trace *a = stack.back();
                    stack.pop_back();
                    for (const Trace *s : succs(*a))
                    {
                        if (s == to)
                            return true;
                        if (seen.insert(s).second)
                            stack.push_back(s);
                    }
                }
                return false;
            };
            std::vector<const Trace *> order{&t};
            std::set<const Trace *> seen{&t};
            for (size_t i = 0; i < order.size() && order.size() < 64u; ++i)
                for (const Trace *s : succs(*order[i]))
                    if (seen.insert(s).second)
                        order.push_back(s);
            const bool selfEdge = [&]()
            {
                for (const Trace *s : succs(t))
                    if (s == &t)
                        return true;
                return false;
            }();
            for (size_t i = 1; i < order.size(); ++i)
                if (reaches(order[i], &t))
                    members.push_back(order[i]);
            if (members.size() == 1u && !selfEdge)
                members.clear(); // not in a loop: a plain trace
            if (members.empty())
                members.push_back(&t);
        }
        // Bodies; a member without a native form (or ending in an XGKICK drain) leaves the component.
        std::vector<GenBody> bodies;
        for (size_t i = 0; i < members.size();)
        {
            GenBody g = genBody(*members[i], i == 0 ? std::string() : "B" + std::to_string(i) + "_");
            if (i == 0 && !g.ok)
                return; // the trace itself stays on the op loop
            if (i > 0 && (!g.ok || g.flushes))
            {
                members.erase(members.begin() + static_cast<std::ptrdiff_t>(i));
                bodies.clear();
                i = 0; // block names follow the member index: emit again
                continue;
            }
            bodies.push_back(std::move(g));
            ++i;
        }
        const size_t nm = members.size();
        auto memberIndex = [&](const Trace *s) -> int
        {
            for (size_t i = 0; i < nm; ++i)
                if (members[i] == s)
                    return static_cast<int>(i);
            return -1;
        };
        // Edges inside the component (from block i in direction k to block j), and the entry's paths to each block.
        bool loops = false;
        std::vector<std::array<int, 2>> edge(nm, {-1, -1});
        for (size_t i = 0; i < nm; ++i)
        {
            if (bodies[i].flushes)
                continue;
            for (int k = 0; k < 2; ++k)
                if (const Trace *s = genSuccessor(*members[i], k))
                    if ((edge[i][k] = memberIndex(s)) >= 0)
                        loops = true;
        }
        std::vector<std::vector<int>> path(nm);
        {
            std::vector<bool> reached(nm, false);
            reached[0] = true;
            std::vector<size_t> queue{0};
            for (size_t qi = 0; qi < queue.size(); ++qi)
                for (int k = 0; k < 2; ++k)
                {
                    const int j = edge[queue[qi]][k];
                    if (j >= 0 && !reached[static_cast<size_t>(j)])
                    {
                        reached[static_cast<size_t>(j)] = true;
                        path[static_cast<size_t>(j)] = path[queue[qi]];
                        path[static_cast<size_t>(j)].push_back(k);
                        queue.push_back(static_cast<size_t>(j));
                    }
                }
        }
        // Registers of all blocks: loaded where the function starts, written back where it returns, around a
        // fallback op all of them.
        std::set<int> vfUsed, viUsed, vfWritten, viWritten;
        for (const GenBody &g : bodies)
        {
            vfUsed.insert(g.vfUsed.begin(), g.vfUsed.end());
            viUsed.insert(g.viUsed.begin(), g.viUsed.end());
            vfWritten.insert(g.vfWritten.begin(), g.vfWritten.end());
            viWritten.insert(g.viWritten.begin(), g.viWritten.end());
        }
        std::string load, spill, reload, writeBack;
        for (int r : vfUsed)
        {
            std::snprintf(line, sizeof(line), "    __m128 v%d = n5Get(x.s.vf[%d]);\n    __m128 nv%d = vuhf::operand(v%d);\n", r, r, r, r);
            load += line;
            std::snprintf(line, sizeof(line), "    n5Put(x.s.vf[%d], v%d);\n", r, r);
            spill += line;
            if (vfWritten.count(r))
                writeBack += line;
            std::snprintf(line, sizeof(line), "    v%d = n5Get(x.s.vf[%d]);\n    nv%d = vuhf::operand(v%d);\n", r, r, r, r);
            reload += line;
        }
        for (int r : viUsed)
        {
            std::snprintf(line, sizeof(line), "    int32_t i%d = x.s.vi[%d];\n", r, r);
            load += line;
            std::snprintf(line, sizeof(line), "    x.s.vi[%d] = i%d;\n", r, r);
            spill += line;
            if (viWritten.count(r))
                writeBack += line;
            std::snprintf(line, sizeof(line), "    i%d = x.s.vi[%d];\n", r, r);
            reload += line;
        }
        load += "    __m128 acc = n5Get(x.s.acc);\n    __m128 nacc = vuhf::operand(acc);\n    int32_t bk = x.backup;\n    float q = x.s.q, ii = x.s.i;\n    uint32_t mac = x.s.mac, status = x.s.status, clip = x.s.clip;\n";
        const char *scalarsOut = "    n5Put(x.s.acc, acc);\n    x.backup = bk;\n    x.s.q = q;\n    x.s.i = ii;\n    x.s.mac = mac;\n    x.s.status = status;\n    x.s.clip = clip;\n";
        const char *scalarsIn = "    acc = n5Get(x.s.acc);\n    nacc = vuhf::operand(acc);\n    bk = x.backup;\n    q = x.s.q;\n    ii = x.s.i;\n    mac = x.s.mac;\n    status = x.s.status;\n    clip = x.s.clip;\n";
        spill += scalarsOut;
        reload += scalarsIn;
        writeBack += scalarsOut;
        std::string body;
        for (size_t i = 0; i < nm; ++i)
        {
            std::string b = bodies[i].text;
            for (size_t pos; (pos = b.find("@SPILL@\n")) != std::string::npos;)
                b.replace(pos, 8, spill);
            for (size_t pos; (pos = b.find("@RELOAD@\n")) != std::string::npos;)
                b.replace(pos, 9, reload);
            if (loops)
            {
                std::snprintf(line, sizeof(line), "blk%zu:\n", i);
                body += line;
            }
            body += b;
            const Trace &m = *members[i];
            for (int k = 0; k < 2; ++k)
            {
                const int j = edge[i][k];
                if (j < 0)
                    continue;
                const char *cond = m.exit == X_CONT ? "" : k == 1 ? "x.taken && " : "!x.taken && ";
                std::snprintf(line, sizeof(line),
                              "    if (%sx.selfLoop && x.vu.m_cycle + %uu + 0x20000u < x.budgetEnd)\n    {\n"
                              "        c0 = x.vu.m_cycle;\n        goto blk%d;\n    }\n",
                              cond, members[static_cast<size_t>(j)]->cycles, j);
                body += line;
            }
            if (i > 0)
            {
                std::snprintf(line, sizeof(line), "    {\n        static constexpr int8_t kPath[] = {");
                body += line;
                for (int k : path[i])
                {
                    std::snprintf(line, sizeof(line), "%d, ", k);
                    body += line;
                }
                body += "-1};\n        x.endPath = kPath;\n    }\n";
            }
            if (loops && i + 1 < nm)
                body += "    goto out;\n";
        }
        if (loops)
            body += "out:\n";
        body += writeBack;
        if (loops)
            genSelfLoops += 1u;
        std::string decl = std::string(loops ? "    uint64_t c0 = x.vu.m_cycle;\n" : "    const uint64_t c0 = x.vu.m_cycle;\n") +
                           "    float SC[4];\n    (void)SC;\n";
        for (size_t i = 0; i < nm; ++i)
        {
            const std::string pfx = i == 0 ? std::string() : "B" + std::to_string(i) + "_";
            for (uint32_t c : bodies[i].locals)
            {
                std::snprintf(line, sizeof(line), "    Cell %sL%u;\n", pfx.c_str(), c);
                decl += line;
            }
        }
        fns.emplace_back(key, decl + load + body);
        if (!genDeferred)
            writeGenerated(dir);
    }
    void writeGenerated(const char *dir)
    {
        auto &fns = genFns;
        const std::string path = std::string(dir) + "/vu1_native.inc";
        std::FILE *f = std::fopen(path.c_str(), "wb");
        if (!f)
            return;
        std::fprintf(f, "// Generated by PS2X_VU1_GEN (Vu1Compiled::generate, stage 5: register locals, ps2_vu1_native5.inc): %zu traces. Included inside struct Vu1Compiled.\n", fns.size());
        for (size_t i = 0; i < fns.size(); ++i)
            std::fprintf(f, "__attribute__((flatten)) static void nativeTrace%zu(Exec &x)\n{\n%s}\n", i, fns[i].second.c_str());
        std::fprintf(f, "static constexpr NativeEntry kNativeTraces[] = {\n");
        for (size_t i = 0; i < fns.size(); ++i)
            std::fprintf(f, "    {\"%s\", &nativeTrace%zu},\n", fns[i].first.c_str(), i);
        std::fprintf(f, "};\n");
        // The status bits a program can read at its entry: the rest of the status at a program end is not computed.
        std::fprintf(f, "#define VU1_NATIVE_STATUS_LIVE 0x%03Xu\n", genStatusLive);
        std::fclose(f);
    }

    // ---------------------------------------------------------------- phase 2: static closure
    // [legendia] Every trace a micro memory image can reach, found without running it: from each program entry (pc 0
    // and the pair after every E-bit end, with an empty pipeline) the same compiler follows both directions of every
    // conditional branch, continuations, the XGKICK states for 0..64 waited cycles (the state that many cycles later
    // is the exit state stepped that often, as run() computes it), and for JR every return point (the pair after a
    // BAL/JALR delay slot) with the JR trace's static exit state. Traces that hand over to the interpreter are counted
    // by pc and reason: those are what is not statically translated. PS2X_VU1_STATIC=1 runs it when an image is first
    // selected (with PS2X_VU1_GEN: written as C++ in one go).
    void staticClosure(VU &vu, const uint8_t *code)
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> entries{0u};
        std::vector<uint32_t> returns;
        for (uint32_t pc = 0; pc < codeBytes; pc += 8u)
        {
            const Decoded d = vu.decodeInstructionPair(code, pc);
            if (d.eBit && pc + 16u < codeBytes)
                entries.push_back(pc + 16u);
            if (!d.iBit)
            {
                const uint32_t op = d.lower >> 25u;
                if ((op == 0x21u || op == 0x25u) && pc + 16u < codeBytes) // BAL, JALR: link = the pair after the delay slot
                    returns.push_back(pc + 16u);
            }
        }
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        std::sort(returns.begin(), returns.end());
        returns.erase(std::unique(returns.begin(), returns.end()), returns.end());

        std::vector<Trace *> work;
        std::set<Trace *> seen;
        std::vector<Trace *> entryTraces;
        auto push = [&](Trace *t)
        {
            if (t && seen.insert(t).second)
                work.push_back(t);
        };
        for (const uint32_t e : entries)
        {
            State s0;
            Trace *t = lookup(vu, code, e, s0);
            if (t)
                entryTraces.push_back(t);
            push(t);
        }
        std::map<uint32_t, uint64_t> handoffs; // (pc << 8 | why)
        uint64_t jrTraces = 0, kickTraces = 0, ends = 0;
        while (!work.empty())
        {
            Trace *t = work.back();
            work.pop_back();
            switch (t->exit)
            {
            case X_COND:
                for (uint32_t k = 0; k < 2u; ++k)
                {
                    if (!t->next[k])
                        t->next[k] = lookup(vu, code, t->nextPc[k], t->exitState);
                    push(t->next[k]);
                }
                break;
            case X_CONT:
                if (!t->next[0])
                    t->next[0] = lookup(vu, code, t->nextPc[0], t->exitState);
                push(t->next[0]);
                break;
            case X_KICK:
            {
                ++kickTraces;
                if (!t->next[0])
                    t->next[0] = lookup(vu, code, t->nextPc[0], t->exitState);
                push(t->next[0]);
                if (t->kick.size() < 65u)
                    t->kick.assign(65u, nullptr);
                State S = t->exitState;
                std::vector<Op> dummy;
                for (uint32_t idx = 1; idx <= 64u; ++idx)
                {
                    uint32_t plain = 0;
                    step(S, dummy, plain);
                    if (!t->kick[idx])
                        t->kick[idx] = lookup(vu, code, t->nextPc[0], S);
                    push(t->kick[idx]);
                }
                break;
            }
            case X_JR:
                ++jrTraces;
                for (const uint32_t r : returns)
                {
                    bool known = false;
                    for (const auto &e : t->jr)
                        known = known || e.first == r;
                    Trace *nt = lookup(vu, code, r, t->exitState);
                    if (!known)
                        t->jr.push_back({r, nt});
                    push(nt);
                }
                break;
            case X_END:
                ++ends;
                break;
            default:
                ++handoffs[(t->nextPc[0] << 8) | t->handoffWhy];
                break;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[%s static] image=%016llx entries=%zu returns=%zu traces=%zu (jr %llu, kick %llu, end %llu) handoffs=%zu in %.0f ms\n",
                     unitName, static_cast<unsigned long long>(curHash), entries.size(), returns.size(), seen.size(),
                     static_cast<unsigned long long>(jrTraces), static_cast<unsigned long long>(kickTraces),
                     static_cast<unsigned long long>(ends), handoffs.size(), ms);
        for (const auto &e : handoffs)
            std::fprintf(stderr, "[%s static]   handoff pc=0x%04x why=%u traces=%llu\n", unitName, e.first >> 8, e.first & 0xFFu,
                         static_cast<unsigned long long>(e.second));
        std::string list;
        for (const uint32_t e : entries)
        {
            char b[16];
            std::snprintf(b, sizeof(b), " %x", e);
            list += b;
        }
        std::fprintf(stderr, "[%s static]   entries:%s\n", unitName, list.c_str());
        if (genDeferred)
            generateClosure(seen, entryTraces);
    }

    // [legendia] The traces of a static closure as C++, after the status liveness over the closure's graph: the bits
    // live at a trace's end are those its successors can read before they write them (both sides of a branch, the
    // continuation, every XGKICK wait state, every JR return point; at a program end any program's entry, since the
    // status carries over; a handoff to the interpreter keeps all). A fixpoint, since the graph has loops.
    static std::vector<uint32_t> opCycles(const std::vector<Op> &ops)
    {
        std::vector<uint32_t> cyc(ops.size());
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
        }
        return cyc;
    }
    static uint32_t traceEndCycle(const std::vector<Op> &ops)
    {
        uint32_t c = 0;
        for (const Op &o : ops)
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
        return c;
    }
    void generateClosure(const std::set<Trace *> &seen, const std::vector<Trace *> &entryTraces)
    {
        std::unordered_map<Trace *, std::array<uint8_t, 5>> ringNeedOf;
        std::unordered_map<Trace *, uint32_t> liveIn;
        for (Trace *t : seen)
            liveIn[t] = 0u;
        auto liveOutOf = [&](Trace *t, uint32_t entryUnion) -> uint32_t
        {
            auto in = [&](Trace *n) -> uint32_t
            {
                if (!n)
                    return 0xFFFu; // a successor not in the closure: assume it reads everything
                const auto it = liveIn.find(n);
                return it == liveIn.end() ? 0xFFFu : it->second;
            };
            switch (t->exit)
            {
            case X_COND:
                return in(t->next[0]) | in(t->next[1]);
            case X_CONT:
                return in(t->next[0]);
            case X_KICK:
            {
                if (t->kick.size() < 65u)
                    return 0xFFFu;
                uint32_t out = in(t->next[0]);
                for (uint32_t k = 1; k <= 64u; ++k)
                    out |= in(t->kick[k]);
                return out;
            }
            case X_JR:
            {
                if (t->jr.empty())
                    return 0xFFFu;
                uint32_t out = 0u;
                for (const auto &e : t->jr)
                    out |= in(e.second);
                return out;
            }
            case X_END:
                return entryUnion;
            default:
                return 0xFFFu;
            }
        };
        uint32_t entryUnion = 0u;
        for (bool changed = true; changed;)
        {
            changed = false;
            entryUnion = 0u;
            for (Trace *e : entryTraces)
                entryUnion |= liveIn[e];
            for (Trace *t : seen)
            {
                std::vector<Op> copy = t->ops;
                const uint32_t in = statusLiveness(copy, liveOutOf(t, entryUnion), false);
                if ((in | liveIn[t]) != liveIn[t])
                {
                    liveIn[t] |= in;
                    changed = true;
                }
            }
        }
        size_t statusFree = 0, fmacs = 0;
        static const char *genDir = std::getenv("PS2X_VU1_GEN");
        for (auto &[t, key] : genPending)
        {
            if (seen.count(t))
            {
                if (std::getenv("PS2X_VU1_LIVE_DEBUG"))
                    std::fprintf(stderr, "[live] pc=%04x exit=%u out=%03x in=%03x\n", t->pc, static_cast<unsigned>(t->exit),
                                 liveOutOf(t, entryUnion), liveIn[t]);
                uint8_t need[5] = {};
                statusLiveness(t->ops, liveOutOf(t, entryUnion), true, need);
                // MAC: the ring commits flagLiveness (at compile) left with W_MAC are read; cycle 4 with the
                // trace's own FMAC at 0 is not known (0x10).
                const std::vector<uint32_t> cyc = opCycles(t->ops);
                std::set<uint32_t> fmacCycles;
                for (size_t i = 0; i < t->ops.size(); ++i)
                    if (isFmac(t->ops[i].fn))
                        fmacCycles.insert(cyc[i]);
                uint8_t mac[5] = {};
                for (size_t i = 0; i < t->ops.size(); ++i)
                    if (t->ops[i].fn == opCFlagRing && cyc[i] <= 4u)
                        mac[cyc[i]] |= (cyc[i] >= 4u && fmacCycles.count(0u)) ? 0x10u : ((t->ops[i].a & W_MAC) ? 1u : 0u);
                auto &rn = ringNeedOf[t];
                for (uint32_t k = 0; k < 5u; ++k)
                    rn[k] = static_cast<uint8_t>(need[k] | (mac[k] ? (mac[k] & 0x10u ? 0x10u : 0x20u) : 0u));
            }
        }
        // [legendia] FMACs whose result lands after their trace ends (in the ring, committed by the next trace): their
        // flags are needed only as far as every successor's commit at that cycle needs them (ringNeedOf: bits 0..3
        // status flags, 0x20 MAC, 0x10 not known). Unknown successors (a handoff, a program end, a missing trace)
        // keep all flags, as before.
        size_t ringFmacs = 0, ringFree = 0;
        for (auto &[t, key] : genPending)
        {
            if (!seen.count(t))
                continue;
            std::vector<Trace *> succ;
            bool known = true;
            switch (t->exit)
            {
            case X_COND:
                succ = {t->next[0], t->next[1]};
                break;
            case X_CONT:
                succ = {t->next[0]};
                break;
            case X_KICK:
                if (t->kick.size() < 65u)
                    known = false;
                else
                {
                    succ.push_back(t->next[0]);
                    for (uint32_t k = 1; k <= 64u; ++k)
                        succ.push_back(t->kick[k]);
                }
                break;
            case X_JR:
                if (t->jr.empty())
                    known = false;
                for (const auto &e : t->jr)
                    succ.push_back(e.second);
                break;
            default:
                known = false;
                break;
            }
            for (Trace *n : succ)
                if (!n || !ringNeedOf.count(n))
                    known = false;
            const std::vector<uint32_t> cyc = opCycles(t->ops);
            const uint32_t kEnd = traceEndCycle(t->ops);
            for (size_t i = 0; i < t->ops.size(); ++i)
            {
                Op &o = t->ops[i];
                if (!isFmac(o.fn) || cyc[i] + 4u <= kEnd)
                    continue;
                ++ringFmacs;
                const uint32_t k = cyc[i] + 4u - kEnd;
                if (!known || k > 4u)
                    continue;
                uint8_t n = 0;
                for (Trace *s : succ)
                    n |= ringNeedOf[s][k];
                if (n & 0x10u)
                    continue;
                ++ringFree;
                if (!(n & 0x20u))
                    o.e |= 1u;
                if ((n & 0xFu) == 0u)
                    o.e |= 2u;
                else
                    o.e |= static_cast<uint8_t>((~n & 0xFu) << 2);
            }
        }
        for (auto &[t, key] : genPending)
            if (seen.count(t))
                for (const Op &o : t->ops)
                    if (isFmac(o.fn))
                    {
                        ++fmacs;
                        statusFree += (o.e & 2u) ? 1u : 0u;
                    }
        // [legendia] Generation after the liveness of every trace: a function with loops takes in its successors'
        // ops, which must already carry their flags (generating in the same pass left later ones with all flags).
        for (auto &[t, key] : genPending)
            generate(*t, key, genDir);
        genPending.clear();
        genStatusLive |= entryUnion;
        std::fprintf(stderr, "[%s static gen] status live at program entries: 0x%03x; FMACs without status: %zu of %zu; "
                             "landing in the next trace: %zu, flags from the successors: %zu\n", unitName,
                     entryUnion, statusFree, fmacs, ringFmacs, ringFree);
    }

    // [legendia] Phase 2, generation without running the game's microcode: the micro memory images are rebuilt from
    // the ELF itself (chains of VIF MPG uploads stored in its data: an MPG code after a NOP, its pairs mostly NOP in
    // the upper half, consecutive MPGs within 16 bytes form one image over a zeroed 16 KB), each image's static
    // closure is compiled and every trace is written as C++ (PS2X_VU1_STATIC_GEN=<dir>, PS2X_VU1_STATIC_ELF=<elf>).
    void generateFromElf(VU &vu, const char *elfPath, const char *outDir)
    {
        std::vector<uint8_t> elf;
        if (std::FILE *f = std::fopen(elfPath, "rb"))
        {
            std::fseek(f, 0, SEEK_END);
            elf.resize(static_cast<size_t>(std::ftell(f)));
            std::fseek(f, 0, SEEK_SET);
            if (std::fread(elf.data(), 1, elf.size(), f) != elf.size())
                elf.clear();
            std::fclose(f);
        }
        auto word = [&](size_t off) -> uint32_t
        {
            uint32_t v = 0u;
            if (off + 4u <= elf.size())
                std::memcpy(&v, elf.data() + off, 4u);
            return v;
        };
        std::vector<std::vector<uint8_t>> images;
        size_t chainEnd = 0;
        for (size_t off = 4; off + 12u <= elf.size(); off += 8u)
        {
            const uint32_t code = word(off);
            if (((code >> 24u) & 0x7Fu) != 0x4Au || word(off - 4u) != 0u)
                continue;
            const uint32_t num = ((code >> 16u) & 0xFFu) ? ((code >> 16u) & 0xFFu) : 256u;
            const uint32_t addr = (code & 0xFFFFu) * 8u;
            const size_t data = off + 4u;
            if (addr + num * 8u > codeBytes || data + num * 8u > elf.size())
                continue;
            uint32_t nops = 0;
            for (uint32_t i = 0; i < num; ++i)
                nops += (word(data + i * 8u + 4u) & 0x7FFu) == 0x2FFu ? 1u : 0u;
            if (nops * 4u < num)
                continue;
            if (images.empty() || off > chainEnd + 16u)
                images.emplace_back(codeBytes, uint8_t{0});
            std::memcpy(images.back().data() + addr, elf.data() + data, num * 8u);
            chainEnd = data + num * 8u;
        }
        std::fprintf(stderr, "[%s static gen] %s: %zu microcode image(s)\n", unitName, elfPath, images.size());
        genDeferred = true;
        for (auto &image : images)
        {
            selectCode(image.data(), codeBytes);
            staticClosure(vu, image.data());
        }
        genDeferred = false;
        writeGenerated(outDir);
        std::fprintf(stderr, "[%s static gen] wrote %zu traces to %s/vu1_native.inc (%u with loops)\n", unitName, genFns.size(), outDir, genSelfLoops);
    }

    Trace *lookup(VU &vu, const uint8_t *code, uint32_t pc, const State &S)
    {
        State k = S;
        const std::string key = keyOf(pc, k);
        auto it = cur->traces.find(key);
        if (it != cur->traces.end())
            return it->second.get();
        return compile(vu, code, pc, S);
    }
