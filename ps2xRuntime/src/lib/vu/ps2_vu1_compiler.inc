// [legendia] VU1 recompiler, the compiler: a microprogram's instruction pairs into a trace of ops over the abstract pipeline state, and the
// liveness of the MAC, clip and status flags.
// Included inside struct Vu1Compiled (ps2_vu1_compiled.cpp); moved out of that file unchanged.

    // ---------------------------------------------------------------- compiler
    static uint8_t stallOf(const State &S, const Decoded &d)
    {
        uint32_t r = 0;
        const VU::InstructionUsage *usages[2] = {&d.upperUsage, &d.lowerUsage};
        for (const VU::InstructionUsage *u : usages)
        {
            for (uint32_t k = 0; k < u->vfReadCount; ++k)
            {
                const VU::VfAccess &a = u->vfRead[k];
                for (uint32_t c = 0; c < 4u; ++c)
                    if (a.lanes & laneBit(c))
                        r = std::max<uint32_t>(r, S.vfReady[a.reg][c]);
            }
            for (uint32_t bits = u->viRead & 0xFFFEu; bits != 0u; bits &= bits - 1u)
                r = std::max<uint32_t>(r, S.viReady[__builtin_ctz(bits)]);
            for (uint32_t c = 0; c < 4u; ++c)
                if (u->accRead & laneBit(c))
                    r = std::max<uint32_t>(r, S.accReady[c]);
        }
        if (d.lowerUsage.pipeline == VU::PipelineFdiv && S.fdivValid)
            r = std::max<uint32_t>(r, S.fdivReady);
        if (d.lowerUsage.pipeline == VU::PipelineEfu)
            r = std::max<uint32_t>(r, S.efuRes);
        if (d.lowerUsage.waitQ && S.fdivValid)
            r = std::max<uint32_t>(r, S.fdivReady);
        return static_cast<uint8_t>(r);
    }

    static void emit(std::vector<Op> &ops, Fn fn, Op o)
    {
        o.fn = fn;
        ops.push_back(o);
    }
    static void emit(std::vector<Op> &ops, Fn fn) { emit(ops, fn, Op()); }
    static void flushTicks(std::vector<Op> &ops, uint32_t &plain)
    {
        if (plain)
        {
            Op o;
            o.imm = plain;
            emit(ops, opTick, o);
            plain = 0;
        }
    }
    // One cycle boundary: commits landing there (in commitReadyPipelines' order), PATH1's step, then shift.
    static void step(State &S, std::vector<Op> &ops, uint32_t &plain)
    {
        std::vector<const Pend *> landing;
        for (const Pend &p : S.pend)
            if (p.land == 1u)
                landing.push_back(&p);
        std::sort(landing.begin(), landing.end(), [](const Pend *a, const Pend *b)
                  { return a->kind != b->kind ? a->kind < b->kind : a->seq < b->seq; });
        const bool qCommit = S.fdivValid && S.fdivReady <= 1u;
        std::vector<Op> commits;
        bool qDone = false;
        auto emitQ = [&]()
        {
            if (qCommit && !qDone)
            {
                emit(commits, opCQ);
                qDone = true;
            }
        };
        for (const Pend *p : landing)
        {
            if (p->kind != K_FLAG)
                emitQ();
            Op o;
            switch (p->kind)
            {
            case K_FLAG:
                if (p->sub)
                {
                    o.a = p->wr & (W_MAC | W_STATUS | W_CLIP);
                    if (o.a)
                        emit(commits, opCFlagRing, o);
                }
                else
                {
                    o.a = p->wr & (W_STICKY | W_CLIP);
                    o.imm = p->imm;
                    if (o.a)
                        emit(commits, opCFlagConst, o);
                }
                break;
            case K_STORE:
                emit(commits, opCStore);
                break;
            case K_VF:
                if (p->lanes)
                {
                    o.a = p->reg;
                    o.b = p->lanes;
                    o.c = p->sub;
                    emit(commits, p->lanes == 0xFu ? opCVf4 : opCVf, o);
                }
                break;
            case K_VI:
                if (p->lanes)
                {
                    o.a = p->reg;
                    o.c = p->sub;
                    emit(commits, opCVi, o);
                }
                break;
            case K_ACC:
                if (p->lanes)
                {
                    o.b = p->lanes;
                    emit(commits, opCAcc, o);
                }
                break;
            }
        }
        emitQ();
        if (commits.empty())
            ++plain;
        else
        {
            Op o;
            o.imm = plain;
            emit(ops, opTickEnter, o);
            plain = 0;
            ops.insert(ops.end(), commits.begin(), commits.end());
            emit(ops, opProgress);
        }
        // shift
        size_t w = 0;
        for (size_t r = 0; r < S.pend.size(); ++r)
        {
            if (S.pend[r].land <= 1u)
                continue;
            S.pend[w] = S.pend[r];
            --S.pend[w].land;
            ++w;
        }
        S.pend.resize(w);
        for (auto &reg : S.vfReady)
            for (uint8_t &v : reg)
                v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        for (uint8_t &v : S.viReady)
            v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        for (uint8_t &v : S.accReady)
            v = v ? static_cast<uint8_t>(v - 1u) : 0u;
        if (S.fdivValid)
        {
            if (S.fdivReady <= 1u)
                S.fdivValid = S.fdivReady = 0u;
            else
                --S.fdivReady;
        }
        S.efuRes = S.efuRes ? static_cast<uint8_t>(S.efuRes - 1u) : 0u;
    }
    static void advance(State &S, std::vector<Op> &ops, uint32_t &plain, uint32_t n)
    {
        for (uint32_t i = 0; i < n; ++i)
            step(S, ops, plain);
    }
    static bool pending(const State &S) { return !S.pend.empty() || S.fdivValid; }

    static void addPend(State &S, Pend p)
    {
        p.seq = S.nextSeq++;
        S.pend.push_back(p);
    }
    static void addVf(State &S, uint8_t reg, uint8_t lanes, uint8_t unit)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_VF && p.reg == reg)
                p.lanes &= static_cast<uint8_t>(~lanes);
        Pend p;
        p.land = 4;
        p.kind = K_VF;
        p.reg = reg;
        p.lanes = lanes;
        p.sub = unit;
        addPend(S, p);
    }
    static void addVi(State &S, uint8_t reg, uint8_t land)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_VI && p.reg == reg)
                p.lanes = 0;
        Pend p;
        p.land = land;
        p.kind = K_VI;
        p.reg = reg;
        p.lanes = 1;
        p.sub = land == 1u ? 0u : 1u;
        addPend(S, p);
    }
    static void addAcc(State &S, uint8_t lanes)
    {
        for (Pend &p : S.pend)
            if (p.kind == K_ACC)
                p.lanes &= static_cast<uint8_t>(~lanes);
        Pend p;
        p.land = 1;
        p.kind = K_ACC;
        p.lanes = lanes;
        addPend(S, p);
    }
    static void addFlag(State &S, uint8_t wr, bool fromRing, uint32_t imm)
    {
        Pend p;
        p.land = 4;
        p.kind = K_FLAG;
        p.wr = wr;
        p.sub = fromRing ? 1u : 0u;
        p.imm = imm;
        addPend(S, p);
    }
    static void addStore(State &S)
    {
        Pend p;
        p.land = 1;
        p.kind = K_STORE;
        addPend(S, p);
    }

    struct PairResult
    {
        uint8_t stall = 0;
        bool ended = false;
        uint8_t branch = BR_NONE;
        uint32_t target = 0;
    };

    // Upper instruction: op + abstract flag entry. Returns false when unsupported.
    static bool emitUpper(const Decoded &d, State &P, std::vector<Op> &ops)
    {
        const uint32_t u = d.upper;
        const uint8_t op = static_cast<uint8_t>(u & 0x3Fu);
        Op o;
        o.a = DEST(u);
        o.b = FS(u);
        o.c = FT(u);
        o.d = static_cast<uint8_t>(u & 3u);
        o.vfm = d.upperUsage.vfWrite.reg != 0u ? 1u : 0u;
        Fn fn = nullptr;
        bool fmacFlags = false;
        if (op < 0x30u)
        {
            static const Fn bcTable[7] = {
                opFmac<F_ADD, T_BC, false>, opFmac<F_SUB, T_BC, false>, opFmac<F_MADD, T_BC, false>,
                opFmac<F_MSUB, T_BC, false>, opMaxMin<true, T_BC>, opMaxMin<false, T_BC>, opFmac<F_MUL, T_BC, false>};
            if (op < 0x1Cu)
            {
                fn = bcTable[op >> 2];
                fmacFlags = (op >> 2) != 4u && (op >> 2) != 5u;
            }
            else
            {
                fmacFlags = true;
                switch (op)
                {
                case 0x1C: fn = opFmac<F_MUL, T_Q, false>; break;
                case 0x1D: fn = opMaxMin<true, T_I>; fmacFlags = false; break;
                case 0x1E: fn = opFmac<F_MUL, T_I, false>; break;
                case 0x1F: fn = opMaxMin<false, T_I>; fmacFlags = false; break;
                case 0x20: fn = opFmac<F_ADD, T_Q, false>; break;
                case 0x21: fn = opFmac<F_MADD, T_Q, false>; break;
                case 0x22: fn = opFmac<F_ADD, T_I, false>; break;
                case 0x23: fn = opFmac<F_MADD, T_I, false>; break;
                case 0x24: fn = opFmac<F_SUB, T_Q, false>; break;
                case 0x25: fn = opFmac<F_MSUB, T_Q, false>; break;
                case 0x26: fn = opFmac<F_SUB, T_I, false>; break;
                case 0x27: fn = opFmac<F_MSUB, T_I, false>; break;
                case 0x28: fn = opFmac<F_ADD, T_VEC, false>; break;
                case 0x29: fn = opFmac<F_MADD, T_VEC, false>; break;
                case 0x2A: fn = opFmac<F_MUL, T_VEC, false>; break;
                case 0x2B: fn = opMaxMin<true, T_VEC>; fmacFlags = false; break;
                case 0x2C: fn = opFmac<F_SUB, T_VEC, false>; break;
                case 0x2D: fn = opFmac<F_MSUB, T_VEC, false>; break;
                case 0x2E: fn = opFmac<F_OPMSUB, T_VEC, false>; break;
                case 0x2F: fn = opMaxMin<false, T_VEC>; fmacFlags = false; break;
                default: return false;
                }
            }
        }
        else if (op >= 0x3Cu)
        {
            const uint8_t sp = static_cast<uint8_t>((u & 3u) | ((u >> 4) & 0x7Cu));
            fmacFlags = true;
            if (sp <= 0x0Fu)
            {
                static const Fn accBc[4] = {opFmac<F_ADD, T_BC, true>, opFmac<F_SUB, T_BC, true>,
                                            opFmac<F_MADD, T_BC, true>, opFmac<F_MSUB, T_BC, true>};
                fn = accBc[sp >> 2];
            }
            else if (sp <= 0x13u)
            {
                static const Fn t[4] = {opItof<0>, opItof<1>, opItof<2>, opItof<3>};
                fn = t[sp & 3u];
                fmacFlags = false;
            }
            else if (sp <= 0x17u)
            {
                static const Fn t[4] = {opFtoi<0>, opFtoi<1>, opFtoi<2>, opFtoi<3>};
                fn = t[sp & 3u];
                fmacFlags = false;
            }
            else if (sp <= 0x1Bu)
                fn = opFmac<F_MUL, T_BC, true>;
            else
            {
                switch (sp)
                {
                case 0x1C: fn = opFmac<F_MUL, T_Q, true>; break;
                case 0x1D: fn = opAbs; fmacFlags = false; break;
                case 0x1E: fn = opFmac<F_MUL, T_I, true>; break;
                case 0x1F: fn = opClip; fmacFlags = false; break;
                case 0x20: fn = opFmac<F_ADD, T_Q, true>; break;
                case 0x21: fn = opFmac<F_MADD, T_Q, true>; break;
                case 0x22: fn = opFmac<F_ADD, T_I, true>; break;
                case 0x23: fn = opFmac<F_MADD, T_I, true>; break;
                case 0x24: fn = opFmac<F_SUB, T_Q, true>; break;
                case 0x25: fn = opFmac<F_MSUB, T_Q, true>; break;
                case 0x26: fn = opFmac<F_SUB, T_I, true>; break;
                case 0x27: fn = opFmac<F_MSUB, T_I, true>; break;
                case 0x28: fn = opFmac<F_ADD, T_VEC, true>; break;
                case 0x29: fn = opFmac<F_MADD, T_VEC, true>; break;
                case 0x2A: fn = opFmac<F_MUL, T_VEC, true>; break;
                case 0x2C: fn = opFmac<F_SUB, T_VEC, true>; break;
                case 0x2D: fn = opFmac<F_MSUB, T_VEC, true>; break;
                case 0x2E: fn = opFmac<F_OPMULA, T_VEC, true>; break;
                case 0x2F:
                case 0x30: return true; // NOP
                default: return false;
                }
            }
            if (fn == opClip)
            {
                emit(ops, fn, o);
                addFlag(P, W_CLIP, true, 0u);
                return true;
            }
        }
        else
            return false;
        emit(ops, fn, o);
        if (fmacFlags && o.a != 0u)
            addFlag(P, W_MAC | W_STATUS, true, 0u);
        return true;
    }

    static uint8_t branchMode(const State &P, uint8_t reg)
    {
        if (reg == 0u)
            return 0u;
        if (P.backupValid && P.backupReg == reg)
            return 1u;
        return 2u;
    }

    // Lower instruction: op + abstract side effects (stores, flag entries, FDIV). vim/bk/vfm come from the caller.
    static bool emitLower(const Decoded &d, uint32_t pc, State &P, std::vector<Op> &ops, PairResult &res,
                          bool delaySlot, Op base, uint32_t pcMask)
    {
        const uint32_t l = d.lower;
        if (l == 0u || l == 0x8000033Cu)
            return true;
        const uint8_t opHi = static_cast<uint8_t>((l >> 25) & 0x7Fu);
        Op o = base;
        const int16_t imm11 = IMM11(l);
        const uint32_t branchTarget = (pc + 8u + static_cast<uint32_t>(static_cast<int32_t>(imm11) * 8)) & pcMask;
        auto isBranch = [](uint8_t h) { return h == 0x20 || h == 0x21 || h == 0x24 || h == 0x25 || h == 0x28 || h == 0x29 || (h >= 0x2C && h <= 0x2F); };
        if (delaySlot && isBranch(opHi))
            return false;
        const uint16_t imm12 = static_cast<uint16_t>((((l >> 21) & 0x1u) << 11) | (l & 0x7FFu));
        switch (opHi)
        {
        case 0x00: o.a = FT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opLQ, o); return true;
        case 0x01: o.b = FS(l); o.a = VIT(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opSQ, o); addStore(P); return true;
        case 0x04: o.a = VIT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opILW, o); return true;
        case 0x05: o.a = VIT(l); o.b = VIS(l); o.c = DEST(l); o.imm = static_cast<uint16_t>(imm11); emit(ops, opISW, o); addStore(P); return true;
        case 0x08:
        case 0x09:
        {
            const int16_t imm = static_cast<int16_t>((static_cast<int16_t>(l & 0x7FF)) | ((l >> 10) & 0x7800));
            o.a = VIT(l);
            o.b = VIS(l);
            o.imm = static_cast<uint16_t>(imm);
            emit(ops, opHi == 0x08 ? opIADDIU : opISUBIU, o);
            return true;
        }
        case 0x10: o.imm = l & 0xFFFFFFu; emit(ops, opFCEQ, o); return true;
        case 0x11:
            o.imm = l & 0xFFFFFFu;
            emit(ops, opFCSET, o);
            for (Pend &p : P.pend)
                if (p.kind == K_FLAG && p.land == 4u)
                    p.wr &= static_cast<uint8_t>(~W_CLIP);
            addFlag(P, W_CLIP, false, l & 0xFFFFFFu);
            return true;
        case 0x12: o.imm = l & 0xFFFFFFu; emit(ops, opFCAND, o); return true;
        case 0x13: o.imm = l & 0xFFFFFFu; emit(ops, opFCOR, o); return true;
        case 0x14: o.imm = imm12; emit(ops, opFSEQ, o); return true;
        case 0x15:
            for (Pend &p : P.pend)
                if (p.kind == K_FLAG && p.land == 4u)
                    p.wr &= static_cast<uint8_t>(~W_STATUS);
            addFlag(P, W_STICKY, false, imm12 & 0xFC0u);
            return true;
        case 0x16: o.imm = imm12; emit(ops, opFSAND, o); return true;
        case 0x17: o.imm = imm12; emit(ops, opFSOR, o); return true;
        case 0x18: o.b = VIS(l); emit(ops, opFMEQ, o); return true;
        case 0x1A: o.b = VIS(l); emit(ops, opFMAND, o); return true;
        case 0x1B: o.b = VIS(l); emit(ops, opFMOR, o); return true;
        case 0x1C: emit(ops, opFCGET, o); return true;
        case 0x20:
            res.branch = BR_ALWAYS;
            res.target = branchTarget;
            return true;
        case 0x21:
            o.imm = (pc + 16u) / 8u;
            if (o.vim || o.bk)
                emit(ops, opViConst, o);
            res.branch = BR_ALWAYS;
            res.target = branchTarget;
            return true;
        case 0x24:
        case 0x25:
            o.b = VIS(l);
            o.d = branchMode(P, VIS(l));
            o.imm = (pc + 16u) / 8u;
            if (opHi == 0x24)
                o.vim = 0;
            emit(ops, opJR, o);
            res.branch = BR_JR;
            return true;
        case 0x28:
        case 0x29:
        case 0x2C:
        case 0x2D:
        case 0x2E:
        case 0x2F:
            o.b = VIS(l);
            o.a = VIT(l);
            o.d = branchMode(P, VIS(l));
            o.e = branchMode(P, VIT(l));
            o.c = opHi;
            emit(ops, opIB, o);
            res.branch = BR_COND;
            res.target = branchTarget;
            return true;
        case 0x40:
            break;
        default:
            return false;
        }
        const uint8_t funct = static_cast<uint8_t>(l & 0x3Fu);
        switch (funct)
        {
        case 0x30: o.b = VIS(l); o.c = VIT(l); emit(ops, opIADD, o); return true;
        case 0x31: o.b = VIS(l); o.c = VIT(l); emit(ops, opISUB, o); return true;
        case 0x32:
            o.b = VIS(l);
            o.imm = static_cast<uint16_t>(static_cast<int16_t>(static_cast<int32_t>((l >> 6) & 0x1F) << 27 >> 27));
            emit(ops, opIADDI, o);
            return true;
        case 0x34: o.b = VIS(l); o.c = VIT(l); emit(ops, opIAND, o); return true;
        case 0x35: o.b = VIS(l); o.c = VIT(l); emit(ops, opIOR, o); return true;
        case 0x3C:
        case 0x3D:
        case 0x3E:
        case 0x3F:
            break;
        default:
            return false;
        }
        const uint8_t f2 = static_cast<uint8_t>((l & 0x3u) | ((l >> 4) & 0x7Cu));
        const uint8_t vfT = FT(l), vfS = FS(l), viT = VIT(l), viS = VIS(l), dest = DEST(l);
        switch (f2)
        {
        case 0x30: o.a = vfT; o.b = vfS; o.c = dest; emit(ops, opMOVE, o); return true;
        case 0x31: o.a = vfT; o.b = vfS; o.c = dest; emit(ops, opMR32, o); return true;
        case 0x34: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opLQI, o); return true;
        case 0x36: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opLQD, o); return true;
        case 0x35: o.b = vfS; o.a = viT; o.c = dest; emit(ops, opSQI, o); addStore(P); return true;
        case 0x37: o.b = vfS; o.a = viT; o.c = dest; emit(ops, opSQD, o); addStore(P); return true;
        case 0x38:
        case 0x39:
        case 0x3A:
            o.a = vfT;
            o.b = vfS;
            o.d = static_cast<uint8_t>((l >> 21) & 3u);
            o.e = static_cast<uint8_t>((l >> 23) & 3u);
            emit(ops, f2 == 0x38 ? opDIV : f2 == 0x39 ? opSQRT : opRSQRT, o);
            P.fdivValid = 1u;
            P.fdivReady = f2 == 0x3A ? 13u : 7u;
            return true;
        case 0x3B: return true; // WAITQ
        case 0x3C: o.a = viT; o.b = vfS; o.d = static_cast<uint8_t>((l >> 21) & 3u); emit(ops, opMTIR, o); return true;
        case 0x3D: o.a = vfT; o.b = viS; o.c = dest; emit(ops, opMFIR, o); return true;
        case 0x3E: o.a = viT; o.b = viS; o.c = dest; emit(ops, opILWR, o); return true;
        case 0x3F: o.a = viT; o.b = viS; o.c = dest; emit(ops, opISWR, o); addStore(P); return true;
        case 0x68: emit(ops, opXTOP, o); return true;
        case 0x69: emit(ops, opXITOP, o); return true;
        case 0x6C: o.b = viS; emit(ops, opXGKICK, o); return true;
        default:
            return false;
        }
    }

    // One instruction pair, mirroring run(): stall, execute, queue the delayed writes, mark ready times, end/branch
    // bookkeeping, and the cycle after. Works on copies; returns false when the pair cannot be compiled.
    static bool compilePair(const Decoded &d, uint32_t pc, State &P, std::vector<Op> &ops, uint32_t &plain,
                            bool delaySlot, PairResult &res, float immediate, uint32_t pcMask)
    {
        if (d.upperUsage.reserved || d.lowerUsage.reserved || (d.dBit && (P.dtEnabled & 1u)) || (d.tBit && (P.dtEnabled & 2u)))
            return false;
        const VU::InstructionUsage &uu = d.upperUsage, &lu = d.lowerUsage;
        if (lu.pipeline == VU::PipelineEfu)
            return false;
        res.stall = stallOf(P, d);
        advance(P, ops, plain, res.stall);
        flushTicks(ops, plain);
        P.kickChecked = 0;

        // Writes this pair queues (run(): writtenVi, hasUpperWrite, hasDistinctLowerWrite).
        uint8_t writtenVi = 0u;
        for (uint32_t reg = 1; reg < 16u; ++reg)
            if (lu.viWrite & (1u << reg))
            {
                writtenVi = static_cast<uint8_t>(reg);
                break;
            }
        const VU::VfAccess uw = uu.vfWrite, lw = lu.vfWrite;
        const bool hasUpperWrite = uw.reg != 0u;
        const bool hasLowerWrite = lw.reg != 0u && d.suppressedLowerVf != lw.reg;
        const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lw.reg != uw.reg);
        const uint32_t upperVfLat = uu.vfLatency ? uu.vfLatency : uu.latency;
        const uint32_t lowerVfLat = lu.vfLatency ? lu.vfLatency : lu.latency;
        const uint32_t viLat = lu.viLatency ? lu.viLatency : lu.latency;
        if ((hasUpperWrite && upperVfLat != 4u) || (hasDistinctLowerWrite && lowerVfLat != 4u))
            return false;
        if (writtenVi && viLat != 1u && viLat != 4u)
            return false;

        if (!emitUpper(d, P, ops))
            return false;
        if (d.iBit)
        {
            Op o;
            std::memcpy(&o.imm, &immediate, 4);
            emit(ops, opSetI, o);
        }
        else
        {
            Op base;
            base.vfm = hasDistinctLowerWrite ? 1u : 0u;
            base.vim = writtenVi ? (viLat == 1u ? 1u : 2u) : 0u;
            base.bk = (writtenVi && lu.delaysNextBranchRead) ? writtenVi : 0u;
            if (!emitLower(d, pc, P, ops, res, delaySlot, base, pcMask))
                return false;
        }

        // queueVfWrite (upper, then lower), queueAccWrite, queueViWrite
        if (hasUpperWrite)
            addVf(P, uw.reg, uw.lanes, 0u);
        if (hasDistinctLowerWrite)
            addVf(P, lw.reg, lw.lanes, 1u);
        if (uu.accWrite)
            addAcc(P, uu.accWrite);
        if (writtenVi)
            addVi(P, writtenVi, static_cast<uint8_t>(viLat));
        // The interpreter's queues have fixed sizes; leave overflows to it.
        uint32_t count[5] = {};
        for (const Pend &p : P.pend)
            ++count[p.kind];
        if (count[K_FLAG] > VU::kMaxFlagEntries || count[K_STORE] > VU::kMaxPendingStores ||
            count[K_VF] > VU::kMaxPendingVfWrites || count[K_VI] > VU::kMaxPendingViWrites ||
            count[K_ACC] > VU::kMaxPendingAccWrites)
            return false;

        // markPairWrites
        if (lw.reg != 0u && d.suppressedLowerVf != lw.reg)
            for (uint32_t c = 0; c < 4u; ++c)
                if (lw.lanes & laneBit(c))
                    P.vfReady[lw.reg][c] = static_cast<uint8_t>(lowerVfLat);
        if (uw.reg != 0u)
            for (uint32_t c = 0; c < 4u; ++c)
                if (uw.lanes & laneBit(c))
                    P.vfReady[uw.reg][c] = static_cast<uint8_t>(upperVfLat);
        for (uint32_t reg = 1; reg < 16u; ++reg)
            if (lu.viWrite & (1u << reg))
                P.viReady[reg] = static_cast<uint8_t>(viLat);
        for (uint32_t c = 0; c < 4u; ++c)
            if (uu.accWrite & laneBit(c))
                P.accReady[c] = static_cast<uint8_t>(VU::kAccForwardLatency);
        P.backupValid = (writtenVi && lu.delaysNextBranchRead) ? 1u : 0u;
        P.backupReg = P.backupValid ? writtenVi : 0u;

        if (P.ebit)
            res.ended = true;
        else if (d.eBit)
            P.ebit = 1u;
        advance(P, ops, plain, 1u);
        return true;
    }

    // Flags only where they are read: a MAC or clip commit whose value is overwritten by a later commit before any
    // instruction reads that flag register (within the trace; a trace's last write stays) is dropped, and the FMAC op
    // that produced a dropped MAC value skips assembling it. Status commits stay: their sticky bits accumulate.
    static bool isMacRead(Fn fn) { return fn == opFMEQ || fn == opFMAND || fn == opFMOR; }
    static bool isClipRead(Fn fn) { return fn == opFCEQ || fn == opFCAND || fn == opFCOR || fn == opFCGET; }
    static bool isFmac(Fn fn)
    {
        static const Fn fmacs[] = {
            opFmac<F_ADD, T_BC, false>, opFmac<F_SUB, T_BC, false>, opFmac<F_MADD, T_BC, false>, opFmac<F_MSUB, T_BC, false>,
            opFmac<F_MUL, T_BC, false>, opFmac<F_MUL, T_Q, false>, opFmac<F_MUL, T_I, false>, opFmac<F_ADD, T_Q, false>,
            opFmac<F_MADD, T_Q, false>, opFmac<F_ADD, T_I, false>, opFmac<F_MADD, T_I, false>, opFmac<F_SUB, T_Q, false>,
            opFmac<F_MSUB, T_Q, false>, opFmac<F_SUB, T_I, false>, opFmac<F_MSUB, T_I, false>, opFmac<F_ADD, T_VEC, false>,
            opFmac<F_MADD, T_VEC, false>, opFmac<F_MUL, T_VEC, false>, opFmac<F_SUB, T_VEC, false>, opFmac<F_MSUB, T_VEC, false>,
            opFmac<F_OPMSUB, T_VEC, false>, opFmac<F_ADD, T_BC, true>, opFmac<F_SUB, T_BC, true>, opFmac<F_MADD, T_BC, true>,
            opFmac<F_MSUB, T_BC, true>, opFmac<F_MUL, T_BC, true>, opFmac<F_MUL, T_Q, true>, opFmac<F_MUL, T_I, true>,
            opFmac<F_ADD, T_Q, true>, opFmac<F_MADD, T_Q, true>, opFmac<F_ADD, T_I, true>, opFmac<F_MADD, T_I, true>,
            opFmac<F_SUB, T_Q, true>, opFmac<F_MSUB, T_Q, true>, opFmac<F_SUB, T_I, true>, opFmac<F_MSUB, T_I, true>,
            opFmac<F_ADD, T_VEC, true>, opFmac<F_MADD, T_VEC, true>, opFmac<F_MUL, T_VEC, true>, opFmac<F_SUB, T_VEC, true>,
            opFmac<F_MSUB, T_VEC, true>, opFmac<F_OPMULA, T_VEC, true>};
        for (Fn f : fmacs)
            if (f == fn)
                return true;
        return false;
    }
    static void flagLiveness(std::vector<Op> &ops)
    {
        // Cycle of every op relative to the trace start: the producer of a ring flag commit at cycle c is the
        // FMAC op issued at c - 4 (one upper instruction per cycle).
        std::vector<uint32_t> cyc(ops.size());
        std::unordered_map<uint32_t, size_t> fmacAt;
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
            if (isFmac(o.fn))
                fmacAt[c] = i;
        }
        bool macLive = true, clipLive = true;
        for (size_t i = ops.size(); i-- > 0;)
        {
            Op &o = ops[i];
            if (isMacRead(o.fn))
                macLive = true;
            else if (isClipRead(o.fn))
                clipLive = true;
            else if (o.fn == opCFlagConst && (o.a & W_CLIP))
                clipLive = false;
            else if (o.fn == opCFlagRing)
            {
                if (o.a & W_MAC)
                {
                    if (!macLive)
                    {
                        o.a &= static_cast<uint8_t>(~W_MAC);
                        auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                        if (it != fmacAt.end())
                            ops[it->second].e |= 1u;
                    }
                    macLive = false;
                }
                if (o.a & W_CLIP)
                {
                    if (!clipLive)
                        o.a &= static_cast<uint8_t>(~W_CLIP);
                    clipLive = false;
                }
            }
        }
        ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op &o)
                                 { return o.fn == opCFlagRing && o.a == 0u; }),
                  ops.end());
    }

    // [legendia] Status flag liveness. The status bits are 0-3 ZSUO of the last FMAC result committed, 4-5 I/D of the
    // last FDIV, 6-9 the sticky ORs of 0-3 and 10-11 those of 4-5. Only VU1 programs read them (FSEQ, FSAND, FSOR;
    // nothing outside the VU sees VU1's status here). Backward over a trace from the bits live at its end:
    //   - a ring flag commit with W_STATUS writes 0-3 and ORs into 6-9 (it matters when either is live);
    //   - FSSET (opCFlagConst W_STICKY) sets 6-11;
    //   - the Q commit writes 4-5 and ORs into 10-11;
    //   - FSAND reads its mask, FSOR the bits outside its constant, FSEQ all twelve.
    // With apply, a commit whose status nothing reads drops W_STATUS, and its FMAC (issued 4 cycles earlier in the same
    // trace) does not produce the status (Op::e bit 1). Returns the bits live at the trace's entry.
    // ringNeed (apply only, 5 entries, or null): per cycle 0..4, the status flags (Z/S/U/O, bits 0..3) a commit there
    // of an FMAC issued before the trace (a ring cell from the trace before) leaves live; 0x10 where that cycle's commit
    // belongs to this trace's own FMAC (cycle 4 with an FMAC at cycle 0), so the earlier one is not known.
    static uint32_t statusLiveness(std::vector<Op> &ops, uint32_t liveOut, bool apply, uint8_t *ringNeed = nullptr)
    {
        std::vector<uint32_t> cyc(ops.size());
        std::unordered_map<uint32_t, size_t> fmacAt;
        uint32_t c = 0;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const Op &o = ops[i];
            if (o.fn == opTick)
                c += o.imm;
            else if (o.fn == opTickEnter)
                c += o.imm + 1u;
            cyc[i] = c;
            if (isFmac(o.fn))
                fmacAt[c] = i;
        }
        uint32_t live = liveOut & 0xFFFu;
        bool removed = false;
        for (size_t i = ops.size(); i-- > 0;)
        {
            Op &o = ops[i];
            if (o.fn == opFSEQ)
                live = 0xFFFu;
            else if (o.fn == opFSAND)
                live |= o.imm & 0xFFFu;
            else if (o.fn == opFSOR)
                live |= ~o.imm & 0xFFFu;
            else if (o.fn == opCFlagConst && (o.a & W_STICKY))
                live &= ~0xFC0u;
            else if (o.fn == opCQ)
                live &= ~0x030u;
            else if (o.fn == opCFlagRing && (o.a & W_STATUS))
            {
                if (ringNeed && cyc[i] <= 4u)
                {
                    const bool own = cyc[i] >= 4u && fmacAt.count(cyc[i] - 4u);
                    ringNeed[cyc[i]] |= own ? 0x10u : static_cast<uint8_t>((live & 0xFu) | ((live >> 6) & 0xFu));
                }
                if ((live & 0x3CFu) == 0u)
                {
                    if (apply)
                    {
                        o.a &= static_cast<uint8_t>(~W_STATUS);
                        removed = removed || o.a == 0u;
                        auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                        if (it != fmacAt.end())
                            ops[it->second].e |= 2u;
                    }
                }
                else if (apply)
                {
                    // [legendia] Per flag: Z/S/U/O (k = 0..3) is needed when status bit k or its sticky bit 6 + k is
                    // live. The FMAC's bits 2-5 of e mark the flags not needed (the generated code leaves them 0).
                    const uint32_t need = (live & 0xFu) | ((live >> 6) & 0xFu);
                    if (std::getenv("PS2X_VU1_LIVE_DEBUG"))
                        std::fprintf(stderr, "[live]   commit cyc=%u live=%03x fmac=%d\n", cyc[i], live, cyc[i] >= 4u && fmacAt.count(cyc[i] - 4u) ? 1 : 0);
                    auto it = cyc[i] >= 4u ? fmacAt.find(cyc[i] - 4u) : fmacAt.end();
                    if (it != fmacAt.end())
                        ops[it->second].e |= static_cast<uint8_t>((~need & 0xFu) << 2);
                }
                live &= ~0x00Fu;
            }
        }
        if (removed)
            ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op &o)
                                     { return o.fn == opCFlagRing && o.a == 0u; }),
                      ops.end());
        return live;
    }

    bool closureDone = false; // [legendia] the static closure of the current image ran: later compiles are misses
    Trace *compile(VU &vu, const uint8_t *code, uint32_t pc0, const State &S0)
    {
        if (closureDone)
            std::fprintf(stderr, "[%s static miss] image=%016llx pc=0x%04x pend=%zu inflight=%u kick=%u\n", unitName,
                         static_cast<unsigned long long>(curHash), pc0, S0.pend.size(), S0.inflight, S0.kickChecked);
        const auto t0 = std::chrono::steady_clock::now();
        auto owned = std::make_unique<Trace>();
        Trace *t = owned.get();
        t->pc = pc0;
        t->entry = S0;
        State S = S0;
        uint32_t plain = 0;
        uint64_t cycles = 0;
        uint32_t pc = pc0, pairs = 0;
        uint8_t br = S.inflight;
        uint32_t brTarget = S.inflightTarget;
        bool delaySlot = br != BR_NONE;
        S.inflight = 0;
        S.inflightTarget = 0;
        for (;;)
        {
            const Decoded d = vu.decodeInstructionPair(code, pc);
            const bool isKick = !d.iBit && d.lowerUsage.pipeline == VU::PipelineXgkick;
            bool stop = (pairs >= maxPairs && !delaySlot);
            uint32_t why = 1;
            if (!stop && isKick && !S.kickChecked)
            {
                const uint8_t st = stallOf(S, d);
                advance(S, t->ops, plain, st);
                flushTicks(t->ops, plain);
                cycles += st;
                S.kickChecked = 1u;
                S.inflight = delaySlot ? br : static_cast<uint8_t>(BR_NONE);
                S.inflightTarget = delaySlot ? static_cast<uint16_t>(brTarget) : 0u;
                t->exit = X_KICK;
                t->nextPc[0] = pc;
                t->exitState = S;
                break;
            }
            PairResult res;
            if (!stop)
            {
                State P = S;
                std::vector<Op> po;
                uint32_t pp = plain;
                float immediate = 0.0f;
                if (d.iBit)
                {
                    std::memcpy(&immediate, &d.lower, sizeof(immediate)); // [legendia] I holds the raw word
                }
                if (compilePair(d, pc, P, po, pp, delaySlot, res, immediate, pcMask))
                {
                    S = std::move(P);
                    t->ops.insert(t->ops.end(), po.begin(), po.end());
                    plain = pp;
                }
                else
                {
                    stop = true;
                    why = 3;
                }
            }
            if (stop)
            {
                flushTicks(t->ops, plain);
                t->exit = pairs >= maxPairs && why == 1 ? X_CONT : X_HANDOFF;
                t->nextPc[0] = pc;
                t->exitState = S;
                t->br = delaySlot ? br : BR_NONE;
                t->brTarget = brTarget;
                t->handoffWhy = why;
                break;
            }
            cycles += res.stall + 1u;
            ++pairs;
            const uint32_t next = pc + 8u >= codeBytes ? 0u : pc + 8u; // run(): wraps at the end of micro memory
            if (res.ended)
            {
                while (pending(S))
                {
                    step(S, t->ops, plain);
                    ++cycles;
                }
                flushTicks(t->ops, plain);
                emit(t->ops, opFlushKick);
                t->exit = X_END;
                t->exitState = S;
                if (delaySlot)
                {
                    t->endResolved = true;
                    t->br = br;
                    t->brTarget = brTarget;
                }
                else
                {
                    t->br = res.branch;
                    t->brTarget = res.target;
                }
                t->nextPc[0] = next;
                break;
            }
            if (delaySlot)
            {
                delaySlot = false;
                if (br == BR_ALWAYS)
                {
                    pc = brTarget;
                    br = BR_NONE;
                    continue;
                }
                flushTicks(t->ops, plain);
                t->exitState = S;
                if (br == BR_COND)
                {
                    t->exit = X_COND;
                    t->nextPc[0] = next;
                    t->nextPc[1] = brTarget;
                }
                else
                    t->exit = X_JR;
                break;
            }
            if (res.branch != BR_NONE)
            {
                br = res.branch;
                brTarget = res.target;
                delaySlot = true;
            }
            pc = next;
        }
        flushTicks(t->ops, plain);
        flagLiveness(t->ops);
        t->cycles = static_cast<uint32_t>(std::min<uint64_t>(cycles, 0x7FFFFFFFu));
        stPairsCompiled += pairs;
        ++stCompiled;
        stCompileNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        State keyState = S0;
        const std::string traceKey = keyOf(pc0, keyState);
        attachNative(*t, traceKey);
        cur->traces[traceKey] = std::move(owned);
        return t;
    }
