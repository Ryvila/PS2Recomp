// [legendia] VU1 recompiler, the ops a trace is made of: timing and commits, the upper instructions (FMAC and the rest), the lower
// instructions (loads, stores, branches, integer and divide).
// Included inside struct Vu1Compiled (ps2_vu1_compiled.cpp); moved out of that file unchanged.

    // ---------------------------------------------------------------- ops: timing and commits
    static void opTick(Exec &x, const Op &o)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
        {
            vu.m_cycle += o.imm;
            return;
        }
        for (uint32_t i = 0; i < o.imm; ++i)
        {
            ++vu.m_cycle;
            vu.progressXgkick();
        }
    }
    static void opTickEnter(Exec &x, const Op &o) // o.imm plain cycles, then the next cycle without its PATH1 step
    {
        opTick(x, o);
        ++x.vu.m_cycle;
    }
    static void opProgress(Exec &x, const Op &)
    {
        if (x.vu.m_xgkick.active)
            x.vu.progressXgkick();
    }
    static void opFlushKick(Exec &x, const Op &)
    {
        // [legendia] The rest of the transfer in one go, and the cycles it takes cycle by cycle.
        x.vu.m_cycle += x.vu.finishXgkickNow();
    }
    static Cell &now(Exec &x) { return x.ring[x.vu.m_cycle & 7u]; }
    // [legendia] Generated traces (stage 4): opTick's n plain cycles from cycle `at`, each with its PATH1 step while
    // an XGKICK runs (the counter itself is only written for the transfer), and opProgress' step at cycle `at`.
    static void vu1Ticks(Exec &x, uint64_t at, uint32_t n)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
            return;
        vu.m_cycle = at;
        for (uint32_t i = 0; i < n; ++i)
        {
            ++vu.m_cycle;
            vu.progressXgkick();
        }
    }
    // [legendia] Stage 5 traces: the PATH1 steps of `n` cycles ending at cycle `last`, run together where the trace
    // next writes VU data memory, kicks or ends (PATH1 only reads that memory, and nothing else in a trace sees how
    // far it has come), instead of a check and a call every cycle.
    static void vu1Kick(Exec &x, uint64_t last, uint32_t n)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = last;
            vu.m_xgkick.cycleCredit += n;
            if (vu.m_xgkick.cycleCredit >= 2u) // a qword per two cycles: below that there is nothing to copy
                vu.progressXgkickCycles(0u);
        }
    }
    // [legendia] At a trace's end: the PATH1 cycles are only counted. The next trace of the same program runs at once
    // and nothing else writes VU data memory in between; run() copies what is due (kickCatchUp) before anything else
    // could: the interpreter, a wait for PATH1, the program's end.
    static void vu1KickCount(Exec &x, uint64_t last, uint32_t n)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = last;
            vu.m_xgkick.cycleCredit += n;
        }
    }
    static void kickCatchUp(VU &vu)
    {
        if (vu.m_xgkick.active && vu.m_xgkick.cycleCredit >= 2u)
            vu.progressXgkickCycles(0u);
    }
    // [legendia] Before a store commits (cell `c`): the PATH1 cycles so far are only counted, and copied only when the
    // store lands on a qword PATH1 has the credit to have read by now (the next credit/2 qwords from where it is):
    // everywhere else the store cannot change what PATH1 reads, so the copy can wait for the next kick, end or such a
    // store. Most stores miss, so most of these cost an add and a compare instead of a call.
    static void vu1KickStore(Exec &x, uint64_t last, uint32_t n, const Cell &c)
    {
        VU &vu = x.vu;
        if (!vu.m_xgkick.active)
            return;
        vu.m_cycle = last;
        vu.m_xgkick.cycleCredit += n;
        const uint32_t pending = vu.m_xgkick.cycleCredit / 2u;
        if (pending == 0u || c.stAddr + 16u > x.dataSize)
            return;
        const uint32_t nq = x.dataSize / 16u; // 1024 (VU1) or 256 (VU0): a power of two
        const uint32_t q0 = ((vu.m_xgkick.sourceAddress + vu.m_xgkick.copiedBytes) / 16u) & (nq - 1u);
        const uint32_t d = (c.stAddr / 16u + nq - q0) & (nq - 1u);
        if (d < pending)
            vu.progressXgkickCycles(0u);
    }
    static void vu1Step(Exec &x, uint64_t at)
    {
        VU &vu = x.vu;
        if (vu.m_xgkick.active)
        {
            vu.m_cycle = at;
            vu.progressXgkick();
        }
    }
    // [legendia] Where an op's delayed results land and where a commit reads them. The op loop indexes the ring with
    // the current cycle; generated traces pass the cells resolved at translation time (locals inside a trace, the
    // ring only across trace boundaries), so no ring indexing or cycle counting is left in their code.
    struct RingA
    {
        Exec &x;
        Cell &now() const { return x.ring[x.vu.m_cycle & 7u]; }
        Cell &p1() const { return x.ring[(x.vu.m_cycle + 1u) & 7u]; }
        Cell &p4() const { return x.ring[(x.vu.m_cycle + 4u) & 7u]; }
        float *scratch() const { return x.scratch; }
    };
    struct FixA
    {
        Cell *n, *a1, *a4;
        float *sc;
        Cell &now() const { return *n; }
        Cell &p1() const { return *a1; }
        Cell &p4() const { return *a4; }
        float *scratch() const { return sc; }
    };
    template <class A>
    static void opCVf_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        float *dst = x.s.vf[o.a];
        const float *src = c.vf[o.c];
        if (o.b & 8u) dst[0] = src[0];
        if (o.b & 4u) dst[1] = src[1];
        if (o.b & 2u) dst[2] = src[2];
        if (o.b & 1u) dst[3] = src[3];
    }
    static void opCVf(Exec &x, const Op &o) { opCVf_(x, o, RingA{x}); }
    template <class A>
    static void opCVf4_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        std::memcpy(x.s.vf[o.a], a.now().vf[o.c], 16);
    }
    static void opCVf4(Exec &x, const Op &o) { opCVf4_(x, o, RingA{x}); }
    template <class A>
    static void opCVi_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.s.vi[o.a] = static_cast<int16_t>(a.now().vi[o.c]); }
    static void opCVi(Exec &x, const Op &o) { opCVi_(x, o, RingA{x}); }
    template <class A>
    static void opCAcc_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        if (o.b & 8u) x.s.acc[0] = c.acc[0];
        if (o.b & 4u) x.s.acc[1] = c.acc[1];
        if (o.b & 2u) x.s.acc[2] = c.acc[2];
        if (o.b & 1u) x.s.acc[3] = c.acc[3];
    }
    static void opCAcc(Exec &x, const Op &o) { opCAcc_(x, o, RingA{x}); }
    template <class A>
    static void opCFlagRing_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        VU1State &s = x.s;
        if (o.a & W_MAC)
            s.mac = c.mac;
        if (o.a & W_STATUS)
        {
            const uint32_t current = c.status & 0xFu;
            s.status = (s.status & 0xFF0u) | current | ((current | c.sticky) << 6);
        }
        if (o.a & W_CLIP)
            s.clip = c.clip;
    }
    static void opCFlagRing(Exec &x, const Op &o) { opCFlagRing_(x, o, RingA{x}); }
    template <class A>
    static void opCFlagConst_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        VU1State &s = x.s;
        if (o.a & W_STICKY)
            s.status = (s.status & 0x03Fu) | (o.imm & 0xFC0u);
        if (o.a & W_CLIP)
            s.clip = o.imm;
    }
    static void opCFlagConst(Exec &x, const Op &o) { opCFlagConst_(x, o, RingA{x}); }
    template <class A>
    static void opCQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        VU1State &s = x.s;
        s.q = x.q;
        const uint32_t currentDi = x.qDi & 0x30u;
        s.status = (s.status & 0xFCFu) | currentDi | (currentDi << 6);
    }
    static void opCQ(Exec &x, const Op &o) { opCQ_(x, o, RingA{x}); }
    template <class A>
    static void opCStore_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const Cell &c = a.now();
        if (c.stAddr + 16u <= x.dataSize)
        {
            uint32_t oldWords[4];
            std::memcpy(oldWords, x.data + c.stAddr, sizeof(oldWords));
            for (uint32_t k = 0; k < 4u; ++k)
                if (c.stMask & laneBit(k))
                    oldWords[k] = c.stWords[k];
            std::memcpy(x.data + c.stAddr, oldWords, sizeof(oldWords));
        }
    }
    static void opCStore(Exec &x, const Op &o) { opCStore_(x, o, RingA{x}); }

    // ---------------------------------------------------------------- ops: upper
    enum UF
    {
        F_ADD,
        F_SUB,
        F_MADD,
        F_MSUB,
        F_MUL,
        F_OPMSUB,
        F_OPMULA
    };
    enum UT
    {
        T_BC,
        T_Q,
        T_I,
        T_VEC
    };
    template <class A>
    static float *vfOut(Exec &, const Op &o, A a, uint32_t unit)
    {
        return o.vfm ? a.p4().vf[unit] : a.scratch();
    }

    // [legendia] SIMD helpers for the FMAC ops (bit c of a lane mask = lane c, i.e. x, y, z, w).
    static constexpr uint32_t kRev4[16] = {0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE, 0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF};
    static void vuStoreLanes(float *out, __m128 v, uint32_t laneMask) // write lanes in laneMask (bit c = lane c)
    {
        if (laneMask == 0xFu)
        {
            _mm_storeu_ps(out, v);
            return;
        }
        const __m128i m = _mm_setr_epi32((laneMask & 1u) ? -1 : 0, (laneMask & 2u) ? -1 : 0, (laneMask & 4u) ? -1 : 0, (laneMask & 8u) ? -1 : 0);
        _mm_storeu_ps(out, _mm_blendv_ps(_mm_loadu_ps(out), v, _mm_castsi128_ps(m)));
    }
    // [legendia] The exact model for the lanes the fast paths do not cover (slow: result and flags; slowSticky: the
    // product's sticky flags). Out of line, so that the compiled traces only carry the fast paths.
    template <int F>
    static __declspec(noinline) __m128 fmacSlowLanes(__m128 vs, __m128 t, __m128 accv, __m128 value, uint32_t slow, uint32_t slowSticky,
                                                     uint32_t &zf, uint32_t &sf, uint32_t &uf, uint32_t &of, uint32_t &stickyBits)
    {
        constexpr bool cross = F == F_OPMSUB || F == F_OPMULA;
        alignas(16) uint32_t ls[4], lt[4], la[4], lr[4];
        _mm_store_si128(reinterpret_cast<__m128i *>(ls), _mm_castps_si128(vs));
        _mm_store_si128(reinterpret_cast<__m128i *>(lt), _mm_castps_si128(t));
        _mm_store_si128(reinterpret_cast<__m128i *>(la), _mm_castps_si128(accv));
        _mm_store_si128(reinterpret_cast<__m128i *>(lr), _mm_castps_si128(value));
        constexpr int kind = F == F_ADD ? 0 : F == F_SUB ? 1 : (F == F_MUL || F == F_OPMULA) ? 2 : F == F_MADD ? 3 : 4;
        for (uint32_t c = 0; c < 4u; ++c)
        {
            const uint32_t bit = 1u << c;
            if (((slow | slowSticky) & bit) == 0u)
                continue;
            uint8_t pf = 0u;
            ps2sf::Result lane = ps2sf::vuFmacLane(kind, la[c], ls[c], lt[c], pf);
            if (slowSticky & bit)
                stickyBits |= pf;
            if ((slow & bit) == 0u)
                continue;
            if (cross && c == 3u)
                lane = {0u, false, false};
            lr[c] = lane.bits;
            const uint8_t f = ps2sf::vuFlags(lane);
            zf = (zf & ~bit) | ((f & 1u) ? bit : 0u);
            sf = (sf & ~bit) | ((f & 2u) ? bit : 0u);
            uf |= (f & 4u) ? bit : 0u;
            of |= (f & 8u) ? bit : 0u;
        }
        return _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(lr)));
    }

    template <int F, int T, bool ToAcc, class A>
    static void opFmac_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const VU1State &s = x.s;
        Cell &fc = a.p4();
        float *out = ToAcc ? a.p1().acc : (o.vfm ? fc.vf[0] : a.scratch());
        const uint8_t dest = o.a, fs = o.b, ft = o.c;
        constexpr bool cross = F == F_OPMSUB || F == F_OPMULA;
        constexpr bool productSum = F == F_MADD || F == F_MSUB || F == F_OPMSUB;
        const bool needMac = (o.e & 1u) == 0u; // cleared by flagLiveness when no MAC read sees this result
        // [legendia] The PS2's FMAC arithmetic (ps2_softfloat.h), the same as VU1Interpreter::calculateFmacPs2Result:
        // raw operand words, the smaller addend cut below one guard bit, the Booth multiplier, truncation, overflow
        // to +-0x7FFFFFFF and underflow to +-0 with their flags. All four lanes go through the SIMD fast paths of
        // ps2_softfloat_simd.h (proven there); the lanes in dest they do not cover go through
        // the exact model one by one. Only lanes in dest are written and flagged.
        __m128 vs = _mm_loadu_ps(s.vf[fs]);
        __m128 t;
        if (T == T_VEC)
            t = _mm_loadu_ps(s.vf[ft]);
        else if (T == T_BC)
            t = _mm_set1_ps(s.vf[ft][o.d]);
        else if (T == T_Q)
            t = _mm_set1_ps(s.q);
        else
            t = _mm_set1_ps(s.i);
        if (cross)
        {
            vs = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1)); // lanes 1, 2, 0, 3
            t = _mm_shuffle_ps(t, t, _MM_SHUFFLE(3, 1, 0, 2));    // lanes 2, 0, 1, 3
        }
        const __m128 accv = _mm_loadu_ps(s.acc);
        const uint32_t laneMask = kRev4[dest & 0xFu]; // bit c = lane c
        if (!vuhf::exact())
        {
            // [legendia] PC arithmetic (vu_host_float.h): host SSE on four lanes, operands and results kept in the
            // PS2's range, flags from the result.
            vuhf::Flags rf, pf;
            const __m128 hs = vuhf::operand(vs), ht = vuhf::operand(t);
            __m128 value;
            uint32_t stickyBits = 0u;
            if (F == F_ADD)
                value = vuhf::add(hs, ht, rf);
            else if (F == F_SUB)
                value = vuhf::sub(hs, ht, rf);
            else if (F == F_MUL || F == F_OPMULA)
                value = vuhf::mul(hs, ht, rf);
            else
            {
                const __m128 prod = vuhf::mul(hs, ht, pf);
                const __m128 ha = vuhf::operand(accv);
                value = F == F_MADD ? vuhf::add(ha, prod, rf) : vuhf::sub(ha, prod, rf);
                stickyBits = ((pf.z & laneMask) ? 1u : 0u) | ((pf.s & laneMask) ? 2u : 0u) | ((pf.u & laneMask) ? 4u : 0u) |
                             ((pf.o & laneMask) ? 8u : 0u);
            }
            if (cross) // lane 3 of OPMSUB/OPMULA is an exact 0
            {
                value = _mm_blend_ps(value, _mm_setzero_ps(), 0x8);
                rf.z |= 0x8u;
                rf.s &= 0x7u;
                rf.u &= 0x7u;
                rf.o &= 0x7u;
            }
            vuStoreLanes(out, value, laneMask);
            const uint32_t zf = rf.z & laneMask, sf = rf.s & laneMask, uf = rf.u & laneMask, of = rf.o & laneMask;
            if (dest != 0u)
            {
                fc.mac = needMac ? (kRev4[zf] | (kRev4[sf] << 4) | (kRev4[uf] << 8) | (kRev4[of] << 12)) : 0u;
                fc.status = (zf ? 1u : 0u) | (sf ? 2u : 0u) | (uf ? 4u : 0u) | (of ? 8u : 0u);
                fc.sticky = stickyBits;
            }
            return;
        }
        uint32_t ok = 0u, prodOk = 0xFu;
        __m128 r, prod = _mm_setzero_ps();
        // Only the lanes in dest have to come out of the fast paths right.
        if (F == F_ADD)
            r = ps2sf::simd::add(vs, t, ok, laneMask);
        else if (F == F_SUB)
            r = ps2sf::simd::sub(vs, t, ok, laneMask);
        else if (F == F_MUL || F == F_OPMULA)
            r = ps2sf::simd::mul(vs, t, ok, laneMask);
        else
        {
            prod = ps2sf::simd::mul(vs, t, prodOk, laneMask);
            uint32_t sumOk = 0u;
            r = F == F_MADD ? ps2sf::simd::add(accv, prod, sumOk, laneMask) : ps2sf::simd::sub(accv, prod, sumOk, laneMask);
            ok = sumOk & prodOk;
        }
        // Lanes in ok carry the PS2 result without overflow or underflow: their flags are zero (magnitude 0) and sign,
        // and a product lane in prodOk adds only those to the sticky bits. The other lanes in dest go through the
        // exact model one by one.
        const uint32_t laneOk = productSum ? (ok & prodOk) : ok;
        __m128 value = cross ? _mm_blend_ps(r, _mm_setzero_ps(), 0x8) : r;
        const __m128i vi = _mm_castps_si128(value);
        uint32_t zf = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(vi, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()))));
        uint32_t sf = static_cast<uint32_t>(_mm_movemask_ps(value));
        uint32_t uf = 0u, of = 0u, stickyBits = 0u;
        if (productSum)
        {
            const __m128i pi = _mm_castps_si128(prod);
            const uint32_t pz = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(pi, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()))));
            const uint32_t ps = static_cast<uint32_t>(_mm_movemask_ps(prod));
            const uint32_t m = laneMask & prodOk;
            stickyBits = ((pz & m) ? 1u : 0u) | ((ps & m) ? 2u : 0u);
        }
        // Lane 3 of OPMSUB/OPMULA is the exact 0 whatever its product: ok for the result.
        const uint32_t fastLanes = laneOk | (cross ? 0x8u : 0u);
        const uint32_t slow = laneMask & ~fastLanes;
        const uint32_t slowSticky = productSum ? (laneMask & ~prodOk) : 0u; // product flags from the model
        if (slow | slowSticky)
            value = fmacSlowLanes<F>(vs, t, accv, value, slow, slowSticky, zf, sf, uf, of, stickyBits);
        zf &= laneMask;
        sf &= laneMask;
        vuStoreLanes(out, value, laneMask);
        uint32_t mac = 0u;
        if (needMac)
            mac = kRev4[zf] | (kRev4[sf] << 4) | (kRev4[uf] << 8) | (kRev4[of] << 12);
        const uint32_t status = (zf ? 1u : 0u) | (sf ? 2u : 0u) | (uf ? 4u : 0u) | (of ? 8u : 0u);
        const uint32_t sticky = stickyBits;
        if (dest != 0u)
        {
            fc.mac = mac;
            fc.status = status;
            fc.sticky = sticky;
        }
    }
    template <int F, int T, bool ToAcc>
    static void opFmac(Exec &x, const Op &o) { opFmac_<F, T, ToAcc>(x, o, RingA{x}); }

    template <bool IsMax, int T, class A>
    static void opMaxMin_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        // [legendia] The raw words compared as sign-magnitude integers; one operand is returned unchanged.
        const VU1State &s = x.s;
        float *out = vfOut(x, o, a, 0);
        const uint8_t dest = o.a, fs = o.b, ft = o.c;
        const __m128 vs = _mm_loadu_ps(s.vf[fs]);
        const __m128 t = T == T_VEC ? _mm_loadu_ps(s.vf[ft]) : _mm_set1_ps(T == T_BC ? s.vf[ft][o.d] : s.i);
        vuStoreLanes(out, IsMax ? ps2sf::simd::max(vs, t) : ps2sf::simd::min(vs, t), kRev4[dest & 0xFu]);
    }
    template <bool IsMax, int T>
    static void opMaxMin(Exec &x, const Op &o) { opMaxMin_<IsMax, T>(x, o, RingA{x}); }
    template <int Kind, class A> // Kind 0..3: ITOF0/4/12/15
    static void opItof_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((o.a & laneBit(c)) == 0u)
                continue;
            int32_t iv;
            std::memcpy(&iv, &x.s.vf[o.b][c], 4);
            if (Kind == 0)
                out[c] = static_cast<float>(iv);
            else if (Kind == 1)
                out[c] = static_cast<float>(iv) / 16.0f;
            else if (Kind == 2)
                out[c] = static_cast<float>(iv) / 4096.0f;
            else
                out[c] = static_cast<float>(iv) / 32768.0f;
        }
    }
    template <int Kind>
    static void opItof(Exec &x, const Op &o) { opItof_<Kind>(x, o, RingA{x}); }
    template <int Kind, class A> // Kind 0..3: FTOI0/4/12/15
    static void opFtoi_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        static constexpr float kScale[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
        for (uint32_t c = 0; c < 4u; ++c)
        {
            if ((o.a & laneBit(c)) == 0u)
                continue;
            const int32_t iv = vuFloatToIntC(x.vu.normalizeOperand(x.s.vf[o.b][c]), kScale[Kind]);
            std::memcpy(&out[c], &iv, 4);
        }
    }
    template <int Kind>
    static void opFtoi(Exec &x, const Op &o) { opFtoi_<Kind>(x, o, RingA{x}); }
    template <class A>
    static void opAbs_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 0);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.a & laneBit(c))
            {
                uint32_t w; // [legendia] ABS clears the sign bit of the raw word
                std::memcpy(&w, &x.s.vf[o.b][c], 4);
                w &= 0x7FFFFFFFu;
                std::memcpy(&out[c], &w, 4);
            }
    }
    static void opAbs(Exec &x, const Op &o) { opAbs_(x, o, RingA{x}); }
    template <class A>
    static void opClip_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const VU1State &s = x.s;
        uint32_t wBits = 0u;
        std::memcpy(&wBits, &s.vf[o.c][3], sizeof(wBits));
        const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
        const auto exceeds = [limit](float value, uint32_t signMask)
        {
            uint32_t bits = 0u;
            std::memcpy(&bits, &value, sizeof(bits));
            bits ^= signMask;
            int32_t orderedBits = 0;
            std::memcpy(&orderedBits, &bits, sizeof(orderedBits));
            return orderedBits > limit;
        };
        const float *v = s.vf[o.b];
        uint32_t flags = 0u;
        if (exceeds(v[0], 0x00000000u)) flags |= 0x01u;
        if (exceeds(v[0], 0x80000000u)) flags |= 0x02u;
        if (exceeds(v[1], 0x00000000u)) flags |= 0x04u;
        if (exceeds(v[1], 0x80000000u)) flags |= 0x08u;
        if (exceeds(v[2], 0x00000000u)) flags |= 0x10u;
        if (exceeds(v[2], 0x80000000u)) flags |= 0x20u;
        VU &vu = x.vu;
        vu.m_workingClip = ((vu.m_workingClip << 6) | (flags & 0x3Fu)) & 0xFFFFFFu;
        a.p4().clip = vu.m_workingClip;
    }
    static void opClip(Exec &x, const Op &o) { opClip_(x, o, RingA{x}); }
    template <class A>
    static void opSetI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { std::memcpy(&x.s.i, &o.imm, 4); }
    static void opSetI(Exec &x, const Op &o) { opSetI_(x, o, RingA{x}); }

    // ---------------------------------------------------------------- ops: lower
    template <class A>
    static void viOut(Exec &x, const Op &o, A a, int32_t value)
    {
        if (o.vim == 1u)
            a.p1().vi[0] = value;
        else if (o.vim == 2u)
            a.p4().vi[1] = value;
        if (o.bk)
            x.backup = x.s.vi[o.bk];
    }
    static uint32_t laneComp(uint8_t dest)
    {
        if (dest & 0x8u) return 0u;
        if (dest & 0x4u) return 1u;
        if (dest & 0x2u) return 2u;
        return 3u;
    }
    template <class A>
    static void loadVf(Exec &x, const Op &o, A a, uint32_t addr)
    {
        float *out = vfOut(x, o, a, 1);
        if (addr + 16u <= x.dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, x.data + addr, 16);
            for (uint32_t c = 0; c < 4u; ++c)
                if (o.c & laneBit(c))
                    out[c] = tmp[c];
        }
        else
        {
            for (uint32_t c = 0; c < 4u; ++c)
                if (o.c & laneBit(c))
                    out[c] = x.s.vf[o.a][c];
        }
    }
    template <class A>
    static void store(Exec &x, A a, uint32_t addr, const uint32_t words[4], uint8_t mask)
    {
        Cell &c = a.p1();
        c.stAddr = addr + 16u <= x.dataSize ? addr : 0xFFFFFF00u;
        std::memcpy(c.stWords, words, 16);
        c.stMask = mask;
    }
    // LQ: a = vfT, b = viS, c = dest, imm = offset
    template <class A>
    static void opLQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
    }
    static void opLQ(Exec &x, const Op &o) { opLQ_(x, o, RingA{x}); }
    // SQ: b = vfS, a = viT, c = dest
    template <class A>
    static void opSQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.a] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
    }
    static void opSQ(Exec &x, const Op &o) { opSQ_(x, o, RingA{x}); }
    static int32_t loadViWord(Exec &x, uint32_t addr, uint8_t dest, int32_t old)
    {
        if (addr + 16u > x.dataSize)
            return old;
        uint32_t v;
        std::memcpy(&v, x.data + addr + laneComp(dest) * 4u, 4);
        return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
    }
    // ILW: a = viT, b = viS, c = dest
    template <class A>
    static void opILW_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        viOut(x, o, a, loadViWord(x, addr, o.c, x.s.vi[o.a]));
    }
    static void opILW(Exec &x, const Op &o) { opILW_(x, o, RingA{x}); }
    // ISW: a = viT, b = viS, c = dest
    template <class A>
    static void opISW_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm)))) * 16u;
        addr &= (x.dataSize - 1u);
        const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.a] & 0xFFFF));
        const uint32_t words[4] = {val, val, val, val};
        store(x, a, addr, words, o.c);
    }
    static void opISW(Exec &x, const Op &o) { opISW_(x, o, RingA{x}); }
    template <class A>
    static void opIADDIU_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm))); }
    static void opIADDIU(Exec &x, const Op &o) { opIADDIU_(x, o, RingA{x}); }
    template <class A>
    static void opISUBIU_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] - static_cast<int16_t>(o.imm))); }
    static void opISUBIU(Exec &x, const Op &o) { opISUBIU_(x, o, RingA{x}); }
    template <class A>
    static void opFCEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip & 0xFFFFFFu) == o.imm) ? 1 : 0); }
    static void opFCEQ(Exec &x, const Op &o) { opFCEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFCAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip & o.imm) != 0u) ? 1 : 0); }
    static void opFCAND(Exec &x, const Op &o) { opFCAND_(x, o, RingA{x}); }
    template <class A>
    static void opFCOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.clip | o.imm) == 0xFFFFFFu) ? 1 : 0); }
    static void opFCOR(Exec &x, const Op &o) { opFCOR_(x, o, RingA{x}); }
    template <class A>
    static void opFCSET_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.vu.m_workingClip = o.imm & 0xFFFFFFu; }
    static void opFCSET(Exec &x, const Op &o) { opFCSET_(x, o, RingA{x}); }
    template <class A>
    static void opFSEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.status & 0xFFFu) == o.imm) ? 1 : 0); }
    static void opFSEQ(Exec &x, const Op &o) { opFSEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFSAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>((x.s.status & 0xFFFu) & o.imm)); }
    static void opFSAND(Exec &x, const Op &o) { opFSAND_(x, o, RingA{x}); }
    template <class A>
    static void opFSOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>((x.s.status & 0xFFFu) | o.imm)); }
    static void opFSOR(Exec &x, const Op &o) { opFSOR_(x, o, RingA{x}); }
    template <class A>
    static void opFMEQ_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, ((x.s.mac & 0xFFFFu) == static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) ? 1 : 0); }
    static void opFMEQ(Exec &x, const Op &o) { opFMEQ_(x, o, RingA{x}); }
    template <class A>
    static void opFMAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.mac & static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b])))); }
    static void opFMAND(Exec &x, const Op &o) { opFMAND_(x, o, RingA{x}); }
    template <class A>
    static void opFMOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.mac | static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b])))); }
    static void opFMOR(Exec &x, const Op &o) { opFMOR_(x, o, RingA{x}); }
    template <class A>
    static void opFCGET_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.clip & 0x0FFFu)); }
    static void opFCGET(Exec &x, const Op &o) { opFCGET_(x, o, RingA{x}); }
    template <class A>
    static void opViConst_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(o.imm)); } // BAL/JALR link
    static void opViConst(Exec &x, const Op &o) { opViConst_(x, o, RingA{x}); }
    static int32_t branchVi(const Exec &x, uint8_t mode, uint8_t reg)
    {
        return mode == 0u ? 0 : mode == 1u ? x.backup : x.s.vi[reg];
    }
    // JR/JALR: b = viS, d = read mode; JALR also links through vim/imm
    template <class A>
    static void opJR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        x.target = (static_cast<uint32_t>(static_cast<uint16_t>(branchVi(x, o.d, o.b))) * 8u) & x.pcMask;
        if (o.vim)
            viOut(x, o, a, static_cast<int32_t>(o.imm));
    }
    static void opJR(Exec &x, const Op &o) { opJR_(x, o, RingA{x}); }
    // IBxx: b = viS (mode d), a = viT (mode e), c = condition
    template <class A>
    static void opIB_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int16_t s = static_cast<int16_t>(branchVi(x, o.d, o.b));
        const int16_t t = static_cast<int16_t>(branchVi(x, o.e, o.a));
        bool taken = false;
        switch (o.c)
        {
        case 0x28: taken = s == t; break;
        case 0x29: taken = s != t; break;
        case 0x2C: taken = s < 0; break;
        case 0x2D: taken = s > 0; break;
        case 0x2E: taken = s <= 0; break;
        default: taken = s >= 0; break;
        }
        x.taken = taken;
    }
    static void opIB(Exec &x, const Op &o) { opIB_(x, o, RingA{x}); }
    // IADD/ISUB/IAND/IOR: b = viS, c = viT
    template <class A>
    static void opIADD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + x.s.vi[o.c])); }
    static void opIADD(Exec &x, const Op &o) { opIADD_(x, o, RingA{x}); }
    template <class A>
    static void opISUB_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] - x.s.vi[o.c])); }
    static void opISUB(Exec &x, const Op &o) { opISUB_(x, o, RingA{x}); }
    template <class A>
    static void opIAND_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, x.s.vi[o.b] & x.s.vi[o.c]); }
    static void opIAND(Exec &x, const Op &o) { opIAND_(x, o, RingA{x}); }
    template <class A>
    static void opIOR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, x.s.vi[o.b] | x.s.vi[o.c]); }
    static void opIOR(Exec &x, const Op &o) { opIOR_(x, o, RingA{x}); }
    template <class A>
    static void opIADDI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int16_t>(x.s.vi[o.b] + static_cast<int16_t>(o.imm))); }
    static void opIADDI(Exec &x, const Op &o) { opIADDI_(x, o, RingA{x}); }
    // MOVE/MR32: a = vfT, b = vfS, c = dest
    template <class A>
    static void opMOVE_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = x.s.vf[o.b][c];
    }
    static void opMOVE(Exec &x, const Op &o) { opMOVE_(x, o, RingA{x}); }
    template <class A>
    static void opMR32_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        const float *v = x.s.vf[o.b];
        const float tmp[4] = {v[1], v[2], v[3], v[0]};
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = tmp[c];
    }
    static void opMR32(Exec &x, const Op &o) { opMR32_(x, o, RingA{x}); }
    // LQI/LQD: a = vfT, b = viS, c = dest
    template <class A>
    static void opLQI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int32_t base = x.s.vi[o.b];
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
        if (o.b != 0u)
            viOut(x, o, a, static_cast<int16_t>(base + 1));
    }
    static void opLQI(Exec &x, const Op &o) { opLQI_(x, o, RingA{x}); }
    template <class A>
    static void opLQD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        int32_t base = x.s.vi[o.b];
        if (o.b != 0u)
            base = static_cast<int16_t>(base - 1);
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        loadVf(x, o, a, addr);
        if (o.b != 0u)
            viOut(x, o, a, base);
    }
    static void opLQD(Exec &x, const Op &o) { opLQD_(x, o, RingA{x}); }
    // SQI/SQD: b = vfS, a = viT, c = dest
    template <class A>
    static void opSQI_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const int32_t base = x.s.vi[o.a];
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
        if (o.a != 0u)
            viOut(x, o, a, static_cast<int16_t>(base + 1));
    }
    static void opSQI(Exec &x, const Op &o) { opSQI_(x, o, RingA{x}); }
    template <class A>
    static void opSQD_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        int32_t base = x.s.vi[o.a];
        if (o.a != 0u)
            base = static_cast<int16_t>(base - 1);
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(base))) * 16u;
        addr &= (x.dataSize - 1u);
        uint32_t words[4];
        std::memcpy(words, x.s.vf[o.b], 16);
        store(x, a, addr, words, o.c);
        if (o.a != 0u)
            viOut(x, o, a, base);
    }
    static void opSQD(Exec &x, const Op &o) { opSQD_(x, o, RingA{x}); }
    static void queueQ(Exec &x, uint32_t bits, uint32_t statusDi)
    {
        std::memcpy(&x.q, &bits, 4);
        x.qDi = statusDi & 0x30u;
    }
    // DIV/SQRT/RSQRT: a = vfT, b = vfS, d = fsf, e = ftf. [legendia] The FDIV unit on the raw words (vu_host_float.h:
    // PC arithmetic, or ps2_softfloat.h with PS2X_VU1_EXACT=1), as VU1Interpreter: status I (0x10) for 0/0 and the root of a negative number, D (0x20) for x/0.
    static uint32_t word(float v)
    {
        uint32_t w;
        std::memcpy(&w, &v, 4);
        return w;
    }
    template <class A>
    static void opDIV_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::fdiv(word(x.s.vf[o.b][o.d]), word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, (d.invalid ? 0x10u : 0u) | (d.divByZero ? 0x20u : 0u));
    }
    static void opDIV(Exec &x, const Op &o) { opDIV_(x, o, RingA{x}); }
    template <class A>
    static void opSQRT_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::fsqrt(word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, d.invalid ? 0x10u : 0u);
    }
    static void opSQRT(Exec &x, const Op &o) { opSQRT_(x, o, RingA{x}); }
    template <class A>
    static void opRSQRT_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        const ps2sf::DivResult d = vuhf::frsqrt(word(x.s.vf[o.b][o.d]), word(x.s.vf[o.a][o.e]));
        queueQ(x, d.bits, (d.invalid ? 0x10u : 0u) | (d.divByZero ? 0x20u : 0u));
    }
    static void opRSQRT(Exec &x, const Op &o) { opRSQRT_(x, o, RingA{x}); }
    // MTIR: a = viT, b = vfS, d = comp
    template <class A>
    static void opMTIR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t fval;
        std::memcpy(&fval, &x.s.vf[o.b][o.d], 4);
        viOut(x, o, a, static_cast<int32_t>(static_cast<int16_t>(fval & 0xFFFFu)));
    }
    static void opMTIR(Exec &x, const Op &o) { opMTIR_(x, o, RingA{x}); }
    // MFIR: a = vfT, b = viS, c = dest
    template <class A>
    static void opMFIR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        float *out = vfOut(x, o, a, 1);
        const int32_t val = static_cast<int32_t>(static_cast<int16_t>(x.s.vi[o.b] & 0xFFFF));
        float f;
        std::memcpy(&f, &val, 4);
        for (uint32_t c = 0; c < 4u; ++c)
            if (o.c & laneBit(c))
                out[c] = f;
    }
    static void opMFIR(Exec &x, const Op &o) { opMFIR_(x, o, RingA{x}); }
    // ILWR/ISWR: a = viT, b = viS, c = dest
    template <class A>
    static void opILWR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) * 16u;
        addr &= (x.dataSize - 1u);
        viOut(x, o, a, loadViWord(x, addr, o.c, x.s.vi[o.a]));
    }
    static void opILWR(Exec &x, const Op &o) { opILWR_(x, o, RingA{x}); }
    template <class A>
    static void opISWR_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a)
    {
        uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))) * 16u;
        addr &= (x.dataSize - 1u);
        const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.a] & 0xFFFF));
        const uint32_t words[4] = {val, val, val, val};
        store(x, a, addr, words, o.c);
    }
    static void opISWR(Exec &x, const Op &o) { opISWR_(x, o, RingA{x}); }
    template <class A>
    static void opXTOP_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.top & 0x3FFu)); }
    static void opXTOP(Exec &x, const Op &o) { opXTOP_(x, o, RingA{x}); }
    template <class A>
    static void opXITOP_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { viOut(x, o, a, static_cast<int32_t>(x.s.itop & 0x3FFu)); }
    static void opXITOP(Exec &x, const Op &o) { opXITOP_(x, o, RingA{x}); }
    template <class A>
    static void opXGKICK_(Exec &x, [[maybe_unused]] const Op &o, [[maybe_unused]] A a) { x.vu.startXgkick(static_cast<uint32_t>(static_cast<uint16_t>(x.s.vi[o.b]))); }
    static void opXGKICK(Exec &x, const Op &o) { opXGKICK_(x, o, RingA{x}); }
