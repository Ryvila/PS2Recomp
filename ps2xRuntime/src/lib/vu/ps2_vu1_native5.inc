// [legendia] VU1 recompiler, stage 5: traces as native code. Included inside struct Vu1Compiled.
//
// Stage 4 called the op templates with constant fields: every instruction still read and wrote the VU registers in
// VU1State (memory the compiler must assume the VU data stores may alias), so no value stayed in a host register.
// Stage 5 emits each op as its own code on locals: the 32 VF registers, the 16 VI registers, ACC, Q, I and the
// MAC/status/clip flags are local variables of the generated function, loaded from VU1State where the trace starts
// and written back where it ends (and around the few ops that run through their op template, see emit5Fallback).
// The pipeline is unchanged and still resolved when the trace is compiled: a result goes to the cell of the cycle it
// lands in (a local Cell, or the ring across trace boundaries) and the commit op at that cycle copies it into the
// register local. The arithmetic is the PC arithmetic of vu_host_float.h, the same code as the interpreter, so
// PS2X_VU1_VERIFY compares every program bit for bit. Traces are only attached when PS2X_VU1_EXACT is off.
//
// Helpers called by the generated code (always inlined, constants as template arguments).

#if defined(_MSC_VER) && !defined(__clang__)
#define N5_INLINE __forceinline
#else
#define N5_INLINE inline __attribute__((always_inline))
#endif

// FMAC: vs, t already shuffled (OPMSUB/OPMULA) and broadcast. Writes the flags of the lanes in LaneMask (bit c =
// lane c) into fc as opFmac_ does, returns the result (all four lanes; the commit takes the lanes in dest).
// [legendia] NeedStatus false: nothing reads this result's status (statusLiveness over the static closure), so the
// cell gets no status or sticky bits and the compiler drops their computation; the value is the same.
// Normalized true: the emitter passes operands already in the PS2 range (results of earlier FMACs, or put through
// vuhf::operand at the register, where the compiler can share it between uses): operand() would return them unchanged.
// [legendia] StatusNeed: the status flags (bit 0 Z, 1 S, 2 U, 3 O) some read sees, directly or through their sticky
// bits (statusLiveness, per bit). Bits not needed are left 0 in the cell. With only S needed (FSAND 0x080 after
// FSSET: "was any result negative") the value takes the fast path below and S is the sign bits: finish() takes the
// sign of the host result, which the fast path's value keeps (an underflow flushes to a signed zero), and MADD/MSUB's
// sticky S is the product's sign, which _mm_mul_ps gives the same way.
template <int F, uint32_t LaneMask, bool NeedMac, uint32_t StatusNeed = 0xFu, bool Normalized = false>
static N5_INLINE __m128 n5Fmac(__m128 vs, __m128 t, __m128 accv, Cell &fc)
{
    constexpr bool cross = F == F_OPMSUB || F == F_OPMULA;
    if constexpr (!NeedMac && (StatusNeed & ~2u) == 0u)
    {
        // [legendia] No flag of this result is read: under the threads' MXCSR (round toward zero, FTZ, DAZ; checked
        // in runCompiled) the bare SSE result of operands in the PS2 range is already vuhf::finish's value. An
        // overflow rounds to +-FLT_MAX, a result below the smallest normal flushes to a signed zero, and Inf/NaN
        // cannot arise from finite operands. Operands only need the exponent-255 clamp (DAZ reads a denormal as a
        // signed zero, as operand() makes it). Checked for all four forms on 8e8 random words, Inf/NaN/denormals and
        // the range edges included: bit for bit equal.
        const __m128 hs = Normalized ? vs : vuhf::operandNoFlags(vs), ht = Normalized ? t : vuhf::operandNoFlags(t);
        __m128 value;
        uint32_t prodSign = 0u;
        if constexpr (F == F_ADD)
            value = _mm_add_ps(hs, ht);
        else if constexpr (F == F_SUB)
            value = _mm_sub_ps(hs, ht);
        else if constexpr (F == F_MUL || F == F_OPMULA)
            value = _mm_mul_ps(hs, ht);
        else
        {
            const __m128 prod = _mm_mul_ps(hs, ht);
            const __m128 ha = Normalized ? accv : vuhf::operandNoFlags(accv);
            value = F == F_MADD ? _mm_add_ps(ha, prod) : _mm_sub_ps(ha, prod);
            if constexpr ((StatusNeed & 2u) != 0u)
                prodSign = static_cast<uint32_t>(_mm_movemask_ps(prod));
        }
        if constexpr (cross)
            value = _mm_blend_ps(value, _mm_setzero_ps(), 0x8);
        if constexpr ((StatusNeed & 2u) != 0u && LaneMask != 0u)
        {
            // cross: lane w of the value is +0 (no S), as rf.s &= 7 in the full form.
            fc.status = (static_cast<uint32_t>(_mm_movemask_ps(value)) & LaneMask) ? 2u : 0u;
            fc.sticky = (prodSign & LaneMask) ? 2u : 0u;
        }
        else
        {
            (void)fc;
            (void)prodSign;
        }
        return value;
    }
    vuhf::Flags rf, pf;
    const __m128 hs = Normalized ? vs : vuhf::operand(vs), ht = Normalized ? t : vuhf::operand(t);
    __m128 value;
    uint32_t stickyBits = 0u;
    if constexpr (F == F_ADD)
        value = vuhf::add(hs, ht, rf);
    else if constexpr (F == F_SUB)
        value = vuhf::sub(hs, ht, rf);
    else if constexpr (F == F_MUL || F == F_OPMULA)
        value = vuhf::mul(hs, ht, rf);
    else
    {
        const __m128 prod = vuhf::mul(hs, ht, pf);
        const __m128 ha = Normalized ? accv : vuhf::operand(accv);
        value = F == F_MADD ? vuhf::add(ha, prod, rf) : vuhf::sub(ha, prod, rf);
        stickyBits = ((pf.z & LaneMask) ? 1u : 0u) | ((pf.s & LaneMask) ? 2u : 0u) | ((pf.u & LaneMask) ? 4u : 0u) |
                     ((pf.o & LaneMask) ? 8u : 0u);
    }
    if constexpr (cross)
    {
        value = _mm_blend_ps(value, _mm_setzero_ps(), 0x8);
        rf.z |= 0x8u;
        rf.s &= 0x7u;
        rf.u &= 0x7u;
        rf.o &= 0x7u;
    }
    if constexpr (LaneMask != 0u && (NeedMac || StatusNeed != 0u))
    {
        const uint32_t zf = rf.z & LaneMask, sf = rf.s & LaneMask, uf = rf.u & LaneMask, of = rf.o & LaneMask;
        fc.mac = NeedMac ? (kRev4[zf] | (kRev4[sf] << 4) | (kRev4[uf] << 8) | (kRev4[of] << 12)) : 0u;
        if constexpr (StatusNeed != 0u)
        {
            fc.status = ((zf ? 1u : 0u) | (sf ? 2u : 0u) | (uf ? 4u : 0u) | (of ? 8u : 0u)) & StatusNeed;
            fc.sticky = stickyBits & StatusNeed;
        }
    }
    else
        (void)stickyBits;
    return value;
}
static N5_INLINE void n5Put(float *dst, __m128 v) { _mm_storeu_ps(dst, v); }
static N5_INLINE __m128 n5Get(const float *src) { return _mm_loadu_ps(src); }
template <int D>
static N5_INLINE __m128 n5Bc(__m128 v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(D, D, D, D)); }
template <int Kind>
static N5_INLINE __m128 n5Itof(__m128 v)
{
    const __m128 f = _mm_cvtepi32_ps(_mm_castps_si128(v));
    if constexpr (Kind == 0)
        return f;
    else
        return _mm_div_ps(f, _mm_set1_ps(Kind == 1 ? 16.0f : Kind == 2 ? 4096.0f : 32768.0f));
}
// [legendia] FTOI on four lanes: the operand's exponent-255 clamp (DAZ reads a denormal as a signed zero, which
// truncates to 0 as normalizeOperand's zero does), the scale (a power of two: exact; an overflow under round toward
// zero gives FLT_MAX, still >= 2^31), truncation, and 0x7FFFFFFF where the scaled value is >= 2^31 (cvttps gives
// 0x80000000 there, which is already the answer for <= -2^31). Equal to vuFloatToIntC(normalizeOperand(v), scale)
// for all 2^32 words and the four scales under the threads' MXCSR (checked exhaustively).
template <int Kind>
static N5_INLINE __m128 n5Ftoi(Exec &, __m128 v)
{
    static constexpr float kScale[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
    const __m128 n = vuhf::operandNoFlags(v);
    const __m128 scaled = Kind == 0 ? n : _mm_mul_ps(n, _mm_set1_ps(kScale[Kind]));
    const __m128i r = _mm_cvttps_epi32(scaled);
    return _mm_castsi128_ps(_mm_xor_si128(r, _mm_castps_si128(_mm_cmpge_ps(scaled, _mm_set1_ps(2147483648.0f)))));
}
static N5_INLINE __m128 n5Abs(__m128 v) { return _mm_and_ps(v, _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF))); }
// CLIP: the six comparisons of fs.xyz against |ft.w| (opClip_); returns the new working clip word.
static N5_INLINE uint32_t n5Clip(Exec &x, __m128 vs, __m128 vt)
{
    alignas(16) float s[4], t[4];
    _mm_store_ps(s, vs);
    _mm_store_ps(t, vt);
    uint32_t wBits = 0u;
    std::memcpy(&wBits, &t[3], sizeof(wBits));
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
    uint32_t flags = 0u;
    if (exceeds(s[0], 0x00000000u)) flags |= 0x01u;
    if (exceeds(s[0], 0x80000000u)) flags |= 0x02u;
    if (exceeds(s[1], 0x00000000u)) flags |= 0x04u;
    if (exceeds(s[1], 0x80000000u)) flags |= 0x08u;
    if (exceeds(s[2], 0x00000000u)) flags |= 0x10u;
    if (exceeds(s[2], 0x80000000u)) flags |= 0x20u;
    x.vu.m_workingClip = ((x.vu.m_workingClip << 6) | (flags & 0x3Fu)) & 0xFFFFFFu;
    return x.vu.m_workingClip;
}
// [legendia] Generated traces are VU1 code only (attached when the unit has 16 KB of micro memory, and run() takes
// them only with 16 KB of data memory): an address is the qword times 16 wrapped at 16 KB, always in range, so the
// loads and stores need no range check (the old forms checked x.dataSize at every access).
static constexpr uint32_t kN5DataMask = 0x3FF0u;
// LQ family: the quadword at addr.
static N5_INLINE __m128 n5Load(const Exec &x, uint32_t addr, __m128 old)
{
    (void)old;
    return _mm_loadu_ps(reinterpret_cast<const float *>(x.data + addr));
}
static N5_INLINE uint32_t n5Addr(const Exec &, int32_t qword) { return (static_cast<uint32_t>(qword) * 16u) & kN5DataMask; }
static N5_INLINE void n5Store(const Exec &, Cell &c, uint32_t addr, __m128 words, uint8_t mask)
{
    c.stAddr = addr;
    _mm_storeu_ps(reinterpret_cast<float *>(c.stWords), words);
    c.stMask = mask;
}
// [legendia] A store landing (opCStore_ without the range check, see kN5DataMask): the lanes in stMask (bit 3 - k =
// lane k) of the stored words over the old quadword, as one blend.
static N5_INLINE void n5CommitStore(const Exec &x, const Cell &c)
{
    alignas(16) static constexpr uint32_t kLanes[16][4] = {
        {0, 0, 0, 0}, {0, 0, 0, ~0u}, {0, 0, ~0u, 0}, {0, 0, ~0u, ~0u},
        {0, ~0u, 0, 0}, {0, ~0u, 0, ~0u}, {0, ~0u, ~0u, 0}, {0, ~0u, ~0u, ~0u},
        {~0u, 0, 0, 0}, {~0u, 0, 0, ~0u}, {~0u, 0, ~0u, 0}, {~0u, 0, ~0u, ~0u},
        {~0u, ~0u, 0, 0}, {~0u, ~0u, 0, ~0u}, {~0u, ~0u, ~0u, 0}, {~0u, ~0u, ~0u, ~0u}};
    float *dst = reinterpret_cast<float *>(x.data + c.stAddr);
    const __m128 m = _mm_load_ps(reinterpret_cast<const float *>(kLanes[c.stMask & 0xFu]));
    _mm_storeu_ps(dst, _mm_blendv_ps(_mm_loadu_ps(dst), _mm_loadu_ps(reinterpret_cast<const float *>(c.stWords)), m));
}
static N5_INLINE int32_t n5LoadVi(const Exec &x, uint32_t addr, uint32_t comp, int32_t old)
{
    (void)old;
    uint32_t v;
    std::memcpy(&v, x.data + addr + comp * 4u, 4);
    return static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
}
static N5_INLINE __m128 n5ViSplat(int32_t vi)
{
    return _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(vi & 0xFFFF)))));
}
static N5_INLINE __m128 n5FromVi(int32_t vi)
{
    return _mm_castsi128_ps(_mm_set1_epi32(static_cast<int32_t>(static_cast<int16_t>(vi & 0xFFFF))));
}
static N5_INLINE float n5Lane(__m128 v, int c)
{
    alignas(16) float f[4];
    _mm_store_ps(f, v);
    return f[c];
}
static N5_INLINE uint32_t n5LaneWord(__m128 v, int c)
{
    alignas(16) uint32_t w[4];
    _mm_store_si128(reinterpret_cast<__m128i *>(w), _mm_castps_si128(v));
    return w[c];
}

// ------------------------------------------------------------------------------------------------ emitter
// Emits one op as code on the locals v0..v31 (VF), i0..i15 (VI), acc, q, ii (I), mac, status, clip. Cells are the
// strings the stage-4 generator chose (n = this cycle, a1 = +1, a4 = +4, each "&L.." or "&x.ring[..]"). Returns
// false for an op it does not handle (emit5Fallback then runs the op template on spilled state).
struct Emit5
{
    std::string out;
    std::set<int> vfUsed, viUsed, vfWritten, viWritten;
    bool usesFallback = false;
    // [legendia] Lanes (bit c = lane c) of each VF register, of ACC and of each pipeline cell slot that hold a value
    // in the PS2 range for certain (an FMAC result, ITOF, or MAX/MIN/ABS/MOVE of such lanes): vuhf::operand returns
    // them unchanged, so FMAC operands skip it there. Unknown (state at the trace's entry, loads, FTOI, MFIR) is 0.
    std::map<int, uint8_t> nrm;
    uint8_t accNrm = 0;
    std::map<std::string, uint8_t> cellNrm;
    uint8_t vfNrm(int r) const
    {
        if (r == 0)
            return 0xF; // VF0 is the constant (0, 0, 0, 1)
        const auto it = nrm.find(r);
        return it == nrm.end() ? 0 : it->second;
    }
    uint8_t cellGet(const std::string &key) const
    {
        const auto it = cellNrm.find(key);
        return it == cellNrm.end() ? 0 : it->second;
    }
    void resetNrm()
    {
        nrm.clear();
        cellNrm.clear();
        accNrm = 0;
    }
    void vf(int r) { vfUsed.insert(r); }
    void vi(int r) { viUsed.insert(r); }
    std::string V(int r) { vf(r); return "v" + std::to_string(r); }
    std::string I(int r) { vi(r); return "i" + std::to_string(r); }
    void line(const std::string &s) { out += "    " + s + "\n"; }
    // [legendia] Each VF local vN has a twin nvN = vuhf::operand(vN), set where vN is written (and where the function
    // loads or reloads it), so an FMAC operand is normalized once per value instead of at every use (a matrix loaded
    // before a loop was clamped at every use in every iteration). Where nvN is not used the compiler drops it.
    // vuhf::operand also serves operandNoFlags' uses: under DAZ both give the same arithmetic.
    void twin(int r)
    {
        const std::string v = "v" + std::to_string(r);
        line("nv" + std::to_string(r) + " = " + (vfNrm(r) == 0xF ? v : "vuhf::operand(" + v + ")") + ";");
    }
    std::string N(int r) { vf(r); return "nv" + std::to_string(r); }
};
static std::string cellRef(const std::string &ptr) { return "(*" + ptr + ")"; } // "&L5" -> "(*&L5)"
static std::string n5Hex(uint32_t v)
{
    char b[16];
    std::snprintf(b, sizeof(b), "0x%Xu", v);
    return b;
}
// viOut: the VI result goes to cell +1 (vim 1, slot 0) or +4 (vim 2, slot 1); bk saves a register for a branch.
static void n5ViOut(Emit5 &e, const Op &o, const std::string &value, const std::string &a1, const std::string &a4)
{
    if (o.bk)
        e.line("bk = " + e.I(o.bk) + ";"); // a local, written back to x.backup where the function leaves
    if (o.vim == 1u)
        e.line(cellRef(a1) + ".vi[0] = " + value + ";");
    else if (o.vim == 2u)
        e.line(cellRef(a4) + ".vi[1] = " + value + ";");
}
static std::string n5Branch(Emit5 &e, uint8_t mode, uint8_t reg)
{
    return mode == 0u ? std::string("0") : mode == 1u ? std::string("bk") : e.I(reg);
}

bool emit5(Emit5 &e, const Op &o, const std::string &n, const std::string &a1, const std::string &a4)
{
    const char *nameC = fnName(o.fn);
    if (!nameC)
        return false;
    const std::string name = nameC;
    char b[512];
    // ---- commits
    if (o.fn == opCVf)
    {
        {
            const uint8_t m = static_cast<uint8_t>(kRev4[o.b & 0xFu]);
            e.nrm[o.a] = static_cast<uint8_t>((e.vfNrm(o.a) & ~m) | (e.cellGet(cellRef(n) + ".vf" + std::to_string(o.c)) & m));
        }
        e.vfWritten.insert(o.a);
        std::snprintf(b, sizeof(b), "%s = _mm_blend_ps(%s, n5Get(%s.vf[%u]), %u);", e.V(o.a).c_str(), e.V(o.a).c_str(), cellRef(n).c_str(), o.c, kRev4[o.b & 0xFu]);
        e.line(b);
        e.twin(o.a);
        return true;
    }
    if (o.fn == opCVf4)
    {
        e.nrm[o.a] = e.cellGet(cellRef(n) + ".vf" + std::to_string(o.c));
        e.vfWritten.insert(o.a);
        std::snprintf(b, sizeof(b), "%s = n5Get(%s.vf[%u]);", e.V(o.a).c_str(), cellRef(n).c_str(), o.c);
        e.line(b);
        e.twin(o.a);
        return true;
    }
    if (o.fn == opCVi)
    {
        e.viWritten.insert(o.a);
        std::snprintf(b, sizeof(b), "%s = static_cast<int16_t>(%s.vi[%u]);", e.I(o.a).c_str(), cellRef(n).c_str(), o.c);
        e.line(b);
        return true;
    }
    if (o.fn == opCAcc)
    {
        {
            const uint8_t m = static_cast<uint8_t>(kRev4[o.b & 0xFu]);
            e.accNrm = static_cast<uint8_t>((e.accNrm & ~m) | (e.cellGet(cellRef(n) + ".acc") & m));
        }
        std::snprintf(b, sizeof(b), "acc = _mm_blend_ps(acc, n5Get(%s.acc), %u);", cellRef(n).c_str(), kRev4[o.b & 0xFu]);
        e.line(b);
        e.line(e.accNrm == 0xF ? "nacc = acc;" : "nacc = vuhf::operand(acc);"); // ACC's twin, as nvN
        return true;
    }
    if (o.fn == opCFlagRing)
    {
        if (o.a & W_MAC)
            e.line("mac = " + cellRef(n) + ".mac;");
        if (o.a & W_STATUS)
            e.line("status = (status & 0xFF0u) | (" + cellRef(n) + ".status & 0xFu) | (((" + cellRef(n) + ".status & 0xFu) | " + cellRef(n) + ".sticky) << 6);");
        if (o.a & W_CLIP)
            e.line("clip = " + cellRef(n) + ".clip;");
        return true;
    }
    if (o.fn == opCFlagConst)
    {
        if (o.a & W_STICKY)
            e.line("status = (status & 0x03Fu) | (" + n5Hex(o.imm) + " & 0xFC0u);");
        if (o.a & W_CLIP)
            e.line("clip = " + n5Hex(o.imm) + ";");
        return true;
    }
    if (o.fn == opCQ)
    {
        e.line("q = x.q;");
        e.line("status = (status & 0xFCFu) | (x.qDi & 0x30u) | ((x.qDi & 0x30u) << 6);");
        return true;
    }
    if (o.fn == opCStore)
    {
        e.line("n5CommitStore(x, " + cellRef(n) + ");");
        return true;
    }
    // ---- upper
    if (name.rfind("opFmac<", 0) == 0)
    {
        // opFmac<F_xxx,T_yy,bool>
        const size_t c1 = name.find(','), c2 = name.find(',', c1 + 1);
        const std::string F = name.substr(7, c1 - 7), T = name.substr(c1 + 1, c2 - c1 - 1);
        const bool toAcc = name.compare(c2 + 1, 4, "true") == 0;
        const bool cross = F == "F_OPMSUB" || F == "F_OPMULA";
        const uint8_t dest = o.a, fs = o.b, ft = o.c;
        // Operands in the PS2 range: as they are when their lanes are known to be, else through vuhf::operand at the
        // register (before any broadcast or shuffle, so uses of the same register value share it).
        // No flag of the result read: the exponent-255 clamp is enough (vuhf::operandNoFlags, see n5Fmac).
        const bool needMac = (o.e & 1u) == 0u;
        // Status flags some read sees: none when statusLiveness set bit 1, else those not in bits 2-5 (per flag).
        const uint32_t statusNeed = (o.e & 2u) ? 0u : (~(static_cast<uint32_t>(o.e) >> 2) & 0xFu);
        const bool needStatus = statusNeed != 0u;
        const std::string opFn = needMac || (statusNeed & ~2u) != 0u ? "vuhf::operand(" : "vuhf::operandNoFlags(";
        auto norm = [&](int r, uint8_t lanes) { return (e.vfNrm(r) & lanes) == lanes ? e.V(r) : e.N(r); };
        std::string vs = norm(fs, 0xF), t;
        if (T == "T_VEC")
            t = norm(ft, 0xF);
        else if (T == "T_BC")
            t = "n5Bc<" + std::to_string(o.d) + ">(" + norm(ft, static_cast<uint8_t>(1u << o.d)) + ")";
        else if (T == "T_Q")
            t = opFn + "_mm_set1_ps(q))";
        else
            t = opFn + "_mm_set1_ps(ii))";
        const std::string accArg = e.accNrm == 0xF ? std::string("acc") : std::string("nacc");
        if (cross)
        {
            vs = "_mm_shuffle_ps(" + vs + ", " + vs + ", _MM_SHUFFLE(3, 0, 2, 1))";
            t = "_mm_shuffle_ps(" + t + ", " + t + ", _MM_SHUFFLE(3, 1, 0, 2))";
        }
        std::string call = "n5Fmac<" + F + ", " + std::to_string(kRev4[dest & 0xFu]) + "u, " + (needMac ? "true" : "false") + ", " +
                           std::to_string(statusNeed) + "u, true>(" + vs +
                           ", " + t + ", " + accArg + ", " + cellRef(a4) + ")";
        if (toAcc)
        {
            e.cellNrm[cellRef(a1) + ".acc"] = 0xF;
            e.line("n5Put(" + cellRef(a1) + ".acc, " + call + ");");
        }
        else if (o.vfm)
        {
            e.cellNrm[cellRef(a4) + ".vf0"] = 0xF;
            e.line("n5Put(" + cellRef(a4) + ".vf[0], " + call + ");");
        }
        else
            e.line("(void)" + call + ";");
        return true;
    }
    if (name.rfind("opMaxMin<", 0) == 0)
    {
        const bool isMax = name.compare(9, 4, "true") == 0;
        const std::string T = name.substr(name.find(',') + 1, name.find('>') - name.find(',') - 1);
        std::string t = T == "T_VEC" ? e.V(o.c) : T == "T_BC" ? "n5Bc<" + std::to_string(o.d) + ">(" + e.V(o.c) + ")" : "_mm_set1_ps(ii)";
        // The result is, lane by lane, one of the two inputs as it is.
        const uint8_t tn = T == "T_VEC" ? e.vfNrm(o.c) : T == "T_BC" ? ((e.vfNrm(o.c) >> o.d) & 1u ? 0xF : 0) : 0;
        e.cellNrm[cellRef(a4) + ".vf0"] = static_cast<uint8_t>(e.vfNrm(o.b) & tn);
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[0], ps2sf::simd::" + (isMax ? "max(" : "min(") + e.V(o.b) + ", " + t + "));");
        return true;
    }
    if (name.rfind("opItof<", 0) == 0 || name.rfind("opFtoi<", 0) == 0)
    {
        const int kind = name[7] - '0';
        // ITOF: an integer (or integer / 16, 4096, 32768) as a float is never a denormal or exponent 255.
        e.cellNrm[cellRef(a4) + ".vf0"] = name[2] == 'I' ? 0xF : 0;
        if (o.vfm)
        {
            if (name[2] == 'I')
                e.line("n5Put(" + cellRef(a4) + ".vf[0], n5Itof<" + std::to_string(kind) + ">(" + e.V(o.b) + "));");
            else
                e.line("n5Put(" + cellRef(a4) + ".vf[0], n5Ftoi<" + std::to_string(kind) + ">(x, " + e.V(o.b) + "));");
        }
        return true;
    }
    if (o.fn == opAbs)
    {
        e.cellNrm[cellRef(a4) + ".vf0"] = e.vfNrm(o.b);
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[0], n5Abs(" + e.V(o.b) + "));");
        return true;
    }
    if (o.fn == opClip)
    {
        e.line(cellRef(a4) + ".clip = n5Clip(x, " + e.V(o.b) + ", " + e.V(o.c) + ");");
        return true;
    }
    if (o.fn == opSetI)
    {
        e.line("{ uint32_t w = " + n5Hex(o.imm) + "; std::memcpy(&ii, &w, 4); }");
        return true;
    }
    // ---- lower: VF loads and stores (results to cell +4 slot 1, stores to cell +1)
    const auto qaddr = [&](const std::string &base) { return "n5Addr(x, " + base + ")"; };
    const std::string imm16 = std::to_string(static_cast<int16_t>(o.imm));
    if (o.fn == opLQ)
    {
        e.cellNrm[cellRef(a4) + ".vf1"] = 0;
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[1], n5Load(x, " + qaddr("static_cast<int32_t>(" + e.I(o.b) + " + " + imm16 + ")") + ", " + e.V(o.a) + "));");
        return true;
    }
    if (o.fn == opLQI || o.fn == opLQD)
    {
        const bool inc = o.fn == opLQI;
        e.cellNrm[cellRef(a4) + ".vf1"] = 0;
        std::string base = inc ? e.I(o.b) : (o.b != 0u ? "static_cast<int16_t>(" + e.I(o.b) + " - 1)" : e.I(o.b));
        e.line("{");
        e.line("    const int32_t base = " + base + ";");
        if (o.vfm)
            e.line("    n5Put(" + cellRef(a4) + ".vf[1], n5Load(x, " + qaddr("static_cast<uint16_t>(base)") + ", " + e.V(o.a) + "));");
        if (o.b != 0u)
            n5ViOut(e, o, inc ? "static_cast<int16_t>(base + 1)" : "base", a1, a4);
        e.line("}");
        return true;
    }
    if (o.fn == opSQ)
    {
        e.line("n5Store(x, " + cellRef(a1) + ", " + qaddr("static_cast<int32_t>(" + e.I(o.a) + " + " + imm16 + ")") + ", " + e.V(o.b) + ", " +
               std::to_string(o.c) + ");");
        return true;
    }
    if (o.fn == opSQI || o.fn == opSQD)
    {
        const bool inc = o.fn == opSQI;
        std::string base = inc ? e.I(o.a) : (o.a != 0u ? "static_cast<int16_t>(" + e.I(o.a) + " - 1)" : e.I(o.a));
        e.line("{");
        e.line("    const int32_t base = " + base + ";");
        e.line("    n5Store(x, " + cellRef(a1) + ", " + qaddr("static_cast<uint16_t>(base)") + ", " + e.V(o.b) + ", " + std::to_string(o.c) + ");");
        if (o.a != 0u)
            n5ViOut(e, o, inc ? "static_cast<int16_t>(base + 1)" : "base", a1, a4);
        e.line("}");
        return true;
    }
    if (o.fn == opILW || o.fn == opILWR)
    {
        const std::string addr = o.fn == opILW ? qaddr("static_cast<int32_t>(" + e.I(o.b) + " + " + imm16 + ")") : qaddr("static_cast<uint16_t>(" + e.I(o.b) + ")");
        const uint32_t comp = (o.c & 0x8u) ? 0u : (o.c & 0x4u) ? 1u : (o.c & 0x2u) ? 2u : 3u;
        n5ViOut(e, o, "n5LoadVi(x, " + addr + ", " + std::to_string(comp) + "u, " + e.I(o.a) + ")", a1, a4);
        return true;
    }
    if (o.fn == opISW || o.fn == opISWR)
    {
        const std::string addr = o.fn == opISW ? qaddr("static_cast<int32_t>(" + e.I(o.b) + " + " + imm16 + ")") : qaddr("static_cast<uint16_t>(" + e.I(o.b) + ")");
        e.line("n5Store(x, " + cellRef(a1) + ", " + addr + ", n5ViSplat(" + e.I(o.a) + "), " + std::to_string(o.c) + ");");
        return true;
    }
    // ---- lower: integer ALU and moves
    if (o.fn == opIADDIU || o.fn == opIADDI)
    {
        n5ViOut(e, o, "static_cast<int16_t>(" + e.I(o.b) + " + " + imm16 + ")", a1, a4);
        return true;
    }
    if (o.fn == opISUBIU)
    {
        n5ViOut(e, o, "static_cast<int16_t>(" + e.I(o.b) + " - " + imm16 + ")", a1, a4);
        return true;
    }
    if (o.fn == opIADD || o.fn == opISUB)
    {
        n5ViOut(e, o, "static_cast<int16_t>(" + e.I(o.b) + (o.fn == opIADD ? " + " : " - ") + e.I(o.c) + ")", a1, a4);
        return true;
    }
    if (o.fn == opIAND || o.fn == opIOR)
    {
        n5ViOut(e, o, "(" + e.I(o.b) + (o.fn == opIAND ? " & " : " | ") + e.I(o.c) + ")", a1, a4);
        return true;
    }
    if (o.fn == opViConst)
    {
        n5ViOut(e, o, "static_cast<int32_t>(" + n5Hex(o.imm) + ")", a1, a4);
        return true;
    }
    if (o.fn == opMOVE)
    {
        e.cellNrm[cellRef(a4) + ".vf1"] = e.vfNrm(o.b);
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[1], " + e.V(o.b) + ");");
        return true;
    }
    if (o.fn == opMR32)
    {
        {
            const uint8_t sn = e.vfNrm(o.b); // lane c takes lane c + 1
            e.cellNrm[cellRef(a4) + ".vf1"] = static_cast<uint8_t>(((sn >> 1) | (sn << 3)) & 0xFu);
        }
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[1], _mm_shuffle_ps(" + e.V(o.b) + ", " + e.V(o.b) + ", _MM_SHUFFLE(0, 3, 2, 1)));");
        return true;
    }
    if (o.fn == opMTIR)
    {
        n5ViOut(e, o, "static_cast<int32_t>(static_cast<int16_t>(n5LaneWord(" + e.V(o.b) + ", " + std::to_string(o.d) + ") & 0xFFFFu))", a1, a4);
        return true;
    }
    if (o.fn == opMFIR)
    {
        e.cellNrm[cellRef(a4) + ".vf1"] = 0;
        if (o.vfm)
            e.line("n5Put(" + cellRef(a4) + ".vf[1], n5FromVi(" + e.I(o.b) + "));");
        return true;
    }
    if (o.fn == opXTOP)
    {
        n5ViOut(e, o, "static_cast<int32_t>(x.s.top & 0x3FFu)", a1, a4);
        return true;
    }
    if (o.fn == opXITOP)
    {
        n5ViOut(e, o, "static_cast<int32_t>(x.s.itop & 0x3FFu)", a1, a4);
        return true;
    }
    // ---- flags
    if (o.fn == opFCEQ) { n5ViOut(e, o, "(((clip & 0xFFFFFFu) == " + n5Hex(o.imm) + ") ? 1 : 0)", a1, a4); return true; }
    if (o.fn == opFCAND) { n5ViOut(e, o, "(((clip & " + n5Hex(o.imm) + ") != 0u) ? 1 : 0)", a1, a4); return true; }
    if (o.fn == opFCOR) { n5ViOut(e, o, "(((clip | " + n5Hex(o.imm) + ") == 0xFFFFFFu) ? 1 : 0)", a1, a4); return true; }
    if (o.fn == opFCGET) { n5ViOut(e, o, "static_cast<int32_t>(clip & 0x0FFFu)", a1, a4); return true; }
    if (o.fn == opFCSET) { e.line("x.vu.m_workingClip = " + n5Hex(o.imm & 0xFFFFFFu) + ";"); return true; }
    if (o.fn == opFSEQ) { n5ViOut(e, o, "(((status & 0xFFFu) == " + n5Hex(o.imm) + ") ? 1 : 0)", a1, a4); return true; }
    if (o.fn == opFSAND) { n5ViOut(e, o, "static_cast<int32_t>((status & 0xFFFu) & " + n5Hex(o.imm) + ")", a1, a4); return true; }
    if (o.fn == opFSOR) { n5ViOut(e, o, "static_cast<int32_t>((status & 0xFFFu) | " + n5Hex(o.imm) + ")", a1, a4); return true; }
    if (o.fn == opFMEQ) { n5ViOut(e, o, "(((mac & 0xFFFFu) == static_cast<uint32_t>(static_cast<uint16_t>(" + e.I(o.b) + "))) ? 1 : 0)", a1, a4); return true; }
    if (o.fn == opFMAND) { n5ViOut(e, o, "static_cast<int32_t>(mac & static_cast<uint32_t>(static_cast<uint16_t>(" + e.I(o.b) + ")))", a1, a4); return true; }
    if (o.fn == opFMOR) { n5ViOut(e, o, "static_cast<int32_t>(mac | static_cast<uint32_t>(static_cast<uint16_t>(" + e.I(o.b) + ")))", a1, a4); return true; }
    // ---- FDIV
    if (o.fn == opDIV || o.fn == opRSQRT)
    {
        const char *f = o.fn == opDIV ? "hostFdiv" : "hostFrsqrt";
        e.line(std::string("{ const ps2sf::DivResult d = vuhf::") + f + "(n5LaneWord(" + e.V(o.b) + ", " + std::to_string(o.d) + "), n5LaneWord(" + e.V(o.a) +
               ", " + std::to_string(o.e) + ")); queueQ(x, d.bits, (d.invalid ? 0x10u : 0u) | (d.divByZero ? 0x20u : 0u)); }");
        return true;
    }
    if (o.fn == opSQRT)
    {
        e.line("{ const ps2sf::DivResult d = vuhf::hostFsqrt(n5LaneWord(" + e.V(o.a) + ", " + std::to_string(o.e) + ")); queueQ(x, d.bits, d.invalid ? 0x10u : 0u); }");
        return true;
    }
    // ---- control
    if (o.fn == opIB)
    {
        static const char *cmp[] = {"==", "!="};
        std::string s = "static_cast<int16_t>(" + n5Branch(e, o.d, o.b) + ")", t = "static_cast<int16_t>(" + n5Branch(e, o.e, o.a) + ")";
        std::string cond;
        switch (o.c)
        {
        case 0x28: cond = s + " " + cmp[0] + " " + t; break;
        case 0x29: cond = s + " " + cmp[1] + " " + t; break;
        case 0x2C: cond = s + " < 0"; break;
        case 0x2D: cond = s + " > 0"; break;
        case 0x2E: cond = s + " <= 0"; break;
        default: cond = s + " >= 0"; break;
        }
        e.line("x.taken = " + cond + ";");
        return true;
    }
    if (o.fn == opJR)
    {
        e.line("x.target = (static_cast<uint32_t>(static_cast<uint16_t>(" + n5Branch(e, o.d, o.b) + ")) * 8u) & x.pcMask;");
        if (o.vim)
            n5ViOut(e, o, "static_cast<int32_t>(" + n5Hex(o.imm) + ")", a1, a4);
        return true;
    }
    if (o.fn == opXGKICK)
    {
        e.line("x.vu.startXgkick(static_cast<uint32_t>(static_cast<uint16_t>(" + e.I(o.b) + ")));");
        return true;
    }
    return false;
}
