// [legendia] VU1Interpreter is written in several files:
//   ps2_vu1_core.cpp    made and reset, the arithmetic and the flags, the delayed writes queued and committed, the
//                       cycles advanced, a pair's timing, execute / resume / run (this file)
//   ps2_vu1_upper.cpp   the upper instructions
//   ps2_vu1_lower.cpp   the lower instructions
//   ps2_vu1_decode.cpp  what an instruction pair reads and writes, the decoded pairs' cache
//   ps2_vu1_xgkick.cpp  the XGKICK transfer
//   ps2_vu1_model.cpp   the GPU model path
//   ps2_vu1_internal.h  what they share
// The recompiler (traces, native code) is ps2_vu1_compiled.cpp and its parts.
#include "ps2_vu1_internal.h"

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    m_compiled = legendiaMakeVu1Compiled(); // VU0 micro programs use the same traces
    reset();
}

void VU1Interpreter::resetScheduler()
{
    m_flagPipeline = {};
    m_fdiv = {};
    m_commitHint = 0; // [legendia]
    m_efu = {};
    m_storePipeline = {};
    m_vfWritePipeline = {};
    m_viWritePipeline = {};
    m_accWritePipeline = {};
    m_flagValid = m_storeValid = m_vfValid = m_viValid = m_accValid = 0u; // [legendia]
    resetXgkickFields(m_xgkick); // [legendia] was m_xgkick = {} (a 64 KB clear per program)
    m_vfReady = {};
    m_vfReadyMax = {};
    m_timingNode = kNoTimingNode; // [legendia]
    m_pendingTimingFrom = kNoTimingNode;
    m_viReady = {};
    m_accReady = {};
    m_vfLatestWrite = {};
    m_viLatestWrite = {};
    m_accLatestWrite = {};
    m_nextWriteSequence = 0;
    m_efuResourceReady = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    m_commitHint = 0; // [legendia]
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        uint32_t bits = 0u;
        uint8_t flags = 0u, productFlags = 0u;
        bool productSum = false;
        if (calculateFmacPs2Result(component, bits, flags, productFlags, productSum))
        {
            std::memcpy(&result[component], &bits, sizeof(bits));
            laneFlags[component] = flags;
            continue;
        }

        uint32_t f = 0u;
        result[component] = normalizeResult(result[component], f);
        laneFlags[component] = static_cast<uint8_t>(f);
    }
}

// [legendia] FMAC arithmetic of one lane, bit-exact with the PS2 (ps2_softfloat.h): raw operand words (exponent 0
// is zero, exponent 255 an ordinary number), additions with the smaller operand cut below one guard bit, the
// Booth multiplier, truncation, overflow to +-0x7FFFFFFF and underflow to +-0 with their flags. The VU's
// MADDA/MSUBA overflow carry from a previous ACC overflow is not modelled (unknown on hardware): ACC is treated
// as for the EE FPU, which the hardware tests cover.
bool VU1Interpreter::calculateFmacPs2Result(uint32_t component, uint32_t &bits, uint8_t &flags,
                                            uint8_t &productFlags, bool &productSum) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const bool accForm = op >= 0x3Cu;
    const uint8_t code = accForm ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : op;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    enum Kind
    {
        Add,
        Sub,
        Madd,
        Msub,
        Mul,
        Cross
    };
    Kind kind;
    int t = 0; // 0..3: broadcast field, 4: Q, 5: I, 6: vector
    if (code <= 0x03u)
    {
        kind = Add;
        t = code & 3;
    }
    else if (code <= 0x07u)
    {
        kind = Sub;
        t = code & 3;
    }
    else if (code <= 0x0Bu)
    {
        kind = Madd;
        t = code & 3;
    }
    else if (code <= 0x0Fu)
    {
        kind = Msub;
        t = code & 3;
    }
    else if (code >= 0x18u && code <= 0x1Bu)
    {
        kind = Mul;
        t = code & 3;
    }
    else
    {
        switch (code)
        {
        case 0x1Cu: kind = Mul; t = 4; break;
        case 0x1Eu: kind = Mul; t = 5; break;
        case 0x20u: kind = Add; t = 4; break;
        case 0x21u: kind = Madd; t = 4; break;
        case 0x22u: kind = Add; t = 5; break;
        case 0x23u: kind = Madd; t = 5; break;
        case 0x24u: kind = Sub; t = 4; break;
        case 0x25u: kind = Msub; t = 4; break;
        case 0x26u: kind = Sub; t = 5; break;
        case 0x27u: kind = Msub; t = 5; break;
        case 0x28u: kind = Add; t = 6; break;
        case 0x29u: kind = Madd; t = 6; break;
        case 0x2Au: kind = Mul; t = 6; break;
        case 0x2Cu: kind = Sub; t = 6; break;
        case 0x2Du: kind = Msub; t = 6; break;
        case 0x2Eu: kind = Cross; t = 6; break; // OPMSUB (fd), OPMULA (ACC)
        default: return false;
        }
    }

    const auto word = [](float v)
    {
        uint32_t w;
        std::memcpy(&w, &v, sizeof(w));
        return w;
    };
    static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
    static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
    const uint32_t sw = word(m_state.vf[fs][kind == Cross ? crossLeft[component] : component]);
    uint32_t tw;
    if (t < 4)
        tw = word(m_state.vf[ft][t]);
    else if (t == 4)
        tw = word(m_state.q);
    else if (t == 5)
        tw = word(m_state.i);
    else
        tw = word(m_state.vf[ft][kind == Cross ? crossRight[component] : component]);
    const uint32_t accw = word(m_state.acc[component]);

    const bool opmsub = kind == Cross && !accForm;
    productSum = kind == Madd || kind == Msub || opmsub;
    // [legendia] vuhf::fmacLane: PC arithmetic (vu_host_float.h), or the exact model with PS2X_VU1_EXACT=1.
    int laneKind = 0;
    switch (kind)
    {
    case Add: laneKind = 0; break;
    case Sub: laneKind = 1; break;
    case Mul: laneKind = 2; break;
    case Madd: laneKind = 3; break;
    case Msub: laneKind = 4; break;
    case Cross: laneKind = opmsub ? 4 : 2; break;
    }
    uint8_t pf = 0u;
    bits = vuhf::fmacLane(laneKind, accw, sw, tw, flags, pf);
    if (kind == Cross && component == 3u)
    {
        bits = 0u; // OPMSUB/OPMULA leave an exact 0 in w (its product still feeds OPMSUB's sticky bits)
        flags = 1u;
    }
    productFlags = productSum ? static_cast<uint8_t>(pf & 0xFu) : 0u;
    return true;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    // Product-sum instructions report Z/S/U/O from the add/subtract result as current flags, while every product
    // condition accumulates into the corresponding sticky flag.
    uint32_t extraSticky = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        uint32_t bits = 0u;
        uint8_t flags = 0u, productFlags = 0u;
        bool productSum = false;
        if (calculateFmacPs2Result(component, bits, flags, productFlags, productSum) && productSum)
            extraSticky |= productFlags;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = nullptr;
    for (FlagPipelineEntry &candidate : m_flagPipeline)
    {
        if (!candidate.valid)
        {
            entry = &candidate;
            break;
        }
    }
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }

    *entry = {};
    entry->valid = true;
    m_flagValid |= 1u << static_cast<uint32_t>(entry - m_flagPipeline.data()); // [legendia]
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    m_commitHint = std::min(m_commitHint, entry->readyCycle); // [legendia]
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.status = static_cast<uint32_t>(immediate) & 0xFC0u;
            entry.writesSticky = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFEu);
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFFDu);
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            m_flagValid |= 1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()); // [legendia]
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFAu);
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    // [legendia] value is already the PS2 result (ps2sf::div/sqrt/rsqrt); exponent 255 is a number, kept as is.
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    m_commitHint = std::min(m_commitHint, m_fdiv.readyCycle); // [legendia]
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, entry.readyCycle); // [legendia]
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

void VU1Interpreter::queueStore(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    for (PendingStore &store : m_storePipeline)
    {
        if (!store.valid)
        {
            store.valid = true;
            m_storeValid |= 1u << static_cast<uint32_t>(&store - m_storePipeline.data()); // [legendia]
            store.readyCycle = m_cycle + 1u;
            m_commitHint = std::min(m_commitHint, store.readyCycle); // [legendia]
            store.address = address;
            store.laneMask = laneMask;
            std::copy(words, words + 4, store.words.begin());
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFCu);
}

void VU1Interpreter::queueVfWrite(uint8_t reg, uint8_t laneMask,
                                  const float value[4], uint32_t latency)
{
    if (reg == 0u || laneMask == 0u)
        return;
    for (PendingVfWrite &write : m_vfWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_vfValid |= 1u << static_cast<uint32_t>(&write - m_vfWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_vfLatestWrite[reg][component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF7u);
}

void VU1Interpreter::queueViWrite(uint8_t reg, int32_t value, uint32_t latency)
{
    if (reg == 0u)
        return;
    for (PendingViWrite &write : m_viWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_viValid |= 1u << static_cast<uint32_t>(&write - m_viWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.value = value;
            m_viLatestWrite[reg] = write.sequence;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF6u);
}

void VU1Interpreter::queueAccWrite(uint8_t laneMask, const float value[4], uint32_t latency)
{
    if (laneMask == 0u)
        return;
    for (PendingAccWrite &write : m_accWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            m_accValid |= 1u << static_cast<uint32_t>(&write - m_accWritePipeline.data()); // [legendia]
            write.readyCycle = m_cycle + latency;
            m_commitHint = std::min(m_commitHint, write.readyCycle); // [legendia]
            write.sequence = ++m_nextWriteSequence;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_accLatestWrite[component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFF5u);
}

void VU1Interpreter::commitReadyPipelines()
{
    // [legendia] This runs every VU cycle. Nothing queued becomes ready before m_commitHint, and one pass both
    // commits what is ready and finds the next ready cycle (entries are only marked invalid; queue sites reset them).
    if (m_cycle < m_commitHint)
        return;
    uint64_t nextReady = UINT64_MAX;
    for (uint32_t bits = m_flagValid; bits != 0u; bits &= bits - 1u) // [legendia] valid entries only
    {
        FlagPipelineEntry &entry = m_flagPipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (entry.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, entry.readyCycle);
            continue;
        }

        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
        {
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        }
        if (entry.writesClip)
            m_state.clip = entry.clip;
        entry.valid = false;
        m_flagValid &= ~(1u << static_cast<uint32_t>(&entry - m_flagPipeline.data()));
    }

    if (m_fdiv.valid)
    {
        if (m_fdiv.readyCycle <= m_cycle)
        {
            m_state.q = m_fdiv.value;
            const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
            m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
            m_fdiv = {};
        }
        else
            nextReady = std::min(nextReady, m_fdiv.readyCycle);
    }

    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
            continue;
        if (entry.readyCycle <= m_cycle)
        {
            m_state.p = entry.value;
            entry.valid = false;
        }
        else
            nextReady = std::min(nextReady, entry.readyCycle);
    }

    for (uint32_t bits = m_storeValid; bits != 0u; bits &= bits - 1u)
    {
        PendingStore &store = m_storePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (store.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, store.readyCycle);
            continue;
        }
        if (m_activeVuData && store.address + 16u <= m_activeVuDataSize)
        {
            uint32_t oldWords[4]{};
            std::memcpy(oldWords, m_activeVuData + store.address, sizeof(oldWords));
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((store.laneMask & laneForComponent(component)) != 0u)
                {
                    oldWords[component] = store.words[component];
                    vu1DepsWrite(store.address, static_cast<uint8_t>(1u << component));
                }
            }
            std::memcpy(m_activeVuData + store.address, oldWords, sizeof(oldWords));
        }
        store.valid = false;
        m_storeValid &= ~(1u << static_cast<uint32_t>(&store - m_storePipeline.data()));
    }

    for (uint32_t bits = m_vfValid; bits != 0u; bits &= bits - 1u)
    {
        PendingVfWrite &write = m_vfWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_vfLatestWrite[write.reg][component] == write.sequence)
            {
                m_state.vf[write.reg][component] = write.value[component];
            }
        }
        write.valid = false;
        m_vfValid &= ~(1u << static_cast<uint32_t>(&write - m_vfWritePipeline.data()));
    }

    for (uint32_t bits = m_viValid; bits != 0u; bits &= bits - 1u)
    {
        PendingViWrite &write = m_viWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        if (m_viLatestWrite[write.reg] == write.sequence)
            m_state.vi[write.reg] = static_cast<int16_t>(write.value);
        write.valid = false;
        m_viValid &= ~(1u << static_cast<uint32_t>(&write - m_viWritePipeline.data()));
    }

    for (uint32_t bits = m_accValid; bits != 0u; bits &= bits - 1u)
    {
        PendingAccWrite &write = m_accWritePipeline[static_cast<uint32_t>(__builtin_ctz(bits))];
        if (write.readyCycle > m_cycle)
        {
            nextReady = std::min(nextReady, write.readyCycle);
            continue;
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_accLatestWrite[component] == write.sequence)
            {
                m_state.acc[component] = write.value[component];
            }
        }
        write.valid = false;
        m_accValid &= ~(1u << static_cast<uint32_t>(&write - m_accWritePipeline.data()));
    }
    m_commitHint = nextReady;
}

void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    m_state.cycles = m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    commitReadyPipelines();
    progressXgkick();
}

void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
        advanceOneCycle();
}

bool VU1Interpreter::pipelinesPending() const
{
    if (m_fdiv.valid || m_xgkick.active)
        return true;
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            return true;
    return (m_flagValid | m_storeValid | m_vfValid | m_viValid | m_accValid) != 0u; // [legendia]
}

void VU1Interpreter::flushPipelines()
{
    while (pipelinesPending())
        advanceOneCycle();
}

uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    const InstructionUsage *usages[2] = {
        &decoded.upperUsage,
        &decoded.lowerUsage};
    for (const InstructionUsage *usage : usages)
    {
        if (!usage)
            continue;
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            if (m_vfReadyMax[access.reg] <= ready)
                continue; // [legendia] no lane of this register is pending past `ready`
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((access.lanes & laneForComponent(component)) != 0u)
                    ready = std::max(ready, m_vfReady[access.reg][component]);
            }
        }
        for (uint32_t bits = usage->viRead & 0xFFFEu; bits != 0u; bits &= bits - 1u) // [legendia] set bits only
        {
            const uint32_t reg = static_cast<uint32_t>(__builtin_ctz(bits));
            if (reg < m_viReady.size())
                ready = std::max(ready, m_viReady[reg]);
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((usage->accRead & laneForComponent(component)) != 0u)
                ready = std::max(ready, m_accReady[component]);
        }
    }

    if (decoded.lowerUsage.pipeline == PipelineFdiv && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitQ && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerUsage.pipeline == PipelineXgkick && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u &&
        decoded.suppressedLowerVf != lowerWrite.reg)
    {
        const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                     ? decoded.lowerUsage.vfLatency
                                     : decoded.lowerUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((lowerWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[lowerWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[lowerWrite.reg] = std::max(m_vfReadyMax[lowerWrite.reg], m_cycle + latency);
    }

    const VfAccess upperWrite = decoded.upperUsage.vfWrite;
    if (upperWrite.reg != 0u)
    {
        const uint32_t latency = decoded.upperUsage.vfLatency != 0u
                                     ? decoded.upperUsage.vfLatency
                                     : decoded.upperUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((upperWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[upperWrite.reg][component] = m_cycle + latency;
        }
        m_vfReadyMax[upperWrite.reg] = std::max(m_vfReadyMax[upperWrite.reg], m_cycle + latency);
    }

    for (uint32_t reg = 1; reg < m_viReady.size(); ++reg)
    {
        if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            m_viReady[reg] = m_cycle + (decoded.lowerUsage.viLatency != 0u ? decoded.lowerUsage.viLatency : decoded.lowerUsage.latency);
    }
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((decoded.upperUsage.accWrite & laneForComponent(component)) != 0u)
            m_accReady[component] = m_cycle + kAccForwardLatency;
    }
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    if ((pc & 7u) != 0u)
        return decodeInstructionPair(vuCode, pc);

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return decodeInstructionPair(vuCode, pc);

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return decodeInstructionPair(vuCode, pc);
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

uint32_t g_legendiaVu1ProgStart = 0u; // [legendia]
uint64_t g_legendiaVu1KickHash = 0u;  // [legendia] hash of XGKICK packets since the program started
bool g_legendiaVu1SuppressKick = false; // [legendia] PS2X_VU1_VERIFY candidate runs hash their packets only
// [legendia] With PS2X_VU1_DUMP, one byte per executed VU1 pair (written to coverage.txt as program entries arrive).
static uint8_t *g_legendiaVu1Coverage = nullptr;
Vu1DepsTracker *g_vu1Deps = nullptr; // [legendia] PS2X_VU1_DEPS (ps2_vu1_detail.h)

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    if (m_modelSkip.active || m_modelCmdBytes != 0u) // [legendia] the GPU model path
        modelBeforeProgram(startPC & microAddressMask());
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    if (m_unit == Unit::VU1) // [legendia] debug stats: which microprograms run and how many XGKICKs each issues
    {
        extern uint32_t g_legendiaVu1ProgStart;
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        g_legendiaVu1ProgStart = m_state.pc;
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 prog", m_state.pc);
        // PS2X_VU1_DUMP=<dir>: write each distinct micro memory image (code_<hash>.bin) and the start addresses
        // run from it (entries.txt: "<hash> <startpc> <count>" on exit-free append), for the VU1 recompiler.
        static const char *s_dumpDir = std::getenv("PS2X_VU1_DUMP");
        if (s_dumpDir && memory)
        {
            static uint64_t s_lastGeneration = UINT64_MAX;
            static uint64_t s_hash = 0u;
            static std::set<std::pair<uint64_t, uint32_t>> s_seen;
            const uint64_t generation = memory->getVU1CodeGeneration();
            if (generation != s_lastGeneration)
            {
                s_lastGeneration = generation;
                uint64_t h = 1469598103934665603ull; // FNV-1a over the whole micro memory
                for (uint32_t i = 0; i < codeSize; ++i)
                    h = (h ^ vuCode[i]) * 1099511628211ull;
                s_hash = h;
                char path[512];
                std::snprintf(path, sizeof(path), "%s/code_%016llx.bin", s_dumpDir, static_cast<unsigned long long>(h));
                if (FILE *probe = std::fopen(path, "rb"))
                    std::fclose(probe);
                else if (FILE *f = std::fopen(path, "wb"))
                {
                    std::fwrite(vuCode, 1, codeSize, f);
                    std::fclose(f);
                }
            }
            static uint8_t s_coverage[0x800] = {};
            static uint32_t s_starts = 0u;
            static uint32_t s_lastCount = 0u;
            g_legendiaVu1Coverage = s_coverage;
            if ((++s_starts & 0x3FFu) == 0u)
            {
                uint32_t count = 0u;
                for (uint8_t c : s_coverage)
                    count += c;
                if (count != s_lastCount)
                {
                    s_lastCount = count;
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/coverage_%016llx.txt", s_dumpDir, static_cast<unsigned long long>(s_hash));
                    if (FILE *f = std::fopen(path, "w"))
                    {
                        for (uint32_t i = 0; i < 0x800u; ++i)
                            if (s_coverage[i])
                                std::fprintf(f, "%04x\n", i * 8u);
                        std::fclose(f);
                    }
                }
            }
            if (s_seen.insert({s_hash, m_state.pc}).second)
            {
                char path[512];
                std::snprintf(path, sizeof(path), "%s/entries.txt", s_dumpDir);
                if (FILE *f = std::fopen(path, "a"))
                {
                    std::fprintf(f, "%016llx %04x\n", static_cast<unsigned long long>(s_hash), m_state.pc);
                    std::fclose(f);
                }
            }
        }
    }
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    // [legendia] Stage 2: precompiled traces when enabled (they hand over to run() where they cannot continue).
    if (m_compiledEnabled && m_compiled && !g_legendiaVu1Coverage &&
        runCompiled(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles))
        return;
    if (memory)
        memory->vu1MeshNeeded(2); // (step D: a mesh left out of VU1 memory is written before a program really runs)
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    if (m_modelSkip.active || m_modelCmdBytes != 0u) // [legendia] the GPU model path
        modelBeforeProgram(m_state.pc);
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_timingNode = kNoTimingNode; // [legendia] the timing state may be mid-program; look it up again
    m_pendingTimingFrom = kNoTimingNode;
    // [legendia] Stage 2: the traces also continue a program (they check that the pipeline is empty first).
    if (m_compiledEnabled && m_compiled && !g_legendiaVu1Coverage &&
        runCompiled(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles))
        return;
    if (memory)
        memory->vu1MeshNeeded(2); // (step D: a mesh left out of VU1 memory is written before a program really runs)
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

std::string VU1Interpreter::timingKey(uint32_t pc) const
{
    // [legendia] Everything calculatePairReadyCycle reads, relative to the current cycle (anything already ready
    // counts as 0), plus the pc. XGKICK is left out: its pairs always compute their stall.
    std::string key;
    key.reserve(4 + 32 * 4 + 16 + 4 + 8);
    auto rel = [this](uint64_t ready) -> char
    {
        const uint64_t d = ready > m_cycle ? ready - m_cycle : 0u;
        return static_cast<char>(d > 255u ? 255u : d);
    };
    key.append(reinterpret_cast<const char *>(&pc), sizeof(pc));
    for (uint32_t reg = 0; reg < 32u; ++reg)
        for (uint32_t c = 0; c < 4u; ++c)
            key.push_back(rel(m_vfReady[reg][c]));
    for (uint32_t reg = 0; reg < 16u; ++reg)
        key.push_back(rel(m_viReady[reg]));
    for (uint32_t c = 0; c < 4u; ++c)
        key.push_back(rel(m_accReady[c]));
    key.push_back(m_fdiv.valid ? static_cast<char>(1 + static_cast<unsigned char>(rel(m_fdiv.readyCycle))) : 0);
    key.push_back(rel(m_efuResourceReady));
    for (const ScalarPipelineEntry &entry : m_efu)
        key.push_back(entry.valid ? static_cast<char>(1 + static_cast<unsigned char>(rel(entry.readyCycle))) : 0);
    return key;
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const int previousRoundingMode = std::fegetround();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    const uint64_t budgetEnd = m_cycle + maxCycles;
    bool programEnded = false;
    while (m_cycle < budgetEnd && !m_stopRequested)
    {
        commitReadyPipelines();
        if (m_state.pc + 8u > codeSize)
            break;

        const DecodedInstructionPair decoded = getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
        if (Vu1DepsTracker *t = g_vu1Deps) // [legendia] PS2X_VU1_DEPS
        {
            for (const InstructionUsage *u : {&decoded.upperUsage, &decoded.lowerUsage})
            {
                for (uint32_t r = 0; r < u->vfReadCount; ++r)
                    if (u->vfRead[r].reg != 0u)
                        t->vfRbw[u->vfRead[r].reg] |= static_cast<uint8_t>(u->vfRead[r].lanes & ~t->vfW[u->vfRead[r].reg]);
                t->viRbw |= static_cast<uint16_t>(u->viRead & ~t->viW & ~1u);
                t->accRbw |= static_cast<uint8_t>(u->accRead & ~t->accW);
                if (u->readsClip && !t->clipW)
                    t->clipRbw = true;
            }
            for (const InstructionUsage *u : {&decoded.upperUsage, &decoded.lowerUsage})
            {
                if (u->vfWrite.reg != 0u)
                    t->vfW[u->vfWrite.reg] |= u->vfWrite.lanes;
                t->viW |= u->viWrite;
                t->accW |= u->accWrite;
                if (u->writesClip)
                    t->clipW = true;
                if (u->pipeline == PipelineXgkick)
                    ++t->kicks;
            }
        }
        if (g_legendiaVu1Coverage && m_unit == Unit::VU1 && m_state.pc < 0x4000u) // [legendia] PS2X_VU1_DUMP coverage
            g_legendiaVu1Coverage[m_state.pc / 8u] = 1u;
        if (decoded.upperUsage.reserved || decoded.lowerUsage.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            break;
        }

        // [legendia] Timing graph: replay the recorded stall along a known path; otherwise look the (pc, timing
        // state) node up, recording its stall the first time. XGKICK pairs wait on a data-dependent transfer.
        const bool dynamicStall = !m_timingMemo || decoded.lowerUsage.pipeline == PipelineXgkick;
        uint64_t readyCycle;
        if (dynamicStall)
        {
            readyCycle = calculatePairReadyCycle(decoded);
            m_timingNode = kNoTimingNode;
            m_pendingTimingFrom = kNoTimingNode;
        }
        else
        {
            TimingGraph &graph = *m_timingGraph;
            const uint64_t generation = memory ? memory->getVU1CodeGeneration() : 0u;
            if (graph.codeGeneration != generation)
            {
                graph.codeGeneration = generation;
                graph.nodes.clear();
                graph.byKey.clear();
                m_timingNode = kNoTimingNode;
            }
            if (m_timingNode == kNoTimingNode)
            {
                const std::string key = timingKey(m_state.pc);
                auto it = graph.byKey.find(key);
                if (it == graph.byKey.end())
                {
                    TimingNode node;
                    node.pc = m_state.pc;
                    node.stall = static_cast<uint32_t>(calculatePairReadyCycle(decoded) - m_cycle);
                    it = graph.byKey.emplace(key, static_cast<uint32_t>(graph.nodes.size())).first;
                    graph.nodes.push_back(node);
                }
                m_timingNode = it->second;
                if (m_pendingTimingFrom != kNoTimingNode)
                {
                    TimingNode &from = graph.nodes[m_pendingTimingFrom];
                    for (uint32_t k = 0; k < 2u; ++k)
                        if (from.nextPc[k] == UINT32_MAX)
                        {
                            from.nextPc[k] = m_state.pc;
                            from.nextNode[k] = m_timingNode;
                            break;
                        }
                    m_pendingTimingFrom = kNoTimingNode;
                }
            }
            readyCycle = m_cycle + graph.nodes[m_timingNode].stall;
        }
        while (readyCycle > m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                advanceTo(budgetEnd);
                break;
            }
            advanceTo(readyCycle);
            if (dynamicStall)
                readyCycle = calculatePairReadyCycle(decoded);
        }
        if (m_cycle >= budgetEnd)
            break;

        uint8_t writtenVi = 0u;
        int32_t oldVi = 0;
        for (uint32_t reg = 1; reg < 16u; ++reg)
        {
            if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            {
                writtenVi = static_cast<uint8_t>(reg);
                oldVi = m_state.vi[reg];
                break;
            }
        }

        const VfAccess upperWrite = decoded.upperUsage.vfWrite;
        const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
        const bool hasUpperWrite = upperWrite.reg != 0u;
        const bool hasLowerWrite = lowerWrite.reg != 0u && decoded.suppressedLowerVf != lowerWrite.reg;
        const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lowerWrite.reg != upperWrite.reg);
        float oldUpperVf[4]{};
        float newUpperVf[4]{};
        float oldLowerVf[4]{};
        float newLowerVf[4]{};
        float oldAcc[4]{};
        float newAcc[4]{};
        if (hasUpperWrite)
            std::memcpy(oldUpperVf, m_state.vf[upperWrite.reg], sizeof(oldUpperVf));
        if (hasDistinctLowerWrite)
            std::memcpy(oldLowerVf, m_state.vf[lowerWrite.reg], sizeof(oldLowerVf));
        if (decoded.upperUsage.accWrite != 0u)
            std::memcpy(oldAcc, m_state.acc, sizeof(oldAcc));

        if (decoded.iBit)
        {
            execUpper(decoded.upper);
            float immediate = 0.0f;
            std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
            m_state.i = immediate; // [legendia] I holds the raw word (FMAC reads raw words)
        }
        else if (decoded.upperVfShadowReg != 0u)
        {
            float oldVf[4]{};
            float upperVf[4]{};
            std::memcpy(oldVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(oldVf));
            execUpper(decoded.upper);
            std::memcpy(upperVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(upperVf));
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        oldVf,
                        sizeof(oldVf));
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        upperVf,
                        sizeof(upperVf));
        }
        else
        {
            execUpper(decoded.upper);
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
        }

        m_viBranchBackupValid = false;

        if (hasUpperWrite)
        {
            std::memcpy(newUpperVf, m_state.vf[upperWrite.reg], sizeof(newUpperVf));
            std::memcpy(m_state.vf[upperWrite.reg], oldUpperVf, sizeof(oldUpperVf));
            const uint32_t latency =
                decoded.upperUsage.vfLatency != 0u
                    ? decoded.upperUsage.vfLatency
                    : decoded.upperUsage.latency;
            queueVfWrite(upperWrite.reg, upperWrite.lanes, newUpperVf, latency);
        }
        if (hasDistinctLowerWrite)
        {
            std::memcpy(newLowerVf, m_state.vf[lowerWrite.reg], sizeof(newLowerVf));
            std::memcpy(m_state.vf[lowerWrite.reg], oldLowerVf, sizeof(oldLowerVf));
            const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                         ? decoded.lowerUsage.vfLatency
                                         : decoded.lowerUsage.latency;
            queueVfWrite(lowerWrite.reg, lowerWrite.lanes, newLowerVf, latency);
        }
        if (decoded.upperUsage.accWrite != 0u)
        {
            std::memcpy(newAcc, m_state.acc, sizeof(newAcc));
            std::memcpy(m_state.acc, oldAcc, sizeof(oldAcc));
            // ACC is forwarded to the next upper instruction. Its arithmetic
            // flags still use the normal four-cycle FMAC timeline.
            queueAccWrite(decoded.upperUsage.accWrite, newAcc,
                          kAccForwardLatency);
        }
        if (writtenVi != 0u)
        {
            const int32_t newVi = m_state.vi[writtenVi];
            m_state.vi[writtenVi] = oldVi;
            const uint32_t latency =
                decoded.lowerUsage.viLatency != 0u
                    ? decoded.lowerUsage.viLatency
                    : decoded.lowerUsage.latency;
            queueViWrite(writtenVi, newVi, latency);
        }

        markPairWrites(decoded);
        if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
            recordViWriteForBranch(writtenVi, oldVi);

        m_state.vf[0][0] = 0.0f;
        m_state.vf[0][1] = 0.0f;
        m_state.vf[0][2] = 0.0f;
        m_state.vf[0][3] = 1.0f;
        m_state.vi[0] = 0;

        uint32_t nextPc = m_state.pc + 8u;
        if (nextPc >= codeSize)
            nextPc = 0u;
        m_state.pc = nextPc;

        if (m_state.branchPending)
        {
            if (m_state.branchDelay == 0u)
            {
                m_state.pc = m_state.branchTarget & microAddressMask();
                m_state.branchPending = false;
            }
            else
            {
                --m_state.branchDelay;
            }
        }
        if (m_timingNode != kNoTimingNode)
        {
            // [legendia] Follow (or record) the edge to the next pair's node. The pair's issue cycle advances by one
            // (advanceOneCycle below), which the successor's state already accounts for when it is recorded.
            m_pendingTimingFrom = m_timingNode;
            m_timingNode = kNoTimingNode;
            TimingNode &node = m_timingGraph->nodes[m_pendingTimingFrom];
            for (uint32_t k = 0; k < 2u; ++k)
                if (node.nextPc[k] == m_state.pc)
                {
                    m_timingNode = node.nextNode[k];
                    m_pendingTimingFrom = kNoTimingNode;
                    break;
                }
        }

        const bool dHalt = decoded.dBit && m_state.dBitEnabled;
        const bool tHalt = decoded.tBit && m_state.tBitEnabled;
        const bool haltBit = dHalt || tHalt;
        const bool haltBranch = haltBit && decoded.lowerUsage.pipeline == PipelineBranch;

        if (m_state.haltAfterDelaySlot)
        {
            m_state.stoppedByD = m_pendingHaltD;
            m_state.stoppedByT = m_pendingHaltT;
            programEnded = true;
        }
        else if (m_state.ebit)
            programEnded = true;
        else if (haltBit && !haltBranch)
        {
            m_state.stoppedByD = dHalt;
            m_state.stoppedByT = tHalt;
            programEnded = true;
        }
        else if (decoded.eBit)
            m_state.ebit = true;
        else if (haltBranch)
        {
            m_state.haltAfterDelaySlot = true;
            m_pendingHaltD = dHalt;
            m_pendingHaltT = tHalt;
        }

        advanceOneCycle();
        if (programEnded)
            break;
    }

    if (!programEnded && m_unit == Unit::VU0 && m_cycle >= budgetEnd)
    {
        static int s_vu0BudgetLog = 0; // [legendia]
        if (s_vu0BudgetLog++ < 20)
            std::cerr << "[vu0] cycle budget exhausted pc=0x" << std::hex << m_state.pc << std::dec << std::endl;
    }
    if (!programEnded && m_unit == Unit::VU1 && m_cycle >= budgetEnd)
    {
        // [legendia] debug stats: a microprogram ran out of its cycle budget and was cut off.
        extern uint32_t g_legendiaVu1ProgStart;
        extern void legendiaCountEvent(const char *kind, uint32_t value);
        extern bool g_legendiaPrimStats; // PS2X_GS_PRIM_STATS set: a byte test instead of a call when off
        if (g_legendiaPrimStats)
            legendiaCountEvent("VU1 budget hit prog", g_legendiaVu1ProgStart);
        static int s_budgetLog = 0;
        if (s_budgetLog++ < 20)
            std::cerr << "[vu1] cycle budget exhausted prog=0x" << std::hex << g_legendiaVu1ProgStart << " pc=0x" << m_state.pc << std::dec << std::endl;
    }
    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);
}
