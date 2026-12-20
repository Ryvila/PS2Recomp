// [legendia] VU1 recompiler, the handover of a trace's state to the interpreter, and the driver (run).
// Included inside struct Vu1Compiled (ps2_vu1_compiled.cpp); moved out of that file unchanged.

    // ---------------------------------------------------------------- handover to the interpreter
    static void setBranch(Exec &x, uint8_t br, uint32_t target)
    {
        VU1State &s = x.s;
        const bool pend = br == BR_ALWAYS || br == BR_JR || (br == BR_COND && x.taken);
        s.branchPending = pend;
        if (pend)
        {
            s.branchTarget = br == BR_JR ? x.target : target;
            s.branchDelay = 0u;
        }
    }
    static void materialize(Exec &x, const State &S, uint32_t pc, uint8_t br, uint32_t brTarget)
    {
        VU &vu = x.vu;
        const uint64_t nowc = vu.m_cycle;
        for (uint32_t r = 0; r < 32u; ++r)
        {
            uint64_t mx = 0;
            for (uint32_t c = 0; c < 4u; ++c)
            {
                vu.m_vfReady[r][c] = nowc + S.vfReady[r][c];
                mx = std::max(mx, vu.m_vfReady[r][c]);
            }
            vu.m_vfReadyMax[r] = mx;
        }
        for (uint32_t r = 0; r < 16u; ++r)
            vu.m_viReady[r] = nowc + S.viReady[r];
        for (uint32_t c = 0; c < 4u; ++c)
            vu.m_accReady[c] = nowc + S.accReady[c];
        if (S.fdivValid)
        {
            vu.m_fdiv.valid = true;
            vu.m_fdiv.readyCycle = nowc + S.fdivReady;
            vu.m_fdiv.value = x.q;
            vu.m_fdiv.statusDi = x.qDi;
        }
        vu.m_efuResourceReady = nowc + S.efuRes;
        std::vector<Pend> order = S.pend;
        std::sort(order.begin(), order.end(), [](const Pend &a, const Pend &b) { return a.seq < b.seq; });
        for (const Pend &p : order)
        {
            const uint64_t ready = nowc + p.land;
            const Cell &cell = x.ring[ready & 7u];
            switch (p.kind)
            {
            case K_FLAG:
            {
                uint32_t i = 0;
                while (vu.m_flagValid & (1u << i))
                    ++i;
                VU::FlagPipelineEntry &e = vu.m_flagPipeline[i];
                e = {};
                e.valid = true;
                vu.m_flagValid |= 1u << i;
                e.readyCycle = ready;
                e.issueCycle = ready - VU::kFmacLatency;
                e.writesMac = (p.wr & W_MAC) != 0u;
                e.writesStatus = (p.wr & W_STATUS) != 0u;
                e.writesSticky = (p.wr & W_STICKY) != 0u;
                e.writesClip = (p.wr & W_CLIP) != 0u;
                if (p.sub)
                {
                    e.mac = cell.mac;
                    e.status = cell.status;
                    e.extraSticky = cell.sticky;
                    e.clip = cell.clip;
                }
                else
                {
                    e.status = p.imm; // FSSET: sticky bits
                    e.clip = p.imm;   // FCSET
                }
                break;
            }
            case K_STORE:
            {
                uint32_t i = 0;
                while (vu.m_storeValid & (1u << i))
                    ++i;
                VU::PendingStore &st = vu.m_storePipeline[i];
                st.valid = true;
                vu.m_storeValid |= 1u << i;
                st.readyCycle = ready;
                st.address = cell.stAddr;
                st.laneMask = cell.stMask;
                std::copy(cell.stWords, cell.stWords + 4, st.words.begin());
                break;
            }
            case K_VF:
            {
                uint32_t i = 0;
                while (vu.m_vfValid & (1u << i))
                    ++i;
                VU::PendingVfWrite &w = vu.m_vfWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_vfValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.reg = p.reg;
                w.laneMask = p.lanes;
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    w.value[c] = cell.vf[p.sub][c];
                    if (p.lanes & laneBit(c))
                        vu.m_vfLatestWrite[p.reg][c] = w.sequence;
                }
                break;
            }
            case K_VI:
            {
                uint32_t i = 0;
                while (vu.m_viValid & (1u << i))
                    ++i;
                VU::PendingViWrite &w = vu.m_viWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_viValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.reg = p.reg;
                w.value = cell.vi[p.sub];
                if (p.lanes)
                    vu.m_viLatestWrite[p.reg] = w.sequence;
                break;
            }
            case K_ACC:
            {
                uint32_t i = 0;
                while (vu.m_accValid & (1u << i))
                    ++i;
                VU::PendingAccWrite &w = vu.m_accWritePipeline[i];
                w = {};
                w.valid = true;
                vu.m_accValid |= 1u << i;
                w.readyCycle = ready;
                w.sequence = ++vu.m_nextWriteSequence;
                w.laneMask = p.lanes;
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    w.value[c] = cell.acc[c];
                    if (p.lanes & laneBit(c))
                        vu.m_accLatestWrite[c] = w.sequence;
                }
                break;
            }
            }
        }
        vu.m_commitHint = 0;
        vu.m_timingNode = VU::kNoTimingNode;
        vu.m_pendingTimingFrom = VU::kNoTimingNode;
        vu.m_viBranchBackupValid = S.backupValid != 0u;
        vu.m_viBranchBackupReg = S.backupReg;
        vu.m_viBranchBackupValue = x.backup;
        x.s.pc = pc;
        x.s.ebit = S.ebit != 0u;
        x.s.haltAfterDelaySlot = false;
        x.s.branchPending = false;
        setBranch(x, br, brTarget);
        x.s.cycles = vu.m_cycle;
    }

    // ---------------------------------------------------------------- driver
    // The traces start from an empty pipeline: nothing queued, every ready time reached, no branch or halt pending.
    static bool pipelineEmpty(const VU &vu)
    {
        const VU1State &s = vu.m_state;
        if (s.branchPending || s.haltAfterDelaySlot || (s.pc & 7u) || vu.pipelinesPending() || vu.m_stopRequested)
            return false;
        const uint64_t c = vu.m_cycle;
        for (uint32_t r = 0; r < 32u; ++r)
            if (vu.m_vfReadyMax[r] > c)
                for (uint32_t k = 0; k < 4u; ++k)
                    if (vu.m_vfReady[r][k] > c)
                        return false;
        for (uint64_t v : vu.m_viReady)
            if (v > c)
                return false;
        for (uint64_t v : vu.m_accReady)
            if (v > c)
                return false;
        return vu.m_efuResourceReady <= c;
    }

    bool run(VU &vu, uint8_t *vuCode, uint32_t codeSize, uint8_t *vuData, uint32_t dataSize, GS &gs,
             PS2Memory *memory, uint32_t maxCycles)
    {
        if (!configured)
        {
            configured = true;
            maxPairs = envU32("PS2X_VU1_CMAXPAIRS", 4096u);
            maxTraces = envU32("PS2X_VU1_CMAXTRACES", 0xFFFFFFFFu);
            stats = envFlag("PS2X_VU1_STATS", false);
        }
        const bool vu1 = vu.m_unit == VU::Unit::VU1;
        codeBytes = vu1 ? 0x4000u : 0x1000u;
        pcMask = vu.microAddressMask();
        unitName = vu1 ? "vu1" : "vu0";
        if (vu1)
        {
            static const char *genDir = std::getenv("PS2X_VU1_STATIC_GEN"); // read once: run() starts every program
            static const char *elfPath = std::getenv("PS2X_VU1_STATIC_ELF");
            if (genDir && *genDir && elfPath && *elfPath)
            {
                generateFromElf(vu, elfPath, genDir);
                std::fflush(stderr);
                std::_Exit(0);
            }
        }
        if (!memory || codeSize != codeBytes || dataSize != codeBytes ||
            vuCode != (vu1 ? memory->getVU1Code() : memory->getVU0Code()) || !pipelineEmpty(vu))
        {
            if (memory && vu1)
                memory->vu1MeshNeeded(2); // (step D, second part: the interpreter runs the program)
            return false;
        }
        const uint64_t gen = vu1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
        if (gen != generation || !cur)
        {
            const size_t imagesBefore = caches.size();
            selectCode(vuCode, codeSize);
            generation = gen;
            ++stGenerations;
            closureDone = false;
            static const bool s_static = envFlag("PS2X_VU1_STATIC", false);
            if (s_static && caches.size() != imagesBefore && cur->traces.empty())
            {
                static const char *genDir = std::getenv("PS2X_VU1_GEN");
                genDeferred = genDir != nullptr;
                staticClosure(vu, vuCode);
                genDeferred = false;
                closureDone = true;
                if (genDir)
                    writeGenerated(genDir);
            }
        }
        vu.m_activeVuData = vuData;
        vu.m_activeVuDataSize = dataSize;
        vu.m_activeGs = &gs;
        vu.m_activeMemory = memory;
        // (Round toward zero: runCompiled runs this in that MXCSR mode, the only one the traces' SSE arithmetic uses.
        // fegetround/fesetround per program cost ~4 % of the feed thread's own samples in the crowd.)

        Exec x{vu, vu.m_state, vuData, dataSize};
        x.pcMask = pcMask;
        const uint64_t budgetEnd = vu.m_cycle + maxCycles;
        x.budgetEnd = budgetEnd;
        x.selfLoop = maxTraces == 0xFFFFFFFFu;
        const uint32_t startPc = vu.m_state.pc & pcMask & ~7u;
        // [legendia] The GPU model path (gs/pc/model/model_draw.h): the model program starts on a block. Its command
        // is built from the block as it is now; the program's kick sends it in the packet's place (startXgkick,
        // finishXgkick). Step C (PS2X_PC_MODEL_SKIP=1): the program is then not run at all (modelSkipBlock).
        // (Only the game's one microcode image: the block layout and modelBeforeProgram's entry points are its own.)
        {
            extern std::atomic<uint32_t> g_legendiaModelPath;
            extern std::atomic<uint64_t> g_legendiaModelStats[8];
            extern bool g_legendiaVu1SuppressKick;
            const uint32_t handled = g_legendiaModelPath.load(std::memory_order_relaxed);
            if (handled != 0u && vu1 && startPc == 0x78u && dataSize == 0x4000u && !g_legendiaVu1SuppressKick && !vu.m_modelLate &&
                curHash == 0x7de5c0997848e37bull)
            {
                const uint32_t top = vu.m_state.top & 0x3FFu;
                if (top + 0x200u <= 0x400u)
                {
                    if (vu.m_modelCmd.size() < ps2x::model::kMaxCommandBytes)
                        vu.m_modelCmd.resize(ps2x::model::kMaxCommandBytes);
                    const auto *mem = reinterpret_cast<const uint32_t (*)[4]>(vuData);
                    // Step D: the mesh of a block whose mesh packet the VIF stage knew (PS2Memory::VifPacket) is that
                    // packet's own: not copied out of VU1 memory and not hashed again.
                    const uint32_t *meshKnown = nullptr;
                    uint64_t meshKnownHash = 0u;
                    bool meshPlain = false;
                    uint32_t *meshSlot = nullptr; // (the packet's note of its slot in the renderer's pool)
                    uint32_t meshKnownN = vu.m_activeMemory ? vu.m_activeMemory->vu1PacketMesh(top, meshKnown, meshKnownHash, meshPlain, meshSlot) : 0u;
                    // (A packet without bone weights under a variant that reads them: the mesh is VU1 memory's.)
                    if (meshKnownN != 0u && meshPlain && ps2x::model::blockSkinned(mem + top))
                        meshKnownN = 0u;
                    if (meshKnownN == 0u)
                        memory->vu1MeshNeeded(2); // (the command takes its mesh from VU1 memory)
                    // PS2X_VIF_MESH_CHECK=1 (debug): the packet's kept mesh against the block in VU1 memory, with the
                    // held meshes written first (so no mesh stays unwritten in this mode); a mesh without bone
                    // weights is compared in the words its packet writes.
                    static const bool s_meshCheck = std::getenv("PS2X_VIF_MESH_CHECK") != nullptr;
                    if (s_meshCheck && meshKnownN != 0u)
                    {
                        static uint64_t s_n = 0, s_plain = 0, s_bad = 0;
                        memory->vu1MeshNeeded(2);
                        uint32_t fresh[ps2x::model::kSlotWords];
                        const uint32_t bn = mem[top + 0x15Cu][0] & 0xFFFFu;
                        bool same = bn == meshKnownN;
                        if (same)
                        {
                            ps2x::model::meshWords(mem + top, bn, fresh);
                            for (uint32_t k = 0; k < bn && same; ++k)
                                same = std::memcmp(fresh + k * ps2x::model::kVertexWords, meshKnown + k * ps2x::model::kVertexWords, meshPlain ? 64u : 96u) == 0;
                        }
                        ++s_n;
                        s_plain += meshPlain ? 1u : 0u;
                        if (!same && s_bad++ < 20u)
                            std::fprintf(stderr, "[vif mesh check] MISMATCH top=0x%x n=%u/%u plain=%d\n", top, bn, meshKnownN, meshPlain);
                        if ((s_n % 500000u) == 0u)
                            std::fprintf(stderr, "[vif mesh check] checked=%llu (without bone weights %llu) mismatches=%llu\n", (unsigned long long)s_n,
                                         (unsigned long long)s_plain, (unsigned long long)s_bad);
                    }
                    vu.m_modelCmdBytes = ps2x::model::buildCommand(mem + top, mem, top, vu.m_state.vf, vu.m_state.vi, handled, vu.m_modelCmd.data(), meshKnownN);
                    const bool meshLeftOut = vu.m_modelCmdBytes != 0u && meshKnownN != 0u && meshKnownN == (mem[top + 0x15Cu][0] & 0xFFFFu);
                    // PS2X_VIF_PACKET_VERIFY=1: the packet's mesh against the block's in VU1 memory.
                    static const bool s_verify = std::getenv("PS2X_VIF_PACKET_VERIFY") != nullptr;
                    if (s_verify && meshKnownN != 0u)
                    {
                        static uint64_t s_checked = 0, s_bad = 0;
                        uint32_t fresh[ps2x::model::kSlotWords];
                        const uint32_t bn = mem[top + 0x15Cu][0] & 0xFFFFu;
                        bool same = bn == meshKnownN;
                        if (same)
                        {
                            ps2x::model::meshWords(mem + top, bn, fresh);
                            if (meshPlain) // (the kept mesh has zeros for the weights and indices the packet does not write)
                                for (uint32_t k = 0; k < bn; ++k)
                                    std::memset(fresh + k * ps2x::model::kVertexWords + 16u, 0, 32u);
                            same = std::memcmp(fresh, meshKnown, bn * ps2x::model::kVertexWords * 4u) == 0 &&
                                   ps2x::model::meshHash(reinterpret_cast<const uint8_t *>(fresh), bn * ps2x::model::kVertexWords * 4u) == meshKnownHash;
                        }
                        ++s_checked;
                        if (!same && s_bad++ < 20u)
                        {
                            uint32_t w = 0;
                            while (bn == meshKnownN && w < bn * ps2x::model::kVertexWords && fresh[w] == meshKnown[w])
                                ++w;
                            std::fprintf(stderr, "[vif packet verify] MISMATCH top=0x%x n=%u/%u first word %u (%08x / %08x)\n", top, bn, meshKnownN, w,
                                         w < ps2x::model::kSlotWords ? fresh[w] : 0u, w < ps2x::model::kSlotWords ? meshKnown[w] : 0u);
                        }
                        if ((s_checked % 200000u) == 0u)
                            std::fprintf(stderr, "[vif packet verify] checked=%llu mismatches=%llu built=%d\n", (unsigned long long)s_checked, (unsigned long long)s_bad, vu.m_modelCmdBytes != 0u);
                    }
                    vu.m_modelCmdAddress = (top + 0x38u) * 16u;
                    vu.m_modelHeldTop = top;
                    // Step C: a block with its command is not run. Not while a GS dump is written (a dump keeps the
                    // packet beside the command; PS2X_PC_MODEL_SKIP_DUMP=1 skips anyway, for comparing), and not
                    // with the D or T bit stop on (the program has a D bit at 0xD0).
                    static const bool s_skip = envFlag("PS2X_PC_MODEL_SKIP", false) &&
                                               (!std::getenv("PS2X_GS_DUMP") || envFlag("PS2X_PC_MODEL_SKIP_DUMP", false));
                    if (s_skip && vu.m_modelCmdBytes != 0u && !vu.m_state.dBitEnabled && !vu.m_state.tBitEnabled && !vu.m_state.ebit &&
                        !vu.m_viBranchBackupValid && (meshLeftOut || (memory->vu1MeshNeeded(2), true)) &&
                        vu.modelSkipBlock(vuData, top, meshLeftOut ? meshKnown : nullptr, meshKnownHash, meshSlot))
                    {
                        // Step D, second part: the block's mesh, when its packet was known, is not written into VU1
                        // memory at all while nothing reads it (PS2Memory::vu1MeshKeep).
                        memory->vu1MeshKeep();
                        ++stPrograms;
                        return true;
                    }
                    if (meshLeftOut) // (the program runs: the command is held with its mesh)
                    {
                        ps2x::model::BlockHdr bh;
                        std::memcpy(&bh, vu.m_modelCmd.data(), sizeof(bh));
                        std::memcpy(vu.m_modelCmd.data() + bh.meshAt, meshKnown, bh.n * ps2x::model::kVertexWords * 4u);
                    }
                }
                if (vu.m_modelCmdBytes == 0u)
                {
                    g_legendiaModelStats[2].fetch_add(1u, std::memory_order_relaxed);
                    // PS2X_PC_MODEL_LOG=1: each kind of block that stays on the present path, once.
                    static const bool s_log = std::getenv("PS2X_PC_MODEL_LOG") != nullptr;
                    if (s_log && top + 0x200u <= 0x400u)
                    {
                        static std::unordered_set<uint64_t> s_seen;
                        const auto *bm = reinterpret_cast<const uint32_t (*)[4]>(vuData) + top;
                        const uint32_t *hq = bm[0x1F1], *oq = bm[0x1F3];
                        const uint64_t key = (static_cast<uint64_t>(hq[0] & 0xFFu) << 0) | (static_cast<uint64_t>(hq[1] & 0xFFu) << 8) | (static_cast<uint64_t>(hq[2] & 0xFFu) << 16) |
                                             (static_cast<uint64_t>(hq[3] & 0xFFu) << 24) | (static_cast<uint64_t>(oq[0] & 0xFFFu) << 32) | (static_cast<uint64_t>(oq[1] & 0xFFFu) << 44);
                        if (s_seen.size() < 64u && s_seen.insert(key).second)
                            std::fprintf(stderr, "[pcmodel] not built: flags=%x h3=%x h5=%x h6=%x n=%u offsets %x %x %x\n", hq[1] & 0xFFFFu, hq[0] & 0xFFFFu, hq[2] & 0xFFFFu,
                                         hq[3] & 0xFFFFu, bm[0x15C][0] & 0xFFFFu, oq[0] & 0xFFFFu, oq[1] & 0xFFFFu, oq[2] & 0xFFFFu);
                        if (s_seen.size() <= 64u && s_seen.count(key) && std::getenv("PS2X_PC_MODEL_LOG")[0] == '2')
                        {
                            // (=2: the block's packet tag by tag, the patch list applied)
                            static uint32_t pk[0x200][4];
                            static uint64_t s_last = ~0ull;
                            if (s_last != key)
                            {
                                s_last = key;
                                std::memcpy(pk, bm, sizeof(pk));
                                for (uint32_t i = 0x120u; i < 0x200u; ++i)
                                {
                                    const uint32_t idx = bm[i][3] & 0xFFFFu;
                                    if (idx == 0x7FFFu || idx >= 0x200u)
                                        break;
                                    std::memcpy(pk[idx], bm[i], 16);
                                }
                                for (uint32_t i = 0x38u, tags = 0; i < 0x15Cu && tags < 16u; ++tags)
                                {
                                    const uint64_t lo = pk[i][0] | (static_cast<uint64_t>(pk[i][1]) << 32), hi = pk[i][2] | (static_cast<uint64_t>(pk[i][3]) << 32);
                                    const uint32_t nloop = static_cast<uint32_t>(lo & 0x7FFFu), nreg = static_cast<uint32_t>((lo >> 60) & 15u);
                                    std::fprintf(stderr, "[pcmodel]   tag@%x nloop=%u eop=%u pre=%u prim=%03x flg=%u nreg=%u regs=%llx", i, nloop, static_cast<unsigned>((lo >> 15) & 1u),
                                                 static_cast<unsigned>((lo >> 46) & 1u), static_cast<unsigned>((lo >> 47) & 0x7FFu), static_cast<unsigned>((lo >> 58) & 3u), nreg,
                                                 static_cast<unsigned long long>(hi));
                                    if (nreg == 1u && (hi & 15u) == 0xEu)
                                        for (uint32_t k = 0; k < nloop && k < 6u && i + 1u + k < 0x200u; ++k)
                                            std::fprintf(stderr, " %02x=%08x%08x", pk[i + 1u + k][2] & 0xFFu, pk[i + 1u + k][1], pk[i + 1u + k][0]);
                                    std::fprintf(stderr, "\n");
                                    i += 1u + nloop * (nreg ? nreg : 16u);
                                    if ((lo >> 15) & 1u)
                                        break;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Step D, second part: a program really runs from here on. A model block's mesh that was left out of VU1
        // memory is written first (the skipped block above returned already).
        // Not for the game's other four programs (the same microcode image as above), read from their code
        // (scripts/vu1/vu1dis.py): 0x0 loads qwords 0x3F0..0x3F3, 0x30 loads 0x3F9..0x3FF, 0x2048 kicks the packet
        // at vi7 (the block's qwords 0x38..0x15B, or the command in its place) and 0x2070 only branches; each ends
        // at its own E bit. None reads a block's vertex area (0x15D..0x1EC and 0x358..0x3E7).
        const bool readsNoMesh = vu1 && dataSize == 0x4000u && curHash == 0x7de5c0997848e37bull && !vu.m_modelLate && !vu.m_state.ebit &&
                                 !vu.m_state.branchPending && (startPc == 0x0u || startPc == 0x30u || startPc == 0x2048u || startPc == 0x2070u);
        if (vu1 && !readsNoMesh)
        {
            static const bool s_plog = std::getenv("PS2X_VIF_PACKET_LOG") != nullptr;
            if (s_plog)
                memory->vu1MeshNoteProgram(startPc | (vu.m_modelLate ? 0x80000000u : 0u));
            memory->vu1MeshNeeded(2);
        }
        // [legendia] PS2X_VU1_MODEL_STATS=1 (measuring): the model program (continues at 0x78) per 600 vblanks: how
        // many of its input blocks (vertices in model space) are the same bytes as in one of the two frames before,
        // and how many with the same matrices too. Sizes what a path that keeps the meshes on the GPU would save.
        {
            static const bool s_ms = std::getenv("PS2X_VU1_MODEL_STATS") != nullptr;
            if (s_ms && vu1 && startPc == 0x78u)
            {
                extern std::atomic<uint64_t> g_legendiaVsyncTickForDebug;
                struct MS { uint64_t progs, verts, meshPrev, areaPrev, meshEver, bothPrev, skinned, flag[64], empty; };
                static MS m = {};
                static std::unordered_set<uint64_t> cur[3], prev1[3], prev2[3], ever;
                static uint64_t s_tick = 0, s_vb = 0;
                const uint64_t vb = g_legendiaVsyncTickForDebug.load(std::memory_order_relaxed);
                if (vb != s_tick)
                {
                    s_tick = vb;
                    if (!cur[0].empty())
                        for (int k = 0; k < 3; ++k) { prev2[k].swap(prev1[k]); prev1[k].swap(cur[k]); cur[k].clear(); }
                    if (vb / 600u != s_vb / 600u)
                    {
                        s_vb = vb;
                        std::fprintf(stderr, "[vu1model] vb=%llu progs=%llu verts=%llu meshPrev=%llu areaPrev=%llu meshEver=%llu bothPrev=%llu skinned=%llu distinct=%zu flags:",
                                     (unsigned long long)vb, (unsigned long long)m.progs, (unsigned long long)m.verts, (unsigned long long)m.meshPrev,
                                     (unsigned long long)m.areaPrev, (unsigned long long)m.meshEver, (unsigned long long)m.bothPrev, (unsigned long long)m.skinned, ever.size());
                        for (int f = 0; f < 64; ++f)
                            if (m.flag[f]) std::fprintf(stderr, " %02x=%llu", f, (unsigned long long)m.flag[f]);
                        std::fprintf(stderr, "\n");
                        m = MS{};
                    }
                }
                const uint32_t top = vu.m_state.top & 0x3FFu;
                auto qw = [&](uint32_t i) { return vuData + ((static_cast<size_t>(i) * 16u) & (dataSize - 1u)); };
                auto hashQ = [&](uint32_t from, uint32_t n) {
                    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
                    for (uint32_t i = 0; i < n; ++i)
                    {
                        uint64_t w[2];
                        std::memcpy(w, qw(from + i), 16);
                        h = (h ^ w[0]) * 0xFF51AFD7ED558CCDull; h ^= h >> 29;
                        h = (h ^ w[1]) * 0xC4CEB9FE1A85EC53ull; h ^= h >> 32;
                    }
                    return h;
                };
                uint32_t n, f3, f5;
                std::memcpy(&n, qw(top + 0x15Cu), 4);
                std::memcpy(&f3, qw(top + 0x1F1u), 4);
                std::memcpy(&f5, qw(top + 0x1F1u) + 4, 4);
                n &= 0xFFFFu;
                const bool skinned = (f3 & 1u) != 0u && (f5 & 0x3Eu) == 0u;
                const uint32_t stride = skinned ? 6u : 5u;
                const uint64_t hm = hashQ(top + 0x15Cu, std::min(1u + n * stride, 0x91u));
                const uint64_t ha = hashQ(top + 0x120u, 0xCDu) ^ (hashQ(top + 0x1F1u, 3u) * 131u); // (all but the matrices: the patch list with the GS state, the vertices, the constants, the flags)
                const uint64_t hb = hm ^ (hashQ(top + 0x1EDu, 14u) * 31u);
                ++m.progs; m.verts += n; m.skinned += skinned ? 1 : 0; ++m.flag[f5 & 0x3Fu];
                m.meshPrev += (prev1[0].count(hm) || prev2[0].count(hm)) ? 1 : 0;
                m.areaPrev += (prev1[1].count(ha) || prev2[1].count(ha)) ? 1 : 0;
                m.bothPrev += (prev1[2].count(hb) || prev2[2].count(hb)) ? 1 : 0;
                m.meshEver += ever.count(hm) ? 1 : 0;
                // PS2X_VU1_MODEL_VERIFY=1: the model program as plain PC code (gs/pc/model/model_program_ref.h) beside
                // VU1. At a start the reference computes what the program will leave; at the next start that is
                // compared, word by word over the packet area, with what VU1 left.
                {
                    static const bool s_verify = std::getenv("PS2X_VU1_MODEL_VERIFY") != nullptr;
                    struct MV { uint64_t blocks, unsupported, exact, wordsDiff, xyzOff1, stDiff, rgbaDiff, xyzDiff, adcDiff, otherDiff, maxXyz; };
                    static MV mv = {};
                    static std::vector<uint32_t> s_exp(0x200u * 4u), s_in(0x200u * 4u);
                    static int s_expVariant = ps2x::model::kRefUnsupported;
                    static uint32_t s_expTop = 0, s_expOff = 0, s_expOff2 = 0, s_expN = 0, s_printed = 0;
                    static uint64_t s_byVariant[8] = {}, s_exactByVariant[8] = {};
                    static bool s_have = false;
                    static uint64_t s_mvVb = 0;
                    if (s_verify)
                    {
                        if (s_have && s_expVariant != ps2x::model::kRefUnsupported && s_expTop != top)
                        {
                            ++mv.blocks;
                            bool same = true;
                            for (uint32_t i = 0x38u; i < (s_expVariant >= ps2x::model::kRefFull ? 0x15Cu : 0x120u); ++i)
                            {
                                uint32_t got[4];
                                std::memcpy(got, qw(s_expTop + i), 16);
                                const uint32_t *e = &s_exp[i * 4u];
                                const bool vert = i >= s_expOff && i < s_expOff + 3u * s_expN;
                                if (i >= s_expOff2 && i < s_expOff2 + 3u * s_expN && (i - s_expOff2) % 3u == 0u) { /* the light pass's ST */ }
                                const uint32_t kind = vert ? (i - s_expOff) % 3u : 3u;
                                for (uint32_t c = 0; c < 4u; ++c)
                                {
                                    if (got[c] == e[c])
                                        continue;
                                    same = false;
                                    ++mv.wordsDiff;
                                    const int64_t d = std::llabs(static_cast<int64_t>(static_cast<int32_t>(got[c])) - static_cast<int32_t>(e[c]));
                                    if (kind == 0u) ++mv.stDiff;
                                    else if (kind == 1u) ++mv.rgbaDiff;
                                    else if (kind == 2u && c < 3u) { ++mv.xyzDiff; mv.xyzOff1 += d <= 1 ? 1 : 0; mv.maxXyz = std::max<uint64_t>(mv.maxXyz, static_cast<uint64_t>(d)); }
                                    else if (kind == 2u) ++mv.adcDiff;
                                    else ++mv.otherDiff;
                                    static uint32_t s_printedKind[8][4] = {};
                                    if (s_printedKind[s_expVariant & 7][kind]++ < 10u)
                                    {
                                        ++s_printed;
                                        std::fprintf(stderr, "[vu1model verify] diff qw=0x%03x (vertex %u kind %u) lane %u: vu1 %08x ref %08x n=%u off=0x%x off2=0x%x variant=%d\n",
                                                     i, vert ? (i - s_expOff) / 3u : 0u, kind, c, got[c], e[c], s_expN, s_expOff, s_expOff2, s_expVariant);
                                    }
                                }
                            }
                            mv.exact += same ? 1 : 0;
                            ++s_byVariant[s_expVariant & 7]; s_exactByVariant[s_expVariant & 7] += same ? 1 : 0;
                        }
                        for (uint32_t i = 0; i < 0x200u; ++i)
                            std::memcpy(&s_in[i * 4u], qw(top + i), 16);
                        ps2x::model::RefRegs regs;
                        std::memcpy(regs.vf, vu.m_state.vf, sizeof(regs.vf));
                        std::memcpy(regs.vi, vu.m_state.vi, sizeof(regs.vi));
                        s_expVariant = ps2x::model::modelProgramRef(reinterpret_cast<const uint32_t (*)[4]>(s_in.data()), regs,
                                                                    reinterpret_cast<uint32_t (*)[4]>(s_exp.data()),
                                                                    reinterpret_cast<const uint32_t (*)[4]>(vuData), top);
                        mv.unsupported += s_expVariant == ps2x::model::kRefUnsupported ? 1 : 0;
                        s_expTop = top;
                        s_expOff = s_in[0x1F3u * 4u + 1u] & 0xFFFFu;
                        s_expN = n;
                        s_expOff2 = s_in[0x1F3u * 4u + 2u] & 0xFFFFu;
                        s_have = true;
                        if (vb / 600u != s_mvVb / 600u)
                        {
                            s_mvVb = vb;
                            std::fprintf(stderr, "[vu1model verify] vb=%llu compared=%llu exact=%llu unsupported=%llu wordsDiff=%llu st=%llu rgba=%llu xyz=%llu (off by 1: %llu, max %llu) adc=%llu other=%llu\n",
                                         (unsigned long long)vb, (unsigned long long)mv.blocks, (unsigned long long)mv.exact, (unsigned long long)mv.unsupported,
                                         (unsigned long long)mv.wordsDiff, (unsigned long long)mv.stDiff, (unsigned long long)mv.rgbaDiff, (unsigned long long)mv.xyzDiff,
                                         (unsigned long long)mv.xyzOff1, (unsigned long long)mv.maxXyz, (unsigned long long)mv.adcDiff, (unsigned long long)mv.otherDiff);
                            std::fprintf(stderr, "[vu1model verify]   by variant (compared/exact): unlit %llu/%llu skinned+light %llu/%llu light %llu/%llu skinned lit %llu/%llu lit %llu/%llu full %llu/%llu full skinned %llu/%llu\n",
                                         (unsigned long long)s_byVariant[0], (unsigned long long)s_exactByVariant[0], (unsigned long long)s_byVariant[1],
                                         (unsigned long long)s_exactByVariant[1], (unsigned long long)s_byVariant[2], (unsigned long long)s_exactByVariant[2],
                                         (unsigned long long)s_byVariant[3], (unsigned long long)s_exactByVariant[3], (unsigned long long)s_byVariant[4], (unsigned long long)s_exactByVariant[4],
                                         (unsigned long long)s_byVariant[5], (unsigned long long)s_exactByVariant[5], (unsigned long long)s_byVariant[6], (unsigned long long)s_exactByVariant[6]);
                            mv = MV{};
                        }
                    }
                }
                // PS2X_VU1_MODEL_DUMP=<dir> (with PS2X_VU1_MODEL_DUMP_FROM=<vblank>): the first 300 distinct blocks from
                // that vblank on, 0x200 qwords from XTOP at the program's start (blk_N_in.bin) and, at the next start,
                // the same qwords after the program ran (blk_N_out.bin).
                {
                    static const char *s_dir = std::getenv("PS2X_VU1_MODEL_DUMP");
                    static const uint64_t s_from = envU32("PS2X_VU1_MODEL_DUMP_FROM", 0u);
                    static std::unordered_set<uint64_t> s_dumped;
                    static int s_pending = -1;
                    static uint32_t s_pendingTop = 0;
                    auto writeBlk = [&](int id, const char *suffix, uint32_t t) {
                        char path[512];
                        std::snprintf(path, sizeof(path), "%s/blk_%03d_%s.bin", s_dir, id, suffix);
                        if (FILE *f = std::fopen(path, "wb"))
                        {
                            for (uint32_t i = 0; i < 0x200u; ++i)
                                std::fwrite(qw(t + i), 1, 16, f);
                            std::fwrite(&t, 4, 1, f);
                            std::fclose(f);
                        }
                    };
                    if (s_dir && s_pending >= 0)
                    {
                        writeBlk(s_pending, "out", s_pendingTop);
                        s_pending = -1;
                    }
                    if (s_dir && vb >= s_from && s_dumped.size() < 300u && s_dumped.insert(hm).second)
                    {
                        s_pending = static_cast<int>(s_dumped.size()) - 1;
                        s_pendingTop = top;
                        writeBlk(s_pending, "in", top);
                    }
                }
                cur[0].insert(hm); cur[1].insert(ha); cur[2].insert(hb); ever.insert(hm);
            }
        }
        ++stPrograms;
        const uint8_t dt = static_cast<uint8_t>((vu.m_state.dBitEnabled ? 1u : 0u) | (vu.m_state.tBitEnabled ? 2u : 0u));
        // A program starts (MSCAL) or continues (MSCNT) with nothing in flight; only the branch-read backup of the
        // last pair (and an E bit seen in it) can carry over.
        State s0;
        s0.dtEnabled = dt;
        s0.ebit = vu.m_state.ebit ? 1u : 0u;
        s0.backupValid = vu.m_viBranchBackupValid ? 1u : 0u;
        s0.backupReg = s0.backupValid ? vu.m_viBranchBackupReg : 0u;
        x.backup = vu.m_viBranchBackupValue;
        const bool plainStart = !s0.ebit && !s0.backupValid;
        {
            // [legendia] debug: PS2X_VU1_ENTRY_LOG=1 prints each (image, start pc, D/T, E bit, branch backup) the
            // first time a program starts there, to check the static entry analysis (phase 2).
            static const bool s_entryLog = envFlag("PS2X_VU1_ENTRY_LOG", false);
            static std::set<std::tuple<uint64_t, uint32_t, uint32_t>> s_seen;
            if (s_entryLog && s_seen.insert({curHash, startPc, (dt << 8) | (s0.ebit << 4) | s0.backupValid}).second)
                std::fprintf(stderr, "[%s entry] image=%016llx pc=0x%04x dt=%u ebit=%u backup=%u/%u\n", unitName,
                             static_cast<unsigned long long>(curHash), startPc, dt, s0.ebit, s0.backupValid, s0.backupReg);
        }
        Trace *t = plainStart ? cur->startTrace[dt][startPc / 8u] : nullptr;
        if (!t)
        {
            t = lookup(vu, vuCode, startPc, s0);
            if (plainStart)
                cur->startTrace[dt][startPc / 8u] = t;
        }
        uint32_t tracesRun = 0;
        for (;;)
        {
            if (vu.m_cycle + t->cycles + 0x20000u >= budgetEnd || tracesRun++ >= maxTraces)
            {
                kickCatchUp(vu);
                materialize(x, t->entry, t->pc, t->entry.inflight, t->entry.inflightTarget);
                ++stHandoffs;
                vu.run(vuCode, codeSize, vuData, dataSize, gs, memory, static_cast<uint32_t>(budgetEnd - vu.m_cycle));
                break;
            }
            if (t->native)
            {
                x.endPath = nullptr;
                t->native(x);
                if (x.endPath) [[unlikely]]
                    for (const int8_t *p = x.endPath; *p >= 0; ++p)
                    {
                        Trace *&n = t->next[*p];
                        if (!n)
                            n = lookup(vu, vuCode, t->nextPc[*p], t->exitState);
                        t = n;
                    }
            }
            else if (kickCatchUp(vu), ++stOpLoopRuns, true)
                for (const Op *op = t->ops.data(), *end = op + t->ops.size(); op != end; ++op)
                    op->fn(x, *op);
            Trace *nt = nullptr;
            switch (t->exit)
            {
            case X_COND:
            {
                const uint32_t k = x.taken ? 1u : 0u;
                nt = t->next[k];
                if (!nt)
                    nt = t->next[k] = lookup(vu, vuCode, t->nextPc[k], t->exitState);
                break;
            }
            case X_CONT:
                nt = t->next[0];
                if (!nt)
                    nt = t->next[0] = lookup(vu, vuCode, t->nextPc[0], t->exitState);
                break;
            case X_JR:
                for (const auto &e : t->jr)
                    if (e.first == x.target)
                    {
                        nt = e.second;
                        break;
                    }
                if (!nt)
                {
                    static const bool s_entryLog = envFlag("PS2X_VU1_ENTRY_LOG", false);
                    if (s_entryLog)
                        std::fprintf(stderr, "[%s jr] image=%016llx from=0x%04x target=0x%04x\n", unitName,
                                     static_cast<unsigned long long>(curHash), t->pc, x.target);
                    nt = lookup(vu, vuCode, x.target, t->exitState);
                    t->jr.push_back({x.target, nt});
                }
                break;
            case X_KICK:
            {
                kickCatchUp(vu); // whether the last transfer is still running depends on what is copied
                if (!vu.m_xgkick.active)
                {
                    nt = t->next[0];
                    if (!nt)
                        nt = t->next[0] = lookup(vu, vuCode, t->nextPc[0], t->exitState);
                    break;
                }
                // The previous transfer is still running: step cycles (with the commits landing in them) until
                // it ends, then continue from the state that many cycles later.
                ++stKickWaits;
                State S = t->exitState;
                std::vector<Op> ops;
                uint32_t waited = 0, plainWaited = 0, plain = 0;
                while (vu.m_xgkick.active)
                {
                    if (!pending(S))
                    {
                        // Nothing left to commit: plain cycles until PATH1 is done (in one go, counted).
                        const uint32_t k = vu.finishXgkickNow();
                        vu.m_cycle += k;
                        waited += k;
                        plainWaited += k;
                        break;
                    }
                    ops.clear();
                    plain = 0;
                    step(S, ops, plain);
                    flushTicks(ops, plain);
                    for (const Op &op : ops)
                        op.fn(x, op);
                    ++waited;
                }
                // The plain cycles still count the ready times down (64 is past every latency).
                {
                    std::vector<Op> dummy;
                    uint32_t p2 = 0;
                    for (uint32_t i = 0; i < 64u && i < plainWaited; ++i)
                        step(S, dummy, p2);
                }
                const uint32_t idx = std::min<uint32_t>(waited, 64u);
                if (t->kick.size() < 65u)
                    t->kick.assign(65u, nullptr);
                nt = t->kick[idx];
                if (!nt)
                    nt = t->kick[idx] = lookup(vu, vuCode, t->nextPc[0], S);
                break;
            }
            case X_END:
            {
                VU1State &s = x.s;
                if (t->endResolved)
                {
                    if (t->br == BR_ALWAYS)
                        s.pc = t->brTarget;
                    else if (t->br == BR_COND)
                        s.pc = x.taken ? t->brTarget : t->nextPc[0];
                    else
                        s.pc = x.target;
                    s.branchPending = false;
                }
                else
                {
                    s.pc = t->nextPc[0];
                    s.branchPending = false;
                    setBranch(x, t->br, t->brTarget);
                }
                s.ebit = false;
                s.haltAfterDelaySlot = false;
                vu.m_pendingHaltD = false;
                vu.m_pendingHaltT = false;
                vu.m_viBranchBackupValid = t->exitState.backupValid != 0u;
                vu.m_viBranchBackupReg = t->exitState.backupReg;
                vu.m_viBranchBackupValue = x.backup;
                s.cycles = vu.m_cycle;
                ++stEnded;
                break;
            }
            default: // X_HANDOFF
            {
                kickCatchUp(vu);
                materialize(x, t->exitState, t->nextPc[0], t->br, t->brTarget);
                ++stHandoffs;
                ++stHandoffAt[(static_cast<uint64_t>(t->nextPc[0]) << 8) | t->handoffWhy];
                vu.run(vuCode, codeSize, vuData, dataSize, gs, memory, static_cast<uint32_t>(budgetEnd - vu.m_cycle));
                break;
            }
            }
            {
                // [legendia] debug: PS2X_VU1_EDGE_LOG=1 counts trace -> trace transitions (native function addresses)
                // and prints the most frequent ones every 2^22 transitions.
                static const bool s_edgeLog = envFlag("PS2X_VU1_EDGE_LOG", false);
                if (s_edgeLog) [[unlikely]]
                {
                    static std::map<std::pair<const void *, const void *>, uint64_t> s_edges;
                    static uint64_t s_edgeCount = 0;
                    ++s_edges[{reinterpret_cast<const void *>(t->native), nt ? reinterpret_cast<const void *>(nt->native) : nullptr}];
                    if ((++s_edgeCount & ((1u << 22) - 1u)) == 0u)
                    {
                        std::vector<std::pair<uint64_t, std::pair<const void *, const void *>>> top;
                        for (const auto &[k, v] : s_edges)
                            top.push_back({v, k});
                        std::sort(top.rbegin(), top.rend());
                        for (size_t i = 0; i < top.size() && i < 24u; ++i)
                            std::fprintf(stderr, "[vu1 edge] %p -> %p %llu\n", top[i].second.first, top[i].second.second,
                                         static_cast<unsigned long long>(top[i].first));
                    }
                }
            }
            if (!nt)
                break;
            t = nt;
        }
        kickCatchUp(vu); // the program's end: VIF may write VU memory next
        // [legendia] The GPU model path: the model program ended without its kick (at 0x2038): the continuation at
        // 0x2048 kicks the block, and the command waits for that (modelBeforeProgram, startXgkick).
        if (vu.m_modelCmdBytes != 0u && !vu.m_modelSkip.active && vu1 && startPc == 0x78u && vu.m_state.pc == 0x2048u)
        {
            vu.m_modelHeld = true;
            vu.modelWatch();
        }
        if (stats && ((stPrograms % 5000u) == 0u || (stPrograms & (stPrograms - 1u)) == 0u))
        {
            std::cerr << "[" << unitName << " compiled] programs=" << stPrograms << " ended=" << stEnded << " handoffs=" << stHandoffs
                      << " kickWaits=" << stKickWaits << " traces=" << cur->traces.size() << " images=" << caches.size()
                      << " generations=" << stGenerations << " pairs=" << stPairsCompiled
                      << " compileMs=" << (stCompileNs / 1000000u) << " opLoopRuns=" << stOpLoopRuns << std::endl;
            int shown = 0;
            for (const auto &e : stHandoffAt)
                if (shown++ < 12)
                    std::cerr << "  handoff pc=0x" << std::hex << (e.first >> 8) << std::dec << " why=" << (e.first & 0xFFu)
                              << " n=" << e.second << std::endl;
        }
        return true;
    }
