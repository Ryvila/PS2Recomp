#include "ps2recomp/matrix_product_fuser.h"
#include "ps2recomp/Emitters/function_emitter.h"
#include "ps2recomp/code_generator.h"
#include "ps2recomp/Emitters/control_flow_emitter.h"
#include "ps2recomp/gif_dma_kick_analyzer.h"
#include "ps2recomp/instructions.h"
#include "ps2recomp/r5900_decoder.h"
#include "ps2recomp/recompiler_reporter.h"
#include "ps2recomp/types.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace ps2recomp
{
    std::string localizeGprs(const std::string &fn, const std::string &functionName, bool *localized); // gpr_localizer.cpp

    namespace
    {
        // [legendia] READn( / WRITEn( -> READn_AT(pc, / WRITEn_AT(pc, and ps2TraceGuestWrite( -> ps2TraceGuestWriteAt(pc,
        // (not inside a longer name such as FAST_READ32). `scrubbed` is the code without those forms and without the
        // FAST_ accesses (which never call the runtime), to see whether anything else in it can read the pc.
        std::string withPcMemoryOps(const std::string &code, uint32_t pc, std::string &scrubbed)
        {
            static const char *names[] = {"READ8(", "READ16(", "READ32(", "READ64(", "READ128(",
                                          "WRITE8(", "WRITE16(", "WRITE32(", "WRITE64(", "WRITE128(",
                                          "ps2TraceGuestWrite("};
            char pcText[24];
            std::snprintf(pcText, sizeof(pcText), "0x%Xu, ", pc);
            std::string out;
            scrubbed.clear();
            size_t i = 0;
            while (i < code.size())
            {
                bool replaced = false;
                const bool boundary = i == 0 || !(std::isalnum(static_cast<unsigned char>(code[i - 1])) || code[i - 1] == '_');
                if (boundary)
                {
                    for (const char *n : names)
                    {
                        const size_t len = std::strlen(n);
                        if (code.compare(i, len, n) == 0)
                        {
                            const std::string base(n, len - 1);
                            out += base == "ps2TraceGuestWrite" ? std::string("ps2TraceGuestWriteAt(") : base + "_AT(";
                            out += pcText;
                            i += len;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced && (code.compare(i, 9, "FAST_READ") == 0 || code.compare(i, 10, "FAST_WRITE") == 0))
                    {
                        const size_t len = code.compare(i, 9, "FAST_READ") == 0 ? 9u : 10u;
                        out.append(code, i, len);
                        i += len;
                        replaced = true;
                    }
                }
                if (!replaced)
                {
                    out += code[i];
                    scrubbed += code[i];
                    ++i;
                }
            }
            return out;
        }
    }
    namespace
    {
        Instruction makeSyntheticDelaySlot(uint32_t address)
        {
            Instruction inst{};
            inst.address = address;
            inst.raw = 0;
            inst.opcode = OPCODE_SPECIAL;
            inst.function = SPECIAL_SLL;
            return inst;
        }

        // [legendia] EE cycle cost of one instruction in 1/8 cycles, PCSX2's model (R5900OpcodeTables.cpp, Cycles::):
        // Default 9, Branch 11, CopDefault 7, Mult 16, Div 112, MMI_Mult 24, MMI_Div 176, MMI_Default 14, FPU_Mult 32,
        // Load/Store 14; DIV.S/SQRT.S 48, RSQRT.S 64. The BIOS sets COP0 Config to 0x73003 (DIE set), so PCSX2 does
        // not double them. A block costs max(1, sum / 8) cycles (scaleblockcycles with the default EE cycle rate).
        uint32_t eeCycleEighths(const Instruction &inst)
        {
            constexpr uint32_t Default = 9u, Branch = 11u, CopDefault = 7u, Mult = 16u, Div = 112u, MmiMult = 24u,
                               MmiDiv = 176u, MmiDefault = 14u, FpuMult = 32u, Load = 14u, Store = 14u;
            const uint32_t raw = inst.raw;
            const uint32_t op = raw >> 26u;
            const uint32_t rs = (raw >> 21u) & 31u;
            const uint32_t rt = (raw >> 16u) & 31u;
            const uint32_t sa = (raw >> 6u) & 31u;
            const uint32_t funct = raw & 63u;
            switch (op)
            {
            case 0x00u: // SPECIAL
                if (funct == 0x18u || funct == 0x19u)
                    return Mult; // MULT, MULTU
                if (funct == 0x1Au || funct == 0x1Bu)
                    return Div; // DIV, DIVU
                if (funct >= 0x30u && funct <= 0x36u)
                    return Branch; // TGE..TNE
                return Default;
            case 0x01u: // REGIMM
                if (rt <= 0x03u || (rt >= 0x10u && rt <= 0x13u) || (rt >= 0x08u && rt <= 0x0Eu))
                    return Branch; // branches, traps
                return Default; // MTSAB, MTSAH
            case 0x04u: case 0x05u: case 0x06u: case 0x07u: // BEQ, BNE, BLEZ, BGTZ
            case 0x14u: case 0x15u: case 0x16u: case 0x17u: // the likely forms
                return Branch;
            case 0x10u: // COP0
                if (rs == 0x08u)
                    return Branch; // BC0x
                return CopDefault; // MFC0, MTC0, TLB*, ERET, EI, DI
            case 0x11u: // COP1
                if (rs == 0x08u)
                    return Branch; // BC1x
                if (rs == 0x00u || rs == 0x02u || rs == 0x04u || rs == 0x06u)
                    return CopDefault; // MFC1, CFC1, MTC1, CTC1
                if (rs == 0x10u) // S
                {
                    switch (funct)
                    {
                    case 0x02u: case 0x1Au: case 0x1Cu: case 0x1Du: case 0x1Eu: case 0x1Fu:
                        return FpuMult; // MUL, MULA, MADD, MSUB, MADDA, MSUBA
                    case 0x03u: case 0x04u:
                        return 48u; // DIV, SQRT
                    case 0x16u:
                        return 64u; // RSQRT
                    case 0x00u: case 0x01u: case 0x05u: case 0x06u: case 0x07u: case 0x18u: case 0x19u:
                    case 0x24u: case 0x28u: case 0x29u: case 0x30u: case 0x32u: case 0x34u: case 0x36u:
                        return CopDefault;
                    default:
                        return Default;
                    }
                }
                if (rs == 0x14u && funct == 0x20u)
                    return CopDefault; // CVT.S.W
                return Default;
            case 0x1Au: case 0x1Bu: // LDL, LDR
            case 0x1Eu: // LQ
            case 0x20u: case 0x21u: case 0x22u: case 0x23u: case 0x24u: case 0x25u: case 0x26u: case 0x27u:
            case 0x31u: case 0x36u: case 0x37u: // LWC1, LQC2, LD
                return Load;
            case 0x1Fu: // SQ
            case 0x28u: case 0x29u: case 0x2Au: case 0x2Bu: case 0x2Cu: case 0x2Du: case 0x2Eu:
            case 0x39u: case 0x3Eu: case 0x3Fu: // SWC1, SQC2, SD
                return Store;
            case 0x1Cu: // MMI
                switch (funct)
                {
                case 0x00u: case 0x01u: case 0x20u: case 0x21u: // MADD, MADDU, MADD1, MADDU1
                case 0x18u: case 0x19u: // MULT1, MULTU1
                    return Mult;
                case 0x1Au: case 0x1Bu: // DIV1, DIVU1
                    return Div;
                case 0x09u: // MMI2
                    if (sa == 0x0Du || sa == 0x1Du)
                        return MmiDiv; // PDIVW, PDIVBW
                    if (sa == 0x00u || sa == 0x04u || sa == 0x08u || sa == 0x09u || sa == 0x0Cu || sa == 0x10u ||
                        sa == 0x11u || sa == 0x14u || sa == 0x15u || sa == 0x1Cu)
                        return MmiMult; // PMADDW, PMSUBW, PMFHI, PMFLO, PMULTW, PMADDH, PHMADH, PMSUBH, PHMSBH, PMULTH
                    return MmiDefault;
                case 0x29u: // MMI3
                    if (sa == 0x0Du)
                        return MmiDiv; // PDIVUW
                    if (sa == 0x00u || sa == 0x0Cu)
                        return MmiMult; // PMADDUW, PMULTUW
                    return MmiDefault;
                default:
                    return MmiDefault;
                }
            default: // ALU immediates, J/JAL, COP2 (VU0 macro), CACHE, PREF, ...
                return Default;
            }
        }

        bool isSyscallOrBreak(const Instruction &inst)
        {
            return (inst.raw >> 26u) == 0u && ((inst.raw & 63u) == 0x0Cu || (inst.raw & 63u) == 0x0Du);
        }
    }

    FunctionEmitter::FunctionEmitter(CodeGenerator &codeGenerator)
        : m_codeGenerator(codeGenerator)
    {
    }

    std::string FunctionEmitter::emit(
        const Function &function,
        const std::vector<Instruction> &instructions,
        bool useHeaders)
    {
        CodeGenerator &cg = m_codeGenerator;
        std::stringstream ss;
        cg.m_currentFunctionName = function.name;

        if (useHeaders)
        {
            ss << "#include <stdexcept>\n";
            ss << "#include \"ps2_runtime_macros.h\"\n";
            if (cg.m_hostFloat) // [legendia] the PS2_V*_H forms (RecompilerConfig::hostFloatRanges)
                ss << "#include \"ps2_host_float.h\"\n";
            ss << "#include \"ps2_runtime.h\"\n";
            ss << "#include <ps2_recompiled_functions.h>\n";
            ss << "#include <ps2_recompiled_stubs.h>\n\n";
            ss << "#include \"ps2_syscalls.h\"\n";
            ss << "#include \"ps2_stubs.h\"\n\n";
            ss << "#ifdef PS2_FUNCTION_LOG_TRACKER\n";
            ss << "#include \"ps2_log.h\"\n";
            ss << "#endif\n\n";
        }

        CodeGenerator::AnalysisResult analysisResult = cg.collectInternalBranchTargets(function, instructions);
        std::vector<uint32_t> resumeTargets(analysisResult.resumeEntryPoints.begin(),
                                            analysisResult.resumeEntryPoints.end());
        auto resumeIt = cg.m_resumeEntryTargetsByOwner.find(function.start);
        if (resumeIt != cg.m_resumeEntryTargetsByOwner.end())
        {
            resumeTargets.insert(resumeTargets.end(), resumeIt->second.begin(), resumeIt->second.end());
        }
        std::sort(resumeTargets.begin(), resumeTargets.end());
        resumeTargets.erase(std::unique(resumeTargets.begin(), resumeTargets.end()), resumeTargets.end());
        for (uint32_t target : resumeTargets)
        {
            analysisResult.entryPoints.insert(target);
        }

        const std::unordered_set<uint32_t> &internalTargets = analysisResult.entryPoints;
        ConstantRegisterState constantRegisters;
        GifDmaKickPlan gifDmaKickPlan{};
        ss << "// Function: " << function.name << "\n";
        ss << "// Address: 0x" << std::hex << function.start << " - 0x" << function.end << std::dec << "\n";

        std::string sanitizedName = cg.getFunctionName(function.start);
        if (sanitizedName.empty())
        {
            std::stringstream nameBuilder;
            nameBuilder << "Errorfunc_" << std::hex << function.start;
            sanitizedName = nameBuilder.str();
        }

        // [legendia] Game hooks (RecompilerConfig::gameHooks, functionHooks) in this function: declare the runtime's hook.
        const bool functionHook = cg.m_functionHooks.contains(function.start);
        for (const Instruction &inst : instructions)
        {
            if (functionHook || cg.m_gameHooks.contains(inst.address))
            {
                ss << "void legendiaGameHook(uint32_t address, uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);\n";
                break;
            }
        }
        ss << "void " << sanitizedName << "(uint8_t* rdram, R5900Context* ctx, PS2Runtime *runtime) {\n";
        ss << "#ifdef PS2_FUNCTION_LOG_TRACKER\n";
        ss << "    PS_LOG_ENTRY(\"" << sanitizedName << "\");\n";
        ss << "#endif\n";
        ss << "\n";
        // [legendia] RecompilerConfig::functionHooks: on entry (pc = the start, also when the start is a resume
        // target), the hook may take the call over.
        if (functionHook)
            ss << "    if (ctx->pc == 0x" << std::hex << function.start << "u) {\n"
               << "        legendiaGameHook(0x" << (0x80000000u | function.start) << "u, rdram, ctx, runtime);\n"
               << "        if (ctx->pc != 0x" << function.start << "u) return;\n"
               << "    }\n" << std::dec;
        if (!resumeTargets.empty())
        {
            ss << "    switch (ctx->pc) {\n";
            for (uint32_t target : resumeTargets)
            {
                ss << "        case 0x" << std::hex << target << "u: goto label_" << target << ";\n"
                   << std::dec;
            }
            ss << "        default: break;\n";
            ss << "    }\n\n";
        }
        ss << "    ctx->pc = 0x" << std::hex << function.start << "u;\n"
           << std::dec;
        ss << "\n";

        // [legendia] PS2X_RECOMP_NO_MATRIX=1 leaves the matrix products as single instructions (to compare with).
        static const bool fuseMatrices = [] { const char *v = std::getenv("PS2X_RECOMP_NO_MATRIX"); return !v || v[0] != '1'; }();
        bool usesMatrices = false;
        bool lastInstructionWasControlFlow = false;
        uint32_t blockEighths = 0u; // [legendia] EE cycles (1/8) of the straight-line run since the last label/branch

        for (size_t i = 0; i < instructions.size(); ++i)
        {
            const Instruction &inst = instructions[i];
            lastInstructionWasControlFlow = inst.hasDelaySlot;

            if (internalTargets.contains(inst.address))
            {
                constantRegisters.clear();
                if (blockEighths != 0u)
                    ss << "    runtime->eeAddCycles8(" << blockEighths << "u);\n";
                blockEighths = 0u;
                ss << "label_" << std::hex << inst.address << std::dec << ":\n";
            }

            if (cg.m_emitInstructionComments)
            {
                ss << "    // 0x" << std::hex << inst.address << ": 0x" << inst.raw << std::dec;
                std::string disassembly = R5900Decoder::disassembleInstruction(inst);
                if (!disassembly.empty())
                {
                    ss << "  " << disassembly;
                }
                ss << "\n";
            }

            try
            {
                if (inst.hasDelaySlot)
                {
                    const bool hasDecodedDelaySlot =
                        i + 1 < instructions.size() &&
                        instructions[i + 1].address == inst.address + 4u;

                    Instruction syntheticDelaySlot{};
                    const Instruction *delaySlot = nullptr;
                    if (hasDecodedDelaySlot)
                    {
                        delaySlot = &instructions[i + 1];
                    }
                    else
                    {
                        syntheticDelaySlot = makeSyntheticDelaySlot(inst.address + 4u);
                        delaySlot = &syntheticDelaySlot;
                    }

                    ss << "    runtime->eeEndBlock(" << (blockEighths + eeCycleEighths(inst) + eeCycleEighths(*delaySlot))
                       << "u);\n";
                    blockEighths = 0u;

                    if (hasDecodedDelaySlot && internalTargets.contains(delaySlot->address))
                    {
                        // [legendia] The fallthrough skips the resume block of the delay slot (control_flow_emitter.cpp).
                        ss << "    goto label_br_0x" << std::hex << inst.address << ";\n";
                        ss << "label_" << delaySlot->address << std::dec << ":\n";
                    }

                    if (gifDmaKickPlan.valid &&
                        gifDmaKickPlan.completesInDelaySlot &&
                        gifDmaKickPlan.branchIndex == i &&
                        hasDecodedDelaySlot)
                    {
                        ss << cg.handleBranchDelaySlots(
                            inst,
                            *delaySlot,
                            function,
                            analysisResult,
                            gifDmaDelaySlotOverride(*delaySlot, gifDmaKickPlan, cg.m_emitInstructionComments));
                        gifDmaKickPlan = {};
                    }
                    else
                    {
                        ss << cg.handleBranchDelaySlots(inst, *delaySlot, function, analysisResult);
                    }

                    if (hasDecodedDelaySlot)
                    {
                        ++i; // Skip delay slot instruction (handled inside branch logic)
                    }
                    constantRegisters.clear();
                }
                else
                {
                    blockEighths += eeCycleEighths(inst);
                    if (isSyscallOrBreak(inst))
                    {
                        // A SYSCALL/BREAK ends the block (an exception). FlushCache's extra cycles are charged by
                        // the kernel's FlushCache itself.
                        ss << "    runtime->eeEndBlock(" << blockEighths << "u);\n";
                        blockEighths = 0u;
                    }

                    if (!gifDmaKickPlan.valid)
                    {
                        gifDmaKickPlan = tryBuildGifDmaKickPlan(instructions, i, constantRegisters, internalTargets);
                    }

                    if (gifDmaKickPlan.suppresses(i))
                    {
                        const size_t slot = gifDmaKickPlan.slotFor(i);
                        emitGifDmaCapture(ss, gifDmaKickPlan, slot, "    ");

                        if (gifDmaKickPlan.completesAt(i))
                        {
                            ss << "    ctx->pc = 0x" << std::hex << inst.address << "u;\n"
                               << std::dec;
                            ss << "    " << gifDmaKickCall(gifDmaKickPlan) << "\n";
                            gifDmaKickPlan = {};
                        }

                        updateConstantRegisters(inst, constantRegisters);
                        continue;
                    }

                    // [legendia] A matrix product: its instructions as one operation (matrix_product_fuser.h). Not with
                    // live VU0 flags, which each instruction sets, nor in a function with PC arithmetic, nor with a
                    // game hook on one of them.
                    if (fuseMatrices && !gifDmaKickPlan.valid && !cg.m_vu0FlagsLive && !cg.m_hostFloat)
                    {
                        const MatrixProductRun run = matchMatrixProduct(instructions, i, internalTargets);
                        bool hooked = false;
                        for (size_t k = 0; k < run.count; ++k)
                            hooked = hooked || cg.m_gameHooks.contains(instructions[i + k].address);
                        if (run.count != 0 && !hooked)
                        {
                            updateConstantRegisters(inst, constantRegisters);
                            for (size_t k = 1; k < run.count; ++k)
                            {
                                const Instruction &part = instructions[i + k];
                                blockEighths += eeCycleEighths(part);
                                updateConstantRegisters(part, constantRegisters);
                                if (cg.m_emitInstructionComments)
                                    ss << "    // 0x" << std::hex << part.address << ": 0x" << part.raw << std::dec << "  "
                                       << R5900Decoder::disassembleInstruction(part) << "\n";
                            }
                            ss << "    " << run.code << "\n";
                            usesMatrices = true;
                            i += run.count - 1;
                            continue;
                        }
                    }

                    const MemoryAccessHint memoryHint = resolveMemoryAccessHint(inst, constantRegisters);
                    // [legendia] Guest loads and stores carry the instruction's pc (READn_AT / WRITEn_AT,
                    // ps2TraceGuestWriteAt): they store it to ctx only on the runtime's slow path.
                    std::string scrubbed;
                    const std::string translated = withPcMemoryOps(cg.translateInstruction(inst, memoryHint), inst.address, scrubbed);
                    // [legendia] The pc is stored only before an instruction whose code can read it otherwise:
                    // runtime calls and exceptions, a game hook, a memory access without its pc. Branches, calls,
                    // returns and checkpoints store it themselves; an instruction that only computes does not.
                    const bool needsPc = cg.m_gameHooks.contains(inst.address) || isSyscallOrBreak(inst) ||
                                         scrubbed.find("READ") != std::string::npos ||
                                         scrubbed.find("WRITE") != std::string::npos ||
                                         scrubbed.find("TraceGuest") != std::string::npos ||
                                         scrubbed.find("runtime") != std::string::npos ||
                                         scrubbed.find("Signal") != std::string::npos ||
                                         scrubbed.find("throw") != std::string::npos ||
                                         scrubbed.find("ctx->pc") != std::string::npos ||
                                         scrubbed.find("return") != std::string::npos ||
                                         scrubbed.find("ps2_") != std::string::npos;
                    if (needsPc)
                        ss << "    ctx->pc = 0x" << std::hex << inst.address << "u;\n" << std::dec;
                    ss << "    " << translated;
                    if (inst.isMmio)
                    {
                        ss << " // MMIO: 0x" << std::hex << inst.mmioAddress << std::dec;
                    }
                    ss << "\n";
                    if (cg.m_gameHooks.contains(inst.address))
                        ss << "    legendiaGameHook(0x" << std::hex << inst.address << std::dec << "u, rdram, ctx, runtime);\n";

                    updateConstantRegisters(inst, constantRegisters);
                }
            }
            catch (const std::exception &e)
            {
                if (cg.m_reporter)
                {
                    std::ostringstream msg;
                    msg << "translation failed: " << e.what() << " raw=0x" << std::hex << inst.raw;
                    cg.m_reporter->errorAt("codegen", function.name, inst.address, msg.str());
                }

                throw;
            }
        }

        // Fallthrough with no terminating branch: publish the next PC so the EE dispatcher does not re-enter this function.
        if (!instructions.empty() && !lastInstructionWasControlFlow)
        {
            if (blockEighths != 0u)
                ss << "    runtime->eeEndBlock(" << blockEighths << "u);\n";
            ss << "    ctx->pc = 0x" << std::hex << function.end << "u;\n"
               << std::dec;
        }

        // [legendia] Running on past the end: into the function the table gives the next address, as a tail call
        // (ControlFlowEmitter::staticTransfer). Reached only when the code falls through (ctx->pc is the end then).
        if (!instructions.empty() && ControlFlowEmitter::tailTransfersOn())
        {
            const auto next = cg.m_directCallTargets.find(function.end);
            if (next != cg.m_directCallTargets.end())
                ss << "    PS2X_TRANSFER_TO(" << next->second << ", 0x" << std::hex << function.end << std::dec << "u);\n";
        }
        ss << "}\n";
        std::string text = ss.str();
        if (usesMatrices && useHeaders)
        {
            const std::string macros = "#include \"ps2_runtime_macros.h\"\n";
            text.insert(text.find(macros) + macros.size(), "#include \"ps2_vu0_matrix.h\"\n");
        }
        // [legendia] Registers as locals (gpr_localizer.cpp); PS2X_RECOMP_NO_LOCALIZE=1 leaves them in ctx.
        static const bool s_noLocalize = [] { const char *v = std::getenv("PS2X_RECOMP_NO_LOCALIZE"); return v && v[0] == '1'; }();
        if (s_noLocalize)
            return text;
        return localizeGprs(text, sanitizedName, nullptr);
    }
}
