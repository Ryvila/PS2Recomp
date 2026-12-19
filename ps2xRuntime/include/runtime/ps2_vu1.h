#ifndef PS2_VU1_H
#define PS2_VU1_H

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ps2_softfloat.h"

class GS;
class PS2Memory;
struct Vu1Compiled; // [legendia] VU1 recompiler stage 2 (src/lib/vu/ps2_vu1_compiled.cpp)

struct VU1State
{
    float vf[32][4];
    int32_t vi[16];
    float acc[4];
    float q;
    float p;
    float i;
    uint32_t r;
    uint32_t pc;
    uint32_t mac;
    uint32_t clip;
    uint32_t status;
    uint64_t cycles;
    bool ebit;
    bool haltAfterDelaySlot;
    bool dBitEnabled;
    bool tBitEnabled;
    bool stoppedByD;
    bool stoppedByT;
    uint32_t top;  // VIF TOP visible to XTOP
    uint32_t itop; // VIF ITOP visible to XITOP

    bool branchPending;
    uint32_t branchTarget;
    uint32_t branchDelay;
};

class VU1Interpreter
{
public:
    enum class Unit : uint8_t
    {
        VU0,
        VU1
    };

    explicit VU1Interpreter(Unit unit = Unit::VU1);

    void reset();

    void execute(uint8_t *vuCode, uint32_t codeSize,
                 uint8_t *vuData, uint32_t dataSize,
                 GS &gs, PS2Memory *memory = nullptr,
                 uint32_t startPC = 0, uint32_t top = 0, uint32_t itop = 0,
                 uint32_t maxCycles = 65536);

    void resume(uint8_t *vuCode, uint32_t codeSize,
                uint8_t *vuData, uint32_t dataSize,
                GS &gs, PS2Memory *memory = nullptr,
                uint32_t top = 0, uint32_t itop = 0, uint32_t maxCycles = 65536);

    VU1State &state() { return m_state; }
    const VU1State &state() const { return m_state; }

    // [legendia] Timing graph (first stage of the VU1 recompiler): a pair's stall depends only on its pc and the
    // pipeline timing state relative to the current cycle (each program starts with an empty pipeline), so stalls are
    // recorded once per (pc, timing state) and replayed along known paths. Copies of the interpreter share the graph.
    void setTimingMemo(bool enabled) { m_timingMemo = enabled; }
    // [legendia] Stage 2: run VU1 programs as precompiled traces (straight op lists per (pc, pipeline state)) that
    // work on this interpreter's own state and hand over to the interpreter where a trace cannot continue.
    void setCompiled(bool enabled) { m_compiledEnabled = enabled; }
    // [legendia] The GPU model path: VU1 data memory or the microcode is about to be written where a model block
    // that was not run (or whose command waits for its kick) still depends on it (PS2Memory's watch). lights: only
    // the lights' qwords (1014..1020).
    void modelItem(bool strips, const uint8_t *data, uint32_t n, const uint8_t *vuData, PS2Memory *memory);
    void modelTouched(bool lights);

private:
    friend struct Vu1Compiled;
    std::shared_ptr<Vu1Compiled> m_compiled; // shared between copies, like the timing graph
    bool m_compiledEnabled = false;
    bool runCompiled(uint8_t *vuCode, uint32_t codeSize, uint8_t *vuData, uint32_t dataSize,
                     GS &gs, PS2Memory *memory, uint32_t maxCycles);

    struct TimingNode
    {
        uint32_t pc = 0;
        uint32_t stall = 0;
        // Successor nodes by next pc (a pair has at most two: fall-through/branch target or jump target).
        uint32_t nextPc[2] = {UINT32_MAX, UINT32_MAX};
        uint32_t nextNode[2] = {UINT32_MAX, UINT32_MAX};
    };
    struct TimingGraph
    {
        uint64_t codeGeneration = UINT64_MAX;
        std::vector<TimingNode> nodes;
        std::unordered_map<std::string, uint32_t> byKey;
    };
    static constexpr uint32_t kNoTimingNode = UINT32_MAX;
    std::string timingKey(uint32_t pc) const;
    std::shared_ptr<TimingGraph> m_timingGraph = std::make_shared<TimingGraph>();
    uint32_t m_timingNode = kNoTimingNode;
    uint32_t m_pendingTimingFrom = kNoTimingNode; // node whose edge to the next pair is still unknown
    bool m_timingMemo = false;

    enum Pipeline : uint8_t
    {
        PipelineNone = 0,
        PipelineFmac,
        PipelineLsu,
        PipelineFdiv,
        PipelineEfu,
        PipelineIalu,
        PipelineBranch,
        PipelineXgkick
    };

    struct VfAccess
    {
        uint8_t reg = 0;
        uint8_t lanes = 0;
    };

    struct InstructionUsage
    {
        std::array<VfAccess, 2> vfRead{};
        VfAccess vfWrite{};
        uint8_t vfReadCount = 0;
        uint16_t viRead = 0;
        uint16_t viWrite = 0;
        uint8_t accRead = 0;
        uint8_t accWrite = 0;
        uint8_t latency = 0;
        uint8_t vfLatency = 0;
        uint8_t viLatency = 0;
        Pipeline pipeline = PipelineNone;
        bool waitQ = false;
        bool waitP = false;
        bool readsClip = false;
        bool writesClip = false;
        bool delaysNextBranchRead = false;
        bool reserved = false;
    };

    struct DecodedInstructionPair
    {
        uint32_t lower = 0;
        uint32_t upper = 0;
        InstructionUsage lowerUsage{};
        InstructionUsage upperUsage{};
        bool iBit = false;
        bool eBit = false;
        bool mBit = false;
        bool dBit = false;
        bool tBit = false;
        uint8_t upperVfShadowReg = 0;
        uint8_t suppressedLowerVf = 0;
    };

    struct FlagPipelineEntry
    {
        uint64_t readyCycle = 0;
        uint64_t issueCycle = 0;
        uint32_t mac = 0;
        uint32_t status = 0;
        uint32_t extraSticky = 0;
        uint32_t clip = 0;
        bool valid = false;
        bool writesMac = false;
        bool writesStatus = false;
        bool writesSticky = false;
        bool writesClip = false;
    };

    struct ScalarPipelineEntry
    {
        uint64_t readyCycle = 0;
        float value = 0.0f;
        uint32_t statusDi = 0;
        bool valid = false;
    };

    struct PendingStore
    {
        uint64_t readyCycle = 0;
        uint32_t address = 0;
        std::array<uint32_t, 4> words{};
        uint8_t laneMask = 0;
        bool valid = false;
    };

    struct PendingVfWrite
    {
        uint64_t readyCycle = 0;
        uint64_t sequence = 0;
        std::array<float, 4> value{};
        uint8_t reg = 0;
        uint8_t laneMask = 0;
        bool valid = false;
    };

    struct PendingViWrite
    {
        uint64_t readyCycle = 0;
        uint64_t sequence = 0;
        int32_t value = 0;
        uint8_t reg = 0;
        bool valid = false;
    };

    struct PendingAccWrite
    {
        uint64_t readyCycle = 0;
        uint64_t sequence = 0;
        std::array<float, 4> value{};
        uint8_t laneMask = 0;
        bool valid = false;
    };

    struct XgkickPipeline
    {
        static constexpr uint32_t kBufferSize = 0x10000u;
        std::array<uint8_t, kBufferSize> packet{};
        uint32_t sourceAddress = 0;
        uint32_t totalBytes = 0;
        uint32_t copiedBytes = 0;
        uint32_t currentTagEnd = 0;
        uint32_t cycleCredit = 0;
        uint64_t issueCycle = 0;
        bool active = false;
        bool currentTagEop = false;
        bool model = false; // [legendia] the GPU model path sends this kick's block as a command (m_modelKick)
    };

    static constexpr uint32_t kFmacLatency = 4u;
    static constexpr uint32_t kAccForwardLatency = 1u;
    static constexpr uint32_t kMaxFlagEntries = 8u;
    static constexpr uint32_t kMaxPendingStores = 8u;
    static constexpr uint32_t kMaxPendingVfWrites = 16u;
    static constexpr uint32_t kMaxPendingViWrites = 8u;
    static constexpr uint32_t kMaxPendingAccWrites = 8u;
    static constexpr uint32_t kMaxDecodedPairs = 0x4000u / 8u;

    Unit m_unit;
    VU1State m_state;
    std::array<DecodedInstructionPair, kMaxDecodedPairs> m_decodedCodeCache{};
    const uint8_t *m_cachedVuCode = nullptr;
    const PS2Memory *m_cachedMemory = nullptr;
    uint32_t m_cachedCodeSize = 0;
    uint64_t m_cachedCodeGeneration = 0;
    bool m_decodedCodeCacheValid = false;

    std::array<FlagPipelineEntry, kMaxFlagEntries> m_flagPipeline{};
    ScalarPipelineEntry m_fdiv{};
    std::array<ScalarPipelineEntry, 2> m_efu{};
    std::array<PendingStore, kMaxPendingStores> m_storePipeline{};
    std::array<PendingVfWrite, kMaxPendingVfWrites> m_vfWritePipeline{};
    std::array<PendingViWrite, kMaxPendingViWrites> m_viWritePipeline{};
    std::array<PendingAccWrite, kMaxPendingAccWrites> m_accWritePipeline{};
    // [legendia] Bit i set while entry i of the matching pipeline is valid; commits visit only these.
    uint32_t m_flagValid = 0u, m_storeValid = 0u, m_vfValid = 0u, m_viValid = 0u, m_accValid = 0u;
    XgkickPipeline m_xgkick{};
    // [legendia] The GPU model path (gs/pc/model/model_draw.h): the command of the block the running model program
    // works on (built at its start, m_modelCmdBytes != 0), and the one of the kick in flight.
    std::vector<uint8_t> m_modelCmd, m_modelKick;
    uint32_t m_modelCmdBytes = 0, m_modelKickBytes = 0, m_modelCmdAddress = 0;
    // Step C: the model program is not run for a block whose command is built (modelSkipBlock). What the program
    // would have left is not there; m_modelSkip remembers the block so the program can still be run late, from the
    // same input, if anything turns up that could see the difference (modelBeforeProgram, modelTouched).
    struct ModelSkip
    {
        bool active = false;
        bool kickSent = false; // the command went out (false: it waits for the kick of the continuation at 0x2048)
        uint32_t top = 0, itop = 0;
        bool lightsKept = false; // the lights' qwords were written since: `lights` is what the program would have read
        uint32_t lights[7][4];
    };
    ModelSkip m_modelSkip;
    bool m_modelHeld = false;    // m_modelCmd waits for the continuation's kick (the program ended at 0x2038)
    bool m_modelSlotSet = false; // m_modelCmd's header holds its mesh slot already
    bool m_modelLate = false;    // inside a late run: no command, no skip
    uint32_t m_modelHeldTop = 0;
    // Model strips taken where the game draws them (gs/pc/model/model_item.h): the material's command with the rows
    // this unit's registers and memory fill, then a command per strip.
    std::vector<uint8_t> m_itemCmd, m_itemMeshes; // the command; the meshes new to the renderer's pool
    std::vector<uint8_t> m_itemGroup;             // the group being put together (gs/pc/model/model_group.h)
    std::vector<uint8_t> m_itemMatrices;
    bool modelSlot(uint8_t *cmd, const uint32_t *mesh = nullptr, uint64_t meshHash = 0u, uint32_t *lastSlot = nullptr);
    void modelSend(uint8_t *cmd, const uint8_t *packet, uint32_t packetBytes);
    void modelDrop();
    void modelWatch();
    void modelBeforeProgram(uint32_t startPc);
    bool modelSkipBlock(uint8_t *vuData, uint32_t top, const uint32_t *mesh = nullptr, uint64_t meshHash = 0u, uint32_t *lastSlot = nullptr);
    void modelLateRun();
    std::array<std::array<uint64_t, 4>, 32> m_vfReady{};
    // [legendia] Upper bound of m_vfReady[reg][*]: when it is not past the current ready cycle, no lane is.
    std::array<uint64_t, 32> m_vfReadyMax{};
    std::array<uint64_t, 16> m_viReady{};
    std::array<uint64_t, 4> m_accReady{};
    std::array<std::array<uint64_t, 4>, 32> m_vfLatestWrite{};
    std::array<uint64_t, 16> m_viLatestWrite{};
    std::array<uint64_t, 4> m_accLatestWrite{};

    uint64_t m_cycle = 0;
    // [legendia] Lower bound of the earliest readyCycle among queued pipeline entries; commitReadyPipelines()
    // skips its scans until m_cycle reaches it (0 = unknown, always scan).
    uint64_t m_commitHint = 0;
    uint64_t m_nextWriteSequence = 0;
    uint64_t m_efuResourceReady = 0;
    uint32_t m_workingClip = 0;
    uint32_t m_currentUpperInstruction = 0;
    int32_t m_viBranchBackupValue = 0;
    uint8_t m_viBranchBackupReg = 0;
    bool m_viBranchBackupValid = false;
    uint8_t *m_activeVuData = nullptr;
    uint32_t m_activeVuDataSize = 0;
    GS *m_activeGs = nullptr;
    PS2Memory *m_activeMemory = nullptr;
    bool m_stopRequested = false;
    bool m_pendingHaltD = false;
    bool m_pendingHaltT = false;

    void run(uint8_t *vuCode, uint32_t codeSize,
             uint8_t *vuData, uint32_t dataSize,
             GS &gs, PS2Memory *memory, uint32_t maxCycles);

    InstructionUsage decodeUpperUsage(uint32_t upper) const;
    InstructionUsage decodeLowerUsage(uint32_t lower) const;
    static void addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static void addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static uint8_t vfReadLanes(const InstructionUsage &usage, uint8_t reg);
    DecodedInstructionPair decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const;
    DecodedInstructionPair getDecodedInstructionPairForPc(const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc);
    void rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize, const PS2Memory *memory, uint64_t generation);

    void execUpper(uint32_t instr);
    void execLower(uint32_t instr, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t upperInstr);

    void applyDest(float *dst, const float *result, uint8_t dest);
    void applyDestAcc(const float *result, uint8_t dest);
    void applyFmacDest(float *dst, float *result, uint8_t dest);
    void applyFmacDestAcc(float *result, uint8_t dest);
    void normalizeFmacResult(float *result, uint8_t dest, uint8_t laneFlags[4]);
    // [legendia] The FMAC result of one lane with the PS2's arithmetic (ps2_softfloat.h), and the product of the
    // MADD/MSUB/OPMSUB forms for their sticky flags. False for instructions that are not FMAC arithmetic.
    bool calculateFmacPs2Result(uint32_t component, uint32_t &bits, uint8_t &flags, uint8_t &productFlags, bool &productSum) const;
    uint32_t calculateFmacProductSticky(uint8_t dest) const;
    void updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest, uint32_t extraSticky);
    void queueFsset(uint16_t immediate);
    void queueClip(uint32_t clip);
    void queueFcset(uint32_t clip);
    void queueQ(float value, uint32_t latency, uint32_t statusDi);
    void queueP(float value, uint32_t latency);
    void queueStore(uint32_t address, const uint32_t words[4], uint8_t laneMask);
    void queueVfWrite(uint8_t reg, uint8_t laneMask, const float value[4], uint32_t latency);
    void queueViWrite(uint8_t reg, int32_t value, uint32_t latency);
    void queueAccWrite(uint8_t laneMask, const float value[4], uint32_t latency);
    void startXgkick(uint32_t qwordAddress);

    void resetScheduler();
    void commitReadyPipelines();
    void advanceOneCycle();
    void advanceTo(uint64_t targetCycle);
    void flushPipelines();
    void progressXgkick() { progressXgkickCycles(1u); }
    // [legendia] n PATH1 cycles at once: the same qwords in the same order as n progressXgkick() calls, as long as
    // VU data memory does not change in between (the translated traces call it before every store and XGKICK).
    void progressXgkickCycles(uint32_t n);
    // [legendia] Runs the transfer to its end in one go and returns the cycles the cycle-by-cycle loop
    // (`while (active) { ++cycle; progressXgkick(); }`) takes: max(1, 2 * qwords - credit) (0 when none runs).
    uint32_t finishXgkickNow();
    void finishXgkick();
    uint64_t calculatePairReadyCycle(const DecodedInstructionPair &decoded) const;
    void markPairWrites(const DecodedInstructionPair &decoded);
    bool pipelinesPending() const;

    // [legendia] inline: called for every FMAC operand from several translation units.
    float normalizeOperand(float value) const
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t exponent = (bits >> 23) & 0xFFu;
        if (exponent == 0u)
            bits &= 0x80000000u;
        else if (exponent == 0xFFu)
            bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    float normalizeResult(float value, uint32_t &laneFlags) const;
    uint32_t microAddressMask() const;
    int32_t readBranchVi(uint8_t reg) const;
    void recordViWriteForBranch(uint8_t reg, int32_t oldValue);
    void reportReservedInstruction(bool upper, uint32_t instruction);
    float broadcast(const float *vf, uint8_t bc);
};

#endif
