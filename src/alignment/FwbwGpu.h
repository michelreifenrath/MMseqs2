#ifndef FWBW_GPU_H
#define FWBW_GPU_H

#include <cstdint>

struct FwbwGpuParams {
    float gapOpen;
    float gapExtend;
    float temperature;
    float mact;
    int blockLength;      // CPU default is 16.
    int backtraceMode;    // V0: must be 0.
    int simdFloatWidth;   // CPU VECSIZE_FLOAT used for parity padding; 0 selects 8.
};

struct FwbwGpuPair {
    int32_t pairId;
    int32_t rowLen;       // target length / rows.
    int32_t colLen;       // query length / cols.
    uint64_t scoreOffset; // row-major offset in scaledScoreRowMajor.
    uint64_t probOffset;  // row-major offset in outputProbRowMajor.
};

struct FwbwGpuResult {
    int32_t pairId;
    int32_t status;       // FwbwGpuStatus as int32_t for device ABI stability.
    float maxP;
    float maxZm;
    float sumExp;
};

enum class FwbwGpuBucket : int32_t {
    Tiny = 0,   // <= 16k cells.
    Small = 1,  // <= 64k cells.
    Medium = 2, // <= 256k cells.
    Large = 3,  // <= 1M cells.
    Huge = 4    // > 1M cells; CPU fallback for V2.
};

static const int32_t FWBW_GPU_BUCKET_COUNT = 5;

enum class FwbwGpuExecutionMode : int32_t {
    Serial = 0,                // V1/V2.1 dense serial per-pair CUDA kernel.
    Auto = 1,                  // Conservative selector; only chooses correctness-gated paths.
    TinySmallExperimental = 2, // Reserved V2.3 mode; falls back unless explicitly disabled.
    MediumExperimental = 3     // Reserved V2.4 mode; falls back unless explicitly disabled.
};

enum class FwbwGpuStatus : int32_t {
    Ok = 0,
    CudaUnavailable = 1,
    UnsupportedMode = 2,
    InvalidInput = 3,
    TooLargeForGpu = 4,
    OutOfMemory = 5,
    NumericError = 6,
    KernelLaunchFailed = 7,
    InternalError = 8,
    BufferTooSmall = 9,

    // Compatibility aliases for the V0 prototype API names.
    UnsupportedBacktrace = UnsupportedMode,
    UnsupportedProfileMode = UnsupportedMode,
    PairTooLarge = TooLargeForGpu,
    AllocationFailed = OutOfMemory,
    KernelFailed = KernelLaunchFailed,
    NumericFailure = NumericError
};

static const uint64_t FWBW_GPU_UNKNOWN_CELL_COUNT = UINT64_MAX;

struct FwbwGpuLimits {
    uint64_t maxCellsPerPair;
    uint64_t maxCellsPerBatch;
    uint64_t maxGpuScratchBytes;
    int32_t maxRowsPerPair;
    int32_t maxColsPerPair;
};

struct FwbwGpuBatchEntry {
    int32_t pairId;
    int32_t inputIndex;
    int32_t bucket;       // FwbwGpuBucket as int32_t for ABI stability.
    int32_t status;       // FwbwGpuStatus as int32_t.
    uint64_t cells;
    uint64_t scoreOffset;
    uint64_t probOffset;
    uint64_t batchCellOffset;
};

struct FwbwGpuBatchPlan {
    int32_t numPairs;
    int32_t eligiblePairs;
    int32_t fallbackPairs;
    int32_t bucketCounts[FWBW_GPU_BUCKET_COUNT];
    uint64_t totalCells;
    uint64_t requiredScoreCells;
    uint64_t requiredProbCells;
    uint64_t estimatedGpuScratchBytes;
    int32_t status;       // FwbwGpuStatus as int32_t.
};

struct FwbwGpuExecutionConfig {
    int32_t mode;                // FwbwGpuExecutionMode as int32_t.
    int32_t allowSerialFallback; // Non-zero lets experimental modes use Serial when no gated kernel exists.
};

struct FwbwGpuDispatchInfo {
    int32_t requestedMode;       // FwbwGpuExecutionMode as int32_t.
    int32_t resolvedMode;        // FwbwGpuExecutionMode as int32_t.
    int32_t usedSerialFallback;
    int32_t eligiblePairs;
    int32_t fallbackPairs;
    int32_t tinySmallPairs;
    int32_t mediumPairs;
    int32_t fallbackStatus;      // FwbwGpuStatus explaining experimental fallback, or Ok.
};

// V7.3 explicit async streaming prototype for tests/benchmarks only. This path
// uses caller-visible configuration, pinned host staging buffers, and multiple
// CUDA streams when CUDA is enabled. It is not used by dense/full-matrix,
// batch, Auto, Foldseek/MMseqs2 CLI, or production dispatch.
struct FwbwGpuStreamConfig {
    int32_t streamCount;          // Valid range: 1..32.
    int32_t usePinnedHost;        // Must be non-zero for the V7.3 prototype.
    int32_t copyPosterior;        // Non-zero copies dense posterior D2H.
    uint64_t maxPinnedHostBytes;  // 0 means no test/config cap.
};

struct FwbwGpuStreamStats {
    int32_t streamCount;
    int32_t pairCount;
    int32_t pinnedHostUsed;
    int32_t h2dMeasured;
    int32_t computeMeasured;
    int32_t d2hMeasured;
    int32_t copyPosterior;
    int32_t status; // FwbwGpuStatus as int32_t.
    uint64_t cellCount;
    uint64_t scoreBytes;
    uint64_t posteriorBytes;
    uint64_t resultBytes;
    uint64_t pinnedHostBytes;
    double h2dMs;        // Sum of per-pair event H2D intervals.
    double computeMs;    // Sum of per-pair event memset+kernel intervals.
    double d2hMs;        // Sum of per-pair event D2H intervals.
    double totalMs;      // Wall time from first enqueue through stream sync.
    double stageSumMs;   // h2dMs + computeMs + d2hMs.
    double overlapRatio; // stageSumMs / totalMs when measurable.
};

// V7.4 explicit CUDA Graph prototype for tests/benchmarks only. This captures
// the current low-level baseline sequence for a fixed-shape batch:
// H2D pair descriptors, H2D scaled scores, D2D memset of dense posterior,
// the existing serial baseline kernel, and D2H result/posterior copies. It is
// not used by dense/full-matrix, batch, Auto, Foldseek/MMseqs2 CLI, or
// production dispatch. Dynamic-shape graph updates are intentionally deferred.
enum class FwbwGpuGraphUpdateMode : int32_t {
    None = 0,
    FixedShapeExecUpdate = 1
};

struct FwbwGpuGraphConfig {
    int32_t enableGraphs;          // Non-zero captures/launches a CUDA Graph.
    int32_t allowFallback;         // Non-zero permits normal-launch fallback.
    int32_t repeatCount;           // Timed replay/normal launch repeats, >= 1.
    int32_t copyPosterior;         // Non-zero copies dense posterior D2H.
    int32_t updateMode;            // FwbwGpuGraphUpdateMode as int32_t.
    int32_t measureNormalLaunches; // Non-zero times the non-graph sequence too.
    uint64_t maxPinnedHostBytes;   // 0 means no test/config cap.
};

struct FwbwGpuGraphStats {
    int32_t graphEnabled;
    int32_t pairCount;
    int32_t repeats;
    int32_t copyPosterior;
    int32_t updateMode;      // FwbwGpuGraphUpdateMode as int32_t.
    int32_t updateAttempted;
    int32_t updateSucceeded;
    int32_t fallbackUsed;
    int32_t normalMeasured;
    int32_t status;          // FwbwGpuStatus as int32_t.
    uint64_t cellCount;
    uint64_t scoreBytes;
    uint64_t posteriorBytes;
    uint64_t resultBytes;
    uint64_t pairBytes;
    uint64_t pinnedHostBytes;
    double captureMs;
    double instantiateMs;
    double updateMs;
    double firstLaunchMs;
    double replayMedianMs;
    double replayP95Ms;
    double normalMedianMs;
    double normalP95Ms;
};

// V7.5 architecture capability reporting and test-only path selection. These
// helpers are explicit instrumentation only: dense/full-matrix, batch, Auto,
// Foldseek/MMseqs2 CLI, and production dispatch keep their existing generic
// serial FwBw GPU paths unless a caller opts into a prototype outside those
// defaults. DPX is reported as Hopper-eligible but unused by current serial
// FwBw kernels.
static const int32_t FWBW_GPU_ARCH_TEXT_CAPACITY = 128;
static const int32_t FWBW_GPU_ARCH_PATH_CAPACITY = 32;
static const int32_t FWBW_GPU_ARCH_NOTE_CAPACITY = 192;

enum class FwbwGpuArchitecturePath : int32_t {
    Generic = 0,
    Ampere = 1,
    Ada = 2,
    HopperOptional = 3
};

struct FwbwGpuArchitectureInfo {
    int32_t status; // FwbwGpuStatus as int32_t.
    int32_t cudaCompiled;
    int32_t cudaDeviceAvailable;
    int32_t deviceIndex;
    int32_t smMajor;
    int32_t smMinor;
    int32_t warpSize;
    int32_t sharedMemPerBlock;
    int32_t sharedMemPerMultiprocessor;
    int32_t cooperativeLaunch;
    int32_t dpxEligible;
    int32_t dpxUsed;
    int32_t defaultPathUnchanged;
    int32_t selectedPath; // FwbwGpuArchitecturePath as int32_t.
    char deviceName[FWBW_GPU_ARCH_TEXT_CAPACITY];
    char selectedPathName[FWBW_GPU_ARCH_PATH_CAPACITY];
    char compiledArchList[FWBW_GPU_ARCH_TEXT_CAPACITY];
    char notes[FWBW_GPU_ARCH_NOTE_CAPACITY];
};

struct FwbwGpuArchitecturePolicy {
    int32_t enablePrototypeHooks;
    int32_t allowHopperDpxPrototype;
    int32_t preserveDefaultPath;
};

struct FwbwGpuArchitectureChoice {
    int32_t status; // FwbwGpuStatus as int32_t.
    int32_t selectedPath; // FwbwGpuArchitecturePath as int32_t.
    int32_t dpxEligible;
    int32_t dpxUsed;
    int32_t defaultPathUnchanged;
    char selectedPathName[FWBW_GPU_ARCH_PATH_CAPACITY];
    char notes[FWBW_GPU_ARCH_NOTE_CAPACITY];
};

// V8.1/V8.2 conservative pipeline/CLI integration scaffolding. This is a
// CPU-build-safe config and decision layer only: Foldseek/MMseqs2 fwbw defaults
// remain CPU, --fwbw-gpu 0 guarantees the CPU path, and production GPU result
// merge remains deferred until the V8.3 compatibility phase.
static const int32_t FWBW_GPU_INTEGRATION_TEXT_CAPACITY = 128;
static const int32_t FWBW_GPU_INTEGRATION_REASON_CAPACITY = 224;

enum class FwbwGpuIntegrationMode : int32_t {
    Off = 0,
    On = 1,
    Auto = 2
};

enum class FwbwGpuIntegrationComputeMode : int32_t {
    Dense = 0,
    Banded = 1,
    Auto = 2
};

enum class FwbwGpuIntegrationBacktraceMode : int32_t {
    Cpu = 0,
    Gpu = 1,
    Auto = 2
};

enum class FwbwGpuIntegrationPrecision : int32_t {
    Fp32 = 0,
    Mixed = 1
};

enum class FwbwGpuIntegrationFallbackReason : int32_t {
    None = 0,
    DisabledByOption = 1,
    AutoDisabledConservative = 2,
    CudaUnavailable = 3,
    ProfileScoringNeedsAdapter = 4,
    GpuBacktraceNotReady = 5,
    MixedPrecisionNotReady = 6,
    PairTooLarge = 7,
    ResultMergeDeferred = 8,
    InvalidConfig = 9
};

struct FwbwGpuPipelineEntryPointInfo {
    char commandName[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char entryPointFunction[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char alignerClass[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char candidateReader[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char queryIdSource[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char targetIdSource[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char lengthSource[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char alignmentWindow[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char scoreFeatureSource[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char gapParamSource[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    char outputFormat[FWBW_GPU_INTEGRATION_TEXT_CAPACITY];
    int32_t profileScoring;
    int32_t cpuOutputFormatPreserved;
    int32_t productionHookEnabled;
};

struct FwbwGpuIntegrationConfig {
    int32_t integrationMode; // FwbwGpuIntegrationMode as int32_t.
    int32_t computeMode;    // FwbwGpuIntegrationComputeMode as int32_t.
    int32_t backtraceMode;  // FwbwGpuIntegrationBacktraceMode as int32_t.
    int32_t precision;      // FwbwGpuIntegrationPrecision as int32_t.
    int32_t debug;
    int32_t fallback;
    uint64_t maxCellsPerPair;
    uint64_t maxCellsPerBatch;
};

struct FwbwGpuIntegrationDecision {
    int32_t status; // FwbwGpuStatus as int32_t.
    int32_t requestedMode;
    int32_t gpuEnabled;
    int32_t gpuAvailable;
    int32_t eligible;
    int32_t fallbackUsed;
    int32_t fallbackReason; // FwbwGpuIntegrationFallbackReason as int32_t.
    int32_t cpuPathGuaranteed;
    int32_t defaultUnchanged;
    uint64_t candidateCells;
    char reason[FWBW_GPU_INTEGRATION_REASON_CAPACITY];
};

// V9.1 CPU-build-safe device discovery and selection scaffolding. These
// helpers are diagnostics/config parsing only: default --fwbw-gpu 0 and all
// production dispatch paths remain unchanged unless a caller explicitly opts
// into later GPU execution work.
static const int32_t FWBW_GPU_MAX_SELECTED_DEVICES = 32;
static const int32_t FWBW_GPU_MAX_DISCOVERED_DEVICES = 32;
static const int32_t FWBW_GPU_DEVICE_NAME_CAPACITY = 128;
static const int32_t FWBW_GPU_DEVICE_HINT_CAPACITY = 96;
static const int32_t FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY = 160;

enum class FwbwGpuDeviceSelectionMode : int32_t {
    Auto = 0,
    Explicit = 1
};

enum class FwbwGpuDeviceSelectionError : int32_t {
    None = 0,
    EmptyToken = 1,
    InvalidToken = 2,
    NegativeIndex = 3,
    DuplicateDevice = 4,
    TooManyDevices = 5,
    DeviceOutOfRange = 6,
    CudaUnavailable = 7
};

struct FwbwGpuDeviceSelection {
    int32_t status;              // FwbwGpuStatus as int32_t.
    int32_t mode;                // FwbwGpuDeviceSelectionMode as int32_t.
    int32_t error;               // FwbwGpuDeviceSelectionError as int32_t.
    int32_t runtimeDeviceCount;  // -1 means unknown/not checked.
    int32_t selectedDeviceCount;
    int32_t autoSelected;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    int32_t deviceIds[FWBW_GPU_MAX_SELECTED_DEVICES];
    char normalized[FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY];
    char reason[FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY];
};

struct FwbwGpuDeviceProperties {
    int32_t deviceId;
    char name[FWBW_GPU_DEVICE_NAME_CAPACITY];
    uint64_t totalGlobalMemBytes;
    int32_t computeCapabilityMajor;
    int32_t computeCapabilityMinor;
    int32_t multiprocessorCount;
    int32_t warpSize;
    int32_t unifiedAddressing;
    int32_t cooperativeLaunch;
    int32_t concurrentKernels;
    int32_t canMapHostMemory;
    int32_t pciDomainId;
    int32_t pciBusId;
    int32_t pciDeviceId;
    int32_t asyncEngineCount;
    int32_t memoryClockRateKHz;
    int32_t memoryBusWidthBits;
    int32_t l2CacheSizeBytes;
    int32_t peerAccessCapableCount;
    int32_t peerNativeAtomicCount;
    int32_t bestPeerPerformanceRank;
    char interconnectHint[FWBW_GPU_DEVICE_HINT_CAPACITY];
};

struct FwbwGpuDeviceDiscovery {
    int32_t status; // FwbwGpuStatus as int32_t.
    int32_t cudaCompiled;
    int32_t runtimeDeviceCount;
    int32_t storedDeviceCount;
    int32_t currentDevice;
    int32_t truncated;
    int32_t cudaRuntimeVersion;
    int32_t cudaDriverVersion;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    FwbwGpuDeviceProperties devices[FWBW_GPU_MAX_DISCOVERED_DEVICES];
    char notes[FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY];
};

// V9.2 CPU-build-safe candidate sharding/planning scaffolding. These helpers
// model how candidate pairs can be distributed across selected GPUs by
// expected cell work and conservative memory budgets. They are diagnostics and
// planner metadata only: no production dispatch, serialization, sorting,
// top-k, e-value, bitscore, LoLscore, or default CPU behavior is changed.
static const int32_t FWBW_GPU_CANDIDATE_SHARD_NOTE_CAPACITY = 224;

struct FwbwGpuCandidateShardingConfig {
    int32_t memoryBudgetPermille;     // Conservative usable VRAM fraction, default 650.
    uint64_t memoryReserveBytes;      // Extra per-device reserve before planning.
    int32_t includeScoreMatrix;       // Non-zero estimates score bytes.
    int32_t includeProbabilityMatrix; // Non-zero estimates dense posterior bytes.
    int32_t includeBacktraceMatrix;   // Non-zero estimates dense backtrace bytes.
    uint32_t scoreBytesPerCell;
    uint32_t probabilityBytesPerCell;
    uint32_t backtraceBytesPerCell;
    uint32_t resultBytesPerCandidate;
    double maxRelativeDeviceWeight;   // Caps heterogeneous weighting; default 2.0.
};

struct FwbwGpuCandidateShardInput {
    int32_t candidateId;              // Stable caller/candidate id.
    int32_t originalIndex;            // Original order before sharding.
    int32_t rowLen;
    int32_t colLen;
    uint64_t totalCells;
    uint64_t estimatedScoreBytes;
    uint64_t estimatedProbabilityBytes;
    uint64_t estimatedBacktraceBytes;
    uint64_t estimatedResultBytes;
    int32_t status;                   // FwbwGpuStatus; Ok, InvalidInput, or TooLargeForGpu.
};

struct FwbwGpuCandidateShardDevice {
    int32_t deviceId;
    int32_t runtimeDeviceCount;
    int32_t selected;
    int32_t simulated;
    uint64_t totalGlobalMemBytes;
    uint64_t memoryBudgetBytes;
    int32_t multiprocessorCount;
    int32_t computeCapabilityMajor;
    int32_t computeCapabilityMinor;
    double computeWeight;
    double memoryWeight;
    double combinedWeight;
    int32_t status;                   // FwbwGpuStatus as int32_t.
};

struct FwbwGpuCandidateShardAssignment {
    int32_t candidateId;
    int32_t originalIndex;
    int32_t inputIndex;
    int32_t shardIndex;               // -1 for CPU fallback/not assigned.
    int32_t deviceId;                 // -1 for CPU fallback/not assigned.
    int32_t shardCandidateIndex;      // Per-device local gather slot, -1 when not assigned.
    int32_t status;                   // FwbwGpuStatus as int32_t.
    uint64_t totalCells;
    uint64_t estimatedBytes;
};

struct FwbwGpuCandidateShardInfo {
    int32_t shardIndex;
    int32_t deviceId;
    int32_t candidateCount;
    uint64_t totalCells;
    uint64_t estimatedBytes;
    uint64_t maxCandidateBytes;
    uint64_t memoryBudgetBytes;
    double computeWeight;
    double memoryWeight;
    double combinedWeight;
    double targetCells;
    double loadRatio;
};

struct FwbwGpuCandidateShardPlan {
    int32_t status;                   // FwbwGpuStatus as int32_t.
    int32_t candidateCount;
    int32_t eligibleCandidates;
    int32_t fallbackCandidates;
    int32_t invalidCandidates;
    int32_t tooLargeCandidates;
    int32_t deviceCount;
    int32_t assignedDeviceCount;
    int32_t deterministic;
    int32_t mergeOrderPreserved;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    uint64_t totalCells;
    uint64_t assignedCells;
    uint64_t fallbackCells;
    uint64_t maxShardCells;
    uint64_t minShardCells;
    double totalWeight;
    double maxLoadRatio;
    double minLoadRatio;
    double imbalanceRatio;
    char notes[FWBW_GPU_CANDIDATE_SHARD_NOTE_CAPACITY];
};

struct FwbwGpuCandidateShardMergeEntry {
    int32_t candidateId;
    int32_t originalIndex;
    int32_t inputIndex;
    int32_t shardIndex;
    int32_t deviceId;
    int32_t shardCandidateIndex;
    int32_t resultGatherIndex;        // Original-order slot for later V8.3-compatible merge.
    int32_t pipelineInputIndex;       // Preserved original index for result-field mapping.
    int32_t status;                   // FwbwGpuStatus as int32_t.
};

struct FwbwGpuCandidateShardMergeStats {
    int32_t status;                   // FwbwGpuStatus as int32_t.
    int32_t inputAssignments;
    int32_t outputEntries;
    int32_t assignedEntries;
    int32_t fallbackEntries;
    int32_t deterministicOrder;
    int32_t productionMergeDeferred;
    int32_t v83CompatibleMetadata;
    int32_t defaultUnchanged;
};

// PR4-B CPU-build-safe mixed candidate batching planner. This prepares
// deterministic batch metadata for later pipeline replay and conservative
// CPU/GPU selection only: no production dispatch, default CPU behavior,
// sorting, top-k, e-value, bitscore, LoLscore, or result merge is changed.
static const int32_t FWBW_GPU_CANDIDATE_BATCH_NOTE_CAPACITY = 224;

struct FwbwGpuCandidateBatchingConfig {
    uint64_t maxCellsPerPair;
    uint64_t maxCellsPerBatch;
    int32_t maxRowsPerPair;
    int32_t maxColsPerPair;
    int32_t minPairsForGpu;
    int32_t allowTinySingletonGpu;
    int32_t preserveOriginalOrder;
};

static const int32_t FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU = 64;

struct FwbwGpuCandidateBatchInput {
    int32_t candidateId;
    int32_t originalIndex;
    int32_t rowLen;
    int32_t colLen;
    uint64_t totalCells;
    int32_t bucket;                    // FwbwGpuBucket as int32_t.
    int32_t status;                    // FwbwGpuStatus as int32_t.
};

struct FwbwGpuCandidateBatchAssignment {
    int32_t candidateId;
    int32_t originalIndex;
    int32_t inputIndex;
    int32_t batchIndex;                // -1 for CPU fallback/not assigned.
    int32_t batchCandidateIndex;       // Batch-local slot, -1 for CPU fallback.
    int32_t resultGatherIndex;         // Original-order slot for later merge.
    int32_t bucket;                    // FwbwGpuBucket as int32_t.
    int32_t status;                    // FwbwGpuStatus as int32_t.
    int32_t fallbackReason;            // FwbwGpuStatus as int32_t for CPU fallback reason.
    uint64_t totalCells;
};

struct FwbwGpuCandidateBatchInfo {
    int32_t batchIndex;
    int32_t candidateCount;
    int32_t dominantBucket;            // FwbwGpuBucket as int32_t.
    int32_t firstOriginalIndex;
    int32_t lastOriginalIndex;
    int32_t bucketCounts[FWBW_GPU_BUCKET_COUNT];
    uint64_t totalCells;
    uint64_t minCandidateCells;
    uint64_t maxCandidateCells;
};

struct FwbwGpuCandidateBatchPlan {
    int32_t status;                    // FwbwGpuStatus as int32_t.
    int32_t candidateCount;
    int32_t eligibleCandidates;
    int32_t fallbackCandidates;
    int32_t invalidCandidates;
    int32_t tooLargeCandidates;
    int32_t underfilledCpuCandidates;
    int32_t batchCount;
    int32_t deterministic;
    int32_t mergeOrderPreserved;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    uint64_t totalCells;
    uint64_t assignedCells;
    uint64_t fallbackCells;
    uint64_t minBatchCells;
    uint64_t maxBatchCells;
    char notes[FWBW_GPU_CANDIDATE_BATCH_NOTE_CAPACITY];
};

// V9.3 CPU-build-safe database residency/chunking planner. These PODs model
// how structure/feature database payloads could be kept resident per selected
// GPU, and how oversized databases would be split into deterministic chunks.
// This is diagnostic/planning metadata only: no persistent cache, daemon,
// server, production multi-GPU dispatch, or default CPU behavior is enabled.
static const int32_t FWBW_GPU_DB_RESIDENCY_NOTE_CAPACITY = 256;

enum class FwbwGpuDbResidencyLayoutMode : int32_t {
    Compact = 0,
    Padded = 1,
    Auto = 2
};

enum class FwbwGpuDbResidencyFallbackReason : int32_t {
    None = 0,
    InvalidDatabase = 1,
    InvalidDevice = 2,
    NoSelectedDevice = 3,
    BufferTooSmall = 4,
    BudgetTooSmall = 5,
    LayoutTooLarge = 6,
    UnsupportedLayout = 7,
    ServerModeDeferred = 8
};

struct FwbwGpuDbResidencyConfig {
    int32_t memoryBudgetPermille;       // Conservative usable VRAM fraction, default 650.
    uint64_t memoryReserveBytes;        // Extra per-device reserve before planning.
    uint32_t paddedResidueAlignment;    // Residue count alignment for padded layout.
    uint32_t paddedEntryAlignment;      // Entry count alignment for padded metadata.
    uint32_t paddedFeatureAlignment;    // Feature count alignment for padded layout.
    int32_t maxAutoPaddedOverheadPermille; // Auto chooses padded only below this overhead.
    int32_t repeatedSearchCount;        // >= 1; metadata-only reuse estimate.
    int32_t serverModeRequested;        // Scaffolding flag only; real server mode remains disabled.
    uint64_t planIdSeed;                // Deterministic plan-id seed; 0 selects default.
    uint64_t cacheGenerationStart;      // Per-device generation base; 0 selects 1.
};

struct FwbwGpuDbResidencyInput {
    int32_t databaseId;                 // Stable caller/database id.
    uint64_t totalResidues;
    uint64_t totalEntries;
    uint64_t totalFeatureValues;
    uint64_t structureCoordinateBytes;
    uint64_t sequenceProfileBytes;
    uint64_t featureBytes;
    uint64_t scoreMatrixSupportBytes;   // Optional support payload; 0 means absent.
    uint64_t alignmentMetadataBytes;
    uint64_t compactBytes;              // Sum of compact payload bytes when known.
    int32_t scoreMatrixSupportPresent;
    int32_t layoutMode;                 // FwbwGpuDbResidencyLayoutMode as int32_t.
    int32_t status;                     // FwbwGpuStatus as int32_t.
};

struct FwbwGpuDbResidencyDevice {
    int32_t deviceId;
    int32_t runtimeDeviceCount;
    int32_t selected;
    int32_t simulated;
    uint64_t totalGlobalMemBytes;
    uint64_t memoryBudgetBytes;
    uint64_t candidateShardBudgetBytes; // Non-zero when imported from V9.2 shard capacity.
    int32_t multiprocessorCount;
    int32_t computeCapabilityMajor;
    int32_t computeCapabilityMinor;
    int32_t status;                     // FwbwGpuStatus as int32_t.
};

struct FwbwGpuDbResidencyChunk {
    int32_t planChunkIndex;
    int32_t databaseId;
    int32_t deviceId;
    int32_t deviceChunkIndex;
    int32_t databaseChunkIndex;
    int32_t databaseChunkCount;
    int32_t layoutMode;                 // FwbwGpuDbResidencyLayoutMode as int32_t.
    int32_t status;                     // FwbwGpuStatus as int32_t.
    int32_t fallbackReason;             // FwbwGpuDbResidencyFallbackReason as int32_t.
    uint64_t residueBegin;
    uint64_t residueEnd;
    uint64_t entryBegin;
    uint64_t entryEnd;
    uint64_t featureBegin;
    uint64_t featureEnd;
    uint64_t compactBytes;
    uint64_t paddedBytes;
    uint64_t residentBytes;
    uint64_t memoryBudgetBytes;
    uint64_t firstUseTransferBytes;
    uint64_t repeatedSearchAvoidedTransferBytes;
    int32_t reuseCount;
    uint64_t cacheGeneration;
    uint64_t planId;
};

struct FwbwGpuDbResidencyDevicePlan {
    int32_t status;                     // FwbwGpuStatus as int32_t.
    int32_t fallbackReason;             // FwbwGpuDbResidencyFallbackReason as int32_t.
    int32_t deviceId;
    int32_t selected;
    int32_t simulated;
    int32_t chunkCount;
    int32_t residentDatabaseCount;
    int32_t chunkedDatabaseCount;
    int32_t fallbackDatabaseCount;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    uint64_t memoryBudgetBytes;
    uint64_t maxResidentBytes;
    uint64_t firstUseTransferBytes;
    uint64_t repeatedSearchAvoidedTransferBytes;
    uint64_t cacheGeneration;
    uint64_t planId;
};

struct FwbwGpuDbResidencyPlan {
    int32_t status;                     // FwbwGpuStatus as int32_t.
    int32_t fallbackReason;             // FwbwGpuDbResidencyFallbackReason as int32_t.
    int32_t databaseCount;
    int32_t deviceCount;
    int32_t outputChunkCount;
    int32_t residentChunks;
    int32_t compactChunks;
    int32_t paddedChunks;
    int32_t chunkedDatabases;
    int32_t fallbackDatabases;
    int32_t invalidDatabases;
    int32_t impossibleDatabases;
    int32_t deterministic;
    int32_t serverModeRequested;
    int32_t serverModeEnabled;
    int32_t serverModeScaffoldingOnly;
    int32_t defaultUnchanged;
    int32_t productionDispatchUnchanged;
    uint64_t totalCompactBytes;
    uint64_t totalPaddedBytes;
    uint64_t maxResidentBytes;
    uint64_t firstUseTransferBytes;
    uint64_t repeatedSearchAvoidedTransferBytes;
    uint64_t planId;
    char notes[FWBW_GPU_DB_RESIDENCY_NOTE_CAPACITY];
};

// V6.1 host-only memory planning/instrumentation for explicit FwBw GPU
// prototypes. This does not change dense, batch, Auto, or production dispatch.
// The current serial FwBw kernel already uses the dense probability/output
// buffer as forward storage and does not allocate a full backward matrix; the
// DenseCurrent mode models that current behavior. Checkpointing is optional and
// disabled by default.
enum class FwbwGpuMemoryPlanMode : int32_t {
    DenseCurrent = 0,
    ForwardFullBackwardRowWise = 1,
    ForwardCheckpointRows = 2,
    TileCheckpoint = 3
};

struct FwbwGpuMemoryPlanConfig {
    int32_t mode;                // FwbwGpuMemoryPlanMode as int32_t.
    int32_t checkpointIntervalK; // Required for ForwardCheckpointRows.
    int32_t tileRows;            // Required for TileCheckpoint.
    int32_t tileCols;            // Required for TileCheckpoint.
    int32_t outputDense;         // V6.1 supports dense output only.
    int32_t includeScoreMatrix;  // Non-zero accounts caller score storage.
    int32_t includeTraceMatrix;  // Non-zero accounts dense uint8 trace storage.
    int32_t includePackedTrace;  // Non-zero accounts 2-bit packed trace storage.
};

struct FwbwGpuCheckpointPlan {
    int32_t mode;                  // FwbwGpuMemoryPlanMode as int32_t.
    int32_t checkpointingEnabled;
    int32_t checkpointIntervalK;
    int32_t tileRows;
    int32_t tileCols;
    uint64_t checkpointRows;
    uint64_t checkpointCells;
    uint64_t checkpointBytes;
    uint64_t recomputeRows;
    uint64_t recomputeCells;
    double recomputeCellRatio;
};

struct FwbwGpuMemoryPlan {
    int32_t rows;
    int32_t cols;
    int32_t outputDense;
    uint64_t fullCells;
    uint64_t denseReferenceBytes;
    uint64_t scoreBytes;
    uint64_t forwardBytes;
    uint64_t backwardBytes;
    uint64_t backwardRowBytes;
    uint64_t posteriorBytes;
    uint64_t outputBytes;
    uint64_t traceBytes;
    uint64_t packedTraceBytes;
    uint64_t checkpointBytes;
    uint64_t scratchBytes;
    uint64_t totalEstimatedBytes;
    uint64_t estimatedSavedBytes;
    double estimatedSavedRatio;
    FwbwGpuCheckpointPlan checkpoint;
    int32_t status; // FwbwGpuStatus as int32_t.
};

// V6.2 explicit half-storage experimentation for prototype tests only. Public
// headers intentionally expose IEEE-754 half values as uint16_t bit patterns,
// never CUDA half types. Defaults keep dense FP32 storage/dispatch unchanged;
// callers must opt in per explicit test/prototype path.
struct FwbwGpuHalfStorageConfig {
    int32_t enableScoreHalfStorage;
    int32_t enablePosteriorHalfStorage;
    int32_t enableInt16ScoreLutExperiment;
    int32_t defaultFp32;
};

struct FwbwGpuHalfStorageErrorBudget {
    double scoreMaxAbsErr;
    double scoreMeanAbsErr;
    double scoreRmsErr;
    double posteriorMaxAbsErr;
    double posteriorMeanAbsErr;
    double posteriorRmsErr;
    double probMaxAbsDiff;
    double probMaxRelDiff;
    double maxPDelta;
    double macScoreDelta;
    int32_t requireCigarSame;
};

struct FwbwGpuHalfStorageStats {
    int32_t rows;
    int32_t cols;
    uint64_t fullCells;
    uint64_t scoreFp32Bytes;
    uint64_t scoreHalfBytes;
    uint64_t posteriorFp32Bytes;
    uint64_t posteriorHalfBytes;
    uint64_t savedBytes;
    double savedRatio;
    double scoreMaxAbsErr;
    double scoreMeanAbsErr;
    double scoreRmsErr;
    double posteriorMaxAbsErr;
    double posteriorMeanAbsErr;
    double posteriorRmsErr;
    double probMaxAbsDiff;
    double probMaxRelDiff;
    double maxPDelta;
    double macScoreDelta;
    int32_t cigarSame;
    int32_t defaultFp32;
    int32_t status; // FwbwGpuStatus as int32_t.
};

// V6.3 explicit sparse posterior experimentation for prototype tests only.
// This is a host-side CSR-like layout over an already materialized dense
// posterior matrix. It is intentionally opt-in and is not wired into dense,
// batch, Auto, Foldseek/MMseqs2 CLI, GPU-MAC, or production dispatch.
//
// Threshold mode stores cells with P > threshold. TopKPerRow mode stores the
// top K values per row with deterministic ties: larger P first, then smaller
// column index. Stored CSR columns are sorted ascending within each row.
// Public headers expose only ordinary CPU-safe integer/float pointers.
enum class FwbwGpuSparsePosteriorMode : int32_t {
    Threshold = 0,
    TopKPerRow = 1
};

enum class FwbwGpuSparsePosteriorFallbackReason : int32_t {
    None = 0,
    InvalidConfig = 1,
    TooManyNonZeros = 2,
    Diffuse = 3,
    NoMemorySaving = 4,
    BufferTooSmall = 5,
    Overflow = 6,
    InvalidLayout = 7
};

struct FwbwGpuSparsePosteriorConfig {
    int32_t mode;                // FwbwGpuSparsePosteriorMode as int32_t.
    float threshold;             // Used by Threshold mode; strict P > threshold.
    int32_t topK;                // Used by TopKPerRow mode.
    double maxDensity;           // Conservative diffuse fallback threshold.
    uint64_t maxNnz;             // 0 means no explicit nnz cap.
    int32_t requireMemorySaving; // Non-zero falls back when sparseBytes >= denseBytes.
    int32_t defaultDense;        // Must stay non-zero for V6.3 experiments.
};

struct FwbwGpuSparsePosteriorStats {
    int32_t rows;
    int32_t cols;
    int32_t selectedMode; // FwbwGpuSparsePosteriorMode as int32_t.
    float threshold;
    int32_t topK;
    uint64_t denseCells;
    uint64_t nnz;
    double density;
    uint64_t denseBytes;
    uint64_t sparseBytes;
    uint64_t savedBytes;
    double savedRatio;
    uint64_t rowPtrBytes;
    uint64_t colIdxBytes;
    uint64_t valueBytes;
    int32_t fallbackReason;  // FwbwGpuSparsePosteriorFallbackReason as int32_t.
    int32_t diffuseFlag;
    int32_t validationStatus; // FwbwGpuStatus as int32_t.
    int32_t defaultDense;
    int32_t status;           // FwbwGpuStatus as int32_t.
};

struct FwbwGpuSparsePosteriorRow {
    int32_t row;
    uint64_t begin; // Inclusive CSR value index.
    uint64_t end;   // Exclusive CSR value index.
};

struct FwbwGpuSparsePosteriorLayout {
    int32_t rows;
    int32_t cols;
    int32_t selectedMode; // FwbwGpuSparsePosteriorMode as int32_t.
    float threshold;
    int32_t topK;
    uint64_t nnz;
    uint64_t* rowPtr;       // rows + 1 entries.
    uint64_t rowPtrCapacity;
    int32_t* colIdx;        // nnz entries.
    uint64_t colIdxCapacity;
    float* values;          // nnz entries.
    uint64_t valueCapacity;
};

// V5.1 optional diagonal-banding preparation only. This model describes a
// single row/column diagonal band for explicit prototype calls; it is not
// anchor multi-banding, adaptive expansion, or production/batch dispatch.
//
// Cell membership is 0-based:
//   abs((col - row) - diagonalOffset) <= radius
//
// Disabled mode means full dense matrix semantics. In Single mode, cells
// outside the band use outsideScore as a finite sentinel in the same units as
// the caller-provided score matrix. For runFwbwGpuForwardBackwardBandedPrototype
// the score matrix is already temperature-scaled, so outsideScore must be
// scaled too. The V5.1 masked-source prototype validates and accounts active
// cells but still uses the serial dense FwBw kernel internally; it does not
// reduce loop work.
//
// The V5.1b skipped-cell prototype is a separate opt-in path for Single bands
// only. It treats outside-band cells as excluded/impossible and writes a
// deterministic zero posterior for them. It keeps dense output shape for tests
// and callers, but the DP loops only visit each row's active band interval.
enum class FwbwGpuDiagonalBandMode : int32_t {
    Disabled = 0,
    Single = 1
};

struct FwbwGpuDiagonalBand {
    int32_t mode;           // FwbwGpuDiagonalBandMode as int32_t.
    int32_t diagonalOffset; // col - row offset for the band center.
    int32_t radius;         // Inclusive half-width; must be >= 0 in Single mode.
    float outsideScore;     // Finite sentinel for cells outside the band.
};

struct FwbwGpuDiagonalBandRowRange {
    int32_t colBegin;       // Inclusive.
    int32_t colEnd;         // Exclusive; equal to colBegin for an empty row.
};

struct FwbwGpuDiagonalBandInfo {
    int32_t rows;
    int32_t cols;
    FwbwGpuDiagonalBand band;
    uint64_t fullCells;
    uint64_t activeCells;
    double activeCellRatio;
    int32_t firstActiveRow;
    int32_t lastActiveRow;  // Inclusive; -1 when no active row exists.
};

// V5.2 explicit anchor-derived multi-band preparation/prototype. This remains
// opt-in and is not wired into dense, batch, Auto, MAC, or production dispatch.
// Anchors are 0-based residues from a prealignment. Each anchor creates a local
// diagonal segment over rows [row - rowRadius, row + rowRadius] with active
// cells satisfying abs((col - row) - (anchorCol - anchorRow)) <= radius. The
// CPU preparation helper sorts anchors deterministically, clamps derived
// ranges to matrix extents, merges overlapping/touching ranges within each row,
// and keeps true gaps as disjoint row ranges. Prepared ranges are compact
// row-major intervals; cells outside them are excluded and receive deterministic
// zero posterior in the skipped-cell prototype/reference.
static const int32_t FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES = 256;

enum class FwbwGpuAnchorMultiBandFallbackReason : int32_t {
    None = 0,
    TooManyRanges = 1,
    BufferTooSmall = 2,
    UnsupportedSubset = 3
};

struct FwbwGpuAnchor {
    int32_t row;
    int32_t col;
    int32_t rowRadius;
    int32_t radius;
};

struct FwbwGpuAnchorMultiBandRange {
    int32_t row;
    int32_t colBegin; // Inclusive.
    int32_t colEnd;   // Exclusive.
};

struct FwbwGpuAnchorMultiBandInfo {
    int32_t rows;
    int32_t cols;
    int32_t anchorCount;
    int32_t rawSegmentCount;
    int32_t rangeCount;
    int32_t mergedSegments;
    int32_t maxRanges;
    int32_t fallbackReason; // FwbwGpuAnchorMultiBandFallbackReason as int32_t.
    uint64_t fullCells;
    uint64_t activeBandCells;
    double activeRatio;
    int32_t firstActiveRow;
    int32_t lastActiveRow; // Inclusive; -1 when no active row exists.
};

// V5.3 explicit adaptive expansion for the V5.1b/V5.2 skipped-cell
// prototypes. This is a bounded host-side preparation/prototype path only:
// dense/full-matrix remains the default/reference, and no production dispatch
// is changed. Edge metrics are measured from dense row-major probability and
// score buffers after each prototype compute. A triggered band is widened and
// recomputed until edge activity is below threshold or maxExpansions is hit.
enum class FwbwGpuAdaptiveBandFallbackReason : int32_t {
    None = 0,
    MaxExpansionsReached = 1,
    MaxActiveRatioExceeded = 2,
    TooManyRanges = 3,
    BufferTooSmall = 4,
    InvalidConfig = 5,
    UnsupportedSubset = 6
};

struct FwbwGpuAdaptiveBandConfig {
    float edgePosteriorMassThreshold;
    float edgePosteriorMaxThreshold;
    float edgeScoreThreshold;
    int32_t radiusIncrement;
    int32_t rowRadiusIncrement;
    int32_t maxExpansions;
    float maxActiveRatio;
    int32_t maxRanges;
    int32_t traceTouchesEdge; // Explicit V5.3 signal for tests/prototype callers.
    int32_t fallbackPolicy;   // 0 returns UnsupportedMode on exhausted unsafe expansion.
};

struct FwbwGpuAdaptiveBandObservation {
    int32_t rows;
    int32_t cols;
    uint64_t fullCells;
    uint64_t activeBandCellsBefore;
    uint64_t activeBandCellsAfter;
    double activeRatioBefore;
    double activeRatioAfter;
    double edgePosteriorMass;
    double edgePosteriorMax;
    double edgeScoreMax;
    int32_t traceTouchesEdge;
    int32_t expansionCount;
    int32_t expanded;
    int32_t fallbackReason; // FwbwGpuAdaptiveBandFallbackReason as int32_t.
};

// V4.2 structure/feature layout only. These POD descriptors make C-alpha
// coordinates and optional per-residue features GPU-addressable without
// defining LoL score semantics. The V4.3 score kernel owns actual score
// generation, missing-coordinate score values, and numeric tolerances.
struct FwbwGpuFloat4 {
    float x;
    float y;
    float z;
    float w;
};

enum class FwbwGpuStructureCoordLayout : int32_t {
    AosFloat4 = 0, // caAos[globalResidue].x/y/z, w reserved for caller/debug use.
    SoaFloat = 1   // caX/Y/Z[globalResidue].
};

static const int32_t FWBW_GPU_STRUCTURE_FLAG_HAS_AA = 1 << 0;
static const int32_t FWBW_GPU_STRUCTURE_FLAG_HAS_THREEDI = 1 << 1;
static const int32_t FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK = 1 << 2;
static const int32_t FWBW_GPU_STRUCTURE_FLAG_HAS_CHAIN_IDS = 1 << 3;

struct FwbwGpuStructureDb {
    int32_t coordLayout;          // FwbwGpuStructureCoordLayout as int32_t.
    int32_t flags;                // FWBW_GPU_STRUCTURE_FLAG_* availability hints.
    uint32_t structureCount;
    uint64_t totalResidues;

    const FwbwGpuFloat4* caAos;   // Required when coordLayout == AosFloat4.
    const float* caX;             // Required when coordLayout == SoaFloat.
    const float* caY;             // Required when coordLayout == SoaFloat.
    const float* caZ;             // Required when coordLayout == SoaFloat.

    const uint32_t* offsets;      // structureCount entries; sorted, non-overlapping.
    const uint32_t* lengths;      // structureCount entries; each > 0 for non-empty DBs.

    const uint8_t* aa;            // Optional totalResidues entries; null means unavailable.
    const uint8_t* threeDi;       // Optional totalResidues entries; null means unavailable.
    const uint8_t* coordMask;     // Optional totalResidues entries; 0 missing, non-zero present.
    const uint32_t* chainIds;     // Optional totalResidues entries; null means unavailable.
};

struct FwbwGpuStructureCaRead {
    FwbwGpuFloat4 ca;
    uint64_t globalOffset;
    int32_t valid;                // 0 when masked missing or coordinate values are non-finite.
};

// V4.3 minimal dense structure-score primitive. This is deliberately only a
// C-alpha distance scaffolding score:
//
//   missingScore                         when either C-alpha coordinate is invalid
//   bias - distanceScale * squared_dist  otherwise
//
// It is not final LoL scoring and it is not wired into production dispatch.
// Callers own all memory and remain responsible for any later
// scaling/temperature decisions before using the dense matrix with FwBw.
struct FwbwGpuStructureScoreParams {
    float bias;
    float distanceScale;
    float missingScore;
};

// These helpers are deterministic host-side accessors for tests and setup
// validation. They expect host-accessible pointer fields; CUDA kernels may use
// the same POD descriptor shape with device pointers in V4.3.
FwbwGpuStatus validateFwbwGpuStructureDb(const FwbwGpuStructureDb& db);

FwbwGpuStatus getFwbwGpuStructureResidueOffset(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint64_t* outputGlobalOffset
);

FwbwGpuStatus readFwbwGpuStructureCa(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    FwbwGpuStructureCaRead* outputCa
);

FwbwGpuStatus readFwbwGpuStructureAa(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint8_t* outputAa,
    int32_t* outputAvailable
);

FwbwGpuStatus readFwbwGpuStructureThreeDi(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint8_t* outputThreeDi,
    int32_t* outputAvailable
);

FwbwGpuStatus readFwbwGpuStructureChainId(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint32_t* outputChainId,
    int32_t* outputAvailable
);

FwbwGpuStatus computeFwbwGpuStructureScoreMatrixCpu(
    const FwbwGpuStructureDb& targetDb,
    const FwbwGpuStructureDb& queryDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& params,
    float* outputScoreRowMajor,
    uint64_t outputStride
);

// CUDA launch wrapper for the same V4.3 C-alpha distance primitive. With
// HAVE_CUDA enabled, the descriptor pointer fields must be device-accessible.
// The wrapper copies only the selected offset/length metadata from device to
// host for launch validation; coordinate arrays are otherwise assumed to match
// the descriptor and are read by the kernel on device.
FwbwGpuStatus runFwbwGpuStructureScoreMatrix(
    const FwbwGpuStructureDb& targetDeviceDb,
    const FwbwGpuStructureDb& queryDeviceDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& params,
    float* outputScoreRowMajorDevice,
    uint64_t outputStride
);

// V4.4 explicit single-pair prototype for computing FwBw probabilities with
// structure scores generated on the fly. This uses the exact V4.3 C-alpha
// primitive above, applies normal FwBw temperature scaling internally, and
// intentionally does not allocate or fill a dense score matrix. The dense score
// matrix path remains the debug/reference path; this is not final LoL scoring
// and is not used by batch, Auto, or production dispatch.
//
// With HAVE_CUDA enabled, descriptor pointer fields must be device-accessible.
// Host validation checks descriptor shape, selected offset/length metadata,
// FwBw params, score params, dimensions, and caller-owned output buffers; it
// cannot prove coordinate/mask device-pointer lifetime or allocation extent.
FwbwGpuStatus runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
    const FwbwGpuParams& fwbwParams,
    const FwbwGpuStructureDb& targetDeviceDb,
    const FwbwGpuStructureDb& queryDeviceDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& scoreParams,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult
);

FwbwGpuStatus validateFwbwGpuDiagonalBand(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo* outputInfo
);

FwbwGpuStatus getFwbwGpuDiagonalBandRowRange(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    int32_t row,
    FwbwGpuDiagonalBandRowRange* outputRange
);

int32_t isFwbwGpuDiagonalBandCellActive(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    int32_t row,
    int32_t col
);

FwbwGpuStatus prepareFwbwGpuDiagonalBandMaskedScoresCpu(
    const float* inputScoreRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t inputStride,
    const FwbwGpuDiagonalBand& band,
    float* outputScoreRowMajor,
    uint64_t outputStride,
    FwbwGpuDiagonalBandInfo* outputInfo
);

// V5.1b CPU reference for the skipped-cell Single-band prototype. Scores and
// gap parameters are interpreted exactly like the CUDA prototype: scores are
// already temperature-scaled, while gap parameters come from FwbwGpuParams.
FwbwGpuStatus computeFwbwGpuDiagonalBandSkippedReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
);

// V5.1 explicit dense-score banded prototype. This is opt-in per call and
// disable-able by passing Disabled mode. It reuses the serial dense FwBw GPU
// prototype with a masked score source, so it validates diagonal-band semantics
// and active-cell accounting but does not yet skip DP cells or alter batch/Auto
// dispatch. Full-matrix dense FwBw remains the reference/debug path.
FwbwGpuStatus runFwbwGpuForwardBackwardBandedPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
);

// V5.1b explicit skipped-cell prototype. This is opt-in per call, supports
// only Single diagonal bands, and is intentionally not wired into batch/Auto
// dispatch.
FwbwGpuStatus runFwbwGpuForwardBackwardBandedSkippedPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
);

FwbwGpuStatus prepareFwbwGpuAnchorMultiBandRangesCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchor* anchors,
    int32_t anchorCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandRange* outputRanges,
    int32_t outputRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* outputInfo
);

FwbwGpuStatus validateFwbwGpuAnchorMultiBandRanges(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandInfo* outputInfo
);

int32_t isFwbwGpuAnchorMultiBandCellActive(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t row,
    int32_t col
);

FwbwGpuAdaptiveBandConfig defaultFwbwGpuAdaptiveBandConfig();

FwbwGpuStatus validateFwbwGpuAdaptiveBandConfig(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAdaptiveBandConfig& config
);

FwbwGpuStatus measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(
    const float* probRowMajor,
    uint64_t probStride,
    const float* scaledScoreRowMajor,
    uint64_t scoreStride,
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

FwbwGpuStatus expandFwbwGpuAdaptiveDiagonalBandCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& inputBand,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuDiagonalBand* outputBand,
    FwbwGpuDiagonalBandInfo* outputInfo,
    FwbwGpuAdaptiveBandObservation* observation
);

FwbwGpuStatus measureFwbwGpuAdaptiveAnchorMultiBandEdgeCpu(
    const float* probRowMajor,
    uint64_t probStride,
    const float* scaledScoreRowMajor,
    uint64_t scoreStride,
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

FwbwGpuStatus expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* inputRanges,
    int32_t inputRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputRanges,
    int32_t outputRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* outputInfo,
    FwbwGpuAdaptiveBandObservation* observation
);

// V5.2 CPU reference for the anchor-derived skipped-cell prototype. Scores and
// gap parameters use the same convention as V5.1b: scores are already
// temperature-scaled, gap parameters come from FwbwGpuParams.
FwbwGpuStatus computeFwbwGpuAnchorMultiBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo
);

FwbwGpuStatus computeFwbwGpuAdaptiveDiagonalBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& initialBand,
    const FwbwGpuAdaptiveBandConfig& config,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBand* outputFinalBand,
    FwbwGpuDiagonalBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

FwbwGpuStatus computeFwbwGpuAdaptiveAnchorMultiBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* initialRanges,
    int32_t initialRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputFinalRanges,
    int32_t outputRangeCapacity,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

// V5.2 explicit dense-score anchor multi-band prototype. Supports one prepared
// pair, dense score input, backtraceMode=0, finite parameters, and compact
// prepared ranges only. Unsafe or too-fragmented plans return a stable status
// and fallback reason; dense/full-matrix remains the default/reference path.
FwbwGpuStatus runFwbwGpuForwardBackwardAnchorMultiBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo
);

FwbwGpuStatus runFwbwGpuForwardBackwardAdaptiveDiagonalBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& initialBand,
    const FwbwGpuAdaptiveBandConfig& config,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBand* outputFinalBand,
    FwbwGpuDiagonalBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

FwbwGpuStatus runFwbwGpuForwardBackwardAdaptiveAnchorMultiBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* initialRanges,
    int32_t initialRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputFinalRanges,
    int32_t outputRangeCapacity,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
);

static const int32_t FWBW_GPU_MAC_PROTOTYPE_MAX_ROWS = 512;
static const int32_t FWBW_GPU_MAC_PROTOTYPE_MAX_COLS = 512;
static const uint64_t FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS = 256ULL * 1024ULL;

struct FwbwGpuMacInput {
    const float* posterior;      // Dense row-major P matrix.
    int32_t rows;                // Target length / rows.
    int32_t cols;                // Query length / columns.
    uint64_t stride;             // Row-major stride in floats; 0 selects cols.
    float mact;
    int32_t mode;                // FwbwMacMode as int32_t; Local/SemiGlobal/Global supported.
};

struct FwbwGpuMacResult {
    int32_t status;              // FwbwGpuStatus as int32_t.
    float posteriorMax;
    float score;
    int32_t qStart;
    int32_t qEnd;
    int32_t tStart;
    int32_t tEnd;
};

struct FwbwGpuMacTracebackOutput {
    FwbwGpuMacResult result;
    char* cigar;                 // Optional host buffer for the uncompressed M/I/D CIGAR.
    uint32_t cigarCapacity;      // Host buffer bytes including room for a trailing NUL.
    uint32_t cigarLen;           // Full CIGAR length, even when the host buffer overflows.
    uint32_t cigarWritten;       // Characters written, excluding the trailing NUL.
    int32_t cigarOverflow;       // Non-zero when cigarCapacity was too small.
};

struct FwbwGpuMacDenseTraceOutput {
    FwbwGpuMacResult result;
    uint8_t* denseTraceRowMajor; // Optional host buffer for the debug/reference uint8_t trace.
    uint64_t denseTraceCapacity; // Host buffer bytes/cells.
    uint64_t denseTraceBytesWritten;
    int32_t denseTraceOverflow;
};

// V8.3 CPU-build-safe result-merge compatibility scaffolding. These POD
// shapes model only the primitive fields that the current fwbw production path
// maps into Matcher::result_t before Matcher::resultToBuffer serialization.
// The helpers below are explicit dry-run/test adapters; they do not serialize
// output, apply production criteria, alter top-k behavior, or hook into
// Foldseek/MMseqs2 production dispatch.
enum class FwbwGpuPipelineResultSource : int32_t {
    CpuFallback = 0,
    GpuPrototype = 1
};

struct FwbwGpuPipelineCpuResultMapInput {
    int32_t inputIndex;
    uint32_t targetKey;
    uint32_t queryLen;
    uint32_t targetLen;
    float score1;                 // FwBwAligner::s_align::score1 / posterior max.
    float score2;                 // FwBwAligner::s_align::score2 / LoL-MAC score.
    int32_t qStartPos;
    int32_t qEndPos;
    int32_t dbStartPos;
    int32_t dbEndPos;
    float qcov;
    float dbcov;
    float seqId;
    double evalue;                // Current fwbw production path writes 0.
    int32_t identicalAACnt;
    uint32_t cigarLen;            // Current production alnLength is cigar.size().
    int32_t accepted;             // Non-zero means criteria already accepted.
};

struct FwbwGpuPipelineGpuResultMapInput {
    int32_t inputIndex;
    uint32_t targetKey;
    uint32_t queryLen;
    uint32_t targetLen;
    FwbwGpuResult fwbwResult;      // Forward/backward prototype scalar result.
    FwbwGpuMacResult macResult;    // GPU MAC prototype result shape.
    float qcov;                   // Supplied by a CPU-compatible caller/helper.
    float dbcov;                  // Supplied by a CPU-compatible caller/helper.
    float seqId;                  // Supplied by existing seqId semantics.
    double evalue;                // Current fwbw production path writes 0.
    int32_t identicalAACnt;       // Supplied by existing identity semantics.
    uint32_t cigarLen;            // From GPU trace output or CPU-compatible CIGAR.
    int32_t accepted;             // Non-zero means criteria already accepted.
};

struct FwbwGpuPipelineResultFields {
    int32_t inputIndex;
    uint32_t targetKey;
    uint32_t queryLen;
    uint32_t targetLen;
    int32_t source;               // FwbwGpuPipelineResultSource as int32_t.
    int32_t status;               // FwbwGpuStatus as int32_t.
    int32_t accepted;
    int32_t score;                // Matcher::result_t::score-compatible int cast.
    float score1;
    float score2;
    float qcov;
    float dbcov;
    float seqId;
    double evalue;
    uint32_t alnLength;
    int32_t qStartPos;
    int32_t qEndPos;
    int32_t dbStartPos;
    int32_t dbEndPos;
    int32_t identicalAACnt;
    uint32_t cigarLen;
    FwbwGpuResult fwbwResult;
    FwbwGpuMacResult macResult;
    int32_t outputCompatible;
    int32_t productionComparatorCompatible;
    int32_t evalueSemanticsPreserved;
    int32_t bitscoreSemanticsPreserved;
    int32_t lolScoreSemanticsPreserved;
    int32_t productionMergeDeferred;
};

struct FwbwGpuPipelineMergeCandidate {
    int32_t inputIndex;
    int32_t preferGpu;            // Non-zero selects gpuFields when compatible.
    FwbwGpuPipelineResultFields gpuFields;
    FwbwGpuPipelineResultFields cpuFields;
};

struct FwbwGpuPipelineMergeStats {
    int32_t status;               // FwbwGpuStatus as int32_t.
    int32_t inputCandidates;
    int32_t outputResults;
    int32_t gpuSelected;
    int32_t cpuFallbackSelected;
    int32_t rejectedCandidates;
    int32_t deterministicOrder;
    int32_t productionComparatorCompatible;
    int32_t topKApplied;
    int32_t topKDeferred;
    int32_t outputFormatPreserved;
    int32_t evalueSemanticsPreserved;
    int32_t bitscoreSemanticsPreserved;
    int32_t lolScoreSemanticsPreserved;
    int32_t productionHookEnabled;
    int32_t defaultUnchanged;
};

static const uint8_t FWBW_GPU_MAC_TRACE_CODE_STOP = 0;
static const uint8_t FWBW_GPU_MAC_TRACE_CODE_M = 1;
static const uint8_t FWBW_GPU_MAC_TRACE_CODE_I = 2;
static const uint8_t FWBW_GPU_MAC_TRACE_CODE_D = 3;
static const uint32_t FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL = 2;
static const uint32_t FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE = 4;

struct FwbwGpuMacTrace2BitInfo {
    uint64_t cellCount;
    uint64_t byteCount;
    uint32_t bitsPerCell;
    uint32_t cellsPerByte;
    uint8_t paddingCode;
    uint8_t reserved[7];
};

struct FwbwGpuMacTrace2BitKernelStats {
    uint64_t cellCount;
    uint64_t denseBytes;
    uint64_t packedBytes;
    uint64_t savedBytes;
    double savedRatio;
    uint32_t bitsPerCell;
    uint32_t cellsPerByte;
    int32_t defaultDenseTrace;
    int32_t debugTrace;
    int32_t packKernel;
    int32_t unpackKernel;
    int32_t packStatus;
    int32_t unpackStatus;
    uint64_t mismatchCount;
    uint64_t firstMismatchIndex;
    uint64_t invalidCodeCount;
    uint64_t firstInvalidCodeIndex;
    uint64_t nonZeroPaddingBitCount;
    uint32_t packThreadsPerBlock;
    uint64_t packBlockCount;
    uint32_t unpackThreadsPerBlock;
    uint64_t unpackBlockCount;
};

// V0 GPU baseline for FwBwAligner parity testing.
// Supports profile=false and backtrace=0 only.
// Input scores must be row-major and already divided by temperature,
// matching FwBwAligner::initScoreMatrix(). This path intentionally returns
// the full dense posterior matrix P and is not intended as a performance path.
bool isFwbwGpuAvailable();

const char* fwbwGpuStatusMessage(FwbwGpuStatus status);

const char* fwbwGpuBucketName(FwbwGpuBucket bucket);

const char* fwbwGpuExecutionModeName(FwbwGpuExecutionMode mode);

FwbwGpuBucket classifyFwbwGpuBucket(uint64_t cells);

FwbwGpuLimits getDefaultFwbwGpuLimits();

FwbwGpuExecutionConfig getDefaultFwbwGpuExecutionConfig();

FwbwGpuStreamConfig defaultFwbwGpuStreamConfig();

FwbwGpuGraphConfig defaultFwbwGpuGraphConfig();

FwbwGpuArchitecturePolicy defaultFwbwGpuArchitecturePolicy();

const char* fwbwGpuArchitecturePathName(FwbwGpuArchitecturePath path);

FwbwGpuStatus detectFwbwGpuArchitecture(FwbwGpuArchitectureInfo* outputInfo);

FwbwGpuStatus chooseFwbwGpuArchitecturePath(
    const FwbwGpuArchitectureInfo& info,
    const FwbwGpuArchitecturePolicy& policy,
    FwbwGpuArchitectureChoice* outputChoice
);

FwbwGpuIntegrationConfig defaultFwbwGpuIntegrationConfig();

FwbwGpuPipelineEntryPointInfo fwbwGpuPipelineEntryPointInfoV81();

const char* fwbwGpuIntegrationModeName(FwbwGpuIntegrationMode mode);

const char* fwbwGpuIntegrationComputeModeName(FwbwGpuIntegrationComputeMode mode);

const char* fwbwGpuIntegrationBacktraceModeName(FwbwGpuIntegrationBacktraceMode mode);

const char* fwbwGpuIntegrationPrecisionName(FwbwGpuIntegrationPrecision precision);

const char* fwbwGpuIntegrationFallbackReasonName(FwbwGpuIntegrationFallbackReason reason);

const char* fwbwGpuDeviceSelectionModeName(FwbwGpuDeviceSelectionMode mode);

const char* fwbwGpuDeviceSelectionErrorName(FwbwGpuDeviceSelectionError error);

FwbwGpuStatus parseFwbwGpuDeviceSelection(
    const char* gpuDevices,
    int32_t runtimeDeviceCount,
    FwbwGpuDeviceSelection* outputSelection
);

FwbwGpuStatus configureFwbwGpuDeviceSelectionFromCli(
    const char* gpuDevices,
    int32_t runtimeDeviceCount,
    FwbwGpuDeviceSelection* outputSelection
);

FwbwGpuStatus discoverFwbwGpuDevices(FwbwGpuDeviceDiscovery* outputDiscovery);

FwbwGpuCandidateShardingConfig defaultFwbwGpuCandidateShardingConfig();

FwbwGpuStatus estimateFwbwGpuCandidateShardInput(
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen,
    const FwbwGpuCandidateShardingConfig& config,
    FwbwGpuCandidateShardInput* outputInput
);

FwbwGpuStatus buildFwbwGpuCandidateShardDevicesFromSelection(
    const FwbwGpuDeviceDiscovery& discovery,
    const FwbwGpuDeviceSelection& selection,
    const FwbwGpuCandidateShardingConfig& config,
    FwbwGpuCandidateShardDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
);

FwbwGpuStatus planFwbwGpuCandidateShards(
    const FwbwGpuCandidateShardInput* candidates,
    int32_t candidateCount,
    const FwbwGpuCandidateShardDevice* devices,
    int32_t deviceCount,
    const FwbwGpuCandidateShardingConfig& config,
    FwbwGpuCandidateShardAssignment* outputAssignments,
    int32_t outputAssignmentCapacity,
    FwbwGpuCandidateShardInfo* outputShards,
    int32_t outputShardCapacity,
    FwbwGpuCandidateShardPlan* outputPlan
);

FwbwGpuStatus buildFwbwGpuCandidateShardMergeMetadata(
    const FwbwGpuCandidateShardAssignment* assignments,
    int32_t assignmentCount,
    FwbwGpuCandidateShardMergeEntry* outputEntries,
    int32_t outputCapacity,
    FwbwGpuCandidateShardMergeStats* outputStats
);

FwbwGpuCandidateBatchingConfig defaultFwbwGpuCandidateBatchingConfig();
FwbwGpuCandidateBatchingConfig fwbwGpuProductionCandidateBatchingConfig(
    const FwbwGpuIntegrationConfig& integrationConfig
);

FwbwGpuStatus estimateFwbwGpuCandidateBatchInput(
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen,
    const FwbwGpuCandidateBatchingConfig& config,
    FwbwGpuCandidateBatchInput* outputInput
);

FwbwGpuStatus planFwbwGpuCandidateBatches(
    const FwbwGpuCandidateBatchInput* candidates,
    int32_t candidateCount,
    const FwbwGpuCandidateBatchingConfig& config,
    FwbwGpuCandidateBatchAssignment* outputAssignments,
    int32_t outputAssignmentCapacity,
    FwbwGpuCandidateBatchInfo* outputBatches,
    int32_t outputBatchCapacity,
    FwbwGpuCandidateBatchPlan* outputPlan
);

FwbwGpuDbResidencyConfig defaultFwbwGpuDbResidencyConfig();

const char* fwbwGpuDbResidencyLayoutModeName(FwbwGpuDbResidencyLayoutMode mode);

const char* fwbwGpuDbResidencyFallbackReasonName(FwbwGpuDbResidencyFallbackReason reason);

FwbwGpuStatus estimateFwbwGpuDbResidencyInput(
    int32_t databaseId,
    uint64_t totalResidues,
    uint64_t totalEntries,
    uint64_t totalFeatureValues,
    uint64_t structureCoordinateBytes,
    uint64_t sequenceProfileBytes,
    uint64_t featureBytes,
    uint64_t scoreMatrixSupportBytes,
    uint64_t alignmentMetadataBytes,
    FwbwGpuDbResidencyLayoutMode layoutMode,
    FwbwGpuDbResidencyInput* outputInput
);

FwbwGpuStatus buildFwbwGpuDbResidencyDevicesFromSelection(
    const FwbwGpuDeviceDiscovery& discovery,
    const FwbwGpuDeviceSelection& selection,
    const FwbwGpuDbResidencyConfig& config,
    FwbwGpuDbResidencyDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
);

FwbwGpuStatus buildFwbwGpuDbResidencyDevicesFromCandidateShards(
    const FwbwGpuCandidateShardDevice* shardDevices,
    int32_t shardDeviceCount,
    const FwbwGpuDbResidencyConfig& config,
    FwbwGpuDbResidencyDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
);

FwbwGpuStatus planFwbwGpuDbResidency(
    const FwbwGpuDbResidencyInput* databases,
    int32_t databaseCount,
    const FwbwGpuDbResidencyDevice* devices,
    int32_t deviceCount,
    const FwbwGpuDbResidencyConfig& config,
    FwbwGpuDbResidencyChunk* outputChunks,
    int32_t outputChunkCapacity,
    FwbwGpuDbResidencyDevicePlan* outputDevicePlans,
    int32_t outputDevicePlanCapacity,
    FwbwGpuDbResidencyPlan* outputPlan
);

FwbwGpuStatus configureFwbwGpuIntegrationFromCli(
    const char* fwbwGpu,
    const char* fwbwGpuMode,
    const char* fwbwGpuBacktrace,
    uint64_t maxCellsPerPair,
    uint64_t maxCellsPerBatch,
    const char* fwbwGpuPrecision,
    int32_t debug,
    int32_t fallback,
    FwbwGpuIntegrationConfig* outputConfig
);

FwbwGpuStatus decideFwbwGpuPipelineIntegration(
    const FwbwGpuIntegrationConfig& config,
    const FwbwGpuPipelineEntryPointInfo& entryPoint,
    uint64_t candidateCells,
    FwbwGpuIntegrationDecision* outputDecision
);

FwbwGpuStatus mapFwbwCpuAlignmentToPipelineResultFields(
    const FwbwGpuPipelineCpuResultMapInput& input,
    FwbwGpuPipelineResultFields* outputFields
);

FwbwGpuStatus mapFwbwGpuPrototypeToPipelineResultFields(
    const FwbwGpuPipelineGpuResultMapInput& input,
    FwbwGpuPipelineResultFields* outputFields
);

FwbwGpuStatus mergeFwbwGpuPipelineResultFieldsForTest(
    const FwbwGpuPipelineMergeCandidate* candidates,
    int32_t candidateCount,
    FwbwGpuPipelineResultFields* outputFields,
    int32_t outputCapacity,
    FwbwGpuPipelineMergeStats* outputStats
);

FwbwGpuStatus planFwbwGpuBatch(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& limits,
    uint64_t scoreCellCount,
    uint64_t probCellCount,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan
);

FwbwGpuStatus getFwbwGpuEligibility(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t scoreCellCount,
    uint64_t probCellCount
);

FwbwGpuMemoryPlanConfig defaultFwbwGpuMemoryPlanConfig();

FwbwGpuStatus planFwbwGpuMemory(
    int32_t rows,
    int32_t cols,
    const FwbwGpuMemoryPlanConfig& config,
    FwbwGpuMemoryPlan* outputPlan
);

FwbwGpuHalfStorageConfig defaultFwbwGpuHalfStorageConfig();

FwbwGpuHalfStorageErrorBudget defaultFwbwGpuHalfStorageErrorBudget();

uint16_t fwbwGpuFloatToHalfBits(float value);

float fwbwGpuHalfBitsToFloat(uint16_t bits);

FwbwGpuStatus planFwbwGpuHalfStorage(
    int32_t rows,
    int32_t cols,
    const FwbwGpuHalfStorageConfig& config,
    FwbwGpuHalfStorageStats* outputStats
);

FwbwGpuStatus quantizeFwbwGpuFloatToHalfStorage(
    const float* inputRowMajor,
    uint64_t cellCount,
    uint16_t* outputHalfBits,
    uint64_t outputHalfCapacity
);

FwbwGpuStatus dequantizeFwbwGpuHalfStorageToFloat(
    const uint16_t* inputHalfBits,
    uint64_t cellCount,
    float* outputRowMajor,
    uint64_t outputFloatCapacity
);

FwbwGpuStatus measureFwbwGpuHalfStorageErrorCpu(
    const float* referenceRowMajor,
    const float* dequantizedRowMajor,
    uint64_t cellCount,
    double* outputMaxAbsErr,
    double* outputMeanAbsErr,
    double* outputRmsErr
);

int32_t isFwbwGpuHalfStorageWithinBudget(
    const FwbwGpuHalfStorageStats& stats,
    const FwbwGpuHalfStorageErrorBudget& budget
);

FwbwGpuSparsePosteriorConfig defaultFwbwGpuSparsePosteriorConfig();

FwbwGpuStatus buildFwbwGpuSparsePosteriorLayoutCpu(
    const float* posteriorRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t posteriorStride,
    const FwbwGpuSparsePosteriorConfig& config,
    FwbwGpuSparsePosteriorLayout* outputLayout,
    FwbwGpuSparsePosteriorStats* outputStats
);

FwbwGpuStatus validateFwbwGpuSparsePosteriorLayout(
    const FwbwGpuSparsePosteriorLayout& layout,
    FwbwGpuSparsePosteriorStats* outputStats
);

FwbwGpuStatus getFwbwGpuSparsePosteriorRow(
    const FwbwGpuSparsePosteriorLayout& layout,
    int32_t row,
    FwbwGpuSparsePosteriorRow* outputRow
);

FwbwGpuStatus reconstructFwbwGpuSparsePosteriorToDenseCpu(
    const FwbwGpuSparsePosteriorLayout& layout,
    float* outputPosteriorRowMajor,
    uint64_t outputPosteriorCapacity
);

FwbwGpuStatus runFwbwGpuBaseline(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    float* outputProbRowMajor,
    FwbwGpuResult* outputResults
);

FwbwGpuStatus runFwbwGpuBaselineWithLimits(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults
);

FwbwGpuStatus runFwbwGpuAsyncStreamingPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuStreamConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuStreamStats* outputStats
);

FwbwGpuStatus runFwbwGpuCudaGraphPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuGraphConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuGraphStats* outputStats
);

FwbwGpuStatus runFwbwGpuBatchWithLimits(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& limits,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan
);

FwbwGpuStatus runFwbwGpuBatchWithConfig(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& limits,
    const FwbwGpuExecutionConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan,
    FwbwGpuDispatchInfo* outputDispatch
);

// V3.2 debug/prototype MAC-DP path on an already materialized dense P matrix.
// This function is intentionally explicit and is not used by runFwbwGpuBatchWithConfig()
// or Auto dispatch. CIGAR, identity, and coverage remain CPU-reference-only for now.
FwbwGpuStatus runFwbwGpuMacPrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacResult* outputResult
);

// V3.3 debug/prototype MAC traceback path. The GPU kernel still computes the
// dense MAC-DP trace, then this wrapper copies that uint8_t trace to host and
// renders an uncompressed M/I/D CIGAR into the caller-owned buffer. This path is
// explicit, optional, and not used by batch or Auto dispatch.
FwbwGpuStatus runFwbwGpuMacTracebackPrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacTracebackOutput* outputTraceback
);

// V6.4 validation helper for the existing V3.3 dense uint8_t GPU MAC trace.
// This exposes the debug/reference trace to explicit tests only; it is not used
// by batch, Auto, Foldseek/MMseqs2 CLI, or production dispatch.
FwbwGpuStatus runFwbwGpuMacDenseTracePrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacDenseTraceOutput* outputDenseTrace
);

// V3.4 host utility for optional MAC trace compression. This does not replace
// the dense uint8_t trace used by the V3.3 debug/prototype traceback path.
//
// Layout:
// - Dense input values are the MAC trace codes STOP=0, M=1, I=2, D=3.
// - Cells are packed in row-major order exactly as provided by the caller.
//   For a trace matrix with stride, pass rows * stride cells when stride cells
//   must be preserved, or pack only the logical row-major submatrix separately.
// - Byte n stores cells 4*n + 0..3 in little-bit order:
//   bits 1:0, 3:2, 5:4, 7:6.
// - Missing cells in the final byte are padding and must be encoded as STOP=0.
// - Dense codes above 3 are unsupported; non-zero padding bits are invalid.
// - Length outputs are optional. On BufferTooSmall they report the required
//   output length so callers can size and retry.
FwbwGpuStatus getFwbwGpuMacTrace2BitInfo(
    uint64_t cellCount,
    FwbwGpuMacTrace2BitInfo* outputInfo
);

FwbwGpuStatus packFwbwGpuMacTrace2Bit(
    const uint8_t* denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* packedTrace,
    uint64_t packedCapacity,
    uint64_t* packedBytesWritten
);

FwbwGpuStatus unpackFwbwGpuMacTrace2Bit(
    const uint8_t* packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* denseTraceRowMajor,
    uint64_t denseCapacity,
    uint64_t* denseBytesWritten
);

// V6.4 explicit CUDA wrappers for the same host-visible 2-bit layout. Public
// signatures stay CPU-build-safe: CPU-only builds return CudaUnavailable.
FwbwGpuStatus packFwbwGpuMacTrace2BitCuda(
    const uint8_t* denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* packedTrace,
    uint64_t packedCapacity,
    uint64_t* packedBytesWritten,
    FwbwGpuMacTrace2BitKernelStats* outputStats
);

FwbwGpuStatus unpackFwbwGpuMacTrace2BitCuda(
    const uint8_t* packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* denseTraceRowMajor,
    uint64_t denseCapacity,
    uint64_t* denseBytesWritten,
    FwbwGpuMacTrace2BitKernelStats* outputStats
);

#endif // FWBW_GPU_H
