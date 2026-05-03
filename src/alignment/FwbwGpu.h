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

#endif // FWBW_GPU_H
