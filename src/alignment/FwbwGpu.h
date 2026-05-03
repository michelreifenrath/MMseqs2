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

// V0 GPU baseline for FwBwAligner parity testing.
// Supports profile=false and backtrace=0 only.
// Input scores must be row-major and already divided by temperature,
// matching FwBwAligner::initScoreMatrix(). This path intentionally returns
// the full dense posterior matrix P and is not intended as a performance path.
bool isFwbwGpuAvailable();

const char* fwbwGpuStatusMessage(FwbwGpuStatus status);

const char* fwbwGpuBucketName(FwbwGpuBucket bucket);

FwbwGpuBucket classifyFwbwGpuBucket(uint64_t cells);

FwbwGpuLimits getDefaultFwbwGpuLimits();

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

#endif // FWBW_GPU_H
