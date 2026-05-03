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

enum class FwbwGpuStatus : int32_t {
    Ok = 0,
    CudaUnavailable = 1,
    UnsupportedBacktrace = 2,
    UnsupportedProfileMode = 3,
    PairTooLarge = 4,
    AllocationFailed = 5,
    KernelFailed = 6,
    NumericFailure = 7,
    InvalidInput = 8
};

// V0 GPU baseline for FwBwAligner parity testing.
// Supports profile=false and backtrace=0 only.
// Input scores must be row-major and already divided by temperature,
// matching FwBwAligner::initScoreMatrix(). This path intentionally returns
// the full dense posterior matrix P and is not intended as a performance path.
bool isFwbwGpuAvailable();

FwbwGpuStatus runFwbwGpuBaseline(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    float* outputProbRowMajor,
    FwbwGpuResult* outputResults
);

#endif // FWBW_GPU_H
