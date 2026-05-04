#ifndef FWBW_GPU_KERNELS_CUH
#define FWBW_GPU_KERNELS_CUH

#include "FwbwGpu.h"
#include <cuda_runtime.h>

FwbwGpuStatus launchFwbwGpuBaselineKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair* d_pairs,
    int numPairs,
    const float* d_scaledScore,
    float* d_outputProb,
    FwbwGpuResult* d_results
);

FwbwGpuStatus launchFwbwGpuBaselineKernelOnStream(
    const FwbwGpuParams& params,
    const FwbwGpuPair* d_pairs,
    int numPairs,
    const float* d_scaledScore,
    float* d_outputProb,
    FwbwGpuResult* d_results,
    cudaStream_t stream
);

FwbwGpuStatus launchFwbwGpuMacPrototypeKernel(
    const FwbwGpuMacInput& input,
    const float* d_posterior,
    float* d_prev,
    float* d_curr,
    uint8_t* d_trace,
    FwbwGpuMacResult* d_result
);

FwbwGpuStatus launchFwbwGpuMacTrace2BitPackKernel(
    const uint8_t* d_denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* d_packedTrace,
    unsigned long long* d_invalidCodeCount,
    unsigned long long* d_firstInvalidCodeIndex,
    FwbwGpuMacTrace2BitKernelStats* outputStats
);

FwbwGpuStatus launchFwbwGpuMacTrace2BitUnpackKernel(
    const uint8_t* d_packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* d_denseTraceRowMajor,
    unsigned long long* d_nonZeroPaddingBitCount,
    FwbwGpuMacTrace2BitKernelStats* outputStats
);

FwbwGpuStatus launchFwbwGpuStructureScoreMatrixKernel(
    const FwbwGpuStructureDb& targetDb,
    const FwbwGpuStructureDb& queryDb,
    uint64_t targetResidueOffset,
    uint64_t queryResidueOffset,
    uint32_t targetLength,
    uint32_t queryLength,
    const FwbwGpuStructureScoreParams& params,
    float* d_outputScoreRowMajor,
    uint64_t outputStride
);

FwbwGpuStatus launchFwbwGpuStructureOnTheFlyPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuStructureDb& targetDb,
    const FwbwGpuStructureDb& queryDb,
    uint64_t targetResidueOffset,
    uint64_t queryResidueOffset,
    uint32_t targetLength,
    uint32_t queryLength,
    const FwbwGpuStructureScoreParams& scoreParams,
    float* d_outputProbRowMajor,
    FwbwGpuResult* d_result
);

FwbwGpuStatus launchFwbwGpuBandedPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuDiagonalBand& band,
    float* d_outputProb,
    FwbwGpuResult* d_result
);

FwbwGpuStatus launchFwbwGpuBandedSkippedPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuDiagonalBand& band,
    float* d_outputProb,
    FwbwGpuResult* d_result
);

FwbwGpuStatus launchFwbwGpuAnchorMultiBandPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuAnchorMultiBandRange* d_ranges,
    int32_t rangeCount,
    float* d_outputProb,
    FwbwGpuResult* d_result
);

#endif // FWBW_GPU_KERNELS_CUH
