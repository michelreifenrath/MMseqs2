#ifndef FWBW_GPU_KERNELS_CUH
#define FWBW_GPU_KERNELS_CUH

#include "FwbwGpu.h"

FwbwGpuStatus launchFwbwGpuBaselineKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair* d_pairs,
    int numPairs,
    const float* d_scaledScore,
    float* d_outputProb,
    FwbwGpuResult* d_results
);

FwbwGpuStatus launchFwbwGpuMacPrototypeKernel(
    const FwbwGpuMacInput& input,
    const float* d_posterior,
    float* d_prev,
    float* d_curr,
    uint8_t* d_trace,
    FwbwGpuMacResult* d_result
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
