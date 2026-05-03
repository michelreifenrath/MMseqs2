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

#endif // FWBW_GPU_KERNELS_CUH
