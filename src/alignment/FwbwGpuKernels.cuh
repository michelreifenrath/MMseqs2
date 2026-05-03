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

#endif // FWBW_GPU_KERNELS_CUH
