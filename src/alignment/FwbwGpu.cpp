#include "FwbwGpu.h"

#include <cstddef>
#include <cstdint>

#ifdef HAVE_CUDA
#include "FwbwGpuKernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#endif

namespace {

static const int FWBW_GPU_MAX_ROWS_V0 = 320;
static const int FWBW_GPU_MAX_COLS_V0 = 320;
static const int FWBW_GPU_MAX_BLOCK_LENGTH_V0 = 32;

bool validateParams(const FwbwGpuParams& params) {
    return params.temperature > 0.0f &&
           params.blockLength > 0 &&
           params.blockLength <= FWBW_GPU_MAX_BLOCK_LENGTH_V0 &&
           params.backtraceMode == 0;
}

FwbwGpuStatus validatePairs(const FwbwGpuPair* pairs, int numPairs) {
    if (numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (pairs == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    for (int i = 0; i < numPairs; ++i) {
        if (pairs[i].rowLen <= 0 || pairs[i].colLen <= 0) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (pairs[i].rowLen > FWBW_GPU_MAX_ROWS_V0 || pairs[i].colLen > FWBW_GPU_MAX_COLS_V0) {
            return FwbwGpuStatus::PairTooLarge;
        }
    }
    return FwbwGpuStatus::Ok;
}

void markResults(FwbwGpuResult* outputResults, const FwbwGpuPair* pairs, int numPairs, FwbwGpuStatus status) {
    if (outputResults == nullptr || pairs == nullptr || numPairs <= 0) {
        return;
    }
    for (int i = 0; i < numPairs; ++i) {
        outputResults[i].pairId = pairs[i].pairId;
        outputResults[i].status = static_cast<int32_t>(status);
        outputResults[i].maxP = 0.0f;
        outputResults[i].maxZm = 0.0f;
        outputResults[i].sumExp = 0.0f;
    }
}

#ifdef HAVE_CUDA
uint64_t maxEndOffset(const FwbwGpuPair* pairs, int numPairs, bool score) {
    uint64_t maxEnd = 0;
    for (int i = 0; i < numPairs; ++i) {
        const uint64_t cells = static_cast<uint64_t>(pairs[i].rowLen) * static_cast<uint64_t>(pairs[i].colLen);
        const uint64_t offset = score ? pairs[i].scoreOffset : pairs[i].probOffset;
        maxEnd = std::max(maxEnd, offset + cells);
    }
    return maxEnd;
}
#endif

} // namespace

bool isFwbwGpuAvailable() {
#ifdef HAVE_CUDA
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
#else
    return false;
#endif
}

FwbwGpuStatus runFwbwGpuBaseline(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    float* outputProbRowMajor,
    FwbwGpuResult* outputResults
) {
    if (params.backtraceMode != 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::UnsupportedBacktrace);
        return FwbwGpuStatus::UnsupportedBacktrace;
    }
    if (!validateParams(params)) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }
    const FwbwGpuStatus pairStatus = validatePairs(pairs, numPairs);
    if (pairStatus != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, pairStatus);
        return pairStatus;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr || outputResults == nullptr) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }

    const uint64_t scoreFloats = maxEndOffset(pairs, numPairs, true);
    const uint64_t probFloats = maxEndOffset(pairs, numPairs, false);
    if (scoreFloats == 0 || probFloats == 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuPair* dPairs = nullptr;
    float* dScores = nullptr;
    float* dProbs = nullptr;
    FwbwGpuResult* dResults = nullptr;

    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dPairs), static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair));
    if (err != cudaSuccess) { return FwbwGpuStatus::AllocationFailed; }
    err = cudaMalloc(reinterpret_cast<void**>(&dScores), static_cast<size_t>(scoreFloats) * sizeof(float));
    if (err != cudaSuccess) { cudaFree(dPairs); return FwbwGpuStatus::AllocationFailed; }
    err = cudaMalloc(reinterpret_cast<void**>(&dProbs), static_cast<size_t>(probFloats) * sizeof(float));
    if (err != cudaSuccess) { cudaFree(dScores); cudaFree(dPairs); return FwbwGpuStatus::AllocationFailed; }
    err = cudaMalloc(reinterpret_cast<void**>(&dResults), static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult));
    if (err != cudaSuccess) { cudaFree(dProbs); cudaFree(dScores); cudaFree(dPairs); return FwbwGpuStatus::AllocationFailed; }

    err = cudaMemcpy(dPairs, pairs, static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(dScores, scaledScoreRowMajor, static_cast<size_t>(scoreFloats) * sizeof(float), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemset(dProbs, 0, static_cast<size_t>(probFloats) * sizeof(float));
    }
    if (err != cudaSuccess) {
        cudaFree(dResults); cudaFree(dProbs); cudaFree(dScores); cudaFree(dPairs);
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::KernelFailed);
        return FwbwGpuStatus::KernelFailed;
    }

    FwbwGpuStatus status = launchFwbwGpuBaselineKernel(params, dPairs, numPairs, dScores, dProbs, dResults);
    if (status == FwbwGpuStatus::Ok) {
        err = cudaMemcpy(outputProbRowMajor, dProbs, static_cast<size_t>(probFloats) * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            status = FwbwGpuStatus::KernelFailed;
        }
    }
    cudaError_t resultCopyErr = cudaMemcpy(outputResults, dResults, static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (resultCopyErr != cudaSuccess && status == FwbwGpuStatus::Ok) {
        status = FwbwGpuStatus::KernelFailed;
    }

    cudaFree(dResults);
    cudaFree(dProbs);
    cudaFree(dScores);
    cudaFree(dPairs);
    return status;
#endif
}
