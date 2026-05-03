#include "FwbwGpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>

#ifdef HAVE_CUDA
#include "FwbwGpuKernels.cuh"
#include <cuda_runtime.h>
#endif

namespace {

static const int FWBW_GPU_MAX_ROWS_V0 = 320;
static const int FWBW_GPU_MAX_COLS_V0 = 320;
static const int FWBW_GPU_MAX_BLOCK_LENGTH_V0 = 32;

bool isSupportedSimdWidth(int width) {
    return width == 0 || width == 4 || width == 8 || width == 16;
}

FwbwGpuStatus validateParams(const FwbwGpuParams& params) {
    if (params.backtraceMode != 0 || params.blockLength > FWBW_GPU_MAX_BLOCK_LENGTH_V0 || !isSupportedSimdWidth(params.simdFloatWidth)) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (!(params.temperature > 0.0f) || !std::isfinite(params.temperature) ||
        !std::isfinite(params.gapOpen) || !std::isfinite(params.gapExtend) ||
        !std::isfinite(params.mact) || params.blockLength <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

bool checkedAdd(uint64_t lhs, uint64_t rhs, uint64_t& out) {
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool checkedMul(uint64_t lhs, uint64_t rhs, uint64_t& out) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

FwbwGpuStatus validatePairs(
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t scoreCellCount,
    uint64_t probCellCount,
    uint64_t* requiredScoreCells,
    uint64_t* requiredProbCells
) {
    if (requiredScoreCells != nullptr) {
        *requiredScoreCells = 0;
    }
    if (requiredProbCells != nullptr) {
        *requiredProbCells = 0;
    }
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
            return FwbwGpuStatus::TooLargeForGpu;
        }

        uint64_t cells = 0;
        if (!checkedMul(static_cast<uint64_t>(pairs[i].rowLen), static_cast<uint64_t>(pairs[i].colLen), cells)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }

        uint64_t scoreEnd = 0;
        uint64_t probEnd = 0;
        if (!checkedAdd(pairs[i].scoreOffset, cells, scoreEnd) ||
            !checkedAdd(pairs[i].probOffset, cells, probEnd)) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (scoreCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && scoreEnd > scoreCellCount) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (probCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && probEnd > probCellCount) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (requiredScoreCells != nullptr) {
            *requiredScoreCells = std::max(*requiredScoreCells, scoreEnd);
        }
        if (requiredProbCells != nullptr) {
            *requiredProbCells = std::max(*requiredProbCells, probEnd);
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
FwbwGpuStatus mapCudaError(cudaError_t err) {
    if (err == cudaSuccess) {
        return FwbwGpuStatus::Ok;
    }
    if (err == cudaErrorMemoryAllocation) {
        return FwbwGpuStatus::OutOfMemory;
    }
    return FwbwGpuStatus::KernelLaunchFailed;
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() : ptr(nullptr), count(0) {}

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    FwbwGpuStatus allocate(uint64_t newCount) {
        reset();
        if (newCount == 0) {
            return FwbwGpuStatus::Ok;
        }
        if (newCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(T))) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        count = static_cast<size_t>(newCount);
        const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
        if (err != cudaSuccess) {
            count = 0;
            return mapCudaError(err);
        }
        return FwbwGpuStatus::Ok;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return count; }

private:
    T* ptr;
    size_t count;
};

FwbwGpuStatus aggregateResultStatus(const FwbwGpuResult* results, int numPairs) {
    for (int i = 0; i < numPairs; ++i) {
        const FwbwGpuStatus status = static_cast<FwbwGpuStatus>(results[i].status);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
    }
    return FwbwGpuStatus::Ok;
}
#endif

} // namespace

const char* fwbwGpuStatusMessage(FwbwGpuStatus status) {
    switch (status) {
        case FwbwGpuStatus::Ok: return "ok";
        case FwbwGpuStatus::CudaUnavailable: return "cuda unavailable";
        case FwbwGpuStatus::UnsupportedMode: return "unsupported FwBw GPU mode";
        case FwbwGpuStatus::InvalidInput: return "invalid FwBw GPU input";
        case FwbwGpuStatus::TooLargeForGpu: return "FwBw pair too large for V1 GPU baseline";
        case FwbwGpuStatus::OutOfMemory: return "CUDA out of memory";
        case FwbwGpuStatus::NumericError: return "numeric error in FwBw GPU baseline";
        case FwbwGpuStatus::KernelLaunchFailed: return "CUDA kernel or copy failed";
        case FwbwGpuStatus::InternalError: return "internal FwBw GPU error";
    }
    return "unknown FwBw GPU status";
}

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

FwbwGpuStatus getFwbwGpuEligibility(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t scoreCellCount,
    uint64_t probCellCount
) {
    const FwbwGpuStatus paramStatus = validateParams(params);
    if (paramStatus != FwbwGpuStatus::Ok) {
        return paramStatus;
    }
    return validatePairs(pairs, numPairs, scoreCellCount, probCellCount, nullptr, nullptr);
}

FwbwGpuStatus runFwbwGpuBaseline(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    float* outputProbRowMajor,
    FwbwGpuResult* outputResults
) {
    return runFwbwGpuBaselineWithLimits(
        params,
        pairs,
        numPairs,
        scaledScoreRowMajor,
        FWBW_GPU_UNKNOWN_CELL_COUNT,
        outputProbRowMajor,
        FWBW_GPU_UNKNOWN_CELL_COUNT,
        outputResults
    );
}

FwbwGpuStatus runFwbwGpuBaselineWithLimits(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults
) {
    const FwbwGpuStatus paramStatus = validateParams(params);
    if (paramStatus != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, paramStatus);
        return paramStatus;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    const FwbwGpuStatus pairStatus = validatePairs(
        pairs,
        numPairs,
        scoreCellCount,
        probCellCount,
        &requiredScoreCells,
        &requiredProbCells
    );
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

    if (requiredScoreCells == 0 || requiredProbCells == 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    DeviceBuffer<FwbwGpuPair> dPairs;
    DeviceBuffer<float> dScores;
    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResults;

    FwbwGpuStatus status = dPairs.allocate(static_cast<uint64_t>(numPairs));
    if (status == FwbwGpuStatus::Ok) { status = dScores.allocate(requiredScoreCells); }
    if (status == FwbwGpuStatus::Ok) { status = dProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResults.allocate(static_cast<uint64_t>(numPairs)); }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    cudaError_t err = cudaMemcpy(dPairs.data(), pairs, static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(dScores.data(), scaledScoreRowMajor, static_cast<size_t>(requiredScoreCells) * sizeof(float), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemset(dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    status = launchFwbwGpuBaselineKernel(params, dPairs.data(), numPairs, dScores.data(), dProbs.data(), dResults.data());
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    if (status == FwbwGpuStatus::Ok) {
        err = cudaMemcpy(outputProbRowMajor, dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        }
    }
    cudaError_t resultCopyErr = cudaMemcpy(outputResults, dResults.data(), static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (resultCopyErr != cudaSuccess) {
        status = mapCudaError(resultCopyErr);
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }
    return aggregateResultStatus(outputResults, numPairs);
#endif
}
