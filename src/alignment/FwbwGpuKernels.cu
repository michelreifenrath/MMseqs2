#include "FwbwGpuKernels.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static const int MAX_ROWS_V0 = 320;
static const int MAX_COLS_V0 = 320;
static const int MAX_BLOCK_V0 = 32;
static const int MAX_VEC_V0 = 16;

__device__ int ceilTo(int value, int unit) {
    return ((value + unit - 1) / unit) * unit;
}

__device__ float scoreAt(const float* scores, const FwbwGpuPair& pair, int row, int col) {
    if (row < 0 || row >= pair.rowLen || col < 0 || col >= pair.colLen) {
        return static_cast<float>(FLT_MIN_EXP);
    }
    return scores[pair.scoreOffset + static_cast<uint64_t>(row) * pair.colLen + col];
}

__device__ float& workAt(float* work, const FwbwGpuPair& pair, int row, int col) {
    return work[pair.probOffset + static_cast<uint64_t>(row) * pair.colLen + col];
}

__device__ bool finiteFloat(float v) {
    return isfinite(v) != 0;
}

__device__ void setFailure(FwbwGpuResult& result, const FwbwGpuPair& pair, FwbwGpuStatus status) {
    result.pairId = pair.pairId;
    result.status = static_cast<int32_t>(status);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;
}

__device__ void runOnePairSerial(
    const FwbwGpuParams params,
    const FwbwGpuPair pair,
    const float* scores,
    float* probs,
    FwbwGpuResult& result
) {
    result.pairId = pair.pairId;
    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;

    const int rowLen = pair.rowLen;
    const int colLen = pair.colLen;
    const int blockLength = params.blockLength > 0 ? params.blockLength : 16;
    int vecSize = params.simdFloatWidth > 0 ? params.simdFloatWidth : 8;
    if (vecSize != 4 && vecSize != 8 && vecSize != 16) {
        vecSize = 8;
    }
    if (rowLen <= 0 || colLen <= 0 || rowLen > MAX_ROWS_V0 || colLen > MAX_COLS_V0 ||
        blockLength <= 0 || blockLength > MAX_BLOCK_V0 || vecSize > MAX_VEC_V0) {
        setFailure(result, pair, FwbwGpuStatus::TooLargeForGpu);
        return;
    }

    float zInit0[MAX_ROWS_V0];
    float zInit1[MAX_ROWS_V0];
    float zInit2[MAX_ROWS_V0];
    float zmFirst[MAX_ROWS_V0 + 1];
    float zeFirst[MAX_ROWS_V0 + 1];
    float zfFirst[MAX_ROWS_V0 + 1];
    float zmBlockPrev[MAX_BLOCK_V0 + MAX_VEC_V0 + 1];
    float zmBlockCurr[MAX_BLOCK_V0 + MAX_VEC_V0 + 1];
    float zeBlock[MAX_BLOCK_V0 + MAX_VEC_V0 + 1];
    float zfBlock[MAX_BLOCK_V0 + MAX_VEC_V0 + 1];
    float vj[MAX_BLOCK_V0 + MAX_VEC_V0];
    float wj[MAX_BLOCK_V0 + MAX_VEC_V0];
    float expGeArr[MAX_BLOCK_V0 + MAX_VEC_V0];

    const float expGo = expf(params.gapOpen / params.temperature);
    const float expGe = expf(params.gapExtend / params.temperature);
    for (int i = 0; i < blockLength + vecSize && i < MAX_BLOCK_V0 + MAX_VEC_V0; ++i) {
        vj[i] = expf(((blockLength - 1) * params.gapExtend + params.gapOpen - i * params.gapExtend) / params.temperature);
        wj[i] = expf(((blockLength - 1) * params.gapExtend - i * params.gapExtend) / params.temperature);
        expGeArr[i] = expf((i * params.gapExtend + params.gapExtend) / params.temperature);
    }

    const int blocks = (colLen / blockLength) + ((colLen % blockLength) != 0);
    float maxZm = -FLT_MAX;

    for (int i = 0; i < rowLen; ++i) {
        zInit0[i] = static_cast<float>(FLT_MIN_EXP);
        zInit1[i] = static_cast<float>(FLT_MIN_EXP);
        zInit2[i] = static_cast<float>(FLT_MIN_EXP);
    }

    // Forward pass. This is a scalarized mirror of FwBwAligner::forward<false>().
    for (int b = 0; b < blocks; ++b) {
        const int start = b * blockLength;
        const int end = (b + 1) * blockLength;
        const int memcpyCols = min(end, colLen) - start;
        const int cols = (memcpyCols != blockLength) ? ceilTo(memcpyCols, vecSize) : blockLength;

        for (int j = 0; j <= blockLength + vecSize; ++j) {
            zmBlockPrev[j] = 0.0f;
            zmBlockCurr[j] = 0.0f;
            zeBlock[j] = 0.0f;
            zfBlock[j] = 0.0f;
        }
        zmFirst[0] = 0.0f;
        zeFirst[0] = 0.0f;
        zfFirst[0] = 0.0f;
        for (int i = 0; i < rowLen; ++i) {
            zmFirst[i + 1] = zInit0[i];
            zeFirst[i + 1] = zInit1[i];
            zfFirst[i + 1] = zInit2[i];
        }

        zmBlockPrev[0] = 0.0f;
        zfBlock[0] = 0.0f;
        zeBlock[0] = 0.0f;
        zmBlockCurr[0] = expf(zmFirst[1]);
        float zeI0 = expf(zeFirst[1]);
        float currentMax = 0.0f;
        float logZmMax = 0.0f;

        for (int i = 1; i <= rowLen; ++i) {
            const float expMax = expf(-currentMax);
            float zmMaxRowBlock = -FLT_MAX;

            for (int j = 1; j <= cols; j += vecSize) {
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    const float score = scoreAt(scores, pair, i - 1, start + idx - 1);
                    float value = (zmBlockPrev[idx - 1] + zeBlock[idx - 1] + zfBlock[idx - 1] + expMax) * expf(score);
                    zmBlockCurr[idx] = value;
                    if (value > zmMaxRowBlock) {
                        zmMaxRowBlock = value;
                    }
                }
            }
            if (!(zmMaxRowBlock > 0.0f) || !finiteFloat(zmMaxRowBlock)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }

            for (int j = 1; j <= cols; j += vecSize) {
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    zfBlock[idx] = (zmBlockPrev[idx] * expGo + zfBlock[idx] * expGe) / zmMaxRowBlock;
                }
            }

            float lastPrefix = 0.0f;
            for (int j = 0; j < cols; j += vecSize) {
                float prefix = lastPrefix;
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    prefix += zmBlockCurr[idx] * vj[idx];
                    zeBlock[idx + 1] = (prefix / wj[idx] + zeI0 * expGeArr[idx]) / zmMaxRowBlock;
                }
                lastPrefix = prefix;
            }

            logZmMax = logf(zmMaxRowBlock);
            currentMax += logZmMax;
            for (int j = 1; j <= cols; j += vecSize) {
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    zmBlockCurr[idx] /= zmMaxRowBlock;
                    const float logZm = logf(zmBlockCurr[idx]) + currentMax;
                    if (logZm > maxZm) {
                        maxZm = logZm;
                    }
                    const int col = start + idx - 1;
                    if (col < colLen) {
                        workAt(probs, pair, i - 1, col) = logZm;
                    }
                }
            }

            zInit0[i - 1] = logf(zmBlockCurr[memcpyCols]) + currentMax;
            zInit1[i - 1] = logf(zeBlock[memcpyCols]) + currentMax;
            zInit2[i - 1] = logf(zfBlock[memcpyCols]) + currentMax;

            for (int j = 0; j <= blockLength + vecSize; ++j) {
                const float tmp = zmBlockPrev[j];
                zmBlockPrev[j] = zmBlockCurr[j];
                zmBlockCurr[j] = tmp;
            }

            if (i < rowLen) {
                zmFirst[i + 1] -= currentMax;
                zeFirst[i + 1] -= currentMax;
                zmBlockCurr[0] = expf(zmFirst[i + 1]);
                zeI0 = expf(zeFirst[i + 1]);
                zmBlockPrev[0] = expf(zmFirst[i] - logZmMax);
                zeBlock[0] = expf(zeFirst[i] - logZmMax);
                zfBlock[0] = expf(zfFirst[i] - currentMax);
            } else {
                zmBlockPrev[0] = expf(zmFirst[i] - logZmMax);
                zeBlock[0] = expf(zeFirst[i] - logZmMax);
                zfBlock[0] = expf(zfFirst[i] - currentMax);
            }
        }
    }

    float sumExp = 0.0f;
    for (int i = 0; i < rowLen; ++i) {
        for (int j = 0; j < colLen; ++j) {
            sumExp += expf(workAt(probs, pair, i, j) - maxZm);
        }
    }
    if (!(sumExp > 0.0f) || !finiteFloat(sumExp) || !finiteFloat(maxZm)) {
        setFailure(result, pair, FwbwGpuStatus::NumericError);
        return;
    }

    // Backward pass. It accumulates forward+backward log mass into probs.
    for (int i = 0; i < rowLen; ++i) {
        zInit0[i] = static_cast<float>(FLT_MIN_EXP);
        zInit1[i] = static_cast<float>(FLT_MIN_EXP);
        zInit2[i] = static_cast<float>(FLT_MIN_EXP);
    }

    for (int b = 0; b < blocks; ++b) {
        const int start = b * blockLength;
        const int end = (b + 1) * blockLength;
        const int memcpyCols = min(end, colLen) - start;
        const int cols = (memcpyCols != blockLength) ? ceilTo(memcpyCols, vecSize) : blockLength;

        for (int j = 0; j <= blockLength + vecSize; ++j) {
            zmBlockPrev[j] = 0.0f;
            zmBlockCurr[j] = 0.0f;
            zeBlock[j] = 0.0f;
            zfBlock[j] = 0.0f;
        }
        zmFirst[0] = 0.0f;
        zeFirst[0] = 0.0f;
        zfFirst[0] = 0.0f;
        for (int i = 0; i < rowLen; ++i) {
            zmFirst[i + 1] = zInit0[i];
            zeFirst[i + 1] = zInit1[i];
            zfFirst[i + 1] = zInit2[i];
        }

        zmBlockPrev[0] = 0.0f;
        zfBlock[0] = 0.0f;
        zeBlock[0] = 0.0f;
        zmBlockCurr[0] = expf(zmFirst[1]);
        float zeI0 = expf(zeFirst[1]);
        float currentMax = 0.0f;
        float logZmMax = 0.0f;

        for (int i = 1; i <= rowLen; ++i) {
            const float expMax = expf(-currentMax);
            float zmMaxRowBlock = -FLT_MAX;
            const int reverseRow = rowLen - i;

            for (int j = 1; j <= cols; j += vecSize) {
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    const int reverseCol = colLen - start - idx;
                    const float score = scoreAt(scores, pair, reverseRow, reverseCol);
                    float value = (zmBlockPrev[idx - 1] + zeBlock[idx - 1] + zfBlock[idx - 1] + expMax) * expf(score);
                    zmBlockCurr[idx] = value;
                    if (value > zmMaxRowBlock) {
                        zmMaxRowBlock = value;
                    }
                }
            }
            if (!(zmMaxRowBlock > 0.0f) || !finiteFloat(zmMaxRowBlock)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }

            for (int j = 1; j <= cols; j += vecSize) {
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    zfBlock[idx] = (zmBlockPrev[idx] * expGo + zfBlock[idx] * expGe) / zmMaxRowBlock;
                }
            }

            float lastPrefix = 0.0f;
            for (int j = 0; j < cols; j += vecSize) {
                float prefix = lastPrefix;
                for (int lane = 0; lane < vecSize; ++lane) {
                    const int idx = j + lane;
                    prefix += zmBlockCurr[idx] * vj[idx];
                    zeBlock[idx + 1] = (prefix / wj[idx] + zeI0 * expGeArr[idx]) / zmMaxRowBlock;
                }
                lastPrefix = prefix;
            }

            logZmMax = logf(zmMaxRowBlock);
            currentMax += logZmMax;
            for (int r = 1; r <= memcpyCols; ++r) {
                zmBlockCurr[r] /= zmMaxRowBlock;
                const float logZm = logf(zmBlockCurr[r]) + currentMax;
                const int originalCol = colLen - start - r;
                if (originalCol >= 0 && originalCol < colLen) {
                    workAt(probs, pair, reverseRow, originalCol) += logZm;
                }
            }
            for (int r = memcpyCols + 1; r <= cols; ++r) {
                zmBlockCurr[r] /= zmMaxRowBlock;
            }

            zInit0[i - 1] = logf(zmBlockCurr[memcpyCols]) + currentMax;
            zInit1[i - 1] = logf(zeBlock[memcpyCols]) + currentMax;
            zInit2[i - 1] = logf(zfBlock[memcpyCols]) + currentMax;

            for (int j = 0; j <= blockLength + vecSize; ++j) {
                const float tmp = zmBlockPrev[j];
                zmBlockPrev[j] = zmBlockCurr[j];
                zmBlockCurr[j] = tmp;
            }

            if (i < rowLen) {
                zmFirst[i + 1] -= currentMax;
                zeFirst[i + 1] -= currentMax;
                zmBlockCurr[0] = expf(zmFirst[i + 1]);
                zeI0 = expf(zeFirst[i + 1]);
                zmBlockPrev[0] = expf(zmFirst[i] - logZmMax);
                zeBlock[0] = expf(zeFirst[i] - logZmMax);
                zfBlock[0] = expf(zfFirst[i] - currentMax);
            } else {
                zmBlockPrev[0] = expf(zmFirst[i] - logZmMax);
                zeBlock[0] = expf(zeFirst[i] - logZmMax);
                zfBlock[0] = expf(zfFirst[i] - currentMax);
            }
        }
    }

    const float logSumExpZm = maxZm + logf(sumExp);
    float maxP = 0.0f;
    for (int i = 0; i < rowLen; ++i) {
        for (int j = 0; j < colLen; ++j) {
            const float p = expf(workAt(probs, pair, i, j) - scoreAt(scores, pair, i, j) - logSumExpZm);
            if (!finiteFloat(p)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }
            workAt(probs, pair, i, j) = p;
            if (p > maxP) {
                maxP = p;
            }
        }
    }

    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = maxP;
    result.maxZm = maxZm;
    result.sumExp = sumExp;
}

__global__ void fwbwGpuBaselineSerialKernel(
    FwbwGpuParams params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scores,
    float* probs,
    FwbwGpuResult* results
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPairs) {
        return;
    }
    runOnePairSerial(params, pairs[idx], scores, probs, results[idx]);
}

} // namespace

FwbwGpuStatus launchFwbwGpuBaselineKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair* d_pairs,
    int numPairs,
    const float* d_scaledScore,
    float* d_outputProb,
    FwbwGpuResult* d_results
) {
    if (numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    const int threads = 32;
    const int blocks = (numPairs + threads - 1) / threads;
    fwbwGpuBaselineSerialKernel<<<blocks, threads>>>(params, d_pairs, numPairs, d_scaledScore, d_outputProb, d_results);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return FwbwGpuStatus::KernelLaunchFailed;
    }
    const char* debugSync = std::getenv("FWBW_GPU_DEBUG_SYNC");
    if (debugSync != nullptr && debugSync[0] != '\0' && debugSync[0] != '0') {
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            return FwbwGpuStatus::KernelLaunchFailed;
        }
    }
    return FwbwGpuStatus::Ok;
}
