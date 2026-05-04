#include "FwbwGpuKernels.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static const int MAX_ROWS_V0 = 320;
static const int MAX_COLS_V0 = 320;
static const int MAX_BLOCK_V0 = 32;
static const int MAX_VEC_V0 = 16;
static const uint8_t MAC_STOP = 0;
static const uint8_t MAC_M = 1;
static const uint8_t MAC_I = 2;
static const uint8_t MAC_D = 3;
static const int MAC_MODE_LOCAL = 1;
static const int MAC_MODE_SEMIGLOBAL = 2;
static const int MAC_MODE_GLOBAL = 3;
static const int TRACE_2BIT_THREADS = 128;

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

__device__ float macPosteriorAt(const float* posterior, const FwbwGpuMacInput& input, int row, int col) {
    const uint64_t stride = input.stride == 0 ? static_cast<uint64_t>(input.cols) : input.stride;
    return posterior[static_cast<uint64_t>(row) * stride + static_cast<uint64_t>(col)];
}

__device__ bool structureCoordPresent(const FwbwGpuStructureDb& db, uint64_t offset) {
    if ((db.flags & FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK) == 0 || db.coordMask == nullptr) {
        return true;
    }
    return db.coordMask[offset] != 0;
}

__device__ FwbwGpuStructureCaRead structureCaAtGlobalOffset(
    const FwbwGpuStructureDb& db,
    uint64_t offset
) {
    FwbwGpuStructureCaRead out;
    out.ca.x = 0.0f;
    out.ca.y = 0.0f;
    out.ca.z = 0.0f;
    out.ca.w = 0.0f;
    out.globalOffset = offset;
    out.valid = 0;

    if (db.coordLayout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4)) {
        out.ca = db.caAos[offset];
    } else {
        out.ca.x = db.caX[offset];
        out.ca.y = db.caY[offset];
        out.ca.z = db.caZ[offset];
    }
    const bool finite = finiteFloat(out.ca.x) && finiteFloat(out.ca.y) && finiteFloat(out.ca.z);
    out.valid = (finite && structureCoordPresent(db, offset)) ? 1 : 0;
    return out;
}

__device__ float structureCaScore(
    const FwbwGpuStructureCaRead& target,
    const FwbwGpuStructureCaRead& query,
    const FwbwGpuStructureScoreParams& params
) {
    if (target.valid == 0 || query.valid == 0) {
        return params.missingScore;
    }
    const float dx = target.ca.x - query.ca.x;
    const float dy = target.ca.y - query.ca.y;
    const float dz = target.ca.z - query.ca.z;
    const float dist2 = dx * dx + dy * dy + dz * dz;
    return params.bias - params.distanceScale * dist2;
}

struct DenseScoreSource {
    const float* scores;

    __device__ float at(const FwbwGpuPair& pair, int row, int col) const {
        return scoreAt(scores, pair, row, col);
    }
};

__device__ bool diagonalBandEnabled(const FwbwGpuDiagonalBand& band) {
    return band.mode == static_cast<int32_t>(FwbwGpuDiagonalBandMode::Single);
}

__device__ bool diagonalBandContains(
    const FwbwGpuDiagonalBand& band,
    int row,
    int col
) {
    const int64_t diag = static_cast<int64_t>(col) - static_cast<int64_t>(row);
    const int64_t delta = diag - static_cast<int64_t>(band.diagonalOffset);
    const int64_t absDelta = delta < 0 ? -delta : delta;
    return absDelta <= static_cast<int64_t>(band.radius);
}

struct BandedDenseScoreSource {
    const float* scores;
    FwbwGpuDiagonalBand band;

    __device__ float at(const FwbwGpuPair& pair, int row, int col) const {
        if (row < 0 || row >= pair.rowLen || col < 0 || col >= pair.colLen) {
            return static_cast<float>(FLT_MIN_EXP);
        }
        if (diagonalBandEnabled(band) && !diagonalBandContains(band, row, col)) {
            return band.outsideScore;
        }
        return scores[pair.scoreOffset + static_cast<uint64_t>(row) * pair.colLen + col];
    }
};

struct StructureOnTheFlyScoreSource {
    FwbwGpuStructureDb targetDb;
    FwbwGpuStructureDb queryDb;
    uint64_t targetResidueOffset;
    uint64_t queryResidueOffset;
    FwbwGpuStructureScoreParams scoreParams;
    float inverseTemperature;

    __device__ float at(const FwbwGpuPair& pair, int row, int col) const {
        if (row < 0 || row >= pair.rowLen || col < 0 || col >= pair.colLen) {
            return static_cast<float>(FLT_MIN_EXP);
        }
        const FwbwGpuStructureCaRead targetCa = structureCaAtGlobalOffset(
            targetDb,
            targetResidueOffset + static_cast<uint64_t>(row)
        );
        const FwbwGpuStructureCaRead queryCa = structureCaAtGlobalOffset(
            queryDb,
            queryResidueOffset + static_cast<uint64_t>(col)
        );
        return structureCaScore(targetCa, queryCa, scoreParams) * inverseTemperature;
    }
};

__device__ uint8_t bestMacStateGpu(float& out, float stopTerm, float matchTerm, float insertTerm, float deleteTerm) {
    uint8_t state;
    if (stopTerm > matchTerm) {
        out = stopTerm;
        state = MAC_STOP;
    } else {
        out = matchTerm;
        state = MAC_M;
    }
    if (insertTerm > out) {
        out = insertTerm;
        state = MAC_I;
    }
    if (deleteTerm > out) {
        out = deleteTerm;
        state = MAC_D;
    }
    return state;
}

__device__ void setFailure(FwbwGpuResult& result, const FwbwGpuPair& pair, FwbwGpuStatus status) {
    result.pairId = pair.pairId;
    result.status = static_cast<int32_t>(status);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;
}

template <typename ScoreSource>
__device__ void runOnePairSerial(
    const FwbwGpuParams params,
    const FwbwGpuPair pair,
    ScoreSource source,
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
                    const float score = source.at(pair, i - 1, start + idx - 1);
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
                    const float score = source.at(pair, reverseRow, reverseCol);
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
            const float p = expf(workAt(probs, pair, i, j) - source.at(pair, i, j) - logSumExpZm);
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

__device__ void runOnePairSerial(
    const FwbwGpuParams params,
    const FwbwGpuPair pair,
    const float* scores,
    float* probs,
    FwbwGpuResult& result
) {
    DenseScoreSource source;
    source.scores = scores;
    runOnePairSerial(params, pair, source, probs, result);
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

__global__ void fwbwGpuMacPrototypeKernel(
    FwbwGpuMacInput input,
    const float* posterior,
    float* prev,
    float* curr,
    uint8_t* trace,
    FwbwGpuMacResult* result
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    result->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result->posteriorMax = 0.0f;
    result->score = -FLT_MAX;
    result->qStart = 0;
    result->qEnd = -1;
    result->tStart = 0;
    result->tEnd = -1;

    const int rows = input.rows;
    const int cols = input.cols;
    const int mode = input.mode;
    const uint64_t stride = input.stride == 0 ? static_cast<uint64_t>(input.cols) : input.stride;
    const uint64_t traceStride = static_cast<uint64_t>(cols) + 1ULL;

    if (rows <= 0 || cols <= 0 ||
        rows > FWBW_GPU_MAC_PROTOTYPE_MAX_ROWS ||
        cols > FWBW_GPU_MAC_PROTOTYPE_MAX_COLS ||
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) > FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS ||
        stride < static_cast<uint64_t>(cols) || !finiteFloat(input.mact)) {
        result->status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return;
    }
    if (mode != MAC_MODE_LOCAL && mode != MAC_MODE_SEMIGLOBAL && mode != MAC_MODE_GLOBAL) {
        result->status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
        return;
    }

    for (int j = 0; j <= cols; ++j) {
        prev[j] = 0.0f;
        curr[j] = 0.0f;
    }
    for (uint64_t k = 0; k <= static_cast<uint64_t>(rows) * traceStride + static_cast<uint64_t>(cols); ++k) {
        trace[k] = MAC_STOP;
    }

    float posteriorMax = 0.0f;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const float p = macPosteriorAt(posterior, input, i, j);
            if (!finiteFloat(p)) {
                result->status = static_cast<int32_t>(FwbwGpuStatus::NumericError);
                return;
            }
            if (p > posteriorMax) {
                posteriorMax = p;
            }
        }
    }

    if (mode == MAC_MODE_GLOBAL) {
        for (int j = 0; j <= cols; ++j) {
            prev[j] = -FLT_MAX;
        }
        prev[0] = 0.0f;
        curr[0] = -FLT_MAX;
    }

    int maxI = 0;
    int maxJ = 0;
    float score = -FLT_MAX;

    for (int i = 1; i <= rows; ++i) {
        curr[0] = mode == MAC_MODE_GLOBAL ? -FLT_MAX : 0.0f;
        for (int j = 1; j <= cols; ++j) {
            const float p = macPosteriorAt(posterior, input, i - 1, j - 1);
            const float stopTerm = p - input.mact;
            const float matchTerm = prev[j - 1] + p - input.mact;
            const float deleteTerm = prev[j] - 0.5f * input.mact;
            const float insertTerm = curr[j - 1] - 0.5f * input.mact;
            const uint8_t state = bestMacStateGpu(curr[j], stopTerm, matchTerm, insertTerm, deleteTerm);
            trace[static_cast<uint64_t>(i) * traceStride + static_cast<uint64_t>(j)] = state;

            if (mode == MAC_MODE_LOCAL) {
                if (curr[j] > score) {
                    maxI = i;
                    maxJ = j;
                    score = curr[j];
                }
            } else if (mode == MAC_MODE_SEMIGLOBAL) {
                if ((i == rows || j == cols) && curr[j] > score) {
                    maxI = i;
                    maxJ = j;
                    score = curr[j];
                }
            }
        }
        for (int j = 0; j <= cols; ++j) {
            const float tmp = prev[j];
            prev[j] = curr[j];
            curr[j] = tmp;
        }
    }

    if (mode == MAC_MODE_GLOBAL) {
        maxI = rows;
        maxJ = cols;
        score = prev[cols];
    }

    result->posteriorMax = posteriorMax;
    result->score = score;
    result->qEnd = maxJ - 1;
    result->tEnd = maxI - 1;
    result->qStart = maxJ;
    result->tStart = maxI;

    bool exitLoop = false;
    while (maxI > 0 && maxJ > 0 && !exitLoop) {
        const uint8_t state = trace[static_cast<uint64_t>(maxI) * traceStride + static_cast<uint64_t>(maxJ)];
        switch (state) {
            case MAC_M:
                --maxI;
                --maxJ;
                result->qStart = maxJ;
                result->tStart = maxI;
                break;
            case MAC_I:
                --maxJ;
                break;
            case MAC_D:
                --maxI;
                break;
            default:
                exitLoop = true;
                break;
        }
    }
}

__global__ void fwbwGpuMacTrace2BitPackKernel(
    const uint8_t* denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* packedTrace,
    unsigned long long* invalidCodeCount,
    unsigned long long* firstInvalidCodeIndex
) {
    const uint64_t packedBytes =
        (cellCount + static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) - 1ULL) /
        static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE);
    const uint64_t byteIndex = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                               static_cast<uint64_t>(threadIdx.x);
    if (byteIndex >= packedBytes) {
        return;
    }

    uint8_t packed = 0;
    for (uint32_t lane = 0; lane < FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE; ++lane) {
        const uint64_t cell = byteIndex * static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) +
                              static_cast<uint64_t>(lane);
        uint8_t code = FWBW_GPU_MAC_TRACE_CODE_STOP;
        if (cell < cellCount) {
            code = denseTraceRowMajor[cell];
            if (code > FWBW_GPU_MAC_TRACE_CODE_D) {
                atomicAdd(invalidCodeCount, 1ULL);
                atomicMin(firstInvalidCodeIndex, static_cast<unsigned long long>(cell));
                code = FWBW_GPU_MAC_TRACE_CODE_STOP;
            }
        }
        packed = static_cast<uint8_t>(packed | static_cast<uint8_t>((code & 0x03U) << (lane * FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL)));
    }
    packedTrace[byteIndex] = packed;
}

__global__ void fwbwGpuMacTrace2BitUnpackKernel(
    const uint8_t* packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* denseTraceRowMajor,
    unsigned long long* nonZeroPaddingBitCount
) {
    const uint64_t cell = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                          static_cast<uint64_t>(threadIdx.x);
    const uint64_t requiredBytes =
        (cellCount + static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) - 1ULL) /
        static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE);

    if (cell == 0ULL) {
        const uint64_t remainder = cellCount % static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE);
        if (remainder != 0ULL && requiredBytes <= packedByteCount) {
            const uint8_t last = packedTrace[requiredBytes - 1ULL];
            unsigned long long badPaddingCells = 0ULL;
            for (uint32_t lane = static_cast<uint32_t>(remainder); lane < FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE; ++lane) {
                const uint8_t code = static_cast<uint8_t>((last >> (lane * FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL)) & 0x03U);
                if (code != FWBW_GPU_MAC_TRACE_CODE_STOP) {
                    ++badPaddingCells;
                }
            }
            if (badPaddingCells != 0ULL) {
                atomicAdd(nonZeroPaddingBitCount, badPaddingCells);
            }
        }
    }

    if (cell >= cellCount) {
        return;
    }
    const uint64_t byteIndex = cell / static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE);
    const uint32_t lane = static_cast<uint32_t>(cell % static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE));
    denseTraceRowMajor[cell] = static_cast<uint8_t>(
        (packedTrace[byteIndex] >> (lane * FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL)) & 0x03U
    );
}

__global__ void fwbwGpuStructureScoreMatrixKernel(
    FwbwGpuStructureDb targetDb,
    FwbwGpuStructureDb queryDb,
    uint64_t targetResidueOffset,
    uint64_t queryResidueOffset,
    uint32_t targetLength,
    uint32_t queryLength,
    FwbwGpuStructureScoreParams params,
    float* outputScoreRowMajor,
    uint64_t outputStride
) {
    const uint32_t col = static_cast<uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= targetLength || col >= queryLength) {
        return;
    }

    const FwbwGpuStructureCaRead targetCa = structureCaAtGlobalOffset(
        targetDb,
        targetResidueOffset + static_cast<uint64_t>(row)
    );
    const FwbwGpuStructureCaRead queryCa = structureCaAtGlobalOffset(
        queryDb,
        queryResidueOffset + static_cast<uint64_t>(col)
    );
    outputScoreRowMajor[static_cast<uint64_t>(row) * outputStride + static_cast<uint64_t>(col)] =
        structureCaScore(targetCa, queryCa, params);
}

__global__ void fwbwGpuStructureOnTheFlyPrototypeKernel(
    FwbwGpuParams params,
    FwbwGpuStructureDb targetDb,
    FwbwGpuStructureDb queryDb,
    uint64_t targetResidueOffset,
    uint64_t queryResidueOffset,
    uint32_t targetLength,
    uint32_t queryLength,
    FwbwGpuStructureScoreParams scoreParams,
    float* outputProbRowMajor,
    FwbwGpuResult* result
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    FwbwGpuPair pair;
    pair.pairId = 0;
    pair.rowLen = static_cast<int32_t>(targetLength);
    pair.colLen = static_cast<int32_t>(queryLength);
    pair.scoreOffset = 0;
    pair.probOffset = 0;

    StructureOnTheFlyScoreSource source;
    source.targetDb = targetDb;
    source.queryDb = queryDb;
    source.targetResidueOffset = targetResidueOffset;
    source.queryResidueOffset = queryResidueOffset;
    source.scoreParams = scoreParams;
    source.inverseTemperature = 1.0f / params.temperature;

    runOnePairSerial(params, pair, source, outputProbRowMajor, *result);
}

__global__ void fwbwGpuBandedPrototypeKernel(
    FwbwGpuParams params,
    FwbwGpuPair pair,
    const float* scores,
    FwbwGpuDiagonalBand band,
    float* outputProbRowMajor,
    FwbwGpuResult* result
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    BandedDenseScoreSource source;
    source.scores = scores;
    source.band = band;
    runOnePairSerial(params, pair, source, outputProbRowMajor, *result);
}

__device__ double logZeroGpu() {
    return -INFINITY;
}

__device__ double logAddGpu(double a, double b) {
    if (isinf(a) && a < 0.0) {
        return b;
    }
    if (isinf(b) && b < 0.0) {
        return a;
    }
    const double hi = a > b ? a : b;
    const double lo = a > b ? b : a;
    return hi + log1p(exp(lo - hi));
}

__device__ double logAdd4Gpu(double a, double b, double c, double d) {
    return logAddGpu(logAddGpu(a, b), logAddGpu(c, d));
}

__device__ FwbwGpuDiagonalBandRowRange diagonalBandRowRangeUncheckedGpu(
    int rows,
    int cols,
    const FwbwGpuDiagonalBand& band,
    int row
) {
    FwbwGpuDiagonalBandRowRange range;
    range.colBegin = 0;
    range.colEnd = 0;
    const int64_t center = static_cast<int64_t>(row) + static_cast<int64_t>(band.diagonalOffset);
    const int64_t begin64 = center - static_cast<int64_t>(band.radius);
    const int64_t end64 = center + static_cast<int64_t>(band.radius) + 1LL;
    const int64_t cols64 = static_cast<int64_t>(cols);
    int64_t clampedBegin = begin64 < 0 ? 0 : begin64;
    clampedBegin = clampedBegin > cols64 ? cols64 : clampedBegin;
    int64_t clampedEnd = end64 < 0 ? 0 : end64;
    clampedEnd = clampedEnd > cols64 ? cols64 : clampedEnd;
    range.colBegin = static_cast<int32_t>(clampedBegin);
    range.colEnd = static_cast<int32_t>(clampedEnd <= clampedBegin ? clampedBegin : clampedEnd);
    return range;
}

__device__ void runOnePairSkippedBandSerial(
    const FwbwGpuParams params,
    const FwbwGpuPair pair,
    const float* scores,
    const FwbwGpuDiagonalBand band,
    float* probs,
    FwbwGpuResult& result
) {
    result.pairId = pair.pairId;
    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;

    const int rows = pair.rowLen;
    const int cols = pair.colLen;
    if (rows <= 0 || cols <= 0 || rows > MAX_ROWS_V0 || cols > MAX_COLS_V0 ||
        band.mode != static_cast<int32_t>(FwbwGpuDiagonalBandMode::Single)) {
        setFailure(result, pair, FwbwGpuStatus::UnsupportedMode);
        return;
    }

    const double logZero = logZeroGpu();
    const double gapOpen = static_cast<double>(params.gapOpen) / static_cast<double>(params.temperature);
    const double gapExtend = static_cast<double>(params.gapExtend) / static_cast<double>(params.temperature);
    double prevMStorage[MAX_COLS_V0];
    double prevEStorage[MAX_COLS_V0];
    double prevFStorage[MAX_COLS_V0];
    double currMStorage[MAX_COLS_V0];
    double currEStorage[MAX_COLS_V0];
    double currFStorage[MAX_COLS_V0];
    double* prevM = prevMStorage;
    double* prevE = prevEStorage;
    double* prevF = prevFStorage;
    double* currM = currMStorage;
    double* currE = currEStorage;
    double* currF = currFStorage;
    for (int col = 0; col < cols; ++col) {
        prevM[col] = logZero;
        prevE[col] = logZero;
        prevF[col] = logZero;
        currM[col] = logZero;
        currE[col] = logZero;
        currF[col] = logZero;
    }

    int prevBegin = 0;
    int prevEnd = 0;
    double maxZm = logZero;
    double logZ = logZero;
    for (int row = 0; row < rows; ++row) {
        const FwbwGpuDiagonalBandRowRange range = diagonalBandRowRangeUncheckedGpu(rows, cols, band, row);
        for (int col = range.colBegin; col < range.colEnd; ++col) {
            const float score = scoreAt(scores, pair, row, col);
            if (!finiteFloat(score)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }
            const bool hasDiag = col > 0 && (col - 1) >= prevBegin && (col - 1) < prevEnd;
            const bool hasUp = col >= prevBegin && col < prevEnd;
            const bool hasLeft = col > range.colBegin;
            const double lm = logAdd4Gpu(
                0.0,
                hasDiag ? prevM[col - 1] : logZero,
                hasDiag ? prevE[col - 1] : logZero,
                hasDiag ? prevF[col - 1] : logZero
            ) + static_cast<double>(score);
            currM[col] = lm;
            currF[col] = hasUp ? logAddGpu(prevM[col] + gapOpen, prevF[col] + gapExtend) : logZero;
            currE[col] = hasLeft ? logAddGpu(currM[col - 1] + gapOpen, currE[col - 1] + gapExtend) : logZero;
            workAt(probs, pair, row, col) = static_cast<float>(lm);
            maxZm = lm > maxZm ? lm : maxZm;
            logZ = logAddGpu(logZ, lm);
        }
        double* tmp = prevM;
        prevM = currM;
        currM = tmp;
        tmp = prevE;
        prevE = currE;
        currE = tmp;
        tmp = prevF;
        prevF = currF;
        currF = tmp;
        prevBegin = range.colBegin;
        prevEnd = range.colEnd;
    }
    if (!isfinite(maxZm) || !isfinite(logZ)) {
        setFailure(result, pair, FwbwGpuStatus::NumericError);
        return;
    }

    for (int col = 0; col < cols; ++col) {
        prevM[col] = logZero;
        prevE[col] = logZero;
        prevF[col] = logZero;
        currM[col] = logZero;
        currE[col] = logZero;
        currF[col] = logZero;
    }
    prevBegin = 0;
    prevEnd = 0;
    double maxP = 0.0;
    for (int reverseRow = 0; reverseRow < rows; ++reverseRow) {
        const int row = rows - 1 - reverseRow;
        const FwbwGpuDiagonalBandRowRange originalRange = diagonalBandRowRangeUncheckedGpu(rows, cols, band, row);
        const int rangeBegin = cols - originalRange.colEnd;
        const int rangeEnd = cols - originalRange.colBegin;
        for (int reverseCol = rangeBegin; reverseCol < rangeEnd; ++reverseCol) {
            const int col = cols - 1 - reverseCol;
            const float score = scoreAt(scores, pair, row, col);
            const bool hasDiag = reverseCol > 0 && (reverseCol - 1) >= prevBegin && (reverseCol - 1) < prevEnd;
            const bool hasUp = reverseCol >= prevBegin && reverseCol < prevEnd;
            const bool hasLeft = reverseCol > rangeBegin;
            const double lm = logAdd4Gpu(
                0.0,
                hasDiag ? prevM[reverseCol - 1] : logZero,
                hasDiag ? prevE[reverseCol - 1] : logZero,
                hasDiag ? prevF[reverseCol - 1] : logZero
            ) + static_cast<double>(score);
            currM[reverseCol] = lm;
            currF[reverseCol] = hasUp ? logAddGpu(prevM[reverseCol] + gapOpen, prevF[reverseCol] + gapExtend) : logZero;
            currE[reverseCol] = hasLeft ? logAddGpu(currM[reverseCol - 1] + gapOpen, currE[reverseCol - 1] + gapExtend) : logZero;
            const double logForward = static_cast<double>(workAt(probs, pair, row, col));
            const double p = exp(logForward + lm - static_cast<double>(score) - logZ);
            if (!isfinite(p)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }
            workAt(probs, pair, row, col) = static_cast<float>(p);
            maxP = p > maxP ? p : maxP;
        }
        double* tmp = prevM;
        prevM = currM;
        currM = tmp;
        tmp = prevE;
        prevE = currE;
        currE = tmp;
        tmp = prevF;
        prevF = currF;
        currF = tmp;
        prevBegin = rangeBegin;
        prevEnd = rangeEnd;
    }

    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = static_cast<float>(maxP);
    result.maxZm = static_cast<float>(maxZm);
    result.sumExp = static_cast<float>(exp(logZ - maxZm));
}

__global__ void fwbwGpuBandedSkippedPrototypeKernel(
    FwbwGpuParams params,
    FwbwGpuPair pair,
    const float* scores,
    FwbwGpuDiagonalBand band,
    float* outputProbRowMajor,
    FwbwGpuResult* result
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    runOnePairSkippedBandSerial(params, pair, scores, band, outputProbRowMajor, *result);
}

__device__ bool anchorRangesContainGpu(
    const FwbwGpuAnchorMultiBandRange* ranges,
    int rangeCount,
    int row,
    int col
) {
    for (int i = 0; i < rangeCount; ++i) {
        const FwbwGpuAnchorMultiBandRange range = ranges[i];
        if (range.row > row) {
            return false;
        }
        if (range.row == row && col >= range.colBegin && col < range.colEnd) {
            return true;
        }
    }
    return false;
}

__device__ void runOnePairAnchorMultiBandSerial(
    const FwbwGpuParams params,
    const FwbwGpuPair pair,
    const float* scores,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int rangeCount,
    float* probs,
    FwbwGpuResult& result
) {
    result.pairId = pair.pairId;
    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;

    const int rows = pair.rowLen;
    const int cols = pair.colLen;
    if (rows <= 0 || cols <= 0 || rows > MAX_ROWS_V0 || cols > MAX_COLS_V0 ||
        ranges == nullptr || rangeCount <= 0 || rangeCount > FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES) {
        setFailure(result, pair, FwbwGpuStatus::UnsupportedMode);
        return;
    }

    const double logZero = logZeroGpu();
    const double gapOpen = static_cast<double>(params.gapOpen) / static_cast<double>(params.temperature);
    const double gapExtend = static_cast<double>(params.gapExtend) / static_cast<double>(params.temperature);
    double prevMStorage[MAX_COLS_V0];
    double prevEStorage[MAX_COLS_V0];
    double prevFStorage[MAX_COLS_V0];
    double currMStorage[MAX_COLS_V0];
    double currEStorage[MAX_COLS_V0];
    double currFStorage[MAX_COLS_V0];
    double* prevM = prevMStorage;
    double* prevE = prevEStorage;
    double* prevF = prevFStorage;
    double* currM = currMStorage;
    double* currE = currEStorage;
    double* currF = currFStorage;
    for (int col = 0; col < cols; ++col) {
        prevM[col] = logZero;
        prevE[col] = logZero;
        prevF[col] = logZero;
        currM[col] = logZero;
        currE[col] = logZero;
        currF[col] = logZero;
    }

    double maxZm = logZero;
    double logZ = logZero;
    for (int rangeIndex = 0; rangeIndex < rangeCount; ++rangeIndex) {
        const FwbwGpuAnchorMultiBandRange range = ranges[rangeIndex];
        const int row = range.row;
        const bool newRow = rangeIndex == 0 || ranges[rangeIndex - 1].row != row;
        if (newRow && rangeIndex != 0) {
            double* tmp = prevM;
            prevM = currM;
            currM = tmp;
            tmp = prevE;
            prevE = currE;
            currE = tmp;
            tmp = prevF;
            prevF = currF;
            currF = tmp;
        }
        for (int col = range.colBegin; col < range.colEnd; ++col) {
            const float score = scoreAt(scores, pair, row, col);
            if (!finiteFloat(score)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }
            const bool hasDiag = row > 0 && col > 0 && anchorRangesContainGpu(ranges, rangeCount, row - 1, col - 1);
            const bool hasUp = row > 0 && anchorRangesContainGpu(ranges, rangeCount, row - 1, col);
            const bool hasLeft = col > range.colBegin;
            const double lm = logAdd4Gpu(
                0.0,
                hasDiag ? prevM[col - 1] : logZero,
                hasDiag ? prevE[col - 1] : logZero,
                hasDiag ? prevF[col - 1] : logZero
            ) + static_cast<double>(score);
            currM[col] = lm;
            currF[col] = hasUp ? logAddGpu(prevM[col] + gapOpen, prevF[col] + gapExtend) : logZero;
            currE[col] = hasLeft ? logAddGpu(currM[col - 1] + gapOpen, currE[col - 1] + gapExtend) : logZero;
            workAt(probs, pair, row, col) = static_cast<float>(lm);
            maxZm = lm > maxZm ? lm : maxZm;
            logZ = logAddGpu(logZ, lm);
        }
    }
    {
        double* tmp = prevM;
        prevM = currM;
        currM = tmp;
        tmp = prevE;
        prevE = currE;
        currE = tmp;
        tmp = prevF;
        prevF = currF;
        currF = tmp;
    }
    if (!isfinite(maxZm) || !isfinite(logZ)) {
        setFailure(result, pair, FwbwGpuStatus::NumericError);
        return;
    }

    for (int col = 0; col < cols; ++col) {
        prevM[col] = logZero;
        prevE[col] = logZero;
        prevF[col] = logZero;
        currM[col] = logZero;
        currE[col] = logZero;
        currF[col] = logZero;
    }

    double maxP = 0.0;
    int previousOriginalRow = rows;
    for (int rangeIndex = rangeCount - 1; rangeIndex >= 0; --rangeIndex) {
        const FwbwGpuAnchorMultiBandRange range = ranges[rangeIndex];
        const int row = range.row;
        if (rangeIndex != rangeCount - 1 && row != previousOriginalRow) {
            double* tmp = prevM;
            prevM = currM;
            currM = tmp;
            tmp = prevE;
            prevE = currE;
            currE = tmp;
            tmp = prevF;
            prevF = currF;
            currF = tmp;
        }
        previousOriginalRow = row;
        const int rangeBegin = cols - range.colEnd;
        const int rangeEnd = cols - range.colBegin;
        for (int reverseCol = rangeBegin; reverseCol < rangeEnd; ++reverseCol) {
            const int col = cols - 1 - reverseCol;
            const float score = scoreAt(scores, pair, row, col);
            const bool hasDiag = row + 1 < rows && col + 1 < cols && anchorRangesContainGpu(ranges, rangeCount, row + 1, col + 1);
            const bool hasUp = row + 1 < rows && anchorRangesContainGpu(ranges, rangeCount, row + 1, col);
            const bool hasLeft = reverseCol > rangeBegin;
            const double lm = logAdd4Gpu(
                0.0,
                hasDiag ? prevM[reverseCol - 1] : logZero,
                hasDiag ? prevE[reverseCol - 1] : logZero,
                hasDiag ? prevF[reverseCol - 1] : logZero
            ) + static_cast<double>(score);
            currM[reverseCol] = lm;
            currF[reverseCol] = hasUp ? logAddGpu(prevM[reverseCol] + gapOpen, prevF[reverseCol] + gapExtend) : logZero;
            currE[reverseCol] = hasLeft ? logAddGpu(currM[reverseCol - 1] + gapOpen, currE[reverseCol - 1] + gapExtend) : logZero;
            const double logForward = static_cast<double>(workAt(probs, pair, row, col));
            const double p = exp(logForward + lm - static_cast<double>(score) - logZ);
            if (!isfinite(p)) {
                setFailure(result, pair, FwbwGpuStatus::NumericError);
                return;
            }
            workAt(probs, pair, row, col) = static_cast<float>(p);
            maxP = p > maxP ? p : maxP;
        }
    }

    result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    result.maxP = static_cast<float>(maxP);
    result.maxZm = static_cast<float>(maxZm);
    result.sumExp = static_cast<float>(exp(logZ - maxZm));
}

__global__ void fwbwGpuAnchorMultiBandPrototypeKernel(
    FwbwGpuParams params,
    FwbwGpuPair pair,
    const float* scores,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int rangeCount,
    float* outputProbRowMajor,
    FwbwGpuResult* result
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    runOnePairAnchorMultiBandSerial(params, pair, scores, ranges, rangeCount, outputProbRowMajor, *result);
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
    return launchFwbwGpuBaselineKernelOnStream(
        params,
        d_pairs,
        numPairs,
        d_scaledScore,
        d_outputProb,
        d_results,
        0
    );
}

FwbwGpuStatus launchFwbwGpuBaselineKernelOnStream(
    const FwbwGpuParams& params,
    const FwbwGpuPair* d_pairs,
    int numPairs,
    const float* d_scaledScore,
    float* d_outputProb,
    FwbwGpuResult* d_results,
    cudaStream_t stream
) {
    if (numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    const int threads = 32;
    const int blocks = (numPairs + threads - 1) / threads;
    fwbwGpuBaselineSerialKernel<<<blocks, threads, 0, stream>>>(params, d_pairs, numPairs, d_scaledScore, d_outputProb, d_results);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return FwbwGpuStatus::KernelLaunchFailed;
    }
    const char* debugSync = std::getenv("FWBW_GPU_DEBUG_SYNC");
    if (debugSync != nullptr && debugSync[0] != '\0' && debugSync[0] != '0') {
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            return FwbwGpuStatus::KernelLaunchFailed;
        }
    }
    return FwbwGpuStatus::Ok;
}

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
) {
    if (targetLength == 0 || queryLength == 0 || outputStride < queryLength || d_outputScoreRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    const dim3 threads(32, 8);
    const dim3 blocks(
        (queryLength + threads.x - 1U) / threads.x,
        (targetLength + threads.y - 1U) / threads.y
    );
    fwbwGpuStructureScoreMatrixKernel<<<blocks, threads>>>(
        targetDb,
        queryDb,
        targetResidueOffset,
        queryResidueOffset,
        targetLength,
        queryLength,
        params,
        d_outputScoreRowMajor,
        outputStride
    );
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

FwbwGpuStatus launchFwbwGpuMacPrototypeKernel(
    const FwbwGpuMacInput& input,
    const float* d_posterior,
    float* d_prev,
    float* d_curr,
    uint8_t* d_trace,
    FwbwGpuMacResult* d_result
) {
    fwbwGpuMacPrototypeKernel<<<1, 1>>>(input, d_posterior, d_prev, d_curr, d_trace, d_result);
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

FwbwGpuStatus launchFwbwGpuMacTrace2BitPackKernel(
    const uint8_t* d_denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* d_packedTrace,
    unsigned long long* d_invalidCodeCount,
    unsigned long long* d_firstInvalidCodeIndex,
    FwbwGpuMacTrace2BitKernelStats* outputStats
) {
    const uint64_t packedBytes =
        (cellCount + static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) - 1ULL) /
        static_cast<uint64_t>(FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE);
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (d_denseTraceRowMajor == nullptr || d_packedTrace == nullptr ||
        d_invalidCodeCount == nullptr || d_firstInvalidCodeIndex == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    const uint64_t blocks64 = (packedBytes + static_cast<uint64_t>(TRACE_2BIT_THREADS) - 1ULL) /
                              static_cast<uint64_t>(TRACE_2BIT_THREADS);
    if (blocks64 > static_cast<uint64_t>(INT_MAX)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (outputStats != nullptr) {
        outputStats->packThreadsPerBlock = static_cast<uint32_t>(TRACE_2BIT_THREADS);
        outputStats->packBlockCount = blocks64;
    }
    fwbwGpuMacTrace2BitPackKernel<<<static_cast<unsigned int>(blocks64), TRACE_2BIT_THREADS>>>(
        d_denseTraceRowMajor,
        cellCount,
        d_packedTrace,
        d_invalidCodeCount,
        d_firstInvalidCodeIndex
    );
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return FwbwGpuStatus::KernelLaunchFailed;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus launchFwbwGpuMacTrace2BitUnpackKernel(
    const uint8_t* d_packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* d_denseTraceRowMajor,
    unsigned long long* d_nonZeroPaddingBitCount,
    FwbwGpuMacTrace2BitKernelStats* outputStats
) {
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (d_packedTrace == nullptr || d_denseTraceRowMajor == nullptr || d_nonZeroPaddingBitCount == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    const uint64_t blocks64 = (cellCount + static_cast<uint64_t>(TRACE_2BIT_THREADS) - 1ULL) /
                              static_cast<uint64_t>(TRACE_2BIT_THREADS);
    if (blocks64 > static_cast<uint64_t>(INT_MAX)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (outputStats != nullptr) {
        outputStats->unpackThreadsPerBlock = static_cast<uint32_t>(TRACE_2BIT_THREADS);
        outputStats->unpackBlockCount = blocks64;
    }
    fwbwGpuMacTrace2BitUnpackKernel<<<static_cast<unsigned int>(blocks64), TRACE_2BIT_THREADS>>>(
        d_packedTrace,
        packedByteCount,
        cellCount,
        d_denseTraceRowMajor,
        d_nonZeroPaddingBitCount
    );
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return FwbwGpuStatus::KernelLaunchFailed;
    }
    return FwbwGpuStatus::Ok;
}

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
) {
    if (targetLength == 0 || queryLength == 0 || d_outputProbRowMajor == nullptr || d_result == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    fwbwGpuStructureOnTheFlyPrototypeKernel<<<1, 1>>>(
        params,
        targetDb,
        queryDb,
        targetResidueOffset,
        queryResidueOffset,
        targetLength,
        queryLength,
        scoreParams,
        d_outputProbRowMajor,
        d_result
    );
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

FwbwGpuStatus launchFwbwGpuBandedPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuDiagonalBand& band,
    float* d_outputProb,
    FwbwGpuResult* d_result
) {
    if (d_scaledScore == nullptr || d_outputProb == nullptr || d_result == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    fwbwGpuBandedPrototypeKernel<<<1, 1>>>(
        params,
        pair,
        d_scaledScore,
        band,
        d_outputProb,
        d_result
    );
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

FwbwGpuStatus launchFwbwGpuBandedSkippedPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuDiagonalBand& band,
    float* d_outputProb,
    FwbwGpuResult* d_result
) {
    if (d_scaledScore == nullptr || d_outputProb == nullptr || d_result == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    fwbwGpuBandedSkippedPrototypeKernel<<<1, 1>>>(
        params,
        pair,
        d_scaledScore,
        band,
        d_outputProb,
        d_result
    );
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

FwbwGpuStatus launchFwbwGpuAnchorMultiBandPrototypeKernel(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* d_scaledScore,
    const FwbwGpuAnchorMultiBandRange* d_ranges,
    int32_t rangeCount,
    float* d_outputProb,
    FwbwGpuResult* d_result
) {
    if (d_scaledScore == nullptr || d_ranges == nullptr || d_outputProb == nullptr || d_result == nullptr ||
        rangeCount <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    fwbwGpuAnchorMultiBandPrototypeKernel<<<1, 1>>>(
        params,
        pair,
        d_scaledScore,
        d_ranges,
        rangeCount,
        d_outputProb,
        d_result
    );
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
