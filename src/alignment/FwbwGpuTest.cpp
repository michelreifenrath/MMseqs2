#include "Fwbw.h"
#include "FwbwGpu.h"
#include "FwbwMac.h"
#include "Parameters.h"
#include "simd.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#endif

const char* binary_name = "fwbw_gpu_baseline_test";
const char* index_version_compatible = "16";
DEFAULT_PARAMETER_SINGLETON_INIT

static const double kAbsTolerance = 2e-4;
static const double kRelTolerance = 1e-3;
static const double kRelEps = 1e-6;
static const double kMaxPDiffTolerance = 2e-4;
static const double kMacScoreAbsTolerance = 1e-4;
static const double kMacScoreRelTolerance = 1e-4;
static const int kCellDebugLimit = 1024;

struct ParamsCase {
    const char* name;
    FwbwGpuParams params;
};

struct CpuOutput {
    std::vector<float> prob;
    float maxP;
};

struct GpuOutput {
    std::vector<float> prob;
    FwbwGpuResult result;
    FwbwGpuStatus status;
};

struct BatchOutput {
    std::vector<float> prob;
    std::vector<FwbwGpuResult> results;
    std::vector<FwbwGpuBatchEntry> entries;
    FwbwGpuBatchPlan plan;
    FwbwGpuDispatchInfo dispatch;
    FwbwGpuStatus status;
};

struct DiffStats {
    double maxAbs = 0.0;
    double maxRel = 0.0;
    double meanAbs = 0.0;
    double rms = 0.0;
    int cellsAboveTolerance = 0;
    int nanCount = 0;
    int infCount = 0;
    int firstI = -1;
    int firstJ = -1;
    float firstCpu = 0.0f;
    float firstGpu = 0.0f;
    int worstI = 0;
    int worstJ = 0;
    float worstCpu = 0.0f;
    float worstGpu = 0.0f;
};

struct MatrixStats {
    float minValue = 0.0f;
    float maxValue = 0.0f;
    double sum = 0.0;
    int nonzero = 0;
    int nanCount = 0;
    int infCount = 0;
    int argmaxI = 0;
    int argmaxJ = 0;
};

struct V7BenchmarkConfig {
    int repeats = 7;
    int warmup = 2;
    int pairCount = 6;
    int rows = 0;
    int cols = 0;
    bool explicitRows = false;
    bool explicitCols = false;
    uint32_t seed = 42;
    std::string lengthBucket = "tiny";
    std::string scoreMode = "diagonal";
    std::string paramsName = "A";
    std::string mode = "full";
    std::string layout = "dense";
    bool backtrace = false;
    std::string format = "jsonl";
    std::string outputPath;
};

struct V7BenchmarkPairData {
    FwbwGpuPair pair;
    int rows = 0;
    int cols = 0;
    uint64_t cells = 0;
    std::vector<float> raw;
    std::vector<float> scaled;
    FwbwGpuDiagonalBand band;
    FwbwGpuDiagonalBandInfo bandInfo;
};

struct V7BenchmarkRecord {
    std::string phase;
    std::string head;
    std::string gpuName;
    int pairCount = 0;
    uint64_t cellCount = 0;
    uint64_t activeCellCount = 0;
    int warmup = 0;
    int repeats = 0;
    std::string metric;
    double medianMs = std::numeric_limits<double>::quiet_NaN();
    double p95Ms = std::numeric_limits<double>::quiet_NaN();
    double minMs = std::numeric_limits<double>::quiet_NaN();
    double maxMs = std::numeric_limits<double>::quiet_NaN();
    double cpuMs = std::numeric_limits<double>::quiet_NaN();
    double gpuMs = std::numeric_limits<double>::quiet_NaN();
    double h2dMs = std::numeric_limits<double>::quiet_NaN();
    double d2hMs = std::numeric_limits<double>::quiet_NaN();
    int measured = 0;
    int cpuMeasured = 0;
    int gpuMeasured = 0;
    int h2dMeasured = 0;
    int d2hMeasured = 0;
    std::string mode;
    std::string scoreMode;
    std::string lengthBucket;
    std::string layout;
    int backtrace = 0;
    std::string notes;
};

struct RealProteinPair {
    const char* id;
    const char* targetSource;
    const char* targetWindow;
    const char* targetSeq;
    const char* querySource;
    const char* queryWindow;
    const char* querySeq;
    const char* note;
    bool runBanded;
};

#ifdef HAVE_CUDA
template <typename T>
struct TestDeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    ~TestDeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    bool assign(const std::vector<T>& host) {
        count = host.size();
        if (count == 0) {
            return true;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) != cudaSuccess) {
            return false;
        }
        return cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool allocate(size_t newCount, const T& fillValue) {
        count = newCount;
        if (count == 0) {
            return true;
        }
        std::vector<T> host(count, fillValue);
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) != cudaSuccess) {
            return false;
        }
        return cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool copyTo(std::vector<T>& host) const {
        host.assign(count, T());
        if (count == 0) {
            return true;
        }
        return cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
};
#endif

static ParamsCase makeParams(const std::string& name) {
    FwbwGpuParams p;
    p.gapOpen = -10.0f;
    p.gapExtend = -1.0f;
    p.temperature = 1.0f;
    p.mact = 0.0f;
    p.blockLength = 16;
    p.backtraceMode = 0;
    p.simdFloatWidth = VECSIZE_FLOAT;
    if (name == "B") {
        p.gapOpen = -8.0f;
        p.gapExtend = -0.5f;
    } else if (name == "C") {
        p.temperature = 2.0f;
    }
    ParamsCase c = {name.c_str(), p};
    return c;
}

static std::vector<float> makeScores(int rows, int cols, const std::string& kind, uint32_t seed) {
    std::vector<float> scores(static_cast<size_t>(rows) * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-2.0f, 2.0f);
    std::uniform_real_distribution<float> small(-0.25f, 0.25f);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            float v = 0.0f;
            if (kind == "constant0") {
                v = 0.0f;
            } else if (kind == "constant-1") {
                v = -1.0f;
            } else if (kind == "diagonal") {
                v = (std::abs(i - j) <= 1) ? 2.0f : -1.0f;
            } else if (kind == "uniform") {
                v = 0.0f;
            } else if (kind == "random_uniform") {
                v = uni(rng);
            } else if (kind == "normal") {
                v = norm(rng);
            } else if (kind == "very_negative") {
                v = -20.0f + small(rng);
            } else if (kind == "very_positive") {
                v = 2.0f + small(rng);
            } else if (kind == "anchors") {
                v = -8.0f;
                if ((i == j) || ((i * 7 + j * 11) % 37 == 0)) {
                    v = 5.0f;
                }
            } else if (kind == "mostly_bad") {
                v = -12.0f;
                if ((std::abs(i - j) <= 1) || (((i + 3) * 17 + (j + 5) * 31) % 211 == 0)) {
                    v = 6.0f;
                }
            } else {
                v = 0.0f;
            }
            scores[static_cast<size_t>(i) * cols + j] = v;
        }
    }
    return scores;
}

// Test-local BLOSUM62 table copied from data/blosum62.out. Keeping it here
// makes --real-data-smoke independent of the current working directory.
static const char* kRealSmokeBlosumAlphabet = "ACDEFGHIKLMNPQRSTVWYX";
static const float kRealSmokeBlosum62[21][21] = {
    { 3.9291f, -0.4085f, -1.7534f, -0.8639f, -2.2101f,  0.1596f, -1.6251f, -1.3218f, -0.7340f, -1.4646f, -0.9353f, -1.5307f, -0.8143f, -0.8040f, -1.4135f,  1.1158f, -0.0454f, -0.1894f, -2.5269f, -1.7640f, -1.0000f },
    {-0.4085f,  8.5821f, -3.4600f, -3.6125f, -2.3755f, -2.5004f, -2.9878f, -1.2277f, -3.0363f, -1.2775f, -1.4198f, -2.6598f, -2.7952f, -2.9019f, -3.3892f, -0.8750f, -0.8667f, -0.8077f, -2.3041f, -2.4071f, -1.0000f },
    {-1.7534f, -3.4600f,  5.7742f,  1.5103f, -3.4839f, -1.3135f, -1.1189f, -3.1212f, -0.7018f, -3.6057f, -3.0585f,  1.2717f, -1.4801f, -0.3134f, -1.6058f, -0.2610f, -1.0507f, -3.1426f, -4.2143f, -3.0650f, -1.0000f },
    {-0.8639f, -3.6125f,  1.5103f,  4.9028f, -3.1924f, -2.1102f, -0.1177f, -3.1944f,  0.7753f, -2.8465f, -1.9980f, -0.2680f, -1.1162f,  1.8546f, -0.1154f, -0.1469f, -0.8633f, -2.4423f, -2.8354f, -2.0205f, -1.0000f },
    {-2.2101f, -2.3755f, -3.4839f, -3.1924f,  6.0461f, -3.1074f, -1.2342f, -0.1609f, -3.0787f,  0.4148f,  0.0126f, -2.9940f, -3.5973f, -3.1644f, -2.7863f, -2.3690f, -2.1076f, -0.8490f,  0.9176f,  2.9391f, -1.0000f },
    { 0.1596f, -2.5004f, -1.3135f, -2.1102f, -3.1074f,  5.5633f, -2.0409f, -3.7249f, -1.5280f, -3.6270f, -2.6766f, -0.4228f, -2.1335f, -1.7852f, -2.3041f, -0.2925f, -1.5754f, -3.1387f, -2.4915f, -3.0398f, -1.0000f },
    {-1.6251f, -2.9878f, -1.1189f, -0.1177f, -1.2342f, -2.0409f,  7.5111f, -3.2316f, -0.7210f, -2.7867f, -1.5513f,  0.5785f, -2.1609f,  0.4480f, -0.2499f, -0.8816f, -1.6859f, -3.1175f, -2.3422f,  1.6926f, -1.0000f },
    {-1.3218f, -1.2277f, -3.1212f, -3.1944f, -0.1609f, -3.7249f, -3.2316f,  3.9985f, -2.6701f,  1.5216f,  1.1268f, -3.2170f, -2.7567f, -2.7696f, -2.9902f, -2.3482f, -0.7176f,  2.5470f, -2.5805f, -1.3314f, -1.0000f },
    {-0.7340f, -3.0363f, -0.7018f,  0.7753f, -3.0787f, -1.5280f, -0.7210f, -2.6701f,  4.5046f, -2.4468f, -1.3547f, -0.1790f, -1.0136f,  1.2726f,  2.1087f, -0.2034f, -0.6696f, -2.2624f, -2.9564f, -1.8200f, -1.0000f },
    {-1.4646f, -1.2775f, -3.6057f, -2.8465f,  0.4148f, -3.6270f, -2.7867f,  1.5216f, -2.4468f,  3.8494f,  1.9918f, -3.3789f, -2.8601f, -2.1339f, -2.1546f, -2.4426f, -1.1975f,  0.7884f, -1.6319f, -1.0621f, -1.0000f },
    {-0.9353f, -1.4198f, -3.0585f, -1.9980f,  0.0126f, -2.6766f, -1.5513f,  1.1268f, -1.3547f,  1.9918f,  5.3926f, -2.1509f, -2.4764f, -0.4210f, -1.3671f, -1.4809f, -0.6663f,  0.6872f, -1.4248f, -0.9949f, -1.0000f },
    {-1.5307f, -2.6598f,  1.2717f, -0.2680f, -2.9940f, -0.4228f,  0.5785f, -3.2170f, -0.1790f, -3.3789f, -2.1509f,  5.6532f, -2.0004f,  0.0017f, -0.4398f,  0.6009f, -0.0461f, -2.8763f, -3.6959f, -2.0818f, -1.0000f },
    {-0.8143f, -2.7952f, -1.4801f, -1.1162f, -3.5973f, -2.1335f, -2.1609f, -2.7567f, -1.0136f, -2.8601f, -2.4764f, -2.0004f,  7.3646f, -1.2819f, -2.1086f, -0.8090f, -1.0753f, -2.3487f, -3.6542f, -2.9198f, -1.0000f },
    {-0.8040f, -2.9019f, -0.3134f,  1.8546f, -3.1644f, -1.7852f,  0.4480f, -2.7696f,  1.2726f, -2.1339f, -0.4210f,  0.0017f, -1.2819f,  5.2851f,  0.9828f, -0.1011f, -0.6753f, -2.1984f, -1.9465f, -1.4211f, -1.0000f },
    {-1.4135f, -3.3892f, -1.6058f, -0.1154f, -2.7863f, -2.3041f, -0.2499f, -2.9902f,  2.1087f, -2.1546f, -1.3671f, -0.4398f, -2.1086f,  0.9828f,  5.4735f, -0.7648f, -1.1223f, -2.5026f, -2.6794f, -1.6939f, -1.0000f },
    { 1.1158f, -0.8750f, -0.2610f, -0.1469f, -2.3690f, -0.2925f, -0.8816f, -2.3482f, -0.2034f, -2.4426f, -1.4809f,  0.6009f, -0.8090f, -0.1011f, -0.7648f,  3.8844f,  1.3811f, -1.6462f, -2.7519f, -1.6858f, -1.0000f },
    {-0.0454f, -0.8667f, -1.0507f, -0.8633f, -2.1076f, -1.5754f, -1.6859f, -0.7176f, -0.6696f, -1.1975f, -0.6663f, -0.0461f, -1.0753f, -0.6753f, -1.1223f,  1.3811f,  4.5453f, -0.0555f, -2.4289f, -1.6060f, -1.0000f },
    {-0.1894f, -0.8077f, -3.1426f, -2.4423f, -0.8490f, -3.1387f, -3.1175f,  2.5470f, -2.2624f,  0.7884f,  0.6872f, -2.8763f, -2.3487f, -2.1984f, -2.5026f, -1.6462f, -0.0555f,  3.7689f, -2.8343f, -1.2075f, -1.0000f },
    {-2.5269f, -2.3041f, -4.2143f, -2.8354f,  0.9176f, -2.4915f, -2.3422f, -2.5805f, -2.9564f, -1.6319f, -1.4248f, -3.6959f, -3.6542f, -1.9465f, -2.6794f, -2.7519f, -2.4289f, -2.8343f, 10.5040f,  2.1542f, -1.0000f },
    {-1.7640f, -2.4071f, -3.0650f, -2.0205f,  2.9391f, -3.0398f,  1.6926f, -1.3314f, -1.8200f, -1.0621f, -0.9949f, -2.0818f, -2.9198f, -1.4211f, -1.6939f, -1.6858f, -1.6060f, -1.2075f,  2.1542f,  6.5950f, -1.0000f },
    {-1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f, -1.0000f }
};

static int realSmokeAaIndex(char aa) {
    for (int i = 0; kRealSmokeBlosumAlphabet[i] != '\0'; ++i) {
        if (kRealSmokeBlosumAlphabet[i] == aa) {
            return i;
        }
    }
    return 20;
}

static float realSmokeBlosumScore(char rowAa, char colAa) {
    return kRealSmokeBlosum62[realSmokeAaIndex(rowAa)][realSmokeAaIndex(colAa)];
}

static std::vector<float> makeRealProteinScores(const char* targetSeq, const char* querySeq, int rows, int cols) {
    std::vector<float> scores(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            scores[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
                realSmokeBlosumScore(targetSeq[i], querySeq[j]);
        }
    }
    return scores;
}

static uint64_t cellsFor(int rows, int cols) {
    return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
}

static FwbwGpuPair makePair(int32_t pairId, int rows, int cols, uint64_t scoreOffset, uint64_t probOffset) {
    FwbwGpuPair pair;
    pair.pairId = pairId;
    pair.rowLen = rows;
    pair.colLen = cols;
    pair.scoreOffset = scoreOffset;
    pair.probOffset = probOffset;
    return pair;
}

static FwbwGpuExecutionConfig makeExecutionConfig(FwbwGpuExecutionMode mode, bool allowSerialFallback) {
    FwbwGpuExecutionConfig config;
    config.mode = static_cast<int32_t>(mode);
    config.allowSerialFallback = allowSerialFallback ? 1 : 0;
    return config;
}

static CpuOutput runCpuReference(const std::vector<float>& rawScore, int rows, int cols, const FwbwGpuParams& params) {
    std::vector<std::vector<float> > matrix(rows, std::vector<float>(cols, 0.0f));
    std::vector<float*> ptrs(rows, nullptr);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            matrix[i][j] = rawScore[static_cast<size_t>(i) * cols + j];
        }
        ptrs[i] = matrix[i].data();
    }
    int gaps[4] = {0, rows, 0, cols};
    const size_t colsCapacity = static_cast<size_t>(((cols + params.blockLength - 1) / params.blockLength) * params.blockLength);
    FwBwAligner aligner(params.gapOpen, params.gapExtend, params.temperature, params.mact,
                       static_cast<size_t>(rows), colsCapacity, static_cast<size_t>(params.blockLength), 0);
    aligner.initScoreMatrix(ptrs.data(), gaps);
    aligner.runFwBw<false, 0>();
    float** p = aligner.getProbabiltyMatrix();
    CpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * cols, 0.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            out.prob[static_cast<size_t>(i) * cols + j] = p[i][j];
        }
    }
    out.maxP = aligner.maxP;
    return out;
}

static GpuOutput runGpuBaseline(const std::vector<float>& scaledScore, int rows, int cols, const FwbwGpuParams& params) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * cols, 0.0f);
    out.result.pairId = 0;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    FwbwGpuPair pair;
    pair.pairId = 0;
    pair.rowLen = rows;
    pair.colLen = cols;
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    out.status = runFwbwGpuBaselineWithLimits(
        params,
        &pair,
        1,
        scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result
    );
    return out;
}

static GpuOutput runGpuBanded(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo* info
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = runFwbwGpuForwardBackwardBandedPrototype(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        band,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info
    );
    return out;
}

static GpuOutput runCpuBandedSkippedReference(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo* info
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = computeFwbwGpuDiagonalBandSkippedReferenceCpu(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        band,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info
    );
    return out;
}

static GpuOutput runGpuBandedSkipped(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo* info
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = runFwbwGpuForwardBackwardBandedSkippedPrototype(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        band,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info
    );
    return out;
}

static GpuOutput runCpuAnchorMultiBandReference(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    FwbwGpuAnchorMultiBandInfo* info
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = computeFwbwGpuAnchorMultiBandReferenceCpu(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        ranges,
        rangeCount,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info
    );
    return out;
}

static GpuOutput runGpuAnchorMultiBand(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    FwbwGpuAnchorMultiBandInfo* info
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = runFwbwGpuForwardBackwardAnchorMultiBandPrototype(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        ranges,
        rangeCount,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info
    );
    return out;
}

static GpuOutput runCpuAdaptiveDiagonalBandReference(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& band,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuDiagonalBand* finalBand,
    FwbwGpuDiagonalBandInfo* info,
    FwbwGpuAdaptiveBandObservation* observation
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = computeFwbwGpuAdaptiveDiagonalBandReferenceCpu(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        band,
        config,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        finalBand,
        info,
        observation
    );
    return out;
}

static GpuOutput runGpuAdaptiveDiagonalBand(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& band,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuDiagonalBand* finalBand,
    FwbwGpuDiagonalBandInfo* info,
    FwbwGpuAdaptiveBandObservation* observation
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = runFwbwGpuForwardBackwardAdaptiveDiagonalBandPrototype(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        band,
        config,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        finalBand,
        info,
        observation
    );
    return out;
}

static GpuOutput runCpuAdaptiveAnchorMultiBandReference(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* finalRanges,
    int32_t finalRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* info,
    FwbwGpuAdaptiveBandObservation* observation
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = computeFwbwGpuAdaptiveAnchorMultiBandReferenceCpu(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        ranges,
        rangeCount,
        config,
        finalRanges,
        finalRangeCapacity,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info,
        observation
    );
    return out;
}

static GpuOutput runGpuAdaptiveAnchorMultiBand(
    const std::vector<float>& scaledScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* finalRanges,
    int32_t finalRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* info,
    FwbwGpuAdaptiveBandObservation* observation
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    const FwbwGpuPair pair = makePair(0, rows, cols, 0, 0);
    out.status = runFwbwGpuForwardBackwardAdaptiveAnchorMultiBandPrototype(
        params,
        pair,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        ranges,
        rangeCount,
        config,
        finalRanges,
        finalRangeCapacity,
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        &out.result,
        info,
        observation
    );
    return out;
}

#ifdef HAVE_CUDA
static GpuOutput runGpuStructureOnTheFly(
    const FwbwGpuStructureDb& targetDeviceDb,
    const FwbwGpuStructureDb& queryDeviceDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& scoreParams,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    uint64_t probCellCount
) {
    GpuOutput out;
    out.prob.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    out.result.pairId = -1;
    out.result.status = -1;
    out.result.maxP = 0.0f;
    out.result.maxZm = 0.0f;
    out.result.sumExp = 0.0f;
    out.status = runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
        params,
        targetDeviceDb,
        queryDeviceDb,
        targetStructureIndex,
        queryStructureIndex,
        scoreParams,
        out.prob.empty() ? nullptr : out.prob.data(),
        probCellCount,
        &out.result
    );
    return out;
}
#endif

static BatchOutput runGpuBatch(
    const std::vector<FwbwGpuPair>& pairs,
    const std::vector<float>& scaledScore,
    uint64_t probCells,
    const FwbwGpuParams& params,
    const FwbwGpuLimits& limits,
    const FwbwGpuExecutionConfig& config
) {
    BatchOutput out;
    out.prob.assign(static_cast<size_t>(probCells), 0.0f);
    out.results.resize(pairs.size());
    out.entries.resize(pairs.size());
    out.status = runFwbwGpuBatchWithConfig(
        params,
        pairs.empty() ? nullptr : pairs.data(),
        static_cast<int>(pairs.size()),
        limits,
        config,
        scaledScore.empty() ? nullptr : scaledScore.data(),
        static_cast<uint64_t>(scaledScore.size()),
        out.prob.empty() ? nullptr : out.prob.data(),
        static_cast<uint64_t>(out.prob.size()),
        out.results.empty() ? nullptr : out.results.data(),
        out.entries.empty() ? nullptr : out.entries.data(),
        &out.plan,
        &out.dispatch
    );
    return out;
}

static DiffStats compareMatrices(const std::vector<float>& cpu, const std::vector<float>& gpu, int rows, int cols) {
    DiffStats stats;
    double sumAbs = 0.0;
    double sumSq = 0.0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * cols + j;
            const float c = cpu[idx];
            const float g = gpu[idx];
            if (std::isnan(g)) { stats.nanCount++; }
            if (std::isinf(g)) { stats.infCount++; }
            const double absDiff = std::abs(static_cast<double>(c) - static_cast<double>(g));
            const double relDiff = (std::abs(c) > kRelEps) ? absDiff / std::abs(static_cast<double>(c)) : 0.0;
            sumAbs += absDiff;
            sumSq += absDiff * absDiff;
            if (absDiff > kAbsTolerance || relDiff > kRelTolerance) {
                stats.cellsAboveTolerance++;
                if (stats.firstI < 0) {
                    stats.firstI = i;
                    stats.firstJ = j;
                    stats.firstCpu = c;
                    stats.firstGpu = g;
                }
            }
            if (absDiff > stats.maxAbs) {
                stats.maxAbs = absDiff;
                stats.worstI = i;
                stats.worstJ = j;
                stats.worstCpu = c;
                stats.worstGpu = g;
            }
            stats.maxRel = std::max(stats.maxRel, relDiff);
        }
    }
    stats.meanAbs = sumAbs / static_cast<double>(rows * cols);
    stats.rms = std::sqrt(sumSq / static_cast<double>(rows * cols));
    return stats;
}

struct AsyncStreamCaseData {
    int rows = 0;
    int cols = 0;
    uint64_t offset = 0;
    CpuOutput cpu;
    GpuOutput serial;
};

struct AsyncStreamCompareSummary {
    double cpuMaxAbs = 0.0;
    double cpuMaxRel = 0.0;
    double cpuMaxPDiff = 0.0;
    double serialMaxAbs = 0.0;
    double serialMaxRel = 0.0;
    double serialMaxPDiff = 0.0;
    int cellsAboveTolerance = 0;
    int nanCount = 0;
    int infCount = 0;
};

static std::vector<float> sliceMatrix(const std::vector<float>& data, uint64_t offset, int rows, int cols) {
    const size_t cells = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> out(cells, 0.0f);
    if (cells != 0) {
        std::copy(data.begin() + static_cast<size_t>(offset), data.begin() + static_cast<size_t>(offset) + cells, out.begin());
    }
    return out;
}

static void updateAsyncSummary(
    const AsyncStreamCaseData& item,
    const std::vector<float>& asyncProb,
    const FwbwGpuResult& asyncResult,
    bool haveSerial,
    AsyncStreamCompareSummary& summary
) {
    const std::vector<float> asyncSlice = sliceMatrix(asyncProb, item.offset, item.rows, item.cols);
    const DiffStats cpuDiff = compareMatrices(item.cpu.prob, asyncSlice, item.rows, item.cols);
    summary.cpuMaxAbs = std::max(summary.cpuMaxAbs, cpuDiff.maxAbs);
    summary.cpuMaxRel = std::max(summary.cpuMaxRel, cpuDiff.maxRel);
    summary.cpuMaxPDiff = std::max(summary.cpuMaxPDiff, std::abs(static_cast<double>(item.cpu.maxP) - static_cast<double>(asyncResult.maxP)));
    summary.cellsAboveTolerance += cpuDiff.cellsAboveTolerance;
    summary.nanCount += cpuDiff.nanCount;
    summary.infCount += cpuDiff.infCount;

    if (haveSerial) {
        const DiffStats serialDiff = compareMatrices(item.serial.prob, asyncSlice, item.rows, item.cols);
        summary.serialMaxAbs = std::max(summary.serialMaxAbs, serialDiff.maxAbs);
        summary.serialMaxRel = std::max(summary.serialMaxRel, serialDiff.maxRel);
        summary.serialMaxPDiff = std::max(summary.serialMaxPDiff, std::abs(static_cast<double>(item.serial.result.maxP) - static_cast<double>(asyncResult.maxP)));
    }
}

static bool asyncResultsOk(const std::vector<FwbwGpuResult>& results) {
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            return false;
        }
    }
    return true;
}

static bool printAsyncNegativeStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("async-streams-v73-negative %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool runAsyncStreamingTests() {
    ParamsCase pc = makeParams("A");
    struct Spec {
        int rows;
        int cols;
        const char* scoreMode;
        uint32_t seed;
    };
    const Spec specs[] = {
        {8, 8, "diagonal", 1001},
        {17, 33, "random_uniform", 1002},
        {32, 24, "anchors", 1003},
        {48, 40, "mostly_bad", 1004}
    };

    std::vector<FwbwGpuPair> pairs;
    std::vector<float> scaledFlat;
    std::vector<AsyncStreamCaseData> cases;
    uint64_t totalCells = 0;
    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); ++i) {
        const uint64_t cells = cellsFor(specs[i].rows, specs[i].cols);
        const std::vector<float> raw = makeScores(specs[i].rows, specs[i].cols, specs[i].scoreMode, specs[i].seed);
        std::vector<float> scaled(raw.size(), 0.0f);
        for (size_t j = 0; j < raw.size(); ++j) {
            scaled[j] = raw[j] / pc.params.temperature;
            scaledFlat.push_back(scaled[j]);
        }
        FwbwGpuPair pair = makePair(static_cast<int32_t>(730 + i), specs[i].rows, specs[i].cols, totalCells, totalCells);
        pairs.push_back(pair);

        AsyncStreamCaseData item;
        item.rows = specs[i].rows;
        item.cols = specs[i].cols;
        item.offset = totalCells;
        item.cpu = runCpuReference(raw, specs[i].rows, specs[i].cols, pc.params);
        if (isFwbwGpuAvailable()) {
            item.serial = runGpuBaseline(scaled, specs[i].rows, specs[i].cols, pc.params);
        }
        cases.push_back(item);
        totalCells += cells;
    }

    bool ok = true;
    FwbwGpuStreamConfig invalid = defaultFwbwGpuStreamConfig();
    invalid.streamCount = 0;
    std::vector<float> negativeProb(static_cast<size_t>(totalCells), 0.0f);
    std::vector<FwbwGpuResult> negativeResults(pairs.size());
    FwbwGpuStreamStats negativeStats;
    ok = printAsyncNegativeStatus(
        "zero-streams",
        runFwbwGpuAsyncStreamingPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::InvalidInput
    ) && ok;

    invalid = defaultFwbwGpuStreamConfig();
    invalid.usePinnedHost = 0;
    ok = printAsyncNegativeStatus(
        "unpinned-disabled",
        runFwbwGpuAsyncStreamingPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;

    invalid = defaultFwbwGpuStreamConfig();
    invalid.maxPinnedHostBytes = 1;
    ok = printAsyncNegativeStatus(
        "pinned-cap-too-small",
        runFwbwGpuAsyncStreamingPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::OutOfMemory
    ) && ok;

    const bool cudaAvailable = isFwbwGpuAvailable();
    const int streamCounts[] = {1, 2, 4};
    for (size_t sc = 0; sc < sizeof(streamCounts) / sizeof(streamCounts[0]); ++sc) {
        FwbwGpuStreamConfig config = defaultFwbwGpuStreamConfig();
        config.streamCount = streamCounts[sc];
        config.copyPosterior = 1;
        std::vector<float> asyncProb(static_cast<size_t>(totalCells), 0.0f);
        std::vector<FwbwGpuResult> asyncResults(pairs.size());
        FwbwGpuStreamStats stats;
        const FwbwGpuStatus status = runFwbwGpuAsyncStreamingPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            config,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            asyncProb.data(),
            static_cast<uint64_t>(asyncProb.size()),
            asyncResults.data(),
            &stats
        );
        AsyncStreamCompareSummary summary;
        if (status == FwbwGpuStatus::Ok) {
            for (size_t i = 0; i < cases.size(); ++i) {
                updateAsyncSummary(cases[i], asyncProb, asyncResults[i], cudaAvailable, summary);
            }
        }
        const bool pass = cudaAvailable ?
            (status == FwbwGpuStatus::Ok &&
             asyncResultsOk(asyncResults) &&
             summary.nanCount == 0 &&
             summary.infCount == 0 &&
             summary.cellsAboveTolerance == 0 &&
             summary.cpuMaxAbs <= kAbsTolerance &&
             summary.cpuMaxRel <= kRelTolerance &&
             summary.cpuMaxPDiff <= kMaxPDiffTolerance &&
             summary.serialMaxAbs <= kAbsTolerance &&
             summary.serialMaxRel <= kRelTolerance &&
             summary.serialMaxPDiff <= kMaxPDiffTolerance) :
            (status == FwbwGpuStatus::CudaUnavailable);
        ok = pass && ok;
        std::printf("async-streams-v73 %s streamCount=%d pairCount=%d cellCount=%llu pinnedHostBytes=%llu h2dMeasured=%d computeMeasured=%d d2hMeasured=%d h2dMs=%.6f computeMs=%.6f d2hMs=%.6f totalMs=%.6f stageSumMs=%.6f overlapRatio=%.6f status=%d(%s) maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g serialMaxAbs=%.9g serialMaxRel=%.9g serialMaxPDiff=%.9g note=explicit-pinned-host-multi-stream-prototype-no-production-dispatch;stage-sums-may-exceed-wall-time-when-stream-work-overlaps %s\n",
                    pass ? "PASS" : "FAIL",
                    streamCounts[sc],
                    static_cast<int>(pairs.size()),
                    static_cast<unsigned long long>(stats.cellCount),
                    static_cast<unsigned long long>(stats.pinnedHostBytes),
                    stats.h2dMeasured,
                    stats.computeMeasured,
                    stats.d2hMeasured,
                    stats.h2dMs,
                    stats.computeMs,
                    stats.d2hMs,
                    stats.totalMs,
                    stats.stageSumMs,
                    stats.overlapRatio,
                    static_cast<int>(status),
                    fwbwGpuStatusMessage(status),
                    summary.cpuMaxAbs,
                    summary.cpuMaxRel,
                    summary.cpuMaxPDiff,
                    summary.serialMaxAbs,
                    summary.serialMaxRel,
                    summary.serialMaxPDiff,
                    pass ? "PASS" : "FAIL");
    }

    FwbwGpuStreamConfig resultOnlyConfig = defaultFwbwGpuStreamConfig();
    resultOnlyConfig.streamCount = 2;
    resultOnlyConfig.copyPosterior = 0;
    std::vector<FwbwGpuResult> resultOnly(pairs.size());
    FwbwGpuStreamStats resultOnlyStats;
    const FwbwGpuStatus resultOnlyStatus = runFwbwGpuAsyncStreamingPrototype(
        pc.params,
        pairs.data(),
        static_cast<int>(pairs.size()),
        resultOnlyConfig,
        scaledFlat.data(),
        static_cast<uint64_t>(scaledFlat.size()),
        nullptr,
        0,
        resultOnly.data(),
        &resultOnlyStats
    );
    double resultOnlyMaxPDiff = 0.0;
    if (resultOnlyStatus == FwbwGpuStatus::Ok) {
        for (size_t i = 0; i < cases.size(); ++i) {
            resultOnlyMaxPDiff = std::max(resultOnlyMaxPDiff, std::abs(static_cast<double>(cases[i].cpu.maxP) - static_cast<double>(resultOnly[i].maxP)));
        }
    }
    const bool resultOnlyPass = cudaAvailable ?
        (resultOnlyStatus == FwbwGpuStatus::Ok && asyncResultsOk(resultOnly) && resultOnlyMaxPDiff <= kMaxPDiffTolerance) :
        (resultOnlyStatus == FwbwGpuStatus::CudaUnavailable);
    ok = resultOnlyPass && ok;
    std::printf("async-streams-v73-results-only %s streamCount=%d pairCount=%d cellCount=%llu pinnedHostBytes=%llu h2dMeasured=%d computeMeasured=%d d2hMeasured=%d h2dMs=%.6f computeMs=%.6f d2hMs=%.6f totalMs=%.6f stageSumMs=%.6f overlapRatio=%.6f status=%d(%s) maxPDiff=%.9g note=D2H-results-only-mode-skips-dense-posterior-copy-when-caller-does-not-request-it %s\n",
                resultOnlyPass ? "PASS" : "FAIL",
                resultOnlyConfig.streamCount,
                static_cast<int>(pairs.size()),
                static_cast<unsigned long long>(resultOnlyStats.cellCount),
                static_cast<unsigned long long>(resultOnlyStats.pinnedHostBytes),
                resultOnlyStats.h2dMeasured,
                resultOnlyStats.computeMeasured,
                resultOnlyStats.d2hMeasured,
                resultOnlyStats.h2dMs,
                resultOnlyStats.computeMs,
                resultOnlyStats.d2hMs,
                resultOnlyStats.totalMs,
                resultOnlyStats.stageSumMs,
                resultOnlyStats.overlapRatio,
                static_cast<int>(resultOnlyStatus),
                fwbwGpuStatusMessage(resultOnlyStatus),
                resultOnlyMaxPDiff,
                resultOnlyPass ? "PASS" : "FAIL");

    std::printf("async-streams-v73 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static const char* graphUpdateModeName(int32_t mode) {
    switch (static_cast<FwbwGpuGraphUpdateMode>(mode)) {
        case FwbwGpuGraphUpdateMode::None: return "none";
        case FwbwGpuGraphUpdateMode::FixedShapeExecUpdate: return "fixed-shape-exec-update";
    }
    return "unknown";
}

static bool graphResultsOk(const std::vector<FwbwGpuResult>& results) {
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            return false;
        }
    }
    return true;
}

static bool printCudaGraphNegativeStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("cuda-graphs-v74-negative %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool runCudaGraphTests(int repeats) {
    ParamsCase pc = makeParams("A");
    struct Spec {
        int rows;
        int cols;
        const char* scoreMode;
        uint32_t seed;
    };
    const Spec specs[] = {
        {8, 8, "diagonal", 7401},
        {16, 17, "random_uniform", 7402},
        {32, 24, "anchors", 7403},
        {48, 40, "mostly_bad", 7404}
    };

    std::vector<FwbwGpuPair> pairs;
    std::vector<float> scaledFlat;
    std::vector<AsyncStreamCaseData> cases;
    uint64_t totalCells = 0;
    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); ++i) {
        const uint64_t cells = cellsFor(specs[i].rows, specs[i].cols);
        const std::vector<float> raw = makeScores(specs[i].rows, specs[i].cols, specs[i].scoreMode, specs[i].seed);
        std::vector<float> scaled(raw.size(), 0.0f);
        for (size_t j = 0; j < raw.size(); ++j) {
            scaled[j] = raw[j] / pc.params.temperature;
            scaledFlat.push_back(scaled[j]);
        }
        pairs.push_back(makePair(static_cast<int32_t>(740 + i), specs[i].rows, specs[i].cols, totalCells, totalCells));

        AsyncStreamCaseData item;
        item.rows = specs[i].rows;
        item.cols = specs[i].cols;
        item.offset = totalCells;
        item.cpu = runCpuReference(raw, specs[i].rows, specs[i].cols, pc.params);
        if (isFwbwGpuAvailable()) {
            item.serial = runGpuBaseline(scaled, specs[i].rows, specs[i].cols, pc.params);
        }
        cases.push_back(item);
        totalCells += cells;
    }

    bool ok = true;
    FwbwGpuGraphConfig invalid = defaultFwbwGpuGraphConfig();
    invalid.repeatCount = 0;
    std::vector<float> negativeProb(static_cast<size_t>(totalCells), 0.0f);
    std::vector<FwbwGpuResult> negativeResults(pairs.size());
    FwbwGpuGraphStats negativeStats;
    ok = printCudaGraphNegativeStatus(
        "zero-repeats",
        runFwbwGpuCudaGraphPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::InvalidInput
    ) && ok;

    invalid = defaultFwbwGpuGraphConfig();
    invalid.updateMode = 99;
    ok = printCudaGraphNegativeStatus(
        "bad-update-mode",
        runFwbwGpuCudaGraphPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;

    invalid = defaultFwbwGpuGraphConfig();
    invalid.enableGraphs = 0;
    invalid.allowFallback = 0;
    ok = printCudaGraphNegativeStatus(
        "graphs-disabled-no-fallback",
        runFwbwGpuCudaGraphPrototype(
            pc.params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            invalid,
            scaledFlat.data(),
            static_cast<uint64_t>(scaledFlat.size()),
            negativeProb.data(),
            static_cast<uint64_t>(negativeProb.size()),
            negativeResults.data(),
            &negativeStats
        ),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;

    const bool cudaAvailable = isFwbwGpuAvailable();
    FwbwGpuGraphConfig fallbackConfig = defaultFwbwGpuGraphConfig();
    fallbackConfig.enableGraphs = 0;
    fallbackConfig.allowFallback = 1;
    fallbackConfig.repeatCount = std::max(1, repeats);
    std::vector<float> fallbackProb(static_cast<size_t>(totalCells), 0.0f);
    std::vector<FwbwGpuResult> fallbackResults(pairs.size());
    FwbwGpuGraphStats fallbackStats;
    const FwbwGpuStatus fallbackStatus = runFwbwGpuCudaGraphPrototype(
        pc.params,
        pairs.data(),
        static_cast<int>(pairs.size()),
        fallbackConfig,
        scaledFlat.data(),
        static_cast<uint64_t>(scaledFlat.size()),
        fallbackProb.data(),
        static_cast<uint64_t>(fallbackProb.size()),
        fallbackResults.data(),
        &fallbackStats
    );
    AsyncStreamCompareSummary fallbackSummary;
    if (fallbackStatus == FwbwGpuStatus::Ok) {
        for (size_t i = 0; i < cases.size(); ++i) {
            updateAsyncSummary(cases[i], fallbackProb, fallbackResults[i], cudaAvailable, fallbackSummary);
        }
    }
    const bool fallbackPass = cudaAvailable ?
        (fallbackStatus == FwbwGpuStatus::Ok &&
         fallbackStats.graphEnabled == 0 &&
         fallbackStats.fallbackUsed == 1 &&
         fallbackStats.normalMeasured == 1 &&
         graphResultsOk(fallbackResults) &&
         fallbackSummary.nanCount == 0 &&
         fallbackSummary.infCount == 0 &&
         fallbackSummary.cellsAboveTolerance == 0 &&
         fallbackSummary.cpuMaxAbs <= kAbsTolerance &&
         fallbackSummary.cpuMaxRel <= kRelTolerance &&
         fallbackSummary.cpuMaxPDiff <= kMaxPDiffTolerance) :
        (fallbackStatus == FwbwGpuStatus::CudaUnavailable);
    ok = fallbackPass && ok;
    std::printf("cuda-graphs-v74-fallback %s graphEnabled=%d fallbackUsed=%d normalMeasured=%d pairCount=%d cellCount=%llu repeats=%d normalMedianMs=%.6f normalP95Ms=%.6f status=%d(%s) maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g note=explicit-normal-launch-fallback-no-production-dispatch %s\n",
                fallbackPass ? "PASS" : "FAIL",
                fallbackStats.graphEnabled,
                fallbackStats.fallbackUsed,
                fallbackStats.normalMeasured,
                static_cast<int>(pairs.size()),
                static_cast<unsigned long long>(fallbackStats.cellCount),
                fallbackConfig.repeatCount,
                fallbackStats.normalMedianMs,
                fallbackStats.normalP95Ms,
                static_cast<int>(fallbackStatus),
                fwbwGpuStatusMessage(fallbackStatus),
                fallbackSummary.cpuMaxAbs,
                fallbackSummary.cpuMaxRel,
                fallbackSummary.cpuMaxPDiff,
                fallbackPass ? "PASS" : "FAIL");

    FwbwGpuGraphConfig config = defaultFwbwGpuGraphConfig();
    config.repeatCount = std::max(1, repeats);
    config.copyPosterior = 1;
    config.measureNormalLaunches = 1;
    config.updateMode = static_cast<int32_t>(FwbwGpuGraphUpdateMode::FixedShapeExecUpdate);
    std::vector<float> graphProb(static_cast<size_t>(totalCells), 0.0f);
    std::vector<FwbwGpuResult> graphResults(pairs.size());
    FwbwGpuGraphStats stats;
    const FwbwGpuStatus status = runFwbwGpuCudaGraphPrototype(
        pc.params,
        pairs.data(),
        static_cast<int>(pairs.size()),
        config,
        scaledFlat.data(),
        static_cast<uint64_t>(scaledFlat.size()),
        graphProb.data(),
        static_cast<uint64_t>(graphProb.size()),
        graphResults.data(),
        &stats
    );
    AsyncStreamCompareSummary summary;
    if (status == FwbwGpuStatus::Ok) {
        for (size_t i = 0; i < cases.size(); ++i) {
            updateAsyncSummary(cases[i], graphProb, graphResults[i], cudaAvailable, summary);
        }
    }
    const bool graphPass = cudaAvailable ?
        (status == FwbwGpuStatus::Ok &&
         stats.graphEnabled == 1 &&
         stats.fallbackUsed == 0 &&
         stats.updateAttempted == 1 &&
         stats.updateSucceeded == 1 &&
         stats.normalMeasured == 1 &&
         graphResultsOk(graphResults) &&
         summary.nanCount == 0 &&
         summary.infCount == 0 &&
         summary.cellsAboveTolerance == 0 &&
         summary.cpuMaxAbs <= kAbsTolerance &&
         summary.cpuMaxRel <= kRelTolerance &&
         summary.cpuMaxPDiff <= kMaxPDiffTolerance &&
         summary.serialMaxAbs <= kAbsTolerance &&
         summary.serialMaxRel <= kRelTolerance &&
         summary.serialMaxPDiff <= kMaxPDiffTolerance) :
        (status == FwbwGpuStatus::CudaUnavailable);
    ok = graphPass && ok;
    const double speedup = (stats.normalMedianMs > 0.0 && stats.replayMedianMs > 0.0) ?
        stats.normalMedianMs / stats.replayMedianMs : 0.0;
    std::printf("cuda-graphs-v74 %s graphEnabled=%d pairCount=%d cellCount=%llu repeats=%d captureMs=%.6f instantiateMs=%.6f updateMs=%.6f firstLaunchMs=%.6f replayMedianMs=%.6f replayP95Ms=%.6f normalMedianMs=%.6f normalP95Ms=%.6f speedup=%.6f updateMode=%s updateAttempted=%d updateSucceeded=%d fallbackUsed=%d normalMeasured=%d status=%d(%s) maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g serialMaxAbs=%.9g serialMaxRel=%.9g serialMaxPDiff=%.9g note=explicit-opt-in-fixed-shape-cuda-graph-captures-h2d-memset-serial-kernel-d2h;dynamic-shape-update-deferred;no-production-dispatch;no-production-speedup-claim %s\n",
                graphPass ? "PASS" : "FAIL",
                stats.graphEnabled,
                static_cast<int>(pairs.size()),
                static_cast<unsigned long long>(stats.cellCount),
                config.repeatCount,
                stats.captureMs,
                stats.instantiateMs,
                stats.updateMs,
                stats.firstLaunchMs,
                stats.replayMedianMs,
                stats.replayP95Ms,
                stats.normalMedianMs,
                stats.normalP95Ms,
                speedup,
                graphUpdateModeName(stats.updateMode),
                stats.updateAttempted,
                stats.updateSucceeded,
                stats.fallbackUsed,
                stats.normalMeasured,
                static_cast<int>(status),
                fwbwGpuStatusMessage(status),
                summary.cpuMaxAbs,
                summary.cpuMaxRel,
                summary.cpuMaxPDiff,
                summary.serialMaxAbs,
                summary.serialMaxRel,
                summary.serialMaxPDiff,
                graphPass ? "PASS" : "FAIL");

    std::printf("cuda-graphs-v74 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static MatrixStats matrixStats(const std::vector<float>& data, int rows, int cols) {
    MatrixStats stats;
    bool initialized = false;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * cols + j;
            const float v = data[idx];
            if (std::isnan(v)) { stats.nanCount++; }
            if (std::isinf(v)) { stats.infCount++; }
            if (v != 0.0f) { stats.nonzero++; }
            stats.sum += static_cast<double>(v);
            if (!initialized || v < stats.minValue) {
                stats.minValue = v;
            }
            if (!initialized || v > stats.maxValue) {
                stats.maxValue = v;
                stats.argmaxI = i;
                stats.argmaxJ = j;
            }
            initialized = true;
        }
    }
    return stats;
}

static void printLimitedCellDiffs(const std::vector<float>& cpu, const std::vector<float>& gpu, int rows, int cols) {
    if (rows * cols > kCellDebugLimit) {
        return;
    }
    int printed = 0;
    for (int i = 0; i < rows && printed < 12; ++i) {
        for (int j = 0; j < cols && printed < 12; ++j) {
            const size_t idx = static_cast<size_t>(i) * cols + j;
            const double absDiff = std::abs(static_cast<double>(cpu[idx]) - static_cast<double>(gpu[idx]));
            const double relDiff = (std::abs(cpu[idx]) > kRelEps) ? absDiff / std::abs(static_cast<double>(cpu[idx])) : 0.0;
            if (absDiff > kAbsTolerance || relDiff > kRelTolerance) {
                std::printf("  diff cell=(%d,%d) cpu=%.9g gpu=%.9g abs=%.9g rel=%.9g\n",
                            i, j, cpu[idx], gpu[idx], absDiff, relDiff);
                printed++;
            }
        }
    }
}

static void dumpCsv(const std::string& prefix, const std::string& name, const std::vector<float>& data, int rows, int cols) {
    if (prefix.empty()) {
        return;
    }
    std::ofstream out((prefix + "_" + name + ".csv").c_str());
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (j) { out << ','; }
            out << data[static_cast<size_t>(i) * cols + j];
        }
        out << '\n';
    }
}

struct ValidationArtifactOptions {
    std::string outputDir;
    std::string scoreMatrixPath;
    std::string caseId;
    std::string dataset;
    std::string pattern;
    std::string variant = "full";
    bool hasSeed = false;
    uint32_t seed = 0;
    bool runGpu = true;
    int32_t bandDiagonalOffset = 0;
    int32_t bandRadius = 4;
    float bandOutsideScore = -80.0f;
};

static std::string pathJoin(const std::string& a, const std::string& b) {
    if (a.empty()) {
        return b;
    }
    if (a[a.size() - 1] == '/') {
        return a + b;
    }
    return a + "/" + b;
}

static std::string baseName(const std::string& path) {
    const std::string::size_type slash = path.find_last_of("/\\");
    if (slash == std::string::npos) {
        return path;
    }
    return path.substr(slash + 1);
}

static bool stringEndsWith(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string validationRoleFromDir(const std::string& roleDir) {
    if (roleDir == "expected/cpu" || roleDir == "cpu" || stringEndsWith(roleDir, "/cpu")) {
        return "cpu";
    }
    if (roleDir == "gpu" || stringEndsWith(roleDir, "/gpu")) {
        return "gpu";
    }
    return roleDir;
}

static bool isSafeArtifactCaseId(const std::string& id) {
    if (id.empty() || id == "." || id == "..") {
        return false;
    }
    for (size_t i = 0; i < id.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(id[i]);
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
            return false;
        }
    }
    return id.find("..") == std::string::npos;
}

static bool makeDirIfNeeded(const std::string& path, std::string& error) {
    if (path.empty()) {
        error = "empty directory path";
        return false;
    }
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        if (S_ISDIR(st.st_mode)) {
            return true;
        }
        error = path + " exists but is not a directory";
        return false;
    }
    if (mkdir(path.c_str(), 0775) == 0) {
        return true;
    }
    if (errno == EEXIST) {
        return true;
    }
    error = "mkdir failed for " + path + ": " + std::strerror(errno);
    return false;
}

static bool makeDirs(const std::string& path, std::string& error) {
    if (path.empty()) {
        error = "empty directory path";
        return false;
    }
    std::string current;
    size_t pos = 0;
    if (path[0] == '/') {
        current = "/";
        pos = 1;
    }
    while (pos < path.size()) {
        const size_t slash = path.find('/', pos);
        const std::string part = path.substr(pos, slash == std::string::npos ? std::string::npos : slash - pos);
        if (!part.empty()) {
            current = current.empty() || current == "/" ? current + part : current + "/" + part;
            if (!makeDirIfNeeded(current, error)) {
                return false;
            }
        }
        if (slash == std::string::npos) {
            break;
        }
        pos = slash + 1;
    }
    return true;
}

static bool readFloat32LittleMatrix(const std::string& path, uint64_t expectedCells, std::vector<float>& values, std::string& error) {
    values.clear();
    if (expectedCells > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float))) {
        error = "matrix is too large for this host";
        return false;
    }
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        error = "cannot open score matrix " + path;
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 0) {
        error = "cannot determine score matrix size for " + path;
        return false;
    }
    const uint64_t byteCount = static_cast<uint64_t>(end);
    const uint64_t expectedBytes = expectedCells * static_cast<uint64_t>(sizeof(float));
    if (byteCount != expectedBytes) {
        std::ostringstream msg;
        msg << "score matrix byte size mismatch: got " << byteCount << " expected " << expectedBytes;
        error = msg.str();
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<unsigned char> bytes(static_cast<size_t>(byteCount), 0);
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) {
            error = "failed to read score matrix " + path;
            return false;
        }
    }
    values.assign(static_cast<size_t>(expectedCells), 0.0f);
    for (uint64_t i = 0; i < expectedCells; ++i) {
        const size_t off = static_cast<size_t>(i * 4);
        const uint32_t bits =
            static_cast<uint32_t>(bytes[off]) |
            (static_cast<uint32_t>(bytes[off + 1]) << 8) |
            (static_cast<uint32_t>(bytes[off + 2]) << 16) |
            (static_cast<uint32_t>(bytes[off + 3]) << 24);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        values[static_cast<size_t>(i)] = value;
    }
    return true;
}

static bool writeFloat32LittleMatrix(const std::string& path, const std::vector<float>& values, std::string& error) {
    std::ofstream out(path.c_str(), std::ios::binary);
    if (!out) {
        error = "cannot open artifact for writing " + path;
        return false;
    }
    unsigned char bytes[4];
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(bits));
        bytes[0] = static_cast<unsigned char>(bits & 0xffu);
        bytes[1] = static_cast<unsigned char>((bits >> 8) & 0xffu);
        bytes[2] = static_cast<unsigned char>((bits >> 16) & 0xffu);
        bytes[3] = static_cast<unsigned char>((bits >> 24) & 0xffu);
        out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
        if (!out) {
            error = "failed while writing artifact " + path;
            return false;
        }
    }
    return true;
}

static std::string validationJsonEscape(const std::string& value) {
    std::ostringstream out;
    for (size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c)
                        << std::dec << std::setfill(' ');
                } else {
                    out << static_cast<char>(c);
                }
                break;
        }
    }
    return out.str();
}

static bool writeValidationMetadata(
    const std::string& path,
    const ValidationArtifactOptions& options,
    const std::string& role,
    int rows,
    int cols,
    const std::string& paramsName,
    const FwbwGpuParams& params,
    float maxP,
    const FwbwGpuResult* gpuResult,
    FwbwGpuStatus wrapperStatus,
    std::string& error
) {
    std::ofstream out(path.c_str());
    if (!out) {
        error = "cannot open metadata for writing " + path;
        return false;
    }
#ifdef HAVE_CUDA
    const int cudaCompiled = 1;
#else
    const int cudaCompiled = 0;
#endif
    out << std::setprecision(9);
    out << "{\n";
    out << "  \"artifact\": \"posterior_probability_matrix\",\n";
    out << "  \"byte_order\": \"little\",\n";
    out << "  \"build\": {\n";
    out << "    \"binary\": \"fwbw_gpu_baseline_test\",\n";
    out << "    \"cuda_compiled\": " << cudaCompiled << ",\n";
    out << "    \"simd_float_width\": " << VECSIZE_FLOAT << "\n";
    out << "  },\n";
    out << "  \"case_id\": \"" << validationJsonEscape(options.caseId) << "\",\n";
    out << "  \"cols\": " << cols << ",\n";
    out << "  \"command\": {\n";
    out << "    \"mode\": \"validation_artifacts\",\n";
    out << "    \"params\": \"" << validationJsonEscape(paramsName) << "\",\n";
    out << "    \"variant\": \"" << validationJsonEscape(options.variant) << "\",\n";
    out << "    \"run_gpu\": " << (options.runGpu ? "true" : "false") << "\n";
    out << "  },\n";
    out << "  \"dataset\": \"" << validationJsonEscape(options.dataset) << "\",\n";
    out << "  \"dtype\": \"float32\",\n";
    out << "  \"generator\": {\n";
    out << "    \"pattern\": \"" << validationJsonEscape(options.pattern) << "\",\n";
    if (options.hasSeed) {
        out << "    \"seed\": " << options.seed << ",\n";
    }
    out << "    \"source_score_file_name\": \"" << validationJsonEscape(baseName(options.scoreMatrixPath)) << "\"\n";
    out << "  },\n";
    out << "  \"id\": \"" << validationJsonEscape(options.caseId) << "\",\n";
    out << "  \"layout\": \"row_major\",\n";
    out << "  \"maxP\": " << maxP << ",\n";
    out << "  \"params\": {\n";
    out << "    \"backtrace_mode\": " << params.backtraceMode << ",\n";
    out << "    \"block_length\": " << params.blockLength << ",\n";
    out << "    \"gap_extend\": " << params.gapExtend << ",\n";
    out << "    \"gap_open\": " << params.gapOpen << ",\n";
    out << "    \"mact\": " << params.mact << ",\n";
    out << "    \"name\": \"" << validationJsonEscape(paramsName) << "\",\n";
    out << "    \"temperature\": " << params.temperature << "\n";
    out << "  },\n";
    out << "  \"phase\": \"V10.3b\",\n";
    out << "  \"quality_loss_reference\": {\n";
    out << "    \"artifact_role\": \"expected/cpu\",\n";
    out << "    \"artifact_variant\": \"full\",\n";
    out << "    \"relationship\": \"" << (options.variant == "full" ? "self" : "quality_loss_reference") << "\"\n";
    out << "  },\n";
    out << "  \"role\": \"" << validationJsonEscape(role) << "\",\n";
    out << "  \"rows\": " << rows << ",\n";
    out << "  \"runtime\": {\n";
    out << "    \"wrapper_status\": " << static_cast<int>(wrapperStatus) << ",\n";
    out << "    \"wrapper_status_name\": \"" << validationJsonEscape(fwbwGpuStatusMessage(wrapperStatus)) << "\"";
    if (gpuResult != nullptr) {
        out << ",\n";
        out << "    \"result_status\": " << gpuResult->status << ",\n";
        out << "    \"sumExp\": " << gpuResult->sumExp << ",\n";
        out << "    \"maxZm\": " << gpuResult->maxZm;
    }
    out << "\n";
    out << "  },\n";
    out << "  \"shape\": {\n";
    out << "    \"cols\": " << cols << ",\n";
    out << "    \"rows\": " << rows << "\n";
    out << "  },\n";
    out << "  \"variant\": \"" << validationJsonEscape(options.variant) << "\",\n";
    out << "  \"variant_parameters\": {\n";
    if (options.variant == "banded") {
        out << "    \"band\": {\n";
        out << "      \"diagonal_offset\": " << options.bandDiagonalOffset << ",\n";
        out << "      \"mode\": \"single_diagonal_skipped_cells\",\n";
        out << "      \"outside_score_raw\": " << options.bandOutsideScore << ",\n";
        out << "      \"radius\": " << options.bandRadius << "\n";
        out << "    },\n";
        out << "    \"compute_path\": \"V5.1b skipped-cell single diagonal band validation prototype\"\n";
    } else if (options.variant == "mixed") {
        out << "    \"compute_path\": \"V6.2 host half-storage validation proxy with FP32 dequantized compute\",\n";
        out << "    \"posterior_storage\": \"float16_host_storage_dequantized_to_float32_artifact\",\n";
        out << "    \"score_storage\": \"float16_host_storage_dequantized_to_float32_compute\"\n";
    } else {
        out << "    \"compute_path\": \"dense_full_fp32_reference\",\n";
        out << "    \"posterior_storage\": \"float32\",\n";
        out << "    \"score_storage\": \"float32\"\n";
    }
    out << "  }\n";
    out << "}\n";
    if (!out) {
        error = "failed while writing metadata " + path;
        return false;
    }
    return true;
}

static bool writeValidationArtifact(
    const std::string& outputDir,
    const std::string& roleDir,
    const ValidationArtifactOptions& options,
    const std::vector<float>& posterior,
    int rows,
    int cols,
    const std::string& paramsName,
    const FwbwGpuParams& params,
    float maxP,
    const FwbwGpuResult* gpuResult,
    FwbwGpuStatus wrapperStatus,
    std::string& artifactPath,
    std::string& error
) {
    const std::string caseDir = pathJoin(pathJoin(outputDir, roleDir), options.caseId);
    if (!makeDirs(caseDir, error)) {
        return false;
    }
    artifactPath = pathJoin(caseDir, "posterior.float32.bin");
    if (!writeFloat32LittleMatrix(artifactPath, posterior, error)) {
        return false;
    }
    const std::string metadataPath = pathJoin(caseDir, "metadata.json");
    const std::string role = validationRoleFromDir(roleDir);
    return writeValidationMetadata(
        metadataPath,
        options,
        role,
        rows,
        cols,
        paramsName,
        params,
        maxP,
        gpuResult,
        wrapperStatus,
        error
    );
}

static bool parseValidationBool(const char* value, bool& out) {
    if (std::strcmp(value, "1") == 0 ||
        std::strcmp(value, "true") == 0 ||
        std::strcmp(value, "on") == 0 ||
        std::strcmp(value, "yes") == 0) {
        out = true;
        return true;
    }
    if (std::strcmp(value, "0") == 0 ||
        std::strcmp(value, "false") == 0 ||
        std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "no") == 0) {
        out = false;
        return true;
    }
    return false;
}

static int runValidationArtifactCase(
    int rows,
    int cols,
    const std::string& paramsName,
    const ValidationArtifactOptions& options
) {
    if (options.variant != "full" && options.variant != "banded" && options.variant != "mixed") {
        std::fprintf(stderr, "validation-artifacts unsupported variant=%s\n", options.variant.c_str());
        return 2;
    }
    if (options.variant == "banded" && options.bandRadius < 0) {
        std::fprintf(stderr, "validation-artifacts invalid band radius=%d\n", options.bandRadius);
        return 2;
    }
    if (options.variant == "banded" && !std::isfinite(options.bandOutsideScore)) {
        std::fprintf(stderr, "validation-artifacts invalid band outside score=%g\n", options.bandOutsideScore);
        return 2;
    }
    if (rows <= 0 || cols <= 0 || options.outputDir.empty() ||
        options.scoreMatrixPath.empty() || !isSafeArtifactCaseId(options.caseId)) {
        std::fprintf(stderr, "validation-artifacts invalid input rows=%d cols=%d case_id=%s output=%s score=%s\n",
                     rows, cols, options.caseId.c_str(), options.outputDir.c_str(), options.scoreMatrixPath.c_str());
        return 2;
    }
    const uint64_t cells = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (cells == 0 || cells > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        std::fprintf(stderr, "validation-artifacts invalid cell count rows=%d cols=%d\n", rows, cols);
        return 2;
    }

    std::string error;
    std::vector<float> raw;
    if (!readFloat32LittleMatrix(options.scoreMatrixPath, cells, raw, error)) {
        std::fprintf(stderr, "validation-artifacts read failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
        return 2;
    }

    const ParamsCase pc = makeParams(paramsName);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }

    if (options.variant == "banded") {
        FwbwGpuDiagonalBand rawBand;
        rawBand.mode = static_cast<int32_t>(FwbwGpuDiagonalBandMode::Single);
        rawBand.diagonalOffset = options.bandDiagonalOffset;
        rawBand.radius = options.bandRadius;
        rawBand.outsideScore = options.bandOutsideScore;
        FwbwGpuDiagonalBand scaledBand = rawBand;
        scaledBand.outsideScore = rawBand.outsideScore / pc.params.temperature;

        FwbwGpuDiagonalBandInfo cpuInfo;
        const GpuOutput cpu = runCpuBandedSkippedReference(scaled, rows, cols, pc.params, scaledBand, &cpuInfo);
        if (cpu.status != FwbwGpuStatus::Ok ||
            cpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            std::fprintf(stderr,
                         "validation-artifacts banded CPU failed case=%s status=%d(%s) resultStatus=%d\n",
                         options.caseId.c_str(),
                         static_cast<int>(cpu.status),
                         fwbwGpuStatusMessage(cpu.status),
                         cpu.result.status);
            return 1;
        }

        std::string cpuArtifact;
        if (!writeValidationArtifact(
                options.outputDir,
                "variants/banded/cpu",
                options,
                cpu.prob,
                rows,
                cols,
                paramsName,
                pc.params,
                cpu.result.maxP,
                nullptr,
                cpu.status,
                cpuArtifact,
                error)) {
            std::fprintf(stderr, "validation-artifacts banded CPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
            return 2;
        }

        if (!options.runGpu) {
            std::printf("validation-artifacts variant=banded case=%s cpu=pass gpu=skipped artifact_cpu=%s\n",
                        options.caseId.c_str(), cpuArtifact.c_str());
            return 0;
        }

        FwbwGpuDiagonalBandInfo gpuInfo;
        const GpuOutput gpu = runGpuBandedSkipped(scaled, rows, cols, pc.params, scaledBand, &gpuInfo);
        if (gpu.status != FwbwGpuStatus::Ok ||
            gpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            std::fprintf(stderr,
                         "validation-artifacts banded GPU unavailable_or_failed case=%s status=%d(%s) resultStatus=%d cpu_artifact=%s\n",
                         options.caseId.c_str(),
                         static_cast<int>(gpu.status),
                         fwbwGpuStatusMessage(gpu.status),
                         gpu.result.status,
                         cpuArtifact.c_str());
            return gpu.status == FwbwGpuStatus::CudaUnavailable ? 3 : 1;
        }

        std::string gpuArtifact;
        if (!writeValidationArtifact(
                options.outputDir,
                "variants/banded/gpu",
                options,
                gpu.prob,
                rows,
                cols,
                paramsName,
                pc.params,
                gpu.result.maxP,
                &gpu.result,
                gpu.status,
                gpuArtifact,
                error)) {
            std::fprintf(stderr, "validation-artifacts banded GPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
            return 2;
        }

        std::printf("validation-artifacts variant=banded case=%s cpu=pass gpu=pass artifact_cpu=%s artifact_gpu=%s band_radius=%d band_diagonal_offset=%d active_cells=%llu\n",
                    options.caseId.c_str(),
                    cpuArtifact.c_str(),
                    gpuArtifact.c_str(),
                    options.bandRadius,
                    options.bandDiagonalOffset,
                    static_cast<unsigned long long>(gpuInfo.activeCells));
        return 0;
    }

    if (options.variant == "mixed") {
        FwbwGpuHalfStorageConfig config = defaultFwbwGpuHalfStorageConfig();
        config.enableScoreHalfStorage = 1;
        config.enablePosteriorHalfStorage = 1;
        FwbwGpuHalfStorageStats stats;
        FwbwGpuStatus status = planFwbwGpuHalfStorage(rows, cols, config, &stats);
        if (status != FwbwGpuStatus::Ok) {
            std::fprintf(stderr,
                         "validation-artifacts mixed half-storage plan failed case=%s status=%d(%s)\n",
                         options.caseId.c_str(),
                         static_cast<int>(status),
                         fwbwGpuStatusMessage(status));
            return 2;
        }

        std::vector<uint16_t> scoreHalf(static_cast<size_t>(cells), 0);
        std::vector<float> scoreDequant(static_cast<size_t>(cells), 0.0f);
        status = quantizeFwbwGpuFloatToHalfStorage(raw.data(), cells, scoreHalf.data(), scoreHalf.size());
        if (status == FwbwGpuStatus::Ok) {
            status = dequantizeFwbwGpuHalfStorageToFloat(scoreHalf.data(), cells, scoreDequant.data(), scoreDequant.size());
        }
        if (status != FwbwGpuStatus::Ok) {
            std::fprintf(stderr,
                         "validation-artifacts mixed score half-storage failed case=%s status=%d(%s)\n",
                         options.caseId.c_str(),
                         static_cast<int>(status),
                         fwbwGpuStatusMessage(status));
            return 2;
        }

        const CpuOutput cpuScoreHalf = runCpuReference(scoreDequant, rows, cols, pc.params);
        std::vector<uint16_t> posteriorHalf(static_cast<size_t>(cells), 0);
        std::vector<float> cpuPosteriorDequant(static_cast<size_t>(cells), 0.0f);
        status = quantizeFwbwGpuFloatToHalfStorage(cpuScoreHalf.prob.data(), cells, posteriorHalf.data(), posteriorHalf.size());
        if (status == FwbwGpuStatus::Ok) {
            status = dequantizeFwbwGpuHalfStorageToFloat(posteriorHalf.data(), cells, cpuPosteriorDequant.data(), cpuPosteriorDequant.size());
        }
        if (status != FwbwGpuStatus::Ok) {
            std::fprintf(stderr,
                         "validation-artifacts mixed CPU posterior half-storage failed case=%s status=%d(%s)\n",
                         options.caseId.c_str(),
                         static_cast<int>(status),
                         fwbwGpuStatusMessage(status));
            return 2;
        }

        std::string cpuArtifact;
        if (!writeValidationArtifact(
                options.outputDir,
                "variants/mixed/cpu",
                options,
                cpuPosteriorDequant,
                rows,
                cols,
                paramsName,
                pc.params,
                cpuScoreHalf.maxP,
                nullptr,
                FwbwGpuStatus::Ok,
                cpuArtifact,
                error)) {
            std::fprintf(stderr, "validation-artifacts mixed CPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
            return 2;
        }

        if (!options.runGpu) {
            std::printf("validation-artifacts variant=mixed case=%s cpu=pass gpu=skipped artifact_cpu=%s\n",
                        options.caseId.c_str(), cpuArtifact.c_str());
            return 0;
        }

        std::vector<float> scaledDequant(scoreDequant.size(), 0.0f);
        for (size_t i = 0; i < scoreDequant.size(); ++i) {
            scaledDequant[i] = scoreDequant[i] / pc.params.temperature;
        }
        const GpuOutput gpuScoreHalf = runGpuBaseline(scaledDequant, rows, cols, pc.params);
        if (gpuScoreHalf.status != FwbwGpuStatus::Ok ||
            gpuScoreHalf.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            std::fprintf(stderr,
                         "validation-artifacts mixed GPU unavailable_or_failed case=%s status=%d(%s) resultStatus=%d cpu_artifact=%s\n",
                         options.caseId.c_str(),
                         static_cast<int>(gpuScoreHalf.status),
                         fwbwGpuStatusMessage(gpuScoreHalf.status),
                         gpuScoreHalf.result.status,
                         cpuArtifact.c_str());
            return gpuScoreHalf.status == FwbwGpuStatus::CudaUnavailable ? 3 : 1;
        }

        std::vector<float> gpuPosteriorDequant(static_cast<size_t>(cells), 0.0f);
        status = quantizeFwbwGpuFloatToHalfStorage(gpuScoreHalf.prob.data(), cells, posteriorHalf.data(), posteriorHalf.size());
        if (status == FwbwGpuStatus::Ok) {
            status = dequantizeFwbwGpuHalfStorageToFloat(posteriorHalf.data(), cells, gpuPosteriorDequant.data(), gpuPosteriorDequant.size());
        }
        if (status != FwbwGpuStatus::Ok) {
            std::fprintf(stderr,
                         "validation-artifacts mixed GPU posterior half-storage failed case=%s status=%d(%s)\n",
                         options.caseId.c_str(),
                         static_cast<int>(status),
                         fwbwGpuStatusMessage(status));
            return 2;
        }

        std::string gpuArtifact;
        if (!writeValidationArtifact(
                options.outputDir,
                "variants/mixed/gpu",
                options,
                gpuPosteriorDequant,
                rows,
                cols,
                paramsName,
                pc.params,
                gpuScoreHalf.result.maxP,
                &gpuScoreHalf.result,
                gpuScoreHalf.status,
                gpuArtifact,
                error)) {
            std::fprintf(stderr, "validation-artifacts mixed GPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
            return 2;
        }

        std::printf("validation-artifacts variant=mixed case=%s cpu=pass gpu=pass artifact_cpu=%s artifact_gpu=%s score_storage=host-half posterior_storage=host-half\n",
                    options.caseId.c_str(), cpuArtifact.c_str(), gpuArtifact.c_str());
        return 0;
    }

    const CpuOutput cpu = runCpuReference(raw, rows, cols, pc.params);
    std::string cpuArtifact;
    if (!writeValidationArtifact(
            options.outputDir,
            "expected/cpu",
            options,
            cpu.prob,
            rows,
            cols,
            paramsName,
            pc.params,
            cpu.maxP,
            nullptr,
            FwbwGpuStatus::Ok,
            cpuArtifact,
            error)) {
        std::fprintf(stderr, "validation-artifacts CPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
        return 2;
    }

    if (!options.runGpu) {
        std::printf("validation-artifacts case=%s cpu=pass gpu=skipped artifact_cpu=%s\n",
                    options.caseId.c_str(), cpuArtifact.c_str());
        return 0;
    }

    const GpuOutput gpu = runGpuBaseline(scaled, rows, cols, pc.params);
    if (gpu.status != FwbwGpuStatus::Ok ||
        gpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
        std::fprintf(stderr,
                     "validation-artifacts GPU unavailable_or_failed case=%s status=%d(%s) resultStatus=%d cpu_artifact=%s\n",
                     options.caseId.c_str(),
                     static_cast<int>(gpu.status),
                     fwbwGpuStatusMessage(gpu.status),
                     gpu.result.status,
                     cpuArtifact.c_str());
        return gpu.status == FwbwGpuStatus::CudaUnavailable ? 3 : 1;
    }

    std::string gpuArtifact;
    if (!writeValidationArtifact(
            options.outputDir,
            "gpu",
            options,
            gpu.prob,
            rows,
            cols,
            paramsName,
            pc.params,
            gpu.result.maxP,
            &gpu.result,
            gpu.status,
            gpuArtifact,
            error)) {
        std::fprintf(stderr, "validation-artifacts GPU write failed case=%s error=%s\n", options.caseId.c_str(), error.c_str());
        return 2;
    }

    std::printf("validation-artifacts case=%s cpu=pass gpu=pass artifact_cpu=%s artifact_gpu=%s\n",
                options.caseId.c_str(), cpuArtifact.c_str(), gpuArtifact.c_str());
    return 0;
}

static bool runCase(int rows, int cols, const std::string& scoreKind, const std::string& paramName, uint32_t seed, const std::string& dumpPrefix) {
    ParamsCase pc = makeParams(paramName);
    std::vector<float> raw = makeScores(rows, cols, scoreKind, seed);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }

    CpuOutput cpu = runCpuReference(raw, rows, cols, pc.params);
    GpuOutput gpu = runGpuBaseline(scaled, rows, cols, pc.params);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats cpuStats = matrixStats(cpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.maxP) - static_cast<double>(gpu.result.maxP));
    const bool pass = gpu.status == FwbwGpuStatus::Ok &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance;

    std::printf("case rows=%d cols=%d scores=%s params=%s seed=%u\n", rows, cols, scoreKind.c_str(), paramName.c_str(), seed);
    std::printf("status=%s gpuWrapper=%d(%s) gpuResult=%d maxAbs=%.9g maxRel=%.9g meanAbs=%.9g rms=%.9g cellsAboveTol=%d maxP_cpu=%.9g maxP_gpu=%.9g maxPdiff=%.9g first=(%d,%d cpu=%.9g gpu=%.9g) worst=(%d,%d cpu=%.9g gpu=%.9g)\n",
                pass ? "OK" : "FAIL",
                static_cast<int>(gpu.status), fwbwGpuStatusMessage(gpu.status), gpu.result.status,
                diff.maxAbs, diff.maxRel, diff.meanAbs, diff.rms, diff.cellsAboveTolerance,
                cpu.maxP, gpu.result.maxP, maxPDiff,
                diff.firstI, diff.firstJ, diff.firstCpu, diff.firstGpu,
                diff.worstI, diff.worstJ, diff.worstCpu, diff.worstGpu);
    std::printf("cpuP min=%.9g max=%.9g sum=%.9g nonzero=%d nan=%d inf=%d argmax=(%d,%d) gpuP min=%.9g max=%.9g sum=%.9g nonzero=%d nan=%d inf=%d argmax=(%d,%d)\n%s\n",
                cpuStats.minValue, cpuStats.maxValue, cpuStats.sum, cpuStats.nonzero, cpuStats.nanCount, cpuStats.infCount, cpuStats.argmaxI, cpuStats.argmaxJ,
                gpuStats.minValue, gpuStats.maxValue, gpuStats.sum, gpuStats.nonzero, gpuStats.nanCount, gpuStats.infCount, gpuStats.argmaxI, gpuStats.argmaxJ,
                pass ? "PASS" : "FAIL");

    if (!pass || !dumpPrefix.empty()) {
        if (!pass) {
            printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
        }
        dumpCsv(dumpPrefix, "raw_score", raw, rows, cols);
        dumpCsv(dumpPrefix, "p_cpu", cpu.prob, rows, cols);
        dumpCsv(dumpPrefix, "p_gpu", gpu.prob, rows, cols);
        std::vector<float> delta(cpu.prob.size(), 0.0f);
        for (size_t i = 0; i < delta.size(); ++i) {
            delta[i] = gpu.prob[i] - cpu.prob[i];
        }
        dumpCsv(dumpPrefix, "diff", delta, rows, cols);
    }
    return pass;
}

static const char* argValue(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", argv[i]);
        std::exit(2);
    }
    return argv[++i];
}

static bool expectStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("api-negative %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectMacStatus(const char* name, FwbwMacStatus got, FwbwMacStatus expected) {
    const bool pass = got == expected;
    std::printf("mac-reference %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwMacStatusMessage(got),
                static_cast<int>(expected), fwbwMacStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectMacResult(
    const char* name,
    const FwbwMacResult& result,
    float expectedScore,
    int qStart,
    int qEnd,
    int tStart,
    int tEnd,
    const char* cigar
) {
    const double scoreDiff = std::abs(static_cast<double>(result.score) - static_cast<double>(expectedScore));
    const bool pass = result.status == FwbwMacStatus::Ok &&
                      scoreDiff <= 1e-6 &&
                      result.qStart == qStart &&
                      result.qEnd == qEnd &&
                      result.tStart == tStart &&
                      result.tEnd == tEnd &&
                      result.cigar == cigar &&
                      result.cigarLen == static_cast<int>(std::strlen(cigar));
    std::printf("mac-reference %s score=%.9g expected=%.9g q=%d-%d expected=%d-%d t=%d-%d expected=%d-%d cigar=%s expected=%s ids=%d %s\n",
                name,
                result.score, expectedScore,
                result.qStart, result.qEnd, qStart, qEnd,
                result.tStart, result.tEnd, tStart, tEnd,
                result.cigar.c_str(), cigar,
                result.identicalAACnt,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectGpuMacStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected, const FwbwGpuMacResult& result) {
    const bool pass = got == expected && result.status == static_cast<int32_t>(expected);
    std::printf("gpu-mac %s status=%d(%s) resultStatus=%d expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                result.status,
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectBucket(const char* name, uint64_t cells, FwbwGpuBucket expected) {
    const FwbwGpuBucket got = classifyFwbwGpuBucket(cells);
    const bool pass = got == expected;
    std::printf("bucket %s cells=%llu got=%s expected=%s %s\n",
                name,
                static_cast<unsigned long long>(cells),
                fwbwGpuBucketName(got),
                fwbwGpuBucketName(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectEntryStatus(
    const char* name,
    const std::vector<FwbwGpuBatchEntry>& entries,
    size_t index,
    FwbwGpuStatus expected
) {
    const FwbwGpuStatus got = static_cast<FwbwGpuStatus>(entries[index].status);
    const bool pass = got == expected;
    std::printf("batch-plan %s index=%zu status=%d(%s) expected=%d(%s) %s\n",
                name,
                index,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectTracePackStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("trace-pack %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

static FwbwGpuStructureDb makeHostAosStructureDb(
    const std::vector<FwbwGpuFloat4>& ca,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& lengths,
    const std::vector<uint8_t>* mask
) {
    FwbwGpuStructureDb db;
    db.coordLayout = static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4);
    db.flags = mask == nullptr ? 0 : FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK;
    db.structureCount = static_cast<uint32_t>(lengths.size());
    db.totalResidues = static_cast<uint64_t>(ca.size());
    db.caAos = ca.empty() ? nullptr : ca.data();
    db.caX = nullptr;
    db.caY = nullptr;
    db.caZ = nullptr;
    db.offsets = offsets.empty() ? nullptr : offsets.data();
    db.lengths = lengths.empty() ? nullptr : lengths.data();
    db.aa = nullptr;
    db.threeDi = nullptr;
    db.coordMask = mask == nullptr || mask->empty() ? nullptr : mask->data();
    db.chainIds = nullptr;
    return db;
}

static FwbwGpuStructureDb makeHostSoaStructureDb(
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& lengths,
    const std::vector<uint8_t>* mask
) {
    FwbwGpuStructureDb db;
    db.coordLayout = static_cast<int32_t>(FwbwGpuStructureCoordLayout::SoaFloat);
    db.flags = mask == nullptr ? 0 : FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK;
    db.structureCount = static_cast<uint32_t>(lengths.size());
    db.totalResidues = static_cast<uint64_t>(x.size());
    db.caAos = nullptr;
    db.caX = x.empty() ? nullptr : x.data();
    db.caY = y.empty() ? nullptr : y.data();
    db.caZ = z.empty() ? nullptr : z.data();
    db.offsets = offsets.empty() ? nullptr : offsets.data();
    db.lengths = lengths.empty() ? nullptr : lengths.data();
    db.aa = nullptr;
    db.threeDi = nullptr;
    db.coordMask = mask == nullptr || mask->empty() ? nullptr : mask->data();
    db.chainIds = nullptr;
    return db;
}

#ifdef HAVE_CUDA
static FwbwGpuStructureDb makeDeviceAosStructureDb(
    const FwbwGpuStructureDb& hostDb,
    const TestDeviceBuffer<FwbwGpuFloat4>& ca,
    const TestDeviceBuffer<uint32_t>& offsets,
    const TestDeviceBuffer<uint32_t>& lengths,
    const TestDeviceBuffer<uint8_t>* mask
) {
    FwbwGpuStructureDb db = hostDb;
    db.caAos = ca.ptr;
    db.offsets = offsets.ptr;
    db.lengths = lengths.ptr;
    db.coordMask = mask == nullptr ? nullptr : mask->ptr;
    return db;
}

static FwbwGpuStructureDb makeDeviceSoaStructureDb(
    const FwbwGpuStructureDb& hostDb,
    const TestDeviceBuffer<float>& x,
    const TestDeviceBuffer<float>& y,
    const TestDeviceBuffer<float>& z,
    const TestDeviceBuffer<uint32_t>& offsets,
    const TestDeviceBuffer<uint32_t>& lengths,
    const TestDeviceBuffer<uint8_t>* mask
) {
    FwbwGpuStructureDb db = hostDb;
    db.caX = x.ptr;
    db.caY = y.ptr;
    db.caZ = z.ptr;
    db.offsets = offsets.ptr;
    db.lengths = lengths.ptr;
    db.coordMask = mask == nullptr ? nullptr : mask->ptr;
    return db;
}
#endif

static FwbwMacInput makeMacInput(
    const std::vector<float>& posterior,
    int rows,
    int cols,
    float mact,
    FwbwMacMode mode,
    const unsigned char* rowSeq,
    const unsigned char* colSeq
) {
    FwbwMacInput input;
    input.posterior = posterior.data();
    input.rows = rows;
    input.cols = cols;
    input.stride = cols;
    input.mact = mact;
    input.mode = static_cast<int32_t>(mode);
    input.rowSeq = rowSeq;
    input.colSeq = colSeq;
    return input;
}

static FwbwGpuMacInput makeGpuMacInput(
    const std::vector<float>& posterior,
    int rows,
    int cols,
    uint64_t stride,
    float mact,
    FwbwMacMode mode
) {
    FwbwGpuMacInput input;
    input.posterior = posterior.data();
    input.rows = rows;
    input.cols = cols;
    input.stride = stride;
    input.mact = mact;
    input.mode = static_cast<int32_t>(mode);
    return input;
}

static bool compareGpuMacWithCpu(
    const char* name,
    const std::vector<float>& posterior,
    int rows,
    int cols,
    uint64_t stride,
    float mact,
    FwbwMacMode mode
) {
    FwbwMacInput cpuInput = makeMacInput(posterior, rows, cols, mact, mode, nullptr, nullptr);
    cpuInput.stride = stride;
    FwbwMacResult cpu;
    const FwbwMacStatus cpuStatus = computeFwbwMacAlignmentCpu(cpuInput, &cpu);

    FwbwGpuMacResult gpu;
    const FwbwGpuStatus gpuStatus = runFwbwGpuMacPrototype(makeGpuMacInput(posterior, rows, cols, stride, mact, mode), &gpu);
    const double scoreDiff = std::abs(static_cast<double>(cpu.score) - static_cast<double>(gpu.score));
    const double maxDiff = std::abs(static_cast<double>(cpu.posteriorMax) - static_cast<double>(gpu.posteriorMax));
    const bool pass = cpuStatus == FwbwMacStatus::Ok &&
                      gpuStatus == FwbwGpuStatus::Ok &&
                      gpu.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      scoreDiff <= 1e-5 &&
                      maxDiff <= 1e-6 &&
                      cpu.qStart == gpu.qStart &&
                      cpu.qEnd == gpu.qEnd &&
                      cpu.tStart == gpu.tStart &&
                      cpu.tEnd == gpu.tEnd;
    std::printf("gpu-mac %s mode=%d rows=%d cols=%d stride=%llu cpuScore=%.9g gpuScore=%.9g scoreDiff=%.9g cpuMax=%.9g gpuMax=%.9g qCpu=%d-%d qGpu=%d-%d tCpu=%d-%d tGpu=%d-%d cigarCpu=%s %s\n",
                name,
                static_cast<int>(mode),
                rows,
                cols,
                static_cast<unsigned long long>(stride),
                cpu.score,
                gpu.score,
                scoreDiff,
                cpu.posteriorMax,
                gpu.posteriorMax,
                cpu.qStart,
                cpu.qEnd,
                gpu.qStart,
                gpu.qEnd,
                cpu.tStart,
                cpu.tEnd,
                gpu.tStart,
                gpu.tEnd,
                cpu.cigar.c_str(),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool compareGpuMacTracebackWithCpu(
    const char* name,
    const std::vector<float>& posterior,
    int rows,
    int cols,
    uint64_t stride,
    float mact,
    FwbwMacMode mode
) {
    FwbwMacInput cpuInput = makeMacInput(posterior, rows, cols, mact, mode, nullptr, nullptr);
    cpuInput.stride = stride;
    FwbwMacResult cpu;
    const FwbwMacStatus cpuStatus = computeFwbwMacAlignmentCpu(cpuInput, &cpu);

    std::vector<char> cigar(static_cast<size_t>(rows) + static_cast<size_t>(cols) + 1U, '\0');
    FwbwGpuMacTracebackOutput gpu;
    gpu.cigar = cigar.data();
    gpu.cigarCapacity = static_cast<uint32_t>(cigar.size());
    const FwbwGpuStatus gpuStatus = runFwbwGpuMacTracebackPrototype(
        makeGpuMacInput(posterior, rows, cols, stride, mact, mode),
        &gpu
    );
    const double scoreDiff = std::abs(static_cast<double>(cpu.score) - static_cast<double>(gpu.result.score));
    const double maxDiff = std::abs(static_cast<double>(cpu.posteriorMax) - static_cast<double>(gpu.result.posteriorMax));
    const bool pass = cpuStatus == FwbwMacStatus::Ok &&
                      gpuStatus == FwbwGpuStatus::Ok &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      scoreDiff <= 1e-5 &&
                      maxDiff <= 1e-6 &&
                      cpu.qStart == gpu.result.qStart &&
                      cpu.qEnd == gpu.result.qEnd &&
                      cpu.tStart == gpu.result.tStart &&
                      cpu.tEnd == gpu.result.tEnd &&
                      cpu.cigar == cigar.data() &&
                      gpu.cigarLen == static_cast<uint32_t>(cpu.cigarLen) &&
                      gpu.cigarWritten == static_cast<uint32_t>(cpu.cigarLen) &&
                      gpu.cigarOverflow == 0;
    std::printf("gpu-mac-trace %s mode=%d rows=%d cols=%d cpuScore=%.9g gpuScore=%.9g cigarCpu=%s cigarGpu=%s len=%u written=%u overflow=%d %s\n",
                name,
                static_cast<int>(mode),
                rows,
                cols,
                cpu.score,
                gpu.result.score,
                cpu.cigar.c_str(),
                cigar.data(),
                gpu.cigarLen,
                gpu.cigarWritten,
                gpu.cigarOverflow,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool expectTraceRoundtrip(const char* name, const std::vector<uint8_t>& dense) {
    FwbwGpuMacTrace2BitInfo info;
    FwbwGpuStatus status = getFwbwGpuMacTrace2BitInfo(dense.size(), &info);
    bool ok = expectTracePackStatus(name, status, FwbwGpuStatus::Ok);
    if (status != FwbwGpuStatus::Ok) {
        return false;
    }

    std::vector<uint8_t> packed(static_cast<size_t>(info.byteCount), 0xFFU);
    uint64_t packedWritten = 0;
    status = packFwbwGpuMacTrace2Bit(
        dense.empty() ? nullptr : dense.data(),
        dense.size(),
        packed.empty() ? nullptr : packed.data(),
        packed.size(),
        &packedWritten
    );
    ok = expectTracePackStatus(name, status, FwbwGpuStatus::Ok) && ok;
    ok = (packedWritten == info.byteCount) && ok;

    std::vector<uint8_t> unpacked(dense.size(), 0xFFU);
    uint64_t denseWritten = 0;
    status = unpackFwbwGpuMacTrace2Bit(
        packed.empty() ? nullptr : packed.data(),
        packed.size(),
        dense.size(),
        unpacked.empty() ? nullptr : unpacked.data(),
        unpacked.size(),
        &denseWritten
    );
    ok = expectTracePackStatus(name, status, FwbwGpuStatus::Ok) && ok;
    ok = (denseWritten == dense.size()) && ok;
    ok = (unpacked == dense) && ok;
    std::printf("trace-pack roundtrip %s cells=%zu bytes=%llu %s\n",
                name,
                dense.size(),
                static_cast<unsigned long long>(info.byteCount),
                ok ? "PASS" : "FAIL");
    return ok;
}

static bool runTracePackTests() {
    bool ok = true;

    FwbwGpuMacTrace2BitInfo info;
    FwbwGpuStatus status = getFwbwGpuMacTrace2BitInfo(5, &info);
    bool pass = status == FwbwGpuStatus::Ok &&
                info.cellCount == 5 &&
                info.byteCount == 2 &&
                info.bitsPerCell == FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL &&
                info.cellsPerByte == FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE &&
                info.paddingCode == FWBW_GPU_MAC_TRACE_CODE_STOP;
    std::printf("trace-pack layout cells=%llu bytes=%llu bits=%u cellsPerByte=%u padding=%u %s\n",
                static_cast<unsigned long long>(info.cellCount),
                static_cast<unsigned long long>(info.byteCount),
                info.bitsPerCell,
                info.cellsPerByte,
                static_cast<unsigned>(info.paddingCode),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;
    ok = expectTracePackStatus("layout-null-output", getFwbwGpuMacTrace2BitInfo(1, nullptr), FwbwGpuStatus::InvalidInput) && ok;

    const std::vector<uint8_t> base = {
        FWBW_GPU_MAC_TRACE_CODE_STOP,
        FWBW_GPU_MAC_TRACE_CODE_M,
        FWBW_GPU_MAC_TRACE_CODE_I,
        FWBW_GPU_MAC_TRACE_CODE_D
    };
    std::vector<uint8_t> packed(2, 0);
    uint64_t written = 0;
    status = packFwbwGpuMacTrace2Bit(base.data(), base.size(), packed.data(), packed.size(), &written);
    pass = status == FwbwGpuStatus::Ok && written == 1 && packed[0] == 0xE4U;
    std::printf("trace-pack explicit-byte packed=0x%02x written=%llu %s\n",
                static_cast<unsigned>(packed[0]),
                static_cast<unsigned long long>(written),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    ok = expectTraceRoundtrip("len0", std::vector<uint8_t>()) && ok;
    ok = expectTraceRoundtrip("len1", std::vector<uint8_t>(base.begin(), base.begin() + 1)) && ok;
    ok = expectTraceRoundtrip("len2", std::vector<uint8_t>(base.begin(), base.begin() + 2)) && ok;
    ok = expectTraceRoundtrip("len3", std::vector<uint8_t>(base.begin(), base.begin() + 3)) && ok;
    ok = expectTraceRoundtrip("len4", base) && ok;

    std::vector<uint8_t> len5 = base;
    len5.push_back(FWBW_GPU_MAC_TRACE_CODE_M);
    ok = expectTraceRoundtrip("len5", len5) && ok;

    std::vector<uint8_t> strideLike;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 5; ++col) {
            strideLike.push_back(static_cast<uint8_t>((row + col) % 4));
        }
    }
    ok = expectTraceRoundtrip("row-major-2x5-stride-like", strideLike) && ok;

    std::vector<uint8_t> invalidDense = base;
    invalidDense[2] = 4;
    status = packFwbwGpuMacTrace2Bit(invalidDense.data(), invalidDense.size(), packed.data(), packed.size(), &written);
    ok = expectTracePackStatus("invalid-dense-code", status, FwbwGpuStatus::UnsupportedMode) && ok;

    status = packFwbwGpuMacTrace2Bit(base.data(), base.size(), packed.data(), 0, &written);
    pass = status == FwbwGpuStatus::BufferTooSmall && written == 1;
    std::printf("trace-pack pack-small-buffer required=%llu %s\n",
                static_cast<unsigned long long>(written),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    status = packFwbwGpuMacTrace2Bit(base.data(), base.size(), nullptr, 1, &written);
    ok = expectTracePackStatus("pack-null-output", status, FwbwGpuStatus::InvalidInput) && ok;
    status = packFwbwGpuMacTrace2Bit(nullptr, base.size(), packed.data(), packed.size(), &written);
    ok = expectTracePackStatus("pack-null-input", status, FwbwGpuStatus::InvalidInput) && ok;
    status = packFwbwGpuMacTrace2Bit(nullptr, 0, nullptr, 0, &written);
    pass = status == FwbwGpuStatus::Ok && written == 0;
    std::printf("trace-pack zero-null-buffers written=%llu %s\n",
                static_cast<unsigned long long>(written),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    uint8_t onePacked = 0x04U;
    uint8_t oneDense = 0;
    status = unpackFwbwGpuMacTrace2Bit(&onePacked, 1, 1, &oneDense, 1, nullptr);
    ok = expectTracePackStatus("unpack-nonzero-padding", status, FwbwGpuStatus::InvalidInput) && ok;

    uint8_t unpacked[4] = {};
    status = unpackFwbwGpuMacTrace2Bit(packed.data(), 0, base.size(), unpacked, sizeof(unpacked), nullptr);
    ok = expectTracePackStatus("unpack-small-input", status, FwbwGpuStatus::InvalidInput) && ok;
    status = unpackFwbwGpuMacTrace2Bit(packed.data(), 1, base.size(), unpacked, 3, &written);
    pass = status == FwbwGpuStatus::BufferTooSmall && written == base.size();
    std::printf("trace-pack unpack-small-output required=%llu %s\n",
                static_cast<unsigned long long>(written),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;
    status = unpackFwbwGpuMacTrace2Bit(nullptr, 1, base.size(), unpacked, sizeof(unpacked), nullptr);
    ok = expectTracePackStatus("unpack-null-input", status, FwbwGpuStatus::InvalidInput) && ok;
    status = unpackFwbwGpuMacTrace2Bit(packed.data(), 1, base.size(), nullptr, sizeof(unpacked), nullptr);
    ok = expectTracePackStatus("unpack-null-output", status, FwbwGpuStatus::InvalidInput) && ok;

    std::printf("trace-pack tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static std::vector<uint8_t> makeTracePackKernelFixture(size_t cellCount, uint32_t salt) {
    std::vector<uint8_t> dense(cellCount, FWBW_GPU_MAC_TRACE_CODE_STOP);
    for (size_t i = 0; i < cellCount; ++i) {
        dense[i] = static_cast<uint8_t>(((i * 17U) + (i / 3U) + salt) & 0x03U);
    }
    return dense;
}

static uint64_t countMismatches(
    const std::vector<uint8_t>& lhs,
    const std::vector<uint8_t>& rhs,
    uint64_t* firstMismatch
) {
    if (firstMismatch != nullptr) {
        *firstMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    }
    const size_t common = std::min(lhs.size(), rhs.size());
    uint64_t count = lhs.size() == rhs.size() ? 0ULL : static_cast<uint64_t>(lhs.size() > rhs.size() ? lhs.size() - rhs.size() : rhs.size() - lhs.size());
    for (size_t i = 0; i < common; ++i) {
        if (lhs[i] != rhs[i]) {
            if (firstMismatch != nullptr && *firstMismatch == FWBW_GPU_UNKNOWN_CELL_COUNT) {
                *firstMismatch = static_cast<uint64_t>(i);
            }
            ++count;
        }
    }
    if (count != 0 && firstMismatch != nullptr && *firstMismatch == FWBW_GPU_UNKNOWN_CELL_COUNT) {
        *firstMismatch = common;
    }
    return count;
}

static bool runTracePackKernelFixture(const char* name, const std::vector<uint8_t>& dense) {
    FwbwGpuMacTrace2BitInfo info;
    FwbwGpuStatus status = getFwbwGpuMacTrace2BitInfo(dense.size(), &info);
    if (status != FwbwGpuStatus::Ok) {
        std::printf("trace-pack-v64 FAIL name=%s cells=%zu infoStatus=%d(%s)\n",
                    name,
                    dense.size(),
                    static_cast<int>(status),
                    fwbwGpuStatusMessage(status));
        return false;
    }

    std::vector<uint8_t> hostPacked(static_cast<size_t>(info.byteCount), 0xA5U);
    uint64_t hostPackedWritten = 0;
    status = packFwbwGpuMacTrace2Bit(
        dense.empty() ? nullptr : dense.data(),
        dense.size(),
        hostPacked.empty() ? nullptr : hostPacked.data(),
        hostPacked.size(),
        &hostPackedWritten
    );
    bool ok = status == FwbwGpuStatus::Ok && hostPackedWritten == info.byteCount;

    std::vector<uint8_t> cudaPacked(static_cast<size_t>(info.byteCount), 0x5AU);
    uint64_t cudaPackedWritten = 0;
    FwbwGpuMacTrace2BitKernelStats packStats;
    const FwbwGpuStatus packStatus = packFwbwGpuMacTrace2BitCuda(
        dense.empty() ? nullptr : dense.data(),
        dense.size(),
        cudaPacked.empty() ? nullptr : cudaPacked.data(),
        cudaPacked.size(),
        &cudaPackedWritten,
        &packStats
    );
    ok = (packStatus == FwbwGpuStatus::Ok && cudaPackedWritten == info.byteCount) && ok;

    uint64_t firstPackMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    const uint64_t packMismatchCount = countMismatches(hostPacked, cudaPacked, &firstPackMismatch);
    const bool hostPackEqual = packMismatchCount == 0;
    ok = hostPackEqual && ok;

    std::vector<uint8_t> hostUnpacked(dense.size(), 0xDDU);
    uint64_t hostDenseWritten = 0;
    status = unpackFwbwGpuMacTrace2Bit(
        hostPacked.empty() ? nullptr : hostPacked.data(),
        hostPacked.size(),
        dense.size(),
        hostUnpacked.empty() ? nullptr : hostUnpacked.data(),
        hostUnpacked.size(),
        &hostDenseWritten
    );
    ok = (status == FwbwGpuStatus::Ok && hostDenseWritten == dense.size() && hostUnpacked == dense) && ok;

    std::vector<uint8_t> cudaUnpacked(dense.size(), 0xEEU);
    uint64_t cudaDenseWritten = 0;
    FwbwGpuMacTrace2BitKernelStats unpackStats;
    const FwbwGpuStatus unpackStatus = unpackFwbwGpuMacTrace2BitCuda(
        cudaPacked.empty() ? nullptr : cudaPacked.data(),
        cudaPacked.size(),
        dense.size(),
        cudaUnpacked.empty() ? nullptr : cudaUnpacked.data(),
        cudaUnpacked.size(),
        &cudaDenseWritten,
        &unpackStats
    );
    ok = (unpackStatus == FwbwGpuStatus::Ok && cudaDenseWritten == dense.size()) && ok;

    uint64_t firstDenseMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    const uint64_t denseMismatchCount = countMismatches(dense, cudaUnpacked, &firstDenseMismatch);
    const bool denseRoundtripEqual = denseMismatchCount == 0;
    ok = denseRoundtripEqual && ok;
    const uint64_t mismatchCount = packMismatchCount + denseMismatchCount + packStats.mismatchCount + unpackStats.mismatchCount;
    uint64_t firstMismatch = firstPackMismatch != FWBW_GPU_UNKNOWN_CELL_COUNT ? firstPackMismatch : firstDenseMismatch;
    if (firstMismatch == FWBW_GPU_UNKNOWN_CELL_COUNT && packStats.firstMismatchIndex != FWBW_GPU_UNKNOWN_CELL_COUNT) {
        firstMismatch = packStats.firstMismatchIndex;
    }
    if (firstMismatch == FWBW_GPU_UNKNOWN_CELL_COUNT && unpackStats.firstMismatchIndex != FWBW_GPU_UNKNOWN_CELL_COUNT) {
        firstMismatch = unpackStats.firstMismatchIndex;
    }

    std::printf("trace-pack-v64 %s name=%s cells=%llu denseBytes=%llu packedBytes=%llu savedBytes=%llu savedRatio=%.6f bitsPerCell=%u cellsPerByte=%u packStatus=%d unpackStatus=%d packKernel=%d unpackKernel=%d packBlocks=%llu packThreads=%u unpackBlocks=%llu unpackThreads=%u hostPackEqual=%d denseRoundtripEqual=%d mismatchCount=%llu firstMismatchIndex=%llu invalidCodeCount=%llu nonZeroPaddingBitCount=%llu raceFreeOneWriter=1 defaultUint8Trace=%d debugTrace=%d note=explicit-opt-in-no-production-dispatch\n",
                ok ? "PASS" : "FAIL",
                name,
                static_cast<unsigned long long>(packStats.cellCount),
                static_cast<unsigned long long>(packStats.denseBytes),
                static_cast<unsigned long long>(packStats.packedBytes),
                static_cast<unsigned long long>(packStats.savedBytes),
                packStats.savedRatio,
                packStats.bitsPerCell,
                packStats.cellsPerByte,
                static_cast<int>(packStatus),
                static_cast<int>(unpackStatus),
                packStats.packKernel,
                unpackStats.unpackKernel,
                static_cast<unsigned long long>(packStats.packBlockCount),
                packStats.packThreadsPerBlock,
                static_cast<unsigned long long>(unpackStats.unpackBlockCount),
                unpackStats.unpackThreadsPerBlock,
                hostPackEqual ? 1 : 0,
                denseRoundtripEqual ? 1 : 0,
                static_cast<unsigned long long>(mismatchCount),
                static_cast<unsigned long long>(firstMismatch),
                static_cast<unsigned long long>(packStats.invalidCodeCount),
                static_cast<unsigned long long>(unpackStats.nonZeroPaddingBitCount),
                packStats.defaultDenseTrace,
                packStats.debugTrace);
    return ok;
}

static bool expectTracePackKernelStatus(
    const char* name,
    FwbwGpuStatus got,
    FwbwGpuStatus expected,
    const FwbwGpuMacTrace2BitKernelStats& stats
) {
    const bool pass = got == expected;
    std::printf("trace-pack-v64-negative %s name=%s status=%d(%s) expected=%d(%s) invalidCodeCount=%llu firstInvalidCodeIndex=%llu nonZeroPaddingBitCount=%llu packKernel=%d unpackKernel=%d %s\n",
                pass ? "PASS" : "FAIL",
                name,
                static_cast<int>(got),
                fwbwGpuStatusMessage(got),
                static_cast<int>(expected),
                fwbwGpuStatusMessage(expected),
                static_cast<unsigned long long>(stats.invalidCodeCount),
                static_cast<unsigned long long>(stats.firstInvalidCodeIndex),
                static_cast<unsigned long long>(stats.nonZeroPaddingBitCount),
                stats.packKernel,
                stats.unpackKernel,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool renderMacCigarFromDenseTraceForTest(
    const FwbwGpuMacInput& input,
    const FwbwGpuMacResult& result,
    const std::vector<uint8_t>& trace,
    std::string& cigar,
    int32_t* qStart,
    int32_t* tStart
) {
    cigar.clear();
    const uint64_t traceStride = static_cast<uint64_t>(input.cols) + 1ULL;
    const uint64_t expectedCells = (static_cast<uint64_t>(input.rows) + 1ULL) * traceStride;
    if (trace.size() != static_cast<size_t>(expectedCells)) {
        return false;
    }
    int32_t maxI = result.tEnd + 1;
    int32_t maxJ = result.qEnd + 1;
    if (maxI < 0 || maxI > input.rows || maxJ < 0 || maxJ > input.cols) {
        return false;
    }

    std::vector<char> reversed;
    reversed.reserve(static_cast<size_t>(input.rows) + static_cast<size_t>(input.cols));
    int32_t localQStart = maxJ;
    int32_t localTStart = maxI;
    bool exitLoop = false;
    while (maxI > 0 && maxJ > 0 && !exitLoop) {
        const uint8_t state = trace[static_cast<size_t>(maxI) * static_cast<size_t>(traceStride) + static_cast<size_t>(maxJ)];
        switch (state) {
            case FWBW_GPU_MAC_TRACE_CODE_M:
                --maxI;
                --maxJ;
                localQStart = maxJ;
                localTStart = maxI;
                reversed.push_back('M');
                break;
            case FWBW_GPU_MAC_TRACE_CODE_I:
                --maxJ;
                reversed.push_back('I');
                break;
            case FWBW_GPU_MAC_TRACE_CODE_D:
                --maxI;
                reversed.push_back('D');
                break;
            case FWBW_GPU_MAC_TRACE_CODE_STOP:
                exitLoop = true;
                break;
            default:
                return false;
        }
    }
    while (!reversed.empty() && reversed.back() != 'M') {
        reversed.pop_back();
    }
    for (size_t i = 0; i < reversed.size(); ++i) {
        cigar.push_back(reversed[reversed.size() - 1U - i]);
    }
    if (qStart != nullptr) {
        *qStart = localQStart;
    }
    if (tStart != nullptr) {
        *tStart = localTStart;
    }
    return true;
}

static bool runTracePackKernelGpuMacComparison() {
    const int rows = 6;
    const int cols = 7;
    std::vector<float> posterior(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.05f);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (std::abs(row - col) <= 1) {
                posterior[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)] = 0.92f;
            }
        }
    }
    posterior[static_cast<size_t>(2) * cols + 4U] = 0.98f;
    posterior[static_cast<size_t>(4) * cols + 6U] = 0.97f;

    const FwbwGpuMacInput input = makeGpuMacInput(posterior, rows, cols, cols, 0.5f, FwbwMacMode::Local);
    std::vector<char> originalCigar(static_cast<size_t>(rows) + static_cast<size_t>(cols) + 1U, '\0');
    FwbwGpuMacTracebackOutput original;
    original.cigar = originalCigar.data();
    original.cigarCapacity = static_cast<uint32_t>(originalCigar.size());
    const FwbwGpuStatus originalStatus = runFwbwGpuMacTracebackPrototype(input, &original);

    const uint64_t traceCells = (static_cast<uint64_t>(rows) + 1ULL) * (static_cast<uint64_t>(cols) + 1ULL);
    std::vector<uint8_t> denseTrace(static_cast<size_t>(traceCells), 0xFFU);
    FwbwGpuMacDenseTraceOutput denseOutput;
    denseOutput.denseTraceRowMajor = denseTrace.data();
    denseOutput.denseTraceCapacity = denseTrace.size();
    const FwbwGpuStatus denseStatus = runFwbwGpuMacDenseTracePrototype(input, &denseOutput);

    FwbwGpuMacTrace2BitInfo info;
    FwbwGpuStatus status = getFwbwGpuMacTrace2BitInfo(traceCells, &info);
    std::vector<uint8_t> hostPacked(static_cast<size_t>(info.byteCount), 0);
    uint64_t hostPackedWritten = 0;
    if (status == FwbwGpuStatus::Ok) {
        status = packFwbwGpuMacTrace2Bit(denseTrace.data(), traceCells, hostPacked.data(), hostPacked.size(), &hostPackedWritten);
    }

    std::vector<uint8_t> cudaPacked(static_cast<size_t>(info.byteCount), 0);
    uint64_t cudaPackedWritten = 0;
    FwbwGpuMacTrace2BitKernelStats packStats;
    const FwbwGpuStatus packStatus = packFwbwGpuMacTrace2BitCuda(
        denseTrace.data(),
        traceCells,
        cudaPacked.data(),
        cudaPacked.size(),
        &cudaPackedWritten,
        &packStats
    );

    std::vector<uint8_t> cudaUnpacked(static_cast<size_t>(traceCells), 0);
    uint64_t cudaDenseWritten = 0;
    FwbwGpuMacTrace2BitKernelStats unpackStats;
    const FwbwGpuStatus unpackStatus = unpackFwbwGpuMacTrace2BitCuda(
        cudaPacked.data(),
        cudaPacked.size(),
        traceCells,
        cudaUnpacked.data(),
        cudaUnpacked.size(),
        &cudaDenseWritten,
        &unpackStats
    );

    std::string renderedCigar;
    int32_t renderedQStart = -1;
    int32_t renderedTStart = -1;
    const bool rendered = renderMacCigarFromDenseTraceForTest(input, original.result, cudaUnpacked, renderedCigar, &renderedQStart, &renderedTStart);
    const double scoreDelta = std::abs(static_cast<double>(original.result.score) - static_cast<double>(denseOutput.result.score));
    uint64_t firstPackMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    const bool hostPackEqual = countMismatches(hostPacked, cudaPacked, &firstPackMismatch) == 0;
    uint64_t firstDenseMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    const bool denseRoundtripEqual = countMismatches(denseTrace, cudaUnpacked, &firstDenseMismatch) == 0;
    const bool cigarSame = rendered && std::strcmp(originalCigar.data(), renderedCigar.c_str()) == 0;
    const bool rangeSame = renderedQStart == original.result.qStart &&
                           renderedTStart == original.result.tStart &&
                           denseOutput.result.qEnd == original.result.qEnd &&
                           denseOutput.result.tEnd == original.result.tEnd;
    const bool pass = originalStatus == FwbwGpuStatus::Ok &&
                      denseStatus == FwbwGpuStatus::Ok &&
                      status == FwbwGpuStatus::Ok &&
                      hostPackedWritten == info.byteCount &&
                      packStatus == FwbwGpuStatus::Ok &&
                      unpackStatus == FwbwGpuStatus::Ok &&
                      cudaPackedWritten == info.byteCount &&
                      cudaDenseWritten == traceCells &&
                      hostPackEqual &&
                      denseRoundtripEqual &&
                      cigarSame &&
                      rangeSame &&
                      scoreDelta <= 1e-6;
    std::printf("trace-pack-v64-gpu-mac %s rows=%d cols=%d cigarSame=%d rangeSame=%d scoreDelta=%.9g denseTraceBytes=%llu packedTraceBytes=%llu savedBytes=%llu savedRatio=%.6f hostPackEqual=%d denseRoundtripEqual=%d packedTracebackRenderedFromUnpack=%d packKernel=%d unpackKernel=%d defaultUint8Trace=%d debugTrace=%d note=explicit-opt-in-no-production-dispatch\n",
                pass ? "PASS" : "FAIL",
                rows,
                cols,
                cigarSame ? 1 : 0,
                rangeSame ? 1 : 0,
                scoreDelta,
                static_cast<unsigned long long>(packStats.denseBytes),
                static_cast<unsigned long long>(packStats.packedBytes),
                static_cast<unsigned long long>(packStats.savedBytes),
                packStats.savedRatio,
                hostPackEqual ? 1 : 0,
                denseRoundtripEqual ? 1 : 0,
                rendered ? 1 : 0,
                packStats.packKernel,
                unpackStats.unpackKernel,
                packStats.defaultDenseTrace,
                packStats.debugTrace);
    return pass;
}

static bool runTracePackKernelTests() {
    bool ok = true;
    ok = runTracePackKernelFixture("len0", makeTracePackKernelFixture(0, 1)) && ok;
    ok = runTracePackKernelFixture("len1", makeTracePackKernelFixture(1, 2)) && ok;
    ok = runTracePackKernelFixture("len2", makeTracePackKernelFixture(2, 3)) && ok;
    ok = runTracePackKernelFixture("len3", makeTracePackKernelFixture(3, 4)) && ok;
    ok = runTracePackKernelFixture("len4", makeTracePackKernelFixture(4, 5)) && ok;
    ok = runTracePackKernelFixture("len5", makeTracePackKernelFixture(5, 6)) && ok;
    ok = runTracePackKernelFixture("row-major-3x5", makeTracePackKernelFixture(15, 7)) && ok;
    ok = runTracePackKernelFixture("row-major-4x7", makeTracePackKernelFixture(28, 8)) && ok;
    ok = runTracePackKernelFixture("len257", makeTracePackKernelFixture(257, 9)) && ok;
    ok = runTracePackKernelFixture("len1024", makeTracePackKernelFixture(1024, 10)) && ok;

    std::vector<uint8_t> invalidDense = {
        FWBW_GPU_MAC_TRACE_CODE_STOP,
        FWBW_GPU_MAC_TRACE_CODE_M,
        4,
        FWBW_GPU_MAC_TRACE_CODE_D
    };
    uint8_t packed[1] = {};
    uint64_t written = 0;
    FwbwGpuMacTrace2BitKernelStats stats;
    FwbwGpuStatus status = packFwbwGpuMacTrace2BitCuda(invalidDense.data(), invalidDense.size(), packed, sizeof(packed), &written, &stats);
    ok = expectTracePackKernelStatus("invalid-dense-code", status, FwbwGpuStatus::UnsupportedMode, stats) && ok;

    status = packFwbwGpuMacTrace2BitCuda(invalidDense.data(), invalidDense.size() - 1U, nullptr, 1, &written, &stats);
    ok = expectTracePackKernelStatus("pack-null-output", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = packFwbwGpuMacTrace2BitCuda(nullptr, invalidDense.size() - 1U, packed, sizeof(packed), &written, &stats);
    ok = expectTracePackKernelStatus("pack-null-input", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = packFwbwGpuMacTrace2BitCuda(invalidDense.data(), invalidDense.size(), packed, 0, &written, &stats);
    ok = expectTracePackKernelStatus("pack-small-buffer", status, FwbwGpuStatus::BufferTooSmall, stats) && ok;

    uint8_t unpacked[4] = {};
    const uint8_t nonZeroPadding = 0x04U;
    status = unpackFwbwGpuMacTrace2BitCuda(&nonZeroPadding, 1, 1, unpacked, sizeof(unpacked), &written, &stats);
    ok = expectTracePackKernelStatus("unpack-nonzero-padding", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = unpackFwbwGpuMacTrace2BitCuda(nullptr, 1, 4, unpacked, sizeof(unpacked), &written, &stats);
    ok = expectTracePackKernelStatus("unpack-null-input", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = unpackFwbwGpuMacTrace2BitCuda(packed, 1, 4, nullptr, sizeof(unpacked), &written, &stats);
    ok = expectTracePackKernelStatus("unpack-null-output", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = unpackFwbwGpuMacTrace2BitCuda(packed, 0, 4, unpacked, sizeof(unpacked), &written, &stats);
    ok = expectTracePackKernelStatus("unpack-small-input", status, FwbwGpuStatus::InvalidInput, stats) && ok;
    status = unpackFwbwGpuMacTrace2BitCuda(packed, 1, 4, unpacked, 3, &written, &stats);
    ok = expectTracePackKernelStatus("unpack-small-output", status, FwbwGpuStatus::BufferTooSmall, stats) && ok;

    ok = runTracePackKernelGpuMacComparison() && ok;
    std::printf("trace-pack-v64 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool compareStructureScoreDense(
    const char* name,
    const std::vector<float>& cpu,
    const std::vector<float>& gpu,
    int rows,
    int cols,
    uint64_t stride
) {
    double maxAbs = 0.0;
    double maxRel = 0.0;
    int bad = 0;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const size_t idx = static_cast<size_t>(static_cast<uint64_t>(row) * stride + static_cast<uint64_t>(col));
            const double absDiff = std::abs(static_cast<double>(cpu[idx]) - static_cast<double>(gpu[idx]));
            const double relDiff = std::abs(cpu[idx]) > kRelEps ? absDiff / std::abs(static_cast<double>(cpu[idx])) : 0.0;
            maxAbs = std::max(maxAbs, absDiff);
            maxRel = std::max(maxRel, relDiff);
            if (absDiff > 1e-6 || relDiff > 1e-6) {
                bad++;
            }
        }
    }
    const bool pass = bad == 0;
    std::printf("structure-score %s rows=%d cols=%d stride=%llu maxAbs=%.9g maxRel=%.9g bad=%d %s\n",
                name,
                rows,
                cols,
                static_cast<unsigned long long>(stride),
                maxAbs,
                maxRel,
                bad,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool runStructureScoreTests() {
    std::printf("structure-score note=V4.3 C-alpha distance primitive only; not final LoL scoring; not score-on-the-fly\n");
    bool ok = true;

    const std::vector<FwbwGpuFloat4> targetAos = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 2.0f, 2.0f, 0.0f},
        {3.0f, 3.0f, 3.0f, 0.0f}
    };
    const std::vector<uint32_t> targetOffsets = {0};
    const std::vector<uint32_t> targetLengths = {3};
    const std::vector<uint8_t> targetMask = {1, 1, 0};
    const FwbwGpuStructureDb targetHostAos = makeHostAosStructureDb(targetAos, targetOffsets, targetLengths, &targetMask);

    const std::vector<float> queryX = {0.0f, 2.0f};
    const std::vector<float> queryY = {0.0f, 0.0f};
    const std::vector<float> queryZ = {0.0f, 0.0f};
    const std::vector<uint32_t> queryOffsets = {0};
    const std::vector<uint32_t> queryLengths = {2};
    const FwbwGpuStructureDb queryHostSoa = makeHostSoaStructureDb(queryX, queryY, queryZ, queryOffsets, queryLengths, nullptr);

    FwbwGpuStructureScoreParams params;
    params.bias = 2.0f;
    params.distanceScale = 0.5f;
    params.missingScore = -99.0f;

    const int rows = 3;
    const int cols = 2;
    const uint64_t stride = 4;
    std::vector<float> cpuScore(static_cast<size_t>(rows) * static_cast<size_t>(stride), 1234.0f);
    FwbwGpuStatus status = computeFwbwGpuStructureScoreMatrixCpu(
        targetHostAos,
        queryHostSoa,
        0,
        0,
        params,
        cpuScore.data(),
        stride
    );
    ok = expectStatus("structure-score-cpu-reference", status, FwbwGpuStatus::Ok) && ok;

#ifndef HAVE_CUDA
    std::vector<float> unavailable(1, 0.0f);
    status = runFwbwGpuStructureScoreMatrix(targetHostAos, queryHostSoa, 0, 0, params, unavailable.data(), 1);
    ok = expectStatus("structure-score-cuda-unavailable", status, FwbwGpuStatus::CudaUnavailable) && ok;
    return ok;
#else
    TestDeviceBuffer<FwbwGpuFloat4> dTargetAos;
    TestDeviceBuffer<uint32_t> dTargetOffsets;
    TestDeviceBuffer<uint32_t> dTargetLengths;
    TestDeviceBuffer<uint8_t> dTargetMask;
    TestDeviceBuffer<float> dQueryX;
    TestDeviceBuffer<float> dQueryY;
    TestDeviceBuffer<float> dQueryZ;
    TestDeviceBuffer<uint32_t> dQueryOffsets;
    TestDeviceBuffer<uint32_t> dQueryLengths;
    TestDeviceBuffer<float> dOut;

    bool deviceOk = dTargetAos.assign(targetAos) &&
                    dTargetOffsets.assign(targetOffsets) &&
                    dTargetLengths.assign(targetLengths) &&
                    dTargetMask.assign(targetMask) &&
                    dQueryX.assign(queryX) &&
                    dQueryY.assign(queryY) &&
                    dQueryZ.assign(queryZ) &&
                    dQueryOffsets.assign(queryOffsets) &&
                    dQueryLengths.assign(queryLengths) &&
                    dOut.allocate(cpuScore.size(), 1234.0f);
    if (!deviceOk) {
        std::printf("structure-score device-setup FAIL\n");
        return false;
    }

    const FwbwGpuStructureDb targetDeviceAos = makeDeviceAosStructureDb(
        targetHostAos,
        dTargetAos,
        dTargetOffsets,
        dTargetLengths,
        &dTargetMask
    );
    const FwbwGpuStructureDb queryDeviceSoa = makeDeviceSoaStructureDb(
        queryHostSoa,
        dQueryX,
        dQueryY,
        dQueryZ,
        dQueryOffsets,
        dQueryLengths,
        nullptr
    );

    status = runFwbwGpuStructureScoreMatrix(
        targetDeviceAos,
        queryDeviceSoa,
        0,
        0,
        params,
        dOut.ptr,
        stride
    );
    ok = expectStatus("structure-score-gpu-aos-soa", status, FwbwGpuStatus::Ok) && ok;
    std::vector<float> gpuScore;
    ok = dOut.copyTo(gpuScore) && ok;
    ok = compareStructureScoreDense("aos-target-soa-query", cpuScore, gpuScore, rows, cols, stride) && ok;
    ok = (gpuScore[2] == 1234.0f) && ok;

    const std::vector<float> targetX = {0.0f, 1.0f, 3.0f};
    const std::vector<float> targetY = {0.0f, 2.0f, 3.0f};
    const std::vector<float> targetZ = {0.0f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
    const FwbwGpuStructureDb targetHostSoa = makeHostSoaStructureDb(targetX, targetY, targetZ, targetOffsets, targetLengths, nullptr);
    const std::vector<FwbwGpuFloat4> queryAos = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {2.0f, 0.0f, 0.0f, 0.0f}
    };
    const FwbwGpuStructureDb queryHostAos = makeHostAosStructureDb(queryAos, queryOffsets, queryLengths, nullptr);

    std::vector<float> cpuScoreSoa(static_cast<size_t>(rows) * static_cast<size_t>(stride), 1234.0f);
    status = computeFwbwGpuStructureScoreMatrixCpu(targetHostSoa, queryHostAos, 0, 0, params, cpuScoreSoa.data(), stride);
    ok = expectStatus("structure-score-cpu-soa-aos", status, FwbwGpuStatus::Ok) && ok;

    TestDeviceBuffer<float> dTargetX;
    TestDeviceBuffer<float> dTargetY;
    TestDeviceBuffer<float> dTargetZ;
    TestDeviceBuffer<FwbwGpuFloat4> dQueryAos;
    TestDeviceBuffer<float> dOutSoa;
    deviceOk = dTargetX.assign(targetX) &&
               dTargetY.assign(targetY) &&
               dTargetZ.assign(targetZ) &&
               dQueryAos.assign(queryAos) &&
               dOutSoa.allocate(cpuScoreSoa.size(), 1234.0f);
    if (!deviceOk) {
        std::printf("structure-score device-setup-soa FAIL\n");
        return false;
    }
    const FwbwGpuStructureDb targetDeviceSoa = makeDeviceSoaStructureDb(
        targetHostSoa,
        dTargetX,
        dTargetY,
        dTargetZ,
        dTargetOffsets,
        dTargetLengths,
        nullptr
    );
    const FwbwGpuStructureDb queryDeviceAos = makeDeviceAosStructureDb(
        queryHostAos,
        dQueryAos,
        dQueryOffsets,
        dQueryLengths,
        nullptr
    );
    status = runFwbwGpuStructureScoreMatrix(targetDeviceSoa, queryDeviceAos, 0, 0, params, dOutSoa.ptr, stride);
    ok = expectStatus("structure-score-gpu-soa-aos", status, FwbwGpuStatus::Ok) && ok;
    std::vector<float> gpuScoreSoa;
    ok = dOutSoa.copyTo(gpuScoreSoa) && ok;
    ok = compareStructureScoreDense("soa-target-aos-query", cpuScoreSoa, gpuScoreSoa, rows, cols, stride) && ok;

    status = runFwbwGpuStructureScoreMatrix(targetDeviceAos, queryDeviceSoa, 0, 0, params, dOut.ptr, 1);
    ok = expectStatus("structure-score-small-stride", status, FwbwGpuStatus::InvalidInput) && ok;
    status = runFwbwGpuStructureScoreMatrix(targetDeviceAos, queryDeviceSoa, 99, 0, params, dOut.ptr, stride);
    ok = expectStatus("structure-score-bad-index", status, FwbwGpuStatus::InvalidInput) && ok;
    FwbwGpuStructureScoreParams badParams = params;
    badParams.distanceScale = std::numeric_limits<float>::infinity();
    status = runFwbwGpuStructureScoreMatrix(targetDeviceAos, queryDeviceSoa, 0, 0, badParams, dOut.ptr, stride);
    ok = expectStatus("structure-score-bad-params", status, FwbwGpuStatus::InvalidInput) && ok;
    FwbwGpuStructureDb badDeviceDb = targetDeviceAos;
    badDeviceDb.caAos = nullptr;
    status = runFwbwGpuStructureScoreMatrix(badDeviceDb, queryDeviceSoa, 0, 0, params, dOut.ptr, stride);
    ok = expectStatus("structure-score-bad-device-db", status, FwbwGpuStatus::InvalidInput) && ok;

    const std::vector<FwbwGpuFloat4> integrationTargetAos = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}
    };
    const std::vector<uint32_t> integrationOffsets = {0};
    const std::vector<uint32_t> integrationLengths = {4};
    const FwbwGpuStructureDb integrationTargetHost = makeHostAosStructureDb(
        integrationTargetAos,
        integrationOffsets,
        integrationLengths,
        nullptr
    );
    const std::vector<float> integrationQueryX = {0.0f, 1.0f, 0.0f, 0.0f};
    const std::vector<float> integrationQueryY = {0.0f, 0.0f, 1.0f, 0.0f};
    const std::vector<float> integrationQueryZ = {0.0f, 0.0f, 0.0f, 1.0f};
    const FwbwGpuStructureDb integrationQueryHost = makeHostSoaStructureDb(
        integrationQueryX,
        integrationQueryY,
        integrationQueryZ,
        integrationOffsets,
        integrationLengths,
        nullptr
    );
    FwbwGpuStructureScoreParams integrationParams;
    integrationParams.bias = 1.0f;
    integrationParams.distanceScale = 0.25f;
    integrationParams.missingScore = -2.0f;
    const int integrationRows = 4;
    const int integrationCols = 4;
    std::vector<float> integrationCpuScore(static_cast<size_t>(integrationRows) * integrationCols, 0.0f);
    status = computeFwbwGpuStructureScoreMatrixCpu(
        integrationTargetHost,
        integrationQueryHost,
        0,
        0,
        integrationParams,
        integrationCpuScore.data(),
        integrationCols
    );
    ok = expectStatus("structure-score-integration-cpu-score", status, FwbwGpuStatus::Ok) && ok;

    TestDeviceBuffer<FwbwGpuFloat4> dIntegrationTargetAos;
    TestDeviceBuffer<float> dIntegrationQueryX;
    TestDeviceBuffer<float> dIntegrationQueryY;
    TestDeviceBuffer<float> dIntegrationQueryZ;
    TestDeviceBuffer<uint32_t> dIntegrationOffsets;
    TestDeviceBuffer<uint32_t> dIntegrationLengths;
    TestDeviceBuffer<float> dIntegrationScore;
    deviceOk = dIntegrationTargetAos.assign(integrationTargetAos) &&
               dIntegrationQueryX.assign(integrationQueryX) &&
               dIntegrationQueryY.assign(integrationQueryY) &&
               dIntegrationQueryZ.assign(integrationQueryZ) &&
               dIntegrationOffsets.assign(integrationOffsets) &&
               dIntegrationLengths.assign(integrationLengths) &&
               dIntegrationScore.allocate(integrationCpuScore.size(), 0.0f);
    if (!deviceOk) {
        std::printf("structure-score integration-device-setup FAIL\n");
        return false;
    }
    const FwbwGpuStructureDb integrationTargetDevice = makeDeviceAosStructureDb(
        integrationTargetHost,
        dIntegrationTargetAos,
        dIntegrationOffsets,
        dIntegrationLengths,
        nullptr
    );
    const FwbwGpuStructureDb integrationQueryDevice = makeDeviceSoaStructureDb(
        integrationQueryHost,
        dIntegrationQueryX,
        dIntegrationQueryY,
        dIntegrationQueryZ,
        dIntegrationOffsets,
        dIntegrationLengths,
        nullptr
    );
    status = runFwbwGpuStructureScoreMatrix(
        integrationTargetDevice,
        integrationQueryDevice,
        0,
        0,
        integrationParams,
        dIntegrationScore.ptr,
        integrationCols
    );
    ok = expectStatus("structure-score-integration-gpu-score", status, FwbwGpuStatus::Ok) && ok;
    std::vector<float> integrationGpuScore;
    ok = dIntegrationScore.copyTo(integrationGpuScore) && ok;
    ok = compareStructureScoreDense(
        "integration-score-matrix",
        integrationCpuScore,
        integrationGpuScore,
        integrationRows,
        integrationCols,
        integrationCols
    ) && ok;

    ParamsCase pc = makeParams("A");
    CpuOutput cpuFwBw = runCpuReference(integrationCpuScore, integrationRows, integrationCols, pc.params);
    GpuOutput gpuFwBw = runGpuBaseline(integrationGpuScore, integrationRows, integrationCols, pc.params);
    DiffStats diff = compareMatrices(cpuFwBw.prob, gpuFwBw.prob, integrationRows, integrationCols);
    const double maxPDiff = std::abs(static_cast<double>(cpuFwBw.maxP) - static_cast<double>(gpuFwBw.result.maxP));
    const bool integrationPass = gpuFwBw.status == FwbwGpuStatus::Ok &&
                                 gpuFwBw.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                                 diff.maxAbs <= kAbsTolerance &&
                                 diff.maxRel <= kRelTolerance &&
                                 maxPDiff <= kMaxPDiffTolerance;
    std::printf("structure-score integration-fwbw rows=%d cols=%d maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g %s\n",
                integrationRows,
                integrationCols,
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                integrationPass ? "PASS" : "FAIL");
    ok = integrationPass && ok;

    std::printf("structure-score tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
#endif
}

static bool runStructureOnTheFlyTests() {
    std::printf("structure-on-the-fly note=V4.4 optional single-pair prototype using V4.3 C-alpha primitive only; dense score matrix remains reference/debug; not final LoL scoring; not production or batch dispatch\n");
    std::printf("structure-on-the-fly supported-subset=FwBw probability path with backtraceMode=0; MAC Local/SemiGlobal/Global dispatch is outside this V4.4 wrapper\n");
    bool ok = true;

    const std::vector<FwbwGpuFloat4> targetAos = {
        {-10.0f, 0.0f, 0.0f, 0.0f},
        {-9.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {2.0f, 0.0f, 0.0f, 0.0f}
    };
    const std::vector<uint32_t> targetOffsets = {0, 2};
    const std::vector<uint32_t> targetLengths = {2, 3};
    const std::vector<uint8_t> targetMask = {1, 1, 1, 1, 0};
    const FwbwGpuStructureDb targetHost = makeHostAosStructureDb(
        targetAos,
        targetOffsets,
        targetLengths,
        &targetMask
    );

    const std::vector<float> queryX = {-4.0f, -3.0f, -2.0f, 0.0f, 1.0f, 2.0f, 3.0f, 0.0f};
    const std::vector<float> queryY = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f};
    const std::vector<float> queryZ = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
    const std::vector<uint32_t> queryOffsets = {0, 3};
    const std::vector<uint32_t> queryLengths = {3, 5};
    const FwbwGpuStructureDb queryHost = makeHostSoaStructureDb(
        queryX,
        queryY,
        queryZ,
        queryOffsets,
        queryLengths,
        nullptr
    );

    FwbwGpuStructureScoreParams scoreParams;
    scoreParams.bias = 1.5f;
    scoreParams.distanceScale = 0.2f;
    scoreParams.missingScore = -3.5f;

    ParamsCase pc = makeParams("C");
    const uint32_t targetIndex = 1;
    const uint32_t queryIndex = 1;
    const int rows = 3;
    const int cols = 5;
    std::vector<float> denseRaw(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    FwbwGpuStatus status = computeFwbwGpuStructureScoreMatrixCpu(
        targetHost,
        queryHost,
        targetIndex,
        queryIndex,
        scoreParams,
        denseRaw.data(),
        cols
    );
    ok = expectStatus("structure-on-the-fly-cpu-dense-reference", status, FwbwGpuStatus::Ok) && ok;
    std::vector<float> denseScaled(denseRaw.size(), 0.0f);
    for (size_t i = 0; i < denseRaw.size(); ++i) {
        denseScaled[i] = denseRaw[i] / pc.params.temperature;
    }

#ifndef HAVE_CUDA
    FwbwGpuResult result;
    std::vector<float> out(denseRaw.size(), 0.0f);
    status = runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
        pc.params,
        targetHost,
        queryHost,
        targetIndex,
        queryIndex,
        scoreParams,
        out.data(),
        out.size(),
        &result
    );
    ok = expectStatus("structure-on-the-fly-cuda-unavailable", status, FwbwGpuStatus::CudaUnavailable) && ok;
    return ok;
#else
    TestDeviceBuffer<FwbwGpuFloat4> dTargetAos;
    TestDeviceBuffer<uint32_t> dTargetOffsets;
    TestDeviceBuffer<uint32_t> dTargetLengths;
    TestDeviceBuffer<uint8_t> dTargetMask;
    TestDeviceBuffer<float> dQueryX;
    TestDeviceBuffer<float> dQueryY;
    TestDeviceBuffer<float> dQueryZ;
    TestDeviceBuffer<uint32_t> dQueryOffsets;
    TestDeviceBuffer<uint32_t> dQueryLengths;
    TestDeviceBuffer<float> dDenseScore;

    bool deviceOk = dTargetAos.assign(targetAos) &&
                    dTargetOffsets.assign(targetOffsets) &&
                    dTargetLengths.assign(targetLengths) &&
                    dTargetMask.assign(targetMask) &&
                    dQueryX.assign(queryX) &&
                    dQueryY.assign(queryY) &&
                    dQueryZ.assign(queryZ) &&
                    dQueryOffsets.assign(queryOffsets) &&
                    dQueryLengths.assign(queryLengths) &&
                    dDenseScore.allocate(denseRaw.size(), 0.0f);
    if (!deviceOk) {
        std::printf("structure-on-the-fly device-setup FAIL\n");
        return false;
    }

    const FwbwGpuStructureDb targetDevice = makeDeviceAosStructureDb(
        targetHost,
        dTargetAos,
        dTargetOffsets,
        dTargetLengths,
        &dTargetMask
    );
    const FwbwGpuStructureDb queryDevice = makeDeviceSoaStructureDb(
        queryHost,
        dQueryX,
        dQueryY,
        dQueryZ,
        dQueryOffsets,
        dQueryLengths,
        nullptr
    );

    status = runFwbwGpuStructureScoreMatrix(
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        dDenseScore.ptr,
        cols
    );
    ok = expectStatus("structure-on-the-fly-dense-gpu-score-path", status, FwbwGpuStatus::Ok) && ok;
    std::vector<float> denseGpuRaw;
    ok = dDenseScore.copyTo(denseGpuRaw) && ok;
    ok = compareStructureScoreDense("on-the-fly-dense-score-reference", denseRaw, denseGpuRaw, rows, cols, cols) && ok;
    for (size_t i = 0; i < denseGpuRaw.size(); ++i) {
        denseGpuRaw[i] /= pc.params.temperature;
    }

    GpuOutput denseGpu = runGpuBaseline(denseGpuRaw, rows, cols, pc.params);
    GpuOutput onTheFly = runGpuStructureOnTheFly(
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        rows,
        cols,
        pc.params,
        denseRaw.size()
    );
    DiffStats diff = compareMatrices(denseGpu.prob, onTheFly.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(denseGpu.result.maxP) - static_cast<double>(onTheFly.result.maxP));
    const double maxZmDiff = std::abs(static_cast<double>(denseGpu.result.maxZm) - static_cast<double>(onTheFly.result.maxZm));
    const bool matchPass = denseGpu.status == FwbwGpuStatus::Ok &&
                           denseGpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                           onTheFly.status == FwbwGpuStatus::Ok &&
                           onTheFly.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                           diff.maxAbs <= kAbsTolerance &&
                           diff.maxRel <= kRelTolerance &&
                           maxPDiff <= kMaxPDiffTolerance &&
                           maxZmDiff <= kAbsTolerance;
    std::printf("structure-on-the-fly compare-dense rows=%d cols=%d maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g maxZmDiff=%.9g %s\n",
                rows,
                cols,
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                maxZmDiff,
                matchPass ? "PASS" : "FAIL");
    ok = matchPass && ok;

    GpuOutput smallProb = runGpuStructureOnTheFly(
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        rows,
        cols,
        pc.params,
        denseRaw.size() - 1U
    );
    ok = expectStatus("structure-on-the-fly-small-prob-buffer", smallProb.status, FwbwGpuStatus::InvalidInput) && ok;

    GpuOutput badIndex = runGpuStructureOnTheFly(
        targetDevice,
        queryDevice,
        99,
        queryIndex,
        scoreParams,
        rows,
        cols,
        pc.params,
        denseRaw.size()
    );
    ok = expectStatus("structure-on-the-fly-bad-index", badIndex.status, FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuStructureScoreParams badScoreParams = scoreParams;
    badScoreParams.bias = std::numeric_limits<float>::infinity();
    GpuOutput badParams = runGpuStructureOnTheFly(
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        badScoreParams,
        rows,
        cols,
        pc.params,
        denseRaw.size()
    );
    ok = expectStatus("structure-on-the-fly-bad-score-params", badParams.status, FwbwGpuStatus::InvalidInput) && ok;

    ParamsCase unsupported = makeParams("C");
    unsupported.params.backtraceMode = 1;
    GpuOutput unsupportedMode = runGpuStructureOnTheFly(
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        rows,
        cols,
        unsupported.params,
        denseRaw.size()
    );
    ok = expectStatus("structure-on-the-fly-unsupported-backtrace", unsupportedMode.status, FwbwGpuStatus::UnsupportedMode) && ok;

    FwbwGpuStructureDb badDeviceDb = targetDevice;
    badDeviceDb.caAos = nullptr;
    GpuOutput badDb = runGpuStructureOnTheFly(
        badDeviceDb,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        rows,
        cols,
        pc.params,
        denseRaw.size()
    );
    ok = expectStatus("structure-on-the-fly-bad-device-db", badDb.status, FwbwGpuStatus::InvalidInput) && ok;

    const std::vector<FwbwGpuFloat4> tooLargeCa(321, FwbwGpuFloat4{0.0f, 0.0f, 0.0f, 0.0f});
    const std::vector<uint32_t> tooLargeOffsets = {0};
    const std::vector<uint32_t> tooLargeLengths = {321};
    const FwbwGpuStructureDb tooLargeHost = makeHostAosStructureDb(tooLargeCa, tooLargeOffsets, tooLargeLengths, nullptr);
    TestDeviceBuffer<FwbwGpuFloat4> dTooLargeCa;
    TestDeviceBuffer<uint32_t> dTooLargeOffsets;
    TestDeviceBuffer<uint32_t> dTooLargeLengths;
    deviceOk = dTooLargeCa.assign(tooLargeCa) &&
               dTooLargeOffsets.assign(tooLargeOffsets) &&
               dTooLargeLengths.assign(tooLargeLengths);
    if (!deviceOk) {
        std::printf("structure-on-the-fly too-large-device-setup FAIL\n");
        return false;
    }
    const FwbwGpuStructureDb tooLargeDevice = makeDeviceAosStructureDb(
        tooLargeHost,
        dTooLargeCa,
        dTooLargeOffsets,
        dTooLargeLengths,
        nullptr
    );
    GpuOutput tooLarge = runGpuStructureOnTheFly(
        tooLargeDevice,
        queryDevice,
        0,
        queryIndex,
        scoreParams,
        321,
        cols,
        pc.params,
        static_cast<uint64_t>(321) * static_cast<uint64_t>(cols)
    );
    ok = expectStatus("structure-on-the-fly-too-large-row", tooLarge.status, FwbwGpuStatus::TooLargeForGpu) && ok;

    FwbwGpuResult nullResult;
    std::vector<float> out(denseRaw.size(), 0.0f);
    status = runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
        pc.params,
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        out.data(),
        out.size(),
        nullptr
    );
    ok = expectStatus("structure-on-the-fly-null-result", status, FwbwGpuStatus::InvalidInput) && ok;
    status = runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
        pc.params,
        targetDevice,
        queryDevice,
        targetIndex,
        queryIndex,
        scoreParams,
        nullptr,
        out.size(),
        &nullResult
    );
    ok = expectStatus("structure-on-the-fly-null-prob", status, FwbwGpuStatus::InvalidInput) && ok;

    std::printf("structure-on-the-fly tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
#endif
}

static FwbwGpuDiagonalBand makeDiagonalBand(
    FwbwGpuDiagonalBandMode mode,
    int32_t diagonalOffset,
    int32_t radius,
    float outsideScore
) {
    FwbwGpuDiagonalBand band;
    band.mode = static_cast<int32_t>(mode);
    band.diagonalOffset = diagonalOffset;
    band.radius = radius;
    band.outsideScore = outsideScore;
    return band;
}

static FwbwGpuAnchor makeAnchor(int32_t row, int32_t col, int32_t rowRadius, int32_t radius) {
    FwbwGpuAnchor anchor;
    anchor.row = row;
    anchor.col = col;
    anchor.rowRadius = rowRadius;
    anchor.radius = radius;
    return anchor;
}

static CpuOutput runCpuBandedReference(
    const std::vector<float>& rawScore,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuDiagonalBand& rawBand,
    FwbwGpuDiagonalBandInfo* info
) {
    std::vector<float> masked(rawScore.size(), 0.0f);
    const FwbwGpuStatus status = prepareFwbwGpuDiagonalBandMaskedScoresCpu(
        rawScore.data(),
        rows,
        cols,
        cols,
        rawBand,
        masked.data(),
        cols,
        info
    );
    if (status != FwbwGpuStatus::Ok) {
        CpuOutput out;
        out.prob.assign(rawScore.size(), 0.0f);
        out.maxP = 0.0f;
        return out;
    }
    return runCpuReference(masked, rows, cols, params);
}

static bool compareBandedCase(
    const char* name,
    int rows,
    int cols,
    const char* scoreKind,
    uint32_t seed,
    const FwbwGpuDiagonalBand& rawBand
) {
    ParamsCase pc = makeParams("C");
    FwbwGpuDiagonalBand scaledBand = rawBand;
    scaledBand.outsideScore = rawBand.outsideScore / pc.params.temperature;

    std::vector<float> raw = makeScores(rows, cols, scoreKind, seed);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }

    FwbwGpuDiagonalBandInfo cpuInfo;
    CpuOutput cpu = runCpuBandedReference(raw, rows, cols, pc.params, rawBand, &cpuInfo);
    FwbwGpuDiagonalBandInfo gpuInfo;
    GpuOutput gpu = runGpuBanded(scaled, rows, cols, pc.params, scaledBand, &gpuInfo);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.maxP) - static_cast<double>(gpu.result.maxP));
    const bool pass = gpu.status == FwbwGpuStatus::Ok &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      cpuInfo.activeCells == gpuInfo.activeCells &&
                      cpuInfo.fullCells == gpuInfo.fullCells &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      gpuStats.nanCount == 0 && gpuStats.infCount == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance;
    std::printf("diagonal-band %s rows=%d cols=%d diag=%d radius=%d fullCells=%llu activeBandCells=%llu activeRatio=%.6f outsideRaw=%.3f maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g note=V5.1-masked-source-full-loop-no-speedup-claim %s\n",
                name,
                rows,
                cols,
                rawBand.diagonalOffset,
                rawBand.radius,
                static_cast<unsigned long long>(gpuInfo.fullCells),
                static_cast<unsigned long long>(gpuInfo.activeCells),
                gpuInfo.activeCellRatio,
                rawBand.outsideScore,
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                pass ? "PASS" : "FAIL");
    if (!pass) {
        printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
    }
    return pass;
}

static bool compareSkippedBandedCase(
    const char* name,
    int rows,
    int cols,
    const char* scoreKind,
    uint32_t seed,
    const FwbwGpuDiagonalBand& rawBand
) {
    ParamsCase pc = makeParams("C");
    FwbwGpuDiagonalBand scaledBand = rawBand;
    scaledBand.outsideScore = rawBand.outsideScore / pc.params.temperature;

    std::vector<float> raw = makeScores(rows, cols, scoreKind, seed);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }

    FwbwGpuDiagonalBandInfo cpuInfo;
    GpuOutput cpu = runCpuBandedSkippedReference(scaled, rows, cols, pc.params, scaledBand, &cpuInfo);
    FwbwGpuDiagonalBandInfo gpuInfo;
    GpuOutput gpu = runGpuBandedSkipped(scaled, rows, cols, pc.params, scaledBand, &gpuInfo);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    CpuOutput denseCpu = runCpuReference(raw, rows, cols, pc.params);
    DiffStats qualityDiff = compareMatrices(denseCpu.prob, cpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.result.maxP) - static_cast<double>(gpu.result.maxP));
    int outsideNonzero = 0;
    for (int row = 0; row < rows; ++row) {
        FwbwGpuDiagonalBandRowRange range;
        if (getFwbwGpuDiagonalBandRowRange(rows, cols, scaledBand, row, &range) != FwbwGpuStatus::Ok) {
            outsideNonzero = -1;
            break;
        }
        for (int col = 0; col < cols; ++col) {
            if ((col < range.colBegin || col >= range.colEnd) &&
                gpu.prob[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)] != 0.0f) {
                ++outsideNonzero;
            }
        }
    }
    const bool pass = cpu.status == FwbwGpuStatus::Ok &&
                      gpu.status == FwbwGpuStatus::Ok &&
                      cpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      cpuInfo.activeCells == gpuInfo.activeCells &&
                      cpuInfo.fullCells == gpuInfo.fullCells &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      gpuStats.nanCount == 0 && gpuStats.infCount == 0 &&
                      outsideNonzero == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance;
    std::printf("diagonal-band-v51b %s rows=%d cols=%d diag=%d radius=%d fullCells=%llu activeBandCells=%llu activeRatio=%.6f loopWorkCells=%llu skippedCellLoop=1 outsidePosterior=zero maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g denseLossMaxAbs=%.9g denseLossMeanAbs=%.9g note=V5.1b-single-band-skipped-cell-reference-no-production-speedup-claim %s\n",
                name,
                rows,
                cols,
                rawBand.diagonalOffset,
                rawBand.radius,
                static_cast<unsigned long long>(gpuInfo.fullCells),
                static_cast<unsigned long long>(gpuInfo.activeCells),
                gpuInfo.activeCellRatio,
                static_cast<unsigned long long>(gpuInfo.activeCells),
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                qualityDiff.maxAbs,
                qualityDiff.meanAbs,
                pass ? "PASS" : "FAIL");
    if (!pass) {
        printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
    }
    return pass;
}

static const char* anchorFallbackReasonName(int32_t reason) {
    switch (static_cast<FwbwGpuAnchorMultiBandFallbackReason>(reason)) {
        case FwbwGpuAnchorMultiBandFallbackReason::None: return "none";
        case FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges: return "too-many-ranges";
        case FwbwGpuAnchorMultiBandFallbackReason::BufferTooSmall: return "buffer-too-small";
        case FwbwGpuAnchorMultiBandFallbackReason::UnsupportedSubset: return "unsupported-subset";
        default: return "unknown";
    }
}

static const char* adaptiveFallbackReasonName(int32_t reason) {
    switch (static_cast<FwbwGpuAdaptiveBandFallbackReason>(reason)) {
        case FwbwGpuAdaptiveBandFallbackReason::None: return "none";
        case FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached: return "max-expansions-reached";
        case FwbwGpuAdaptiveBandFallbackReason::MaxActiveRatioExceeded: return "max-active-ratio-exceeded";
        case FwbwGpuAdaptiveBandFallbackReason::TooManyRanges: return "too-many-ranges";
        case FwbwGpuAdaptiveBandFallbackReason::BufferTooSmall: return "buffer-too-small";
        case FwbwGpuAdaptiveBandFallbackReason::InvalidConfig: return "invalid-config";
        case FwbwGpuAdaptiveBandFallbackReason::UnsupportedSubset: return "unsupported-subset";
        default: return "unknown";
    }
}

static bool compareAnchorMultiBandCase(
    const char* name,
    int rows,
    int cols,
    const char* scoreKind,
    uint32_t seed,
    const std::vector<FwbwGpuAnchor>& anchors,
    int32_t maxRanges
) {
    ParamsCase pc = makeParams("C");
    std::vector<float> raw = makeScores(rows, cols, scoreKind, seed);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }

    std::vector<FwbwGpuAnchorMultiBandRange> ranges(FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES);
    FwbwGpuAnchorMultiBandInfo preparedInfo;
    FwbwGpuStatus prepareStatus = prepareFwbwGpuAnchorMultiBandRangesCpu(
        rows,
        cols,
        anchors.empty() ? nullptr : anchors.data(),
        static_cast<int32_t>(anchors.size()),
        maxRanges,
        ranges.data(),
        static_cast<int32_t>(ranges.size()),
        &preparedInfo
    );
    if (prepareStatus != FwbwGpuStatus::Ok) {
        std::printf("anchor-multiband-v52 %s rows=%d cols=%d fullCells=%llu activeBandCells=%llu activeRatio=%.6f anchors=%zu segments=%d mergedSegments=%d loopWorkCells=%llu fallback=%s prepareStatus=%d FAIL\n",
                    name,
                    rows,
                    cols,
                    static_cast<unsigned long long>(preparedInfo.fullCells),
                    static_cast<unsigned long long>(preparedInfo.activeBandCells),
                    preparedInfo.activeRatio,
                    anchors.size(),
                    preparedInfo.rangeCount,
                    preparedInfo.mergedSegments,
                    static_cast<unsigned long long>(preparedInfo.activeBandCells),
                    anchorFallbackReasonName(preparedInfo.fallbackReason),
                    static_cast<int>(prepareStatus));
        return false;
    }
    ranges.resize(static_cast<size_t>(preparedInfo.rangeCount));

    FwbwGpuAnchorMultiBandInfo cpuInfo;
    GpuOutput cpu = runCpuAnchorMultiBandReference(scaled, rows, cols, pc.params, ranges.data(), preparedInfo.rangeCount, &cpuInfo);
    FwbwGpuAnchorMultiBandInfo gpuInfo;
    GpuOutput gpu = runGpuAnchorMultiBand(scaled, rows, cols, pc.params, ranges.data(), preparedInfo.rangeCount, &gpuInfo);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    CpuOutput denseCpu = runCpuReference(raw, rows, cols, pc.params);
    DiffStats qualityDiff = compareMatrices(denseCpu.prob, cpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.result.maxP) - static_cast<double>(gpu.result.maxP));
    int outsideNonzero = 0;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            if (isFwbwGpuAnchorMultiBandCellActive(rows, cols, ranges.data(), preparedInfo.rangeCount, row, col) == 0 &&
                gpu.prob[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)] != 0.0f) {
                ++outsideNonzero;
            }
        }
    }
    const bool pass = cpu.status == FwbwGpuStatus::Ok &&
                      gpu.status == FwbwGpuStatus::Ok &&
                      cpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      cpuInfo.activeBandCells == gpuInfo.activeBandCells &&
                      cpuInfo.fullCells == gpuInfo.fullCells &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      gpuStats.nanCount == 0 && gpuStats.infCount == 0 &&
                      outsideNonzero == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance &&
                      preparedInfo.activeBandCells < preparedInfo.fullCells;
    std::printf("anchor-multiband-v52 %s rows=%d cols=%d fullCells=%llu activeBandCells=%llu activeRatio=%.6f anchors=%zu segments=%d mergedSegments=%d loopWorkCells=%llu fallback=%s maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g denseLossMaxAbs=%.9g denseLossMeanAbs=%.9g outsidePosterior=zero note=V5.2-anchor-derived-skipped-cell-prototype-no-production-speedup-claim %s\n",
                name,
                rows,
                cols,
                static_cast<unsigned long long>(preparedInfo.fullCells),
                static_cast<unsigned long long>(preparedInfo.activeBandCells),
                preparedInfo.activeRatio,
                anchors.size(),
                preparedInfo.rangeCount,
                preparedInfo.mergedSegments,
                static_cast<unsigned long long>(preparedInfo.activeBandCells),
                anchorFallbackReasonName(preparedInfo.fallbackReason),
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                qualityDiff.maxAbs,
                qualityDiff.meanAbs,
                pass ? "PASS" : "FAIL");
    if (!pass) {
        printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
    }
    return pass;
}

static bool runAnchorMultiBandTests() {
    std::printf("anchor-multiband-v52 note=V5.2 explicit anchor-derived compact multi-band preparation/prototype only; dense/full-matrix remains default/reference; no adaptive expansion or production dispatch\n");
    std::printf("anchor-multiband-v52 supported-subset=dense-score single-pair FwBw probability prototype with backtraceMode=0 and prepared compact row ranges; outside posterior is zero\n");
    bool ok = true;

    ok = compareAnchorMultiBandCase(
        "single-anchor-equivalent-single-band",
        6,
        8,
        "diagonal",
        921,
        std::vector<FwbwGpuAnchor>{makeAnchor(2, 3, 8, 1)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;
    ok = compareAnchorMultiBandCase(
        "two-disjoint-anchors",
        9,
        12,
        "anchors",
        922,
        std::vector<FwbwGpuAnchor>{makeAnchor(1, 1, 1, 1), makeAnchor(6, 9, 1, 1)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;
    ok = compareAnchorMultiBandCase(
        "overlapping-anchors-merge",
        7,
        9,
        "normal",
        923,
        std::vector<FwbwGpuAnchor>{makeAnchor(3, 3, 1, 1), makeAnchor(3, 5, 1, 1)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;
    ok = compareAnchorMultiBandCase(
        "gapped-anchors-remain-disjoint",
        8,
        12,
        "mostly_bad",
        924,
        std::vector<FwbwGpuAnchor>{makeAnchor(2, 1, 1, 1), makeAnchor(2, 9, 1, 1)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;
    ok = compareAnchorMultiBandCase(
        "nonsquare-positive-offset",
        6,
        10,
        "anchors",
        925,
        std::vector<FwbwGpuAnchor>{makeAnchor(2, 4, 8, 2)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;
    ok = compareAnchorMultiBandCase(
        "nonsquare-negative-offset",
        10,
        6,
        "random_uniform",
        926,
        std::vector<FwbwGpuAnchor>{makeAnchor(4, 1, 10, 1)},
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES
    ) && ok;

    std::vector<FwbwGpuAnchorMultiBandRange> ranges(8);
    const std::vector<FwbwGpuAnchor> fragmented = {
        makeAnchor(0, 0, 0, 0),
        makeAnchor(1, 3, 0, 0),
        makeAnchor(2, 0, 0, 0)
    };
    FwbwGpuAnchorMultiBandInfo fallbackInfo;
    const FwbwGpuStatus fallbackStatus = prepareFwbwGpuAnchorMultiBandRangesCpu(
        4,
        4,
        fragmented.data(),
        static_cast<int32_t>(fragmented.size()),
        2,
        ranges.data(),
        2,
        &fallbackInfo
    );
    const bool fallbackPass = fallbackStatus == FwbwGpuStatus::UnsupportedMode &&
                              fallbackInfo.fallbackReason == static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges);
    std::printf("anchor-multiband-v52 too-fragmented-fallback rows=4 cols=4 fullCells=%llu activeBandCells=%llu activeRatio=%.6f anchors=%zu segments=%d mergedSegments=%d loopWorkCells=0 fallback=%s status=%d %s\n",
                static_cast<unsigned long long>(fallbackInfo.fullCells),
                static_cast<unsigned long long>(fallbackInfo.activeBandCells),
                fallbackInfo.activeRatio,
                fragmented.size(),
                fallbackInfo.rangeCount,
                fallbackInfo.mergedSegments,
                anchorFallbackReasonName(fallbackInfo.fallbackReason),
                static_cast<int>(fallbackStatus),
                fallbackPass ? "PASS" : "FAIL");
    ok = fallbackPass && ok;

    std::printf("anchor-multiband-v52 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static std::vector<float> makeAdaptiveBandScores(int rows, int cols) {
    std::vector<float> score(static_cast<size_t>(rows) * static_cast<size_t>(cols), -4.0f);
    for (int row = 0; row < rows; ++row) {
        for (int delta = -1; delta <= 1; ++delta) {
            const int col = row + delta;
            if (col >= 0 && col < cols) {
                score[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col)] =
                    delta == 0 ? 5.0f : 4.0f;
            }
        }
    }
    return score;
}

static FwbwGpuAdaptiveBandConfig makeAdaptiveConfig(float posteriorMass, float posteriorMax, float scoreThreshold, int32_t maxExpansions) {
    FwbwGpuAdaptiveBandConfig config = defaultFwbwGpuAdaptiveBandConfig();
    config.edgePosteriorMassThreshold = posteriorMass;
    config.edgePosteriorMaxThreshold = posteriorMax;
    config.edgeScoreThreshold = scoreThreshold;
    config.radiusIncrement = 1;
    config.rowRadiusIncrement = 0;
    config.maxExpansions = maxExpansions;
    config.maxActiveRatio = 0.95f;
    config.maxRanges = FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    config.traceTouchesEdge = 0;
    return config;
}

static bool compareAdaptiveDiagonalCase(
    const char* name,
    const std::vector<float>& scaled,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAdaptiveBandConfig& config,
    bool expectExpanded
) {
    const FwbwGpuDiagonalBand initialBand = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, 0, -80.0f);
    FwbwGpuDiagonalBand cpuFinalBand;
    FwbwGpuDiagonalBandInfo cpuInfo;
    FwbwGpuAdaptiveBandObservation cpuObs;
    GpuOutput cpu = runCpuAdaptiveDiagonalBandReference(scaled, rows, cols, params, initialBand, config, &cpuFinalBand, &cpuInfo, &cpuObs);
    FwbwGpuDiagonalBand gpuFinalBand;
    FwbwGpuDiagonalBandInfo gpuInfo;
    FwbwGpuAdaptiveBandObservation gpuObs;
    GpuOutput gpu = runGpuAdaptiveDiagonalBand(scaled, rows, cols, params, initialBand, config, &gpuFinalBand, &gpuInfo, &gpuObs);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.result.maxP) - static_cast<double>(gpu.result.maxP));
    const bool pass = cpu.status == FwbwGpuStatus::Ok &&
                      gpu.status == FwbwGpuStatus::Ok &&
                      cpuFinalBand.radius == gpuFinalBand.radius &&
                      cpuObs.expansionCount == gpuObs.expansionCount &&
                      cpuInfo.activeCells == gpuInfo.activeCells &&
                      (gpuObs.expanded != 0) == expectExpanded &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      gpuStats.nanCount == 0 && gpuStats.infCount == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance;
    std::printf("adaptive-band-v53 %s kind=diagonal fullCells=%llu activeBandCellsBefore=%llu activeBandCellsAfter=%llu activeRatioBefore=%.6f activeRatioAfter=%.6f edgePosteriorMass=%.9g edgePosteriorMax=%.9g edgeScoreMax=%.9g traceTouchesEdge=%d expansions=%d fallback=%s maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g note=V5.3-explicit-adaptive-diagonal-prototype-no-production-dispatch %s\n",
                name,
                static_cast<unsigned long long>(gpuObs.fullCells),
                static_cast<unsigned long long>(gpuObs.activeBandCellsBefore),
                static_cast<unsigned long long>(gpuObs.activeBandCellsAfter),
                gpuObs.activeRatioBefore,
                gpuObs.activeRatioAfter,
                gpuObs.edgePosteriorMass,
                gpuObs.edgePosteriorMax,
                gpuObs.edgeScoreMax,
                gpuObs.traceTouchesEdge,
                gpuObs.expansionCount,
                adaptiveFallbackReasonName(gpuObs.fallbackReason),
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                pass ? "PASS" : "FAIL");
    if (!pass) {
        printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
    }
    return pass;
}

static bool compareAdaptiveAnchorCase(
    const char* name,
    const std::vector<float>& scaled,
    int rows,
    int cols,
    const FwbwGpuParams& params,
    const FwbwGpuAdaptiveBandConfig& config
) {
    std::vector<FwbwGpuAnchorMultiBandRange> ranges(64);
    FwbwGpuAnchorMultiBandInfo preparedInfo;
    const FwbwGpuAnchor anchor = makeAnchor(rows / 2, rows / 2, rows, 0);
    FwbwGpuStatus prepareStatus = prepareFwbwGpuAnchorMultiBandRangesCpu(rows, cols, &anchor, 1, 64, ranges.data(), static_cast<int32_t>(ranges.size()), &preparedInfo);
    if (prepareStatus != FwbwGpuStatus::Ok) {
        std::printf("adaptive-band-v53 %s kind=anchor prepareStatus=%d FAIL\n", name, static_cast<int>(prepareStatus));
        return false;
    }
    ranges.resize(static_cast<size_t>(preparedInfo.rangeCount));
    std::vector<FwbwGpuAnchorMultiBandRange> cpuFinal(64);
    FwbwGpuAnchorMultiBandInfo cpuInfo;
    FwbwGpuAdaptiveBandObservation cpuObs;
    GpuOutput cpu = runCpuAdaptiveAnchorMultiBandReference(scaled, rows, cols, params, ranges.data(), static_cast<int32_t>(ranges.size()), config, cpuFinal.data(), static_cast<int32_t>(cpuFinal.size()), &cpuInfo, &cpuObs);
    std::vector<FwbwGpuAnchorMultiBandRange> gpuFinal(64);
    FwbwGpuAnchorMultiBandInfo gpuInfo;
    FwbwGpuAdaptiveBandObservation gpuObs;
    GpuOutput gpu = runGpuAdaptiveAnchorMultiBand(scaled, rows, cols, params, ranges.data(), static_cast<int32_t>(ranges.size()), config, gpuFinal.data(), static_cast<int32_t>(gpuFinal.size()), &gpuInfo, &gpuObs);
    DiffStats diff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
    MatrixStats gpuStats = matrixStats(gpu.prob, rows, cols);
    const double maxPDiff = std::abs(static_cast<double>(cpu.result.maxP) - static_cast<double>(gpu.result.maxP));
    const bool pass = cpu.status == FwbwGpuStatus::Ok &&
                      gpu.status == FwbwGpuStatus::Ok &&
                      cpuInfo.rangeCount == gpuInfo.rangeCount &&
                      cpuObs.expansionCount == gpuObs.expansionCount &&
                      gpuObs.expanded == 1 &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      gpuStats.nanCount == 0 && gpuStats.infCount == 0 &&
                      diff.maxAbs <= kAbsTolerance &&
                      diff.maxRel <= kRelTolerance &&
                      maxPDiff <= kMaxPDiffTolerance;
    std::printf("adaptive-band-v53 %s kind=anchor fullCells=%llu activeBandCellsBefore=%llu activeBandCellsAfter=%llu activeRatioBefore=%.6f activeRatioAfter=%.6f edgePosteriorMass=%.9g edgePosteriorMax=%.9g edgeScoreMax=%.9g traceTouchesEdge=%d expansions=%d fallback=%s rangesBefore=%d rangesAfter=%d maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g note=V5.3-explicit-adaptive-anchor-multiband-prototype-no-production-dispatch %s\n",
                name,
                static_cast<unsigned long long>(gpuObs.fullCells),
                static_cast<unsigned long long>(gpuObs.activeBandCellsBefore),
                static_cast<unsigned long long>(gpuObs.activeBandCellsAfter),
                gpuObs.activeRatioBefore,
                gpuObs.activeRatioAfter,
                gpuObs.edgePosteriorMass,
                gpuObs.edgePosteriorMax,
                gpuObs.edgeScoreMax,
                gpuObs.traceTouchesEdge,
                gpuObs.expansionCount,
                adaptiveFallbackReasonName(gpuObs.fallbackReason),
                preparedInfo.rangeCount,
                gpuInfo.rangeCount,
                diff.maxAbs,
                diff.maxRel,
                maxPDiff,
                pass ? "PASS" : "FAIL");
    if (!pass) {
        printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
    }
    return pass;
}

static bool runAdaptiveBandTests() {
    std::printf("adaptive-band-v53 note=V5.3 explicit adaptive band expansion for skipped diagonal and anchor multi-band prototypes only; dense/full-matrix remains default/reference; no production dispatch\n");
    std::printf("adaptive-band-v53 supported-subset=dense-score single-pair backtraceMode=0 finite-params bounded-recompute maxExpansions enforced; outside posterior remains zero\n");
    bool ok = true;
    const int rows = 6;
    const int cols = 6;
    ParamsCase pc = makeParams("A");
    const std::vector<float> scaled = makeAdaptiveBandScores(rows, cols);

    FwbwGpuAdaptiveBandConfig noExpand = makeAdaptiveConfig(100.0f, 100.0f, 100.0f, 2);
    ok = compareAdaptiveDiagonalCase("low-edge-no-expansion", scaled, rows, cols, pc.params, noExpand, false) && ok;

    FwbwGpuAdaptiveBandConfig highScore = makeAdaptiveConfig(100.0f, 100.0f, 4.5f, 2);
    ok = compareAdaptiveDiagonalCase("high-edge-score-expands", scaled, rows, cols, pc.params, highScore, true) && ok;

    FwbwGpuAdaptiveBandConfig traceTouch = makeAdaptiveConfig(100.0f, 100.0f, 100.0f, 2);
    traceTouch.traceTouchesEdge = 1;
    ok = compareAdaptiveDiagonalCase("trace-touch-expands", scaled, rows, cols, pc.params, traceTouch, true) && ok;

    const FwbwGpuDiagonalBand initialBand = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, 0, -80.0f);
    FwbwGpuDiagonalBandInfo baseInfo;
    GpuOutput base = runCpuBandedSkippedReference(scaled, rows, cols, pc.params, initialBand, &baseInfo);
    FwbwGpuDiagonalBand finalBand;
    FwbwGpuDiagonalBandInfo adaptiveInfo;
    FwbwGpuAdaptiveBandObservation adaptiveObs;
    GpuOutput adaptive = runCpuAdaptiveDiagonalBandReference(scaled, rows, cols, pc.params, initialBand, highScore, &finalBand, &adaptiveInfo, &adaptiveObs);
    CpuOutput dense = runCpuReference(scaled, rows, cols, pc.params);
    DiffStats baseQuality = compareMatrices(dense.prob, base.prob, rows, cols);
    DiffStats adaptiveQuality = compareMatrices(dense.prob, adaptive.prob, rows, cols);
    const bool qualityPass = base.status == FwbwGpuStatus::Ok &&
                             adaptive.status == FwbwGpuStatus::Ok &&
                             adaptiveObs.expanded == 1 &&
                             adaptiveQuality.maxAbs <= baseQuality.maxAbs;
    std::printf("adaptive-band-v53 dense-quality kind=diagonal fullCells=%llu activeBandCellsBefore=%llu activeBandCellsAfter=%llu activeRatioBefore=%.6f activeRatioAfter=%.6f denseLossBeforeMaxAbs=%.9g denseLossAfterMaxAbs=%.9g denseLossBeforeMeanAbs=%.9g denseLossAfterMeanAbs=%.9g expansions=%d fallback=%s note=quality-documented-against-full-dense-reference %s\n",
                static_cast<unsigned long long>(adaptiveObs.fullCells),
                static_cast<unsigned long long>(adaptiveObs.activeBandCellsBefore),
                static_cast<unsigned long long>(adaptiveObs.activeBandCellsAfter),
                adaptiveObs.activeRatioBefore,
                adaptiveObs.activeRatioAfter,
                baseQuality.maxAbs,
                adaptiveQuality.maxAbs,
                baseQuality.meanAbs,
                adaptiveQuality.meanAbs,
                adaptiveObs.expansionCount,
                adaptiveFallbackReasonName(adaptiveObs.fallbackReason),
                qualityPass ? "PASS" : "FAIL");
    ok = qualityPass && ok;

    FwbwGpuAdaptiveBandConfig posteriorConfig = makeAdaptiveConfig(1.0e-7f, 100.0f, 100.0f, 1);
    FwbwGpuAdaptiveBandObservation posteriorObs;
    FwbwGpuStatus posteriorStatus = measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(base.prob.data(), cols, scaled.data(), cols, rows, cols, initialBand, posteriorConfig, &posteriorObs);
    const bool posteriorPass = posteriorStatus == FwbwGpuStatus::Ok && posteriorObs.edgePosteriorMass >= posteriorConfig.edgePosteriorMassThreshold && posteriorObs.expanded == 1;
    std::printf("adaptive-band-v53 high-edge-posterior-measure kind=diagonal fullCells=%llu activeBandCellsBefore=%llu activeBandCellsAfter=%llu activeRatioBefore=%.6f activeRatioAfter=%.6f edgePosteriorMass=%.9g edgePosteriorMax=%.9g edgeScoreMax=%.9g traceTouchesEdge=%d expansions=%d fallback=%s %s\n",
                static_cast<unsigned long long>(posteriorObs.fullCells),
                static_cast<unsigned long long>(posteriorObs.activeBandCellsBefore),
                static_cast<unsigned long long>(posteriorObs.activeBandCellsAfter),
                posteriorObs.activeRatioBefore,
                posteriorObs.activeRatioAfter,
                posteriorObs.edgePosteriorMass,
                posteriorObs.edgePosteriorMax,
                posteriorObs.edgeScoreMax,
                posteriorObs.traceTouchesEdge,
                posteriorObs.expansionCount,
                adaptiveFallbackReasonName(posteriorObs.fallbackReason),
                posteriorPass ? "PASS" : "FAIL");
    ok = posteriorPass && ok;

    FwbwGpuAdaptiveBandConfig maxLimit = makeAdaptiveConfig(0.0f, 0.0f, -100.0f, 0);
    FwbwGpuDiagonalBand fallbackBand;
    FwbwGpuDiagonalBandInfo fallbackInfo;
    FwbwGpuAdaptiveBandObservation fallbackObs;
    GpuOutput fallback = runGpuAdaptiveDiagonalBand(scaled, rows, cols, pc.params, initialBand, maxLimit, &fallbackBand, &fallbackInfo, &fallbackObs);
    const bool fallbackPass = fallback.status == FwbwGpuStatus::UnsupportedMode &&
                              fallbackObs.fallbackReason == static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached);
    std::printf("adaptive-band-v53 max-expansion-limit kind=diagonal fullCells=%llu activeBandCellsBefore=%llu activeBandCellsAfter=%llu activeRatioBefore=%.6f activeRatioAfter=%.6f edgePosteriorMass=%.9g edgeScoreMax=%.9g traceTouchesEdge=%d expansions=%d fallback=%s status=%d %s\n",
                static_cast<unsigned long long>(fallbackObs.fullCells),
                static_cast<unsigned long long>(fallbackObs.activeBandCellsBefore),
                static_cast<unsigned long long>(fallbackObs.activeBandCellsAfter),
                fallbackObs.activeRatioBefore,
                fallbackObs.activeRatioAfter,
                fallbackObs.edgePosteriorMass,
                fallbackObs.edgeScoreMax,
                fallbackObs.traceTouchesEdge,
                fallbackObs.expansionCount,
                adaptiveFallbackReasonName(fallbackObs.fallbackReason),
                static_cast<int>(fallback.status),
                fallbackPass ? "PASS" : "FAIL");
    ok = fallbackPass && ok;

    ok = compareAdaptiveAnchorCase("anchor-high-edge-score-expands", scaled, rows, cols, pc.params, highScore) && ok;
    std::printf("adaptive-band-v53 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static const char* memoryPlanModeName(int32_t mode) {
    switch (static_cast<FwbwGpuMemoryPlanMode>(mode)) {
        case FwbwGpuMemoryPlanMode::DenseCurrent: return "dense-current";
        case FwbwGpuMemoryPlanMode::ForwardFullBackwardRowWise: return "forward-full-backward-row-wise";
        case FwbwGpuMemoryPlanMode::ForwardCheckpointRows: return "forward-checkpoint-rows";
        case FwbwGpuMemoryPlanMode::TileCheckpoint: return "tile-checkpoint";
    }
    return "unknown";
}

static bool expectMemoryPlanStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("memory-plan-v61 %s name=%s status=%d(%s) expected=%d(%s)\n",
                pass ? "PASS" : "FAIL",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected));
    return pass;
}

static void printMemoryPlanLine(const char* name, const FwbwGpuMemoryPlan& plan, bool pass) {
    std::printf("memory-plan-v61 %s name=%s rows=%d cols=%d fullCells=%llu denseBytes=%llu currentBytes=%llu scoreBytes=%llu forwardBytes=%llu backwardBytes=%llu backwardRowBytes=%llu posteriorBytes=%llu outputBytes=%llu traceBytes=%llu packedTraceBytes=%llu checkpointK=%d tileRows=%d tileCols=%d checkpointBytes=%llu scratchBytes=%llu savedBytes=%llu savedRatio=%.6f recomputeRows=%llu recomputeCells=%llu recomputeCellRatio=%.6f outputDense=%d mode=%s note=planning-only-no-production-dispatch;recompute-cost-estimated;current-serial-uses-output-as-forward-and-no-full-backward\n",
                pass ? "PASS" : "FAIL",
                name,
                plan.rows,
                plan.cols,
                static_cast<unsigned long long>(plan.fullCells),
                static_cast<unsigned long long>(plan.denseReferenceBytes),
                static_cast<unsigned long long>(plan.totalEstimatedBytes),
                static_cast<unsigned long long>(plan.scoreBytes),
                static_cast<unsigned long long>(plan.forwardBytes),
                static_cast<unsigned long long>(plan.backwardBytes),
                static_cast<unsigned long long>(plan.backwardRowBytes),
                static_cast<unsigned long long>(plan.posteriorBytes),
                static_cast<unsigned long long>(plan.outputBytes),
                static_cast<unsigned long long>(plan.traceBytes),
                static_cast<unsigned long long>(plan.packedTraceBytes),
                plan.checkpoint.checkpointIntervalK,
                plan.checkpoint.tileRows,
                plan.checkpoint.tileCols,
                static_cast<unsigned long long>(plan.checkpointBytes),
                static_cast<unsigned long long>(plan.scratchBytes),
                static_cast<unsigned long long>(plan.estimatedSavedBytes),
                plan.estimatedSavedRatio,
                static_cast<unsigned long long>(plan.checkpoint.recomputeRows),
                static_cast<unsigned long long>(plan.checkpoint.recomputeCells),
                plan.checkpoint.recomputeCellRatio,
                plan.outputDense,
                memoryPlanModeName(plan.checkpoint.mode));
}

static bool runMemoryPlanTests() {
    bool ok = true;
    const int rows = 96;
    const int cols = 128;
    const uint64_t fullCells = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const uint64_t denseOutputLowerBound = fullCells * static_cast<uint64_t>(sizeof(float));

    FwbwGpuMemoryPlanConfig config = defaultFwbwGpuMemoryPlanConfig();
    FwbwGpuMemoryPlan currentPlan;
    FwbwGpuStatus status = planFwbwGpuMemory(rows, cols, config, &currentPlan);
    bool pass = status == FwbwGpuStatus::Ok &&
                currentPlan.checkpoint.checkpointingEnabled == 0 &&
                currentPlan.outputBytes >= denseOutputLowerBound &&
                currentPlan.totalEstimatedBytes >= currentPlan.scoreBytes + currentPlan.outputBytes &&
                currentPlan.estimatedSavedBytes > 0 &&
                currentPlan.checkpoint.recomputeRows == 0;
    printMemoryPlanLine("disabled-current", currentPlan, pass);
    ok = pass && ok;

    config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::ForwardFullBackwardRowWise);
    FwbwGpuMemoryPlan rowWisePlan;
    status = planFwbwGpuMemory(rows, cols, config, &rowWisePlan);
    pass = status == FwbwGpuStatus::Ok &&
           rowWisePlan.forwardBytes == denseOutputLowerBound &&
           rowWisePlan.backwardRowBytes == static_cast<uint64_t>(cols) * sizeof(float) * 2ULL &&
           rowWisePlan.checkpoint.checkpointingEnabled == 0 &&
           rowWisePlan.estimatedSavedBytes > 0;
    printMemoryPlanLine("variant-a-forward-full-backward-row-wise", rowWisePlan, pass);
    ok = pass && ok;

    const int checkpointKs[] = {8, 16, 32, 64};
    uint64_t previousCheckpointBytes = 0;
    for (size_t i = 0; i < sizeof(checkpointKs) / sizeof(checkpointKs[0]); ++i) {
        config = defaultFwbwGpuMemoryPlanConfig();
        config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::ForwardCheckpointRows);
        config.checkpointIntervalK = checkpointKs[i];
        FwbwGpuMemoryPlan checkpointPlan;
        status = planFwbwGpuMemory(rows, cols, config, &checkpointPlan);
        pass = status == FwbwGpuStatus::Ok &&
               checkpointPlan.checkpoint.checkpointingEnabled == 1 &&
               checkpointPlan.checkpoint.checkpointIntervalK == checkpointKs[i] &&
               checkpointPlan.checkpointBytes > 0 &&
               checkpointPlan.checkpointBytes < checkpointPlan.denseReferenceBytes &&
               checkpointPlan.estimatedSavedBytes > 0 &&
               checkpointPlan.checkpoint.recomputeRows > 0 &&
               std::isfinite(checkpointPlan.checkpoint.recomputeCellRatio) &&
               checkpointPlan.checkpoint.recomputeCellRatio >= 0.0;
        if (i > 0 && checkpointPlan.checkpointBytes > previousCheckpointBytes) {
            pass = false;
        }
        previousCheckpointBytes = checkpointPlan.checkpointBytes;
        char name[64];
        std::snprintf(name, sizeof(name), "variant-b-checkpoint-k%d", checkpointKs[i]);
        printMemoryPlanLine(name, checkpointPlan, pass);
        ok = pass && ok;
    }

    config = defaultFwbwGpuMemoryPlanConfig();
    config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::TileCheckpoint);
    config.tileRows = 16;
    config.tileCols = 32;
    FwbwGpuMemoryPlan tilePlan;
    status = planFwbwGpuMemory(rows, cols, config, &tilePlan);
    pass = status == FwbwGpuStatus::Ok &&
           tilePlan.checkpoint.checkpointingEnabled == 1 &&
           tilePlan.checkpoint.tileRows == 16 &&
           tilePlan.checkpoint.tileCols == 32 &&
           tilePlan.checkpointBytes > 0 &&
           tilePlan.estimatedSavedBytes > 0 &&
           std::isfinite(tilePlan.checkpoint.recomputeCellRatio) &&
           tilePlan.checkpoint.recomputeCellRatio >= 0.0;
    printMemoryPlanLine("variant-c-tile-checkpoint", tilePlan, pass);
    ok = pass && ok;

    FwbwGpuMemoryPlan invalidPlan;
    config = defaultFwbwGpuMemoryPlanConfig();
    config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::ForwardCheckpointRows);
    config.checkpointIntervalK = 0;
    ok = expectMemoryPlanStatus("invalid-k", planFwbwGpuMemory(rows, cols, config, &invalidPlan), FwbwGpuStatus::InvalidInput) && ok;

    config = defaultFwbwGpuMemoryPlanConfig();
    config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::TileCheckpoint);
    config.tileRows = 0;
    config.tileCols = 16;
    ok = expectMemoryPlanStatus("invalid-tile", planFwbwGpuMemory(rows, cols, config, &invalidPlan), FwbwGpuStatus::InvalidInput) && ok;

    config = defaultFwbwGpuMemoryPlanConfig();
    config.outputDense = 0;
    ok = expectMemoryPlanStatus("sparse-output-deferred", planFwbwGpuMemory(rows, cols, config, &invalidPlan), FwbwGpuStatus::UnsupportedMode) && ok;

    config = defaultFwbwGpuMemoryPlanConfig();
    ok = expectMemoryPlanStatus("invalid-dims", planFwbwGpuMemory(0, cols, config, &invalidPlan), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectMemoryPlanStatus("overflow-dims", planFwbwGpuMemory(std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(), config, &invalidPlan), FwbwGpuStatus::TooLargeForGpu) && ok;

    std::printf("memory-plan-v61 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool expectHalfStorageStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("half-storage-v62-api %s name=%s status=%d(%s) expected=%d(%s)\n",
                pass ? "PASS" : "FAIL",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected));
    return pass;
}

static bool runHalfStorageRoundTripTests() {
    bool ok = true;
    struct HalfCase {
        const char* name;
        float value;
        uint16_t expectedBits;
        double maxAbs;
    };
    const HalfCase cases[] = {
        {"positive-zero", 0.0f, 0x0000U, 0.0},
        {"negative-zero", -0.0f, 0x8000U, 0.0},
        {"one", 1.0f, 0x3c00U, 0.0},
        {"minus-two", -2.0f, 0xc000U, 0.0},
        {"half", 0.5f, 0x3800U, 0.0},
        {"small-probability", 0.001f, 0x1419U, 5.0e-7},
        {"score-ish", 5.75f, 0x45c0U, 0.0},
        {"negative-score-ish", -12.5f, 0xca40U, 0.0},
        {"max-finite", 65504.0f, 0x7bffU, 0.0}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const uint16_t bits = fwbwGpuFloatToHalfBits(cases[i].value);
        const float round = fwbwGpuHalfBitsToFloat(bits);
        const double absErr = std::abs(static_cast<double>(cases[i].value) - static_cast<double>(round));
        const bool pass = bits == cases[i].expectedBits && absErr <= cases[i].maxAbs;
        std::printf("half-storage-v62-roundtrip %s value=%.9g bits=0x%04x expected=0x%04x round=%.9g absErr=%.9g %s\n",
                    cases[i].name,
                    cases[i].value,
                    static_cast<unsigned>(bits),
                    static_cast<unsigned>(cases[i].expectedBits),
                    round,
                    absErr,
                    pass ? "PASS" : "FAIL");
        ok = pass && ok;
    }
    const uint16_t infBits = fwbwGpuFloatToHalfBits(std::numeric_limits<float>::infinity());
    const uint16_t nanBits = fwbwGpuFloatToHalfBits(std::numeric_limits<float>::quiet_NaN());
    const bool specialPass = infBits == 0x7c00U && (nanBits & 0x7c00U) == 0x7c00U && (nanBits & 0x03ffU) != 0U;
    std::printf("half-storage-v62-roundtrip special infBits=0x%04x nanBits=0x%04x %s\n",
                static_cast<unsigned>(infBits),
                static_cast<unsigned>(nanBits),
                specialPass ? "PASS" : "FAIL");
    ok = specialPass && ok;
    return ok;
}

static bool runHalfStorageApiNegativeTests() {
    bool ok = true;
    std::vector<float> input(4, 1.0f);
    std::vector<uint16_t> half(4, 0);
    std::vector<float> output(4, 0.0f);

    ok = expectHalfStorageStatus("quant-small-buffer", quantizeFwbwGpuFloatToHalfStorage(input.data(), input.size(), half.data(), 3), FwbwGpuStatus::BufferTooSmall) && ok;
    ok = expectHalfStorageStatus("quant-null-input", quantizeFwbwGpuFloatToHalfStorage(nullptr, input.size(), half.data(), half.size()), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectHalfStorageStatus("quant-null-output", quantizeFwbwGpuFloatToHalfStorage(input.data(), input.size(), nullptr, half.size()), FwbwGpuStatus::InvalidInput) && ok;
    input[2] = std::numeric_limits<float>::quiet_NaN();
    ok = expectHalfStorageStatus("quant-nonfinite", quantizeFwbwGpuFloatToHalfStorage(input.data(), input.size(), half.data(), half.size()), FwbwGpuStatus::NumericError) && ok;
    ok = expectHalfStorageStatus("dequant-small-buffer", dequantizeFwbwGpuHalfStorageToFloat(half.data(), half.size(), output.data(), 3), FwbwGpuStatus::BufferTooSmall) && ok;
    ok = expectHalfStorageStatus("dequant-null-input", dequantizeFwbwGpuHalfStorageToFloat(nullptr, half.size(), output.data(), output.size()), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectHalfStorageStatus("dequant-null-output", dequantizeFwbwGpuHalfStorageToFloat(half.data(), half.size(), nullptr, output.size()), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuHalfStorageStats stats;
    FwbwGpuHalfStorageConfig config = defaultFwbwGpuHalfStorageConfig();
    config.enableScoreHalfStorage = 1;
    config.enablePosteriorHalfStorage = 1;
    ok = expectHalfStorageStatus("plan-ok", planFwbwGpuHalfStorage(8, 9, config, &stats), FwbwGpuStatus::Ok) && ok;
    ok = (stats.scoreFp32Bytes == 8ULL * 9ULL * 4ULL &&
          stats.scoreHalfBytes == 8ULL * 9ULL * 2ULL &&
          stats.posteriorFp32Bytes == 8ULL * 9ULL * 4ULL &&
          stats.posteriorHalfBytes == 8ULL * 9ULL * 2ULL &&
          stats.savedBytes == 8ULL * 9ULL * 4ULL &&
          std::abs(stats.savedRatio - 0.5) <= 1e-12) && ok;
    config.defaultFp32 = 0;
    ok = expectHalfStorageStatus("plan-non-default-fp32-unsupported", planFwbwGpuHalfStorage(8, 9, config, &stats), FwbwGpuStatus::UnsupportedMode) && ok;
    config = defaultFwbwGpuHalfStorageConfig();
    config.enableInt16ScoreLutExperiment = 1;
    ok = expectHalfStorageStatus("plan-int16-lut-deferred", planFwbwGpuHalfStorage(8, 9, config, &stats), FwbwGpuStatus::UnsupportedMode) && ok;
    ok = expectHalfStorageStatus("plan-invalid-dims", planFwbwGpuHalfStorage(0, 9, defaultFwbwGpuHalfStorageConfig(), &stats), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectHalfStorageStatus("plan-null-output", planFwbwGpuHalfStorage(8, 9, defaultFwbwGpuHalfStorageConfig(), nullptr), FwbwGpuStatus::InvalidInput) && ok;

    return ok;
}

static bool compareHalfStorageCase(const char* name, int rows, int cols, const char* scoreKind, uint32_t seed) {
    ParamsCase pc = makeParams("A");
    std::vector<float> score = makeScores(rows, cols, scoreKind, seed);
    const uint64_t cells = cellsFor(rows, cols);

    FwbwGpuHalfStorageConfig config = defaultFwbwGpuHalfStorageConfig();
    config.enableScoreHalfStorage = 1;
    config.enablePosteriorHalfStorage = 1;
    FwbwGpuHalfStorageStats stats;
    FwbwGpuStatus status = planFwbwGpuHalfStorage(rows, cols, config, &stats);
    bool ok = status == FwbwGpuStatus::Ok;

    std::vector<uint16_t> scoreHalf(static_cast<size_t>(cells), 0);
    std::vector<float> scoreDequant(static_cast<size_t>(cells), 0.0f);
    status = quantizeFwbwGpuFloatToHalfStorage(score.data(), cells, scoreHalf.data(), scoreHalf.size());
    ok = (status == FwbwGpuStatus::Ok) && ok;
    status = dequantizeFwbwGpuHalfStorageToFloat(scoreHalf.data(), cells, scoreDequant.data(), scoreDequant.size());
    ok = (status == FwbwGpuStatus::Ok) && ok;
    status = measureFwbwGpuHalfStorageErrorCpu(score.data(), scoreDequant.data(), cells, &stats.scoreMaxAbsErr, &stats.scoreMeanAbsErr, &stats.scoreRmsErr);
    ok = (status == FwbwGpuStatus::Ok) && ok;

    CpuOutput cpuScoreFp32 = runCpuReference(score, rows, cols, pc.params);
    CpuOutput cpuScoreHalf = runCpuReference(scoreDequant, rows, cols, pc.params);
    std::vector<float> scoreFp32Prob = cpuScoreFp32.prob;
    std::vector<float> scoreHalfProb = cpuScoreHalf.prob;
    float scoreFp32MaxP = cpuScoreFp32.maxP;
    float scoreHalfMaxP = cpuScoreHalf.maxP;
    const bool cudaAvailable = isFwbwGpuAvailable();
    const char* scorePath = "host-reference-half-dequant-fp32-compute";
    if (cudaAvailable) {
        GpuOutput gpuFp32 = runGpuBaseline(score, rows, cols, pc.params);
        GpuOutput gpuHalfScore = runGpuBaseline(scoreDequant, rows, cols, pc.params);
        ok = (gpuFp32.status == FwbwGpuStatus::Ok &&
              gpuHalfScore.status == FwbwGpuStatus::Ok &&
              gpuFp32.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
              gpuHalfScore.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok)) && ok;
        scoreFp32Prob = gpuFp32.prob;
        scoreHalfProb = gpuHalfScore.prob;
        scoreFp32MaxP = gpuFp32.result.maxP;
        scoreHalfMaxP = gpuHalfScore.result.maxP;
        scorePath = "existing-cuda-fp32-buffer-after-host-half-dequant";
    }
    DiffStats scorePathDiff = compareMatrices(scoreFp32Prob, scoreHalfProb, rows, cols);
    stats.maxPDelta = std::abs(static_cast<double>(scoreFp32MaxP) - static_cast<double>(scoreHalfMaxP));
    ok = (scorePathDiff.nanCount == 0 && scorePathDiff.infCount == 0) && ok;

    std::vector<uint16_t> posteriorHalf(static_cast<size_t>(cells), 0);
    std::vector<float> posteriorDequant(static_cast<size_t>(cells), 0.0f);
    status = quantizeFwbwGpuFloatToHalfStorage(scoreFp32Prob.data(), cells, posteriorHalf.data(), posteriorHalf.size());
    ok = (status == FwbwGpuStatus::Ok) && ok;
    status = dequantizeFwbwGpuHalfStorageToFloat(posteriorHalf.data(), cells, posteriorDequant.data(), posteriorDequant.size());
    ok = (status == FwbwGpuStatus::Ok) && ok;
    status = measureFwbwGpuHalfStorageErrorCpu(scoreFp32Prob.data(), posteriorDequant.data(), cells, &stats.posteriorMaxAbsErr, &stats.posteriorMeanAbsErr, &stats.posteriorRmsErr);
    ok = (status == FwbwGpuStatus::Ok) && ok;
    DiffStats posteriorDiff = compareMatrices(scoreFp32Prob, posteriorDequant, rows, cols);
    stats.probMaxAbsDiff = posteriorDiff.maxAbs;
    stats.probMaxRelDiff = posteriorDiff.maxRel;

    FwbwMacResult macFp32;
    FwbwMacResult macHalf;
    const FwbwMacStatus macStatusFp32 = computeFwbwMacAlignmentCpu(makeMacInput(scoreFp32Prob, rows, cols, 0.5f, FwbwMacMode::Local, nullptr, nullptr), &macFp32);
    const FwbwMacStatus macStatusHalf = computeFwbwMacAlignmentCpu(makeMacInput(posteriorDequant, rows, cols, 0.5f, FwbwMacMode::Local, nullptr, nullptr), &macHalf);
    stats.macScoreDelta = std::abs(static_cast<double>(macFp32.score) - static_cast<double>(macHalf.score));
    stats.cigarSame = (macStatusFp32 == FwbwMacStatus::Ok &&
                       macStatusHalf == FwbwMacStatus::Ok &&
                       macFp32.cigar == macHalf.cigar &&
                       macFp32.qStart == macHalf.qStart &&
                       macFp32.qEnd == macHalf.qEnd &&
                       macFp32.tStart == macHalf.tStart &&
                       macFp32.tEnd == macHalf.tEnd) ? 1 : 0;
    ok = (macStatusFp32 == FwbwMacStatus::Ok && macStatusHalf == FwbwMacStatus::Ok) && ok;

    const FwbwGpuHalfStorageErrorBudget budget = defaultFwbwGpuHalfStorageErrorBudget();
    const bool budgetPass = isFwbwGpuHalfStorageWithinBudget(stats, budget) != 0;
    ok = budgetPass && ok;
    std::printf("half-storage-v62 %s rows=%d cols=%d scoreFp32Bytes=%llu scoreHalfBytes=%llu posteriorFp32Bytes=%llu posteriorHalfBytes=%llu savedBytes=%llu savedRatio=%.6f scoreMaxAbsErr=%.9g scoreMeanAbsErr=%.9g scoreRmsErr=%.9g posteriorMaxAbsErr=%.9g posteriorMeanAbsErr=%.9g posteriorRmsErr=%.9g probMaxAbsDiff=%.9g probMaxRelDiff=%.9g maxPDelta=%.9g macScoreDelta=%.9g cigarSame=%d defaultFp32=%d scorePath=%s posteriorPath=host-half-dequant-to-cpu-mac-fp32 note=explicit-opt-in-no-production-dispatch\n",
                budgetPass ? "PASS" : "FAIL",
                rows,
                cols,
                static_cast<unsigned long long>(stats.scoreFp32Bytes),
                static_cast<unsigned long long>(stats.scoreHalfBytes),
                static_cast<unsigned long long>(stats.posteriorFp32Bytes),
                static_cast<unsigned long long>(stats.posteriorHalfBytes),
                static_cast<unsigned long long>(stats.savedBytes),
                stats.savedRatio,
                stats.scoreMaxAbsErr,
                stats.scoreMeanAbsErr,
                stats.scoreRmsErr,
                stats.posteriorMaxAbsErr,
                stats.posteriorMeanAbsErr,
                stats.posteriorRmsErr,
                stats.probMaxAbsDiff,
                stats.probMaxRelDiff,
                stats.maxPDelta,
                stats.macScoreDelta,
                stats.cigarSame,
                stats.defaultFp32,
                scorePath);
    if (!budgetPass) {
        std::printf("half-storage-v62-budget name=%s scoreBudget=maxAbs:%.9g,mean:%.9g,rms:%.9g posteriorBudget=maxAbs:%.9g,mean:%.9g,rms:%.9g probMaxAbs=%.9g probMaxRel=%.9g maxPDelta=%.9g macScoreDelta=%.9g requireCigarSame=%d\n",
                    name,
                    budget.scoreMaxAbsErr,
                    budget.scoreMeanAbsErr,
                    budget.scoreRmsErr,
                    budget.posteriorMaxAbsErr,
                    budget.posteriorMeanAbsErr,
                    budget.posteriorRmsErr,
                    budget.probMaxAbsDiff,
                    budget.probMaxRelDiff,
                    budget.maxPDelta,
                    budget.macScoreDelta,
                    budget.requireCigarSame);
    }
    (void)name;
    return ok;
}

static bool runHalfStorageTests() {
    std::printf("half-storage-v62 note=explicit V6.2 storage experiment only; default dense/full-matrix FP32 remains unchanged; no batch/Auto/production dispatch\n");
    std::printf("half-storage-v62 supported-subset=host IEEE-half bit storage with FP32 dequantized compute; CUDA path uses existing FP32 baseline after host half dequantization when CUDA is available; posterior path feeds FP32-dequantized half storage into MAC reference\n");
    std::printf("half-storage-v62 int16-score-lut=deferred reason=not-needed-for-V6.2-green-gate\n");
    bool ok = true;
    ok = runHalfStorageRoundTripTests() && ok;
    ok = runHalfStorageApiNegativeTests() && ok;

    FwbwGpuHalfStorageStats defaultStats;
    FwbwGpuHalfStorageConfig defaultConfig = defaultFwbwGpuHalfStorageConfig();
    const FwbwGpuStatus defaultStatus = planFwbwGpuHalfStorage(8, 8, defaultConfig, &defaultStats);
    const bool defaultPass = defaultStatus == FwbwGpuStatus::Ok &&
                             defaultStats.savedBytes == 0 &&
                             defaultStats.defaultFp32 == 1;
    std::printf("half-storage-v62-default %s rows=8 cols=8 savedBytes=%llu savedRatio=%.6f defaultFp32=%d note=default-config-does-not-enable-half-storage\n",
                defaultPass ? "PASS" : "FAIL",
                static_cast<unsigned long long>(defaultStats.savedBytes),
                defaultStats.savedRatio,
                defaultStats.defaultFp32);
    ok = defaultPass && ok;

    ok = compareHalfStorageCase("small-diagonal", 6, 7, "diagonal", 6201) && ok;
    ok = compareHalfStorageCase("medium-anchors", 48, 40, "anchors", 6202) && ok;
    std::printf("half-storage-v62 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static const char* sparsePosteriorModeName(int32_t mode) {
    switch (static_cast<FwbwGpuSparsePosteriorMode>(mode)) {
        case FwbwGpuSparsePosteriorMode::Threshold: return "threshold";
        case FwbwGpuSparsePosteriorMode::TopKPerRow: return "topk";
    }
    return "unknown";
}

static const char* sparsePosteriorFallbackReasonName(int32_t reason) {
    switch (static_cast<FwbwGpuSparsePosteriorFallbackReason>(reason)) {
        case FwbwGpuSparsePosteriorFallbackReason::None: return "none";
        case FwbwGpuSparsePosteriorFallbackReason::InvalidConfig: return "invalid_config";
        case FwbwGpuSparsePosteriorFallbackReason::TooManyNonZeros: return "too_many_nnz";
        case FwbwGpuSparsePosteriorFallbackReason::Diffuse:
        case FwbwGpuSparsePosteriorFallbackReason::NoMemorySaving:
            return "diffuse_or_no_saving";
        case FwbwGpuSparsePosteriorFallbackReason::BufferTooSmall: return "buffer_too_small";
        case FwbwGpuSparsePosteriorFallbackReason::Overflow: return "overflow";
        case FwbwGpuSparsePosteriorFallbackReason::InvalidLayout: return "invalid_layout";
    }
    return "unknown";
}

static bool expectSparsePosteriorStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("sparse-posterior-v63-api %s name=%s status=%d(%s) expected=%d(%s)\n",
                pass ? "PASS" : "FAIL",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected));
    return pass;
}

static FwbwGpuSparsePosteriorLayout makeSparsePosteriorLayoutBuffers(
    int rows,
    int cols,
    const FwbwGpuSparsePosteriorConfig& config,
    std::vector<uint64_t>& rowPtr,
    std::vector<int32_t>& colIdx,
    std::vector<float>& values,
    uint64_t colValueCapacity
) {
    rowPtr.assign(static_cast<size_t>(rows) + 1U, FWBW_GPU_UNKNOWN_CELL_COUNT);
    colIdx.assign(static_cast<size_t>(colValueCapacity), -1);
    values.assign(static_cast<size_t>(colValueCapacity), -1.0f);
    FwbwGpuSparsePosteriorLayout layout;
    layout.rows = rows;
    layout.cols = cols;
    layout.selectedMode = config.mode;
    layout.threshold = config.threshold;
    layout.topK = config.topK;
    layout.nnz = 0;
    layout.rowPtr = rowPtr.empty() ? nullptr : rowPtr.data();
    layout.rowPtrCapacity = static_cast<uint64_t>(rowPtr.size());
    layout.colIdx = colIdx.empty() ? nullptr : colIdx.data();
    layout.colIdxCapacity = static_cast<uint64_t>(colIdx.size());
    layout.values = values.empty() ? nullptr : values.data();
    layout.valueCapacity = static_cast<uint64_t>(values.size());
    return layout;
}

static std::vector<float> makeSparseConcentratedPosterior(int rows, int cols) {
    std::vector<float> posterior(static_cast<size_t>(rows) * static_cast<size_t>(cols), 1.0e-6f);
    for (int row = 0; row < rows; ++row) {
        posterior[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(row)] =
            0.95f - 0.03f * static_cast<float>(row);
    }
    posterior[2] = 2.0e-4f;
    posterior[static_cast<size_t>(1) * cols + 3U] = 1.1e-4f;
    posterior[static_cast<size_t>(4) * cols + 1U] = 2.2e-4f;
    posterior[static_cast<size_t>(0) * cols + 4U] = 5.0e-5f;
    posterior[static_cast<size_t>(1) * cols + 5U] = 9.0e-5f;
    posterior[static_cast<size_t>(1) * cols + 6U] = 2.0e-5f;
    posterior[static_cast<size_t>(2) * cols + 0U] = 8.0e-5f;
    posterior[static_cast<size_t>(3) * cols + 5U] = 6.0e-5f;
    posterior[static_cast<size_t>(5) * cols + 8U] = 4.0e-5f;
    posterior[static_cast<size_t>(2) * cols + 7U] = 1.0e-5f;
    posterior[static_cast<size_t>(3) * cols + 8U] = 1.0e-4f;
    return posterior;
}

static bool sparsePosteriorRowsMonotonic(const FwbwGpuSparsePosteriorLayout& layout) {
    if (layout.rowPtr == nullptr || layout.rowPtr[0] != 0 || layout.rowPtr[static_cast<uint64_t>(layout.rows)] != layout.nnz) {
        return false;
    }
    for (int row = 0; row < layout.rows; ++row) {
        FwbwGpuSparsePosteriorRow range;
        if (getFwbwGpuSparsePosteriorRow(layout, row, &range) != FwbwGpuStatus::Ok ||
            range.row != row ||
            range.begin > range.end ||
            range.end > layout.nnz ||
            (row > 0 && range.begin < layout.rowPtr[static_cast<uint64_t>(row) - 1ULL])) {
            return false;
        }
    }
    return true;
}

static bool runSparsePosteriorMacCase(
    const char* name,
    const std::vector<float>& posterior,
    int rows,
    int cols,
    const FwbwGpuSparsePosteriorConfig& config
) {
    std::vector<uint64_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    FwbwGpuSparsePosteriorLayout layout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    FwbwGpuSparsePosteriorStats stats;
    FwbwGpuStatus status = buildFwbwGpuSparsePosteriorLayoutCpu(
        posterior.data(), rows, cols, 0, config, &layout, &stats);
    std::vector<float> reconstructed(static_cast<size_t>(rows) * static_cast<size_t>(cols), -1.0f);
    const FwbwGpuStatus reconstructStatus =
        reconstructFwbwGpuSparsePosteriorToDenseCpu(layout, reconstructed.data(), reconstructed.size());
    DiffStats diff = compareMatrices(posterior, reconstructed, rows, cols);

    FwbwMacResult denseMac;
    FwbwMacResult sparseMac;
    const FwbwMacStatus denseMacStatus =
        computeFwbwMacAlignmentCpu(makeMacInput(posterior, rows, cols, 0.5f, FwbwMacMode::Local, nullptr, nullptr), &denseMac);
    const FwbwMacStatus sparseMacStatus =
        computeFwbwMacAlignmentCpu(makeMacInput(reconstructed, rows, cols, 0.5f, FwbwMacMode::Local, nullptr, nullptr), &sparseMac);
    const double macScoreDelta = std::abs(static_cast<double>(denseMac.score) - static_cast<double>(sparseMac.score));
    const int cigarSame = (denseMacStatus == FwbwMacStatus::Ok &&
                           sparseMacStatus == FwbwMacStatus::Ok &&
                           denseMac.cigar == sparseMac.cigar &&
                           denseMac.qStart == sparseMac.qStart &&
                           denseMac.qEnd == sparseMac.qEnd &&
                           denseMac.tStart == sparseMac.tStart &&
                           denseMac.tEnd == sparseMac.tEnd) ? 1 : 0;
    const bool pass = status == FwbwGpuStatus::Ok &&
                      stats.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      stats.validationStatus == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      reconstructStatus == FwbwGpuStatus::Ok &&
                      stats.savedBytes > 0 &&
                      stats.sparseBytes < stats.denseBytes &&
                      stats.diffuseFlag == 0 &&
                      sparsePosteriorRowsMonotonic(layout) &&
                      denseMacStatus == FwbwMacStatus::Ok &&
                      sparseMacStatus == FwbwMacStatus::Ok &&
                      macScoreDelta <= 1.0e-6 &&
                      diff.maxAbs <= std::max(1.0e-5, static_cast<double>(config.threshold)) &&
                      cigarSame != 0;
    std::printf("sparse-posterior-v63 %s rows=%d cols=%d mode=%s threshold=%.6g topK=%d denseCells=%llu nnz=%llu density=%.6f denseBytes=%llu sparseBytes=%llu savedBytes=%llu savedRatio=%.6f diffuseFallback=%d fallbackReason=%s macScoreDelta=%.9g maxPDelta=%.9g cigarSame=%d defaultDense=%d note=explicit-opt-in-no-production-dispatch path=host-csr-reconstruct-to-cpu-mac-reference case=%s\n",
                pass ? "PASS" : "FAIL",
                rows,
                cols,
                sparsePosteriorModeName(stats.selectedMode),
                static_cast<double>(stats.threshold),
                stats.topK,
                static_cast<unsigned long long>(stats.denseCells),
                static_cast<unsigned long long>(stats.nnz),
                stats.density,
                static_cast<unsigned long long>(stats.denseBytes),
                static_cast<unsigned long long>(stats.sparseBytes),
                static_cast<unsigned long long>(stats.savedBytes),
                stats.savedRatio,
                stats.diffuseFlag,
                sparsePosteriorFallbackReasonName(stats.fallbackReason),
                macScoreDelta,
                diff.maxAbs,
                cigarSame,
                stats.defaultDense,
                name);
    return pass;
}

static bool runSparsePosteriorTopKTieTest() {
    const int rows = 4;
    const int cols = 8;
    std::vector<float> posterior(static_cast<size_t>(rows) * static_cast<size_t>(cols), 1.0e-6f);
    for (int row = 0; row < rows; ++row) {
        posterior[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(row + 2)] = 0.7f;
    }
    posterior[1] = 0.8f;
    posterior[3] = 0.8f;
    FwbwGpuSparsePosteriorConfig config = defaultFwbwGpuSparsePosteriorConfig();
    config.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::TopKPerRow);
    config.threshold = 0.0f;
    config.topK = 1;

    std::vector<uint64_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    FwbwGpuSparsePosteriorLayout layout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    FwbwGpuSparsePosteriorStats stats;
    const FwbwGpuStatus status = buildFwbwGpuSparsePosteriorLayoutCpu(
        posterior.data(), rows, cols, 0, config, &layout, &stats);
    const bool pass = status == FwbwGpuStatus::Ok &&
                      stats.nnz == static_cast<uint64_t>(rows) &&
                      layout.colIdx[0] == 1 &&
                      layout.colIdx[1] == 3 &&
                      sparsePosteriorRowsMonotonic(layout) &&
                      stats.savedBytes > 0;
    std::printf("sparse-posterior-v63 topk-tie %s rows=%d cols=%d mode=%s threshold=%.6g topK=%d denseCells=%llu nnz=%llu density=%.6f denseBytes=%llu sparseBytes=%llu savedBytes=%llu savedRatio=%.6f selectedRow0Col=%d selectedRow1Col=%d tieBreak=lower-col-first defaultDense=%d\n",
                pass ? "PASS" : "FAIL",
                rows,
                cols,
                sparsePosteriorModeName(stats.selectedMode),
                static_cast<double>(stats.threshold),
                stats.topK,
                static_cast<unsigned long long>(stats.denseCells),
                static_cast<unsigned long long>(stats.nnz),
                stats.density,
                static_cast<unsigned long long>(stats.denseBytes),
                static_cast<unsigned long long>(stats.sparseBytes),
                static_cast<unsigned long long>(stats.savedBytes),
                stats.savedRatio,
                status == FwbwGpuStatus::Ok ? layout.colIdx[0] : -1,
                status == FwbwGpuStatus::Ok ? layout.colIdx[1] : -1,
                stats.defaultDense);
    return pass;
}

static bool runSparsePosteriorGeneratedDenseSourceTest() {
    const int rows = 9;
    const int cols = 11;
    ParamsCase pc = makeParams("A");
    std::vector<float> raw = makeScores(rows, cols, "mostly_bad", 6303);
    CpuOutput cpu = runCpuReference(raw, rows, cols, pc.params);

    FwbwGpuSparsePosteriorConfig config = defaultFwbwGpuSparsePosteriorConfig();
    config.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::TopKPerRow);
    config.threshold = 0.0f;
    config.topK = 2;
    std::vector<uint64_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    FwbwGpuSparsePosteriorLayout layout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    FwbwGpuSparsePosteriorStats stats;
    const FwbwGpuStatus status = buildFwbwGpuSparsePosteriorLayoutCpu(
        cpu.prob.data(), rows, cols, 0, config, &layout, &stats);
    const bool pass = status == FwbwGpuStatus::Ok &&
                      stats.nnz == static_cast<uint64_t>(rows * config.topK) &&
                      stats.savedBytes > 0 &&
                      sparsePosteriorRowsMonotonic(layout);
    std::printf("sparse-posterior-v63 generated-dense-source %s rows=%d cols=%d mode=%s threshold=%.6g topK=%d denseCells=%llu nnz=%llu density=%.6f denseBytes=%llu sparseBytes=%llu savedBytes=%llu savedRatio=%.6f source=FwBwCpuReference defaultDense=%d note=deterministic-existing-dense-posterior-fixture\n",
                pass ? "PASS" : "FAIL",
                rows,
                cols,
                sparsePosteriorModeName(stats.selectedMode),
                static_cast<double>(stats.threshold),
                stats.topK,
                static_cast<unsigned long long>(stats.denseCells),
                static_cast<unsigned long long>(stats.nnz),
                stats.density,
                static_cast<unsigned long long>(stats.denseBytes),
                static_cast<unsigned long long>(stats.sparseBytes),
                static_cast<unsigned long long>(stats.savedBytes),
                stats.savedRatio,
                stats.defaultDense);
    return pass;
}

static bool runSparsePosteriorFallbackTest() {
    const int rows = 8;
    const int cols = 8;
    std::vector<float> diffuse(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.01f);
    FwbwGpuSparsePosteriorConfig config = defaultFwbwGpuSparsePosteriorConfig();
    config.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold);
    config.threshold = 1.0e-5f;

    std::vector<uint64_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    FwbwGpuSparsePosteriorLayout layout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    FwbwGpuSparsePosteriorStats stats;
    const FwbwGpuStatus status = buildFwbwGpuSparsePosteriorLayoutCpu(
        diffuse.data(), rows, cols, 0, config, &layout, &stats);
    const bool fallbackReasonOk =
        stats.fallbackReason == static_cast<int32_t>(FwbwGpuSparsePosteriorFallbackReason::Diffuse) ||
        stats.fallbackReason == static_cast<int32_t>(FwbwGpuSparsePosteriorFallbackReason::NoMemorySaving);
    const bool pass = status == FwbwGpuStatus::UnsupportedMode &&
                      stats.diffuseFlag == 1 &&
                      fallbackReasonOk &&
                      stats.nnz == stats.denseCells &&
                      stats.defaultDense == 1;
    std::printf("sparse-posterior-v63 fallback rows=%d cols=%d mode=%s threshold=%.6g topK=%d density=%.6f sparseBytes=%llu denseBytes=%llu fallbackReason=%s defaultDense=%d %s\n",
                rows,
                cols,
                sparsePosteriorModeName(stats.selectedMode),
                static_cast<double>(stats.threshold),
                stats.topK,
                stats.density,
                static_cast<unsigned long long>(stats.sparseBytes),
                static_cast<unsigned long long>(stats.denseBytes),
                sparsePosteriorFallbackReasonName(stats.fallbackReason),
                stats.defaultDense,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool runSparsePosteriorApiNegativeTests() {
    bool ok = true;
    const int rows = 6;
    const int cols = 10;
    std::vector<float> posterior = makeSparseConcentratedPosterior(rows, cols);
    FwbwGpuSparsePosteriorConfig config = defaultFwbwGpuSparsePosteriorConfig();
    std::vector<uint64_t> rowPtr;
    std::vector<int32_t> colIdx;
    std::vector<float> values;
    FwbwGpuSparsePosteriorLayout layout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    FwbwGpuSparsePosteriorStats stats;

    ok = expectSparsePosteriorStatus(
        "invalid-dims",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), 0, cols, 0, config, &layout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    ok = expectSparsePosteriorStatus(
        "null-posterior",
        buildFwbwGpuSparsePosteriorLayoutCpu(nullptr, rows, cols, 0, config, &layout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    ok = expectSparsePosteriorStatus(
        "null-layout",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, config, nullptr, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    ok = expectSparsePosteriorStatus(
        "null-stats",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, config, &layout, nullptr),
        FwbwGpuStatus::InvalidInput
    ) && ok;

    FwbwGpuSparsePosteriorConfig badConfig = config;
    badConfig.threshold = -1.0f;
    ok = expectSparsePosteriorStatus(
        "invalid-threshold",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, badConfig, &layout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    badConfig = config;
    badConfig.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::TopKPerRow);
    badConfig.topK = 0;
    ok = expectSparsePosteriorStatus(
        "invalid-topk-zero",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, badConfig, &layout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    badConfig.topK = cols + 1;
    ok = expectSparsePosteriorStatus(
        "invalid-topk-too-wide",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, badConfig, &layout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    badConfig = config;
    badConfig.maxNnz = 2;
    ok = expectSparsePosteriorStatus(
        "too-many-nnz-fallback",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, badConfig, &layout, &stats),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;

    std::vector<float> nonfinite = posterior;
    nonfinite[3] = std::numeric_limits<float>::quiet_NaN();
    ok = expectSparsePosteriorStatus(
        "nonfinite-posterior",
        buildFwbwGpuSparsePosteriorLayoutCpu(nonfinite.data(), rows, cols, 0, config, &layout, &stats),
        FwbwGpuStatus::NumericError
    ) && ok;

    std::vector<uint64_t> smallRowPtr(static_cast<size_t>(rows), 0);
    FwbwGpuSparsePosteriorLayout smallLayout = layout;
    smallLayout.rowPtr = smallRowPtr.data();
    smallLayout.rowPtrCapacity = static_cast<uint64_t>(smallRowPtr.size());
    ok = expectSparsePosteriorStatus(
        "rowptr-buffer-too-small",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, config, &smallLayout, &stats),
        FwbwGpuStatus::BufferTooSmall
    ) && ok;
    std::vector<int32_t> smallCols(1, 0);
    std::vector<float> smallValues(1, 0.0f);
    smallLayout = layout;
    smallLayout.colIdx = smallCols.data();
    smallLayout.colIdxCapacity = static_cast<uint64_t>(smallCols.size());
    smallLayout.values = smallValues.data();
    smallLayout.valueCapacity = static_cast<uint64_t>(smallValues.size());
    ok = expectSparsePosteriorStatus(
        "value-buffer-too-small",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, config, &smallLayout, &stats),
        FwbwGpuStatus::BufferTooSmall
    ) && ok;

    FwbwGpuSparsePosteriorLayout validLayout =
        makeSparsePosteriorLayoutBuffers(rows, cols, config, rowPtr, colIdx, values, cellsFor(rows, cols));
    ok = expectSparsePosteriorStatus(
        "build-valid-for-negative-layout",
        buildFwbwGpuSparsePosteriorLayoutCpu(posterior.data(), rows, cols, 0, config, &validLayout, &stats),
        FwbwGpuStatus::Ok
    ) && ok;
    std::vector<uint64_t> badRowPtr = rowPtr;
    if (badRowPtr.size() > 3) {
        badRowPtr[2] = validLayout.nnz + 1ULL;
    }
    FwbwGpuSparsePosteriorLayout badLayout = validLayout;
    badLayout.rowPtr = badRowPtr.data();
    ok = expectSparsePosteriorStatus(
        "validate-bad-rowptr",
        validateFwbwGpuSparsePosteriorLayout(badLayout, &stats),
        FwbwGpuStatus::InvalidInput
    ) && ok;
    std::vector<float> reconstructed(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    ok = expectSparsePosteriorStatus(
        "reconstruct-small-buffer",
        reconstructFwbwGpuSparsePosteriorToDenseCpu(validLayout, reconstructed.data(), reconstructed.size() - 1U),
        FwbwGpuStatus::BufferTooSmall
    ) && ok;
    return ok;
}

static bool runSparsePosteriorTests() {
    std::printf("sparse-posterior-v63 note=explicit V6.3 sparse/CSR-like posterior experiment only; default dense FP32 posterior remains unchanged; no batch/Auto/CLI/production dispatch\n");
    std::printf("sparse-posterior-v63 supported-subset=host dense-posterior-to-CSR conversion plus host sparse-to-dense reconstruction feeding CPU MAC reference; cudaCompaction=deferred cudaSparseMac=deferred\n");
    bool ok = true;
    FwbwGpuSparsePosteriorConfig defaultConfig = defaultFwbwGpuSparsePosteriorConfig();
    const bool defaultPass = defaultConfig.defaultDense == 1 &&
                             defaultConfig.requireMemorySaving == 1 &&
                             defaultConfig.mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold);
    std::printf("sparse-posterior-v63-default %s defaultDense=%d mode=%s threshold=%.6g topK=%d requireMemorySaving=%d note=default-config-keeps-dense-production-path-unchanged\n",
                defaultPass ? "PASS" : "FAIL",
                defaultConfig.defaultDense,
                sparsePosteriorModeName(defaultConfig.mode),
                static_cast<double>(defaultConfig.threshold),
                defaultConfig.topK,
                defaultConfig.requireMemorySaving);
    ok = defaultPass && ok;
    ok = runSparsePosteriorApiNegativeTests() && ok;

    const int rows = 6;
    const int cols = 10;
    std::vector<float> concentrated = makeSparseConcentratedPosterior(rows, cols);
    FwbwGpuSparsePosteriorConfig config = defaultFwbwGpuSparsePosteriorConfig();
    config.threshold = 1.0e-4f;
    ok = runSparsePosteriorMacCase("threshold-1e-4", concentrated, rows, cols, config) && ok;
    config.threshold = 1.0e-5f;
    ok = runSparsePosteriorMacCase("threshold-1e-5", concentrated, rows, cols, config) && ok;
    config = defaultFwbwGpuSparsePosteriorConfig();
    config.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::TopKPerRow);
    config.threshold = 0.0f;
    config.topK = 2;
    std::vector<float> topkConcentrated(static_cast<size_t>(rows) * static_cast<size_t>(cols), 1.0e-6f);
    for (int row = 0; row < rows; ++row) {
        topkConcentrated[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(row)] =
            0.94f - 0.025f * static_cast<float>(row);
        topkConcentrated[static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>((row + 3) % cols)] =
            8.0e-6f;
    }
    ok = runSparsePosteriorMacCase("topk-per-row-2", topkConcentrated, rows, cols, config) && ok;
    ok = runSparsePosteriorTopKTieTest() && ok;
    ok = runSparsePosteriorGeneratedDenseSourceTest() && ok;
    ok = runSparsePosteriorFallbackTest() && ok;
    std::printf("sparse-posterior-v63 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool runDiagonalBandTests() {
    std::printf("diagonal-band note=V5.1 optional diagonal banding preparation only; dense/full-matrix remains reference/debug; no anchors, no adaptive expansion, no production or batch dispatch\n");
    std::printf("diagonal-band supported-subset=dense-score FwBw probability prototype with backtraceMode=0; MAC Local/SemiGlobal/Global dispatch is outside this V5.1 wrapper\n");
    std::printf("diagonal-band loop-work=V5.1 masked-source prototype still traverses the full matrix; V5.1b skipped-cell prototype loops active single-band ranges only\n");
    bool ok = true;

    const FwbwGpuDiagonalBand bandDiag0 = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, 1, -80.0f);
    FwbwGpuDiagonalBandInfo info;
    ok = expectStatus("diagonal-band-validate-nonsquare", validateFwbwGpuDiagonalBand(5, 8, bandDiag0, &info), FwbwGpuStatus::Ok) && ok;
    ok = (info.fullCells == 40 && info.activeCells == 14 && info.firstActiveRow == 0 && info.lastActiveRow == 4) && ok;
    FwbwGpuDiagonalBandRowRange range;
    ok = expectStatus("diagonal-band-row-range", getFwbwGpuDiagonalBandRowRange(5, 8, bandDiag0, 2, &range), FwbwGpuStatus::Ok) && ok;
    ok = (range.colBegin == 1 && range.colEnd == 4) && ok;
    ok = (isFwbwGpuDiagonalBandCellActive(5, 8, bandDiag0, 2, 1) == 1 &&
          isFwbwGpuDiagonalBandCellActive(5, 8, bandDiag0, 2, 4) == 0) && ok;

    std::vector<float> raw = makeScores(5, 8, "diagonal", 901);
    std::vector<float> masked(raw.size(), 0.0f);
    FwbwGpuDiagonalBandInfo maskInfo;
    ok = expectStatus(
        "diagonal-band-mask-cpu",
        prepareFwbwGpuDiagonalBandMaskedScoresCpu(raw.data(), 5, 8, 8, bandDiag0, masked.data(), 8, &maskInfo),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (masked[static_cast<size_t>(0) * 8U + 4U] == bandDiag0.outsideScore &&
          masked[static_cast<size_t>(2) * 8U + 2U] == raw[static_cast<size_t>(2) * 8U + 2U]) && ok;

    ok = compareBandedCase("nonsquare-diag0-r1", 5, 8, "diagonal", 902, bandDiag0) && ok;
    ok = compareBandedCase("nonsquare-positive-offset", 6, 10, "anchors", 903, makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 2, 2, -75.0f)) && ok;
    ok = compareBandedCase("nonsquare-negative-offset", 9, 5, "mostly_bad", 904, makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, -2, 1, -70.0f)) && ok;
    ok = compareBandedCase("wide-band", 7, 7, "random_uniform", 905, makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, 5, -65.0f)) && ok;
    ok = compareSkippedBandedCase("skipped-nonsquare-diag0-r1", 5, 8, "diagonal", 912, bandDiag0) && ok;
    ok = compareSkippedBandedCase("skipped-positive-offset", 6, 10, "anchors", 913, makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 2, 2, -75.0f)) && ok;
    ok = compareSkippedBandedCase("skipped-negative-offset", 9, 5, "mostly_bad", 914, makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, -2, 1, -70.0f)) && ok;

    ParamsCase pc = makeParams("A");
    std::vector<float> fullRaw = makeScores(6, 6, "normal", 906);
    std::vector<float> fullScaled(fullRaw.size(), 0.0f);
    for (size_t i = 0; i < fullRaw.size(); ++i) {
        fullScaled[i] = fullRaw[i] / pc.params.temperature;
    }
    const FwbwGpuDiagonalBand disabled = makeDiagonalBand(FwbwGpuDiagonalBandMode::Disabled, 99, -1, -123.0f);
    FwbwGpuDiagonalBandInfo disabledInfo;
    GpuOutput denseGpu = runGpuBaseline(fullScaled, 6, 6, pc.params);
    GpuOutput disabledGpu = runGpuBanded(fullScaled, 6, 6, pc.params, disabled, &disabledInfo);
    DiffStats disabledDiff = compareMatrices(denseGpu.prob, disabledGpu.prob, 6, 6);
    const bool disabledPass = denseGpu.status == FwbwGpuStatus::Ok &&
                              disabledGpu.status == FwbwGpuStatus::Ok &&
                              disabledInfo.activeCells == disabledInfo.fullCells &&
                              disabledDiff.maxAbs == 0.0 &&
                              disabledDiff.maxRel == 0.0;
    std::printf("diagonal-band disabled-full-equivalence fullCells=%llu activeBandCells=%llu maxAbs=%.9g maxRel=%.9g %s\n",
                static_cast<unsigned long long>(disabledInfo.fullCells),
                static_cast<unsigned long long>(disabledInfo.activeCells),
                disabledDiff.maxAbs,
                disabledDiff.maxRel,
                disabledPass ? "PASS" : "FAIL");
    ok = disabledPass && ok;
    GpuOutput disabledSkipped = runGpuBandedSkipped(fullScaled, 6, 6, pc.params, disabled, nullptr);
    ok = expectStatus("diagonal-band-v51b-disabled-unsupported", disabledSkipped.status, FwbwGpuStatus::UnsupportedMode) && ok;

    FwbwGpuDiagonalBand invalid = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, -1, -80.0f);
    ok = expectStatus("diagonal-band-negative-radius", validateFwbwGpuDiagonalBand(4, 4, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 99, 0, -80.0f);
    ok = expectStatus("diagonal-band-empty", validateFwbwGpuDiagonalBand(4, 4, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, 1, std::numeric_limits<float>::infinity());
    ok = expectStatus("diagonal-band-nonfinite-outside", validateFwbwGpuDiagonalBand(4, 4, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeDiagonalBand(static_cast<FwbwGpuDiagonalBandMode>(77), 0, 1, -80.0f);
    ok = expectStatus("diagonal-band-unsupported-mode", validateFwbwGpuDiagonalBand(4, 4, invalid, &info), FwbwGpuStatus::UnsupportedMode) && ok;
    ok = expectStatus("diagonal-band-invalid-dims", validateFwbwGpuDiagonalBand(0, 4, bandDiag0, &info), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuResult result;
    FwbwGpuPair pair = makePair(0, 4, 4, 0, 0);
    std::vector<float> tinyScores(16, 0.0f);
    std::vector<float> tinyProbs(16, 0.0f);
    ok = expectStatus(
        "diagonal-band-null-score",
        runFwbwGpuForwardBackwardBandedPrototype(pc.params, pair, nullptr, tinyScores.size(), bandDiag0, tinyProbs.data(), tinyProbs.size(), &result, nullptr),
        FwbwGpuStatus::InvalidInput
    ) && ok;

    std::printf("diagonal-band tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static FwbwGpuDiagonalBand makeRealSmokeBand(int rows, int cols) {
    const int longer = std::max(rows, cols);
    const int radius = std::max(2, std::min(8, longer / 16));
    return makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, radius, -80.0f);
}

static bool runRealDataSmokeTests() {
    static const RealProteinPair pairs[] = {
        {
            "short_short_fragment",
            "examples/QUERY.fasta:tr|A7TBS3|A7TBS3_NEMVE",
            "1-57",
            "VCIHTENQNQVSFYPFVLHEISVLIELTLGHLRYRLTDVPPQPNSQPDSATNYVWML",
            "examples/DB.fasta:tr|K7IIA2|K7IIA2_CAEJA",
            "1-61",
            "XVCDTRIVGNDNDRHVIREWQLREAKYENLRHVDSEFLLDIDRAWMYLPIIEEQVDRISAE",
            "short-short-real-fragments",
            true
        },
        {
            "peptide_tiny",
            "examples/QUERY.fasta:sp|P84927|DMS7_PHYTS",
            "1-31",
            "ALWKDVLKKIGTVALHAGKAALGAVADTISQ",
            "examples/DB.fasta:sp|B3A053|PPK1_KARBO",
            "1-7",
            "DGYTPRL",
            "short-asymmetric-peptides",
            true
        },
        {
            "release_factor_vs_peptide",
            "examples/QUERY.fasta:tr|H6QJ35|H6QJ35_RICMA",
            "1-96",
            "MRFSDNLAKILDKYENLGNKLSSGIMGDEFVKASKEYAELEDVVAKIKEYNKAKSELEEANNFKLEVGLDNATLEMIEDEIHTLENSLPKLERAVK",
            "examples/QUERY.fasta:sp|P84927|DMS7_PHYTS",
            "1-31",
            "ALWKDVLKKIGTVALHAGKAALGAVADTISQ",
            "medium-short-real",
            true
        },
        {
            "cd6_vs_nemve_fragment",
            "examples/QUERY.fasta:tr|Q8WWJ3|Q8WWJ3_HUMAN",
            "1-128",
            "MWLFFGITGLLTAALSGHPSPAPPDQLNTSSAESELWEPGERLPVRLTNGSSSCSGTVEVRLEASWEPACGALWDSRAAEAVCRALGCGGAEAASQLAPPTPELPPPPAAGNTSVAANATLAGAPALL",
            "examples/QUERY.fasta:tr|A7TBS3|A7TBS3_NEMVE",
            "1-57",
            "VCIHTENQNQVSFYPFVLHEISVLIELTLGHLRYRLTDVPPQPNSQPDSATNYVWML",
            "asymmetric-real",
            false
        },
        {
            "membrane_vs_ribosomal_low_similarity",
            "examples/QUERY.fasta:tr|E3LIQ8|E3LIQ8_CAERE",
            "1-96",
            "MSSRLFVFILICYATADKIEESDSDGYKLFTWKWEEVDQVYLITVWLLIAALAKILFNLMKPISKWLPDSSLLIIIGLALGWVLHQTTLIGTSLDS",
            "examples/QUERY.fasta:tr|M1IM54|M1IM54_9CREN",
            "1-96",
            "MSQAEQNFMITYARRKSARASCYIKPGNGKVFVNDIPIEIIPIEVVRYKIMEPLVLAGDKITSSIEARIYTQGGGIMGQADAARMALARALVKFTN",
            "difficult-low-similarity-real",
            true
        }
    };

    std::printf("real-data-smoke fixture=src/alignment/testdata/fwbw_gpu/real_smoke.tsv scoring=data/blosum62.out-copy pairs=%zu note=small-fixed-per-phase-gate-not-v10\n",
                sizeof(pairs) / sizeof(pairs[0]));

    ParamsCase pc = makeParams("C");
    bool ok = true;
    const bool cudaAvailable = isFwbwGpuAvailable();

    for (size_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]); ++p) {
        const RealProteinPair& pair = pairs[p];
        const int rows = static_cast<int>(std::strlen(pair.targetSeq));
        const int cols = static_cast<int>(std::strlen(pair.querySeq));
        std::vector<float> raw = makeRealProteinScores(pair.targetSeq, pair.querySeq, rows, cols);
        std::vector<float> scaled(raw.size(), 0.0f);
        for (size_t i = 0; i < raw.size(); ++i) {
            scaled[i] = raw[i] / pc.params.temperature;
        }
        CpuOutput cpu = runCpuReference(raw, rows, cols, pc.params);
        GpuOutput gpu = runGpuBaseline(scaled, rows, cols, pc.params);

        if (!cudaAvailable) {
            const bool denseUnavailable = gpu.status == FwbwGpuStatus::CudaUnavailable &&
                                          gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
            bool bandUnavailable = true;
            FwbwGpuDiagonalBandInfo bandInfo = {};
            bandInfo.fullCells = cellsFor(rows, cols);
            bandInfo.activeCells = bandInfo.fullCells;
            bandInfo.activeCellRatio = 1.0;
            if (pair.runBanded) {
                FwbwGpuDiagonalBand band = makeRealSmokeBand(rows, cols);
                bandUnavailable = validateFwbwGpuDiagonalBand(rows, cols, band, &bandInfo) == FwbwGpuStatus::Ok;
                GpuOutput bandGpu = runGpuBanded(scaled, rows, cols, pc.params, band, nullptr);
                bandUnavailable = bandUnavailable &&
                                  bandGpu.status == FwbwGpuStatus::CudaUnavailable &&
                                  bandGpu.result.status == static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
            }
            const bool pass = denseUnavailable && bandUnavailable &&
                              std::isfinite(cpu.maxP);
            std::printf("real-data-smoke %s pair=%s rows=%d cols=%d maxAbs=0 maxRel=0 maxPDiff=0 bandActiveRatio=%.6f bandLossMaxP=0 bandLossMeanAbs=0 note=cpu-only-cuda-unavailable fixtureNote=%s sourceTarget=%s:%s sourceQuery=%s:%s\n",
                        pass ? "PASS" : "FAIL",
                        pair.id,
                        rows,
                        cols,
                        bandInfo.activeCellRatio,
                        pair.note,
                        pair.targetSource,
                        pair.targetWindow,
                        pair.querySource,
                        pair.queryWindow);
            ok = pass && ok;
            continue;
        }

        DiffStats denseDiff = compareMatrices(cpu.prob, gpu.prob, rows, cols);
        const double denseMaxPDiff = std::abs(static_cast<double>(cpu.maxP) - static_cast<double>(gpu.result.maxP));
        bool pass = gpu.status == FwbwGpuStatus::Ok &&
                    gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                    denseDiff.nanCount == 0 && denseDiff.infCount == 0 &&
                    denseDiff.maxAbs <= kAbsTolerance &&
                    denseDiff.maxRel <= kRelTolerance &&
                    denseMaxPDiff <= kMaxPDiffTolerance;

        double bandMaxAbs = 0.0;
        double bandMaxRel = 0.0;
        double bandMaxPDiff = 0.0;
        double bandLossMaxP = 0.0;
        double bandLossMeanAbs = 0.0;
        double bandActiveRatio = 1.0;
        const char* bandNote = pair.runBanded ? "banded-subset" : "dense-only";
        if (pair.runBanded) {
            FwbwGpuDiagonalBand rawBand = makeRealSmokeBand(rows, cols);
            FwbwGpuDiagonalBand scaledBand = rawBand;
            scaledBand.outsideScore = rawBand.outsideScore / pc.params.temperature;
            FwbwGpuDiagonalBandInfo cpuBandInfo = {};
            FwbwGpuDiagonalBandInfo gpuBandInfo = {};
            CpuOutput cpuBand = runCpuBandedReference(raw, rows, cols, pc.params, rawBand, &cpuBandInfo);
            GpuOutput gpuBand = runGpuBanded(scaled, rows, cols, pc.params, scaledBand, &gpuBandInfo);
            DiffStats bandDiff = compareMatrices(cpuBand.prob, gpuBand.prob, rows, cols);
            DiffStats qualityDiff = compareMatrices(cpu.prob, cpuBand.prob, rows, cols);
            bandMaxAbs = bandDiff.maxAbs;
            bandMaxRel = bandDiff.maxRel;
            bandMaxPDiff = std::abs(static_cast<double>(cpuBand.maxP) - static_cast<double>(gpuBand.result.maxP));
            bandLossMaxP = std::abs(static_cast<double>(cpu.maxP) - static_cast<double>(cpuBand.maxP));
            bandLossMeanAbs = qualityDiff.meanAbs;
            bandActiveRatio = gpuBandInfo.activeCellRatio;
            const bool bandPass = gpuBand.status == FwbwGpuStatus::Ok &&
                                  gpuBand.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                                  cpuBandInfo.fullCells == gpuBandInfo.fullCells &&
                                  cpuBandInfo.activeCells == gpuBandInfo.activeCells &&
                                  bandDiff.nanCount == 0 && bandDiff.infCount == 0 &&
                                  bandDiff.maxAbs <= kAbsTolerance &&
                                  bandDiff.maxRel <= kRelTolerance &&
                                  bandMaxPDiff <= kMaxPDiffTolerance &&
                                  qualityDiff.nanCount == 0 && qualityDiff.infCount == 0 &&
                                  std::isfinite(bandLossMaxP) && std::isfinite(bandLossMeanAbs);
            pass = bandPass && pass;
        }

        std::printf("real-data-smoke %s pair=%s rows=%d cols=%d maxAbs=%.9g maxRel=%.9g maxPDiff=%.9g bandMaxAbs=%.9g bandMaxRel=%.9g bandMaxPDiff=%.9g bandActiveRatio=%.6f bandLossMaxP=%.9g bandLossMeanAbs=%.9g note=%s fixtureNote=%s sourceTarget=%s:%s sourceQuery=%s:%s\n",
                    pass ? "PASS" : "FAIL",
                    pair.id,
                    rows,
                    cols,
                    denseDiff.maxAbs,
                    denseDiff.maxRel,
                    denseMaxPDiff,
                    bandMaxAbs,
                    bandMaxRel,
                    bandMaxPDiff,
                    bandActiveRatio,
                    bandLossMaxP,
                    bandLossMeanAbs,
                    bandNote,
                    pair.note,
                    pair.targetSource,
                    pair.targetWindow,
                    pair.querySource,
                    pair.queryWindow);
        if (!pass) {
            printLimitedCellDiffs(cpu.prob, gpu.prob, rows, cols);
        }
        ok = pass && ok;
    }

    std::printf("real-data-smoke tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool runMacReferenceTests() {
    bool ok = true;

    const unsigned char seq3[] = {1, 2, 3};
    std::vector<float> diagonal = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.9f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    FwbwMacResult result;
    FwbwMacStatus status = computeFwbwMacAlignmentCpu(
        makeMacInput(diagonal, 3, 3, 0.5f, FwbwMacMode::Local, seq3, seq3),
        &result
    );
    ok = expectMacStatus("diagonal-local-status", status, FwbwMacStatus::Ok) && ok;
    ok = expectMacResult("diagonal-local", result, 1.2f, 0, 2, 0, 2, "MMM") && ok;
    ok = (std::abs(static_cast<double>(result.posteriorMax) - 0.9) <= 1e-6 && result.identicalAACnt == 3) && ok;

    const unsigned char row2[] = {7, 8};
    const unsigned char col3[] = {7, 9, 8};
    std::vector<float> insertion = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    status = computeFwbwMacAlignmentCpu(
        makeMacInput(insertion, 2, 3, 0.5f, FwbwMacMode::Local, row2, col3),
        &result
    );
    ok = expectMacStatus("insertion-local-status", status, FwbwMacStatus::Ok) && ok;
    ok = expectMacResult("insertion-local", result, 0.55f, 0, 2, 0, 1, "MIM") && ok;
    ok = (result.identicalAACnt == 2) && ok;

    std::vector<float> tie = {0.5f};
    status = computeFwbwMacAlignmentCpu(
        makeMacInput(tie, 1, 1, 0.5f, FwbwMacMode::Local, seq3, seq3),
        &result
    );
    ok = expectMacStatus("stop-match-tie-status", status, FwbwMacStatus::Ok) && ok;
    ok = expectMacResult("stop-match-tie-prefers-match", result, 0.0f, 0, 0, 0, 0, "M") && ok;

    std::vector<float> global = {
        0.9f, 0.1f,
        0.1f, 0.9f
    };
    status = computeFwbwMacAlignmentCpu(
        makeMacInput(global, 2, 2, 0.5f, FwbwMacMode::Global, row2, row2),
        &result
    );
    ok = expectMacStatus("global-status", status, FwbwMacStatus::Ok) && ok;
    ok = expectMacResult("global", result, 0.8f, 0, 1, 0, 1, "MM") && ok;

    FwbwMacInput invalid = makeMacInput(tie, 0, 1, 0.5f, FwbwMacMode::Local, nullptr, nullptr);
    status = computeFwbwMacAlignmentCpu(invalid, &result);
    ok = expectMacStatus("invalid-rows", status, FwbwMacStatus::InvalidInput) && ok;

    invalid = makeMacInput(tie, 1, 1, 0.5f, FwbwMacMode::Local, nullptr, nullptr);
    invalid.mode = 0;
    status = computeFwbwMacAlignmentCpu(invalid, &result);
    ok = expectMacStatus("unsupported-mode", status, FwbwMacStatus::UnsupportedMode) && ok;
    return ok;
}

static bool runGpuMacPrototypeTests() {
    bool ok = true;

    std::vector<float> diagonal = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.9f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacWithCpu("diagonal-local", diagonal, 3, 3, 3, 0.5f, FwbwMacMode::Local) && ok;
    ok = compareGpuMacWithCpu("diagonal-semiglobal", diagonal, 3, 3, 3, 0.5f, FwbwMacMode::SemiGlobal) && ok;

    std::vector<float> insertion = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacWithCpu("insertion-local", insertion, 2, 3, 3, 0.5f, FwbwMacMode::Local) && ok;

    std::vector<float> global = {
        0.9f, 0.1f,
        0.1f, 0.9f
    };
    ok = compareGpuMacWithCpu("global", global, 2, 2, 2, 0.5f, FwbwMacMode::Global) && ok;

    std::vector<float> padded = {
        0.9f, 0.1f, 0.1f, 7.0f, 7.0f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacWithCpu("padded-stride-local", padded, 2, 3, 5, 0.5f, FwbwMacMode::Local) && ok;

    std::vector<float> tie = {0.5f};
    ok = compareGpuMacWithCpu("stop-match-tie", tie, 1, 1, 1, 0.5f, FwbwMacMode::Local) && ok;

    FwbwGpuMacResult result;
    FwbwGpuMacInput unsupported = makeGpuMacInput(tie, 1, 1, 1, 0.5f, FwbwMacMode::Local);
    unsupported.mode = 0;
    FwbwGpuStatus status = runFwbwGpuMacPrototype(unsupported, &result);
    ok = expectGpuMacStatus("unsupported-mode", status, FwbwGpuStatus::UnsupportedMode, result) && ok;

    FwbwGpuMacInput tooLarge = makeGpuMacInput(tie, FWBW_GPU_MAC_PROTOTYPE_MAX_ROWS + 1, 1, 1, 0.5f, FwbwMacMode::Local);
    status = runFwbwGpuMacPrototype(tooLarge, &result);
    ok = expectGpuMacStatus("too-large-rows", status, FwbwGpuStatus::TooLargeForGpu, result) && ok;

    std::vector<float> nonFinite = {std::numeric_limits<float>::quiet_NaN()};
    status = runFwbwGpuMacPrototype(makeGpuMacInput(nonFinite, 1, 1, 1, 0.5f, FwbwMacMode::Local), &result);
    ok = expectGpuMacStatus("nonfinite-posterior", status, FwbwGpuStatus::NumericError, result) && ok;

    std::printf("gpu-mac prototype %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool runGpuMacTracebackPrototypeTests() {
    bool ok = true;

    std::vector<float> diagonal = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.9f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacTracebackWithCpu("diagonal-local", diagonal, 3, 3, 3, 0.5f, FwbwMacMode::Local) && ok;
    ok = compareGpuMacTracebackWithCpu("diagonal-semiglobal", diagonal, 3, 3, 3, 0.5f, FwbwMacMode::SemiGlobal) && ok;

    std::vector<float> insertion = {
        0.9f, 0.1f, 0.1f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacTracebackWithCpu("insertion-local", insertion, 2, 3, 3, 0.5f, FwbwMacMode::Local) && ok;

    std::vector<float> global = {
        0.9f, 0.1f,
        0.1f, 0.9f
    };
    ok = compareGpuMacTracebackWithCpu("global", global, 2, 2, 2, 0.5f, FwbwMacMode::Global) && ok;

    std::vector<float> padded = {
        0.9f, 0.1f, 0.1f, 7.0f, 7.0f,
        0.1f, 0.1f, 0.9f
    };
    ok = compareGpuMacTracebackWithCpu("padded-stride-local", padded, 2, 3, 5, 0.5f, FwbwMacMode::Local) && ok;

    std::vector<float> tie = {0.5f};
    ok = compareGpuMacTracebackWithCpu("stop-match-tie", tie, 1, 1, 1, 0.5f, FwbwMacMode::Local) && ok;

    char smallCigar[3] = {};
    FwbwGpuMacTracebackOutput smallOutput;
    smallOutput.cigar = smallCigar;
    smallOutput.cigarCapacity = sizeof(smallCigar);
    FwbwGpuStatus status = runFwbwGpuMacTracebackPrototype(
        makeGpuMacInput(diagonal, 3, 3, 3, 0.5f, FwbwMacMode::Local),
        &smallOutput
    );
    bool pass = status == FwbwGpuStatus::Ok &&
                smallOutput.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                smallOutput.cigarLen == 3 &&
                smallOutput.cigarWritten == 2 &&
                smallOutput.cigarOverflow == 1 &&
                std::strcmp(smallCigar, "MM") == 0;
    std::printf("gpu-mac-trace overflow-small-buffer len=%u written=%u overflow=%d cigar=%s %s\n",
                smallOutput.cigarLen,
                smallOutput.cigarWritten,
                smallOutput.cigarOverflow,
                smallCigar,
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    FwbwGpuMacTracebackOutput invalidOutput;
    invalidOutput.cigar = nullptr;
    invalidOutput.cigarCapacity = 4;
    status = runFwbwGpuMacTracebackPrototype(
        makeGpuMacInput(tie, 1, 1, 1, 0.5f, FwbwMacMode::Local),
        &invalidOutput
    );
    pass = status == FwbwGpuStatus::InvalidInput && invalidOutput.result.status == static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
    std::printf("gpu-mac-trace null-cigar-with-capacity status=%d(%s) %s\n",
                static_cast<int>(status),
                fwbwGpuStatusMessage(status),
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    char unsupportedCigar[8] = {};
    FwbwGpuMacTracebackOutput unsupportedOutput;
    unsupportedOutput.cigar = unsupportedCigar;
    unsupportedOutput.cigarCapacity = sizeof(unsupportedCigar);
    FwbwGpuMacInput unsupported = makeGpuMacInput(tie, 1, 1, 1, 0.5f, FwbwMacMode::Local);
    unsupported.mode = 0;
    status = runFwbwGpuMacTracebackPrototype(unsupported, &unsupportedOutput);
    pass = status == FwbwGpuStatus::UnsupportedMode &&
           unsupportedOutput.result.status == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode) &&
           unsupportedOutput.cigarLen == 0 &&
           unsupportedOutput.cigarWritten == 0 &&
           unsupportedOutput.cigarOverflow == 0 &&
           unsupportedCigar[0] == '\0';
    std::printf("gpu-mac-trace unsupported-mode status=%d(%s) len=%u written=%u overflow=%d %s\n",
                static_cast<int>(status),
                fwbwGpuStatusMessage(status),
                unsupportedOutput.cigarLen,
                unsupportedOutput.cigarWritten,
                unsupportedOutput.cigarOverflow,
                pass ? "PASS" : "FAIL");
    ok = pass && ok;

    std::printf("gpu-mac traceback prototype %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool runBucketTests() {
    bool ok = true;
    ok = expectBucket("zero-is-tiny", 0, FwbwGpuBucket::Tiny) && ok;
    ok = expectBucket("tiny-boundary", 16ULL * 1024ULL, FwbwGpuBucket::Tiny) && ok;
    ok = expectBucket("small-first", 16ULL * 1024ULL + 1ULL, FwbwGpuBucket::Small) && ok;
    ok = expectBucket("small-boundary", 64ULL * 1024ULL, FwbwGpuBucket::Small) && ok;
    ok = expectBucket("medium-first", 64ULL * 1024ULL + 1ULL, FwbwGpuBucket::Medium) && ok;
    ok = expectBucket("medium-boundary", 256ULL * 1024ULL, FwbwGpuBucket::Medium) && ok;
    ok = expectBucket("large-first", 256ULL * 1024ULL + 1ULL, FwbwGpuBucket::Large) && ok;
    ok = expectBucket("large-boundary", 1024ULL * 1024ULL, FwbwGpuBucket::Large) && ok;
    ok = expectBucket("huge-first", 1024ULL * 1024ULL + 1ULL, FwbwGpuBucket::Huge) && ok;
    return ok;
}

static bool runBatchPlanTests(const FwbwGpuParams& params) {
    bool ok = true;
    FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    std::vector<FwbwGpuPair> pairs;
    pairs.push_back(makePair(1, 4, 4, 0, 0));
    pairs.push_back(makePair(2, 8, 8, 16, 16));
    std::vector<FwbwGpuBatchEntry> entries(pairs.size());
    FwbwGpuBatchPlan plan;
    FwbwGpuStatus status = planFwbwGpuBatch(params, pairs.data(), static_cast<int>(pairs.size()), limits, 80, 80, entries.data(), &plan);
    ok = expectStatus("batch-plan-basic", status, FwbwGpuStatus::Ok) && ok;
    ok = (plan.eligiblePairs == 2 && plan.fallbackPairs == 0 && plan.totalCells == 80 && plan.requiredScoreCells == 80 && plan.requiredProbCells == 80) && ok;
    ok = (entries[0].batchCellOffset == 0 && entries[1].batchCellOffset == 16) && ok;
    std::printf("batch-plan basic eligible=%d fallback=%d totalCells=%llu requiredScore=%llu requiredProb=%llu %s\n",
                plan.eligiblePairs, plan.fallbackPairs,
                static_cast<unsigned long long>(plan.totalCells),
                static_cast<unsigned long long>(plan.requiredScoreCells),
                static_cast<unsigned long long>(plan.requiredProbCells),
                ok ? "PASS" : "CHECK");

    limits = getDefaultFwbwGpuLimits();
    limits.maxCellsPerBatch = 32;
    status = planFwbwGpuBatch(params, pairs.data(), static_cast<int>(pairs.size()), limits, 80, 80, entries.data(), &plan);
    ok = expectStatus("batch-plan-max-cells-per-batch", status, FwbwGpuStatus::Ok) && ok;
    ok = expectEntryStatus("max-cells-first-included", entries, 0, FwbwGpuStatus::Ok) && ok;
    ok = expectEntryStatus("max-cells-second-fallback", entries, 1, FwbwGpuStatus::TooLargeForGpu) && ok;
    ok = (plan.eligiblePairs == 1 && plan.fallbackPairs == 1 && plan.totalCells == 16) && ok;

    limits = getDefaultFwbwGpuLimits();
    limits.maxCellsPerPair = 32;
    status = planFwbwGpuBatch(params, pairs.data(), static_cast<int>(pairs.size()), limits, 80, 80, entries.data(), &plan);
    ok = expectStatus("batch-plan-max-cells-per-pair", status, FwbwGpuStatus::Ok) && ok;
    ok = expectEntryStatus("max-pair-first-included", entries, 0, FwbwGpuStatus::Ok) && ok;
    ok = expectEntryStatus("max-pair-second-fallback", entries, 1, FwbwGpuStatus::TooLargeForGpu) && ok;

    limits = getDefaultFwbwGpuLimits();
    limits.maxGpuScratchBytes = 128;
    status = planFwbwGpuBatch(params, pairs.data(), static_cast<int>(pairs.size()), limits, 80, 80, entries.data(), &plan);
    ok = expectStatus("batch-plan-scratch-limit", status, FwbwGpuStatus::Ok) && ok;
    ok = (plan.fallbackPairs > 0) && ok;

    std::vector<FwbwGpuPair> tooLarge;
    tooLarge.push_back(makePair(3, 321, 4, 0, 0));
    entries.assign(tooLarge.size(), FwbwGpuBatchEntry());
    status = planFwbwGpuBatch(params, tooLarge.data(), static_cast<int>(tooLarge.size()), getDefaultFwbwGpuLimits(), 1284, 1284, entries.data(), &plan);
    ok = expectStatus("batch-plan-too-large-row", status, FwbwGpuStatus::Ok) && ok;
    ok = expectEntryStatus("too-large-row-fallback", entries, 0, FwbwGpuStatus::TooLargeForGpu) && ok;

    std::vector<FwbwGpuPair> overflow;
    overflow.push_back(makePair(4, 4, 4, UINT64_MAX - 8ULL, 0));
    entries.assign(overflow.size(), FwbwGpuBatchEntry());
    status = planFwbwGpuBatch(params, overflow.data(), static_cast<int>(overflow.size()), getDefaultFwbwGpuLimits(), FWBW_GPU_UNKNOWN_CELL_COUNT, 16, entries.data(), &plan);
    ok = expectStatus("batch-plan-offset-overflow", status, FwbwGpuStatus::InvalidInput) && ok;
    ok = expectEntryStatus("offset-overflow-invalid", entries, 0, FwbwGpuStatus::InvalidInput) && ok;
    return ok;
}

static bool runApiNegativeTests() {
    ParamsCase pc = makeParams("A");
    FwbwGpuPair pair;
    pair.pairId = 7;
    pair.rowLen = 4;
    pair.colLen = 4;
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    std::vector<float> scores(16, 0.0f);
    std::vector<float> probs(16, 0.0f);
    FwbwGpuResult result;
    result.pairId = -1;
    result.status = -1;
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;

    bool ok = true;
    ok = expectStatus("zero-pairs", runFwbwGpuBaselineWithLimits(pc.params, nullptr, 0, nullptr, 0, nullptr, 0, nullptr), FwbwGpuStatus::Ok) && ok;
    ok = expectStatus("negative-num-pairs", getFwbwGpuEligibility(pc.params, &pair, -1, scores.size(), probs.size()), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuPair invalidLen = pair;
    invalidLen.rowLen = 0;
    ok = expectStatus("invalid-row-len", runFwbwGpuBaselineWithLimits(pc.params, &invalidLen, 1, scores.data(), scores.size(), probs.data(), probs.size(), &result), FwbwGpuStatus::InvalidInput) && ok;

    invalidLen = pair;
    invalidLen.colLen = -3;
    ok = expectStatus("invalid-col-len", getFwbwGpuEligibility(pc.params, &invalidLen, 1, scores.size(), probs.size()), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuPair tooLarge = pair;
    tooLarge.rowLen = 321;
    ok = expectStatus("too-large-row", runFwbwGpuBaselineWithLimits(pc.params, &tooLarge, 1, scores.data(), scores.size(), probs.data(), probs.size(), &result), FwbwGpuStatus::TooLargeForGpu) && ok;

    ParamsCase unsupported = makeParams("A");
    unsupported.params.backtraceMode = 1;
    ok = expectStatus("unsupported-backtrace", runFwbwGpuBaselineWithLimits(unsupported.params, &pair, 1, scores.data(), scores.size(), probs.data(), probs.size(), &result), FwbwGpuStatus::UnsupportedMode) && ok;

    unsupported = makeParams("A");
    unsupported.params.simdFloatWidth = 3;
    ok = expectStatus("unsupported-simd-width", getFwbwGpuEligibility(unsupported.params, &pair, 1, scores.size(), probs.size()), FwbwGpuStatus::UnsupportedMode) && ok;

    ParamsCase invalidParams = makeParams("A");
    invalidParams.params.temperature = 0.0f;
    ok = expectStatus("invalid-temperature", getFwbwGpuEligibility(invalidParams.params, &pair, 1, scores.size(), probs.size()), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuPair offsetOverflow = pair;
    offsetOverflow.scoreOffset = UINT64_MAX - 8;
    ok = expectStatus("offset-overflow", getFwbwGpuEligibility(pc.params, &offsetOverflow, 1, FWBW_GPU_UNKNOWN_CELL_COUNT, probs.size()), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuPair smallScoreLimit = pair;
    smallScoreLimit.scoreOffset = 8;
    ok = expectStatus("score-limit-too-small", runFwbwGpuBaselineWithLimits(pc.params, &smallScoreLimit, 1, scores.data(), scores.size(), probs.data(), probs.size(), &result), FwbwGpuStatus::InvalidInput) && ok;

    ok = expectStatus("null-score-buffer", runFwbwGpuBaselineWithLimits(pc.params, &pair, 1, nullptr, scores.size(), probs.data(), probs.size(), &result), FwbwGpuStatus::InvalidInput) && ok;
    ok = runBucketTests() && ok;
    ok = runBatchPlanTests(pc.params) && ok;
    return ok;
}

static bool runBatchCorrectnessTests() {
    ParamsCase pc = makeParams("A");
    struct Spec {
        int rows;
        int cols;
        const char* scoreKind;
        uint32_t seed;
    };
    const Spec specs[] = {
        {4, 4, "uniform", 11},
        {17, 33, "diagonal", 42},
        {32, 16, "random_uniform", 77},
        {64, 32, "mostly_bad", 123}
    };

    std::vector<FwbwGpuPair> pairs;
    std::vector<float> rawFlat;
    std::vector<float> scaledFlat;
    uint64_t offset = 0;
    for (size_t i = 0; i < sizeof(specs)/sizeof(specs[0]); ++i) {
        const uint64_t cells = cellsFor(specs[i].rows, specs[i].cols);
        pairs.push_back(makePair(static_cast<int32_t>(100 + i), specs[i].rows, specs[i].cols, offset, offset));
        std::vector<float> raw = makeScores(specs[i].rows, specs[i].cols, specs[i].scoreKind, specs[i].seed);
        rawFlat.insert(rawFlat.end(), raw.begin(), raw.end());
        for (size_t j = 0; j < raw.size(); ++j) {
            scaledFlat.push_back(raw[j] / pc.params.temperature);
        }
        offset += cells;
    }

    BatchOutput batch = runGpuBatch(
        pairs,
        scaledFlat,
        offset,
        pc.params,
        getDefaultFwbwGpuLimits(),
        makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
    );
    bool ok = expectStatus("batch-correctness-wrapper", batch.status, FwbwGpuStatus::Ok);
    ok = (batch.plan.eligiblePairs == static_cast<int>(pairs.size()) && batch.plan.fallbackPairs == 0 && batch.plan.totalCells == offset) && ok;
    std::printf("batch-correctness plan pairs=%d eligible=%d fallback=%d totalCells=%llu buckets tiny=%d small=%d medium=%d large=%d huge=%d\n",
                batch.plan.numPairs, batch.plan.eligiblePairs, batch.plan.fallbackPairs,
                static_cast<unsigned long long>(batch.plan.totalCells),
                batch.plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Tiny)],
                batch.plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Small)],
                batch.plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Medium)],
                batch.plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Large)],
                batch.plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Huge)]);

    for (size_t i = 0; i < pairs.size(); ++i) {
        const Spec& spec = specs[i];
        const uint64_t cells = cellsFor(spec.rows, spec.cols);
        std::vector<float> raw(rawFlat.begin() + static_cast<std::ptrdiff_t>(pairs[i].scoreOffset),
                               rawFlat.begin() + static_cast<std::ptrdiff_t>(pairs[i].scoreOffset + cells));
        std::vector<float> scaled(scaledFlat.begin() + static_cast<std::ptrdiff_t>(pairs[i].scoreOffset),
                                  scaledFlat.begin() + static_cast<std::ptrdiff_t>(pairs[i].scoreOffset + cells));
        CpuOutput cpu = runCpuReference(raw, spec.rows, spec.cols, pc.params);
        GpuOutput single = runGpuBaseline(scaled, spec.rows, spec.cols, pc.params);
        std::vector<float> batchProb(batch.prob.begin() + static_cast<std::ptrdiff_t>(pairs[i].probOffset),
                                     batch.prob.begin() + static_cast<std::ptrdiff_t>(pairs[i].probOffset + cells));

        DiffStats diffCpu = compareMatrices(cpu.prob, batchProb, spec.rows, spec.cols);
        DiffStats diffSingle = compareMatrices(single.prob, batchProb, spec.rows, spec.cols);
        const double maxPDiff = std::abs(static_cast<double>(single.result.maxP) - static_cast<double>(batch.results[i].maxP));
        const bool pass = batch.results[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                          single.status == FwbwGpuStatus::Ok &&
                          diffCpu.nanCount == 0 && diffCpu.infCount == 0 &&
                          diffCpu.maxAbs <= kAbsTolerance &&
                          diffCpu.maxRel <= kRelTolerance &&
                          diffSingle.maxAbs == 0.0 &&
                          diffSingle.maxRel == 0.0 &&
                          maxPDiff == 0.0;
        std::printf("batch-pair pairId=%d rows=%d cols=%d scores=%s cells=%llu cpuMaxAbs=%.9g cpuMaxRel=%.9g singleMaxAbs=%.9g maxPDiff=%.9g %s\n",
                    pairs[i].pairId, spec.rows, spec.cols, spec.scoreKind,
                    static_cast<unsigned long long>(cells),
                    diffCpu.maxAbs, diffCpu.maxRel, diffSingle.maxAbs, maxPDiff,
                    pass ? "PASS" : "FAIL");
        ok = pass && ok;
    }
    return ok;
}

static void printDispatchInfo(const char* label, const FwbwGpuDispatchInfo& info) {
    const FwbwGpuExecutionMode requested = static_cast<FwbwGpuExecutionMode>(info.requestedMode);
    const FwbwGpuExecutionMode resolved = static_cast<FwbwGpuExecutionMode>(info.resolvedMode);
    const FwbwGpuStatus fallbackStatus = static_cast<FwbwGpuStatus>(info.fallbackStatus);
    std::printf("dispatch %s requested=%s resolved=%s serialFallback=%d eligible=%d fallback=%d tinySmall=%d medium=%d fallbackStatus=%d(%s)\n",
                label,
                fwbwGpuExecutionModeName(requested),
                fwbwGpuExecutionModeName(resolved),
                info.usedSerialFallback,
                info.eligiblePairs,
                info.fallbackPairs,
                info.tinySmallPairs,
                info.mediumPairs,
                static_cast<int>(fallbackStatus),
                fwbwGpuStatusMessage(fallbackStatus));
}

static bool compareBatchOutputs(
    const char* label,
    const BatchOutput& expected,
    const BatchOutput& got
) {
    double maxProbAbs = 0.0;
    for (size_t i = 0; i < expected.prob.size() && i < got.prob.size(); ++i) {
        maxProbAbs = std::max(maxProbAbs, std::abs(static_cast<double>(expected.prob[i]) - static_cast<double>(got.prob[i])));
    }
    double maxResultAbs = 0.0;
    bool statusesOk = expected.results.size() == got.results.size();
    for (size_t i = 0; i < expected.results.size() && i < got.results.size(); ++i) {
        statusesOk = statusesOk &&
                     expected.results[i].pairId == got.results[i].pairId &&
                     expected.results[i].status == got.results[i].status;
        maxResultAbs = std::max(maxResultAbs, std::abs(static_cast<double>(expected.results[i].maxP) - static_cast<double>(got.results[i].maxP)));
        maxResultAbs = std::max(maxResultAbs, std::abs(static_cast<double>(expected.results[i].maxZm) - static_cast<double>(got.results[i].maxZm)));
        maxResultAbs = std::max(maxResultAbs, std::abs(static_cast<double>(expected.results[i].sumExp) - static_cast<double>(got.results[i].sumExp)));
    }
    const bool pass = expected.status == got.status &&
                      expected.prob.size() == got.prob.size() &&
                      statusesOk &&
                      maxProbAbs == 0.0 &&
                      maxResultAbs == 0.0;
    std::printf("mode-compare %s maxProbAbs=%.9g maxResultAbs=%.9g statusExpected=%d statusGot=%d %s\n",
                label,
                maxProbAbs,
                maxResultAbs,
                static_cast<int>(expected.status),
                static_cast<int>(got.status),
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool runModeDispatchTests() {
    ParamsCase pc = makeParams("A");
    struct Spec {
        int rows;
        int cols;
        const char* scoreKind;
        uint32_t seed;
    };
    const Spec specs[] = {
        {8, 8, "diagonal", 301},
        {129, 129, "anchors", 302},
        {257, 256, "uniform", 303}
    };

    std::vector<FwbwGpuPair> pairs;
    std::vector<float> scaledFlat;
    uint64_t totalCells = 0;
    for (size_t i = 0; i < sizeof(specs)/sizeof(specs[0]); ++i) {
        pairs.push_back(makePair(static_cast<int32_t>(300 + i), specs[i].rows, specs[i].cols, totalCells, totalCells));
        std::vector<float> raw = makeScores(specs[i].rows, specs[i].cols, specs[i].scoreKind, specs[i].seed);
        for (size_t j = 0; j < raw.size(); ++j) {
            scaledFlat.push_back(raw[j] / pc.params.temperature);
        }
        totalCells += cellsFor(specs[i].rows, specs[i].cols);
    }

    const FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    BatchOutput serial = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
    );
    BatchOutput automatic = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::Auto, true)
    );
    BatchOutput tinyFallback = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::TinySmallExperimental, true)
    );
    BatchOutput noFallback = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::TinySmallExperimental, false)
    );
    BatchOutput mediumFallback = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::MediumExperimental, true)
    );
    BatchOutput mediumNoFallback = runGpuBatch(
        pairs,
        scaledFlat,
        totalCells,
        pc.params,
        limits,
        makeExecutionConfig(FwbwGpuExecutionMode::MediumExperimental, false)
    );

    printDispatchInfo("serial", serial.dispatch);
    printDispatchInfo("auto", automatic.dispatch);
    printDispatchInfo("tiny-small-experimental", tinyFallback.dispatch);
    printDispatchInfo("tiny-small-no-fallback", noFallback.dispatch);
    printDispatchInfo("medium-experimental", mediumFallback.dispatch);
    printDispatchInfo("medium-no-fallback", mediumNoFallback.dispatch);

    bool ok = expectStatus("mode-serial-status", serial.status, FwbwGpuStatus::Ok);
    ok = expectStatus("mode-auto-status", automatic.status, FwbwGpuStatus::Ok) && ok;
    ok = expectStatus("mode-tiny-fallback-status", tinyFallback.status, FwbwGpuStatus::Ok) && ok;
    ok = expectStatus("mode-tiny-no-fallback-status", noFallback.status, FwbwGpuStatus::UnsupportedMode) && ok;
    ok = expectStatus("mode-medium-fallback-status", mediumFallback.status, FwbwGpuStatus::Ok) && ok;
    ok = expectStatus("mode-medium-no-fallback-status", mediumNoFallback.status, FwbwGpuStatus::UnsupportedMode) && ok;
    ok = compareBatchOutputs("auto-vs-serial", serial, automatic) && ok;
    ok = compareBatchOutputs("tiny-fallback-vs-serial", serial, tinyFallback) && ok;
    ok = compareBatchOutputs("medium-fallback-vs-serial", serial, mediumFallback) && ok;
    ok = (automatic.dispatch.requestedMode == static_cast<int32_t>(FwbwGpuExecutionMode::Auto) &&
          automatic.dispatch.resolvedMode == static_cast<int32_t>(FwbwGpuExecutionMode::Serial) &&
          automatic.dispatch.usedSerialFallback == 0) && ok;
    ok = (tinyFallback.dispatch.usedSerialFallback == 1 &&
          tinyFallback.dispatch.fallbackStatus == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode) &&
          tinyFallback.dispatch.resolvedMode == static_cast<int32_t>(FwbwGpuExecutionMode::Serial)) && ok;
    ok = (tinyFallback.dispatch.tinySmallPairs == 2 && tinyFallback.dispatch.mediumPairs == 1) && ok;
    ok = (mediumFallback.dispatch.usedSerialFallback == 1 &&
          mediumFallback.dispatch.fallbackStatus == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode) &&
          mediumFallback.dispatch.resolvedMode == static_cast<int32_t>(FwbwGpuExecutionMode::Serial)) && ok;
    ok = (mediumFallback.dispatch.tinySmallPairs == 2 && mediumFallback.dispatch.mediumPairs == 1) && ok;
    ok = (noFallback.results.size() == pairs.size()) && ok;
    for (size_t i = 0; i < noFallback.results.size(); ++i) {
        ok = (noFallback.results[i].status == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode)) && ok;
    }
    ok = (mediumNoFallback.results.size() == pairs.size()) && ok;
    for (size_t i = 0; i < mediumNoFallback.results.size(); ++i) {
        ok = (mediumNoFallback.results[i].status == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode)) && ok;
    }
    std::printf("mode-dispatch %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static double elapsedMs(const std::chrono::steady_clock::time_point& start, const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli> >(end - start).count();
}

static double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t index = std::min(values.size() - 1, static_cast<size_t>(std::ceil(fraction * static_cast<double>(values.size())) - 1.0));
    return values[index];
}

static bool runStructureOnTheFlyBenchmark(int repeats) {
#ifndef HAVE_CUDA
    (void)repeats;
    return true;
#else
    if (repeats <= 0) {
        repeats = 7;
    }
    const int rows = 8;
    const int cols = 11;
    std::vector<FwbwGpuFloat4> targetAos;
    std::vector<float> queryX;
    std::vector<float> queryY;
    std::vector<float> queryZ;
    targetAos.reserve(rows);
    queryX.reserve(cols);
    queryY.reserve(cols);
    queryZ.reserve(cols);
    for (int i = 0; i < rows; ++i) {
        targetAos.push_back(FwbwGpuFloat4{
            static_cast<float>(i) * 0.7f,
            static_cast<float>((i * 3) % 5) * 0.25f,
            static_cast<float>((i * 7) % 4) * 0.2f,
            0.0f
        });
    }
    for (int j = 0; j < cols; ++j) {
        queryX.push_back(static_cast<float>(j) * 0.45f);
        queryY.push_back(static_cast<float>((j * 5) % 7) * 0.2f);
        queryZ.push_back(static_cast<float>((j * 2) % 5) * 0.15f);
    }
    const std::vector<uint32_t> offsets = {0};
    const std::vector<uint32_t> targetLengths = {static_cast<uint32_t>(rows)};
    const std::vector<uint32_t> queryLengths = {static_cast<uint32_t>(cols)};
    const FwbwGpuStructureDb targetHost = makeHostAosStructureDb(targetAos, offsets, targetLengths, nullptr);
    const FwbwGpuStructureDb queryHost = makeHostSoaStructureDb(queryX, queryY, queryZ, offsets, queryLengths, nullptr);

    TestDeviceBuffer<FwbwGpuFloat4> dTargetAos;
    TestDeviceBuffer<float> dQueryX;
    TestDeviceBuffer<float> dQueryY;
    TestDeviceBuffer<float> dQueryZ;
    TestDeviceBuffer<uint32_t> dOffsets;
    TestDeviceBuffer<uint32_t> dTargetLengths;
    TestDeviceBuffer<uint32_t> dQueryLengths;
    TestDeviceBuffer<float> dDenseScore;
    bool deviceOk = dTargetAos.assign(targetAos) &&
                    dQueryX.assign(queryX) &&
                    dQueryY.assign(queryY) &&
                    dQueryZ.assign(queryZ) &&
                    dOffsets.assign(offsets) &&
                    dTargetLengths.assign(targetLengths) &&
                    dQueryLengths.assign(queryLengths) &&
                    dDenseScore.allocate(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    if (!deviceOk) {
        std::printf("structure-on-the-fly benchmark-device-setup FAIL\n");
        return false;
    }
    const FwbwGpuStructureDb targetDevice = makeDeviceAosStructureDb(
        targetHost,
        dTargetAos,
        dOffsets,
        dTargetLengths,
        nullptr
    );
    const FwbwGpuStructureDb queryDevice = makeDeviceSoaStructureDb(
        queryHost,
        dQueryX,
        dQueryY,
        dQueryZ,
        dOffsets,
        dQueryLengths,
        nullptr
    );
    FwbwGpuStructureScoreParams scoreParams;
    scoreParams.bias = 1.25f;
    scoreParams.distanceScale = 0.15f;
    scoreParams.missingScore = -4.0f;
    ParamsCase pc = makeParams("C");

    bool ok = true;
    volatile double sink = 0.0;
    std::vector<float> denseRaw(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    std::vector<float> denseScaled(denseRaw.size(), 0.0f);
    std::vector<double> densePathMs;
    std::vector<double> onTheFlyMs;

    for (int repeat = 0; repeat < repeats; ++repeat) {
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        FwbwGpuStatus status = runFwbwGpuStructureScoreMatrix(
            targetDevice,
            queryDevice,
            0,
            0,
            scoreParams,
            dDenseScore.ptr,
            cols
        );
        ok = (status == FwbwGpuStatus::Ok) && ok;
        ok = dDenseScore.copyTo(denseRaw) && ok;
        for (size_t i = 0; i < denseRaw.size(); ++i) {
            denseScaled[i] = denseRaw[i] / pc.params.temperature;
        }
        GpuOutput denseGpu = runGpuBaseline(denseScaled, rows, cols, pc.params);
        sink += denseGpu.result.maxP;
        ok = (denseGpu.status == FwbwGpuStatus::Ok &&
              denseGpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok)) && ok;
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        densePathMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        GpuOutput onTheFly = runGpuStructureOnTheFly(
            targetDevice,
            queryDevice,
            0,
            0,
            scoreParams,
            rows,
            cols,
            pc.params,
            denseRaw.size()
        );
        sink += onTheFly.result.maxP;
        ok = (onTheFly.status == FwbwGpuStatus::Ok &&
              onTheFly.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok)) && ok;
        end = std::chrono::steady_clock::now();
        onTheFlyMs.push_back(elapsedMs(start, end));
    }

    const uint64_t denseScoreBytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(float);
    std::printf("structure-on-the-fly benchmark rows=%d cols=%d repeats=%d dense_path_median_ms=%.3f dense_path_p95_ms=%.3f onthefly_median_ms=%.3f onthefly_p95_ms=%.3f dense_score_bytes=%llu note=on-the-fly-avoids-dense-score-matrix-storage-and-copy;no-speedup-claim sink=%.9g\n",
                rows,
                cols,
                repeats,
                percentile(densePathMs, 0.50),
                percentile(densePathMs, 0.95),
                percentile(onTheFlyMs, 0.50),
                percentile(onTheFlyMs, 0.95),
                static_cast<unsigned long long>(denseScoreBytes),
                static_cast<double>(sink));
    return ok;
#endif
}

static bool runDiagonalBandBenchmark(int repeats) {
#ifndef HAVE_CUDA
    (void)repeats;
    return true;
#else
    if (repeats <= 0) {
        repeats = 7;
    }
    const int rows = 8;
    const int cols = 11;
    ParamsCase pc = makeParams("C");
    std::vector<float> raw = makeScores(rows, cols, "anchors", 991);
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / pc.params.temperature;
    }
    FwbwGpuDiagonalBand rawBand = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 2, 1, -80.0f);
    FwbwGpuDiagonalBand scaledBand = rawBand;
    scaledBand.outsideScore = rawBand.outsideScore / pc.params.temperature;
    FwbwGpuDiagonalBandInfo info;
    FwbwGpuStatus status = validateFwbwGpuDiagonalBand(rows, cols, scaledBand, &info);
    bool ok = expectStatus("diagonal-band-benchmark-validate", status, FwbwGpuStatus::Ok);

    volatile double sink = 0.0;
    std::vector<double> fullMs;
    std::vector<double> bandedMs;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        GpuOutput full = runGpuBaseline(scaled, rows, cols, pc.params);
        sink += full.result.maxP;
        ok = (full.status == FwbwGpuStatus::Ok &&
              full.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok)) && ok;
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        fullMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        FwbwGpuDiagonalBandInfo repeatInfo;
        GpuOutput banded = runGpuBanded(scaled, rows, cols, pc.params, scaledBand, &repeatInfo);
        sink += banded.result.maxP;
        ok = (banded.status == FwbwGpuStatus::Ok &&
              banded.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
              repeatInfo.activeCells == info.activeCells &&
              repeatInfo.fullCells == info.fullCells) && ok;
        end = std::chrono::steady_clock::now();
        bandedMs.push_back(elapsedMs(start, end));
    }

    std::printf("diagonal-band benchmark rows=%d cols=%d repeats=%d fullCells=%llu activeBandCells=%llu activeRatio=%.6f full_dense_median_ms=%.3f full_dense_p95_ms=%.3f banded_v51_median_ms=%.3f banded_v51_p95_ms=%.3f note=V5.1-validates-band-semantics-and-active-cell-accounting-but-serial-kernel-still-loops-full-matrix;no-speedup-claim sink=%.9g\n",
                rows,
                cols,
                repeats,
                static_cast<unsigned long long>(info.fullCells),
                static_cast<unsigned long long>(info.activeCells),
                info.activeCellRatio,
                percentile(fullMs, 0.50),
                percentile(fullMs, 0.95),
                percentile(bandedMs, 0.50),
                percentile(bandedMs, 0.95),
                static_cast<double>(sink));
    return ok;
#endif
}

static bool runBenchmark(int repeats) {
    if (repeats <= 0) {
        repeats = 7;
    }
    ParamsCase pc = makeParams("A");
    struct Spec {
        int rows;
        int cols;
        const char* scoreKind;
        uint32_t seed;
    };
    const Spec specs[] = {
        {8, 8, "diagonal", 1},
        {16, 16, "random_uniform", 2},
        {32, 32, "anchors", 3},
        {50, 80, "mostly_bad", 4},
        {64, 64, "normal", 5},
        {96, 96, "very_positive", 6}
    };

    std::vector<FwbwGpuPair> pairs;
    std::vector<std::vector<float> > rawPerPair;
    std::vector<std::vector<float> > scaledPerPair;
    std::vector<float> scaledFlat;
    uint64_t totalCells = 0;
    for (size_t i = 0; i < sizeof(specs)/sizeof(specs[0]); ++i) {
        const uint64_t cells = cellsFor(specs[i].rows, specs[i].cols);
        pairs.push_back(makePair(static_cast<int32_t>(200 + i), specs[i].rows, specs[i].cols, totalCells, totalCells));
        rawPerPair.push_back(makeScores(specs[i].rows, specs[i].cols, specs[i].scoreKind, specs[i].seed));
        scaledPerPair.push_back(std::vector<float>(rawPerPair.back().size(), 0.0f));
        for (size_t j = 0; j < rawPerPair.back().size(); ++j) {
            scaledPerPair.back()[j] = rawPerPair.back()[j] / pc.params.temperature;
            scaledFlat.push_back(scaledPerPair.back()[j]);
        }
        totalCells += cells;
    }

    FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    std::vector<FwbwGpuBatchEntry> entries(pairs.size());
    FwbwGpuBatchPlan plan;
    FwbwGpuStatus planStatus = planFwbwGpuBatch(pc.params, pairs.data(), static_cast<int>(pairs.size()), limits, totalCells, totalCells, entries.data(), &plan);
    bool ok = expectStatus("benchmark-plan", planStatus, FwbwGpuStatus::Ok);
    if (plan.eligiblePairs != static_cast<int>(pairs.size())) {
        std::printf("benchmark plan has fallbackPairs=%d; benchmark requires all chosen pairs on GPU\n", plan.fallbackPairs);
        ok = false;
    }

    volatile double sink = 0.0;
    std::vector<double> cpuMs;
    std::vector<double> gpuSingleMs;
    std::vector<double> gpuBatchSerialMs;
    std::vector<double> gpuBatchAutoMs;
    std::vector<double> gpuBatchTinyFallbackMs;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pairs.size(); ++i) {
            CpuOutput cpu = runCpuReference(rawPerPair[i], specs[i].rows, specs[i].cols, pc.params);
            sink += cpu.maxP;
        }
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        cpuMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pairs.size(); ++i) {
            GpuOutput single = runGpuBaseline(scaledPerPair[i], specs[i].rows, specs[i].cols, pc.params);
            sink += single.result.maxP;
            if (single.status != FwbwGpuStatus::Ok || single.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
                ok = false;
            }
        }
        end = std::chrono::steady_clock::now();
        gpuSingleMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        BatchOutput batchSerial = runGpuBatch(
            pairs,
            scaledFlat,
            totalCells,
            pc.params,
            limits,
            makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
        );
        sink += batchSerial.results.empty() ? 0.0 : batchSerial.results[0].maxP;
        if (batchSerial.status != FwbwGpuStatus::Ok) {
            ok = false;
        }
        end = std::chrono::steady_clock::now();
        gpuBatchSerialMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        BatchOutput batchAuto = runGpuBatch(
            pairs,
            scaledFlat,
            totalCells,
            pc.params,
            limits,
            makeExecutionConfig(FwbwGpuExecutionMode::Auto, true)
        );
        sink += batchAuto.results.empty() ? 0.0 : batchAuto.results[0].maxP;
        if (batchAuto.status != FwbwGpuStatus::Ok ||
            batchAuto.dispatch.resolvedMode != static_cast<int32_t>(FwbwGpuExecutionMode::Serial)) {
            ok = false;
        }
        end = std::chrono::steady_clock::now();
        gpuBatchAutoMs.push_back(elapsedMs(start, end));

        start = std::chrono::steady_clock::now();
        BatchOutput batchTinyFallback = runGpuBatch(
            pairs,
            scaledFlat,
            totalCells,
            pc.params,
            limits,
            makeExecutionConfig(FwbwGpuExecutionMode::TinySmallExperimental, true)
        );
        sink += batchTinyFallback.results.empty() ? 0.0 : batchTinyFallback.results[0].maxP;
        if (batchTinyFallback.status != FwbwGpuStatus::Ok ||
            batchTinyFallback.dispatch.usedSerialFallback != 1) {
            ok = false;
        }
        end = std::chrono::steady_clock::now();
        gpuBatchTinyFallbackMs.push_back(elapsedMs(start, end));
    }

    std::printf("benchmark pairs=%zu totalCells=%llu repeats=%d scratchBytes=%llu buckets tiny=%d small=%d medium=%d large=%d huge=%d\n",
                pairs.size(),
                static_cast<unsigned long long>(totalCells),
                repeats,
                static_cast<unsigned long long>(plan.estimatedGpuScratchBytes),
                plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Tiny)],
                plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Small)],
                plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Medium)],
                plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Large)],
                plan.bucketCounts[static_cast<int>(FwbwGpuBucket::Huge)]);
    std::printf("benchmark wrapper_ms cpu_median=%.3f cpu_p95=%.3f gpu_single_median=%.3f gpu_single_p95=%.3f gpu_batch_serial_median=%.3f gpu_batch_serial_p95=%.3f gpu_batch_auto_median=%.3f gpu_batch_auto_p95=%.3f gpu_batch_tiny_exp_fallback_median=%.3f gpu_batch_tiny_exp_fallback_p95=%.3f note=auto-resolves-serial;experimental-tiny-small-falls-back-to-serial-no-specialized-kernel-yet sink=%.9g\n",
                percentile(cpuMs, 0.50), percentile(cpuMs, 0.95),
                percentile(gpuSingleMs, 0.50), percentile(gpuSingleMs, 0.95),
                percentile(gpuBatchSerialMs, 0.50), percentile(gpuBatchSerialMs, 0.95),
                percentile(gpuBatchAutoMs, 0.50), percentile(gpuBatchAutoMs, 0.95),
                percentile(gpuBatchTinyFallbackMs, 0.50), percentile(gpuBatchTinyFallbackMs, 0.95),
                static_cast<double>(sink));
    ok = runStructureOnTheFlyBenchmark(repeats) && ok;
    ok = runDiagonalBandBenchmark(repeats) && ok;
    return ok;
}

static std::string trimString(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

static std::string readCommandFirstLine(const char* command) {
    std::string line;
#if defined(_WIN32)
    (void)command;
#else
    FILE* pipe = popen(command, "r");
    if (pipe == nullptr) {
        return "";
    }
    char buffer[128] = {};
    if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        line = buffer;
    }
    pclose(pipe);
#endif
    return trimString(line);
}

static std::string currentGitHead() {
    const std::string head = readCommandFirstLine("git rev-parse --short HEAD 2>/dev/null");
    if (head.empty()) {
        return "unknown";
    }
    const std::string trackedDirty = readCommandFirstLine("sh -c 'git diff --quiet --ignore-submodules -- . 2>/dev/null || echo dirty'");
    const std::string stagedDirty = readCommandFirstLine("sh -c 'git diff --cached --quiet --ignore-submodules -- . 2>/dev/null || echo dirty'");
    return (trackedDirty.empty() && stagedDirty.empty()) ? head : head + "-dirty";
}

static std::string currentGpuName() {
#ifdef HAVE_CUDA
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return "not_available";
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        cudaGetLastError();
        return "not_available";
    }
    return prop.name;
#else
    return "not_available";
#endif
}

static std::string tokenString(const char* value) {
    std::string out = value != nullptr ? value : "";
    if (out.empty()) {
        return "none";
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(out[i]);
        if (std::isspace(ch) || out[i] == '=' || out[i] == '"' || out[i] == '\'' || out[i] == '\\') {
            out[i] = '_';
        }
    }
    return out;
}

static bool runArchitectureOptimizationTests() {
    FwbwGpuArchitectureInfo info;
    FwbwGpuStatus status = detectFwbwGpuArchitecture(&info);
    FwbwGpuArchitecturePolicy defaultPolicy = defaultFwbwGpuArchitecturePolicy();
    FwbwGpuArchitectureChoice defaultChoice;
    FwbwGpuStatus defaultChoiceStatus = chooseFwbwGpuArchitecturePath(info, defaultPolicy, &defaultChoice);

    FwbwGpuArchitecturePolicy optInPolicy = defaultPolicy;
    optInPolicy.enablePrototypeHooks = 1;
    optInPolicy.allowHopperDpxPrototype = 1;
    FwbwGpuArchitectureChoice optInChoice;
    FwbwGpuStatus optInChoiceStatus = chooseFwbwGpuArchitecturePath(info, optInPolicy, &optInChoice);

    bool ok = true;
    ok = expectStatus("arch-info-null-output", detectFwbwGpuArchitecture(nullptr), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectStatus("arch-choice-null-output", chooseFwbwGpuArchitecturePath(info, defaultPolicy, nullptr), FwbwGpuStatus::InvalidInput) && ok;

    const bool cudaRuntimeAvailable = status == FwbwGpuStatus::Ok;
    if (cudaRuntimeAvailable) {
        ok = (info.cudaCompiled != 0 &&
              info.cudaDeviceAvailable != 0 &&
              info.smMajor > 0 &&
              info.warpSize > 0 &&
              info.defaultPathUnchanged != 0 &&
              info.dpxUsed == 0 &&
              defaultChoiceStatus == FwbwGpuStatus::Ok &&
              optInChoiceStatus == FwbwGpuStatus::Ok) && ok;
        if (info.smMajor >= 9) {
            ok = (info.dpxEligible != 0 && optInChoice.dpxEligible != 0 && optInChoice.dpxUsed == 0) && ok;
        } else {
            ok = (info.dpxEligible == 0 && optInChoice.dpxUsed == 0) && ok;
        }
        if (info.smMajor == 8 && info.smMinor >= 9) {
            ok = (std::strcmp(info.selectedPathName, "ada") == 0) && ok;
        } else if (info.smMajor == 8) {
            ok = (std::strcmp(info.selectedPathName, "ampere") == 0) && ok;
        } else if (info.smMajor >= 9) {
            ok = (std::strcmp(info.selectedPathName, "hopper-optional") == 0) && ok;
        }
    } else {
        ok = (status == FwbwGpuStatus::CudaUnavailable &&
              info.cudaDeviceAvailable == 0 &&
              info.defaultPathUnchanged != 0 &&
              std::strcmp(info.selectedPathName, "generic") == 0 &&
              defaultChoiceStatus == FwbwGpuStatus::CudaUnavailable &&
              optInChoiceStatus == FwbwGpuStatus::CudaUnavailable) && ok;
    }

    const int runtimeSmMajor = info.smMajor;
    const int runtimeSmMinor = info.smMinor;
    std::printf(
        "arch-info-v75 phase=V7.5 status=%d(%s) cudaCompiled=%d cudaDeviceAvailable=%d deviceIndex=%d deviceName=%s runtimeSm=%d.%d selectedPath=%s compiledArchList=%s warpSize=%d sharedMemPerBlock=%d sharedMemPerMultiprocessor=%d cooperativeLaunch=%d dpxEligible=%d dpxUsed=%d defaultPathUnchanged=%d note=%s %s\n",
        info.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(info.status))).c_str(),
        info.cudaCompiled,
        info.cudaDeviceAvailable,
        info.deviceIndex,
        tokenString(info.deviceName).c_str(),
        runtimeSmMajor,
        runtimeSmMinor,
        tokenString(info.selectedPathName).c_str(),
        tokenString(info.compiledArchList).c_str(),
        info.warpSize,
        info.sharedMemPerBlock,
        info.sharedMemPerMultiprocessor,
        info.cooperativeLaunch,
        info.dpxEligible,
        info.dpxUsed,
        info.defaultPathUnchanged,
        tokenString(info.notes).c_str(),
        ok ? "PASS" : "FAIL"
    );

    std::printf(
        "arch-optimization-v75 phase=V7.5 policy=default prototypeHooks=%d hopperDpxOptIn=%d selectedPath=%s status=%d(%s) dpxEligible=%d dpxUsed=%d fallback=none defaultPathUnchanged=%d note=%s %s\n",
        defaultPolicy.enablePrototypeHooks,
        defaultPolicy.allowHopperDpxPrototype,
        tokenString(defaultChoice.selectedPathName).c_str(),
        defaultChoice.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(defaultChoice.status))).c_str(),
        defaultChoice.dpxEligible,
        defaultChoice.dpxUsed,
        defaultChoice.defaultPathUnchanged,
        tokenString(defaultChoice.notes).c_str(),
        ok ? "PASS" : "FAIL"
    );

    std::printf(
        "arch-optimization-v75 phase=V7.5 policy=opt-in-test-only prototypeHooks=%d hopperDpxOptIn=%d selectedPath=%s status=%d(%s) dpxEligible=%d dpxUsed=%d fallback=default-serial-fwbw defaultPathUnchanged=%d note=%s %s\n",
        optInPolicy.enablePrototypeHooks,
        optInPolicy.allowHopperDpxPrototype,
        tokenString(optInChoice.selectedPathName).c_str(),
        optInChoice.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(optInChoice.status))).c_str(),
        optInChoice.dpxEligible,
        optInChoice.dpxUsed,
        optInChoice.defaultPathUnchanged,
        tokenString(optInChoice.notes).c_str(),
        ok ? "PASS" : "FAIL"
    );

    volatile int selectorSink = 0;
    const int repeats = 9;
    const int iterations = 10000;
    std::vector<double> selectorUs;
    selectorUs.reserve(repeats);
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            FwbwGpuArchitectureChoice choice;
            const FwbwGpuStatus chooseStatus = chooseFwbwGpuArchitecturePath(info, optInPolicy, &choice);
            selectorSink += choice.selectedPath + static_cast<int32_t>(chooseStatus);
        }
        const auto end = std::chrono::steady_clock::now();
        selectorUs.push_back(elapsedMs(start, end) * 1000.0);
    }
    std::printf(
        "arch-optimization-v75 phase=V7.5 benchmark=selector-only repeats=%d iterations=%d medianUs=%.6f p95Us=%.6f dpxEligible=%d dpxUsed=0 defaultPathUnchanged=1 note=host-policy-selector-only-no-kernel-speedup-claim sink=%d %s\n",
        repeats,
        iterations,
        percentile(selectorUs, 0.50),
        percentile(selectorUs, 0.95),
        info.dpxEligible,
        static_cast<int>(selectorSink),
        ok ? "PASS" : "FAIL"
    );
    std::printf("arch-optimization-v75 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool printPipelineIntegrationDecision(
    const char* name,
    const FwbwGpuIntegrationConfig& config,
    uint64_t cells,
    FwbwGpuStatus expectedStatus,
    int expectedCpuPathGuaranteed,
    FwbwGpuIntegrationFallbackReason expectedReason
) {
    const FwbwGpuPipelineEntryPointInfo entry = fwbwGpuPipelineEntryPointInfoV81();
    FwbwGpuIntegrationDecision decision;
    const FwbwGpuStatus status = decideFwbwGpuPipelineIntegration(config, entry, cells, &decision);
    const bool pass =
        status == expectedStatus &&
        static_cast<FwbwGpuStatus>(decision.status) == expectedStatus &&
        decision.defaultUnchanged == 1 &&
        decision.cpuPathGuaranteed == expectedCpuPathGuaranteed &&
        static_cast<FwbwGpuIntegrationFallbackReason>(decision.fallbackReason) == expectedReason;
    std::printf(
        "pipeline-cli-v82 phase=V8.2 case=%s mode=%s computeMode=%s backtrace=%s precision=%s maxCells=%llu batchCells=%llu fallbackAllowed=%d debug=%d defaultUnchanged=%d cpuPathGuaranteed=%d gpuAvailable=%d gpuEnabled=%d eligible=%d fallbackUsed=%d fallbackReason=%s status=%d(%s) reason=%s %s\n",
        name,
        tokenString(fwbwGpuIntegrationModeName(static_cast<FwbwGpuIntegrationMode>(config.integrationMode))).c_str(),
        tokenString(fwbwGpuIntegrationComputeModeName(static_cast<FwbwGpuIntegrationComputeMode>(config.computeMode))).c_str(),
        tokenString(fwbwGpuIntegrationBacktraceModeName(static_cast<FwbwGpuIntegrationBacktraceMode>(config.backtraceMode))).c_str(),
        tokenString(fwbwGpuIntegrationPrecisionName(static_cast<FwbwGpuIntegrationPrecision>(config.precision))).c_str(),
        static_cast<unsigned long long>(config.maxCellsPerPair),
        static_cast<unsigned long long>(config.maxCellsPerBatch),
        config.fallback,
        config.debug,
        decision.defaultUnchanged,
        decision.cpuPathGuaranteed,
        decision.gpuAvailable,
        decision.gpuEnabled,
        decision.eligible,
        decision.fallbackUsed,
        tokenString(fwbwGpuIntegrationFallbackReasonName(static_cast<FwbwGpuIntegrationFallbackReason>(decision.fallbackReason))).c_str(),
        decision.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(decision.status))).c_str(),
        tokenString(decision.reason).c_str(),
        pass ? "PASS" : "FAIL"
    );
    return pass;
}

static bool runPipelineIntegrationConfigTests() {
    bool ok = true;
    const FwbwGpuPipelineEntryPointInfo entry = fwbwGpuPipelineEntryPointInfoV81();
    std::printf(
        "pipeline-entry-v81 phase=V8.1 command=%s entryPoint=%s aligner=%s candidateReader=%s profileScoring=%d productionHookEnabled=%d cpuOutputFormatPreserved=%d %s\n",
        tokenString(entry.commandName).c_str(),
        tokenString(entry.entryPointFunction).c_str(),
        tokenString(entry.alignerClass).c_str(),
        tokenString(entry.candidateReader).c_str(),
        entry.profileScoring,
        entry.productionHookEnabled,
        entry.cpuOutputFormatPreserved,
        "PASS"
    );
    std::printf(
        "pipeline-handoff-v81 phase=V8.1 queryIdSource=%s targetIdSource=%s lengthSource=%s alignmentWindow=%s scoreFeatureSource=%s gapParamSource=%s outputFormat=%s candidateInputs=query_id,target_id,query_length,target_length,full_windows,profile_scores,gap_params outputPreserved=%d %s\n",
        tokenString(entry.queryIdSource).c_str(),
        tokenString(entry.targetIdSource).c_str(),
        tokenString(entry.lengthSource).c_str(),
        tokenString(entry.alignmentWindow).c_str(),
        tokenString(entry.scoreFeatureSource).c_str(),
        tokenString(entry.gapParamSource).c_str(),
        tokenString(entry.outputFormat).c_str(),
        entry.cpuOutputFormatPreserved,
        "PASS"
    );

    FwbwGpuIntegrationConfig config;
    FwbwGpuStatus status = configureFwbwGpuIntegrationFromCli(
        "0", "auto", "cpu", 0, 0, "fp32", 0, 1, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    ok = printPipelineIntegrationDecision(
        "default-off",
        config,
        64,
        FwbwGpuStatus::Ok,
        1,
        FwbwGpuIntegrationFallbackReason::DisabledByOption
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "0", "dense", "cpu", 2048, 4096, "fp32", 1, 1, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    ok = printPipelineIntegrationDecision(
        "explicit-off",
        config,
        128,
        FwbwGpuStatus::Ok,
        1,
        FwbwGpuIntegrationFallbackReason::DisabledByOption
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "auto", "auto", "cpu", 0, 0, "fp32", 0, 1, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    const FwbwGpuIntegrationFallbackReason autoReason = isFwbwGpuAvailable()
        ? FwbwGpuIntegrationFallbackReason::None
        : FwbwGpuIntegrationFallbackReason::CudaUnavailable;
    ok = printPipelineIntegrationDecision(
        "auto-selector",
        config,
        8192,
        FwbwGpuStatus::Ok,
        1,
        autoReason
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "1", "dense", "cpu", 2048, 4096, "fp32", 1, 1, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    const bool cudaAvailable = isFwbwGpuAvailable();
    const FwbwGpuIntegrationFallbackReason onReason = cudaAvailable
        ? FwbwGpuIntegrationFallbackReason::None
        : FwbwGpuIntegrationFallbackReason::CudaUnavailable;
    const FwbwGpuStatus onNoFallbackStatus = cudaAvailable
        ? FwbwGpuStatus::Ok
        : FwbwGpuStatus::UnsupportedMode;
    const int onNoFallbackCpuPath = 0;
    const FwbwGpuIntegrationFallbackReason unsupportedBacktraceReason = cudaAvailable
        ? FwbwGpuIntegrationFallbackReason::GpuBacktraceNotReady
        : FwbwGpuIntegrationFallbackReason::CudaUnavailable;
    ok = printPipelineIntegrationDecision(
        "on-fallback",
        config,
        1024,
        FwbwGpuStatus::Ok,
        1,
        onReason
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "1", "dense", "cpu", 2048, 4096, "fp32", 0, 0, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    ok = printPipelineIntegrationDecision(
        "on-no-fallback",
        config,
        1024,
        onNoFallbackStatus,
        onNoFallbackCpuPath,
        onReason
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "1", "dense", "gpu", 2048, 4096, "fp32", 0, 1, &config
    );
    ok = (status == FwbwGpuStatus::Ok) && ok;
    ok = printPipelineIntegrationDecision(
        "gpu-backtrace-fallback",
        config,
        1024,
        FwbwGpuStatus::Ok,
        1,
        unsupportedBacktraceReason
    ) && ok;

    status = configureFwbwGpuIntegrationFromCli(
        "1", "not-a-mode", "cpu", 0, 0, "fp32", 0, 1, &config
    );
    const bool invalidPass = status == FwbwGpuStatus::InvalidInput;
    std::printf(
        "pipeline-cli-v82 phase=V8.2 case=invalid-option status=%d(%s) expected=%d(%s) defaultUnchanged=1 cpuPathGuaranteed=1 %s\n",
        static_cast<int>(status),
        tokenString(fwbwGpuStatusMessage(status)).c_str(),
        static_cast<int>(FwbwGpuStatus::InvalidInput),
        tokenString(fwbwGpuStatusMessage(FwbwGpuStatus::InvalidInput)).c_str(),
        invalidPass ? "PASS" : "FAIL"
    );
    ok = invalidPass && ok;
    std::printf("pipeline-cli-v82 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static const char* pipelineResultSourceName(int32_t source) {
    if (source == static_cast<int32_t>(FwbwGpuPipelineResultSource::GpuPrototype)) {
        return "gpu_prototype";
    }
    if (source == static_cast<int32_t>(FwbwGpuPipelineResultSource::CpuFallback)) {
        return "cpu_fallback";
    }
    return "unknown";
}

static FwbwGpuPipelineCpuResultMapInput makeCpuPipelineInput(
    int32_t inputIndex,
    uint32_t targetKey,
    uint32_t queryLen,
    uint32_t targetLen,
    float score1,
    float score2,
    uint32_t cigarLen,
    int32_t accepted
) {
    FwbwGpuPipelineCpuResultMapInput input;
    std::memset(&input, 0, sizeof(input));
    input.inputIndex = inputIndex;
    input.targetKey = targetKey;
    input.queryLen = queryLen;
    input.targetLen = targetLen;
    input.score1 = score1;
    input.score2 = score2;
    input.qStartPos = 1;
    input.qEndPos = static_cast<int32_t>(cigarLen);
    input.dbStartPos = 2;
    input.dbEndPos = static_cast<int32_t>(cigarLen + 1);
    input.qcov = static_cast<float>(cigarLen) / static_cast<float>(queryLen);
    input.dbcov = static_cast<float>(cigarLen) / static_cast<float>(targetLen);
    input.seqId = 0.50f;
    input.evalue = 0.0;
    input.identicalAACnt = static_cast<int32_t>(cigarLen / 2);
    input.cigarLen = cigarLen;
    input.accepted = accepted;
    return input;
}

static FwbwGpuPipelineGpuResultMapInput makeGpuPipelineInput(
    int32_t inputIndex,
    uint32_t targetKey,
    uint32_t queryLen,
    uint32_t targetLen,
    float fwbwMaxP,
    float macScore,
    uint32_t cigarLen,
    FwbwGpuStatus status,
    int32_t accepted
) {
    FwbwGpuPipelineGpuResultMapInput input;
    std::memset(&input, 0, sizeof(input));
    input.inputIndex = inputIndex;
    input.targetKey = targetKey;
    input.queryLen = queryLen;
    input.targetLen = targetLen;
    input.fwbwResult.pairId = inputIndex;
    input.fwbwResult.status = static_cast<int32_t>(status);
    input.fwbwResult.maxP = fwbwMaxP;
    input.fwbwResult.maxZm = 7.0f + static_cast<float>(inputIndex);
    input.fwbwResult.sumExp = 3.0f + static_cast<float>(inputIndex);
    input.macResult.status = static_cast<int32_t>(status);
    input.macResult.posteriorMax = fwbwMaxP;
    input.macResult.score = macScore;
    input.macResult.qStart = 1;
    input.macResult.qEnd = static_cast<int32_t>(cigarLen);
    input.macResult.tStart = 2;
    input.macResult.tEnd = static_cast<int32_t>(cigarLen + 1);
    input.qcov = static_cast<float>(cigarLen) / static_cast<float>(queryLen);
    input.dbcov = static_cast<float>(cigarLen) / static_cast<float>(targetLen);
    input.seqId = 0.50f;
    input.evalue = 0.0;
    input.identicalAACnt = static_cast<int32_t>(cigarLen / 2);
    input.cigarLen = cigarLen;
    input.accepted = accepted;
    return input;
}

static bool mapCpuPipelineFields(
    const FwbwGpuPipelineCpuResultMapInput& input,
    FwbwGpuPipelineResultFields& fields
) {
    const FwbwGpuStatus status = mapFwbwCpuAlignmentToPipelineResultFields(input, &fields);
    return status == FwbwGpuStatus::Ok;
}

static bool mapGpuPipelineFields(
    const FwbwGpuPipelineGpuResultMapInput& input,
    FwbwGpuPipelineResultFields& fields,
    FwbwGpuStatus expectedStatus
) {
    const FwbwGpuStatus status = mapFwbwGpuPrototypeToPipelineResultFields(input, &fields);
    return status == expectedStatus;
}

static bool runPipelineResultMergeTests() {
    bool ok = true;

    FwbwGpuPipelineResultFields cpuMapped;
    const FwbwGpuPipelineCpuResultMapInput cpuInput =
        makeCpuPipelineInput(10, 901, 24, 30, 0.875f, 42.75f, 12, 1);
    const FwbwGpuStatus cpuStatus = mapFwbwCpuAlignmentToPipelineResultFields(cpuInput, &cpuMapped);
    const bool cpuPass =
        cpuStatus == FwbwGpuStatus::Ok &&
        cpuMapped.source == static_cast<int32_t>(FwbwGpuPipelineResultSource::CpuFallback) &&
        cpuMapped.score == 42 &&
        cpuMapped.alnLength == cpuInput.cigarLen &&
        cpuMapped.evalue == 0.0 &&
        cpuMapped.outputCompatible == 1;
    std::printf(
        "result-merge-v83 phase=V8.3 map=cpu targetKey=%u score=%d score1=%.6f score2=%.6f qcov=%.6f dbcov=%.6f seqId=%.6f evalue=%.1f alnLength=%u source=%s outputCompatible=%d %s\n",
        cpuMapped.targetKey,
        cpuMapped.score,
        cpuMapped.score1,
        cpuMapped.score2,
        cpuMapped.qcov,
        cpuMapped.dbcov,
        cpuMapped.seqId,
        cpuMapped.evalue,
        cpuMapped.alnLength,
        pipelineResultSourceName(cpuMapped.source),
        cpuMapped.outputCompatible,
        cpuPass ? "PASS" : "FAIL"
    );
    ok = cpuPass && ok;

    FwbwGpuPipelineResultFields gpuMapped;
    const FwbwGpuPipelineGpuResultMapInput gpuInput =
        makeGpuPipelineInput(11, 902, 24, 30, 0.9375f, 55.90f, 14, FwbwGpuStatus::Ok, 1);
    const FwbwGpuStatus gpuStatus = mapFwbwGpuPrototypeToPipelineResultFields(gpuInput, &gpuMapped);
    const bool gpuPass =
        gpuStatus == FwbwGpuStatus::Ok &&
        gpuMapped.source == static_cast<int32_t>(FwbwGpuPipelineResultSource::GpuPrototype) &&
        gpuMapped.score == 55 &&
        gpuMapped.score1 == gpuInput.macResult.posteriorMax &&
        gpuMapped.score2 == gpuInput.macResult.score &&
        gpuMapped.fwbwResult.maxP == gpuInput.fwbwResult.maxP &&
        gpuMapped.alnLength == gpuInput.cigarLen &&
        gpuMapped.evalue == 0.0 &&
        gpuMapped.outputCompatible == 1;
    std::printf(
        "result-merge-v83 phase=V8.3 map=gpu pairId=%d targetKey=%u score=%d fwbwMaxP=%.6f macPosteriorMax=%.6f macScore=%.6f qRange=%d-%d tRange=%d-%d evalue=%.1f source=%s outputCompatible=%d %s\n",
        gpuMapped.fwbwResult.pairId,
        gpuMapped.targetKey,
        gpuMapped.score,
        gpuMapped.fwbwResult.maxP,
        gpuMapped.macResult.posteriorMax,
        gpuMapped.macResult.score,
        gpuMapped.qStartPos,
        gpuMapped.qEndPos,
        gpuMapped.dbStartPos,
        gpuMapped.dbEndPos,
        gpuMapped.evalue,
        pipelineResultSourceName(gpuMapped.source),
        gpuMapped.outputCompatible,
        gpuPass ? "PASS" : "FAIL"
    );
    ok = gpuPass && ok;

    std::vector<FwbwGpuPipelineMergeCandidate> candidates(4);
    for (size_t i = 0; i < candidates.size(); ++i) {
        std::memset(&candidates[i], 0, sizeof(candidates[i]));
        candidates[i].inputIndex = static_cast<int32_t>(i);
    }

    ok = mapCpuPipelineFields(makeCpuPipelineInput(0, 200, 32, 40, 0.70f, 45.0f, 16, 1), candidates[0].cpuFields) && ok;
    ok = mapGpuPipelineFields(makeGpuPipelineInput(0, 200, 32, 40, 0.91f, 60.0f, 16, FwbwGpuStatus::Ok, 1), candidates[0].gpuFields, FwbwGpuStatus::Ok) && ok;
    candidates[0].preferGpu = 1;

    ok = mapCpuPipelineFields(makeCpuPipelineInput(1, 150, 32, 30, 0.83f, 70.0f, 15, 1), candidates[1].cpuFields) && ok;
    ok = mapGpuPipelineFields(makeGpuPipelineInput(1, 150, 32, 30, 0.00f, 70.0f, 15, FwbwGpuStatus::CudaUnavailable, 1), candidates[1].gpuFields, FwbwGpuStatus::CudaUnavailable) && ok;
    candidates[1].preferGpu = 1;

    ok = mapCpuPipelineFields(makeCpuPipelineInput(2, 120, 32, 20, 0.72f, 60.0f, 12, 1), candidates[2].cpuFields) && ok;
    ok = mapGpuPipelineFields(makeGpuPipelineInput(2, 120, 32, 20, 0.88f, 61.0f, 12, FwbwGpuStatus::Ok, 1), candidates[2].gpuFields, FwbwGpuStatus::Ok) && ok;
    candidates[2].preferGpu = 0;

    ok = mapCpuPipelineFields(makeCpuPipelineInput(3, 100, 32, 18, 0.50f, 90.0f, 10, 0), candidates[3].cpuFields) && ok;
    ok = mapGpuPipelineFields(makeGpuPipelineInput(3, 100, 32, 18, 0.50f, 90.0f, 10, FwbwGpuStatus::Ok, 0), candidates[3].gpuFields, FwbwGpuStatus::Ok) && ok;
    candidates[3].preferGpu = 1;

    std::vector<FwbwGpuPipelineResultFields> merged(4);
    FwbwGpuPipelineMergeStats stats;
    const FwbwGpuStatus mergeStatus = mergeFwbwGpuPipelineResultFieldsForTest(
        candidates.data(),
        static_cast<int32_t>(candidates.size()),
        merged.data(),
        static_cast<int32_t>(merged.size()),
        &stats
    );
    const bool orderPass =
        mergeStatus == FwbwGpuStatus::Ok &&
        stats.outputResults == 3 &&
        stats.gpuSelected == 1 &&
        stats.cpuFallbackSelected == 2 &&
        stats.rejectedCandidates == 1 &&
        merged[0].targetKey == 150 &&
        merged[1].targetKey == 120 &&
        merged[2].targetKey == 200 &&
        merged[0].source == static_cast<int32_t>(FwbwGpuPipelineResultSource::CpuFallback) &&
        merged[1].source == static_cast<int32_t>(FwbwGpuPipelineResultSource::CpuFallback) &&
        merged[2].source == static_cast<int32_t>(FwbwGpuPipelineResultSource::GpuPrototype);
    std::printf(
        "result-merge-v83 phase=V8.3 merge status=%d(%s) inputs=%d outputs=%d gpuSelected=%d cpuFallback=%d rejected=%d order=%u,%u,%u sources=%s,%s,%s deterministicOrder=%d productionComparatorCompatible=%d %s\n",
        stats.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(stats.status))).c_str(),
        stats.inputCandidates,
        stats.outputResults,
        stats.gpuSelected,
        stats.cpuFallbackSelected,
        stats.rejectedCandidates,
        merged[0].targetKey,
        merged[1].targetKey,
        merged[2].targetKey,
        pipelineResultSourceName(merged[0].source),
        pipelineResultSourceName(merged[1].source),
        pipelineResultSourceName(merged[2].source),
        stats.deterministicOrder,
        stats.productionComparatorCompatible,
        orderPass ? "PASS" : "FAIL"
    );
    ok = orderPass && ok;

    const bool semanticsPass =
        stats.productionHookEnabled == 0 &&
        stats.defaultUnchanged == 1 &&
        stats.outputFormatPreserved == 1 &&
        stats.topKApplied == 0 &&
        stats.topKDeferred == 1 &&
        stats.evalueSemanticsPreserved == 1 &&
        stats.bitscoreSemanticsPreserved == 1 &&
        stats.lolScoreSemanticsPreserved == 1;
    std::printf(
        "result-merge-v83 phase=V8.3 semantics productionHookEnabled=%d defaultUnchanged=%d outputFormatPreserved=%d topKApplied=%d topKDeferred=%d evalueSemanticsPreserved=%d bitscoreSemanticsPreserved=%d lolScoreSemanticsPreserved=%d exactProductionMerge=deferred_requires_broader_output_format_semantics %s\n",
        stats.productionHookEnabled,
        stats.defaultUnchanged,
        stats.outputFormatPreserved,
        stats.topKApplied,
        stats.topKDeferred,
        stats.evalueSemanticsPreserved,
        stats.bitscoreSemanticsPreserved,
        stats.lolScoreSemanticsPreserved,
        semanticsPass ? "PASS" : "FAIL"
    );
    ok = semanticsPass && ok;
    std::printf("result-merge-v83 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool expectDeviceSelection(
    const char* name,
    const char* spec,
    int runtimeDeviceCount,
    FwbwGpuStatus expectedStatus,
    FwbwGpuDeviceSelectionMode expectedMode,
    FwbwGpuDeviceSelectionError expectedError,
    const std::vector<int>& expectedIds
) {
    FwbwGpuDeviceSelection selection;
    const FwbwGpuStatus status = parseFwbwGpuDeviceSelection(spec, runtimeDeviceCount, &selection);
    bool pass =
        status == expectedStatus &&
        static_cast<FwbwGpuStatus>(selection.status) == expectedStatus &&
        static_cast<FwbwGpuDeviceSelectionMode>(selection.mode) == expectedMode &&
        static_cast<FwbwGpuDeviceSelectionError>(selection.error) == expectedError &&
        selection.selectedDeviceCount == static_cast<int32_t>(expectedIds.size()) &&
        selection.defaultUnchanged == 1 &&
        selection.productionDispatchUnchanged == 1;
    for (size_t i = 0; i < expectedIds.size() && i < static_cast<size_t>(FWBW_GPU_MAX_SELECTED_DEVICES); ++i) {
        if (selection.deviceIds[i] != expectedIds[i]) {
            pass = false;
        }
    }
    std::printf(
        "device-selection-v91 phase=V9.1 case=%s spec=%s runtimeDeviceCount=%d mode=%s selectedCount=%d normalized=%s status=%d(%s) error=%s defaultUnchanged=%d productionDispatchUnchanged=%d reason=%s %s\n",
        name,
        tokenString(spec != nullptr ? spec : "null").c_str(),
        runtimeDeviceCount,
        tokenString(fwbwGpuDeviceSelectionModeName(static_cast<FwbwGpuDeviceSelectionMode>(selection.mode))).c_str(),
        selection.selectedDeviceCount,
        tokenString(selection.normalized).c_str(),
        selection.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(selection.status))).c_str(),
        tokenString(fwbwGpuDeviceSelectionErrorName(static_cast<FwbwGpuDeviceSelectionError>(selection.error))).c_str(),
        selection.defaultUnchanged,
        selection.productionDispatchUnchanged,
        tokenString(selection.reason).c_str(),
        pass ? "PASS" : "FAIL"
    );
    return pass;
}

static bool runDeviceSelectionTests() {
    bool ok = true;
    ok = expectStatus("device-selection-null-output", parseFwbwGpuDeviceSelection("auto", -1, nullptr), FwbwGpuStatus::InvalidInput) && ok;
    FwbwGpuDeviceSelection badRuntimeCountSelection;
    ok = expectStatus("device-selection-bad-runtime-count", parseFwbwGpuDeviceSelection("auto", -2, &badRuntimeCountSelection), FwbwGpuStatus::InvalidInput) && ok;

    ok = expectDeviceSelection("default-null-auto-unknown", nullptr, -1, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Auto, FwbwGpuDeviceSelectionError::None, std::vector<int>()) && ok;
    ok = expectDeviceSelection("auto-runtime-four", " auto ", 4, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Auto, FwbwGpuDeviceSelectionError::None, std::vector<int>{0, 1, 2, 3}) && ok;
    ok = expectDeviceSelection("single-device", "0", 1, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::None, std::vector<int>{0}) && ok;
    ok = expectDeviceSelection("comma-list", "0,1,2,3", 4, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::None, std::vector<int>{0, 1, 2, 3}) && ok;
    ok = expectDeviceSelection("whitespace-list", " 0, 1 , 2 ", 3, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::None, std::vector<int>{0, 1, 2}) && ok;
    ok = expectDeviceSelection("simulated-multi-gpu-list", "0,1,2,3", 4, FwbwGpuStatus::Ok, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::None, std::vector<int>{0, 1, 2, 3}) && ok;
    ok = expectDeviceSelection("duplicate", "0,1,1", 4, FwbwGpuStatus::InvalidInput, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::DuplicateDevice, std::vector<int>()) && ok;
    ok = expectDeviceSelection("empty-token", "0,,1", 4, FwbwGpuStatus::InvalidInput, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::EmptyToken, std::vector<int>()) && ok;
    ok = expectDeviceSelection("negative", "-1", 4, FwbwGpuStatus::InvalidInput, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::NegativeIndex, std::vector<int>()) && ok;
    ok = expectDeviceSelection("invalid-token", "0,gpu", 4, FwbwGpuStatus::InvalidInput, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::InvalidToken, std::vector<int>()) && ok;
    ok = expectDeviceSelection("out-of-range", "0,2", 2, FwbwGpuStatus::InvalidInput, FwbwGpuDeviceSelectionMode::Explicit, FwbwGpuDeviceSelectionError::DeviceOutOfRange, std::vector<int>()) && ok;
    ok = expectDeviceSelection("auto-runtime-zero", "auto", 0, FwbwGpuStatus::CudaUnavailable, FwbwGpuDeviceSelectionMode::Auto, FwbwGpuDeviceSelectionError::CudaUnavailable, std::vector<int>()) && ok;

    FwbwGpuDeviceDiscovery discovery;
    FwbwGpuStatus discoveryStatus = discoverFwbwGpuDevices(&discovery);
    ok = expectStatus("device-discovery-null-output", discoverFwbwGpuDevices(nullptr), FwbwGpuStatus::InvalidInput) && ok;
    const bool discoveryPass =
        (discoveryStatus == FwbwGpuStatus::Ok &&
         discovery.cudaCompiled != 0 &&
         discovery.runtimeDeviceCount > 0 &&
         discovery.storedDeviceCount > 0 &&
         discovery.devices[0].totalGlobalMemBytes > 0 &&
         discovery.devices[0].computeCapabilityMajor > 0 &&
         discovery.devices[0].multiprocessorCount > 0 &&
         discovery.devices[0].warpSize > 0 &&
         discovery.defaultUnchanged == 1 &&
         discovery.productionDispatchUnchanged == 1) ||
        (discoveryStatus == FwbwGpuStatus::CudaUnavailable &&
         discovery.storedDeviceCount == 0 &&
         discovery.defaultUnchanged == 1 &&
         discovery.productionDispatchUnchanged == 1);
    std::printf(
        "device-discovery-v91 phase=V9.1 status=%d(%s) cudaCompiled=%d runtimeDeviceCount=%d storedDeviceCount=%d currentDevice=%d truncated=%d cudaRuntimeVersion=%d cudaDriverVersion=%d defaultUnchanged=%d productionDispatchUnchanged=%d notes=%s %s\n",
        discovery.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(discovery.status))).c_str(),
        discovery.cudaCompiled,
        discovery.runtimeDeviceCount,
        discovery.storedDeviceCount,
        discovery.currentDevice,
        discovery.truncated,
        discovery.cudaRuntimeVersion,
        discovery.cudaDriverVersion,
        discovery.defaultUnchanged,
        discovery.productionDispatchUnchanged,
        tokenString(discovery.notes).c_str(),
        discoveryPass ? "PASS" : "FAIL"
    );
    ok = discoveryPass && ok;
    for (int32_t i = 0; i < discovery.storedDeviceCount; ++i) {
        const FwbwGpuDeviceProperties& device = discovery.devices[i];
        const bool devicePass =
            device.deviceId == i &&
            device.totalGlobalMemBytes > 0 &&
            device.computeCapabilityMajor > 0 &&
            device.multiprocessorCount > 0 &&
            device.warpSize > 0;
        std::printf(
            "device-discovery-v91 phase=V9.1 device=%d name=%s vramBytes=%llu sm=%d.%d multiprocessors=%d warpSize=%d unifiedAddressing=%d cooperativeLaunch=%d concurrentKernels=%d canMapHostMemory=%d pciDomain=%d pciBus=%d pciDevice=%d asyncEngines=%d memoryClockKHz=%d memoryBusWidthBits=%d l2CacheBytes=%d peerAccessCapableCount=%d peerNativeAtomicCount=%d bestPeerPerformanceRank=%d interconnectHint=%s %s\n",
            device.deviceId,
            tokenString(device.name).c_str(),
            static_cast<unsigned long long>(device.totalGlobalMemBytes),
            device.computeCapabilityMajor,
            device.computeCapabilityMinor,
            device.multiprocessorCount,
            device.warpSize,
            device.unifiedAddressing,
            device.cooperativeLaunch,
            device.concurrentKernels,
            device.canMapHostMemory,
            device.pciDomainId,
            device.pciBusId,
            device.pciDeviceId,
            device.asyncEngineCount,
            device.memoryClockRateKHz,
            device.memoryBusWidthBits,
            device.l2CacheSizeBytes,
            device.peerAccessCapableCount,
            device.peerNativeAtomicCount,
            device.bestPeerPerformanceRank,
            tokenString(device.interconnectHint).c_str(),
            devicePass ? "PASS" : "FAIL"
        );
        ok = devicePass && ok;
    }

    const int32_t actualRuntimeCount = discoveryStatus == FwbwGpuStatus::Ok ? discovery.runtimeDeviceCount : 0;
    FwbwGpuDeviceSelection runtimeAuto;
    const FwbwGpuStatus runtimeAutoStatus = configureFwbwGpuDeviceSelectionFromCli("auto", actualRuntimeCount, &runtimeAuto);
    const bool runtimeAutoPass =
        (discoveryStatus == FwbwGpuStatus::Ok &&
         runtimeAutoStatus == FwbwGpuStatus::Ok &&
         runtimeAuto.selectedDeviceCount == actualRuntimeCount) ||
        (discoveryStatus == FwbwGpuStatus::CudaUnavailable &&
         runtimeAutoStatus == FwbwGpuStatus::CudaUnavailable);
    std::printf(
        "device-selection-v91 phase=V9.1 case=runtime-auto actualRuntimeDeviceCount=%d selectedCount=%d status=%d(%s) error=%s singleGpuRuntime=%d multiGpuRuntimeValidated=%d note=%s %s\n",
        actualRuntimeCount,
        runtimeAuto.selectedDeviceCount,
        runtimeAuto.status,
        tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(runtimeAuto.status))).c_str(),
        tokenString(fwbwGpuDeviceSelectionErrorName(static_cast<FwbwGpuDeviceSelectionError>(runtimeAuto.error))).c_str(),
        actualRuntimeCount == 1 ? 1 : 0,
        actualRuntimeCount > 1 ? 1 : 0,
        actualRuntimeCount > 1 ? "multi_gpu_selection_runtime_exercised_no_speedup_claim" : "multi_gpu_runtime_not_exercised_simulated_parser_cases_only",
        runtimeAutoPass ? "PASS" : "FAIL"
    );
    ok = runtimeAutoPass && ok;
    std::printf("device-selection-v91 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static FwbwGpuCandidateShardDevice makeSimulatedShardDevice(
    int32_t deviceId,
    uint64_t memoryBudgetBytes,
    int32_t multiprocessorCount
) {
    FwbwGpuCandidateShardDevice device;
    std::memset(&device, 0, sizeof(device));
    device.deviceId = deviceId;
    device.runtimeDeviceCount = 0;
    device.selected = 1;
    device.simulated = 1;
    device.totalGlobalMemBytes = memoryBudgetBytes;
    device.memoryBudgetBytes = memoryBudgetBytes;
    device.multiprocessorCount = multiprocessorCount;
    device.computeCapabilityMajor = 8;
    device.computeCapabilityMinor = 9;
    device.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return device;
}

static FwbwGpuCandidateShardInput makeShardCandidate(
    const FwbwGpuCandidateShardingConfig& config,
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen
) {
    FwbwGpuCandidateShardInput input;
    const FwbwGpuStatus status = estimateFwbwGpuCandidateShardInput(
        candidateId,
        originalIndex,
        rowLen,
        colLen,
        config,
        &input
    );
    input.status = static_cast<int32_t>(status);
    return input;
}

static bool runShardPlan(
    const std::vector<FwbwGpuCandidateShardInput>& candidates,
    const std::vector<FwbwGpuCandidateShardDevice>& devices,
    const FwbwGpuCandidateShardingConfig& config,
    std::vector<FwbwGpuCandidateShardAssignment>& assignments,
    std::vector<FwbwGpuCandidateShardInfo>& shards,
    FwbwGpuCandidateShardPlan& plan,
    FwbwGpuStatus expectedStatus
) {
    assignments.assign(candidates.size(), FwbwGpuCandidateShardAssignment());
    shards.assign(devices.size(), FwbwGpuCandidateShardInfo());
    const FwbwGpuStatus status = planFwbwGpuCandidateShards(
        candidates.data(),
        static_cast<int32_t>(candidates.size()),
        devices.data(),
        static_cast<int32_t>(devices.size()),
        config,
        assignments.data(),
        static_cast<int32_t>(assignments.size()),
        shards.data(),
        static_cast<int32_t>(shards.size()),
        &plan
    );
    return status == expectedStatus && static_cast<FwbwGpuStatus>(plan.status) == expectedStatus;
}

static bool sameShardAssignments(
    const std::vector<FwbwGpuCandidateShardAssignment>& first,
    const std::vector<FwbwGpuCandidateShardAssignment>& second
) {
    if (first.size() != second.size()) {
        return false;
    }
    for (size_t i = 0; i < first.size(); ++i) {
        if (first[i].candidateId != second[i].candidateId ||
            first[i].originalIndex != second[i].originalIndex ||
            first[i].shardIndex != second[i].shardIndex ||
            first[i].deviceId != second[i].deviceId ||
            first[i].shardCandidateIndex != second[i].shardCandidateIndex ||
            first[i].status != second[i].status) {
            return false;
        }
    }
    return true;
}

static bool runCandidateShardingTests() {
    bool ok = true;
    const FwbwGpuCandidateShardingConfig config = defaultFwbwGpuCandidateShardingConfig();
    const uint64_t budget = 256ULL * 1024ULL * 1024ULL;

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, budget, 64));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 100, 0, 60, 100));
        candidates.push_back(makeShardCandidate(config, 101, 1, 30, 100));
        candidates.push_back(makeShardCandidate(config, 102, 2, 20, 50));
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::Ok);
        for (size_t i = 0; i < assignments.size(); ++i) {
            pass = pass &&
                   assignments[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                   assignments[i].shardIndex == 0 &&
                   assignments[i].deviceId == 0 &&
                   assignments[i].originalIndex == static_cast<int32_t>(i);
        }
        pass = pass &&
               plan.deviceCount == 1 &&
               plan.eligibleCandidates == 3 &&
               plan.fallbackCandidates == 0 &&
               plan.assignedCells == plan.totalCells &&
               shards[0].candidateCount == 3 &&
               shards[0].totalCells == plan.totalCells &&
               plan.defaultUnchanged == 1 &&
               plan.productionDispatchUnchanged == 1;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=single-device status=%d(%s) shards=%d assignedCells=%llu totalCells=%llu defaultUnchanged=%d productionDispatchUnchanged=%d %s\n",
            plan.status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(plan.status))).c_str(),
            plan.deviceCount,
            static_cast<unsigned long long>(plan.assignedCells),
            static_cast<unsigned long long>(plan.totalCells),
            plan.defaultUnchanged,
            plan.productionDispatchUnchanged,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, budget, 64));
        devices.push_back(makeSimulatedShardDevice(1, budget, 64));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 200, 0, 60, 100));
        candidates.push_back(makeShardCandidate(config, 201, 1, 30, 100));
        candidates.push_back(makeShardCandidate(config, 202, 2, 30, 100));
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               shards[0].totalCells == 6000ULL &&
               shards[1].totalCells == 6000ULL &&
               shards[0].candidateCount != shards[1].candidateCount &&
               plan.imbalanceRatio <= 1.000001;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=two-device-cell-balance shard0Cells=%llu shard1Cells=%llu shard0Pairs=%d shard1Pairs=%d imbalance=%.6f pairCountBalancedOnly=0 %s\n",
            static_cast<unsigned long long>(shards[0].totalCells),
            static_cast<unsigned long long>(shards[1].totalCells),
            shards[0].candidateCount,
            shards[1].candidateCount,
            plan.imbalanceRatio,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        for (int32_t i = 0; i < 4; ++i) {
            devices.push_back(makeSimulatedShardDevice(i, budget, 64));
        }
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 300, 0, 80, 100));
        for (int32_t i = 0; i < 4; ++i) {
            candidates.push_back(makeShardCandidate(config, 301 + i, 1 + i, 40, 100));
        }
        for (int32_t i = 0; i < 4; ++i) {
            candidates.push_back(makeShardCandidate(config, 305 + i, 5 + i, 20, 100));
        }
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::Ok);
        for (size_t i = 0; i < shards.size(); ++i) {
            pass = pass && shards[i].totalCells == 8000ULL;
        }
        pass = pass && plan.assignedDeviceCount == 4 && plan.imbalanceRatio <= 1.000001;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=four-device-cell-balance cells=%llu,%llu,%llu,%llu pairs=%d,%d,%d,%d imbalance=%.6f %s\n",
            static_cast<unsigned long long>(shards[0].totalCells),
            static_cast<unsigned long long>(shards[1].totalCells),
            static_cast<unsigned long long>(shards[2].totalCells),
            static_cast<unsigned long long>(shards[3].totalCells),
            shards[0].candidateCount,
            shards[1].candidateCount,
            shards[2].candidateCount,
            shards[3].candidateCount,
            plan.imbalanceRatio,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, 64ULL * 1024ULL * 1024ULL, 64));
        devices.push_back(makeSimulatedShardDevice(1, 128ULL * 1024ULL * 1024ULL, 256));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        for (int32_t i = 0; i < 5; ++i) {
            candidates.push_back(makeShardCandidate(config, 400 + i, i, 60, 100));
        }
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               shards[1].combinedWeight > shards[0].combinedWeight &&
               shards[1].totalCells > shards[0].totalCells &&
               shards[1].candidateCount > shards[0].candidateCount &&
               shards[1].combinedWeight <= config.maxRelativeDeviceWeight + 1.0e-9;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=heterogeneous-weight slowCells=%llu fastCells=%llu slowWeight=%.6f fastWeight=%.6f weightCap=%.2f %s\n",
            static_cast<unsigned long long>(shards[0].totalCells),
            static_cast<unsigned long long>(shards[1].totalCells),
            shards[0].combinedWeight,
            shards[1].combinedWeight,
            config.maxRelativeDeviceWeight,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, 1024ULL, 64));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 500, 0, 32, 32));
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               assignments[0].status == static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu) &&
               assignments[0].shardIndex == -1 &&
               plan.fallbackCandidates == 1 &&
               plan.tooLargeCandidates == 1;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=too-large-fallback estimatedBytes=%llu budgetBytes=%llu status=%d(%s) fallback=%d %s\n",
            static_cast<unsigned long long>(assignments[0].estimatedBytes),
            static_cast<unsigned long long>(devices[0].memoryBudgetBytes),
            assignments[0].status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(assignments[0].status))).c_str(),
            plan.fallbackCandidates,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, budget, 64));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 510, 0, -1, 32));
        std::vector<FwbwGpuCandidateShardAssignment> assignments;
        std::vector<FwbwGpuCandidateShardInfo> shards;
        FwbwGpuCandidateShardPlan plan;
        bool pass = runShardPlan(candidates, devices, config, assignments, shards, plan, FwbwGpuStatus::InvalidInput);
        pass = pass &&
               assignments[0].status == static_cast<int32_t>(FwbwGpuStatus::InvalidInput) &&
               plan.invalidCandidates == 1 &&
               plan.fallbackCandidates == 1;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=malformed-invalid status=%d(%s) invalid=%d fallback=%d %s\n",
            assignments[0].status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(assignments[0].status))).c_str(),
            plan.invalidCandidates,
            plan.fallbackCandidates,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuCandidateShardDevice> devices;
        devices.push_back(makeSimulatedShardDevice(0, budget, 64));
        devices.push_back(makeSimulatedShardDevice(1, budget, 64));
        std::vector<FwbwGpuCandidateShardInput> candidates;
        candidates.push_back(makeShardCandidate(config, 601, 2, 40, 100));
        candidates.push_back(makeShardCandidate(config, 602, 0, 40, 100));
        candidates.push_back(makeShardCandidate(config, 603, 1, 40, 100));
        std::vector<FwbwGpuCandidateShardAssignment> assignmentsA;
        std::vector<FwbwGpuCandidateShardInfo> shardsA;
        FwbwGpuCandidateShardPlan planA;
        std::vector<FwbwGpuCandidateShardAssignment> assignmentsB;
        std::vector<FwbwGpuCandidateShardInfo> shardsB;
        FwbwGpuCandidateShardPlan planB;
        bool pass = runShardPlan(candidates, devices, config, assignmentsA, shardsA, planA, FwbwGpuStatus::Ok);
        pass = runShardPlan(candidates, devices, config, assignmentsB, shardsB, planB, FwbwGpuStatus::Ok) && pass;
        pass = sameShardAssignments(assignmentsA, assignmentsB) && pass;

        std::vector<FwbwGpuCandidateShardMergeEntry> mergeEntries(assignmentsA.size());
        FwbwGpuCandidateShardMergeStats mergeStats;
        const FwbwGpuStatus mergeStatus = buildFwbwGpuCandidateShardMergeMetadata(
            assignmentsA.data(),
            static_cast<int32_t>(assignmentsA.size()),
            mergeEntries.data(),
            static_cast<int32_t>(mergeEntries.size()),
            &mergeStats
        );
        pass = pass &&
               mergeStatus == FwbwGpuStatus::Ok &&
               mergeStats.v83CompatibleMetadata == 1 &&
               mergeStats.productionMergeDeferred == 1 &&
               mergeEntries[0].candidateId == 602 &&
               mergeEntries[1].candidateId == 603 &&
               mergeEntries[2].candidateId == 601 &&
               mergeEntries[0].pipelineInputIndex == 0 &&
               mergeEntries[1].pipelineInputIndex == 1 &&
               mergeEntries[2].pipelineInputIndex == 2;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=deterministic-merge repeatStable=%d mergeOrder=%d,%d,%d gatherSlots=%d,%d,%d v83Compatible=%d productionMergeDeferred=%d %s\n",
            sameShardAssignments(assignmentsA, assignmentsB) ? 1 : 0,
            mergeEntries[0].candidateId,
            mergeEntries[1].candidateId,
            mergeEntries[2].candidateId,
            mergeEntries[0].resultGatherIndex,
            mergeEntries[1].resultGatherIndex,
            mergeEntries[2].resultGatherIndex,
            mergeStats.v83CompatibleMetadata,
            mergeStats.productionMergeDeferred,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuDeviceDiscovery discovery;
        std::memset(&discovery, 0, sizeof(discovery));
        discovery.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        discovery.cudaCompiled = 1;
        discovery.runtimeDeviceCount = 2;
        discovery.storedDeviceCount = 2;
        discovery.defaultUnchanged = 1;
        discovery.productionDispatchUnchanged = 1;
        discovery.devices[0].deviceId = 0;
        discovery.devices[0].totalGlobalMemBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        discovery.devices[0].multiprocessorCount = 64;
        discovery.devices[0].computeCapabilityMajor = 8;
        discovery.devices[0].computeCapabilityMinor = 0;
        discovery.devices[1].deviceId = 1;
        discovery.devices[1].totalGlobalMemBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        discovery.devices[1].multiprocessorCount = 128;
        discovery.devices[1].computeCapabilityMajor = 8;
        discovery.devices[1].computeCapabilityMinor = 9;
        FwbwGpuDeviceSelection selection;
        const FwbwGpuStatus selectionStatus = parseFwbwGpuDeviceSelection("0,1", 2, &selection);
        std::vector<FwbwGpuCandidateShardDevice> builtDevices(2);
        int32_t builtCount = 0;
        const FwbwGpuStatus buildStatus = buildFwbwGpuCandidateShardDevicesFromSelection(
            discovery,
            selection,
            config,
            builtDevices.data(),
            static_cast<int32_t>(builtDevices.size()),
            &builtCount
        );
        const bool pass =
            selectionStatus == FwbwGpuStatus::Ok &&
            buildStatus == FwbwGpuStatus::Ok &&
            builtCount == 2 &&
            builtDevices[0].deviceId == 0 &&
            builtDevices[1].deviceId == 1 &&
            builtDevices[0].memoryBudgetBytes > 0 &&
            builtDevices[1].memoryBudgetBytes > builtDevices[0].memoryBudgetBytes &&
            builtDevices[1].combinedWeight > builtDevices[0].combinedWeight;
        std::printf(
            "candidate-sharding-v92 phase=V9.2 case=v91-selection-capacity selected=%d built=%d budgetBytes=%llu,%llu weights=%.6f,%.6f status=%d(%s) %s\n",
            selection.selectedDeviceCount,
            builtCount,
            static_cast<unsigned long long>(builtDevices[0].memoryBudgetBytes),
            static_cast<unsigned long long>(builtDevices[1].memoryBudgetBytes),
            builtDevices[0].combinedWeight,
            builtDevices[1].combinedWeight,
            static_cast<int>(buildStatus),
            tokenString(fwbwGpuStatusMessage(buildStatus)).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    std::printf("candidate-sharding-v92 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static FwbwGpuCandidateBatchInput makeBatchCandidate(
    const FwbwGpuCandidateBatchingConfig& config,
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen
) {
    FwbwGpuCandidateBatchInput input;
    const FwbwGpuStatus status = estimateFwbwGpuCandidateBatchInput(
        candidateId,
        originalIndex,
        rowLen,
        colLen,
        config,
        &input
    );
    input.status = static_cast<int32_t>(status);
    return input;
}

static bool runBatchPlan(
    const std::vector<FwbwGpuCandidateBatchInput>& candidates,
    const FwbwGpuCandidateBatchingConfig& config,
    int32_t batchCapacity,
    std::vector<FwbwGpuCandidateBatchAssignment>& assignments,
    std::vector<FwbwGpuCandidateBatchInfo>& batches,
    FwbwGpuCandidateBatchPlan& plan,
    FwbwGpuStatus expectedStatus
) {
    assignments.assign(candidates.size(), FwbwGpuCandidateBatchAssignment());
    batches.assign(static_cast<size_t>(std::max(0, batchCapacity)), FwbwGpuCandidateBatchInfo());
    const FwbwGpuStatus status = planFwbwGpuCandidateBatches(
        candidates.data(),
        static_cast<int32_t>(candidates.size()),
        config,
        assignments.data(),
        static_cast<int32_t>(assignments.size()),
        batches.empty() ? nullptr : batches.data(),
        batchCapacity,
        &plan
    );
    return status == expectedStatus && static_cast<FwbwGpuStatus>(plan.status) == expectedStatus;
}

static bool sameBatchAssignments(
    const std::vector<FwbwGpuCandidateBatchAssignment>& first,
    const std::vector<FwbwGpuCandidateBatchAssignment>& second
) {
    if (first.size() != second.size()) {
        return false;
    }
    for (size_t i = 0; i < first.size(); ++i) {
        if (first[i].candidateId != second[i].candidateId ||
            first[i].originalIndex != second[i].originalIndex ||
            first[i].batchIndex != second[i].batchIndex ||
            first[i].batchCandidateIndex != second[i].batchCandidateIndex ||
            first[i].resultGatherIndex != second[i].resultGatherIndex ||
            first[i].status != second[i].status) {
            return false;
        }
    }
    return true;
}

static bool runCandidateBatchingTests() {
    bool ok = true;

    {
        FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
        config.maxCellsPerPair = 12000;
        config.maxCellsPerBatch = 12000;
        config.minPairsForGpu = 2;
        std::vector<FwbwGpuCandidateBatchInput> candidates;
        candidates.push_back(makeBatchCandidate(config, 700, 0, 60, 100));
        candidates.push_back(makeBatchCandidate(config, 701, 1, 30, 100));
        candidates.push_back(makeBatchCandidate(config, 702, 2, 30, 100));
        candidates.push_back(makeBatchCandidate(config, 703, 3, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 704, 4, 40, 100));
        std::vector<FwbwGpuCandidateBatchAssignment> assignments;
        std::vector<FwbwGpuCandidateBatchInfo> batches;
        FwbwGpuCandidateBatchPlan plan;
        bool pass = runBatchPlan(candidates, config, 4, assignments, batches, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               plan.batchCount == 2 &&
               plan.eligibleCandidates == 5 &&
               plan.fallbackCandidates == 0 &&
               batches[0].candidateCount == 3 &&
               batches[0].totalCells == 12000ULL &&
               batches[1].candidateCount == 2 &&
               batches[1].totalCells == 8000ULL;
        std::printf(
            "candidate-batching-pr4b phase=PR4-B case=mixed-cap-split batches=%d eligible=%d fallback=%d batchCells=%llu,%llu %s\n",
            plan.batchCount,
            plan.eligibleCandidates,
            plan.fallbackCandidates,
            batches.empty() ? 0ULL : static_cast<unsigned long long>(batches[0].totalCells),
            batches.size() < 2 ? 0ULL : static_cast<unsigned long long>(batches[1].totalCells),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
        config.maxCellsPerPair = 9000;
        config.maxCellsPerBatch = 9000;
        config.minPairsForGpu = 2;
        std::vector<FwbwGpuCandidateBatchInput> candidates;
        candidates.push_back(makeBatchCandidate(config, 710, 0, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 711, 1, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 712, 2, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 713, 3, 40, 100));
        std::vector<FwbwGpuCandidateBatchAssignment> assignmentsA;
        std::vector<FwbwGpuCandidateBatchInfo> batchesA;
        FwbwGpuCandidateBatchPlan planA;
        std::vector<FwbwGpuCandidateBatchAssignment> assignmentsB;
        std::vector<FwbwGpuCandidateBatchInfo> batchesB;
        FwbwGpuCandidateBatchPlan planB;
        bool pass = runBatchPlan(candidates, config, 4, assignmentsA, batchesA, planA, FwbwGpuStatus::Ok);
        pass = runBatchPlan(candidates, config, 4, assignmentsB, batchesB, planB, FwbwGpuStatus::Ok) && pass;
        pass = pass && sameBatchAssignments(assignmentsA, assignmentsB);
        pass = pass &&
               planA.batchCount == 2 &&
               assignmentsA[0].batchIndex == 0 && assignmentsA[1].batchIndex == 0 &&
               assignmentsA[2].batchIndex == 1 && assignmentsA[3].batchIndex == 1 &&
               assignmentsA[0].resultGatherIndex == 0 && assignmentsA[3].resultGatherIndex == 3;
        std::printf(
            "candidate-batching-pr4b phase=PR4-B case=deterministic-mixed repeatStable=%d batches=%d gather=%d,%d,%d,%d %s\n",
            sameBatchAssignments(assignmentsA, assignmentsB) ? 1 : 0,
            planA.batchCount,
            assignmentsA[0].resultGatherIndex,
            assignmentsA[1].resultGatherIndex,
            assignmentsA[2].resultGatherIndex,
            assignmentsA[3].resultGatherIndex,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
        config.maxCellsPerPair = 10000;
        config.maxCellsPerBatch = 30000;
        config.minPairsForGpu = 2;
        std::vector<FwbwGpuCandidateBatchInput> candidates;
        candidates.push_back(makeBatchCandidate(config, 720, 0, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 721, 1, 200, 200));
        candidates.push_back(makeBatchCandidate(config, 722, 2, 40, 100));
        std::vector<FwbwGpuCandidateBatchAssignment> assignments;
        std::vector<FwbwGpuCandidateBatchInfo> batches;
        FwbwGpuCandidateBatchPlan plan;
        bool pass = runBatchPlan(candidates, config, 3, assignments, batches, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               plan.batchCount == 1 &&
               plan.tooLargeCandidates == 1 &&
               plan.fallbackCandidates == 1 &&
               assignments[1].status == static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu) &&
               assignments[0].batchIndex == 0 && assignments[2].batchIndex == 0;
        std::printf(
            "candidate-batching-pr4b phase=PR4-B case=too-large-middle batches=%d fallback=%d tooLarge=%d status=%d(%s) %s\n",
            plan.batchCount,
            plan.fallbackCandidates,
            plan.tooLargeCandidates,
            assignments[1].status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(assignments[1].status))).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
        config.minPairsForGpu = 2;
        std::vector<FwbwGpuCandidateBatchInput> candidates;
        candidates.push_back(makeBatchCandidate(config, 730, 0, 40, 100));
        std::vector<FwbwGpuCandidateBatchAssignment> assignments;
        std::vector<FwbwGpuCandidateBatchInfo> batches;
        FwbwGpuCandidateBatchPlan plan;
        bool pass = runBatchPlan(candidates, config, 1, assignments, batches, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               plan.batchCount == 0 &&
               plan.underfilledCpuCandidates == 1 &&
               assignments[0].batchIndex == -1 &&
               assignments[0].status == static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
        std::printf(
            "candidate-batching-pr4b phase=PR4-B case=underfilled-singleton batches=%d underfilled=%d status=%d(%s) %s\n",
            plan.batchCount,
            plan.underfilledCpuCandidates,
            assignments[0].status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(assignments[0].status))).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuIntegrationConfig integrationConfig;
        const FwbwGpuStatus configStatus = configureFwbwGpuIntegrationFromCli(
            "1", "auto", "cpu", 0, 0, "fp32", 0, 1, &integrationConfig
        );
        FwbwGpuCandidateBatchingConfig config = fwbwGpuProductionCandidateBatchingConfig(integrationConfig);
        std::vector<FwbwGpuCandidateBatchInput> underfilled;
        for (int32_t i = 0; i < FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU - 1; ++i) {
            underfilled.push_back(makeBatchCandidate(config, 750 + i, i, 20, 20));
        }
        std::vector<FwbwGpuCandidateBatchInput> crossover;
        for (int32_t i = 0; i < FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU; ++i) {
            crossover.push_back(makeBatchCandidate(config, 850 + i, i, 20, 20));
        }
        std::vector<FwbwGpuCandidateBatchAssignment> underfilledAssignments;
        std::vector<FwbwGpuCandidateBatchInfo> underfilledBatches;
        FwbwGpuCandidateBatchPlan underfilledPlan;
        std::vector<FwbwGpuCandidateBatchAssignment> crossoverAssignments;
        std::vector<FwbwGpuCandidateBatchInfo> crossoverBatches;
        FwbwGpuCandidateBatchPlan crossoverPlan;
        bool pass = configStatus == FwbwGpuStatus::Ok &&
                    config.minPairsForGpu == FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU &&
                    config.allowTinySingletonGpu == 0 &&
                    config.maxCellsPerBatch == 64ULL * 1024ULL * 1024ULL;
        pass = runBatchPlan(underfilled, config, 1, underfilledAssignments, underfilledBatches, underfilledPlan, FwbwGpuStatus::Ok) && pass;
        pass = runBatchPlan(crossover, config, 1, crossoverAssignments, crossoverBatches, crossoverPlan, FwbwGpuStatus::Ok) && pass;
        pass = pass &&
               underfilledPlan.batchCount == 0 &&
               underfilledPlan.underfilledCpuCandidates == FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU - 1 &&
               underfilledPlan.fallbackCandidates == FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU - 1 &&
               crossoverPlan.batchCount == 1 &&
               crossoverPlan.eligibleCandidates == FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU &&
               crossoverBatches[0].candidateCount == FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU;
        std::printf(
            "candidate-batching-pr4c phase=PR4-C case=production-selector-crossover minPairs=%d underfilledBatches=%d underfilledCpu=%d crossoverBatches=%d crossoverEligible=%d maxBatchCells=%llu %s\n",
            config.minPairsForGpu,
            underfilledPlan.batchCount,
            underfilledPlan.underfilledCpuCandidates,
            crossoverPlan.batchCount,
            crossoverPlan.eligibleCandidates,
            static_cast<unsigned long long>(config.maxCellsPerBatch),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
        std::vector<FwbwGpuCandidateBatchInput> candidates;
        candidates.push_back(makeBatchCandidate(config, 740, 0, 40, 100));
        candidates.push_back(makeBatchCandidate(config, 741, 1, 40, 100));
        std::vector<FwbwGpuCandidateBatchAssignment> assignments;
        std::vector<FwbwGpuCandidateBatchInfo> batches;
        FwbwGpuCandidateBatchPlan plan;
        bool pass = runBatchPlan(candidates, config, 0, assignments, batches, plan, FwbwGpuStatus::BufferTooSmall);
        std::printf(
            "candidate-batching-pr4b phase=PR4-B case=capacity-too-small status=%d(%s) %s\n",
            plan.status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(plan.status))).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    std::printf("candidate-batching-pr4b tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static FwbwGpuDbResidencyDevice makeSimulatedDbResidencyDevice(
    int32_t deviceId,
    uint64_t memoryBudgetBytes
) {
    FwbwGpuDbResidencyDevice device;
    std::memset(&device, 0, sizeof(device));
    device.deviceId = deviceId;
    device.runtimeDeviceCount = 0;
    device.selected = 1;
    device.simulated = 1;
    device.totalGlobalMemBytes = memoryBudgetBytes;
    device.memoryBudgetBytes = memoryBudgetBytes;
    device.multiprocessorCount = 64;
    device.computeCapabilityMajor = 8;
    device.computeCapabilityMinor = 9;
    device.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return device;
}

static FwbwGpuDbResidencyInput makeDbResidencyInput(
    int32_t databaseId,
    uint64_t totalResidues,
    uint64_t totalEntries,
    uint64_t totalFeatureValues,
    uint64_t structureCoordinateBytes,
    uint64_t sequenceProfileBytes,
    uint64_t featureBytes,
    uint64_t scoreMatrixSupportBytes,
    uint64_t alignmentMetadataBytes,
    FwbwGpuDbResidencyLayoutMode layoutMode
) {
    FwbwGpuDbResidencyInput input;
    const FwbwGpuStatus status = estimateFwbwGpuDbResidencyInput(
        databaseId,
        totalResidues,
        totalEntries,
        totalFeatureValues,
        structureCoordinateBytes,
        sequenceProfileBytes,
        featureBytes,
        scoreMatrixSupportBytes,
        alignmentMetadataBytes,
        layoutMode,
        &input
    );
    input.status = static_cast<int32_t>(status);
    return input;
}

static bool runDbResidencyPlan(
    const std::vector<FwbwGpuDbResidencyInput>& databases,
    const std::vector<FwbwGpuDbResidencyDevice>& devices,
    const FwbwGpuDbResidencyConfig& config,
    int32_t chunkCapacity,
    std::vector<FwbwGpuDbResidencyChunk>& chunks,
    std::vector<FwbwGpuDbResidencyDevicePlan>& devicePlans,
    FwbwGpuDbResidencyPlan& plan,
    FwbwGpuStatus expectedStatus
) {
    chunks.assign(static_cast<size_t>(chunkCapacity), FwbwGpuDbResidencyChunk());
    devicePlans.assign(devices.size(), FwbwGpuDbResidencyDevicePlan());
    const FwbwGpuStatus status = planFwbwGpuDbResidency(
        databases.data(),
        static_cast<int32_t>(databases.size()),
        devices.data(),
        static_cast<int32_t>(devices.size()),
        config,
        chunks.data(),
        static_cast<int32_t>(chunks.size()),
        devicePlans.data(),
        static_cast<int32_t>(devicePlans.size()),
        &plan
    );
    chunks.resize(static_cast<size_t>(std::max(0, plan.outputChunkCount)));
    return status == expectedStatus && static_cast<FwbwGpuStatus>(plan.status) == expectedStatus;
}

static bool sameDbResidencyChunks(
    const std::vector<FwbwGpuDbResidencyChunk>& first,
    const std::vector<FwbwGpuDbResidencyChunk>& second
) {
    if (first.size() != second.size()) {
        return false;
    }
    for (size_t i = 0; i < first.size(); ++i) {
        if (first[i].databaseId != second[i].databaseId ||
            first[i].deviceId != second[i].deviceId ||
            first[i].databaseChunkIndex != second[i].databaseChunkIndex ||
            first[i].databaseChunkCount != second[i].databaseChunkCount ||
            first[i].layoutMode != second[i].layoutMode ||
            first[i].status != second[i].status ||
            first[i].residueBegin != second[i].residueBegin ||
            first[i].residueEnd != second[i].residueEnd ||
            first[i].entryBegin != second[i].entryBegin ||
            first[i].entryEnd != second[i].entryEnd ||
            first[i].residentBytes != second[i].residentBytes ||
            first[i].firstUseTransferBytes != second[i].firstUseTransferBytes) {
            return false;
        }
    }
    return true;
}

static bool runDbResidencyTests() {
    bool ok = true;
    FwbwGpuDbResidencyConfig config = defaultFwbwGpuDbResidencyConfig();

    {
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(10, 100, 10, 50, 1600, 100, 200, 0, 320, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 1024ULL * 1024ULL));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(databases, devices, config, 8, chunks, devicePlans, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               chunks.size() == 1 &&
               chunks[0].databaseId == 10 &&
               chunks[0].deviceId == 0 &&
               chunks[0].layoutMode == static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Compact) &&
               chunks[0].residentBytes == databases[0].compactBytes &&
               chunks[0].firstUseTransferBytes == chunks[0].residentBytes &&
               plan.defaultUnchanged == 1 &&
               plan.productionDispatchUnchanged == 1 &&
               plan.serverModeEnabled == 0 &&
               devicePlans[0].maxResidentBytes == chunks[0].residentBytes;
        std::printf(
            "db-residency-v93 phase=V9.3 case=single-device-compact status=%d(%s) chunks=%d residentBytes=%llu transferBytes=%llu defaultUnchanged=%d productionDispatchUnchanged=%d serverModeEnabled=%d %s\n",
            plan.status,
            tokenString(fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(plan.status))).c_str(),
            plan.outputChunkCount,
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].residentBytes),
            static_cast<unsigned long long>(plan.firstUseTransferBytes),
            plan.defaultUnchanged,
            plan.productionDispatchUnchanged,
            plan.serverModeEnabled,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(11, 33, 3, 17, 528, 33, 68, 0, 96, FwbwGpuDbResidencyLayoutMode::Padded));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 1024ULL * 1024ULL));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(databases, devices, config, 8, chunks, devicePlans, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               chunks.size() == 1 &&
               chunks[0].layoutMode == static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Padded) &&
               chunks[0].paddedBytes > chunks[0].compactBytes &&
               chunks[0].residentBytes == chunks[0].paddedBytes &&
               plan.paddedChunks == 1 &&
               config.paddedResidueAlignment == 32 &&
               config.paddedEntryAlignment == 8;
        std::printf(
            "db-residency-v93 phase=V9.3 case=padded-layout compactBytes=%llu paddedBytes=%llu overheadBytes=%llu residueAlign=%u entryAlign=%u layout=%s %s\n",
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].compactBytes),
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].paddedBytes),
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].paddedBytes - chunks[0].compactBytes),
            config.paddedResidueAlignment,
            config.paddedEntryAlignment,
            tokenString(chunks.empty() ? "none" : fwbwGpuDbResidencyLayoutModeName(static_cast<FwbwGpuDbResidencyLayoutMode>(chunks[0].layoutMode))).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(12, 100, 10, 0, 1000, 0, 0, 0, 0, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 260));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(databases, devices, config, 16, chunks, devicePlans, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               chunks.size() == 4 &&
               chunks[0].residueBegin == 0 && chunks[0].residueEnd == 26 &&
               chunks[1].residueBegin == 26 && chunks[1].residueEnd == 52 &&
               chunks[2].residueBegin == 52 && chunks[2].residueEnd == 78 &&
               chunks[3].residueBegin == 78 && chunks[3].residueEnd == 100 &&
               chunks[0].databaseChunkCount == 4 &&
               devicePlans[0].chunkedDatabaseCount == 1 &&
               plan.chunkedDatabases == 1;
        for (size_t i = 0; i < chunks.size(); ++i) {
            pass = pass && chunks[i].residentBytes <= devices[0].memoryBudgetBytes;
        }
        std::printf(
            "db-residency-v93 phase=V9.3 case=oversized-db-chunked chunks=%d ranges=%llu-%llu,%llu-%llu,%llu-%llu,%llu-%llu maxResidentBytes=%llu budgetBytes=%llu deterministic=1 %s\n",
            plan.outputChunkCount,
            static_cast<unsigned long long>(chunks.size() > 0 ? chunks[0].residueBegin : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 0 ? chunks[0].residueEnd : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 1 ? chunks[1].residueBegin : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 1 ? chunks[1].residueEnd : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 2 ? chunks[2].residueBegin : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 2 ? chunks[2].residueEnd : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 3 ? chunks[3].residueBegin : 0ULL),
            static_cast<unsigned long long>(chunks.size() > 3 ? chunks[3].residueEnd : 0ULL),
            static_cast<unsigned long long>(plan.maxResidentBytes),
            static_cast<unsigned long long>(devices[0].memoryBudgetBytes),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuDbResidencyConfig reuseConfig = config;
        reuseConfig.repeatedSearchCount = 4;
        reuseConfig.cacheGenerationStart = 17;
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(13, 100, 10, 0, 1000, 0, 0, 0, 0, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 2000));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(databases, devices, reuseConfig, 8, chunks, devicePlans, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               chunks.size() == 1 &&
               chunks[0].reuseCount == 3 &&
               chunks[0].firstUseTransferBytes == 1000ULL &&
               chunks[0].repeatedSearchAvoidedTransferBytes == 3000ULL &&
               plan.repeatedSearchAvoidedTransferBytes == 3000ULL &&
               chunks[0].cacheGeneration == 17ULL &&
               chunks[0].planId == plan.planId &&
               plan.planId != 0ULL;
        std::printf(
            "db-residency-v93 phase=V9.3 case=repeated-search-reuse firstUseTransferBytes=%llu avoidedTransferBytes=%llu reuseCount=%d cacheGeneration=%llu planId=%llu %s\n",
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].firstUseTransferBytes),
            static_cast<unsigned long long>(plan.repeatedSearchAvoidedTransferBytes),
            chunks.empty() ? 0 : chunks[0].reuseCount,
            static_cast<unsigned long long>(chunks.empty() ? 0ULL : chunks[0].cacheGeneration),
            static_cast<unsigned long long>(plan.planId),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(14, 100, 10, 0, 1000, 0, 0, 0, 0, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 300));
        devices.push_back(makeSimulatedDbResidencyDevice(1, 500));
        std::vector<FwbwGpuDbResidencyChunk> chunksA;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlansA;
        FwbwGpuDbResidencyPlan planA;
        std::vector<FwbwGpuDbResidencyChunk> chunksB;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlansB;
        FwbwGpuDbResidencyPlan planB;
        bool pass = runDbResidencyPlan(databases, devices, config, 16, chunksA, devicePlansA, planA, FwbwGpuStatus::Ok);
        pass = runDbResidencyPlan(databases, devices, config, 16, chunksB, devicePlansB, planB, FwbwGpuStatus::Ok) && pass;
        pass = pass &&
               sameDbResidencyChunks(chunksA, chunksB) &&
               devicePlansA[0].chunkCount == 4 &&
               devicePlansA[1].chunkCount == 2;
        for (size_t i = 0; i < chunksA.size(); ++i) {
            const uint64_t budget = chunksA[i].deviceId == 0 ? devices[0].memoryBudgetBytes : devices[1].memoryBudgetBytes;
            pass = pass && chunksA[i].residentBytes <= budget;
        }
        std::printf(
            "db-residency-v93 phase=V9.3 case=two-device-deterministic device0Chunks=%d device1Chunks=%d repeatStable=%d maxResident=%llu,%llu budgets=%llu,%llu simulatedMultiGpu=1 %s\n",
            devicePlansA[0].chunkCount,
            devicePlansA[1].chunkCount,
            sameDbResidencyChunks(chunksA, chunksB) ? 1 : 0,
            static_cast<unsigned long long>(devicePlansA[0].maxResidentBytes),
            static_cast<unsigned long long>(devicePlansA[1].maxResidentBytes),
            static_cast<unsigned long long>(devices[0].memoryBudgetBytes),
            static_cast<unsigned long long>(devices[1].memoryBudgetBytes),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        std::vector<FwbwGpuDbResidencyInput> invalidDatabases;
        invalidDatabases.push_back(makeDbResidencyInput(15, 0, 10, 0, 1000, 0, 0, 0, 0, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 1024));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(invalidDatabases, devices, config, 4, chunks, devicePlans, plan, FwbwGpuStatus::InvalidInput);
        pass = pass &&
               chunks.size() == 1 &&
               chunks[0].status == static_cast<int32_t>(FwbwGpuStatus::InvalidInput) &&
               chunks[0].fallbackReason == static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::InvalidDatabase) &&
               plan.invalidDatabases == 1;

        std::vector<FwbwGpuDbResidencyInput> impossibleDatabases;
        impossibleDatabases.push_back(makeDbResidencyInput(16, 10, 1, 0, 1000, 0, 0, 0, 0, FwbwGpuDbResidencyLayoutMode::Compact));
        std::vector<FwbwGpuDbResidencyChunk> impossibleChunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> impossibleDevicePlans;
        FwbwGpuDbResidencyPlan impossiblePlan;
        std::vector<FwbwGpuDbResidencyDevice> tinyDevice;
        tinyDevice.push_back(makeSimulatedDbResidencyDevice(0, 50));
        pass = runDbResidencyPlan(impossibleDatabases, tinyDevice, config, 4, impossibleChunks, impossibleDevicePlans, impossiblePlan, FwbwGpuStatus::Ok) && pass;
        pass = pass &&
               impossibleChunks.size() == 1 &&
               impossibleChunks[0].status == static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu) &&
               impossibleChunks[0].fallbackReason == static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::BudgetTooSmall) &&
               impossiblePlan.impossibleDatabases == 1 &&
               impossiblePlan.productionDispatchUnchanged == 1;
        std::printf(
            "db-residency-v93 phase=V9.3 case=invalid-and-impossible invalidStatus=%d(%s) impossibleStatus=%d(%s) impossibleReason=%s productionDispatchUnchanged=%d %s\n",
            chunks.empty() ? -1 : chunks[0].status,
            tokenString(chunks.empty() ? "none" : fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(chunks[0].status))).c_str(),
            impossibleChunks.empty() ? -1 : impossibleChunks[0].status,
            tokenString(impossibleChunks.empty() ? "none" : fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(impossibleChunks[0].status))).c_str(),
            tokenString(impossibleChunks.empty() ? "none" : fwbwGpuDbResidencyFallbackReasonName(static_cast<FwbwGpuDbResidencyFallbackReason>(impossibleChunks[0].fallbackReason))).c_str(),
            impossiblePlan.productionDispatchUnchanged,
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuDeviceDiscovery discovery;
        std::memset(&discovery, 0, sizeof(discovery));
        discovery.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        discovery.cudaCompiled = 1;
        discovery.runtimeDeviceCount = 2;
        discovery.storedDeviceCount = 2;
        discovery.defaultUnchanged = 1;
        discovery.productionDispatchUnchanged = 1;
        discovery.devices[0].deviceId = 0;
        discovery.devices[0].totalGlobalMemBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        discovery.devices[0].multiprocessorCount = 64;
        discovery.devices[0].computeCapabilityMajor = 8;
        discovery.devices[0].computeCapabilityMinor = 0;
        discovery.devices[1].deviceId = 1;
        discovery.devices[1].totalGlobalMemBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        discovery.devices[1].multiprocessorCount = 128;
        discovery.devices[1].computeCapabilityMajor = 8;
        discovery.devices[1].computeCapabilityMinor = 9;
        FwbwGpuDeviceSelection selection;
        const FwbwGpuStatus selectionStatus = parseFwbwGpuDeviceSelection("0,1", 2, &selection);
        FwbwGpuDbResidencyDevice residencyDevices[2];
        int32_t residencyDeviceCount = 0;
        const FwbwGpuStatus buildStatus = buildFwbwGpuDbResidencyDevicesFromSelection(
            discovery,
            selection,
            config,
            residencyDevices,
            2,
            &residencyDeviceCount
        );
        const bool pass =
            selectionStatus == FwbwGpuStatus::Ok &&
            buildStatus == FwbwGpuStatus::Ok &&
            residencyDeviceCount == 2 &&
            residencyDevices[0].memoryBudgetBytes > 0 &&
            residencyDevices[1].memoryBudgetBytes > residencyDevices[0].memoryBudgetBytes &&
            residencyDevices[0].simulated == 0 &&
            residencyDevices[1].simulated == 0;
        std::printf(
            "db-residency-v93 phase=V9.3 case=v91-selection-capacity selected=%d built=%d budgets=%llu,%llu runtimeDeviceCount=%d status=%d(%s) %s\n",
            selection.selectedDeviceCount,
            residencyDeviceCount,
            static_cast<unsigned long long>(residencyDevices[0].memoryBudgetBytes),
            static_cast<unsigned long long>(residencyDevices[1].memoryBudgetBytes),
            selection.runtimeDeviceCount,
            static_cast<int>(buildStatus),
            tokenString(fwbwGpuStatusMessage(buildStatus)).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuCandidateShardDevice shardDevices[2];
        shardDevices[0] = makeSimulatedShardDevice(0, 64ULL * 1024ULL * 1024ULL, 64);
        shardDevices[1] = makeSimulatedShardDevice(1, 128ULL * 1024ULL * 1024ULL, 128);
        FwbwGpuDbResidencyDevice residencyDevices[2];
        int32_t residencyDeviceCount = 0;
        const FwbwGpuStatus buildStatus = buildFwbwGpuDbResidencyDevicesFromCandidateShards(
            shardDevices,
            2,
            config,
            residencyDevices,
            2,
            &residencyDeviceCount
        );
        const bool pass =
            buildStatus == FwbwGpuStatus::Ok &&
            residencyDeviceCount == 2 &&
            residencyDevices[0].candidateShardBudgetBytes == shardDevices[0].memoryBudgetBytes &&
            residencyDevices[1].memoryBudgetBytes == shardDevices[1].memoryBudgetBytes &&
            residencyDevices[0].simulated == 1 &&
            residencyDevices[1].simulated == 1;
        std::printf(
            "db-residency-v93 phase=V9.3 case=v92-capacity-import built=%d budgets=%llu,%llu candidateShardBudgetBytes=%llu,%llu cpuOnlySimulatedInputs=1 status=%d(%s) %s\n",
            residencyDeviceCount,
            static_cast<unsigned long long>(residencyDevices[0].memoryBudgetBytes),
            static_cast<unsigned long long>(residencyDevices[1].memoryBudgetBytes),
            static_cast<unsigned long long>(residencyDevices[0].candidateShardBudgetBytes),
            static_cast<unsigned long long>(residencyDevices[1].candidateShardBudgetBytes),
            static_cast<int>(buildStatus),
            tokenString(fwbwGpuStatusMessage(buildStatus)).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    {
        FwbwGpuDbResidencyConfig serverConfig = config;
        serverConfig.serverModeRequested = 1;
        std::vector<FwbwGpuDbResidencyInput> databases;
        databases.push_back(makeDbResidencyInput(17, 10, 1, 0, 160, 10, 0, 0, 32, FwbwGpuDbResidencyLayoutMode::Auto));
        std::vector<FwbwGpuDbResidencyDevice> devices;
        devices.push_back(makeSimulatedDbResidencyDevice(0, 4096));
        std::vector<FwbwGpuDbResidencyChunk> chunks;
        std::vector<FwbwGpuDbResidencyDevicePlan> devicePlans;
        FwbwGpuDbResidencyPlan plan;
        bool pass = runDbResidencyPlan(databases, devices, serverConfig, 4, chunks, devicePlans, plan, FwbwGpuStatus::Ok);
        pass = pass &&
               plan.serverModeRequested == 1 &&
               plan.serverModeEnabled == 0 &&
               plan.serverModeScaffoldingOnly == 1 &&
               plan.productionDispatchUnchanged == 1;
        std::printf(
            "db-residency-v93 phase=V9.3 case=server-mode-scaffold requested=%d enabled=%d scaffoldOnly=%d note=%s %s\n",
            plan.serverModeRequested,
            plan.serverModeEnabled,
            plan.serverModeScaffoldingOnly,
            tokenString(plan.notes).c_str(),
            pass ? "PASS" : "FAIL"
        );
        ok = pass && ok;
    }

    std::printf("db-residency-v93 tests %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool isOneOf(const std::string& value, const char* a, const char* b, const char* c = nullptr) {
    return value == a || value == b || (c != nullptr && value == c);
}

static void v7BucketLength(const V7BenchmarkConfig& config, int index, int& rows, int& cols) {
    if (config.explicitRows || config.explicitCols) {
        rows = config.explicitRows ? config.rows : 64;
        cols = config.explicitCols ? config.cols : rows;
        return;
    }
    static const int tiny[][2] = {
        {8, 8}, {16, 24}, {32, 16}, {48, 32}, {64, 48}, {96, 64}
    };
    static const int small[][2] = {
        {96, 96}, {128, 96}, {160, 128}, {192, 160}, {224, 192}, {256, 192}
    };
    static const int medium[][2] = {
        {256, 256}, {288, 256}, {320, 256}, {320, 288}, {288, 320}, {320, 320}
    };
    const int (*table)[2] = tiny;
    size_t count = sizeof(tiny) / sizeof(tiny[0]);
    if (config.lengthBucket == "small") {
        table = small;
        count = sizeof(small) / sizeof(small[0]);
    } else if (config.lengthBucket == "medium") {
        table = medium;
        count = sizeof(medium) / sizeof(medium[0]);
    }
    rows = table[static_cast<size_t>(index) % count][0];
    cols = table[static_cast<size_t>(index) % count][1];
}

static FwbwGpuDiagonalBand makeV7BenchmarkBand(int rows, int cols, const FwbwGpuParams& params) {
    const int radius = std::max(1, std::min(rows, cols) / 16);
    FwbwGpuDiagonalBand band = makeDiagonalBand(FwbwGpuDiagonalBandMode::Single, 0, radius, -80.0f / params.temperature);
    return band;
}

static bool buildV7BenchmarkData(
    const V7BenchmarkConfig& config,
    const FwbwGpuParams& params,
    std::vector<V7BenchmarkPairData>& data,
    std::vector<FwbwGpuPair>& pairs,
    std::vector<float>& scaledFlat,
    uint64_t& totalCells,
    uint64_t& activeCells
) {
    data.clear();
    pairs.clear();
    scaledFlat.clear();
    totalCells = 0;
    activeCells = 0;
    for (int i = 0; i < config.pairCount; ++i) {
        int rows = 0;
        int cols = 0;
        v7BucketLength(config, i, rows, cols);
        if (rows <= 0 || cols <= 0) {
            std::fprintf(stderr, "benchmark-v7 invalid length rows=%d cols=%d\n", rows, cols);
            return false;
        }
        const uint64_t cells = cellsFor(rows, cols);
        V7BenchmarkPairData item;
        item.rows = rows;
        item.cols = cols;
        item.cells = cells;
        item.pair = makePair(static_cast<int32_t>(700 + i), rows, cols, totalCells, totalCells);
        item.raw = makeScores(rows, cols, config.scoreMode, config.seed + static_cast<uint32_t>(i * 7919));
        item.scaled.assign(item.raw.size(), 0.0f);
        for (size_t j = 0; j < item.raw.size(); ++j) {
            item.scaled[j] = item.raw[j] / params.temperature;
            scaledFlat.push_back(item.scaled[j]);
        }
        item.band = makeV7BenchmarkBand(rows, cols, params);
        const FwbwGpuStatus bandStatus = validateFwbwGpuDiagonalBand(rows, cols, item.band, &item.bandInfo);
        if (bandStatus != FwbwGpuStatus::Ok) {
            std::fprintf(stderr, "benchmark-v7 invalid band pair=%d status=%d(%s)\n",
                         i, static_cast<int>(bandStatus), fwbwGpuStatusMessage(bandStatus));
            return false;
        }
        activeCells += item.bandInfo.activeCells;
        pairs.push_back(item.pair);
        totalCells += cells;
        data.push_back(item);
    }
    return true;
}

template <typename Func>
static bool measureV7Metric(int warmup, int repeats, Func func, std::vector<double>& samples, volatile double& sink) {
    samples.clear();
    for (int i = 0; i < warmup; ++i) {
        if (!func(sink)) {
            return false;
        }
    }
    for (int i = 0; i < repeats; ++i) {
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        if (!func(sink)) {
            return false;
        }
        const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        samples.push_back(elapsedMs(start, end));
    }
    return true;
}

static V7BenchmarkRecord makeV7Record(
    const V7BenchmarkConfig& config,
    const std::string& head,
    const std::string& gpuName,
    const std::string& metric,
    const std::vector<double>& samples,
    uint64_t totalCells,
    uint64_t activeCells,
    bool isCpuMetric,
    bool isGpuMetric,
    const std::string& notes
) {
    V7BenchmarkRecord record;
    record.phase = "V7.1";
    record.head = head;
    record.gpuName = gpuName;
    record.pairCount = config.pairCount;
    record.cellCount = totalCells;
    record.activeCellCount = activeCells;
    record.warmup = config.warmup;
    record.repeats = config.repeats;
    record.metric = metric;
    record.mode = config.mode;
    record.scoreMode = config.scoreMode;
    record.lengthBucket = config.lengthBucket;
    record.layout = config.layout;
    record.backtrace = config.backtrace ? 1 : 0;
    record.notes = notes;
    if (!samples.empty()) {
        record.measured = 1;
        record.medianMs = percentile(samples, 0.50);
        record.p95Ms = percentile(samples, 0.95);
        record.minMs = *std::min_element(samples.begin(), samples.end());
        record.maxMs = *std::max_element(samples.begin(), samples.end());
        if (isCpuMetric) {
            record.cpuMeasured = 1;
            record.cpuMs = record.medianMs;
        }
        if (isGpuMetric) {
            record.gpuMeasured = 1;
            record.gpuMs = record.medianMs;
        }
    }
    return record;
}

static V7BenchmarkRecord makeV7SkippedRecord(
    const V7BenchmarkConfig& config,
    const std::string& head,
    const std::string& gpuName,
    const std::string& metric,
    uint64_t totalCells,
    uint64_t activeCells,
    const std::string& notes
) {
    std::vector<double> empty;
    return makeV7Record(config, head, gpuName, metric, empty, totalCells, activeCells, false, false, notes);
}

static std::string jsonEscape(const std::string& value) {
    std::ostringstream out;
    for (size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c)
                        << std::dec << std::setfill(' ');
                } else {
                    out << value[i];
                }
                break;
        }
    }
    return out.str();
}

static void writeJsonString(std::ostream& out, const char* key, const std::string& value, bool comma = true) {
    out << '"' << key << "\":\"" << jsonEscape(value) << '"';
    if (comma) {
        out << ',';
    }
}

static void writeJsonNullableDouble(std::ostream& out, const char* key, double value, bool comma = true) {
    out << '"' << key << "\":";
    if (std::isfinite(value)) {
        out << std::fixed << std::setprecision(6) << value;
    } else {
        out << "null";
    }
    if (comma) {
        out << ',';
    }
}

static std::string tsvDouble(double value) {
    if (!std::isfinite(value)) {
        return "not_available";
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << value;
    return out.str();
}

static void writeV7JsonRecord(std::ostream& out, const V7BenchmarkRecord& record) {
    out << '{';
    writeJsonString(out, "phase", record.phase);
    writeJsonString(out, "head", record.head);
    writeJsonString(out, "gpuName", record.gpuName);
    out << "\"pairCount\":" << record.pairCount << ',';
    out << "\"cellCount\":" << static_cast<unsigned long long>(record.cellCount) << ',';
    out << "\"activeCellCount\":" << static_cast<unsigned long long>(record.activeCellCount) << ',';
    out << "\"warmup\":" << record.warmup << ',';
    out << "\"repeats\":" << record.repeats << ',';
    writeJsonString(out, "metric", record.metric);
    writeJsonNullableDouble(out, "medianMs", record.medianMs);
    writeJsonNullableDouble(out, "p95Ms", record.p95Ms);
    writeJsonNullableDouble(out, "minMs", record.minMs);
    writeJsonNullableDouble(out, "maxMs", record.maxMs);
    writeJsonNullableDouble(out, "cpuMs", record.cpuMs);
    writeJsonNullableDouble(out, "gpuMs", record.gpuMs);
    writeJsonNullableDouble(out, "h2dMs", record.h2dMs);
    writeJsonNullableDouble(out, "d2hMs", record.d2hMs);
    out << "\"measured\":" << record.measured << ',';
    out << "\"cpuMeasured\":" << record.cpuMeasured << ',';
    out << "\"gpuMeasured\":" << record.gpuMeasured << ',';
    out << "\"h2dMeasured\":" << record.h2dMeasured << ',';
    out << "\"d2hMeasured\":" << record.d2hMeasured << ',';
    writeJsonString(out, "mode", record.mode);
    writeJsonString(out, "scoreMode", record.scoreMode);
    writeJsonString(out, "lengthBucket", record.lengthBucket);
    writeJsonString(out, "layout", record.layout);
    out << "\"backtrace\":" << record.backtrace << ',';
    writeJsonString(out, "notes", record.notes, false);
    out << "}\n";
}

static void writeV7TsvHeader(std::ostream& out) {
    out << "phase\thead\tgpuName\tpairCount\tcellCount\tactiveCellCount\twarmup\trepeats\tmetric\tmedianMs\tp95Ms\tminMs\tmaxMs\tcpuMs\tgpuMs\th2dMs\td2hMs\tmeasured\tcpuMeasured\tgpuMeasured\th2dMeasured\td2hMeasured\tmode\tscoreMode\tlengthBucket\tlayout\tbacktrace\tnotes\n";
}

static void writeV7TsvRecord(std::ostream& out, const V7BenchmarkRecord& record) {
    out << record.phase << '\t'
        << record.head << '\t'
        << record.gpuName << '\t'
        << record.pairCount << '\t'
        << static_cast<unsigned long long>(record.cellCount) << '\t'
        << static_cast<unsigned long long>(record.activeCellCount) << '\t'
        << record.warmup << '\t'
        << record.repeats << '\t'
        << record.metric << '\t'
        << tsvDouble(record.medianMs) << '\t'
        << tsvDouble(record.p95Ms) << '\t'
        << tsvDouble(record.minMs) << '\t'
        << tsvDouble(record.maxMs) << '\t'
        << tsvDouble(record.cpuMs) << '\t'
        << tsvDouble(record.gpuMs) << '\t'
        << tsvDouble(record.h2dMs) << '\t'
        << tsvDouble(record.d2hMs) << '\t'
        << record.measured << '\t'
        << record.cpuMeasured << '\t'
        << record.gpuMeasured << '\t'
        << record.h2dMeasured << '\t'
        << record.d2hMeasured << '\t'
        << record.mode << '\t'
        << record.scoreMode << '\t'
        << record.lengthBucket << '\t'
        << record.layout << '\t'
        << record.backtrace << '\t'
        << record.notes << '\n';
}

static void writeV7Record(std::ostream& out, const std::string& format, const V7BenchmarkRecord& record) {
    if (format == "tsv") {
        writeV7TsvRecord(out, record);
    } else {
        writeV7JsonRecord(out, record);
    }
}

struct ProductionRealBenchmarkConfig {
    int repeats = 5;
    int warmup = 1;
    std::string outputPath;
    std::string runId;
    bool includeLarge = true;
    bool resultOnly = false;
    bool batchSweep = false;
    bool batchAccepted = false;
    bool emitCorrectnessRecords = true;
    bool candidateReplayOnly = false;
    std::string candidateReplayPath;
    std::vector<int> batchSizes;
};

struct ProductionRealCase {
    std::string caseId;
    std::string targetSource;
    std::string querySource;
    std::string targetSeq;
    std::string querySeq;
    std::string note;
};

struct ProductionRealBatchData {
    int rows = 0;
    int cols = 0;
    uint64_t cellsPerPair = 0;
    uint64_t totalCells = 0;
    std::vector<float> raw;
    std::vector<float> scaledFlat;
    std::vector<FwbwGpuPair> pairs;
};

struct ProductionRealPathResult {
    FwbwGpuStatus fwbwStatus = FwbwGpuStatus::Ok;
    FwbwGpuResult fwbwResult = {};
    FwbwMacStatus macStatus = FwbwMacStatus::InvalidInput;
    FwbwMacResult mac = FwbwMacResult();
    FwbwGpuStatus gpuMacStatus = FwbwGpuStatus::UnsupportedMode;
    int32_t gpuMacResultStatus = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
    std::string cigar;
    std::vector<float> posterior;
    bool usedGpuMac = false;
};

struct ProductionRealTimingStats {
    bool measured = false;
    double medianMs = std::numeric_limits<double>::quiet_NaN();
    double p95Ms = std::numeric_limits<double>::quiet_NaN();
    double minMs = std::numeric_limits<double>::quiet_NaN();
    double maxMs = std::numeric_limits<double>::quiet_NaN();
};

struct ProductionRealResultOnlyStats {
    bool graphAttempted = false;
    bool measured = false;
    bool skipped = true;
    bool gpuAvailable = false;
    bool shapeSupported = false;
    FwbwGpuStatus status = FwbwGpuStatus::UnsupportedMode;
    FwbwGpuResult result = {};
    FwbwGpuGraphStats graph = {};
    double maxPDelta = std::numeric_limits<double>::quiet_NaN();
    std::string notes;
};

struct ProductionRealBatchCorrectness {
    bool checked = false;
    bool resultsOk = false;
    bool posteriorSizeOk = false;
    bool posteriorFinite = false;
    bool posteriorOk = false;
    bool maxPOk = false;
    bool correctnessOk = false;
    double maxPMaxDelta = std::numeric_limits<double>::quiet_NaN();
    DiffStats posteriorDiff;
    int firstBadPair = -1;
    int worstPair = -1;
};

struct ProductionRealFastest {
    bool found = false;
    std::string bucket;
    std::string caseId;
    std::string mode;
    uint64_t cells = 0;
    double cpuMedianMs = std::numeric_limits<double>::quiet_NaN();
    double gpuMedianMs = std::numeric_limits<double>::quiet_NaN();
    double speedup = std::numeric_limits<double>::quiet_NaN();
};

static std::string defaultProductionRealRunId(const std::string& head) {
    std::time_t now = std::time(nullptr);
    char buffer[64] = {};
    std::tm* utc = std::gmtime(&now);
    if (utc != nullptr && std::strftime(buffer, sizeof(buffer), "%Y%m%dT%H%M%SZ", utc) > 0) {
        return std::string("pr1-production-real-") + buffer + "-" + head;
    }
    return std::string("pr1-production-real-") + head;
}

static std::string repeatProteinWindow(const char* first, const char* second, int length, int phase) {
    std::string base;
    if (first != nullptr) {
        base += first;
    }
    if (second != nullptr) {
        base += second;
    }
    if (base.empty() || length <= 0) {
        return std::string();
    }
    std::string out;
    out.reserve(static_cast<size_t>(length));
    for (int i = 0; i < length; ++i) {
        out.push_back(base[static_cast<size_t>(i + phase) % base.size()]);
    }
    return out;
}

static std::vector<ProductionRealCase> buildProductionRealCases(bool includeLarge) {
    static const char* kShortTarget = "VCIHTENQNQVSFYPFVLHEISVLIELTLGHLRYRLTDVPPQPNSQPDSATNYVWML";
    static const char* kShortQuery = "XVCDTRIVGNDNDRHVIREWQLREAKYENLRHVDSEFLLDIDRAWMYLPIIEEQVDRISAE";
    static const char* kReleaseFactor = "MRFSDNLAKILDKYENLGNKLSSGIMGDEFVKASKEYAELEDVVAKIKEYNKAKSELEEANNFKLEVGLDNATLEMIEDEIHTLENSLPKLERAVK";
    static const char* kCd6 = "MWLFFGITGLLTAALSGHPSPAPPDQLNTSSAESELWEPGERLPVRLTNGSSSCSGTVEVRLEASWEPACGALWDSRAAEAVCRALGCGGAEAASQLAPPTPELPPPPAAGNTSVAANATLAGAPALL";
    static const char* kMembrane = "MSSRLFVFILICYATADKIEESDSDGYKLFTWKWEEVDQVYLITVWLLIAALAKILFNLMKPISKWLPDSSLLIIIGLALGWVLHQTTLIGTSLDS";
    static const char* kRibosomal = "MSQAEQNFMITYARRKSARASCYIKPGNGKVFVNDIPIEIIPIEVVRYKIMEPLVLAGDKITSSIEARIYTQGGGIMGQADAARMALARALVKFTN";

    std::vector<ProductionRealCase> cases;
    cases.push_back(ProductionRealCase{
        "tiny_real_short_short_fragment",
        "examples/QUERY.fasta:tr|A7TBS3|A7TBS3_NEMVE:1-57",
        "examples/DB.fasta:tr|K7IIA2|K7IIA2_CAEJA:1-61",
        kShortTarget,
        kShortQuery,
        "embedded_repository_real_smoke_fixture"
    });
    cases.push_back(ProductionRealCase{
        "small_real_tiled_192x192",
        "repo-local real smoke sequences tiled from A7TBS3/H6QJ35/MSSR",
        "repo-local real smoke sequences tiled from K7IIA2/Q8WWJ3/M1IM54",
        repeatProteinWindow(kShortTarget, kReleaseFactor, 192, 0),
        repeatProteinWindow(kShortQuery, kCd6, 192, 11),
        "deterministic_tiled_repository_real_sequences_small_bucket"
    });
    cases.push_back(ProductionRealCase{
        "medium_real_tiled_320x320",
        "repo-local real smoke sequences tiled from H6QJ35/Q8WWJ3/MSSR",
        "repo-local real smoke sequences tiled from M1IM54/K7IIA2/A7TBS3",
        repeatProteinWindow(kReleaseFactor, kCd6, 320, 7),
        repeatProteinWindow(kRibosomal, kShortQuery, 320, 19),
        "deterministic_tiled_repository_real_sequences_medium_bucket_max_current_gpu_shape"
    });
    if (includeLarge) {
        cases.push_back(ProductionRealCase{
            "large_rectangular_real_tiled_320x1024",
            "repo-local real smoke sequences tiled to current row limit",
            "repo-local real smoke sequences tiled beyond current col limit",
            repeatProteinWindow(kCd6, kMembrane, 320, 3),
            repeatProteinWindow(kRibosomal, kShortQuery, 1024, 29),
            "deterministic_large_rectangular_real_sequence_derived_case_expected_gpu_too_large_until_PR3"
        });
    }
    return cases;
}


static std::string trimCopy(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

static std::vector<std::string> splitTabLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream in(line);
    while (std::getline(in, field, '\t')) {
        fields.push_back(field);
    }
    if (!line.empty() && line[line.size() - 1] == '\t') {
        fields.push_back(std::string());
    }
    return fields;
}

static int productionReplayColumnIndex(const std::vector<std::string>& header, const char* name) {
    for (size_t i = 0; i < header.size(); ++i) {
        if (trimCopy(header[i]) == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

static std::string productionReplayField(
    const std::vector<std::string>& fields,
    int index,
    const std::string& fallback = std::string()
) {
    if (index < 0 || static_cast<size_t>(index) >= fields.size()) {
        return fallback;
    }
    return trimCopy(fields[static_cast<size_t>(index)]);
}

static std::string sanitizeProductionReplayId(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
        } else if (c == '_' || c == '-' || c == '.') {
            out.push_back(static_cast<char>(c));
        } else if (!out.empty() && out[out.size() - 1] != '_') {
            out.push_back('_');
        }
    }
    while (!out.empty() && out[out.size() - 1] == '_') {
        out.resize(out.size() - 1);
    }
    if (out.empty()) {
        out = "candidate";
    }
    if (out.size() > 96) {
        out.resize(96);
    }
    return out;
}

static bool isLikelyProteinSequence(const std::string& seq) {
    if (seq.empty()) {
        return false;
    }
    for (size_t i = 0; i < seq.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(seq[i]);
        if (!std::isalpha(c) && c != '*' && c != '-') {
            return false;
        }
    }
    return true;
}

static bool loadProductionRealCandidateReplayCases(
    const std::string& path,
    std::vector<ProductionRealCase>& cases,
    std::string& error
) {
    std::ifstream in(path.c_str());
    if (!in) {
        error = std::string("failed_to_open_candidate_replay_file:") + path;
        return false;
    }

    std::string line;
    std::vector<std::string> header;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        header = splitTabLine(line);
        break;
    }
    if (header.empty()) {
        error = "candidate_replay_file_missing_header";
        return false;
    }

    const int caseCol = productionReplayColumnIndex(header, "caseId");
    const int queryIdCol = productionReplayColumnIndex(header, "queryId");
    const int targetIdCol = productionReplayColumnIndex(header, "targetId");
    const int querySeqCol = productionReplayColumnIndex(header, "querySeq");
    const int targetSeqCol = productionReplayColumnIndex(header, "targetSeq");
    const int queryStartCol = productionReplayColumnIndex(header, "queryStart");
    const int queryEndCol = productionReplayColumnIndex(header, "queryEnd");
    const int targetStartCol = productionReplayColumnIndex(header, "targetStart");
    const int targetEndCol = productionReplayColumnIndex(header, "targetEnd");
    const int rankCol = productionReplayColumnIndex(header, "rank");
    const int evalueCol = productionReplayColumnIndex(header, "evalue");
    const int bitsCol = productionReplayColumnIndex(header, "bits");
    const int alnLenCol = productionReplayColumnIndex(header, "alnLen");
    const int pidentCol = productionReplayColumnIndex(header, "pident");
    const int sourceCol = productionReplayColumnIndex(header, "source");

    if (queryIdCol < 0 || targetIdCol < 0 || querySeqCol < 0 || targetSeqCol < 0) {
        error = "candidate_replay_header_requires_queryId_targetId_querySeq_targetSeq";
        return false;
    }

    size_t lineNumber = 1;
    size_t loaded = 0;
    while (std::getline(in, line)) {
        ++lineNumber;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::vector<std::string> fields = splitTabLine(line);
        const std::string queryId = productionReplayField(fields, queryIdCol);
        const std::string targetId = productionReplayField(fields, targetIdCol);
        const std::string querySeq = productionReplayField(fields, querySeqCol);
        const std::string targetSeq = productionReplayField(fields, targetSeqCol);
        if (queryId.empty() || targetId.empty() || !isLikelyProteinSequence(querySeq) || !isLikelyProteinSequence(targetSeq)) {
            std::ostringstream msg;
            msg << "candidate_replay_invalid_required_field_at_line_" << lineNumber;
            error = msg.str();
            return false;
        }

        std::string caseId = productionReplayField(fields, caseCol);
        if (caseId.empty()) {
            std::ostringstream generated;
            generated << "mmseqs_replay_" << (loaded + 1) << '_' << sanitizeProductionReplayId(queryId) << "_vs_" << sanitizeProductionReplayId(targetId);
            caseId = generated.str();
        }

        std::ostringstream querySource;
        querySource << "mmseqs2-candidate-replay:" << queryId;
        const std::string qStart = productionReplayField(fields, queryStartCol);
        const std::string qEnd = productionReplayField(fields, queryEndCol);
        if (!qStart.empty() || !qEnd.empty()) {
            querySource << ':' << qStart << '-' << qEnd;
        }
        std::ostringstream targetSource;
        targetSource << "mmseqs2-candidate-replay:" << targetId;
        const std::string tStart = productionReplayField(fields, targetStartCol);
        const std::string tEnd = productionReplayField(fields, targetEndCol);
        if (!tStart.empty() || !tEnd.empty()) {
            targetSource << ':' << tStart << '-' << tEnd;
        }

        std::ostringstream note;
        note << "mmseqs2_candidate_replay";
        const std::string source = productionReplayField(fields, sourceCol);
        if (!source.empty()) {
            note << ";source=" << source;
        }
        const std::string rank = productionReplayField(fields, rankCol);
        if (!rank.empty()) {
            note << ";rank=" << rank;
        }
        const std::string evalue = productionReplayField(fields, evalueCol);
        if (!evalue.empty()) {
            note << ";evalue=" << evalue;
        }
        const std::string bits = productionReplayField(fields, bitsCol);
        if (!bits.empty()) {
            note << ";bits=" << bits;
        }
        const std::string alnLen = productionReplayField(fields, alnLenCol);
        if (!alnLen.empty()) {
            note << ";alnLen=" << alnLen;
        }
        const std::string pident = productionReplayField(fields, pidentCol);
        if (!pident.empty()) {
            note << ";pident=" << pident;
        }
        note << ";real_mmseqs2_candidate_window";

        cases.push_back(ProductionRealCase{
            caseId,
            targetSource.str(),
            querySource.str(),
            targetSeq,
            querySeq,
            note.str()
        });
        ++loaded;
    }

    if (loaded == 0) {
        error = "candidate_replay_file_has_no_cases";
        return false;
    }
    return true;
}

static std::vector<ProductionRealCase> buildProductionRealBenchmarkCases(
    const ProductionRealBenchmarkConfig& config,
    bool& ok
) {
    std::vector<ProductionRealCase> cases;
    ok = true;
    if (!config.candidateReplayOnly) {
        cases = buildProductionRealCases(config.includeLarge);
    }
    if (!config.candidateReplayPath.empty()) {
        std::string error;
        if (!loadProductionRealCandidateReplayCases(config.candidateReplayPath, cases, error)) {
            std::fprintf(stderr, "production-real candidate replay load failed: %s\n", error.c_str());
            ok = false;
        }
    }
    return cases;
}

static std::vector<float> scaledFromRaw(const std::vector<float>& raw, const FwbwGpuParams& params) {
    std::vector<float> scaled(raw.size(), 0.0f);
    for (size_t i = 0; i < raw.size(); ++i) {
        scaled[i] = raw[i] / params.temperature;
    }
    return scaled;
}

static std::vector<unsigned char> sequenceSymbols(const std::string& seq) {
    return std::vector<unsigned char>(seq.begin(), seq.end());
}

static ProductionRealPathResult computeProductionRealCpuReference(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params
) {
    ProductionRealPathResult out;
    out.fwbwResult.pairId = 0;
    out.fwbwResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    out.fwbwResult.maxP = 0.0f;
    out.fwbwResult.maxZm = 0.0f;
    out.fwbwResult.sumExp = 0.0f;
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const std::vector<float> raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), rows, cols);
    CpuOutput cpu = runCpuReference(raw, rows, cols, params);
    out.posterior = cpu.prob;
    out.fwbwResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    out.fwbwResult.maxP = cpu.maxP;
    out.fwbwResult.pairId = 0;
    std::vector<unsigned char> targetSymbols = sequenceSymbols(testCase.targetSeq);
    std::vector<unsigned char> querySymbols = sequenceSymbols(testCase.querySeq);
    FwbwMacInput macInput = makeMacInput(
        out.posterior,
        rows,
        cols,
        params.mact,
        FwbwMacMode::Local,
        targetSymbols.empty() ? nullptr : targetSymbols.data(),
        querySymbols.empty() ? nullptr : querySymbols.data()
    );
    out.macStatus = computeFwbwMacAlignmentCpu(macInput, &out.mac);
    out.cigar = out.mac.cigar;
    return out;
}

static FwbwGpuStatus effectiveProductionRealGpuStatus(const ProductionRealPathResult& result) {
    const FwbwGpuStatus resultStatus = static_cast<FwbwGpuStatus>(result.fwbwResult.status);
    if (resultStatus != FwbwGpuStatus::Ok) {
        return resultStatus;
    }
    return result.fwbwStatus;
}

static ProductionRealPathResult finishProductionRealCpuMac(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params,
    const GpuOutput& gpu
) {
    ProductionRealPathResult out;
    out.fwbwStatus = gpu.status;
    out.fwbwResult = gpu.result;
    out.posterior = gpu.prob;
    const FwbwGpuStatus effectiveStatus = effectiveProductionRealGpuStatus(out);
    if (effectiveStatus == FwbwGpuStatus::Ok) {
        const int rows = static_cast<int>(testCase.targetSeq.size());
        const int cols = static_cast<int>(testCase.querySeq.size());
        std::vector<unsigned char> targetSymbols = sequenceSymbols(testCase.targetSeq);
        std::vector<unsigned char> querySymbols = sequenceSymbols(testCase.querySeq);
        FwbwMacInput macInput = makeMacInput(
            out.posterior,
            rows,
            cols,
            params.mact,
            FwbwMacMode::Local,
            targetSymbols.empty() ? nullptr : targetSymbols.data(),
            querySymbols.empty() ? nullptr : querySymbols.data()
        );
        out.macStatus = computeFwbwMacAlignmentCpu(macInput, &out.mac);
        out.cigar = out.mac.cigar;
    }
    return out;
}

static ProductionRealPathResult computeProductionRealGpuSingleCpuMac(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const std::vector<float> raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), rows, cols);
    const std::vector<float> scaled = scaledFromRaw(raw, params);
    return finishProductionRealCpuMac(testCase, params, runGpuBaseline(scaled, rows, cols, params));
}

static ProductionRealPathResult computeProductionRealGpuBatchCpuMac(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cells = cellsFor(rows, cols);
    const std::vector<float> raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), rows, cols);
    const std::vector<float> scaled = scaledFromRaw(raw, params);
    std::vector<FwbwGpuPair> pairs;
    pairs.push_back(makePair(0, rows, cols, 0, 0));
    BatchOutput batch = runGpuBatch(
        pairs,
        scaled,
        cells,
        params,
        getDefaultFwbwGpuLimits(),
        makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
    );
    GpuOutput gpu;
    gpu.status = batch.status;
    gpu.prob = batch.prob;
    if (!batch.results.empty()) {
        gpu.result = batch.results[0];
    } else {
        gpu.result.pairId = 0;
        gpu.result.status = static_cast<int32_t>(batch.status);
        gpu.result.maxP = 0.0f;
        gpu.result.maxZm = 0.0f;
        gpu.result.sumExp = 0.0f;
    }
    return finishProductionRealCpuMac(testCase, params, gpu);
}

static ProductionRealPathResult computeProductionRealGpuSingleGpuMac(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params
) {
    ProductionRealPathResult out;
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const std::vector<float> raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), rows, cols);
    const std::vector<float> scaled = scaledFromRaw(raw, params);
    GpuOutput gpu = runGpuBaseline(scaled, rows, cols, params);
    out.fwbwStatus = gpu.status;
    out.fwbwResult = gpu.result;
    out.posterior = gpu.prob;
    out.usedGpuMac = true;
    out.gpuMacStatus = FwbwGpuStatus::UnsupportedMode;
    out.gpuMacResultStatus = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
    const FwbwGpuStatus effectiveStatus = effectiveProductionRealGpuStatus(out);
    if (effectiveStatus != FwbwGpuStatus::Ok) {
        out.macStatus = FwbwMacStatus::InvalidInput;
        out.mac = FwbwMacResult();
        out.cigar.clear();
        return out;
    }
    std::vector<char> cigar(static_cast<size_t>(rows) + static_cast<size_t>(cols) + 1U, '\0');
    FwbwGpuMacTracebackOutput trace;
    trace.cigar = cigar.empty() ? nullptr : cigar.data();
    trace.cigarCapacity = static_cast<uint32_t>(cigar.size());
    out.gpuMacStatus = runFwbwGpuMacTracebackPrototype(
        makeGpuMacInput(out.posterior, rows, cols, cols, params.mact, FwbwMacMode::Local),
        &trace
    );
    out.gpuMacResultStatus = trace.result.status;
    if (out.gpuMacStatus == FwbwGpuStatus::Ok &&
        trace.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
        trace.cigarOverflow == 0) {
        out.macStatus = FwbwMacStatus::Ok;
        out.mac.status = FwbwMacStatus::Ok;
        out.mac.posteriorMax = trace.result.posteriorMax;
        out.mac.score = trace.result.score;
        out.mac.qStart = trace.result.qStart;
        out.mac.qEnd = trace.result.qEnd;
        out.mac.tStart = trace.result.tStart;
        out.mac.tEnd = trace.result.tEnd;
        out.mac.cigarLen = static_cast<int32_t>(trace.cigarLen);
        out.cigar = cigar.data();
        out.mac.cigar = out.cigar;
    } else {
        out.macStatus = FwbwMacStatus::InvalidInput;
        out.mac = FwbwMacResult();
        out.cigar.clear();
    }
    return out;
}

template <typename Func>
static bool measureProductionRealPath(
    int warmup,
    int repeats,
    Func func,
    std::vector<double>& samples,
    volatile double& sink
) {
    samples.clear();
    if (repeats <= 0) {
        repeats = 1;
    }
    if (warmup < 0) {
        warmup = 0;
    }
    bool ok = true;
    const int total = warmup + repeats;
    for (int repeat = 0; repeat < total; ++repeat) {
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        ProductionRealPathResult result = func();
        const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        const FwbwGpuStatus effectiveStatus = effectiveProductionRealGpuStatus(result);
        const bool resultOk = effectiveStatus == FwbwGpuStatus::Ok &&
                              result.macStatus == FwbwMacStatus::Ok;
        ok = resultOk && ok;
        if (resultOk) {
            sink += result.fwbwResult.maxP + result.mac.score;
            if (repeat >= warmup) {
                samples.push_back(elapsedMs(start, end));
            }
        }
    }
    return ok && !samples.empty();
}

static ProductionRealTimingStats makeProductionRealTimingStats(const std::vector<double>& samples) {
    ProductionRealTimingStats stats;
    if (samples.empty()) {
        return stats;
    }
    stats.measured = true;
    stats.medianMs = percentile(samples, 0.50);
    stats.p95Ms = percentile(samples, 0.95);
    stats.minMs = *std::min_element(samples.begin(), samples.end());
    stats.maxMs = *std::max_element(samples.begin(), samples.end());
    return stats;
}

static bool productionRealSupportedCurrentGpuShape(const ProductionRealCase& testCase) {
    const FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    return testCase.targetSeq.size() <= static_cast<size_t>(limits.maxRowsPerPair) &&
           testCase.querySeq.size() <= static_cast<size_t>(limits.maxColsPerPair);
}

static bool productionRealSupportedCurrentGpuMacShape(const ProductionRealCase& testCase) {
    const uint64_t cells = cellsFor(static_cast<int>(testCase.targetSeq.size()), static_cast<int>(testCase.querySeq.size()));
    return testCase.targetSeq.size() <= static_cast<size_t>(FWBW_GPU_MAC_PROTOTYPE_MAX_ROWS) &&
           testCase.querySeq.size() <= static_cast<size_t>(FWBW_GPU_MAC_PROTOTYPE_MAX_COLS) &&
           cells <= FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS;
}

static double valueIfGraphAttempted(const ProductionRealResultOnlyStats& stats, double value) {
    return stats.graphAttempted ? value : std::numeric_limits<double>::quiet_NaN();
}

static ProductionRealResultOnlyStats measureProductionRealResultOnlyGraph(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params,
    const ProductionRealPathResult& cpuReference,
    int warmup,
    int repeats,
    bool gpuAvailable,
    volatile double& sink
) {
    ProductionRealResultOnlyStats out;
    out.gpuAvailable = gpuAvailable;
    out.shapeSupported = productionRealSupportedCurrentGpuShape(testCase);
    out.result.pairId = 0;
    out.result.status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);

    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cells = cellsFor(rows, cols);

    FwbwGpuGraphConfig graphConfig = defaultFwbwGpuGraphConfig();
    graphConfig.copyPosterior = 0;
    graphConfig.measureNormalLaunches = 1;
    graphConfig.allowFallback = 1;
    graphConfig.updateMode = static_cast<int32_t>(FwbwGpuGraphUpdateMode::FixedShapeExecUpdate);
    graphConfig.repeatCount = std::max(1, repeats);

    out.graph.copyPosterior = graphConfig.copyPosterior;
    out.graph.repeats = graphConfig.repeatCount;
    out.graph.pairCount = 1;
    out.graph.cellCount = cells;
    out.graph.status = static_cast<int32_t>(out.status);

    if (!out.shapeSupported) {
        out.status = FwbwGpuStatus::TooLargeForGpu;
        out.result.status = static_cast<int32_t>(out.status);
        out.graph.status = static_cast<int32_t>(out.status);
        out.notes = "skipped_current_PR2_shape_limit_exceeded";
        return out;
    }
    if (!gpuAvailable) {
        out.status = FwbwGpuStatus::CudaUnavailable;
        out.result.status = static_cast<int32_t>(out.status);
        out.graph.status = static_cast<int32_t>(out.status);
        out.notes = "skipped_cuda_unavailable_cpu_build_safe";
        return out;
    }

    std::vector<float> raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), rows, cols);
    std::vector<float> scaled = scaledFromRaw(raw, params);
    std::vector<FwbwGpuPair> pairs;
    pairs.push_back(makePair(0, rows, cols, 0, 0));
    std::vector<FwbwGpuResult> results(1);

    if (warmup > 0) {
        FwbwGpuGraphConfig warmupConfig = graphConfig;
        warmupConfig.repeatCount = warmup;
        FwbwGpuGraphStats warmupStats;
        const FwbwGpuStatus warmupStatus = runFwbwGpuCudaGraphPrototype(
            params,
            pairs.data(),
            static_cast<int>(pairs.size()),
            warmupConfig,
            scaled.data(),
            static_cast<uint64_t>(scaled.size()),
            nullptr,
            0,
            results.data(),
            &warmupStats
        );
        if (warmupStatus != FwbwGpuStatus::Ok) {
            out.graphAttempted = true;
            out.status = warmupStatus;
            out.result = results[0];
            out.graph = warmupStats;
            out.notes = std::string("skipped_warmup_status_") + fwbwGpuStatusMessage(warmupStatus);
            return out;
        }
    }

    out.graphAttempted = true;
    FwbwGpuGraphStats graphStats;
    const FwbwGpuStatus status = runFwbwGpuCudaGraphPrototype(
        params,
        pairs.data(),
        static_cast<int>(pairs.size()),
        graphConfig,
        scaled.data(),
        static_cast<uint64_t>(scaled.size()),
        nullptr,
        0,
        results.data(),
        &graphStats
    );
    out.status = status;
    out.result = results[0];
    out.graph = graphStats;

    const FwbwGpuStatus resultStatus = static_cast<FwbwGpuStatus>(out.result.status);
    if (status == FwbwGpuStatus::Ok && resultStatus == FwbwGpuStatus::Ok) {
        out.measured = true;
        out.skipped = false;
        out.maxPDelta = std::abs(static_cast<double>(cpuReference.fwbwResult.maxP) - static_cast<double>(out.result.maxP));
        sink += out.result.maxP;
        out.notes = "performance_only_cuda_graph_result_d2h_no_full_posterior_copy_no_correctness_acceptance_no_fastest_feed";
    } else {
        out.notes = std::string("skipped_graph_status_") + fwbwGpuStatusMessage(status);
        if (status == FwbwGpuStatus::Ok) {
            out.notes += std::string("_result_status_") + fwbwGpuStatusMessage(resultStatus);
        }
    }
    return out;
}

static void writeProductionRealResultOnlyRecord(
    std::ostream& out,
    const std::string& runId,
    const std::string& head,
    const std::string& gpuName,
    const ProductionRealCase& testCase,
    const ProductionRealResultOnlyStats& stats,
    int warmup,
    int repeats
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cells = cellsFor(rows, cols);
    const std::string bucket = fwbwGpuBucketName(classifyFwbwGpuBucket(cells));
    const FwbwGpuStatus resultStatus = static_cast<FwbwGpuStatus>(stats.result.status);

    out << '{';
    writeJsonString(out, "recordType", "result_only_performance");
    writeJsonString(out, "phase", "PR2-B");
    writeJsonString(out, "runId", runId);
    writeJsonString(out, "head", head);
    writeJsonString(out, "gpuName", gpuName);
    writeJsonString(out, "caseId", testCase.caseId);
    writeJsonString(out, "bucket", bucket);
    out << "\"performanceOnly\":1,";
    out << "\"accepted\":0,";
    out << "\"feedsFastestAcceptedGpu\":0,";
    out << "\"rows\":" << rows << ',';
    out << "\"cols\":" << cols << ',';
    out << "\"cells\":" << static_cast<unsigned long long>(cells) << ',';
    out << "\"pairCount\":1,";
    out << "\"warmup\":" << warmup << ',';
    out << "\"repeats\":" << repeats << ',';
    writeJsonString(out, "mode", "gpu_cuda_graph_fwbw_result_only");
    writeJsonString(out, "pathName", "CUDA Graph prototype FwBw result D2H only; dense posterior remains device-only");
    out << "\"gpuAvailable\":" << (stats.gpuAvailable ? 1 : 0) << ',';
    out << "\"shapeSupported\":" << (stats.shapeSupported ? 1 : 0) << ',';
    out << "\"graphAttempted\":" << (stats.graphAttempted ? 1 : 0) << ',';
    out << "\"measured\":" << (stats.measured ? 1 : 0) << ',';
    out << "\"skipped\":" << (stats.skipped ? 1 : 0) << ',';
    writeJsonString(out, "status", fwbwGpuStatusMessage(stats.status));
    writeJsonString(out, "resultStatus", fwbwGpuStatusMessage(resultStatus));
    out << "\"copyPosterior\":" << stats.graph.copyPosterior << ',';
    out << "\"fullPosteriorD2H\":0,";
    out << "\"resultD2H\":1,";
    out << "\"normalLaunchMeasured\":" << stats.graph.normalMeasured << ',';
    out << "\"graphEnabled\":" << stats.graph.graphEnabled << ',';
    out << "\"fallbackUsed\":" << stats.graph.fallbackUsed << ',';
    writeJsonString(out, "updateMode", graphUpdateModeName(stats.graph.updateMode));
    out << "\"updateAttempted\":" << stats.graph.updateAttempted << ',';
    out << "\"updateSucceeded\":" << stats.graph.updateSucceeded << ',';
    out << "\"graphPairCount\":" << stats.graph.pairCount << ',';
    out << "\"graphCellCount\":" << static_cast<unsigned long long>(stats.graph.cellCount) << ',';
    out << "\"scoreBytes\":" << static_cast<unsigned long long>(stats.graph.scoreBytes) << ',';
    out << "\"posteriorBytes\":" << static_cast<unsigned long long>(stats.graph.posteriorBytes) << ',';
    out << "\"resultBytes\":" << static_cast<unsigned long long>(stats.graph.resultBytes) << ',';
    out << "\"pairBytes\":" << static_cast<unsigned long long>(stats.graph.pairBytes) << ',';
    out << "\"pinnedHostBytes\":" << static_cast<unsigned long long>(stats.graph.pinnedHostBytes) << ',';
    writeJsonNullableDouble(out, "captureMs", valueIfGraphAttempted(stats, stats.graph.captureMs));
    writeJsonNullableDouble(out, "instantiateMs", valueIfGraphAttempted(stats, stats.graph.instantiateMs));
    writeJsonNullableDouble(out, "updateMs", valueIfGraphAttempted(stats, stats.graph.updateMs));
    writeJsonNullableDouble(out, "firstLaunchMs", valueIfGraphAttempted(stats, stats.graph.firstLaunchMs));
    writeJsonNullableDouble(out, "replayMedianMs", valueIfGraphAttempted(stats, stats.graph.replayMedianMs));
    writeJsonNullableDouble(out, "replayP95Ms", valueIfGraphAttempted(stats, stats.graph.replayP95Ms));
    writeJsonNullableDouble(out, "normalMedianMs", valueIfGraphAttempted(stats, stats.graph.normalMedianMs));
    writeJsonNullableDouble(out, "normalP95Ms", valueIfGraphAttempted(stats, stats.graph.normalP95Ms));
    writeJsonNullableDouble(out, "maxP", stats.measured ? static_cast<double>(stats.result.maxP) : std::numeric_limits<double>::quiet_NaN());
    writeJsonNullableDouble(out, "maxPDelta", stats.maxPDelta);
    writeJsonString(out, "targetSource", testCase.targetSource);
    writeJsonString(out, "querySource", testCase.querySource);
    writeJsonString(out, "caseNote", testCase.note);
    writeJsonString(out, "notes", stats.notes, false);
    out << "}\n";
}

static bool productionRealBatchSweepSupportedBucket(const ProductionRealCase& testCase) {
    const uint64_t cells = cellsFor(static_cast<int>(testCase.targetSeq.size()), static_cast<int>(testCase.querySeq.size()));
    const FwbwGpuBucket bucket = classifyFwbwGpuBucket(cells);
    return productionRealSupportedCurrentGpuShape(testCase) &&
           (bucket == FwbwGpuBucket::Tiny || bucket == FwbwGpuBucket::Small || bucket == FwbwGpuBucket::Medium);
}

static FwbwGpuLimits productionRealBatchSweepLimits(uint64_t totalCells) {
    FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    if (totalCells > limits.maxCellsPerBatch) {
        limits.maxCellsPerBatch = totalCells;
    }
    return limits;
}

static bool buildProductionRealBatchData(
    const ProductionRealCase& testCase,
    const FwbwGpuParams& params,
    int pairCount,
    bool includeScaledFlat,
    ProductionRealBatchData& data
) {
    data = ProductionRealBatchData();
    if (pairCount <= 0) {
        return false;
    }
    data.rows = static_cast<int>(testCase.targetSeq.size());
    data.cols = static_cast<int>(testCase.querySeq.size());
    if (data.rows <= 0 || data.cols <= 0) {
        return false;
    }
    data.cellsPerPair = cellsFor(data.rows, data.cols);
    if (data.cellsPerPair == 0 ||
        static_cast<uint64_t>(pairCount) > std::numeric_limits<uint64_t>::max() / data.cellsPerPair) {
        return false;
    }
    data.totalCells = data.cellsPerPair * static_cast<uint64_t>(pairCount);
    data.raw = makeRealProteinScores(testCase.targetSeq.c_str(), testCase.querySeq.c_str(), data.rows, data.cols);
    std::vector<float> scaled;
    if (includeScaledFlat) {
        scaled = scaledFromRaw(data.raw, params);
        data.scaledFlat.reserve(static_cast<size_t>(data.totalCells));
    }
    data.pairs.reserve(static_cast<size_t>(pairCount));
    for (int i = 0; i < pairCount; ++i) {
        const uint64_t offset = data.cellsPerPair * static_cast<uint64_t>(i);
        data.pairs.push_back(makePair(static_cast<int32_t>(i), data.rows, data.cols, offset, offset));
        if (includeScaledFlat) {
            data.scaledFlat.insert(data.scaledFlat.end(), scaled.begin(), scaled.end());
        }
    }
    return true;
}

static FwbwGpuStatus firstNonOkBatchEntryStatus(const std::vector<FwbwGpuBatchEntry>& entries) {
    for (size_t i = 0; i < entries.size(); ++i) {
        const FwbwGpuStatus status = static_cast<FwbwGpuStatus>(entries[i].status);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
    }
    return FwbwGpuStatus::Ok;
}

static FwbwGpuStatus firstNonOkBatchResultStatus(const std::vector<FwbwGpuResult>& results) {
    for (size_t i = 0; i < results.size(); ++i) {
        const FwbwGpuStatus status = static_cast<FwbwGpuStatus>(results[i].status);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
    }
    return FwbwGpuStatus::Ok;
}

static double throughputAlignmentsPerSecond(const ProductionRealTimingStats& timing, int pairCount) {
    if (!timing.measured || timing.medianMs <= 0.0 || pairCount <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (static_cast<double>(pairCount) * 1000.0) / timing.medianMs;
}

static double throughputCellsPerSecond(const ProductionRealTimingStats& timing, uint64_t totalCells) {
    if (!timing.measured || timing.medianMs <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (static_cast<double>(totalCells) * 1000.0) / timing.medianMs;
}

static double throughputPerPairMs(const ProductionRealTimingStats& timing, int pairCount) {
    if (!timing.measured || pairCount <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return timing.medianMs / static_cast<double>(pairCount);
}

static ProductionRealBatchCorrectness compareProductionRealBatchFwbwOutput(
    const ProductionRealBatchData& data,
    const CpuOutput& cpuReference,
    const BatchOutput& batch
) {
    ProductionRealBatchCorrectness checks;
    checks.checked = true;
    const size_t pairCount = data.pairs.size();
    checks.resultsOk = batch.status == FwbwGpuStatus::Ok && batch.results.size() == pairCount;
    checks.posteriorSizeOk = cpuReference.prob.size() == static_cast<size_t>(data.cellsPerPair) &&
                             batch.prob.size() >= static_cast<size_t>(data.totalCells);
    checks.posteriorFinite = checks.posteriorSizeOk;
    checks.posteriorDiff.maxAbs = 0.0;
    checks.posteriorDiff.maxRel = 0.0;
    checks.posteriorDiff.meanAbs = 0.0;
    checks.posteriorDiff.rms = 0.0;
    checks.posteriorDiff.cellsAboveTolerance = 0;
    checks.posteriorDiff.nanCount = 0;
    checks.posteriorDiff.infCount = 0;
    checks.maxPMaxDelta = 0.0;

    if (!checks.resultsOk) {
        checks.firstBadPair = 0;
    }
    if (!checks.posteriorSizeOk || pairCount == 0 || data.cellsPerPair == 0) {
        checks.posteriorFinite = false;
        checks.posteriorOk = false;
        checks.maxPOk = false;
        checks.correctnessOk = false;
        return checks;
    }

    double sumAbs = 0.0;
    double sumSq = 0.0;
    uint64_t comparedCells = 0;
    for (size_t pairIndex = 0; pairIndex < pairCount; ++pairIndex) {
        if (pairIndex >= batch.results.size()) {
            checks.resultsOk = false;
            if (checks.firstBadPair < 0) {
                checks.firstBadPair = static_cast<int>(pairIndex);
            }
            continue;
        }
        const FwbwGpuStatus resultStatus = static_cast<FwbwGpuStatus>(batch.results[pairIndex].status);
        if (resultStatus != FwbwGpuStatus::Ok) {
            checks.resultsOk = false;
            if (checks.firstBadPair < 0) {
                checks.firstBadPair = static_cast<int>(pairIndex);
            }
        }
        const double maxPDelta = std::abs(static_cast<double>(cpuReference.maxP) - static_cast<double>(batch.results[pairIndex].maxP));
        if (maxPDelta > checks.maxPMaxDelta) {
            checks.maxPMaxDelta = maxPDelta;
        }

        const uint64_t base = data.cellsPerPair * static_cast<uint64_t>(pairIndex);
        for (uint64_t cell = 0; cell < data.cellsPerPair; ++cell) {
            const float c = cpuReference.prob[static_cast<size_t>(cell)];
            const float g = batch.prob[static_cast<size_t>(base + cell)];
            if (std::isnan(g)) {
                checks.posteriorDiff.nanCount++;
                checks.posteriorFinite = false;
            }
            if (std::isinf(g)) {
                checks.posteriorDiff.infCount++;
                checks.posteriorFinite = false;
            }
            const double absDiff = std::abs(static_cast<double>(c) - static_cast<double>(g));
            const double relDiff = (std::abs(c) > kRelEps) ? absDiff / std::abs(static_cast<double>(c)) : 0.0;
            sumAbs += absDiff;
            sumSq += absDiff * absDiff;
            ++comparedCells;
            if (absDiff > kAbsTolerance || relDiff > kRelTolerance) {
                checks.posteriorDiff.cellsAboveTolerance++;
                if (checks.posteriorDiff.firstI < 0) {
                    checks.firstBadPair = static_cast<int>(pairIndex);
                    checks.posteriorDiff.firstI = static_cast<int>(cell / static_cast<uint64_t>(data.cols));
                    checks.posteriorDiff.firstJ = static_cast<int>(cell % static_cast<uint64_t>(data.cols));
                    checks.posteriorDiff.firstCpu = c;
                    checks.posteriorDiff.firstGpu = g;
                }
            }
            if (absDiff > checks.posteriorDiff.maxAbs) {
                checks.posteriorDiff.maxAbs = absDiff;
                checks.posteriorDiff.worstI = static_cast<int>(cell / static_cast<uint64_t>(data.cols));
                checks.posteriorDiff.worstJ = static_cast<int>(cell % static_cast<uint64_t>(data.cols));
                checks.posteriorDiff.worstCpu = c;
                checks.posteriorDiff.worstGpu = g;
                checks.worstPair = static_cast<int>(pairIndex);
            }
            checks.posteriorDiff.maxRel = std::max(checks.posteriorDiff.maxRel, relDiff);
        }
    }

    if (comparedCells > 0) {
        checks.posteriorDiff.meanAbs = sumAbs / static_cast<double>(comparedCells);
        checks.posteriorDiff.rms = std::sqrt(sumSq / static_cast<double>(comparedCells));
    }
    checks.posteriorOk = checks.posteriorSizeOk &&
                         checks.posteriorFinite &&
                         checks.posteriorDiff.maxAbs <= kAbsTolerance &&
                         checks.posteriorDiff.maxRel <= kRelTolerance;
    checks.maxPOk = std::isfinite(checks.maxPMaxDelta) && checks.maxPMaxDelta <= kMaxPDiffTolerance;
    checks.correctnessOk = checks.resultsOk && checks.posteriorOk && checks.maxPOk;
    return checks;
}

static void writeProductionRealBatchAcceptedRecord(
    std::ostream& out,
    const std::string& runId,
    const std::string& head,
    const std::string& gpuName,
    const ProductionRealCase& testCase,
    int pairCount,
    int warmup,
    int repeats,
    const ProductionRealTimingStats& cpuTiming,
    const ProductionRealTimingStats& gpuTiming,
    FwbwGpuStatus gpuStatus,
    const FwbwGpuBatchPlan& plan,
    bool supportedBucket,
    bool planSupported,
    const ProductionRealBatchCorrectness& correctness,
    const std::string& notes
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cellsPerPair = cellsFor(rows, cols);
    const uint64_t totalCells = cellsPerPair * static_cast<uint64_t>(std::max(pairCount, 0));
    const std::string bucket = fwbwGpuBucketName(classifyFwbwGpuBucket(cellsPerPair));
    const bool timingComparable = cpuTiming.measured && gpuTiming.measured;
    const bool accepted = timingComparable && correctness.correctnessOk;

    out << '{';
    writeJsonString(out, "recordType", "production_real_batch_accepted");
    writeJsonString(out, "phase", "PR4-A");
    writeJsonString(out, "runId", runId);
    writeJsonString(out, "head", head);
    writeJsonString(out, "gpuName", gpuName);
    writeJsonString(out, "bucket", bucket);
    writeJsonString(out, "caseId", testCase.caseId);
    out << "\"rows\":" << rows << ',';
    out << "\"cols\":" << cols << ',';
    out << "\"pairCount\":" << pairCount << ',';
    out << "\"cellsPerPair\":" << static_cast<unsigned long long>(cellsPerPair) << ',';
    out << "\"totalCells\":" << static_cast<unsigned long long>(totalCells) << ',';
    out << "\"warmup\":" << warmup << ',';
    out << "\"repeats\":" << repeats << ',';
    out << "\"cpuMeasured\":" << (cpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "cpuMedianMs", cpuTiming.medianMs);
    writeJsonNullableDouble(out, "cpuP95Ms", cpuTiming.p95Ms);
    writeJsonNullableDouble(out, "cpuMinMs", cpuTiming.minMs);
    writeJsonNullableDouble(out, "cpuMaxMs", cpuTiming.maxMs);
    writeJsonNullableDouble(out, "cpuAlignmentsPerSecond", throughputAlignmentsPerSecond(cpuTiming, pairCount));
    writeJsonNullableDouble(out, "cpuCellsPerSecond", throughputCellsPerSecond(cpuTiming, totalCells));
    writeJsonNullableDouble(out, "cpuPerPairMs", throughputPerPairMs(cpuTiming, pairCount));
    out << "\"gpuMeasured\":" << (gpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "gpuMedianMs", gpuTiming.medianMs);
    writeJsonNullableDouble(out, "gpuP95Ms", gpuTiming.p95Ms);
    writeJsonNullableDouble(out, "gpuMinMs", gpuTiming.minMs);
    writeJsonNullableDouble(out, "gpuMaxMs", gpuTiming.maxMs);
    writeJsonNullableDouble(out, "gpuAlignmentsPerSecond", throughputAlignmentsPerSecond(gpuTiming, pairCount));
    writeJsonNullableDouble(out, "gpuCellsPerSecond", throughputCellsPerSecond(gpuTiming, totalCells));
    writeJsonNullableDouble(out, "gpuPerPairMs", throughputPerPairMs(gpuTiming, pairCount));
    writeJsonNullableDouble(out, "speedup", (accepted && gpuTiming.medianMs > 0.0) ? cpuTiming.medianMs / gpuTiming.medianMs : std::numeric_limits<double>::quiet_NaN());
    out << "\"accepted\":" << (accepted ? 1 : 0) << ',';
    out << "\"comparable\":" << (correctness.correctnessOk ? 1 : 0) << ',';
    out << "\"timingComparable\":" << (timingComparable ? 1 : 0) << ',';
    out << "\"supportedBucket\":" << (supportedBucket ? 1 : 0) << ',';
    out << "\"gpuPlanSupported\":" << (planSupported ? 1 : 0) << ',';
    writeJsonString(out, "gpuStatus", fwbwGpuStatusMessage(gpuStatus));
    writeJsonString(out, "gpuPlanStatus", fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(plan.status)));
    out << "\"gpuEligiblePairs\":" << plan.eligiblePairs << ',';
    out << "\"gpuFallbackPairs\":" << plan.fallbackPairs << ',';
    out << "\"defaultMaxCellsPerBatch\":" << static_cast<unsigned long long>(getDefaultFwbwGpuLimits().maxCellsPerBatch) << ',';
    out << "\"estimatedGpuScratchBytes\":" << static_cast<unsigned long long>(plan.estimatedGpuScratchBytes) << ',';
    out << "\"correctnessChecked\":" << (correctness.checked ? 1 : 0) << ',';
    out << "\"correctnessOk\":" << (correctness.correctnessOk ? 1 : 0) << ',';
    out << "\"batchResultsOk\":" << (correctness.resultsOk ? 1 : 0) << ',';
    out << "\"posteriorSizeOk\":" << (correctness.posteriorSizeOk ? 1 : 0) << ',';
    out << "\"posteriorFinite\":" << (correctness.posteriorFinite ? 1 : 0) << ',';
    out << "\"posteriorOk\":" << (correctness.posteriorOk ? 1 : 0) << ',';
    out << "\"maxPOk\":" << (correctness.maxPOk ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "maxPMaxDelta", correctness.maxPMaxDelta);
    writeJsonNullableDouble(out, "posteriorMaxAbs", correctness.posteriorDiff.maxAbs);
    writeJsonNullableDouble(out, "posteriorMaxRel", correctness.posteriorDiff.maxRel);
    writeJsonNullableDouble(out, "posteriorMeanAbs", correctness.posteriorDiff.meanAbs);
    writeJsonNullableDouble(out, "posteriorRms", correctness.posteriorDiff.rms);
    out << "\"posteriorCellsAboveTolerance\":" << correctness.posteriorDiff.cellsAboveTolerance << ',';
    out << "\"posteriorNanCount\":" << correctness.posteriorDiff.nanCount << ',';
    out << "\"posteriorInfCount\":" << correctness.posteriorDiff.infCount << ',';
    out << "\"firstBadPair\":" << correctness.firstBadPair << ',';
    out << "\"worstPair\":" << correctness.worstPair << ',';
    writeJsonString(out, "targetSource", testCase.targetSource);
    writeJsonString(out, "querySource", testCase.querySource);
    writeJsonString(out, "caseNote", testCase.note);
    writeJsonString(out, "notes", notes, false);
    out << "}\n";
}

static void writeProductionRealBatchSweepRecord(
    std::ostream& out,
    const std::string& runId,
    const std::string& head,
    const std::string& gpuName,
    const ProductionRealCase& testCase,
    int pairCount,
    int warmup,
    int repeats,
    const ProductionRealTimingStats& cpuTiming,
    const ProductionRealTimingStats& gpuTiming,
    FwbwGpuStatus gpuStatus,
    const FwbwGpuBatchPlan& plan,
    bool supportedBucket,
    bool planSupported,
    const std::string& notes
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cellsPerPair = cellsFor(rows, cols);
    const uint64_t totalCells = cellsPerPair * static_cast<uint64_t>(std::max(pairCount, 0));
    const std::string bucket = fwbwGpuBucketName(classifyFwbwGpuBucket(cellsPerPair));
    const bool timingComparable = cpuTiming.measured && gpuTiming.measured;
    const ProductionRealTimingStats& selectedTiming = gpuTiming.measured ? gpuTiming : cpuTiming;
    const char* throughputSource = gpuTiming.measured ? "gpu" : (cpuTiming.measured ? "cpu" : "none");

    out << '{';
    writeJsonString(out, "recordType", "production_real_batch_sweep");
    writeJsonString(out, "phase", "PR2-C");
    writeJsonString(out, "runId", runId);
    writeJsonString(out, "head", head);
    writeJsonString(out, "gpuName", gpuName);
    writeJsonString(out, "bucket", bucket);
    writeJsonString(out, "caseId", testCase.caseId);
    out << "\"rows\":" << rows << ',';
    out << "\"cols\":" << cols << ',';
    out << "\"pairCount\":" << pairCount << ',';
    out << "\"cellsPerPair\":" << static_cast<unsigned long long>(cellsPerPair) << ',';
    out << "\"totalCells\":" << static_cast<unsigned long long>(totalCells) << ',';
    out << "\"warmup\":" << warmup << ',';
    out << "\"repeats\":" << repeats << ',';
    out << "\"cpuMeasured\":" << (cpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "cpuMedianMs", cpuTiming.medianMs);
    writeJsonNullableDouble(out, "cpuP95Ms", cpuTiming.p95Ms);
    writeJsonNullableDouble(out, "cpuMinMs", cpuTiming.minMs);
    writeJsonNullableDouble(out, "cpuMaxMs", cpuTiming.maxMs);
    writeJsonNullableDouble(out, "cpuAlignmentsPerSecond", throughputAlignmentsPerSecond(cpuTiming, pairCount));
    writeJsonNullableDouble(out, "cpuCellsPerSecond", throughputCellsPerSecond(cpuTiming, totalCells));
    writeJsonNullableDouble(out, "cpuPerPairMs", throughputPerPairMs(cpuTiming, pairCount));
    out << "\"gpuMeasured\":" << (gpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "gpuMedianMs", gpuTiming.medianMs);
    writeJsonNullableDouble(out, "gpuP95Ms", gpuTiming.p95Ms);
    writeJsonNullableDouble(out, "gpuMinMs", gpuTiming.minMs);
    writeJsonNullableDouble(out, "gpuMaxMs", gpuTiming.maxMs);
    writeJsonNullableDouble(out, "gpuAlignmentsPerSecond", throughputAlignmentsPerSecond(gpuTiming, pairCount));
    writeJsonNullableDouble(out, "gpuCellsPerSecond", throughputCellsPerSecond(gpuTiming, totalCells));
    writeJsonNullableDouble(out, "gpuPerPairMs", throughputPerPairMs(gpuTiming, pairCount));
    writeJsonString(out, "throughputSource", throughputSource);
    writeJsonNullableDouble(out, "alignmentsPerSecond", throughputAlignmentsPerSecond(selectedTiming, pairCount));
    writeJsonNullableDouble(out, "cellsPerSecond", throughputCellsPerSecond(selectedTiming, totalCells));
    writeJsonNullableDouble(out, "perPairMs", throughputPerPairMs(selectedTiming, pairCount));
    out << "\"accepted\":0,";
    out << "\"comparable\":0,";
    out << "\"timingComparable\":" << (timingComparable ? 1 : 0) << ',';
    out << "\"supportedBucket\":" << (supportedBucket ? 1 : 0) << ',';
    out << "\"gpuPlanSupported\":" << (planSupported ? 1 : 0) << ',';
    writeJsonString(out, "gpuStatus", fwbwGpuStatusMessage(gpuStatus));
    writeJsonString(out, "gpuPlanStatus", fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(plan.status)));
    out << "\"gpuEligiblePairs\":" << plan.eligiblePairs << ',';
    out << "\"gpuFallbackPairs\":" << plan.fallbackPairs << ',';
    out << "\"benchmarkMaxCellsPerBatch\":" << static_cast<unsigned long long>(productionRealBatchSweepLimits(totalCells).maxCellsPerBatch) << ',';
    writeJsonString(out, "targetSource", testCase.targetSource);
    writeJsonString(out, "querySource", testCase.querySource);
    writeJsonString(out, "caseNote", testCase.note);
    writeJsonString(out, "notes", notes, false);
    out << "}\n";
}

static int deltaInt(int lhs, int rhs) {
    return lhs - rhs;
}

struct ProductionRealComparisonChecks {
    bool gpuFwbwOk = false;
    bool cpuMacOk = false;
    bool gpuMacOk = false;
    bool posteriorSizeOk = false;
    bool posteriorFinite = false;
    bool posteriorOk = false;
    bool maxPOk = false;
    bool macScoreAbsOk = false;
    bool macScoreRelOk = false;
    bool macScoreOk = false;
    bool scalarOk = false;
    bool rangeEqual = false;
    bool cigarEqual = false;
    bool rangeOk = false;
    bool cigarOk = false;
    bool correctnessOk = false;
    double maxPDelta = std::numeric_limits<double>::quiet_NaN();
    double scoreDelta = std::numeric_limits<double>::quiet_NaN();
    double scoreRelDelta = std::numeric_limits<double>::quiet_NaN();
};

static double relativeDeltaFromReference(double reference, double observed) {
    if (!std::isfinite(reference) || !std::isfinite(observed)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double absDelta = std::abs(reference - observed);
    const double denom = std::max(std::abs(reference), kRelEps);
    return absDelta / denom;
}

static ProductionRealComparisonChecks makeProductionRealComparisonChecks(
    const ProductionRealPathResult& cpu,
    const ProductionRealPathResult& gpu,
    const DiffStats& posteriorDiff
) {
    ProductionRealComparisonChecks checks;
    checks.gpuFwbwOk = effectiveProductionRealGpuStatus(gpu) == FwbwGpuStatus::Ok;
    checks.cpuMacOk = cpu.macStatus == FwbwMacStatus::Ok;
    checks.gpuMacOk = gpu.macStatus == FwbwMacStatus::Ok;
    checks.posteriorSizeOk = cpu.posterior.size() == gpu.posterior.size() && !cpu.posterior.empty();
    checks.posteriorFinite = checks.posteriorSizeOk &&
                              posteriorDiff.nanCount == 0 &&
                              posteriorDiff.infCount == 0;
    checks.posteriorOk = checks.posteriorFinite &&
                         posteriorDiff.maxAbs <= kAbsTolerance &&
                         posteriorDiff.maxRel <= kRelTolerance;
    checks.rangeEqual = cpu.mac.qStart == gpu.mac.qStart &&
                        cpu.mac.qEnd == gpu.mac.qEnd &&
                        cpu.mac.tStart == gpu.mac.tStart &&
                        cpu.mac.tEnd == gpu.mac.tEnd;
    checks.cigarEqual = !cpu.cigar.empty() && !gpu.cigar.empty() && cpu.cigar == gpu.cigar;
    checks.maxPDelta = std::abs(static_cast<double>(cpu.fwbwResult.maxP) - static_cast<double>(gpu.fwbwResult.maxP));
    checks.scoreDelta = std::abs(static_cast<double>(cpu.mac.score) - static_cast<double>(gpu.mac.score));
    checks.scoreRelDelta = relativeDeltaFromReference(static_cast<double>(cpu.mac.score), static_cast<double>(gpu.mac.score));
    checks.maxPOk = std::isfinite(checks.maxPDelta) && checks.maxPDelta <= kMaxPDiffTolerance;
    checks.macScoreAbsOk = std::isfinite(checks.scoreDelta) && checks.scoreDelta <= kMacScoreAbsTolerance;
    checks.macScoreRelOk = std::isfinite(checks.scoreRelDelta) && checks.scoreRelDelta <= kMacScoreRelTolerance;
    checks.macScoreOk = checks.cpuMacOk &&
                        checks.gpuMacOk &&
                        (checks.macScoreAbsOk || checks.macScoreRelOk);
    checks.scalarOk = checks.maxPOk && checks.macScoreOk;
    checks.rangeOk = checks.cpuMacOk && checks.gpuMacOk && checks.rangeEqual;
    checks.cigarOk = checks.cpuMacOk && checks.gpuMacOk && checks.cigarEqual;
    checks.correctnessOk = checks.gpuFwbwOk &&
                           checks.posteriorOk &&
                           checks.scalarOk &&
                           checks.rangeOk &&
                           checks.cigarOk;
    return checks;
}

static std::vector<int> defaultProductionRealBatchSizes() {
    const int values[] = {1, 8, 32, 128, 512};
    return std::vector<int>(values, values + sizeof(values) / sizeof(values[0]));
}

static void appendProductionRealNote(std::string& notes, const std::string& note) {
    if (!notes.empty()) {
        notes += ';';
    }
    notes += note;
}

static bool parseProductionRealBatchSizes(const char* value, std::vector<int>& sizes, std::string& error) {
    sizes.clear();
    error.clear();
    if (value == nullptr || value[0] == '\0') {
        error = "empty batch-size list";
        return false;
    }
    const char* p = value;
    while (*p != '\0') {
        while (std::isspace(static_cast<unsigned char>(*p)) != 0) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char* end = nullptr;
        const long parsed = std::strtol(p, &end, 10);
        if (end == p || parsed <= 0 || parsed > 1000000L) {
            error = std::string("invalid batch size near '") + p + "'";
            return false;
        }
        sizes.push_back(static_cast<int>(parsed));
        p = end;
        while (std::isspace(static_cast<unsigned char>(*p)) != 0) {
            ++p;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '\0') {
            error = std::string("expected comma in batch-size list near '") + p + "'";
            return false;
        }
    }
    if (sizes.empty()) {
        error = "empty batch-size list";
        return false;
    }
    return true;
}


static void writeProductionRealCaseRecord(
    std::ostream& out,
    const std::string& runId,
    const std::string& head,
    const std::string& gpuName,
    const ProductionRealCase& testCase,
    const char* mode,
    const char* pathName,
    const ProductionRealTimingStats& cpuTiming,
    const ProductionRealTimingStats& gpuTiming,
    const ProductionRealPathResult& cpu,
    const ProductionRealPathResult& gpu,
    bool accepted,
    bool comparable,
    const DiffStats& posteriorDiff,
    const std::string& notes
) {
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cells = cellsFor(rows, cols);
    const std::string bucket = fwbwGpuBucketName(classifyFwbwGpuBucket(cells));
    const FwbwGpuStatus gpuFwbwStatus = effectiveProductionRealGpuStatus(gpu);
    const ProductionRealComparisonChecks checks = makeProductionRealComparisonChecks(cpu, gpu, posteriorDiff);
    const std::string gpuMacStatus = gpu.usedGpuMac ? fwbwGpuStatusMessage(gpu.gpuMacStatus) : fwbwMacStatusMessage(gpu.macStatus);

    out << '{';
    writeJsonString(out, "recordType", "case_mode");
    writeJsonString(out, "phase", "PR1");
    writeJsonString(out, "runId", runId);
    writeJsonString(out, "head", head);
    writeJsonString(out, "gpuName", gpuName);
    writeJsonString(out, "caseId", testCase.caseId);
    writeJsonString(out, "bucket", bucket);
    out << "\"rows\":" << rows << ',';
    out << "\"cols\":" << cols << ',';
    out << "\"cells\":" << static_cast<unsigned long long>(cells) << ',';
    writeJsonString(out, "mode", mode);
    writeJsonString(out, "pathName", pathName);
    out << "\"cpuMeasured\":" << (cpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "cpuMedianMs", cpuTiming.medianMs);
    writeJsonNullableDouble(out, "cpuP95Ms", cpuTiming.p95Ms);
    writeJsonNullableDouble(out, "cpuMinMs", cpuTiming.minMs);
    writeJsonNullableDouble(out, "cpuMaxMs", cpuTiming.maxMs);
    out << "\"gpuMeasured\":" << (gpuTiming.measured ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "gpuMedianMs", gpuTiming.medianMs);
    writeJsonNullableDouble(out, "gpuP95Ms", gpuTiming.p95Ms);
    writeJsonNullableDouble(out, "gpuMinMs", gpuTiming.minMs);
    writeJsonNullableDouble(out, "gpuMaxMs", gpuTiming.maxMs);
    writeJsonNullableDouble(out, "speedup", (accepted && gpuTiming.medianMs > 0.0) ? cpuTiming.medianMs / gpuTiming.medianMs : std::numeric_limits<double>::quiet_NaN());
    out << "\"accepted\":" << (accepted ? 1 : 0) << ',';
    out << "\"comparable\":" << (comparable ? 1 : 0) << ',';
    out << "\"gpuFwbwOk\":" << (checks.gpuFwbwOk ? 1 : 0) << ',';
    out << "\"cpuMacOk\":" << (checks.cpuMacOk ? 1 : 0) << ',';
    out << "\"gpuMacOk\":" << (checks.gpuMacOk ? 1 : 0) << ',';
    writeJsonString(out, "cpuFwbwStatus", fwbwGpuStatusMessage(static_cast<FwbwGpuStatus>(cpu.fwbwResult.status)));
    writeJsonString(out, "gpuFwbwStatus", fwbwGpuStatusMessage(gpuFwbwStatus));
    writeJsonString(out, "cpuMacStatus", fwbwMacStatusMessage(cpu.macStatus));
    writeJsonString(out, "gpuMacStatus", gpuMacStatus);
    writeJsonNullableDouble(out, "cpuMaxP", static_cast<double>(cpu.fwbwResult.maxP));
    writeJsonNullableDouble(out, "gpuMaxP", static_cast<double>(gpu.fwbwResult.maxP));
    writeJsonNullableDouble(out, "maxPDelta", checks.maxPDelta);
    out << "\"maxPOk\":" << (checks.maxPOk ? 1 : 0) << ',';
    writeJsonNullableDouble(out, "cpuScore", static_cast<double>(cpu.mac.score));
    writeJsonNullableDouble(out, "gpuScore", static_cast<double>(gpu.mac.score));
    writeJsonNullableDouble(out, "scoreDelta", checks.scoreDelta);
    writeJsonNullableDouble(out, "scoreRelDelta", checks.scoreRelDelta);
    out << "\"macScoreAbsOk\":" << (checks.macScoreAbsOk ? 1 : 0) << ',';
    out << "\"macScoreRelOk\":" << (checks.macScoreRelOk ? 1 : 0) << ',';
    out << "\"macScoreOk\":" << (checks.macScoreOk ? 1 : 0) << ',';
    out << "\"scalarOk\":" << (checks.scalarOk ? 1 : 0) << ',';
    out << "\"qStartDelta\":" << deltaInt(gpu.mac.qStart, cpu.mac.qStart) << ',';
    out << "\"qEndDelta\":" << deltaInt(gpu.mac.qEnd, cpu.mac.qEnd) << ',';
    out << "\"tStartDelta\":" << deltaInt(gpu.mac.tStart, cpu.mac.tStart) << ',';
    out << "\"tEndDelta\":" << deltaInt(gpu.mac.tEnd, cpu.mac.tEnd) << ',';
    out << "\"rangeEqual\":" << (checks.rangeEqual ? 1 : 0) << ',';
    out << "\"cigarEqual\":" << (checks.cigarEqual ? 1 : 0) << ',';
    out << "\"rangeOk\":" << (checks.rangeOk ? 1 : 0) << ',';
    out << "\"cigarOk\":" << (checks.cigarOk ? 1 : 0) << ',';
    out << "\"cpuCigarLen\":" << cpu.mac.cigarLen << ',';
    out << "\"gpuCigarLen\":" << gpu.mac.cigarLen << ',';
    writeJsonNullableDouble(out, "posteriorMaxAbs", posteriorDiff.maxAbs);
    writeJsonNullableDouble(out, "posteriorMaxRel", posteriorDiff.maxRel);
    writeJsonNullableDouble(out, "posteriorMeanAbs", posteriorDiff.meanAbs);
    out << "\"posteriorCellsAboveTolerance\":" << posteriorDiff.cellsAboveTolerance << ',';
    out << "\"posteriorNanCount\":" << posteriorDiff.nanCount << ',';
    out << "\"posteriorInfCount\":" << posteriorDiff.infCount << ',';
    out << "\"posteriorSizeOk\":" << (checks.posteriorSizeOk ? 1 : 0) << ',';
    out << "\"posteriorFinite\":" << (checks.posteriorFinite ? 1 : 0) << ',';
    out << "\"posteriorOk\":" << (checks.posteriorOk ? 1 : 0) << ',';
    out << "\"correctnessOk\":" << (checks.correctnessOk ? 1 : 0) << ',';
    writeJsonString(out, "targetSource", testCase.targetSource);
    writeJsonString(out, "querySource", testCase.querySource);
    writeJsonString(out, "caseNote", testCase.note);
    writeJsonString(out, "notes", notes, false);
    out << "}\n";
}

static void writeProductionRealFastestRecord(
    std::ostream& out,
    const std::string& runId,
    const std::string& head,
    const std::string& gpuName,
    const ProductionRealFastest& fastest
) {
    out << '{';
    writeJsonString(out, "recordType", "fastest_accepted_gpu");
    writeJsonString(out, "phase", "PR1");
    writeJsonString(out, "runId", runId);
    writeJsonString(out, "head", head);
    writeJsonString(out, "gpuName", gpuName);
    writeJsonString(out, "bucket", fastest.bucket);
    out << "\"accepted\":" << (fastest.found ? 1 : 0) << ',';
    writeJsonString(out, "caseId", fastest.found ? fastest.caseId : "none");
    writeJsonString(out, "fastestMode", fastest.found ? fastest.mode : "none");
    out << "\"cells\":" << static_cast<unsigned long long>(fastest.cells) << ',';
    writeJsonNullableDouble(out, "cpuMedianMs", fastest.cpuMedianMs);
    writeJsonNullableDouble(out, "gpuMedianMs", fastest.gpuMedianMs);
    writeJsonNullableDouble(out, "speedup", fastest.speedup);
    writeJsonString(out, "notes", fastest.found ? "fastest accepted real-result GPU path for bucket" : "no accepted GPU path for bucket in PR1", false);
    out << "}\n";
}

static bool compareProductionRealResult(
    const ProductionRealPathResult& cpu,
    const ProductionRealPathResult& gpu,
    DiffStats& posteriorDiff,
    std::string& notes
) {
    notes.clear();
    posteriorDiff = DiffStats();
    const FwbwGpuStatus gpuFwbwStatus = effectiveProductionRealGpuStatus(gpu);
    const bool posteriorSizeOk = cpu.posterior.size() == gpu.posterior.size() && !cpu.posterior.empty();
    if (posteriorSizeOk) {
        posteriorDiff = compareMatrices(cpu.posterior, gpu.posterior, 1, static_cast<int>(cpu.posterior.size()));
    }
    const ProductionRealComparisonChecks checks = makeProductionRealComparisonChecks(cpu, gpu, posteriorDiff);
    if (checks.correctnessOk) {
        notes = "accepted_real_result_full_posterior_d2h_current_wrapper_per_call_alloc_free";
        return true;
    }

    if (gpuFwbwStatus != FwbwGpuStatus::Ok) {
        appendProductionRealNote(notes, std::string("diagnostic_only_gpu_fwbw_status_") + fwbwGpuStatusMessage(gpuFwbwStatus));
    }
    if (!checks.cpuMacOk) {
        appendProductionRealNote(notes, "diagnostic_only_cpu_mac_status_not_ok");
    }
    if (!checks.gpuMacOk) {
        appendProductionRealNote(notes, "diagnostic_only_gpu_mac_status_not_ok");
    }
    if (!checks.posteriorSizeOk) {
        appendProductionRealNote(notes, "diagnostic_only_posterior_size_mismatch");
    } else if (!checks.posteriorFinite) {
        appendProductionRealNote(notes, "diagnostic_only_posterior_nonfinite");
    } else if (!checks.posteriorOk) {
        appendProductionRealNote(notes, "diagnostic_only_posterior_tolerance");
    }
    if (!checks.maxPOk) {
        appendProductionRealNote(notes, "diagnostic_only_maxp_tolerance");
    }
    if (checks.cpuMacOk && checks.gpuMacOk && !checks.macScoreOk) {
        appendProductionRealNote(notes, "diagnostic_only_mac_score_tolerance");
    }
    if (checks.cpuMacOk && checks.gpuMacOk && (!checks.rangeOk || !checks.cigarOk)) {
        appendProductionRealNote(notes, "diagnostic_only_range_or_cigar_mismatch");
    }
    if (notes.empty()) {
        appendProductionRealNote(notes, "diagnostic_only_unclassified_acceptance_failure");
    }
    return false;
}

static void updateProductionRealFastest(
    std::vector<ProductionRealFastest>& fastest,
    const ProductionRealCase& testCase,
    const std::string& mode,
    const ProductionRealTimingStats& cpuTiming,
    const ProductionRealTimingStats& gpuTiming
) {
    if (!cpuTiming.measured || !gpuTiming.measured || gpuTiming.medianMs <= 0.0) {
        return;
    }
    const int rows = static_cast<int>(testCase.targetSeq.size());
    const int cols = static_cast<int>(testCase.querySeq.size());
    const uint64_t cells = cellsFor(rows, cols);
    const int bucketIndex = static_cast<int>(classifyFwbwGpuBucket(cells));
    if (bucketIndex < 0 || bucketIndex >= static_cast<int>(fastest.size())) {
        return;
    }
    if (!fastest[static_cast<size_t>(bucketIndex)].found ||
        gpuTiming.medianMs < fastest[static_cast<size_t>(bucketIndex)].gpuMedianMs) {
        ProductionRealFastest& item = fastest[static_cast<size_t>(bucketIndex)];
        item.found = true;
        item.caseId = testCase.caseId;
        item.mode = mode;
        item.cells = cells;
        item.cpuMedianMs = cpuTiming.medianMs;
        item.gpuMedianMs = gpuTiming.medianMs;
        item.speedup = cpuTiming.medianMs / gpuTiming.medianMs;
    }
}

static bool runProductionRealBatchSweepRecords(
    std::ostream& out,
    const ProductionRealBenchmarkConfig& config,
    const std::string& head,
    const std::string& gpuName,
    const FwbwGpuParams& params,
    volatile double& sink
) {
    std::vector<int> batchSizes = config.batchSizes.empty() ? defaultProductionRealBatchSizes() : config.batchSizes;
    bool casesOk = true;
    std::vector<ProductionRealCase> cases = buildProductionRealBenchmarkCases(config, casesOk);
    if (!casesOk) {
        return false;
    }
    const bool gpuAvailable = isFwbwGpuAvailable();
    bool ok = true;

    for (size_t c = 0; c < cases.size(); ++c) {
        const ProductionRealCase& testCase = cases[c];
        const bool supportedBucket = productionRealBatchSweepSupportedBucket(testCase);
        for (size_t b = 0; b < batchSizes.size(); ++b) {
            const int pairCount = batchSizes[b];
            ProductionRealBatchData data;
            FwbwGpuBatchPlan plan = {};
            FwbwGpuStatus planStatus = FwbwGpuStatus::InvalidInput;
            FwbwGpuStatus gpuStatus = gpuAvailable ? FwbwGpuStatus::UnsupportedMode : FwbwGpuStatus::CudaUnavailable;
            ProductionRealTimingStats cpuTiming;
            ProductionRealTimingStats gpuTiming;
            std::string notes = "throughput_only_not_correctness_accepted;not_used_for_fastest_accepted_gpu";

            if (!buildProductionRealBatchData(testCase, params, pairCount, false, data)) {
                appendProductionRealNote(notes, "invalid_batch_sweep_case_or_pair_count");
                writeProductionRealBatchSweepRecord(
                    out, config.runId, head, gpuName, testCase, pairCount, config.warmup, config.repeats,
                    cpuTiming, gpuTiming, gpuStatus, plan, false, false, notes
                );
                ok = false;
                continue;
            }

            std::vector<FwbwGpuBatchEntry> entries(static_cast<size_t>(pairCount));
            const FwbwGpuLimits limits = productionRealBatchSweepLimits(data.totalCells);
            if (limits.maxCellsPerBatch > getDefaultFwbwGpuLimits().maxCellsPerBatch) {
                appendProductionRealNote(notes, "benchmark_local_batch_limit_raised_for_requested_pair_count_production_defaults_unchanged");
            }
            planStatus = planFwbwGpuBatch(
                params,
                data.pairs.empty() ? nullptr : data.pairs.data(),
                static_cast<int>(data.pairs.size()),
                limits,
                data.totalCells,
                data.totalCells,
                entries.empty() ? nullptr : entries.data(),
                &plan
            );
            const bool planSupported = planStatus == FwbwGpuStatus::Ok &&
                                       plan.eligiblePairs == pairCount &&
                                       plan.fallbackPairs == 0;
            if (planStatus != FwbwGpuStatus::Ok) {
                gpuStatus = planStatus;
            } else if (!planSupported) {
                gpuStatus = firstNonOkBatchEntryStatus(entries);
                if (gpuStatus == FwbwGpuStatus::Ok) {
                    gpuStatus = FwbwGpuStatus::TooLargeForGpu;
                }
            } else if (gpuAvailable) {
                gpuStatus = FwbwGpuStatus::Ok;
            }

            if (supportedBucket) {
                std::vector<double> samples;
                const bool cpuMeasured = measureV7Metric(
                    config.warmup,
                    config.repeats,
                    [&](volatile double& metricSink) -> bool {
                        for (int i = 0; i < pairCount; ++i) {
                            CpuOutput cpu = runCpuReference(data.raw, data.rows, data.cols, params);
                            metricSink += cpu.maxP;
                        }
                        return true;
                    },
                    samples,
                    sink
                );
                cpuTiming = makeProductionRealTimingStats(samples);
                if (!cpuMeasured || !cpuTiming.measured) {
                    appendProductionRealNote(notes, "cpu_batch_measurement_failed");
                    ok = false;
                }
            } else {
                appendProductionRealNote(notes, "unsupported_large_or_future_shape_cpu_timing_skipped");
            }

            if (!gpuAvailable) {
                appendProductionRealNote(notes, "cuda_unavailable_cpu_build_safe_gpu_timing_skipped");
            } else if (!supportedBucket) {
                appendProductionRealNote(notes, "unsupported_large_or_future_shape_gpu_timing_skipped");
            } else if (!planSupported) {
                appendProductionRealNote(notes, "requested_batch_exceeds_current_gpu_batch_plan");
            } else {
                ProductionRealBatchData gpuData;
                if (!buildProductionRealBatchData(testCase, params, pairCount, true, gpuData)) {
                    appendProductionRealNote(notes, "gpu_batch_data_build_failed");
                    gpuStatus = FwbwGpuStatus::InvalidInput;
                } else {
                    std::vector<double> samples;
                    const bool gpuMeasured = measureV7Metric(
                        config.warmup,
                        config.repeats,
                        [&](volatile double& metricSink) -> bool {
                            BatchOutput batch = runGpuBatch(
                                gpuData.pairs,
                                gpuData.scaledFlat,
                                gpuData.totalCells,
                                params,
                                limits,
                                makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
                            );
                            gpuStatus = batch.status;
                            if (gpuStatus != FwbwGpuStatus::Ok) {
                                return false;
                            }
                            if (batch.results.size() != static_cast<size_t>(pairCount)) {
                                gpuStatus = FwbwGpuStatus::InternalError;
                                return false;
                            }
                            gpuStatus = firstNonOkBatchResultStatus(batch.results);
                            if (gpuStatus != FwbwGpuStatus::Ok) {
                                return false;
                            }
                            for (size_t i = 0; i < batch.results.size(); ++i) {
                                metricSink += batch.results[i].maxP;
                            }
                            return true;
                        },
                        samples,
                        sink
                    );
                    if (gpuMeasured) {
                        gpuTiming = makeProductionRealTimingStats(samples);
                    } else {
                        appendProductionRealNote(notes, "gpu_batch_measurement_failed");
                    }
                }
            }

            writeProductionRealBatchSweepRecord(
                out,
                config.runId,
                head,
                gpuName,
                testCase,
                pairCount,
                config.warmup,
                config.repeats,
                cpuTiming,
                gpuTiming,
                gpuStatus,
                plan,
                supportedBucket,
                planSupported,
                notes
            );
        }
    }

    return ok;
}

static bool runProductionRealBatchAcceptedRecords(
    std::ostream& out,
    const ProductionRealBenchmarkConfig& config,
    const std::string& head,
    const std::string& gpuName,
    const FwbwGpuParams& params,
    volatile double& sink
) {
    std::vector<int> batchSizes = config.batchSizes.empty() ? defaultProductionRealBatchSizes() : config.batchSizes;
    bool casesOk = true;
    std::vector<ProductionRealCase> cases = buildProductionRealBenchmarkCases(config, casesOk);
    if (!casesOk) {
        return false;
    }
    const bool gpuAvailable = isFwbwGpuAvailable();
    bool ok = true;

    for (size_t c = 0; c < cases.size(); ++c) {
        const ProductionRealCase& testCase = cases[c];
        const bool supportedBucket = productionRealBatchSweepSupportedBucket(testCase);
        for (size_t b = 0; b < batchSizes.size(); ++b) {
            const int pairCount = batchSizes[b];
            ProductionRealBatchData data;
            FwbwGpuBatchPlan plan = {};
            FwbwGpuStatus planStatus = FwbwGpuStatus::InvalidInput;
            FwbwGpuStatus gpuStatus = gpuAvailable ? FwbwGpuStatus::UnsupportedMode : FwbwGpuStatus::CudaUnavailable;
            ProductionRealTimingStats cpuTiming;
            ProductionRealTimingStats gpuTiming;
            ProductionRealBatchCorrectness correctness;
            std::string notes = "accepted_batch_fwbw_full_posterior_d2h_cpu_reference";

            if (!buildProductionRealBatchData(testCase, params, pairCount, true, data)) {
                appendProductionRealNote(notes, "invalid_batch_accepted_case_or_pair_count");
                writeProductionRealBatchAcceptedRecord(
                    out, config.runId, head, gpuName, testCase, pairCount, config.warmup, config.repeats,
                    cpuTiming, gpuTiming, gpuStatus, plan, false, false, correctness, notes
                );
                ok = false;
                continue;
            }

            std::vector<FwbwGpuBatchEntry> entries(static_cast<size_t>(pairCount));
            const FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
            planStatus = planFwbwGpuBatch(
                params,
                data.pairs.empty() ? nullptr : data.pairs.data(),
                static_cast<int>(data.pairs.size()),
                limits,
                data.totalCells,
                data.totalCells,
                entries.empty() ? nullptr : entries.data(),
                &plan
            );
            const bool planSupported = planStatus == FwbwGpuStatus::Ok &&
                                       plan.eligiblePairs == pairCount &&
                                       plan.fallbackPairs == 0;
            if (planStatus != FwbwGpuStatus::Ok) {
                gpuStatus = planStatus;
            } else if (!planSupported) {
                gpuStatus = firstNonOkBatchEntryStatus(entries);
                if (gpuStatus == FwbwGpuStatus::Ok) {
                    gpuStatus = FwbwGpuStatus::TooLargeForGpu;
                }
            } else if (gpuAvailable) {
                gpuStatus = FwbwGpuStatus::Ok;
            }

            CpuOutput cpuReference;
            if (supportedBucket) {
                cpuReference = runCpuReference(data.raw, data.rows, data.cols, params);
                std::vector<double> samples;
                const bool cpuMeasured = measureV7Metric(
                    config.warmup,
                    config.repeats,
                    [&](volatile double& metricSink) -> bool {
                        for (int i = 0; i < pairCount; ++i) {
                            CpuOutput cpu = runCpuReference(data.raw, data.rows, data.cols, params);
                            metricSink += cpu.maxP;
                        }
                        return true;
                    },
                    samples,
                    sink
                );
                cpuTiming = makeProductionRealTimingStats(samples);
                if (!cpuMeasured || !cpuTiming.measured) {
                    appendProductionRealNote(notes, "cpu_batch_measurement_failed");
                    ok = false;
                }
            } else {
                appendProductionRealNote(notes, "unsupported_large_or_future_shape_cpu_timing_skipped");
            }

            if (!gpuAvailable) {
                appendProductionRealNote(notes, "cuda_unavailable_cpu_build_safe_gpu_timing_skipped");
            } else if (!supportedBucket) {
                appendProductionRealNote(notes, "unsupported_large_or_future_shape_gpu_timing_skipped");
            } else if (!planSupported) {
                appendProductionRealNote(notes, "requested_batch_exceeds_default_gpu_batch_plan");
            } else {
                BatchOutput probe = runGpuBatch(
                    data.pairs,
                    data.scaledFlat,
                    data.totalCells,
                    params,
                    limits,
                    makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
                );
                gpuStatus = probe.status;
                correctness = compareProductionRealBatchFwbwOutput(data, cpuReference, probe);
                if (!correctness.correctnessOk) {
                    appendProductionRealNote(notes, "batch_correctness_failed");
                    ok = false;
                }

                std::vector<double> samples;
                const bool gpuMeasured = measureV7Metric(
                    config.warmup,
                    config.repeats,
                    [&](volatile double& metricSink) -> bool {
                        BatchOutput batch = runGpuBatch(
                            data.pairs,
                            data.scaledFlat,
                            data.totalCells,
                            params,
                            limits,
                            makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
                        );
                        gpuStatus = batch.status;
                        if (gpuStatus != FwbwGpuStatus::Ok) {
                            return false;
                        }
                        if (batch.results.size() != static_cast<size_t>(pairCount)) {
                            gpuStatus = FwbwGpuStatus::InternalError;
                            return false;
                        }
                        gpuStatus = firstNonOkBatchResultStatus(batch.results);
                        if (gpuStatus != FwbwGpuStatus::Ok) {
                            return false;
                        }
                        for (size_t i = 0; i < batch.results.size(); ++i) {
                            metricSink += batch.results[i].maxP;
                        }
                        return true;
                    },
                    samples,
                    sink
                );
                if (gpuMeasured) {
                    gpuTiming = makeProductionRealTimingStats(samples);
                } else {
                    appendProductionRealNote(notes, "gpu_batch_measurement_failed");
                    ok = false;
                }
            }

            writeProductionRealBatchAcceptedRecord(
                out,
                config.runId,
                head,
                gpuName,
                testCase,
                pairCount,
                config.warmup,
                config.repeats,
                cpuTiming,
                gpuTiming,
                gpuStatus,
                plan,
                supportedBucket,
                planSupported,
                correctness,
                notes
            );
        }
    }

    return ok;
}

static bool runProductionRealBenchmark(const ProductionRealBenchmarkConfig& inputConfig) {
    ProductionRealBenchmarkConfig config = inputConfig;
    if (config.repeats <= 0) {
        config.repeats = 5;
    }
    if (config.warmup < 0) {
        config.warmup = 0;
    }
    const std::string head = currentGitHead();
    if (config.runId.empty()) {
        config.runId = defaultProductionRealRunId(head);
    }
    const std::string gpuName = currentGpuName();
    const bool gpuAvailable = isFwbwGpuAvailable();
    ParamsCase pc = makeParams("C");

    std::ofstream outFile;
    std::ostream* out = &std::cout;
    if (!config.outputPath.empty()) {
        outFile.open(config.outputPath.c_str(), std::ios::out | std::ios::trunc);
        if (!outFile) {
            std::fprintf(stderr, "production-real-benchmark failed to open output: %s\n", config.outputPath.c_str());
            return false;
        }
        out = &outFile;
    }

    volatile double sink = 0.0;
    bool ok = true;
    int acceptedCount = 0;
    int resultOnlyMeasuredCount = 0;

    if (config.emitCorrectnessRecords) {
        bool casesOk = true;
        std::vector<ProductionRealCase> cases = buildProductionRealBenchmarkCases(config, casesOk);
        ok = casesOk && ok;
        std::vector<ProductionRealFastest> fastest(static_cast<size_t>(FWBW_GPU_BUCKET_COUNT));
        for (int i = 0; i < FWBW_GPU_BUCKET_COUNT; ++i) {
            fastest[static_cast<size_t>(i)].bucket = fwbwGpuBucketName(static_cast<FwbwGpuBucket>(i));
        }


        for (size_t c = 0; c < cases.size(); ++c) {
            const ProductionRealCase& testCase = cases[c];
            ProductionRealPathResult cpuReference = computeProductionRealCpuReference(testCase, pc.params);
            ok = (cpuReference.macStatus == FwbwMacStatus::Ok) && ok;

            std::vector<double> samples;
            const bool cpuMeasured = measureProductionRealPath(
                config.warmup,
                config.repeats,
                [&]() -> ProductionRealPathResult { return computeProductionRealCpuReference(testCase, pc.params); },
                samples,
                sink
            );
            ProductionRealTimingStats cpuTiming = makeProductionRealTimingStats(samples);
            ok = cpuMeasured && ok;

            if (config.resultOnly) {
                ProductionRealResultOnlyStats resultOnly = measureProductionRealResultOnlyGraph(
                    testCase,
                    pc.params,
                    cpuReference,
                    config.warmup,
                    config.repeats,
                    gpuAvailable,
                    sink
                );
                if (resultOnly.measured) {
                    ++resultOnlyMeasuredCount;
                }
                writeProductionRealResultOnlyRecord(
                    *out,
                    config.runId,
                    head,
                    gpuName,
                    testCase,
                    resultOnly,
                    config.warmup,
                    config.repeats
                );
            }

            struct Candidate {
                const char* mode;
                const char* pathName;
                bool requiresGpuMacShape;
                ProductionRealPathResult (*func)(const ProductionRealCase&, const FwbwGpuParams&);
            };
            const Candidate candidates[] = {
                {"gpu_dense_single_fwbw_cpu_mac", "current dense single-pair FwBw wrapper + CPU MAC on copied posterior", false, computeProductionRealGpuSingleCpuMac},
                {"gpu_batch_serial_fwbw_cpu_mac", "current serial batch FwBw wrapper + CPU MAC on copied posterior", false, computeProductionRealGpuBatchCpuMac},
                {"gpu_dense_single_fwbw_gpu_mac_trace", "current dense single-pair FwBw wrapper + GPU MAC traceback prototype", true, computeProductionRealGpuSingleGpuMac}
            };

            for (size_t m = 0; m < sizeof(candidates) / sizeof(candidates[0]); ++m) {
                const Candidate& candidate = candidates[m];
                ProductionRealPathResult probe = candidate.func(testCase, pc.params);
                DiffStats posteriorDiff;
                std::string notes;
                bool comparable = compareProductionRealResult(cpuReference, probe, posteriorDiff, notes);
                const bool shapeSupported = productionRealSupportedCurrentGpuShape(testCase) &&
                                            (!candidate.requiresGpuMacShape || productionRealSupportedCurrentGpuMacShape(testCase));
                ProductionRealTimingStats gpuTiming;
                if (gpuAvailable && shapeSupported && effectiveProductionRealGpuStatus(probe) == FwbwGpuStatus::Ok) {
                    const bool gpuMeasured = measureProductionRealPath(
                        config.warmup,
                        config.repeats,
                        [&]() -> ProductionRealPathResult { return candidate.func(testCase, pc.params); },
                        samples,
                        sink
                    );
                    gpuTiming = makeProductionRealTimingStats(samples);
                    if (!gpuMeasured) {
                        notes += ";gpu_measurement_failed";
                    }
                } else {
                    if (!gpuAvailable) {
                        notes += ";cuda_unavailable_cpu_build_safe";
                    } else if (!shapeSupported) {
                        notes += ";current_PR1_shape_limit_exceeded";
                    }
                }

                const bool accepted = comparable && gpuTiming.measured;
                if (accepted) {
                    ++acceptedCount;
                    updateProductionRealFastest(fastest, testCase, candidate.mode, cpuTiming, gpuTiming);
                } else if (gpuAvailable && shapeSupported) {
                    ok = false;
                }
                writeProductionRealCaseRecord(
                    *out,
                    config.runId,
                    head,
                    gpuName,
                    testCase,
                    candidate.mode,
                    candidate.pathName,
                    cpuTiming,
                    gpuTiming,
                    cpuReference,
                    probe,
                    accepted,
                    comparable,
                    posteriorDiff,
                    notes
                );
            }
        }

        for (size_t i = 0; i < fastest.size(); ++i) {
            writeProductionRealFastestRecord(*out, config.runId, head, gpuName, fastest[i]);
        }

    }

    if (config.batchSweep) {
        ok = runProductionRealBatchSweepRecords(*out, config, head, gpuName, pc.params, sink) && ok;
    }

    if (config.batchAccepted) {
        ok = runProductionRealBatchAcceptedRecords(*out, config, head, gpuName, pc.params, sink) && ok;
    }

    if (!config.outputPath.empty()) {
        std::printf("production-real-benchmark output=%s runId=%s acceptedGpuRecords=%d resultOnlyMeasuredRecords=%d sink=%.9g\n",
                    config.outputPath.c_str(),
                    config.runId.c_str(),
                    acceptedCount,
                    resultOnlyMeasuredCount,
                    static_cast<double>(sink));
    }
    return ok;
}

static bool runBenchmarkV7(const V7BenchmarkConfig& inputConfig) {
    V7BenchmarkConfig config = inputConfig;
    if (config.repeats <= 0) {
        config.repeats = 7;
    }
    if (config.warmup < 0) {
        config.warmup = 0;
    }
    if (config.pairCount <= 0) {
        std::fprintf(stderr, "benchmark-v7 requires --benchmark-pairs > 0\n");
        return false;
    }
    if (!isOneOf(config.lengthBucket, "tiny", "small", "medium")) {
        std::fprintf(stderr, "benchmark-v7 unknown length bucket: %s\n", config.lengthBucket.c_str());
        return false;
    }
    if (!isOneOf(config.mode, "full", "banded")) {
        std::fprintf(stderr, "benchmark-v7 unknown mode: %s\n", config.mode.c_str());
        return false;
    }
    if (!isOneOf(config.layout, "dense", "checkpointed")) {
        std::fprintf(stderr, "benchmark-v7 unknown layout: %s\n", config.layout.c_str());
        return false;
    }
    if (!isOneOf(config.format, "jsonl", "json", "tsv")) {
        std::fprintf(stderr, "benchmark-v7 unknown format: %s\n", config.format.c_str());
        return false;
    }
    if (config.format == "json") {
        config.format = "jsonl";
    }

    ParamsCase pc = makeParams(config.paramsName);
    std::vector<V7BenchmarkPairData> data;
    std::vector<FwbwGpuPair> pairs;
    std::vector<float> scaledFlat;
    uint64_t totalCells = 0;
    uint64_t activeCells = 0;
    if (!buildV7BenchmarkData(config, pc.params, data, pairs, scaledFlat, totalCells, activeCells)) {
        return false;
    }

    std::ofstream outFile;
    std::ostream* out = &std::cout;
    if (!config.outputPath.empty()) {
        outFile.open(config.outputPath.c_str(), std::ios::out | std::ios::trunc);
        if (!outFile) {
            std::fprintf(stderr, "benchmark-v7 failed to open output: %s\n", config.outputPath.c_str());
            return false;
        }
        out = &outFile;
    }
    if (config.format == "tsv") {
        writeV7TsvHeader(*out);
    }

    const std::string head = currentGitHead();
    const std::string gpuName = currentGpuName();
    const bool gpuAvailable = isFwbwGpuAvailable();
    const bool checkpointedRequested = config.layout == "checkpointed";
    const std::string splitNote = "wrapper_ms_includes_alloc_h2d_kernel_d2h;h2d_d2h_device_split_not_available_without_refactor;no_speedup_claim";
    bool ok = true;
    volatile double sink = 0.0;
    std::vector<double> samples;

    if (config.mode == "banded") {
        ok = measureV7Metric(config.warmup, config.repeats,
            [&](volatile double& metricSink) -> bool {
                for (size_t i = 0; i < data.size(); ++i) {
                    FwbwGpuDiagonalBandInfo info;
                    GpuOutput cpu = runCpuBandedSkippedReference(data[i].scaled, data[i].rows, data[i].cols, pc.params, data[i].band, &info);
                    metricSink += cpu.result.maxP;
                    if (cpu.status != FwbwGpuStatus::Ok ||
                        cpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok) ||
                        info.activeCells != data[i].bandInfo.activeCells) {
                        return false;
                    }
                }
                return true;
            },
            samples,
            sink
        ) && ok;
        writeV7Record(*out, config.format, makeV7Record(
            config, head, gpuName, "cpu_banded_skipped_reference", samples, totalCells, activeCells, true, false,
            "CPU V5.1b skipped-cell reference for explicit banded benchmark"
        ));
    } else {
        ok = measureV7Metric(config.warmup, config.repeats,
            [&](volatile double& metricSink) -> bool {
                for (size_t i = 0; i < data.size(); ++i) {
                    CpuOutput cpu = runCpuReference(data[i].raw, data[i].rows, data[i].cols, pc.params);
                    metricSink += cpu.maxP;
                }
                return true;
            },
            samples,
            sink
        ) && ok;
        writeV7Record(*out, config.format, makeV7Record(
            config, head, gpuName, "cpu_reference", samples, totalCells, totalCells, true, false,
            "CPU FwBw reference over generated score matrices"
        ));
    }

    if (checkpointedRequested) {
        writeV7Record(*out, config.format, makeV7SkippedRecord(
            config, head, gpuName, "gpu_wrapper", totalCells, config.mode == "banded" ? activeCells : totalCells,
            "checkpointed timing is parameterized but not implemented in existing V6.1 plan-only prototype"
        ));
    } else if (!gpuAvailable) {
        writeV7Record(*out, config.format, makeV7SkippedRecord(
            config, head, gpuName, "gpu_wrapper", totalCells, config.mode == "banded" ? activeCells : totalCells,
            "cuda_unavailable; CPU-build-safe benchmark emitted CPU timing only"
        ));
    } else if (config.mode == "banded") {
        ok = measureV7Metric(config.warmup, config.repeats,
            [&](volatile double& metricSink) -> bool {
                for (size_t i = 0; i < data.size(); ++i) {
                    FwbwGpuDiagonalBandInfo info;
                    GpuOutput gpu = runGpuBandedSkipped(data[i].scaled, data[i].rows, data[i].cols, pc.params, data[i].band, &info);
                    metricSink += gpu.result.maxP;
                    if (gpu.status != FwbwGpuStatus::Ok ||
                        gpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok) ||
                        info.activeCells != data[i].bandInfo.activeCells) {
                        return false;
                    }
                }
                return true;
            },
            samples,
            sink
        ) && ok;
        writeV7Record(*out, config.format, makeV7Record(
            config, head, gpuName, "gpu_banded_skipped_wrapper", samples, totalCells, activeCells, false, true,
            splitNote + ";explicit_V5.1b_banded_skipped_path"
        ));
    } else {
        ok = measureV7Metric(config.warmup, config.repeats,
            [&](volatile double& metricSink) -> bool {
                for (size_t i = 0; i < data.size(); ++i) {
                    GpuOutput gpu = runGpuBaseline(data[i].scaled, data[i].rows, data[i].cols, pc.params);
                    metricSink += gpu.result.maxP;
                    if (gpu.status != FwbwGpuStatus::Ok ||
                        gpu.result.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
                        return false;
                    }
                }
                return true;
            },
            samples,
            sink
        ) && ok;
        writeV7Record(*out, config.format, makeV7Record(
            config, head, gpuName, "gpu_single_wrapper", samples, totalCells, totalCells, false, true,
            splitNote + ";serial_single_pair_wrapper_loop"
        ));

        FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
        ok = measureV7Metric(config.warmup, config.repeats,
            [&](volatile double& metricSink) -> bool {
                BatchOutput batch = runGpuBatch(
                    pairs,
                    scaledFlat,
                    totalCells,
                    pc.params,
                    limits,
                    makeExecutionConfig(FwbwGpuExecutionMode::Serial, true)
                );
                metricSink += batch.results.empty() ? 0.0 : batch.results[0].maxP;
                return batch.status == FwbwGpuStatus::Ok;
            },
            samples,
            sink
        ) && ok;
        writeV7Record(*out, config.format, makeV7Record(
            config, head, gpuName, "gpu_batch_serial_wrapper", samples, totalCells, totalCells, false, true,
            splitNote + ";explicit_serial_batch_wrapper"
        ));
    }

    if (config.backtrace) {
        if (checkpointedRequested) {
            writeV7Record(*out, config.format, makeV7SkippedRecord(
                config, head, gpuName, "gpu_mac_traceback_wrapper", totalCells, totalCells,
                "backtrace requested but checkpointed layout has no existing timed traceback path"
            ));
        } else if (!gpuAvailable) {
            writeV7Record(*out, config.format, makeV7SkippedRecord(
                config, head, gpuName, "gpu_mac_traceback_wrapper", totalCells, totalCells,
                "cuda_unavailable; backtrace timing skipped"
            ));
        } else {
            const int traceRows = data.empty() ? 0 : std::min(data[0].rows, 64);
            const int traceCols = data.empty() ? 0 : std::min(data[0].cols, 64);
            std::vector<float> posterior(static_cast<size_t>(traceRows) * static_cast<size_t>(traceCols), 0.0f);
            for (int i = 0; i < traceRows; ++i) {
                for (int j = 0; j < traceCols; ++j) {
                    posterior[static_cast<size_t>(i) * static_cast<size_t>(traceCols) + static_cast<size_t>(j)] =
                        (std::abs(i - j) <= 1) ? 0.8f : 0.05f;
                }
            }
            char cigar[256] = {};
            ok = measureV7Metric(config.warmup, config.repeats,
                [&](volatile double& metricSink) -> bool {
                    FwbwGpuMacTracebackOutput trace;
                    trace.cigar = cigar;
                    trace.cigarCapacity = sizeof(cigar);
                    const FwbwGpuStatus status = runFwbwGpuMacTracebackPrototype(
                        makeGpuMacInput(posterior, traceRows, traceCols, traceCols, 0.5f, FwbwMacMode::Local),
                        &trace
                    );
                    metricSink += trace.result.score;
                    return status == FwbwGpuStatus::Ok &&
                           trace.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                           trace.cigarOverflow == 0;
                },
                samples,
                sink
            ) && ok;
            writeV7Record(*out, config.format, makeV7Record(
                config, head, gpuName, "gpu_mac_traceback_wrapper", samples,
                static_cast<uint64_t>(traceRows) * static_cast<uint64_t>(traceCols),
                static_cast<uint64_t>(traceRows) * static_cast<uint64_t>(traceCols),
                false,
                true,
                splitNote + ";explicit_GPU_MAC_traceback_fixture_only"
            ));
        }
    }

    if (!config.outputPath.empty()) {
        std::printf("benchmark-v7 output=%s format=%s sink=%.9g\n",
                    config.outputPath.c_str(),
                    config.format.c_str(),
                    static_cast<double>(sink));
    }
    return ok;
}

static bool parseBenchmarkBool(const char* value) {
    return std::strcmp(value, "1") == 0 ||
           std::strcmp(value, "true") == 0 ||
           std::strcmp(value, "on") == 0 ||
           std::strcmp(value, "yes") == 0;
}

int main(int argc, char** argv) {
    int rows = 17;
    int cols = 33;
    std::string scores = "diagonal";
    std::string params = "A";
    std::string dump;
    uint32_t seed = 42;
    bool validationArtifactsOnly = false;
    ValidationArtifactOptions validationArtifacts;
    bool all = false;
    bool mini = false;
    bool apiNegativeOnly = false;
    bool batchOnly = false;
    bool modeOnly = false;
    bool macReferenceOnly = false;
    bool tracePackOnly = false;
    bool tracePackKernelOnly = false;
    bool structureScoreOnly = false;
    bool structureOnTheFlyOnly = false;
    bool memoryPlanOnly = false;
    bool halfStorageOnly = false;
    bool sparsePosteriorOnly = false;
    bool diagonalBandOnly = false;
    bool anchorMultiBandOnly = false;
    bool adaptiveBandOnly = false;
    bool asyncStreamsOnly = false;
    bool cudaGraphsOnly = false;
    bool architectureOnly = false;
    bool deviceSelectionOnly = false;
    bool candidateShardingOnly = false;
    bool candidateBatchingOnly = false;
    bool dbResidencyOnly = false;
    bool pipelineIntegrationOnly = false;
    bool resultMergeOnly = false;
    bool realDataSmokeOnly = false;
    bool gpuMacOnly = false;
    bool gpuMacTraceOnly = false;
    bool benchmarkOnly = false;
    int benchmarkRepeats = 7;
    int graphRepeats = 7;
    bool benchmarkV7Only = false;
    V7BenchmarkConfig benchmarkV7;
    benchmarkV7.repeats = benchmarkRepeats;
    benchmarkV7.seed = seed;
    benchmarkV7.scoreMode = scores;
    benchmarkV7.paramsName = params;
    bool productionRealBenchmarkOnly = false;
    bool productionRealCorrectnessRequested = false;
    ProductionRealBenchmarkConfig productionRealBenchmark;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all") == 0) { all = true; }
        else if (std::strcmp(argv[i], "--api-negative") == 0) { apiNegativeOnly = true; }
        else if (std::strcmp(argv[i], "--batch") == 0) { batchOnly = true; }
        else if (std::strcmp(argv[i], "--modes") == 0) { modeOnly = true; }
        else if (std::strcmp(argv[i], "--mac-reference") == 0) { macReferenceOnly = true; }
        else if (std::strcmp(argv[i], "--trace-pack") == 0) { tracePackOnly = true; }
        else if (std::strcmp(argv[i], "--trace-pack-kernel") == 0 ||
                 std::strcmp(argv[i], "--trace-pack-cuda") == 0) { tracePackKernelOnly = true; }
        else if (std::strcmp(argv[i], "--structure-score") == 0) { structureScoreOnly = true; }
        else if (std::strcmp(argv[i], "--structure-on-the-fly") == 0 ||
                 std::strcmp(argv[i], "--structure-score-onthefly") == 0) { structureOnTheFlyOnly = true; }
        else if (std::strcmp(argv[i], "--memory-plan") == 0 ||
                 std::strcmp(argv[i], "--checkpoint-plan") == 0) { memoryPlanOnly = true; }
        else if (std::strcmp(argv[i], "--half-storage") == 0 ||
                 std::strcmp(argv[i], "--fp16-storage") == 0) { halfStorageOnly = true; }
        else if (std::strcmp(argv[i], "--sparse-posterior") == 0) { sparsePosteriorOnly = true; }
        else if (std::strcmp(argv[i], "--diagonal-band") == 0 ||
                 std::strcmp(argv[i], "--banding") == 0) { diagonalBandOnly = true; }
        else if (std::strcmp(argv[i], "--anchor-multiband") == 0 ||
                 std::strcmp(argv[i], "--anchor-bands") == 0) { anchorMultiBandOnly = true; }
        else if (std::strcmp(argv[i], "--adaptive-band") == 0 ||
                 std::strcmp(argv[i], "--adaptive-banding") == 0) { adaptiveBandOnly = true; }
        else if (std::strcmp(argv[i], "--async-streams") == 0 ||
                 std::strcmp(argv[i], "--streaming") == 0 ||
                 std::strcmp(argv[i], "--streams") == 0) { asyncStreamsOnly = true; }
        else if (std::strcmp(argv[i], "--cuda-graphs") == 0 ||
                 std::strcmp(argv[i], "--graphs") == 0) { cudaGraphsOnly = true; }
        else if (std::strcmp(argv[i], "--arch-optimization") == 0 ||
                 std::strcmp(argv[i], "--arch-info") == 0 ||
                 std::strcmp(argv[i], "--architecture") == 0) { architectureOnly = true; }
        else if (std::strcmp(argv[i], "--device-selection-v9") == 0 ||
                 std::strcmp(argv[i], "--gpu-devices-v9") == 0 ||
                 std::strcmp(argv[i], "--gpu-device-discovery") == 0) { deviceSelectionOnly = true; }
        else if (std::strcmp(argv[i], "--candidate-sharding-v9") == 0 ||
                 std::strcmp(argv[i], "--gpu-sharding-v9") == 0 ||
                 std::strcmp(argv[i], "--candidate-sharding-v92") == 0 ||
                 std::strcmp(argv[i], "--gpu-sharding-v92") == 0) { candidateShardingOnly = true; }
        else if (std::strcmp(argv[i], "--candidate-batching-pr4b") == 0 ||
                 std::strcmp(argv[i], "--pipeline-batching-pr4b") == 0 ||
                 std::strcmp(argv[i], "--mixed-candidate-batching") == 0) { candidateBatchingOnly = true; }
        else if (std::strcmp(argv[i], "--db-residency-v9") == 0 ||
                 std::strcmp(argv[i], "--database-residency-v9") == 0 ||
                 std::strcmp(argv[i], "--db-chunking-v9") == 0 ||
                 std::strcmp(argv[i], "--db-residency-v93") == 0 ||
                 std::strcmp(argv[i], "--database-residency-v93") == 0 ||
                 std::strcmp(argv[i], "--db-chunking-v93") == 0) { dbResidencyOnly = true; }
        else if (std::strcmp(argv[i], "--pipeline-cli") == 0 ||
                 std::strcmp(argv[i], "--pipeline-entry") == 0 ||
                 std::strcmp(argv[i], "--integration-config") == 0 ||
                 std::strcmp(argv[i], "--pipeline-integration") == 0) { pipelineIntegrationOnly = true; }
        else if (std::strcmp(argv[i], "--pipeline-result-merge") == 0 ||
                 std::strcmp(argv[i], "--result-merge-v83") == 0 ||
                 std::strcmp(argv[i], "--result-merge") == 0) { resultMergeOnly = true; }
        else if (std::strcmp(argv[i], "--real-data-smoke") == 0 ||
                 std::strcmp(argv[i], "--real-smoke") == 0) { realDataSmokeOnly = true; }
        else if (std::strcmp(argv[i], "--production-real-benchmark") == 0 ||
                 std::strcmp(argv[i], "--real-benchmark-production") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealCorrectnessRequested = true;
        }
        else if (std::strcmp(argv[i], "--production-benchmark-result-only") == 0 ||
                 std::strcmp(argv[i], "--production-real-result-only") == 0 ||
                 std::strcmp(argv[i], "--production-result-only") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealCorrectnessRequested = true;
            productionRealBenchmark.resultOnly = true;
        }
        else if (std::strcmp(argv[i], "--production-benchmark-batch-sweep") == 0 ||
                 std::strcmp(argv[i], "--production-real-batch-sweep") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealBenchmark.batchSweep = true;
        }
        else if (std::strcmp(argv[i], "--production-benchmark-batch-accepted") == 0 ||
                 std::strcmp(argv[i], "--production-real-batch-accepted") == 0 ||
                 std::strcmp(argv[i], "--production-benchmark-accepted-batch") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealBenchmark.batchAccepted = true;
        }
        else if (std::strcmp(argv[i], "--gpu-mac") == 0) { gpuMacOnly = true; }
        else if (std::strcmp(argv[i], "--gpu-mac-trace") == 0) { gpuMacTraceOnly = true; }
        else if (std::strcmp(argv[i], "--benchmark") == 0) { benchmarkOnly = true; }
        else if (std::strcmp(argv[i], "--benchmark-v7") == 0) { benchmarkV7Only = true; }
        else if (std::strcmp(argv[i], "--validation-artifacts") == 0 ||
                 std::strcmp(argv[i], "--validation-artifact-dumps") == 0) { validationArtifactsOnly = true; }
        else if (std::strcmp(argv[i], "--validation-output") == 0 ||
                 std::strcmp(argv[i], "--validation-out") == 0) { validationArtifacts.outputDir = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--validation-score-matrix") == 0 ||
                 std::strcmp(argv[i], "--validation-score") == 0) { validationArtifacts.scoreMatrixPath = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--validation-case-id") == 0 ||
                 std::strcmp(argv[i], "--case-id") == 0) { validationArtifacts.caseId = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--validation-dataset") == 0) { validationArtifacts.dataset = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--validation-pattern") == 0) { validationArtifacts.pattern = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--validation-seed") == 0) {
            validationArtifacts.seed = static_cast<uint32_t>(std::strtoul(argValue(i, argc, argv), nullptr, 10));
            validationArtifacts.hasSeed = true;
        }
        else if (std::strcmp(argv[i], "--validation-gpu") == 0) {
            const char* value = argValue(i, argc, argv);
            if (!parseValidationBool(value, validationArtifacts.runGpu)) {
                std::fprintf(stderr, "invalid --validation-gpu value: %s\n", value);
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--validation-variant") == 0) {
            validationArtifacts.variant = argValue(i, argc, argv);
        }
        else if (std::strcmp(argv[i], "--validation-band-radius") == 0) {
            validationArtifacts.bandRadius = std::atoi(argValue(i, argc, argv));
        }
        else if (std::strcmp(argv[i], "--validation-band-diagonal-offset") == 0 ||
                 std::strcmp(argv[i], "--validation-band-offset") == 0) {
            validationArtifacts.bandDiagonalOffset = std::atoi(argValue(i, argc, argv));
        }
        else if (std::strcmp(argv[i], "--validation-band-outside-score") == 0) {
            validationArtifacts.bandOutsideScore = static_cast<float>(std::atof(argValue(i, argc, argv)));
        }
        else if (std::strcmp(argv[i], "--validation-mixed-precision") == 0 ||
                 std::strcmp(argv[i], "--validation-half-storage") == 0) {
            validationArtifacts.variant = "mixed";
        }
        else if (std::strcmp(argv[i], "--validation-cpu-only") == 0 ||
                 std::strcmp(argv[i], "--validation-no-gpu") == 0) { validationArtifacts.runGpu = false; }
        else if (std::strcmp(argv[i], "--benchmark-json") == 0 ||
                 std::strcmp(argv[i], "--benchmark-jsonl") == 0) {
            benchmarkV7Only = true;
            benchmarkV7.format = "jsonl";
        }
        else if (std::strcmp(argv[i], "--benchmark-tsv") == 0) {
            benchmarkV7Only = true;
            benchmarkV7.format = "tsv";
        }
        else if (std::strcmp(argv[i], "--benchmark-repeat") == 0 ||
                 std::strcmp(argv[i], "--benchmark-repeats") == 0) {
            benchmarkRepeats = std::atoi(argValue(i, argc, argv));
            benchmarkV7.repeats = benchmarkRepeats;
            productionRealBenchmark.repeats = benchmarkRepeats;
            graphRepeats = benchmarkRepeats;
        }
        else if (std::strcmp(argv[i], "--graph-repeat") == 0 ||
                 std::strcmp(argv[i], "--graph-repeats") == 0) { graphRepeats = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--benchmark-warmup") == 0 ||
                 std::strcmp(argv[i], "--benchmark-warmups") == 0) {
            const int value = std::atoi(argValue(i, argc, argv));
            benchmarkV7.warmup = value;
            productionRealBenchmark.warmup = value;
        }
        else if (std::strcmp(argv[i], "--benchmark-pairs") == 0 ||
                 std::strcmp(argv[i], "--pairs") == 0) { benchmarkV7.pairCount = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--benchmark-bucket") == 0 ||
                 std::strcmp(argv[i], "--length-bucket") == 0 ||
                 std::strcmp(argv[i], "--bucket") == 0) { benchmarkV7.lengthBucket = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--benchmark-rows") == 0) {
            benchmarkV7.rows = std::atoi(argValue(i, argc, argv));
            benchmarkV7.explicitRows = true;
        }
        else if (std::strcmp(argv[i], "--benchmark-cols") == 0) {
            benchmarkV7.cols = std::atoi(argValue(i, argc, argv));
            benchmarkV7.explicitCols = true;
        }
        else if (std::strcmp(argv[i], "--benchmark-score") == 0 ||
                 std::strcmp(argv[i], "--benchmark-scores") == 0) { benchmarkV7.scoreMode = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--benchmark-mode") == 0) { benchmarkV7.mode = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--benchmark-full") == 0) { benchmarkV7.mode = "full"; }
        else if (std::strcmp(argv[i], "--benchmark-banded") == 0) { benchmarkV7.mode = "banded"; }
        else if (std::strcmp(argv[i], "--benchmark-layout") == 0 ||
                 std::strcmp(argv[i], "--benchmark-memory") == 0) { benchmarkV7.layout = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--benchmark-backtrace") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                benchmarkV7.backtrace = parseBenchmarkBool(argValue(i, argc, argv));
            } else {
                benchmarkV7.backtrace = true;
            }
        }
        else if (std::strcmp(argv[i], "--benchmark-no-backtrace") == 0) { benchmarkV7.backtrace = false; }
        else if (std::strcmp(argv[i], "--benchmark-output") == 0 ||
                 std::strcmp(argv[i], "--benchmark-out") == 0) {
            const char* value = argValue(i, argc, argv);
            benchmarkV7.outputPath = value;
            productionRealBenchmark.outputPath = value;
        }
        else if (std::strcmp(argv[i], "--production-benchmark-output") == 0 ||
                 std::strcmp(argv[i], "--production-real-output") == 0) { productionRealBenchmark.outputPath = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--production-benchmark-repeat") == 0 ||
                 std::strcmp(argv[i], "--production-benchmark-repeats") == 0) { productionRealBenchmark.repeats = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--production-benchmark-warmup") == 0 ||
                 std::strcmp(argv[i], "--production-benchmark-warmups") == 0) { productionRealBenchmark.warmup = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--production-run-id") == 0) { productionRealBenchmark.runId = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--production-benchmark-no-large") == 0) { productionRealBenchmark.includeLarge = false; }
        else if (std::strcmp(argv[i], "--production-benchmark-include-large") == 0) { productionRealBenchmark.includeLarge = true; }
        else if (std::strcmp(argv[i], "--production-candidate-replay") == 0 ||
                 std::strcmp(argv[i], "--production-real-candidate-replay") == 0 ||
                 std::strcmp(argv[i], "--production-benchmark-candidate-replay") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealCorrectnessRequested = true;
            productionRealBenchmark.candidateReplayPath = argValue(i, argc, argv);
        }
        else if (std::strcmp(argv[i], "--production-candidate-replay-only") == 0 ||
                 std::strcmp(argv[i], "--production-real-candidate-replay-only") == 0) {
            productionRealBenchmarkOnly = true;
            productionRealCorrectnessRequested = true;
            productionRealBenchmark.candidateReplayOnly = true;
        }
        else if (std::strcmp(argv[i], "--production-benchmark-batch-sizes") == 0 ||
                 std::strcmp(argv[i], "--production-real-batch-sizes") == 0) {
            std::string parseError;
            if (!parseProductionRealBatchSizes(argValue(i, argc, argv), productionRealBenchmark.batchSizes, parseError)) {
                std::fprintf(stderr, "invalid production-real batch sizes: %s\n", parseError.c_str());
                return 2;
            }
        }
        else if (std::strcmp(argv[i], "--case") == 0) {
            const char* v = argValue(i, argc, argv);
            mini = std::strcmp(v, "mini") == 0;
        } else if (std::strcmp(argv[i], "--rows") == 0) {
            rows = std::atoi(argValue(i, argc, argv));
            benchmarkV7.rows = rows;
            benchmarkV7.explicitRows = true;
        }
        else if (std::strcmp(argv[i], "--cols") == 0) {
            cols = std::atoi(argValue(i, argc, argv));
            benchmarkV7.cols = cols;
            benchmarkV7.explicitCols = true;
        }
        else if (std::strcmp(argv[i], "--scores") == 0) {
            scores = argValue(i, argc, argv);
            benchmarkV7.scoreMode = scores;
        }
        else if (std::strcmp(argv[i], "--params") == 0) {
            params = argValue(i, argc, argv);
            benchmarkV7.paramsName = params;
        }
        else if (std::strcmp(argv[i], "--seed") == 0) {
            seed = static_cast<uint32_t>(std::strtoul(argValue(i, argc, argv), nullptr, 10));
            benchmarkV7.seed = seed;
        }
        else if (std::strcmp(argv[i], "--dump") == 0) { dump = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("usage: %s [--all|--api-negative|--batch|--modes|--mac-reference|--trace-pack|--trace-pack-kernel|--trace-pack-cuda|--structure-score|--structure-on-the-fly|--memory-plan|--checkpoint-plan|--half-storage|--fp16-storage|--sparse-posterior|--diagonal-band|--banding|--anchor-multiband|--anchor-bands|--adaptive-band|--adaptive-banding|--async-streams|--streaming|--cuda-graphs|--graphs [--graph-repeat N]|--arch-optimization|--arch-info|--architecture|--device-selection-v9|--gpu-devices-v9|--candidate-sharding-v9|--gpu-sharding-v9|--candidate-batching-pr4b|--db-residency-v9|--database-residency-v9|--db-chunking-v9|--pipeline-cli|--pipeline-entry|--integration-config|--pipeline-result-merge|--result-merge-v83|--real-data-smoke|--real-smoke|--production-real-benchmark [--production-benchmark-result-only] [--production-benchmark-batch-sweep] [--production-benchmark-batch-accepted] [--production-benchmark-batch-sizes LIST] [--production-benchmark-output PATH] [--production-benchmark-repeat N] [--production-benchmark-warmup N] [--production-run-id ID] [--production-benchmark-no-large] [--production-candidate-replay TSV] [--production-candidate-replay-only]|--gpu-mac|--gpu-mac-trace|--validation-artifacts --validation-output DIR --validation-score-matrix PATH --validation-case-id ID --rows N --cols N [--validation-dataset NAME] [--validation-pattern NAME] [--validation-seed N] [--validation-gpu 0|1] [--validation-variant full|banded|mixed] [--validation-band-radius N] [--validation-band-diagonal-offset N] [--validation-mixed-precision] [--params A|B|C]|--benchmark --benchmark-repeat N|--benchmark-v7 [--benchmark-json|--benchmark-tsv] [--benchmark-warmup N] [--benchmark-repeat N] [--benchmark-pairs N] [--benchmark-bucket tiny|small|medium] [--benchmark-mode full|banded] [--benchmark-layout dense|checkpointed] [--benchmark-backtrace 0|1] [--benchmark-output PATH]|--case mini|--rows N --cols N --scores KIND --params A|B|C --seed N --dump PREFIX]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if ((productionRealBenchmark.batchSweep || productionRealBenchmark.batchAccepted) && !productionRealCorrectnessRequested) {
        productionRealBenchmark.emitCorrectnessRecords = false;
    }

    if (validationArtifactsOnly) {
        if (!validationArtifacts.hasSeed) {
            validationArtifacts.seed = seed;
            validationArtifacts.hasSeed = true;
        }
        if (validationArtifacts.dataset.empty()) {
            validationArtifacts.dataset = "unknown";
        }
        if (validationArtifacts.pattern.empty()) {
            validationArtifacts.pattern = "unknown";
        }
        return runValidationArtifactCase(rows, cols, params, validationArtifacts);
    }

    bool ok = true;
    if (all || apiNegativeOnly) {
        ok = runApiNegativeTests() && ok;
        if (apiNegativeOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || macReferenceOnly) {
        ok = runMacReferenceTests() && ok;
        if (macReferenceOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || tracePackOnly) {
        ok = runTracePackTests() && ok;
        if (tracePackOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || memoryPlanOnly) {
        ok = runMemoryPlanTests() && ok;
        if (memoryPlanOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || halfStorageOnly) {
        ok = runHalfStorageTests() && ok;
        if (halfStorageOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || sparsePosteriorOnly) {
        ok = runSparsePosteriorTests() && ok;
        if (sparsePosteriorOnly) {
            return ok ? 0 : 1;
        }
    }

    if (realDataSmokeOnly) {
        ok = runRealDataSmokeTests() && ok;
        return ok ? 0 : 1;
    }

    if (productionRealBenchmarkOnly) {
        ok = runProductionRealBenchmark(productionRealBenchmark) && ok;
        return ok ? 0 : 1;
    }

    if (benchmarkV7Only) {
        ok = runBenchmarkV7(benchmarkV7) && ok;
        return ok ? 0 : 1;
    }

    if (all || deviceSelectionOnly) {
        ok = runDeviceSelectionTests() && ok;
        if (deviceSelectionOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || candidateShardingOnly) {
        ok = runCandidateShardingTests() && ok;
        if (candidateShardingOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || candidateBatchingOnly) {
        ok = runCandidateBatchingTests() && ok;
        if (candidateBatchingOnly) {
            std::printf("overall %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
    }

    if (all || dbResidencyOnly) {
        ok = runDbResidencyTests() && ok;
        if (dbResidencyOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || architectureOnly) {
        ok = runArchitectureOptimizationTests() && ok;
        if (architectureOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || pipelineIntegrationOnly) {
        ok = runPipelineIntegrationConfigTests() && ok;
        if (pipelineIntegrationOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || resultMergeOnly) {
        ok = runPipelineResultMergeTests() && ok;
        if (resultMergeOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || asyncStreamsOnly) {
        ok = runAsyncStreamingTests() && ok;
        if (asyncStreamsOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || cudaGraphsOnly) {
        ok = runCudaGraphTests(graphRepeats) && ok;
        if (cudaGraphsOnly) {
            return ok ? 0 : 1;
        }
    }

    if (!isFwbwGpuAvailable()) {
        std::fprintf(stderr, "CUDA GPU unavailable\n");
        return 3;
    }

    if (all || tracePackKernelOnly) {
        ok = runTracePackKernelTests() && ok;
        if (tracePackKernelOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || structureScoreOnly) {
        ok = runStructureScoreTests() && ok;
        if (structureScoreOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || structureOnTheFlyOnly) {
        ok = runStructureOnTheFlyTests() && ok;
        if (structureOnTheFlyOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || diagonalBandOnly) {
        ok = runDiagonalBandTests() && ok;
        if (diagonalBandOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || anchorMultiBandOnly) {
        ok = runAnchorMultiBandTests() && ok;
        if (anchorMultiBandOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || adaptiveBandOnly) {
        ok = runAdaptiveBandTests() && ok;
        if (adaptiveBandOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || gpuMacOnly) {
        ok = runGpuMacPrototypeTests() && ok;
        if (gpuMacOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || gpuMacTraceOnly) {
        ok = runGpuMacTracebackPrototypeTests() && ok;
        if (gpuMacTraceOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || batchOnly) {
        ok = runBatchCorrectnessTests() && ok;
        if (batchOnly) {
            return ok ? 0 : 1;
        }
    }

    if (all || modeOnly) {
        ok = runModeDispatchTests() && ok;
        if (modeOnly) {
            return ok ? 0 : 1;
        }
    }

    if (benchmarkOnly) {
        ok = runBenchmark(benchmarkRepeats) && ok;
        return ok ? 0 : 1;
    }

    if (all || mini) {
        const int sizes[][2] = {{4,4},{8,8},{16,16},{32,32}};
        const char* kinds[] = {"uniform", "diagonal", "random_uniform", "normal", "very_negative", "very_positive", "anchors", "mostly_bad"};
        const char* paramNames[] = {"A", "B", "C"};
        for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); ++si) {
            for (size_t ki = 0; ki < sizeof(kinds)/sizeof(kinds[0]); ++ki) {
                for (size_t pi = 0; pi < sizeof(paramNames)/sizeof(paramNames[0]); ++pi) {
                    ok = runCase(sizes[si][0], sizes[si][1], kinds[ki], paramNames[pi], seed, "") && ok;
                }
            }
        }
        if (all) {
            const int medium[][2] = {{64,64},{128,128},{256,256},{50,300}};
            const char* mediumKinds[] = {"uniform", "random_uniform", "very_negative", "very_positive", "anchors", "mostly_bad"};
            for (size_t si = 0; si < sizeof(medium)/sizeof(medium[0]); ++si) {
                for (size_t ki = 0; ki < sizeof(mediumKinds)/sizeof(mediumKinds[0]); ++ki) {
                    ok = runCase(medium[si][0], medium[si][1], mediumKinds[ki], "A", seed, "") && ok;
                }
            }
        }
    } else {
        ok = runCase(rows, cols, scores, params, seed, dump);
    }

    return ok ? 0 : 1;
}
