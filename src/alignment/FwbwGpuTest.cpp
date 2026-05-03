#include "Fwbw.h"
#include "FwbwGpu.h"
#include "Parameters.h"
#include "simd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

const char* binary_name = "fwbw_gpu_baseline_test";
const char* index_version_compatible = "16";
DEFAULT_PARAMETER_SINGLETON_INIT

static const double kAbsTolerance = 2e-4;
static const double kRelTolerance = 1e-3;
static const double kRelEps = 1e-6;
static const double kMaxPDiffTolerance = 2e-4;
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
    return ok;
}

int main(int argc, char** argv) {
    int rows = 17;
    int cols = 33;
    std::string scores = "diagonal";
    std::string params = "A";
    std::string dump;
    uint32_t seed = 42;
    bool all = false;
    bool mini = false;
    bool apiNegativeOnly = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all") == 0) { all = true; }
        else if (std::strcmp(argv[i], "--api-negative") == 0) { apiNegativeOnly = true; }
        else if (std::strcmp(argv[i], "--case") == 0) {
            const char* v = argValue(i, argc, argv);
            mini = std::strcmp(v, "mini") == 0;
        } else if (std::strcmp(argv[i], "--rows") == 0) { rows = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--cols") == 0) { cols = std::atoi(argValue(i, argc, argv)); }
        else if (std::strcmp(argv[i], "--scores") == 0) { scores = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--params") == 0) { params = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--seed") == 0) { seed = static_cast<uint32_t>(std::strtoul(argValue(i, argc, argv), nullptr, 10)); }
        else if (std::strcmp(argv[i], "--dump") == 0) { dump = argValue(i, argc, argv); }
        else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("usage: %s [--all|--api-negative|--case mini|--rows N --cols N --scores KIND --params A|B|C --seed N --dump PREFIX]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    bool ok = true;
    if (all || apiNegativeOnly) {
        ok = runApiNegativeTests() && ok;
        if (apiNegativeOnly) {
            return ok ? 0 : 1;
        }
    }

    if (!isFwbwGpuAvailable()) {
        std::fprintf(stderr, "CUDA GPU unavailable\n");
        return 3;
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
