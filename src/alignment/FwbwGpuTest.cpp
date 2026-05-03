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
    int nanCount = 0;
    int infCount = 0;
    int worstI = 0;
    int worstJ = 0;
    float worstCpu = 0.0f;
    float worstGpu = 0.0f;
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
                v = uni(rng);
            } else if (kind == "normal") {
                v = norm(rng);
            } else if (kind == "anchors") {
                v = -2.0f;
                if ((i == j) || ((i * 7 + j * 11) % 37 == 0)) {
                    v = 2.0f;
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
    out.status = runFwbwGpuBaseline(params, &pair, 1, scaledScore.data(), out.prob.data(), &out.result);
    return out;
}

static DiffStats compareMatrices(const std::vector<float>& cpu, const std::vector<float>& gpu, int rows, int cols) {
    DiffStats stats;
    double sumAbs = 0.0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * cols + j;
            const float c = cpu[idx];
            const float g = gpu[idx];
            if (std::isnan(g)) { stats.nanCount++; }
            if (std::isinf(g)) { stats.infCount++; }
            const double absDiff = std::abs(static_cast<double>(c) - static_cast<double>(g));
            const double relDiff = (std::abs(c) > 1e-6f) ? absDiff / std::abs(static_cast<double>(c)) : 0.0;
            sumAbs += absDiff;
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
    return stats;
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
    const double maxPDiff = std::abs(static_cast<double>(cpu.maxP) - static_cast<double>(gpu.result.maxP));
    const bool pass = gpu.status == FwbwGpuStatus::Ok &&
                      gpu.result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
                      diff.nanCount == 0 && diff.infCount == 0 &&
                      diff.maxAbs <= 2e-4 &&
                      diff.maxRel <= 1e-3 &&
                      maxPDiff <= 2e-4;

    std::printf("case rows=%d cols=%d scores=%s params=%s seed=%u\n", rows, cols, scoreKind.c_str(), paramName.c_str(), seed);
    std::printf("status=%s gpuWrapper=%d gpuResult=%d maxAbs=%.9g maxRel=%.9g meanAbs=%.9g maxP_cpu=%.9g maxP_gpu=%.9g maxPdiff=%.9g worst=(%d,%d cpu=%.9g gpu=%.9g)\n%s\n",
                pass ? "OK" : "FAIL",
                static_cast<int>(gpu.status), gpu.result.status,
                diff.maxAbs, diff.maxRel, diff.meanAbs,
                cpu.maxP, gpu.result.maxP, maxPDiff,
                diff.worstI, diff.worstJ, diff.worstCpu, diff.worstGpu,
                pass ? "PASS" : "FAIL");

    if (!pass || !dumpPrefix.empty()) {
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

int main(int argc, char** argv) {
    int rows = 17;
    int cols = 33;
    std::string scores = "diagonal";
    std::string params = "A";
    std::string dump;
    uint32_t seed = 42;
    bool all = false;
    bool mini = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all") == 0) { all = true; }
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
            std::printf("usage: %s [--all|--case mini|--rows N --cols N --scores KIND --params A|B|C --seed N --dump PREFIX]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (!isFwbwGpuAvailable()) {
        std::fprintf(stderr, "CUDA GPU unavailable\n");
        return 3;
    }

    bool ok = true;
    if (all || mini) {
        const int sizes[][2] = {{1,1},{1,5},{5,1},{2,2},{4,7},{7,4},{15,15},{16,16},{17,17},{31,33}};
        const char* kinds[] = {"constant0", "constant-1", "diagonal", "uniform", "normal", "anchors"};
        const char* paramNames[] = {"A", "B", "C"};
        for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); ++si) {
            for (size_t ki = 0; ki < sizeof(kinds)/sizeof(kinds[0]); ++ki) {
                for (size_t pi = 0; pi < sizeof(paramNames)/sizeof(paramNames[0]); ++pi) {
                    ok = runCase(sizes[si][0], sizes[si][1], kinds[ki], paramNames[pi], seed, "") && ok;
                }
            }
        }
        if (all) {
            const int medium[][2] = {{64,64},{96,128},{128,128},{200,200},{320,320}};
            for (size_t si = 0; si < sizeof(medium)/sizeof(medium[0]); ++si) {
                ok = runCase(medium[si][0], medium[si][1], "diagonal", "A", seed, "") && ok;
                ok = runCase(medium[si][0], medium[si][1], "uniform", "A", seed, "") && ok;
            }
        }
    } else {
        ok = runCase(rows, cols, scores, params, seed, dump);
    }

    return ok ? 0 : 1;
}
