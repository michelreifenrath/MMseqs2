#include "FwbwMac.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

enum MacStates : uint8_t {
    MAC_STOP = 0,
    MAC_M = 1,
    MAC_I = 2,
    MAC_D = 3
};

float macCov(int32_t startPos, int32_t endPos, int32_t len) {
    if (len <= 0 || startPos < 0 || endPos < 0) {
        return 0.0f;
    }
    const int32_t lo = std::min(startPos, endPos);
    const int32_t hi = std::min(len, std::max(startPos, endPos));
    return static_cast<float>(hi - lo + 1) / static_cast<float>(len);
}

void clearResult(FwbwMacResult& result, FwbwMacStatus status) {
    result.status = status;
    result.posteriorMax = 0.0f;
    result.score = -std::numeric_limits<float>::max();
    result.qStart = 0;
    result.qEnd = -1;
    result.tStart = 0;
    result.tEnd = -1;
    result.qCov = 0.0f;
    result.tCov = 0.0f;
    result.identicalAACnt = 0;
    result.cigarLen = 0;
    result.cigar.clear();
}

bool isSupportedMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwMacMode::Local) ||
           mode == static_cast<int32_t>(FwbwMacMode::SemiGlobal) ||
           mode == static_cast<int32_t>(FwbwMacMode::Global);
}

uint8_t bestMacState(float& out, float stopTerm, float matchTerm, float insertTerm, float deleteTerm) {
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

float posteriorAt(const FwbwMacInput& input, int32_t row, int32_t col) {
    const uint64_t stride = input.stride == 0 ? static_cast<uint64_t>(input.cols) : input.stride;
    return input.posterior[static_cast<uint64_t>(row) * stride + static_cast<uint64_t>(col)];
}

} // namespace

const char* fwbwMacStatusMessage(FwbwMacStatus status) {
    switch (status) {
        case FwbwMacStatus::Ok: return "ok";
        case FwbwMacStatus::InvalidInput: return "invalid FwBw MAC input";
        case FwbwMacStatus::UnsupportedMode: return "unsupported FwBw MAC mode";
    }
    return "unknown FwBw MAC status";
}

FwbwMacStatus computeFwbwMacAlignmentCpu(const FwbwMacInput& input, FwbwMacResult* output) {
    if (output == nullptr) {
        return FwbwMacStatus::InvalidInput;
    }
    FwbwMacResult& result = *output;
    clearResult(result, FwbwMacStatus::InvalidInput);

    if (input.posterior == nullptr || input.rows <= 0 || input.cols <= 0 ||
        (input.stride != 0 && input.stride < static_cast<uint64_t>(input.cols)) ||
        !std::isfinite(input.mact)) {
        return FwbwMacStatus::InvalidInput;
    }
    if (!isSupportedMode(input.mode)) {
        clearResult(result, FwbwMacStatus::UnsupportedMode);
        return FwbwMacStatus::UnsupportedMode;
    }

    const int32_t rows = input.rows;
    const int32_t cols = input.cols;
    std::vector<float> prev(static_cast<size_t>(cols) + 1, 0.0f);
    std::vector<float> curr(static_cast<size_t>(cols) + 1, 0.0f);
    std::vector<uint8_t> bt((static_cast<size_t>(rows) + 1) * (static_cast<size_t>(cols) + 1), MAC_STOP);

    float posteriorMax = 0.0f;
    for (int32_t i = 0; i < rows; ++i) {
        for (int32_t j = 0; j < cols; ++j) {
            const float p = posteriorAt(input, i, j);
            if (!std::isfinite(p)) {
                clearResult(result, FwbwMacStatus::InvalidInput);
                return FwbwMacStatus::InvalidInput;
            }
            posteriorMax = std::max(posteriorMax, p);
        }
    }

    if (input.mode == static_cast<int32_t>(FwbwMacMode::Global)) {
        std::fill(prev.begin(), prev.end(), -std::numeric_limits<float>::max());
        prev[0] = 0.0f;
        curr[0] = -std::numeric_limits<float>::max();
    }

    int32_t maxI = 0;
    int32_t maxJ = 0;
    float score = -std::numeric_limits<float>::max();

    for (int32_t i = 1; i <= rows; ++i) {
        if (input.mode == static_cast<int32_t>(FwbwMacMode::Global)) {
            curr[0] = -std::numeric_limits<float>::max();
        } else {
            curr[0] = 0.0f;
        }
        for (int32_t j = 1; j <= cols; ++j) {
            const float p = posteriorAt(input, i - 1, j - 1);
            const float stopTerm = p - input.mact;
            const float matchTerm = prev[static_cast<size_t>(j - 1)] + p - input.mact;
            const float deleteTerm = prev[static_cast<size_t>(j)] - 0.5f * input.mact;
            const float insertTerm = curr[static_cast<size_t>(j - 1)] - 0.5f * input.mact;
            uint8_t state = bestMacState(curr[static_cast<size_t>(j)], stopTerm, matchTerm, insertTerm, deleteTerm);
            bt[static_cast<size_t>(i) * (static_cast<size_t>(cols) + 1) + static_cast<size_t>(j)] = state;

            if (input.mode == static_cast<int32_t>(FwbwMacMode::Local)) {
                if (curr[static_cast<size_t>(j)] > score) {
                    maxI = i;
                    maxJ = j;
                    score = curr[static_cast<size_t>(j)];
                }
            } else if (input.mode == static_cast<int32_t>(FwbwMacMode::SemiGlobal)) {
                if ((i == rows || j == cols) && curr[static_cast<size_t>(j)] > score) {
                    maxI = i;
                    maxJ = j;
                    score = curr[static_cast<size_t>(j)];
                }
            }
        }
        std::swap(prev, curr);
    }

    if (input.mode == static_cast<int32_t>(FwbwMacMode::Global)) {
        maxI = rows;
        maxJ = cols;
        score = prev[static_cast<size_t>(cols)];
    }

    result.status = FwbwMacStatus::Ok;
    result.posteriorMax = posteriorMax;
    result.score = score;
    result.qEnd = maxJ - 1;
    result.tEnd = maxI - 1;
    result.qStart = maxJ;
    result.tStart = maxI;
    result.cigar.reserve(static_cast<size_t>(rows) + static_cast<size_t>(cols));

    uint32_t identical = 0;
    bool exitLoop = false;
    while (maxI > 0 && maxJ > 0 && !exitLoop) {
        const uint8_t state = bt[static_cast<size_t>(maxI) * (static_cast<size_t>(cols) + 1) + static_cast<size_t>(maxJ)];
        switch (state) {
            case MAC_M:
                --maxI;
                --maxJ;
                result.qStart = maxJ;
                result.tStart = maxI;
                result.cigar.push_back('M');
                if (input.rowSeq != nullptr && input.colSeq != nullptr && input.rowSeq[maxI] == input.colSeq[maxJ]) {
                    ++identical;
                }
                break;
            case MAC_I:
                --maxJ;
                result.cigar.push_back('I');
                break;
            case MAC_D:
                --maxI;
                result.cigar.push_back('D');
                break;
            default:
                exitLoop = true;
                break;
        }
    }
    while (!result.cigar.empty() && result.cigar.back() != 'M') {
        result.cigar.pop_back();
    }
    std::reverse(result.cigar.begin(), result.cigar.end());
    result.cigarLen = static_cast<int32_t>(result.cigar.length());
    result.identicalAACnt = static_cast<int32_t>(identical);
    result.qCov = macCov(result.qStart, result.qEnd, cols);
    result.tCov = macCov(result.tStart, result.tEnd, rows);
    return FwbwMacStatus::Ok;
}
