#ifndef FWBW_MAC_H
#define FWBW_MAC_H

#include <cstdint>
#include <string>

enum class FwbwMacStatus : int32_t {
    Ok = 0,
    InvalidInput = 1,
    UnsupportedMode = 2
};

enum class FwbwMacMode : int32_t {
    Local = 1,
    SemiGlobal = 2,
    Global = 3
};

struct FwbwMacInput {
    const float* posterior;        // Dense row-major P matrix.
    int32_t rows;                  // Target length / rows.
    int32_t cols;                  // Query length / columns.
    uint64_t stride;               // Row-major stride in floats; 0 selects cols.
    float mact;
    int32_t mode;                  // FwbwMacMode as int32_t.
    const unsigned char* rowSeq;   // Optional target symbols for identity count.
    const unsigned char* colSeq;   // Optional query symbols for identity count.
};

struct FwbwMacResult {
    FwbwMacStatus status;
    float posteriorMax;
    float score;
    int32_t qStart;
    int32_t qEnd;
    int32_t tStart;
    int32_t tEnd;
    float qCov;
    float tCov;
    int32_t identicalAACnt;
    int32_t cigarLen;
    std::string cigar;
};

const char* fwbwMacStatusMessage(FwbwMacStatus status);

// CPU MAC-DP/backtrace reference used by FwBwAligner and future GPU MAC checks.
// Tie-breaking intentionally mirrors the historical FwBwAligner logic:
// STOP vs M ties choose M; I/D replace the current best only on strict greater.
FwbwMacStatus computeFwbwMacAlignmentCpu(const FwbwMacInput& input, FwbwMacResult* result);

#endif // FWBW_MAC_H
