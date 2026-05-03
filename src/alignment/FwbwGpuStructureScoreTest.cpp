#include "FwbwGpu.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

bool expectStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("structure-score-cpu %s status=%d(%s) expected=%d(%s) %s\n",
                name,
                static_cast<int>(got), fwbwGpuStatusMessage(got),
                static_cast<int>(expected), fwbwGpuStatusMessage(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

bool expectFloat(const char* name, float got, float expected) {
    const bool pass = std::fabs(static_cast<double>(got) - static_cast<double>(expected)) <= 1e-6;
    std::printf("structure-score-cpu %s got=%.9g expected=%.9g %s\n",
                name, got, expected, pass ? "PASS" : "FAIL");
    return pass;
}

FwbwGpuDiagonalBand makeBand(FwbwGpuDiagonalBandMode mode, int32_t diagonalOffset, int32_t radius, float outsideScore) {
    FwbwGpuDiagonalBand band;
    band.mode = static_cast<int32_t>(mode);
    band.diagonalOffset = diagonalOffset;
    band.radius = radius;
    band.outsideScore = outsideScore;
    return band;
}

FwbwGpuStructureDb makeAosDb(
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

FwbwGpuStructureDb makeSoaDb(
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

bool runFormulaAndMissingTest() {
    const std::vector<FwbwGpuFloat4> targetCa = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 2.0f, 2.0f, 0.0f},
        {3.0f, 3.0f, 3.0f, 0.0f}
    };
    const std::vector<uint32_t> targetOffsets = {0};
    const std::vector<uint32_t> targetLengths = {3};
    const std::vector<uint8_t> targetMask = {1, 1, 0};
    const FwbwGpuStructureDb target = makeAosDb(targetCa, targetOffsets, targetLengths, &targetMask);

    const std::vector<float> queryX = {0.0f, 2.0f};
    const std::vector<float> queryY = {0.0f, 0.0f};
    const std::vector<float> queryZ = {0.0f, 0.0f};
    const std::vector<uint32_t> queryOffsets = {0};
    const std::vector<uint32_t> queryLengths = {2};
    const FwbwGpuStructureDb query = makeSoaDb(queryX, queryY, queryZ, queryOffsets, queryLengths, nullptr);

    FwbwGpuStructureScoreParams params;
    params.bias = 2.0f;
    params.distanceScale = 0.5f;
    params.missingScore = -99.0f;

    std::vector<float> out(3U * 4U, 1234.0f);
    bool ok = expectStatus(
        "formula-status",
        computeFwbwGpuStructureScoreMatrixCpu(target, query, 0, 0, params, out.data(), 4),
        FwbwGpuStatus::Ok
    );
    ok = expectFloat("r0c0", out[0], 2.0f) && ok;
    ok = expectFloat("r0c1", out[1], 0.0f) && ok;
    ok = expectFloat("r1c0", out[4], -2.5f) && ok;
    ok = expectFloat("r1c1", out[5], -2.5f) && ok;
    ok = expectFloat("masked-r2c0", out[8], -99.0f) && ok;
    ok = expectFloat("masked-r2c1", out[9], -99.0f) && ok;
    ok = expectFloat("stride-padding-preserved", out[2], 1234.0f) && ok;
    return ok;
}

bool runNonFiniteCoordinateTest() {
    const std::vector<FwbwGpuFloat4> targetCa = {
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    const std::vector<uint32_t> targetOffsets = {0};
    const std::vector<uint32_t> targetLengths = {1};
    const FwbwGpuStructureDb target = makeAosDb(targetCa, targetOffsets, targetLengths, nullptr);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> queryX = {nan};
    const std::vector<float> queryY = {0.0f};
    const std::vector<float> queryZ = {0.0f};
    const std::vector<uint32_t> queryOffsets = {0};
    const std::vector<uint32_t> queryLengths = {1};
    const FwbwGpuStructureDb query = makeSoaDb(queryX, queryY, queryZ, queryOffsets, queryLengths, nullptr);

    FwbwGpuStructureScoreParams params;
    params.bias = 2.0f;
    params.distanceScale = 0.5f;
    params.missingScore = -7.0f;

    float out = 0.0f;
    bool ok = expectStatus(
        "nonfinite-status",
        computeFwbwGpuStructureScoreMatrixCpu(target, query, 0, 0, params, &out, 1),
        FwbwGpuStatus::Ok
    );
    ok = expectFloat("nonfinite-missing-score", out, -7.0f) && ok;
    return ok;
}

bool runInvalidInputTest() {
    const std::vector<FwbwGpuFloat4> ca = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f}
    };
    const std::vector<uint32_t> offsets = {0};
    const std::vector<uint32_t> lengths = {2};
    FwbwGpuStructureDb db = makeAosDb(ca, offsets, lengths, nullptr);
    FwbwGpuStructureScoreParams params;
    params.bias = 1.0f;
    params.distanceScale = 1.0f;
    params.missingScore = -1.0f;
    std::vector<float> out(4, 0.0f);

    bool ok = true;
    ok = expectStatus("null-output", computeFwbwGpuStructureScoreMatrixCpu(db, db, 0, 0, params, nullptr, 2), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectStatus("small-stride", computeFwbwGpuStructureScoreMatrixCpu(db, db, 0, 0, params, out.data(), 1), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectStatus("bad-target-index", computeFwbwGpuStructureScoreMatrixCpu(db, db, 1, 0, params, out.data(), 2), FwbwGpuStatus::InvalidInput) && ok;

    params.bias = std::numeric_limits<float>::infinity();
    ok = expectStatus("nonfinite-param", computeFwbwGpuStructureScoreMatrixCpu(db, db, 0, 0, params, out.data(), 2), FwbwGpuStatus::InvalidInput) && ok;

    params.bias = 1.0f;
    db.caAos = nullptr;
    ok = expectStatus("invalid-db", computeFwbwGpuStructureScoreMatrixCpu(db, db, 0, 0, params, out.data(), 2), FwbwGpuStatus::InvalidInput) && ok;
#ifndef HAVE_CUDA
    db.caAos = ca.data();
    FwbwGpuParams fwbwParams;
    fwbwParams.gapOpen = -10.0f;
    fwbwParams.gapExtend = -1.0f;
    fwbwParams.temperature = 1.0f;
    fwbwParams.mact = 0.0f;
    fwbwParams.blockLength = 16;
    fwbwParams.backtraceMode = 0;
    fwbwParams.simdFloatWidth = 8;
    FwbwGpuResult result;
    ok = expectStatus(
        "onthefly-cuda-unavailable",
        runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
            fwbwParams,
            db,
            db,
            0,
            0,
            params,
            out.data(),
            out.size(),
            &result
        ),
        FwbwGpuStatus::CudaUnavailable
    ) && ok;
    ok = (result.status == static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable)) && ok;

    FwbwGpuDiagonalBand band = makeBand(FwbwGpuDiagonalBandMode::Single, 0, 1, -80.0f);
    FwbwGpuPair pair;
    pair.pairId = 7;
    pair.rowLen = 2;
    pair.colLen = 2;
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    ok = expectStatus(
        "diagonal-band-cuda-unavailable",
        runFwbwGpuForwardBackwardBandedPrototype(
            fwbwParams,
            pair,
            out.data(),
            out.size(),
            band,
            out.data(),
            out.size(),
            &result,
            nullptr
        ),
        FwbwGpuStatus::CudaUnavailable
    ) && ok;
    ok = (result.status == static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable)) && ok;
#endif
    return ok;
}

bool runDiagonalBandCpuTest() {
    bool ok = true;
    FwbwGpuDiagonalBand band = makeBand(FwbwGpuDiagonalBandMode::Single, 1, 1, -80.0f);
    FwbwGpuDiagonalBandInfo info;
    ok = expectStatus("diagonal-band-validate", validateFwbwGpuDiagonalBand(3, 5, band, &info), FwbwGpuStatus::Ok) && ok;
    ok = (info.fullCells == 15 && info.activeCells == 9 && info.firstActiveRow == 0 && info.lastActiveRow == 3 - 1) && ok;

    FwbwGpuDiagonalBandRowRange range;
    ok = expectStatus("diagonal-band-row0", getFwbwGpuDiagonalBandRowRange(3, 5, band, 0, &range), FwbwGpuStatus::Ok) && ok;
    ok = (range.colBegin == 0 && range.colEnd == 3) && ok;
    ok = expectStatus("diagonal-band-row2", getFwbwGpuDiagonalBandRowRange(3, 5, band, 2, &range), FwbwGpuStatus::Ok) && ok;
    ok = (range.colBegin == 2 && range.colEnd == 5) && ok;
    ok = (isFwbwGpuDiagonalBandCellActive(3, 5, band, 2, 4) == 1 &&
          isFwbwGpuDiagonalBandCellActive(3, 5, band, 2, 1) == 0) && ok;

    const std::vector<float> input = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
        6.0f, 7.0f, 8.0f, 9.0f, 10.0f,
        11.0f, 12.0f, 13.0f, 14.0f, 15.0f
    };
    std::vector<float> masked(input.size(), 0.0f);
    ok = expectStatus(
        "diagonal-band-mask",
        prepareFwbwGpuDiagonalBandMaskedScoresCpu(input.data(), 3, 5, 5, band, masked.data(), 5, &info),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = expectFloat("diagonal-band-active-kept", masked[2], 3.0f) && ok;
    ok = expectFloat("diagonal-band-outside-sentinel", masked[4], -80.0f) && ok;
    ok = expectFloat("diagonal-band-row2-active", masked[14], 15.0f) && ok;
    ok = expectFloat("diagonal-band-row2-outside", masked[11], -80.0f) && ok;

    FwbwGpuParams fwbwParams;
    fwbwParams.gapOpen = -10.0f;
    fwbwParams.gapExtend = -1.0f;
    fwbwParams.temperature = 1.0f;
    fwbwParams.mact = 0.0f;
    fwbwParams.blockLength = 16;
    fwbwParams.backtraceMode = 0;
    fwbwParams.simdFloatWidth = 8;
    FwbwGpuPair pair;
    pair.pairId = 3;
    pair.rowLen = 3;
    pair.colLen = 5;
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    std::vector<float> skipped(input.size(), -1.0f);
    FwbwGpuResult skippedResult;
    ok = expectStatus(
        "diagonal-band-skipped-cpu-ref",
        computeFwbwGpuDiagonalBandSkippedReferenceCpu(
            fwbwParams,
            pair,
            input.data(),
            input.size(),
            band,
            skipped.data(),
            skipped.size(),
            &skippedResult,
            &info
        ),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (skippedResult.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
          skipped[4] == 0.0f &&
          skipped[11] == 0.0f &&
          skippedResult.maxP > 0.0f) && ok;

    FwbwGpuDiagonalBand disabled = makeBand(FwbwGpuDiagonalBandMode::Disabled, 100, -1, -1.0f);
    ok = expectStatus("diagonal-band-disabled", validateFwbwGpuDiagonalBand(3, 5, disabled, &info), FwbwGpuStatus::Ok) && ok;
    ok = (info.activeCells == info.fullCells && info.activeCellRatio == 1.0) && ok;
    ok = expectStatus(
        "diagonal-band-skipped-disabled",
        computeFwbwGpuDiagonalBandSkippedReferenceCpu(
            fwbwParams,
            pair,
            input.data(),
            input.size(),
            disabled,
            skipped.data(),
            skipped.size(),
            &skippedResult,
            nullptr
        ),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;

    FwbwGpuDiagonalBand invalid = makeBand(FwbwGpuDiagonalBandMode::Single, 100, 0, -80.0f);
    ok = expectStatus("diagonal-band-empty", validateFwbwGpuDiagonalBand(3, 5, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeBand(FwbwGpuDiagonalBandMode::Single, 0, -1, -80.0f);
    ok = expectStatus("diagonal-band-negative-radius", validateFwbwGpuDiagonalBand(3, 5, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeBand(FwbwGpuDiagonalBandMode::Single, 0, 1, std::numeric_limits<float>::quiet_NaN());
    ok = expectStatus("diagonal-band-nan-outside", validateFwbwGpuDiagonalBand(3, 5, invalid, &info), FwbwGpuStatus::InvalidInput) && ok;
    invalid = makeBand(static_cast<FwbwGpuDiagonalBandMode>(9), 0, 1, -80.0f);
    ok = expectStatus("diagonal-band-unsupported-mode", validateFwbwGpuDiagonalBand(3, 5, invalid, &info), FwbwGpuStatus::UnsupportedMode) && ok;
    std::printf("diagonal-band-cpu note=V5.1 masked-score semantics plus V5.1b skipped-cell CPU reference; no anchors/adaptive/production dispatch %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = runFormulaAndMissingTest() && ok;
    ok = runNonFiniteCoordinateTest() && ok;
    ok = runInvalidInputTest() && ok;
    ok = runDiagonalBandCpuTest() && ok;
    std::printf("structure-score-cpu tests %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
