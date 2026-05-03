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

FwbwGpuAnchor makeAnchor(int32_t row, int32_t col, int32_t rowRadius, int32_t radius) {
    FwbwGpuAnchor anchor;
    anchor.row = row;
    anchor.col = col;
    anchor.rowRadius = rowRadius;
    anchor.radius = radius;
    return anchor;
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

bool runAnchorMultiBandCpuTest() {
    bool ok = true;
    const std::vector<FwbwGpuAnchor> unsorted = {
        makeAnchor(4, 7, 1, 1),
        makeAnchor(1, 1, 1, 1)
    };
    std::vector<FwbwGpuAnchorMultiBandRange> ranges(32);
    FwbwGpuAnchorMultiBandInfo info;
    ok = expectStatus(
        "anchor-multiband-prepare-unsorted",
        prepareFwbwGpuAnchorMultiBandRangesCpu(6, 9, unsorted.data(), static_cast<int32_t>(unsorted.size()), 32, ranges.data(), static_cast<int32_t>(ranges.size()), &info),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (info.fullCells == 54 &&
          info.activeBandCells == 16 &&
          info.rangeCount == 6 &&
          info.rawSegmentCount == 6 &&
          info.firstActiveRow == 0 &&
          info.lastActiveRow == 5 &&
          info.fallbackReason == static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::None)) && ok;
    ok = (ranges[0].row == 0 && ranges[0].colBegin == 0 && ranges[0].colEnd == 2 &&
          ranges[3].row == 3 && ranges[3].colBegin == 5 && ranges[3].colEnd == 8) && ok;
    ok = (isFwbwGpuAnchorMultiBandCellActive(6, 9, ranges.data(), info.rangeCount, 4, 7) == 1 &&
          isFwbwGpuAnchorMultiBandCellActive(6, 9, ranges.data(), info.rangeCount, 2, 7) == 0) && ok;

    const std::vector<FwbwGpuAnchor> overlapping = {
        makeAnchor(2, 2, 0, 1),
        makeAnchor(2, 4, 0, 1)
    };
    ok = expectStatus(
        "anchor-multiband-overlap-merge",
        prepareFwbwGpuAnchorMultiBandRangesCpu(5, 7, overlapping.data(), static_cast<int32_t>(overlapping.size()), 32, ranges.data(), static_cast<int32_t>(ranges.size()), &info),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (info.rawSegmentCount == 2 && info.rangeCount == 1 && info.mergedSegments == 1 &&
          ranges[0].row == 2 && ranges[0].colBegin == 1 && ranges[0].colEnd == 6) && ok;

    const std::vector<FwbwGpuAnchor> fragmented = {
        makeAnchor(0, 0, 0, 0),
        makeAnchor(1, 3, 0, 0),
        makeAnchor(2, 0, 0, 0)
    };
    ok = expectStatus(
        "anchor-multiband-too-fragmented",
        prepareFwbwGpuAnchorMultiBandRangesCpu(4, 4, fragmented.data(), static_cast<int32_t>(fragmented.size()), 2, ranges.data(), 2, &info),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;
    ok = (info.rangeCount == 3 &&
          info.fallbackReason == static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges)) && ok;

    std::vector<float> score(4U * 4U, 0.25f);
    FwbwGpuParams fwbwParams;
    fwbwParams.gapOpen = -10.0f;
    fwbwParams.gapExtend = -1.0f;
    fwbwParams.temperature = 1.0f;
    fwbwParams.mact = 0.0f;
    fwbwParams.blockLength = 16;
    fwbwParams.backtraceMode = 0;
    fwbwParams.simdFloatWidth = 8;
    FwbwGpuPair pair;
    pair.pairId = 9;
    pair.rowLen = 4;
    pair.colLen = 4;
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    const std::vector<FwbwGpuAnchor> diag = {makeAnchor(1, 1, 4, 1)};
    ok = expectStatus(
        "anchor-multiband-diag-prepare",
        prepareFwbwGpuAnchorMultiBandRangesCpu(4, 4, diag.data(), 1, 32, ranges.data(), static_cast<int32_t>(ranges.size()), &info),
        FwbwGpuStatus::Ok
    ) && ok;
    const int32_t diagRangeCount = info.rangeCount;
    std::vector<float> prob(score.size(), -1.0f);
    FwbwGpuResult result;
    ok = expectStatus(
        "anchor-multiband-cpu-ref",
        computeFwbwGpuAnchorMultiBandReferenceCpu(
            fwbwParams,
            pair,
            score.data(),
            score.size(),
            ranges.data(),
            diagRangeCount,
            prob.data(),
            prob.size(),
            &result,
            &info
        ),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (result.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
          prob[3] == 0.0f &&
          result.maxP > 0.0f) && ok;

    FwbwGpuAnchor invalid = makeAnchor(99, 0, 0, 0);
    ok = expectStatus(
        "anchor-multiband-invalid-anchor",
        prepareFwbwGpuAnchorMultiBandRangesCpu(4, 4, &invalid, 1, 32, ranges.data(), static_cast<int32_t>(ranges.size()), &info),
        FwbwGpuStatus::InvalidInput
    ) && ok;

#ifndef HAVE_CUDA
    ok = expectStatus(
        "anchor-multiband-cuda-unavailable",
        runFwbwGpuForwardBackwardAnchorMultiBandPrototype(
            fwbwParams,
            pair,
            score.data(),
            score.size(),
            ranges.data(),
            diagRangeCount,
            prob.data(),
            prob.size(),
            &result,
            nullptr
        ),
        FwbwGpuStatus::CudaUnavailable
    ) && ok;
#endif
    std::printf("anchor-multiband-cpu note=V5.2 anchor-derived compact row ranges plus skipped-cell CPU reference; no adaptive expansion/production dispatch %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool runAdaptiveBandCpuTest() {
    bool ok = true;
    FwbwGpuAdaptiveBandConfig config = defaultFwbwGpuAdaptiveBandConfig();
    config.edgePosteriorMassThreshold = 0.20f;
    config.edgePosteriorMaxThreshold = 0.15f;
    config.edgeScoreThreshold = 3.0f;
    config.radiusIncrement = 1;
    config.rowRadiusIncrement = 1;
    config.maxExpansions = 2;
    config.maxActiveRatio = 0.95f;
    config.maxRanges = 16;
    ok = expectStatus("adaptive-band-v53-config", validateFwbwGpuAdaptiveBandConfig(3, 5, config), FwbwGpuStatus::Ok) && ok;

    FwbwGpuAdaptiveBandConfig invalid = config;
    invalid.edgePosteriorMassThreshold = std::numeric_limits<float>::quiet_NaN();
    ok = expectStatus("adaptive-band-v53-invalid-threshold", validateFwbwGpuAdaptiveBandConfig(3, 5, invalid), FwbwGpuStatus::InvalidInput) && ok;
    invalid = config;
    invalid.radiusIncrement = 0;
    invalid.rowRadiusIncrement = 0;
    ok = expectStatus("adaptive-band-v53-zero-increment", validateFwbwGpuAdaptiveBandConfig(3, 5, invalid), FwbwGpuStatus::InvalidInput) && ok;

    const FwbwGpuDiagonalBand band = makeBand(FwbwGpuDiagonalBandMode::Single, 1, 0, -80.0f);
    const std::vector<float> prob = {
        0.00f, 0.12f, 0.00f, 0.00f, 0.00f,
        0.00f, 0.00f, 0.18f, 0.00f, 0.00f,
        0.00f, 0.00f, 0.00f, 0.05f, 0.00f
    };
    const std::vector<float> score = {
        0.0f, 4.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f
    };
    FwbwGpuAdaptiveBandObservation obs;
    ok = expectStatus(
        "adaptive-band-v53-diag-measure",
        measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(prob.data(), 5, score.data(), 5, 3, 5, band, config, &obs),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (obs.edgePosteriorMass > 0.30 && obs.edgePosteriorMax >= 0.18 && obs.edgeScoreMax >= 4.0 && obs.expanded == 1) && ok;

    FwbwGpuDiagonalBand expandedBand;
    FwbwGpuDiagonalBandInfo expandedInfo;
    ok = expectStatus(
        "adaptive-band-v53-diag-expand",
        expandFwbwGpuAdaptiveDiagonalBandCpu(3, 5, band, config, &expandedBand, &expandedInfo, &obs),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (expandedBand.diagonalOffset == band.diagonalOffset &&
          expandedBand.radius == band.radius + 1 &&
          expandedInfo.activeCells > obs.activeBandCellsBefore &&
          obs.fallbackReason == static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::None)) && ok;

    FwbwGpuAdaptiveBandConfig tight = config;
    tight.maxActiveRatio = 0.10f;
    ok = expectStatus(
        "adaptive-band-v53-diag-max-active-ratio",
        expandFwbwGpuAdaptiveDiagonalBandCpu(3, 5, band, tight, &expandedBand, &expandedInfo, &obs),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;
    ok = (obs.fallbackReason == static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxActiveRatioExceeded)) && ok;

    const FwbwGpuAnchorMultiBandRange inputRanges[2] = {
        {1, 1, 2},
        {1, 4, 5}
    };
    FwbwGpuAnchorMultiBandRange outputRanges[16];
    FwbwGpuAnchorMultiBandInfo anchorInfo;
    FwbwGpuAdaptiveBandConfig anchorConfig = config;
    anchorConfig.maxActiveRatio = 1.0f;
    ok = expectStatus(
        "adaptive-band-v53-anchor-expand",
        expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(3, 6, inputRanges, 2, anchorConfig, outputRanges, 16, &anchorInfo, &obs),
        FwbwGpuStatus::Ok
    ) && ok;
    ok = (anchorInfo.rangeCount == 3 &&
          outputRanges[0].row == 0 &&
          outputRanges[0].colBegin == 0 &&
          outputRanges[0].colEnd == 6 &&
          outputRanges[2].row == 2 &&
          obs.activeBandCellsAfter > obs.activeBandCellsBefore) && ok;

    FwbwGpuAdaptiveBandConfig fragmented = config;
    fragmented.maxRanges = 2;
    fragmented.maxActiveRatio = 1.0f;
    ok = expectStatus(
        "adaptive-band-v53-anchor-too-many-ranges",
        expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(4, 10, inputRanges, 2, fragmented, outputRanges, 2, &anchorInfo, &obs),
        FwbwGpuStatus::UnsupportedMode
    ) && ok;
    ok = (obs.fallbackReason == static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::TooManyRanges)) && ok;

    std::printf("adaptive-band-v53-cpu note=bounded adaptive edge measurement and expansion helpers; explicit prototype only %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = runFormulaAndMissingTest() && ok;
    ok = runNonFiniteCoordinateTest() && ok;
    ok = runInvalidInputTest() && ok;
    ok = runDiagonalBandCpuTest() && ok;
    ok = runAnchorMultiBandCpuTest() && ok;
    ok = runAdaptiveBandCpuTest() && ok;
    std::printf("structure-score-cpu tests %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
