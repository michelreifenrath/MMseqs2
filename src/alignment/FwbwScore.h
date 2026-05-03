#ifndef FWBW_SCORE_H
#define FWBW_SCORE_H

#include <cfloat>
#include <cstddef>

static const float FWBW_SCORE_PADDING_VALUE = FLT_MIN_EXP;

// Current profile=false FwBw score preparation.
//
// FwBw does not build LoL/structure scores here. The caller supplies a
// score matrix, and this unit only copies the selected [rowGap, colGap]
// window, divides every real cell by temperature, and optionally pads each
// output row with the historical FwBw padding value. Dense GPU input uses the
// same scaled row-major real cells with outputStride == cols.
size_t fwbwScorePaddedCols(size_t cols, size_t simdFloatWidth);

bool prepareFwbwScoreMatrixRowMajor(
    const float* const* inputScoreMatrix,
    size_t rows,
    size_t cols,
    size_t rowGap,
    size_t colGap,
    float temperature,
    float* output,
    size_t outputStride
);

#endif // FWBW_SCORE_H
