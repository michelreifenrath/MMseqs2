#include "FwbwScore.h"

#include <algorithm>

size_t fwbwScorePaddedCols(size_t cols, size_t simdFloatWidth) {
    if (simdFloatWidth <= 1) {
        return cols;
    }
    return ((cols + simdFloatWidth - 1) / simdFloatWidth) * simdFloatWidth;
}

bool prepareFwbwScoreMatrixRowMajor(
    const float* const* inputScoreMatrix,
    size_t rows,
    size_t cols,
    size_t rowGap,
    size_t colGap,
    float temperature,
    float* output,
    size_t outputStride
) {
    if (output == nullptr || outputStride < cols) {
        return false;
    }
    if (rows == 0 || cols == 0) {
        return true;
    }
    if (inputScoreMatrix == nullptr) {
        return false;
    }

    for (size_t i = 0; i < rows; ++i) {
        const float* inputRow = inputScoreMatrix[i + rowGap];
        if (inputRow == nullptr) {
            return false;
        }
        float* outputRow = output + i * outputStride;
        for (size_t j = 0; j < cols; ++j) {
            outputRow[j] = inputRow[j + colGap] / temperature;
        }
        std::fill(outputRow + cols, outputRow + outputStride, FWBW_SCORE_PADDING_VALUE);
    }
    return true;
}
