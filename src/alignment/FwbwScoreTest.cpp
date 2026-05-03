#include "FwbwScore.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

bool nearlyEqual(float a, float b) {
    return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= 1e-6;
}

bool expectFloat(const char* name, float got, float expected) {
    const bool pass = nearlyEqual(got, expected);
    std::printf("score-extraction %s got=%.9g expected=%.9g %s\n",
                name, got, expected, pass ? "PASS" : "FAIL");
    return pass;
}

bool expectSize(const char* name, size_t got, size_t expected) {
    const bool pass = got == expected;
    std::printf("score-extraction %s got=%zu expected=%zu %s\n",
                name, got, expected, pass ? "PASS" : "FAIL");
    return pass;
}

std::vector<float*> rowPointers(std::vector<float>& matrix, size_t rows, size_t cols) {
    std::vector<float*> ptrs(rows, nullptr);
    for (size_t i = 0; i < rows; ++i) {
        ptrs[i] = matrix.data() + i * cols;
    }
    return ptrs;
}

bool runGapTemperaturePaddingTest() {
    const size_t inputRows = 4;
    const size_t inputCols = 7;
    std::vector<float> input(inputRows * inputCols, 0.0f);
    for (size_t i = 0; i < inputRows; ++i) {
        for (size_t j = 0; j < inputCols; ++j) {
            input[i * inputCols + j] = static_cast<float>(100 * i + 10 * j);
        }
    }
    std::vector<float*> ptrs = rowPointers(input, inputRows, inputCols);
    std::vector<const float*> constPtrs(ptrs.begin(), ptrs.end());
    std::vector<float> output(2 * 4, 0.0f);

    bool ok = prepareFwbwScoreMatrixRowMajor(constPtrs.data(), 2, 3, 1, 2, 2.0f, output.data(), 4);
    std::printf("score-extraction gap-temperature-padding status=%s\n", ok ? "PASS" : "FAIL");
    ok = expectFloat("gap-r0c0", output[0], 60.0f) && ok;
    ok = expectFloat("gap-r0c1", output[1], 65.0f) && ok;
    ok = expectFloat("gap-r0c2", output[2], 70.0f) && ok;
    ok = expectFloat("gap-r0pad", output[3], FWBW_SCORE_PADDING_VALUE) && ok;
    ok = expectFloat("gap-r1c0", output[4], 110.0f) && ok;
    ok = expectFloat("gap-r1c1", output[5], 115.0f) && ok;
    ok = expectFloat("gap-r1c2", output[6], 120.0f) && ok;
    ok = expectFloat("gap-r1pad", output[7], FWBW_SCORE_PADDING_VALUE) && ok;
    return ok;
}

bool runNonSquareDenseTest() {
    const size_t rows = 3;
    const size_t cols = 2;
    std::vector<float> input = {
        3.0f, -6.0f,
        9.0f, 12.0f,
        -15.0f, 18.0f
    };
    std::vector<float*> ptrs = rowPointers(input, rows, cols);
    std::vector<const float*> constPtrs(ptrs.begin(), ptrs.end());
    std::vector<float> output(rows * cols, 0.0f);

    bool ok = prepareFwbwScoreMatrixRowMajor(constPtrs.data(), rows, cols, 0, 0, 3.0f, output.data(), cols);
    std::printf("score-extraction non-square-dense status=%s\n", ok ? "PASS" : "FAIL");
    const float expected[] = {1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f};
    for (size_t i = 0; i < rows * cols; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "dense-%zu", i);
        ok = expectFloat(name, output[i], expected[i]) && ok;
    }
    return ok;
}

bool runUtilityAndInvalidInputTest() {
    bool ok = true;
    ok = expectSize("pad-cols-plain", fwbwScorePaddedCols(5, 0), 5) && ok;
    ok = expectSize("pad-cols-simd", fwbwScorePaddedCols(5, 4), 8) && ok;
    ok = expectSize("pad-cols-exact", fwbwScorePaddedCols(8, 4), 8) && ok;

    float output[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool nullInput = prepareFwbwScoreMatrixRowMajor(nullptr, 1, 1, 0, 0, 1.0f, output, 1);
    const bool shortStride = prepareFwbwScoreMatrixRowMajor(nullptr, 1, 2, 0, 0, 1.0f, output, 1);
    std::printf("score-extraction invalid-null-input got=%d expected=0 %s\n",
                nullInput ? 1 : 0, !nullInput ? "PASS" : "FAIL");
    std::printf("score-extraction invalid-short-stride got=%d expected=0 %s\n",
                shortStride ? 1 : 0, !shortStride ? "PASS" : "FAIL");
    ok = !nullInput && ok;
    ok = !shortStride && ok;
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = runGapTemperaturePaddingTest() && ok;
    ok = runNonSquareDenseTest() && ok;
    ok = runUtilityAndInvalidInputTest() && ok;
    std::printf("score-extraction tests %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
