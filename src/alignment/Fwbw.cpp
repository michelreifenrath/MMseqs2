#include "Fwbw.h"
#include "FwbwGpu.h"
#include "FwbwMac.h"
#include "FwbwScore.h"
#include "Debug.h"
#include "DBReader.h"
#include "DBWriter.h"
#include "IndexReader.h"
#include "SubstitutionMatrix.h"
#include "Alignment.h"
#include "Matcher.h"
#include "Util.h"
#include "Parameters.h"
#include "simd.h"
#include "Sequence.h"
#include "Timer.h"

#include <iostream>
#include <algorithm>
#include <limits>
#include <cfloat>
#include <numeric>
#include <cmath>
#include <vector>

#ifdef OPENMP
#include <omp.h>
#endif

struct States {
    const static uint8_t STOP=0;
    const static uint8_t M=1;
    const static uint8_t I=2;
    const static uint8_t D=3;
};

struct FWBWState {
    const static bool FORWARD = true;
    const static bool BACKWARD = false;
};

inline void calculate_max4(float& max, float& term1, float& term2, float& term3, float& term4, uint8_t& state) {
    if (term1 > term2) { max = term1; state = States::STOP; }
    else { max = term2; state = States::M; }
    if (term3 > max) { max = term3; state = States::I; }
    if (term4 > max) { max = term4; state = States::D; }
}

inline simd_float simdf32_prefixsum(simd_float a) {
    a = simdf32_add(a, simdi_i2fcast(simdi8_shiftl(simdf_f2icast(a), 4)));
    a = simdf32_add(a, simdi_i2fcast(simdi8_shiftl(simdf_f2icast(a), 8)));
#ifdef AVX2
    a = simdf32_add(a, simdi_i2fcast(simdi8_shiftl(simdf_f2icast(a), 16)));
#endif
    return a;
// Fallback scalar implementation
//     float buf[8];
//     simdf32_storeu(buf, a);

//     buf[1] += buf[0];
//     buf[2] += buf[1];
//     buf[3] += buf[2];
// #ifdef AVX2
//     buf[4] += buf[3];
//     buf[5] += buf[4];
//     buf[6] += buf[5];
//     buf[7] += buf[6];
// #endif

//     return simdf32_loadu(buf);
}

// FwBwAligner Constructor for general case: use profile scoring matrix
FwBwAligner::FwBwAligner(SubstitutionMatrix &subMat, float gapOpen, float gapExtend, float temperature, float mact, size_t rowsCapacity, size_t colsCapacity, size_t length, int backtrace)
                : temperature(temperature), length(length), gapOpen(gapOpen), gapExtend(gapExtend), mact(mact), rowsCapacity(rowsCapacity), colsCapacity(colsCapacity) {    
    blockCapacity = colsCapacity / length;
    // ZM
    zm = malloc_matrix<float>(rowsCapacity, colsCapacity);
    // Block
    zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zmBlockPrev = (float *) malloc_simd_float((length+1) * sizeof(float));
    zmBlockCurr = (float *) malloc_simd_float((length+1) * sizeof(float));
    zeBlock = (float *) malloc_simd_float((length+1) * sizeof(float));
    zfBlock = (float *) malloc_simd_float((length+1) * sizeof(float));
    // zInit forward & backward
    zInit = malloc_matrix<float>(3, rowsCapacity);
    // Score Matrix (targetProfile 21xcolsCapacity)
    scoreForwardProfile = malloc_matrix<float>(21, colsCapacity);
    scoreForwardProfile_exp = malloc_matrix<float>(21, colsCapacity);
    scoreBackwardProfile_exp = malloc_matrix<float>(21, colsCapacity);
    
    // V,J,exp_ge_arr for ZE
    vj = (float *) malloc_simd_float(length * sizeof(float));
    wj = (float *) malloc_simd_float(length * sizeof(float));
    exp_ge_arr = (float *) malloc_simd_float(length * sizeof(float));

    for (size_t i = 0; i < length; ++i) { 
        vj[i] = exp(((length - 1) * gapExtend + gapOpen - i * gapExtend) / temperature);
        wj[i] = exp(((length - 1) * gapExtend - i * gapExtend) / temperature);
    }
    for (size_t i = 0; i < length; ++i) {
        exp_ge_arr[i] = exp((i * gapExtend + gapExtend) / temperature);
    }
    // Gap open and extend
    exp_go = (static_cast<float>(exp(gapOpen / temperature))); 
    exp_ge = (static_cast<float>(exp(gapExtend / temperature)));
    // Blosum matrix
    blosum = malloc_matrix<float>(21, 21);
    for (int i = 0; i < subMat.alphabetSize; ++i) {
        for (int j = 0; j < subMat.alphabetSize; ++j) {
            blosum[i][j] = static_cast<float>(subMat.subMatrix[i][j]);
        }
    }
    if (backtrace) {
        btMatrix = malloc_matrix<uint8_t>(rowsCapacity + 1, colsCapacity + 1);
        S_prev = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
        S_curr = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    }
}

// FwBwAligner Constructor for user-defined scoring matrix
FwBwAligner::FwBwAligner(float gapOpen, float gapExtend, float temperature, float mact, size_t rowsCapacity, size_t colsCapacity, size_t length, int backtrace)
                    : temperature(temperature), length(length), gapOpen(gapOpen), gapExtend(gapExtend), mact(mact), rowsCapacity(rowsCapacity), colsCapacity(colsCapacity) {
    
    // scoreForward
    scoreForward = malloc_matrix<float>(rowsCapacity, colsCapacity);
    // ZM
    zm = malloc_matrix<float>(rowsCapacity, colsCapacity);
    // Block
    zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    zmBlockPrev = (float *) malloc_simd_float((length+1) * sizeof(float));
    zmBlockCurr = (float *) malloc_simd_float((length+1) * sizeof(float));
    zeBlock = (float *) malloc_simd_float((length+1) * sizeof(float));
    zfBlock = (float *) malloc_simd_float((length+1) * sizeof(float));

    // zInit forward & backward
    zInit = malloc_matrix<float>(3, rowsCapacity);
    
    // V,J,exp_ge_arr for ZE
    vj = (float *) malloc_simd_float(length * sizeof(float));
    wj = (float *) malloc_simd_float(length * sizeof(float));
    exp_ge_arr = (float *) malloc_simd_float(length * sizeof(float));

    for (size_t i = 0; i < length; ++i) { 
        vj[i] = exp(((length - 1) * gapExtend + gapOpen - i * gapExtend) / temperature);
        wj[i] = exp(((length - 1) * gapExtend - i * gapExtend) / temperature);
    }
    for (size_t i = 0; i < length; ++i) {
        exp_ge_arr[i] = exp((i * gapExtend + gapExtend) / temperature);
    }
    // Gap open and extend
    exp_go = (static_cast<float>(exp(gapOpen / temperature))); 
    exp_ge = (static_cast<float>(exp(gapExtend / temperature)));

    if (backtrace != 0) {
        blosum = nullptr;
        btMatrix = malloc_matrix<uint8_t>(rowsCapacity + 1, colsCapacity + 1);
        S_prev = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
        S_curr = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    }
}

FwBwAligner::~FwBwAligner(){
    // matrices used both in lolalign and general cases
    free(zm);
    free(zmBlockPrev);
    free(zmBlockCurr);
    free(zeBlock);
    free(zfBlock);
    free(zmFirst);
    free(zeFirst);
    free(zfFirst);
    free(vj);
    free(wj);
    free(zInit);
    free(exp_ge_arr);

    // matrices used in only one case
    if (scoreForward != nullptr) {
       free(scoreForward);
    }
    if (scoreForwardProfile != nullptr) {
        free(scoreForwardProfile);
    }
    if (scoreForwardProfile_exp != nullptr) {
        free(scoreForwardProfile_exp);
    }
    if (scoreBackwardProfile_exp != nullptr) {
        free(scoreBackwardProfile_exp);
    }
    if (btMatrix != nullptr) {
        free(btMatrix);
    }
    if (blosum != nullptr) {
        free(blosum);
    }
    if (S_prev != nullptr) {
        free(S_prev);
    }
    if (S_curr != nullptr) {
        free(S_curr);
    }
    
}

//Reallocatation or Resizing
void FwBwAligner::reallocateProfile(size_t newColsCapacity) { // reallocate profile when colSeqLen(queryLen in general) exceeds colsCapacity
    free(scoreForwardProfile); scoreForwardProfile = malloc_matrix<float>(21, newColsCapacity);
    free(scoreForwardProfile_exp); scoreForwardProfile_exp = malloc_matrix<float>(21, newColsCapacity);
    free(scoreBackwardProfile_exp); scoreBackwardProfile_exp = malloc_matrix<float>(21, newColsCapacity);
}

template<>
void FwBwAligner::resizeMatrix<true,true>(size_t newRowLen, size_t newColLen) {
    //profile = true(scoreForwardProfile, scoreForwardProfile_exp, scoreBackwardProfile_exp)
    //backtrace = true(btMatrix, S_prev, S_curr)

    //check need resizing
    bool resizeRows = newRowLen > rowsCapacity;
    bool resizeCols = newColLen > colsCapacity;
    size_t newRowsCapacity;
    size_t newColsCapacity;
    if (resizeRows || resizeCols) { 
        newRowsCapacity = resizeRows ? ((newRowLen + length - 1) / length) * length : rowsCapacity;
        newColsCapacity = resizeCols ? ((newColLen + length - 1) / length) * length : colsCapacity;
    } else {
        return; // no need to resize
    }

    rowsCapacity = newRowsCapacity;
    colsCapacity = newColsCapacity;
    blockCapacity = newColsCapacity / length;
    free(zm); zm = malloc_matrix<float>(rowsCapacity, colsCapacity);    
    free(zmFirst); zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zeFirst); zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zfFirst); zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zInit); zInit = malloc_matrix<float>(3, rowsCapacity);
    //backtrace
    free(S_prev); S_prev = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    free(S_curr); S_curr = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    free(btMatrix); btMatrix = malloc_matrix<uint8_t>(rowsCapacity + 1, colsCapacity + 1);
}

template<>
void FwBwAligner::resizeMatrix<true,false>(size_t newRowLen, size_t newColLen) {
    //profile = true(scoreForwardProfile, scoreForwardProfile_exp, scoreBackwardProfile_exp)
    
    //check need resizing
    bool resizeRows = newRowLen > rowsCapacity;
    bool resizeCols = newColLen > colsCapacity;
    size_t newRowsCapacity;
    size_t newColsCapacity;
    if (resizeRows || resizeCols) { 
        newRowsCapacity = resizeRows ? ((newRowLen + length - 1) / length) * length : rowsCapacity;
        newColsCapacity = resizeCols ? ((newColLen + length - 1) / length) * length : colsCapacity;
    } else {
        return; // no need to resize
    }

    rowsCapacity = newRowsCapacity;
    colsCapacity = newColsCapacity;
    blockCapacity = newColsCapacity / length;
    free(zm); zm = malloc_matrix<float>(rowsCapacity, colsCapacity);    
    free(zmFirst); zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zeFirst); zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zfFirst); zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zInit); zInit = malloc_matrix<float>(3, rowsCapacity);
}

template<>
void FwBwAligner::resizeMatrix<false,true>(size_t newRowLen, size_t newColLen) {
    //profile = false(scoreForward)
    //backtrace = true(btMatrix, S_prev, S_curr)

    //check need resizing
    bool resizeRows = newRowLen > rowsCapacity;
    bool resizeCols = newColLen > colsCapacity;
    size_t newRowsCapacity;
    size_t newColsCapacity;
    if (resizeRows || resizeCols) { 
        newRowsCapacity = resizeRows ? ((newRowLen + length - 1) / length) * length : rowsCapacity;
        newColsCapacity = resizeCols ? ((newColLen + length - 1) / length) * length : colsCapacity;
    } else {
        return; // no need to resize
    }

    rowsCapacity = newRowsCapacity;
    colsCapacity = newColsCapacity;
    blockCapacity = newColsCapacity / length;
    free(zm); zm = malloc_matrix<float>(rowsCapacity, colsCapacity);    
    free(zmFirst); zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zeFirst); zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zfFirst); zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zInit); zInit = malloc_matrix<float>(3, rowsCapacity);
    //profile
    free(scoreForward); scoreForward = malloc_matrix<float>(rowsCapacity, colsCapacity);
    //backtrace
    free(S_prev); S_prev = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    free(S_curr); S_curr = (float *) malloc_simd_float((colsCapacity+1) * sizeof(float));
    free(btMatrix); btMatrix = malloc_matrix<uint8_t>(rowsCapacity + 1, colsCapacity + 1);
}

template<>
void FwBwAligner::resizeMatrix<false,false>(size_t newRowLen, size_t newColLen) {
    //profile = false(scoreForward)
    //backtrace = false

    //check need resizing
    bool resizeRows = newRowLen > rowsCapacity;
    bool resizeCols = newColLen > colsCapacity;
    size_t newRowsCapacity;
    size_t newColsCapacity;
    if (resizeRows || resizeCols) { 
        newRowsCapacity = resizeRows ? ((newRowLen + length - 1) / length) * length : rowsCapacity;
        newColsCapacity = resizeCols ? ((newColLen + length - 1) / length) * length : colsCapacity;
    } else {
        return; // no need to resize
    }

    rowsCapacity = newRowsCapacity;
    colsCapacity = newColsCapacity;
    blockCapacity = newColsCapacity / length;
    free(zm); zm = malloc_matrix<float>(rowsCapacity, colsCapacity);    
    free(zmFirst); zmFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zeFirst); zeFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zfFirst); zfFirst = (float *) malloc_simd_float((rowsCapacity+1) * sizeof(float));
    free(zInit); zInit = malloc_matrix<float>(3, rowsCapacity);
    //profile
    free(scoreForward); scoreForward = malloc_matrix<float>(rowsCapacity, colsCapacity);
}

void FwBwAligner::resetParams(float newGapOpen, float newGapExtend, float newTemperature) {
    gapOpen = newGapOpen;
    gapExtend = newGapExtend;
    temperature = newTemperature;
    exp_go = (static_cast<float>(exp(gapOpen / temperature))); 
    exp_ge = (static_cast<float>(exp(gapExtend / temperature)));

    for (size_t i = 0; i < length; ++i) { 
        vj[i] = exp(((length - 1) * gapExtend + gapOpen - i * gapExtend) / temperature);
        wj[i] = exp(((length - 1) * gapExtend - i * gapExtend) / temperature);
    }
    for (size_t i = 0; i < length; ++i) {
        exp_ge_arr[i] = exp((i * gapExtend + gapExtend) / temperature);
    }
}


void FwBwAligner::initAlignment(unsigned char* targetAANum, size_t targetLen, size_t queryLen) {
    rowSeqAANum = targetAANum; rowSeqLen = targetLen;
    resizeMatrix<true, true>(targetLen, queryLen);
}

void FwBwAligner::initScoreMatrix(float** inputScoreMatrix, int* gaps) {
    //gaps: [rowStart, rowEnd, colStart, colEnd]
    rowSeqLen = gaps[1]-gaps[0]; colSeqLen = gaps[3]-gaps[2]; //row=tlen, col=qlen
    colSeqLen_padding = ((colSeqLen + VECSIZE_FLOAT - 1) / VECSIZE_FLOAT) * VECSIZE_FLOAT; //colpadding
    blocks = (colSeqLen / length) + (colSeqLen % length != 0);
    if (colSeqLen > colsCapacity) {
        size_t newColsCapacity = ((colSeqLen + length-1)/length)* length;
        free(scoreForward); scoreForward = malloc_matrix<float>(rowsCapacity, newColsCapacity);
    }
    const float* const* inputRows = const_cast<const float* const*>(inputScoreMatrix);
    for (size_t i = 0; i < rowSeqLen; ++i) {
        const bool prepared = prepareFwbwScoreMatrixRowMajor(
            inputRows,
            1,
            colSeqLen,
            static_cast<size_t>(gaps[0]) + i,
            static_cast<size_t>(gaps[2]),
            temperature,
            scoreForward[i],
            colSeqLen_padding
        );
        (void)prepared;
    }
}

void FwBwAligner::initProfile(unsigned char* colAANum, size_t colAALen) {
    colSeqAANum = colAANum; colSeqLen = colAALen;
    colSeqLen_padding = ((colSeqLen + VECSIZE_FLOAT -1) / VECSIZE_FLOAT) * VECSIZE_FLOAT;
    blocks = (colSeqLen / length) + (colSeqLen % length != 0);
    if (colSeqLen > colsCapacity) {
        size_t newColsCapacity = ((colSeqLen + length-1)/length)* length;
        reallocateProfile(newColsCapacity);
    }
    
    //scoreForward : 21 * qlen
    for (size_t i=0; i<21; ++i){
        for (size_t j=0; j < colAALen; ++j) {
            float score = blosum[i][colSeqAANum[j]]/temperature;
            scoreForwardProfile[i][j] = score;
        }
        std::fill(&scoreForwardProfile[i][colSeqLen], &scoreForwardProfile[i][colSeqLen_padding], FLT_MIN_EXP);
    }
    for (size_t i=0; i<21; ++i){
        for (size_t j=0; j < colSeqLen_padding; j += VECSIZE_FLOAT) {
            simd_float vScoreForward = simdf32_load(&scoreForwardProfile[i][j]);
            vScoreForward = simdf32_exp(vScoreForward);
            simdf32_store(&scoreForwardProfile_exp[i][j], vScoreForward);
        }
        for (size_t j=0; j < colSeqLen; ++j){
            size_t reverse_j = colSeqLen - 1 - j;
            scoreBackwardProfile_exp[i][reverse_j] = scoreForwardProfile_exp[i][j];
        }
        //remainder 
        for (size_t j=colSeqLen; j < colSeqLen_padding; ++j){
            scoreBackwardProfile_exp[i][j] = 0;
        }
    }
}

template <bool profile>
void FwBwAligner::forward() {
    //Init zInit
    for (size_t i = 0 ; i < 3; ++i) {
        std::fill(zInit[i], zInit[i] + rowsCapacity, FLT_MIN_EXP); // rowsCapacity -> tlen
    }  
    max_zm = -std::numeric_limits<float>::max(); 
    simd_float vMax_zm = simdf32_set(max_zm);
    P = nullptr; // reset p. do we need this?
    for (size_t b = 0; b < blocks; ++b) {
        size_t start = b * length;
        size_t end = (b + 1) * length;
        size_t memcpy_cols = std::min(end, colSeqLen) - start;
        size_t cols = length;
        if (memcpy_cols != length) {
            cols = ((memcpy_cols + VECSIZE_FLOAT - 1) / VECSIZE_FLOAT) * VECSIZE_FLOAT; //padding vecsize_float
        }
        //Init blocks
        memset(zmBlockPrev, 0, (length + 1) * sizeof(float));
        memset(zeBlock, 0, (length + 1) * sizeof(float));
        memset(zfBlock, 0, (length + 1) * sizeof(float));
            
        memcpy(zmFirst + 1, zInit[0], rowSeqLen * sizeof(float));
        memcpy(zeFirst + 1, zInit[1], rowSeqLen * sizeof(float));
        memcpy(zfFirst + 1, zInit[2], rowSeqLen * sizeof(float));

        //Init initial values
        zmBlockPrev[0] = 0; zfBlock[0] = 0; zeBlock[0] = 0;
        zmBlockCurr[0] = exp(zmFirst[1]);
        float ze_i0 = expf(zeFirst[1]);
        float current_max = 0;
        float zmMaxRowBlock = -std::numeric_limits<float>::max();
        float log_zmMax = 0;
        simd_float vZmMaxRowBlock;
        for (size_t i = 1; i <= rowSeqLen; ++i) {
            simd_float vExpMax = simdf32_set(exp(-current_max));
            simd_float vZeI0 = simdf32_set(ze_i0);
            simd_float vLastPrefixSum = simdf32_setzero(); 
            simd_float vZmax_tmp = simdf32_set(-std::numeric_limits<float>::max());
            // ZM calculation
            for (size_t j = 1; j <= cols; j += VECSIZE_FLOAT) {
                simd_float vZmPrev = simdf32_load(&zmBlockPrev[j-1]);
                simd_float vZe = simdf32_load(&zeBlock[j-1]);
                simd_float vZf = simdf32_load(&zfBlock[j-1]);
                simd_float vScoreMatrix;
                if (profile) {
                    vScoreMatrix = simdf32_exp(simdf32_load(&scoreForwardProfile[rowSeqAANum[i-1]][start + j - 1]));
                } else {
                    vScoreMatrix = simdf32_exp(simdf32_load(&scoreForward[i-1][start + j - 1]));
                } 
                simd_float vZmCurrUpdate = simdf32_add(simdf32_add(vZmPrev, vZe), simdf32_add(vZf, vExpMax));
                vZmCurrUpdate = simdf32_mul(vZmCurrUpdate, vScoreMatrix);
                vZmax_tmp = simdf32_max(vZmax_tmp, vZmCurrUpdate);
                simdf32_storeu(&zmBlockCurr[j], vZmCurrUpdate);
            }
            zmMaxRowBlock = simdf32_hmax(vZmax_tmp);
            vZmMaxRowBlock = simdf32_set(zmMaxRowBlock);

            // ZF calculation 
            for (size_t j = 1; j <= cols; j += VECSIZE_FLOAT) {
                simd_float vZmPrev = simdf32_loadu(&zmBlockPrev[j]);
                simd_float vZf = simdf32_loadu(&zfBlock[j]);
                simd_float vZfUpdate = simdf32_add(
                                        simdf32_mul(vZmPrev, simdf32_set(exp_go)),
                                        simdf32_mul(vZf, simdf32_set(exp_ge))
                                        );
                vZfUpdate = simdf32_div(vZfUpdate, vZmMaxRowBlock);
                simdf32_storeu(&zfBlock[j], vZfUpdate);
            }
            for (size_t j = 0; j < cols; j += VECSIZE_FLOAT) { 
                simd_float vZmCurr = simdf32_load(&zmBlockCurr[j]);
                simd_float vVj = simdf32_load(&vj[j]);
                simd_float vCumsumZm = simdf32_mul(vZmCurr, vVj);
                vCumsumZm = simdf32_prefixsum(vCumsumZm);
                vCumsumZm = simdf32_add(vCumsumZm, vLastPrefixSum);
                vLastPrefixSum = simdf32_set(vCumsumZm[(VECSIZE_FLOAT - 1)]);
                simd_float vWj = simdf32_load(&wj[j]);
                simd_float vExp_ge_arr = simdf32_load(&exp_ge_arr[j]);
                simd_float vZeUpdate = simdf32_add(
                                        simdf32_div(vCumsumZm, vWj),
                                        simdf32_mul(vZeI0, vExp_ge_arr)
                                        );
                // simd_float vZeUpdate = simdf32_fmadd(vZeI0, vExp_ge_arr, simdf32_div(vCumsumZm, vWj));
                vZeUpdate = simdf32_div(vZeUpdate, vZmMaxRowBlock);
                simdf32_storeu(&zeBlock[j+1], vZeUpdate);
            }

            log_zmMax = log(zmMaxRowBlock);
            current_max += log_zmMax;
            simd_float vCurrMax = simdf32_set(current_max);
            for (size_t j = 1; j <= cols; j += VECSIZE_FLOAT){
                simd_float vZmCurr = simdf32_loadu(&zmBlockCurr[j]);
                vZmCurr = simdf32_div(vZmCurr, vZmMaxRowBlock);
                simdf32_storeu(&zmBlockCurr[j], vZmCurr);
                vZmCurr = simdf32_add(simdf32_log(vZmCurr), vCurrMax);
                vMax_zm = simdf32_max(vMax_zm, vZmCurr);
                simdf32_store(&zm[i - 1][start + j-1], vZmCurr);
            }     

            #if defined(AVX512)
                simd_float vNextZinit = _mm512_set_ps(
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
            #elif defined(AVX2)
                simd_float vNextZinit = _mm256_set_ps(
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
            #else // Fallback to SSE
                simd_float vNextZinit = _mm_set_ps(
                    1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
            #endif


            vNextZinit = simdf32_log(vNextZinit);
            vNextZinit = simdf32_add(vNextZinit, vCurrMax);

            zInit[0][i-1] = vNextZinit[0]; zInit[1][i-1] = vNextZinit[1]; zInit[2][i-1] = vNextZinit[2];
            std::swap(zmBlockCurr, zmBlockPrev);
            
            if (i < rowSeqLen) {
                zmFirst[i+1] -= current_max;
                zeFirst[i+1] -= current_max;

#if defined(AVX512)
                simd_float vNextFirstExp = _mm512_set_ps(
                    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max, 
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );
                vNextFirstExp = simdf32_exp(vNextFirstExp);
                zmBlockCurr[0] = vNextFirstExp[0]; ze_i0 = vNextFirstExp[1];
                zmBlockPrev[0] = vNextFirstExp[2]; zeBlock[0] = vNextFirstExp[3]; zfBlock[0] = vNextFirstExp[4];
#elif defined(AVX2)
                simd_float vNextFirstExp = _mm256_set_ps(
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max, 
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );        
                vNextFirstExp = simdf32_exp(vNextFirstExp);
                zmBlockCurr[0] = vNextFirstExp[0]; ze_i0 = vNextFirstExp[1]; 
                zmBlockPrev[0] = vNextFirstExp[2]; zeBlock[0] = vNextFirstExp[3]; zfBlock[0] = vNextFirstExp[4];
#else // Fallback to SSE
                simd_float vNextFirstExp1 = _mm_set_ps(
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );    
                simd_float vNextFirstExp2= _mm_set_ps(
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max    
                );    
                vNextFirstExp1 = simdf32_exp(vNextFirstExp1);
                vNextFirstExp2 = simdf32_exp(vNextFirstExp2);
                zmBlockCurr[0] = vNextFirstExp1[0]; ze_i0 = vNextFirstExp1[1]; 
                zmBlockPrev[0] = vNextFirstExp1[2]; zeBlock[0] = vNextFirstExp1[3];
                zfBlock[0] = vNextFirstExp2[0];
#endif 
            } else{
                zmBlockPrev[0] = exp(zmFirst[i] - log_zmMax);
                zeBlock[0] = exp(zeFirst[i] - log_zmMax); 
                zfBlock[0] = exp(zfFirst[i] - current_max); 
            }
        }  
    }

    sum_exp= 0.0; 
    simd_float vSum_exp = simdf32_setzero();

    //Calculate max_zm
    for (size_t i = 0; i < VECSIZE_FLOAT; ++i) {
        max_zm = std::max(max_zm, vMax_zm[i]);
    }
    vMax_zm = simdf32_set(max_zm);

    //Calculate sum_exp
    for (size_t i = 0; i < rowSeqLen; ++i) {
        //Removed remainder handling. Check needed
        for (size_t j = 0; j < colSeqLen_padding; j+= VECSIZE_FLOAT) {
            simd_float vZmForward = simdf32_load(&zm[i][j]);
            vZmForward = simdf32_exp(simdf32_sub(vZmForward, vMax_zm));
            vSum_exp = simdf32_add(vSum_exp, vZmForward);
        }
    }
    sum_exp += simdf32_hadd(vSum_exp);
}

template <bool profile>
void FwBwAligner::backward()  {
    //Init zInit
    size_t vecsize_float = static_cast<size_t>(VECSIZE_FLOAT);
    for (size_t i = 0 ; i < 3; ++i) {
        std::fill(zInit[i], zInit[i] + rowsCapacity, FLT_MIN_EXP); // rowsCapacity -> tlen
    }  
    for (size_t b = 0; b < blocks; ++b) {
        size_t start = b * length;
        size_t end = (b + 1) * length;
        size_t memcpy_cols = std::min(end, colSeqLen) - start;
        size_t cols = length;
        if (memcpy_cols != length) {
            cols = ((memcpy_cols + VECSIZE_FLOAT - 1) / VECSIZE_FLOAT) * VECSIZE_FLOAT; //padding vecsize_float
        }
        //Init blocks
        memset(zmBlockPrev, 0, (length + 1) * sizeof(float));
        memset(zeBlock, 0, (length + 1) * sizeof(float));
        memset(zfBlock, 0, (length + 1) * sizeof(float));

        memcpy(zmFirst + 1, zInit[0], rowSeqLen * sizeof(float));
        memcpy(zeFirst + 1, zInit[1], rowSeqLen * sizeof(float));
        memcpy(zfFirst + 1, zInit[2], rowSeqLen * sizeof(float));

        //Init initial values
        zmBlockPrev[0] = 0; zfBlock[0] = 0; zeBlock[0] = 0;
        zmBlockCurr[0] = exp(zmFirst[1]);
        float ze_i0 = expf(zeFirst[1]);
        float current_max = 0;
        float zmMaxRowBlock = -std::numeric_limits<float>::max();
        float log_zmMax = 0;
        simd_float vZmMaxRowBlock;
        for (size_t i = 1; i <= rowSeqLen; ++i) {
            simd_float vExpMax = simdf32_set(exp(-current_max));
            simd_float vZeI0 = simdf32_set(ze_i0);
            simd_float vLastPrefixSum = simdf32_setzero(); 
            simd_float vZmax_tmp = simdf32_set(-std::numeric_limits<float>::max());
            // ZM calculation
            for (size_t j = 1; j <= cols; j += VECSIZE_FLOAT) {
                simd_float vZmPrev = simdf32_load(&zmBlockPrev[j-1]);
                simd_float vZe = simdf32_load(&zeBlock[j-1]);
                simd_float vZf = simdf32_load(&zfBlock[j-1]);
                simd_float vScoreMatrix;
                if (profile) {
                    vScoreMatrix = simdf32_load(&scoreBackwardProfile_exp[rowSeqAANum[rowSeqLen - i]][start + j - 1]);
                } else {
                    size_t reverse_i = rowSeqLen - i;
                    size_t reverse_j = colSeqLen - start - j + 1;
                    simd_float vScoreBackward;
                    if (reverse_j >= vecsize_float) {
                        vScoreBackward = simdf32_loadu(&scoreForward[reverse_i][reverse_j - vecsize_float]);
                    } else {
                        size_t elements_to_fill = reverse_j;
                        vScoreBackward = simdf32_set(FLT_MIN_EXP);
                        // fill from the back
                        for (size_t k = 0; k < elements_to_fill; ++k) {
                            vScoreBackward[VECSIZE_FLOAT - elements_to_fill + k] = scoreForward[reverse_i][k];
                        }
                    }
                    vScoreBackward = simdf32_reverse(vScoreBackward);
                    vScoreMatrix = simdf32_exp(vScoreBackward);
                }
                simd_float vZmCurrUpdate = simdf32_add(simdf32_add(vZmPrev, vZe), simdf32_add(vZf, vExpMax));
                vZmCurrUpdate = simdf32_mul(vZmCurrUpdate, vScoreMatrix);
                vZmax_tmp = simdf32_max(vZmax_tmp, vZmCurrUpdate);
                simdf32_storeu(&zmBlockCurr[j], vZmCurrUpdate);
            }
            zmMaxRowBlock = simdf32_hmax(vZmax_tmp);
            vZmMaxRowBlock = simdf32_set(zmMaxRowBlock);

            // ZF calculation 
            for (size_t j = 1; j <= cols; j += VECSIZE_FLOAT) {
                simd_float vZmPrev = simdf32_loadu(&zmBlockPrev[j]);
                simd_float vZf = simdf32_loadu(&zfBlock[j]);
                simd_float vZfUpdate = simdf32_add(
                                        simdf32_mul(vZmPrev, simdf32_set(exp_go)),
                                        simdf32_mul(vZf, simdf32_set(exp_ge))
                                        );
                vZfUpdate = simdf32_div(vZfUpdate, vZmMaxRowBlock);
                simdf32_storeu(&zfBlock[j], vZfUpdate);
            }
            for (size_t j = 0; j < cols; j += VECSIZE_FLOAT) { 
                simd_float vZmCurr = simdf32_load(&zmBlockCurr[j]);
                simd_float vVj = simdf32_load(&vj[j]);
                simd_float vCumsumZm = simdf32_mul(vZmCurr, vVj);
                vCumsumZm = simdf32_prefixsum(vCumsumZm);
                vCumsumZm = simdf32_add(vCumsumZm, vLastPrefixSum);
                vLastPrefixSum = simdf32_set(vCumsumZm[(VECSIZE_FLOAT - 1)]);
                simd_float vWj = simdf32_load(&wj[j]);
                simd_float vExp_ge_arr = simdf32_load(&exp_ge_arr[j]);
                simd_float vZeUpdate = simdf32_add(
                                        simdf32_div(vCumsumZm, vWj),
                                        simdf32_mul(vZeI0, vExp_ge_arr)
                                        );
                vZeUpdate = simdf32_div(vZeUpdate, vZmMaxRowBlock);
                simdf32_storeu(&zeBlock[j+1], vZeUpdate);
            }

            log_zmMax = log(zmMaxRowBlock);
            current_max += log_zmMax;
            size_t adjusted_memcpycols = memcpy_cols - memcpy_cols % VECSIZE_FLOAT;
            size_t forwardBlockStart = colSeqLen - start;
            simd_float vCurrMax = simdf32_set(current_max);
            for (size_t j = 1; j <= adjusted_memcpycols; j += VECSIZE_FLOAT) {
                forwardBlockStart -= vecsize_float;
                size_t simd_index = forwardBlockStart;
                simd_float vZmCurr = simdf32_loadu(&zmBlockCurr[j]);
                vZmCurr = simdf32_div(vZmCurr, vZmMaxRowBlock);
                simdf32_storeu(&zmBlockCurr[j], vZmCurr);
                vZmCurr = simdf32_add(simdf32_log(vZmCurr), vCurrMax);

                simd_float vZmForward = simdf32_loadu(&zm[rowSeqLen - i][simd_index]);

                simd_float vZmCurr_reverse = simdf32_reverse(vZmCurr);
                simd_float vZmForward_Backward = simdf32_add(vZmForward, vZmCurr_reverse);
                simdf32_storeu(&zm[rowSeqLen - i][simd_index], vZmForward_Backward);
            }

            // Handle remainder
            if (memcpy_cols != length) {
                size_t remainder = memcpy_cols % VECSIZE_FLOAT;
                simd_float vZmCurr = simdf32_loadu(&zmBlockCurr[adjusted_memcpycols+1]);
                vZmCurr = simdf32_div(vZmCurr, vZmMaxRowBlock);
                simdf32_storeu(&zmBlockCurr[adjusted_memcpycols+1], vZmCurr);
                vZmCurr = simdf32_add(simdf32_log(vZmCurr), simdf32_set(current_max));
                for (size_t k = 0; k < remainder; ++k) {
                    size_t j_index = remainder - k - 1;
                    zm[rowSeqLen - i][j_index] += vZmCurr[k];
                }
            }

#if defined(AVX512)
                simd_float vNextZinit = _mm512_set_ps(
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
#elif defined(AVX2)
                simd_float vNextZinit = _mm256_set_ps(
                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
#else // Fallback to SSE
                simd_float vNextZinit = _mm_set_ps(
                    1.0f,
                    zfBlock[memcpy_cols],
                    zeBlock[memcpy_cols],
                    zmBlockCurr[memcpy_cols]
                );
#endif

            vNextZinit = simdf32_log(vNextZinit);
            vNextZinit = simdf32_add(vNextZinit, vCurrMax);

            zInit[0][i-1] = vNextZinit[0]; zInit[1][i-1] = vNextZinit[1]; zInit[2][i-1] = vNextZinit[2];
            std::swap(zmBlockCurr, zmBlockPrev);
            
            if (i < rowSeqLen) {
                zmFirst[i+1] -= current_max;
                zeFirst[i+1] -= current_max;

#if defined(AVX512)
                simd_float vNextFirstExp = _mm512_set_ps(
                    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max, 
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );
                vNextFirstExp = simdf32_exp(vNextFirstExp);
                zmBlockCurr[0] = vNextFirstExp[0]; ze_i0 = vNextFirstExp[1];
                zmBlockPrev[0] = vNextFirstExp[2]; zeBlock[0] = vNextFirstExp[3]; zfBlock[0] = vNextFirstExp[4];
#elif defined(AVX2)
                simd_float vNextFirstExp = _mm256_set_ps(
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max, 
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );        
                vNextFirstExp = simdf32_exp(vNextFirstExp);
                zmBlockCurr[0] = vNextFirstExp[0]; ze_i0 = vNextFirstExp[1]; 
                zmBlockPrev[0] = vNextFirstExp[2]; zeBlock[0] = vNextFirstExp[3]; zfBlock[0] = vNextFirstExp[4];
#else // Fallback to SSE
                simd_float vNextFirstExp1 = _mm_set_ps(
                    zeFirst[i] - log_zmMax,
                    zmFirst[i] - log_zmMax,
                    zeFirst[i+1],
                    zmFirst[i+1]
                );    
                simd_float vNextFirstExp2= _mm_set_ps(
                    0.0f, 0.0f, 0.0f,
                    zfFirst[i] - current_max     
                );    
                vNextFirstExp1 = simdf32_exp(vNextFirstExp1);
                vNextFirstExp2 = simdf32_exp(vNextFirstExp2);
                zmBlockCurr[0] = vNextFirstExp1[0]; ze_i0 = vNextFirstExp1[1]; 
                zmBlockPrev[0] = vNextFirstExp1[2]; zeBlock[0] = vNextFirstExp1[3];
                zfBlock[0] = vNextFirstExp2[0];
#endif 
            } else{
                zmBlockPrev[0] = exp(zmFirst[i] - log_zmMax);
                zeBlock[0] = exp(zeFirst[i] - log_zmMax); 
                zfBlock[0] = exp(zfFirst[i] - current_max); 
            }
        }  
    }
}

template<>
// profile: true for profile, false for query*target matrix
// backtrace: 0 for no backtrace, 1 for local alignment, 2 for semi-global alignment, 3 for global alignment. Default: <true, 1>
void FwBwAligner::runFwBw<true, 0>() {
    forward<true>();
    backward<true>();
    computeProbabilityMatrix<true>();
}

template<>
void FwBwAligner::runFwBw<false, 0>() {
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
}

template<>
void FwBwAligner::runFwBw<true, 1>() {
    forward<true>();
    backward<true>();
    computeProbabilityMatrix<true>();
    computeBacktrace<1>();
}

template<>
void FwBwAligner::runFwBw<false, 1>() {
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
    computeBacktrace<1>();
}

template<>
void FwBwAligner::runFwBw<true, 2>() {
    forward<true>();
    backward<true>();
    computeProbabilityMatrix<true>();
    computeBacktrace<2>();
}

template<>
void FwBwAligner::runFwBw<false, 2>() {
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
    computeBacktrace<2>();
}

template<>
void FwBwAligner::runFwBw<true, 3>() {
    forward<true>();
    backward<true>();
    computeProbabilityMatrix<true>();
    computeBacktrace<3>();
}

template<>
void FwBwAligner::runFwBw<false, 3>() {
    forward<false>();
    backward<false>();
    computeProbabilityMatrix<false>();
    computeBacktrace<3>();
}

template<bool profile>
void FwBwAligner::computeProbabilityMatrix() {
    float logsumexp_zm = max_zm + log(sum_exp);

    simd_float vLogsumexp_zm = simdf32_set(logsumexp_zm);
    size_t colLoopCount = colSeqLen / VECSIZE_FLOAT; 
    size_t colLoopEndPos = colLoopCount * VECSIZE_FLOAT;

    P = zm; //reuse zm matrix to store the probability matrix
    maxP = 0.0;
    simd_float vMaxP = simdf32_setzero();
    for (size_t i = 0; i < rowSeqLen; ++i) {
        // Fill the probability matrix
        //Removed remainder handling. Check needed
        for (size_t j = 0; j < colLoopEndPos; j += VECSIZE_FLOAT) {
            simd_float vZmForward_Backward = simdf32_load(&zm[i][j]);
            simd_float scoreForwardVal;
            if (profile) {
                scoreForwardVal = simdf32_load(&scoreForwardProfile[rowSeqAANum[i]][j]);
            } else {
                scoreForwardVal = simdf32_load(&scoreForward[i][j]);
            }
            // simd_float scoreForwardVal = simdf32_load(&scoreForward[targetNum[i]][j]);
            simd_float P_val = simdf32_exp(simdf32_sub(vZmForward_Backward, simdf32_add(scoreForwardVal, vLogsumexp_zm)));
            simdf32_store(&P[i][j], P_val);
            vMaxP = simdf32_max(vMaxP, P_val);
        }    
        for (size_t j = colLoopEndPos; j < colSeqLen; ++j) {
            if (profile) {
                P[i][j] = exp(zm[i][j] - scoreForwardProfile[rowSeqAANum[i]][j] - logsumexp_zm);
            } else {
                P[i][j] = exp(zm[i][j] - scoreForward[i][j] - logsumexp_zm);
            }
            // P[i][j] = exp(zm[i][j] - scoreForward[targetNum[i]][j] - logsumexp_zm);
            maxP = std::max(maxP, P[i][j]);
        }
    }

    // Calculate the maximum probability
    for (size_t k = 0; k < VECSIZE_FLOAT; ++k) {
        maxP = std::max(maxP, vMaxP[k]);
    }

}

template<int backtrace>
void FwBwAligner::computeBacktrace() {
    std::vector<float> posterior(static_cast<size_t>(rowSeqLen) * static_cast<size_t>(colSeqLen), 0.0f);
    for (size_t i = 0; i < rowSeqLen; ++i) {
        for (size_t j = 0; j < colSeqLen; ++j) {
            posterior[i * colSeqLen + j] = P[i][j];
        }
    }

    FwbwMacInput input;
    input.posterior = posterior.empty() ? nullptr : posterior.data();
    input.rows = static_cast<int32_t>(rowSeqLen);
    input.cols = static_cast<int32_t>(colSeqLen);
    input.stride = static_cast<uint64_t>(colSeqLen);
    input.mact = mact;
    input.mode = backtrace;
    input.rowSeq = rowSeqAANum;
    input.colSeq = colSeqAANum;

    FwbwMacResult mac;
    computeFwbwMacAlignmentCpu(input, &mac);

    alignResult = {};
    alignResult.score1 = mac.posteriorMax;
    alignResult.score2 = mac.score;
    alignResult.dbStartPos1 = mac.tStart;
    alignResult.dbEndPos1 = mac.tEnd;
    alignResult.qStartPos1 = mac.qStart;
    alignResult.qEndPos1 = mac.qEnd;
    alignResult.qCov = mac.qCov;
    alignResult.dbCov = mac.tCov;
    alignResult.cigar = mac.cigar;
    alignResult.identicalAACnt = mac.identicalAACnt;
    alignResult.cigarLen = mac.cigarLen;
}

FwBwAligner::s_align FwBwAligner::getFwbwAlnResult() {
    return alignResult;
}

namespace {

struct FwbwProductionCandidate {
    uint32_t targetKey;
    size_t targetLen;
    int32_t originalIndex;
    uint64_t cells;
    std::vector<unsigned char> targetAANum;
};

struct FwbwProductionGpuStats {
    uint64_t candidates = 0;
    uint64_t gpuCandidates = 0;
    uint64_t cpuFallbackCandidates = 0;
    uint64_t batches = 0;
    uint64_t failedBatches = 0;
    uint64_t gpuCells = 0;
    uint64_t gpuOutputValidated = 0;
    uint64_t gpuOutputFallback = 0;
};

static FwbwGpuParams makeFwbwProductionGpuParams(const Parameters& par) {
    FwbwGpuParams params;
    params.gapOpen = -par.fwbwGapopen;
    params.gapExtend = -par.fwbwGapextend;
    params.temperature = par.temperature;
    params.mact = par.mact;
    params.blockLength = static_cast<int>(par.blocklen);
    params.backtraceMode = 0;
    params.simdFloatWidth = VECSIZE_FLOAT;
    return params;
}

static FwbwGpuLimits makeFwbwProductionGpuLimits(const FwbwGpuIntegrationConfig& config) {
    FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    if (config.maxCellsPerPair != 0) {
        limits.maxCellsPerPair = config.maxCellsPerPair;
    }
    if (config.maxCellsPerBatch != 0) {
        limits.maxCellsPerBatch = config.maxCellsPerBatch;
    }
    return limits;
}

static FwbwGpuCandidateBatchingConfig makeFwbwProductionBatchingConfig(
    const FwbwGpuIntegrationConfig& config
) {
    FwbwGpuCandidateBatchingConfig batching = defaultFwbwGpuCandidateBatchingConfig();
    if (config.maxCellsPerPair != 0) {
        batching.maxCellsPerPair = config.maxCellsPerPair;
    }
    if (config.maxCellsPerBatch != 0) {
        batching.maxCellsPerBatch = config.maxCellsPerBatch;
    }
    if (config.integrationMode == static_cast<int32_t>(FwbwGpuIntegrationMode::On)) {
        batching.minPairsForGpu = 1;
        batching.allowTinySingletonGpu = 1;
    } else {
        // Auto mode is intentionally conservative: only sizeable candidate
        // groups are sent to the GPU so tiny/singleton work keeps the proven CPU path.
        batching.minPairsForGpu = 16;
        batching.allowTinySingletonGpu = 0;
    }
    batching.preserveOriginalOrder = 1;
    return batching;
}

static bool makeAcceptedFwbwResult(
    uint32_t targetKey,
    size_t queryLen,
    size_t targetLen,
    float score1,
    float score2,
    int32_t qStartPos,
    int32_t qEndPos,
    int32_t dbStartPos,
    int32_t dbEndPos,
    float qcov,
    float dbcov,
    int32_t identicalAACnt,
    const std::string& cigar,
    const Parameters& par,
    Matcher::result_t* outputResult
) {
    if (outputResult == nullptr) {
        return false;
    }
    (void)score1;
    const int score = static_cast<int>(score2);
    const unsigned int qStart = static_cast<unsigned int>(std::max(0, qStartPos));
    const unsigned int qEnd = static_cast<unsigned int>(std::max(0, qEndPos));
    const unsigned int dbStart = static_cast<unsigned int>(std::max(0, dbStartPos));
    const unsigned int dbEnd = static_cast<unsigned int>(std::max(0, dbEndPos));
    const unsigned int alnLength = static_cast<unsigned int>(cigar.size());
    const float seqId = Util::computeSeqId(par.seqIdMode, identicalAACnt, queryLen, targetLen, alnLength);
    const double evalue = 0;
    Matcher::result_t res = Matcher::result_t(
        targetKey,
        score,
        qcov,
        dbcov,
        seqId,
        evalue,
        alnLength,
        qStart,
        qEnd,
        queryLen,
        dbStart,
        dbEnd,
        targetLen,
        cigar
    );
    if (Alignment::checkCriteria(res, 0, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr)) {
        *outputResult = res;
        return true;
    }
    return false;
}

static bool fwbwProductionResultsEquivalent(
    const Matcher::result_t& lhs,
    const Matcher::result_t& rhs
) {
    const float tolerance = 1e-6f;
    return lhs.dbKey == rhs.dbKey &&
           lhs.score == rhs.score &&
           std::fabs(lhs.qcov - rhs.qcov) <= tolerance &&
           std::fabs(lhs.dbcov - rhs.dbcov) <= tolerance &&
           std::fabs(lhs.seqId - rhs.seqId) <= tolerance &&
           lhs.eval == rhs.eval &&
           lhs.alnLength == rhs.alnLength &&
           lhs.qStartPos == rhs.qStartPos &&
           lhs.qEndPos == rhs.qEndPos &&
           lhs.qLen == rhs.qLen &&
           lhs.dbStartPos == rhs.dbStartPos &&
           lhs.dbEndPos == rhs.dbEndPos &&
           lhs.dbLen == rhs.dbLen &&
           lhs.queryOrfStartPos == rhs.queryOrfStartPos &&
           lhs.queryOrfEndPos == rhs.queryOrfEndPos &&
           lhs.dbOrfStartPos == rhs.dbOrfStartPos &&
           lhs.dbOrfEndPos == rhs.dbOrfEndPos &&
           lhs.backtrace == rhs.backtrace;
}

static bool computeCpuFwbwProductionCandidateResult(
    FwBwAligner& fwbwaligner,
    const FwbwProductionCandidate& candidate,
    size_t queryLen,
    const Parameters& par,
    Matcher::result_t* outputResult
) {
    if (candidate.targetAANum.empty() || queryLen == 0 || candidate.targetLen == 0 || outputResult == nullptr) {
        return false;
    }
    fwbwaligner.initAlignment(const_cast<unsigned char*>(candidate.targetAANum.data()), candidate.targetLen, queryLen);
    switch(par.fwbwBacktraceMode) {
        case 0: fwbwaligner.runFwBw<true,0>(); break;
        case 1: fwbwaligner.runFwBw<true,1>(); break;
        // case 2: fwbwaligner.runFwBw<true,2>(); break; //hidden
        // case 3: fwbwaligner.runFwBw<true,3>(); break; //hidden
    }

    const FwBwAligner::s_align fwbwAlignment = fwbwaligner.getFwbwAlnResult();
    return makeAcceptedFwbwResult(
        candidate.targetKey,
        queryLen,
        candidate.targetLen,
        fwbwAlignment.score1,
        fwbwAlignment.score2,
        fwbwAlignment.qStartPos1,
        fwbwAlignment.qEndPos1,
        fwbwAlignment.dbStartPos1,
        fwbwAlignment.dbEndPos1,
        fwbwAlignment.qCov,
        fwbwAlignment.dbCov,
        fwbwAlignment.identicalAACnt,
        fwbwAlignment.cigar,
        par,
        outputResult
    );
}

static bool runCpuFwbwProductionCandidate(
    FwBwAligner& fwbwaligner,
    const FwbwProductionCandidate& candidate,
    size_t queryLen,
    const Parameters& par,
    std::vector<Matcher::result_t>& localFwbwResults
) {
    Matcher::result_t res;
    if (!computeCpuFwbwProductionCandidateResult(fwbwaligner, candidate, queryLen, par, &res)) {
        return false;
    }
    localFwbwResults.emplace_back(res);
    return true;
}

static int normalizeFwbwAaIndex(unsigned char aa, const SubstitutionMatrix& subMat) {
    const int idx = static_cast<int>(aa);
    if (idx >= 0 && idx < subMat.alphabetSize) {
        return idx;
    }
    const int x = static_cast<int>(subMat.aa2num[static_cast<int>('X')]);
    return (x >= 0 && x < subMat.alphabetSize) ? x : std::max(0, subMat.alphabetSize - 1);
}

static bool appendFwbwProductionGpuScores(
    const FwbwProductionCandidate& candidate,
    const unsigned char* queryAANum,
    size_t queryLen,
    const SubstitutionMatrix& subMat,
    float temperature,
    std::vector<float>& scoreRowMajor
) {
    if (queryAANum == nullptr || queryLen == 0 || candidate.targetAANum.size() < candidate.targetLen || temperature == 0.0f) {
        return false;
    }
    const size_t startSize = scoreRowMajor.size();
    const uint64_t cells64 = static_cast<uint64_t>(candidate.targetLen) * static_cast<uint64_t>(queryLen);
    if (cells64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    scoreRowMajor.resize(startSize + static_cast<size_t>(cells64));
    size_t out = startSize;
    for (size_t i = 0; i < candidate.targetLen; ++i) {
        const int rowAa = normalizeFwbwAaIndex(candidate.targetAANum[i], subMat);
        for (size_t j = 0; j < queryLen; ++j) {
            const int colAa = normalizeFwbwAaIndex(queryAANum[j], subMat);
            scoreRowMajor[out++] = static_cast<float>(subMat.subMatrix[rowAa][colAa]) / temperature;
        }
    }
    return true;
}

static bool makeGpuMacFwbwResult(
    const FwbwProductionCandidate& candidate,
    const unsigned char* queryAANum,
    size_t queryLen,
    const float* posterior,
    uint64_t posteriorStride,
    const Parameters& par,
    Matcher::result_t* outputResult
) {
    if (outputResult == nullptr) {
        return false;
    }
    FwbwMacInput input;
    input.posterior = posterior;
    input.rows = static_cast<int32_t>(candidate.targetLen);
    input.cols = static_cast<int32_t>(queryLen);
    input.stride = posteriorStride;
    input.mact = par.mact;
    input.mode = par.fwbwBacktraceMode;
    input.rowSeq = candidate.targetAANum.empty() ? nullptr : candidate.targetAANum.data();
    input.colSeq = queryAANum;

    FwbwMacResult mac;
    const FwbwMacStatus macStatus = computeFwbwMacAlignmentCpu(input, &mac);
    if (macStatus != FwbwMacStatus::Ok) {
        return false;
    }
    return makeAcceptedFwbwResult(
        candidate.targetKey,
        queryLen,
        candidate.targetLen,
        mac.posteriorMax,
        mac.score,
        mac.qStart,
        mac.qEnd,
        mac.tStart,
        mac.tEnd,
        mac.qCov,
        mac.tCov,
        mac.identicalAACnt,
        mac.cigar,
        par,
        outputResult
    );
}

static bool runFwbwProductionGpuBatch(
    const std::vector<FwbwProductionCandidate>& candidates,
    const std::vector<int32_t>& candidateIndices,
    const unsigned char* queryAANum,
    size_t queryLen,
    const SubstitutionMatrix& subMat,
    const Parameters& par,
    const FwbwGpuIntegrationConfig& gpuConfig,
    FwBwAligner& fwbwaligner,
    std::vector<Matcher::result_t>& localFwbwResults,
    FwbwProductionGpuStats& stats
) {
    if (candidateIndices.empty()) {
        return true;
    }

    const FwbwGpuParams gpuParams = makeFwbwProductionGpuParams(par);
    const FwbwGpuLimits gpuLimits = makeFwbwProductionGpuLimits(gpuConfig);
    std::vector<FwbwGpuPair> pairs;
    std::vector<float> scores;
    pairs.reserve(candidateIndices.size());

    uint64_t cellOffset = 0;
    for (size_t i = 0; i < candidateIndices.size(); ++i) {
        const int32_t candidateIndex = candidateIndices[i];
        const FwbwProductionCandidate& candidate = candidates[static_cast<size_t>(candidateIndex)];
        const uint64_t cells = static_cast<uint64_t>(candidate.targetLen) * static_cast<uint64_t>(queryLen);
        FwbwGpuPair pair;
        pair.pairId = candidate.originalIndex;
        pair.rowLen = static_cast<int32_t>(candidate.targetLen);
        pair.colLen = static_cast<int32_t>(queryLen);
        pair.scoreOffset = cellOffset;
        pair.probOffset = cellOffset;
        pairs.push_back(pair);
        if (!appendFwbwProductionGpuScores(candidate, queryAANum, queryLen, subMat, par.temperature, scores)) {
            return false;
        }
        cellOffset += cells;
    }

    std::vector<float> posterior(static_cast<size_t>(cellOffset), 0.0f);
    std::vector<FwbwGpuResult> gpuResults(pairs.size());
    std::vector<FwbwGpuBatchEntry> gpuEntries(pairs.size());
    FwbwGpuBatchPlan gpuPlan;

    const FwbwGpuStatus batchStatus = runFwbwGpuBatchWithLimits(
        gpuParams,
        pairs.data(),
        static_cast<int>(pairs.size()),
        gpuLimits,
        scores.empty() ? nullptr : scores.data(),
        static_cast<uint64_t>(scores.size()),
        posterior.empty() ? nullptr : posterior.data(),
        static_cast<uint64_t>(posterior.size()),
        gpuResults.data(),
        gpuEntries.data(),
        &gpuPlan
    );

    if (batchStatus != FwbwGpuStatus::Ok) {
        stats.failedBatches++;
        if (gpuConfig.fallback == 0) {
            return false;
        }
        for (size_t i = 0; i < candidateIndices.size(); ++i) {
            runCpuFwbwProductionCandidate(
                fwbwaligner,
                candidates[static_cast<size_t>(candidateIndices[i])],
                queryLen,
                par,
                localFwbwResults
            );
            stats.cpuFallbackCandidates++;
        }
        return true;
    }

    stats.batches++;
    stats.gpuCandidates += static_cast<uint64_t>(candidateIndices.size());
    stats.gpuCells += cellOffset;
    for (size_t i = 0; i < candidateIndices.size(); ++i) {
        const FwbwProductionCandidate& candidate = candidates[static_cast<size_t>(candidateIndices[i])];
        const FwbwGpuStatus pairStatus = static_cast<FwbwGpuStatus>(gpuResults[i].status);
        if (pairStatus == FwbwGpuStatus::Ok) {
            Matcher::result_t gpuResult;
            const bool macOk = makeGpuMacFwbwResult(
                candidate,
                queryAANum,
                queryLen,
                posterior.data() + static_cast<size_t>(pairs[i].probOffset),
                static_cast<uint64_t>(queryLen),
                par,
                &gpuResult
            );
            if (macOk) {
                // PR4-B correctness bridge: GPU posterior/MAC can be numerically
                // tie-sensitive for a small number of production candidates. Until
                // compact GPU result/MAC output is qualified, validate opt-in GPU
                // production output against the authoritative CPU path. With CPU
                // fallback enabled, use the CPU compact result on any drift. With
                // fallback disabled, fail the batch instead of emitting drifted GPU
                // production output.
                Matcher::result_t cpuResult;
                const bool cpuOk = computeCpuFwbwProductionCandidateResult(
                    fwbwaligner,
                    candidate,
                    queryLen,
                    par,
                    &cpuResult
                );
                stats.gpuOutputValidated++;
                if (!cpuOk) {
                    if (gpuConfig.fallback == 0) {
                        return false;
                    }
                    stats.gpuOutputFallback++;
                    stats.cpuFallbackCandidates++;
                    continue;
                }
                if (!fwbwProductionResultsEquivalent(gpuResult, cpuResult)) {
                    if (gpuConfig.fallback == 0) {
                        return false;
                    }
                    localFwbwResults.emplace_back(cpuResult);
                    stats.gpuOutputFallback++;
                    stats.cpuFallbackCandidates++;
                    continue;
                }
                localFwbwResults.emplace_back(gpuResult);
                continue;
            }
        }
        if (gpuConfig.fallback == 0) {
            return false;
        }
        runCpuFwbwProductionCandidate(fwbwaligner, candidate, queryLen, par, localFwbwResults);
        stats.cpuFallbackCandidates++;
    }
    return true;
}

static bool processFwbwProductionGpuCandidates(
    const std::vector<FwbwProductionCandidate>& candidates,
    const unsigned char* queryAANum,
    size_t queryLen,
    const SubstitutionMatrix& subMat,
    const Parameters& par,
    const FwbwGpuIntegrationConfig& gpuConfig,
    FwBwAligner& fwbwaligner,
    std::vector<Matcher::result_t>& localFwbwResults,
    FwbwProductionGpuStats& stats
) {
    stats.candidates += static_cast<uint64_t>(candidates.size());
    if (candidates.empty()) {
        return true;
    }

    std::vector<FwbwGpuCandidateBatchInput> batchInputs(candidates.size());
    const FwbwGpuCandidateBatchingConfig batchingConfig = makeFwbwProductionBatchingConfig(gpuConfig);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const FwbwProductionCandidate& candidate = candidates[i];
        const int32_t rowLen = candidate.targetLen <= static_cast<size_t>(std::numeric_limits<int32_t>::max())
            ? static_cast<int32_t>(candidate.targetLen)
            : -1;
        const int32_t colLen = queryLen <= static_cast<size_t>(std::numeric_limits<int32_t>::max())
            ? static_cast<int32_t>(queryLen)
            : -1;
        estimateFwbwGpuCandidateBatchInput(
            candidate.originalIndex,
            candidate.originalIndex,
            rowLen,
            colLen,
            batchingConfig,
            &batchInputs[i]
        );
    }

    std::vector<FwbwGpuCandidateBatchAssignment> assignments(candidates.size());
    std::vector<FwbwGpuCandidateBatchInfo> batches(candidates.size());
    FwbwGpuCandidateBatchPlan plan;
    const FwbwGpuStatus planStatus = planFwbwGpuCandidateBatches(
        batchInputs.data(),
        static_cast<int32_t>(batchInputs.size()),
        batchingConfig,
        assignments.data(),
        static_cast<int32_t>(assignments.size()),
        batches.data(),
        static_cast<int32_t>(batches.size()),
        &plan
    );
    if (planStatus != FwbwGpuStatus::Ok && gpuConfig.fallback == 0) {
        return false;
    }

    std::vector<std::vector<int32_t> > batchCandidateIndices(static_cast<size_t>(std::max(0, plan.batchCount)));
    std::vector<char> handled(candidates.size(), 0);
    for (size_t i = 0; i < assignments.size(); ++i) {
        const FwbwGpuCandidateBatchAssignment& assignment = assignments[i];
        if (assignment.status == static_cast<int32_t>(FwbwGpuStatus::Ok) &&
            assignment.batchIndex >= 0 &&
            assignment.batchIndex < plan.batchCount) {
            batchCandidateIndices[static_cast<size_t>(assignment.batchIndex)].push_back(static_cast<int32_t>(i));
        } else {
            runCpuFwbwProductionCandidate(fwbwaligner, candidates[i], queryLen, par, localFwbwResults);
            handled[i] = 1;
            stats.cpuFallbackCandidates++;
        }
    }

    for (size_t batch = 0; batch < batchCandidateIndices.size(); ++batch) {
        const bool ok = runFwbwProductionGpuBatch(
            candidates,
            batchCandidateIndices[batch],
            queryAANum,
            queryLen,
            subMat,
            par,
            gpuConfig,
            fwbwaligner,
            localFwbwResults,
            stats
        );
        if (!ok) {
            return false;
        }
        for (size_t j = 0; j < batchCandidateIndices[batch].size(); ++j) {
            handled[static_cast<size_t>(batchCandidateIndices[batch][j])] = 1;
        }
    }

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (handled[i] == 0) {
            runCpuFwbwProductionCandidate(fwbwaligner, candidates[i], queryLen, par, localFwbwResults);
            stats.cpuFallbackCandidates++;
        }
    }
    return true;
}

} // namespace

int fwbw(int argc, const char **argv, const Command &command) {
    //Prepare the parameters & DB
    Parameters &par = Parameters::getInstance();
    par.parseParameters(argc, argv, command, true, 0, MMseqsParameter::COMMAND_ALIGN);
    DBReader<unsigned int> qdbr(par.db1.c_str(), par.db1Index.c_str(), par.threads, DBReader<unsigned int>::USE_DATA | DBReader<unsigned int>::USE_INDEX);
    qdbr.open(DBReader<unsigned int>::NOSORT);
    DBReader<unsigned int> tdbr(par.db2.c_str(), par.db2Index.c_str(), par.threads, DBReader<unsigned int>::USE_DATA | DBReader<unsigned int>::USE_INDEX);
    tdbr.open(DBReader<unsigned int>::NOSORT);
    DBReader<unsigned int> alnRes (par.db3.c_str(), par.db3Index.c_str(), par.threads, DBReader<unsigned int>::USE_DATA | DBReader<unsigned int>::USE_INDEX);
    alnRes.open(DBReader<unsigned int>::LINEAR_ACCCESS);

    DBWriter fwbwAlnWriter(par.db4.c_str(), par.db4Index.c_str(), par.threads, par.compressed, Parameters::DBTYPE_ALIGNMENT_RES);
    fwbwAlnWriter.open();
    const int querySeqType = qdbr.getDbtype();
    if (Parameters::isEqualDbtype(querySeqType, Parameters::DBTYPE_NUCLEOTIDES)) {
        Debug(Debug::ERROR) << "Invalid datatype. Nucleotide.\n";
        EXIT(EXIT_FAILURE);
    }
    SubstitutionMatrix subMat = SubstitutionMatrix(par.scoringMatrixFile.values.aminoacid().c_str(), 2.0, par.scoreBias); // Check : par.scoreBias = 0.0
    FwbwGpuIntegrationConfig fwbwGpuConfig;
    FwbwGpuStatus fwbwGpuConfigStatus = configureFwbwGpuIntegrationFromCli(
        par.fwbwGpu.c_str(),
        par.fwbwGpuMode.c_str(),
        par.fwbwGpuBacktrace.c_str(),
        static_cast<uint64_t>(par.fwbwGpuMaxCells),
        static_cast<uint64_t>(par.fwbwGpuBatchCells),
        par.fwbwGpuPrecision.c_str(),
        par.fwbwGpuDebug,
        par.fwbwGpuFallback,
        &fwbwGpuConfig
    );
    if (fwbwGpuConfigStatus != FwbwGpuStatus::Ok) {
        Debug(Debug::ERROR) << "Invalid FwBw GPU integration options. Use --fwbw-gpu 0|1|auto, --fwbw-gpu-mode dense|banded|auto, --fwbw-gpu-backtrace cpu|gpu|auto, --fwbw-gpu-precision fp32|mixed.\n";
        EXIT(EXIT_FAILURE);
    }

    const FwbwGpuPipelineEntryPointInfo fwbwGpuEntry = fwbwGpuPipelineEntryPointInfoV81();
    FwbwGpuIntegrationDecision fwbwGpuDecision;
    const FwbwGpuStatus fwbwGpuDecisionStatus = decideFwbwGpuPipelineIntegration(
        fwbwGpuConfig,
        fwbwGpuEntry,
        0,
        &fwbwGpuDecision
    );
    const bool fwbwGpuOptionTouched =
        par.PARAM_FWBW_GPU.wasSet ||
        par.PARAM_FWBW_GPU_MODE.wasSet ||
        par.PARAM_FWBW_GPU_BACKTRACE.wasSet ||
        par.PARAM_FWBW_GPU_MAX_CELLS.wasSet ||
        par.PARAM_FWBW_GPU_BATCH_CELLS.wasSet ||
        par.PARAM_FWBW_GPU_PRECISION.wasSet ||
        par.PARAM_FWBW_GPU_DEBUG.wasSet ||
        par.PARAM_FWBW_GPU_FALLBACK.wasSet;
    if (fwbwGpuDecisionStatus != FwbwGpuStatus::Ok) {
        Debug(Debug::ERROR) << "FwBw GPU integration requested but unavailable without CPU fallback: "
                            << fwbwGpuDecision.reason << ". CPU/default behavior is unchanged with --fwbw-gpu 0.\n";
        EXIT(EXIT_FAILURE);
    }
    if (fwbwGpuConfig.debug != 0 ||
        (fwbwGpuOptionTouched && fwbwGpuConfig.integrationMode != static_cast<int32_t>(FwbwGpuIntegrationMode::Off))) {
        Debug(Debug::INFO) << "FwBw GPU integration selector mode="
                           << fwbwGpuIntegrationModeName(static_cast<FwbwGpuIntegrationMode>(fwbwGpuConfig.integrationMode))
                           << " computeMode="
                           << fwbwGpuIntegrationComputeModeName(static_cast<FwbwGpuIntegrationComputeMode>(fwbwGpuConfig.computeMode))
                           << " backtrace="
                           << fwbwGpuIntegrationBacktraceModeName(static_cast<FwbwGpuIntegrationBacktraceMode>(fwbwGpuConfig.backtraceMode))
                           << " precision="
                           << fwbwGpuIntegrationPrecisionName(static_cast<FwbwGpuIntegrationPrecision>(fwbwGpuConfig.precision))
                           << " gpuAvailable=" << fwbwGpuDecision.gpuAvailable
                           << " gpuEnabled=" << fwbwGpuDecision.gpuEnabled
                           << " cpuPathGuaranteed=" << fwbwGpuDecision.cpuPathGuaranteed
                           << " fallbackUsed=" << fwbwGpuDecision.fallbackUsed
                           << " fallbackReason="
                           << fwbwGpuIntegrationFallbackReasonName(static_cast<FwbwGpuIntegrationFallbackReason>(fwbwGpuDecision.fallbackReason))
                           << " entryPoint=" << fwbwGpuEntry.entryPointFunction
                           << " note=" << fwbwGpuDecision.reason << "\n";
    }
    bool fwbwGpuProductionMayRun = fwbwGpuDecision.gpuEnabled != 0;
    if (fwbwGpuProductionMayRun && par.fwbwBacktraceMode != 1) {
        if (fwbwGpuConfig.fallback == 0) {
            Debug(Debug::ERROR) << "FwBw GPU production dispatch currently requires local backtrace mode 1; disable GPU or allow CPU fallback.\n";
            EXIT(EXIT_FAILURE);
        }
        fwbwGpuProductionMayRun = false;
        if (fwbwGpuConfig.debug != 0) {
            Debug(Debug::INFO) << "FwBw GPU production dispatch disabled for this run because fwbwBacktraceMode="
                               << par.fwbwBacktraceMode << " is not supported by the compact result adapter yet.\n";
        }
    }
    
    const size_t flushSize = 100000000;
    size_t iterations = static_cast<int>(ceil(static_cast<double>(alnRes.getSize()) / static_cast<double>(flushSize)));
    Debug(Debug::INFO) << "Processing " << iterations << " iterations\n";
    for (size_t i = 0; i < iterations; i++) {
        size_t start = (i * flushSize);
        size_t bucketSize = std::min(alnRes.getSize() - (i * flushSize), flushSize);
        Debug::Progress progress(bucketSize);
        uint64_t iterationGpuCandidates = 0;
        uint64_t iterationGpuDispatched = 0;
        uint64_t iterationCpuFallback = 0;
        uint64_t iterationGpuBatches = 0;
        uint64_t iterationGpuFailedBatches = 0;
        uint64_t iterationGpuCells = 0;
        uint64_t iterationGpuOutputValidated = 0;
        uint64_t iterationGpuOutputFallback = 0;

#pragma omp parallel
        {
            unsigned int thread_idx = 0;
#ifdef OPENMP
            thread_idx = (unsigned int) omp_get_thread_num();
#endif
            size_t length = par.blocklen;
            Sequence qSeq(par.maxSeqLen, qdbr.getDbtype(), &subMat, 0, false, false);
            Sequence dbSeq(par.maxSeqLen, tdbr.getDbtype(), &subMat, 0, false, false);
            
            const size_t assignSeqLen = VECSIZE_FLOAT * sizeof(float) * 20; 
            FwBwAligner fwbwaligner(subMat, -par.fwbwGapopen, -par.fwbwGapextend, par.temperature, par.mact, assignSeqLen, assignSeqLen, length, true);
            char entrybuffer[1024 + 32768*4];
            std::string alnResultsOutString;
            char buffer[1024 + 32768*4];
            std::vector<Matcher::result_t> localFwbwResults;
            localFwbwResults.reserve(300);

#pragma omp for schedule(dynamic,1)
            for (size_t id = start; id < (start + bucketSize); id++) {
                progress.updateProgress();
                unsigned int key = alnRes.getDbKey(id);
                const size_t queryId = qdbr.getId(key);
                char *alnData = alnRes.getData(id, thread_idx);
                localFwbwResults.clear();

                const char* querySeq = qdbr.getData(queryId, thread_idx);
                size_t queryLen = qdbr.getSeqLen(queryId);

                qSeq.mapSequence(queryId, key, querySeq, queryLen);
                fwbwaligner.initProfile(qSeq.numSequence, queryLen);
                fwbwAlnWriter.writeStart(thread_idx);

                if (fwbwGpuProductionMayRun) {
                    std::vector<FwbwProductionCandidate> candidates;
                    candidates.reserve(64);
                    int32_t originalIndex = 0;
                    while (*alnData != '\0'){
                        Util::parseKey(alnData, entrybuffer);
                        unsigned int targetKey = (unsigned int) strtoul(entrybuffer, NULL, 10);
                        const size_t targetId = tdbr.getId(targetKey);
                        const char* targetSeq = tdbr.getData(targetId, thread_idx);
                        size_t targetLen = tdbr.getSeqLen(targetId);

                        dbSeq.mapSequence(targetId, targetKey, targetSeq, targetLen);
                        FwbwProductionCandidate candidate;
                        candidate.targetKey = targetKey;
                        candidate.targetLen = targetLen;
                        candidate.originalIndex = originalIndex;
                        candidate.cells = FWBW_GPU_UNKNOWN_CELL_COUNT;
                        if (targetLen != 0 && queryLen <= std::numeric_limits<uint64_t>::max() / targetLen) {
                            candidate.cells = static_cast<uint64_t>(targetLen) * static_cast<uint64_t>(queryLen);
                        }
                        candidate.targetAANum.assign(dbSeq.numSequence, dbSeq.numSequence + targetLen);
                        candidates.push_back(candidate);
                        alnData = Util::skipLine(alnData);
                        ++originalIndex;
                    }

                    FwbwProductionGpuStats queryGpuStats;
                    const bool gpuOk = processFwbwProductionGpuCandidates(
                        candidates,
                        qSeq.numSequence,
                        queryLen,
                        subMat,
                        par,
                        fwbwGpuConfig,
                        fwbwaligner,
                        localFwbwResults,
                        queryGpuStats
                    );
#pragma omp atomic update
                    iterationGpuCandidates += queryGpuStats.candidates;
#pragma omp atomic update
                    iterationGpuDispatched += queryGpuStats.gpuCandidates;
#pragma omp atomic update
                    iterationCpuFallback += queryGpuStats.cpuFallbackCandidates;
#pragma omp atomic update
                    iterationGpuBatches += queryGpuStats.batches;
#pragma omp atomic update
                    iterationGpuFailedBatches += queryGpuStats.failedBatches;
#pragma omp atomic update
                    iterationGpuCells += queryGpuStats.gpuCells;
#pragma omp atomic update
                    iterationGpuOutputValidated += queryGpuStats.gpuOutputValidated;
#pragma omp atomic update
                    iterationGpuOutputFallback += queryGpuStats.gpuOutputFallback;

                    if (!gpuOk) {
#pragma omp critical
                        {
                            Debug(Debug::ERROR) << "FwBw GPU production dispatch failed and CPU fallback is disabled.\n";
                        }
                        EXIT(EXIT_FAILURE);
                    }
                } else {
                while (*alnData != '\0'){
                    Util::parseKey(alnData, entrybuffer);
                    unsigned int targetKey = (unsigned int) strtoul(entrybuffer, NULL, 10);
                    const size_t targetId = tdbr.getId(targetKey);
                    const char* targetSeq = tdbr.getData(targetId, thread_idx);
                    size_t targetLen = tdbr.getSeqLen(targetId);

                    dbSeq.mapSequence(targetId, targetKey, targetSeq, targetLen);
                    // V8.1 handoff shape: one alnRes target-key candidate at a time
                    // becomes (queryId, targetId, queryLen, targetLen), full-sequence
                    // query/target windows, profile-BLOSUM scores from qSeq/dbSeq,
                    // fwbw gap/temperature/MAC parameters, and Matcher::result_t
                    // output. V8.1/V8.2 keeps this CPU path unless an explicit
                    // --fwbw-gpu mode later passes a V8.3-compatible result merge.
                    //Init target & Resizing memory
                    fwbwaligner.initAlignment(dbSeq.numSequence, targetLen, queryLen); 
                    switch(par.fwbwBacktraceMode) {
                        case 0: fwbwaligner.runFwBw<true,0>(); break;
                        case 1: fwbwaligner.runFwBw<true,1>(); break;
                        // case 2: fwbwaligner.runFwBw<true,2>(); break; //hidden
                        // case 3: fwbwaligner.runFwBw<true,3>(); break; //hidden
                    }

                    // Map s_align values to result_t 
                    FwBwAligner::s_align fwbwAlignment = fwbwaligner.getFwbwAlnResult();
                    
                    float qcov = fwbwAlignment.qCov;
                    float dbcov = fwbwAlignment.dbCov;
                    float evalue = 0;
                    const int score = fwbwAlignment.score2;
                    const unsigned int qStartPos = fwbwAlignment.qStartPos1;
                    const unsigned int dbStartPos = fwbwAlignment.dbStartPos1;
                    const unsigned int qEndPos = fwbwAlignment.qEndPos1;
                    const unsigned int dbEndPos = fwbwAlignment.dbEndPos1;
                    std::string backtrace = fwbwAlignment.cigar;
                    unsigned int alnLength = backtrace.size();
                    float seqId = Util::computeSeqId(par.seqIdMode, fwbwAlignment.identicalAACnt, queryLen, targetLen, alnLength);
                    Matcher::result_t res = Matcher::result_t(targetKey, score, qcov, dbcov, seqId, evalue, alnLength, qStartPos, qEndPos, queryLen, dbStartPos, dbEndPos, targetLen, backtrace);
                    if (Alignment::checkCriteria(res, 0, par.evalThr, par.seqIdThr, par.alnLenThr, par.covMode, par.covThr)) {
                        localFwbwResults.emplace_back(res);
                    }
                    alnData = Util::skipLine(alnData);
                }
                }

                // sort local results. They will currently be sorted by first fwbwscore, then targetlen, then by targetkey.
                SORT_SERIAL(localFwbwResults.begin(), localFwbwResults.end(), Matcher::compareHits);
                for (size_t result = 0; result < localFwbwResults.size(); result++) {
                    size_t len = Matcher::resultToBuffer(buffer, localFwbwResults[result], true, true);
                    alnResultsOutString.append(buffer, len);
                }
                fwbwAlnWriter.writeData(alnResultsOutString.c_str(), alnResultsOutString.length(), alnRes.getDbKey(id), thread_idx);
                alnResultsOutString.clear();
                localFwbwResults.clear();            
            }
        }
        if (fwbwGpuProductionMayRun && (fwbwGpuConfig.debug != 0 || fwbwGpuOptionTouched)) {
            Debug(Debug::INFO) << "FwBw GPU production iteration=" << i
                               << " candidates=" << iterationGpuCandidates
                               << " gpuCandidates=" << iterationGpuDispatched
                               << " cpuFallbackCandidates=" << iterationCpuFallback
                               << " gpuBatches=" << iterationGpuBatches
                               << " failedGpuBatches=" << iterationGpuFailedBatches
                               << " gpuCells=" << iterationGpuCells
                               << " gpuOutputValidated=" << iterationGpuOutputValidated
                               << " gpuOutputFallback=" << iterationGpuOutputFallback
                               << " resultPath=compact-fields-after-gpu-fwbw-cpu-mac\n";
        }
        alnRes.remapData();
        
    }
    fwbwAlnWriter.close();
    alnRes.close();
    qdbr.close();
    tdbr.close();

    return EXIT_SUCCESS;
}
