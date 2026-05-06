#include "FwbwGpu.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef HAVE_CUDA
#include "FwbwGpuKernels.cuh"
#include <cuda_runtime.h>
#endif

#ifndef FWBW_GPU_COMPILED_ARCH_LIST
#ifdef HAVE_CUDA
#define FWBW_GPU_COMPILED_ARCH_LIST "cuda-default"
#else
#define FWBW_GPU_COMPILED_ARCH_LIST "cpu-only"
#endif
#endif

namespace {

static const int FWBW_GPU_MAX_ROWS_V0 = 320;
static const int FWBW_GPU_MAX_COLS_V0 = 320;
static const int FWBW_GPU_MAX_BLOCK_LENGTH_V0 = 32;
static const uint64_t FWBW_GPU_TINY_CELLS = 16ULL * 1024ULL;
static const uint64_t FWBW_GPU_SMALL_CELLS = 64ULL * 1024ULL;
static const uint64_t FWBW_GPU_MEDIUM_CELLS = 256ULL * 1024ULL;
static const uint64_t FWBW_GPU_LARGE_CELLS = 1024ULL * 1024ULL;
static const uint64_t FWBW_GPU_DEFAULT_MAX_CELLS_PER_PAIR = FWBW_GPU_LARGE_CELLS;
static const uint64_t FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH = 64ULL * 1024ULL * 1024ULL;
static const uint64_t FWBW_GPU_DEFAULT_MAX_SCRATCH_BYTES = 512ULL * 1024ULL * 1024ULL;
static const int32_t FWBW_GPU_STREAM_MAX_COUNT_V73 = 32;
static const int32_t FWBW_GPU_GRAPH_MAX_REPEATS_V74 = 10000;
static const int FWBW_GPU_MAC_MODE_LOCAL = 1;
static const int FWBW_GPU_MAC_MODE_SEMIGLOBAL = 2;
static const int FWBW_GPU_MAC_MODE_GLOBAL = 3;
static const uint8_t FWBW_GPU_MAC_STOP = FWBW_GPU_MAC_TRACE_CODE_STOP;
static const uint8_t FWBW_GPU_MAC_M = FWBW_GPU_MAC_TRACE_CODE_M;
static const uint8_t FWBW_GPU_MAC_I = FWBW_GPU_MAC_TRACE_CODE_I;
static const uint8_t FWBW_GPU_MAC_D = FWBW_GPU_MAC_TRACE_CODE_D;

bool checkedAdd(uint64_t lhs, uint64_t rhs, uint64_t& out);
bool checkedMul(uint64_t lhs, uint64_t rhs, uint64_t& out);

void copyFixedString(char* dst, int32_t capacity, const char* src) {
    if (dst == nullptr || capacity <= 0) {
        return;
    }
    const char* safe = src != nullptr ? src : "";
    std::snprintf(dst, static_cast<size_t>(capacity), "%s", safe);
}

bool tokenEquals(const char* lhs, const char* rhs) {
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    while (*lhs != '\0' && *rhs != '\0') {
        const unsigned char l = static_cast<unsigned char>(*lhs);
        const unsigned char r = static_cast<unsigned char>(*rhs);
        if (std::tolower(l) != std::tolower(r)) {
            return false;
        }
        ++lhs;
        ++rhs;
    }
    return *lhs == '\0' && *rhs == '\0';
}

std::string trimDeviceSelectionToken(const char* begin, const char* end) {
    if (begin == nullptr || end == nullptr || end < begin) {
        return std::string();
    }
    while (begin < end && std::isspace(static_cast<unsigned char>(*begin)) != 0) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1))) != 0) {
        --end;
    }
    return std::string(begin, end);
}

std::string trimDeviceSelectionString(const char* value) {
    if (value == nullptr) {
        return std::string();
    }
    const char* begin = value;
    const char* end = value + std::strlen(value);
    return trimDeviceSelectionToken(begin, end);
}

bool stringEqualsIgnoreCase(const std::string& lhs, const char* rhs) {
    if (rhs == nullptr) {
        return false;
    }
    const size_t rhsLen = std::strlen(rhs);
    if (lhs.size() != rhsLen) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        const unsigned char l = static_cast<unsigned char>(lhs[i]);
        const unsigned char r = static_cast<unsigned char>(rhs[i]);
        if (std::tolower(l) != std::tolower(r)) {
            return false;
        }
    }
    return true;
}

void clearDeviceSelection(
    FwbwGpuDeviceSelection& selection,
    FwbwGpuStatus status,
    FwbwGpuDeviceSelectionError error,
    int32_t runtimeDeviceCount,
    const char* normalized,
    const char* reason
) {
    std::memset(&selection, 0, sizeof(selection));
    selection.status = static_cast<int32_t>(status);
    selection.mode = static_cast<int32_t>(FwbwGpuDeviceSelectionMode::Auto);
    selection.error = static_cast<int32_t>(error);
    selection.runtimeDeviceCount = runtimeDeviceCount;
    selection.selectedDeviceCount = 0;
    selection.autoSelected = 1;
    selection.defaultUnchanged = 1;
    selection.productionDispatchUnchanged = 1;
    for (int32_t i = 0; i < FWBW_GPU_MAX_SELECTED_DEVICES; ++i) {
        selection.deviceIds[i] = -1;
    }
    copyFixedString(selection.normalized, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, normalized);
    copyFixedString(selection.reason, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, reason);
}

void setDeviceSelectionFailure(
    FwbwGpuDeviceSelection& selection,
    FwbwGpuStatus status,
    FwbwGpuDeviceSelectionError error,
    const char* reason
) {
    selection.status = static_cast<int32_t>(status);
    selection.error = static_cast<int32_t>(error);
    selection.selectedDeviceCount = 0;
    for (int32_t i = 0; i < FWBW_GPU_MAX_SELECTED_DEVICES; ++i) {
        selection.deviceIds[i] = -1;
    }
    copyFixedString(selection.reason, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, reason);
}

void appendNormalizedDeviceId(std::string& normalized, int32_t deviceId) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%d", deviceId);
    if (!normalized.empty()) {
        normalized += ",";
    }
    normalized += buffer;
}

void clearDeviceProperties(FwbwGpuDeviceProperties& properties, int32_t deviceId) {
    std::memset(&properties, 0, sizeof(properties));
    properties.deviceId = deviceId;
    properties.bestPeerPerformanceRank = -1;
    copyFixedString(properties.name, FWBW_GPU_DEVICE_NAME_CAPACITY, "none");
    copyFixedString(properties.interconnectHint, FWBW_GPU_DEVICE_HINT_CAPACITY, "not_reported");
}

void clearDeviceDiscovery(FwbwGpuDeviceDiscovery& discovery, FwbwGpuStatus status, const char* notes) {
    std::memset(&discovery, 0, sizeof(discovery));
    discovery.status = static_cast<int32_t>(status);
#ifdef HAVE_CUDA
    discovery.cudaCompiled = 1;
#else
    discovery.cudaCompiled = 0;
#endif
    discovery.runtimeDeviceCount = 0;
    discovery.storedDeviceCount = 0;
    discovery.currentDevice = -1;
    discovery.truncated = 0;
    discovery.defaultUnchanged = 1;
    discovery.productionDispatchUnchanged = 1;
    for (int32_t i = 0; i < FWBW_GPU_MAX_DISCOVERED_DEVICES; ++i) {
        clearDeviceProperties(discovery.devices[i], -1);
    }
    copyFixedString(discovery.notes, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, notes);
}

void clearCandidateShardInput(FwbwGpuCandidateShardInput& input, FwbwGpuStatus status) {
    std::memset(&input, 0, sizeof(input));
    input.candidateId = -1;
    input.originalIndex = -1;
    input.totalCells = FWBW_GPU_UNKNOWN_CELL_COUNT;
    input.status = static_cast<int32_t>(status);
}

void clearCandidateShardDevice(FwbwGpuCandidateShardDevice& device, int32_t deviceId, FwbwGpuStatus status) {
    std::memset(&device, 0, sizeof(device));
    device.deviceId = deviceId;
    device.runtimeDeviceCount = -1;
    device.selected = 0;
    device.simulated = 0;
    device.computeWeight = 1.0;
    device.memoryWeight = 1.0;
    device.combinedWeight = 1.0;
    device.status = static_cast<int32_t>(status);
}

void clearCandidateShardAssignment(FwbwGpuCandidateShardAssignment& assignment, FwbwGpuStatus status) {
    std::memset(&assignment, 0, sizeof(assignment));
    assignment.candidateId = -1;
    assignment.originalIndex = -1;
    assignment.inputIndex = -1;
    assignment.shardIndex = -1;
    assignment.deviceId = -1;
    assignment.shardCandidateIndex = -1;
    assignment.status = static_cast<int32_t>(status);
}

void clearCandidateShardInfo(FwbwGpuCandidateShardInfo& shard, int32_t shardIndex, int32_t deviceId) {
    std::memset(&shard, 0, sizeof(shard));
    shard.shardIndex = shardIndex;
    shard.deviceId = deviceId;
    shard.computeWeight = 1.0;
    shard.memoryWeight = 1.0;
    shard.combinedWeight = 1.0;
}

void clearCandidateShardPlan(FwbwGpuCandidateShardPlan& plan, FwbwGpuStatus status) {
    std::memset(&plan, 0, sizeof(plan));
    plan.status = static_cast<int32_t>(status);
    plan.deterministic = 1;
    plan.mergeOrderPreserved = 1;
    plan.defaultUnchanged = 1;
    plan.productionDispatchUnchanged = 1;
    copyFixedString(
        plan.notes,
        FWBW_GPU_CANDIDATE_SHARD_NOTE_CAPACITY,
        "V9.2 candidate_sharding_planner_only; default_dense_full_matrix_and_production_dispatch_unchanged"
    );
}

void clearCandidateShardMergeStats(FwbwGpuCandidateShardMergeStats& stats, FwbwGpuStatus status) {
    std::memset(&stats, 0, sizeof(stats));
    stats.status = static_cast<int32_t>(status);
    stats.deterministicOrder = 1;
    stats.productionMergeDeferred = 1;
    stats.v83CompatibleMetadata = 1;
    stats.defaultUnchanged = 1;
}

FwbwGpuCandidateShardingConfig normalizeCandidateShardingConfig(const FwbwGpuCandidateShardingConfig& input) {
    FwbwGpuCandidateShardingConfig config = input;
    const FwbwGpuCandidateShardingConfig defaults = defaultFwbwGpuCandidateShardingConfig();
    if (config.memoryBudgetPermille <= 0 || config.memoryBudgetPermille > 1000) {
        config.memoryBudgetPermille = defaults.memoryBudgetPermille;
    }
    if (config.scoreBytesPerCell == 0) {
        config.scoreBytesPerCell = defaults.scoreBytesPerCell;
    }
    if (config.probabilityBytesPerCell == 0) {
        config.probabilityBytesPerCell = defaults.probabilityBytesPerCell;
    }
    if (config.includeBacktraceMatrix != 0 && config.backtraceBytesPerCell == 0) {
        config.backtraceBytesPerCell = defaults.backtraceBytesPerCell;
    }
    if (config.resultBytesPerCandidate == 0) {
        config.resultBytesPerCandidate = defaults.resultBytesPerCandidate;
    }
    if (!std::isfinite(config.maxRelativeDeviceWeight) || config.maxRelativeDeviceWeight < 1.0) {
        config.maxRelativeDeviceWeight = defaults.maxRelativeDeviceWeight;
    }
    return config;
}

uint64_t conservativeCandidateShardMemoryBudget(uint64_t totalGlobalMemBytes, const FwbwGpuCandidateShardingConfig& inputConfig) {
    if (totalGlobalMemBytes == 0) {
        return 0;
    }
    const FwbwGpuCandidateShardingConfig config = normalizeCandidateShardingConfig(inputConfig);
    const uint64_t whole = totalGlobalMemBytes / 1000ULL;
    const uint64_t remainder = totalGlobalMemBytes % 1000ULL;
    const uint64_t budget =
        whole * static_cast<uint64_t>(config.memoryBudgetPermille) +
        (remainder * static_cast<uint64_t>(config.memoryBudgetPermille)) / 1000ULL;
    if (budget > config.memoryReserveBytes) {
        return budget - config.memoryReserveBytes;
    }
    return budget / 2ULL;
}

bool candidateShardEstimatedBytes(const FwbwGpuCandidateShardInput& input, uint64_t& out) {
    uint64_t total = 0;
    if (!checkedAdd(total, input.estimatedScoreBytes, total) ||
        !checkedAdd(total, input.estimatedProbabilityBytes, total) ||
        !checkedAdd(total, input.estimatedBacktraceBytes, total) ||
        !checkedAdd(total, input.estimatedResultBytes, total)) {
        return false;
    }
    out = total;
    return true;
}

double candidateShardRatioSqrt(double value, double baseline) {
    if (!(value > 0.0) || !(baseline > 0.0) || !std::isfinite(value) || !std::isfinite(baseline)) {
        return 1.0;
    }
    return std::sqrt(value / baseline);
}

double cappedCandidateShardWeight(double value, double cap) {
    if (!std::isfinite(value) || !(value > 0.0)) {
        value = 1.0;
    }
    if (value < 0.25) {
        value = 0.25;
    }
    if (value > cap) {
        value = cap;
    }
    return value;
}

bool isSupportedDbResidencyLayoutMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Compact) ||
           mode == static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Padded) ||
           mode == static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Auto);
}

uint64_t dbResidencyPlanSeed(uint64_t seed) {
    return seed != 0 ? seed : 0x9E3779B185EBCA87ULL;
}

FwbwGpuDbResidencyConfig normalizeDbResidencyConfig(const FwbwGpuDbResidencyConfig& input) {
    FwbwGpuDbResidencyConfig config = input;
    const FwbwGpuDbResidencyConfig defaults = defaultFwbwGpuDbResidencyConfig();
    if (config.memoryBudgetPermille <= 0 || config.memoryBudgetPermille > 1000) {
        config.memoryBudgetPermille = defaults.memoryBudgetPermille;
    }
    if (config.paddedResidueAlignment == 0) {
        config.paddedResidueAlignment = defaults.paddedResidueAlignment;
    }
    if (config.paddedEntryAlignment == 0) {
        config.paddedEntryAlignment = defaults.paddedEntryAlignment;
    }
    if (config.paddedFeatureAlignment == 0) {
        config.paddedFeatureAlignment = defaults.paddedFeatureAlignment;
    }
    if (config.maxAutoPaddedOverheadPermille < 0) {
        config.maxAutoPaddedOverheadPermille = defaults.maxAutoPaddedOverheadPermille;
    }
    if (config.repeatedSearchCount <= 0) {
        config.repeatedSearchCount = defaults.repeatedSearchCount;
    }
    if (config.cacheGenerationStart == 0) {
        config.cacheGenerationStart = defaults.cacheGenerationStart;
    }
    config.planIdSeed = dbResidencyPlanSeed(config.planIdSeed);
    return config;
}

uint64_t conservativeDbResidencyMemoryBudget(uint64_t totalGlobalMemBytes, const FwbwGpuDbResidencyConfig& inputConfig) {
    if (totalGlobalMemBytes == 0) {
        return 0;
    }
    const FwbwGpuDbResidencyConfig config = normalizeDbResidencyConfig(inputConfig);
    const uint64_t whole = totalGlobalMemBytes / 1000ULL;
    const uint64_t remainder = totalGlobalMemBytes % 1000ULL;
    const uint64_t budget =
        whole * static_cast<uint64_t>(config.memoryBudgetPermille) +
        (remainder * static_cast<uint64_t>(config.memoryBudgetPermille)) / 1000ULL;
    if (budget > config.memoryReserveBytes) {
        return budget - config.memoryReserveBytes;
    }
    return budget / 2ULL;
}

void clearDbResidencyInput(FwbwGpuDbResidencyInput& input, FwbwGpuStatus status) {
    std::memset(&input, 0, sizeof(input));
    input.databaseId = -1;
    input.layoutMode = static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Auto);
    input.status = static_cast<int32_t>(status);
}

void clearDbResidencyDevice(FwbwGpuDbResidencyDevice& device, int32_t deviceId, FwbwGpuStatus status) {
    std::memset(&device, 0, sizeof(device));
    device.deviceId = deviceId;
    device.runtimeDeviceCount = -1;
    device.selected = 0;
    device.simulated = 0;
    device.status = static_cast<int32_t>(status);
}

void clearDbResidencyChunk(
    FwbwGpuDbResidencyChunk& chunk,
    FwbwGpuStatus status,
    FwbwGpuDbResidencyFallbackReason fallbackReason
) {
    std::memset(&chunk, 0, sizeof(chunk));
    chunk.planChunkIndex = -1;
    chunk.databaseId = -1;
    chunk.deviceId = -1;
    chunk.deviceChunkIndex = -1;
    chunk.databaseChunkIndex = -1;
    chunk.databaseChunkCount = 0;
    chunk.layoutMode = static_cast<int32_t>(FwbwGpuDbResidencyLayoutMode::Auto);
    chunk.status = static_cast<int32_t>(status);
    chunk.fallbackReason = static_cast<int32_t>(fallbackReason);
}

void clearDbResidencyDevicePlan(
    FwbwGpuDbResidencyDevicePlan& plan,
    int32_t deviceId,
    FwbwGpuStatus status,
    FwbwGpuDbResidencyFallbackReason fallbackReason
) {
    std::memset(&plan, 0, sizeof(plan));
    plan.status = static_cast<int32_t>(status);
    plan.fallbackReason = static_cast<int32_t>(fallbackReason);
    plan.deviceId = deviceId;
    plan.defaultUnchanged = 1;
    plan.productionDispatchUnchanged = 1;
}

void clearDbResidencyPlan(
    FwbwGpuDbResidencyPlan& plan,
    FwbwGpuStatus status,
    FwbwGpuDbResidencyFallbackReason fallbackReason
) {
    std::memset(&plan, 0, sizeof(plan));
    plan.status = static_cast<int32_t>(status);
    plan.fallbackReason = static_cast<int32_t>(fallbackReason);
    plan.deterministic = 1;
    plan.serverModeEnabled = 0;
    plan.serverModeScaffoldingOnly = 0;
    plan.defaultUnchanged = 1;
    plan.productionDispatchUnchanged = 1;
    copyFixedString(
        plan.notes,
        FWBW_GPU_DB_RESIDENCY_NOTE_CAPACITY,
        "V9.3 db_residency_chunking_planner_only; no_server_daemon_or_production_dispatch_hook"
    );
}

uint64_t alignUpUint64(uint64_t value, uint64_t alignment, bool& ok) {
    if (!ok) {
        return 0;
    }
    if (alignment <= 1) {
        return value;
    }
    const uint64_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    const uint64_t increment = alignment - remainder;
    uint64_t out = 0;
    if (!checkedAdd(value, increment, out)) {
        ok = false;
        return 0;
    }
    return out;
}

uint64_t ceilDivUint64(uint64_t value, uint64_t divisor) {
    if (value == 0) {
        return 0;
    }
    return value / divisor + (value % divisor == 0 ? 0ULL : 1ULL);
}

uint64_t mulDivFloorUint64(uint64_t value, uint64_t numerator, uint64_t denominator, bool& ok) {
    if (!ok) {
        return 0;
    }
    if (denominator == 0 || numerator > denominator) {
        ok = false;
        return 0;
    }
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 product =
        static_cast<unsigned __int128>(value) * static_cast<unsigned __int128>(numerator);
    return static_cast<uint64_t>(product / static_cast<unsigned __int128>(denominator));
#else
    const uint64_t whole = value / denominator;
    const uint64_t remainder = value % denominator;
    uint64_t wholePart = 0;
    if (!checkedMul(whole, numerator, wholePart)) {
        ok = false;
        return 0;
    }
    long double fractional =
        (static_cast<long double>(remainder) * static_cast<long double>(numerator)) /
        static_cast<long double>(denominator);
    uint64_t fractionalPart = static_cast<uint64_t>(fractional);
    uint64_t out = 0;
    if (!checkedAdd(wholePart, fractionalPart, out)) {
        ok = false;
        return 0;
    }
    return out;
#endif
}

uint64_t proportionalPrefix(uint64_t total, uint64_t index, uint64_t denominator, bool& ok) {
    if (denominator == 0 || index > denominator) {
        ok = false;
        return 0;
    }
    if (index == 0 || total == 0) {
        return 0;
    }
    if (index == denominator) {
        return total;
    }
    return mulDivFloorUint64(total, index, denominator, ok);
}

bool dbResidencyCompactBytes(const FwbwGpuDbResidencyInput& input, uint64_t& out) {
    uint64_t total = 0;
    if (!checkedAdd(total, input.structureCoordinateBytes, total) ||
        !checkedAdd(total, input.sequenceProfileBytes, total) ||
        !checkedAdd(total, input.featureBytes, total) ||
        !checkedAdd(total, input.scoreMatrixSupportBytes, total) ||
        !checkedAdd(total, input.alignmentMetadataBytes, total)) {
        return false;
    }
    out = total;
    return true;
}

FwbwGpuStatus validateDbResidencyInput(const FwbwGpuDbResidencyInput& input, uint64_t& compactBytes) {
    compactBytes = 0;
    if (input.databaseId < 0 ||
        input.totalResidues == 0 ||
        input.totalEntries == 0 ||
        !isSupportedDbResidencyLayoutMode(input.layoutMode)) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (input.totalFeatureValues == 0 && input.featureBytes != 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (!dbResidencyCompactBytes(input, compactBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (compactBytes == 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (input.compactBytes != 0 && input.compactBytes != compactBytes) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

struct DbResidencyByteEstimate {
    uint64_t compactBytes;
    uint64_t paddedBytes;
    uint64_t selectedBytes;
};

FwbwGpuStatus estimateDbResidencyRangeBytes(
    const FwbwGpuDbResidencyInput& input,
    const FwbwGpuDbResidencyConfig& config,
    uint64_t residueBegin,
    uint64_t residueEnd,
    uint64_t entryBegin,
    uint64_t entryEnd,
    uint64_t featureBegin,
    uint64_t featureEnd,
    DbResidencyByteEstimate& out
) {
    std::memset(&out, 0, sizeof(out));
    if (residueEnd <= residueBegin || residueEnd > input.totalResidues ||
        entryEnd < entryBegin || entryEnd > input.totalEntries ||
        featureEnd < featureBegin || featureEnd > input.totalFeatureValues) {
        return FwbwGpuStatus::InvalidInput;
    }

    bool ok = true;
    const uint64_t structureBegin = proportionalPrefix(input.structureCoordinateBytes, residueBegin, input.totalResidues, ok);
    const uint64_t structureEnd = proportionalPrefix(input.structureCoordinateBytes, residueEnd, input.totalResidues, ok);
    const uint64_t sequenceBegin = proportionalPrefix(input.sequenceProfileBytes, residueBegin, input.totalResidues, ok);
    const uint64_t sequenceEnd = proportionalPrefix(input.sequenceProfileBytes, residueEnd, input.totalResidues, ok);
    const uint64_t scoreBegin = proportionalPrefix(input.scoreMatrixSupportBytes, residueBegin, input.totalResidues, ok);
    const uint64_t scoreEnd = proportionalPrefix(input.scoreMatrixSupportBytes, residueEnd, input.totalResidues, ok);
    const uint64_t featureByteBegin = input.totalFeatureValues > 0
        ? proportionalPrefix(input.featureBytes, featureBegin, input.totalFeatureValues, ok)
        : 0;
    const uint64_t featureByteEnd = input.totalFeatureValues > 0
        ? proportionalPrefix(input.featureBytes, featureEnd, input.totalFeatureValues, ok)
        : 0;
    const uint64_t metadataBegin = proportionalPrefix(input.alignmentMetadataBytes, entryBegin, input.totalEntries, ok);
    const uint64_t metadataEnd = proportionalPrefix(input.alignmentMetadataBytes, entryEnd, input.totalEntries, ok);
    if (!ok) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    uint64_t compact = 0;
    if (!checkedAdd(compact, structureEnd - structureBegin, compact) ||
        !checkedAdd(compact, sequenceEnd - sequenceBegin, compact) ||
        !checkedAdd(compact, scoreEnd - scoreBegin, compact) ||
        !checkedAdd(compact, featureByteEnd - featureByteBegin, compact) ||
        !checkedAdd(compact, metadataEnd - metadataBegin, compact)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    const uint64_t residuePayloadBytes = input.structureCoordinateBytes +
                                         input.sequenceProfileBytes +
                                         input.scoreMatrixSupportBytes;
    const uint64_t bytesPerResidue = ceilDivUint64(residuePayloadBytes, input.totalResidues);
    const uint64_t bytesPerFeature = input.totalFeatureValues > 0
        ? ceilDivUint64(input.featureBytes, input.totalFeatureValues)
        : 0;
    const uint64_t bytesPerEntry = ceilDivUint64(input.alignmentMetadataBytes, input.totalEntries);
    const uint64_t residueCount = residueEnd - residueBegin;
    const uint64_t entryCount = entryEnd - entryBegin;
    const uint64_t featureCount = featureEnd - featureBegin;

    ok = true;
    const uint64_t paddedResidues = alignUpUint64(residueCount, config.paddedResidueAlignment, ok);
    const uint64_t paddedEntries = alignUpUint64(entryCount, config.paddedEntryAlignment, ok);
    const uint64_t paddedFeatures = alignUpUint64(featureCount, config.paddedFeatureAlignment, ok);
    if (!ok) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    uint64_t residuePadBytes = 0;
    uint64_t entryPadBytes = 0;
    uint64_t featurePadBytes = 0;
    if (!checkedMul(paddedResidues - residueCount, bytesPerResidue, residuePadBytes) ||
        !checkedMul(paddedEntries - entryCount, bytesPerEntry, entryPadBytes) ||
        !checkedMul(paddedFeatures - featureCount, bytesPerFeature, featurePadBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t padded = compact;
    if (!checkedAdd(padded, residuePadBytes, padded) ||
        !checkedAdd(padded, entryPadBytes, padded) ||
        !checkedAdd(padded, featurePadBytes, padded)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    out.compactBytes = compact;
    out.paddedBytes = padded;
    out.selectedBytes = compact;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus estimateDbResidencyWholeBytes(
    const FwbwGpuDbResidencyInput& input,
    const FwbwGpuDbResidencyConfig& config,
    DbResidencyByteEstimate& out
) {
    return estimateDbResidencyRangeBytes(
        input,
        config,
        0,
        input.totalResidues,
        0,
        input.totalEntries,
        0,
        input.totalFeatureValues,
        out
    );
}

FwbwGpuDbResidencyLayoutMode chooseDbResidencyLayout(
    const FwbwGpuDbResidencyInput& input,
    const FwbwGpuDbResidencyConfig& config,
    uint64_t memoryBudgetBytes,
    const DbResidencyByteEstimate& wholeBytes
) {
    const FwbwGpuDbResidencyLayoutMode requested =
        static_cast<FwbwGpuDbResidencyLayoutMode>(input.layoutMode);
    if (requested == FwbwGpuDbResidencyLayoutMode::Compact ||
        requested == FwbwGpuDbResidencyLayoutMode::Padded) {
        return requested;
    }
    if (wholeBytes.compactBytes == 0 || wholeBytes.paddedBytes < wholeBytes.compactBytes) {
        return FwbwGpuDbResidencyLayoutMode::Compact;
    }
    const uint64_t overhead = wholeBytes.paddedBytes - wholeBytes.compactBytes;
    const uint64_t overheadPermille =
        (overhead <= std::numeric_limits<uint64_t>::max() / 1000ULL)
            ? (overhead * 1000ULL) / wholeBytes.compactBytes
            : std::numeric_limits<uint64_t>::max();
    if (wholeBytes.paddedBytes <= memoryBudgetBytes &&
        overheadPermille <= static_cast<uint64_t>(config.maxAutoPaddedOverheadPermille)) {
        return FwbwGpuDbResidencyLayoutMode::Padded;
    }
    return FwbwGpuDbResidencyLayoutMode::Compact;
}

uint64_t dbResidencySelectedBytes(const DbResidencyByteEstimate& bytes, FwbwGpuDbResidencyLayoutMode layout) {
    return layout == FwbwGpuDbResidencyLayoutMode::Padded ? bytes.paddedBytes : bytes.compactBytes;
}

uint64_t saturatingMulUint64(uint64_t lhs, uint64_t rhs) {
    uint64_t out = 0;
    if (!checkedMul(lhs, rhs, out)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return out;
}

uint64_t saturatingAddUint64(uint64_t lhs, uint64_t rhs) {
    uint64_t out = 0;
    if (!checkedAdd(lhs, rhs, out)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return out;
}

uint64_t dbResidencyAvoidedBytes(uint64_t firstUseBytes, int32_t repeatedSearchCount) {
    if (repeatedSearchCount <= 1) {
        return 0;
    }
    return saturatingMulUint64(firstUseBytes, static_cast<uint64_t>(repeatedSearchCount - 1));
}

void hashDbResidencyUint64(uint64_t& hash, uint64_t value) {
    static const uint64_t prime = 1099511628211ULL;
    for (int i = 0; i < 8; ++i) {
        hash ^= static_cast<uint8_t>((value >> (i * 8)) & 0xffU);
        hash *= prime;
    }
}

uint64_t computeDbResidencyPlanId(
    const FwbwGpuDbResidencyInput* databases,
    int32_t databaseCount,
    const FwbwGpuDbResidencyDevice* devices,
    int32_t deviceCount,
    const FwbwGpuDbResidencyConfig& config
) {
    uint64_t hash = 1469598103934665603ULL ^ config.planIdSeed;
    hashDbResidencyUint64(hash, static_cast<uint64_t>(databaseCount));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(deviceCount));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.memoryBudgetPermille));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.memoryReserveBytes));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.paddedResidueAlignment));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.paddedEntryAlignment));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.paddedFeatureAlignment));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.maxAutoPaddedOverheadPermille));
    hashDbResidencyUint64(hash, static_cast<uint64_t>(config.repeatedSearchCount));
    for (int32_t i = 0; i < databaseCount; ++i) {
        const FwbwGpuDbResidencyInput& db = databases[i];
        hashDbResidencyUint64(hash, static_cast<uint64_t>(db.databaseId));
        hashDbResidencyUint64(hash, db.totalResidues);
        hashDbResidencyUint64(hash, db.totalEntries);
        hashDbResidencyUint64(hash, db.totalFeatureValues);
        hashDbResidencyUint64(hash, db.structureCoordinateBytes);
        hashDbResidencyUint64(hash, db.sequenceProfileBytes);
        hashDbResidencyUint64(hash, db.featureBytes);
        hashDbResidencyUint64(hash, db.scoreMatrixSupportBytes);
        hashDbResidencyUint64(hash, db.alignmentMetadataBytes);
        hashDbResidencyUint64(hash, static_cast<uint64_t>(db.layoutMode));
    }
    for (int32_t i = 0; i < deviceCount; ++i) {
        const FwbwGpuDbResidencyDevice& device = devices[i];
        hashDbResidencyUint64(hash, static_cast<uint64_t>(device.deviceId));
        hashDbResidencyUint64(hash, device.memoryBudgetBytes);
        hashDbResidencyUint64(hash, device.candidateShardBudgetBytes);
        hashDbResidencyUint64(hash, device.totalGlobalMemBytes);
        hashDbResidencyUint64(hash, static_cast<uint64_t>(device.simulated));
    }
    return hash == 0 ? 1ULL : hash;
}

FwbwGpuStatus appendDbResidencyChunk(
    FwbwGpuDbResidencyChunk* outputChunks,
    int32_t outputChunkCapacity,
    FwbwGpuDbResidencyPlan& plan,
    const FwbwGpuDbResidencyChunk& chunk
) {
    if (outputChunkCapacity < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (plan.outputChunkCount >= outputChunkCapacity) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
        plan.fallbackReason = static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }
    if (outputChunks == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputChunks[plan.outputChunkCount] = chunk;
    outputChunks[plan.outputChunkCount].planChunkIndex = plan.outputChunkCount;
    ++plan.outputChunkCount;
    return FwbwGpuStatus::Ok;
}

void dbResidencyRangesForResidues(
    const FwbwGpuDbResidencyInput& input,
    uint64_t residueBegin,
    uint64_t residueEnd,
    uint64_t& entryBegin,
    uint64_t& entryEnd,
    uint64_t& featureBegin,
    uint64_t& featureEnd,
    bool& ok
) {
    entryBegin = proportionalPrefix(input.totalEntries, residueBegin, input.totalResidues, ok);
    entryEnd = proportionalPrefix(input.totalEntries, residueEnd, input.totalResidues, ok);
    featureBegin = input.totalFeatureValues > 0
        ? proportionalPrefix(input.totalFeatureValues, residueBegin, input.totalResidues, ok)
        : 0;
    featureEnd = input.totalFeatureValues > 0
        ? proportionalPrefix(input.totalFeatureValues, residueEnd, input.totalResidues, ok)
        : 0;
}

FwbwGpuStatus makeDbResidencyChunkForRange(
    const FwbwGpuDbResidencyInput& db,
    const FwbwGpuDbResidencyConfig& config,
    const FwbwGpuDbResidencyDevice& device,
    FwbwGpuDbResidencyLayoutMode layout,
    uint64_t residueBegin,
    uint64_t residueEnd,
    int32_t deviceChunkIndex,
    int32_t databaseChunkIndex,
    int32_t databaseChunkCount,
    uint64_t cacheGeneration,
    uint64_t planId,
    FwbwGpuDbResidencyChunk& chunk
) {
    clearDbResidencyChunk(chunk, FwbwGpuStatus::Ok, FwbwGpuDbResidencyFallbackReason::None);
    bool ok = true;
    uint64_t entryBegin = 0;
    uint64_t entryEnd = 0;
    uint64_t featureBegin = 0;
    uint64_t featureEnd = 0;
    dbResidencyRangesForResidues(db, residueBegin, residueEnd, entryBegin, entryEnd, featureBegin, featureEnd, ok);
    if (!ok) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    DbResidencyByteEstimate bytes;
    FwbwGpuStatus status = estimateDbResidencyRangeBytes(
        db,
        config,
        residueBegin,
        residueEnd,
        entryBegin,
        entryEnd,
        featureBegin,
        featureEnd,
        bytes
    );
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    const uint64_t selectedBytes = dbResidencySelectedBytes(bytes, layout);
    chunk.databaseId = db.databaseId;
    chunk.deviceId = device.deviceId;
    chunk.deviceChunkIndex = deviceChunkIndex;
    chunk.databaseChunkIndex = databaseChunkIndex;
    chunk.databaseChunkCount = databaseChunkCount;
    chunk.layoutMode = static_cast<int32_t>(layout);
    chunk.residueBegin = residueBegin;
    chunk.residueEnd = residueEnd;
    chunk.entryBegin = entryBegin;
    chunk.entryEnd = entryEnd;
    chunk.featureBegin = featureBegin;
    chunk.featureEnd = featureEnd;
    chunk.compactBytes = bytes.compactBytes;
    chunk.paddedBytes = bytes.paddedBytes;
    chunk.residentBytes = selectedBytes;
    chunk.memoryBudgetBytes = device.memoryBudgetBytes;
    chunk.firstUseTransferBytes = selectedBytes;
    chunk.reuseCount = config.repeatedSearchCount > 1 ? config.repeatedSearchCount - 1 : 0;
    chunk.repeatedSearchAvoidedTransferBytes = dbResidencyAvoidedBytes(selectedBytes, config.repeatedSearchCount);
    chunk.cacheGeneration = cacheGeneration;
    chunk.planId = planId;
    return FwbwGpuStatus::Ok;
}

bool parseIntegrationMode(const char* value, FwbwGpuIntegrationMode& mode) {
    if (value == nullptr || tokenEquals(value, "0") || tokenEquals(value, "off") ||
        tokenEquals(value, "false") || tokenEquals(value, "cpu") || tokenEquals(value, "disabled")) {
        mode = FwbwGpuIntegrationMode::Off;
        return true;
    }
    if (tokenEquals(value, "1") || tokenEquals(value, "on") ||
        tokenEquals(value, "true") || tokenEquals(value, "gpu") || tokenEquals(value, "enabled")) {
        mode = FwbwGpuIntegrationMode::On;
        return true;
    }
    if (tokenEquals(value, "auto")) {
        mode = FwbwGpuIntegrationMode::Auto;
        return true;
    }
    return false;
}

bool parseIntegrationComputeMode(const char* value, FwbwGpuIntegrationComputeMode& mode) {
    if (value == nullptr || tokenEquals(value, "auto")) {
        mode = FwbwGpuIntegrationComputeMode::Auto;
        return true;
    }
    if (tokenEquals(value, "dense")) {
        mode = FwbwGpuIntegrationComputeMode::Dense;
        return true;
    }
    if (tokenEquals(value, "banded")) {
        mode = FwbwGpuIntegrationComputeMode::Banded;
        return true;
    }
    return false;
}

bool parseIntegrationBacktraceMode(const char* value, FwbwGpuIntegrationBacktraceMode& mode) {
    if (value == nullptr || tokenEquals(value, "cpu")) {
        mode = FwbwGpuIntegrationBacktraceMode::Cpu;
        return true;
    }
    if (tokenEquals(value, "gpu")) {
        mode = FwbwGpuIntegrationBacktraceMode::Gpu;
        return true;
    }
    if (tokenEquals(value, "auto")) {
        mode = FwbwGpuIntegrationBacktraceMode::Auto;
        return true;
    }
    return false;
}

bool parseIntegrationPrecision(const char* value, FwbwGpuIntegrationPrecision& precision) {
    if (value == nullptr || tokenEquals(value, "fp32")) {
        precision = FwbwGpuIntegrationPrecision::Fp32;
        return true;
    }
    if (tokenEquals(value, "mixed")) {
        precision = FwbwGpuIntegrationPrecision::Mixed;
        return true;
    }
    return false;
}

void setIntegrationDecision(
    FwbwGpuIntegrationDecision& decision,
    FwbwGpuStatus status,
    FwbwGpuIntegrationFallbackReason fallbackReason,
    const char* reason
) {
    decision.status = static_cast<int32_t>(status);
    decision.fallbackReason = static_cast<int32_t>(fallbackReason);
    copyFixedString(decision.reason, FWBW_GPU_INTEGRATION_REASON_CAPACITY, reason);
}

void clearPipelineResultFields(
    FwbwGpuPipelineResultFields& fields,
    FwbwGpuPipelineResultSource source,
    FwbwGpuStatus status
) {
    std::memset(&fields, 0, sizeof(fields));
    fields.source = static_cast<int32_t>(source);
    fields.status = static_cast<int32_t>(status);
    fields.fwbwResult.status = static_cast<int32_t>(status);
    fields.macResult.status = static_cast<int32_t>(status);
    fields.outputCompatible = 0;
    fields.productionComparatorCompatible = 1;
    fields.evalueSemanticsPreserved = 0;
    fields.bitscoreSemanticsPreserved = 0;
    fields.lolScoreSemanticsPreserved = 0;
    fields.productionMergeDeferred = 1;
}

void clearPipelineMergeStats(FwbwGpuPipelineMergeStats& stats, FwbwGpuStatus status) {
    std::memset(&stats, 0, sizeof(stats));
    stats.status = static_cast<int32_t>(status);
    stats.deterministicOrder = 1;
    stats.productionComparatorCompatible = 1;
    stats.topKApplied = 0;
    stats.topKDeferred = 1;
    stats.outputFormatPreserved = 1;
    stats.evalueSemanticsPreserved = 1;
    stats.bitscoreSemanticsPreserved = 1;
    stats.lolScoreSemanticsPreserved = 1;
    stats.productionHookEnabled = 0;
    stats.defaultUnchanged = 1;
}

bool finitePipelineScalars(float score1, float score2, float qcov, float dbcov, float seqId, double evalue) {
    return std::isfinite(score1) &&
           std::isfinite(score2) &&
           std::isfinite(qcov) &&
           std::isfinite(dbcov) &&
           std::isfinite(seqId) &&
           std::isfinite(evalue);
}

int32_t pipelineScoreCast(float score) {
    if (!std::isfinite(score)) {
        return 0;
    }
    return static_cast<int32_t>(score);
}

void finalizePipelineFields(FwbwGpuPipelineResultFields& fields) {
    const bool okStatus = fields.status == static_cast<int32_t>(FwbwGpuStatus::Ok);
    const bool finite = finitePipelineScalars(
        fields.score1,
        fields.score2,
        fields.qcov,
        fields.dbcov,
        fields.seqId,
        fields.evalue
    );
    const bool lengthsOk = fields.queryLen > 0 && fields.targetLen > 0 && fields.alnLength == fields.cigarLen;
    fields.outputCompatible = (okStatus && finite && lengthsOk) ? 1 : 0;
    fields.productionComparatorCompatible = 1;
    fields.evalueSemanticsPreserved = (finite && fields.evalue == 0.0) ? 1 : 0;
    fields.bitscoreSemanticsPreserved = finite ? 1 : 0;
    fields.lolScoreSemanticsPreserved = finite ? 1 : 0;
    fields.productionMergeDeferred = 1;
}

bool comparePipelineResultFields(const FwbwGpuPipelineResultFields& first, const FwbwGpuPipelineResultFields& second) {
    if (first.evalue != second.evalue) {
        return first.evalue < second.evalue;
    }
    if (first.score != second.score) {
        return first.score > second.score;
    }
    if (first.targetLen != second.targetLen) {
        return first.targetLen < second.targetLen;
    }
    if (first.targetKey != second.targetKey) {
        return first.targetKey < second.targetKey;
    }
    return first.inputIndex < second.inputIndex;
}

FwbwGpuArchitecturePath classifyFwbwGpuArchitecturePath(int32_t smMajor, int32_t smMinor) {
    if (smMajor >= 9) {
        return FwbwGpuArchitecturePath::HopperOptional;
    }
    if (smMajor == 8 && smMinor >= 9) {
        return FwbwGpuArchitecturePath::Ada;
    }
    if (smMajor == 8) {
        return FwbwGpuArchitecturePath::Ampere;
    }
    return FwbwGpuArchitecturePath::Generic;
}

void clearArchitectureChoice(FwbwGpuArchitectureChoice& choice, FwbwGpuStatus status) {
    std::memset(&choice, 0, sizeof(choice));
    choice.status = static_cast<int32_t>(status);
    choice.selectedPath = static_cast<int32_t>(FwbwGpuArchitecturePath::Generic);
    choice.defaultPathUnchanged = 1;
    copyFixedString(choice.selectedPathName, FWBW_GPU_ARCH_PATH_CAPACITY, fwbwGpuArchitecturePathName(FwbwGpuArchitecturePath::Generic));
    copyFixedString(choice.notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "generic CPU-safe fallback; no architecture-specific kernel hook selected");
}

void clearArchitectureInfo(FwbwGpuArchitectureInfo& info, FwbwGpuStatus status) {
    std::memset(&info, 0, sizeof(info));
    info.status = static_cast<int32_t>(status);
#ifdef HAVE_CUDA
    info.cudaCompiled = 1;
#else
    info.cudaCompiled = 0;
#endif
    info.cudaDeviceAvailable = 0;
    info.deviceIndex = -1;
    info.defaultPathUnchanged = 1;
    info.selectedPath = static_cast<int32_t>(FwbwGpuArchitecturePath::Generic);
    copyFixedString(info.deviceName, FWBW_GPU_ARCH_TEXT_CAPACITY, "none");
    copyFixedString(info.selectedPathName, FWBW_GPU_ARCH_PATH_CAPACITY, fwbwGpuArchitecturePathName(FwbwGpuArchitecturePath::Generic));
    copyFixedString(info.compiledArchList, FWBW_GPU_ARCH_TEXT_CAPACITY, FWBW_GPU_COMPILED_ARCH_LIST);
    copyFixedString(info.notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "CUDA unavailable; default dense/full-matrix paths unchanged");
}

bool isSupportedSimdWidth(int width) {
    return width == 0 || width == 4 || width == 8 || width == 16;
}

FwbwGpuStatus validateParams(const FwbwGpuParams& params) {
    if (params.backtraceMode != 0 || params.blockLength > FWBW_GPU_MAX_BLOCK_LENGTH_V0 || !isSupportedSimdWidth(params.simdFloatWidth)) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (!(params.temperature > 0.0f) || !std::isfinite(params.temperature) ||
        !std::isfinite(params.gapOpen) || !std::isfinite(params.gapExtend) ||
        !std::isfinite(params.mact) || params.blockLength <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

bool checkedAdd(uint64_t lhs, uint64_t rhs, uint64_t& out) {
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool checkedMul(uint64_t lhs, uint64_t rhs, uint64_t& out) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

uint64_t macTrace2BitByteCount(uint64_t cellCount) {
    return (cellCount / FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) +
           (cellCount % FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE == 0 ? 0ULL : 1ULL);
}

bool isValidMacTraceCode(uint8_t code) {
    return code <= FWBW_GPU_MAC_TRACE_CODE_D;
}

bool isSupportedStructureCoordLayout(int32_t layout) {
    return layout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4) ||
           layout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::SoaFloat);
}

void clearStructureCaRead(FwbwGpuStructureCaRead& out) {
    out.ca.x = 0.0f;
    out.ca.y = 0.0f;
    out.ca.z = 0.0f;
    out.ca.w = 0.0f;
    out.globalOffset = FWBW_GPU_UNKNOWN_CELL_COUNT;
    out.valid = 0;
}

bool hasStructureFeatureFlag(const FwbwGpuStructureDb& db, int32_t flag) {
    return (db.flags & flag) != 0;
}

FwbwGpuStatus validateStructureScoreParams(const FwbwGpuStructureScoreParams& params) {
    if (!std::isfinite(params.bias) ||
        !std::isfinite(params.distanceScale) ||
        !std::isfinite(params.missingScore)) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateStructureScoreExtent(
    uint64_t rows,
    uint64_t cols,
    uint64_t outputStride
) {
    if (rows == 0 || cols == 0 || outputStride < cols) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t denseCells = 0;
    if (!checkedMul(rows, cols, denseCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t rowOffset = 0;
    uint64_t extent = 0;
    if (!checkedMul(rows - 1ULL, outputStride, rowOffset) ||
        !checkedAdd(rowOffset, cols, extent)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    return FwbwGpuStatus::Ok;
}

bool isSupportedDiagonalBandMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwGpuDiagonalBandMode::Disabled) ||
           mode == static_cast<int32_t>(FwbwGpuDiagonalBandMode::Single);
}

bool isDiagonalBandEnabled(const FwbwGpuDiagonalBand& band) {
    return band.mode == static_cast<int32_t>(FwbwGpuDiagonalBandMode::Single);
}

void clearDiagonalBandInfo(
    FwbwGpuDiagonalBandInfo& info,
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band
) {
    info.rows = rows;
    info.cols = cols;
    info.band = band;
    info.fullCells = 0;
    info.activeCells = 0;
    info.activeCellRatio = 0.0;
    info.firstActiveRow = -1;
    info.lastActiveRow = -1;
}

void clearAnchorMultiBandInfo(
    FwbwGpuAnchorMultiBandInfo& info,
    int32_t rows,
    int32_t cols,
    int32_t anchorCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandFallbackReason fallbackReason
) {
    info.rows = rows;
    info.cols = cols;
    info.anchorCount = anchorCount;
    info.rawSegmentCount = 0;
    info.rangeCount = 0;
    info.mergedSegments = 0;
    info.maxRanges = maxRanges;
    info.fallbackReason = static_cast<int32_t>(fallbackReason);
    info.fullCells = 0;
    info.activeBandCells = 0;
    info.activeRatio = 0.0;
    info.firstActiveRow = -1;
    info.lastActiveRow = -1;
}

void clearAdaptiveBandObservation(
    FwbwGpuAdaptiveBandObservation& observation,
    int32_t rows,
    int32_t cols
) {
    observation.rows = rows;
    observation.cols = cols;
    observation.fullCells = 0;
    observation.activeBandCellsBefore = 0;
    observation.activeBandCellsAfter = 0;
    observation.activeRatioBefore = 0.0;
    observation.activeRatioAfter = 0.0;
    observation.edgePosteriorMass = 0.0;
    observation.edgePosteriorMax = 0.0;
    observation.edgeScoreMax = -std::numeric_limits<double>::infinity();
    observation.traceTouchesEdge = 0;
    observation.expansionCount = 0;
    observation.expanded = 0;
    observation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::None);
}

bool adaptiveBandEdgeTriggered(const FwbwGpuAdaptiveBandObservation& observation, const FwbwGpuAdaptiveBandConfig& config) {
    return observation.edgePosteriorMass >= static_cast<double>(config.edgePosteriorMassThreshold) ||
           observation.edgePosteriorMax >= static_cast<double>(config.edgePosteriorMaxThreshold) ||
           observation.edgeScoreMax >= static_cast<double>(config.edgeScoreThreshold) ||
           observation.traceTouchesEdge != 0;
}

FwbwGpuStatus validateAdaptiveBandConfigInternal(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAdaptiveBandConfig& config
) {
    if (rows <= 0 || cols <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    (void)fullCells;
    if (!std::isfinite(config.edgePosteriorMassThreshold) ||
        !std::isfinite(config.edgePosteriorMaxThreshold) ||
        !std::isfinite(config.edgeScoreThreshold) ||
        !std::isfinite(config.maxActiveRatio) ||
        config.edgePosteriorMassThreshold < 0.0f ||
        config.edgePosteriorMaxThreshold < 0.0f ||
        config.radiusIncrement < 0 ||
        config.rowRadiusIncrement < 0 ||
        config.maxExpansions < 0 ||
        !(config.maxActiveRatio > 0.0f) ||
        config.maxActiveRatio > 1.0f ||
        config.maxRanges < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (config.maxExpansions > 0 && config.radiusIncrement == 0 && config.rowRadiusIncrement == 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

struct AnchorRangeCandidate {
    int32_t row;
    int32_t colBegin;
    int32_t colEnd;
};

bool anchorRangeLess(const AnchorRangeCandidate& lhs, const AnchorRangeCandidate& rhs) {
    if (lhs.row != rhs.row) {
        return lhs.row < rhs.row;
    }
    if (lhs.colBegin != rhs.colBegin) {
        return lhs.colBegin < rhs.colBegin;
    }
    return lhs.colEnd < rhs.colEnd;
}

bool anchorLess(const FwbwGpuAnchor& lhs, const FwbwGpuAnchor& rhs) {
    if (lhs.row != rhs.row) {
        return lhs.row < rhs.row;
    }
    if (lhs.col != rhs.col) {
        return lhs.col < rhs.col;
    }
    if (lhs.rowRadius != rhs.rowRadius) {
        return lhs.rowRadius < rhs.rowRadius;
    }
    return lhs.radius < rhs.radius;
}

FwbwGpuStatus fillAnchorMultiBandInfoFromRanges(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t anchorCount,
    int32_t rawSegmentCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandFallbackReason fallbackReason,
    FwbwGpuAnchorMultiBandInfo& info
) {
    clearAnchorMultiBandInfo(info, rows, cols, anchorCount, maxRanges, fallbackReason);
    if (rows <= 0 || cols <= 0 || rangeCount < 0 || maxRanges < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    info.fullCells = fullCells;
    info.rawSegmentCount = rawSegmentCount;
    info.rangeCount = rangeCount;
    info.mergedSegments = rawSegmentCount > rangeCount ? rawSegmentCount - rangeCount : 0;
    if (rangeCount == 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (ranges == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t active = 0;
    int32_t prevRow = -1;
    int32_t prevColEnd = -1;
    for (int32_t i = 0; i < rangeCount; ++i) {
        const FwbwGpuAnchorMultiBandRange& range = ranges[i];
        if (range.row < 0 || range.row >= rows ||
            range.colBegin < 0 || range.colEnd > cols || range.colBegin >= range.colEnd) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (range.row < prevRow || (range.row == prevRow && range.colBegin <= prevColEnd)) {
            return FwbwGpuStatus::InvalidInput;
        }
        const uint64_t width = static_cast<uint64_t>(range.colEnd - range.colBegin);
        if (!checkedAdd(active, width, active)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        if (info.firstActiveRow < 0) {
            info.firstActiveRow = range.row;
        }
        info.lastActiveRow = range.row;
        prevRow = range.row;
        prevColEnd = range.colEnd;
    }
    if (active == 0 || active > fullCells) {
        return active == 0 ? FwbwGpuStatus::InvalidInput : FwbwGpuStatus::InternalError;
    }
    info.activeBandCells = active;
    info.activeRatio = static_cast<double>(active) / static_cast<double>(fullCells);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus deriveAnchorMultiBandRanges(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchor* anchors,
    int32_t anchorCount,
    int32_t maxRanges,
    std::vector<FwbwGpuAnchorMultiBandRange>& outputRanges,
    FwbwGpuAnchorMultiBandInfo& info
) {
    if (maxRanges <= 0) {
        maxRanges = FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    }
    clearAnchorMultiBandInfo(info, rows, cols, anchorCount, maxRanges, FwbwGpuAnchorMultiBandFallbackReason::None);
    if (rows <= 0 || cols <= 0 || anchorCount <= 0 || anchors == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    info.fullCells = fullCells;

    std::vector<FwbwGpuAnchor> sortedAnchors(anchors, anchors + anchorCount);
    std::sort(sortedAnchors.begin(), sortedAnchors.end(), anchorLess);

    std::vector<AnchorRangeCandidate> candidates;
    for (int32_t anchorIndex = 0; anchorIndex < anchorCount; ++anchorIndex) {
        const FwbwGpuAnchor& anchor = sortedAnchors[static_cast<size_t>(anchorIndex)];
        if (anchor.row < 0 || anchor.row >= rows || anchor.col < 0 || anchor.col >= cols ||
            anchor.rowRadius < 0 || anchor.radius < 0) {
            return FwbwGpuStatus::InvalidInput;
        }
        const int64_t rowBegin64 = static_cast<int64_t>(anchor.row) - static_cast<int64_t>(anchor.rowRadius);
        const int64_t rowEnd64 = static_cast<int64_t>(anchor.row) + static_cast<int64_t>(anchor.rowRadius) + 1LL;
        const int32_t rowBegin = static_cast<int32_t>(std::max<int64_t>(0, rowBegin64));
        const int32_t rowEnd = static_cast<int32_t>(std::min<int64_t>(static_cast<int64_t>(rows), rowEnd64));
        const int64_t diagonalOffset = static_cast<int64_t>(anchor.col) - static_cast<int64_t>(anchor.row);
        for (int32_t row = rowBegin; row < rowEnd; ++row) {
            const int64_t center = static_cast<int64_t>(row) + diagonalOffset;
            const int64_t begin64 = center - static_cast<int64_t>(anchor.radius);
            const int64_t end64 = center + static_cast<int64_t>(anchor.radius) + 1LL;
            const int64_t clampedBegin = std::max<int64_t>(0, std::min<int64_t>(begin64, static_cast<int64_t>(cols)));
            const int64_t clampedEnd = std::max<int64_t>(0, std::min<int64_t>(end64, static_cast<int64_t>(cols)));
            if (clampedEnd > clampedBegin) {
                AnchorRangeCandidate candidate;
                candidate.row = row;
                candidate.colBegin = static_cast<int32_t>(clampedBegin);
                candidate.colEnd = static_cast<int32_t>(clampedEnd);
                candidates.push_back(candidate);
            }
        }
    }
    if (candidates.empty()) {
        return FwbwGpuStatus::InvalidInput;
    }
    std::sort(candidates.begin(), candidates.end(), anchorRangeLess);
    outputRanges.clear();
    for (size_t i = 0; i < candidates.size(); ++i) {
        const AnchorRangeCandidate& candidate = candidates[i];
        if (!outputRanges.empty()) {
            FwbwGpuAnchorMultiBandRange& previous = outputRanges.back();
            if (previous.row == candidate.row && candidate.colBegin <= previous.colEnd) {
                previous.colEnd = std::max(previous.colEnd, candidate.colEnd);
                continue;
            }
        }
        FwbwGpuAnchorMultiBandRange range;
        range.row = candidate.row;
        range.colBegin = candidate.colBegin;
        range.colEnd = candidate.colEnd;
        outputRanges.push_back(range);
    }

    const int32_t rangeCount = static_cast<int32_t>(outputRanges.size());
    const int32_t rawSegmentCount = static_cast<int32_t>(candidates.size());
    FwbwGpuAnchorMultiBandFallbackReason reason = FwbwGpuAnchorMultiBandFallbackReason::None;
    if (rangeCount > maxRanges) {
        reason = FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges;
    }
    FwbwGpuStatus status = fillAnchorMultiBandInfoFromRanges(
        rows,
        cols,
        outputRanges.data(),
        rangeCount,
        anchorCount,
        rawSegmentCount,
        maxRanges,
        reason,
        info
    );
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    return reason == FwbwGpuAnchorMultiBandFallbackReason::None ? FwbwGpuStatus::Ok : FwbwGpuStatus::UnsupportedMode;
}

FwbwGpuStatus getDiagonalBandRowRangeUnchecked(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    int32_t row,
    FwbwGpuDiagonalBandRowRange& range
) {
    range.colBegin = 0;
    range.colEnd = 0;
    if (row < 0 || row >= rows || cols <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (!isDiagonalBandEnabled(band)) {
        range.colEnd = cols;
        return FwbwGpuStatus::Ok;
    }

    const int64_t center = static_cast<int64_t>(row) + static_cast<int64_t>(band.diagonalOffset);
    const int64_t begin64 = center - static_cast<int64_t>(band.radius);
    const int64_t end64 = center + static_cast<int64_t>(band.radius) + 1LL;
    const int64_t clampedBegin = std::max<int64_t>(0, std::min<int64_t>(begin64, static_cast<int64_t>(cols)));
    const int64_t clampedEnd = std::max<int64_t>(0, std::min<int64_t>(end64, static_cast<int64_t>(cols)));
    if (clampedEnd <= clampedBegin) {
        range.colBegin = static_cast<int32_t>(clampedBegin);
        range.colEnd = static_cast<int32_t>(clampedBegin);
    } else {
        range.colBegin = static_cast<int32_t>(clampedBegin);
        range.colEnd = static_cast<int32_t>(clampedEnd);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateDiagonalBandAndFillInfo(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo& info
) {
    clearDiagonalBandInfo(info, rows, cols, band);
    if (rows <= 0 || cols <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (!isSupportedDiagonalBandMode(band.mode)) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    info.fullCells = fullCells;
    if (!isDiagonalBandEnabled(band)) {
        info.activeCells = fullCells;
        info.activeCellRatio = fullCells == 0 ? 0.0 : 1.0;
        info.firstActiveRow = 0;
        info.lastActiveRow = rows - 1;
        return FwbwGpuStatus::Ok;
    }
    if (band.radius < 0 || !std::isfinite(band.outsideScore)) {
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t active = 0;
    for (int32_t row = 0; row < rows; ++row) {
        FwbwGpuDiagonalBandRowRange range;
        const FwbwGpuStatus rowStatus = getDiagonalBandRowRangeUnchecked(rows, cols, band, row, range);
        if (rowStatus != FwbwGpuStatus::Ok) {
            return rowStatus;
        }
        const int32_t rowActive = range.colEnd - range.colBegin;
        if (rowActive > 0) {
            if (info.firstActiveRow < 0) {
                info.firstActiveRow = row;
            }
            info.lastActiveRow = row;
            active += static_cast<uint64_t>(rowActive);
        }
    }
    if (active == 0 || active > fullCells) {
        return active == 0 ? FwbwGpuStatus::InvalidInput : FwbwGpuStatus::InternalError;
    }
    info.activeCells = active;
    info.activeCellRatio = static_cast<double>(active) / static_cast<double>(fullCells);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateRowMajorExtent(int32_t rows, int32_t cols, uint64_t stride, uint64_t& extent) {
    extent = 0;
    if (rows <= 0 || cols <= 0 || stride < static_cast<uint64_t>(cols)) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t rowOffset = 0;
    if (!checkedMul(static_cast<uint64_t>(rows - 1), stride, rowOffset) ||
        !checkedAdd(rowOffset, static_cast<uint64_t>(cols), extent)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateStructureDbDeviceDescriptor(const FwbwGpuStructureDb& db) {
    if (!isSupportedStructureCoordLayout(db.coordLayout) || db.flags < 0 ||
        db.structureCount == 0 || db.totalResidues == 0 ||
        db.totalResidues > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        db.offsets == nullptr || db.lengths == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (db.coordLayout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4)) {
        if (db.caAos == nullptr) {
            return FwbwGpuStatus::InvalidInput;
        }
    } else if (db.caX == nullptr || db.caY == nullptr || db.caZ == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if ((hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_AA) && db.aa == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_THREEDI) && db.threeDi == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK) && db.coordMask == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_CHAIN_IDS) && db.chainIds == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus getStructureResidueOffsetUnchecked(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint64_t& outputOffset
) {
    if (structureIndex >= db.structureCount || db.offsets == nullptr || db.lengths == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (residueIndex >= db.lengths[structureIndex]) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputOffset = static_cast<uint64_t>(db.offsets[structureIndex]) + static_cast<uint64_t>(residueIndex);
    if (outputOffset >= db.totalResidues) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus readStructureCaAtGlobalOffsetUnchecked(
    const FwbwGpuStructureDb& db,
    uint64_t offset,
    FwbwGpuStructureCaRead& outputCa
) {
    clearStructureCaRead(outputCa);
    if (offset >= db.totalResidues) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputCa.globalOffset = offset;
    if (db.coordLayout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4)) {
        outputCa.ca = db.caAos[offset];
    } else {
        outputCa.ca.x = db.caX[offset];
        outputCa.ca.y = db.caY[offset];
        outputCa.ca.z = db.caZ[offset];
        outputCa.ca.w = 0.0f;
    }
    const bool finite = std::isfinite(outputCa.ca.x) &&
                        std::isfinite(outputCa.ca.y) &&
                        std::isfinite(outputCa.ca.z);
    const bool present = db.coordMask == nullptr || db.coordMask[offset] != 0;
    outputCa.valid = (finite && present) ? 1 : 0;
    return FwbwGpuStatus::Ok;
}

float structureCaDistanceScore(
    const FwbwGpuStructureCaRead& target,
    const FwbwGpuStructureCaRead& query,
    const FwbwGpuStructureScoreParams& params
) {
    if (target.valid == 0 || query.valid == 0) {
        return params.missingScore;
    }
    const float dx = target.ca.x - query.ca.x;
    const float dy = target.ca.y - query.ca.y;
    const float dz = target.ca.z - query.ca.z;
    const float dist2 = dx * dx + dy * dy + dz * dz;
    return params.bias - params.distanceScale * dist2;
}

FwbwGpuLimits normalizeLimits(const FwbwGpuLimits& limits) {
    FwbwGpuLimits normalized = limits;
    if (normalized.maxCellsPerPair == 0) {
        normalized.maxCellsPerPair = FWBW_GPU_DEFAULT_MAX_CELLS_PER_PAIR;
    }
    if (normalized.maxCellsPerBatch == 0) {
        normalized.maxCellsPerBatch = FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH;
    }
    if (normalized.maxGpuScratchBytes == 0) {
        normalized.maxGpuScratchBytes = FWBW_GPU_DEFAULT_MAX_SCRATCH_BYTES;
    }
    if (normalized.maxRowsPerPair <= 0) {
        normalized.maxRowsPerPair = FWBW_GPU_MAX_ROWS_V0;
    }
    if (normalized.maxColsPerPair <= 0) {
        normalized.maxColsPerPair = FWBW_GPU_MAX_COLS_V0;
    }
    return normalized;
}

void clearPlan(FwbwGpuBatchPlan& plan) {
    plan.numPairs = 0;
    plan.eligiblePairs = 0;
    plan.fallbackPairs = 0;
    for (int i = 0; i < FWBW_GPU_BUCKET_COUNT; ++i) {
        plan.bucketCounts[i] = 0;
    }
    plan.totalCells = 0;
    plan.requiredScoreCells = 0;
    plan.requiredProbCells = 0;
    plan.estimatedGpuScratchBytes = 0;
    plan.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
}

bool isSupportedMemoryPlanMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwGpuMemoryPlanMode::DenseCurrent) ||
           mode == static_cast<int32_t>(FwbwGpuMemoryPlanMode::ForwardFullBackwardRowWise) ||
           mode == static_cast<int32_t>(FwbwGpuMemoryPlanMode::ForwardCheckpointRows) ||
           mode == static_cast<int32_t>(FwbwGpuMemoryPlanMode::TileCheckpoint);
}

void clearCheckpointPlan(FwbwGpuCheckpointPlan& plan, FwbwGpuMemoryPlanMode mode) {
    plan.mode = static_cast<int32_t>(mode);
    plan.checkpointingEnabled = 0;
    plan.checkpointIntervalK = 0;
    plan.tileRows = 0;
    plan.tileCols = 0;
    plan.checkpointRows = 0;
    plan.checkpointCells = 0;
    plan.checkpointBytes = 0;
    plan.recomputeRows = 0;
    plan.recomputeCells = 0;
    plan.recomputeCellRatio = 0.0;
}

void clearMemoryPlan(FwbwGpuMemoryPlan& plan, FwbwGpuMemoryPlanMode mode) {
    plan.rows = 0;
    plan.cols = 0;
    plan.outputDense = 1;
    plan.fullCells = 0;
    plan.denseReferenceBytes = 0;
    plan.scoreBytes = 0;
    plan.forwardBytes = 0;
    plan.backwardBytes = 0;
    plan.backwardRowBytes = 0;
    plan.posteriorBytes = 0;
    plan.outputBytes = 0;
    plan.traceBytes = 0;
    plan.packedTraceBytes = 0;
    plan.checkpointBytes = 0;
    plan.scratchBytes = 0;
    plan.totalEstimatedBytes = 0;
    plan.estimatedSavedBytes = 0;
    plan.estimatedSavedRatio = 0.0;
    clearCheckpointPlan(plan.checkpoint, mode);
    plan.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
}

void clearHalfStorageStats(FwbwGpuHalfStorageStats& stats) {
    stats.rows = 0;
    stats.cols = 0;
    stats.fullCells = 0;
    stats.scoreFp32Bytes = 0;
    stats.scoreHalfBytes = 0;
    stats.posteriorFp32Bytes = 0;
    stats.posteriorHalfBytes = 0;
    stats.savedBytes = 0;
    stats.savedRatio = 0.0;
    stats.scoreMaxAbsErr = 0.0;
    stats.scoreMeanAbsErr = 0.0;
    stats.scoreRmsErr = 0.0;
    stats.posteriorMaxAbsErr = 0.0;
    stats.posteriorMeanAbsErr = 0.0;
    stats.posteriorRmsErr = 0.0;
    stats.probMaxAbsDiff = 0.0;
    stats.probMaxRelDiff = 0.0;
    stats.maxPDelta = 0.0;
    stats.macScoreDelta = 0.0;
    stats.cigarSame = 1;
    stats.defaultFp32 = 1;
    stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
}

bool checkedBytesForCells(uint64_t cells, uint64_t elementBytes, uint64_t& out) {
    return checkedMul(cells, elementBytes, out);
}

bool isSupportedSparsePosteriorMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold) ||
           mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::TopKPerRow);
}

void clearSparsePosteriorStats(
    FwbwGpuSparsePosteriorStats& stats,
    int32_t rows,
    int32_t cols,
    int32_t selectedMode,
    float threshold,
    int32_t topK,
    int32_t defaultDense
) {
    stats.rows = rows;
    stats.cols = cols;
    stats.selectedMode = selectedMode;
    stats.threshold = threshold;
    stats.topK = topK;
    stats.denseCells = 0;
    stats.nnz = 0;
    stats.density = 0.0;
    stats.denseBytes = 0;
    stats.sparseBytes = 0;
    stats.savedBytes = 0;
    stats.savedRatio = 0.0;
    stats.rowPtrBytes = 0;
    stats.colIdxBytes = 0;
    stats.valueBytes = 0;
    stats.fallbackReason = static_cast<int32_t>(FwbwGpuSparsePosteriorFallbackReason::None);
    stats.diffuseFlag = 0;
    stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
    stats.defaultDense = defaultDense;
    stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
}

void setSparsePosteriorStatus(
    FwbwGpuSparsePosteriorStats& stats,
    FwbwGpuStatus status,
    FwbwGpuSparsePosteriorFallbackReason reason
) {
    stats.status = static_cast<int32_t>(status);
    stats.fallbackReason = static_cast<int32_t>(reason);
    if (reason == FwbwGpuSparsePosteriorFallbackReason::Diffuse ||
        reason == FwbwGpuSparsePosteriorFallbackReason::NoMemorySaving) {
        stats.diffuseFlag = 1;
    }
}

FwbwGpuStatus fillSparsePosteriorByteStats(
    int32_t rows,
    int32_t cols,
    uint64_t nnz,
    FwbwGpuSparsePosteriorStats& stats
) {
    uint64_t denseCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), denseCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t rowPtrEntries = 0;
    if (!checkedAdd(static_cast<uint64_t>(rows), 1ULL, rowPtrEntries) ||
        !checkedBytesForCells(denseCells, sizeof(float), stats.denseBytes) ||
        !checkedBytesForCells(rowPtrEntries, sizeof(uint64_t), stats.rowPtrBytes) ||
        !checkedBytesForCells(nnz, sizeof(int32_t), stats.colIdxBytes) ||
        !checkedBytesForCells(nnz, sizeof(float), stats.valueBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t sparseBytes = 0;
    if (!checkedAdd(stats.rowPtrBytes, stats.colIdxBytes, sparseBytes) ||
        !checkedAdd(sparseBytes, stats.valueBytes, sparseBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    stats.denseCells = denseCells;
    stats.nnz = nnz;
    stats.sparseBytes = sparseBytes;
    stats.density = denseCells == 0 ? 0.0 : static_cast<double>(nnz) / static_cast<double>(denseCells);
    if (stats.denseBytes > stats.sparseBytes) {
        stats.savedBytes = stats.denseBytes - stats.sparseBytes;
        stats.savedRatio = static_cast<double>(stats.savedBytes) / static_cast<double>(stats.denseBytes);
    } else {
        stats.savedBytes = 0;
        stats.savedRatio = 0.0;
    }
    if (!std::isfinite(stats.density) ||
        !std::isfinite(stats.savedRatio) ||
        stats.density < 0.0 ||
        stats.savedRatio < 0.0) {
        return FwbwGpuStatus::InternalError;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateSparsePosteriorConfigInternal(
    int32_t rows,
    int32_t cols,
    const FwbwGpuSparsePosteriorConfig& config,
    FwbwGpuSparsePosteriorStats& stats
) {
    if (rows <= 0 || cols <= 0 ||
        (config.requireMemorySaving != 0 && config.requireMemorySaving != 1) ||
        (config.defaultDense != 0 && config.defaultDense != 1) ||
        !std::isfinite(config.maxDensity) ||
        !(config.maxDensity > 0.0) ||
        config.maxDensity > 1.0) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
        return FwbwGpuStatus::InvalidInput;
    }
    if (config.defaultDense == 0) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::UnsupportedMode, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (!isSupportedSparsePosteriorMode(config.mode)) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::UnsupportedMode, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (config.mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold)) {
        if (!std::isfinite(config.threshold) || !(config.threshold >= 0.0f)) {
            setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
            return FwbwGpuStatus::InvalidInput;
        }
    } else if (config.topK <= 0 || config.topK > cols) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}

struct SparsePosteriorCandidate {
    float value;
    int32_t col;
};

bool sparsePosteriorCandidateBetter(const SparsePosteriorCandidate& lhs, const SparsePosteriorCandidate& rhs) {
    if (lhs.value != rhs.value) {
        return lhs.value > rhs.value;
    }
    return lhs.col < rhs.col;
}

bool sparsePosteriorCandidateColLess(const SparsePosteriorCandidate& lhs, const SparsePosteriorCandidate& rhs) {
    return lhs.col < rhs.col;
}

FwbwGpuStatus countSparsePosteriorNnz(
    const float* posteriorRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t stride,
    const FwbwGpuSparsePosteriorConfig& config,
    uint64_t& nnz
) {
    nnz = 0;
    if (posteriorRowMajor == nullptr || stride < static_cast<uint64_t>(cols)) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (rows > 1) {
        uint64_t lastRowOffset = 0;
        uint64_t lastCellOffset = 0;
        if (!checkedMul(static_cast<uint64_t>(rows - 1), stride, lastRowOffset) ||
            !checkedAdd(lastRowOffset, static_cast<uint64_t>(cols - 1), lastCellOffset)) {
            (void)lastCellOffset;
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    const bool thresholdMode = config.mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold);
    if (!thresholdMode) {
        if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(config.topK), nnz)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    for (int32_t row = 0; row < rows; ++row) {
        const uint64_t rowOffset = static_cast<uint64_t>(row) * stride;
        for (int32_t col = 0; col < cols; ++col) {
            const float value = posteriorRowMajor[rowOffset + static_cast<uint64_t>(col)];
            if (!std::isfinite(value) || value < 0.0f) {
                return FwbwGpuStatus::NumericError;
            }
            if (thresholdMode && value > config.threshold) {
                if (!checkedAdd(nnz, 1ULL, nnz)) {
                    return FwbwGpuStatus::TooLargeForGpu;
                }
            }
        }
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus fillSparsePosteriorLayout(
    const float* posteriorRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t stride,
    const FwbwGpuSparsePosteriorConfig& config,
    FwbwGpuSparsePosteriorLayout& layout
) {
    uint64_t cursor = 0;
    const bool thresholdMode = config.mode == static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold);
    layout.rowPtr[0] = 0;
    if (thresholdMode) {
        for (int32_t row = 0; row < rows; ++row) {
            const uint64_t rowOffset = static_cast<uint64_t>(row) * stride;
            layout.rowPtr[static_cast<uint64_t>(row)] = cursor;
            for (int32_t col = 0; col < cols; ++col) {
                const float value = posteriorRowMajor[rowOffset + static_cast<uint64_t>(col)];
                if (value > config.threshold) {
                    layout.colIdx[cursor] = col;
                    layout.values[cursor] = value;
                    ++cursor;
                }
            }
        }
    } else {
        std::vector<SparsePosteriorCandidate> candidates(static_cast<size_t>(cols));
        std::vector<SparsePosteriorCandidate> selected(static_cast<size_t>(config.topK));
        for (int32_t row = 0; row < rows; ++row) {
            const uint64_t rowOffset = static_cast<uint64_t>(row) * stride;
            layout.rowPtr[static_cast<uint64_t>(row)] = cursor;
            for (int32_t col = 0; col < cols; ++col) {
                candidates[static_cast<size_t>(col)].value = posteriorRowMajor[rowOffset + static_cast<uint64_t>(col)];
                candidates[static_cast<size_t>(col)].col = col;
            }
            std::sort(candidates.begin(), candidates.end(), sparsePosteriorCandidateBetter);
            for (int32_t k = 0; k < config.topK; ++k) {
                selected[static_cast<size_t>(k)] = candidates[static_cast<size_t>(k)];
            }
            std::sort(selected.begin(), selected.end(), sparsePosteriorCandidateColLess);
            for (int32_t k = 0; k < config.topK; ++k) {
                layout.colIdx[cursor] = selected[static_cast<size_t>(k)].col;
                layout.values[cursor] = selected[static_cast<size_t>(k)].value;
                ++cursor;
            }
        }
    }
    layout.rowPtr[static_cast<uint64_t>(rows)] = cursor;
    layout.nnz = cursor;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus addPlanBytes(uint64_t value, uint64_t& total) {
    return checkedAdd(total, value, total) ? FwbwGpuStatus::Ok : FwbwGpuStatus::TooLargeForGpu;
}

FwbwGpuStatus fillMemoryPlanDenseReference(
    uint64_t fullCells,
    const FwbwGpuMemoryPlanConfig& config,
    FwbwGpuMemoryPlan& plan
) {
    uint64_t denseForwardBytes = 0;
    uint64_t denseBackwardBytes = 0;
    uint64_t denseReference = 0;
    if ((config.includeScoreMatrix != 0 && !checkedBytesForCells(fullCells, sizeof(float), plan.scoreBytes)) ||
        !checkedBytesForCells(fullCells, sizeof(float), denseForwardBytes) ||
        !checkedBytesForCells(fullCells, sizeof(float), denseBackwardBytes) ||
        !checkedBytesForCells(fullCells, sizeof(float), plan.outputBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    plan.posteriorBytes = plan.outputBytes;
    if (config.includeTraceMatrix != 0) {
        if (!checkedBytesForCells(fullCells, sizeof(uint8_t), plan.traceBytes)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    if (config.includePackedTrace != 0) {
        plan.packedTraceBytes = macTrace2BitByteCount(fullCells);
    }
    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    if (config.includeScoreMatrix != 0) { status = addPlanBytes(plan.scoreBytes, denseReference); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(denseForwardBytes, denseReference); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(denseBackwardBytes, denseReference); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.outputBytes, denseReference); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.traceBytes, denseReference); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.packedTraceBytes, denseReference); }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    plan.denseReferenceBytes = denseReference;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus computeCheckpointRows(int32_t rows, int32_t checkpointIntervalK, uint64_t& checkpointRows) {
    checkpointRows = 0;
    if (rows <= 0 || checkpointIntervalK <= 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    checkpointRows = 1ULL + (static_cast<uint64_t>(rows - 1) / static_cast<uint64_t>(checkpointIntervalK));
    if ((rows - 1) % checkpointIntervalK != 0) {
        if (!checkedAdd(checkpointRows, 1ULL, checkpointRows)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    if (checkpointRows > static_cast<uint64_t>(rows)) {
        checkpointRows = static_cast<uint64_t>(rows);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus finalizeMemoryPlan(FwbwGpuMemoryPlan& plan) {
    uint64_t total = 0;
    FwbwGpuStatus status = addPlanBytes(plan.scoreBytes, total);
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.forwardBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.backwardBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.backwardRowBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.outputBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.traceBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.packedTraceBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.checkpointBytes, total); }
    if (status == FwbwGpuStatus::Ok) { status = addPlanBytes(plan.scratchBytes, total); }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    plan.totalEstimatedBytes = total;
    if (plan.denseReferenceBytes > total) {
        plan.estimatedSavedBytes = plan.denseReferenceBytes - total;
        plan.estimatedSavedRatio = static_cast<double>(plan.estimatedSavedBytes) /
                                   static_cast<double>(plan.denseReferenceBytes);
    } else {
        plan.estimatedSavedBytes = 0;
        plan.estimatedSavedRatio = 0.0;
    }
    if (!std::isfinite(plan.estimatedSavedRatio) ||
        !std::isfinite(plan.checkpoint.recomputeCellRatio) ||
        plan.estimatedSavedRatio < 0.0 ||
        plan.checkpoint.recomputeCellRatio < 0.0) {
        return FwbwGpuStatus::InternalError;
    }
    return FwbwGpuStatus::Ok;
}

void clearDispatchInfo(FwbwGpuDispatchInfo& info, FwbwGpuExecutionMode requested) {
    info.requestedMode = static_cast<int32_t>(requested);
    info.resolvedMode = static_cast<int32_t>(FwbwGpuExecutionMode::Serial);
    info.usedSerialFallback = 0;
    info.eligiblePairs = 0;
    info.fallbackPairs = 0;
    info.tinySmallPairs = 0;
    info.mediumPairs = 0;
    info.fallbackStatus = static_cast<int32_t>(FwbwGpuStatus::Ok);
}

FwbwGpuExecutionMode normalizeExecutionMode(const FwbwGpuExecutionConfig& config, bool& ok) {
    ok = true;
    const FwbwGpuExecutionMode mode = static_cast<FwbwGpuExecutionMode>(config.mode);
    switch (mode) {
        case FwbwGpuExecutionMode::Serial:
        case FwbwGpuExecutionMode::Auto:
        case FwbwGpuExecutionMode::TinySmallExperimental:
        case FwbwGpuExecutionMode::MediumExperimental:
            return mode;
    }
    ok = false;
    return FwbwGpuExecutionMode::Serial;
}

void markEligibleResultsUnsupported(
    FwbwGpuResult* outputResults,
    const FwbwGpuPair* pairs,
    const FwbwGpuBatchEntry* entries,
    int numPairs
) {
    if (outputResults == nullptr || pairs == nullptr || entries == nullptr) {
        return;
    }
    for (int i = 0; i < numPairs; ++i) {
        outputResults[i].pairId = pairs[i].pairId;
        if (entries[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            outputResults[i].status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
        }
        outputResults[i].maxP = 0.0f;
        outputResults[i].maxZm = 0.0f;
        outputResults[i].sumExp = 0.0f;
    }
}

uint64_t gpuScratchBytesFor(uint64_t requiredScoreCells, uint64_t requiredProbCells, int eligiblePairs, bool& ok) {
    ok = true;
    uint64_t scoreBytes = 0;
    uint64_t probBytes = 0;
    uint64_t pairBytes = 0;
    uint64_t resultBytes = 0;
    uint64_t total = 0;
    if (!checkedMul(requiredScoreCells, static_cast<uint64_t>(sizeof(float)), scoreBytes) ||
        !checkedMul(requiredProbCells, static_cast<uint64_t>(sizeof(float)), probBytes) ||
        !checkedMul(static_cast<uint64_t>(eligiblePairs), static_cast<uint64_t>(sizeof(FwbwGpuPair)), pairBytes) ||
        !checkedMul(static_cast<uint64_t>(eligiblePairs), static_cast<uint64_t>(sizeof(FwbwGpuResult)), resultBytes) ||
        !checkedAdd(scoreBytes, probBytes, total) ||
        !checkedAdd(total, pairBytes, total) ||
        !checkedAdd(total, resultBytes, total)) {
        ok = false;
        return 0;
    }
    return total;
}

FwbwGpuStatus validatePairs(
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t scoreCellCount,
    uint64_t probCellCount,
    uint64_t* requiredScoreCells,
    uint64_t* requiredProbCells
) {
    if (requiredScoreCells != nullptr) {
        *requiredScoreCells = 0;
    }
    if (requiredProbCells != nullptr) {
        *requiredProbCells = 0;
    }
    if (numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (pairs == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    for (int i = 0; i < numPairs; ++i) {
        if (pairs[i].rowLen <= 0 || pairs[i].colLen <= 0) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (pairs[i].rowLen > FWBW_GPU_MAX_ROWS_V0 || pairs[i].colLen > FWBW_GPU_MAX_COLS_V0) {
            return FwbwGpuStatus::TooLargeForGpu;
        }

        uint64_t cells = 0;
        if (!checkedMul(static_cast<uint64_t>(pairs[i].rowLen), static_cast<uint64_t>(pairs[i].colLen), cells)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }

        uint64_t scoreEnd = 0;
        uint64_t probEnd = 0;
        if (!checkedAdd(pairs[i].scoreOffset, cells, scoreEnd) ||
            !checkedAdd(pairs[i].probOffset, cells, probEnd)) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (scoreCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && scoreEnd > scoreCellCount) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (probCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && probEnd > probCellCount) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (requiredScoreCells != nullptr) {
            *requiredScoreCells = std::max(*requiredScoreCells, scoreEnd);
        }
        if (requiredProbCells != nullptr) {
            *requiredProbCells = std::max(*requiredProbCells, probEnd);
        }
    }
    return FwbwGpuStatus::Ok;
}

void clearFwbwResult(FwbwGpuResult& result, FwbwGpuStatus status);

double fwbwLogZero() {
    return -std::numeric_limits<double>::infinity();
}

double logAdd(double a, double b) {
    if (a == fwbwLogZero()) {
        return b;
    }
    if (b == fwbwLogZero()) {
        return a;
    }
    const double hi = std::max(a, b);
    const double lo = std::min(a, b);
    return hi + std::log1p(std::exp(lo - hi));
}

double logAdd4(double a, double b, double c, double d) {
    return logAdd(logAdd(a, b), logAdd(c, d));
}

float scoreAtHost(const float* scores, const FwbwGpuPair& pair, int32_t row, int32_t col) {
    return scores[pair.scoreOffset + static_cast<uint64_t>(row) * static_cast<uint64_t>(pair.colLen) + static_cast<uint64_t>(col)];
}

FwbwGpuStatus runSkippedBandReferenceBody(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    FwbwGpuResult& outputResult
) {
    const int32_t rows = pair.rowLen;
    const int32_t cols = pair.colLen;
    const double logZero = fwbwLogZero();
    const double gapOpen = static_cast<double>(params.gapOpen) / static_cast<double>(params.temperature);
    const double gapExtend = static_cast<double>(params.gapExtend) / static_cast<double>(params.temperature);
    const uint64_t probBase = pair.probOffset;
    const uint64_t cells = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);

    std::fill(outputProbRowMajor + probBase, outputProbRowMajor + probBase + cells, 0.0f);

    std::vector<double> prevM(cols, logZero);
    std::vector<double> prevE(cols, logZero);
    std::vector<double> prevF(cols, logZero);
    std::vector<double> currM(cols, logZero);
    std::vector<double> currE(cols, logZero);
    std::vector<double> currF(cols, logZero);

    int32_t prevBegin = 0;
    int32_t prevEnd = 0;
    double maxZm = logZero;
    double logZ = logZero;

    for (int32_t row = 0; row < rows; ++row) {
        FwbwGpuDiagonalBandRowRange range;
        FwbwGpuStatus status = getDiagonalBandRowRangeUnchecked(rows, cols, band, row, range);
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(outputResult, status);
            outputResult.pairId = pair.pairId;
            return status;
        }
        for (int32_t col = range.colBegin; col < range.colEnd; ++col) {
            const float score = scoreAtHost(scaledScoreRowMajor, pair, row, col);
            if (!std::isfinite(score)) {
                clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
                outputResult.pairId = pair.pairId;
                return FwbwGpuStatus::NumericError;
            }
            const bool hasDiag = col > 0 && (col - 1) >= prevBegin && (col - 1) < prevEnd;
            const bool hasUp = col >= prevBegin && col < prevEnd;
            const bool hasLeft = col > range.colBegin;
            const double diagM = hasDiag ? prevM[col - 1] : logZero;
            const double diagE = hasDiag ? prevE[col - 1] : logZero;
            const double diagF = hasDiag ? prevF[col - 1] : logZero;
            const double lm = logAdd4(0.0, diagM, diagE, diagF) + static_cast<double>(score);
            currM[col] = lm;
            currF[col] = hasUp ? logAdd(prevM[col] + gapOpen, prevF[col] + gapExtend) : logZero;
            currE[col] = hasLeft ? logAdd(currM[col - 1] + gapOpen, currE[col - 1] + gapExtend) : logZero;
            outputProbRowMajor[probBase + static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col)] =
                static_cast<float>(lm);
            maxZm = std::max(maxZm, lm);
            logZ = logAdd(logZ, lm);
        }
        std::swap(prevM, currM);
        std::swap(prevE, currE);
        std::swap(prevF, currF);
        prevBegin = range.colBegin;
        prevEnd = range.colEnd;
    }

    if (!std::isfinite(maxZm) || !std::isfinite(logZ)) {
        clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
        outputResult.pairId = pair.pairId;
        return FwbwGpuStatus::NumericError;
    }

    std::fill(prevM.begin(), prevM.end(), logZero);
    std::fill(prevE.begin(), prevE.end(), logZero);
    std::fill(prevF.begin(), prevF.end(), logZero);
    std::fill(currM.begin(), currM.end(), logZero);
    std::fill(currE.begin(), currE.end(), logZero);
    std::fill(currF.begin(), currF.end(), logZero);
    prevBegin = 0;
    prevEnd = 0;

    double maxP = 0.0;
    for (int32_t reverseRow = 0; reverseRow < rows; ++reverseRow) {
        const int32_t row = rows - 1 - reverseRow;
        FwbwGpuDiagonalBandRowRange originalRange;
        FwbwGpuStatus status = getDiagonalBandRowRangeUnchecked(rows, cols, band, row, originalRange);
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(outputResult, status);
            outputResult.pairId = pair.pairId;
            return status;
        }
        const int32_t rangeBegin = cols - originalRange.colEnd;
        const int32_t rangeEnd = cols - originalRange.colBegin;
        for (int32_t reverseCol = rangeBegin; reverseCol < rangeEnd; ++reverseCol) {
            const int32_t col = cols - 1 - reverseCol;
            const float score = scoreAtHost(scaledScoreRowMajor, pair, row, col);
            const bool hasDiag = reverseCol > 0 && (reverseCol - 1) >= prevBegin && (reverseCol - 1) < prevEnd;
            const bool hasUp = reverseCol >= prevBegin && reverseCol < prevEnd;
            const bool hasLeft = reverseCol > rangeBegin;
            const double diagM = hasDiag ? prevM[reverseCol - 1] : logZero;
            const double diagE = hasDiag ? prevE[reverseCol - 1] : logZero;
            const double diagF = hasDiag ? prevF[reverseCol - 1] : logZero;
            const double lm = logAdd4(0.0, diagM, diagE, diagF) + static_cast<double>(score);
            currM[reverseCol] = lm;
            currF[reverseCol] = hasUp ? logAdd(prevM[reverseCol] + gapOpen, prevF[reverseCol] + gapExtend) : logZero;
            currE[reverseCol] = hasLeft ? logAdd(currM[reverseCol - 1] + gapOpen, currE[reverseCol - 1] + gapExtend) : logZero;

            const uint64_t idx = probBase + static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col);
            const double logForward = static_cast<double>(outputProbRowMajor[idx]);
            const double p = std::exp(logForward + lm - static_cast<double>(score) - logZ);
            if (!std::isfinite(p)) {
                clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
                outputResult.pairId = pair.pairId;
                return FwbwGpuStatus::NumericError;
            }
            outputProbRowMajor[idx] = static_cast<float>(p);
            maxP = std::max(maxP, p);
        }
        std::swap(prevM, currM);
        std::swap(prevE, currE);
        std::swap(prevF, currF);
        prevBegin = rangeBegin;
        prevEnd = rangeEnd;
    }

    outputResult.pairId = pair.pairId;
    outputResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputResult.maxP = static_cast<float>(maxP);
    outputResult.maxZm = static_cast<float>(maxZm);
    outputResult.sumExp = static_cast<float>(std::exp(logZ - maxZm));
    return FwbwGpuStatus::Ok;
}

bool anchorRangesContain(
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t row,
    int32_t col
) {
    for (int32_t i = 0; i < rangeCount; ++i) {
        const FwbwGpuAnchorMultiBandRange& range = ranges[i];
        if (range.row > row) {
            return false;
        }
        if (range.row == row && col >= range.colBegin && col < range.colEnd) {
            return true;
        }
    }
    return false;
}

FwbwGpuStatus runAnchorMultiBandReferenceBody(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    float* outputProbRowMajor,
    FwbwGpuResult& outputResult
) {
    const int32_t rows = pair.rowLen;
    const int32_t cols = pair.colLen;
    const double logZero = fwbwLogZero();
    const double gapOpen = static_cast<double>(params.gapOpen) / static_cast<double>(params.temperature);
    const double gapExtend = static_cast<double>(params.gapExtend) / static_cast<double>(params.temperature);
    const uint64_t probBase = pair.probOffset;
    const uint64_t cells = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);

    std::fill(outputProbRowMajor + probBase, outputProbRowMajor + probBase + cells, 0.0f);

    std::vector<double> prevM(cols, logZero);
    std::vector<double> prevE(cols, logZero);
    std::vector<double> prevF(cols, logZero);
    std::vector<double> currM(cols, logZero);
    std::vector<double> currE(cols, logZero);
    std::vector<double> currF(cols, logZero);

    double maxZm = logZero;
    double logZ = logZero;
    for (int32_t rangeIndex = 0; rangeIndex < rangeCount; ++rangeIndex) {
        const FwbwGpuAnchorMultiBandRange& range = ranges[rangeIndex];
        const int32_t row = range.row;
        const bool newRow = rangeIndex == 0 || ranges[rangeIndex - 1].row != row;
        if (newRow && rangeIndex != 0) {
            std::swap(prevM, currM);
            std::swap(prevE, currE);
            std::swap(prevF, currF);
        }
        for (int32_t col = range.colBegin; col < range.colEnd; ++col) {
            const float score = scoreAtHost(scaledScoreRowMajor, pair, row, col);
            if (!std::isfinite(score)) {
                clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
                outputResult.pairId = pair.pairId;
                return FwbwGpuStatus::NumericError;
            }
            const bool hasDiag = row > 0 && col > 0 && anchorRangesContain(ranges, rangeCount, row - 1, col - 1);
            const bool hasUp = row > 0 && anchorRangesContain(ranges, rangeCount, row - 1, col);
            const bool hasLeft = col > range.colBegin;
            const double diagM = hasDiag ? prevM[col - 1] : logZero;
            const double diagE = hasDiag ? prevE[col - 1] : logZero;
            const double diagF = hasDiag ? prevF[col - 1] : logZero;
            const double lm = logAdd4(0.0, diagM, diagE, diagF) + static_cast<double>(score);
            currM[col] = lm;
            currF[col] = hasUp ? logAdd(prevM[col] + gapOpen, prevF[col] + gapExtend) : logZero;
            currE[col] = hasLeft ? logAdd(currM[col - 1] + gapOpen, currE[col - 1] + gapExtend) : logZero;
            outputProbRowMajor[probBase + static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col)] =
                static_cast<float>(lm);
            maxZm = std::max(maxZm, lm);
            logZ = logAdd(logZ, lm);
        }
    }
    std::swap(prevM, currM);
    std::swap(prevE, currE);
    std::swap(prevF, currF);

    if (!std::isfinite(maxZm) || !std::isfinite(logZ)) {
        clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
        outputResult.pairId = pair.pairId;
        return FwbwGpuStatus::NumericError;
    }

    std::fill(prevM.begin(), prevM.end(), logZero);
    std::fill(prevE.begin(), prevE.end(), logZero);
    std::fill(prevF.begin(), prevF.end(), logZero);
    std::fill(currM.begin(), currM.end(), logZero);
    std::fill(currE.begin(), currE.end(), logZero);
    std::fill(currF.begin(), currF.end(), logZero);

    double maxP = 0.0;
    int32_t previousOriginalRow = rows;
    for (int32_t rangeIndex = rangeCount - 1; rangeIndex >= 0; --rangeIndex) {
        const FwbwGpuAnchorMultiBandRange& range = ranges[rangeIndex];
        const int32_t row = range.row;
        if (rangeIndex != rangeCount - 1 && row != previousOriginalRow) {
            std::swap(prevM, currM);
            std::swap(prevE, currE);
            std::swap(prevF, currF);
        }
        previousOriginalRow = row;
        const int32_t rangeBegin = cols - range.colEnd;
        const int32_t rangeEnd = cols - range.colBegin;
        for (int32_t reverseCol = rangeBegin; reverseCol < rangeEnd; ++reverseCol) {
            const int32_t col = cols - 1 - reverseCol;
            const float score = scoreAtHost(scaledScoreRowMajor, pair, row, col);
            const bool hasDiag = row + 1 < rows && col + 1 < cols && anchorRangesContain(ranges, rangeCount, row + 1, col + 1);
            const bool hasUp = row + 1 < rows && anchorRangesContain(ranges, rangeCount, row + 1, col);
            const bool hasLeft = reverseCol > rangeBegin;
            const double diagM = hasDiag ? prevM[reverseCol - 1] : logZero;
            const double diagE = hasDiag ? prevE[reverseCol - 1] : logZero;
            const double diagF = hasDiag ? prevF[reverseCol - 1] : logZero;
            const double lm = logAdd4(0.0, diagM, diagE, diagF) + static_cast<double>(score);
            currM[reverseCol] = lm;
            currF[reverseCol] = hasUp ? logAdd(prevM[reverseCol] + gapOpen, prevF[reverseCol] + gapExtend) : logZero;
            currE[reverseCol] = hasLeft ? logAdd(currM[reverseCol - 1] + gapOpen, currE[reverseCol - 1] + gapExtend) : logZero;

            const uint64_t idx = probBase + static_cast<uint64_t>(row) * static_cast<uint64_t>(cols) + static_cast<uint64_t>(col);
            const double logForward = static_cast<double>(outputProbRowMajor[idx]);
            const double p = std::exp(logForward + lm - static_cast<double>(score) - logZ);
            if (!std::isfinite(p)) {
                clearFwbwResult(outputResult, FwbwGpuStatus::NumericError);
                outputResult.pairId = pair.pairId;
                return FwbwGpuStatus::NumericError;
            }
            outputProbRowMajor[idx] = static_cast<float>(p);
            maxP = std::max(maxP, p);
        }
    }

    outputResult.pairId = pair.pairId;
    outputResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputResult.maxP = static_cast<float>(maxP);
    outputResult.maxZm = static_cast<float>(maxZm);
    outputResult.sumExp = static_cast<float>(std::exp(logZ - maxZm));
    return FwbwGpuStatus::Ok;
}

void markResults(FwbwGpuResult* outputResults, const FwbwGpuPair* pairs, int numPairs, FwbwGpuStatus status) {
    if (outputResults == nullptr || pairs == nullptr || numPairs <= 0) {
        return;
    }
    for (int i = 0; i < numPairs; ++i) {
        outputResults[i].pairId = pairs[i].pairId;
        outputResults[i].status = static_cast<int32_t>(status);
        outputResults[i].maxP = 0.0f;
        outputResults[i].maxZm = 0.0f;
        outputResults[i].sumExp = 0.0f;
    }
}

void clearStreamStats(FwbwGpuStreamStats& stats, const FwbwGpuStreamConfig& config) {
    stats.streamCount = config.streamCount;
    stats.pairCount = 0;
    stats.pinnedHostUsed = 0;
    stats.h2dMeasured = 0;
    stats.computeMeasured = 0;
    stats.d2hMeasured = 0;
    stats.copyPosterior = config.copyPosterior != 0 ? 1 : 0;
    stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
    stats.cellCount = 0;
    stats.scoreBytes = 0;
    stats.posteriorBytes = 0;
    stats.resultBytes = 0;
    stats.pinnedHostBytes = 0;
    stats.h2dMs = 0.0;
    stats.computeMs = 0.0;
    stats.d2hMs = 0.0;
    stats.totalMs = 0.0;
    stats.stageSumMs = 0.0;
    stats.overlapRatio = 0.0;
}

void setStreamStatsStatus(FwbwGpuStreamStats* stats, FwbwGpuStatus status) {
    if (stats != nullptr) {
        stats->status = static_cast<int32_t>(status);
    }
}

bool isSupportedGraphUpdateMode(int32_t mode) {
    return mode == static_cast<int32_t>(FwbwGpuGraphUpdateMode::None) ||
           mode == static_cast<int32_t>(FwbwGpuGraphUpdateMode::FixedShapeExecUpdate);
}

void clearGraphStats(FwbwGpuGraphStats& stats, const FwbwGpuGraphConfig& config) {
    stats.graphEnabled = 0;
    stats.pairCount = 0;
    stats.repeats = config.repeatCount;
    stats.copyPosterior = config.copyPosterior != 0 ? 1 : 0;
    stats.updateMode = config.updateMode;
    stats.updateAttempted = 0;
    stats.updateSucceeded = 0;
    stats.fallbackUsed = 0;
    stats.normalMeasured = 0;
    stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
    stats.cellCount = 0;
    stats.scoreBytes = 0;
    stats.posteriorBytes = 0;
    stats.resultBytes = 0;
    stats.pairBytes = 0;
    stats.pinnedHostBytes = 0;
    stats.captureMs = 0.0;
    stats.instantiateMs = 0.0;
    stats.updateMs = 0.0;
    stats.firstLaunchMs = 0.0;
    stats.replayMedianMs = 0.0;
    stats.replayP95Ms = 0.0;
    stats.normalMedianMs = 0.0;
    stats.normalP95Ms = 0.0;
}

void setGraphStatsStatus(FwbwGpuGraphStats* stats, FwbwGpuStatus status) {
    if (stats != nullptr) {
        stats->status = static_cast<int32_t>(status);
    }
}

FwbwGpuStatus validateGraphConfig(const FwbwGpuGraphConfig& config) {
    if (config.repeatCount < 1 || config.repeatCount > FWBW_GPU_GRAPH_MAX_REPEATS_V74) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (!isSupportedGraphUpdateMode(config.updateMode)) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (config.enableGraphs == 0 && config.allowFallback == 0) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus fillGraphStatsPlan(
    FwbwGpuGraphStats& stats,
    const FwbwGpuGraphConfig& config,
    int numPairs,
    uint64_t totalCells,
    uint64_t requiredScoreCells,
    uint64_t requiredProbCells
) {
    stats.pairCount = numPairs;
    stats.repeats = config.repeatCount;
    stats.copyPosterior = config.copyPosterior != 0 ? 1 : 0;
    stats.updateMode = config.updateMode;
    stats.cellCount = totalCells;
    uint64_t scoreBytes = 0;
    uint64_t posteriorBytes = 0;
    uint64_t resultBytes = 0;
    uint64_t pairBytes = 0;
    if (!checkedMul(requiredScoreCells, static_cast<uint64_t>(sizeof(float)), scoreBytes) ||
        !checkedMul(config.copyPosterior != 0 ? requiredProbCells : 0ULL, static_cast<uint64_t>(sizeof(float)), posteriorBytes) ||
        !checkedMul(static_cast<uint64_t>(numPairs), static_cast<uint64_t>(sizeof(FwbwGpuResult)), resultBytes) ||
        !checkedMul(static_cast<uint64_t>(numPairs), static_cast<uint64_t>(sizeof(FwbwGpuPair)), pairBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t pinnedBytes = 0;
    if (!checkedAdd(scoreBytes, posteriorBytes, pinnedBytes) ||
        !checkedAdd(pinnedBytes, resultBytes, pinnedBytes) ||
        !checkedAdd(pinnedBytes, pairBytes, pinnedBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    stats.scoreBytes = scoreBytes;
    stats.posteriorBytes = posteriorBytes;
    stats.resultBytes = resultBytes;
    stats.pairBytes = pairBytes;
    stats.pinnedHostBytes = pinnedBytes;
    if (config.maxPinnedHostBytes != 0 && pinnedBytes > config.maxPinnedHostBytes) {
        return FwbwGpuStatus::OutOfMemory;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateStreamConfig(const FwbwGpuStreamConfig& config) {
    if (config.streamCount < 1 || config.streamCount > FWBW_GPU_STREAM_MAX_COUNT_V73) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (config.usePinnedHost == 0) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus summarizeStreamPairs(
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t& totalCells,
    uint64_t& maxPairCells
) {
    totalCells = 0;
    maxPairCells = 0;
    for (int i = 0; i < numPairs; ++i) {
        uint64_t cells = 0;
        if (!checkedMul(static_cast<uint64_t>(pairs[i].rowLen), static_cast<uint64_t>(pairs[i].colLen), cells)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        uint64_t nextTotal = 0;
        if (!checkedAdd(totalCells, cells, nextTotal)) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        totalCells = nextTotal;
        maxPairCells = std::max(maxPairCells, cells);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus fillStreamStatsPlan(
    FwbwGpuStreamStats& stats,
    const FwbwGpuStreamConfig& config,
    int numPairs,
    uint64_t totalCells,
    uint64_t requiredScoreCells,
    uint64_t requiredProbCells
) {
    stats.streamCount = config.streamCount;
    stats.pairCount = numPairs;
    stats.copyPosterior = config.copyPosterior != 0 ? 1 : 0;
    stats.cellCount = totalCells;
    uint64_t scoreBytes = 0;
    uint64_t posteriorBytes = 0;
    uint64_t resultBytes = 0;
    uint64_t pairBytes = 0;
    if (!checkedMul(requiredScoreCells, static_cast<uint64_t>(sizeof(float)), scoreBytes) ||
        !checkedMul(config.copyPosterior != 0 ? requiredProbCells : 0ULL, static_cast<uint64_t>(sizeof(float)), posteriorBytes) ||
        !checkedMul(static_cast<uint64_t>(numPairs), static_cast<uint64_t>(sizeof(FwbwGpuResult)), resultBytes) ||
        !checkedMul(static_cast<uint64_t>(numPairs), static_cast<uint64_t>(sizeof(FwbwGpuPair)), pairBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t pinnedBytes = 0;
    if (!checkedAdd(scoreBytes, posteriorBytes, pinnedBytes) ||
        !checkedAdd(pinnedBytes, resultBytes, pinnedBytes) ||
        !checkedAdd(pinnedBytes, pairBytes, pinnedBytes)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    stats.scoreBytes = scoreBytes;
    stats.posteriorBytes = posteriorBytes;
    stats.resultBytes = resultBytes;
    stats.pinnedHostBytes = pinnedBytes;
    if (config.maxPinnedHostBytes != 0 && pinnedBytes > config.maxPinnedHostBytes) {
        return FwbwGpuStatus::OutOfMemory;
    }
    return FwbwGpuStatus::Ok;
}

void clearFwbwResult(FwbwGpuResult& result, FwbwGpuStatus status) {
    result.pairId = 0;
    result.status = static_cast<int32_t>(status);
    result.maxP = 0.0f;
    result.maxZm = 0.0f;
    result.sumExp = 0.0f;
}

void clearMacResult(FwbwGpuMacResult& result, FwbwGpuStatus status) {
    result.status = static_cast<int32_t>(status);
    result.posteriorMax = 0.0f;
    result.score = -std::numeric_limits<float>::max();
    result.qStart = 0;
    result.qEnd = -1;
    result.tStart = 0;
    result.tEnd = -1;
}

void clearMacTracebackOutput(FwbwGpuMacTracebackOutput& output, FwbwGpuStatus status) {
    clearMacResult(output.result, status);
    output.cigarLen = 0;
    output.cigarWritten = 0;
    output.cigarOverflow = 0;
    if (output.cigar != nullptr && output.cigarCapacity > 0) {
        output.cigar[0] = '\0';
    }
}

void clearMacDenseTraceOutput(FwbwGpuMacDenseTraceOutput& output, FwbwGpuStatus status) {
    clearMacResult(output.result, status);
    output.denseTraceBytesWritten = 0;
    output.denseTraceOverflow = 0;
}

void clearMacTrace2BitKernelStats(
    FwbwGpuMacTrace2BitKernelStats& stats,
    uint64_t cellCount,
    FwbwGpuStatus packStatus,
    FwbwGpuStatus unpackStatus
) {
    const uint64_t packedBytes = macTrace2BitByteCount(cellCount);
    stats.cellCount = cellCount;
    stats.denseBytes = cellCount;
    stats.packedBytes = packedBytes;
    stats.savedBytes = cellCount > packedBytes ? cellCount - packedBytes : 0ULL;
    stats.savedRatio = cellCount == 0 ? 0.0 : static_cast<double>(stats.savedBytes) / static_cast<double>(cellCount);
    stats.bitsPerCell = FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL;
    stats.cellsPerByte = FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE;
    stats.defaultDenseTrace = 1;
    stats.debugTrace = 1;
    stats.packKernel = 0;
    stats.unpackKernel = 0;
    stats.packStatus = static_cast<int32_t>(packStatus);
    stats.unpackStatus = static_cast<int32_t>(unpackStatus);
    stats.mismatchCount = 0;
    stats.firstMismatchIndex = FWBW_GPU_UNKNOWN_CELL_COUNT;
    stats.invalidCodeCount = 0;
    stats.firstInvalidCodeIndex = FWBW_GPU_UNKNOWN_CELL_COUNT;
    stats.nonZeroPaddingBitCount = 0;
    stats.packThreadsPerBlock = 0;
    stats.packBlockCount = 0;
    stats.unpackThreadsPerBlock = 0;
    stats.unpackBlockCount = 0;
}

bool isSupportedMacMode(int32_t mode) {
    return mode == FWBW_GPU_MAC_MODE_LOCAL ||
           mode == FWBW_GPU_MAC_MODE_SEMIGLOBAL ||
           mode == FWBW_GPU_MAC_MODE_GLOBAL;
}

FwbwGpuStatus validateMacInput(const FwbwGpuMacInput& input, uint64_t* posteriorExtent, uint64_t* traceCells) {
    if (posteriorExtent != nullptr) {
        *posteriorExtent = 0;
    }
    if (traceCells != nullptr) {
        *traceCells = 0;
    }
    if (input.posterior == nullptr || input.rows <= 0 || input.cols <= 0 ||
        (input.stride != 0 && input.stride < static_cast<uint64_t>(input.cols)) ||
        !std::isfinite(input.mact)) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (!isSupportedMacMode(input.mode)) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (input.rows > FWBW_GPU_MAC_PROTOTYPE_MAX_ROWS ||
        input.cols > FWBW_GPU_MAC_PROTOTYPE_MAX_COLS) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    uint64_t denseCells = 0;
    if (!checkedMul(static_cast<uint64_t>(input.rows), static_cast<uint64_t>(input.cols), denseCells) ||
        denseCells > FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    const uint64_t stride = input.stride == 0 ? static_cast<uint64_t>(input.cols) : input.stride;
    if (stride > FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    uint64_t rowOffset = 0;
    uint64_t extent = 0;
    if (!checkedMul(static_cast<uint64_t>(input.rows - 1), stride, rowOffset) ||
        !checkedAdd(rowOffset, static_cast<uint64_t>(input.cols), extent) ||
        extent > FWBW_GPU_MAC_PROTOTYPE_MAX_CELLS) {
        return FwbwGpuStatus::TooLargeForGpu;
    }

    uint64_t traceRows = 0;
    uint64_t traceCols = 0;
    uint64_t traceCount = 0;
    if (!checkedAdd(static_cast<uint64_t>(input.rows), 1ULL, traceRows) ||
        !checkedAdd(static_cast<uint64_t>(input.cols), 1ULL, traceCols) ||
        !checkedMul(traceRows, traceCols, traceCount)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (posteriorExtent != nullptr) {
        *posteriorExtent = extent;
    }
    if (traceCells != nullptr) {
        *traceCells = traceCount;
    }
    return FwbwGpuStatus::Ok;
}

#ifdef HAVE_CUDA
FwbwGpuStatus renderMacCigarFromTrace(
    const FwbwGpuMacInput& input,
    const std::vector<uint8_t>& trace,
    FwbwGpuMacTracebackOutput& output
) {
    const uint64_t traceStride = static_cast<uint64_t>(input.cols) + 1ULL;
    if (trace.size() != (static_cast<size_t>(input.rows) + 1ULL) * (static_cast<size_t>(input.cols) + 1ULL)) {
        return FwbwGpuStatus::InternalError;
    }
    if (output.cigar == nullptr && output.cigarCapacity > 0) {
        return FwbwGpuStatus::InvalidInput;
    }

    int32_t maxI = output.result.tEnd + 1;
    int32_t maxJ = output.result.qEnd + 1;
    if (maxI < 0 || maxI > input.rows || maxJ < 0 || maxJ > input.cols) {
        return FwbwGpuStatus::InternalError;
    }

    std::vector<char> reversed;
    reversed.reserve(static_cast<size_t>(input.rows) + static_cast<size_t>(input.cols));
    int32_t qStart = maxJ;
    int32_t tStart = maxI;
    bool exitLoop = false;
    while (maxI > 0 && maxJ > 0 && !exitLoop) {
        const uint8_t state = trace[static_cast<size_t>(maxI) * static_cast<size_t>(traceStride) + static_cast<size_t>(maxJ)];
        switch (state) {
            case FWBW_GPU_MAC_M:
                --maxI;
                --maxJ;
                qStart = maxJ;
                tStart = maxI;
                reversed.push_back('M');
                break;
            case FWBW_GPU_MAC_I:
                --maxJ;
                reversed.push_back('I');
                break;
            case FWBW_GPU_MAC_D:
                --maxI;
                reversed.push_back('D');
                break;
            case FWBW_GPU_MAC_STOP:
                exitLoop = true;
                break;
            default:
                return FwbwGpuStatus::InternalError;
        }
    }
    while (!reversed.empty() && reversed.back() != 'M') {
        reversed.pop_back();
    }

    output.result.qStart = qStart;
    output.result.tStart = tStart;
    output.cigarLen = static_cast<uint32_t>(reversed.size());
    output.cigarWritten = 0;
    output.cigarOverflow = 0;
    if (output.cigarCapacity == 0 || output.cigar == nullptr) {
        output.cigarOverflow = output.cigarLen > 0 ? 1 : 0;
        return FwbwGpuStatus::Ok;
    }

    const uint32_t writable = output.cigarCapacity - 1;
    output.cigarWritten = std::min(output.cigarLen, writable);
    output.cigarOverflow = output.cigarWritten < output.cigarLen ? 1 : 0;
    for (uint32_t k = 0; k < output.cigarWritten; ++k) {
        output.cigar[k] = reversed[static_cast<size_t>(output.cigarLen - 1U - k)];
    }
    output.cigar[output.cigarWritten] = '\0';
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus mapCudaError(cudaError_t err) {
    if (err == cudaSuccess) {
        return FwbwGpuStatus::Ok;
    }
    if (err == cudaErrorMemoryAllocation) {
        return FwbwGpuStatus::OutOfMemory;
    }
    return FwbwGpuStatus::KernelLaunchFailed;
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() : ptr(nullptr), count(0) {}

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    FwbwGpuStatus allocate(uint64_t newCount) {
        reset();
        if (newCount == 0) {
            return FwbwGpuStatus::Ok;
        }
        if (newCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(T))) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        count = static_cast<size_t>(newCount);
        const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
        if (err != cudaSuccess) {
            count = 0;
            return mapCudaError(err);
        }
        return FwbwGpuStatus::Ok;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return count; }

private:
    T* ptr;
    size_t count;
};

template <typename T>
FwbwGpuStatus ensureDeviceBufferCapacity(DeviceBuffer<T>& buffer, uint64_t minCount) {
    if (minCount == 0 || buffer.size() >= minCount) {
        return FwbwGpuStatus::Ok;
    }
    return buffer.allocate(minCount);
}

template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() : ptr(nullptr), count(0) {}

    ~PinnedHostBuffer() {
        reset();
    }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    FwbwGpuStatus allocate(uint64_t newCount) {
        reset();
        if (newCount == 0) {
            return FwbwGpuStatus::Ok;
        }
        if (newCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(T))) {
            return FwbwGpuStatus::TooLargeForGpu;
        }
        count = static_cast<size_t>(newCount);
        const cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&ptr), count * sizeof(T), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            ptr = nullptr;
            count = 0;
            return mapCudaError(err);
        }
        return FwbwGpuStatus::Ok;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return count; }

private:
    T* ptr;
    size_t count;
};

FwbwGpuStatus aggregateResultStatus(const FwbwGpuResult* results, int numPairs) {
    for (int i = 0; i < numPairs; ++i) {
        const FwbwGpuStatus status = static_cast<FwbwGpuStatus>(results[i].status);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
    }
    return FwbwGpuStatus::Ok;
}

#ifdef HAVE_CUDA
double percentileMs(std::vector<double> samples, double percentile) {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const double clamped = std::max(0.0, std::min(100.0, percentile));
    const double pos = (clamped / 100.0) * static_cast<double>(samples.size() - 1U);
    const size_t lower = static_cast<size_t>(std::floor(pos));
    const size_t upper = static_cast<size_t>(std::ceil(pos));
    if (lower == upper) {
        return samples[lower];
    }
    const double fraction = pos - static_cast<double>(lower);
    return samples[lower] * (1.0 - fraction) + samples[upper] * fraction;
}

FwbwGpuStatus enqueueFwbwGpuGraphPrototypeSequence(
    const FwbwGpuParams& params,
    const FwbwGpuPair* hPairs,
    const float* hScores,
    float* hProbs,
    FwbwGpuResult* hResults,
    int numPairs,
    uint64_t requiredScoreCells,
    uint64_t requiredProbCells,
    int copyPosterior,
    FwbwGpuPair* dPairs,
    float* dScores,
    float* dProbs,
    FwbwGpuResult* dResults,
    cudaStream_t stream
) {
    cudaError_t err = cudaMemcpyAsync(
        dPairs,
        hPairs,
        static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair),
        cudaMemcpyHostToDevice,
        stream
    );
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            dScores,
            hScores,
            static_cast<size_t>(requiredScoreCells) * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        );
    }
    if (err == cudaSuccess) {
        err = cudaMemsetAsync(dProbs, 0, static_cast<size_t>(requiredProbCells) * sizeof(float), stream);
    }
    if (err != cudaSuccess) {
        return mapCudaError(err);
    }

    FwbwGpuStatus status = launchFwbwGpuBaselineKernelOnStream(
        params,
        dPairs,
        numPairs,
        dScores,
        dProbs,
        dResults,
        stream
    );
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }

    if (copyPosterior != 0) {
        err = cudaMemcpyAsync(
            hProbs,
            dProbs,
            static_cast<size_t>(requiredProbCells) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            hResults,
            dResults,
            static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult),
            cudaMemcpyDeviceToHost,
            stream
        );
    }
    return mapCudaError(err);
}

FwbwGpuStatus measureFwbwGpuGraphPrototypeNormalLaunches(
    const FwbwGpuParams& params,
    const FwbwGpuPair* hPairs,
    const float* hScores,
    float* hProbs,
    FwbwGpuResult* hResults,
    int numPairs,
    uint64_t requiredScoreCells,
    uint64_t requiredProbCells,
    const FwbwGpuGraphConfig& config,
    FwbwGpuPair* dPairs,
    float* dScores,
    float* dProbs,
    FwbwGpuResult* dResults,
    cudaStream_t stream,
    FwbwGpuGraphStats& stats
) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(config.repeatCount));
    cudaEvent_t start = 0;
    cudaEvent_t stop = 0;
    cudaError_t err = cudaEventCreate(&start);
    if (err == cudaSuccess) {
        err = cudaEventCreate(&stop);
    }
    if (err != cudaSuccess) {
        if (start != 0) { cudaEventDestroy(start); }
        return mapCudaError(err);
    }

    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    for (int i = 0; i < config.repeatCount && status == FwbwGpuStatus::Ok; ++i) {
        err = cudaEventRecord(start, stream);
        if (err == cudaSuccess) {
            status = enqueueFwbwGpuGraphPrototypeSequence(
                params,
                hPairs,
                hScores,
                hProbs,
                hResults,
                numPairs,
                requiredScoreCells,
                requiredProbCells,
                config.copyPosterior,
                dPairs,
                dScores,
                dProbs,
                dResults,
                stream
            );
        } else {
            status = mapCudaError(err);
        }
        if (status == FwbwGpuStatus::Ok) {
            err = cudaEventRecord(stop, stream);
            if (err == cudaSuccess) {
                err = cudaStreamSynchronize(stream);
            }
            if (err != cudaSuccess) {
                status = mapCudaError(err);
            } else {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, start, stop) == cudaSuccess) {
                    samples.push_back(static_cast<double>(ms));
                }
            }
        }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (status == FwbwGpuStatus::Ok) {
        stats.normalMeasured = 1;
        stats.normalMedianMs = percentileMs(samples, 50.0);
        stats.normalP95Ms = percentileMs(samples, 95.0);
    }
    return status;
}

FwbwGpuStatus launchFwbwGpuGraphExecTimed(
    cudaGraphExec_t graphExec,
    cudaStream_t stream,
    double& outputMs
) {
    outputMs = 0.0;
    cudaEvent_t start = 0;
    cudaEvent_t stop = 0;
    cudaError_t err = cudaEventCreate(&start);
    if (err == cudaSuccess) {
        err = cudaEventCreate(&stop);
    }
    if (err != cudaSuccess) {
        if (start != 0) { cudaEventDestroy(start); }
        return mapCudaError(err);
    }

    err = cudaEventRecord(start, stream);
    if (err == cudaSuccess) {
        err = cudaGraphLaunch(graphExec, stream);
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(stop, stream);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
    }
    if (err == cudaSuccess) {
        float ms = 0.0f;
        err = cudaEventElapsedTime(&ms, start, stop);
        if (err == cudaSuccess) {
            outputMs = static_cast<double>(ms);
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return mapCudaError(err);
}

FwbwGpuStatus updateFwbwGpuGraphExecFixedShape(
    cudaGraphExec_t graphExec,
    cudaGraph_t updatedGraph,
    FwbwGpuGraphStats& stats
) {
    stats.updateAttempted = 1;
    const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    cudaGraphExecUpdateResultInfo updateInfo;
    std::memset(&updateInfo, 0, sizeof(updateInfo));
    cudaError_t err = cudaGraphExecUpdate(graphExec, updatedGraph, &updateInfo);
    const bool success = err == cudaSuccess && updateInfo.result == cudaGraphExecUpdateSuccess;
#else
    cudaGraphNode_t errorNode = nullptr;
    cudaGraphExecUpdateResult updateResult = cudaGraphExecUpdateError;
    cudaError_t err = cudaGraphExecUpdate(graphExec, updatedGraph, &errorNode, &updateResult);
    const bool success = err == cudaSuccess && updateResult == cudaGraphExecUpdateSuccess;
#endif
    const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    stats.updateMs = std::chrono::duration<double, std::milli>(end - begin).count();
    stats.updateSucceeded = success ? 1 : 0;
    return success ? FwbwGpuStatus::Ok : (err == cudaSuccess ? FwbwGpuStatus::UnsupportedMode : mapCudaError(err));
}
#endif

FwbwGpuStatus runMacPrototypeOnCuda(
    const FwbwGpuMacInput& input,
    uint64_t posteriorExtent,
    uint64_t traceCells,
    FwbwGpuMacResult& outputResult,
    std::vector<uint8_t>* outputTrace
) {
    if (!isFwbwGpuAvailable()) {
        clearMacResult(outputResult, FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }

    DeviceBuffer<float> dPosterior;
    DeviceBuffer<float> dPrev;
    DeviceBuffer<float> dCurr;
    DeviceBuffer<uint8_t> dTrace;
    DeviceBuffer<FwbwGpuMacResult> dResult;

    FwbwGpuStatus status = dPosterior.allocate(posteriorExtent);
    if (status == FwbwGpuStatus::Ok) { status = dPrev.allocate(static_cast<uint64_t>(input.cols) + 1ULL); }
    if (status == FwbwGpuStatus::Ok) { status = dCurr.allocate(static_cast<uint64_t>(input.cols) + 1ULL); }
    if (status == FwbwGpuStatus::Ok) { status = dTrace.allocate(traceCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResult.allocate(1); }
    if (status != FwbwGpuStatus::Ok) {
        clearMacResult(outputResult, status);
        return status;
    }

    cudaError_t err = cudaMemcpy(
        dPosterior.data(),
        input.posterior,
        static_cast<size_t>(posteriorExtent) * sizeof(float),
        cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearMacResult(outputResult, status);
        return status;
    }

    status = launchFwbwGpuMacPrototypeKernel(input, dPosterior.data(), dPrev.data(), dCurr.data(), dTrace.data(), dResult.data());
    if (status != FwbwGpuStatus::Ok) {
        clearMacResult(outputResult, status);
        return status;
    }

    err = cudaMemcpy(&outputResult, dResult.data(), sizeof(FwbwGpuMacResult), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearMacResult(outputResult, status);
        return status;
    }

    status = static_cast<FwbwGpuStatus>(outputResult.status);
    if (status != FwbwGpuStatus::Ok || outputTrace == nullptr) {
        return status;
    }

    outputTrace->assign(static_cast<size_t>(traceCells), 0);
    err = cudaMemcpy(outputTrace->data(), dTrace.data(), static_cast<size_t>(traceCells) * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearMacResult(outputResult, status);
        return status;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus copySelectedStructureRangeFromDevice(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t& outputOffset,
    uint32_t& outputLength
) {
    outputOffset = 0;
    outputLength = 0;
    if (structureIndex >= db.structureCount) {
        return FwbwGpuStatus::InvalidInput;
    }
    cudaError_t err = cudaMemcpy(
        &outputOffset,
        db.offsets + structureIndex,
        sizeof(uint32_t),
        cudaMemcpyDeviceToHost
    );
    if (err == cudaSuccess) {
        err = cudaMemcpy(
            &outputLength,
            db.lengths + structureIndex,
            sizeof(uint32_t),
            cudaMemcpyDeviceToHost
        );
    }
    if (err != cudaSuccess) {
        return mapCudaError(err);
    }
    if (outputLength == 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t end = 0;
    if (!checkedAdd(static_cast<uint64_t>(outputOffset), static_cast<uint64_t>(outputLength), end) ||
        end > db.totalResidues) {
        return FwbwGpuStatus::InvalidInput;
    }
    return FwbwGpuStatus::Ok;
}
#endif

void clearCandidateBatchInput(FwbwGpuCandidateBatchInput& input, FwbwGpuStatus status) {
    std::memset(&input, 0, sizeof(input));
    input.candidateId = -1;
    input.originalIndex = -1;
    input.bucket = static_cast<int32_t>(FwbwGpuBucket::Huge);
    input.totalCells = FWBW_GPU_UNKNOWN_CELL_COUNT;
    input.status = static_cast<int32_t>(status);
}

void clearCandidateBatchAssignment(FwbwGpuCandidateBatchAssignment& assignment, FwbwGpuStatus status) {
    std::memset(&assignment, 0, sizeof(assignment));
    assignment.candidateId = -1;
    assignment.originalIndex = -1;
    assignment.inputIndex = -1;
    assignment.batchIndex = -1;
    assignment.batchCandidateIndex = -1;
    assignment.resultGatherIndex = -1;
    assignment.bucket = static_cast<int32_t>(FwbwGpuBucket::Huge);
    assignment.status = static_cast<int32_t>(status);
    assignment.fallbackReason = static_cast<int32_t>(status);
    assignment.totalCells = FWBW_GPU_UNKNOWN_CELL_COUNT;
}

void clearCandidateBatchInfo(FwbwGpuCandidateBatchInfo& batch, int32_t batchIndex) {
    std::memset(&batch, 0, sizeof(batch));
    batch.batchIndex = batchIndex;
    batch.dominantBucket = static_cast<int32_t>(FwbwGpuBucket::Huge);
    batch.firstOriginalIndex = -1;
    batch.lastOriginalIndex = -1;
    batch.minCandidateCells = FWBW_GPU_UNKNOWN_CELL_COUNT;
}

void clearCandidateBatchPlan(FwbwGpuCandidateBatchPlan& plan, FwbwGpuStatus status) {
    std::memset(&plan, 0, sizeof(plan));
    plan.status = static_cast<int32_t>(status);
    plan.deterministic = 1;
    plan.mergeOrderPreserved = 1;
    plan.defaultUnchanged = 1;
    plan.productionDispatchUnchanged = 1;
    plan.minBatchCells = FWBW_GPU_UNKNOWN_CELL_COUNT;
    copyFixedString(
        plan.notes,
        FWBW_GPU_CANDIDATE_BATCH_NOTE_CAPACITY,
        "PR4-B candidate_batching_planner_only; default_cpu_path_and_production_dispatch_unchanged"
    );
}

FwbwGpuCandidateBatchingConfig normalizeCandidateBatchingConfig(const FwbwGpuCandidateBatchingConfig& input) {
    FwbwGpuCandidateBatchingConfig config = input;
    if (config.maxCellsPerPair == 0) {
        config.maxCellsPerPair = FWBW_GPU_DEFAULT_MAX_CELLS_PER_PAIR;
    }
    if (config.maxCellsPerBatch == 0) {
        config.maxCellsPerBatch = FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH;
    }
    if (config.maxCellsPerBatch < config.maxCellsPerPair) {
        config.maxCellsPerBatch = FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH;
    }
    if (config.maxRowsPerPair <= 0) {
        config.maxRowsPerPair = FWBW_GPU_MAX_ROWS_V0;
    }
    if (config.maxColsPerPair <= 0) {
        config.maxColsPerPair = FWBW_GPU_MAX_COLS_V0;
    }
    if (config.minPairsForGpu <= 0) {
        config.minPairsForGpu = 2;
    }
    config.allowTinySingletonGpu = config.allowTinySingletonGpu != 0 ? 1 : 0;
    config.preserveOriginalOrder = config.preserveOriginalOrder != 0 ? 1 : 0;
    return config;
}

bool isCandidateBatchInputGpuEligible(
    const FwbwGpuCandidateBatchInput& input,
    const FwbwGpuCandidateBatchingConfig& config,
    FwbwGpuStatus& status
) {
    status = static_cast<FwbwGpuStatus>(input.status);
    if (status != FwbwGpuStatus::Ok) {
        return false;
    }
    if (input.rowLen <= 0 || input.colLen <= 0 || input.originalIndex < 0) {
        status = FwbwGpuStatus::InvalidInput;
        return false;
    }
    uint64_t cells = input.totalCells;
    if (cells == 0 || cells == FWBW_GPU_UNKNOWN_CELL_COUNT) {
        if (!checkedMul(static_cast<uint64_t>(input.rowLen), static_cast<uint64_t>(input.colLen), cells)) {
            status = FwbwGpuStatus::TooLargeForGpu;
            return false;
        }
    }
    const FwbwGpuBucket bucket = classifyFwbwGpuBucket(cells);
    if (input.rowLen > config.maxRowsPerPair ||
        input.colLen > config.maxColsPerPair ||
        cells > config.maxCellsPerPair ||
        cells > config.maxCellsPerBatch ||
        bucket == FwbwGpuBucket::Huge) {
        status = FwbwGpuStatus::TooLargeForGpu;
        return false;
    }
    status = FwbwGpuStatus::Ok;
    return true;
}

} // namespace

const char* fwbwGpuStatusMessage(FwbwGpuStatus status) {
    switch (status) {
        case FwbwGpuStatus::Ok: return "ok";
        case FwbwGpuStatus::CudaUnavailable: return "cuda unavailable";
        case FwbwGpuStatus::UnsupportedMode: return "unsupported FwBw GPU mode";
        case FwbwGpuStatus::InvalidInput: return "invalid FwBw GPU input";
        case FwbwGpuStatus::TooLargeForGpu: return "FwBw pair too large for configured GPU batch";
        case FwbwGpuStatus::OutOfMemory: return "CUDA out of memory";
        case FwbwGpuStatus::NumericError: return "numeric error in FwBw GPU baseline";
        case FwbwGpuStatus::KernelLaunchFailed: return "CUDA kernel or copy failed";
        case FwbwGpuStatus::InternalError: return "internal FwBw GPU error";
        case FwbwGpuStatus::BufferTooSmall: return "caller output buffer too small";
    }
    return "unknown FwBw GPU status";
}

FwbwGpuHalfStorageConfig defaultFwbwGpuHalfStorageConfig() {
    FwbwGpuHalfStorageConfig config;
    config.enableScoreHalfStorage = 0;
    config.enablePosteriorHalfStorage = 0;
    config.enableInt16ScoreLutExperiment = 0;
    config.defaultFp32 = 1;
    return config;
}

FwbwGpuHalfStorageErrorBudget defaultFwbwGpuHalfStorageErrorBudget() {
    FwbwGpuHalfStorageErrorBudget budget;
    budget.scoreMaxAbsErr = 5.0e-3;
    budget.scoreMeanAbsErr = 1.0e-3;
    budget.scoreRmsErr = 1.5e-3;
    budget.posteriorMaxAbsErr = 5.0e-4;
    budget.posteriorMeanAbsErr = 1.0e-4;
    budget.posteriorRmsErr = 1.5e-4;
    budget.probMaxAbsDiff = 2.5e-3;
    budget.probMaxRelDiff = 2.0e-2;
    budget.maxPDelta = 2.5e-3;
    budget.macScoreDelta = 2.5e-3;
    budget.requireCigarSame = 1;
    return budget;
}

uint16_t fwbwGpuFloatToHalfBits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t abs = bits & 0x7fffffffU;

    if (abs >= 0x7f800000U) {
        if (abs == 0x7f800000U) {
            return static_cast<uint16_t>(sign | 0x7c00U);
        }
        const uint32_t payload = (abs >> 13) & 0x03ffU;
        return static_cast<uint16_t>(sign | 0x7c00U | (payload == 0 ? 1U : payload));
    }
    if (abs > 0x477fefffU) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }

    const int exp = static_cast<int>((abs >> 23) & 0xffU) - 127 + 15;
    uint32_t mantissa = abs & 0x007fffffU;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x00800000U;
        const int shift = 1 - exp;
        uint32_t halfMantissa = mantissa >> (shift + 13);
        const uint32_t roundMask = (1U << (shift + 13)) - 1U;
        const uint32_t halfway = 1U << (shift + 12);
        const uint32_t remainder = mantissa & roundMask;
        if (remainder > halfway || (remainder == halfway && (halfMantissa & 1U) != 0U)) {
            ++halfMantissa;
        }
        return static_cast<uint16_t>(sign | halfMantissa);
    }

    uint32_t roundedMantissa = mantissa + 0x00001000U;
    int roundedExp = exp;
    if ((roundedMantissa & 0x00800000U) != 0U) {
        roundedMantissa = 0;
        ++roundedExp;
    }
    if (roundedExp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(roundedExp) << 10) | (roundedMantissa >> 13));
}

float fwbwGpuHalfBitsToFloat(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
    uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1fU;
    uint32_t mantissa = static_cast<uint32_t>(bits & 0x03ffU);
    uint32_t out = 0;

    if (exp == 0) {
        if (mantissa == 0) {
            out = sign;
        } else {
            exp = 127U - 15U + 1U;
            while ((mantissa & 0x0400U) == 0U) {
                mantissa <<= 1;
                --exp;
            }
            mantissa &= 0x03ffU;
            out = sign | (exp << 23) | (mantissa << 13);
        }
    } else if (exp == 0x1fU) {
        out = sign | 0x7f800000U | (mantissa << 13);
        if (mantissa != 0U && (out & 0x007fffffU) == 0U) {
            out |= 1U;
        }
    } else {
        out = sign | ((exp + (127U - 15U)) << 23) | (mantissa << 13);
    }

    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

FwbwGpuStatus planFwbwGpuHalfStorage(
    int32_t rows,
    int32_t cols,
    const FwbwGpuHalfStorageConfig& config,
    FwbwGpuHalfStorageStats* outputStats
) {
    if (outputStats == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuHalfStorageStats& stats = *outputStats;
    clearHalfStorageStats(stats);
    stats.rows = rows;
    stats.cols = cols;
    stats.defaultFp32 = config.defaultFp32;
    if (rows <= 0 || cols <= 0 ||
        (config.enableScoreHalfStorage != 0 && config.enableScoreHalfStorage != 1) ||
        (config.enablePosteriorHalfStorage != 0 && config.enablePosteriorHalfStorage != 1) ||
        (config.enableInt16ScoreLutExperiment != 0 && config.enableInt16ScoreLutExperiment != 1) ||
        (config.defaultFp32 != 0 && config.defaultFp32 != 1)) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }
    if (config.defaultFp32 == 0) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (config.enableInt16ScoreLutExperiment != 0) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
        return FwbwGpuStatus::UnsupportedMode;
    }

    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells) ||
        !checkedBytesForCells(fullCells, sizeof(float), stats.scoreFp32Bytes) ||
        !checkedBytesForCells(fullCells, sizeof(uint16_t), stats.scoreHalfBytes) ||
        !checkedBytesForCells(fullCells, sizeof(float), stats.posteriorFp32Bytes) ||
        !checkedBytesForCells(fullCells, sizeof(uint16_t), stats.posteriorHalfBytes)) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    stats.fullCells = fullCells;

    uint64_t fp32SelectedBytes = 0;
    uint64_t halfSelectedBytes = 0;
    if (config.enableScoreHalfStorage != 0) {
        if (!checkedAdd(fp32SelectedBytes, stats.scoreFp32Bytes, fp32SelectedBytes) ||
            !checkedAdd(halfSelectedBytes, stats.scoreHalfBytes, halfSelectedBytes)) {
            stats.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    if (config.enablePosteriorHalfStorage != 0) {
        if (!checkedAdd(fp32SelectedBytes, stats.posteriorFp32Bytes, fp32SelectedBytes) ||
            !checkedAdd(halfSelectedBytes, stats.posteriorHalfBytes, halfSelectedBytes)) {
            stats.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
            return FwbwGpuStatus::TooLargeForGpu;
        }
    }
    if (fp32SelectedBytes > halfSelectedBytes) {
        stats.savedBytes = fp32SelectedBytes - halfSelectedBytes;
        stats.savedRatio = static_cast<double>(stats.savedBytes) / static_cast<double>(fp32SelectedBytes);
    }
    stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus quantizeFwbwGpuFloatToHalfStorage(
    const float* inputRowMajor,
    uint64_t cellCount,
    uint16_t* outputHalfBits,
    uint64_t outputHalfCapacity
) {
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (inputRowMajor == nullptr || outputHalfBits == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (outputHalfCapacity < cellCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }
    for (uint64_t i = 0; i < cellCount; ++i) {
        const float value = inputRowMajor[i];
        if (!std::isfinite(value)) {
            return FwbwGpuStatus::NumericError;
        }
        outputHalfBits[i] = fwbwGpuFloatToHalfBits(value);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus dequantizeFwbwGpuHalfStorageToFloat(
    const uint16_t* inputHalfBits,
    uint64_t cellCount,
    float* outputRowMajor,
    uint64_t outputFloatCapacity
) {
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (inputHalfBits == nullptr || outputRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (outputFloatCapacity < cellCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }
    for (uint64_t i = 0; i < cellCount; ++i) {
        const float value = fwbwGpuHalfBitsToFloat(inputHalfBits[i]);
        if (!std::isfinite(value)) {
            return FwbwGpuStatus::NumericError;
        }
        outputRowMajor[i] = value;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus measureFwbwGpuHalfStorageErrorCpu(
    const float* referenceRowMajor,
    const float* dequantizedRowMajor,
    uint64_t cellCount,
    double* outputMaxAbsErr,
    double* outputMeanAbsErr,
    double* outputRmsErr
) {
    if (outputMaxAbsErr == nullptr || outputMeanAbsErr == nullptr || outputRmsErr == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputMaxAbsErr = 0.0;
    *outputMeanAbsErr = 0.0;
    *outputRmsErr = 0.0;
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (referenceRowMajor == nullptr || dequantizedRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    double sumAbs = 0.0;
    double sumSq = 0.0;
    double maxAbs = 0.0;
    for (uint64_t i = 0; i < cellCount; ++i) {
        const float ref = referenceRowMajor[i];
        const float got = dequantizedRowMajor[i];
        if (!std::isfinite(ref) || !std::isfinite(got)) {
            return FwbwGpuStatus::NumericError;
        }
        const double absErr = std::abs(static_cast<double>(ref) - static_cast<double>(got));
        maxAbs = std::max(maxAbs, absErr);
        sumAbs += absErr;
        sumSq += absErr * absErr;
    }
    *outputMaxAbsErr = maxAbs;
    *outputMeanAbsErr = sumAbs / static_cast<double>(cellCount);
    *outputRmsErr = std::sqrt(sumSq / static_cast<double>(cellCount));
    return FwbwGpuStatus::Ok;
}

int32_t isFwbwGpuHalfStorageWithinBudget(
    const FwbwGpuHalfStorageStats& stats,
    const FwbwGpuHalfStorageErrorBudget& budget
) {
    if (stats.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
        return 0;
    }
    if (stats.scoreMaxAbsErr > budget.scoreMaxAbsErr ||
        stats.scoreMeanAbsErr > budget.scoreMeanAbsErr ||
        stats.scoreRmsErr > budget.scoreRmsErr ||
        stats.posteriorMaxAbsErr > budget.posteriorMaxAbsErr ||
        stats.posteriorMeanAbsErr > budget.posteriorMeanAbsErr ||
        stats.posteriorRmsErr > budget.posteriorRmsErr ||
        stats.probMaxAbsDiff > budget.probMaxAbsDiff ||
        stats.probMaxRelDiff > budget.probMaxRelDiff ||
        stats.maxPDelta > budget.maxPDelta ||
        stats.macScoreDelta > budget.macScoreDelta) {
        return 0;
    }
    if (budget.requireCigarSame != 0 && stats.cigarSame == 0) {
        return 0;
    }
    return 1;
}

FwbwGpuSparsePosteriorConfig defaultFwbwGpuSparsePosteriorConfig() {
    FwbwGpuSparsePosteriorConfig config;
    config.mode = static_cast<int32_t>(FwbwGpuSparsePosteriorMode::Threshold);
    config.threshold = 1.0e-4f;
    config.topK = 0;
    config.maxDensity = 0.65;
    config.maxNnz = 0;
    config.requireMemorySaving = 1;
    config.defaultDense = 1;
    return config;
}

FwbwGpuStatus buildFwbwGpuSparsePosteriorLayoutCpu(
    const float* posteriorRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t posteriorStride,
    const FwbwGpuSparsePosteriorConfig& config,
    FwbwGpuSparsePosteriorLayout* outputLayout,
    FwbwGpuSparsePosteriorStats* outputStats
) {
    if (outputStats == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearSparsePosteriorStats(*outputStats, rows, cols, config.mode, config.threshold, config.topK, config.defaultDense);
    if (outputLayout == nullptr) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidConfig);
        return FwbwGpuStatus::InvalidInput;
    }
    outputLayout->rows = rows;
    outputLayout->cols = cols;
    outputLayout->selectedMode = config.mode;
    outputLayout->threshold = config.threshold;
    outputLayout->topK = config.topK;
    outputLayout->nnz = 0;

    FwbwGpuStatus status = validateSparsePosteriorConfigInternal(rows, cols, config, *outputStats);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    const uint64_t stride = posteriorStride == 0 ? static_cast<uint64_t>(cols) : posteriorStride;
    uint64_t nnz = 0;
    status = countSparsePosteriorNnz(posteriorRowMajor, rows, cols, stride, config, nnz);
    if (status != FwbwGpuStatus::Ok) {
        const FwbwGpuSparsePosteriorFallbackReason reason =
            status == FwbwGpuStatus::TooLargeForGpu ? FwbwGpuSparsePosteriorFallbackReason::Overflow :
            FwbwGpuSparsePosteriorFallbackReason::InvalidConfig;
        setSparsePosteriorStatus(*outputStats, status, reason);
        return status;
    }
    status = fillSparsePosteriorByteStats(rows, cols, nnz, *outputStats);
    if (status != FwbwGpuStatus::Ok) {
        setSparsePosteriorStatus(*outputStats, status, FwbwGpuSparsePosteriorFallbackReason::Overflow);
        return status;
    }
    if (config.maxNnz != 0 && nnz > config.maxNnz) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::UnsupportedMode, FwbwGpuSparsePosteriorFallbackReason::TooManyNonZeros);
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (outputStats->density > config.maxDensity) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::UnsupportedMode, FwbwGpuSparsePosteriorFallbackReason::Diffuse);
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (config.requireMemorySaving != 0 && outputStats->sparseBytes >= outputStats->denseBytes) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::UnsupportedMode, FwbwGpuSparsePosteriorFallbackReason::NoMemorySaving);
        return FwbwGpuStatus::UnsupportedMode;
    }

    if (outputLayout->rowPtr == nullptr ||
        outputLayout->rowPtrCapacity < static_cast<uint64_t>(rows) + 1ULL ||
        (nnz != 0 && (outputLayout->colIdx == nullptr || outputLayout->values == nullptr)) ||
        outputLayout->colIdxCapacity < nnz ||
        outputLayout->valueCapacity < nnz) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::BufferTooSmall, FwbwGpuSparsePosteriorFallbackReason::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }

    status = fillSparsePosteriorLayout(posteriorRowMajor, rows, cols, stride, config, *outputLayout);
    if (status != FwbwGpuStatus::Ok) {
        setSparsePosteriorStatus(*outputStats, status, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
        return status;
    }
    FwbwGpuSparsePosteriorStats validationStats;
    const FwbwGpuStatus validationStatus = validateFwbwGpuSparsePosteriorLayout(*outputLayout, &validationStats);
    outputStats->validationStatus = static_cast<int32_t>(validationStatus);
    if (validationStatus != FwbwGpuStatus::Ok || outputLayout->nnz != nnz) {
        setSparsePosteriorStatus(*outputStats, FwbwGpuStatus::InternalError, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
        return FwbwGpuStatus::InternalError;
    }
    outputStats->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputStats->fallbackReason = static_cast<int32_t>(FwbwGpuSparsePosteriorFallbackReason::None);
    outputStats->diffuseFlag = 0;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateFwbwGpuSparsePosteriorLayout(
    const FwbwGpuSparsePosteriorLayout& layout,
    FwbwGpuSparsePosteriorStats* outputStats
) {
    FwbwGpuSparsePosteriorStats localStats;
    FwbwGpuSparsePosteriorStats& stats = outputStats != nullptr ? *outputStats : localStats;
    clearSparsePosteriorStats(stats, layout.rows, layout.cols, layout.selectedMode, layout.threshold, layout.topK, 1);
    if (layout.rows <= 0 || layout.cols <= 0 ||
        !isSupportedSparsePosteriorMode(layout.selectedMode) ||
        layout.rowPtr == nullptr ||
        layout.rowPtrCapacity < static_cast<uint64_t>(layout.rows) + 1ULL ||
        layout.colIdxCapacity < layout.nnz ||
        layout.valueCapacity < layout.nnz ||
        (layout.nnz != 0 && (layout.colIdx == nullptr || layout.values == nullptr))) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
        stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = fillSparsePosteriorByteStats(layout.rows, layout.cols, layout.nnz, stats);
    if (status != FwbwGpuStatus::Ok) {
        setSparsePosteriorStatus(stats, status, FwbwGpuSparsePosteriorFallbackReason::Overflow);
        stats.validationStatus = static_cast<int32_t>(status);
        return status;
    }
    if (layout.rowPtr[0] != 0 || layout.rowPtr[static_cast<uint64_t>(layout.rows)] != layout.nnz) {
        setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
        stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t prevEnd = 0;
    for (int32_t row = 0; row < layout.rows; ++row) {
        const uint64_t begin = layout.rowPtr[static_cast<uint64_t>(row)];
        const uint64_t end = layout.rowPtr[static_cast<uint64_t>(row) + 1ULL];
        if (begin != prevEnd || begin > end || end > layout.nnz) {
            setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
            stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            return FwbwGpuStatus::InvalidInput;
        }
        int32_t prevCol = -1;
        for (uint64_t index = begin; index < end; ++index) {
            const int32_t col = layout.colIdx[index];
            const float value = layout.values[index];
            if (col < 0 || col >= layout.cols || col <= prevCol ||
                !std::isfinite(value) || value < 0.0f) {
                setSparsePosteriorStatus(stats, FwbwGpuStatus::InvalidInput, FwbwGpuSparsePosteriorFallbackReason::InvalidLayout);
                stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
                return FwbwGpuStatus::InvalidInput;
            }
            prevCol = col;
        }
        prevEnd = end;
    }
    stats.validationStatus = static_cast<int32_t>(FwbwGpuStatus::Ok);
    stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus getFwbwGpuSparsePosteriorRow(
    const FwbwGpuSparsePosteriorLayout& layout,
    int32_t row,
    FwbwGpuSparsePosteriorRow* outputRow
) {
    if (outputRow == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputRow->row = row;
    outputRow->begin = 0;
    outputRow->end = 0;
    if (row < 0 || row >= layout.rows) {
        return FwbwGpuStatus::InvalidInput;
    }
    const FwbwGpuStatus status = validateFwbwGpuSparsePosteriorLayout(layout, nullptr);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    outputRow->begin = layout.rowPtr[static_cast<uint64_t>(row)];
    outputRow->end = layout.rowPtr[static_cast<uint64_t>(row) + 1ULL];
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus reconstructFwbwGpuSparsePosteriorToDenseCpu(
    const FwbwGpuSparsePosteriorLayout& layout,
    float* outputPosteriorRowMajor,
    uint64_t outputPosteriorCapacity
) {
    const FwbwGpuStatus validationStatus = validateFwbwGpuSparsePosteriorLayout(layout, nullptr);
    if (validationStatus != FwbwGpuStatus::Ok) {
        return validationStatus;
    }
    uint64_t denseCells = 0;
    if (!checkedMul(static_cast<uint64_t>(layout.rows), static_cast<uint64_t>(layout.cols), denseCells)) {
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (outputPosteriorRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (outputPosteriorCapacity < denseCells) {
        return FwbwGpuStatus::BufferTooSmall;
    }
    std::fill(outputPosteriorRowMajor, outputPosteriorRowMajor + denseCells, 0.0f);
    for (int32_t row = 0; row < layout.rows; ++row) {
        const uint64_t begin = layout.rowPtr[static_cast<uint64_t>(row)];
        const uint64_t end = layout.rowPtr[static_cast<uint64_t>(row) + 1ULL];
        for (uint64_t index = begin; index < end; ++index) {
            const int32_t col = layout.colIdx[index];
            outputPosteriorRowMajor[static_cast<uint64_t>(row) * static_cast<uint64_t>(layout.cols) + static_cast<uint64_t>(col)] =
                layout.values[index];
        }
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus getFwbwGpuMacTrace2BitInfo(
    uint64_t cellCount,
    FwbwGpuMacTrace2BitInfo* outputInfo
) {
    if (outputInfo == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputInfo->cellCount = cellCount;
    outputInfo->byteCount = macTrace2BitByteCount(cellCount);
    outputInfo->bitsPerCell = FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL;
    outputInfo->cellsPerByte = FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE;
    outputInfo->paddingCode = FWBW_GPU_MAC_TRACE_CODE_STOP;
    for (size_t i = 0; i < sizeof(outputInfo->reserved); ++i) {
        outputInfo->reserved[i] = 0;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus packFwbwGpuMacTrace2Bit(
    const uint8_t* denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* packedTrace,
    uint64_t packedCapacity,
    uint64_t* packedBytesWritten
) {
    const uint64_t requiredBytes = macTrace2BitByteCount(cellCount);
    if (packedBytesWritten != nullptr) {
        *packedBytesWritten = requiredBytes;
    }
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (denseTraceRowMajor == nullptr || packedTrace == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (packedCapacity < requiredBytes) {
        return FwbwGpuStatus::BufferTooSmall;
    }
    for (uint64_t i = 0; i < requiredBytes; ++i) {
        packedTrace[i] = 0;
    }
    for (uint64_t cell = 0; cell < cellCount; ++cell) {
        const uint8_t code = denseTraceRowMajor[cell];
        if (!isValidMacTraceCode(code)) {
            return FwbwGpuStatus::UnsupportedMode;
        }
        const uint64_t byteIndex = cell / FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE;
        const uint32_t bitShift = static_cast<uint32_t>((cell % FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) *
                                                        FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL);
        packedTrace[byteIndex] = static_cast<uint8_t>(packedTrace[byteIndex] | static_cast<uint8_t>(code << bitShift));
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus unpackFwbwGpuMacTrace2Bit(
    const uint8_t* packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* denseTraceRowMajor,
    uint64_t denseCapacity,
    uint64_t* denseBytesWritten
) {
    const uint64_t requiredBytes = macTrace2BitByteCount(cellCount);
    if (denseBytesWritten != nullptr) {
        *denseBytesWritten = cellCount;
    }
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (packedTrace == nullptr || denseTraceRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (packedByteCount < requiredBytes) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (denseCapacity < cellCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }

    const uint64_t remainder = cellCount % FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE;
    if (remainder != 0) {
        const uint32_t usedBits = static_cast<uint32_t>(remainder * FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL);
        const uint8_t paddingMask = static_cast<uint8_t>(0xFFU << usedBits);
        if ((packedTrace[requiredBytes - 1ULL] & paddingMask) != 0) {
            return FwbwGpuStatus::InvalidInput;
        }
    }

    for (uint64_t cell = 0; cell < cellCount; ++cell) {
        const uint64_t byteIndex = cell / FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE;
        const uint32_t bitShift = static_cast<uint32_t>((cell % FWBW_GPU_MAC_TRACE_2BIT_CELLS_PER_BYTE) *
                                                        FWBW_GPU_MAC_TRACE_2BIT_BITS_PER_CELL);
        denseTraceRowMajor[cell] = static_cast<uint8_t>((packedTrace[byteIndex] >> bitShift) & 0x03U);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus packFwbwGpuMacTrace2BitCuda(
    const uint8_t* denseTraceRowMajor,
    uint64_t cellCount,
    uint8_t* packedTrace,
    uint64_t packedCapacity,
    uint64_t* packedBytesWritten,
    FwbwGpuMacTrace2BitKernelStats* outputStats
) {
    const uint64_t requiredBytes = macTrace2BitByteCount(cellCount);
    if (packedBytesWritten != nullptr) {
        *packedBytesWritten = requiredBytes;
    }
    if (outputStats != nullptr) {
        clearMacTrace2BitKernelStats(*outputStats, cellCount, FwbwGpuStatus::CudaUnavailable, FwbwGpuStatus::Ok);
    }

#ifndef HAVE_CUDA
    return FwbwGpuStatus::CudaUnavailable;
#else
    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    if (outputStats != nullptr) {
        outputStats->packStatus = static_cast<int32_t>(status);
    }
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (denseTraceRowMajor == nullptr || packedTrace == nullptr) {
        status = FwbwGpuStatus::InvalidInput;
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (packedCapacity < requiredBytes) {
        status = FwbwGpuStatus::BufferTooSmall;
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (cellCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        requiredBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        status = FwbwGpuStatus::TooLargeForGpu;
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (!isFwbwGpuAvailable()) {
        status = FwbwGpuStatus::CudaUnavailable;
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }

    DeviceBuffer<uint8_t> dDense;
    DeviceBuffer<uint8_t> dPacked;
    DeviceBuffer<unsigned long long> dCounters;
    status = dDense.allocate(cellCount);
    if (status == FwbwGpuStatus::Ok) { status = dPacked.allocate(requiredBytes); }
    if (status == FwbwGpuStatus::Ok) { status = dCounters.allocate(2); }
    if (status != FwbwGpuStatus::Ok) {
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }

    cudaError_t err = cudaMemcpy(dDense.data(), denseTraceRowMajor, static_cast<size_t>(cellCount), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        const unsigned long long counters[2] = {
            0ULL,
            std::numeric_limits<unsigned long long>::max()
        };
        err = cudaMemcpy(dCounters.data(), counters, sizeof(counters), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }

    if (outputStats != nullptr) {
        outputStats->packKernel = 1;
    }
    status = launchFwbwGpuMacTrace2BitPackKernel(
        dDense.data(),
        cellCount,
        dPacked.data(),
        dCounters.data(),
        dCounters.data() + 1,
        outputStats
    );
    if (status == FwbwGpuStatus::Ok) {
        unsigned long long counters[2] = {};
        err = cudaMemcpy(counters, dCounters.data(), sizeof(counters), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        } else if (counters[0] != 0ULL) {
            status = FwbwGpuStatus::UnsupportedMode;
            if (outputStats != nullptr) {
                outputStats->invalidCodeCount = static_cast<uint64_t>(counters[0]);
                outputStats->firstInvalidCodeIndex = static_cast<uint64_t>(counters[1]);
            }
        }
    }
    if (status != FwbwGpuStatus::Ok) {
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }

    err = cudaMemcpy(packedTrace, dPacked.data(), static_cast<size_t>(requiredBytes), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }

    std::vector<uint8_t> hostReference(static_cast<size_t>(requiredBytes), 0);
    uint64_t hostWritten = 0;
    status = packFwbwGpuMacTrace2Bit(
        denseTraceRowMajor,
        cellCount,
        hostReference.data(),
        hostReference.size(),
        &hostWritten
    );
    if (status != FwbwGpuStatus::Ok || hostWritten != requiredBytes) {
        status = FwbwGpuStatus::InternalError;
        if (outputStats != nullptr) { outputStats->packStatus = static_cast<int32_t>(status); }
        return status;
    }
    uint64_t mismatchCount = 0;
    uint64_t firstMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    for (uint64_t i = 0; i < requiredBytes; ++i) {
        if (packedTrace[i] != hostReference[static_cast<size_t>(i)]) {
            if (mismatchCount == 0) {
                firstMismatch = i;
            }
            ++mismatchCount;
        }
    }
    status = mismatchCount == 0 ? FwbwGpuStatus::Ok : FwbwGpuStatus::InternalError;
    if (outputStats != nullptr) {
        outputStats->mismatchCount = mismatchCount;
        outputStats->firstMismatchIndex = firstMismatch;
        outputStats->packStatus = static_cast<int32_t>(status);
    }
    return status;
#endif
}

FwbwGpuStatus unpackFwbwGpuMacTrace2BitCuda(
    const uint8_t* packedTrace,
    uint64_t packedByteCount,
    uint64_t cellCount,
    uint8_t* denseTraceRowMajor,
    uint64_t denseCapacity,
    uint64_t* denseBytesWritten,
    FwbwGpuMacTrace2BitKernelStats* outputStats
) {
    const uint64_t requiredBytes = macTrace2BitByteCount(cellCount);
    if (denseBytesWritten != nullptr) {
        *denseBytesWritten = cellCount;
    }
    if (outputStats != nullptr) {
        clearMacTrace2BitKernelStats(*outputStats, cellCount, FwbwGpuStatus::Ok, FwbwGpuStatus::CudaUnavailable);
    }

#ifndef HAVE_CUDA
    return FwbwGpuStatus::CudaUnavailable;
#else
    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    if (outputStats != nullptr) {
        outputStats->unpackStatus = static_cast<int32_t>(status);
    }
    if (cellCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (packedTrace == nullptr || denseTraceRowMajor == nullptr) {
        status = FwbwGpuStatus::InvalidInput;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (packedByteCount < requiredBytes) {
        status = FwbwGpuStatus::InvalidInput;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (denseCapacity < cellCount) {
        status = FwbwGpuStatus::BufferTooSmall;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (cellCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        packedByteCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        status = FwbwGpuStatus::TooLargeForGpu;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }
    if (!isFwbwGpuAvailable()) {
        status = FwbwGpuStatus::CudaUnavailable;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }

    DeviceBuffer<uint8_t> dPacked;
    DeviceBuffer<uint8_t> dDense;
    DeviceBuffer<unsigned long long> dPaddingCount;
    status = dPacked.allocate(packedByteCount);
    if (status == FwbwGpuStatus::Ok) { status = dDense.allocate(cellCount); }
    if (status == FwbwGpuStatus::Ok) { status = dPaddingCount.allocate(1); }
    if (status != FwbwGpuStatus::Ok) {
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }

    cudaError_t err = cudaMemcpy(dPacked.data(), packedTrace, static_cast<size_t>(packedByteCount), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        const unsigned long long paddingCount = 0ULL;
        err = cudaMemcpy(dPaddingCount.data(), &paddingCount, sizeof(paddingCount), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }

    if (outputStats != nullptr) {
        outputStats->unpackKernel = 1;
    }
    status = launchFwbwGpuMacTrace2BitUnpackKernel(
        dPacked.data(),
        packedByteCount,
        cellCount,
        dDense.data(),
        dPaddingCount.data(),
        outputStats
    );
    unsigned long long paddingCount = 0ULL;
    if (status == FwbwGpuStatus::Ok) {
        err = cudaMemcpy(&paddingCount, dPaddingCount.data(), sizeof(paddingCount), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        } else if (paddingCount != 0ULL) {
            status = FwbwGpuStatus::InvalidInput;
            if (outputStats != nullptr) {
                outputStats->nonZeroPaddingBitCount = static_cast<uint64_t>(paddingCount);
            }
        }
    }
    if (status != FwbwGpuStatus::Ok) {
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }

    err = cudaMemcpy(denseTraceRowMajor, dDense.data(), static_cast<size_t>(cellCount), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }

    std::vector<uint8_t> hostReference(static_cast<size_t>(cellCount), 0);
    uint64_t hostWritten = 0;
    status = unpackFwbwGpuMacTrace2Bit(
        packedTrace,
        packedByteCount,
        cellCount,
        hostReference.data(),
        hostReference.size(),
        &hostWritten
    );
    if (status != FwbwGpuStatus::Ok || hostWritten != cellCount) {
        status = FwbwGpuStatus::InternalError;
        if (outputStats != nullptr) { outputStats->unpackStatus = static_cast<int32_t>(status); }
        return status;
    }
    uint64_t mismatchCount = 0;
    uint64_t firstMismatch = FWBW_GPU_UNKNOWN_CELL_COUNT;
    for (uint64_t i = 0; i < cellCount; ++i) {
        if (denseTraceRowMajor[i] != hostReference[static_cast<size_t>(i)]) {
            if (mismatchCount == 0) {
                firstMismatch = i;
            }
            ++mismatchCount;
        }
    }
    status = mismatchCount == 0 ? FwbwGpuStatus::Ok : FwbwGpuStatus::InternalError;
    if (outputStats != nullptr) {
        outputStats->mismatchCount = mismatchCount;
        outputStats->firstMismatchIndex = firstMismatch;
        outputStats->unpackStatus = static_cast<int32_t>(status);
    }
    return status;
#endif
}

const char* fwbwGpuBucketName(FwbwGpuBucket bucket) {
    switch (bucket) {
        case FwbwGpuBucket::Tiny: return "tiny";
        case FwbwGpuBucket::Small: return "small";
        case FwbwGpuBucket::Medium: return "medium";
        case FwbwGpuBucket::Large: return "large";
        case FwbwGpuBucket::Huge: return "huge";
    }
    return "unknown";
}

const char* fwbwGpuExecutionModeName(FwbwGpuExecutionMode mode) {
    switch (mode) {
        case FwbwGpuExecutionMode::Serial: return "serial";
        case FwbwGpuExecutionMode::Auto: return "auto";
        case FwbwGpuExecutionMode::TinySmallExperimental: return "tiny-small-experimental";
        case FwbwGpuExecutionMode::MediumExperimental: return "medium-experimental";
    }
    return "unknown";
}

FwbwGpuBucket classifyFwbwGpuBucket(uint64_t cells) {
    if (cells <= FWBW_GPU_TINY_CELLS) {
        return FwbwGpuBucket::Tiny;
    }
    if (cells <= FWBW_GPU_SMALL_CELLS) {
        return FwbwGpuBucket::Small;
    }
    if (cells <= FWBW_GPU_MEDIUM_CELLS) {
        return FwbwGpuBucket::Medium;
    }
    if (cells <= FWBW_GPU_LARGE_CELLS) {
        return FwbwGpuBucket::Large;
    }
    return FwbwGpuBucket::Huge;
}

FwbwGpuLimits getDefaultFwbwGpuLimits() {
    FwbwGpuLimits limits;
    limits.maxCellsPerPair = FWBW_GPU_DEFAULT_MAX_CELLS_PER_PAIR;
    limits.maxCellsPerBatch = FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH;
    limits.maxGpuScratchBytes = FWBW_GPU_DEFAULT_MAX_SCRATCH_BYTES;
    limits.maxRowsPerPair = FWBW_GPU_MAX_ROWS_V0;
    limits.maxColsPerPair = FWBW_GPU_MAX_COLS_V0;
    return limits;
}

FwbwGpuExecutionConfig getDefaultFwbwGpuExecutionConfig() {
    FwbwGpuExecutionConfig config;
    config.mode = static_cast<int32_t>(FwbwGpuExecutionMode::Serial);
    config.allowSerialFallback = 1;
    return config;
}

FwbwGpuStreamConfig defaultFwbwGpuStreamConfig() {
    FwbwGpuStreamConfig config;
    config.streamCount = 2;
    config.usePinnedHost = 1;
    config.copyPosterior = 1;
    config.maxPinnedHostBytes = 0;
    return config;
}

FwbwGpuGraphConfig defaultFwbwGpuGraphConfig() {
    FwbwGpuGraphConfig config;
    config.enableGraphs = 1;
    config.allowFallback = 1;
    config.repeatCount = 7;
    config.copyPosterior = 1;
    config.updateMode = static_cast<int32_t>(FwbwGpuGraphUpdateMode::FixedShapeExecUpdate);
    config.measureNormalLaunches = 1;
    config.maxPinnedHostBytes = 0;
    return config;
}

FwbwGpuArchitecturePolicy defaultFwbwGpuArchitecturePolicy() {
    FwbwGpuArchitecturePolicy policy;
    policy.enablePrototypeHooks = 0;
    policy.allowHopperDpxPrototype = 0;
    policy.preserveDefaultPath = 1;
    return policy;
}

FwbwGpuIntegrationConfig defaultFwbwGpuIntegrationConfig() {
    const FwbwGpuLimits limits = getDefaultFwbwGpuLimits();
    FwbwGpuIntegrationConfig config;
    config.integrationMode = static_cast<int32_t>(FwbwGpuIntegrationMode::Off);
    config.computeMode = static_cast<int32_t>(FwbwGpuIntegrationComputeMode::Auto);
    config.backtraceMode = static_cast<int32_t>(FwbwGpuIntegrationBacktraceMode::Cpu);
    config.precision = static_cast<int32_t>(FwbwGpuIntegrationPrecision::Fp32);
    config.debug = 0;
    config.fallback = 1;
    config.maxCellsPerPair = limits.maxCellsPerPair;
    config.maxCellsPerBatch = limits.maxCellsPerBatch;
    return config;
}

FwbwGpuPipelineEntryPointInfo fwbwGpuPipelineEntryPointInfoV81() {
    FwbwGpuPipelineEntryPointInfo info;
    std::memset(&info, 0, sizeof(info));
    copyFixedString(info.commandName, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "fwbw");
    copyFixedString(info.entryPointFunction, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "src/alignment/Fwbw.cpp:fwbw");
    copyFixedString(info.alignerClass, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "FwBwAligner");
    copyFixedString(info.candidateReader, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "alnRes.getData");
    copyFixedString(info.queryIdSource, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "qdbr.getId(alnRes.getDbKey)");
    copyFixedString(info.targetIdSource, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "tdbr.getId(targetKey)");
    copyFixedString(info.lengthSource, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "qdbr.getSeqLen/tdbr.getSeqLen");
    copyFixedString(info.alignmentWindow, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "full-query-full-target");
    copyFixedString(info.scoreFeatureSource, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "profile-BLOSUM-query-profile-target-AA->row-major-score-adapter");
    copyFixedString(info.gapParamSource, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "fwbwGapopen/fwbwGapextend/temperature/mact/blocklen");
    copyFixedString(info.outputFormat, FWBW_GPU_INTEGRATION_TEXT_CAPACITY, "Matcher::result_t->resultToBuffer");
    info.profileScoring = 1;
    info.cpuOutputFormatPreserved = 1;
    info.productionHookEnabled = 1;
    return info;
}

const char* fwbwGpuIntegrationModeName(FwbwGpuIntegrationMode mode) {
    switch (mode) {
        case FwbwGpuIntegrationMode::Off: return "off";
        case FwbwGpuIntegrationMode::On: return "on";
        case FwbwGpuIntegrationMode::Auto: return "auto";
    }
    return "unknown";
}

const char* fwbwGpuIntegrationComputeModeName(FwbwGpuIntegrationComputeMode mode) {
    switch (mode) {
        case FwbwGpuIntegrationComputeMode::Dense: return "dense";
        case FwbwGpuIntegrationComputeMode::Banded: return "banded";
        case FwbwGpuIntegrationComputeMode::Auto: return "auto";
    }
    return "unknown";
}

const char* fwbwGpuIntegrationBacktraceModeName(FwbwGpuIntegrationBacktraceMode mode) {
    switch (mode) {
        case FwbwGpuIntegrationBacktraceMode::Cpu: return "cpu";
        case FwbwGpuIntegrationBacktraceMode::Gpu: return "gpu";
        case FwbwGpuIntegrationBacktraceMode::Auto: return "auto";
    }
    return "unknown";
}

const char* fwbwGpuIntegrationPrecisionName(FwbwGpuIntegrationPrecision precision) {
    switch (precision) {
        case FwbwGpuIntegrationPrecision::Fp32: return "fp32";
        case FwbwGpuIntegrationPrecision::Mixed: return "mixed";
    }
    return "unknown";
}

const char* fwbwGpuIntegrationFallbackReasonName(FwbwGpuIntegrationFallbackReason reason) {
    switch (reason) {
        case FwbwGpuIntegrationFallbackReason::None: return "none";
        case FwbwGpuIntegrationFallbackReason::DisabledByOption: return "disabled_by_option";
        case FwbwGpuIntegrationFallbackReason::AutoDisabledConservative: return "auto_disabled_conservative";
        case FwbwGpuIntegrationFallbackReason::CudaUnavailable: return "cuda_unavailable";
        case FwbwGpuIntegrationFallbackReason::ProfileScoringNeedsAdapter: return "profile_scoring_needs_adapter";
        case FwbwGpuIntegrationFallbackReason::GpuBacktraceNotReady: return "gpu_backtrace_not_ready";
        case FwbwGpuIntegrationFallbackReason::MixedPrecisionNotReady: return "mixed_precision_not_ready";
        case FwbwGpuIntegrationFallbackReason::PairTooLarge: return "pair_too_large";
        case FwbwGpuIntegrationFallbackReason::ResultMergeDeferred: return "result_merge_deferred";
        case FwbwGpuIntegrationFallbackReason::InvalidConfig: return "invalid_config";
    }
    return "unknown";
}

const char* fwbwGpuDeviceSelectionModeName(FwbwGpuDeviceSelectionMode mode) {
    switch (mode) {
        case FwbwGpuDeviceSelectionMode::Auto: return "auto";
        case FwbwGpuDeviceSelectionMode::Explicit: return "explicit";
    }
    return "unknown";
}

const char* fwbwGpuDeviceSelectionErrorName(FwbwGpuDeviceSelectionError error) {
    switch (error) {
        case FwbwGpuDeviceSelectionError::None: return "none";
        case FwbwGpuDeviceSelectionError::EmptyToken: return "empty_token";
        case FwbwGpuDeviceSelectionError::InvalidToken: return "invalid_token";
        case FwbwGpuDeviceSelectionError::NegativeIndex: return "negative_index";
        case FwbwGpuDeviceSelectionError::DuplicateDevice: return "duplicate_device";
        case FwbwGpuDeviceSelectionError::TooManyDevices: return "too_many_devices";
        case FwbwGpuDeviceSelectionError::DeviceOutOfRange: return "device_out_of_range";
        case FwbwGpuDeviceSelectionError::CudaUnavailable: return "cuda_unavailable";
    }
    return "unknown";
}

FwbwGpuStatus parseFwbwGpuDeviceSelection(
    const char* gpuDevices,
    int32_t runtimeDeviceCount,
    FwbwGpuDeviceSelection* outputSelection
) {
    if (outputSelection == nullptr || runtimeDeviceCount < -1) {
        return FwbwGpuStatus::InvalidInput;
    }

    const std::string trimmed = trimDeviceSelectionString(gpuDevices);
    const bool isAuto = trimmed.empty() || stringEqualsIgnoreCase(trimmed, "auto");
    clearDeviceSelection(
        *outputSelection,
        FwbwGpuStatus::Ok,
        FwbwGpuDeviceSelectionError::None,
        runtimeDeviceCount,
        isAuto ? "auto" : trimmed.c_str(),
        "device_selection_parsed_for_v9_1_only_default_dispatch_unchanged"
    );

    if (isAuto) {
        outputSelection->mode = static_cast<int32_t>(FwbwGpuDeviceSelectionMode::Auto);
        outputSelection->autoSelected = 1;
        if (runtimeDeviceCount == 0) {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::CudaUnavailable,
                FwbwGpuDeviceSelectionError::CudaUnavailable,
                "auto_device_selection_requested_but_cuda_runtime_reports_no_devices"
            );
            return FwbwGpuStatus::CudaUnavailable;
        }
        if (runtimeDeviceCount > 0) {
            const int32_t selected = std::min(runtimeDeviceCount, FWBW_GPU_MAX_SELECTED_DEVICES);
            outputSelection->selectedDeviceCount = selected;
            std::string normalized;
            for (int32_t i = 0; i < selected; ++i) {
                outputSelection->deviceIds[i] = i;
                appendNormalizedDeviceId(normalized, i);
            }
            copyFixedString(
                outputSelection->normalized,
                FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY,
                normalized.empty() ? "auto" : normalized.c_str()
            );
            if (runtimeDeviceCount > FWBW_GPU_MAX_SELECTED_DEVICES) {
                setDeviceSelectionFailure(
                    *outputSelection,
                    FwbwGpuStatus::TooLargeForGpu,
                    FwbwGpuDeviceSelectionError::TooManyDevices,
                    "auto_device_selection_exceeds_fixed_v9_1_selection_capacity"
                );
                return FwbwGpuStatus::TooLargeForGpu;
            }
        }
        return FwbwGpuStatus::Ok;
    }

    outputSelection->mode = static_cast<int32_t>(FwbwGpuDeviceSelectionMode::Explicit);
    outputSelection->autoSelected = 0;
    std::string normalized;
    const char* begin = trimmed.c_str();
    const char* tokenBegin = begin;
    const char* const end = begin + trimmed.size();
    bool seen[FWBW_GPU_MAX_SELECTED_DEVICES] = {};

    while (tokenBegin <= end) {
        const char* tokenEnd = tokenBegin;
        while (tokenEnd < end && *tokenEnd != ',') {
            ++tokenEnd;
        }

        const std::string token = trimDeviceSelectionToken(tokenBegin, tokenEnd);
        if (token.empty()) {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::InvalidInput,
                FwbwGpuDeviceSelectionError::EmptyToken,
                "gpu_devices_contains_empty_comma_token"
            );
            return FwbwGpuStatus::InvalidInput;
        }
        if (token[0] == '-') {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::InvalidInput,
                FwbwGpuDeviceSelectionError::NegativeIndex,
                "gpu_devices_contains_negative_device_index"
            );
            return FwbwGpuStatus::InvalidInput;
        }

        uint64_t parsed = 0;
        for (size_t i = 0; i < token.size(); ++i) {
            const unsigned char ch = static_cast<unsigned char>(token[i]);
            if (std::isdigit(ch) == 0) {
                setDeviceSelectionFailure(
                    *outputSelection,
                    FwbwGpuStatus::InvalidInput,
                    FwbwGpuDeviceSelectionError::InvalidToken,
                    "gpu_devices_contains_non_decimal_token"
                );
                return FwbwGpuStatus::InvalidInput;
            }
            const uint64_t digit = static_cast<uint64_t>(token[i] - '0');
            if (parsed > (static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - digit) / 10ULL) {
                setDeviceSelectionFailure(
                    *outputSelection,
                    FwbwGpuStatus::InvalidInput,
                    FwbwGpuDeviceSelectionError::InvalidToken,
                    "gpu_devices_token_exceeds_int32_device_index_range"
                );
                return FwbwGpuStatus::InvalidInput;
            }
            parsed = parsed * 10ULL + digit;
        }

        const int32_t deviceId = static_cast<int32_t>(parsed);
        if (runtimeDeviceCount >= 0 && deviceId >= runtimeDeviceCount) {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::InvalidInput,
                FwbwGpuDeviceSelectionError::DeviceOutOfRange,
                "gpu_devices_explicit_index_out_of_runtime_device_range"
            );
            return FwbwGpuStatus::InvalidInput;
        }
        if (deviceId < FWBW_GPU_MAX_SELECTED_DEVICES && seen[deviceId]) {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::InvalidInput,
                FwbwGpuDeviceSelectionError::DuplicateDevice,
                "gpu_devices_contains_duplicate_device_index"
            );
            return FwbwGpuStatus::InvalidInput;
        }
        for (int32_t i = 0; i < outputSelection->selectedDeviceCount; ++i) {
            if (outputSelection->deviceIds[i] == deviceId) {
                setDeviceSelectionFailure(
                    *outputSelection,
                    FwbwGpuStatus::InvalidInput,
                    FwbwGpuDeviceSelectionError::DuplicateDevice,
                    "gpu_devices_contains_duplicate_device_index"
                );
                return FwbwGpuStatus::InvalidInput;
            }
        }
        if (outputSelection->selectedDeviceCount >= FWBW_GPU_MAX_SELECTED_DEVICES) {
            setDeviceSelectionFailure(
                *outputSelection,
                FwbwGpuStatus::TooLargeForGpu,
                FwbwGpuDeviceSelectionError::TooManyDevices,
                "gpu_devices_exceeds_fixed_v9_1_selection_capacity"
            );
            return FwbwGpuStatus::TooLargeForGpu;
        }

        if (deviceId < FWBW_GPU_MAX_SELECTED_DEVICES) {
            seen[deviceId] = true;
        }
        outputSelection->deviceIds[outputSelection->selectedDeviceCount++] = deviceId;
        appendNormalizedDeviceId(normalized, deviceId);

        if (tokenEnd == end) {
            break;
        }
        tokenBegin = tokenEnd + 1;
    }

    copyFixedString(outputSelection->normalized, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, normalized.c_str());
    copyFixedString(
        outputSelection->reason,
        FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY,
        "explicit_device_selection_parsed_for_v9_1_only_default_dispatch_unchanged"
    );
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus configureFwbwGpuDeviceSelectionFromCli(
    const char* gpuDevices,
    int32_t runtimeDeviceCount,
    FwbwGpuDeviceSelection* outputSelection
) {
    return parseFwbwGpuDeviceSelection(gpuDevices, runtimeDeviceCount, outputSelection);
}

FwbwGpuStatus discoverFwbwGpuDevices(FwbwGpuDeviceDiscovery* outputDiscovery) {
    if (outputDiscovery == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearDeviceDiscovery(
        *outputDiscovery,
        FwbwGpuStatus::CudaUnavailable,
        "CUDA unavailable; V9.1 discovery is CPU-build-safe and production dispatch remains unchanged"
    );

#ifndef HAVE_CUDA
    return FwbwGpuStatus::CudaUnavailable;
#else
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        copyFixedString(outputDiscovery->notes, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, "cudaGetDeviceCount_failed; production_dispatch_unchanged");
        return FwbwGpuStatus::CudaUnavailable;
    }
    outputDiscovery->runtimeDeviceCount = count;
    if (count <= 0) {
        copyFixedString(outputDiscovery->notes, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, "cuda_runtime_reports_zero_devices; production_dispatch_unchanged");
        return FwbwGpuStatus::CudaUnavailable;
    }

    int runtimeVersion = 0;
    if (cudaRuntimeGetVersion(&runtimeVersion) == cudaSuccess) {
        outputDiscovery->cudaRuntimeVersion = runtimeVersion;
    } else {
        cudaGetLastError();
    }
    int driverVersion = 0;
    if (cudaDriverGetVersion(&driverVersion) == cudaSuccess) {
        outputDiscovery->cudaDriverVersion = driverVersion;
    } else {
        cudaGetLastError();
    }
    int currentDevice = -1;
    if (cudaGetDevice(&currentDevice) == cudaSuccess && currentDevice >= 0 && currentDevice < count) {
        outputDiscovery->currentDevice = currentDevice;
    } else {
        cudaGetLastError();
        outputDiscovery->currentDevice = -1;
    }

    const int32_t storedCount = std::min(count, FWBW_GPU_MAX_DISCOVERED_DEVICES);
    outputDiscovery->storedDeviceCount = storedCount;
    outputDiscovery->truncated = count > FWBW_GPU_MAX_DISCOVERED_DEVICES ? 1 : 0;
    for (int32_t device = 0; device < storedCount; ++device) {
        FwbwGpuDeviceProperties& out = outputDiscovery->devices[device];
        clearDeviceProperties(out, device);
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, device);
        if (err != cudaSuccess) {
            cudaGetLastError();
            clearDeviceDiscovery(
                *outputDiscovery,
                FwbwGpuStatus::CudaUnavailable,
                "cudaGetDeviceProperties_failed; production_dispatch_unchanged"
            );
            outputDiscovery->runtimeDeviceCount = count;
            return FwbwGpuStatus::CudaUnavailable;
        }

        out.deviceId = device;
        copyFixedString(out.name, FWBW_GPU_DEVICE_NAME_CAPACITY, prop.name);
        out.totalGlobalMemBytes = static_cast<uint64_t>(prop.totalGlobalMem);
        out.computeCapabilityMajor = prop.major;
        out.computeCapabilityMinor = prop.minor;
        out.multiprocessorCount = prop.multiProcessorCount;
        out.warpSize = prop.warpSize;
        out.unifiedAddressing = prop.unifiedAddressing != 0 ? 1 : 0;
        out.cooperativeLaunch = prop.cooperativeLaunch != 0 ? 1 : 0;
        out.concurrentKernels = prop.concurrentKernels != 0 ? 1 : 0;
        out.canMapHostMemory = prop.canMapHostMemory != 0 ? 1 : 0;
        out.pciDomainId = prop.pciDomainID;
        out.pciBusId = prop.pciBusID;
        out.pciDeviceId = prop.pciDeviceID;
        out.asyncEngineCount = prop.asyncEngineCount;
        out.memoryClockRateKHz = prop.memoryClockRate;
        out.memoryBusWidthBits = prop.memoryBusWidth;
        out.l2CacheSizeBytes = prop.l2CacheSize;
        out.bestPeerPerformanceRank = -1;
        for (int32_t peer = 0; peer < storedCount; ++peer) {
            if (peer == device) {
                continue;
            }
            int canAccessPeer = 0;
            err = cudaDeviceCanAccessPeer(&canAccessPeer, device, peer);
            if (err != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            if (canAccessPeer == 0) {
                continue;
            }
            out.peerAccessCapableCount++;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 8000
            int nativeAtomic = 0;
            if (cudaDeviceGetP2PAttribute(&nativeAtomic, cudaDevP2PAttrNativeAtomicSupported, device, peer) == cudaSuccess &&
                nativeAtomic != 0) {
                out.peerNativeAtomicCount++;
            } else {
                cudaGetLastError();
            }
            int performanceRank = 0;
            if (cudaDeviceGetP2PAttribute(&performanceRank, cudaDevP2PAttrPerformanceRank, device, peer) == cudaSuccess) {
                if (out.bestPeerPerformanceRank < 0 || performanceRank < out.bestPeerPerformanceRank) {
                    out.bestPeerPerformanceRank = performanceRank;
                }
            } else {
                cudaGetLastError();
            }
#endif
        }
        if (count <= 1) {
            copyFixedString(out.interconnectHint, FWBW_GPU_DEVICE_HINT_CAPACITY, "single_device_no_peer_link_exercised");
        } else if (out.peerAccessCapableCount > 0) {
            copyFixedString(out.interconnectHint, FWBW_GPU_DEVICE_HINT_CAPACITY, "cuda_peer_access_available_interconnect_type_not_asserted");
        } else {
            copyFixedString(out.interconnectHint, FWBW_GPU_DEVICE_HINT_CAPACITY, "pcie_or_unknown_no_cuda_peer_access");
        }
    }

    outputDiscovery->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    copyFixedString(outputDiscovery->notes, FWBW_GPU_DEVICE_SELECTION_TEXT_CAPACITY, "V9.1 runtime_discovery_only; default_dense_full_matrix_and_production_dispatch_unchanged");
    return FwbwGpuStatus::Ok;
#endif
}

FwbwGpuCandidateShardingConfig defaultFwbwGpuCandidateShardingConfig() {
    FwbwGpuCandidateShardingConfig config;
    config.memoryBudgetPermille = 650;
    config.memoryReserveBytes = 512ULL * 1024ULL * 1024ULL;
    config.includeScoreMatrix = 1;
    config.includeProbabilityMatrix = 1;
    config.includeBacktraceMatrix = 0;
    config.scoreBytesPerCell = static_cast<uint32_t>(sizeof(float));
    config.probabilityBytesPerCell = static_cast<uint32_t>(sizeof(float));
    config.backtraceBytesPerCell = static_cast<uint32_t>(sizeof(uint8_t));
    config.resultBytesPerCandidate = static_cast<uint32_t>(sizeof(FwbwGpuResult));
    config.maxRelativeDeviceWeight = 2.0;
    return config;
}

FwbwGpuStatus estimateFwbwGpuCandidateShardInput(
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen,
    const FwbwGpuCandidateShardingConfig& inputConfig,
    FwbwGpuCandidateShardInput* outputInput
) {
    if (outputInput == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }

    clearCandidateShardInput(*outputInput, FwbwGpuStatus::InvalidInput);
    outputInput->candidateId = candidateId;
    outputInput->originalIndex = originalIndex;
    outputInput->rowLen = rowLen;
    outputInput->colLen = colLen;
    const FwbwGpuCandidateShardingConfig config = normalizeCandidateShardingConfig(inputConfig);

    if (rowLen <= 0 || colLen <= 0 || originalIndex < 0) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t cells = 0;
    if (!checkedMul(static_cast<uint64_t>(rowLen), static_cast<uint64_t>(colLen), cells)) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    outputInput->totalCells = cells;

    if (config.includeScoreMatrix != 0 &&
        !checkedMul(cells, static_cast<uint64_t>(config.scoreBytesPerCell), outputInput->estimatedScoreBytes)) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (config.includeProbabilityMatrix != 0 &&
        !checkedMul(cells, static_cast<uint64_t>(config.probabilityBytesPerCell), outputInput->estimatedProbabilityBytes)) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    if (config.includeBacktraceMatrix != 0 &&
        !checkedMul(cells, static_cast<uint64_t>(config.backtraceBytesPerCell), outputInput->estimatedBacktraceBytes)) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    outputInput->estimatedResultBytes = config.resultBytesPerCandidate;
    outputInput->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus buildFwbwGpuCandidateShardDevicesFromSelection(
    const FwbwGpuDeviceDiscovery& discovery,
    const FwbwGpuDeviceSelection& selection,
    const FwbwGpuCandidateShardingConfig& inputConfig,
    FwbwGpuCandidateShardDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
) {
    if (outputDeviceCount == nullptr || outputCapacity < 0 ||
        (outputCapacity > 0 && outputDevices == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputDeviceCount = 0;
    const FwbwGpuStatus discoveryStatus = static_cast<FwbwGpuStatus>(discovery.status);
    if (discoveryStatus != FwbwGpuStatus::Ok) {
        return discoveryStatus;
    }
    const FwbwGpuStatus selectionStatus = static_cast<FwbwGpuStatus>(selection.status);
    if (selectionStatus != FwbwGpuStatus::Ok) {
        return selectionStatus;
    }
    if (selection.selectedDeviceCount <= 0) {
        return FwbwGpuStatus::CudaUnavailable;
    }
    if (outputCapacity < selection.selectedDeviceCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }

    const FwbwGpuCandidateShardingConfig config = normalizeCandidateShardingConfig(inputConfig);
    uint64_t minBudget = std::numeric_limits<uint64_t>::max();
    int32_t minMultiprocessors = std::numeric_limits<int32_t>::max();
    for (int32_t i = 0; i < selection.selectedDeviceCount; ++i) {
        const int32_t selectedDeviceId = selection.deviceIds[i];
        const FwbwGpuDeviceProperties* properties = nullptr;
        for (int32_t j = 0; j < discovery.storedDeviceCount; ++j) {
            if (discovery.devices[j].deviceId == selectedDeviceId) {
                properties = &discovery.devices[j];
                break;
            }
        }
        if (properties == nullptr) {
            return FwbwGpuStatus::InvalidInput;
        }

        FwbwGpuCandidateShardDevice& device = outputDevices[i];
        clearCandidateShardDevice(device, selectedDeviceId, FwbwGpuStatus::Ok);
        device.runtimeDeviceCount = discovery.runtimeDeviceCount;
        device.selected = 1;
        device.simulated = 0;
        device.totalGlobalMemBytes = properties->totalGlobalMemBytes;
        device.memoryBudgetBytes = conservativeCandidateShardMemoryBudget(properties->totalGlobalMemBytes, config);
        device.multiprocessorCount = properties->multiprocessorCount;
        device.computeCapabilityMajor = properties->computeCapabilityMajor;
        device.computeCapabilityMinor = properties->computeCapabilityMinor;
        if (device.memoryBudgetBytes == 0 || device.multiprocessorCount <= 0) {
            device.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            return FwbwGpuStatus::InvalidInput;
        }
        minBudget = std::min(minBudget, device.memoryBudgetBytes);
        minMultiprocessors = std::min(minMultiprocessors, device.multiprocessorCount);
        ++(*outputDeviceCount);
    }

    const double cap = normalizeCandidateShardingConfig(config).maxRelativeDeviceWeight;
    for (int32_t i = 0; i < *outputDeviceCount; ++i) {
        FwbwGpuCandidateShardDevice& device = outputDevices[i];
        device.computeWeight = candidateShardRatioSqrt(
            static_cast<double>(device.multiprocessorCount),
            static_cast<double>(minMultiprocessors)
        );
        device.memoryWeight = candidateShardRatioSqrt(
            static_cast<double>(device.memoryBudgetBytes),
            static_cast<double>(minBudget)
        );
        device.combinedWeight = cappedCandidateShardWeight(
            0.5 * device.computeWeight + 0.5 * device.memoryWeight,
            cap
        );
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus planFwbwGpuCandidateShards(
    const FwbwGpuCandidateShardInput* candidates,
    int32_t candidateCount,
    const FwbwGpuCandidateShardDevice* devices,
    int32_t deviceCount,
    const FwbwGpuCandidateShardingConfig& inputConfig,
    FwbwGpuCandidateShardAssignment* outputAssignments,
    int32_t outputAssignmentCapacity,
    FwbwGpuCandidateShardInfo* outputShards,
    int32_t outputShardCapacity,
    FwbwGpuCandidateShardPlan* outputPlan
) {
    if (outputPlan == nullptr || candidateCount < 0 || deviceCount < 0 ||
        outputAssignmentCapacity < 0 || outputShardCapacity < 0 ||
        (candidateCount > 0 && candidates == nullptr) ||
        (candidateCount > 0 && outputAssignments == nullptr) ||
        (outputShardCapacity > 0 && outputShards == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuCandidateShardPlan& plan = *outputPlan;
    clearCandidateShardPlan(plan, FwbwGpuStatus::Ok);
    plan.candidateCount = candidateCount;
    if (candidateCount == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (outputAssignmentCapacity < candidateCount) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }
    if (deviceCount <= 0 || devices == nullptr) {
        for (int32_t i = 0; i < candidateCount; ++i) {
            clearCandidateShardAssignment(outputAssignments[i], FwbwGpuStatus::CudaUnavailable);
            outputAssignments[i].candidateId = candidates[i].candidateId;
            outputAssignments[i].originalIndex = candidates[i].originalIndex;
            outputAssignments[i].inputIndex = i;
            outputAssignments[i].totalCells = candidates[i].totalCells;
        }
        plan.fallbackCandidates = candidateCount;
        plan.status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
        copyFixedString(plan.notes, FWBW_GPU_CANDIDATE_SHARD_NOTE_CAPACITY, "V9.2 candidate_sharding_no_selected_devices; production_dispatch_unchanged");
        return FwbwGpuStatus::CudaUnavailable;
    }

    const FwbwGpuCandidateShardingConfig config = normalizeCandidateShardingConfig(inputConfig);

    struct PlannerDevice {
        FwbwGpuCandidateShardDevice device;
        FwbwGpuCandidateShardInfo shard;
    };

    std::vector<PlannerDevice> plannerDevices;
    plannerDevices.reserve(static_cast<size_t>(deviceCount));
    uint64_t minBudget = std::numeric_limits<uint64_t>::max();
    int32_t minMultiprocessors = std::numeric_limits<int32_t>::max();
    FwbwGpuStatus deviceStatus = FwbwGpuStatus::Ok;
    for (int32_t i = 0; i < deviceCount; ++i) {
        const FwbwGpuCandidateShardDevice& inputDevice = devices[i];
        if (static_cast<FwbwGpuStatus>(inputDevice.status) != FwbwGpuStatus::Ok) {
            deviceStatus = static_cast<FwbwGpuStatus>(inputDevice.status);
            continue;
        }
        FwbwGpuCandidateShardDevice device = inputDevice;
        if (device.memoryBudgetBytes == 0 && device.totalGlobalMemBytes > 0) {
            device.memoryBudgetBytes = conservativeCandidateShardMemoryBudget(device.totalGlobalMemBytes, config);
        }
        if (device.memoryBudgetBytes == 0) {
            deviceStatus = FwbwGpuStatus::InvalidInput;
            continue;
        }
        if (device.multiprocessorCount <= 0) {
            device.multiprocessorCount = 1;
        }
        minBudget = std::min(minBudget, device.memoryBudgetBytes);
        minMultiprocessors = std::min(minMultiprocessors, device.multiprocessorCount);
        PlannerDevice plannerDevice;
        plannerDevice.device = device;
        clearCandidateShardInfo(
            plannerDevice.shard,
            static_cast<int32_t>(plannerDevices.size()),
            device.deviceId
        );
        plannerDevice.shard.memoryBudgetBytes = device.memoryBudgetBytes;
        plannerDevices.push_back(plannerDevice);
    }

    if (plannerDevices.empty()) {
        plan.fallbackCandidates = candidateCount;
        plan.status = static_cast<int32_t>(deviceStatus);
        return deviceStatus;
    }
    if (outputShardCapacity < static_cast<int32_t>(plannerDevices.size())) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }

    const double cap = config.maxRelativeDeviceWeight;
    uint64_t maxDeviceBudget = 0;
    for (size_t i = 0; i < plannerDevices.size(); ++i) {
        PlannerDevice& plannerDevice = plannerDevices[i];
        plannerDevice.device.computeWeight = candidateShardRatioSqrt(
            static_cast<double>(plannerDevice.device.multiprocessorCount),
            static_cast<double>(minMultiprocessors)
        );
        plannerDevice.device.memoryWeight = candidateShardRatioSqrt(
            static_cast<double>(plannerDevice.device.memoryBudgetBytes),
            static_cast<double>(minBudget)
        );
        plannerDevice.device.combinedWeight = cappedCandidateShardWeight(
            0.5 * plannerDevice.device.computeWeight + 0.5 * plannerDevice.device.memoryWeight,
            cap
        );
        plannerDevice.shard.computeWeight = plannerDevice.device.computeWeight;
        plannerDevice.shard.memoryWeight = plannerDevice.device.memoryWeight;
        plannerDevice.shard.combinedWeight = plannerDevice.device.combinedWeight;
        maxDeviceBudget = std::max(maxDeviceBudget, plannerDevice.device.memoryBudgetBytes);
        plan.totalWeight += plannerDevice.device.combinedWeight;
    }
    plan.deviceCount = static_cast<int32_t>(plannerDevices.size());

    struct CandidateWork {
        int32_t inputIndex;
        int32_t candidateId;
        int32_t originalIndex;
        uint64_t totalCells;
        uint64_t estimatedBytes;
    };

    std::vector<CandidateWork> work;
    work.reserve(static_cast<size_t>(candidateCount));
    FwbwGpuStatus hardStatus = FwbwGpuStatus::Ok;
    for (int32_t i = 0; i < candidateCount; ++i) {
        const FwbwGpuCandidateShardInput& candidate = candidates[i];
        FwbwGpuCandidateShardAssignment& assignment = outputAssignments[i];
        clearCandidateShardAssignment(assignment, FwbwGpuStatus::Ok);
        assignment.candidateId = candidate.candidateId;
        assignment.originalIndex = candidate.originalIndex;
        assignment.inputIndex = i;
        assignment.totalCells = candidate.totalCells;

        uint64_t computedCells = 0;
        FwbwGpuStatus candidateStatus = static_cast<FwbwGpuStatus>(candidate.status);
        if (candidate.rowLen <= 0 || candidate.colLen <= 0 || candidate.originalIndex < 0) {
            candidateStatus = FwbwGpuStatus::InvalidInput;
        } else if (!checkedMul(static_cast<uint64_t>(candidate.rowLen), static_cast<uint64_t>(candidate.colLen), computedCells)) {
            candidateStatus = FwbwGpuStatus::TooLargeForGpu;
        } else if (candidate.totalCells != computedCells) {
            candidateStatus = FwbwGpuStatus::InvalidInput;
        }

        uint64_t estimatedBytes = 0;
        if (candidateStatus == FwbwGpuStatus::Ok && !candidateShardEstimatedBytes(candidate, estimatedBytes)) {
            candidateStatus = FwbwGpuStatus::TooLargeForGpu;
        }
        assignment.estimatedBytes = estimatedBytes;
        if (candidateStatus == FwbwGpuStatus::Ok && estimatedBytes > maxDeviceBudget) {
            candidateStatus = FwbwGpuStatus::TooLargeForGpu;
        }
        if (computedCells > 0) {
            uint64_t nextTotal = 0;
            if (checkedAdd(plan.totalCells, computedCells, nextTotal)) {
                plan.totalCells = nextTotal;
            } else {
                candidateStatus = FwbwGpuStatus::TooLargeForGpu;
            }
        }

        if (candidateStatus != FwbwGpuStatus::Ok) {
            assignment.status = static_cast<int32_t>(candidateStatus);
            plan.fallbackCandidates++;
            if (candidateStatus == FwbwGpuStatus::InvalidInput) {
                plan.invalidCandidates++;
                hardStatus = FwbwGpuStatus::InvalidInput;
            } else if (candidateStatus == FwbwGpuStatus::TooLargeForGpu) {
                plan.tooLargeCandidates++;
            }
            if (computedCells > 0) {
                uint64_t nextFallback = 0;
                if (checkedAdd(plan.fallbackCells, computedCells, nextFallback)) {
                    plan.fallbackCells = nextFallback;
                }
            }
            continue;
        }

        CandidateWork item;
        item.inputIndex = i;
        item.candidateId = candidate.candidateId;
        item.originalIndex = candidate.originalIndex;
        item.totalCells = computedCells;
        item.estimatedBytes = estimatedBytes;
        work.push_back(item);
    }

    std::sort(work.begin(), work.end(), [](const CandidateWork& first, const CandidateWork& second) {
        if (first.totalCells != second.totalCells) {
            return first.totalCells > second.totalCells;
        }
        if (first.estimatedBytes != second.estimatedBytes) {
            return first.estimatedBytes > second.estimatedBytes;
        }
        if (first.originalIndex != second.originalIndex) {
            return first.originalIndex < second.originalIndex;
        }
        if (first.candidateId != second.candidateId) {
            return first.candidateId < second.candidateId;
        }
        return first.inputIndex < second.inputIndex;
    });

    for (size_t w = 0; w < work.size(); ++w) {
        const CandidateWork& item = work[w];
        int32_t bestShard = -1;
        double bestProjected = 0.0;
        for (size_t d = 0; d < plannerDevices.size(); ++d) {
            const PlannerDevice& plannerDevice = plannerDevices[d];
            if (item.estimatedBytes > plannerDevice.device.memoryBudgetBytes) {
                continue;
            }
            const double projected =
                (static_cast<double>(plannerDevice.shard.totalCells) + static_cast<double>(item.totalCells)) /
                plannerDevice.device.combinedWeight;
            bool better = bestShard < 0 || projected < bestProjected - 1.0e-9;
            if (!better && bestShard >= 0 && std::fabs(projected - bestProjected) <= 1.0e-9) {
                const PlannerDevice& best = plannerDevices[static_cast<size_t>(bestShard)];
                if (plannerDevice.shard.totalCells < best.shard.totalCells) {
                    better = true;
                } else if (plannerDevice.shard.totalCells == best.shard.totalCells &&
                           plannerDevice.shard.candidateCount < best.shard.candidateCount) {
                    better = true;
                } else if (plannerDevice.shard.totalCells == best.shard.totalCells &&
                           plannerDevice.shard.candidateCount == best.shard.candidateCount &&
                           plannerDevice.device.deviceId < best.device.deviceId) {
                    better = true;
                }
            }
            if (better) {
                bestShard = static_cast<int32_t>(d);
                bestProjected = projected;
            }
        }

        FwbwGpuCandidateShardAssignment& assignment = outputAssignments[item.inputIndex];
        if (bestShard < 0) {
            assignment.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
            plan.fallbackCandidates++;
            plan.tooLargeCandidates++;
            uint64_t nextFallback = 0;
            if (checkedAdd(plan.fallbackCells, item.totalCells, nextFallback)) {
                plan.fallbackCells = nextFallback;
            }
            continue;
        }

        PlannerDevice& selected = plannerDevices[static_cast<size_t>(bestShard)];
        assignment.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        assignment.shardIndex = bestShard;
        assignment.deviceId = selected.device.deviceId;
        assignment.shardCandidateIndex = selected.shard.candidateCount;
        assignment.totalCells = item.totalCells;
        assignment.estimatedBytes = item.estimatedBytes;
        selected.shard.candidateCount++;
        selected.shard.totalCells += item.totalCells;
        selected.shard.estimatedBytes += item.estimatedBytes;
        selected.shard.maxCandidateBytes = std::max(selected.shard.maxCandidateBytes, item.estimatedBytes);
        plan.eligibleCandidates++;
        plan.assignedCells += item.totalCells;
    }

    plan.maxShardCells = 0;
    plan.minShardCells = plannerDevices.empty() ? 0 : std::numeric_limits<uint64_t>::max();
    plan.maxLoadRatio = 0.0;
    plan.minLoadRatio = plannerDevices.empty() ? 0.0 : std::numeric_limits<double>::max();
    for (size_t i = 0; i < plannerDevices.size(); ++i) {
        PlannerDevice& plannerDevice = plannerDevices[i];
        if (plannerDevice.shard.candidateCount > 0) {
            plan.assignedDeviceCount++;
        }
        plan.maxShardCells = std::max(plan.maxShardCells, plannerDevice.shard.totalCells);
        plan.minShardCells = std::min(plan.minShardCells, plannerDevice.shard.totalCells);
        plannerDevice.shard.targetCells = plan.totalWeight > 0.0
            ? static_cast<double>(plan.assignedCells) * plannerDevice.device.combinedWeight / plan.totalWeight
            : 0.0;
        plannerDevice.shard.loadRatio = plannerDevice.shard.targetCells > 0.0
            ? static_cast<double>(plannerDevice.shard.totalCells) / plannerDevice.shard.targetCells
            : 0.0;
        plan.maxLoadRatio = std::max(plan.maxLoadRatio, plannerDevice.shard.loadRatio);
        plan.minLoadRatio = std::min(plan.minLoadRatio, plannerDevice.shard.loadRatio);
        outputShards[i] = plannerDevice.shard;
    }
    if (plan.minShardCells == std::numeric_limits<uint64_t>::max()) {
        plan.minShardCells = 0;
    }
    if (plan.minLoadRatio == std::numeric_limits<double>::max()) {
        plan.minLoadRatio = 0.0;
    }
    plan.imbalanceRatio = plan.minLoadRatio > 0.0
        ? plan.maxLoadRatio / plan.minLoadRatio
        : plan.maxLoadRatio;

    plan.status = static_cast<int32_t>(hardStatus);
    return hardStatus;
}

FwbwGpuStatus buildFwbwGpuCandidateShardMergeMetadata(
    const FwbwGpuCandidateShardAssignment* assignments,
    int32_t assignmentCount,
    FwbwGpuCandidateShardMergeEntry* outputEntries,
    int32_t outputCapacity,
    FwbwGpuCandidateShardMergeStats* outputStats
) {
    if (assignmentCount < 0 || outputCapacity < 0 ||
        (assignmentCount > 0 && assignments == nullptr) ||
        (outputCapacity > 0 && outputEntries == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuCandidateShardMergeStats localStats;
    FwbwGpuCandidateShardMergeStats& stats = outputStats != nullptr ? *outputStats : localStats;
    clearCandidateShardMergeStats(stats, FwbwGpuStatus::Ok);
    stats.inputAssignments = assignmentCount;
    stats.outputEntries = assignmentCount;

    std::vector<int32_t> order(static_cast<size_t>(assignmentCount));
    for (int32_t i = 0; i < assignmentCount; ++i) {
        order[static_cast<size_t>(i)] = i;
        if (assignments[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            stats.assignedEntries++;
        } else {
            stats.fallbackEntries++;
        }
    }
    std::sort(order.begin(), order.end(), [assignments](int32_t lhs, int32_t rhs) {
        const FwbwGpuCandidateShardAssignment& first = assignments[lhs];
        const FwbwGpuCandidateShardAssignment& second = assignments[rhs];
        if (first.originalIndex != second.originalIndex) {
            return first.originalIndex < second.originalIndex;
        }
        if (first.candidateId != second.candidateId) {
            return first.candidateId < second.candidateId;
        }
        return first.inputIndex < second.inputIndex;
    });

    const int32_t writable = std::min(assignmentCount, outputCapacity);
    for (int32_t i = 0; i < writable; ++i) {
        const FwbwGpuCandidateShardAssignment& assignment = assignments[order[static_cast<size_t>(i)]];
        FwbwGpuCandidateShardMergeEntry& entry = outputEntries[i];
        std::memset(&entry, 0, sizeof(entry));
        entry.candidateId = assignment.candidateId;
        entry.originalIndex = assignment.originalIndex;
        entry.inputIndex = assignment.inputIndex;
        entry.shardIndex = assignment.shardIndex;
        entry.deviceId = assignment.deviceId;
        entry.shardCandidateIndex = assignment.shardCandidateIndex;
        entry.resultGatherIndex = i;
        entry.pipelineInputIndex = assignment.originalIndex;
        entry.status = assignment.status;
    }

    const FwbwGpuStatus status = outputCapacity >= assignmentCount
        ? FwbwGpuStatus::Ok
        : FwbwGpuStatus::BufferTooSmall;
    stats.status = static_cast<int32_t>(status);
    return status;
}

FwbwGpuCandidateBatchingConfig defaultFwbwGpuCandidateBatchingConfig() {
    FwbwGpuCandidateBatchingConfig config;
    config.maxCellsPerPair = FWBW_GPU_DEFAULT_MAX_CELLS_PER_PAIR;
    config.maxCellsPerBatch = FWBW_GPU_DEFAULT_MAX_CELLS_PER_BATCH;
    config.maxRowsPerPair = FWBW_GPU_MAX_ROWS_V0;
    config.maxColsPerPair = FWBW_GPU_MAX_COLS_V0;
    config.minPairsForGpu = 2;
    config.allowTinySingletonGpu = 0;
    config.preserveOriginalOrder = 1;
    return config;
}

FwbwGpuCandidateBatchingConfig fwbwGpuProductionCandidateBatchingConfig(
    const FwbwGpuIntegrationConfig& integrationConfig
) {
    FwbwGpuCandidateBatchingConfig config = defaultFwbwGpuCandidateBatchingConfig();
    if (integrationConfig.maxCellsPerPair != 0) {
        config.maxCellsPerPair = integrationConfig.maxCellsPerPair;
    }
    if (integrationConfig.maxCellsPerBatch != 0) {
        config.maxCellsPerBatch = integrationConfig.maxCellsPerBatch;
    }
    // PR4-C safety/speed selector: enabling production GPU dispatch is not a
    // request to force singleton or underfilled work onto the GPU. Current RTX
    // evidence only supports GPU dispatch for sizeable batches; smaller groups
    // keep the authoritative CPU path until compact GPU result/MAC output is
    // qualified enough to move the crossover lower.
    config.minPairsForGpu = FWBW_GPU_PRODUCTION_MIN_PAIRS_FOR_GPU;
    config.allowTinySingletonGpu = 0;
    config.preserveOriginalOrder = 1;
    return normalizeCandidateBatchingConfig(config);
}

FwbwGpuStatus estimateFwbwGpuCandidateBatchInput(
    int32_t candidateId,
    int32_t originalIndex,
    int32_t rowLen,
    int32_t colLen,
    const FwbwGpuCandidateBatchingConfig& inputConfig,
    FwbwGpuCandidateBatchInput* outputInput
) {
    if (outputInput == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearCandidateBatchInput(*outputInput, FwbwGpuStatus::InvalidInput);
    outputInput->candidateId = candidateId;
    outputInput->originalIndex = originalIndex;
    outputInput->rowLen = rowLen;
    outputInput->colLen = colLen;

    if (rowLen <= 0 || colLen <= 0 || originalIndex < 0) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }
    uint64_t cells = 0;
    if (!checkedMul(static_cast<uint64_t>(rowLen), static_cast<uint64_t>(colLen), cells)) {
        outputInput->status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    const FwbwGpuCandidateBatchingConfig config = normalizeCandidateBatchingConfig(inputConfig);
    outputInput->totalCells = cells;
    outputInput->bucket = static_cast<int32_t>(classifyFwbwGpuBucket(cells));
    outputInput->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    if (!isCandidateBatchInputGpuEligible(*outputInput, config, status)) {
        outputInput->status = static_cast<int32_t>(status);
        return status;
    }
    outputInput->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus planFwbwGpuCandidateBatches(
    const FwbwGpuCandidateBatchInput* candidates,
    int32_t candidateCount,
    const FwbwGpuCandidateBatchingConfig& inputConfig,
    FwbwGpuCandidateBatchAssignment* outputAssignments,
    int32_t outputAssignmentCapacity,
    FwbwGpuCandidateBatchInfo* outputBatches,
    int32_t outputBatchCapacity,
    FwbwGpuCandidateBatchPlan* outputPlan
) {
    if (outputPlan == nullptr || candidateCount < 0 || outputAssignmentCapacity < 0 || outputBatchCapacity < 0 ||
        (candidateCount > 0 && candidates == nullptr) ||
        (candidateCount > 0 && outputAssignments == nullptr) ||
        (outputBatchCapacity > 0 && outputBatches == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuCandidateBatchPlan& plan = *outputPlan;
    clearCandidateBatchPlan(plan, FwbwGpuStatus::Ok);
    plan.candidateCount = candidateCount;
    if (candidateCount == 0) {
        plan.minBatchCells = 0;
        return FwbwGpuStatus::Ok;
    }
    if (outputAssignmentCapacity < candidateCount) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }

    const FwbwGpuCandidateBatchingConfig config = normalizeCandidateBatchingConfig(inputConfig);
    FwbwGpuStatus hardStatus = FwbwGpuStatus::Ok;
    std::vector<int32_t> current;
    current.reserve(static_cast<size_t>(std::max(1, config.minPairsForGpu)));
    uint64_t currentCells = 0;
    int32_t batchCount = 0;

    for (int32_t i = 0; i < candidateCount; ++i) {
        FwbwGpuCandidateBatchInput candidate = candidates[i];
        if ((candidate.totalCells == 0 || candidate.totalCells == FWBW_GPU_UNKNOWN_CELL_COUNT) &&
            candidate.rowLen > 0 && candidate.colLen > 0) {
            uint64_t computedCells = 0;
            if (checkedMul(static_cast<uint64_t>(candidate.rowLen), static_cast<uint64_t>(candidate.colLen), computedCells)) {
                candidate.totalCells = computedCells;
                candidate.bucket = static_cast<int32_t>(classifyFwbwGpuBucket(computedCells));
            }
        }
        FwbwGpuCandidateBatchAssignment& assignment = outputAssignments[i];
        clearCandidateBatchAssignment(assignment, FwbwGpuStatus::Ok);
        assignment.candidateId = candidate.candidateId;
        assignment.originalIndex = candidate.originalIndex;
        assignment.inputIndex = i;
        assignment.resultGatherIndex = config.preserveOriginalOrder != 0 ? candidate.originalIndex : i;
        assignment.bucket = candidate.bucket;
        assignment.totalCells = candidate.totalCells;
        if (candidate.totalCells != FWBW_GPU_UNKNOWN_CELL_COUNT &&
            !checkedAdd(plan.totalCells, candidate.totalCells, plan.totalCells)) {
            assignment.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            assignment.fallbackReason = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.invalidCandidates++;
            plan.fallbackCandidates++;
            continue;
        }

        FwbwGpuStatus candidateStatus = FwbwGpuStatus::Ok;
        if (!isCandidateBatchInputGpuEligible(candidate, config, candidateStatus)) {
            assignment.status = static_cast<int32_t>(candidateStatus);
            assignment.fallbackReason = static_cast<int32_t>(candidateStatus);
            if (candidateStatus == FwbwGpuStatus::InvalidInput) {
                hardStatus = FwbwGpuStatus::InvalidInput;
                plan.invalidCandidates++;
            } else if (candidateStatus == FwbwGpuStatus::TooLargeForGpu) {
                plan.tooLargeCandidates++;
            }
            plan.fallbackCandidates++;
            if (candidate.totalCells != FWBW_GPU_UNKNOWN_CELL_COUNT) {
                checkedAdd(plan.fallbackCells, candidate.totalCells, plan.fallbackCells);
            }
            continue;
        }

        const uint64_t cells = candidate.totalCells;
        uint64_t nextCells = 0;
        if (!current.empty() && (!checkedAdd(currentCells, cells, nextCells) || nextCells > config.maxCellsPerBatch)) {
            if (static_cast<int32_t>(current.size()) < config.minPairsForGpu &&
                !(config.allowTinySingletonGpu != 0 &&
                  current.size() == 1 &&
                  outputAssignments[current[0]].bucket == static_cast<int32_t>(FwbwGpuBucket::Tiny))) {
                for (size_t j = 0; j < current.size(); ++j) {
                    FwbwGpuCandidateBatchAssignment& prior = outputAssignments[current[j]];
                    prior.status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
                    prior.fallbackReason = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
                    prior.batchIndex = -1;
                    prior.batchCandidateIndex = -1;
                    plan.fallbackCandidates++;
                    plan.underfilledCpuCandidates++;
                    plan.fallbackCells += prior.totalCells;
                }
            } else {
                if (batchCount >= outputBatchCapacity || outputBatches == nullptr) {
                    plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
                    return FwbwGpuStatus::BufferTooSmall;
                }
                FwbwGpuCandidateBatchInfo& batch = outputBatches[batchCount];
                clearCandidateBatchInfo(batch, batchCount);
                batch.candidateCount = static_cast<int32_t>(current.size());
                batch.totalCells = currentCells;
                for (size_t j = 0; j < current.size(); ++j) {
                    FwbwGpuCandidateBatchAssignment& prior = outputAssignments[current[j]];
                    prior.batchIndex = batchCount;
                    prior.batchCandidateIndex = static_cast<int32_t>(j);
                    prior.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
                    prior.fallbackReason = static_cast<int32_t>(FwbwGpuStatus::Ok);
                    batch.firstOriginalIndex = batch.firstOriginalIndex < 0 ? prior.originalIndex : std::min(batch.firstOriginalIndex, prior.originalIndex);
                    batch.lastOriginalIndex = std::max(batch.lastOriginalIndex, prior.originalIndex);
                    batch.minCandidateCells = std::min(batch.minCandidateCells, prior.totalCells);
                    batch.maxCandidateCells = std::max(batch.maxCandidateCells, prior.totalCells);
                    if (prior.bucket >= 0 && prior.bucket < FWBW_GPU_BUCKET_COUNT) {
                        batch.bucketCounts[prior.bucket]++;
                    }
                }
                int32_t dominantBucket = 0;
                for (int32_t b = 1; b < FWBW_GPU_BUCKET_COUNT; ++b) {
                    if (batch.bucketCounts[b] > batch.bucketCounts[dominantBucket]) {
                        dominantBucket = b;
                    }
                }
                batch.dominantBucket = dominantBucket;
                plan.eligibleCandidates += batch.candidateCount;
                plan.assignedCells += batch.totalCells;
                plan.minBatchCells = std::min(plan.minBatchCells, batch.totalCells);
                plan.maxBatchCells = std::max(plan.maxBatchCells, batch.totalCells);
                ++batchCount;
            }
            current.clear();
            currentCells = 0;
        }

        if (current.empty()) {
            currentCells = cells;
        } else {
            checkedAdd(currentCells, cells, currentCells);
        }
        current.push_back(i);
    }

    if (!current.empty()) {
        if (static_cast<int32_t>(current.size()) < config.minPairsForGpu &&
                !(config.allowTinySingletonGpu != 0 &&
                  current.size() == 1 &&
                  outputAssignments[current[0]].bucket == static_cast<int32_t>(FwbwGpuBucket::Tiny))) {
            for (size_t j = 0; j < current.size(); ++j) {
                FwbwGpuCandidateBatchAssignment& prior = outputAssignments[current[j]];
                prior.status = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
                prior.fallbackReason = static_cast<int32_t>(FwbwGpuStatus::UnsupportedMode);
                prior.batchIndex = -1;
                prior.batchCandidateIndex = -1;
                plan.fallbackCandidates++;
                plan.underfilledCpuCandidates++;
                plan.fallbackCells += prior.totalCells;
            }
        } else {
            if (batchCount >= outputBatchCapacity || outputBatches == nullptr) {
                plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
                return FwbwGpuStatus::BufferTooSmall;
            }
            FwbwGpuCandidateBatchInfo& batch = outputBatches[batchCount];
            clearCandidateBatchInfo(batch, batchCount);
            batch.candidateCount = static_cast<int32_t>(current.size());
            batch.totalCells = currentCells;
            for (size_t j = 0; j < current.size(); ++j) {
                FwbwGpuCandidateBatchAssignment& prior = outputAssignments[current[j]];
                prior.batchIndex = batchCount;
                prior.batchCandidateIndex = static_cast<int32_t>(j);
                prior.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
                prior.fallbackReason = static_cast<int32_t>(FwbwGpuStatus::Ok);
                batch.firstOriginalIndex = batch.firstOriginalIndex < 0 ? prior.originalIndex : std::min(batch.firstOriginalIndex, prior.originalIndex);
                batch.lastOriginalIndex = std::max(batch.lastOriginalIndex, prior.originalIndex);
                batch.minCandidateCells = std::min(batch.minCandidateCells, prior.totalCells);
                batch.maxCandidateCells = std::max(batch.maxCandidateCells, prior.totalCells);
                if (prior.bucket >= 0 && prior.bucket < FWBW_GPU_BUCKET_COUNT) {
                    batch.bucketCounts[prior.bucket]++;
                }
            }
            int32_t dominantBucket = 0;
            for (int32_t b = 1; b < FWBW_GPU_BUCKET_COUNT; ++b) {
                if (batch.bucketCounts[b] > batch.bucketCounts[dominantBucket]) {
                    dominantBucket = b;
                }
            }
            batch.dominantBucket = dominantBucket;
            plan.eligibleCandidates += batch.candidateCount;
            plan.assignedCells += batch.totalCells;
            plan.minBatchCells = std::min(plan.minBatchCells, batch.totalCells);
            plan.maxBatchCells = std::max(plan.maxBatchCells, batch.totalCells);
            ++batchCount;
        }
    }

    plan.batchCount = batchCount;
    if (plan.minBatchCells == FWBW_GPU_UNKNOWN_CELL_COUNT) {
        plan.minBatchCells = 0;
    }
    plan.status = static_cast<int32_t>(hardStatus);
    return hardStatus;
}

FwbwGpuDbResidencyConfig defaultFwbwGpuDbResidencyConfig() {
    FwbwGpuDbResidencyConfig config;
    config.memoryBudgetPermille = 650;
    config.memoryReserveBytes = 512ULL * 1024ULL * 1024ULL;
    config.paddedResidueAlignment = 32;
    config.paddedEntryAlignment = 8;
    config.paddedFeatureAlignment = 32;
    config.maxAutoPaddedOverheadPermille = 125;
    config.repeatedSearchCount = 1;
    config.serverModeRequested = 0;
    config.planIdSeed = 0;
    config.cacheGenerationStart = 1;
    return config;
}

const char* fwbwGpuDbResidencyLayoutModeName(FwbwGpuDbResidencyLayoutMode mode) {
    switch (mode) {
        case FwbwGpuDbResidencyLayoutMode::Compact: return "compact";
        case FwbwGpuDbResidencyLayoutMode::Padded: return "padded";
        case FwbwGpuDbResidencyLayoutMode::Auto: return "auto";
    }
    return "unknown";
}

const char* fwbwGpuDbResidencyFallbackReasonName(FwbwGpuDbResidencyFallbackReason reason) {
    switch (reason) {
        case FwbwGpuDbResidencyFallbackReason::None: return "none";
        case FwbwGpuDbResidencyFallbackReason::InvalidDatabase: return "invalid-database";
        case FwbwGpuDbResidencyFallbackReason::InvalidDevice: return "invalid-device";
        case FwbwGpuDbResidencyFallbackReason::NoSelectedDevice: return "no-selected-device";
        case FwbwGpuDbResidencyFallbackReason::BufferTooSmall: return "buffer-too-small";
        case FwbwGpuDbResidencyFallbackReason::BudgetTooSmall: return "budget-too-small";
        case FwbwGpuDbResidencyFallbackReason::LayoutTooLarge: return "layout-too-large";
        case FwbwGpuDbResidencyFallbackReason::UnsupportedLayout: return "unsupported-layout";
        case FwbwGpuDbResidencyFallbackReason::ServerModeDeferred: return "server-mode-deferred";
    }
    return "unknown";
}

FwbwGpuStatus estimateFwbwGpuDbResidencyInput(
    int32_t databaseId,
    uint64_t totalResidues,
    uint64_t totalEntries,
    uint64_t totalFeatureValues,
    uint64_t structureCoordinateBytes,
    uint64_t sequenceProfileBytes,
    uint64_t featureBytes,
    uint64_t scoreMatrixSupportBytes,
    uint64_t alignmentMetadataBytes,
    FwbwGpuDbResidencyLayoutMode layoutMode,
    FwbwGpuDbResidencyInput* outputInput
) {
    if (outputInput == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearDbResidencyInput(*outputInput, FwbwGpuStatus::InvalidInput);
    outputInput->databaseId = databaseId;
    outputInput->totalResidues = totalResidues;
    outputInput->totalEntries = totalEntries;
    outputInput->totalFeatureValues = totalFeatureValues;
    outputInput->structureCoordinateBytes = structureCoordinateBytes;
    outputInput->sequenceProfileBytes = sequenceProfileBytes;
    outputInput->featureBytes = featureBytes;
    outputInput->scoreMatrixSupportBytes = scoreMatrixSupportBytes;
    outputInput->alignmentMetadataBytes = alignmentMetadataBytes;
    outputInput->scoreMatrixSupportPresent = scoreMatrixSupportBytes != 0 ? 1 : 0;
    outputInput->layoutMode = static_cast<int32_t>(layoutMode);

    uint64_t compactBytes = 0;
    const FwbwGpuStatus status = validateDbResidencyInput(*outputInput, compactBytes);
    outputInput->compactBytes = compactBytes;
    outputInput->status = static_cast<int32_t>(status);
    return status;
}

FwbwGpuStatus buildFwbwGpuDbResidencyDevicesFromSelection(
    const FwbwGpuDeviceDiscovery& discovery,
    const FwbwGpuDeviceSelection& selection,
    const FwbwGpuDbResidencyConfig& inputConfig,
    FwbwGpuDbResidencyDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
) {
    if (outputDeviceCount == nullptr || outputCapacity < 0 ||
        (outputCapacity > 0 && outputDevices == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputDeviceCount = 0;
    const FwbwGpuStatus discoveryStatus = static_cast<FwbwGpuStatus>(discovery.status);
    if (discoveryStatus != FwbwGpuStatus::Ok) {
        return discoveryStatus;
    }
    const FwbwGpuStatus selectionStatus = static_cast<FwbwGpuStatus>(selection.status);
    if (selectionStatus != FwbwGpuStatus::Ok) {
        return selectionStatus;
    }
    if (selection.selectedDeviceCount <= 0) {
        return FwbwGpuStatus::CudaUnavailable;
    }
    if (outputCapacity < selection.selectedDeviceCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }

    const FwbwGpuDbResidencyConfig config = normalizeDbResidencyConfig(inputConfig);
    for (int32_t i = 0; i < selection.selectedDeviceCount; ++i) {
        const int32_t selectedDeviceId = selection.deviceIds[i];
        const FwbwGpuDeviceProperties* properties = nullptr;
        for (int32_t j = 0; j < discovery.storedDeviceCount; ++j) {
            if (discovery.devices[j].deviceId == selectedDeviceId) {
                properties = &discovery.devices[j];
                break;
            }
        }
        if (properties == nullptr) {
            return FwbwGpuStatus::InvalidInput;
        }
        FwbwGpuDbResidencyDevice& device = outputDevices[i];
        clearDbResidencyDevice(device, selectedDeviceId, FwbwGpuStatus::Ok);
        device.runtimeDeviceCount = discovery.runtimeDeviceCount;
        device.selected = 1;
        device.simulated = 0;
        device.totalGlobalMemBytes = properties->totalGlobalMemBytes;
        device.memoryBudgetBytes = conservativeDbResidencyMemoryBudget(properties->totalGlobalMemBytes, config);
        device.multiprocessorCount = properties->multiprocessorCount;
        device.computeCapabilityMajor = properties->computeCapabilityMajor;
        device.computeCapabilityMinor = properties->computeCapabilityMinor;
        if (device.memoryBudgetBytes == 0) {
            device.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            return FwbwGpuStatus::InvalidInput;
        }
        ++(*outputDeviceCount);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus buildFwbwGpuDbResidencyDevicesFromCandidateShards(
    const FwbwGpuCandidateShardDevice* shardDevices,
    int32_t shardDeviceCount,
    const FwbwGpuDbResidencyConfig& inputConfig,
    FwbwGpuDbResidencyDevice* outputDevices,
    int32_t outputCapacity,
    int32_t* outputDeviceCount
) {
    if (outputDeviceCount == nullptr || shardDeviceCount < 0 || outputCapacity < 0 ||
        (shardDeviceCount > 0 && shardDevices == nullptr) ||
        (outputCapacity > 0 && outputDevices == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputDeviceCount = 0;
    if (outputCapacity < shardDeviceCount) {
        return FwbwGpuStatus::BufferTooSmall;
    }

    const FwbwGpuDbResidencyConfig config = normalizeDbResidencyConfig(inputConfig);
    for (int32_t i = 0; i < shardDeviceCount; ++i) {
        const FwbwGpuCandidateShardDevice& shardDevice = shardDevices[i];
        FwbwGpuDbResidencyDevice& device = outputDevices[i];
        clearDbResidencyDevice(device, shardDevice.deviceId, static_cast<FwbwGpuStatus>(shardDevice.status));
        device.runtimeDeviceCount = shardDevice.runtimeDeviceCount;
        device.selected = shardDevice.selected;
        device.simulated = shardDevice.simulated;
        device.totalGlobalMemBytes = shardDevice.totalGlobalMemBytes;
        device.candidateShardBudgetBytes = shardDevice.memoryBudgetBytes;
        device.memoryBudgetBytes = shardDevice.memoryBudgetBytes != 0
            ? shardDevice.memoryBudgetBytes
            : conservativeDbResidencyMemoryBudget(shardDevice.totalGlobalMemBytes, config);
        device.multiprocessorCount = shardDevice.multiprocessorCount;
        device.computeCapabilityMajor = shardDevice.computeCapabilityMajor;
        device.computeCapabilityMinor = shardDevice.computeCapabilityMinor;
        if (static_cast<FwbwGpuStatus>(device.status) == FwbwGpuStatus::Ok && device.memoryBudgetBytes == 0) {
            device.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        }
        ++(*outputDeviceCount);
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus planFwbwGpuDbResidency(
    const FwbwGpuDbResidencyInput* databases,
    int32_t databaseCount,
    const FwbwGpuDbResidencyDevice* devices,
    int32_t deviceCount,
    const FwbwGpuDbResidencyConfig& inputConfig,
    FwbwGpuDbResidencyChunk* outputChunks,
    int32_t outputChunkCapacity,
    FwbwGpuDbResidencyDevicePlan* outputDevicePlans,
    int32_t outputDevicePlanCapacity,
    FwbwGpuDbResidencyPlan* outputPlan
) {
    if (outputPlan == nullptr || databaseCount < 0 || deviceCount < 0 ||
        outputChunkCapacity < 0 || outputDevicePlanCapacity < 0 ||
        (databaseCount > 0 && databases == nullptr) ||
        (deviceCount > 0 && devices == nullptr) ||
        (outputChunkCapacity > 0 && outputChunks == nullptr) ||
        (outputDevicePlanCapacity > 0 && outputDevicePlans == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }

    const FwbwGpuDbResidencyConfig config = normalizeDbResidencyConfig(inputConfig);
    FwbwGpuDbResidencyPlan& plan = *outputPlan;
    clearDbResidencyPlan(plan, FwbwGpuStatus::Ok, FwbwGpuDbResidencyFallbackReason::None);
    plan.databaseCount = databaseCount;
    plan.serverModeRequested = config.serverModeRequested != 0 ? 1 : 0;
    plan.serverModeScaffoldingOnly = config.serverModeRequested != 0 ? 1 : 0;
    plan.planId = computeDbResidencyPlanId(databases, databaseCount, devices, deviceCount, config);
    if (config.serverModeRequested != 0) {
        copyFixedString(
            plan.notes,
            FWBW_GPU_DB_RESIDENCY_NOTE_CAPACITY,
            "V9.3 db_residency_server_mode_scaffold_only; serverModeEnabled=0 production_dispatch_unchanged"
        );
    }

    struct PlannerDevice {
        FwbwGpuDbResidencyDevice device;
        FwbwGpuDbResidencyDevicePlan plan;
    };

    std::vector<PlannerDevice> plannerDevices;
    plannerDevices.reserve(static_cast<size_t>(deviceCount));
    FwbwGpuStatus deviceHardStatus = FwbwGpuStatus::Ok;
    for (int32_t i = 0; i < deviceCount; ++i) {
        const FwbwGpuDbResidencyDevice& inputDevice = devices[i];
        if (static_cast<FwbwGpuStatus>(inputDevice.status) != FwbwGpuStatus::Ok) {
            deviceHardStatus = static_cast<FwbwGpuStatus>(inputDevice.status);
            continue;
        }
        FwbwGpuDbResidencyDevice device = inputDevice;
        if (device.memoryBudgetBytes == 0 && device.totalGlobalMemBytes != 0) {
            device.memoryBudgetBytes = conservativeDbResidencyMemoryBudget(device.totalGlobalMemBytes, config);
        }
        if (device.memoryBudgetBytes == 0) {
            deviceHardStatus = FwbwGpuStatus::InvalidInput;
            continue;
        }
        PlannerDevice plannerDevice;
        plannerDevice.device = device;
        const uint64_t cacheGeneration =
            config.cacheGenerationStart + static_cast<uint64_t>(plannerDevices.size());
        clearDbResidencyDevicePlan(
            plannerDevice.plan,
            device.deviceId,
            FwbwGpuStatus::Ok,
            FwbwGpuDbResidencyFallbackReason::None
        );
        plannerDevice.plan.selected = device.selected;
        plannerDevice.plan.simulated = device.simulated;
        plannerDevice.plan.memoryBudgetBytes = device.memoryBudgetBytes;
        plannerDevice.plan.cacheGeneration = cacheGeneration;
        plannerDevice.plan.planId = plan.planId;
        plannerDevices.push_back(plannerDevice);
    }

    if (outputDevicePlanCapacity < static_cast<int32_t>(plannerDevices.size())) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::BufferTooSmall);
        plan.fallbackReason = static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::BufferTooSmall);
        return FwbwGpuStatus::BufferTooSmall;
    }

    if (databaseCount == 0) {
        plan.deviceCount = static_cast<int32_t>(plannerDevices.size());
        for (size_t i = 0; i < plannerDevices.size(); ++i) {
            outputDevicePlans[i] = plannerDevices[i].plan;
        }
        return FwbwGpuStatus::Ok;
    }

    if (plannerDevices.empty()) {
        for (int32_t dbIndex = 0; dbIndex < databaseCount; ++dbIndex) {
            FwbwGpuDbResidencyChunk chunk;
            clearDbResidencyChunk(chunk, FwbwGpuStatus::CudaUnavailable, FwbwGpuDbResidencyFallbackReason::NoSelectedDevice);
            chunk.databaseId = databases[dbIndex].databaseId;
            FwbwGpuStatus appendStatus = appendDbResidencyChunk(outputChunks, outputChunkCapacity, plan, chunk);
            if (appendStatus != FwbwGpuStatus::Ok) {
                return appendStatus;
            }
        }
        plan.fallbackDatabases = databaseCount;
        plan.status = static_cast<int32_t>(deviceHardStatus == FwbwGpuStatus::Ok ? FwbwGpuStatus::CudaUnavailable : deviceHardStatus);
        plan.fallbackReason = static_cast<int32_t>(
            deviceHardStatus == FwbwGpuStatus::Ok ? FwbwGpuDbResidencyFallbackReason::NoSelectedDevice :
                                                     FwbwGpuDbResidencyFallbackReason::InvalidDevice
        );
        return static_cast<FwbwGpuStatus>(plan.status);
    }

    FwbwGpuStatus hardStatus = FwbwGpuStatus::Ok;
    for (int32_t dbIndex = 0; dbIndex < databaseCount; ++dbIndex) {
        const FwbwGpuDbResidencyInput& db = databases[dbIndex];
        uint64_t compactBytes = 0;
        FwbwGpuStatus dbStatus = validateDbResidencyInput(db, compactBytes);
        if (dbStatus != FwbwGpuStatus::Ok) {
            FwbwGpuDbResidencyChunk chunk;
            clearDbResidencyChunk(chunk, dbStatus, FwbwGpuDbResidencyFallbackReason::InvalidDatabase);
            chunk.databaseId = db.databaseId;
            FwbwGpuStatus appendStatus = appendDbResidencyChunk(outputChunks, outputChunkCapacity, plan, chunk);
            if (appendStatus != FwbwGpuStatus::Ok) {
                return appendStatus;
            }
            plan.fallbackDatabases++;
            if (dbStatus == FwbwGpuStatus::InvalidInput) {
                plan.invalidDatabases++;
                hardStatus = FwbwGpuStatus::InvalidInput;
            } else {
                plan.impossibleDatabases++;
            }
            continue;
        }

        DbResidencyByteEstimate wholeBytes;
        dbStatus = estimateDbResidencyWholeBytes(db, config, wholeBytes);
        if (dbStatus != FwbwGpuStatus::Ok) {
            FwbwGpuDbResidencyChunk chunk;
            clearDbResidencyChunk(chunk, dbStatus, FwbwGpuDbResidencyFallbackReason::LayoutTooLarge);
            chunk.databaseId = db.databaseId;
            FwbwGpuStatus appendStatus = appendDbResidencyChunk(outputChunks, outputChunkCapacity, plan, chunk);
            if (appendStatus != FwbwGpuStatus::Ok) {
                return appendStatus;
            }
            plan.fallbackDatabases++;
            plan.impossibleDatabases++;
            continue;
        }
        plan.totalCompactBytes = saturatingAddUint64(plan.totalCompactBytes, wholeBytes.compactBytes);
        plan.totalPaddedBytes = saturatingAddUint64(plan.totalPaddedBytes, wholeBytes.paddedBytes);

        for (size_t deviceIndex = 0; deviceIndex < plannerDevices.size(); ++deviceIndex) {
            PlannerDevice& plannerDevice = plannerDevices[deviceIndex];
            const FwbwGpuDbResidencyLayoutMode layout = chooseDbResidencyLayout(
                db,
                config,
                plannerDevice.device.memoryBudgetBytes,
                wholeBytes
            );
            const uint64_t wholeSelectedBytes = dbResidencySelectedBytes(wholeBytes, layout);
            const uint64_t cacheGeneration = plannerDevice.plan.cacheGeneration;

            if (wholeSelectedBytes <= plannerDevice.device.memoryBudgetBytes) {
                FwbwGpuDbResidencyChunk chunk;
                dbStatus = makeDbResidencyChunkForRange(
                    db,
                    config,
                    plannerDevice.device,
                    layout,
                    0,
                    db.totalResidues,
                    plannerDevice.plan.chunkCount,
                    0,
                    1,
                    cacheGeneration,
                    plan.planId,
                    chunk
                );
                if (dbStatus != FwbwGpuStatus::Ok || chunk.residentBytes > plannerDevice.device.memoryBudgetBytes) {
                    clearDbResidencyChunk(chunk, dbStatus, FwbwGpuDbResidencyFallbackReason::LayoutTooLarge);
                    chunk.databaseId = db.databaseId;
                    chunk.deviceId = plannerDevice.device.deviceId;
                    chunk.memoryBudgetBytes = plannerDevice.device.memoryBudgetBytes;
                }
                FwbwGpuStatus appendStatus = appendDbResidencyChunk(outputChunks, outputChunkCapacity, plan, chunk);
                if (appendStatus != FwbwGpuStatus::Ok) {
                    return appendStatus;
                }
                if (static_cast<FwbwGpuStatus>(chunk.status) == FwbwGpuStatus::Ok) {
                    plannerDevice.plan.chunkCount++;
                    plannerDevice.plan.residentDatabaseCount++;
                    plannerDevice.plan.maxResidentBytes = std::max(plannerDevice.plan.maxResidentBytes, chunk.residentBytes);
                    plannerDevice.plan.firstUseTransferBytes = saturatingAddUint64(plannerDevice.plan.firstUseTransferBytes, chunk.firstUseTransferBytes);
                    plannerDevice.plan.repeatedSearchAvoidedTransferBytes =
                        saturatingAddUint64(plannerDevice.plan.repeatedSearchAvoidedTransferBytes, chunk.repeatedSearchAvoidedTransferBytes);
                    plan.residentChunks++;
                    if (layout == FwbwGpuDbResidencyLayoutMode::Padded) {
                        plan.paddedChunks++;
                    } else {
                        plan.compactChunks++;
                    }
                    plan.maxResidentBytes = std::max(plan.maxResidentBytes, chunk.residentBytes);
                    plan.firstUseTransferBytes = saturatingAddUint64(plan.firstUseTransferBytes, chunk.firstUseTransferBytes);
                    plan.repeatedSearchAvoidedTransferBytes =
                        saturatingAddUint64(plan.repeatedSearchAvoidedTransferBytes, chunk.repeatedSearchAvoidedTransferBytes);
                } else {
                    plannerDevice.plan.fallbackDatabaseCount++;
                    plannerDevice.plan.status = chunk.status;
                    plannerDevice.plan.fallbackReason = chunk.fallbackReason;
                    plan.fallbackDatabases++;
                    plan.impossibleDatabases++;
                }
                continue;
            }

            std::vector<FwbwGpuDbResidencyChunk> chunksForDb;
            uint64_t residueBegin = 0;
            bool impossible = false;
            while (residueBegin < db.totalResidues) {
                uint64_t low = residueBegin + 1ULL;
                uint64_t high = db.totalResidues;
                uint64_t best = 0;
                while (low <= high) {
                    const uint64_t mid = low + (high - low) / 2ULL;
                    FwbwGpuDbResidencyChunk probe;
                    FwbwGpuStatus probeStatus = makeDbResidencyChunkForRange(
                        db,
                        config,
                        plannerDevice.device,
                        layout,
                        residueBegin,
                        mid,
                        0,
                        0,
                        0,
                        cacheGeneration,
                        plan.planId,
                        probe
                    );
                    if (probeStatus == FwbwGpuStatus::Ok && probe.residentBytes <= plannerDevice.device.memoryBudgetBytes) {
                        best = mid;
                        if (mid == db.totalResidues) {
                            break;
                        }
                        low = mid + 1ULL;
                    } else {
                        if (mid == 0) {
                            break;
                        }
                        high = mid - 1ULL;
                    }
                }
                if (best <= residueBegin) {
                    impossible = true;
                    break;
                }
                FwbwGpuDbResidencyChunk chunk;
                dbStatus = makeDbResidencyChunkForRange(
                    db,
                    config,
                    plannerDevice.device,
                    layout,
                    residueBegin,
                    best,
                    plannerDevice.plan.chunkCount + static_cast<int32_t>(chunksForDb.size()),
                    static_cast<int32_t>(chunksForDb.size()),
                    0,
                    cacheGeneration,
                    plan.planId,
                    chunk
                );
                if (dbStatus != FwbwGpuStatus::Ok || chunk.residentBytes > plannerDevice.device.memoryBudgetBytes) {
                    impossible = true;
                    break;
                }
                chunksForDb.push_back(chunk);
                residueBegin = best;
            }

            if (impossible || chunksForDb.empty()) {
                FwbwGpuDbResidencyChunk chunk;
                clearDbResidencyChunk(chunk, FwbwGpuStatus::TooLargeForGpu, FwbwGpuDbResidencyFallbackReason::BudgetTooSmall);
                chunk.databaseId = db.databaseId;
                chunk.deviceId = plannerDevice.device.deviceId;
                chunk.layoutMode = static_cast<int32_t>(layout);
                chunk.memoryBudgetBytes = plannerDevice.device.memoryBudgetBytes;
                FwbwGpuStatus appendStatus = appendDbResidencyChunk(outputChunks, outputChunkCapacity, plan, chunk);
                if (appendStatus != FwbwGpuStatus::Ok) {
                    return appendStatus;
                }
                plannerDevice.plan.fallbackDatabaseCount++;
                plannerDevice.plan.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
                plannerDevice.plan.fallbackReason = static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::BudgetTooSmall);
                plan.fallbackDatabases++;
                plan.impossibleDatabases++;
                continue;
            }

            const int32_t chunkCountForDb = static_cast<int32_t>(chunksForDb.size());
            for (int32_t chunkIndex = 0; chunkIndex < chunkCountForDb; ++chunkIndex) {
                chunksForDb[chunkIndex].databaseChunkCount = chunkCountForDb;
                FwbwGpuStatus appendStatus = appendDbResidencyChunk(
                    outputChunks,
                    outputChunkCapacity,
                    plan,
                    chunksForDb[static_cast<size_t>(chunkIndex)]
                );
                if (appendStatus != FwbwGpuStatus::Ok) {
                    return appendStatus;
                }
                const FwbwGpuDbResidencyChunk& chunk = chunksForDb[static_cast<size_t>(chunkIndex)];
                plannerDevice.plan.chunkCount++;
                plannerDevice.plan.maxResidentBytes = std::max(plannerDevice.plan.maxResidentBytes, chunk.residentBytes);
                plannerDevice.plan.firstUseTransferBytes = saturatingAddUint64(plannerDevice.plan.firstUseTransferBytes, chunk.firstUseTransferBytes);
                plannerDevice.plan.repeatedSearchAvoidedTransferBytes =
                    saturatingAddUint64(plannerDevice.plan.repeatedSearchAvoidedTransferBytes, chunk.repeatedSearchAvoidedTransferBytes);
                plan.residentChunks++;
                if (layout == FwbwGpuDbResidencyLayoutMode::Padded) {
                    plan.paddedChunks++;
                } else {
                    plan.compactChunks++;
                }
                plan.maxResidentBytes = std::max(plan.maxResidentBytes, chunk.residentBytes);
                plan.firstUseTransferBytes = saturatingAddUint64(plan.firstUseTransferBytes, chunk.firstUseTransferBytes);
                plan.repeatedSearchAvoidedTransferBytes =
                    saturatingAddUint64(plan.repeatedSearchAvoidedTransferBytes, chunk.repeatedSearchAvoidedTransferBytes);
            }
            plannerDevice.plan.residentDatabaseCount++;
            plannerDevice.plan.chunkedDatabaseCount++;
            plan.chunkedDatabases++;
        }
    }

    plan.deviceCount = static_cast<int32_t>(plannerDevices.size());
    for (size_t i = 0; i < plannerDevices.size(); ++i) {
        outputDevicePlans[i] = plannerDevices[i].plan;
    }
    plan.status = static_cast<int32_t>(hardStatus);
    if (hardStatus != FwbwGpuStatus::Ok && plan.fallbackReason == static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::None)) {
        plan.fallbackReason = static_cast<int32_t>(FwbwGpuDbResidencyFallbackReason::InvalidDatabase);
    }
    return hardStatus;
}

FwbwGpuStatus configureFwbwGpuIntegrationFromCli(
    const char* fwbwGpu,
    const char* fwbwGpuMode,
    const char* fwbwGpuBacktrace,
    uint64_t maxCellsPerPair,
    uint64_t maxCellsPerBatch,
    const char* fwbwGpuPrecision,
    int32_t debug,
    int32_t fallback,
    FwbwGpuIntegrationConfig* outputConfig
) {
    if (outputConfig == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuIntegrationConfig config = defaultFwbwGpuIntegrationConfig();

    FwbwGpuIntegrationMode integrationMode = FwbwGpuIntegrationMode::Off;
    FwbwGpuIntegrationComputeMode computeMode = FwbwGpuIntegrationComputeMode::Auto;
    FwbwGpuIntegrationBacktraceMode backtraceMode = FwbwGpuIntegrationBacktraceMode::Cpu;
    FwbwGpuIntegrationPrecision precision = FwbwGpuIntegrationPrecision::Fp32;
    if (!parseIntegrationMode(fwbwGpu, integrationMode) ||
        !parseIntegrationComputeMode(fwbwGpuMode, computeMode) ||
        !parseIntegrationBacktraceMode(fwbwGpuBacktrace, backtraceMode) ||
        !parseIntegrationPrecision(fwbwGpuPrecision, precision) ||
        debug < 0 || debug > 1 || fallback < 0 || fallback > 1) {
        *outputConfig = config;
        return FwbwGpuStatus::InvalidInput;
    }

    config.integrationMode = static_cast<int32_t>(integrationMode);
    config.computeMode = static_cast<int32_t>(computeMode);
    config.backtraceMode = static_cast<int32_t>(backtraceMode);
    config.precision = static_cast<int32_t>(precision);
    config.debug = debug;
    config.fallback = fallback;
    if (maxCellsPerPair != 0) {
        config.maxCellsPerPair = maxCellsPerPair;
    }
    if (maxCellsPerBatch != 0) {
        config.maxCellsPerBatch = maxCellsPerBatch;
    }
    if (config.maxCellsPerPair == 0 || config.maxCellsPerBatch == 0 ||
        config.maxCellsPerBatch < config.maxCellsPerPair) {
        *outputConfig = config;
        return FwbwGpuStatus::InvalidInput;
    }
    *outputConfig = config;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus decideFwbwGpuPipelineIntegration(
    const FwbwGpuIntegrationConfig& config,
    const FwbwGpuPipelineEntryPointInfo& entryPoint,
    uint64_t candidateCells,
    FwbwGpuIntegrationDecision* outputDecision
) {
    if (outputDecision == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuIntegrationDecision decision;
    std::memset(&decision, 0, sizeof(decision));
    decision.requestedMode = config.integrationMode;
    decision.gpuAvailable = isFwbwGpuAvailable() ? 1 : 0;
    decision.cpuPathGuaranteed = 1;
    decision.defaultUnchanged = 1;
    decision.candidateCells = candidateCells;
    setIntegrationDecision(decision, FwbwGpuStatus::Ok, FwbwGpuIntegrationFallbackReason::None, "none");

    const FwbwGpuIntegrationMode mode = static_cast<FwbwGpuIntegrationMode>(config.integrationMode);
    if (mode == FwbwGpuIntegrationMode::Off) {
        setIntegrationDecision(decision, FwbwGpuStatus::Ok, FwbwGpuIntegrationFallbackReason::DisabledByOption, "disabled_by_option_cpu_path");
        *outputDecision = decision;
        return FwbwGpuStatus::Ok;
    }

    FwbwGpuIntegrationFallbackReason fallbackReason = FwbwGpuIntegrationFallbackReason::None;
    const char* reasonText = "production_gpu_dispatch_enabled";
    if (decision.gpuAvailable == 0) {
        fallbackReason = FwbwGpuIntegrationFallbackReason::CudaUnavailable;
        reasonText = "cuda_unavailable";
    } else if (config.backtraceMode == static_cast<int32_t>(FwbwGpuIntegrationBacktraceMode::Gpu)) {
        fallbackReason = FwbwGpuIntegrationFallbackReason::GpuBacktraceNotReady;
        reasonText = "gpu_backtrace_not_pipeline_ready";
    } else if (config.precision == static_cast<int32_t>(FwbwGpuIntegrationPrecision::Mixed)) {
        fallbackReason = FwbwGpuIntegrationFallbackReason::MixedPrecisionNotReady;
        reasonText = "mixed_precision_not_pipeline_ready";
    } else if (candidateCells != 0 && candidateCells > config.maxCellsPerPair) {
        fallbackReason = FwbwGpuIntegrationFallbackReason::PairTooLarge;
        reasonText = "candidate_exceeds_fwbw_gpu_max_cells";
    } else if (entryPoint.productionHookEnabled == 0) {
        fallbackReason = FwbwGpuIntegrationFallbackReason::ResultMergeDeferred;
        reasonText = "production_result_merge_deferred_to_v8_3";
    }

    if (fallbackReason == FwbwGpuIntegrationFallbackReason::None) {
        decision.gpuEnabled = 1;
        decision.eligible = 1;
        decision.fallbackUsed = 0;
        decision.cpuPathGuaranteed = config.fallback != 0 ? 1 : 0;
        setIntegrationDecision(decision, FwbwGpuStatus::Ok, FwbwGpuIntegrationFallbackReason::None, reasonText);
        *outputDecision = decision;
        return FwbwGpuStatus::Ok;
    }

    const bool fallbackAllowed = config.fallback != 0;
    decision.gpuEnabled = 0;
    decision.eligible = 0;
    decision.fallbackUsed = fallbackAllowed ? 1 : 0;
    decision.cpuPathGuaranteed = fallbackAllowed ? 1 : 0;
    const FwbwGpuStatus status = fallbackAllowed ? FwbwGpuStatus::Ok : FwbwGpuStatus::UnsupportedMode;
    setIntegrationDecision(decision, status, fallbackReason, reasonText);
    *outputDecision = decision;
    return status;
}

FwbwGpuStatus mapFwbwCpuAlignmentToPipelineResultFields(
    const FwbwGpuPipelineCpuResultMapInput& input,
    FwbwGpuPipelineResultFields* outputFields
) {
    if (outputFields == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearPipelineResultFields(*outputFields, FwbwGpuPipelineResultSource::CpuFallback, FwbwGpuStatus::Ok);
    outputFields->inputIndex = input.inputIndex;
    outputFields->targetKey = input.targetKey;
    outputFields->queryLen = input.queryLen;
    outputFields->targetLen = input.targetLen;
    outputFields->accepted = input.accepted != 0 ? 1 : 0;
    outputFields->score1 = input.score1;
    outputFields->score2 = input.score2;
    outputFields->score = pipelineScoreCast(input.score2);
    outputFields->qcov = input.qcov;
    outputFields->dbcov = input.dbcov;
    outputFields->seqId = input.seqId;
    outputFields->evalue = input.evalue;
    outputFields->alnLength = input.cigarLen;
    outputFields->qStartPos = input.qStartPos;
    outputFields->qEndPos = input.qEndPos;
    outputFields->dbStartPos = input.dbStartPos;
    outputFields->dbEndPos = input.dbEndPos;
    outputFields->identicalAACnt = input.identicalAACnt;
    outputFields->cigarLen = input.cigarLen;
    outputFields->fwbwResult.pairId = input.inputIndex;
    outputFields->fwbwResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputFields->fwbwResult.maxP = input.score1;
    outputFields->fwbwResult.maxZm = 0.0f;
    outputFields->fwbwResult.sumExp = 0.0f;
    outputFields->macResult.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputFields->macResult.posteriorMax = input.score1;
    outputFields->macResult.score = input.score2;
    outputFields->macResult.qStart = input.qStartPos;
    outputFields->macResult.qEnd = input.qEndPos;
    outputFields->macResult.tStart = input.dbStartPos;
    outputFields->macResult.tEnd = input.dbEndPos;
    finalizePipelineFields(*outputFields);
    return outputFields->outputCompatible != 0 ? FwbwGpuStatus::Ok : FwbwGpuStatus::InvalidInput;
}

FwbwGpuStatus mapFwbwGpuPrototypeToPipelineResultFields(
    const FwbwGpuPipelineGpuResultMapInput& input,
    FwbwGpuPipelineResultFields* outputFields
) {
    if (outputFields == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = static_cast<FwbwGpuStatus>(input.fwbwResult.status);
    if (status == FwbwGpuStatus::Ok) {
        status = static_cast<FwbwGpuStatus>(input.macResult.status);
    }
    clearPipelineResultFields(*outputFields, FwbwGpuPipelineResultSource::GpuPrototype, status);
    outputFields->inputIndex = input.inputIndex;
    outputFields->targetKey = input.targetKey;
    outputFields->queryLen = input.queryLen;
    outputFields->targetLen = input.targetLen;
    outputFields->accepted = input.accepted != 0 ? 1 : 0;
    outputFields->score1 = input.macResult.posteriorMax;
    outputFields->score2 = input.macResult.score;
    outputFields->score = pipelineScoreCast(input.macResult.score);
    outputFields->qcov = input.qcov;
    outputFields->dbcov = input.dbcov;
    outputFields->seqId = input.seqId;
    outputFields->evalue = input.evalue;
    outputFields->alnLength = input.cigarLen;
    outputFields->qStartPos = input.macResult.qStart;
    outputFields->qEndPos = input.macResult.qEnd;
    outputFields->dbStartPos = input.macResult.tStart;
    outputFields->dbEndPos = input.macResult.tEnd;
    outputFields->identicalAACnt = input.identicalAACnt;
    outputFields->cigarLen = input.cigarLen;
    outputFields->fwbwResult = input.fwbwResult;
    outputFields->macResult = input.macResult;
    outputFields->status = static_cast<int32_t>(status);
    outputFields->fwbwResult.status = input.fwbwResult.status;
    outputFields->macResult.status = input.macResult.status;
    finalizePipelineFields(*outputFields);
    return outputFields->outputCompatible != 0 ? FwbwGpuStatus::Ok : status;
}

FwbwGpuStatus mergeFwbwGpuPipelineResultFieldsForTest(
    const FwbwGpuPipelineMergeCandidate* candidates,
    int32_t candidateCount,
    FwbwGpuPipelineResultFields* outputFields,
    int32_t outputCapacity,
    FwbwGpuPipelineMergeStats* outputStats
) {
    FwbwGpuPipelineMergeStats localStats;
    FwbwGpuPipelineMergeStats& stats = outputStats != nullptr ? *outputStats : localStats;
    clearPipelineMergeStats(stats, FwbwGpuStatus::InvalidInput);
    if (candidateCount < 0 || outputCapacity < 0 ||
        (candidateCount > 0 && candidates == nullptr) ||
        (outputCapacity > 0 && outputFields == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }
    stats.inputCandidates = candidateCount;

    std::vector<FwbwGpuPipelineResultFields> selected;
    selected.reserve(static_cast<size_t>(candidateCount));
    for (int32_t i = 0; i < candidateCount; ++i) {
        const FwbwGpuPipelineMergeCandidate& candidate = candidates[i];
        const bool useGpu =
            candidate.preferGpu != 0 &&
            candidate.gpuFields.outputCompatible != 0 &&
            candidate.gpuFields.accepted != 0 &&
            candidate.gpuFields.status == static_cast<int32_t>(FwbwGpuStatus::Ok);
        const FwbwGpuPipelineResultFields& chosen = useGpu ? candidate.gpuFields : candidate.cpuFields;
        if (chosen.outputCompatible != 0 &&
            chosen.accepted != 0 &&
            chosen.status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            selected.push_back(chosen);
            if (useGpu) {
                stats.gpuSelected++;
            } else {
                stats.cpuFallbackSelected++;
            }
        } else {
            stats.rejectedCandidates++;
        }
    }

    std::sort(selected.begin(), selected.end(), comparePipelineResultFields);
    stats.outputResults = static_cast<int32_t>(selected.size());
    for (size_t i = 0; i < selected.size(); ++i) {
        const FwbwGpuPipelineResultFields& fields = selected[i];
        if (fields.productionComparatorCompatible == 0) { stats.productionComparatorCompatible = 0; }
        if (fields.evalueSemanticsPreserved == 0) { stats.evalueSemanticsPreserved = 0; }
        if (fields.bitscoreSemanticsPreserved == 0) { stats.bitscoreSemanticsPreserved = 0; }
        if (fields.lolScoreSemanticsPreserved == 0) { stats.lolScoreSemanticsPreserved = 0; }
        if (static_cast<int32_t>(i) < outputCapacity) {
            outputFields[i] = fields;
        }
    }

    const FwbwGpuStatus status = stats.outputResults <= outputCapacity
        ? FwbwGpuStatus::Ok
        : FwbwGpuStatus::BufferTooSmall;
    stats.status = static_cast<int32_t>(status);
    return status;
}

const char* fwbwGpuArchitecturePathName(FwbwGpuArchitecturePath path) {
    switch (path) {
        case FwbwGpuArchitecturePath::Generic: return "generic";
        case FwbwGpuArchitecturePath::Ampere: return "ampere";
        case FwbwGpuArchitecturePath::Ada: return "ada";
        case FwbwGpuArchitecturePath::HopperOptional: return "hopper-optional";
    }
    return "generic";
}

FwbwGpuStatus chooseFwbwGpuArchitecturePath(
    const FwbwGpuArchitectureInfo& info,
    const FwbwGpuArchitecturePolicy& policy,
    FwbwGpuArchitectureChoice* outputChoice
) {
    if (outputChoice == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearArchitectureChoice(*outputChoice, static_cast<FwbwGpuStatus>(info.status));
    outputChoice->dpxEligible = info.dpxEligible;
    outputChoice->dpxUsed = 0;
    outputChoice->defaultPathUnchanged = policy.preserveDefaultPath != 0 ? 1 : 0;

    if (info.status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
        outputChoice->selectedPath = static_cast<int32_t>(FwbwGpuArchitecturePath::Generic);
        copyFixedString(outputChoice->selectedPathName, FWBW_GPU_ARCH_PATH_CAPACITY, fwbwGpuArchitecturePathName(FwbwGpuArchitecturePath::Generic));
        copyFixedString(outputChoice->notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "CUDA unavailable; architecture selector reports CPU-safe generic fallback");
        return static_cast<FwbwGpuStatus>(info.status);
    }

    FwbwGpuArchitecturePath selected = classifyFwbwGpuArchitecturePath(info.smMajor, info.smMinor);
    if (selected == FwbwGpuArchitecturePath::HopperOptional && policy.allowHopperDpxPrototype == 0) {
        selected = FwbwGpuArchitecturePath::Generic;
    }
    outputChoice->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputChoice->selectedPath = static_cast<int32_t>(selected);
    copyFixedString(outputChoice->selectedPathName, FWBW_GPU_ARCH_PATH_CAPACITY, fwbwGpuArchitecturePathName(selected));

    if (policy.enablePrototypeHooks == 0) {
        copyFixedString(outputChoice->notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "prototype hooks disabled; default serial FwBw GPU path remains unchanged");
    } else if (info.dpxEligible != 0 && policy.allowHopperDpxPrototype != 0) {
        copyFixedString(outputChoice->notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "Hopper DPX eligible but current serial FwBw kernels do not use DPX");
    } else {
        copyFixedString(outputChoice->notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "architecture-specific prototype hook selected for reporting only; no production dispatch change");
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus detectFwbwGpuArchitecture(FwbwGpuArchitectureInfo* outputInfo) {
    if (outputInfo == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearArchitectureInfo(*outputInfo, FwbwGpuStatus::CudaUnavailable);

#ifndef HAVE_CUDA
    return FwbwGpuStatus::CudaUnavailable;
#else
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return FwbwGpuStatus::CudaUnavailable;
    }
    if (count <= 0) {
        return FwbwGpuStatus::CudaUnavailable;
    }

    int device = 0;
    err = cudaGetDevice(&device);
    if (err != cudaSuccess || device < 0 || device >= count) {
        cudaGetLastError();
        device = 0;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return FwbwGpuStatus::CudaUnavailable;
    }

    outputInfo->status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    outputInfo->cudaCompiled = 1;
    outputInfo->cudaDeviceAvailable = 1;
    outputInfo->deviceIndex = device;
    outputInfo->smMajor = prop.major;
    outputInfo->smMinor = prop.minor;
    outputInfo->warpSize = prop.warpSize;
    outputInfo->sharedMemPerBlock = static_cast<int32_t>(prop.sharedMemPerBlock);
    outputInfo->sharedMemPerMultiprocessor = static_cast<int32_t>(prop.sharedMemPerMultiprocessor);
    outputInfo->cooperativeLaunch = prop.cooperativeLaunch != 0 ? 1 : 0;
    outputInfo->dpxEligible = prop.major >= 9 ? 1 : 0;
    outputInfo->dpxUsed = 0;
    outputInfo->defaultPathUnchanged = 1;
    const FwbwGpuArchitecturePath selected = classifyFwbwGpuArchitecturePath(prop.major, prop.minor);
    outputInfo->selectedPath = static_cast<int32_t>(selected);
    copyFixedString(outputInfo->deviceName, FWBW_GPU_ARCH_TEXT_CAPACITY, prop.name);
    copyFixedString(outputInfo->selectedPathName, FWBW_GPU_ARCH_PATH_CAPACITY, fwbwGpuArchitecturePathName(selected));
    copyFixedString(outputInfo->compiledArchList, FWBW_GPU_ARCH_TEXT_CAPACITY, FWBW_GPU_COMPILED_ARCH_LIST);
    copyFixedString(outputInfo->notes, FWBW_GPU_ARCH_NOTE_CAPACITY, "runtime capability report only; default dense/full-matrix paths unchanged; DPX unused by current serial FwBw kernels");
    return FwbwGpuStatus::Ok;
#endif
}

FwbwGpuAdaptiveBandConfig defaultFwbwGpuAdaptiveBandConfig() {
    FwbwGpuAdaptiveBandConfig config;
    config.edgePosteriorMassThreshold = 0.15f;
    config.edgePosteriorMaxThreshold = 0.08f;
    config.edgeScoreThreshold = 2.0f;
    config.radiusIncrement = 1;
    config.rowRadiusIncrement = 1;
    config.maxExpansions = 2;
    config.maxActiveRatio = 0.85f;
    config.maxRanges = FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    config.traceTouchesEdge = 0;
    config.fallbackPolicy = 0;
    return config;
}

FwbwGpuStatus validateFwbwGpuAdaptiveBandConfig(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAdaptiveBandConfig& config
) {
    return validateAdaptiveBandConfigInternal(rows, cols, config);
}

FwbwGpuStatus validateFwbwGpuDiagonalBand(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    FwbwGpuDiagonalBandInfo* outputInfo
) {
    FwbwGpuDiagonalBandInfo localInfo;
    FwbwGpuDiagonalBandInfo& info = outputInfo != nullptr ? *outputInfo : localInfo;
    const FwbwGpuStatus status = validateDiagonalBandAndFillInfo(rows, cols, band, info);
    if (status != FwbwGpuStatus::Ok && outputInfo != nullptr) {
        clearDiagonalBandInfo(*outputInfo, rows, cols, band);
    }
    return status;
}

FwbwGpuStatus getFwbwGpuDiagonalBandRowRange(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    int32_t row,
    FwbwGpuDiagonalBandRowRange* outputRange
) {
    if (outputRange == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    outputRange->colBegin = 0;
    outputRange->colEnd = 0;
    FwbwGpuDiagonalBandInfo info;
    const FwbwGpuStatus status = validateDiagonalBandAndFillInfo(rows, cols, band, info);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    return getDiagonalBandRowRangeUnchecked(rows, cols, band, row, *outputRange);
}

int32_t isFwbwGpuDiagonalBandCellActive(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    int32_t row,
    int32_t col
) {
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
        return 0;
    }
    FwbwGpuDiagonalBandRowRange range;
    if (getFwbwGpuDiagonalBandRowRange(rows, cols, band, row, &range) != FwbwGpuStatus::Ok) {
        return 0;
    }
    return (col >= range.colBegin && col < range.colEnd) ? 1 : 0;
}

FwbwGpuStatus prepareFwbwGpuAnchorMultiBandRangesCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchor* anchors,
    int32_t anchorCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandRange* outputRanges,
    int32_t outputRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* outputInfo
) {
    if (maxRanges <= 0) {
        maxRanges = FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    }
    if (outputInfo != nullptr) {
        clearAnchorMultiBandInfo(*outputInfo, rows, cols, anchorCount, maxRanges, FwbwGpuAnchorMultiBandFallbackReason::None);
    }
    if (outputRangeCapacity < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    std::vector<FwbwGpuAnchorMultiBandRange> ranges;
    FwbwGpuAnchorMultiBandInfo info;
    FwbwGpuStatus status = deriveAnchorMultiBandRanges(rows, cols, anchors, anchorCount, maxRanges, ranges, info);
    if (status == FwbwGpuStatus::Ok && static_cast<int32_t>(ranges.size()) > outputRangeCapacity) {
        info.fallbackReason = static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::BufferTooSmall);
        status = FwbwGpuStatus::BufferTooSmall;
    }
    if (status == FwbwGpuStatus::Ok && !ranges.empty() && outputRanges == nullptr) {
        info.fallbackReason = static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::BufferTooSmall);
        status = FwbwGpuStatus::BufferTooSmall;
    }
    if (outputInfo != nullptr) {
        *outputInfo = info;
    }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    for (size_t i = 0; i < ranges.size(); ++i) {
        outputRanges[i] = ranges[i];
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateFwbwGpuAnchorMultiBandRanges(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t maxRanges,
    FwbwGpuAnchorMultiBandInfo* outputInfo
) {
    if (maxRanges <= 0) {
        maxRanges = FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    }
    FwbwGpuAnchorMultiBandInfo localInfo;
    FwbwGpuAnchorMultiBandInfo& info = outputInfo != nullptr ? *outputInfo : localInfo;
    const FwbwGpuStatus status = fillAnchorMultiBandInfoFromRanges(
        rows,
        cols,
        ranges,
        rangeCount,
        0,
        rangeCount,
        maxRanges,
        rangeCount > maxRanges ? FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges : FwbwGpuAnchorMultiBandFallbackReason::None,
        info
    );
    if (status != FwbwGpuStatus::Ok) {
        if (outputInfo != nullptr) {
            clearAnchorMultiBandInfo(*outputInfo, rows, cols, 0, maxRanges, FwbwGpuAnchorMultiBandFallbackReason::None);
        }
        return status;
    }
    return rangeCount > maxRanges ? FwbwGpuStatus::UnsupportedMode : FwbwGpuStatus::Ok;
}

int32_t isFwbwGpuAnchorMultiBandCellActive(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    int32_t row,
    int32_t col
) {
    if (row < 0 || row >= rows || col < 0 || col >= cols ||
        validateFwbwGpuAnchorMultiBandRanges(rows, cols, ranges, rangeCount, rangeCount, nullptr) != FwbwGpuStatus::Ok) {
        return 0;
    }
    return anchorRangesContain(ranges, rangeCount, row, col) ? 1 : 0;
}

FwbwGpuStatus measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(
    const float* probRowMajor,
    uint64_t probStride,
    const float* scaledScoreRowMajor,
    uint64_t scoreStride,
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& band,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputObservation == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearAdaptiveBandObservation(*outputObservation, rows, cols);
    if (probRowMajor == nullptr || scaledScoreRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = validateAdaptiveBandConfigInternal(rows, cols, config);
    if (status != FwbwGpuStatus::Ok) {
        outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        return status;
    }
    FwbwGpuDiagonalBandInfo info;
    status = validateDiagonalBandAndFillInfo(rows, cols, band, info);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t probExtent = 0;
    uint64_t scoreExtent = 0;
    status = validateRowMajorExtent(rows, cols, probStride, probExtent);
    if (status == FwbwGpuStatus::Ok) {
        status = validateRowMajorExtent(rows, cols, scoreStride, scoreExtent);
    }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    (void)probExtent;
    (void)scoreExtent;

    *outputObservation = FwbwGpuAdaptiveBandObservation();
    clearAdaptiveBandObservation(*outputObservation, rows, cols);
    outputObservation->fullCells = info.fullCells;
    outputObservation->activeBandCellsBefore = info.activeCells;
    outputObservation->activeBandCellsAfter = info.activeCells;
    outputObservation->activeRatioBefore = info.activeCellRatio;
    outputObservation->activeRatioAfter = info.activeCellRatio;
    outputObservation->traceTouchesEdge = config.traceTouchesEdge != 0 ? 1 : 0;

    for (int32_t row = 0; row < rows; ++row) {
        FwbwGpuDiagonalBandRowRange range;
        status = getDiagonalBandRowRangeUnchecked(rows, cols, band, row, range);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
        if (range.colEnd <= range.colBegin) {
            continue;
        }
        const int32_t edgeCols[2] = {range.colBegin, range.colEnd - 1};
        const int32_t edgeCount = edgeCols[0] == edgeCols[1] ? 1 : 2;
        for (int32_t edgeIndex = 0; edgeIndex < edgeCount; ++edgeIndex) {
            const int32_t col = edgeCols[edgeIndex];
            if ((edgeIndex == 0 && col == 0) || (edgeIndex == edgeCount - 1 && col == cols - 1)) {
                continue;
            }
            const float p = probRowMajor[static_cast<uint64_t>(row) * probStride + static_cast<uint64_t>(col)];
            const float score = scaledScoreRowMajor[static_cast<uint64_t>(row) * scoreStride + static_cast<uint64_t>(col)];
            if (!std::isfinite(p) || !std::isfinite(score)) {
                return FwbwGpuStatus::NumericError;
            }
            const double posterior = static_cast<double>(std::max(0.0f, p));
            outputObservation->edgePosteriorMass += posterior;
            outputObservation->edgePosteriorMax = std::max(outputObservation->edgePosteriorMax, posterior);
            outputObservation->edgeScoreMax = std::max(outputObservation->edgeScoreMax, static_cast<double>(score));
        }
    }
    if (outputObservation->edgeScoreMax == -std::numeric_limits<double>::infinity()) {
        outputObservation->edgeScoreMax = 0.0;
    }
    outputObservation->expanded = adaptiveBandEdgeTriggered(*outputObservation, config) ? 1 : 0;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus expandFwbwGpuAdaptiveDiagonalBandCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuDiagonalBand& inputBand,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuDiagonalBand* outputBand,
    FwbwGpuDiagonalBandInfo* outputInfo,
    FwbwGpuAdaptiveBandObservation* observation
) {
    if (outputBand == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (observation != nullptr) {
        clearAdaptiveBandObservation(*observation, rows, cols);
    }
    FwbwGpuStatus status = validateAdaptiveBandConfigInternal(rows, cols, config);
    if (status != FwbwGpuStatus::Ok) {
        if (observation != nullptr) {
            observation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        return status;
    }
    FwbwGpuDiagonalBandInfo beforeInfo;
    status = validateDiagonalBandAndFillInfo(rows, cols, inputBand, beforeInfo);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    if (!isDiagonalBandEnabled(inputBand)) {
        if (observation != nullptr) {
            observation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::UnsupportedSubset);
        }
        return FwbwGpuStatus::UnsupportedMode;
    }

    FwbwGpuDiagonalBand expanded = inputBand;
    const int64_t radius64 = static_cast<int64_t>(expanded.radius) + static_cast<int64_t>(config.radiusIncrement);
    if (radius64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        if (observation != nullptr) {
            observation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::UnsupportedSubset);
        }
        return FwbwGpuStatus::TooLargeForGpu;
    }
    expanded.radius = static_cast<int32_t>(radius64);

    FwbwGpuDiagonalBandInfo afterInfo;
    status = validateDiagonalBandAndFillInfo(rows, cols, expanded, afterInfo);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    if (afterInfo.activeCellRatio > static_cast<double>(config.maxActiveRatio)) {
        if (observation != nullptr) {
            observation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxActiveRatioExceeded);
            observation->fullCells = beforeInfo.fullCells;
            observation->activeBandCellsBefore = beforeInfo.activeCells;
            observation->activeBandCellsAfter = afterInfo.activeCells;
            observation->activeRatioBefore = beforeInfo.activeCellRatio;
            observation->activeRatioAfter = afterInfo.activeCellRatio;
        }
        return FwbwGpuStatus::UnsupportedMode;
    }
    *outputBand = expanded;
    if (outputInfo != nullptr) {
        *outputInfo = afterInfo;
    }
    if (observation != nullptr) {
        observation->fullCells = beforeInfo.fullCells;
        observation->activeBandCellsBefore = beforeInfo.activeCells;
        observation->activeBandCellsAfter = afterInfo.activeCells;
        observation->activeRatioBefore = beforeInfo.activeCellRatio;
        observation->activeRatioAfter = afterInfo.activeCellRatio;
        observation->expanded = afterInfo.activeCells > beforeInfo.activeCells ? 1 : 0;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus measureFwbwGpuAdaptiveAnchorMultiBandEdgeCpu(
    const float* probRowMajor,
    uint64_t probStride,
    const float* scaledScoreRowMajor,
    uint64_t scoreStride,
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputObservation == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearAdaptiveBandObservation(*outputObservation, rows, cols);
    if (probRowMajor == nullptr || scaledScoreRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = validateAdaptiveBandConfigInternal(rows, cols, config);
    if (status != FwbwGpuStatus::Ok) {
        outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        return status;
    }
    const int32_t maxRanges = config.maxRanges > 0 ? config.maxRanges : FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    FwbwGpuAnchorMultiBandInfo info;
    status = validateFwbwGpuAnchorMultiBandRanges(rows, cols, ranges, rangeCount, maxRanges, &info);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t probExtent = 0;
    uint64_t scoreExtent = 0;
    status = validateRowMajorExtent(rows, cols, probStride, probExtent);
    if (status == FwbwGpuStatus::Ok) {
        status = validateRowMajorExtent(rows, cols, scoreStride, scoreExtent);
    }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    (void)probExtent;
    (void)scoreExtent;

    outputObservation->fullCells = info.fullCells;
    outputObservation->activeBandCellsBefore = info.activeBandCells;
    outputObservation->activeBandCellsAfter = info.activeBandCells;
    outputObservation->activeRatioBefore = info.activeRatio;
    outputObservation->activeRatioAfter = info.activeRatio;
    outputObservation->traceTouchesEdge = config.traceTouchesEdge != 0 ? 1 : 0;
    for (int32_t i = 0; i < rangeCount; ++i) {
        const FwbwGpuAnchorMultiBandRange& range = ranges[i];
        const int32_t edgeCols[2] = {range.colBegin, range.colEnd - 1};
        const int32_t edgeCount = edgeCols[0] == edgeCols[1] ? 1 : 2;
        for (int32_t edgeIndex = 0; edgeIndex < edgeCount; ++edgeIndex) {
            const int32_t col = edgeCols[edgeIndex];
            if ((edgeIndex == 0 && col == 0) || (edgeIndex == edgeCount - 1 && col == cols - 1)) {
                continue;
            }
            const float p = probRowMajor[static_cast<uint64_t>(range.row) * probStride + static_cast<uint64_t>(col)];
            const float score = scaledScoreRowMajor[static_cast<uint64_t>(range.row) * scoreStride + static_cast<uint64_t>(col)];
            if (!std::isfinite(p) || !std::isfinite(score)) {
                return FwbwGpuStatus::NumericError;
            }
            const double posterior = static_cast<double>(std::max(0.0f, p));
            outputObservation->edgePosteriorMass += posterior;
            outputObservation->edgePosteriorMax = std::max(outputObservation->edgePosteriorMax, posterior);
            outputObservation->edgeScoreMax = std::max(outputObservation->edgeScoreMax, static_cast<double>(score));
        }
    }
    if (outputObservation->edgeScoreMax == -std::numeric_limits<double>::infinity()) {
        outputObservation->edgeScoreMax = 0.0;
    }
    outputObservation->expanded = adaptiveBandEdgeTriggered(*outputObservation, config) ? 1 : 0;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(
    int32_t rows,
    int32_t cols,
    const FwbwGpuAnchorMultiBandRange* inputRanges,
    int32_t inputRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputRanges,
    int32_t outputRangeCapacity,
    FwbwGpuAnchorMultiBandInfo* outputInfo,
    FwbwGpuAdaptiveBandObservation* observation
) {
    if (observation != nullptr) {
        clearAdaptiveBandObservation(*observation, rows, cols);
    }
    if (outputRangeCapacity < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = validateAdaptiveBandConfigInternal(rows, cols, config);
    if (status != FwbwGpuStatus::Ok) {
        if (observation != nullptr) {
            observation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        return status;
    }
    const int32_t maxRanges = config.maxRanges > 0 ? config.maxRanges : FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    FwbwGpuAnchorMultiBandInfo beforeInfo;
    status = validateFwbwGpuAnchorMultiBandRanges(rows, cols, inputRanges, inputRangeCount, maxRanges, &beforeInfo);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }

    std::vector<AnchorRangeCandidate> candidates;
    const int32_t rowRadius = config.rowRadiusIncrement;
    const int32_t colRadius = config.radiusIncrement;
    for (int32_t i = 0; i < inputRangeCount; ++i) {
        const FwbwGpuAnchorMultiBandRange& range = inputRanges[i];
        const int32_t rowBegin = std::max(0, range.row - rowRadius);
        const int32_t rowEnd = std::min(rows, range.row + rowRadius + 1);
        for (int32_t row = rowBegin; row < rowEnd; ++row) {
            AnchorRangeCandidate candidate;
            candidate.row = row;
            candidate.colBegin = std::max(0, range.colBegin - colRadius);
            candidate.colEnd = std::min(cols, range.colEnd + colRadius);
            if (candidate.colEnd > candidate.colBegin) {
                candidates.push_back(candidate);
            }
        }
    }
    if (candidates.empty()) {
        return FwbwGpuStatus::InvalidInput;
    }
    std::sort(candidates.begin(), candidates.end(), anchorRangeLess);

    std::vector<FwbwGpuAnchorMultiBandRange> merged;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const AnchorRangeCandidate& candidate = candidates[i];
        if (!merged.empty()) {
            FwbwGpuAnchorMultiBandRange& previous = merged.back();
            if (previous.row == candidate.row && candidate.colBegin <= previous.colEnd) {
                previous.colEnd = std::max(previous.colEnd, candidate.colEnd);
                continue;
            }
        }
        FwbwGpuAnchorMultiBandRange out;
        out.row = candidate.row;
        out.colBegin = candidate.colBegin;
        out.colEnd = candidate.colEnd;
        merged.push_back(out);
    }

    FwbwGpuAnchorMultiBandFallbackReason reason = FwbwGpuAnchorMultiBandFallbackReason::None;
    FwbwGpuAdaptiveBandFallbackReason adaptiveReason = FwbwGpuAdaptiveBandFallbackReason::None;
    if (static_cast<int32_t>(merged.size()) > maxRanges) {
        reason = FwbwGpuAnchorMultiBandFallbackReason::TooManyRanges;
        adaptiveReason = FwbwGpuAdaptiveBandFallbackReason::TooManyRanges;
    }
    FwbwGpuAnchorMultiBandInfo afterInfo;
    status = fillAnchorMultiBandInfoFromRanges(
        rows,
        cols,
        merged.data(),
        static_cast<int32_t>(merged.size()),
        0,
        static_cast<int32_t>(candidates.size()),
        maxRanges,
        reason,
        afterInfo
    );
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    if (afterInfo.activeRatio > static_cast<double>(config.maxActiveRatio)) {
        adaptiveReason = FwbwGpuAdaptiveBandFallbackReason::MaxActiveRatioExceeded;
    }
    if (adaptiveReason == FwbwGpuAdaptiveBandFallbackReason::None &&
        static_cast<int32_t>(merged.size()) > outputRangeCapacity) {
        adaptiveReason = FwbwGpuAdaptiveBandFallbackReason::BufferTooSmall;
        afterInfo.fallbackReason = static_cast<int32_t>(FwbwGpuAnchorMultiBandFallbackReason::BufferTooSmall);
    }
    if (observation != nullptr) {
        observation->fullCells = beforeInfo.fullCells;
        observation->activeBandCellsBefore = beforeInfo.activeBandCells;
        observation->activeBandCellsAfter = afterInfo.activeBandCells;
        observation->activeRatioBefore = beforeInfo.activeRatio;
        observation->activeRatioAfter = afterInfo.activeRatio;
        observation->expanded = afterInfo.activeBandCells > beforeInfo.activeBandCells ? 1 : 0;
        observation->fallbackReason = static_cast<int32_t>(adaptiveReason);
    }
    if (outputInfo != nullptr) {
        *outputInfo = afterInfo;
    }
    if (adaptiveReason != FwbwGpuAdaptiveBandFallbackReason::None) {
        return adaptiveReason == FwbwGpuAdaptiveBandFallbackReason::BufferTooSmall ? FwbwGpuStatus::BufferTooSmall :
                                                                                     FwbwGpuStatus::UnsupportedMode;
    }
    if (!merged.empty() && outputRanges == nullptr) {
        return FwbwGpuStatus::BufferTooSmall;
    }
    for (size_t i = 0; i < merged.size(); ++i) {
        outputRanges[i] = merged[i];
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus prepareFwbwGpuDiagonalBandMaskedScoresCpu(
    const float* inputScoreRowMajor,
    int32_t rows,
    int32_t cols,
    uint64_t inputStride,
    const FwbwGpuDiagonalBand& band,
    float* outputScoreRowMajor,
    uint64_t outputStride,
    FwbwGpuDiagonalBandInfo* outputInfo
) {
    if (inputScoreRowMajor == nullptr || outputScoreRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuDiagonalBandInfo info;
    FwbwGpuStatus status = validateDiagonalBandAndFillInfo(rows, cols, band, info);
    if (status != FwbwGpuStatus::Ok) {
        if (outputInfo != nullptr) {
            clearDiagonalBandInfo(*outputInfo, rows, cols, band);
        }
        return status;
    }
    uint64_t inputExtent = 0;
    uint64_t outputExtent = 0;
    status = validateRowMajorExtent(rows, cols, inputStride, inputExtent);
    if (status == FwbwGpuStatus::Ok) {
        status = validateRowMajorExtent(rows, cols, outputStride, outputExtent);
    }
    if (status != FwbwGpuStatus::Ok) {
        if (outputInfo != nullptr) {
            clearDiagonalBandInfo(*outputInfo, rows, cols, band);
        }
        return status;
    }
    (void)inputExtent;
    (void)outputExtent;

    for (int32_t row = 0; row < rows; ++row) {
        FwbwGpuDiagonalBandRowRange range;
        status = getDiagonalBandRowRangeUnchecked(rows, cols, band, row, range);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
        for (int32_t col = 0; col < cols; ++col) {
            const bool active = col >= range.colBegin && col < range.colEnd;
            outputScoreRowMajor[static_cast<uint64_t>(row) * outputStride + static_cast<uint64_t>(col)] =
                active ? inputScoreRowMajor[static_cast<uint64_t>(row) * inputStride + static_cast<uint64_t>(col)] :
                         band.outsideScore;
        }
    }
    if (outputInfo != nullptr) {
        *outputInfo = info;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus computeFwbwGpuDiagonalBandSkippedReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputBandInfo != nullptr) {
        clearDiagonalBandInfo(*outputBandInfo, pair.rowLen, pair.colLen, band);
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuDiagonalBandInfo bandInfo;
    status = validateDiagonalBandAndFillInfo(pair.rowLen, pair.colLen, band, bandInfo);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (!isDiagonalBandEnabled(band)) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = bandInfo;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }

    return runSkippedBandReferenceBody(params, pair, scaledScoreRowMajor, band, outputProbRowMajor, *outputResult);
}

FwbwGpuStatus computeFwbwGpuAnchorMultiBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputBandInfo != nullptr) {
        clearAnchorMultiBandInfo(
            *outputBandInfo,
            pair.rowLen,
            pair.colLen,
            0,
            FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES,
            FwbwGpuAnchorMultiBandFallbackReason::None
        );
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuAnchorMultiBandInfo bandInfo;
    status = validateFwbwGpuAnchorMultiBandRanges(
        pair.rowLen,
        pair.colLen,
        ranges,
        rangeCount,
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES,
        &bandInfo
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        if (outputBandInfo != nullptr) {
            *outputBandInfo = bandInfo;
        }
        return status;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = bandInfo;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }

    return runAnchorMultiBandReferenceBody(
        params,
        pair,
        scaledScoreRowMajor,
        ranges,
        rangeCount,
        outputProbRowMajor,
        *outputResult
    );
}

FwbwGpuStatus computeFwbwGpuAdaptiveDiagonalBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& initialBand,
    const FwbwGpuAdaptiveBandConfig& config,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBand* outputFinalBand,
    FwbwGpuDiagonalBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputObservation != nullptr) {
        clearAdaptiveBandObservation(*outputObservation, pair.rowLen, pair.colLen);
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }
    status = validateAdaptiveBandConfigInternal(pair.rowLen, pair.colLen, config);
    if (status != FwbwGpuStatus::Ok) {
        if (outputObservation != nullptr) {
            outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuDiagonalBand currentBand = initialBand;
    FwbwGpuDiagonalBandInfo initialInfo;
    status = validateDiagonalBandAndFillInfo(pair.rowLen, pair.colLen, currentBand, initialInfo);
    if (status != FwbwGpuStatus::Ok || !isDiagonalBandEnabled(currentBand)) {
        clearFwbwResult(*outputResult, status == FwbwGpuStatus::Ok ? FwbwGpuStatus::UnsupportedMode : status);
        outputResult->pairId = pair.pairId;
        return status == FwbwGpuStatus::Ok ? FwbwGpuStatus::UnsupportedMode : status;
    }

    FwbwGpuAdaptiveBandObservation lastObservation;
    clearAdaptiveBandObservation(lastObservation, pair.rowLen, pair.colLen);
    FwbwGpuDiagonalBandInfo currentInfo = initialInfo;
    int32_t expansions = 0;
    while (true) {
        status = computeFwbwGpuDiagonalBandSkippedReferenceCpu(
            params,
            pair,
            scaledScoreRowMajor,
            scoreCellCount,
            currentBand,
            outputProbRowMajor,
            probCellCount,
            outputResult,
            &currentInfo
        );
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }

        FwbwGpuAdaptiveBandConfig iterationConfig = config;
        if (expansions > 0) {
            iterationConfig.traceTouchesEdge = 0;
        }
        status = measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(
            outputProbRowMajor + pair.probOffset,
            static_cast<uint64_t>(pair.colLen),
            scaledScoreRowMajor + pair.scoreOffset,
            static_cast<uint64_t>(pair.colLen),
            pair.rowLen,
            pair.colLen,
            currentBand,
            iterationConfig,
            &lastObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        lastObservation.activeBandCellsBefore = initialInfo.activeCells;
        lastObservation.activeRatioBefore = initialInfo.activeCellRatio;
        lastObservation.activeBandCellsAfter = currentInfo.activeCells;
        lastObservation.activeRatioAfter = currentInfo.activeCellRatio;
        lastObservation.expansionCount = expansions;
        lastObservation.expanded = expansions > 0 ? 1 : 0;
        if (!adaptiveBandEdgeTriggered(lastObservation, iterationConfig)) {
            break;
        }
        if (expansions >= config.maxExpansions) {
            lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached);
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputFinalBand != nullptr) {
                *outputFinalBand = currentBand;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = currentInfo;
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::UnsupportedMode;
        }
        FwbwGpuDiagonalBand expandedBand;
        FwbwGpuDiagonalBandInfo expandedInfo;
        FwbwGpuAdaptiveBandObservation expandObservation;
        status = expandFwbwGpuAdaptiveDiagonalBandCpu(
            pair.rowLen,
            pair.colLen,
            currentBand,
            config,
            &expandedBand,
            &expandedInfo,
            &expandObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            lastObservation.fallbackReason = expandObservation.fallbackReason;
            lastObservation.activeBandCellsAfter = expandObservation.activeBandCellsAfter;
            lastObservation.activeRatioAfter = expandObservation.activeRatioAfter;
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        currentBand = expandedBand;
        currentInfo = expandedInfo;
        ++expansions;
    }

    if (outputFinalBand != nullptr) {
        *outputFinalBand = currentBand;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = currentInfo;
    }
    if (outputObservation != nullptr) {
        *outputObservation = lastObservation;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus computeFwbwGpuAdaptiveAnchorMultiBandReferenceCpu(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* initialRanges,
    int32_t initialRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputFinalRanges,
    int32_t outputRangeCapacity,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputObservation != nullptr) {
        clearAdaptiveBandObservation(*outputObservation, pair.rowLen, pair.colLen);
    }
    if (outputRangeCapacity < 0) {
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }
    status = validateAdaptiveBandConfigInternal(pair.rowLen, pair.colLen, config);
    if (status != FwbwGpuStatus::Ok) {
        if (outputObservation != nullptr) {
            outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    const int32_t maxRanges = config.maxRanges > 0 ? config.maxRanges : FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    FwbwGpuAnchorMultiBandInfo initialInfo;
    status = validateFwbwGpuAnchorMultiBandRanges(
        pair.rowLen,
        pair.colLen,
        initialRanges,
        initialRangeCount,
        maxRanges,
        &initialInfo
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        if (outputBandInfo != nullptr) {
            *outputBandInfo = initialInfo;
        }
        return status;
    }

    std::vector<FwbwGpuAnchorMultiBandRange> currentRanges(initialRanges, initialRanges + initialRangeCount);
    FwbwGpuAnchorMultiBandInfo currentInfo = initialInfo;
    FwbwGpuAdaptiveBandObservation lastObservation;
    clearAdaptiveBandObservation(lastObservation, pair.rowLen, pair.colLen);
    int32_t expansions = 0;
    while (true) {
        status = computeFwbwGpuAnchorMultiBandReferenceCpu(
            params,
            pair,
            scaledScoreRowMajor,
            scoreCellCount,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            outputProbRowMajor,
            probCellCount,
            outputResult,
            &currentInfo
        );
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }

        FwbwGpuAdaptiveBandConfig iterationConfig = config;
        if (expansions > 0) {
            iterationConfig.traceTouchesEdge = 0;
        }
        status = measureFwbwGpuAdaptiveAnchorMultiBandEdgeCpu(
            outputProbRowMajor + pair.probOffset,
            static_cast<uint64_t>(pair.colLen),
            scaledScoreRowMajor + pair.scoreOffset,
            static_cast<uint64_t>(pair.colLen),
            pair.rowLen,
            pair.colLen,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            iterationConfig,
            &lastObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        lastObservation.activeBandCellsBefore = initialInfo.activeBandCells;
        lastObservation.activeRatioBefore = initialInfo.activeRatio;
        lastObservation.activeBandCellsAfter = currentInfo.activeBandCells;
        lastObservation.activeRatioAfter = currentInfo.activeRatio;
        lastObservation.expansionCount = expansions;
        lastObservation.expanded = expansions > 0 ? 1 : 0;
        if (!adaptiveBandEdgeTriggered(lastObservation, iterationConfig)) {
            break;
        }
        if (expansions >= config.maxExpansions) {
            lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached);
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = currentInfo;
            }
            if (outputFinalRanges != nullptr && outputRangeCapacity >= static_cast<int32_t>(currentRanges.size())) {
                for (size_t i = 0; i < currentRanges.size(); ++i) {
                    outputFinalRanges[i] = currentRanges[i];
                }
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::UnsupportedMode;
        }

        std::vector<FwbwGpuAnchorMultiBandRange> expandedRanges(static_cast<size_t>(std::max(1, outputRangeCapacity)));
        FwbwGpuAnchorMultiBandInfo expandedInfo;
        FwbwGpuAdaptiveBandObservation expandObservation;
        status = expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(
            pair.rowLen,
            pair.colLen,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            config,
            expandedRanges.data(),
            outputRangeCapacity,
            &expandedInfo,
            &expandObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            lastObservation.fallbackReason = expandObservation.fallbackReason;
            lastObservation.activeBandCellsAfter = expandObservation.activeBandCellsAfter;
            lastObservation.activeRatioAfter = expandObservation.activeRatioAfter;
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = expandedInfo;
            }
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        expandedRanges.resize(static_cast<size_t>(expandedInfo.rangeCount));
        currentRanges.swap(expandedRanges);
        currentInfo = expandedInfo;
        ++expansions;
    }

    if (outputFinalRanges != nullptr) {
        if (outputRangeCapacity < static_cast<int32_t>(currentRanges.size())) {
            if (outputObservation != nullptr) {
                lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::BufferTooSmall);
                *outputObservation = lastObservation;
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::BufferTooSmall);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::BufferTooSmall;
        }
        for (size_t i = 0; i < currentRanges.size(); ++i) {
            outputFinalRanges[i] = currentRanges[i];
        }
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = currentInfo;
    }
    if (outputObservation != nullptr) {
        *outputObservation = lastObservation;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus validateFwbwGpuStructureDb(const FwbwGpuStructureDb& db) {
    if (!isSupportedStructureCoordLayout(db.coordLayout) || db.flags < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (db.structureCount == 0) {
        return db.totalResidues == 0 ? FwbwGpuStatus::Ok : FwbwGpuStatus::InvalidInput;
    }
    if (db.totalResidues == 0 || db.totalResidues > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (db.offsets == nullptr || db.lengths == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (db.coordLayout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4)) {
        if (db.caAos == nullptr) {
            return FwbwGpuStatus::InvalidInput;
        }
    } else {
        if (db.caX == nullptr || db.caY == nullptr || db.caZ == nullptr) {
            return FwbwGpuStatus::InvalidInput;
        }
    }
    if ((hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_AA) && db.aa == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_THREEDI) && db.threeDi == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK) && db.coordMask == nullptr) ||
        (hasStructureFeatureFlag(db, FWBW_GPU_STRUCTURE_FLAG_HAS_CHAIN_IDS) && db.chainIds == nullptr)) {
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t expectedOffset = 0;
    for (uint32_t i = 0; i < db.structureCount; ++i) {
        const uint64_t offset = static_cast<uint64_t>(db.offsets[i]);
        const uint64_t length = static_cast<uint64_t>(db.lengths[i]);
        if (length == 0 || offset != expectedOffset) {
            return FwbwGpuStatus::InvalidInput;
        }
        if (!checkedAdd(offset, length, expectedOffset) || expectedOffset > db.totalResidues) {
            return FwbwGpuStatus::InvalidInput;
        }
    }
    return expectedOffset == db.totalResidues ? FwbwGpuStatus::Ok : FwbwGpuStatus::InvalidInput;
}

FwbwGpuStatus getFwbwGpuStructureResidueOffset(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint64_t* outputGlobalOffset
) {
    if (outputGlobalOffset == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputGlobalOffset = FWBW_GPU_UNKNOWN_CELL_COUNT;
    const FwbwGpuStatus status = validateFwbwGpuStructureDb(db);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    return getStructureResidueOffsetUnchecked(db, structureIndex, residueIndex, *outputGlobalOffset);
}

FwbwGpuStatus readFwbwGpuStructureCa(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    FwbwGpuStructureCaRead* outputCa
) {
    if (outputCa == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearStructureCaRead(*outputCa);
    const FwbwGpuStatus status = validateFwbwGpuStructureDb(db);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t offset = 0;
    FwbwGpuStatus offsetStatus = getStructureResidueOffsetUnchecked(db, structureIndex, residueIndex, offset);
    if (offsetStatus != FwbwGpuStatus::Ok) {
        return offsetStatus;
    }

    outputCa->globalOffset = offset;
    if (db.coordLayout == static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4)) {
        outputCa->ca = db.caAos[offset];
    } else {
        outputCa->ca.x = db.caX[offset];
        outputCa->ca.y = db.caY[offset];
        outputCa->ca.z = db.caZ[offset];
        outputCa->ca.w = 0.0f;
    }
    const bool finite = std::isfinite(outputCa->ca.x) &&
                        std::isfinite(outputCa->ca.y) &&
                        std::isfinite(outputCa->ca.z);
    const bool present = db.coordMask == nullptr || db.coordMask[offset] != 0;
    outputCa->valid = (finite && present) ? 1 : 0;
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus readFwbwGpuStructureAa(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint8_t* outputAa,
    int32_t* outputAvailable
) {
    if (outputAa == nullptr || outputAvailable == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputAa = 0;
    *outputAvailable = 0;
    const FwbwGpuStatus status = validateFwbwGpuStructureDb(db);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t offset = 0;
    FwbwGpuStatus offsetStatus = getStructureResidueOffsetUnchecked(db, structureIndex, residueIndex, offset);
    if (offsetStatus != FwbwGpuStatus::Ok) {
        return offsetStatus;
    }
    if (db.aa != nullptr) {
        *outputAa = db.aa[offset];
        *outputAvailable = 1;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus readFwbwGpuStructureThreeDi(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint8_t* outputThreeDi,
    int32_t* outputAvailable
) {
    if (outputThreeDi == nullptr || outputAvailable == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputThreeDi = 0;
    *outputAvailable = 0;
    const FwbwGpuStatus status = validateFwbwGpuStructureDb(db);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t offset = 0;
    FwbwGpuStatus offsetStatus = getStructureResidueOffsetUnchecked(db, structureIndex, residueIndex, offset);
    if (offsetStatus != FwbwGpuStatus::Ok) {
        return offsetStatus;
    }
    if (db.threeDi != nullptr) {
        *outputThreeDi = db.threeDi[offset];
        *outputAvailable = 1;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus readFwbwGpuStructureChainId(
    const FwbwGpuStructureDb& db,
    uint32_t structureIndex,
    uint32_t residueIndex,
    uint32_t* outputChainId,
    int32_t* outputAvailable
) {
    if (outputChainId == nullptr || outputAvailable == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    *outputChainId = 0;
    *outputAvailable = 0;
    const FwbwGpuStatus status = validateFwbwGpuStructureDb(db);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    uint64_t offset = 0;
    FwbwGpuStatus offsetStatus = getStructureResidueOffsetUnchecked(db, structureIndex, residueIndex, offset);
    if (offsetStatus != FwbwGpuStatus::Ok) {
        return offsetStatus;
    }
    if (db.chainIds != nullptr) {
        *outputChainId = db.chainIds[offset];
        *outputAvailable = 1;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus computeFwbwGpuStructureScoreMatrixCpu(
    const FwbwGpuStructureDb& targetDb,
    const FwbwGpuStructureDb& queryDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& params,
    float* outputScoreRowMajor,
    uint64_t outputStride
) {
    if (outputScoreRowMajor == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = validateStructureScoreParams(params);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    status = validateFwbwGpuStructureDb(targetDb);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    status = validateFwbwGpuStructureDb(queryDb);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    if (targetStructureIndex >= targetDb.structureCount ||
        queryStructureIndex >= queryDb.structureCount) {
        return FwbwGpuStatus::InvalidInput;
    }

    const uint64_t targetOffset = static_cast<uint64_t>(targetDb.offsets[targetStructureIndex]);
    const uint64_t queryOffset = static_cast<uint64_t>(queryDb.offsets[queryStructureIndex]);
    const uint32_t targetLength = targetDb.lengths[targetStructureIndex];
    const uint32_t queryLength = queryDb.lengths[queryStructureIndex];
    status = validateStructureScoreExtent(targetLength, queryLength, outputStride);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }

    for (uint32_t row = 0; row < targetLength; ++row) {
        FwbwGpuStructureCaRead targetCa;
        status = readStructureCaAtGlobalOffsetUnchecked(targetDb, targetOffset + row, targetCa);
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
        for (uint32_t col = 0; col < queryLength; ++col) {
            FwbwGpuStructureCaRead queryCa;
            status = readStructureCaAtGlobalOffsetUnchecked(queryDb, queryOffset + col, queryCa);
            if (status != FwbwGpuStatus::Ok) {
                return status;
            }
            outputScoreRowMajor[static_cast<uint64_t>(row) * outputStride + static_cast<uint64_t>(col)] =
                structureCaDistanceScore(targetCa, queryCa, params);
        }
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus runFwbwGpuStructureScoreMatrix(
    const FwbwGpuStructureDb& targetDeviceDb,
    const FwbwGpuStructureDb& queryDeviceDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& params,
    float* outputScoreRowMajorDevice,
    uint64_t outputStride
) {
    if (outputScoreRowMajorDevice == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuStatus status = validateStructureScoreParams(params);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    status = validateStructureDbDeviceDescriptor(targetDeviceDb);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    status = validateStructureDbDeviceDescriptor(queryDeviceDb);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    if (targetStructureIndex >= targetDeviceDb.structureCount ||
        queryStructureIndex >= queryDeviceDb.structureCount) {
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        return FwbwGpuStatus::CudaUnavailable;
    }

    uint32_t targetOffset = 0;
    uint32_t targetLength = 0;
    uint32_t queryOffset = 0;
    uint32_t queryLength = 0;
    status = copySelectedStructureRangeFromDevice(targetDeviceDb, targetStructureIndex, targetOffset, targetLength);
    if (status == FwbwGpuStatus::Ok) {
        status = copySelectedStructureRangeFromDevice(queryDeviceDb, queryStructureIndex, queryOffset, queryLength);
    }
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    status = validateStructureScoreExtent(targetLength, queryLength, outputStride);
    if (status != FwbwGpuStatus::Ok) {
        return status;
    }
    return launchFwbwGpuStructureScoreMatrixKernel(
        targetDeviceDb,
        queryDeviceDb,
        static_cast<uint64_t>(targetOffset),
        static_cast<uint64_t>(queryOffset),
        targetLength,
        queryLength,
        params,
        outputScoreRowMajorDevice,
        outputStride
    );
#endif
}

FwbwGpuStatus runFwbwGpuForwardBackwardStructureOnTheFlyPrototype(
    const FwbwGpuParams& fwbwParams,
    const FwbwGpuStructureDb& targetDeviceDb,
    const FwbwGpuStructureDb& queryDeviceDb,
    uint32_t targetStructureIndex,
    uint32_t queryStructureIndex,
    const FwbwGpuStructureScoreParams& scoreParams,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);

    FwbwGpuStatus status = validateParams(fwbwParams);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    status = validateStructureScoreParams(scoreParams);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    status = validateStructureDbDeviceDescriptor(targetDeviceDb);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    status = validateStructureDbDeviceDescriptor(queryDeviceDb);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    if (targetStructureIndex >= targetDeviceDb.structureCount ||
        queryStructureIndex >= queryDeviceDb.structureCount ||
        outputProbRowMajor == nullptr) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }

    uint32_t targetOffset = 0;
    uint32_t targetLength = 0;
    uint32_t queryOffset = 0;
    uint32_t queryLength = 0;
    status = copySelectedStructureRangeFromDevice(targetDeviceDb, targetStructureIndex, targetOffset, targetLength);
    if (status == FwbwGpuStatus::Ok) {
        status = copySelectedStructureRangeFromDevice(queryDeviceDb, queryStructureIndex, queryOffset, queryLength);
    }
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    if (targetLength > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
        queryLength > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }

    FwbwGpuPair pair;
    pair.pairId = 0;
    pair.rowLen = static_cast<int32_t>(targetLength);
    pair.colLen = static_cast<int32_t>(queryLength);
    pair.scoreOffset = 0;
    pair.probOffset = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(
        &pair,
        1,
        FWBW_GPU_UNKNOWN_CELL_COUNT,
        probCellCount,
        nullptr,
        &requiredProbCells
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }
    if (requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResult;
    status = dProbs.allocate(requiredProbCells);
    if (status == FwbwGpuStatus::Ok) { status = dResult.allocate(1); }
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }

    cudaError_t err = cudaMemset(dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        return status;
    }

    status = launchFwbwGpuStructureOnTheFlyPrototypeKernel(
        fwbwParams,
        targetDeviceDb,
        queryDeviceDb,
        static_cast<uint64_t>(targetOffset),
        static_cast<uint64_t>(queryOffset),
        targetLength,
        queryLength,
        scoreParams,
        dProbs.data(),
        dResult.data()
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        return status;
    }

    err = cudaMemcpy(outputProbRowMajor, dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        return status;
    }
    err = cudaMemcpy(outputResult, dResult.data(), sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        return status;
    }
    return static_cast<FwbwGpuStatus>(outputResult->status);
#endif
}

FwbwGpuStatus runFwbwGpuForwardBackwardBandedPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputBandInfo != nullptr) {
        clearDiagonalBandInfo(*outputBandInfo, pair.rowLen, pair.colLen, band);
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuDiagonalBandInfo bandInfo;
    status = validateDiagonalBandAndFillInfo(pair.rowLen, pair.colLen, band, bandInfo);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = bandInfo;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
    outputResult->pairId = pair.pairId;
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::CudaUnavailable;
    }

    DeviceBuffer<float> dScores;
    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResult;
    status = dScores.allocate(requiredScoreCells);
    if (status == FwbwGpuStatus::Ok) { status = dProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResult.allocate(1); }
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    cudaError_t err = cudaMemcpy(
        dScores.data(),
        scaledScoreRowMajor,
        static_cast<size_t>(requiredScoreCells) * sizeof(float),
        cudaMemcpyHostToDevice
    );
    if (err == cudaSuccess) {
        err = cudaMemset(dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    status = launchFwbwGpuBandedPrototypeKernel(
        params,
        pair,
        dScores.data(),
        band,
        dProbs.data(),
        dResult.data()
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    err = cudaMemcpy(outputProbRowMajor, dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    err = cudaMemcpy(outputResult, dResult.data(), sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    return static_cast<FwbwGpuStatus>(outputResult->status);
#endif
}

FwbwGpuStatus runFwbwGpuForwardBackwardBandedSkippedPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& band,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBandInfo* outputBandInfo
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputBandInfo != nullptr) {
        clearDiagonalBandInfo(*outputBandInfo, pair.rowLen, pair.colLen, band);
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuDiagonalBandInfo bandInfo;
    status = validateDiagonalBandAndFillInfo(pair.rowLen, pair.colLen, band, bandInfo);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (!isDiagonalBandEnabled(band)) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = bandInfo;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
    outputResult->pairId = pair.pairId;
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::CudaUnavailable;
    }

    DeviceBuffer<float> dScores;
    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResult;
    status = dScores.allocate(requiredScoreCells);
    if (status == FwbwGpuStatus::Ok) { status = dProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResult.allocate(1); }
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    cudaError_t err = cudaMemcpy(
        dScores.data(),
        scaledScoreRowMajor,
        static_cast<size_t>(requiredScoreCells) * sizeof(float),
        cudaMemcpyHostToDevice
    );
    if (err == cudaSuccess) {
        err = cudaMemset(dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    status = launchFwbwGpuBandedSkippedPrototypeKernel(
        params,
        pair,
        dScores.data(),
        band,
        dProbs.data(),
        dResult.data()
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    err = cudaMemcpy(outputProbRowMajor, dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    err = cudaMemcpy(outputResult, dResult.data(), sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    return static_cast<FwbwGpuStatus>(outputResult->status);
#endif
}

FwbwGpuStatus runFwbwGpuForwardBackwardAnchorMultiBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* ranges,
    int32_t rangeCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputBandInfo != nullptr) {
        clearAnchorMultiBandInfo(
            *outputBandInfo,
            pair.rowLen,
            pair.colLen,
            0,
            FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES,
            FwbwGpuAnchorMultiBandFallbackReason::None
        );
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuAnchorMultiBandInfo bandInfo;
    status = validateFwbwGpuAnchorMultiBandRanges(
        pair.rowLen,
        pair.colLen,
        ranges,
        rangeCount,
        FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES,
        &bandInfo
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        if (outputBandInfo != nullptr) {
            *outputBandInfo = bandInfo;
        }
        return status;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = bandInfo;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
    outputResult->pairId = pair.pairId;
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::CudaUnavailable;
    }

    DeviceBuffer<float> dScores;
    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResult;
    DeviceBuffer<FwbwGpuAnchorMultiBandRange> dRanges;
    status = dScores.allocate(requiredScoreCells);
    if (status == FwbwGpuStatus::Ok) { status = dProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResult.allocate(1); }
    if (status == FwbwGpuStatus::Ok) { status = dRanges.allocate(static_cast<uint64_t>(rangeCount)); }
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    cudaError_t err = cudaMemcpy(
        dScores.data(),
        scaledScoreRowMajor,
        static_cast<size_t>(requiredScoreCells) * sizeof(float),
        cudaMemcpyHostToDevice
    );
    if (err == cudaSuccess) {
        err = cudaMemcpy(
            dRanges.data(),
            ranges,
            static_cast<size_t>(rangeCount) * sizeof(FwbwGpuAnchorMultiBandRange),
            cudaMemcpyHostToDevice
        );
    }
    if (err == cudaSuccess) {
        err = cudaMemset(dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    status = launchFwbwGpuAnchorMultiBandPrototypeKernel(
        params,
        pair,
        dScores.data(),
        dRanges.data(),
        rangeCount,
        dProbs.data(),
        dResult.data()
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    err = cudaMemcpy(outputProbRowMajor, dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    err = cudaMemcpy(outputResult, dResult.data(), sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    return static_cast<FwbwGpuStatus>(outputResult->status);
#endif
}

FwbwGpuStatus runFwbwGpuForwardBackwardAdaptiveDiagonalBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuDiagonalBand& initialBand,
    const FwbwGpuAdaptiveBandConfig& config,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuDiagonalBand* outputFinalBand,
    FwbwGpuDiagonalBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputObservation != nullptr) {
        clearAdaptiveBandObservation(*outputObservation, pair.rowLen, pair.colLen);
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }
    status = validateAdaptiveBandConfigInternal(pair.rowLen, pair.colLen, config);
    if (status != FwbwGpuStatus::Ok) {
        if (outputObservation != nullptr) {
            outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    FwbwGpuDiagonalBand currentBand = initialBand;
    FwbwGpuDiagonalBandInfo initialInfo;
    status = validateDiagonalBandAndFillInfo(pair.rowLen, pair.colLen, currentBand, initialInfo);
    if (status != FwbwGpuStatus::Ok || !isDiagonalBandEnabled(currentBand)) {
        clearFwbwResult(*outputResult, status == FwbwGpuStatus::Ok ? FwbwGpuStatus::UnsupportedMode : status);
        outputResult->pairId = pair.pairId;
        return status == FwbwGpuStatus::Ok ? FwbwGpuStatus::UnsupportedMode : status;
    }

    FwbwGpuDiagonalBandInfo currentInfo = initialInfo;
    FwbwGpuAdaptiveBandObservation lastObservation;
    clearAdaptiveBandObservation(lastObservation, pair.rowLen, pair.colLen);
    int32_t expansions = 0;
    while (true) {
        status = runFwbwGpuForwardBackwardBandedSkippedPrototype(
            params,
            pair,
            scaledScoreRowMajor,
            scoreCellCount,
            currentBand,
            outputProbRowMajor,
            probCellCount,
            outputResult,
            &currentInfo
        );
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
        FwbwGpuAdaptiveBandConfig iterationConfig = config;
        if (expansions > 0) {
            iterationConfig.traceTouchesEdge = 0;
        }
        status = measureFwbwGpuAdaptiveDiagonalBandEdgeCpu(
            outputProbRowMajor + pair.probOffset,
            static_cast<uint64_t>(pair.colLen),
            scaledScoreRowMajor + pair.scoreOffset,
            static_cast<uint64_t>(pair.colLen),
            pair.rowLen,
            pair.colLen,
            currentBand,
            iterationConfig,
            &lastObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        lastObservation.activeBandCellsBefore = initialInfo.activeCells;
        lastObservation.activeRatioBefore = initialInfo.activeCellRatio;
        lastObservation.activeBandCellsAfter = currentInfo.activeCells;
        lastObservation.activeRatioAfter = currentInfo.activeCellRatio;
        lastObservation.expansionCount = expansions;
        lastObservation.expanded = expansions > 0 ? 1 : 0;
        if (!adaptiveBandEdgeTriggered(lastObservation, iterationConfig)) {
            break;
        }
        if (expansions >= config.maxExpansions) {
            lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached);
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputFinalBand != nullptr) {
                *outputFinalBand = currentBand;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = currentInfo;
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::UnsupportedMode;
        }
        FwbwGpuDiagonalBand expandedBand;
        FwbwGpuDiagonalBandInfo expandedInfo;
        FwbwGpuAdaptiveBandObservation expandObservation;
        status = expandFwbwGpuAdaptiveDiagonalBandCpu(
            pair.rowLen,
            pair.colLen,
            currentBand,
            config,
            &expandedBand,
            &expandedInfo,
            &expandObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            lastObservation.fallbackReason = expandObservation.fallbackReason;
            lastObservation.activeBandCellsAfter = expandObservation.activeBandCellsAfter;
            lastObservation.activeRatioAfter = expandObservation.activeRatioAfter;
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        currentBand = expandedBand;
        currentInfo = expandedInfo;
        ++expansions;
    }
    if (outputFinalBand != nullptr) {
        *outputFinalBand = currentBand;
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = currentInfo;
    }
    if (outputObservation != nullptr) {
        *outputObservation = lastObservation;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus runFwbwGpuForwardBackwardAdaptiveAnchorMultiBandPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair& pair,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    const FwbwGpuAnchorMultiBandRange* initialRanges,
    int32_t initialRangeCount,
    const FwbwGpuAdaptiveBandConfig& config,
    FwbwGpuAnchorMultiBandRange* outputFinalRanges,
    int32_t outputRangeCapacity,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResult,
    FwbwGpuAnchorMultiBandInfo* outputBandInfo,
    FwbwGpuAdaptiveBandObservation* outputObservation
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
    outputResult->pairId = pair.pairId;
    if (outputObservation != nullptr) {
        clearAdaptiveBandObservation(*outputObservation, pair.rowLen, pair.colLen);
    }
    if (outputRangeCapacity < 0) {
        return FwbwGpuStatus::InvalidInput;
    }

    FwbwGpuStatus status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    status = validatePairs(&pair, 1, scoreCellCount, probCellCount, &requiredScoreCells, &requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr ||
        requiredScoreCells == 0 || requiredProbCells == 0) {
        clearFwbwResult(*outputResult, FwbwGpuStatus::InvalidInput);
        outputResult->pairId = pair.pairId;
        return FwbwGpuStatus::InvalidInput;
    }
    status = validateAdaptiveBandConfigInternal(pair.rowLen, pair.colLen, config);
    if (status != FwbwGpuStatus::Ok) {
        if (outputObservation != nullptr) {
            outputObservation->fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::InvalidConfig);
        }
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        return status;
    }

    const int32_t maxRanges = config.maxRanges > 0 ? config.maxRanges : FWBW_GPU_ANCHOR_MULTIBAND_DEFAULT_MAX_RANGES;
    FwbwGpuAnchorMultiBandInfo initialInfo;
    status = validateFwbwGpuAnchorMultiBandRanges(
        pair.rowLen,
        pair.colLen,
        initialRanges,
        initialRangeCount,
        maxRanges,
        &initialInfo
    );
    if (status != FwbwGpuStatus::Ok) {
        clearFwbwResult(*outputResult, status);
        outputResult->pairId = pair.pairId;
        if (outputBandInfo != nullptr) {
            *outputBandInfo = initialInfo;
        }
        return status;
    }

    std::vector<FwbwGpuAnchorMultiBandRange> currentRanges(initialRanges, initialRanges + initialRangeCount);
    FwbwGpuAnchorMultiBandInfo currentInfo = initialInfo;
    FwbwGpuAdaptiveBandObservation lastObservation;
    clearAdaptiveBandObservation(lastObservation, pair.rowLen, pair.colLen);
    int32_t expansions = 0;
    while (true) {
        status = runFwbwGpuForwardBackwardAnchorMultiBandPrototype(
            params,
            pair,
            scaledScoreRowMajor,
            scoreCellCount,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            outputProbRowMajor,
            probCellCount,
            outputResult,
            &currentInfo
        );
        if (status != FwbwGpuStatus::Ok) {
            return status;
        }
        FwbwGpuAdaptiveBandConfig iterationConfig = config;
        if (expansions > 0) {
            iterationConfig.traceTouchesEdge = 0;
        }
        status = measureFwbwGpuAdaptiveAnchorMultiBandEdgeCpu(
            outputProbRowMajor + pair.probOffset,
            static_cast<uint64_t>(pair.colLen),
            scaledScoreRowMajor + pair.scoreOffset,
            static_cast<uint64_t>(pair.colLen),
            pair.rowLen,
            pair.colLen,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            iterationConfig,
            &lastObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        lastObservation.activeBandCellsBefore = initialInfo.activeBandCells;
        lastObservation.activeRatioBefore = initialInfo.activeRatio;
        lastObservation.activeBandCellsAfter = currentInfo.activeBandCells;
        lastObservation.activeRatioAfter = currentInfo.activeRatio;
        lastObservation.expansionCount = expansions;
        lastObservation.expanded = expansions > 0 ? 1 : 0;
        if (!adaptiveBandEdgeTriggered(lastObservation, iterationConfig)) {
            break;
        }
        if (expansions >= config.maxExpansions) {
            lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::MaxExpansionsReached);
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = currentInfo;
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::UnsupportedMode);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::UnsupportedMode;
        }
        std::vector<FwbwGpuAnchorMultiBandRange> expandedRanges(static_cast<size_t>(std::max(1, outputRangeCapacity)));
        FwbwGpuAnchorMultiBandInfo expandedInfo;
        FwbwGpuAdaptiveBandObservation expandObservation;
        status = expandFwbwGpuAdaptiveAnchorMultiBandRangesCpu(
            pair.rowLen,
            pair.colLen,
            currentRanges.data(),
            static_cast<int32_t>(currentRanges.size()),
            config,
            expandedRanges.data(),
            outputRangeCapacity,
            &expandedInfo,
            &expandObservation
        );
        if (status != FwbwGpuStatus::Ok) {
            lastObservation.fallbackReason = expandObservation.fallbackReason;
            lastObservation.activeBandCellsAfter = expandObservation.activeBandCellsAfter;
            lastObservation.activeRatioAfter = expandObservation.activeRatioAfter;
            if (outputObservation != nullptr) {
                *outputObservation = lastObservation;
            }
            if (outputBandInfo != nullptr) {
                *outputBandInfo = expandedInfo;
            }
            clearFwbwResult(*outputResult, status);
            outputResult->pairId = pair.pairId;
            return status;
        }
        expandedRanges.resize(static_cast<size_t>(expandedInfo.rangeCount));
        currentRanges.swap(expandedRanges);
        currentInfo = expandedInfo;
        ++expansions;
    }
    if (outputFinalRanges != nullptr) {
        if (outputRangeCapacity < static_cast<int32_t>(currentRanges.size())) {
            if (outputObservation != nullptr) {
                lastObservation.fallbackReason = static_cast<int32_t>(FwbwGpuAdaptiveBandFallbackReason::BufferTooSmall);
                *outputObservation = lastObservation;
            }
            clearFwbwResult(*outputResult, FwbwGpuStatus::BufferTooSmall);
            outputResult->pairId = pair.pairId;
            return FwbwGpuStatus::BufferTooSmall;
        }
        for (size_t i = 0; i < currentRanges.size(); ++i) {
            outputFinalRanges[i] = currentRanges[i];
        }
    }
    if (outputBandInfo != nullptr) {
        *outputBandInfo = currentInfo;
    }
    if (outputObservation != nullptr) {
        *outputObservation = lastObservation;
    }
    return FwbwGpuStatus::Ok;
}

FwbwGpuStatus planFwbwGpuBatch(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& inputLimits,
    uint64_t scoreCellCount,
    uint64_t probCellCount,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan
) {
    if (outputPlan == nullptr || numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuBatchPlan& plan = *outputPlan;
    clearPlan(plan);
    plan.numPairs = numPairs;
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (pairs == nullptr || outputEntries == nullptr) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    const FwbwGpuStatus paramStatus = validateParams(params);
    if (paramStatus != FwbwGpuStatus::Ok) {
        for (int i = 0; i < numPairs; ++i) {
            outputEntries[i].pairId = pairs[i].pairId;
            outputEntries[i].inputIndex = i;
            outputEntries[i].bucket = static_cast<int32_t>(FwbwGpuBucket::Huge);
            outputEntries[i].status = static_cast<int32_t>(paramStatus);
            outputEntries[i].cells = 0;
            outputEntries[i].scoreOffset = pairs[i].scoreOffset;
            outputEntries[i].probOffset = pairs[i].probOffset;
            outputEntries[i].batchCellOffset = FWBW_GPU_UNKNOWN_CELL_COUNT;
        }
        plan.fallbackPairs = numPairs;
        plan.status = static_cast<int32_t>(paramStatus);
        return paramStatus;
    }

    const FwbwGpuLimits limits = normalizeLimits(inputLimits);
    uint64_t totalCells = 0;
    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    FwbwGpuStatus hardStatus = FwbwGpuStatus::Ok;

    for (int i = 0; i < numPairs; ++i) {
        const FwbwGpuPair& pair = pairs[i];
        FwbwGpuBatchEntry& entry = outputEntries[i];
        entry.pairId = pair.pairId;
        entry.inputIndex = i;
        entry.bucket = static_cast<int32_t>(FwbwGpuBucket::Huge);
        entry.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        entry.cells = 0;
        entry.scoreOffset = pair.scoreOffset;
        entry.probOffset = pair.probOffset;
        entry.batchCellOffset = FWBW_GPU_UNKNOWN_CELL_COUNT;

        if (pair.rowLen <= 0 || pair.colLen <= 0) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.fallbackPairs++;
            continue;
        }

        uint64_t cells = 0;
        if (!checkedMul(static_cast<uint64_t>(pair.rowLen), static_cast<uint64_t>(pair.colLen), cells)) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
            plan.fallbackPairs++;
            continue;
        }
        const FwbwGpuBucket bucket = classifyFwbwGpuBucket(cells);
        entry.bucket = static_cast<int32_t>(bucket);
        entry.cells = cells;
        if (entry.bucket >= 0 && entry.bucket < FWBW_GPU_BUCKET_COUNT) {
            plan.bucketCounts[entry.bucket]++;
        }

        uint64_t scoreEnd = 0;
        uint64_t probEnd = 0;
        if (!checkedAdd(pair.scoreOffset, cells, scoreEnd) ||
            !checkedAdd(pair.probOffset, cells, probEnd)) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.fallbackPairs++;
            continue;
        }
        if (scoreCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && scoreEnd > scoreCellCount) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.fallbackPairs++;
            continue;
        }
        if (probCellCount != FWBW_GPU_UNKNOWN_CELL_COUNT && probEnd > probCellCount) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.fallbackPairs++;
            continue;
        }

        bool pairFits = true;
        if (pair.rowLen > limits.maxRowsPerPair || pair.colLen > limits.maxColsPerPair ||
            cells > limits.maxCellsPerPair || bucket == FwbwGpuBucket::Huge) {
            pairFits = false;
        }

        uint64_t candidateTotalCells = totalCells;
        if (pairFits && !checkedAdd(totalCells, cells, candidateTotalCells)) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            hardStatus = FwbwGpuStatus::InvalidInput;
            plan.fallbackPairs++;
            continue;
        }
        if (pairFits && candidateTotalCells > limits.maxCellsPerBatch) {
            pairFits = false;
        }

        const uint64_t candidateRequiredScoreCells = std::max(requiredScoreCells, scoreEnd);
        const uint64_t candidateRequiredProbCells = std::max(requiredProbCells, probEnd);
        bool scratchOk = false;
        const uint64_t candidateScratch = gpuScratchBytesFor(
            candidateRequiredScoreCells,
            candidateRequiredProbCells,
            plan.eligiblePairs + 1,
            scratchOk
        );
        if (pairFits && (!scratchOk || candidateScratch > limits.maxGpuScratchBytes)) {
            pairFits = false;
        }

        if (!pairFits) {
            entry.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
            plan.fallbackPairs++;
            continue;
        }

        entry.batchCellOffset = totalCells;
        totalCells = candidateTotalCells;
        requiredScoreCells = candidateRequiredScoreCells;
        requiredProbCells = candidateRequiredProbCells;
        plan.estimatedGpuScratchBytes = candidateScratch;
        plan.eligiblePairs++;
    }

    plan.totalCells = totalCells;
    plan.requiredScoreCells = requiredScoreCells;
    plan.requiredProbCells = requiredProbCells;
    plan.status = static_cast<int32_t>(hardStatus);
    return hardStatus;
}

bool isFwbwGpuAvailable() {
#ifdef HAVE_CUDA
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
#else
    return false;
#endif
}

FwbwGpuStatus getFwbwGpuEligibility(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    uint64_t scoreCellCount,
    uint64_t probCellCount
) {
    const FwbwGpuStatus paramStatus = validateParams(params);
    if (paramStatus != FwbwGpuStatus::Ok) {
        return paramStatus;
    }
    return validatePairs(pairs, numPairs, scoreCellCount, probCellCount, nullptr, nullptr);
}

FwbwGpuMemoryPlanConfig defaultFwbwGpuMemoryPlanConfig() {
    FwbwGpuMemoryPlanConfig config;
    config.mode = static_cast<int32_t>(FwbwGpuMemoryPlanMode::DenseCurrent);
    config.checkpointIntervalK = 0;
    config.tileRows = 0;
    config.tileCols = 0;
    config.outputDense = 1;
    config.includeScoreMatrix = 1;
    config.includeTraceMatrix = 0;
    config.includePackedTrace = 0;
    return config;
}

FwbwGpuStatus planFwbwGpuMemory(
    int32_t rows,
    int32_t cols,
    const FwbwGpuMemoryPlanConfig& config,
    FwbwGpuMemoryPlan* outputPlan
) {
    if (outputPlan == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    FwbwGpuMemoryPlanMode mode = FwbwGpuMemoryPlanMode::DenseCurrent;
    if (isSupportedMemoryPlanMode(config.mode)) {
        mode = static_cast<FwbwGpuMemoryPlanMode>(config.mode);
    }
    FwbwGpuMemoryPlan& plan = *outputPlan;
    clearMemoryPlan(plan, mode);
    plan.rows = rows;
    plan.cols = cols;
    plan.outputDense = config.outputDense;

    FwbwGpuStatus status = FwbwGpuStatus::Ok;
    if (!isSupportedMemoryPlanMode(config.mode)) {
        status = FwbwGpuStatus::UnsupportedMode;
    } else if (rows <= 0 || cols <= 0 ||
               (config.outputDense != 1) ||
               (config.includeScoreMatrix != 0 && config.includeScoreMatrix != 1) ||
               (config.includeTraceMatrix != 0 && config.includeTraceMatrix != 1) ||
               (config.includePackedTrace != 0 && config.includePackedTrace != 1)) {
        status = config.outputDense == 0 ? FwbwGpuStatus::UnsupportedMode : FwbwGpuStatus::InvalidInput;
    }
    if (status != FwbwGpuStatus::Ok) {
        plan.status = static_cast<int32_t>(status);
        return status;
    }

    uint64_t fullCells = 0;
    if (!checkedMul(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols), fullCells)) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }
    plan.fullCells = fullCells;
    status = fillMemoryPlanDenseReference(fullCells, config, plan);
    if (status != FwbwGpuStatus::Ok) {
        plan.status = static_cast<int32_t>(status);
        return status;
    }

    const uint64_t floatBytes = static_cast<uint64_t>(sizeof(float));
    uint64_t fullFloatBytes = 0;
    uint64_t rowBytes = 0;
    if (!checkedBytesForCells(fullCells, floatBytes, fullFloatBytes) ||
        !checkedBytesForCells(static_cast<uint64_t>(cols), floatBytes, rowBytes)) {
        plan.status = static_cast<int32_t>(FwbwGpuStatus::TooLargeForGpu);
        return FwbwGpuStatus::TooLargeForGpu;
    }

    const uint64_t resultBytes = static_cast<uint64_t>(sizeof(FwbwGpuResult));
    clearCheckpointPlan(plan.checkpoint, mode);
    switch (mode) {
        case FwbwGpuMemoryPlanMode::DenseCurrent:
            plan.scratchBytes = resultBytes;
            break;
        case FwbwGpuMemoryPlanMode::ForwardFullBackwardRowWise: {
            plan.forwardBytes = fullFloatBytes;
            if (!checkedMul(rowBytes, 2ULL, plan.backwardRowBytes)) {
                status = FwbwGpuStatus::TooLargeForGpu;
            }
            plan.scratchBytes = resultBytes;
            break;
        }
        case FwbwGpuMemoryPlanMode::ForwardCheckpointRows: {
            if (config.checkpointIntervalK <= 0) {
                status = FwbwGpuStatus::InvalidInput;
                break;
            }
            plan.checkpoint.checkpointingEnabled = 1;
            plan.checkpoint.checkpointIntervalK = config.checkpointIntervalK;
            status = computeCheckpointRows(rows, config.checkpointIntervalK, plan.checkpoint.checkpointRows);
            if (status != FwbwGpuStatus::Ok) {
                break;
            }
            if (!checkedMul(plan.checkpoint.checkpointRows, static_cast<uint64_t>(cols), plan.checkpoint.checkpointCells) ||
                !checkedBytesForCells(plan.checkpoint.checkpointCells, floatBytes, plan.checkpoint.checkpointBytes) ||
                !checkedMul(rowBytes, 2ULL, plan.backwardRowBytes)) {
                status = FwbwGpuStatus::TooLargeForGpu;
                break;
            }
            plan.checkpointBytes = plan.checkpoint.checkpointBytes;
            plan.checkpoint.recomputeRows = static_cast<uint64_t>(rows) - plan.checkpoint.checkpointRows;
            if (!checkedMul(plan.checkpoint.recomputeRows, static_cast<uint64_t>(cols), plan.checkpoint.recomputeCells)) {
                status = FwbwGpuStatus::TooLargeForGpu;
                break;
            }
            plan.checkpoint.recomputeCellRatio = static_cast<double>(plan.checkpoint.recomputeCells) /
                                                 static_cast<double>(fullCells);
            plan.scratchBytes = resultBytes;
            break;
        }
        case FwbwGpuMemoryPlanMode::TileCheckpoint: {
            if (config.tileRows <= 0 || config.tileCols <= 0) {
                status = FwbwGpuStatus::InvalidInput;
                break;
            }
            plan.checkpoint.checkpointingEnabled = 1;
            plan.checkpoint.tileRows = config.tileRows;
            plan.checkpoint.tileCols = config.tileCols;
            const uint64_t tileRowGroups = (static_cast<uint64_t>(rows) + static_cast<uint64_t>(config.tileRows) - 1ULL) /
                                           static_cast<uint64_t>(config.tileRows);
            const uint64_t tileColGroups = (static_cast<uint64_t>(cols) + static_cast<uint64_t>(config.tileCols) - 1ULL) /
                                           static_cast<uint64_t>(config.tileCols);
            uint64_t rowBoundaryCells = 0;
            uint64_t colBoundaryCells = 0;
            if (!checkedMul(tileRowGroups, static_cast<uint64_t>(cols), rowBoundaryCells) ||
                !checkedMul(tileColGroups, static_cast<uint64_t>(rows), colBoundaryCells) ||
                !checkedAdd(rowBoundaryCells, colBoundaryCells, plan.checkpoint.checkpointCells) ||
                !checkedBytesForCells(plan.checkpoint.checkpointCells, floatBytes, plan.checkpoint.checkpointBytes) ||
                !checkedMul(rowBytes, 2ULL, plan.backwardRowBytes)) {
                status = FwbwGpuStatus::TooLargeForGpu;
                break;
            }
            plan.checkpointBytes = plan.checkpoint.checkpointBytes;
            const uint64_t cappedCheckpointCells = std::min(plan.checkpoint.checkpointCells, fullCells);
            plan.checkpoint.recomputeCells = fullCells - cappedCheckpointCells;
            plan.checkpoint.recomputeRows = plan.checkpoint.recomputeCells / static_cast<uint64_t>(cols);
            plan.checkpoint.recomputeCellRatio = static_cast<double>(plan.checkpoint.recomputeCells) /
                                                 static_cast<double>(fullCells);
            uint64_t tileCells = 0;
            uint64_t tileScratchBytes = 0;
            if (!checkedMul(static_cast<uint64_t>(config.tileRows), static_cast<uint64_t>(config.tileCols), tileCells) ||
                !checkedBytesForCells(tileCells, floatBytes, tileScratchBytes) ||
                !checkedAdd(tileScratchBytes, resultBytes, plan.scratchBytes)) {
                status = FwbwGpuStatus::TooLargeForGpu;
                break;
            }
            break;
        }
    }
    if (status == FwbwGpuStatus::Ok) {
        status = finalizeMemoryPlan(plan);
    }
    plan.status = static_cast<int32_t>(status);
    return status;
}

FwbwGpuStatus runFwbwGpuBaseline(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    float* outputProbRowMajor,
    FwbwGpuResult* outputResults
) {
    return runFwbwGpuBaselineWithLimits(
        params,
        pairs,
        numPairs,
        scaledScoreRowMajor,
        FWBW_GPU_UNKNOWN_CELL_COUNT,
        outputProbRowMajor,
        FWBW_GPU_UNKNOWN_CELL_COUNT,
        outputResults
    );
}

FwbwGpuStatus runFwbwGpuBaselineWithLimits(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults
) {
    const FwbwGpuStatus paramStatus = validateParams(params);
    if (paramStatus != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, paramStatus);
        return paramStatus;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    const FwbwGpuStatus pairStatus = validatePairs(
        pairs,
        numPairs,
        scoreCellCount,
        probCellCount,
        &requiredScoreCells,
        &requiredProbCells
    );
    if (pairStatus != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, pairStatus);
        return pairStatus;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr || outputResults == nullptr) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }

    if (requiredScoreCells == 0 || requiredProbCells == 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    struct BaselineWorkspace {
        DeviceBuffer<FwbwGpuPair> dPairs;
        DeviceBuffer<float> dScores;
        DeviceBuffer<float> dProbs;
        DeviceBuffer<FwbwGpuResult> dResults;
    };
    static thread_local BaselineWorkspace workspace;

    FwbwGpuStatus status = ensureDeviceBufferCapacity(workspace.dPairs, static_cast<uint64_t>(numPairs));
    if (status == FwbwGpuStatus::Ok) { status = ensureDeviceBufferCapacity(workspace.dScores, requiredScoreCells); }
    if (status == FwbwGpuStatus::Ok) { status = ensureDeviceBufferCapacity(workspace.dProbs, requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = ensureDeviceBufferCapacity(workspace.dResults, static_cast<uint64_t>(numPairs)); }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    cudaError_t err = cudaMemcpy(workspace.dPairs.data(), pairs, static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        err = cudaMemcpy(workspace.dScores.data(), scaledScoreRowMajor, static_cast<size_t>(requiredScoreCells) * sizeof(float), cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemset(workspace.dProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    if (err != cudaSuccess) {
        status = mapCudaError(err);
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    status = launchFwbwGpuBaselineKernel(params, workspace.dPairs.data(), numPairs, workspace.dScores.data(), workspace.dProbs.data(), workspace.dResults.data());
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }

    if (status == FwbwGpuStatus::Ok) {
        err = cudaMemcpy(outputProbRowMajor, workspace.dProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        }
    }
    cudaError_t resultCopyErr = cudaMemcpy(outputResults, workspace.dResults.data(), static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult), cudaMemcpyDeviceToHost);
    if (resultCopyErr != cudaSuccess) {
        status = mapCudaError(resultCopyErr);
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        return status;
    }
    return aggregateResultStatus(outputResults, numPairs);
#endif
}

FwbwGpuStatus runFwbwGpuAsyncStreamingPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuStreamConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuStreamStats* outputStats
) {
    if (outputStats != nullptr) {
        clearStreamStats(*outputStats, config);
    }

    FwbwGpuStatus status = validateStreamConfig(config);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setStreamStatsStatus(outputStats, status);
        return status;
    }

    status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setStreamStatsStatus(outputStats, status);
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    const uint64_t validatedProbCellCount = config.copyPosterior != 0 ? probCellCount : FWBW_GPU_UNKNOWN_CELL_COUNT;
    status = validatePairs(
        pairs,
        numPairs,
        scoreCellCount,
        validatedProbCellCount,
        &requiredScoreCells,
        &requiredProbCells
    );
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setStreamStatsStatus(outputStats, status);
        return status;
    }

    uint64_t totalCells = 0;
    uint64_t maxPairCells = 0;
    status = summarizeStreamPairs(pairs, numPairs, totalCells, maxPairCells);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setStreamStatsStatus(outputStats, status);
        return status;
    }

    FwbwGpuStreamStats localStats;
    FwbwGpuStreamStats& stats = outputStats != nullptr ? *outputStats : localStats;
    if (outputStats == nullptr) {
        clearStreamStats(stats, config);
    }
    status = fillStreamStatsPlan(stats, config, numPairs, totalCells, requiredScoreCells, requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setStreamStatsStatus(outputStats, status);
        return status;
    }
    if (numPairs == 0) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        return FwbwGpuStatus::Ok;
    }
    if (scaledScoreRowMajor == nullptr ||
        outputResults == nullptr ||
        (config.copyPosterior != 0 && outputProbRowMajor == nullptr)) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        setStreamStatsStatus(outputStats, FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
    stats.status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
        stats.status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }
    if (requiredScoreCells == 0 || maxPairCells == 0 || requiredProbCells == 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    PinnedHostBuffer<float> hScores;
    PinnedHostBuffer<float> hProbs;
    PinnedHostBuffer<FwbwGpuPair> hPairs;
    PinnedHostBuffer<FwbwGpuResult> hResults;

    status = hScores.allocate(requiredScoreCells);
    if (status == FwbwGpuStatus::Ok) { status = hPairs.allocate(static_cast<uint64_t>(numPairs)); }
    if (status == FwbwGpuStatus::Ok) { status = hResults.allocate(static_cast<uint64_t>(numPairs)); }
    if (status == FwbwGpuStatus::Ok && config.copyPosterior != 0) { status = hProbs.allocate(requiredProbCells); }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        stats.status = static_cast<int32_t>(status);
        return status;
    }
    stats.pinnedHostUsed = 1;

    std::memcpy(hScores.data(), scaledScoreRowMajor, static_cast<size_t>(requiredScoreCells) * sizeof(float));
    if (config.copyPosterior != 0) {
        std::memset(hProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    for (int i = 0; i < numPairs; ++i) {
        hPairs.data()[i] = pairs[i];
        hPairs.data()[i].scoreOffset = 0;
        hPairs.data()[i].probOffset = 0;
        clearFwbwResult(hResults.data()[i], FwbwGpuStatus::InvalidInput);
        hResults.data()[i].pairId = pairs[i].pairId;
    }

    const int streamCount = config.streamCount;
    std::vector<cudaStream_t> streams(static_cast<size_t>(streamCount), 0);
    for (int s = 0; s < streamCount && status == FwbwGpuStatus::Ok; ++s) {
        const cudaError_t err = cudaStreamCreateWithFlags(&streams[static_cast<size_t>(s)], cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        }
    }

    std::vector<DeviceBuffer<FwbwGpuPair> > dPairs(static_cast<size_t>(streamCount));
    std::vector<DeviceBuffer<float> > dScores(static_cast<size_t>(streamCount));
    std::vector<DeviceBuffer<float> > dProbs(static_cast<size_t>(streamCount));
    std::vector<DeviceBuffer<FwbwGpuResult> > dResults(static_cast<size_t>(streamCount));
    for (int s = 0; s < streamCount && status == FwbwGpuStatus::Ok; ++s) {
        status = dPairs[static_cast<size_t>(s)].allocate(1);
        if (status == FwbwGpuStatus::Ok) { status = dScores[static_cast<size_t>(s)].allocate(maxPairCells); }
        if (status == FwbwGpuStatus::Ok) { status = dProbs[static_cast<size_t>(s)].allocate(maxPairCells); }
        if (status == FwbwGpuStatus::Ok) { status = dResults[static_cast<size_t>(s)].allocate(1); }
    }

    struct StreamPairEvents {
        cudaEvent_t start;
        cudaEvent_t afterH2D;
        cudaEvent_t afterCompute;
        cudaEvent_t afterD2H;
        StreamPairEvents() : start(0), afterH2D(0), afterCompute(0), afterD2H(0) {}
    };
    std::vector<StreamPairEvents> events(static_cast<size_t>(numPairs));
    for (int i = 0; i < numPairs && status == FwbwGpuStatus::Ok; ++i) {
        cudaError_t err = cudaEventCreate(&events[static_cast<size_t>(i)].start);
        if (err == cudaSuccess) { err = cudaEventCreate(&events[static_cast<size_t>(i)].afterH2D); }
        if (err == cudaSuccess) { err = cudaEventCreate(&events[static_cast<size_t>(i)].afterCompute); }
        if (err == cudaSuccess) { err = cudaEventCreate(&events[static_cast<size_t>(i)].afterD2H); }
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        }
    }

    const std::chrono::steady_clock::time_point enqueueStart = std::chrono::steady_clock::now();
    for (int i = 0; i < numPairs && status == FwbwGpuStatus::Ok; ++i) {
        const int s = i % streamCount;
        const size_t si = static_cast<size_t>(s);
        const size_t idx = static_cast<size_t>(i);
        const uint64_t cells64 = static_cast<uint64_t>(pairs[i].rowLen) * static_cast<uint64_t>(pairs[i].colLen);
        const size_t cells = static_cast<size_t>(cells64);
        cudaStream_t stream = streams[si];

        cudaError_t err = cudaEventRecord(events[idx].start, stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                dPairs[si].data(),
                hPairs.data() + i,
                sizeof(FwbwGpuPair),
                cudaMemcpyHostToDevice,
                stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                dScores[si].data(),
                hScores.data() + static_cast<size_t>(pairs[i].scoreOffset),
                cells * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaEventRecord(events[idx].afterH2D, stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemsetAsync(dProbs[si].data(), 0, cells * sizeof(float), stream);
        }
        if (err != cudaSuccess) {
            status = mapCudaError(err);
            break;
        }

        status = launchFwbwGpuBaselineKernelOnStream(
            params,
            dPairs[si].data(),
            1,
            dScores[si].data(),
            dProbs[si].data(),
            dResults[si].data(),
            stream
        );
        if (status != FwbwGpuStatus::Ok) {
            break;
        }

        err = cudaEventRecord(events[idx].afterCompute, stream);
        if (err == cudaSuccess && config.copyPosterior != 0) {
            err = cudaMemcpyAsync(
                hProbs.data() + static_cast<size_t>(pairs[i].probOffset),
                dProbs[si].data(),
                cells * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                hResults.data() + i,
                dResults[si].data(),
                sizeof(FwbwGpuResult),
                cudaMemcpyDeviceToHost,
                stream
            );
        }
        if (err == cudaSuccess) {
            err = cudaEventRecord(events[idx].afterD2H, stream);
        }
        if (err != cudaSuccess) {
            status = mapCudaError(err);
        }
    }

    cudaError_t syncErr = cudaSuccess;
    for (int s = 0; s < streamCount; ++s) {
        if (streams[static_cast<size_t>(s)] != 0) {
            const cudaError_t err = cudaStreamSynchronize(streams[static_cast<size_t>(s)]);
            if (syncErr == cudaSuccess && err != cudaSuccess) {
                syncErr = err;
            }
        }
    }
    const std::chrono::steady_clock::time_point enqueueEnd = std::chrono::steady_clock::now();
    if (status == FwbwGpuStatus::Ok && syncErr != cudaSuccess) {
        status = mapCudaError(syncErr);
    }

    if (status == FwbwGpuStatus::Ok) {
        for (int i = 0; i < numPairs; ++i) {
            const size_t idx = static_cast<size_t>(i);
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, events[idx].start, events[idx].afterH2D) == cudaSuccess) {
                stats.h2dMs += static_cast<double>(ms);
            }
            if (cudaEventElapsedTime(&ms, events[idx].afterH2D, events[idx].afterCompute) == cudaSuccess) {
                stats.computeMs += static_cast<double>(ms);
            }
            if (cudaEventElapsedTime(&ms, events[idx].afterCompute, events[idx].afterD2H) == cudaSuccess) {
                stats.d2hMs += static_cast<double>(ms);
            }
        }
        const std::chrono::duration<double, std::milli> totalDuration = enqueueEnd - enqueueStart;
        stats.totalMs = totalDuration.count();
        stats.stageSumMs = stats.h2dMs + stats.computeMs + stats.d2hMs;
        stats.overlapRatio = stats.totalMs > 0.0 ? stats.stageSumMs / stats.totalMs : 0.0;
        stats.h2dMeasured = 1;
        stats.computeMeasured = 1;
        stats.d2hMeasured = 1;
        std::memcpy(outputResults, hResults.data(), static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult));
        if (config.copyPosterior != 0) {
            std::memcpy(outputProbRowMajor, hProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float));
        }
        status = aggregateResultStatus(outputResults, numPairs);
    } else {
        markResults(outputResults, pairs, numPairs, status);
    }

    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].start != 0) { cudaEventDestroy(events[i].start); }
        if (events[i].afterH2D != 0) { cudaEventDestroy(events[i].afterH2D); }
        if (events[i].afterCompute != 0) { cudaEventDestroy(events[i].afterCompute); }
        if (events[i].afterD2H != 0) { cudaEventDestroy(events[i].afterD2H); }
    }
    for (size_t s = 0; s < streams.size(); ++s) {
        if (streams[s] != 0) {
            cudaStreamDestroy(streams[s]);
        }
    }

    stats.status = static_cast<int32_t>(status);
    return status;
#endif
}

FwbwGpuStatus runFwbwGpuCudaGraphPrototype(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuGraphConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuGraphStats* outputStats
) {
    if (outputStats != nullptr) {
        clearGraphStats(*outputStats, config);
    }

    FwbwGpuStatus status = validateGraphConfig(config);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setGraphStatsStatus(outputStats, status);
        return status;
    }

    status = validateParams(params);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setGraphStatsStatus(outputStats, status);
        return status;
    }

    uint64_t requiredScoreCells = 0;
    uint64_t requiredProbCells = 0;
    const uint64_t validatedProbCellCount = config.copyPosterior != 0 ? probCellCount : FWBW_GPU_UNKNOWN_CELL_COUNT;
    status = validatePairs(
        pairs,
        numPairs,
        scoreCellCount,
        validatedProbCellCount,
        &requiredScoreCells,
        &requiredProbCells
    );
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setGraphStatsStatus(outputStats, status);
        return status;
    }

    uint64_t totalCells = 0;
    uint64_t maxPairCells = 0;
    status = summarizeStreamPairs(pairs, numPairs, totalCells, maxPairCells);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setGraphStatsStatus(outputStats, status);
        return status;
    }

    FwbwGpuGraphStats localStats;
    FwbwGpuGraphStats& stats = outputStats != nullptr ? *outputStats : localStats;
    if (outputStats == nullptr) {
        clearGraphStats(stats, config);
    }
    status = fillGraphStatsPlan(stats, config, numPairs, totalCells, requiredScoreCells, requiredProbCells);
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        setGraphStatsStatus(outputStats, status);
        return status;
    }
    if (numPairs == 0) {
        stats.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
        return FwbwGpuStatus::Ok;
    }
    if (scaledScoreRowMajor == nullptr ||
        outputResults == nullptr ||
        (config.copyPosterior != 0 && outputProbRowMajor == nullptr)) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
    stats.status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    if (!isFwbwGpuAvailable()) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::CudaUnavailable);
        stats.status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
        return FwbwGpuStatus::CudaUnavailable;
    }
    if (requiredScoreCells == 0 || requiredProbCells == 0 || maxPairCells == 0) {
        markResults(outputResults, pairs, numPairs, FwbwGpuStatus::InvalidInput);
        stats.status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
        return FwbwGpuStatus::InvalidInput;
    }

    PinnedHostBuffer<FwbwGpuPair> hPairs;
    PinnedHostBuffer<float> hScores;
    PinnedHostBuffer<float> hProbs;
    PinnedHostBuffer<FwbwGpuResult> hResults;
    status = hPairs.allocate(static_cast<uint64_t>(numPairs));
    if (status == FwbwGpuStatus::Ok) { status = hScores.allocate(requiredScoreCells); }
    if (status == FwbwGpuStatus::Ok && config.copyPosterior != 0) { status = hProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = hResults.allocate(static_cast<uint64_t>(numPairs)); }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        stats.status = static_cast<int32_t>(status);
        return status;
    }

    std::memcpy(hPairs.data(), pairs, static_cast<size_t>(numPairs) * sizeof(FwbwGpuPair));
    std::memcpy(hScores.data(), scaledScoreRowMajor, static_cast<size_t>(requiredScoreCells) * sizeof(float));
    if (config.copyPosterior != 0) {
        std::memset(hProbs.data(), 0, static_cast<size_t>(requiredProbCells) * sizeof(float));
    }
    for (int i = 0; i < numPairs; ++i) {
        clearFwbwResult(hResults.data()[i], FwbwGpuStatus::InvalidInput);
        hResults.data()[i].pairId = pairs[i].pairId;
    }

    DeviceBuffer<FwbwGpuPair> dPairs;
    DeviceBuffer<float> dScores;
    DeviceBuffer<float> dProbs;
    DeviceBuffer<FwbwGpuResult> dResults;
    status = dPairs.allocate(static_cast<uint64_t>(numPairs));
    if (status == FwbwGpuStatus::Ok) { status = dScores.allocate(requiredScoreCells); }
    if (status == FwbwGpuStatus::Ok) { status = dProbs.allocate(requiredProbCells); }
    if (status == FwbwGpuStatus::Ok) { status = dResults.allocate(static_cast<uint64_t>(numPairs)); }
    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
        stats.status = static_cast<int32_t>(status);
        return status;
    }

    cudaStream_t stream = 0;
    cudaGraph_t graph = nullptr;
    cudaGraph_t updatedGraph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        status = mapCudaError(err);
    }

    const auto copyOutputsFromHost = [&]() {
        std::memcpy(outputResults, hResults.data(), static_cast<size_t>(numPairs) * sizeof(FwbwGpuResult));
        if (config.copyPosterior != 0) {
            std::memcpy(outputProbRowMajor, hProbs.data(), static_cast<size_t>(requiredProbCells) * sizeof(float));
        }
    };

    const auto runFallbackNormal = [&]() -> FwbwGpuStatus {
        stats.fallbackUsed = 1;
        stats.graphEnabled = 0;
        FwbwGpuStatus normalStatus = measureFwbwGpuGraphPrototypeNormalLaunches(
            params,
            hPairs.data(),
            hScores.data(),
            config.copyPosterior != 0 ? hProbs.data() : nullptr,
            hResults.data(),
            numPairs,
            requiredScoreCells,
            requiredProbCells,
            config,
            dPairs.data(),
            dScores.data(),
            dProbs.data(),
            dResults.data(),
            stream,
            stats
        );
        if (normalStatus == FwbwGpuStatus::Ok) {
            copyOutputsFromHost();
            normalStatus = aggregateResultStatus(outputResults, numPairs);
        } else {
            markResults(outputResults, pairs, numPairs, normalStatus);
        }
        stats.status = static_cast<int32_t>(normalStatus);
        return normalStatus;
    };

    if (status == FwbwGpuStatus::Ok && config.measureNormalLaunches != 0) {
        status = measureFwbwGpuGraphPrototypeNormalLaunches(
            params,
            hPairs.data(),
            hScores.data(),
            config.copyPosterior != 0 ? hProbs.data() : nullptr,
            hResults.data(),
            numPairs,
            requiredScoreCells,
            requiredProbCells,
            config,
            dPairs.data(),
            dScores.data(),
            dProbs.data(),
            dResults.data(),
            stream,
            stats
        );
    }

    if (status == FwbwGpuStatus::Ok && config.enableGraphs == 0) {
        status = runFallbackNormal();
    } else if (status == FwbwGpuStatus::Ok) {
        const char* debugSync = std::getenv("FWBW_GPU_DEBUG_SYNC");
        if (debugSync != nullptr && debugSync[0] != '\0' && debugSync[0] != '0') {
            status = config.allowFallback != 0 ? runFallbackNormal() : FwbwGpuStatus::UnsupportedMode;
        }
    }

    if (status == FwbwGpuStatus::Ok && stats.fallbackUsed == 0) {
        const std::chrono::steady_clock::time_point captureBegin = std::chrono::steady_clock::now();
        err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (err == cudaSuccess) {
            status = enqueueFwbwGpuGraphPrototypeSequence(
                params,
                hPairs.data(),
                hScores.data(),
                config.copyPosterior != 0 ? hProbs.data() : nullptr,
                hResults.data(),
                numPairs,
                requiredScoreCells,
                requiredProbCells,
                config.copyPosterior,
                dPairs.data(),
                dScores.data(),
                dProbs.data(),
                dResults.data(),
                stream
            );
        } else {
            status = mapCudaError(err);
        }
        if (status == FwbwGpuStatus::Ok) {
            err = cudaStreamEndCapture(stream, &graph);
            status = mapCudaError(err);
        } else {
            cudaStreamEndCapture(stream, &graph);
        }
        const std::chrono::steady_clock::time_point captureEnd = std::chrono::steady_clock::now();
        stats.captureMs = std::chrono::duration<double, std::milli>(captureEnd - captureBegin).count();
    }

    if (status == FwbwGpuStatus::Ok && stats.fallbackUsed == 0) {
        const std::chrono::steady_clock::time_point instantiateBegin = std::chrono::steady_clock::now();
        err = cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
        const std::chrono::steady_clock::time_point instantiateEnd = std::chrono::steady_clock::now();
        stats.instantiateMs = std::chrono::duration<double, std::milli>(instantiateEnd - instantiateBegin).count();
        status = mapCudaError(err);
    }

    if (status == FwbwGpuStatus::Ok &&
        stats.fallbackUsed == 0 &&
        config.updateMode == static_cast<int32_t>(FwbwGpuGraphUpdateMode::FixedShapeExecUpdate)) {
        err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (err == cudaSuccess) {
            status = enqueueFwbwGpuGraphPrototypeSequence(
                params,
                hPairs.data(),
                hScores.data(),
                config.copyPosterior != 0 ? hProbs.data() : nullptr,
                hResults.data(),
                numPairs,
                requiredScoreCells,
                requiredProbCells,
                config.copyPosterior,
                dPairs.data(),
                dScores.data(),
                dProbs.data(),
                dResults.data(),
                stream
            );
        } else {
            status = mapCudaError(err);
        }
        if (status == FwbwGpuStatus::Ok) {
            err = cudaStreamEndCapture(stream, &updatedGraph);
            status = mapCudaError(err);
        } else {
            cudaStreamEndCapture(stream, &updatedGraph);
        }
        if (status == FwbwGpuStatus::Ok) {
            status = updateFwbwGpuGraphExecFixedShape(graphExec, updatedGraph, stats);
        }
    }

    if (status != FwbwGpuStatus::Ok && stats.fallbackUsed == 0 && config.allowFallback != 0 && stream != 0) {
        status = runFallbackNormal();
    }

    if (status == FwbwGpuStatus::Ok && stats.fallbackUsed == 0) {
        stats.graphEnabled = 1;
        status = launchFwbwGpuGraphExecTimed(graphExec, stream, stats.firstLaunchMs);
        std::vector<double> replaySamples;
        replaySamples.reserve(static_cast<size_t>(config.repeatCount));
        for (int i = 0; i < config.repeatCount && status == FwbwGpuStatus::Ok; ++i) {
            double ms = 0.0;
            status = launchFwbwGpuGraphExecTimed(graphExec, stream, ms);
            if (status == FwbwGpuStatus::Ok) {
                replaySamples.push_back(ms);
            }
        }
        if (status == FwbwGpuStatus::Ok) {
            stats.replayMedianMs = percentileMs(replaySamples, 50.0);
            stats.replayP95Ms = percentileMs(replaySamples, 95.0);
            copyOutputsFromHost();
            status = aggregateResultStatus(outputResults, numPairs);
        }
    }

    if (status != FwbwGpuStatus::Ok) {
        markResults(outputResults, pairs, numPairs, status);
    }

    if (graphExec != nullptr) { cudaGraphExecDestroy(graphExec); }
    if (updatedGraph != nullptr) { cudaGraphDestroy(updatedGraph); }
    if (graph != nullptr) { cudaGraphDestroy(graph); }
    if (stream != 0) { cudaStreamDestroy(stream); }

    stats.status = static_cast<int32_t>(status);
    return status;
#endif
}

FwbwGpuStatus runFwbwGpuBatchWithLimits(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& limits,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan
) {
    const FwbwGpuExecutionConfig config = getDefaultFwbwGpuExecutionConfig();
    return runFwbwGpuBatchWithConfig(
        params,
        pairs,
        numPairs,
        limits,
        config,
        scaledScoreRowMajor,
        scoreCellCount,
        outputProbRowMajor,
        probCellCount,
        outputResults,
        outputEntries,
        outputPlan,
        nullptr
    );
}

FwbwGpuStatus runFwbwGpuBatchWithConfig(
    const FwbwGpuParams& params,
    const FwbwGpuPair* pairs,
    int numPairs,
    const FwbwGpuLimits& limits,
    const FwbwGpuExecutionConfig& config,
    const float* scaledScoreRowMajor,
    uint64_t scoreCellCount,
    float* outputProbRowMajor,
    uint64_t probCellCount,
    FwbwGpuResult* outputResults,
    FwbwGpuBatchEntry* outputEntries,
    FwbwGpuBatchPlan* outputPlan,
    FwbwGpuDispatchInfo* outputDispatch
) {
    bool modeOk = false;
    const FwbwGpuExecutionMode requestedMode = normalizeExecutionMode(config, modeOk);
    if (outputDispatch != nullptr) {
        clearDispatchInfo(*outputDispatch, requestedMode);
    }
    if (!modeOk) {
        return FwbwGpuStatus::UnsupportedMode;
    }
    if (numPairs < 0) {
        return FwbwGpuStatus::InvalidInput;
    }
    if (numPairs > 0 && outputResults == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }

    const FwbwGpuStatus planStatus = planFwbwGpuBatch(
        params,
        pairs,
        numPairs,
        limits,
        scoreCellCount,
        probCellCount,
        outputEntries,
        outputPlan
    );
    if (planStatus != FwbwGpuStatus::Ok) {
        if (pairs != nullptr && outputEntries != nullptr) {
            for (int i = 0; i < numPairs; ++i) {
                outputResults[i].pairId = pairs[i].pairId;
                outputResults[i].status = outputEntries[i].status;
                outputResults[i].maxP = 0.0f;
                outputResults[i].maxZm = 0.0f;
                outputResults[i].sumExp = 0.0f;
            }
        }
        return planStatus;
    }
    if (numPairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (pairs == nullptr || outputEntries == nullptr || outputPlan == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }

    for (int i = 0; i < numPairs; ++i) {
        outputResults[i].pairId = pairs[i].pairId;
        outputResults[i].status = outputEntries[i].status;
        outputResults[i].maxP = 0.0f;
        outputResults[i].maxZm = 0.0f;
        outputResults[i].sumExp = 0.0f;
    }

    FwbwGpuDispatchInfo localDispatch;
    FwbwGpuDispatchInfo& dispatch = outputDispatch != nullptr ? *outputDispatch : localDispatch;
    clearDispatchInfo(dispatch, requestedMode);
    dispatch.eligiblePairs = outputPlan->eligiblePairs;
    dispatch.fallbackPairs = outputPlan->fallbackPairs;
    for (int i = 0; i < numPairs; ++i) {
        if (outputEntries[i].status != static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            continue;
        }
        const FwbwGpuBucket bucket = static_cast<FwbwGpuBucket>(outputEntries[i].bucket);
        if (bucket == FwbwGpuBucket::Tiny || bucket == FwbwGpuBucket::Small) {
            dispatch.tinySmallPairs++;
        } else if (bucket == FwbwGpuBucket::Medium) {
            dispatch.mediumPairs++;
        }
    }

    FwbwGpuExecutionMode resolvedMode = FwbwGpuExecutionMode::Serial;
    FwbwGpuStatus modeStatus = FwbwGpuStatus::Ok;
    if (requestedMode == FwbwGpuExecutionMode::TinySmallExperimental ||
        requestedMode == FwbwGpuExecutionMode::MediumExperimental) {
        modeStatus = FwbwGpuStatus::UnsupportedMode;
        if (config.allowSerialFallback == 0) {
            dispatch.resolvedMode = static_cast<int32_t>(requestedMode);
            dispatch.fallbackStatus = static_cast<int32_t>(modeStatus);
            markEligibleResultsUnsupported(outputResults, pairs, outputEntries, numPairs);
            return modeStatus;
        }
        dispatch.usedSerialFallback = 1;
        dispatch.fallbackStatus = static_cast<int32_t>(modeStatus);
        resolvedMode = FwbwGpuExecutionMode::Serial;
    } else if (requestedMode == FwbwGpuExecutionMode::Auto) {
        resolvedMode = FwbwGpuExecutionMode::Serial;
    }
    dispatch.resolvedMode = static_cast<int32_t>(resolvedMode);

    if (outputPlan->eligiblePairs == 0) {
        return FwbwGpuStatus::Ok;
    }
    if (scaledScoreRowMajor == nullptr || outputProbRowMajor == nullptr) {
        for (int i = 0; i < numPairs; ++i) {
            if (outputEntries[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
                outputResults[i].status = static_cast<int32_t>(FwbwGpuStatus::InvalidInput);
            }
        }
        return FwbwGpuStatus::InvalidInput;
    }

#ifndef HAVE_CUDA
    for (int i = 0; i < numPairs; ++i) {
        if (outputEntries[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            outputResults[i].status = static_cast<int32_t>(FwbwGpuStatus::CudaUnavailable);
        }
    }
    return FwbwGpuStatus::CudaUnavailable;
#else
    std::vector<FwbwGpuPair> eligiblePairs;
    std::vector<int> eligibleInputIndices;
    eligiblePairs.reserve(static_cast<size_t>(outputPlan->eligiblePairs));
    eligibleInputIndices.reserve(static_cast<size_t>(outputPlan->eligiblePairs));
    for (int i = 0; i < numPairs; ++i) {
        if (outputEntries[i].status == static_cast<int32_t>(FwbwGpuStatus::Ok)) {
            eligiblePairs.push_back(pairs[i]);
            eligibleInputIndices.push_back(i);
        }
    }

    std::vector<FwbwGpuResult> eligibleResults(eligiblePairs.size());
    const FwbwGpuStatus status = runFwbwGpuBaselineWithLimits(
        params,
        eligiblePairs.data(),
        static_cast<int>(eligiblePairs.size()),
        scaledScoreRowMajor,
        scoreCellCount,
        outputProbRowMajor,
        probCellCount,
        eligibleResults.data()
    );

    for (size_t i = 0; i < eligibleResults.size(); ++i) {
        outputResults[eligibleInputIndices[i]] = eligibleResults[i];
    }
    return status == FwbwGpuStatus::Ok ? FwbwGpuStatus::Ok : status;
#endif
}

FwbwGpuStatus runFwbwGpuMacPrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacResult* outputResult
) {
    if (outputResult == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearMacResult(*outputResult, FwbwGpuStatus::InvalidInput);

    uint64_t posteriorExtent = 0;
    uint64_t traceCells = 0;
    FwbwGpuStatus status = validateMacInput(input, &posteriorExtent, &traceCells);
    if (status != FwbwGpuStatus::Ok) {
        clearMacResult(*outputResult, status);
        return status;
    }

#ifndef HAVE_CUDA
    clearMacResult(*outputResult, FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    return runMacPrototypeOnCuda(input, posteriorExtent, traceCells, *outputResult, nullptr);
#endif
}

FwbwGpuStatus runFwbwGpuMacTracebackPrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacTracebackOutput* outputTraceback
) {
    if (outputTraceback == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearMacTracebackOutput(*outputTraceback, FwbwGpuStatus::InvalidInput);
    if (outputTraceback->cigar == nullptr && outputTraceback->cigarCapacity > 0) {
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t posteriorExtent = 0;
    uint64_t traceCells = 0;
    FwbwGpuStatus status = validateMacInput(input, &posteriorExtent, &traceCells);
    if (status != FwbwGpuStatus::Ok) {
        clearMacTracebackOutput(*outputTraceback, status);
        return status;
    }

#ifndef HAVE_CUDA
    clearMacTracebackOutput(*outputTraceback, FwbwGpuStatus::CudaUnavailable);
    return FwbwGpuStatus::CudaUnavailable;
#else
    std::vector<uint8_t> trace;
    status = runMacPrototypeOnCuda(input, posteriorExtent, traceCells, outputTraceback->result, &trace);
    if (status != FwbwGpuStatus::Ok) {
        clearMacTracebackOutput(*outputTraceback, status);
        return status;
    }
    status = renderMacCigarFromTrace(input, trace, *outputTraceback);
    if (status != FwbwGpuStatus::Ok) {
        clearMacTracebackOutput(*outputTraceback, status);
        return status;
    }
    outputTraceback->result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
#endif
}

FwbwGpuStatus runFwbwGpuMacDenseTracePrototype(
    const FwbwGpuMacInput& input,
    FwbwGpuMacDenseTraceOutput* outputDenseTrace
) {
    if (outputDenseTrace == nullptr) {
        return FwbwGpuStatus::InvalidInput;
    }
    clearMacDenseTraceOutput(*outputDenseTrace, FwbwGpuStatus::InvalidInput);
    if (outputDenseTrace->denseTraceRowMajor == nullptr && outputDenseTrace->denseTraceCapacity > 0) {
        return FwbwGpuStatus::InvalidInput;
    }

    uint64_t posteriorExtent = 0;
    uint64_t traceCells = 0;
    FwbwGpuStatus status = validateMacInput(input, &posteriorExtent, &traceCells);
    outputDenseTrace->denseTraceBytesWritten = traceCells;
    if (status != FwbwGpuStatus::Ok) {
        clearMacDenseTraceOutput(*outputDenseTrace, status);
        outputDenseTrace->denseTraceBytesWritten = traceCells;
        return status;
    }
    if (outputDenseTrace->denseTraceCapacity < traceCells) {
        clearMacDenseTraceOutput(*outputDenseTrace, FwbwGpuStatus::BufferTooSmall);
        outputDenseTrace->denseTraceBytesWritten = traceCells;
        outputDenseTrace->denseTraceOverflow = 1;
        return FwbwGpuStatus::BufferTooSmall;
    }

#ifndef HAVE_CUDA
    clearMacDenseTraceOutput(*outputDenseTrace, FwbwGpuStatus::CudaUnavailable);
    outputDenseTrace->denseTraceBytesWritten = traceCells;
    return FwbwGpuStatus::CudaUnavailable;
#else
    std::vector<uint8_t> trace;
    status = runMacPrototypeOnCuda(input, posteriorExtent, traceCells, outputDenseTrace->result, &trace);
    if (status != FwbwGpuStatus::Ok) {
        clearMacDenseTraceOutput(*outputDenseTrace, status);
        outputDenseTrace->denseTraceBytesWritten = traceCells;
        return status;
    }
    if (trace.size() != static_cast<size_t>(traceCells)) {
        clearMacDenseTraceOutput(*outputDenseTrace, FwbwGpuStatus::InternalError);
        outputDenseTrace->denseTraceBytesWritten = traceCells;
        return FwbwGpuStatus::InternalError;
    }
    if (traceCells != 0) {
        std::memcpy(outputDenseTrace->denseTraceRowMajor, trace.data(), static_cast<size_t>(traceCells));
    }
    outputDenseTrace->denseTraceBytesWritten = traceCells;
    outputDenseTrace->denseTraceOverflow = 0;
    outputDenseTrace->result.status = static_cast<int32_t>(FwbwGpuStatus::Ok);
    return FwbwGpuStatus::Ok;
#endif
}
