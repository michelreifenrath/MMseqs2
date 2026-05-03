#include "FwbwGpu.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

bool expectStatus(const char* name, FwbwGpuStatus got, FwbwGpuStatus expected) {
    const bool pass = got == expected;
    std::printf("structure-layout %s got=%d expected=%d %s\n",
                name,
                static_cast<int>(got),
                static_cast<int>(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

bool expectU64(const char* name, uint64_t got, uint64_t expected) {
    const bool pass = got == expected;
    std::printf("structure-layout %s got=%llu expected=%llu %s\n",
                name,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

bool expectInt(const char* name, int got, int expected) {
    const bool pass = got == expected;
    std::printf("structure-layout %s got=%d expected=%d %s\n",
                name, got, expected, pass ? "PASS" : "FAIL");
    return pass;
}

bool expectByte(const char* name, uint8_t got, uint8_t expected) {
    const bool pass = got == expected;
    std::printf("structure-layout %s got=%u expected=%u %s\n",
                name,
                static_cast<unsigned>(got),
                static_cast<unsigned>(expected),
                pass ? "PASS" : "FAIL");
    return pass;
}

bool expectFloat(const char* name, float got, float expected) {
    const bool pass = std::fabs(static_cast<double>(got) - static_cast<double>(expected)) <= 1e-6;
    std::printf("structure-layout %s got=%.9g expected=%.9g %s\n",
                name, got, expected, pass ? "PASS" : "FAIL");
    return pass;
}

FwbwGpuStructureDb makeAosDb(
    const std::vector<FwbwGpuFloat4>& ca,
    const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& lengths,
    const std::vector<uint8_t>* aa,
    const std::vector<uint8_t>* threeDi,
    const std::vector<uint8_t>* mask,
    const std::vector<uint32_t>* chainIds
) {
    FwbwGpuStructureDb db;
    db.coordLayout = static_cast<int32_t>(FwbwGpuStructureCoordLayout::AosFloat4);
    db.flags = 0;
    db.structureCount = static_cast<uint32_t>(lengths.size());
    db.totalResidues = static_cast<uint64_t>(ca.size());
    db.caAos = ca.empty() ? nullptr : ca.data();
    db.caX = nullptr;
    db.caY = nullptr;
    db.caZ = nullptr;
    db.offsets = offsets.empty() ? nullptr : offsets.data();
    db.lengths = lengths.empty() ? nullptr : lengths.data();
    db.aa = aa == nullptr || aa->empty() ? nullptr : aa->data();
    db.threeDi = threeDi == nullptr || threeDi->empty() ? nullptr : threeDi->data();
    db.coordMask = mask == nullptr || mask->empty() ? nullptr : mask->data();
    db.chainIds = chainIds == nullptr || chainIds->empty() ? nullptr : chainIds->data();
    if (db.aa != nullptr) { db.flags |= FWBW_GPU_STRUCTURE_FLAG_HAS_AA; }
    if (db.threeDi != nullptr) { db.flags |= FWBW_GPU_STRUCTURE_FLAG_HAS_THREEDI; }
    if (db.coordMask != nullptr) { db.flags |= FWBW_GPU_STRUCTURE_FLAG_HAS_COORD_MASK; }
    if (db.chainIds != nullptr) { db.flags |= FWBW_GPU_STRUCTURE_FLAG_HAS_CHAIN_IDS; }
    return db;
}

bool runAosOptionalFeatureTest() {
    std::vector<FwbwGpuFloat4> ca = {
        {1.0f, 2.0f, 3.0f, 9.0f},
        {4.0f, 5.0f, 6.0f, 8.0f},
        {7.0f, 8.0f, 9.0f, 7.0f},
        {10.0f, 11.0f, 12.0f, 6.0f},
        {13.0f, 14.0f, 15.0f, 5.0f}
    };
    std::vector<uint32_t> offsets = {0, 2};
    std::vector<uint32_t> lengths = {2, 3};
    std::vector<uint8_t> aa = {1, 2, 3, 4, 5};
    std::vector<uint8_t> threeDi = {11, 12, 13, 14, 15};
    std::vector<uint8_t> mask = {1, 1, 0, 1, 1};
    std::vector<uint32_t> chainIds = {100, 100, 200, 200, 201};
    const FwbwGpuStructureDb db = makeAosDb(ca, offsets, lengths, &aa, &threeDi, &mask, &chainIds);

    bool ok = true;
    ok = expectStatus("aos-validate", validateFwbwGpuStructureDb(db), FwbwGpuStatus::Ok) && ok;

    uint64_t offset = 0;
    ok = expectStatus("aos-offset-status", getFwbwGpuStructureResidueOffset(db, 1, 2, &offset), FwbwGpuStatus::Ok) && ok;
    ok = expectU64("aos-offset", offset, 4) && ok;

    FwbwGpuStructureCaRead caRead;
    ok = expectStatus("aos-ca-status", readFwbwGpuStructureCa(db, 0, 1, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectU64("aos-ca-global", caRead.globalOffset, 1) && ok;
    ok = expectInt("aos-ca-valid", caRead.valid, 1) && ok;
    ok = expectFloat("aos-ca-x", caRead.ca.x, 4.0f) && ok;
    ok = expectFloat("aos-ca-w-preserved", caRead.ca.w, 8.0f) && ok;

    ok = expectStatus("aos-mask-status", readFwbwGpuStructureCa(db, 1, 0, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectU64("aos-mask-global", caRead.globalOffset, 2) && ok;
    ok = expectInt("aos-mask-valid", caRead.valid, 0) && ok;

    uint8_t feature = 0;
    int32_t available = 0;
    ok = expectStatus("aos-aa-status", readFwbwGpuStructureAa(db, 1, 2, &feature, &available), FwbwGpuStatus::Ok) && ok;
    ok = expectInt("aos-aa-available", available, 1) && ok;
    ok = expectByte("aos-aa-value", feature, 5) && ok;
    ok = expectStatus("aos-3di-status", readFwbwGpuStructureThreeDi(db, 1, 1, &feature, &available), FwbwGpuStatus::Ok) && ok;
    ok = expectByte("aos-3di-value", feature, 14) && ok;
    uint32_t chainId = 0;
    ok = expectStatus("aos-chain-status", readFwbwGpuStructureChainId(db, 1, 2, &chainId, &available), FwbwGpuStatus::Ok) && ok;
    ok = expectInt("aos-chain-available", available, 1) && ok;
    ok = expectU64("aos-chain-value", chainId, 201) && ok;
    return ok;
}

bool runSoaAndNonSquareDescriptorTest() {
    std::vector<float> targetX = {1.0f, 2.0f};
    std::vector<float> targetY = {3.0f, 4.0f};
    std::vector<float> targetZ = {5.0f, 6.0f};
    std::vector<uint32_t> targetOffsets = {0};
    std::vector<uint32_t> targetLengths = {2};
    FwbwGpuStructureDb target;
    target.coordLayout = static_cast<int32_t>(FwbwGpuStructureCoordLayout::SoaFloat);
    target.flags = 0;
    target.structureCount = 1;
    target.totalResidues = 2;
    target.caAos = nullptr;
    target.caX = targetX.data();
    target.caY = targetY.data();
    target.caZ = targetZ.data();
    target.offsets = targetOffsets.data();
    target.lengths = targetLengths.data();
    target.aa = nullptr;
    target.threeDi = nullptr;
    target.coordMask = nullptr;
    target.chainIds = nullptr;

    std::vector<FwbwGpuFloat4> queryCa = {
        {10.0f, 20.0f, 30.0f, 0.0f},
        {11.0f, 21.0f, 31.0f, 0.0f},
        {12.0f, 22.0f, 32.0f, 0.0f}
    };
    std::vector<uint32_t> queryOffsets = {0};
    std::vector<uint32_t> queryLengths = {3};
    const FwbwGpuStructureDb query = makeAosDb(queryCa, queryOffsets, queryLengths, nullptr, nullptr, nullptr, nullptr);

    bool ok = true;
    ok = expectStatus("soa-target-validate", validateFwbwGpuStructureDb(target), FwbwGpuStatus::Ok) && ok;
    ok = expectStatus("nonsquare-query-validate", validateFwbwGpuStructureDb(query), FwbwGpuStatus::Ok) && ok;

    FwbwGpuStructureCaRead caRead;
    ok = expectStatus("soa-read-status", readFwbwGpuStructureCa(target, 0, 1, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectFloat("soa-read-x", caRead.ca.x, 2.0f) && ok;
    ok = expectFloat("soa-read-z", caRead.ca.z, 6.0f) && ok;
    ok = expectFloat("soa-read-w-defined", caRead.ca.w, 0.0f) && ok;
    ok = expectStatus("nonsquare-query-read-status", readFwbwGpuStructureCa(query, 0, 2, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectU64("nonsquare-query-offset", caRead.globalOffset, 2) && ok;

    uint8_t aa = 99;
    int32_t available = 1;
    ok = expectStatus("optional-null-aa-status", readFwbwGpuStructureAa(target, 0, 1, &aa, &available), FwbwGpuStatus::Ok) && ok;
    ok = expectInt("optional-null-aa-available", available, 0) && ok;
    ok = expectByte("optional-null-aa-value", aa, 0) && ok;
    return ok;
}

bool runMissingAndInvalidCoordinateTest() {
    std::vector<FwbwGpuFloat4> ca = {
        {1.0f, 2.0f, 3.0f, 0.0f},
        {std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f, 0.0f},
        {4.0f, 5.0f, 6.0f, 0.0f}
    };
    std::vector<uint32_t> offsets = {0};
    std::vector<uint32_t> lengths = {3};
    std::vector<uint8_t> mask = {1, 1, 0};
    const FwbwGpuStructureDb db = makeAosDb(ca, offsets, lengths, nullptr, nullptr, &mask, nullptr);

    bool ok = true;
    FwbwGpuStructureCaRead caRead;
    ok = expectStatus("nan-coordinate-status", readFwbwGpuStructureCa(db, 0, 1, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectInt("nan-coordinate-valid", caRead.valid, 0) && ok;
    ok = expectStatus("masked-coordinate-status", readFwbwGpuStructureCa(db, 0, 2, &caRead), FwbwGpuStatus::Ok) && ok;
    ok = expectInt("masked-coordinate-valid", caRead.valid, 0) && ok;
    return ok;
}

bool runInvalidDbTest() {
    bool ok = true;
    std::vector<FwbwGpuFloat4> ca = {{1.0f, 2.0f, 3.0f, 0.0f}, {4.0f, 5.0f, 6.0f, 0.0f}};
    std::vector<uint32_t> offsets = {0};
    std::vector<uint32_t> lengths = {2};
    FwbwGpuStructureDb db = makeAosDb(ca, offsets, lengths, nullptr, nullptr, nullptr, nullptr);

    FwbwGpuStructureDb empty = db;
    empty.structureCount = 0;
    empty.totalResidues = 0;
    empty.caAos = nullptr;
    empty.offsets = nullptr;
    empty.lengths = nullptr;
    ok = expectStatus("empty-valid", validateFwbwGpuStructureDb(empty), FwbwGpuStatus::Ok) && ok;
    empty.totalResidues = 1;
    ok = expectStatus("empty-total-invalid", validateFwbwGpuStructureDb(empty), FwbwGpuStatus::InvalidInput) && ok;

    FwbwGpuStructureDb broken = db;
    broken.offsets = nullptr;
    ok = expectStatus("null-offsets-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;
    broken = db;
    broken.caAos = nullptr;
    ok = expectStatus("missing-aos-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;
    broken = db;
    broken.flags = FWBW_GPU_STRUCTURE_FLAG_HAS_AA;
    ok = expectStatus("flag-without-aa-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;
    broken = db;
    broken.coordLayout = 99;
    ok = expectStatus("unknown-layout-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;

    std::vector<uint32_t> zeroLength = {0};
    broken = makeAosDb(ca, offsets, zeroLength, nullptr, nullptr, nullptr, nullptr);
    ok = expectStatus("zero-length-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;
    std::vector<uint32_t> gapOffsets = {1};
    broken = makeAosDb(ca, gapOffsets, lengths, nullptr, nullptr, nullptr, nullptr);
    ok = expectStatus("gap-offset-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;
    std::vector<uint32_t> shortLengths = {1};
    broken = makeAosDb(ca, offsets, shortLengths, nullptr, nullptr, nullptr, nullptr);
    ok = expectStatus("coverage-invalid", validateFwbwGpuStructureDb(broken), FwbwGpuStatus::InvalidInput) && ok;

    uint64_t residueOffset = 0;
    ok = expectStatus("out-of-range-structure", getFwbwGpuStructureResidueOffset(db, 1, 0, &residueOffset), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectStatus("out-of-range-residue", getFwbwGpuStructureResidueOffset(db, 0, 2, &residueOffset), FwbwGpuStatus::InvalidInput) && ok;
    ok = expectStatus("null-output-offset", getFwbwGpuStructureResidueOffset(db, 0, 0, nullptr), FwbwGpuStatus::InvalidInput) && ok;
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = runAosOptionalFeatureTest() && ok;
    ok = runSoaAndNonSquareDescriptorTest() && ok;
    ok = runMissingAndInvalidCoordinateTest() && ok;
    ok = runInvalidDbTest() && ok;
    std::printf("structure-layout tests %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
