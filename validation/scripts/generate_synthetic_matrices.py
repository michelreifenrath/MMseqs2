#!/usr/bin/env python3
"""Generate deterministic synthetic FwBw score matrices for V10 validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


SEEDS = (1, 42, 1234, 20260503, 20260504)
PATTERNS = (
    "uniform",
    "diagonal_dominant",
    "shifted_diagonal",
    "two_domains",
    "repeat_ambiguous",
    "sparse_good_cells",
    "high_dynamic_range",
    "all_bad",
    "random_normal",
    "random_lognormal",
)
SMOKE_SHAPES = ((4, 4), (8, 8), (16, 16), (17, 33), (32, 32))
REGRESSION_SHAPES = ((4, 4), (8, 8), (16, 16), (32, 32), (50, 300), (64, 64))


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def case_id(dataset: str, pattern: str, rows: int, cols: int, seed: int) -> str:
    return f"{dataset.lower()}_{pattern}_r{rows}_c{cols}_seed{seed}"


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def matrix_value(pattern: str, rows: int, cols: int, i: int, j: int, rng: random.Random, seed: int) -> float:
    diag_j = round(i * (cols - 1) / max(1, rows - 1)) if rows > 1 and cols > 1 else 0
    diag_dist = abs(j - diag_j)
    scale = max(1, min(rows, cols))

    if pattern == "uniform":
        return 0.25
    if pattern == "diagonal_dominant":
        return 4.0 - 0.9 * diag_dist if diag_dist <= 3 else -3.5 - 0.03 * diag_dist
    if pattern == "shifted_diagonal":
        shift = max(1, cols // 7)
        shifted = (diag_j + shift + (seed % 3) - 1) % cols
        dist = min(abs(j - shifted), cols - abs(j - shifted))
        return 3.5 - 0.8 * dist if dist <= 4 else -2.75
    if pattern == "two_domains":
        row_mid = rows // 2
        col_mid = cols // 2
        in_first = i < row_mid and j < col_mid
        in_second = i >= row_mid and j >= col_mid
        local_i = i if in_first else i - row_mid
        local_rows = max(1, row_mid if in_first else rows - row_mid)
        local_cols = max(1, col_mid if in_first else cols - col_mid)
        local_diag = round(local_i * (local_cols - 1) / max(1, local_rows - 1))
        local_j = j if in_first else j - col_mid
        if in_first or in_second:
            return 3.8 - 0.7 * abs(local_j - local_diag)
        return -4.0
    if pattern == "repeat_ambiguous":
        period = max(2, scale // 4)
        repeat_dist = min(abs((i % period) - (j % period)), period - abs((i % period) - (j % period)))
        return 2.8 - 0.65 * repeat_dist + (0.35 if diag_dist <= 1 else 0.0)
    if pattern == "sparse_good_cells":
        marker = (i * 1103515245 + j * 12345 + seed) & 0xFFFF
        if marker % 97 == 0 or diag_dist == 0 and (i + seed) % 5 == 0:
            return 6.0 + ((marker % 11) * 0.1)
        return -6.0 + ((marker % 17) * 0.03)
    if pattern == "high_dynamic_range":
        marker = (i * 2654435761 + j * 2246822519 + seed) & 0xFFFFFFFF
        base = -35.0 + float(marker % 1000) / 1000.0
        if diag_dist <= 1:
            return 28.0 - 2.0 * diag_dist
        if marker % 113 == 0:
            return 35.0
        return base
    if pattern == "all_bad":
        return -18.0
    if pattern == "random_normal":
        return clamp(rng.gauss(0.0, 2.0), -8.0, 8.0)
    if pattern == "random_lognormal":
        sign = 1.0 if ((i + j + seed) % 3 == 0) else -1.0
        return clamp(sign * (math.exp(rng.gauss(0.0, 0.85)) - 1.0), -10.0, 10.0)
    raise ValueError(f"unknown pattern: {pattern}")


def make_matrix(pattern: str, rows: int, cols: int, seed: int) -> List[float]:
    rng = random.Random(f"{seed}:{pattern}:{rows}x{cols}")
    values: List[float] = []
    for i in range(rows):
        for j in range(cols):
            values.append(f32(matrix_value(pattern, rows, cols, i, j, rng, seed)))
    return values


def write_float32_matrix(path: Path, values: Sequence[float]) -> None:
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(values: Sequence[float]) -> Dict[str, float]:
    total = math.fsum(values)
    return {
        "min": min(values),
        "max": max(values),
        "mean": total / len(values),
    }


def smoke_cases(dataset: str) -> Iterable[Tuple[str, int, int, int]]:
    seeds = (1, 42)
    for pattern_index, pattern in enumerate(PATTERNS):
        for seed_index, seed in enumerate(seeds):
            rows, cols = SMOKE_SHAPES[(pattern_index + seed_index) % len(SMOKE_SHAPES)]
            yield pattern, rows, cols, seed


def regression_cases(dataset: str) -> Iterable[Tuple[str, int, int, int]]:
    for pattern in PATTERNS:
        for seed in SEEDS:
            for rows, cols in REGRESSION_SHAPES:
                yield pattern, rows, cols, seed


def iter_cases(dataset: str) -> Iterable[Tuple[str, int, int, int]]:
    normalized = dataset.upper()
    if normalized == "SYNTH-SMOKE":
        return smoke_cases(normalized)
    if normalized == "SYNTH-REGRESSION":
        return regression_cases(normalized)
    raise ValueError(f"unsupported dataset: {dataset}")


def generate(dataset: str, out_dir: Path, manifest_path: Path) -> Dict[str, object]:
    dataset = dataset.upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for pattern, rows, cols, seed in iter_cases(dataset):
            cid = case_id(dataset, pattern, rows, cols, seed)
            case_dir = out_dir / cid
            case_dir.mkdir(parents=True, exist_ok=True)
            matrix_path = case_dir / "score_matrix.float32.bin"
            metadata_path = case_dir / "metadata.json"

            values = make_matrix(pattern, rows, cols, seed)
            write_float32_matrix(matrix_path, values)
            digest = sha256_file(matrix_path)
            summary = summarize(values)

            metadata: Dict[str, object] = {
                "id": cid,
                "dataset": dataset,
                "seed": seed,
                "pattern": pattern,
                "shape": {"rows": rows, "cols": cols},
                "dtype": "float32",
                "byte_order": "little_endian",
                "order": "row_major",
                "data_file": "score_matrix.float32.bin",
                "sha256": digest,
                "summary": summary,
            }
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            record = {
                "id": cid,
                "dataset": dataset,
                "seed": seed,
                "pattern": pattern,
                "shape": [rows, cols],
                "dtype": "float32",
                "byte_order": "little_endian",
                "order": "row_major",
                "sha256": digest,
                "relative_path": str(matrix_path.relative_to(out_dir.parent)),
                "metadata_path": str(metadata_path.relative_to(out_dir.parent)),
                "num_cells": rows * cols,
                "summary": summary,
            }
            manifest.write(json.dumps(record, sort_keys=True) + "\n")
            records.append(record)

    return {
        "dataset": dataset,
        "cases": len(records),
        "out_dir": str(out_dir),
        "manifest": str(manifest_path),
        "patterns": list(PATTERNS),
        "seeds": list(SEEDS),
        "smoke_shapes": [list(shape) for shape in SMOKE_SHAPES],
        "regression_shapes": [list(shape) for shape in REGRESSION_SHAPES],
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    default_out = root / "validation" / "processed" / "synthetic"
    default_manifest = root / "validation" / "manifests" / "synth-smoke.jsonl"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SYNTH-SMOKE", choices=("SYNTH-SMOKE", "SYNTH-REGRESSION"))
    parser.add_argument("--out", type=Path, default=default_out, help="output directory for generated cases")
    parser.add_argument("--manifest", type=Path, default=None, help="JSONL manifest path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = args.manifest
    if manifest is None:
        suffix = "synth-smoke.jsonl" if args.dataset == "SYNTH-SMOKE" else "synth-regression.jsonl"
        manifest = Path(__file__).resolve().parents[2] / "validation" / "manifests" / suffix
    result = generate(args.dataset, args.out, manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
