#!/usr/bin/env python3
"""Compare CPU and GPU float32 artifacts for FwBw GPU validation."""

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_ABS_TOL = 2e-4
DEFAULT_REL_TOL = 1e-3
ALIGNMENT_FIELDS = (
    "score",
    "alignment_score",
    "alignment_length",
    "qStart",
    "qEnd",
    "tStart",
    "tEnd",
    "maxP",
    "cigar",
)


def parse_shape(shape: Optional[str]) -> Optional[Tuple[int, int]]:
    if shape is None:
        return None
    parts = shape.lower().replace(",", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"shape must be ROWSxCOLS, got {shape!r}")
    rows, cols = int(parts[0]), int(parts[1])
    if rows <= 0 or cols <= 0:
        raise ValueError("shape dimensions must be positive")
    return rows, cols


def read_float32(path: Path) -> List[float]:
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise ValueError(f"{path} size {len(data)} is not divisible by 4")
    if not data:
        return []
    return list(struct.unpack("<" + "f" * (len(data) // 4), data))


def default_metadata_path(artifact: Path) -> Optional[Path]:
    candidate = artifact.parent / "metadata.json"
    return candidate if candidate.exists() else None


def read_metadata(path: Optional[Path]) -> Dict[str, object]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def shape_from_metadata(metadata: Dict[str, object]) -> Optional[Tuple[int, int]]:
    shape = metadata.get("shape")
    if isinstance(shape, dict):
        rows = shape.get("rows")
        cols = shape.get("cols")
        if isinstance(rows, int) and isinstance(cols, int):
            return rows, cols
    if isinstance(shape, list) and len(shape) == 2:
        rows, cols = shape
        if isinstance(rows, int) and isinstance(cols, int):
            return rows, cols
    return None


def relative_diff(cpu: float, gpu: float, abs_diff: float) -> float:
    denom = abs(cpu)
    if denom <= 1e-12:
        return 0.0 if abs_diff <= 1e-12 else math.inf
    return abs_diff / denom


def compare_values(
    cpu_values: Sequence[float],
    gpu_values: Sequence[float],
    abs_tol: float,
    rel_tol: float,
) -> Dict[str, object]:
    if len(cpu_values) != len(gpu_values):
        raise ValueError(f"artifact length mismatch: cpu={len(cpu_values)} gpu={len(gpu_values)}")

    max_abs = 0.0
    max_rel = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    cells_above = 0
    cpu_nan = gpu_nan = cpu_inf = gpu_inf = 0
    first_above = None
    worst_index = -1

    for idx, (cpu, gpu) in enumerate(zip(cpu_values, gpu_values)):
        cpu_is_nan = math.isnan(cpu)
        gpu_is_nan = math.isnan(gpu)
        cpu_is_inf = math.isinf(cpu)
        gpu_is_inf = math.isinf(gpu)
        cpu_nan += int(cpu_is_nan)
        gpu_nan += int(gpu_is_nan)
        cpu_inf += int(cpu_is_inf)
        gpu_inf += int(gpu_is_inf)

        if cpu_is_nan or gpu_is_nan or cpu_is_inf or gpu_is_inf:
            cells_above += 1
            if first_above is None:
                first_above = idx
            continue

        abs_diff = abs(gpu - cpu)
        rel = relative_diff(cpu, gpu, abs_diff)
        sum_abs += abs_diff
        sum_sq += abs_diff * abs_diff
        if abs_diff > max_abs:
            max_abs = abs_diff
            worst_index = idx
        if rel > max_rel:
            max_rel = rel
        if abs_diff > abs_tol or rel > rel_tol:
            cells_above += 1
            if first_above is None:
                first_above = idx

    n = len(cpu_values)
    return {
        "status": "pass" if cells_above == 0 else "fail",
        "num_cells": n,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "mean_abs_diff": sum_abs / n if n else 0.0,
        "rms_diff": math.sqrt(sum_sq / n) if n else 0.0,
        "cells_above_tolerance": cells_above,
        "abs_tolerance": abs_tol,
        "rel_tolerance": rel_tol,
        "num_nan": cpu_nan + gpu_nan,
        "num_inf": cpu_inf + gpu_inf,
        "cpu_nan": cpu_nan,
        "gpu_nan": gpu_nan,
        "cpu_inf": cpu_inf,
        "gpu_inf": gpu_inf,
        "first_above_tolerance_index": first_above,
        "worst_abs_diff_index": worst_index,
    }


def compare_metadata(cpu_meta: Dict[str, object], gpu_meta: Dict[str, object]) -> Dict[str, object]:
    fields: Dict[str, object] = {}
    for field in ALIGNMENT_FIELDS:
        if field not in cpu_meta and field not in gpu_meta:
            continue
        cpu_value = cpu_meta.get(field)
        gpu_value = gpu_meta.get(field)
        if isinstance(cpu_value, (int, float)) and isinstance(gpu_value, (int, float)):
            fields[field] = {
                "cpu": cpu_value,
                "gpu": gpu_value,
                "diff": float(gpu_value) - float(cpu_value),
            }
        else:
            fields[field] = {
                "cpu": cpu_value,
                "gpu": gpu_value,
                "equal": cpu_value == gpu_value,
            }
    return fields


def compare_artifacts(
    cpu_path: Path,
    gpu_path: Path,
    shape: Optional[Tuple[int, int]],
    cpu_metadata_path: Optional[Path],
    gpu_metadata_path: Optional[Path],
    abs_tol: float,
    rel_tol: float,
) -> Dict[str, object]:
    cpu_meta = read_metadata(cpu_metadata_path or default_metadata_path(cpu_path))
    gpu_meta = read_metadata(gpu_metadata_path or default_metadata_path(gpu_path))
    inferred_shape = shape or shape_from_metadata(cpu_meta) or shape_from_metadata(gpu_meta)

    cpu_values = read_float32(cpu_path)
    gpu_values = read_float32(gpu_path)
    metrics = compare_values(cpu_values, gpu_values, abs_tol, rel_tol)
    if inferred_shape is not None:
        rows, cols = inferred_shape
        if rows * cols != metrics["num_cells"]:
            raise ValueError(f"shape {rows}x{cols} does not match {metrics['num_cells']} cells")
        metrics["shape"] = [rows, cols]

    return {
        "cpu_artifact": str(cpu_path),
        "gpu_artifact": str(gpu_path),
        "metrics": metrics,
        "metadata_comparison": compare_metadata(cpu_meta, gpu_meta),
    }


def write_float32(path: Path, values: Sequence[float]) -> None:
    path.write_bytes(struct.pack("<" + "f" * len(values), *values))


def self_test() -> Dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="fwbw-v101-compare-") as tmp:
        base = Path(tmp)
        cpu = base / "cpu.float32.bin"
        gpu = base / "gpu.float32.bin"
        write_float32(cpu, [0.0, 1.0, -2.0, 4.0])
        write_float32(gpu, [0.0, 1.0 + 1e-5, -2.0, 4.0 - 1e-5])
        result = compare_artifacts(cpu, gpu, (2, 2), None, None, DEFAULT_ABS_TOL, DEFAULT_REL_TOL)
    result["self_test"] = True
    return result


def print_summary(result: Dict[str, object]) -> None:
    metrics = result["metrics"]
    print(
        "compare status={status} cells={cells} max_abs_diff={max_abs:.9g} "
        "mean_abs_diff={mean_abs:.9g} rms_diff={rms:.9g} cells_above_tolerance={above} "
        "num_nan={nan} num_inf={inf}".format(
            status=metrics["status"],
            cells=metrics["num_cells"],
            max_abs=metrics["max_abs_diff"],
            mean_abs=metrics["mean_abs_diff"],
            rms=metrics["rms_diff"],
            above=metrics["cells_above_tolerance"],
            nan=metrics["num_nan"],
            inf=metrics["num_inf"],
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, help="CPU float32 artifact")
    parser.add_argument("--gpu", type=Path, help="GPU float32 artifact")
    parser.add_argument("--shape", help="artifact shape as ROWSxCOLS")
    parser.add_argument("--cpu-metadata", type=Path, help="optional CPU metadata JSON")
    parser.add_argument("--gpu-metadata", type=Path, help="optional GPU metadata JSON")
    parser.add_argument("--abs-tol", type=float, default=DEFAULT_ABS_TOL)
    parser.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    parser.add_argument("--json-output", type=Path, help="write full JSON report")
    parser.add_argument("--self-test", action="store_true", help="run CUDA-free comparator smoke test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        result = self_test()
    else:
        if args.cpu is None or args.gpu is None:
            raise SystemExit("--cpu and --gpu are required unless --self-test is used")
        result = compare_artifacts(
            args.cpu,
            args.gpu,
            parse_shape(args.shape),
            args.cpu_metadata,
            args.gpu_metadata,
            args.abs_tol,
            args.rel_tol,
        )

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_summary(result)
    return 0 if result["metrics"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
