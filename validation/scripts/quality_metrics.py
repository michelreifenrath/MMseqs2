#!/usr/bin/env python3
"""Build V10.3b quality metrics from FwBw CPU/GPU validation artifacts."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import compare_cpu_gpu


TOP_K_VALUES = (1, 5, 10)
MAC_LOCAL_MODE = 1
MAC_SEMIGLOBAL_MODE = 2
MAC_GLOBAL_MODE = 3
MAC_STOP = 0
MAC_M = 1
MAC_I = 2
MAC_D = 3
NEG_FLOAT_MAX = -3.4028234663852886e38


def load_manifest(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def expected_cpu_artifact(out_dir: Path, case_id: str, variant: str = "full") -> Path:
    if variant == "full":
        return out_dir / "expected" / "cpu" / case_id / "posterior.float32.bin"
    return out_dir / "variants" / variant / "cpu" / case_id / "posterior.float32.bin"


def expected_gpu_artifact(out_dir: Path, case_id: str, variant: str = "full") -> Path:
    if variant == "full":
        return out_dir / "gpu" / case_id / "posterior.float32.bin"
    return out_dir / "variants" / variant / "gpu" / case_id / "posterior.float32.bin"


def metadata_for_artifact(path: Path) -> Optional[Path]:
    metadata = path.parent / "metadata.json"
    return metadata if metadata.exists() else None


def read_metadata_for_artifact(path: Path) -> Dict[str, object]:
    metadata = metadata_for_artifact(path)
    if metadata is None:
        return {}
    return json.loads(metadata.read_text(encoding="utf-8"))


def shape_tuple(record: Dict[str, object]) -> Optional[Tuple[int, int]]:
    shape = record.get("shape")
    if isinstance(shape, list) and len(shape) == 2 and all(isinstance(v, int) for v in shape):
        return int(shape[0]), int(shape[1])
    if isinstance(shape, dict):
        rows = shape.get("rows")
        cols = shape.get("cols")
        if isinstance(rows, int) and isinstance(cols, int):
            return rows, cols
    return None


def numeric(value: object) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def finite_numeric(value: object) -> Optional[float]:
    out = numeric(value)
    if out is None or not math.isfinite(out):
        return None
    return out


def metadata_mact(metadata: Dict[str, object]) -> Optional[float]:
    params = metadata.get("params")
    if not isinstance(params, dict):
        return None
    return finite_numeric(params.get("mact"))


def metadata_max_p(metadata: Dict[str, object]) -> Optional[float]:
    return finite_numeric(metadata.get("maxP"))


def matrix_summary(values: Sequence[float], rows: int, cols: int) -> Dict[str, object]:
    finite_count = 0
    nan_count = 0
    inf_count = 0
    total = 0.0
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    argmax_index: Optional[int] = None

    for idx, value in enumerate(values):
        if math.isnan(value):
            nan_count += 1
            continue
        if math.isinf(value):
            inf_count += 1
            continue
        finite_count += 1
        total += float(value)
        if min_value is None or value < min_value:
            min_value = float(value)
        if max_value is None or value > max_value:
            max_value = float(value)
            argmax_index = idx

    argmax = None
    if argmax_index is not None:
        argmax = {
            "index": argmax_index,
            "row": argmax_index // cols,
            "col": argmax_index % cols,
            "value": max_value,
        }

    return {
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "min": min_value,
        "max": max_value,
        "mean": total / finite_count if finite_count else None,
        "posteriorMax": max_value,
        "argmax_cell": argmax,
        "shape": [rows, cols],
    }


def compare_argmax(cpu: Dict[str, object], gpu: Dict[str, object]) -> Dict[str, object]:
    cpu_cell = cpu.get("argmax_cell")
    gpu_cell = gpu.get("argmax_cell")
    if not isinstance(cpu_cell, dict) or not isinstance(gpu_cell, dict):
        return {"status": "not_available", "reason": "argmax is undefined when no finite posterior cells exist"}
    cpu_row = int(cpu_cell["row"])
    cpu_col = int(cpu_cell["col"])
    gpu_row = int(gpu_cell["row"])
    gpu_col = int(gpu_cell["col"])
    return {
        "status": "available",
        "equal": cpu_row == gpu_row and cpu_col == gpu_col,
        "row_delta": gpu_row - cpu_row,
        "col_delta": gpu_col - cpu_col,
        "manhattan_delta": abs(gpu_row - cpu_row) + abs(gpu_col - cpu_col),
    }


def best_mac_state(stop_term: float, match_term: float, insert_term: float, delete_term: float) -> Tuple[float, int]:
    if stop_term > match_term:
        out = stop_term
        state = MAC_STOP
    else:
        out = match_term
        state = MAC_M
    if insert_term > out:
        out = insert_term
        state = MAC_I
    if delete_term > out:
        out = delete_term
        state = MAC_D
    return out, state


def mac_cov(start_pos: int, end_pos: int, length: int) -> float:
    if length <= 0 or start_pos < 0 or end_pos < 0:
        return 0.0
    lo = min(start_pos, end_pos)
    hi = min(length, max(start_pos, end_pos))
    return float(hi - lo + 1) / float(length)


def compute_mac_alignment(
    values: Sequence[float],
    rows: int,
    cols: int,
    mact: float,
    mode: int = MAC_LOCAL_MODE,
) -> Dict[str, object]:
    if rows <= 0 or cols <= 0 or len(values) != rows * cols or not math.isfinite(mact):
        return {"status": "invalid_input", "reason": "invalid shape, posterior length, or mact"}
    if mode not in (MAC_LOCAL_MODE, MAC_SEMIGLOBAL_MODE, MAC_GLOBAL_MODE):
        return {"status": "unsupported_mode", "reason": f"unsupported MAC mode {mode}"}
    for value in values:
        if not math.isfinite(value):
            return {"status": "invalid_input", "reason": "posterior contains NaN or Inf"}

    posterior_max = max(values) if values else 0.0
    prev = [0.0] * (cols + 1)
    curr = [0.0] * (cols + 1)
    bt = [MAC_STOP] * ((rows + 1) * (cols + 1))

    if mode == MAC_GLOBAL_MODE:
        prev = [NEG_FLOAT_MAX] * (cols + 1)
        prev[0] = 0.0
        curr[0] = NEG_FLOAT_MAX

    max_i = 0
    max_j = 0
    score = NEG_FLOAT_MAX

    for i in range(1, rows + 1):
        curr[0] = NEG_FLOAT_MAX if mode == MAC_GLOBAL_MODE else 0.0
        for j in range(1, cols + 1):
            p = float(values[(i - 1) * cols + (j - 1)])
            stop_term = p - mact
            match_term = prev[j - 1] + p - mact
            delete_term = prev[j] - 0.5 * mact
            insert_term = curr[j - 1] - 0.5 * mact
            curr[j], state = best_mac_state(stop_term, match_term, insert_term, delete_term)
            bt[i * (cols + 1) + j] = state

            if mode == MAC_LOCAL_MODE:
                if curr[j] > score:
                    max_i = i
                    max_j = j
                    score = curr[j]
            elif mode == MAC_SEMIGLOBAL_MODE:
                if (i == rows or j == cols) and curr[j] > score:
                    max_i = i
                    max_j = j
                    score = curr[j]
        prev, curr = curr, prev

    if mode == MAC_GLOBAL_MODE:
        max_i = rows
        max_j = cols
        score = prev[cols]

    q_end = max_j - 1
    t_end = max_i - 1
    q_start = max_j
    t_start = max_i
    cigar_reversed: List[str] = []

    exit_loop = False
    while max_i > 0 and max_j > 0 and not exit_loop:
        state = bt[max_i * (cols + 1) + max_j]
        if state == MAC_M:
            max_i -= 1
            max_j -= 1
            q_start = max_j
            t_start = max_i
            cigar_reversed.append("M")
        elif state == MAC_I:
            max_j -= 1
            cigar_reversed.append("I")
        elif state == MAC_D:
            max_i -= 1
            cigar_reversed.append("D")
        else:
            exit_loop = True

    while cigar_reversed and cigar_reversed[-1] != "M":
        cigar_reversed.pop()
    cigar = "".join(reversed(cigar_reversed))

    return {
        "status": "available",
        "method": "fwbw_mac_cpu_reference_python_port",
        "mode": "local" if mode == MAC_LOCAL_MODE else ("semiglobal" if mode == MAC_SEMIGLOBAL_MODE else "global"),
        "posteriorMax": posterior_max,
        "alignment_score": score,
        "qStart": q_start,
        "qEnd": q_end,
        "tStart": t_start,
        "tEnd": t_end,
        "qCov": mac_cov(q_start, q_end, cols),
        "tCov": mac_cov(t_start, t_end, rows),
        "alignment_length": len(cigar),
        "cigar": cigar,
    }


def numeric_delta(cpu_value: object, gpu_value: object) -> Dict[str, object]:
    cpu_num = numeric(cpu_value)
    gpu_num = numeric(gpu_value)
    if cpu_num is None or gpu_num is None:
        return {"status": "not_available", "reason": "one or both values are not numeric"}
    diff = gpu_num - cpu_num
    return {
        "status": "available",
        "cpu": cpu_num,
        "gpu": gpu_num,
        "diff": diff,
        "abs_diff": abs(diff),
        "equal": diff == 0.0,
    }


def reference_variant_numeric_delta(reference_value: object, variant_value: object) -> Dict[str, object]:
    reference_num = numeric(reference_value)
    variant_num = numeric(variant_value)
    if reference_num is None or variant_num is None:
        return {"status": "not_available", "reason": "one or both values are not numeric"}
    diff = variant_num - reference_num
    return {
        "status": "available",
        "reference": reference_num,
        "variant": variant_num,
        "diff": diff,
        "abs_diff": abs(diff),
        "equal": diff == 0.0,
    }


def int_field_delta(cpu: Dict[str, object], gpu: Dict[str, object], field: str) -> Dict[str, object]:
    cpu_value = cpu.get(field)
    gpu_value = gpu.get(field)
    if not isinstance(cpu_value, int) or not isinstance(gpu_value, int):
        return {"status": "not_available", "reason": f"{field} is unavailable"}
    return {
        "status": "available",
        "cpu": cpu_value,
        "gpu": gpu_value,
        "delta": gpu_value - cpu_value,
        "equal": cpu_value == gpu_value,
    }


def reference_variant_int_field_delta(reference: Dict[str, object], variant: Dict[str, object], field: str) -> Dict[str, object]:
    reference_value = reference.get(field)
    variant_value = variant.get(field)
    if not isinstance(reference_value, int) or not isinstance(variant_value, int):
        return {"status": "not_available", "reason": f"{field} is unavailable"}
    return {
        "status": "available",
        "reference": reference_value,
        "variant": variant_value,
        "delta": variant_value - reference_value,
        "equal": reference_value == variant_value,
    }


def report_case_id(report: Dict[str, object]) -> Optional[str]:
    for key in ("cpu_artifact", "gpu_artifact"):
        value = report.get(key)
        if isinstance(value, str) and value:
            return Path(value).parent.name
    return None


def reports_by_case(artifact_compare: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    reports: Dict[str, Dict[str, object]] = {}
    raw_reports = artifact_compare.get("reports")
    if isinstance(raw_reports, list):
        for report in raw_reports:
            if isinstance(report, dict):
                cid = report_case_id(report)
                if cid:
                    reports[cid] = report
    return reports


def compare_metrics_subset(report: Dict[str, object]) -> Dict[str, object]:
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        return {"status": "not_available", "reason": "artifact comparison metrics are unavailable"}
    fields = (
        "status",
        "num_cells",
        "max_abs_diff",
        "max_rel_diff",
        "mean_abs_diff",
        "rms_diff",
        "cells_above_tolerance",
        "abs_tolerance",
        "rel_tolerance",
        "num_nan",
        "num_inf",
        "cpu_nan",
        "gpu_nan",
        "cpu_inf",
        "gpu_inf",
        "first_above_tolerance_index",
        "worst_abs_diff_index",
        "shape",
    )
    return {field: metrics.get(field) for field in fields if field in metrics}


def posterior_delta_metrics(
    reference_values: Sequence[float],
    variant_values: Sequence[float],
    rows: int,
    cols: int,
) -> Dict[str, object]:
    metrics = compare_cpu_gpu.compare_values(
        reference_values,
        variant_values,
        math.inf,
        math.inf,
    )
    metrics["shape"] = [rows, cols]
    metrics["hard_gate"] = False
    metrics["status"] = "pass" if metrics.get("num_nan", 0) == 0 and metrics.get("num_inf", 0) == 0 else "fail"
    return metrics


def unavailable_metrics() -> Dict[str, object]:
    return {
        "production_alignment_score": {
            "status": "not_available",
            "reason": "V10.3b validation artifacts contain posterior matrices and metadata, not production pipeline result scores/e-values/bitscores/LoLscores.",
        },
        "sequence_identity": {
            "status": "not_available",
            "reason": "Synthetic score-matrix artifacts do not carry query/target residue symbols, so identity cannot be derived without adding sequence fixtures to the artifact schema.",
        },
    }


def build_case_metrics(
    out_dir: Path,
    record: Dict[str, object],
    compare_report: Optional[Dict[str, object]],
) -> Dict[str, object]:
    cid = str(record["id"])
    shape = shape_tuple(record)
    base = {
        "case_id": cid,
        "dataset": record.get("dataset"),
        "pattern": record.get("pattern"),
        "seed": record.get("seed"),
        "shape": list(shape) if shape else None,
        "hard_pass_fail_metrics": ["posterior_compare.status"],
        "informational_metrics": [
            "posterior_summary",
            "derived_mac_alignment",
            "cigar_equality",
            "dataset_rank_metrics",
        ],
        "not_available": unavailable_metrics(),
    }
    if shape is None:
        return {**base, "status": "fail", "error": "manifest record is missing a valid shape"}

    rows, cols = shape
    cpu_path = expected_cpu_artifact(out_dir, cid)
    gpu_path = expected_gpu_artifact(out_dir, cid)
    if not cpu_path.exists() or not gpu_path.exists():
        reason = "missing CPU artifact" if not cpu_path.exists() else "missing GPU artifact"
        return {
            **base,
            "status": "not_available",
            "reason": reason,
            "cpu_artifact": str(cpu_path) if cpu_path.exists() else None,
            "gpu_artifact": str(gpu_path) if gpu_path.exists() else None,
        }

    try:
        cpu_values = compare_cpu_gpu.read_float32(cpu_path)
        gpu_values = compare_cpu_gpu.read_float32(gpu_path)
        if len(cpu_values) != rows * cols or len(gpu_values) != rows * cols:
            raise ValueError(f"artifact shape mismatch for {cid}")
        cpu_meta = read_metadata_for_artifact(cpu_path)
        gpu_meta = read_metadata_for_artifact(gpu_path)
        cpu_summary = matrix_summary(cpu_values, rows, cols)
        gpu_summary = matrix_summary(gpu_values, rows, cols)

        cpu_meta_max_p = metadata_max_p(cpu_meta)
        gpu_meta_max_p = metadata_max_p(gpu_meta)
        cpu_mact = metadata_mact(cpu_meta)
        gpu_mact = metadata_mact(gpu_meta)
        mact = cpu_mact if cpu_mact is not None else gpu_mact
        if mact is None:
            cpu_mac = {"status": "not_available", "reason": "metadata params.mact is unavailable"}
            gpu_mac = {"status": "not_available", "reason": "metadata params.mact is unavailable"}
        else:
            cpu_mac = compute_mac_alignment(cpu_values, rows, cols, mact, MAC_LOCAL_MODE)
            gpu_mac = compute_mac_alignment(gpu_values, rows, cols, mact, MAC_LOCAL_MODE)

        alignment: Dict[str, object]
        ranking_scores: Dict[str, object]
        if cpu_mac.get("status") == "available" and gpu_mac.get("status") == "available":
            field_deltas = {
                field: int_field_delta(cpu_mac, gpu_mac, field)
                for field in ("qStart", "qEnd", "tStart", "tEnd", "alignment_length")
            }
            cigar_cpu = str(cpu_mac.get("cigar", ""))
            cigar_gpu = str(gpu_mac.get("cigar", ""))
            alignment = {
                "status": "available",
                "hard_gate": False,
                "method": "local MAC derived from CPU and GPU posterior artifacts using metadata params.mact",
                "cpu": cpu_mac,
                "gpu": gpu_mac,
                "deltas": {
                    "alignment_score": numeric_delta(cpu_mac.get("alignment_score"), gpu_mac.get("alignment_score")),
                    "posteriorMax": numeric_delta(cpu_mac.get("posteriorMax"), gpu_mac.get("posteriorMax")),
                    "fields": field_deltas,
                    "range_equal": all(field_deltas[field].get("equal") is True for field in ("qStart", "qEnd", "tStart", "tEnd")),
                    "cigar": {
                        "cpu": cigar_cpu,
                        "gpu": cigar_gpu,
                        "equal": cigar_cpu == cigar_gpu,
                        "cpu_length": len(cigar_cpu),
                        "gpu_length": len(cigar_gpu),
                    },
                },
            }
            ranking_scores = {
                "status": "available",
                "source": "mac_alignment_score",
                "fallback": False,
                "cpu": cpu_mac.get("alignment_score"),
                "gpu": gpu_mac.get("alignment_score"),
            }
        else:
            alignment = {
                "status": "not_available",
                "hard_gate": False,
                "reason": "MAC alignment derivation could not be computed from one or both artifacts",
                "cpu": cpu_mac,
                "gpu": gpu_mac,
            }
            if cpu_summary.get("posteriorMax") is not None and gpu_summary.get("posteriorMax") is not None:
                ranking_scores = {
                    "status": "available",
                    "source": "posteriorMax",
                    "fallback": True,
                    "fallback_reason": "MAC alignment score is unavailable for this case",
                    "cpu": cpu_summary.get("posteriorMax"),
                    "gpu": gpu_summary.get("posteriorMax"),
                }
            else:
                ranking_scores = {
                    "status": "not_available",
                    "reason": "neither MAC alignment score nor posteriorMax is available for both artifacts",
                }

        metadata_max_p_delta = numeric_delta(cpu_meta_max_p, gpu_meta_max_p)
        recomputed_posterior_delta = numeric_delta(cpu_summary.get("posteriorMax"), gpu_summary.get("posteriorMax"))
        return {
            **base,
            "status": "pass",
            "cpu_artifact": str(cpu_path),
            "gpu_artifact": str(gpu_path),
            "posterior_compare": compare_metrics_subset(compare_report or {}),
            "posterior_summary": {
                "hard_gate": False,
                "cpu": {**cpu_summary, "metadata_maxP": cpu_meta_max_p},
                "gpu": {**gpu_summary, "metadata_maxP": gpu_meta_max_p},
                "deltas": {
                    "metadata_maxP": metadata_max_p_delta,
                    "recomputed_posteriorMax": recomputed_posterior_delta,
                    "argmax_cell": compare_argmax(cpu_summary, gpu_summary),
                },
            },
            "derived_mac_alignment": alignment,
            "ranking_scores": ranking_scores,
        }
    except Exception as exc:  # noqa: BLE001 - persist validation failures in JSON.
        return {
            **base,
            "status": "fail",
            "cpu_artifact": str(cpu_path),
            "gpu_artifact": str(gpu_path),
            "error": str(exc),
        }


def build_quality_loss_case(out_dir: Path, record: Dict[str, object], variant: str) -> Dict[str, object]:
    cid = str(record["id"])
    shape = shape_tuple(record)
    base = {
        "case_id": cid,
        "dataset": record.get("dataset"),
        "pattern": record.get("pattern"),
        "seed": record.get("seed"),
        "shape": list(shape) if shape else None,
        "reference_variant": "full",
        "variant": variant,
        "hard_gate": False,
    }
    if shape is None:
        return {**base, "status": "fail", "error": "manifest record is missing a valid shape"}

    rows, cols = shape
    reference_path = expected_cpu_artifact(out_dir, cid)
    variant_path = expected_gpu_artifact(out_dir, cid, variant)
    variant_cpu_path = expected_cpu_artifact(out_dir, cid, variant)
    if not reference_path.exists() or not variant_path.exists():
        missing = []
        if not reference_path.exists():
            missing.append("full dense reference CPU artifact")
        if not variant_path.exists():
            missing.append(f"{variant} GPU artifact")
        return {
            **base,
            "status": "not_available",
            "reason": "missing " + " and ".join(missing),
            "reference_artifact": str(reference_path) if reference_path.exists() else None,
            "variant_artifact": str(variant_path) if variant_path.exists() else None,
            "variant_cpu_artifact": str(variant_cpu_path) if variant_cpu_path.exists() else None,
        }

    try:
        reference_values = compare_cpu_gpu.read_float32(reference_path)
        variant_values = compare_cpu_gpu.read_float32(variant_path)
        if len(reference_values) != rows * cols or len(variant_values) != rows * cols:
            raise ValueError(f"artifact shape mismatch for {cid}")
        reference_meta = read_metadata_for_artifact(reference_path)
        variant_meta = read_metadata_for_artifact(variant_path)
        reference_summary = matrix_summary(reference_values, rows, cols)
        variant_summary = matrix_summary(variant_values, rows, cols)
        posterior_delta = posterior_delta_metrics(reference_values, variant_values, rows, cols)

        reference_mact = metadata_mact(reference_meta)
        variant_mact = metadata_mact(variant_meta)
        mact = reference_mact if reference_mact is not None else variant_mact
        if mact is None:
            reference_mac = {"status": "not_available", "reason": "metadata params.mact is unavailable"}
            variant_mac = {"status": "not_available", "reason": "metadata params.mact is unavailable"}
        else:
            reference_mac = compute_mac_alignment(reference_values, rows, cols, mact, MAC_LOCAL_MODE)
            variant_mac = compute_mac_alignment(variant_values, rows, cols, mact, MAC_LOCAL_MODE)

        if reference_mac.get("status") == "available" and variant_mac.get("status") == "available":
            field_deltas = {
                field: reference_variant_int_field_delta(reference_mac, variant_mac, field)
                for field in ("qStart", "qEnd", "tStart", "tEnd", "alignment_length")
            }
            reference_cigar = str(reference_mac.get("cigar", ""))
            variant_cigar = str(variant_mac.get("cigar", ""))
            alignment = {
                "status": "available",
                "hard_gate": False,
                "method": f"local MAC derived from full dense reference and {variant} posterior artifacts using metadata params.mact",
                "reference": reference_mac,
                "variant": variant_mac,
                "deltas": {
                    "alignment_score": reference_variant_numeric_delta(reference_mac.get("alignment_score"), variant_mac.get("alignment_score")),
                    "posteriorMax": reference_variant_numeric_delta(reference_mac.get("posteriorMax"), variant_mac.get("posteriorMax")),
                    "fields": field_deltas,
                    "range_equal": all(field_deltas[field].get("equal") is True for field in ("qStart", "qEnd", "tStart", "tEnd")),
                    "cigar": {
                        "reference": reference_cigar,
                        "variant": variant_cigar,
                        "equal": reference_cigar == variant_cigar,
                        "reference_length": len(reference_cigar),
                        "variant_length": len(variant_cigar),
                    },
                },
            }
            ranking_scores = {
                "status": "available",
                "source": "mac_alignment_score",
                "fallback": False,
                "reference": reference_mac.get("alignment_score"),
                "variant": variant_mac.get("alignment_score"),
            }
        else:
            alignment = {
                "status": "not_available",
                "hard_gate": False,
                "reason": "MAC alignment derivation could not be computed from one or both artifacts",
                "reference": reference_mac,
                "variant": variant_mac,
            }
            if reference_summary.get("posteriorMax") is not None and variant_summary.get("posteriorMax") is not None:
                ranking_scores = {
                    "status": "available",
                    "source": "posteriorMax",
                    "fallback": True,
                    "fallback_reason": "MAC alignment score is unavailable for this case",
                    "reference": reference_summary.get("posteriorMax"),
                    "variant": variant_summary.get("posteriorMax"),
                }
            else:
                ranking_scores = {
                    "status": "not_available",
                    "reason": "neither MAC alignment score nor posteriorMax is available for both artifacts",
                }

        status = "pass" if posterior_delta.get("status") == "pass" else "fail"
        return {
            **base,
            "status": status,
            "reference_artifact": str(reference_path),
            "variant_artifact": str(variant_path),
            "variant_cpu_artifact": str(variant_cpu_path) if variant_cpu_path.exists() else None,
            "posterior_delta": posterior_delta,
            "posterior_summary": {
                "hard_gate": False,
                "reference": {**reference_summary, "metadata_maxP": metadata_max_p(reference_meta)},
                "variant": {**variant_summary, "metadata_maxP": metadata_max_p(variant_meta)},
                "deltas": {
                    "metadata_maxP": reference_variant_numeric_delta(metadata_max_p(reference_meta), metadata_max_p(variant_meta)),
                    "recomputed_posteriorMax": reference_variant_numeric_delta(reference_summary.get("posteriorMax"), variant_summary.get("posteriorMax")),
                    "argmax_cell": compare_argmax(reference_summary, variant_summary),
                },
            },
            "derived_mac_alignment": alignment,
            "ranking_scores": ranking_scores,
            "variant_metadata": {
                "variant_parameters": variant_meta.get("variant_parameters"),
                "quality_loss_reference": variant_meta.get("quality_loss_reference"),
            },
        }
    except Exception as exc:  # noqa: BLE001 - persist validation failures in JSON.
        return {
            **base,
            "status": "fail",
            "reference_artifact": str(reference_path),
            "variant_artifact": str(variant_path),
            "error": str(exc),
        }


def status_counts(cases: Iterable[Dict[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for case in cases:
        status = str(case.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def finite_values(values: Iterable[object]) -> List[float]:
    out: List[float] = []
    for value in values:
        num = finite_numeric(value)
        if num is not None:
            out.append(num)
    return out


def aggregate_case_metrics(cases: Sequence[Dict[str, object]]) -> Dict[str, object]:
    compare_reports = [case.get("posterior_compare") for case in cases if isinstance(case.get("posterior_compare"), dict)]
    posterior_status: Dict[str, int] = {}
    for report in compare_reports:
        assert isinstance(report, dict)
        status = str(report.get("status", "unknown"))
        posterior_status[status] = posterior_status.get(status, 0) + 1

    def sum_int(field: str) -> int:
        total = 0
        for report in compare_reports:
            assert isinstance(report, dict)
            value = report.get(field)
            if isinstance(value, int):
                total += value
        return total

    metadata_max_p_diffs = finite_values(
        case.get("posterior_summary", {}).get("deltas", {}).get("metadata_maxP", {}).get("abs_diff")
        for case in cases
        if isinstance(case.get("posterior_summary"), dict)
    )
    posterior_max_diffs = finite_values(
        case.get("posterior_summary", {}).get("deltas", {}).get("recomputed_posteriorMax", {}).get("abs_diff")
        for case in cases
        if isinstance(case.get("posterior_summary"), dict)
    )
    argmax_available = 0
    argmax_equal = 0
    for case in cases:
        posterior_summary = case.get("posterior_summary")
        if not isinstance(posterior_summary, dict):
            continue
        argmax = posterior_summary.get("deltas", {}).get("argmax_cell", {})
        if isinstance(argmax, dict) and argmax.get("status") == "available":
            argmax_available += 1
            argmax_equal += int(argmax.get("equal") is True)

    alignment_available = 0
    range_equal = 0
    cigar_equal = 0
    score_abs_diffs: List[float] = []
    aln_len_abs_diffs: List[float] = []
    for case in cases:
        alignment = case.get("derived_mac_alignment")
        if not isinstance(alignment, dict) or alignment.get("status") != "available":
            continue
        alignment_available += 1
        deltas = alignment.get("deltas", {})
        if isinstance(deltas, dict):
            range_equal += int(deltas.get("range_equal") is True)
            cigar = deltas.get("cigar")
            if isinstance(cigar, dict):
                cigar_equal += int(cigar.get("equal") is True)
            score_delta = deltas.get("alignment_score")
            if isinstance(score_delta, dict):
                score_abs = finite_numeric(score_delta.get("abs_diff"))
                if score_abs is not None:
                    score_abs_diffs.append(score_abs)
            fields = deltas.get("fields")
            if isinstance(fields, dict):
                aln_len = fields.get("alignment_length")
                if isinstance(aln_len, dict):
                    delta = numeric(aln_len.get("delta"))
                    if delta is not None:
                        aln_len_abs_diffs.append(abs(delta))

    return {
        "case_status_counts": status_counts(cases),
        "posterior_compare": {
            "hard_gate": True,
            "status_counts": posterior_status,
            "cases": len(compare_reports),
            "max_abs_diff_max": max(finite_values(report.get("max_abs_diff") for report in compare_reports), default=None),
            "max_rel_diff_max": max(finite_values(report.get("max_rel_diff") for report in compare_reports), default=None),
            "mean_abs_diff_max": max(finite_values(report.get("mean_abs_diff") for report in compare_reports), default=None),
            "rms_diff_max": max(finite_values(report.get("rms_diff") for report in compare_reports), default=None),
            "cells_above_tolerance_total": sum_int("cells_above_tolerance"),
            "num_nan_total": sum_int("num_nan"),
            "num_inf_total": sum_int("num_inf"),
            "cpu_nan_total": sum_int("cpu_nan"),
            "gpu_nan_total": sum_int("gpu_nan"),
            "cpu_inf_total": sum_int("cpu_inf"),
            "gpu_inf_total": sum_int("gpu_inf"),
        },
        "posterior_summary_deltas": {
            "hard_gate": False,
            "metadata_maxP_abs_diff_max": max(metadata_max_p_diffs, default=None),
            "recomputed_posteriorMax_abs_diff_max": max(posterior_max_diffs, default=None),
            "argmax_available": argmax_available,
            "argmax_equal": argmax_equal,
            "argmax_different": argmax_available - argmax_equal,
        },
        "derived_mac_alignment_deltas": {
            "hard_gate": False,
            "available": alignment_available,
            "alignment_score_abs_diff_max": max(score_abs_diffs, default=None),
            "alignment_length_abs_diff_max": max(aln_len_abs_diffs, default=None),
            "range_equal": range_equal,
            "range_different": alignment_available - range_equal,
            "cigar_equal": cigar_equal,
            "cigar_different": alignment_available - cigar_equal,
        },
    }


def sorted_score_ids(scores: Dict[str, float]) -> List[str]:
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def average_ranks_desc(scores: Dict[str, float]) -> Dict[str, float]:
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ranks: Dict[str, float] = {}
    idx = 0
    while idx < len(ordered):
        score = ordered[idx][1]
        end = idx + 1
        while end < len(ordered) and ordered[end][1] == score:
            end += 1
        # Ranks are 1-based. Ties receive their average rank.
        avg_rank = (float(idx + 1) + float(end)) / 2.0
        for pos in range(idx, end):
            ranks[ordered[pos][0]] = avg_rank
        idx = end
    return ranks


def spearman_rank_correlation(cpu_scores: Dict[str, float], gpu_scores: Dict[str, float]) -> Dict[str, object]:
    common = sorted(set(cpu_scores) & set(gpu_scores))
    n = len(common)
    if n < 2:
        return {"status": "not_available", "reason": "at least two common cases are required", "n": n}
    cpu_ranks = average_ranks_desc({cid: cpu_scores[cid] for cid in common})
    gpu_ranks = average_ranks_desc({cid: gpu_scores[cid] for cid in common})
    cpu_values = [cpu_ranks[cid] for cid in common]
    gpu_values = [gpu_ranks[cid] for cid in common]
    cpu_mean = sum(cpu_values) / n
    gpu_mean = sum(gpu_values) / n
    cov = sum((c - cpu_mean) * (g - gpu_mean) for c, g in zip(cpu_values, gpu_values))
    cpu_var = sum((c - cpu_mean) ** 2 for c in cpu_values)
    gpu_var = sum((g - gpu_mean) ** 2 for g in gpu_values)
    if cpu_var == 0.0 or gpu_var == 0.0:
        return {
            "status": "not_available",
            "reason": "rank correlation is undefined when all compared scores tie",
            "n": n,
        }
    return {
        "status": "available",
        "rho": cov / math.sqrt(cpu_var * gpu_var),
        "n": n,
        "tie_handling": "exact equal scores receive average ranks; deterministic top-k lists use case_id as a tie-breaker only for ordering",
    }


def rank_metrics(cases: Sequence[Dict[str, object]]) -> Dict[str, object]:
    available = []
    for case in cases:
        ranking = case.get("ranking_scores")
        if not isinstance(ranking, dict) or ranking.get("status") != "available":
            continue
        cpu_score = finite_numeric(ranking.get("cpu"))
        gpu_score = finite_numeric(ranking.get("gpu"))
        if cpu_score is not None and gpu_score is not None:
            available.append((str(case["case_id"]), str(ranking.get("source")), bool(ranking.get("fallback")), cpu_score, gpu_score))

    if not available:
        return {
            "status": "not_available",
            "reason": "no cases have both CPU and GPU ranking scores",
            "top_k_overlap": [],
            "spearman": {"status": "not_available", "reason": "no rankable cases"},
        }

    sources = {item[1] for item in available}
    score_source = "mixed"
    fallback = any(item[2] for item in available)
    if len(sources) == 1:
        score_source = next(iter(sources))

    cpu_scores = {cid: cpu_score for cid, _, _, cpu_score, _ in available}
    gpu_scores = {cid: gpu_score for cid, _, _, _, gpu_score in available}
    cpu_order = sorted_score_ids(cpu_scores)
    gpu_order = sorted_score_ids(gpu_scores)
    top_k = []
    for k in TOP_K_VALUES:
        if len(available) < k:
            top_k.append({
                "k": k,
                "status": "not_available",
                "reason": f"only {len(available)} rankable cases are available",
            })
            continue
        cpu_top = cpu_order[:k]
        gpu_top = gpu_order[:k]
        overlap = sorted(set(cpu_top) & set(gpu_top))
        top_k.append({
            "k": k,
            "status": "available",
            "cpu_top": cpu_top,
            "gpu_top": gpu_top,
            "overlap": overlap,
            "overlap_count": len(overlap),
            "overlap_fraction": float(len(overlap)) / float(k),
        })

    return {
        "status": "available",
        "candidate_count": len(available),
        "ranking_score": {
            "source": score_source,
            "fallback_used": fallback,
            "preferred_source": "mac_alignment_score",
            "fallback_source": "posteriorMax",
            "description": "Candidates are ranked by derived local MAC alignment score when available; posteriorMax is used only when MAC derivation is unavailable.",
        },
        "top_k_overlap": top_k,
        "spearman": spearman_rank_correlation(cpu_scores, gpu_scores),
    }


def rank_metrics_quality_loss(cases: Sequence[Dict[str, object]]) -> Dict[str, object]:
    available = []
    for case in cases:
        ranking = case.get("ranking_scores")
        if not isinstance(ranking, dict) or ranking.get("status") != "available":
            continue
        reference_score = finite_numeric(ranking.get("reference"))
        variant_score = finite_numeric(ranking.get("variant"))
        if reference_score is not None and variant_score is not None:
            available.append((str(case["case_id"]), str(ranking.get("source")), bool(ranking.get("fallback")), reference_score, variant_score))

    if not available:
        return {
            "status": "not_available",
            "reason": "no cases have both reference and variant ranking scores",
            "top_k_overlap": [],
            "spearman": {"status": "not_available", "reason": "no rankable cases"},
        }

    sources = {item[1] for item in available}
    score_source = "mixed"
    fallback = any(item[2] for item in available)
    if len(sources) == 1:
        score_source = next(iter(sources))

    reference_scores = {cid: reference_score for cid, _, _, reference_score, _ in available}
    variant_scores = {cid: variant_score for cid, _, _, _, variant_score in available}
    reference_order = sorted_score_ids(reference_scores)
    variant_order = sorted_score_ids(variant_scores)
    top_k = []
    for k in TOP_K_VALUES:
        if len(available) < k:
            top_k.append({
                "k": k,
                "status": "not_available",
                "reason": f"only {len(available)} rankable cases are available",
            })
            continue
        reference_top = reference_order[:k]
        variant_top = variant_order[:k]
        overlap = sorted(set(reference_top) & set(variant_top))
        top_k.append({
            "k": k,
            "status": "available",
            "reference_top": reference_top,
            "variant_top": variant_top,
            "overlap": overlap,
            "overlap_count": len(overlap),
            "overlap_fraction": float(len(overlap)) / float(k),
        })

    return {
        "status": "available",
        "candidate_count": len(available),
        "ranking_score": {
            "source": score_source,
            "fallback_used": fallback,
            "preferred_source": "mac_alignment_score",
            "fallback_source": "posteriorMax",
            "description": "Quality-loss candidates are ranked by derived local MAC alignment score when available; posteriorMax is used only when MAC derivation is unavailable.",
        },
        "top_k_overlap": top_k,
        "spearman": spearman_rank_correlation(reference_scores, variant_scores),
    }


def aggregate_quality_loss_cases(cases: Sequence[Dict[str, object]]) -> Dict[str, object]:
    posterior_reports = [case.get("posterior_delta") for case in cases if isinstance(case.get("posterior_delta"), dict)]

    def sum_int(field: str) -> int:
        total = 0
        for report in posterior_reports:
            assert isinstance(report, dict)
            value = report.get(field)
            if isinstance(value, int):
                total += value
        return total

    metadata_max_p_diffs = finite_values(
        case.get("posterior_summary", {}).get("deltas", {}).get("metadata_maxP", {}).get("abs_diff")
        for case in cases
        if isinstance(case.get("posterior_summary"), dict)
    )
    posterior_max_diffs = finite_values(
        case.get("posterior_summary", {}).get("deltas", {}).get("recomputed_posteriorMax", {}).get("abs_diff")
        for case in cases
        if isinstance(case.get("posterior_summary"), dict)
    )

    argmax_available = 0
    argmax_equal = 0
    for case in cases:
        posterior_summary = case.get("posterior_summary")
        if not isinstance(posterior_summary, dict):
            continue
        argmax = posterior_summary.get("deltas", {}).get("argmax_cell", {})
        if isinstance(argmax, dict) and argmax.get("status") == "available":
            argmax_available += 1
            argmax_equal += int(argmax.get("equal") is True)

    alignment_available = 0
    range_equal = 0
    cigar_equal = 0
    score_abs_diffs: List[float] = []
    aln_len_abs_diffs: List[float] = []
    for case in cases:
        alignment = case.get("derived_mac_alignment")
        if not isinstance(alignment, dict) or alignment.get("status") != "available":
            continue
        alignment_available += 1
        deltas = alignment.get("deltas", {})
        if not isinstance(deltas, dict):
            continue
        range_equal += int(deltas.get("range_equal") is True)
        cigar = deltas.get("cigar")
        if isinstance(cigar, dict):
            cigar_equal += int(cigar.get("equal") is True)
        score_delta = deltas.get("alignment_score")
        if isinstance(score_delta, dict):
            score_abs = finite_numeric(score_delta.get("abs_diff"))
            if score_abs is not None:
                score_abs_diffs.append(score_abs)
        fields = deltas.get("fields")
        if isinstance(fields, dict):
            aln_len = fields.get("alignment_length")
            if isinstance(aln_len, dict):
                delta = numeric(aln_len.get("delta"))
                if delta is not None:
                    aln_len_abs_diffs.append(abs(delta))

    return {
        "case_status_counts": status_counts(cases),
        "posterior_delta": {
            "hard_gate": False,
            "cases": len(posterior_reports),
            "max_abs_diff_max": max(finite_values(report.get("max_abs_diff") for report in posterior_reports), default=None),
            "max_rel_diff_max": max(finite_values(report.get("max_rel_diff") for report in posterior_reports), default=None),
            "mean_abs_diff_max": max(finite_values(report.get("mean_abs_diff") for report in posterior_reports), default=None),
            "rms_diff_max": max(finite_values(report.get("rms_diff") for report in posterior_reports), default=None),
            "num_nan_total": sum_int("num_nan"),
            "num_inf_total": sum_int("num_inf"),
            "reference_nan_total": sum_int("cpu_nan"),
            "variant_nan_total": sum_int("gpu_nan"),
            "reference_inf_total": sum_int("cpu_inf"),
            "variant_inf_total": sum_int("gpu_inf"),
        },
        "posterior_summary_deltas": {
            "hard_gate": False,
            "metadata_maxP_abs_diff_max": max(metadata_max_p_diffs, default=None),
            "recomputed_posteriorMax_abs_diff_max": max(posterior_max_diffs, default=None),
            "argmax_available": argmax_available,
            "argmax_equal": argmax_equal,
            "argmax_different": argmax_available - argmax_equal,
        },
        "derived_mac_alignment_deltas": {
            "hard_gate": False,
            "available": alignment_available,
            "alignment_score_abs_diff_max": max(score_abs_diffs, default=None),
            "alignment_length_abs_diff_max": max(aln_len_abs_diffs, default=None),
            "range_equal": range_equal,
            "range_different": alignment_available - range_equal,
            "cigar_equal": cigar_equal,
            "cigar_different": alignment_available - cigar_equal,
        },
    }


def quality_loss_section(
    out_dir: Path,
    manifest_records: Sequence[Dict[str, object]],
    variant: str,
    requested: bool,
) -> Dict[str, object]:
    title = "banding" if variant == "banded" else "mixed/half-storage"
    if not requested:
        return {
            "status": "not_available",
            "hard_gate": False,
            "requested": False,
            "reason": f"{title} quality-loss artifacts were not requested for this validation run.",
            "request": f"Run with --quality-loss-variant {variant} to generate validation-only {variant} artifacts.",
        }

    per_case = [build_quality_loss_case(out_dir, record, variant) for record in manifest_records]
    counts = status_counts(per_case)
    pass_count = counts.get("pass", 0)
    fail_count = counts.get("fail", 0)
    if fail_count:
        status = "fail"
    elif pass_count == len(per_case):
        status = "pass"
    elif pass_count:
        status = "fail"
    else:
        status = "not_available"

    section: Dict[str, object] = {
        "status": status,
        "hard_gate": False,
        "requested": True,
        "variant": variant,
        "reference_variant": "full",
        "reference_artifact_role": "expected/cpu",
        "variant_artifact_role": "variants/{}/gpu".format(variant),
        "case_status_counts": counts,
        "cases": len(per_case),
        "per_case_reports_dir": str(out_dir / "quality_metrics" / "quality_loss" / variant / "cases"),
        "per_case": per_case,
    }
    if status == "not_available":
        section["reason"] = f"No comparable {variant} GPU artifacts were available against the full dense CPU reference."
        section["required_follow_up"] = "Confirm the validation binary supports this variant and rerun without --skip-gpu on a CUDA build."
    else:
        section["aggregate"] = aggregate_quality_loss_cases(per_case)
        section["dataset_rank_impact"] = rank_metrics_quality_loss(per_case)
        section["interpretation"] = "Measured as validation-only deltas against the full dense CPU reference; these metrics are informational and are not a production/default hard gate."
    return section


def quality_loss_sections(
    out_dir: Path,
    manifest_records: Sequence[Dict[str, object]],
    quality_loss_variants: Optional[Sequence[str]],
) -> Dict[str, object]:
    requested = set(quality_loss_variants or [])
    return {
        "banding_quality_loss": quality_loss_section(out_dir, manifest_records, "banded", "banded" in requested),
        "mixed_precision_quality_loss": quality_loss_section(out_dir, manifest_records, "mixed", "mixed" in requested),
    }


def build_quality_summary(
    out_dir: Path,
    manifest_records: Sequence[Dict[str, object]],
    artifact_compare: Dict[str, object],
    dataset: str,
    quality_loss_variants: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    report_map = reports_by_case(artifact_compare)
    per_case = [build_case_metrics(out_dir, record, report_map.get(str(record["id"]))) for record in manifest_records]
    compare_status = str(artifact_compare.get("status", "unknown"))
    failed_cases = sum(1 for case in per_case if case.get("status") == "fail")
    if failed_cases:
        status = "fail"
    elif compare_status == "pass":
        status = "pass"
    else:
        status = compare_status

    hard_gate_metrics = [
        "posterior_compare.status",
        "posterior_compare.cells_above_tolerance",
        "posterior_compare.num_nan",
        "posterior_compare.num_inf",
    ]
    informational_metrics = [
        "posterior_summary.metadata_maxP_delta",
        "posterior_summary.recomputed_posteriorMax_delta",
        "posterior_summary.argmax_cell_delta",
        "derived_mac_alignment.alignment_score_delta",
        "derived_mac_alignment.qStart/qEnd/tStart/tEnd/alignment_length_delta",
        "derived_mac_alignment.cigar_equal",
        "dataset_rank_metrics.top_k_overlap",
        "dataset_rank_metrics.spearman",
        "banding_quality_loss.status",
        "mixed_precision_quality_loss.status",
    ]

    quality_loss = quality_loss_sections(out_dir, manifest_records, quality_loss_variants)
    if any(section.get("status") == "fail" for section in quality_loss.values() if isinstance(section, dict)):
        status = "fail"

    summary = {
        "phase": "V10.3b",
        "status": status,
        "dataset": dataset,
        "out_dir": str(out_dir),
        "artifact_compare_status": compare_status,
        "cases": len(per_case),
        "hard_pass_fail_metrics": hard_gate_metrics,
        "informational_metrics": informational_metrics,
        "schema": {
            "posterior_compare": "Existing CPU-vs-GPU artifact tolerance metrics copied per case and aggregated.",
            "posterior_summary": "Cheap recomputation from raw posterior artifacts plus metadata maxP deltas.",
            "derived_mac_alignment": "Validation-side local MAC alignment derived independently for CPU and GPU posterior artifacts.",
            "dataset_rank_metrics": "Top-k overlap and Spearman rank correlation over selected validation cases.",
        },
        "aggregate": aggregate_case_metrics(per_case),
        "dataset_rank_metrics": rank_metrics(per_case),
        **quality_loss,
        "per_case_reports_dir": str(out_dir / "quality_metrics" / "cases"),
        "per_case": per_case,
    }
    return summary


def write_quality_summary(
    out_dir: Path,
    manifest_records: Sequence[Dict[str, object]],
    artifact_compare: Dict[str, object],
    dataset: str,
    quality_loss_variants: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    summary = build_quality_summary(out_dir, manifest_records, artifact_compare, dataset, quality_loss_variants)
    case_dir = out_dir / "quality_metrics" / "cases"
    for case in summary["per_case"]:
        if isinstance(case, dict):
            write_json(case_dir / f"{case['case_id']}.json", case)
    for section_name in ("banding_quality_loss", "mixed_precision_quality_loss"):
        section = summary.get(section_name)
        if not isinstance(section, dict):
            continue
        variant = section.get("variant")
        per_case = section.get("per_case")
        if not isinstance(variant, str) or not isinstance(per_case, list):
            continue
        variant_case_dir = out_dir / "quality_metrics" / "quality_loss" / variant / "cases"
        for case in per_case:
            if isinstance(case, dict) and "case_id" in case:
                write_json(variant_case_dir / f"{case['case_id']}.json", case)
    write_json(out_dir / "quality_metrics_summary.json", summary)
    return summary


def self_test() -> Dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="fwbw-v103-quality-") as tmp:
        out_dir = Path(tmp)
        records = []
        for cid, cpu_values, gpu_values in (
            ("case_a", [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.400001]),
            ("case_b", [0.4, 0.3, 0.2, 0.1], [0.400001, 0.3, 0.2, 0.1]),
        ):
            records.append({"id": cid, "dataset": "SELF-TEST", "pattern": "toy", "seed": 1, "shape": [2, 2]})
            cpu_path = expected_cpu_artifact(out_dir, cid)
            gpu_path = expected_gpu_artifact(out_dir, cid)
            cpu_path.parent.mkdir(parents=True, exist_ok=True)
            gpu_path.parent.mkdir(parents=True, exist_ok=True)
            compare_cpu_gpu.write_float32(cpu_path, cpu_values)
            compare_cpu_gpu.write_float32(gpu_path, gpu_values)
            cpu_meta = {
                "id": cid,
                "shape": {"rows": 2, "cols": 2},
                "maxP": max(cpu_values),
                "params": {"mact": 0.0},
            }
            gpu_meta = {
                "id": cid,
                "shape": {"rows": 2, "cols": 2},
                "maxP": max(gpu_values),
                "params": {"mact": 0.0},
            }
            write_json(cpu_path.parent / "metadata.json", cpu_meta)
            write_json(gpu_path.parent / "metadata.json", gpu_meta)
            for variant, delta in (("banded", 0.0002), ("mixed", -0.0001)):
                variant_values = [max(0.0, value + delta) for value in cpu_values]
                variant_path = expected_gpu_artifact(out_dir, cid, variant)
                variant_path.parent.mkdir(parents=True, exist_ok=True)
                compare_cpu_gpu.write_float32(variant_path, variant_values)
                variant_meta = {
                    "id": cid,
                    "shape": {"rows": 2, "cols": 2},
                    "maxP": max(variant_values),
                    "params": {"mact": 0.0},
                    "variant": variant,
                    "variant_parameters": {"self_test": True},
                    "quality_loss_reference": {"artifact_variant": "full", "artifact_role": "expected/cpu"},
                }
                write_json(variant_path.parent / "metadata.json", variant_meta)

        reports = [
            compare_cpu_gpu.compare_artifacts(
                expected_cpu_artifact(out_dir, str(record["id"])),
                expected_gpu_artifact(out_dir, str(record["id"])),
                shape_tuple(record),
                metadata_for_artifact(expected_cpu_artifact(out_dir, str(record["id"]))),
                metadata_for_artifact(expected_gpu_artifact(out_dir, str(record["id"]))),
                compare_cpu_gpu.DEFAULT_ABS_TOL,
                compare_cpu_gpu.DEFAULT_REL_TOL,
            )
            for record in records
        ]
        artifact_compare = {"status": "pass", "compared": len(reports), "reports": reports}
        summary = write_quality_summary(out_dir, records, artifact_compare, "SELF-TEST", ("banded", "mixed"))
        if summary["status"] != "pass":
            raise AssertionError(f"quality self-test status {summary['status']}")
        if summary["dataset_rank_metrics"]["status"] != "available":
            raise AssertionError("rank metrics unavailable in quality self-test")
        if summary["banding_quality_loss"]["status"] != "pass":
            raise AssertionError("banding quality section missing pass status")
        if summary["mixed_precision_quality_loss"]["status"] != "pass":
            raise AssertionError("mixed quality section missing pass status")
        summary["self_test"] = True
        return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="validation output directory")
    parser.add_argument("--manifest", type=Path, help="JSONL manifest for selected artifact cases")
    parser.add_argument("--artifact-compare-summary", type=Path, help="artifact_compare_summary.json path")
    parser.add_argument("--dataset", default="SYNTH-SMOKE")
    parser.add_argument("--json-output", type=Path, help="optional path for quality_metrics_summary.json")
    parser.add_argument("--quality-loss-variants", default="", help="comma-separated requested variants to summarize: banded,mixed")
    parser.add_argument("--self-test", action="store_true", help="run CUDA-free quality metric smoke test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        summary = self_test()
        print(
            "quality self-test status={status} cases={cases} rank={rank_status}".format(
                status=summary["status"],
                cases=summary["cases"],
                rank_status=summary["dataset_rank_metrics"]["status"],
            )
        )
        return 0
    if args.out is None or args.manifest is None or args.artifact_compare_summary is None:
        raise SystemExit("--out, --manifest, and --artifact-compare-summary are required unless --self-test is used")
    records = load_manifest(args.manifest)
    artifact_compare = json.loads(args.artifact_compare_summary.read_text(encoding="utf-8"))
    quality_loss_variants = [item.strip() for item in args.quality_loss_variants.split(",") if item.strip()]
    summary = write_quality_summary(args.out, records, artifact_compare, args.dataset, quality_loss_variants)
    output = args.json_output or (args.out / "quality_metrics_summary.json")
    if output != args.out / "quality_metrics_summary.json":
        write_json(output, summary)
    print(
        "quality status={status} dataset={dataset} cases={cases} rank={rank_status} summary={summary}".format(
            status=summary["status"],
            dataset=summary["dataset"],
            cases=summary["cases"],
            rank_status=summary["dataset_rank_metrics"]["status"],
            summary=output,
        )
    )
    return 0 if summary["status"] not in ("fail", "fail_quality_metrics") else 1


if __name__ == "__main__":
    raise SystemExit(main())
