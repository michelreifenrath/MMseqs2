#!/usr/bin/env python3
"""Run the V10.3b validation harness without changing production behavior."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import compare_cpu_gpu  # noqa: E402
import generate_synthetic_matrices  # noqa: E402
import quality_metrics  # noqa: E402


DEFAULT_REGRESSION_ARTIFACT_LIMIT = 30
QUALITY_LOSS_VARIANTS = ("banded", "mixed")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_manifest(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def binary_status(binary: Optional[Path]) -> Dict[str, object]:
    if binary is None:
        return {"status": "not_provided"}
    if not binary.exists():
        return {"status": "missing", "path": str(binary)}
    if not binary.is_file():
        return {"status": "not_file", "path": str(binary)}
    if not binary.stat().st_mode & 0o111:
        return {"status": "not_executable", "path": str(binary)}
    return {"status": "available", "path": str(binary)}


def nvidia_smi_status() -> Dict[str, object]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {"status": "missing_nvidia_smi"}
    proc = subprocess.run([nvidia_smi, "-L"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return {"status": "nvidia_smi_failed", "stderr": proc.stderr.strip()}
    devices = [line for line in proc.stdout.splitlines() if line.strip()]
    return {"status": "available" if devices else "no_devices", "devices": devices}


def expected_cpu_artifact(out_dir: Path, case_id: str, variant: str = "full") -> Path:
    if variant == "full":
        return out_dir / "expected" / "cpu" / case_id / "posterior.float32.bin"
    return out_dir / "variants" / variant / "cpu" / case_id / "posterior.float32.bin"


def expected_gpu_artifact(out_dir: Path, case_id: str, variant: str = "full") -> Path:
    if variant == "full":
        return out_dir / "gpu" / case_id / "posterior.float32.bin"
    return out_dir / "variants" / variant / "gpu" / case_id / "posterior.float32.bin"


def metadata_for(path: Path) -> Optional[Path]:
    candidate = path.parent / "metadata.json"
    return candidate if candidate.exists() else None


def resolve_score_matrix_path(generated_dir: Path, record: Dict[str, object]) -> Path:
    rel = record.get("relative_path")
    if isinstance(rel, str) and rel:
        return (generated_dir.parent / rel).resolve()
    cid = str(record["id"])
    return (generated_dir / cid / "score_matrix.float32.bin").resolve()


def shape_tuple(record: Dict[str, object]) -> Optional[tuple[int, int]]:
    shape = record.get("shape")
    if isinstance(shape, list) and len(shape) == 2 and all(isinstance(v, int) for v in shape):
        return int(shape[0]), int(shape[1])
    if isinstance(shape, dict):
        rows = shape.get("rows")
        cols = shape.get("cols")
        if isinstance(rows, int) and isinstance(cols, int):
            return rows, cols
    return None


def select_artifact_records(
    dataset: str,
    manifest_records: Sequence[Dict[str, object]],
    artifact_limit: Optional[int],
) -> List[Dict[str, object]]:
    if artifact_limit is not None and artifact_limit <= 0:
        return []
    if artifact_limit is None and dataset.upper() == "SYNTH-REGRESSION":
        artifact_limit = DEFAULT_REGRESSION_ARTIFACT_LIMIT
    if artifact_limit is None or artifact_limit >= len(manifest_records):
        return list(manifest_records)

    # Keep the regression subset balanced across patterns instead of taking the
    # first manifest block, which would over-represent one pattern.
    grouped: Dict[str, List[Dict[str, object]]] = {}
    pattern_order: List[str] = []
    for record in manifest_records:
        pattern = str(record.get("pattern", "unknown"))
        if pattern not in grouped:
            grouped[pattern] = []
            pattern_order.append(pattern)
        grouped[pattern].append(record)

    selected: List[Dict[str, object]] = []
    offsets = {pattern: 0 for pattern in pattern_order}
    while len(selected) < artifact_limit:
        progressed = False
        for pattern in pattern_order:
            idx = offsets[pattern]
            if idx < len(grouped[pattern]):
                selected.append(grouped[pattern][idx])
                offsets[pattern] = idx + 1
                progressed = True
                if len(selected) >= artifact_limit:
                    break
        if not progressed:
            break
    return selected


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def normalize_quality_loss_variants(args: argparse.Namespace) -> List[str]:
    requested: List[str] = []
    raw_values: List[str] = []
    if getattr(args, "quality_loss_variant", None):
        raw_values.extend(args.quality_loss_variant)
    if getattr(args, "quality_loss_variants", None):
        raw_values.extend(str(args.quality_loss_variants).split(","))
    if getattr(args, "validation_mixed_precision", False):
        raw_values.append("mixed")

    for raw in raw_values:
        value = raw.strip().lower()
        if not value:
            continue
        values = list(QUALITY_LOSS_VARIANTS) if value == "all" else [value]
        for item in values:
            if item not in QUALITY_LOSS_VARIANTS:
                raise ValueError(f"unsupported quality-loss variant {item!r}; expected banded, mixed, or all")
            if item not in requested:
                requested.append(item)
    return requested


def run_artifact_generation(
    out_dir: Path,
    generated_dir: Path,
    records: Sequence[Dict[str, object]],
    binary: Path,
    run_gpu: bool,
    params: str,
    variant: str = "full",
    band_radius: int = 4,
    band_diagonal_offset: int = 0,
    band_outside_score: float = -80.0,
) -> Dict[str, object]:
    log_dir = out_dir / "artifact_generation_logs" if variant == "full" else out_dir / "artifact_generation_logs" / variant
    log_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []
    cpu_artifacts = 0
    gpu_artifacts = 0
    failed = 0
    gpu_unavailable = False

    for record in records:
        cid = str(record["id"])
        shape = shape_tuple(record)
        if shape is None:
            results.append({"case_id": cid, "status": "fail", "error": "missing shape"})
            failed += 1
            continue
        rows, cols = shape
        score_path = resolve_score_matrix_path(generated_dir, record)
        cmd = [
            str(binary),
            "--validation-artifacts",
            "--validation-output",
            str(out_dir),
            "--validation-score-matrix",
            str(score_path),
            "--validation-case-id",
            cid,
            "--validation-dataset",
            str(record.get("dataset", "")),
            "--validation-pattern",
            str(record.get("pattern", "")),
            "--validation-seed",
            str(record.get("seed", 0)),
            "--validation-gpu",
            "1" if run_gpu else "0",
            "--validation-variant",
            variant,
            "--rows",
            str(rows),
            "--cols",
            str(cols),
            "--params",
            params,
        ]
        if variant == "banded":
            cmd.extend([
                "--validation-band-radius",
                str(band_radius),
                "--validation-band-diagonal-offset",
                str(band_diagonal_offset),
                "--validation-band-outside-score",
                str(band_outside_score),
            ])
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        case_log = log_dir / f"{cid}.log"
        case_log.write_text(
            "command: " + " ".join(cmd) + "\n"
            f"returncode: {proc.returncode}\n"
            "--- stdout ---\n" + proc.stdout +
            "--- stderr ---\n" + proc.stderr,
            encoding="utf-8",
        )

        cpu_exists = expected_cpu_artifact(out_dir, cid, variant).exists()
        gpu_exists = expected_gpu_artifact(out_dir, cid, variant).exists()
        cpu_artifacts += int(cpu_exists)
        gpu_artifacts += int(gpu_exists)

        status = "pass" if proc.returncode == 0 else "fail"
        if proc.returncode == 3 and run_gpu:
            status = "blocked_missing_gpu"
            gpu_unavailable = True
        elif proc.returncode != 0:
            failed += 1
        results.append(
            {
                "case_id": cid,
                "variant": variant,
                "status": status,
                "returncode": proc.returncode,
                "log": str(case_log),
                "cpu_artifact": str(expected_cpu_artifact(out_dir, cid, variant)) if cpu_exists else None,
                "gpu_artifact": str(expected_gpu_artifact(out_dir, cid, variant)) if gpu_exists else None,
            }
        )
        if gpu_unavailable:
            break

    if failed:
        status = "fail"
    elif gpu_unavailable:
        status = "blocked_missing_gpu"
    else:
        status = "pass"
    return {
        "status": status,
        "variant": variant,
        "run_gpu": run_gpu,
        "cases_requested": len(records),
        "cases_attempted": len(results),
        "cpu_artifacts": cpu_artifacts,
        "gpu_artifacts": gpu_artifacts,
        "failed": failed,
        "logs_dir": str(log_dir),
        "results": results,
    }


def compare_available_artifacts(out_dir: Path, manifest_records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    compared: List[Dict[str, object]] = []
    missing_cpu = 0
    missing_gpu = 0
    failed_compare = 0
    compare_dir = out_dir / "comparisons"
    compare_dir.mkdir(parents=True, exist_ok=True)

    for record in manifest_records:
        cid = str(record["id"])
        cpu_path = expected_cpu_artifact(out_dir, cid)
        gpu_path = expected_gpu_artifact(out_dir, cid)
        if not cpu_path.exists():
            missing_cpu += 1
            continue
        if not gpu_path.exists():
            missing_gpu += 1
            continue
        try:
            report = compare_cpu_gpu.compare_artifacts(
                cpu_path,
                gpu_path,
                shape_tuple(record),
                metadata_for(cpu_path),
                metadata_for(gpu_path),
                compare_cpu_gpu.DEFAULT_ABS_TOL,
                compare_cpu_gpu.DEFAULT_REL_TOL,
            )
        except Exception as exc:  # noqa: BLE001 - report validation failures in JSON.
            failed_compare += 1
            report = {
                "cpu_artifact": str(cpu_path),
                "gpu_artifact": str(gpu_path),
                "metrics": {"status": "fail"},
                "error": str(exc),
            }
        write_json(compare_dir / f"{cid}.json", report)
        compared.append(report)

    if compared:
        failed = failed_compare + sum(1 for item in compared if item["metrics"]["status"] != "pass")
        if failed:
            status = "fail"
        elif missing_cpu or missing_gpu:
            status = "fail_missing_artifacts"
        else:
            status = "pass"
        summary = {
            "status": status,
            "compared": len(compared),
            "failed": failed,
            "missing_cpu_artifacts": missing_cpu,
            "missing_gpu_artifacts": missing_gpu,
            "reports_dir": str(compare_dir),
            "reports": compared,
        }
        write_json(out_dir / "artifact_compare_summary.json", summary)
        return summary

    if missing_cpu:
        summary = {
            "status": "blocked_missing_cpu_artifact",
            "compared": 0,
            "missing_cpu_artifacts": missing_cpu,
            "missing_gpu_artifacts": missing_gpu,
        }
        write_json(out_dir / "artifact_compare_summary.json", summary)
        return summary

    summary = {
        "status": "blocked_missing_gpu_artifact" if missing_gpu else "skipped_no_artifacts",
        "compared": 0,
        "missing_cpu_artifacts": missing_cpu,
        "missing_gpu_artifacts": missing_gpu,
    }
    write_json(out_dir / "artifact_compare_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    default_out = REPO_ROOT / "validation" / "benchmarks" / "results" / ("v10_3_" + timestamp())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SYNTH-SMOKE", choices=("SYNTH-SMOKE", "SYNTH-REGRESSION"))
    parser.add_argument("--out", type=Path, default=default_out, help="validation run output directory")
    parser.add_argument("--binary", type=Path, help="optional fwbw_gpu_baseline_test path")
    parser.add_argument("--require-gpu", action="store_true", help="fail if GPU execution was requested but no GPU is present")
    parser.add_argument("--skip-gpu", action="store_true", help="do not inspect or run GPU paths")
    parser.add_argument("--manifest", type=Path, help="manifest path to write for generated synthetic cases")
    parser.add_argument("--params", default="A", choices=("A", "B", "C"), help="FwBw parameter set for artifact generation")
    parser.add_argument(
        "--artifact-limit",
        type=int,
        default=None,
        help=f"limit cases used for artifact generation/comparison; SYNTH-REGRESSION defaults to {DEFAULT_REGRESSION_ARTIFACT_LIMIT}",
    )
    parser.add_argument(
        "--quality-loss-variant",
        action="append",
        choices=("banded", "mixed", "all"),
        help="explicitly generate one validation-only quality-loss variant; may be repeated",
    )
    parser.add_argument(
        "--quality-loss-variants",
        default="",
        help="comma-separated validation-only quality-loss variants to generate: banded,mixed,all",
    )
    parser.add_argument("--validation-band-radius", type=int, default=4, help="single diagonal band radius for banded quality-loss artifacts")
    parser.add_argument("--validation-band-diagonal-offset", type=int, default=0, help="single diagonal band offset for banded quality-loss artifacts")
    parser.add_argument("--validation-band-outside-score", type=float, default=-80.0, help="raw outside-band score sentinel recorded for banded artifacts")
    parser.add_argument("--validation-mixed-precision", action="store_true", help="shorthand for --quality-loss-variant mixed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.require_gpu and args.skip_gpu:
        print("--require-gpu conflicts with --skip-gpu", file=sys.stderr)
        return 2
    if args.artifact_limit is not None and args.artifact_limit <= 0:
        print("--artifact-limit must be positive when provided", file=sys.stderr)
        return 2
    if args.validation_band_radius < 0:
        print("--validation-band-radius must be non-negative", file=sys.stderr)
        return 2
    try:
        quality_loss_variants = normalize_quality_loss_variants(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    out_dir = args.out.resolve()
    generated_dir = out_dir / "processed" / "synthetic"
    manifest_path = (args.manifest or (out_dir / "manifests" / f"{args.dataset.lower()}.jsonl")).resolve()
    summary_path = out_dir / "validation_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    generator_result = generate_synthetic_matrices.generate(args.dataset, generated_dir, manifest_path)
    manifest_records = load_manifest(manifest_path)
    artifact_records = select_artifact_records(args.dataset, manifest_records, args.artifact_limit)
    compare_self_test = compare_cpu_gpu.self_test()
    quality_self_test = quality_metrics.self_test()

    bin_status = binary_status(args.binary)
    gpu_probe = {"status": "skipped_by_request"} if args.skip_gpu else nvidia_smi_status()
    if args.require_gpu and gpu_probe.get("status") != "available":
        artifact_compare = {
            "status": "blocked_missing_gpu",
            "compared": 0,
            "missing_cpu_artifacts": len(artifact_records),
            "missing_gpu_artifacts": len(artifact_records),
        }
        write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
        quality_summary = quality_metrics.write_quality_summary(
            out_dir,
            artifact_records,
            artifact_compare,
            args.dataset,
            quality_loss_variants=quality_loss_variants,
        )
        summary = {
            "phase": "V10.3b",
            "status": "blocked_missing_gpu",
            "dataset": args.dataset,
            "out_dir": str(out_dir),
            "generator": {"status": "pass", **generator_result},
            "compare_self_test": compare_self_test,
            "quality_self_test": {
                "status": quality_self_test["status"],
                "cases": quality_self_test["cases"],
                "self_test": True,
            },
            "binary": bin_status,
            "gpu_probe": gpu_probe,
            "artifact_compare": artifact_compare,
            "quality_loss_variants_requested": quality_loss_variants,
            "quality_metrics": {
                "status": quality_summary.get("status"),
                "summary": str(out_dir / "quality_metrics_summary.json"),
                "per_case_reports_dir": quality_summary.get("per_case_reports_dir"),
                "dataset_rank_metrics": quality_summary.get("dataset_rank_metrics"),
                "banding_quality_loss": quality_summary.get("banding_quality_loss"),
                "mixed_precision_quality_loss": quality_summary.get("mixed_precision_quality_loss"),
            },
            "error": "--require-gpu was requested but no usable GPU was detected",
        }
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"validation status=blocked_missing_gpu summary={summary_path}")
        return 3

    artifact_generation: Dict[str, object]
    artifact_compare: Dict[str, object]
    cpu_reference: Dict[str, object]
    variant_generation: Dict[str, object] = {}
    if bin_status["status"] != "available":
        artifact_generation = {
            "status": "skipped_missing_binary" if args.skip_gpu else "blocked_missing_binary",
            "cases_requested": len(artifact_records),
            "note": "Pass --binary /path/to/fwbw_gpu_baseline_test to generate stable V10.2 artifacts.",
        }
        cpu_reference = {"status": artifact_generation["status"]}
        gpu_status = {"status": "skipped_by_request" if args.skip_gpu else "blocked_missing_binary", "gpu_probe": gpu_probe}
        artifact_compare = {
            "status": "skipped_missing_binary" if args.skip_gpu else "blocked_missing_binary",
            "compared": 0,
            "missing_cpu_artifacts": len(artifact_records),
            "missing_gpu_artifacts": 0 if args.skip_gpu else len(artifact_records),
        }
        write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
    else:
        gpu_available = gpu_probe.get("status") == "available"
        run_gpu_artifacts = (not args.skip_gpu) and gpu_available
        artifact_generation = run_artifact_generation(
            out_dir,
            generated_dir,
            artifact_records,
            Path(str(bin_status["path"])),
            run_gpu_artifacts,
            args.params,
        )
        cpu_reference = {
            "status": "pass" if artifact_generation.get("cpu_artifacts", 0) == len(artifact_records) else "incomplete",
            "artifacts": artifact_generation.get("cpu_artifacts", 0),
        }
        if args.skip_gpu:
            gpu_status = {
                "status": "skipped_by_request",
                "note": "GPU execution was skipped by --skip-gpu.",
            }
            artifact_compare = {
                "status": "skipped_gpu_by_request",
                "compared": 0,
                "cpu_artifacts": artifact_generation.get("cpu_artifacts", 0),
                "gpu_artifacts": 0,
            }
            write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
        elif not gpu_available:
            gpu_status = {
                "status": "blocked_missing_gpu",
                "gpu_probe": gpu_probe,
            }
            artifact_compare = {
                "status": "blocked_missing_gpu",
                "compared": 0,
                "cpu_artifacts": artifact_generation.get("cpu_artifacts", 0),
                "gpu_artifacts": 0,
            }
            write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
        elif artifact_generation["status"] == "blocked_missing_gpu":
            gpu_status = {
                "status": "blocked_missing_gpu",
                "gpu_probe": gpu_probe,
                "note": "The supplied binary did not produce GPU artifacts.",
            }
            artifact_compare = {
                "status": "blocked_missing_gpu",
                "compared": 0,
                "cpu_artifacts": artifact_generation.get("cpu_artifacts", 0),
                "gpu_artifacts": artifact_generation.get("gpu_artifacts", 0),
            }
            write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
        elif artifact_generation["status"] != "pass":
            gpu_status = {"status": "not_evaluated", "gpu_probe": gpu_probe}
            artifact_compare = {
                "status": "skipped_artifact_generation_failed",
                "compared": 0,
            }
            write_json(out_dir / "artifact_compare_summary.json", artifact_compare)
        else:
            gpu_status = {
                "status": "pass",
                "gpu_probe": gpu_probe,
                "artifacts": artifact_generation.get("gpu_artifacts", 0),
            }
            artifact_compare = compare_available_artifacts(out_dir, artifact_records)

    if quality_loss_variants:
        if bin_status["status"] != "available":
            for variant in quality_loss_variants:
                variant_generation[variant] = {
                    "status": "skipped_missing_binary" if args.skip_gpu else "blocked_missing_binary",
                    "variant": variant,
                    "cases_requested": len(artifact_records),
                }
        elif artifact_generation.get("status") != "pass":
            for variant in quality_loss_variants:
                variant_generation[variant] = {
                    "status": "skipped_full_artifact_generation_not_pass",
                    "variant": variant,
                    "full_artifact_generation_status": artifact_generation.get("status"),
                    "cases_requested": len(artifact_records),
                }
        else:
            for variant in quality_loss_variants:
                variant_generation[variant] = run_artifact_generation(
                    out_dir,
                    generated_dir,
                    artifact_records,
                    Path(str(bin_status["path"])),
                    (not args.skip_gpu) and gpu_probe.get("status") == "available",
                    args.params,
                    variant=variant,
                    band_radius=args.validation_band_radius,
                    band_diagonal_offset=args.validation_band_diagonal_offset,
                    band_outside_score=args.validation_band_outside_score,
                )

    try:
        quality_summary = quality_metrics.write_quality_summary(
            out_dir,
            artifact_records,
            artifact_compare,
            args.dataset,
            quality_loss_variants=quality_loss_variants,
        )
    except Exception as exc:  # noqa: BLE001 - persist validation failures in JSON.
        quality_summary = {
            "phase": "V10.3b",
            "status": "fail",
            "dataset": args.dataset,
            "out_dir": str(out_dir),
            "error": str(exc),
        }
        write_json(out_dir / "quality_metrics_summary.json", quality_summary)

    if artifact_compare["status"] == "pass":
        overall_status = "pass"
        exit_code = 0
    elif artifact_compare["status"] == "skipped_gpu_by_request" and artifact_generation.get("status") == "pass":
        overall_status = "pass_with_gpu_skipped"
        exit_code = 0
    elif artifact_compare["status"] == "skipped_missing_binary":
        overall_status = "skipped_missing_binary"
        exit_code = 0
    elif str(artifact_compare["status"]).startswith("blocked"):
        overall_status = str(artifact_compare["status"])
        exit_code = 3
    elif artifact_generation.get("status") == "fail":
        overall_status = "fail_artifact_generation"
        exit_code = 1
    else:
        overall_status = "fail_artifact_compare"
        exit_code = 1
    if any(item.get("status") == "fail" for item in variant_generation.values()):
        overall_status = "fail_quality_loss_variant_generation"
        exit_code = 1
    elif exit_code == 0 and any(str(item.get("status", "")).startswith("blocked") for item in variant_generation.values()):
        overall_status = "blocked_quality_loss_variant_generation"
        exit_code = 3
    if quality_summary.get("status") == "fail":
        overall_status = "fail_quality_metrics"
        exit_code = 1

    summary = {
        "phase": "V10.3b",
        "status": overall_status,
        "dataset": args.dataset,
        "out_dir": str(out_dir),
        "manifest": str(manifest_path),
        "artifact_cases": {
            "selected": len(artifact_records),
            "manifest_total": len(manifest_records),
            "default_regression_limit": DEFAULT_REGRESSION_ARTIFACT_LIMIT,
            "case_ids": [str(record["id"]) for record in artifact_records],
        },
        "developer_benchmark_dataset": {
            "SYNTH-SMOKE": "20 deterministic generated cases covering all synthetic patterns with shapes 4x4, 8x8, 16x16, 17x33, and 32x32 using seeds 1 and 42.",
            "SYNTH-REGRESSION": f"300 deterministic generated cases from all patterns, seeds, and shapes; V10.2 artifact comparison defaults to a {DEFAULT_REGRESSION_ARTIFACT_LIMIT}-case round-robin subset unless --artifact-limit overrides it.",
            "external_downloads": "none",
        },
        "generator": {"status": "pass", **generator_result},
        "compare_self_test": compare_self_test,
        "quality_self_test": {
            "status": quality_self_test["status"],
            "cases": quality_self_test["cases"],
            "self_test": True,
        },
        "binary": bin_status,
        "artifact_generation": artifact_generation,
        "quality_loss_variant_generation": variant_generation,
        "cpu_reference": cpu_reference,
        "gpu": gpu_status,
        "artifact_compare": artifact_compare,
        "quality_metrics": {
            "status": quality_summary.get("status"),
            "summary": str(out_dir / "quality_metrics_summary.json"),
            "per_case_reports_dir": quality_summary.get("per_case_reports_dir"),
            "dataset_rank_metrics": quality_summary.get("dataset_rank_metrics"),
            "banding_quality_loss": quality_summary.get("banding_quality_loss"),
            "mixed_precision_quality_loss": quality_summary.get("mixed_precision_quality_loss"),
        },
        "quality_loss_variants_requested": quality_loss_variants,
        "deferred": [
            "external RCSB/CATH/SCOPe/ECOD/AFDB downloads",
            "full real-data regression corpus",
            "remote homolog and weak-hit quality sets",
            "large stress benchmark",
            "production Foldseek top-k/rank validation over real search outputs",
            "Foldseek end-to-end validation",
            "production hardening and readiness claims",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "validation status={status} dataset={dataset} cases={cases} "
        "artifact_cases={artifact_cases} cpu_reference={cpu_status} gpu={gpu_status} "
        "compare={compare_status} quality={quality_status} summary={summary}".format(
            status=summary["status"],
            dataset=args.dataset,
            cases=generator_result["cases"],
            artifact_cases=len(artifact_records),
            cpu_status=cpu_reference["status"],
            gpu_status=gpu_status["status"],
            compare_status=artifact_compare["status"],
            quality_status=quality_summary.get("status"),
            summary=summary_path,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
