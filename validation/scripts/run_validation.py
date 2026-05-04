#!/usr/bin/env python3
"""Run the V10.1 validation skeleton without changing production behavior."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import compare_cpu_gpu  # noqa: E402
import generate_synthetic_matrices  # noqa: E402


STABLE_CPU_DUMP_NOTE = (
    "No stable CPU float32 validation dump API is available in fwbw_gpu_baseline_test. "
    "The existing --dump path is CSV debug output coupled to GPU case execution."
)
STABLE_GPU_DUMP_NOTE = (
    "No stable GPU float32 validation dump API is available in fwbw_gpu_baseline_test. "
    "V10.1 avoids parser hacks around debug CSV dumps."
)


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


def expected_cpu_artifact(out_dir: Path, case_id: str) -> Path:
    return out_dir / "expected" / "cpu" / case_id / "posterior.float32.bin"


def expected_gpu_artifact(out_dir: Path, case_id: str) -> Path:
    return out_dir / "gpu" / case_id / "posterior.float32.bin"


def metadata_for(path: Path) -> Optional[Path]:
    candidate = path.parent / "metadata.json"
    return candidate if candidate.exists() else None


def compare_available_artifacts(out_dir: Path, manifest_records: List[Dict[str, object]]) -> Dict[str, object]:
    compared: List[Dict[str, object]] = []
    missing_cpu = 0
    missing_gpu = 0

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
        shape = record.get("shape")
        shape_tuple = tuple(shape) if isinstance(shape, list) and len(shape) == 2 else None
        compared.append(
            compare_cpu_gpu.compare_artifacts(
                cpu_path,
                gpu_path,
                shape_tuple,  # type: ignore[arg-type]
                metadata_for(cpu_path),
                metadata_for(gpu_path),
                compare_cpu_gpu.DEFAULT_ABS_TOL,
                compare_cpu_gpu.DEFAULT_REL_TOL,
            )
        )

    if compared:
        failed = sum(1 for item in compared if item["metrics"]["status"] != "pass")
        return {
            "status": "pass" if failed == 0 else "fail",
            "compared": len(compared),
            "failed": failed,
            "missing_cpu_artifacts": missing_cpu,
            "missing_gpu_artifacts": missing_gpu,
            "reports": compared,
        }

    if missing_cpu:
        return {
            "status": "blocked_missing_cpu_dump",
            "compared": 0,
            "missing_cpu_artifacts": missing_cpu,
            "missing_gpu_artifacts": missing_gpu,
            "note": STABLE_CPU_DUMP_NOTE,
        }

    return {
        "status": "blocked_missing_gpu_dump",
        "compared": 0,
        "missing_cpu_artifacts": missing_cpu,
        "missing_gpu_artifacts": missing_gpu,
        "note": STABLE_GPU_DUMP_NOTE,
    }


def parse_args() -> argparse.Namespace:
    default_out = REPO_ROOT / "validation" / "benchmarks" / "results" / ("v10_1_" + timestamp())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SYNTH-SMOKE", choices=("SYNTH-SMOKE", "SYNTH-REGRESSION"))
    parser.add_argument("--out", type=Path, default=default_out, help="validation run output directory")
    parser.add_argument("--binary", type=Path, help="optional fwbw_gpu_baseline_test path")
    parser.add_argument("--require-gpu", action="store_true", help="fail if GPU execution was requested but no GPU is present")
    parser.add_argument("--skip-gpu", action="store_true", help="do not inspect or run GPU paths")
    parser.add_argument("--manifest", type=Path, help="manifest path to write for generated synthetic cases")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.require_gpu and args.skip_gpu:
        print("--require-gpu conflicts with --skip-gpu", file=sys.stderr)
        return 2

    out_dir = args.out.resolve()
    generated_dir = out_dir / "processed" / "synthetic"
    manifest_path = (args.manifest or (out_dir / "manifests" / f"{args.dataset.lower()}.jsonl")).resolve()
    summary_path = out_dir / "validation_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    generator_result = generate_synthetic_matrices.generate(args.dataset, generated_dir, manifest_path)
    manifest_records = load_manifest(manifest_path)
    compare_self_test = compare_cpu_gpu.self_test()

    bin_status = binary_status(args.binary)
    gpu_probe = {"status": "skipped_by_request"} if args.skip_gpu else nvidia_smi_status()
    if args.require_gpu and gpu_probe.get("status") != "available":
        summary = {
            "phase": "V10.1",
            "status": "blocked_missing_gpu",
            "dataset": args.dataset,
            "out_dir": str(out_dir),
            "generator": {"status": "pass", **generator_result},
            "compare_self_test": compare_self_test,
            "binary": bin_status,
            "gpu_probe": gpu_probe,
            "error": "--require-gpu was requested but no usable GPU was detected",
        }
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"validation status=blocked_missing_gpu summary={summary_path}")
        return 3

    cpu_reference = {
        "status": "blocked_missing_cpu_dump",
        "note": STABLE_CPU_DUMP_NOTE,
    }
    if args.skip_gpu:
        gpu_status = {
            "status": "skipped_by_request",
            "note": "GPU execution was skipped by --skip-gpu.",
        }
    else:
        gpu_status = {
            "status": "blocked_missing_gpu_dump",
            "note": STABLE_GPU_DUMP_NOTE,
            "gpu_probe": gpu_probe,
        }

    artifact_compare = compare_available_artifacts(out_dir, manifest_records)
    if args.skip_gpu and artifact_compare["status"] == "blocked_missing_cpu_dump":
        artifact_compare = {
            **artifact_compare,
            "gpu_status": "skipped_by_request",
        }

    summary = {
        "phase": "V10.1",
        "status": "pass_with_blocked_artifact_dumps",
        "dataset": args.dataset,
        "out_dir": str(out_dir),
        "manifest": str(manifest_path),
        "generator": {"status": "pass", **generator_result},
        "compare_self_test": compare_self_test,
        "binary": bin_status,
        "cpu_reference": cpu_reference,
        "gpu": gpu_status,
        "artifact_compare": artifact_compare,
        "deferred": [
            "external RCSB/CATH/SCOPe/ECOD/AFDB downloads",
            "full real-data regression corpus",
            "remote homolog and weak-hit quality sets",
            "large stress benchmark",
            "top-k overlap and rank correlation",
            "Foldseek end-to-end validation",
            "production hardening and readiness claims",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "validation status={status} dataset={dataset} cases={cases} "
        "cpu_reference={cpu_status} gpu={gpu_status} compare={compare_status} summary={summary}".format(
            status=summary["status"],
            dataset=args.dataset,
            cases=generator_result["cases"],
            cpu_status=cpu_reference["status"],
            gpu_status=gpu_status["status"],
            compare_status=artifact_compare["status"],
            summary=summary_path,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
