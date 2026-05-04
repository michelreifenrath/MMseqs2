# FwBw GPU V10.1 Validation Harness

This directory is the initial V10.1 L0/L1 validation skeleton for the FwBw GPU
roadmap. It is intentionally small, deterministic, and opt-in. It does not
change Foldseek/MMseqs2 defaults, production dispatch, CPU fallback behavior, or
GPU enablement.

## Status

Current coverage:

- L0 synthetic fixture generation for score matrices.
- L0 artifact comparison for float32 matrix/vector dumps.
- L0 orchestration that records generator, CPU reference, GPU, and compare
  status in JSON.
- CPU-only smoke modes for the generator, comparator, and orchestration.

Current blockers:

- `fwbw_gpu_baseline_test` has an opt-in CSV debug dump, but V10.1 does not rely
  on it as a stable validation artifact API.
- Until stable CPU and GPU float32 artifact dumps exist, `run_validation.py`
  records `blocked_missing_cpu_dump` and, when GPU execution is not skipped,
  `blocked_missing_gpu_dump`.

Deferred V10 work:

- No external RCSB, CATH, SCOPe, ECOD, or AFDB downloads are performed here.
- Full real-data regression corpus, remote homologs, repeats/multidomain real
  sets, long-protein stress cases, missing-coordinate real fixtures, weak-hit
  quality gates, top-k overlap, rank correlation, Foldseek end-to-end
  validation, large stress benchmarking, and production hardening remain later
  V10.x work.

## Layout

- `manifests/`: generated JSONL manifests. Generated `*.jsonl` files are ignored.
- `processed/synthetic/`: generated synthetic matrix cases. Generated files are
  ignored.
- `expected/cpu/`: future CPU reference artifacts. Generated files are ignored.
- `benchmarks/results/`: validation run summaries and future benchmark outputs.
  Generated files are ignored.
- `scripts/`: generator, comparator, and orchestration entry points.

## Generate SYNTH-SMOKE

Use a temporary output directory for local smoke work:

```bash
python3 validation/scripts/generate_synthetic_matrices.py \
  --dataset SYNTH-SMOKE \
  --out /tmp/fwbw-v101-synth \
  --manifest /tmp/fwbw-v101-synth/synth-smoke.jsonl
```

Each generated case contains:

- `score_matrix.float32.bin`: row-major little-endian float32 scores.
- `metadata.json`: case id, seed, pattern, shape, dtype, byte order, SHA-256,
  and summary statistics.

The manifest is JSONL with one record per case and includes SHA-256, seed,
pattern, shape, dtype, byte order, and relative artifact paths.

## Compare Artifacts

The comparator accepts raw float32 CPU/GPU artifacts and optional metadata:

```bash
python3 validation/scripts/compare_cpu_gpu.py \
  --cpu /path/to/cpu.float32.bin \
  --gpu /path/to/gpu.float32.bin \
  --shape 32x32 \
  --json-output /tmp/fwbw-v101-compare.json
```

Metrics include `max_abs_diff`, `mean_abs_diff`, `rms_diff`, NaN/Inf counts, and
cells above tolerance. If metadata has alignment fields such as `score`,
`alignment_length`, `qStart`, `qEnd`, `tStart`, `tEnd`, or `cigar`, the
comparator reports field-level differences or equality.

CPU-only comparator smoke:

```bash
python3 validation/scripts/compare_cpu_gpu.py --self-test
```

## Run V10.1 Skeleton

CPU-only orchestration smoke:

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --skip-gpu \
  --out /tmp/fwbw-v101-validation
```

This writes `validation_summary.json` under the output directory. With the
current baseline test, the summary is expected to pass generation and comparator
self-test, while recording `blocked_missing_cpu_dump` and `skipped_by_request`
for GPU when `--skip-gpu` is used.

If a future stable dump path is added, the expected artifact layout is:

```text
<out>/expected/cpu/<case_id>/posterior.float32.bin
<out>/gpu/<case_id>/posterior.float32.bin
```

`run_validation.py` will compare matching artifact pairs discovered there.
