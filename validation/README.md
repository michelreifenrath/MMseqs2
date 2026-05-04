# FwBw GPU V10.3 Validation Harness

This directory contains the V10 validation harness for the FwBw GPU roadmap. It
is intentionally small, deterministic, and opt-in. It does not change
Foldseek/MMseqs2 defaults, production dispatch, CPU fallback behavior, or GPU
enablement.

## Status

Current coverage:

- L0 synthetic fixture generation for score matrices.
- L0 artifact comparison for float32 matrix/vector dumps.
- L0 orchestration that records generator, CPU reference, GPU, and compare
  status in JSON.
- CPU-only smoke modes for the generator, comparator, and orchestration.
- V10.2 stable opt-in binary posterior artifacts from
  `fwbw_gpu_baseline_test --validation-artifacts`.
- L1 synthetic CPU-vs-GPU posterior comparisons for `SYNTH-SMOKE`, and a small
  round-robin `SYNTH-REGRESSION` subset when requested.
- V10.3 validation-side quality metrics from CPU/GPU posterior artifacts,
  including per-case posterior deltas, metadata/recomputed `maxP`/`posteriorMax`
  deltas, argmax cell deltas, local MAC-derived alignment range/CIGAR
  comparisons, and dataset-level top-k/rank summaries.
- Explicit `not_available` sections for banding and mixed-precision quality loss
  until those paths write stable comparable validation artifacts.

Deferred V10 work:

- No external RCSB, CATH, SCOPe, ECOD, or AFDB downloads are performed here.
- Full real-data regression corpus, remote homologs, repeats/multidomain real
  sets, long-protein stress cases, missing-coordinate real fixtures, weak-hit
  quality gates, production Foldseek top-k/rank validation, Foldseek end-to-end
  validation, large stress benchmarking, and production hardening remain later
  V10.x work.

## Layout

- `manifests/`: generated JSONL manifests. Generated `*.jsonl` files are ignored.
- `processed/synthetic/`: generated synthetic matrix cases. Generated files are
  ignored.
- `expected/cpu/`: CPU posterior artifacts. Generated files are ignored.
- `gpu/`: GPU posterior artifacts when callers write directly under
  `validation/`. Generated files are ignored.
- `benchmarks/results/`: validation run summaries and future benchmark outputs.
  Generated files are ignored.
- `scripts/`: generator, comparator, and orchestration entry points.

## Developer Benchmark Dataset

V10.2 defines the small reproducible developer validation dataset as generated
synthetic score matrices; no external downloads are performed.

- `SYNTH-SMOKE`: 20 cases. It covers every synthetic pattern with seeds `1` and
  `42`, cycling through shapes `4x4`, `8x8`, `16x16`, `17x33`, and `32x32`.
- `SYNTH-REGRESSION`: 300 cases. It covers every synthetic pattern, seeds `1`,
  `42`, `1234`, `20260503`, and `20260504`, and shapes `4x4`, `8x8`, `16x16`,
  `32x32`, `50x300`, and `64x64`.
- `run_validation.py --dataset SYNTH-SMOKE` uses all smoke cases for artifact
  generation/comparison. `SYNTH-REGRESSION` defaults to a 30-case round-robin
  subset across patterns; use `--artifact-limit` to override.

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

## Quality Metrics

`run_validation.py` now writes `quality_metrics_summary.json` and per-case JSON
under `quality_metrics/cases/`. The quality summary is generated from the stable
CPU/GPU posterior artifacts and metadata; it does not call production dispatch
or change Foldseek/MMseqs2 defaults.

Hard pass/fail metrics:

- posterior artifact comparison status,
- cells above tolerance,
- NaN/Inf counts,
- malformed or unreadable artifact failures.

Informational V10.3 metrics:

- per-case `max_abs_diff`, `max_rel_diff`, `mean_abs_diff`, `rms_diff`,
  NaN/Inf counts, and cells above tolerance copied from the comparator,
- metadata `maxP` delta and recomputed posterior `posteriorMax` delta,
- CPU/GPU argmax cell equality and row/column deltas,
- local MAC-derived `alignment_score`, `qStart`, `qEnd`, `tStart`, `tEnd`,
  `alignment_length`, and CIGAR equality from each posterior artifact,
- dataset-level top-k overlap for `k=1`, `k=5`, and `k=10` where enough cases
  exist,
- Spearman rank correlation using average ranks for exact ties.

Ranking uses the derived local MAC alignment score when available. If that score
cannot be derived, the summary falls back to recomputed `posteriorMax` and marks
the fallback in JSON.

The sections `banding_quality_loss` and `mixed_precision_quality_loss` are
present in every summary. They are currently `status: not_available` because the
stable artifact schema records dense FP32 posterior artifacts only; existing
banding and half-storage helpers emit focused diagnostics but not comparable
per-case artifact pairs for dataset aggregation.

CPU-only quality smoke:

```bash
python3 validation/scripts/quality_metrics.py --self-test
```

## Stable Posterior Artifacts

The stable artifact path is independent of the old CSV `--dump` debug output.
For one generated case:

```bash
fwbw_gpu_baseline_test \
  --validation-artifacts \
  --validation-output /tmp/fwbw-v102-validation \
  --validation-score-matrix /tmp/fwbw-v102-synth/<case>/score_matrix.float32.bin \
  --validation-case-id <case> \
  --validation-dataset SYNTH-SMOKE \
  --validation-pattern diagonal_dominant \
  --validation-seed 42 \
  --validation-gpu 1 \
  --rows 8 --cols 8 --params A
```

Artifacts are written as little-endian row-major float32:

```text
<out>/expected/cpu/<case_id>/posterior.float32.bin
<out>/expected/cpu/<case_id>/metadata.json
<out>/gpu/<case_id>/posterior.float32.bin
<out>/gpu/<case_id>/metadata.json
```

Metadata records the case id, shape, dtype, byte order, layout, phase `V10.2`,
generator seed/pattern/source fields where available, and deterministic
command/build/runtime summaries.

## Run V10.3 Harness

CPU-only orchestration smoke:

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --skip-gpu \
  --out /tmp/fwbw-v103-validation
```

CPU+GPU L1 smoke comparison with a CUDA-capable binary:

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --binary /path/to/fwbw_gpu_baseline_test \
  --out /tmp/fwbw-v103-validation
```

This writes `validation_summary.json`, `artifact_compare_summary.json`, per-case
artifact-generation logs, per-case comparison JSON, `quality_metrics_summary.json`,
and per-case quality JSON under the output directory. Missing binary or missing
GPU is reported as explicit blocked/skipped status, not as a pass.
