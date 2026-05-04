# FwBw GPU V10.4 Validation and Troubleshooting Runbook

This repo-local runbook keeps the runnable V10.4 commands next to the
validation harness. The full developer/user guide is in the docs repo:

```text
/root/.openclaw/workspace/fwbw-lolalign-gpu/docs/fwbw_gpu_v104_developer_user_guide.md
```

V10.4 is documentation and troubleshooting hardening only. Do not use this
phase to start external CATH, SCOPe, RCSB, AFDB, large stress, Foldseek
end-to-end, or real-data benchmark campaigns. Those are deferred to Michel's
RTX 4090 benchmark campaign.

---

## Safety Defaults

- `--fwbw-gpu 0` is the default and guarantees the CPU path.
- `--fwbw-gpu auto` is conservative and currently falls back.
- `--fwbw-gpu 1` is explicit opt-in, but production profile-scoring and result
  merge are still guarded by fallback reasons.
- The validation binary `fwbw_gpu_baseline_test` is the current executable for
  GPU kernels, prototypes, artifact generation, and small benchmark diagnostics.
- Dense FP32 remains the reference storage/compute mode. `banded` and `mixed`
  are validation-only quality-loss variants.

---

## Existing CLI Knobs

Production-facing expert knobs:

| Option | Default | Notes |
| --- | --- | --- |
| `--fwbw-gpu 0|1|auto` | `0` | CPU off/default, explicit opt-in, or conservative auto. |
| `--gpu-devices auto|0|0,1` | `auto` | Device selection diagnostics/prototype input. |
| `--fwbw-gpu-mode dense|banded|auto` | `auto` | Selector request, not a production-default switch. |
| `--fwbw-gpu-backtrace cpu|gpu|auto` | `cpu` | `gpu` is not pipeline-ready and falls back. |
| `--fwbw-gpu-max-cells N` | `0` | `0` uses the conservative default per-pair cap. |
| `--fwbw-gpu-batch-cells N` | `0` | `0` uses the conservative default batch cap. |
| `--fwbw-gpu-precision fp32|mixed` | `fp32` | `mixed` is validation-only today. |
| `--fwbw-gpu-debug 0|1` | `0` | Emits selector/fallback diagnostics. |
| `--fwbw-gpu-fallback 0|1` | `1` | `1` falls back to CPU; `0` turns unavailable GPU into an error. |

Validation switches used most often:

- `--validation-artifacts`
- `--validation-output DIR`
- `--validation-score-matrix PATH`
- `--validation-case-id ID`
- `--validation-dataset SYNTH-SMOKE|SYNTH-REGRESSION`
- `--validation-gpu 0|1`
- `--validation-variant full|banded|mixed`
- `--validation-band-radius N`
- `--validation-mixed-precision`
- `--real-data-smoke`
- `--benchmark-v7`

---

## CPU-Only Smoke

Use this when CUDA is not available or when checking the Python harness only:

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --skip-gpu \
  --out /tmp/fwbw-v104-synth-smoke-cpu
```

This is useful, but it is not a GPU pass.

---

## SYNTH-SMOKE GPU Validation

Build or reuse a CUDA binary first. On RTX 4090, the expected architecture is
`89`.

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --binary /path/to/fwbw_gpu_baseline_test \
  --out /tmp/fwbw-v104-synth-smoke-gpu
```

Expected outputs under `--out`:

- `validation_summary.json`
- `artifact_compare_summary.json`
- `quality_metrics_summary.json`
- per-case artifact logs
- per-case comparison JSON
- per-case quality JSON
- `expected/cpu/<case>/posterior.float32.bin`
- `gpu/<case>/posterior.float32.bin` when GPU ran

---

## SYNTH-REGRESSION Developer Subset

`SYNTH-REGRESSION` defines 300 generated cases, but the harness defaults to a
30-case round-robin subset to keep developer runs small.

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-REGRESSION \
  --binary /path/to/fwbw_gpu_baseline_test \
  --out /tmp/fwbw-v104-synth-regression-gpu
```

Use `--artifact-limit` only for an intentional larger run.

---

## Quality-Loss Variants

Run `banded` and `mixed` only as validation-only instrumentation:

```bash
python3 validation/scripts/run_validation.py \
  --dataset SYNTH-SMOKE \
  --binary /path/to/fwbw_gpu_baseline_test \
  --quality-loss-variants banded,mixed \
  --validation-band-radius 4 \
  --out /tmp/fwbw-v104-quality-loss
```

The variants write artifacts under:

```text
<out>/variants/banded/cpu|gpu/<case_id>/
<out>/variants/mixed/cpu|gpu/<case_id>/
```

`status: pass` for quality-loss sections means comparable artifacts were
generated and measured. It is not a production threshold.

---

## R0 Real-Data Smoke

R0 is a tiny repository-local real-protein smoke gate. It is not the full
V10 real-data benchmark campaign.

```bash
scripts/fwbw_gpu_real_data_smoke.sh \
  --phase V10.4-R0 \
  --build-dir build-gpu-debug
```

Outputs:

```text
validation/fwbw_gpu/V10.4-R0/<timestamp>/real-data-smoke.log
validation/fwbw_gpu/V10.4-R0/<timestamp>/summary.json
```

---

## Parseable Benchmark/Profiler Diagnostics

Use this for small diagnostic timing only. Do not convert it into production
speedup claims.

```bash
scripts/fwbw_gpu_profile_v7.sh \
  --phase V10.4-profile \
  --build-dir build-gpu-debug \
  --bucket small \
  --pairs 4
```

Outputs default to:

```text
validation/fwbw_gpu/V10.4-profile/profile/<timestamp>/
```

The script records missing `nsys` as a skip and records Nsight Compute counter
permission failures as `ERR_NVGPUCTRPERM`.

---

## Hard Tolerances

Dense CPU/GPU posterior validation uses:

```text
max_abs_diff <= 2e-4
max_rel_diff <= 1e-3 for relevant cells
maxP diff <= 2e-4
no NaN/Inf in GPU output
```

Argmax, local MAC range, CIGAR, and top-k/rank changes can be affected by ties.
Read `quality_metrics_summary.json` before interpreting a failure as a
biological ranking regression.

---

## Common Troubleshooting

### CUDA unavailable

Check:

```bash
nvidia-smi
nvcc --version
./build-gpu-debug/src/fwbw_gpu_baseline_test --arch-info
```

If CUDA is unavailable by design, use `--skip-gpu` and record the GPU gate as
blocked/skipped, not green.

### Wrong CUDA architecture

For RTX 4090 use:

```bash
-DCMAKE_CUDA_ARCHITECTURES=89
```

Rebuild if runtime reports an incompatible kernel image or if `--arch-info`
does not match the device.

### Out of memory or too-large matrices

Reduce rows, columns, pair count, or artifact limit. Keep
`--fwbw-gpu-fallback 1` while exploring. Status/fallback names to look for:
`TooLargeForGpu`, `OutOfMemory`, `PairTooLarge`, and `pair_too_large`.

### GPU slower than CPU for tiny batches

Expected for tiny matrices or low pair counts. Launch and transfer overhead can
dominate. Use V7 benchmark JSON to separate CPU, H2D, kernel, D2H, and total
GPU time.

### One-GPU Vast limitation

The available RTX 4090 Vast instance is suitable for single-GPU CUDA validation.
It cannot prove multi-GPU runtime behavior. Treat V9 device-selection,
candidate-sharding, and DB-residency checks on that host as parser/planner
coverage unless multiple GPUs are visible.

---

## Deferred Work

Open after V10.4:

- Michel's RTX 4090 real-data benchmark campaign.
- Markdown benchmark report/docs from that campaign.
- External CATH, SCOPe, RCSB, AFDB benchmark datasets.
- Full real-data regression corpus, long-protein stress, weak-hit ranking,
  Foldseek end-to-end validation, and production speedup claims.

Next prompt path:

```text
/root/.openclaw/workspace/codex_fwbw_gpu_rtx4090_real_benchmark_campaign_prompt.md
```
