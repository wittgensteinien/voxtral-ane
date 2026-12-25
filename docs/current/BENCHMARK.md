# Release benchmark — protocol and validated results

## Validated v5 release campaign

The release uses the real `bench-gpu-vs-ane/5` campaign generated at `2026-12-25T17:34:27+00:00`:

- All nine (config × clip) benchmarks ran strictly sequentially in isolated subprocesses, with `resumed_children=[]` and `resume_warnings=[]`.
- `preconditions_compliant=true`, `warnings=[]`, `release_metrics_reasons=[]`, and **`release_metrics_complete=true`**.
- `powermetrics.requested=true`, **`parsed=true`**, **`alignment_valid=true`**, and nine validated (config × clip) runs.
- Benchmark source-tree SHA256: `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e`.
- Summary SHA256: `1a20f1ad8602c679c2e9e64ab62999d201251c9d9d2f7660c6460dae71674d78`.
- Results: [summary.md](../../benchmarks/release/gpu-vs-ane-v5/summary.md) and [summary.json](../../benchmarks/release/gpu-vs-ane-v5/summary.json).
- Independent power revalidation: [powermetrics-release.md](../../benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md) and [powermetrics-release.json](../../benchmarks/release/gpu-vs-ane-v5/powermetrics-release.json), with **`release_power_metrics_validated=true`** and 100% hot coverage.

Narrative documentation calls this campaign **v5**. Exact artifact identifiers and JSON field names—such as `bench-gpu-vs-ane/5` and `resumed_children`—are retained unchanged for reproducibility.

Spec32 speedups vs HF are **3.51× / 4.56× / 3.84×**; greedy speedups vs HF are **2.26× / 2.59× / 2.29×**. Spec32 RTF is **0.610 / 0.501 / 0.672** for `fr_10` / `fr_long_24` / `en_long_58`, offline only.

Power for spec32 vs HF: **−68.31 / −67.89 / −71.57%**. Estimated system energy/run vs HF: **−91.23 / −93.13 / −92.25%**; vs greedy: **−49.45 / −47.66 / −46.84%**. These are system estimates over absolute windows, not model-only energy or proof of exclusive ANE execution.

The v5 method uses absolute run timestamps and header-receipt timestamps, with JSONL sidecars matched to raw captures. Tolerances are receipt jitter ≤ 0.5 s, header residual ≤ 1.5 s, run skew ≤ 0.05 s, coverage ≥ 95%, and Combined residual ≤ 5 mW. Observed maxima were 0.499 s and 1.395 s.

Benchmark artifacts retain their campaign source-tree hash. Later packaging and documentation changes are not represented as a new benchmark. Older pre-v5 artifacts remain separate history and are not mixed into these release figures.

## Reproduction command

From an interactive terminal at the project root:

```bash
bash tools/run_release_benchmark.sh --full
```

The wrapper configures the Python/Core AI environment, performs safe temporary-file cleanup and asset checks, enforces machine-stability preflight, manages local `sudo` authentication and a bounded `sudo -n` keepalive, samples `powermetrics`, runs each (config × clip) benchmark sequentially, and cleans up afterward.

- **`--full`** recomputes all nine (config × clip) benchmarks without resume and is the appropriate mode for a new complete campaign.
- **Default `--resume`** reuses compatible JSON and runs only missing (config × clip) benchmarks. A mixed/resumed summary is diagnostic and incomplete (`release_metrics_complete=false`).
- **`--probe-only`** stops after the sudo/powermetrics probe, without a model.
- **`--preflight-only`** stops after machine checks, without sudo or a model.

The Python capture preserves the sudo TTY with `process_group=0` rather than `start_new_session=True`, while retaining a dedicated process group for `killpg`. A raw capture containing a sudo error, or a powermetrics process that dies before its child, blocks the run. A partial JSON associated with an invalid capture is removed so it cannot be resumed accidentally.

The wrapper also retains the **Bash 3.2 + `set -u`** fix for empty-array expansion; `--full` and `--resume` paths are tested with a fake Python.

## Fixed comparison scope

- **Baseline:** official Mistral PyTorch MPS FP16, non-quantized, greedy.
- **ANE pal4 greedy:** 4-bit group32 LUT decoder, FP16 encoders and `lm_head`, `--spec-draft -1`.
- **ANE pal4 spec32:** the same ANE pipeline with `--spec-draft 32`.

The comparison measures **complete pipelines**—hardware, runtime, palettization, and decoding—not the ANE alone at equal precision and runtime. The source checkpoint is natively BF16, but only a small MPS BF16 matmul was tested, not the complete model; BF16 is therefore not used for the main comparison.

Each configuration/case runs in its own subprocess, strictly sequentially, so `encoder1600` and `encoder3000` are never kept resident together. Within each process, one load and cold/warmup call are excluded from the hot median, followed by three hot calls.

Fallback is `none` for both ANE benchmark configurations to isolate decoding. Fallback `auto` is validated separately in `benchmarks/release/step1-smoke.md`.

For `en_long_58`, the VAD plan and processor validation are computed once outside hot timing but included in cold wall time; slicing and fusion are inside hot timing. Concatenated slice IDs are not compared with single-pass HF generation, and any WER with unreliable fusion is excluded.

## Required conditions

- Quiet machine, with no other ANE load or benchmark.
- Memory-stability, CPU-idle, and conflicting-process preflight must pass; any detection or inspection error blocks the run.
- Strictly sequential execution.
- One ignored warmup, then the median of **n=3 hot runs in the same process** with the model already loaded.
- Cold wall time measured separately; do not mix imports, loading, planning, and hot computation.
- Record date, machine, macOS, versions, dtype, source hash, and asset SHA256 hashes.
- For `release_metrics_complete=true`: power must be requested and parsed, every child capture must be valid with SHA256, no resume may be used, all required metrics must be present, and no stability/quality alert may remain.

## Cases and metrics

- Short: `fr_10`, 10.7 s.
- Medium direct: `fr_long_24`, 24.8 s, `encoder3000`, one pass without slicing.
- Long: `en_long_58`, 58.1 s, VAD + `encoder1600`.

Collect median hot wall time, RTF, decode tokens/s, WER against truth and vs HF, unified-memory peak where measurable, mean GPU/ANE/CPU power, and GPU occupancy when a valid method is available.

`sudo powermetrics --samplers gpu_power,ane_power,cpu_power -i 200 -b 1`, through `eval/powermetrics_capture.py`, provides power **estimates** and a timestamped receipt sidecar. `capture_valid=true` qualifies only the technical stream. In the v5 campaign, `parsed=true` and `alignment_valid=true` additionally require valid format, hashes, absolute run timestamps, residuals, and coverage; independent revalidation confirms these fields.

The samplers do not directly provide a universal “% GPU” and do not alone prove exclusive ANE execution. Child max RSS and MPS snapshots do not cover all unified ANE memory; the measured per-process RSS values are in `summary.json`, and this limitation must accompany published tables.

## Software checks associated with the release candidate

The development suite reports **191/191 tests passing**, including benchmark, wrapper, HF manifest, and powermetrics validation tests. Ruff passes on modified files and `bash -n` passes on the wrapper. Legacy Ruff findings outside the release scope are not presented as a clean global lint result.

## Historical quality reminder

Before the refactoring, 40 FLEURS clips gave mean WER **13.8% for ANE pal4 versus 13.7% for HF MPS**, with medians **7.9%** and **9.7%**. Mean teacher-forced logit cosine was **0.9998**. Source: `docs/archive/VALIDATION-REAL-2026-12-24.md`. These values are historical context, not the release table or a promise of general equivalence.
