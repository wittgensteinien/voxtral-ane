# Release benchmark — GPU (HF MPS FP16) vs ANE

Campaign generated on 2026-12-25T17:34:27+00:00 (UTC).

- Machine: Darwin arm64 (release 27.2.0), Python 3.11.14
- CPU: Apple M1 Pro; memory: 32.00 GiB
- Source revision: `8160ae27f7475eb76809dc4ac296817a05fc60e8`; coreai-models: `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`
- source_tree_sha256: `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e` (143 files)
- source_tree algorithm: streaming sha256, files sorted by POSIX relative path: relative_path + NUL + file bytes + NUL; Python groups runtime/eval/export/tools/tests/scripts + pyproject.toml + requirements-lock.txt + tools/run_release_benchmark.sh. The shell wrapper has been included since the powermetrics/resume fix, so the scope is no longer strictly identical to the historical smoke test.
- Fixed dtype: float16; hot runs: 3
- Swap used: 0 bytes
- Loadavg (informational, non-blocking): [27.708, 37.46, 18.119]
- CPU idle: median 97.56% (threshold 90.0%), samples [97.71, 97.38, 97.56], minimum 97.38%
- CPU method: top -l 4 -n 0 -stats cpu; first cumulative sample ignored, median of the three subsequent interval samples; error: None
- Conflicting ANE/benchmark processes at preflight: []; error: None
- **preconditions_compliant: True** (swap/CPU idle/ANE processes/runs)
- **release_metrics_complete: True**

## Warnings

- None.

## Results (hot runs, same process, warmup ignored)

| Config | Case | Cold (s) | Median (s) | RTF | Min (s) | Max (s) | tok/s | WER truth | WER vs HF | Alerts |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 39.26 | 22.868 | 2.143 | 22.587 | 23.182 | 6.3 | 0.0% | — | — |
| hf-mps-fp16 | fr_long_24 | 69.10 | 56.585 | 2.285 | 55.031 | 62.444 | 5.7 | 4.5% | — | — |
| hf-mps-fp16 | en_long_58 | 143.75 | 149.882 | 2.581 | 126.026 | 156.609 | 4.9 | 0.7% | — | — |
| ane-pal4-greedy | fr_10 | 17.42 | 10.100 | 0.947 | 9.490 | 10.775 | 17.7 | 0.0% | 0.0% | — |
| ane-pal4-greedy | fr_long_24 | 25.07 | 21.850 | 0.882 | 21.791 | 21.971 | 17.7 | 4.5% | 4.3% | — |
| ane-pal4-greedy | en_long_58 | 69.67 | 65.522 | 1.128 | 65.370 | 65.695 | 16.9 | 0.7% | 0.0% | — |
| ane-pal4-spec32 | fr_10 | 8.68 | 6.514 | 0.610 | 5.903 | 6.582 | 30.8 | 0.0% | 0.0% | — |
| ane-pal4-spec32 | fr_long_24 | 15.21 | 12.413 | 0.501 | 12.404 | 12.418 | 37.0 | 4.5% | 4.3% | — |
| ane-pal4-spec32 | en_long_58 | 40.87 | 39.043 | 0.672 | 38.368 | 40.478 | 34.8 | 0.7% | 0.0% | — |

## Memory / Power (by config and case)

| Config | Case | Max RSS (GiB) | Powermetrics | Raw SHA256 |
|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 9.62 | raw captured (2283139 bytes), parsed=True, capture_valid=True | `71d18711817a6319…` |
| hf-mps-fp16 | fr_long_24 | 9.63 | raw captured (5088262 bytes), parsed=True, capture_valid=True | `0da42117dce2ac8f…` |
| hf-mps-fp16 | en_long_58 | 9.63 | raw captured (11907093 bytes), parsed=True, capture_valid=True | `aae9b03588f3e9b4…` |
| ane-pal4-greedy | fr_10 | 2.65 | raw captured (1004117 bytes), parsed=True, capture_valid=True | `0db8014ead6c791a…` |
| ane-pal4-greedy | fr_long_24 | 4.11 | raw captured (1883767 bytes), parsed=True, capture_valid=True | `26c152c5daf75845…` |
| ane-pal4-greedy | en_long_58 | 8.23 | raw captured (5407588 bytes), parsed=True, capture_valid=True | `f8e885c36935e44c…` |
| ane-pal4-spec32 | fr_10 | 2.19 | raw captured (589500 bytes), parsed=True, capture_valid=True | `39e789c3bf940f67…` |
| ane-pal4-spec32 | fr_long_24 | 2.74 | raw captured (1097873 bytes), parsed=True, capture_valid=True | `aadf801f9781d6cb…` |
| ane-pal4-spec32 | en_long_58 | 4.62 | raw captured (3215920 bytes), parsed=True, capture_valid=True | `186bae520b567d9d…` |

SHA256 truncated to 16 characters in this table; full value is in `summary.json`. Max RSS = child process RSS, NOT exhaustive unified ANE memory. `parsed=true` requires format validation, receipt sidecar validation, and absolute hot-run alignment.

## Validated power over absolute hot windows

| Config | Case | Combined W | CPU W | ANE W | GPU usage W | GPU active % | J/run | Coverage | Max jitter (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hf-mps-fp16 | fr_10 | 6.648 | 1.892 | 0.000 | 4.757 | 64.39 | 152.11 | 100.00% | 0.013 |
| hf-mps-fp16 | fr_long_24 | 7.252 | 2.679 | 0.000 | 4.573 | 58.87 | 420.79 | 100.00% | 0.024 |
| hf-mps-fp16 | en_long_58 | 6.921 | 2.074 | 0.000 | 4.847 | 55.69 | 997.84 | 100.00% | 0.499 |
| ane-pal4-greedy | fr_10 | 2.608 | 0.412 | 2.195 | 0.000 | 0.11 | 26.40 | 100.00% | 0.018 |
| ane-pal4-greedy | fr_long_24 | 2.525 | 0.273 | 2.252 | 0.000 | 0.02 | 55.23 | 100.00% | 0.022 |
| ane-pal4-greedy | en_long_58 | 2.219 | 0.241 | 1.978 | 0.000 | 0.05 | 145.44 | 100.00% | 0.022 |
| ane-pal4-spec32 | fr_10 | 2.107 | 0.220 | 1.887 | 0.000 | 0.18 | 13.34 | 100.00% | 0.019 |
| ane-pal4-spec32 | fr_long_24 | 2.329 | 0.235 | 2.094 | 0.000 | 0.07 | 28.91 | 100.00% | 0.021 |
| ane-pal4-spec32 | en_long_58 | 1.967 | 0.207 | 1.760 | 0.000 | 0.03 | 77.31 | 100.00% | 0.041 |

Power values are estimated by powermetrics; energy is combined system energy during runs, including CPU and background activity, not model-only energy or proof of exclusive ANE execution.

## Protocol notes

- Baseline `hf-mps-fp16` = official Mistral PyTorch MPS runtime (`VoxtralRealtimeForConditionalGeneration.from_pretrained`, `dtype=float16`, `device_map='mps'`, `eval`, `generate do_sample=False num_beams=1`), non-quantized FP16; this is not a third-party quantized GPU runtime and the dtype is fixed (do not treat it as interchangeable with BF16).
- Scopes: `cold_wall_seconds` = imports + load + preparation/validation + first call, measured from `--parent-start`; the first call (warmup) is excluded from the median but recorded; hot runs take place in the same process with the model already loaded; `planning_seconds` and `validation_seconds` (VAD case) are outside hot timing but included in `cold_wall`.
- ANE: `fallback='none'` for both `ane-pal4-greedy` and `ane-pal4-spec32` to isolate decoding; `fallback='auto'` is validated separately by the smoke test (`benchmarks/release/step1-smoke.md`).
- VAD case `en_long_58`: `plan_vad_segments` computed ONCE before warmup with CLI defaults (target 8.5, max 10.5, min 3, overlap 0.5, `allow_forced=False`, threshold -80 dB, min_silence 250 ms, max_gap 80 ms, edge 40 ms) and `ProcessorValidator.validate` once; planning is not repeated on each run; on each hot call, slices run sequentially (`start_sample:end_sample`, same pipeline) followed by `merge_vad_texts`, with fusion INSIDE hot timing; WER is computed after timing. `ids_vs_hf` is NEVER computed here (concatenated slice IDs are not comparable to single-pass HF); if `fusion_reliable=false` for a run, `quality_interpretable=false` and WER/CER/exact for THAT run are `None` and excluded from aggregates (as in `eval/vad_chunk_validate.py`).
- Memory: `max_rss_bytes` = child process max RSS, not an exhaustive measure of unified ANE memory; `mps_*` fields are current snapshots, not peaks (see `memory_method`).
- powermetrics: raw powermetrics stream captured outside the repository with SHA256 of the raw stream and receipt sidecar. `capture_valid` qualifies only the technical stream. `parsed=true` requires validated domain format, absolute hot-run timestamps, sample receipt timestamps, residuals within tolerance, and sufficient hot coverage. Power values remain powermetrics estimates; no exclusive ANE execution is inferred from them.
- HF references for WER/CER vs HF and `compare_ids` = fresh or resumed `hf-mps-fp16` JSONs validated via `--hf-json`; older validation `hf-mps` references are never used. Any resumed run is traced by its JSON SHA256 and marks the diagnostic summary incomplete. If `texts_ids_identical_across_runs=false` on the HF side, the reference is unstable and the vs-HF comparison is flagged as unstable in warnings.
- HF: generated IDs = prompt + generated tokens, `prompt_tokens` is recorded; HF wall time includes input recreation (preprocessing, matching ANE) + `generate` under `no_grad` + `batch_decode`; HF tok/s = generated tokens / `generate_seconds`; no `empty_cache` between runs of the same case (cleanup between child runs = process exit).
- Direct ANE: `AnePipeline(PipelineConfig(...)).load` once, then `transcribe(wav, sr, spec_draft=..., max_new=1024, fallback='none', seed=0)`; states/wrappers are recreated by the pipeline on every call and never reused.
- Strictly sequential execution: one subprocess per config AND per case; `encoder1600` and `encoder3000` never reside together.
- Potential run bimodality should be examined via min/max; no unproven conclusion is drawn from these spreads.
- `preconditions_compliant` (swap/CPU idle/ANE processes/runs) does NOT guarantee `release_metrics_complete`: the latter also requires all required metrics, identical runs, reliable fusion, a stable HF reference, and requested + validated power (`powermetrics requested=true` and `parsed=true`); if any of these is missing, `release_metrics_complete=false`.
- `source_tree_sha256`: streaming sha256, files sorted by POSIX relative path: `relative_path + NUL + file bytes + NUL`; Python groups `runtime/eval/export/tools/tests/scripts` + `pyproject.toml` + `requirements-lock.txt` + `tools/run_release_benchmark.sh`. The shell wrapper has been included since the powermetrics/resume fix, so the scope is no longer strictly identical to the historical smoke test.
