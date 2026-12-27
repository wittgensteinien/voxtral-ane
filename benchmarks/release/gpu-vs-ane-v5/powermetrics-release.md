# Release powermetrics — validated absolute alignment

- Status: **absolute_receipt_wall_clock_validated**
- `release_power_metrics_validated`: **True**
- `summary.release_metrics_complete`: **True**
- Grade: `absolute_receipt_wall_clock/1`
- Campaign: `2026-12-25T17:34:27+00:00`
- Source SHA256: `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e`
- Summary SHA256: `1a20f1ad8602c679c2e9e64ab62999d201251c9d9d2f7660c6460dae71674d78`

Method: `time.time()` start/end boundaries for each hot run in JSON, sub-second receipt timestamp for every powermetrics header in the JSONL sidecar, then overlap-weighted interval averaging. Raw captures and sidecars are matched by index, raw timestamp, and `elapsed`.

## Validated hot windows

| Config | Case | Median wall s | Combined W | CPU W | ANE W | GPU usage W | GPU active % | J/run | Coverage | Max jitter s | Max header residual s | parsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hf-mps-fp16 | fr_10 | 22.868 | 6.648 | 1.892 | 0.000 | 4.757 | 64.39 | 152.11 | 100.00% | 0.013 | 1.006 | True |
| hf-mps-fp16 | fr_long_24 | 56.585 | 7.252 | 2.679 | 0.000 | 4.573 | 58.87 | 420.79 | 100.00% | 0.024 | 1.008 | True |
| hf-mps-fp16 | en_long_58 | 149.882 | 6.921 | 2.074 | 0.000 | 4.847 | 55.69 | 997.84 | 100.00% | 0.499 | 1.395 | True |
| ane-pal4-greedy | fr_10 | 10.100 | 2.608 | 0.412 | 2.195 | 0.000 | 0.11 | 26.40 | 100.00% | 0.018 | 1.004 | True |
| ane-pal4-greedy | fr_long_24 | 21.850 | 2.525 | 0.273 | 2.252 | 0.000 | 0.02 | 55.23 | 100.00% | 0.022 | 1.018 | True |
| ane-pal4-greedy | en_long_58 | 65.522 | 2.219 | 0.241 | 1.978 | 0.000 | 0.05 | 145.44 | 100.00% | 0.022 | 1.021 | True |
| ane-pal4-spec32 | fr_10 | 6.514 | 2.107 | 0.220 | 1.887 | 0.000 | 0.18 | 13.34 | 100.00% | 0.019 | 1.007 | True |
| ane-pal4-spec32 | fr_long_24 | 12.413 | 2.329 | 0.235 | 2.094 | 0.000 | 0.07 | 28.91 | 100.00% | 0.021 | 1.009 | True |
| ane-pal4-spec32 | en_long_58 | 39.043 | 1.967 | 0.207 | 1.760 | 0.000 | 0.03 | 77.31 | 100.00% | 0.041 | 1.019 | True |

## Direct comparisons

| Case | Speedup spec32 vs HF | Power reduction spec32 vs HF | Energy/run reduction spec32 vs HF | Energy/run reduction spec32 vs greedy |
|---|---:|---:|---:|---:|
| fr_10 | 3.51× | 68.31% | 91.23% | 49.45% |
| fr_long_24 | 4.56× | 67.89% | 93.13% | 47.66% |
| en_long_58 | 3.84× | 71.57% | 92.25% | 46.84% |

## Tolerances and limits

- `header_residual_seconds`: **1.5**
- `receipt_jitter_seconds`: **0.5**
- `run_clock_skew_seconds`: **0.05**
- `min_hot_coverage`: **0.95**
- `combined_residual_mw`: **5.0**
- Power values are estimated by powermetrics; validation covers format and alignment, not metrological sensor certification.
- Energy is combined system energy during `hot_all`, including CPU and background activity; it is neither model-only energy nor battery consumption.
- ANE/GPU signals do not prove exclusive ANE execution. Speedups compare complete pipelines; `en_long_58` additionally compares VAD chunking against single-pass HF.
