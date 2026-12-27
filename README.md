# Voxtral ANE

Run Mistral's **Voxtral Mini 4B Realtime** locally on the **Apple Neural Engine (ANE)** — both **real-time microphone streaming (76 ms/step)** and **offline batch transcription (up to 4.56× faster and −93.1% system energy vs PyTorch MPS FP16)**.

Real-time incremental streaming · Offline spec32 · Apple Core AI · Apache-2.0

**[Hugging Face model](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4)** · **[Streaming guide](docs/current/STREAMING.md)** · **[Offline benchmarks](benchmarks/release/gpu-vs-ane-v5/summary.md)** · **[Model card](docs/current/MODEL-CARD.md)**

> **Research preview v0.2.0.** Validated on a MacBook Pro **M1 Pro, 32 GB, macOS 27.2.1**. Other Macs and macOS versions are not guaranteed.

**What's new in v0.2.0:** genuine incremental **real-time ANE streaming** (live microphone & chunked WAV replay) at **76 ms median / 77 ms p95 per 80 ms audio step** (`0.95×` real-time, ANE-only), using a mixed 6-bit/4-bit decoder (`mixed_down_kv6_p4g4`), CPU mmap FP16 token embeddings, and a fix for the Core AI Python `IOSurface` leak. All offline v0.1.x bundles remain byte-identical inside the same verified Hugging Face repository.

![Median hot wall time for HF MPS FP16, ANE greedy and ANE spec32 on three clips](docs/assets/benchmark-wall-time.png)

*Offline v5 median hot wall time, lower is better. ANE spec32 is 3.51× / 4.56× / 3.84× faster than HF MPS FP16 on `fr_10` / `fr_long_24` / `en_long_58`. [Source data](benchmarks/release/gpu-vs-ane-v5/summary.json).*

## Quick start

Requirements: Apple Silicon, macOS 27+, Python 3.11 (validated with 3.11.14), [uv](https://docs.astral.sh/uv/), and the system Core AI frameworks. For live microphone capture, `ffmpeg` is required on `PATH`. The validated environment is pinned in `requirements-lock.txt`.

### 1. Clone and install

```bash
git clone https://github.com/wittgensteinien/voxtral-ane.git
cd voxtral-ane
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
export USE_OS_COREAI=1
export VOXTRAL_PYTHON="$PWD/.venv/bin/python"
```

This uses `requirements-lock.txt` so transitive dependency versions match the validated environment instead of resolving newer releases.

`coreai-models` is pinned to Apple commit `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`, using its `python/` subproject. Do not substitute the unrelated PyPI package `coreai-models==0.1.0`, and do not enable the `coreai` extra of `coreai-opt`.

### 2. Real-time streaming (live microphone or chunked WAV, ~3.04 GiB download)

Download and verify only the streaming profile (`17` files, `3.04 GiB`) against the pinned `v0.2.0` manifest:

```bash
export SNAPSHOT="$(
  "$VOXTRAL_PYTHON" - <<'PY'
from runtime.hf_assets import download_and_verify

print(
    download_and_verify(
        "wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4",
        revision="v0.2.0",
        manifest_sha256="8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af",
        subset="streaming",
    ).root
)
PY
)"
```

Transcribe live from your Mac microphone (`Ctrl-C` drains right padding and prints the final text):

```bash
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

Or replay a **16 kHz mono WAV** incrementally in 80 ms blocks:

```bash
"$VOXTRAL_PYTHON" runtime/streaming_transcribe.py \
  --snapshot "$SNAPSHOT" \
  --wav "$PWD/audio.wav" \
  --warmup
```

See [STREAMING.md](docs/current/STREAMING.md) for device selection, timing breakdown, architecture, and limitations.

### 3. Offline transcription (short clips & long audio with VAD)

Download the offline profile (`subset="offline"`, `~6.6 GiB`) or the complete repository (`subset=None`, `~9.67 GiB`), then transcribe a 16 kHz WAV:

```bash
export SNAPSHOT="$(
  "$VOXTRAL_PYTHON" - <<'PY'
from runtime.hf_assets import download_and_verify

print(
    download_and_verify(
        "wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4",
        revision="v0.2.0",
        manifest_sha256="8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af",
        subset="offline",
    ).root
)
PY
)"

"$VOXTRAL_PYTHON" runtime/transcribe_ane.py \
  --wav "$PWD/audio.wav" \
  --model-dir "$SNAPSHOT" \
  --encoder "$SNAPSHOT/encoder1600/encoder.aimodel" \
  --chunks "$SNAPSHOT/pal4/chunk0/decoder.aimodel" \
           "$SNAPSHOT/pal4/chunk1/decoder.aimodel" \
  --lm-head "$SNAPSHOT/lmhead/lmhead.aimodel" \
  --t-mel 1600 --spec-draft 32 --max-new 1024 --fallback auto \
  --output-dir "$PWD/transcription-out"

cat "$PWD/transcription-out/text.txt"
```

The loader downloads `manifest.json` first, checks its pinned SHA256, then downloads only declared files and verifies every file's size and SHA256. Allow additional disk space for the machine-specific Core AI compilation cache; the first ANE compilation can take several minutes.

`encoder1600` is intended for short clips and VAD slices up to about 10.5 seconds. For direct offline inference up to about 25 seconds, use `encoder3000/encoder.aimodel` with `--t-mel 3000`. For longer files, use the VAD workflow in the [Model card](docs/current/MODEL-CARD.md).

## Compatibility

| Component | Validated release configuration |
|---|---|
| Machine | MacBook Pro M1 Pro, 32 GB unified memory |
| OS / Python | macOS 27.2.1 / Python 3.11.14 |
| Core AI | `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0` |
| ML runtime | `torch==2.9.0`, `transformers==5.12.1`, `mistral-common==1.13.1` |
| Source model | `mistralai/Voxtral-Mini-4B-Realtime-2602` at `8160ae27f7475eb76809dc4ac296817a05fc60e8` |

The compiled Core AI cache is machine-dependent and is not distributed. Each `.aimodel` is a directory containing files including `metadata.json`, `main.mlirb`, and `main.hash`.

## Streaming results (v0.2.0)

| Benchmark | Quality | Steady latency (per 80 ms step) | Memory / stability |
|---|---|---|---|
| **Bilingual mic replay** (38 s FR→EN, 484 emissions) | **1.30% WER / 0.90% CER** | **75.94 ms median / 77.55 ms p95** (`0.95×` RT) | ANE-only, zero evictions |
| **FLEURS 40 clips** (20 FR + 20 EN, 4,463 steps) | **32/40 equal or better WER vs HF FP16** · **5.81% median WER** (HF `7.67%`) · **+0.12 pp mean ΔWER** on 37 non-empty clips (`1` clip empty, `gen_en_14`) | **76.06 ms median / 76.92 ms p95** on spoken tokens (`84.31 ms` p95 overall incl. `WAIT` spikes) | **47 → 47 IOSurfaces** flat across 9 min continuous |

Full details, per-component timing, precision ablation, and limitations: [STREAMING.md](docs/current/STREAMING.md).

## Offline benchmarks (v5)

### Speed

One warmup was ignored, followed by the median of three hot runs in the same process. All nine (config × clip) benchmarks ran strictly sequentially in isolated subprocesses, with no resumed runs.

| Case | HF MPS FP16 | ANE pal4 greedy | ANE pal4 spec32 | Greedy vs HF | Spec32 vs HF | Spec32 vs greedy |
|---|---:|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 22.868 s | 10.100 s | **6.514 s** | 2.26× | **3.51×** | 1.55× |
| `fr_long_24` (24.8 s) | 56.585 s | 21.850 s | **12.413 s** | 2.59× | **4.56×** | 1.76× |
| `en_long_58` (58.1 s) | 149.882 s | 65.522 s | **39.043 s** | 2.29× | **3.84×** | 1.68× |

Child max RSS ranged from **2.19–4.62 GiB** for ANE spec32 versus **9.62–9.63 GiB** for HF MPS; ANE greedy reached **8.23 GiB** on `en_long_58`. These are process RSS values, not total unified ANE memory ([summary.json](benchmarks/release/gpu-vs-ane-v5/summary.json)).

Spec32 RTF is **0.610 / 0.501 / 0.672** on the three cases. These are offline transcription results, separate from the v0.2.0 incremental streaming path above. `en_long_58` compares a single-pass HF run with an ANE VAD/chunking/fusion pipeline.

### Estimated power and energy

The independent v5 release power report validated all nine captures with 100% hot-window coverage. Values below are mean combined system power; GPU % is active residency during the same hot windows.

| Case | HF MPS FP16, W (GPU %) | ANE spec32, W (GPU %) | Estimated system energy/run, HF → spec32 |
|---|---:|---:|---:|
| `fr_10` (10.7 s) | 6.65 W (64.39%) | 2.11 W (0.18%) | 152.11 → 13.34 J (**−91.23%**) |
| `fr_long_24` (24.8 s) | 7.25 W (58.87%) | 2.33 W (0.07%) | 420.79 → 28.91 J (**−93.13%**) |
| `en_long_58` (58.1 s) | 6.92 W (55.69%) | 1.97 W (0.03%) | 997.84 → 77.31 J (**−92.25%**) |

Spec32 also reduced estimated energy/run versus ANE greedy by **49.45% / 47.66% / 46.84%**. Mean `ANE Power` for spec32 was **1.887 / 2.094 / 1.760 W**, versus nearly zero for HF.

These are `powermetrics` estimates over absolute hot windows, including CPU and background activity. They are not model-only energy, battery measurements, metrological certification, or proof of exclusive ANE execution. See [powermetrics-release.md](benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md).

### Offline quality

WER against ground truth was identical between HF and both ANE decoding modes on these three release cases: **0% / 4.48% / 0.68%**. On `fr_long_24`, ANE text differed from HF with **4.35% WER ANE vs HF**. On `en_long_58`, normalized WER vs HF was zero, but VAD token IDs are not directly comparable with single-pass HF IDs.

Historical offline evaluation on 40 FLEURS clips, before the release refactoring:

| Configuration | Mean WER | Median WER |
|---|---:|---:|
| HF MPS FP16 | 13.7% | 9.7% |
| ANE pal4 group32 + spec32 | 13.8% | 7.9% |

These historical results are encouraging for a 4-bit conversion, but do **not** establish general quality equivalence. They are kept separate from the v5 release campaign in [the archive](docs/archive/VALIDATION-REAL-2026-12-24.md).

### What the comparison measures

The baseline is the **official Mistral PyTorch MPS FP16, non-quantized, greedy** implementation. The ANE pipelines combine a different runtime, palettized decoder weights, FP16 or palettized encoders/`lm_head`, and (in offline mode) optional speculative decoding. Headline comparisons therefore measure **complete pipelines**, not the ANE alone at equal precision and runtime.

Full protocol and artifacts: [BENCHMARK.md](docs/current/BENCHMARK.md), [summary.md](benchmarks/release/gpu-vs-ane-v5/summary.md), and [summary.json](benchmarks/release/gpu-vs-ane-v5/summary.json).

## Architecture

- Source model: Mistral Voxtral Mini 4B Realtime, Apache-2.0.
- **Real-time streaming (v0.2.0)**: stateful 32L encoder (`4bit group32`, 756-slot ring), two 13-layer decoder chunks (`mixed_down_kv6_p4g4`, 520-slot ring, 8,192 RoPE, `MaxAbsRMSNorm`), CPU mmap FP16 embeddings, 4-bit `q1` `lm_head`, and `IOSurface`-safe Core AI calls (`runtime/coreai_call.py`).
- **Offline (v0.1.x)**: static `encoder1600`/`encoder3000`, two 13-layer `4bit group32` decoder chunks, FP16 `lm_head`, `q8` prefill + `--spec-draft 32`, degeneracy fallback, and warm Unix-socket VAD worker.

See [STREAMING.md](docs/current/STREAMING.md) and [ARCHITECTURE.md](docs/current/ARCHITECTURE.md) for runtime invariants and asset verification. To re-export the `.aimodel` bundles from the original Mistral checkpoint instead of downloading them, start with [`export/`](export/) and the pinned source revision above.

## Known limitations

- Research preview; no `launchd` service or standalone GUI app.
- Streaming decoder uses a 512-token (~41 s) rolling KV window and 8,192-position RoPE table; 1/40 FLEURS clips (`gen_en_14`) stays in `WAIT` due to a thin onset margin (see [STREAMING.md](docs/current/STREAMING.md#limitations)).
- Do not run concurrent ANE loads or benchmarks.
- Child max RSS does not capture all unified ANE memory; the measured process values are reported above.
- Temporary MPSGraph directories can remain after a process exits; see [OPERATIONS.md](docs/current/OPERATIONS.md) for safe cleanup and cache recovery.
- Same-machine validation is not independent validation on a different Mac.

## Tests and reproduction

```bash
"$VOXTRAL_PYTHON" -B -m unittest discover -s tests -t . -v
```

The test suite reports **228 tests passing** (`skipped=1` when optional local audio corpora are absent). It covers streaming audio/ring/decoder/pipeline/microphone logic, Core AI `IOSurface` release, pure offline logic, manifests, mocked HF downloads (including `subset="streaming"` / `"offline"`), benchmark protocols, and `powermetrics` capture/validation.

The historical **v0.1.0** fresh-clone/fresh-venv offline clean-room report is preserved in [CLEANROOM.md](docs/current/CLEANROOM.md). To reproduce performance measurements, follow the sequential protocol and machine preflight in [BENCHMARK.md](docs/current/BENCHMARK.md).

## Documentation and license

- [Streaming guide (v0.2.0)](docs/current/STREAMING.md)
- [Model card](docs/current/MODEL-CARD.md)
- [Clean-room validation](docs/current/CLEANROOM.md)
- [Architecture](docs/current/ARCHITECTURE.md)
- [Operations and hygiene](docs/current/OPERATIONS.md)
- [Benchmark protocol](docs/current/BENCHMARK.md)
- [Historical reports](docs/archive/README.md)

Original code is **Apache-2.0**; see `LICENSE` and `NOTICE`. The source model is attributed to **Mistral AI**. Apple components remain **BSD-3-Clause**, and adapted kmeans1d code remains **MIT**; their licenses are preserved in `licenses/`. This independent community project is not endorsed or sponsored by Mistral AI or Apple.
