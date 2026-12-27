# Voxtral ANE

Run Mistral's **Voxtral Mini 4B Realtime** locally on the **Apple Neural Engine (ANE)**.

**Up to 4.56× faster transcription and up to 93.13% lower estimated system energy per run** than the official Hugging Face PyTorch MPS FP16 pipeline on an M1 Pro, across three benchmark clips.

4-bit palettized decoder · Offline inference · Apple Core AI · Apache-2.0

**[Hugging Face model](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4)** · **[Benchmarks](benchmarks/release/gpu-vs-ane-v5/summary.md)** · **[Model card](docs/current/MODEL-CARD.md)**

> **Research preview v0.1.2.** Validated on a MacBook Pro **M1 Pro, 32 GB, macOS 27.2.1**. Other Macs and macOS versions are not guaranteed.

v0.1.2 translates all remaining notices, benchmark reports, archived reports, and CLI/code messages to English and removes legacy compatibility shims and pre-release scratch scripts (still preserved in the `v0.1.0`/`v0.1.1` Git tags), with no algorithmic or model-bundle changes. The model bundles and pinned `manifest.json` remain byte-identical to v0.1.0; the manifest's own `tag` field therefore remains `v0.1.0`.

![Median hot wall time for HF MPS FP16, ANE greedy and ANE spec32 on three clips](docs/assets/benchmark-wall-time.png)

*Median hot wall time, lower is better. ANE spec32 is 3.51× / 4.56× / 3.84× faster than HF MPS FP16 on `fr_10` / `fr_long_24` / `en_long_58`. [Source data](benchmarks/release/gpu-vs-ane-v5/summary.json).*

## Quick start

Requirements: Apple Silicon, macOS 27+, Python 3.11 (validated with 3.11.14), [uv](https://docs.astral.sh/uv/), and the system Core AI frameworks. The validated environment is pinned in `requirements-lock.txt`.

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

### 2. Download and verify the model

```bash
export SNAPSHOT="$(
  "$VOXTRAL_PYTHON" - <<'PY'
from runtime.hf_assets import download_and_verify

print(
    download_and_verify(
        "wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4",
        revision="v0.1.2",
        manifest_sha256="30e382f1b60981a1b0b1ce80da78c046418c6cf4fcb22c0bcf170c652a702763",
    ).root
)
PY
)"
```

The loader downloads `manifest.json` first, checks its pinned SHA256, then downloads only declared files and verifies every file's size and SHA256. The model bundles total about **6.6 GiB**; allow additional space for the virtual environment and machine-specific Core AI compilation cache. The first ANE compilation can take several minutes.

### 3. Transcribe a short clip

Put your own **16 kHz WAV** at `./audio.wav` (stereo is downmixed), then run:

```bash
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

`encoder1600` is intended for short clips and VAD slices up to about 10.5 seconds. For direct inference up to about 25 seconds, use `encoder3000/encoder.aimodel` with `--t-mel 3000`. For longer files, use the VAD workflow in the [Model card](docs/current/MODEL-CARD.md).

The v0.1.2 entry point is the Python script above; there is no installed `voxtral-ane` console command.

## Compatibility

| Component | Validated release configuration |
|---|---|
| Machine | MacBook Pro M1 Pro, 32 GB unified memory |
| OS / Python | macOS 27.2.1 / Python 3.11.14 |
| Core AI | `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0` |
| ML runtime | `torch==2.9.0`, `transformers==5.12.1`, `mistral-common==1.13.1` |
| Source model | `mistralai/Voxtral-Mini-4B-Realtime-2602` at `8160ae27f7475eb76809dc4ac296817a05fc60e8` |

The compiled Core AI cache is machine-dependent and is not distributed. Each `.aimodel` is a directory containing files including `metadata.json`, `main.mlirb`, and `main.hash`.

## Benchmarks

### Speed

One warmup was ignored, followed by the median of three hot runs in the same process. All nine (config × clip) benchmarks ran strictly sequentially in isolated subprocesses, with no resumed runs.

| Case | HF MPS FP16 | ANE pal4 greedy | ANE pal4 spec32 | Greedy vs HF | Spec32 vs HF | Spec32 vs greedy |
|---|---:|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 22.868 s | 10.100 s | **6.514 s** | 2.26× | **3.51×** | 1.55× |
| `fr_long_24` (24.8 s) | 56.585 s | 21.850 s | **12.413 s** | 2.59× | **4.56×** | 1.76× |
| `en_long_58` (58.1 s) | 149.882 s | 65.522 s | **39.043 s** | 2.29× | **3.84×** | 1.68× |

Child max RSS ranged from **2.19–4.62 GiB** for ANE spec32 versus **9.62–9.63 GiB** for HF MPS; ANE greedy reached **8.23 GiB** on `en_long_58`. These are process RSS values, not total unified ANE memory ([summary.json](benchmarks/release/gpu-vs-ane-v5/summary.json)).

Spec32 RTF is **0.610 / 0.501 / 0.672** on the three cases. These are offline transcription results, not incremental real-time streaming. `en_long_58` compares a single-pass HF run with an ANE VAD/chunking/fusion pipeline.

### Estimated power and energy

The independent v5 release power report validated all nine captures with 100% hot-window coverage. Values below are mean combined system power; GPU % is active residency during the same hot windows.

| Case | HF MPS FP16, W (GPU %) | ANE spec32, W (GPU %) | Estimated system energy/run, HF → spec32 |
|---|---:|---:|---:|
| `fr_10` (10.7 s) | 6.65 W (64.39%) | 2.11 W (0.18%) | 152.11 → 13.34 J (**−91.23%**) |
| `fr_long_24` (24.8 s) | 7.25 W (58.87%) | 2.33 W (0.07%) | 420.79 → 28.91 J (**−93.13%**) |
| `en_long_58` (58.1 s) | 6.92 W (55.69%) | 1.97 W (0.03%) | 997.84 → 77.31 J (**−92.25%**) |

Spec32 also reduced estimated energy/run versus ANE greedy by **49.45% / 47.66% / 46.84%**. Mean `ANE Power` for spec32 was **1.887 / 2.094 / 1.760 W**, versus nearly zero for HF.

These are `powermetrics` estimates over absolute hot windows, including CPU and background activity. They are not model-only energy, battery measurements, metrological certification, or proof of exclusive ANE execution. See [powermetrics-release.md](benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md).

### Quality

WER against ground truth was identical between HF and both ANE decoding modes on these three release cases: **0% / 4.48% / 0.68%**. On `fr_long_24`, ANE text differed from HF with **4.35% WER ANE vs HF**. On `en_long_58`, normalized WER vs HF was zero, but VAD token IDs are not directly comparable with single-pass HF IDs.

Historical evaluation on 40 FLEURS clips, before the release refactoring:

| Configuration | Mean WER | Median WER |
|---|---:|---:|
| HF MPS FP16 | 13.7% | 9.7% |
| ANE pal4 group32 + spec32 | 13.8% | 7.9% |

These historical results are encouraging for a 4-bit conversion, but do **not** establish general quality equivalence. They are kept separate from the v5 release campaign in [the archive](docs/archive/VALIDATION-REAL-2026-12-24.md).

### What the comparison measures

The baseline is the **official Mistral PyTorch MPS FP16, non-quantized, greedy** implementation. The ANE pipeline combines a different runtime, 4-bit group32 LUT decoder palettization, FP16 encoders and `lm_head`, and optional speculative decoding. The headline comparison therefore measures **complete pipelines**, not the ANE alone at equal precision and runtime. The separate greedy and spec32 columns make the speculative-decoding contribution visible.

Full protocol and artifacts: [BENCHMARK.md](docs/current/BENCHMARK.md), [summary.md](benchmarks/release/gpu-vs-ane-v5/summary.md), and [summary.json](benchmarks/release/gpu-vs-ane-v5/summary.json).

## Architecture

- Source model: Mistral Voxtral Mini 4B Realtime, Apache-2.0.
- Decoder: 26 layers split into **two 13-layer chunks**, using `4bit_weight_palettized_group32` (`lut_to_dense`).
- `lm_head`: FP16 on ANE.
- Encoders: fully static Core AI `encoder1600` and `encoder3000`.
- Decoding: q8 prefill, greedy or `--spec-draft 32`.
- Reliability: degeneracy detection with resident fallback (120 ms shift, then low-temperature sampling).
- Long audio: warm Unix-socket worker and VAD chunking with fingerprinted resume.

FP16 exports were residence-bound: working sets above the ~3.3 GB cap caused repeated ~600 ms asset switches, and even the best chunked FP16 setup reached only ~1.15 tok/s. The 2×13 + 4-bit group32 design brought decoder + `lm_head` to ~3.1 GB of `main.mlirb` and removed that switch tax in the isolated bench; spec32 later reached 37.5–37.9 tok/s on the historical short clip and 37.0 tok/s on `fr_long_24` in v5. These are different clips and protocols, not a controlled before/after comparison ([historical measurements](docs/archive/PALETTIZATION-2026-12-24.md), [v5 data](benchmarks/release/gpu-vs-ane-v5/summary.json)).

See [ARCHITECTURE.md](docs/current/ARCHITECTURE.md) for runtime invariants and asset verification. To re-export the `.aimodel` bundles from the original Mistral checkpoint instead of downloading them, start with [`export/`](export/) and the pinned source revision above.

## Known limitations

- Offline research preview; no incremental microphone streaming, `launchd` service, or polished end-user CLI.
- Do not run concurrent ANE loads or benchmarks.
- Child max RSS does not capture all unified ANE memory; the measured process values are reported above.
- Temporary MPSGraph directories can remain after a process exits; see [OPERATIONS.md](docs/current/OPERATIONS.md) for safe cleanup and cache recovery.
- Same-machine clean-room validation is not independent validation on a different Mac.
- `encoder3000` was SHA256-verified but not cold-recompiled in the v0.1.0 clean-room pass; see the [validation limits](docs/current/CLEANROOM.md#limits).

## Tests and reproduction

```bash
"$VOXTRAL_PYTHON" -B -m unittest discover -s tests -t . -v
```

The development suite reports **191/191 tests passing**. It covers pure logic, fake runners, wrappers, manifests, mocked HF downloads, benchmark protocols, and `powermetrics` capture/validation. Two corpus-dependent tests skip cleanly when their optional local corpora are absent; fake-runner tests do not replace real ANE inference.

The **v0.1.0** fresh-clone/fresh-venv functional clean-room passed: exact-lock installation, 19/19 verified HF files, short and long-VAD transcription, explicit cold recompilation of four bundles, and 191/191 tests with no skips. See the [historical v0.1.0 clean-room report](docs/current/CLEANROOM.md). v0.1.2 translates remaining notices, reports, and CLI/code messages to English and removes pre-release scratch/wrapper scripts with no algorithmic or model-bundle changes, and claims no new clean-room transcription or performance measurement; its release checks are the offline test suite and package builds.

To reproduce performance measurements, follow the sequential protocol and machine preflight in [BENCHMARK.md](docs/current/BENCHMARK.md). A future optimized MLX comparison would be a useful separate baseline; it is not part of this release.

## Documentation and license

- [Model card](docs/current/MODEL-CARD.md)
- [Clean-room validation](docs/current/CLEANROOM.md)
- [Architecture](docs/current/ARCHITECTURE.md)
- [Operations and hygiene](docs/current/OPERATIONS.md)
- [Benchmark protocol](docs/current/BENCHMARK.md)
- [Historical reports](docs/archive/README.md)

Original code is **Apache-2.0**; see `LICENSE` and `NOTICE`. The source model is attributed to **Mistral AI**. Apple components remain **BSD-3-Clause**, and adapted kmeans1d code remains **MIT**; their licenses are preserved in `licenses/`. This independent community project is not endorsed or sponsored by Mistral AI or Apple.
