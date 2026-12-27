---
license: apache-2.0
library_name: coreai
pipeline_tag: automatic-speech-recognition
base_model: mistralai/Voxtral-Mini-4B-Realtime-2602
tags:
  - audio
  - automatic-speech-recognition
  - streaming
  - apple-neural-engine
  - coreai
  - palettization
---

# Voxtral-Mini-4B-Realtime-2602-ANE-pal4

Run Mistral's **Voxtral Mini 4B Realtime** locally on the **Apple Neural Engine (ANE)** — both **real-time incremental streaming (76 ms/step)** and **offline batch transcription (up to 4.56× faster and −93.13% system energy vs PyTorch MPS FP16)**.

Real-time incremental streaming · Offline spec32 · Apple Core AI · Apache-2.0

**[Code and usage](https://github.com/wittgensteinien/voxtral-ane)** · **[Streaming guide](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/STREAMING.md)** · **[Source model](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)** · **[Offline benchmark report](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/summary.md)**

> **Research preview v0.2.0.** Validated on a MacBook Pro **M1 Pro, 32 GB, macOS 27.2.1**. Other Macs and macOS versions are not guaranteed. This independent community project is not affiliated with, endorsed by, or sponsored by Mistral AI or Apple.

**What's new in v0.2.0:** adds the genuine incremental **real-time ANE streaming** bundle under `streaming/` (`3.04 GiB`, downloadable standalone with `subset="streaming"`): stateful 4-bit streaming encoder, mixed 6-bit/4-bit streaming decoder (`mixed_down_kv6_p4g4`, `MaxAbsRMSNorm`, 8,192 RoPE, 520-slot KV ring), 4-bit `q1` `lm_head`, and exact CPU-mmapped FP16 token embeddings. All `19` offline v0.1.x files remain byte-identical.

![Median hot wall time comparing HF MPS FP16 with ANE greedy and ANE spec32](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4/resolve/v0.2.0/assets/benchmark-wall-time.png)

## Model provenance

- Source model: [`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
- Frozen source revision: `8160ae27f7475eb76809dc4ac296817a05fc60e8`
- Source model license: **Apache-2.0**, attribution **Mistral AI**
- Code: [`wittgensteinien/voxtral-ane`](https://github.com/wittgensteinien/voxtral-ane), **Apache-2.0**
- Apple components retain **BSD-3-Clause**; adapted kmeans1d code retains **MIT**

The Voxtral name is used only to identify the source model. Trademarks and distinctive signs remain the property of their respective owners.

## Repository contents

| Path | Profile | Role |
|---|---|---|
| `streaming/encoder/encoder.aimodel` | `streaming` | 32L stateful streaming encoder, 4-bit `group32`, `encode_prefill` (312 mel) + `encode_step` (8 mel) |
| `streaming/decoder/chunk0/decoder.aimodel` | `streaming` | Streaming decoder layers 0–12, `mixed_down_kv6_p4g4` (`k/v/down` 6-bit `g64`, rest 4-bit `g4`) |
| `streaming/decoder/chunk1/decoder.aimodel` | `streaming` | Streaming decoder layers 13–25, `mixed_down_kv6_p4g4`, final `MaxAbsRMSNorm` |
| `streaming/lmhead/lmhead.aimodel` | `streaming` | 4-bit `group32` `q1` LM head on ANE |
| `streaming/embed_tokens.fp16.npy` | `streaming` | Exact FP16 token embeddings (`131072 × 3072`), memory-mapped on CPU |
| `pal4/chunk0/decoder.aimodel` | `offline` | Offline decoder layers 0–12, 4-bit LUT `group32` |
| `pal4/chunk1/decoder.aimodel` | `offline` | Offline decoder layers 13–25, 4-bit LUT `group32` |
| `lmhead/lmhead.aimodel` | `offline` | Offline FP16 language head on ANE |
| `encoder1600/encoder.aimodel` | `offline` | Offline FP16 audio encoder for short clips and VAD slices |
| `encoder3000/encoder.aimodel` | `offline` | Offline FP16 audio encoder for longer direct mode |
| `tekken.json` | shared | Mistral tokenizer |
| `config.json` | shared | Source model configuration |
| `processor_config.json` | shared | Audio/text processor configuration |
| `generation_config.json` | shared | Generation configuration |
| `manifest.json` | shared | Size and SHA256 of every manifested file, versions, and provenance |
| `manifest.sha256` | shared | Manifest digest to pin during download |
| `assets/benchmark-wall-time.png` | docs | Chart generated from the validated offline v5 results |

Each `.aimodel` is a **directory** containing `metadata.json`, `main.mlirb`, and `main.hash`. The machine-dependent compiled cache is not published. The v0.2.0 manifest covers **32** model/configuration files in **9** complete `.aimodel` bundles (`3.04 GiB` streaming subset, `6.63 GiB` offline subset, `9.67 GiB` combined); this Model Card and the chart are documentation artifacts outside that manifest.

## Integrity and provenance

SHA256 of the v0.2.0 `manifest.json`:

```text
8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af
```

The loader downloads `manifest.json` first, verifies its pinned SHA256, then downloads only declared files (optionally filtered by `subset="streaming"` or `subset="offline"`) and verifies every size and SHA256. It rejects incomplete bundles, undeclared files inside an `.aimodel`, and any manifest change between download phases.

Offline benchmark metadata copied from the validated v5 summary:

- Schema: `bench-gpu-vs-ane/5`
- Campaign timestamp: `2026-12-25T17:34:27+00:00`
- Benchmark source-tree SHA256: `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e`
- `summary.json` SHA256: `1a20f1ad8602c679c2e9e64ab62999d201251c9d9d2f7660c6460dae71674d78`
- `release_metrics_complete=true`
- `powermetrics_validated=true`

## Validated environment

- MacBook Pro **M1 Pro, 32 GB**, macOS **27.2.1**
- Python **3.11.14**
- `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0`
- Apple `coreai-models` `python/` subproject at `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`
- `torch==2.9.0`, `transformers==5.12.1`, `mistral-common==1.13.1`
- `huggingface-hub==1.27.0`, `numpy==2.3.5`, `soundfile==0.14.0`, `safetensors==0.7.0`
- `ninja==1.13.2` on `PATH` for export steps; `ffmpeg` on `PATH` for live microphone capture

Allow additional disk space for the virtual environment, machine-specific Core AI compilation cache, and temporary MPSGraph files. First ANE compilation can take several minutes.

## Quick start — real-time streaming (3.04 GiB)

From a fresh clone of the code repository:

```bash
git clone https://github.com/wittgensteinien/voxtral-ane.git
cd voxtral-ane
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
export USE_OS_COREAI=1
export VOXTRAL_PYTHON="$PWD/.venv/bin/python"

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

# Live microphone -> real-time ANE transcription (Ctrl-C drains and exits)
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

Or stream a 16 kHz mono WAV in 80 ms increments:

```bash
"$VOXTRAL_PYTHON" runtime/streaming_transcribe.py \
  --snapshot "$SNAPSHOT" \
  --wav "$PWD/audio.wav" \
  --warmup
```

## Streaming validation results (v0.2.0)

- **Bilingual live-mic replay (`38 s` FR→EN, 484 emissions)**: **1.30% WER / 0.90% CER**, **75.94 ms median / 77.55 ms p95** per 80 ms step (`0.95×` real-time, ANE-only).
- **FLEURS 40 clips (20 FR + 20 EN, single process, 4,463 steps)**:
  - **32/40 clips equal or better WER than offline HF MPS FP16** (`6` better, `26` equal, `8` worse); **22/40** exact normalized matches vs HF; **12/40** exact truth matches (tying HF).
  - **5.81% median WER** (HF: `9.72%` all 40 / `7.67%` 38 non-empty HF).
  - **+0.12 pp mean ΔWER vs HF FP16** across the 37 clips where neither system was empty; `+2.42 pp` across 38 non-empty HF clips due to 1 short clip (`gen_en_14`) remaining in `WAIT` (see [STREAMING.md](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/STREAMING.md#limitations)).
  - Spoken (non-empty) token latency: **76.06 ms median / 76.92 ms p95** (`8/1024 > 80 ms`); overall steady p95 `84.31 ms` including occasional `WAIT`-token spikes.
  - Process `IOSurface` count remained flat at **47** across all 40 clips (~9 min continuous) via `runtime/coreai_call.py`.

## Quick start — offline transcription (6.63 GiB)

Download `subset="offline"` (or omit `subset` for both profiles), then run:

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

Stereo input is downmixed; a sampling rate other than 16 kHz is rejected. `encoder1600` covers short clips and VAD slices up to about 10.5 seconds. For direct offline inference up to about 25 seconds, substitute `encoder3000/encoder.aimodel` and `--t-mel 3000`. `--spec-draft -1` selects greedy decoding; `--spec-draft 32` is the release configuration.

To re-export the `.aimodel` bundles from the original Mistral checkpoint instead of downloading them, see [`export/`](https://github.com/wittgensteinien/voxtral-ane/tree/v0.2.0/export) and the pinned source revision above.

## Long audio with VAD (offline)

The VAD evaluator accepts an audio manifest. With `$SNAPSHOT` set as above:

```bash
"$VOXTRAL_PYTHON" eval/vad_chunk_validate.py \
  --manifest /path/to/audio-manifest.json \
  --names en_long_58 \
  --model-dir "$SNAPSHOT" \
  --encoder "$SNAPSHOT/encoder1600/encoder.aimodel" \
  --chunks "$SNAPSHOT/pal4/chunk0/decoder.aimodel" \
           "$SNAPSHOT/pal4/chunk1/decoder.aimodel" \
  --lm-head "$SNAPSHOT/lmhead/lmhead.aimodel" \
  --output-dir ./vad-out
```

Validated slicing parameters: 8.5 s target, 10.5 s maximum, 3 s minimum, 0.5 s overlap, relative −80 dB threshold, 250 ms minimum silence, 80 ms maximum gap, and 40 ms margin. Forced cuts are disabled by default.

## Offline v5 benchmark results

Protocol: official Mistral PyTorch **MPS FP16, non-quantized, greedy** baseline versus Core AI/ANE with a 4-bit group32 LUT decoder, FP16 encoders and `lm_head`. One warmup was ignored, followed by the median of three hot runs in the same process. All nine (config × clip) benchmarks ran strictly sequentially in isolated subprocesses, with no resumed runs. `preconditions_compliant=true`, `warnings=[]`, and `release_metrics_reasons=[]`.

| Case | HF MPS FP16 | ANE pal4 greedy | ANE pal4 spec32 | Greedy vs HF | Spec32 vs HF | Spec32 vs greedy |
|---|---:|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 22.868 s | 10.100 s | **6.514 s** | 2.26× | **3.51×** | 1.55× |
| `fr_long_24` (24.8 s) | 56.585 s | 21.850 s | **12.413 s** | 2.59× | **4.56×** | 1.76× |
| `en_long_58` (58.1 s) | 149.882 s | 65.522 s | **39.043 s** | 2.29× | **3.84×** | 1.68× |

Spec32 RTF: **0.610 / 0.501 / 0.672**. This is **offline** transcription, separate from the v0.2.0 incremental streaming path above. `en_long_58` also compares single-pass HF with an ANE VAD/chunking/fusion pipeline.

Child max RSS for spec32 ranged **2.19–4.62 GiB**, versus **9.62–9.63 GiB** for HF MPS FP16; ANE greedy reached **8.23 GiB** on `en_long_58`. These are per-process RSS values, not total unified ANE memory ([`summary.json`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/summary.json)).

WER against ground truth was identical between HF and both ANE decoding modes on these three cases: **0% / 4.48% / 0.68%**. `fr_long_24` has different ANE and HF text, with **4.35% WER ANE vs HF**. On `en_long_58`, normalized WER vs HF is zero, but VAD token IDs are not directly comparable with single-pass HF IDs.

Historical offline evaluation on 40 FLEURS clips before the release refactoring gave mean WER **13.8% for ANE pal4+spec32 versus 13.7% for HF MPS** (medians 7.9% and 9.7%). These historical figures do not establish general quality equivalence and are not mixed into the v5 table.

Reports: [`summary.md`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/summary.md) and [`powermetrics-release.md`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md).

### What the speedup does and does not attribute

This comparison measures **complete pipelines**: hardware, runtime, decoder palettization, and decoding strategy all differ. It does not isolate the ANE at equal precision and runtime. The greedy column separates the ANE pal4 pipeline without speculative decoding; the spec32-versus-greedy column shows the additional speculative-decoding contribution (**1.55× / 1.76× / 1.68×**).

See the [architecture rationale](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/ARCHITECTURE.md#why-these-choices) and [historical measurements](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/archive/PALETTIZATION-2026-12-24.md).

## Validated power and energy over absolute windows (offline v5)

The v5 release power report records `parsed=true`, `alignment_valid=true`, and nine validated (config × clip) runs. Independent revalidation from raw captures and receipt sidecars returned `release_power_metrics_validated=true`.

| Case | HF MPS W (GPU active) | ANE spec32 W (GPU active) | Energy/run HF → spec32 | Energy/run spec32 vs greedy |
|---|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 6.648 W (64.39%) | 2.107 W (0.18%) | 152.11 → 13.34 J (**−91.23%**) | −49.45% |
| `fr_long_24` (24.8 s) | 7.252 W (58.87%) | 2.329 W (0.07%) | 420.79 → 28.91 J (**−93.13%**) | −47.66% |
| `en_long_58` (58.1 s) | 6.921 W (55.69%) | 1.967 W (0.03%) | 997.84 → 77.31 J (**−92.25%**) | −46.84% |

Combined power fell **68.31% / 67.89% / 71.57%** for spec32 versus HF. Mean `ANE Power` for spec32 was **1.887 / 2.094 / 1.760 W**, versus nearly zero for HF. These signals strongly support execution being moved toward the ANE, but do not prove exclusive ANE execution.

**Limits:** powermetrics values are estimates; validation covers format and alignment, not metrological certification. Energy is combined system energy during hot windows, including CPU and background activity—not model-only energy or battery consumption.

## Software validation

- Development suite: **228 tests passing** (`skipped=1` when optional local audio corpora are absent).
- **Streaming v0.2.0:** validated on the 40-clip FLEURS corpus (4,463 steps, flat 47 IOSurfaces), the 38 s bilingual live-mic WAV replay via `--snapshot` (without `model.safetensors`), and a 2,000-call Core AI IOSurface stability stress test.
- **Historical v0.1.0 offline clean-room:** fresh-clone/fresh-venv at commit `58ea5c2b36b63121a527310319675ea86d333b02` (`19/19` verified HF files, short and long-VAD transcription, cold recompilation of 4 bundles, `191/191` tests with 0 skips). See [CLEANROOM.md](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/CLEANROOM.md).

## Intended use and limitations

- Intended for local ASR research and experimentation, not uncritically for production or safety-critical use.
- Streaming decoder uses a 512-token (~41 s) rolling KV window and 8,192-position RoPE table; 1/40 FLEURS clips (`gen_en_14`) stays in `WAIT`.
- Offline release protocol uses `ctx=512` and `max_new=1024`.
- Never run concurrent ANE loads or benchmarks.
- Temporary MPSGraph files can remain after process exit; use `tools/clean_ane_temps.sh` between campaigns.
- Same-machine validation is not independent validation on another Mac.

## License and attribution

The source model is **Voxtral Mini 4B Realtime by Mistral AI**, under **Apache-2.0**. Original project code is **Apache-2.0**; see `LICENSE` and `NOTICE` in the code repository. Apple BSD-3-Clause and kmeans1d MIT licenses are preserved in `licenses/`. This independent community project is not endorsed or sponsored by Mistral AI or Apple.
