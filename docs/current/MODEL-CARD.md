---
license: apache-2.0
library_name: coreai
pipeline_tag: automatic-speech-recognition
base_model: mistralai/Voxtral-Mini-4B-Realtime-2602
language:
  - en
  - fr
  - es
  - de
  - ru
  - zh
  - ja
  - it
  - pt
  - nl
  - ar
  - hi
  - ko
tags:
  - audio
  - automatic-speech-recognition
  - streaming
  - apple-neural-engine
  - coreai
  - palettization
---

# Voxtral Mini 4B Realtime — Apple Neural Engine

**Real-time, local speech-to-text on your Mac's Apple Neural Engine — powered by Mistral's Voxtral Mini 4B Realtime.**

Speak into your microphone in any of Voxtral's **13 supported languages** (even switching mid-sentence) and watch words stream live on-device with **no cloud, no GPU load, and ~2 W of system power**.

**[Code & Quick Start (GitHub)](https://github.com/wittgensteinien/voxtral-ane)** · **[Streaming Deep Dive](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/STREAMING.md)** · **[Source Model](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)** · **[Benchmarks](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/summary.md)**

---

## Why run Voxtral on the Apple Neural Engine?

Running a 4-billion-parameter speech model locally on Mac with PyTorch MPS ties up the GPU at 60%+ utilization, pulls ~7 W, and still runs slower than real time on an M1 Pro.

Porting **Voxtral Mini 4B Realtime** to Apple's **Core AI** runtime moves inference onto the dedicated **Apple Neural Engine (ANE)**:

- **True live streaming** — words appear incrementally as you speak (~76 ms per 80 ms audio step on an M1 Pro, `< 1.0×` real time), not delayed chunks stitched together after the fact.
- **Up to 4.56× faster offline transcription** — transcribe recorded audio in half its duration while cutting estimated system energy per run by **~92%**.
- **GPU stays free, Mac stays cool** — GPU utilization drops from ~60% to **< 0.2%**, and total system power drops from **~7 W to ~2 W**.
- **Multilingual & 100% local** — supports Mistral's 13 languages (English, French, Spanish, German, Italian, Portuguese, Dutch, Arabic, Hindi, Russian, Chinese, Japanese, Korean; our local validation benchmarks below cover French and English).

![Offline transcription speed comparison: PyTorch MPS FP16 vs Apple Neural Engine](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4/resolve/v0.2.0/assets/benchmark-wall-time.png)

---

## Results at a glance

Measured on a **MacBook Pro M1 Pro (32 GB, macOS 27.2.1)**:

### Live streaming (real time)

| Test | Accuracy | Speed (per 80 ms audio step) |
|---|---|---|
| **Bilingual microphone speech** (38 s FR → EN) | **1.3% WER** (1 word off in 77) | **75.9 ms median** / 77.6 ms p95 (`0.95×` real time) |
| **40 FLEURS clips** (20 French + 20 English) | **5.8% median WER** (vs 7.7% PyTorch FP16); **32/40 clips** match or beat FP16 | **76.1 ms median** / 76.9 ms p95 on spoken tokens |

### Offline file transcription (vs PyTorch MPS FP16)

| Clip | PyTorch MPS FP16 | ANE (fast mode) | Speedup | System power (GPU %) | Energy saved |
|---|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 22.9 s | **6.5 s** | **3.51×** | 6.65 W (64%) → **2.11 W (0.2%)** | **−91.2%** |
| `fr_long_24` (24.8 s) | 56.6 s | **12.4 s** | **4.56×** | 7.25 W (59%) → **2.33 W (0.1%)** | **−93.1%** |
| `en_long_58` (58.1 s) | 149.9 s | **39.0 s** | **3.84×** | 6.92 W (56%) → **1.97 W (0.03%)** | **−92.3%** |

*Ground-truth WER matched PyTorch FP16 on all three clips (`0% / 4.48% / 0.68%`). Power figures are `powermetrics` system estimates over the active run windows ([raw report](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md)).*

---

## Quick start

**Requirements:** Apple Silicon Mac, **macOS 27+**, Python 3.11, [uv](https://docs.astral.sh/uv/), and `ffmpeg` (for live microphone capture).

### 1. Install the runtime

```bash
git clone https://github.com/wittgensteinien/voxtral-ane.git
cd voxtral-ane
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
export USE_OS_COREAI=1
export VOXTRAL_PYTHON="$PWD/.venv/bin/python"
```

### 2. Live microphone streaming (3.04 GiB download)

Download only the streaming profile (`17` verified files, `3.04 GiB`) and start talking:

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

# Live microphone -> real-time ANE transcription (Ctrl-C drains and exits)
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

Or stream a 16 kHz mono WAV file in 80 ms increments:

```bash
"$VOXTRAL_PYTHON" runtime/streaming_transcribe.py \
  --snapshot "$SNAPSHOT" \
  --wav "$PWD/audio.wav" \
  --warmup
```

### 3. Offline file transcription (6.63 GiB download)

For batch files or long recordings with automatic silence-based VAD chunking, download `subset="offline"` (or omit `subset` to download both profiles, `9.67 GiB` total):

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
```

*First run compiles the Core AI models for your specific Mac (a few minutes once, cached locally afterward).*

---

## Repository contents

This repository packages two verified profiles — **streaming** (`3.04 GiB`) and **offline** (`6.63 GiB`) — sharing the same tokenizer and config files (`32` manifested files across `9` `.aimodel` bundles):

| Path | Profile | Role |
|---|---|---|
| `streaming/encoder/encoder.aimodel` | `streaming` | Stateful 4-bit streaming audio encoder (80 ms steps) |
| `streaming/decoder/chunk0/decoder.aimodel` | `streaming` | Streaming decoder layers 0–12 (targeted 4-bit / 6-bit mixed precision) |
| `streaming/decoder/chunk1/decoder.aimodel` | `streaming` | Streaming decoder layers 13–25 (targeted 4-bit / 6-bit mixed precision) |
| `streaming/lmhead/lmhead.aimodel` | `streaming` | 4-bit language head on ANE |
| `streaming/embed_tokens.fp16.npy` | `streaming` | Exact FP16 token embeddings, memory-mapped on CPU (~0.02 ms/step) |
| `pal4/chunk0/decoder.aimodel` | `offline` | Offline decoder layers 0–12 (4-bit LUT) |
| `pal4/chunk1/decoder.aimodel` | `offline` | Offline decoder layers 13–25 (4-bit LUT) |
| `lmhead/lmhead.aimodel` | `offline` | Offline FP16 language head on ANE |
| `encoder1600/encoder.aimodel` | `offline` | Offline FP16 audio encoder (short clips & VAD slices, up to ~10.5 s) |
| `encoder3000/encoder.aimodel` | `offline` | Offline FP16 audio encoder (direct mode up to ~25 s) |
| `tekken.json`, `config.json`, `processor_config.json`, `generation_config.json` | shared | Tokenizer and model configuration |
| `manifest.json`, `manifest.sha256` | shared | Cryptographic size & SHA256 verification manifest |

Each `.aimodel` is a directory containing `metadata.json`, `main.mlirb`, and `main.hash`. Machine-specific compiled caches are not distributed. To re-export everything yourself from Mistral's weights, see [`export/`](https://github.com/wittgensteinien/voxtral-ane/tree/v0.2.0/export).

---

## Integrity, provenance & limitations

- **Pinned `manifest.json` SHA256 (`v0.2.0`)**: `8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af`
- **Source model**: [`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) at revision `8160ae27f7475eb76809dc4ac296817a05fc60e8` (**Apache-2.0**, attribution Mistral AI).
- **Validated setup**: MacBook Pro M1 Pro (32 GB, macOS 27.2.1), Python 3.11.14, `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0`, `torch==2.9.0`, `transformers==5.12.1`, `mistral-common==1.13.1`.
- **Limitations**:
  - Validated on M1 Pro / macOS 27.2.1; other Apple Silicon chips and macOS builds are untested.
  - Streaming mode uses a ~41-second rolling attention window (512 tokens) and up to ~11 minutes of continuous positional encoding per session. Use offline VAD mode for arbitrarily long recordings.
  - On very quiet or abrupt clip starts, Voxtral's wait-vs-speak threshold can occasionally remain silent (1/40 FLEURS clips; PyTorch FP16 was silent on 2/40).
  - Avoid running concurrent ANE workloads. See [STREAMING.md](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/STREAMING.md#limitations) and [OPERATIONS.md](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/OPERATIONS.md) for details.

## License

- Source model: **Voxtral Mini 4B Realtime** by **Mistral AI** (**Apache-2.0**).
- Original code: **Apache-2.0** ([`wittgensteinien/voxtral-ane`](https://github.com/wittgensteinien/voxtral-ane)).
- Third-party notices: Apple Core AI components (**BSD-3-Clause**) and adapted `kmeans1d` code (**MIT**) are preserved in `licenses/`.

*Independent community project — not affiliated with, endorsed by, or sponsored by Mistral AI or Apple.*
