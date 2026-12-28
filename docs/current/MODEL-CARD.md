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

Pre-built **Apple Core AI (`.aimodel`)** weights to run Mistral's **Voxtral Mini 4B Realtime** locally on the **Apple Neural Engine (ANE)** — both **real-time microphone streaming** and **fast offline transcription** across all **13 supported languages**, with **no cloud and < 0.2% GPU load**.

**[GitHub & Full Docs](https://github.com/wittgensteinien/voxtral-ane)** · **[Streaming Guide](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/docs/current/STREAMING.md)** · **[Source Model](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)** · **[Benchmarks](https://github.com/wittgensteinien/voxtral-ane/blob/v0.2.0/benchmarks/release/gpu-vs-ane-v5/summary.md)**

![Offline transcription speed comparison: PyTorch MPS FP16 vs Apple Neural Engine](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4/resolve/v0.2.0/assets/benchmark-wall-time.png)

## Highlights (MacBook Pro M1 Pro, macOS 27.2.1)

- **Real-time live streaming**: **76 ms/step** per 80 ms audio step (`0.95×` real time) — vs `162 ms/step` (`2.03×` slower than real time) on PyTorch MPS GPU. **1.3% WER** on bilingual mic speech; **5.8% median WER** across 40 FLEURS clips (32/40 matching or beating FP16).
- **Offline fast mode**: **3.51× to 4.56× faster** than PyTorch MPS FP16, cutting estimated system energy by **91–93%** (**≈2 W** and `< 0.2%` GPU vs **≈7 W** and `≈60%` GPU).
- **13 languages**: English, French, Spanish, German, Italian, Portuguese, Dutch, Arabic, Hindi, Russian, Chinese, Japanese, Korean (local benchmarks above cover French and English).

## Quick start

Requires Apple Silicon, **macOS 27+**, Python 3.11, [uv](https://docs.astral.sh/uv/), and `ffmpeg` (for live mic).

```bash
git clone https://github.com/wittgensteinien/voxtral-ane.git && cd voxtral-ane
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
export USE_OS_COREAI=1

# Download & verify the streaming bundle (3.04 GiB; use subset="offline" for batch mode)
export SNAPSHOT="$(
  .venv/bin/python - <<'PY'
from runtime.hf_assets import download_and_verify
print(download_and_verify(
    "wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4",
    revision="v0.2.0",
    manifest_sha256="8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af",
    subset="streaming",
).root)
PY
)"

# Live microphone transcription
.venv/bin/python runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

See the [GitHub README](https://github.com/wittgensteinien/voxtral-ane) for WAV streaming, offline VAD transcription, and re-export scripts.

## Repository contents

| Profile | Download size | Bundles |
|---|---:|---|
| **`streaming`** (`subset="streaming"`) | **3.04 GiB** | `streaming/encoder`, `streaming/decoder/chunk{0,1}` (mixed 4/6-bit), `streaming/lmhead`, `streaming/embed_tokens.fp16.npy` + shared tokenizer/configs |
| **`offline`** (`subset="offline"`) | **6.63 GiB** | `encoder1600`, `encoder3000`, `pal4/chunk{0,1}`, `lmhead` + shared tokenizer/configs |

- **Pinned `manifest.json` SHA256 (`v0.2.0`)**: `8728cb0dbd32cad6c8bb86aef8594bb12dd840cc3d3c215f87f3bb27e46f84af` (`32` verified files across `9` `.aimodel` bundles; machine-specific compiled caches are not distributed).
- **Provenance**: built from [`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (`8160ae27f7475eb76809dc4ac296817a05fc60e8`, **Apache-2.0**).
- **Notes**: validated on M1 Pro / macOS 27.2.1; streaming uses an ≈41 s rolling attention window (use offline VAD for long files); avoid concurrent ANE runs.
- **License**: **Apache-2.0** (source model attributed to Mistral AI; Apple Core AI BSD-3-Clause and `kmeans1d` MIT notices in `licenses/`). Independent community project, not affiliated with Mistral AI or Apple.
