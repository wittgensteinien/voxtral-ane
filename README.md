# Voxtral ANE

**Real-time, local speech-to-text on your Mac's Apple Neural Engine — powered by Mistral's Voxtral Mini 4B Realtime.**

Speak into your microphone in any of Voxtral's **13 supported languages** (even switching mid-sentence) and watch words stream live on-device with **no cloud, no GPU load, and ≈2 W of system power**.

**[Pre-built Models (Hugging Face)](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4)** · **[Post-Mortem & Parakeet Benchmark](docs/current/POST-MORTEM.md)** · **[Streaming Deep Dive](docs/current/STREAMING.md)** · **[Benchmarks](benchmarks/release/gpu-vs-ane-v5/summary.md)** · **[Model Card](docs/current/MODEL-CARD.md)**

> [!NOTE]
> **Project status (`v0.2.0` — research reference & post-mortem):** Before building a Mac dictation app or local STT server on top of `voxtral-ane`, we ran an honest head-to-head benchmark against **Parakeet TDT 0.6B v3 on ANE (FluidAudio / CoreML)**. For most local Mac speech-to-text use cases (batch transcription, dictation, European languages), Parakeet wins decisively (**43×–63× faster offline**, **7× smaller**, **5.96% vs 12.16% corpus WER** on 40 FLEURS FR+EN clips). Read the **[Post-Mortem](docs/current/POST-MORTEM.md)** and **[full Parakeet vs Voxtral benchmark](benchmarks/release/parakeet-vs-voxtral/summary.md)** for the complete data, where Voxtral still has an edge (true `480 ms` causal streaming, non-EU languages, LLM prior/ITN), and the Apple Core AI / ANE lessons learned.

---

## Why run Voxtral on the Apple Neural Engine?

Running a 4-billion-parameter speech model locally on Mac usually means tying up the GPU at 60%+ utilization, pulling about 7 W, and still running slower than real time on an M1 Pro.

Every Apple Silicon Mac already has a dedicated **Apple Neural Engine (ANE)** built for low-power neural inference, yet most local speech tools leave it idle. By porting Mistral's **Voxtral Mini 4B Realtime** to Apple's **Core AI** framework, this project unlocks:

- **True live streaming** — words appear incrementally as you speak (≈76 ms per 80 ms audio step on an M1 Pro, `< 1.0×` real time), not delayed chunks stitched together after the fact.
- **Up to 4.56× faster offline transcription** — transcribe audio files in half their duration, using **≈92% less system energy** than PyTorch MPS FP16.
- **Your GPU stays free and your Mac stays cool** — GPU utilization drops from ≈60% to **< 0.2%**, and total system power drops from **≈7 W to ≈2 W**.
- **100% private, multilingual & local** — supports Mistral's full 13-language set (English, French, Spanish, German, Italian, Portuguese, Dutch, Arabic, Hindi, Russian, Chinese, Japanese, Korean; benchmarked below on French and English) with cryptographically verified downloads from Hugging Face.

![Offline transcription speed comparison: PyTorch MPS FP16 vs Apple Neural Engine](docs/assets/benchmark-wall-time.png)

*Time to transcribe three benchmark clips on an M1 Pro (lower is better). ANE fast mode runs **3.51× / 4.56× / 3.84× faster** than PyTorch MPS FP16. [Full benchmark data](benchmarks/release/gpu-vs-ane-v5/summary.md).*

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

*Ground-truth WER matched PyTorch FP16 on all three clips (`0% / 4.48% / 0.68%`). Power figures are `powermetrics` system estimates over the active run windows ([methodology & raw data](benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md)).*

---

## Quick start

**Requirements:** Apple Silicon Mac, **macOS 27+**, Python 3.11, [uv](https://docs.astral.sh/uv/), and `ffmpeg` (for live microphone capture).

### 1. Install

```bash
git clone https://github.com/wittgensteinien/voxtral-ane.git
cd voxtral-ane
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
export USE_OS_COREAI=1
export VOXTRAL_PYTHON="$PWD/.venv/bin/python"
```

### 2. Download the streaming models (3.04 GiB)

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

*Every downloaded file is verified against a pinned SHA256 manifest. The first run compiles the Core AI graphs for your specific Mac (this takes a few minutes once and is cached locally afterward).*

### 3. Transcribe live from your microphone

```bash
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

Speak naturally — press `Ctrl-C` when done to flush the final words. Pass `--list-devices` or `--device <name>` to pick a specific microphone.

To stream an existing **16 kHz mono WAV** file in 80 ms increments:

```bash
"$VOXTRAL_PYTHON" runtime/streaming_transcribe.py \
  --snapshot "$SNAPSHOT" \
  --wav "$PWD/audio.wav" \
  --warmup
```

### Offline mode (batch files & long recordings)

For maximum throughput on recorded audio (with automatic silence-based VAD chunking for long files), download the offline bundle (`subset="offline"`, 6.63 GiB) and run:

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

---

## How it works

Getting a 4B multimodal streaming model to stay fast and accurate on the Apple Neural Engine required solving a few hardware-specific constraints:

- **Fitting inside ANE memory residency**: Loading too many gigabytes of weights onto the ANE triggers 600–1,200 ms asset evictions on every token. Splitting the 26-layer decoder into two 13-layer chunks and moving the token embedding table to a memory-mapped FP16 lookup on CPU (≈0.02 ms/step) keeps all four streaming models permanently resident on the ANE.
- **Targeted mixed precision (4-bit / 6-bit)**: Uniform 4-bit quantization degraded early-sentence transcription quality. Keeping the highest-leverage weights (attention K/V projections and MLP down-projections) at 6-bit and the rest at fine-grained 4-bit restores near-FP16 accuracy while staying inside the residency budget.
- **Speculative decoding for offline files**: In offline mode, predicting draft tokens in parallel lifts throughput by an additional 1.55×–1.76× over standard greedy ANE decoding with zero accuracy loss on the benchmark clips.
- **Long-session stability**: Includes a clean workaround for an output-buffer retention leak in the Core AI Python runtime so live microphone sessions run indefinitely without memory growth.

Want the full technical breakdown, ablation tables, or export scripts to build the models yourself from Mistral's checkpoint? See [STREAMING.md](docs/current/STREAMING.md), [ARCHITECTURE.md](docs/current/ARCHITECTURE.md), and [`export/`](export/).

---

## Current status & limitations

- **Hardware**: Validated on a **MacBook Pro M1 Pro (32 GB, macOS 27.2.1)**. Other Apple Silicon chips and macOS builds should work conceptually but have not been tested yet.
- **Rolling context in streaming mode**: Live streaming maintains an ≈41-second sliding attention window (512 tokens) and up to ≈11 minutes of continuous positional encoding per session. For arbitrarily long recordings, use the offline VAD workflow in the [Model Card](docs/current/MODEL-CARD.md).
- **Edge cases**: On very quiet or abrupt clip starts, Voxtral's wait-vs-speak threshold can occasionally stay silent (observed on 1 of 40 FLEURS clips; PyTorch FP16 was silent on 2 of 40).
- **Single-process ANE use**: Avoid running multiple ANE workloads concurrently. See [OPERATIONS.md](docs/current/OPERATIONS.md) for cache and temp-directory hygiene.

---

## Documentation & tests

- [Post-Mortem & Parakeet TDT v3 comparison](docs/current/POST-MORTEM.md) ([full benchmark data](benchmarks/release/parakeet-vs-voxtral/summary.md))
- [Streaming guide & validation](docs/current/STREAMING.md)
- [Model card & Hugging Face bundle details](docs/current/MODEL-CARD.md)
- [Architecture & runtime invariants](docs/current/ARCHITECTURE.md)
- [Benchmark protocol & raw data](docs/current/BENCHMARK.md)
- [Operations & cache hygiene](docs/current/OPERATIONS.md)

Run the test suite (228 tests):

```bash
"$VOXTRAL_PYTHON" -B -m unittest discover -s tests -t . -v
```

---

## License & attribution

- Original code: **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
- Source model: [**Mistral Voxtral Mini 4B Realtime**](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) (**Apache-2.0**, attributed to Mistral AI).
- Third-party notices: Apple Core AI components (**BSD-3-Clause**) and adapted `kmeans1d` code (**MIT**) are preserved in [`licenses/`](licenses/).

*Independent community project — not affiliated with, endorsed by, or sponsored by Mistral AI or Apple.*
