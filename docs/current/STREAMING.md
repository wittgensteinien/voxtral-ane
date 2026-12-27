# Real-time Streaming on the Apple Neural Engine (v0.2.0)

This document describes the genuine incremental streaming pipeline introduced in **v0.2.0**: live microphone or chunked WAV audio → incremental mel framing → stateful ANE encoder → 2-chunk stateful ANE decoder + CPU FP16 embeddings → ANE `lm_head` → token-by-token text output.

Every emitted token corresponds to real incoming audio (80 ms per step, matching Mistral's 6-token / 480 ms delay contract). This is not offline windowed transcription.

## Summary of validated results (M1 Pro, macOS 27.2.1)

- **Bilingual live-mic replay (`38 s` FR→EN, 484 emissions)** via `runtime/streaming_transcribe.py --snapshot`:
  - **1.30% WER / 0.90% CER** (1 word difference out of 77; French half 100% exact).
  - **75.94 ms median / 77.55 ms p95** per 80 ms audio step (**0.95× real-time**, ANE-only, no GPU fallback).
  - Breakdown: encoder `28.74 ms`, decoder + `lm_head` + CPU FP16 embed `46.54 ms`, mel `0.44 ms`, detokenize `0.10 ms`.
- **40-clip FLEURS streaming validation** (`20 FR + 20 EN`, single continuous process, 4,463 steady steps, zero crashes):
  - **32/40 clips equal or better WER than offline HF MPS FP16** (`6` better, `26` equal, `8` worse — down from `14` worse on uniform 4-bit `group32`).
  - **22/40 exact normalized text matches vs HF** (up from `17/40`), **12/40 exact truth matches** (`0%` WER, tying HF's `12/40`).
  - **5.81% median WER** across all 40 clips and across the 38 non-empty HF clips (vs `9.72%` / `7.67%` for HF MPS FP16).
  - **+0.12 pp mean ΔWER vs HF FP16** across the 37 clips where neither system was empty; `+2.42 pp` across all 38 non-empty HF clips because 1 short clip (`gen_en_14`) remained in `WAIT` (see [Limitations](#limitations)).
  - Non-empty token latency: **76.06 ms median / 76.92 ms p95** (`8` steps `>80 ms` out of `1,024`).
  - Memory stability: process `IOSurface` count remained completely flat at **47 → 47 → 47 → 47 → 47** across all 40 clips (~9 min continuous).

## Quick start

### 1. Download and verify the streaming bundle (~3.04 GiB)

Using `subset="streaming"` downloads only the root config/tokenizer files plus `streaming/*` (`17` files, `3.04 GiB`) while still pinning and verifying the full release `manifest.json` SHA256:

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

### 2. Live microphone transcription

Requires `ffmpeg` on `PATH` (for AVFoundation mono 16 kHz capture; grant macOS microphone permission to your terminal app):

```bash
# Optional: list AVFoundation audio devices
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --list-devices

# Start real-time microphone transcription (Ctrl-C drains right padding and exits cleanly)
"$VOXTRAL_PYTHON" runtime/streaming_micro.py --snapshot "$SNAPSHOT"
```

Optional flags: `--device <index-or-name>`, `--show-timing`, `--record-wav ./mic.wav`, `--output-dir ./mic-out`.

### 3. Chunked WAV streaming replay

Play a 16 kHz mono WAV in 80 ms (`1280`-sample) increments through the exact same live pipeline:

```bash
"$VOXTRAL_PYTHON" runtime/streaming_transcribe.py \
  --snapshot "$SNAPSHOT" \
  --wav "$PWD/audio.wav" \
  --warmup \
  --output-dir "$PWD/streaming-out"
```

## Architecture and engineering notes

### Four-asset ANE residency budget

To stay resident on the M1 Pro ANE without ~600–1,200 ms asset-eviction thrashing across the 4 loaded models per step, every bundle is sized to fit under the empirical residency ceiling (`~1,672–1,736 MiB` for `chunk0 + chunk1` alongside encoder and `lm_head`):

| Bundle | Size (`main.mlirb` / file) | Quantization & contract |
|---|---:|---|
| `streaming/encoder/encoder.aimodel` | 478 MiB | 32L stateful encoder, 4-bit `group32`, `encode_prefill` (312 mel) + `encode_step` (8 mel), 756-slot KV ring (`window=750`) |
| `streaming/decoder/chunk0/decoder.aimodel` | 836 MiB | Layers 0–12, `mixed_down_kv6_p4g4`, `extend_520_8`, 8,192 absolute RoPE table, `MaxAbsRMSNorm`, no `embedding_table` |
| `streaming/decoder/chunk1/decoder.aimodel` | 836 MiB | Layers 13–25, `mixed_down_kv6_p4g4`, `extend_520_8`, 8,192 absolute RoPE table, `MaxAbsRMSNorm`, final norm |
| `streaming/lmhead/lmhead.aimodel` | 192 MiB | 4-bit `group32` `q1` LM head |
| `streaming/embed_tokens.fp16.npy` | 768 MiB | Exact FP16 token embedding table (`131072 × 3072`), memory-mapped on CPU (~0.02 ms/step) |

### Why `mixed_down_kv6_p4g4` + CPU FP16 embeddings

1. **Offloading `embedding_table` to CPU FP16** removes a 384 MiB unused IOSurface input from `extend_520_8`, removes the `gather_embeddings_8` ANE call, and eliminates 4.68% L2 embedding quantization error at ~0.02 ms/step.
2. **Targeted mixed precision (`mixed_down_kv6_p4g4`)**:
   - Uniform 4-bit `group32` (`pal4`) produced **33.7%** average relative L2 error on the final decoder hidden state across 7 hard FLEURS divergence positions, causing cold-start word corruptions (such as `gen_fr_14` `"Mishukurashu"` and `gen_en_03` `"Tabitha's juice"`).
   - Promoting only the GQA `k_proj` / `v_proj` matrices (4× smaller than `q`/`o` due to 8 KV heads vs 32 Q heads) and `mlp.down_proj` to **6-bit `group64`**, while tightening remaining weights to **4-bit `group4`**, cuts average hidden-state L2 error from **33.7% → 9.7%** for `+219 MiB` total — staying strictly under the M1 Pro ANE residency cliff.

### Core AI Python `IOSurface` leak workaround (`runtime/coreai_call.py`)

In `coreai-core==1.0.0b3`, awaiting `InferenceFunction.__call__` leaves the internal `_asyncio.Future` retaining the raw output `dict`, which keeps every output `_NDArray` and backing `IOSurface` alive until process exit (growing by ~2 IOSurfaces per call and aborting with `SIGTRAP` after ~3,200 steps / ~4 min).

`runtime/coreai_call.py` invokes `fn._function(...)` directly, wraps the returned `_NDArray` handles, and calls `raw_results.clear()` in a `finally` block. In a 2,000-call stress test and across the 40-clip FLEURS campaign (4,463 steps), `IOSurface` count remained completely flat (`48` and `47` respectively).

## Re-exporting streaming bundles from source

With `models/Voxtral-Mini-4B-Realtime-2602` at the pinned Mistral revision:

```bash
# 1. Streaming encoder
"$VOXTRAL_PYTHON" export/export_voxtral_streaming_encoder.py \
  --prefill-mel 312 --palettize 4bit_weight_palettized_group32 \
  --out ./out/streaming/encoder

# 2. Streaming decoder chunks (mixed_down_kv6_p4g4, no embedded table)
"$VOXTRAL_PYTHON" export/export_voxtral_streaming_decoder_noembed.py \
  --layers 13 --layer-offset 0 --context 520 --query-len 8 --rope-positions 8192 \
  --palettize mixed_down_kv6_p4g4 --no-final-norm --minimal-entrypoints \
  --out ./out/streaming/decoder/chunk0

"$VOXTRAL_PYTHON" export/export_voxtral_streaming_decoder_noembed.py \
  --layers 13 --layer-offset 13 --context 520 --query-len 8 --rope-positions 8192 \
  --palettize mixed_down_kv6_p4g4 --minimal-entrypoints \
  --out ./out/streaming/decoder/chunk1
```

## Limitations

- **Sliding 512-token decoder history**: the streaming decoder uses a 520-slot KV ring (`512` useful tokens ≈ 41 s of rolling context + `8` guard slots for static-`q8` writes) with an 8,192-position absolute RoPE table (~10.9 min continuous stream before RoPE table exhaustion). This is shorter than HF's full 8,192-token KV window.
- **Cold-start `WAIT/TEXT` threshold (`gen_en_14`)**: Voxtral switches from `[STREAMING_PAD]` (`32`) to `[TEXT]` (`33`) on a single token decision. On `gen_en_14`, even HF FP16 has only a `0.48` logit margin at onset (and HF itself outputs empty on `gen_en_04` and `gen_en_08`); ANE `mixed_down_kv6_p4g4` sits `0.14–0.22` logit on the `WAIT` side on `gen_en_14`, leaving that clip empty.
- **Occasional latency spikes on `WAIT` tokens**: while spoken (non-empty) token p95 is `76.92 ms` (`8/1024 > 80 ms`) and the 38 s live-mic replay p95 is `77.55 ms`, the 9-minute 40-clip batch showed occasional ~700 ms OS/ANE jitter spikes during `WAIT` tokens (overall steady p95 `84.31 ms`).
- **Hardware coverage**: validated on a MacBook Pro M1 Pro (32 GB, macOS 27.2.1). Other Apple Silicon chips and macOS builds are untested.
