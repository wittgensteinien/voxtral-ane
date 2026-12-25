# ANE architecture

## Reference source and environment

- Model: `mistralai/Voxtral-Mini-4B-Realtime-2602`.
- Revision: `8160ae27f7475eb76809dc4ac296817a05fc60e8`.
- Validated machine: MacBook Pro M1 Pro, 32 GB unified memory, macOS 27.2.1.
- Validated runtime: `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0`, `torch==2.9.0`, `transformers==5.12.1`.
- Apple recipes: `coreai-models` at commit `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`.

## Production assets

| Relative path in the HF snapshot | Role | Format |
|---|---|---|
| `encoder1600/encoder.aimodel` | Short clips and VAD slices | Core AI fully static, ANE-specialized |
| `encoder3000/encoder.aimodel` | Direct mode up to about 25 s | Core AI fully static, ANE-specialized |
| `pal4/chunk0/decoder.aimodel` | Decoder layers 0–12 | 4-bit `group32`, `lut_to_dense` |
| `pal4/chunk1/decoder.aimodel` | Decoder layers 13–25 | 4-bit `group32`, `lut_to_dense` |
| `lmhead/lmhead.aimodel` | Vocabulary projection | FP16 on ANE |

An `.aimodel` is a **directory**, not a single file. `main.hash` is a 32-byte binary file, not a hexadecimal digest. The distribution manifest covers every file in every bundle.

## Why these choices

The initial FP16 pipeline reached only ~0.48 tok/s. Its working sets exceeded the ~3.3 GB ANE residency cap, causing repeated ~600 ms asset switches; even the best chunked FP16 setup reached only ~1.15 tok/s. Splitting the 26-layer decoder into two 13-layer chunks and palettizing their weights to 4-bit group32 brought decoder + FP16 `lm_head` to 3,127,687,999 bytes (~3.1 GB) of `main.mlirb` and removed the old switch tax in the isolated bench.

With spec32, the historical 4.65 s clip then decoded at 37.5–37.9 tok/s; the v5 `fr_long_24` case measured 37.0 tok/s. These historical and v5 figures use different clips and protocols: they explain the design but are **not** a controlled before/after speedup. Sources: [palettization report](../archive/PALETTIZATION-2026-12-24.md), [performance findings](../archive/PERF-FINDINGS.md), and [v5 summary](../../benchmarks/release/gpu-vs-ane-v5/summary.json).

To re-export the bundles from the original Mistral checkpoint, start with [`export/`](../../export/) in the Git checkout and run `export/build_assets.sh`, using the pinned source revision above; then generate and verify the distribution metadata with [`tools/build_hf_manifest.py`](../../tools/build_hf_manifest.py). The published bundles can instead be downloaded and verified through `runtime/hf_assets.py`.

## Inference chain

1. Mono 16 kHz WAV and Mistral processor: log-mel features and input metadata.
2. ANE encoder `encode`: produces `audio_embeds`.
3. Decoder q8 prefill, then passes through chunk0 and chunk1.
4. ANE `lm_head`, followed by greedy or speculative selection (`--spec-draft 32`).
5. Degeneracy detection; when speech is detected and the result is suspect, retry on the same resident weights with a 120 ms shift, then temperatures 0.2 and 0.4.
6. For long audio: VAD planning, sequential slice transcription, and guarded fusion.

## Runtime invariants

- Reuse only `AIModel` objects, functions, processor/tokenizer, and the embedding table.
- **Recreate input `NDArray` wrappers, masks, and KV states for every request and every retry.** Reusing them caused segfaults and incorrect results.
- Never run two ANE benchmarks or loads concurrently.
- Worker and client compare `assets_sha256` and `runtime_sha256`; changes during loading are rejected.
- Keep timing scopes distinct: cold `total_seconds`, `hot_total_seconds`, hot worker time, `clip_wall_seconds`, `runner_wall_seconds`, and shell wall time including imports.

## HF asset verification

`runtime/hf_assets.py` performs two downloads: the manifest alone, then the declared files. It verifies sizes and SHA256 hashes, compares both manifest versions, requires complete bundles, and rejects undeclared files inside bundles. `load_aimodel` requires a `VerifiedSnapshot` and a declared bundle. An external `manifest_sha256` pin is recommended to authenticate the root of trust.

## Frozen experiment tracks

Do not reopen these without new measured evidence: systematic q64 prefill, `group8` palettization, `spec32 → greedy` fallback (proven no-op), blockwise/int8/int4 quantization without fused quantized matmul, reused `NDArray` states, and concurrent ANE benchmarks.
