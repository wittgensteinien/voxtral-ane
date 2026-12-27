# 4-Bit Voxtral Palettization on ANE — Results from Dec 24, 2026

## Main result

The `4bit_weight_palettized_group32` path **works on M1 Pro** with our runtime
(macOS 27.2.1, coreai-torch 0.4.3, torch 2.9.0). Weights are stored as 4-bit indices
+ LUT in the MLIR. The compiled cache maintains a footprint comparable to the source,
and inference speeds up: there is no full fp16 unpacking in our test.

The new configuration **2×13 palettized layers + fp16 ANE lm_head + speculative 32**
yields, on `assets/ane/test_fr.wav` (4.65 s):

- **decode: 1.82–1.84 s for 69 tokens = 37.5–37.9 tok/s**, 31 passes, 2.23 tok/pass;
- **script-measured total: 4.3–4.5 s** (processor, load, encoder, prefill, decode);
- **cold command wall time: 7.56–7.79 s**, including Python imports;
- text: "Bonjour, ceci est un test de transcription audio sur le neural angine.";
- compared to the previous best fp16 config (1.15 tok/s, script total 100.3 s):
  **×32.6–33.0 in decode** and **×22.3–23.3 on script total**.

The script total of 4.3–4.5 s is slightly below the 4.65 s audio duration. The full
cold command remains 7.56–7.79 s due to imports: do not conflate the two metrics.
This result is validated on a short clip; generalization to other audio and long
files remains to be tested.

## Correction to the previous conclusion

The earlier claim "fp16 mandatory" only described **our custom uncompressed export**,
which called `export_ios_model` directly. The installed stack does provide:

- `DEFAULT_IOS_COMPRESSION_PRESET = "4bit_weight_palettized_group32"`;
- `KMeansPalettizer` in `coreai-opt`;
- `torch.ops.coreai.lut_to_dense` and sub-byte packing in `coreai-torch`.

A fused integer matmul is not required: palettization decodes weights via LUT before
projections. However, it remains lossy quantization; accuracy is measured below.

## Implementation

`scripts/export_voxtral_decoder.py` now accepts:

```text
--palettize {4bit_weight_palettized_group32,4bit_weight_palettized_group8}
--palettize-workers N       # default 1
```

Without `--palettize`, the existing fp16 path is unchanged and was re-tested. The
local helper uses `KMeansPalettizer` directly, because Apple's helper forces 32
workers. `coreai-opt` imports are lazy. With torch 2.9, positions use
`torch.arange(q).to(torch.uint16)`.

The k-means JIT requires `ninja` on `PATH`:

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH
```

`scripts/transcribe_ane.py` loads q8/q16 gathers only when present, allowing
experimental assets exported with `--query-lens 8` only.
`scripts/ane_teacher_logits.py` now accepts explicit paths for chunks, lm_head, and
ground truths.

## Validated recipe

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH
PY=/tmp/coreai-models/.venv/bin/python

$PY scripts/export_voxtral_decoder.py \
  --layers 13 --layer-offset 0 --context 512 \
  --split-lm-head --no-final-norm --query-lens 8 --gather-query-lens 8 \
  --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
  --out /tmp/voxtral-pal4/chunk0

# The second chunk keeps the final norm: do not pass --no-final-norm.
$PY scripts/export_voxtral_decoder.py \
  --layers 13 --layer-offset 13 --context 512 \
  --split-lm-head --query-lens 8 --gather-query-lens 8 \
  --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
  --out /tmp/voxtral-pal4/chunk1

$PY scripts/transcribe_ane.py \
  --wav assets/ane/test_fr.wav \
  --encoder assets/ane/encoder1600/encoder.aimodel \
  --chunks assets/ane/pal4/chunk0/decoder.aimodel \
           assets/ane/pal4/chunk1/decoder.aimodel \
  --lm-head assets/ane/lmhead/lmhead.aimodel \
  --t-mel 1600 --spec-draft 32
```

The same commands are in `scripts/build_assets.sh`.

## Sizes and packing

| Metric | fp16 | 4-bit palettized group32 |
|---|---:|---:|
| 1 layer, `main.mlirb` | 635,771,751 bytes | 461,216,815 bytes |
| 1 layer, compiled cache | ~607 MiB | ~440 MiB |
| 13 layers + int8 table, `main.mlirb` | — | 1,161,186,232 bytes (chunk0) |
| 13 layers + int8 table, `main.mlirb` | — | 1,161,194,190 bytes (chunk1) |

On 1 layer, the palettized size corresponds to **int8 table + packed 4-bit indices +
~266 KB of LUT and overhead**. `lut_to_dense` is present in the palettized MLIR and
absent from the fp16 MLIR. The 26 layers contain 3,031,461,888 parameters: 4-bit
indices alone represent **1.412 GiB**, excluding small LUT overhead.

SHA256 digests of durable copies:

```text
chunk0 a31b80a74ccb456001289f69b7d943d972a547703163c53b5d9f22ab83a5ef6a
chunk1 4d9dcd070afbf6e93df96fa7ef0fa931b9a372b5a3c5771780eae9e4a43c6a16
```

## Latency and residency

| Test | Result |
|---|---:|
| 1-layer fp16 resident | 6.1 ms/call |
| 1-layer pal4 resident | 4.5 ms/call |
| 13-layer pal4, load/compile | 60.17 s |
| 13-layer pal4 resident | **19.2 ms/call** |
| Alternating chunk0 ↔ chunk1 pal4 | **19.1–23.7 ms**, no ~600 ms tax |
| Chain chunk0 → chunk1 → lm_head | **55.7–59.6 ms** after warmup |
| Resident fp16 lm_head in chain | 17.2–17.3 ms |

The two chunks + fp16 lm_head total **3,127,687,999 bytes** (~3.128 GB,
2.913 GiB) of `main.mlirb`. They remain simultaneously resident in the isolated
benchmark: the old switch tax disappears. The full pipeline also loads the encoder;
its end-to-end numbers are those in the result summary above, without assuming any
unmeasured eviction mechanism.

## Accuracy and HF comparison

### Generation

- Greedy pal4 vs HF continuation (`hf_generated_ids.json[39:]`): **64/69 identical IDs**.
- The 5 differences are a one-slot shift around two words.
- The **16 filtered text tokens** (excluding tokens 32/33) are **identical and in the
  same order**; the transcription is therefore identical.
- Speculative 32 produces IDs **strictly identical to greedy pal4**.

### Teacher-forced

Command run with the durable ground truths and both pal4 chunks:

- **argmax: 107/108 positions** vs HF;
- **logit cosine similarity: min 0.9974, mean 0.9998**.

The single disagreement is position 62, a near-tie in HF (token 33 = 12.27,
token 32 = 12.22). Legacy fp16 achieved 108/108 and min cosine 0.9999: group32
palettization thus introduces a small measurable regression without changing the
text on this test.

## Evaluation of other proposed paths

- **Micro-ASR + qlen=64 tree**: the additive mask can express a tree, but two
  hypotheses on the same KV slot cannot coexist with the current contiguous write.
  The drafter would also have to predict waiting token 32. This path becomes
  secondary as long as switches remain zero; an offline simulation on teacher logits
  is the next logical test if a better drafter is needed.
- **Batch of 4–8 windows in qlen=64**: currently blocked by batch=1, a single scalar
  `in_step`, and a single contiguous KV range. Modifying the vendor export contract
  is required.
- **CPU lm_head**: the table is 805 MB in fp16, 402 MB in int8, and 1.61 GB in fp32.
  "~400 MB" is only true for int8; "<10 ms" is unmeasured. CPU fp32 was already
  slower in the previous config.
- **Multi-function asset with independent weights**: the risk of exceeding residency
  remains real; free intra-asset switches were measured with shared weights.

## Useful next steps

1. Test `group8` or targeted mixed precision to recover the last argmax, then
   re-measure size/latency; do not assume a gain without testing.
2. Validate across multiple clips and long audio before generalizing "real-time".
3. qlen=64 prefill and wider speculative passes if the corresponding assets are
   re-exported.
4. Embedding table deduplication and palettized lm_head only if more residency
   headroom is needed.

## Deliverables

- Durable assets: `assets/ane/pal4/chunk{0,1}/decoder.aimodel`.
- Logs and IDs: `benchmarks/pal4/`.
- Recipe: `scripts/build_assets.sh`.
- Export: `scripts/export_voxtral_decoder.py`.
- Pipeline: `scripts/transcribe_ane.py`.
- Validation: `scripts/ane_teacher_logits.py` and `benchmarks/pal4/teacher.log`.
- Residency benchmark: `scripts/bench_pal4_switch.py` and `benchmarks/pal4/switch-durable.log`.
