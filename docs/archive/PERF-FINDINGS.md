# ANE Decode Perf — Findings (2026-12-23)

> **Dec 24 update: 4-bit palettization changes these conclusions.** The palettized
> 2×13L config reaches **37.5–37.9 tok/s** with speculative decoding and eliminates
> switches in the benchmark. See **`docs/PALETTIZATION-2026-12-24.md`**. The
> measurements below remain valid for the initial fp16 assets, not for the new config.

100% ANE pipeline **working and validated against HF** (identical transcription,
teacher-forced argmax 108/108, min cosine 0.9999). Current speed: **0.48 tok/s**
(2.07 s/token). Pipeline command: see `scripts/build_assets.sh` ("Pipeline" section).

## Measurements (scripts/bench_*.py)

| Metric | Value |
|---|---|
| Resident extend_512_8 (7 layers) | ~32 ms, **nearly flat in qlen** (q=64 ≈ 35 ms) |
| Resident lm_head (q=8) | ~18 ms |
| Resident gather | ~0.5 ms |
| **Inter-asset switch** | **~600 ms FIXED** (0.8 GB → 579 ms; 1.7 GB → 650 ms) |
| Intra-asset switch (gather↔extend) | free |
| Multi-program residency capacity | ≈ 3.2–3.4 GB (2.5 GB OK; 3.2 GB OK after warmup; 3.4 GB thrashes) |

- Resident cost = weight streaming (~53 GB/s); compute is nearly free (hence the
  flat qlen curve: q=64 costs almost the same as q=8).
- Switching is **not** proportional to bytes and not tied to RAM pressure (re-tested
  with 7.7 GB free: identical). No memory knob in the runtime API
  (`SpecializationOptions` = compute units only).
- Pipeline working set: 4 chunks (6.4 GB) + lm_head (0.8 GB) ≈ 7.2 GB ≫ 3.3 GB cap
  → systematic thrashing → ~4 switches × 600 ms ≈ 2.1 s/token. **This accounts for
  all the slowness.**
- `extend` requires the `embedding_table` input (402 MB, unused by the graph under
  `--split-lm-head`). Reuse the **same** NDArray object: fresh wrappers around the
  table → runtime SEGFAULT (exit 139).

## ANE layer limit (important)

| Config | Compile | Inference |
|---|---|---|
| 7 layers (chunk) | OK | OK (~32 ms) |
| **13 layers** | OK | **OK** (~60 ms resident) |
| 26 layers (1 chunk) | OK (388 s) | **FAILS**: ANE err 47, underlying 0x15 (request aborted) |

The "8-layer limit" comment in `export_voxtral_decoder.py` is actually between 13 and
26 layers. Directions: binary search (18–20L), 2×13L + lm_head ≈ 2 switches/token
(~1.3–1.4 s/token, 1.5×), fusing lm_head into the last chunk (`--disable-embedding-quantization`
flag added in `export_voxtral_decoder.py`, **untested** — avoids 805 MB dequant per
call by passing an fp16 table), int8/int4 weight quantization to fit under the 3.3 GB
cap (int4 → ~2 GB → free switches → ~6–7 tok/s; the stack has native sub-byte support:
`primitives/ios/quantization.py`, nbits 2/4/8, wired for Gemma-QAT).

## Disk — MPSGraph leak (critical)

Each ANE compilation leaves **~1.5 GB** of temporary files in
`/var/folders/.../T/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*`, **never
cleaned up**, even after finished or crashed runs. Cleanup:

```bash
T=/var/folders/2z/kp6hg4d95vl5z8m3nvd0bf9h0000gn/T/com.apple.MetalPerformanceShadersGraph
for d in $T/mpsgraph-*; do
  pid=$(basename "$d" | sed 's/mpsgraph-\([0-9]*\)-.*/\1/')
  kill -0 "$pid" 2>/dev/null || rm -rf "$d"
done
```

- `~/Library/Caches/coreai-cache`: legitimate cache (several GB per asset), deletable
  (recompiles on next load, ~2–6 min/asset; 26L ≈ 388 s and ~20 GB of temps).
- After a "disk full" event, cache entries may be **corrupted** (`Foundation._GenericObjCError error 0`
  on `load_function`). Identify the entry by the **SHA256 of `main.mlirb`** (the
  directory name under `~/Library/Caches/coreai-cache/26B131/python/<sha256>/`) and
  delete only that one.
- `.aimodel` bundles in `/tmp` are **volatile across reboots** → working copy kept in
  `assets/ane/` (this repo). Regeneration: `scripts/build_assets.sh`.

## Validation (do not regress)

- `scripts/hf_reference.py`: full HF reference (dtype fix: cast inputs to model
  dtype). Outputs: `/tmp/audio_embeds_hf.npy`, `/tmp/hf_generated_ids.json`.
- `scripts/hf_teacher_logits.py`: teacher-forced HF logits → `/tmp/hf_teacher_logits.npy`.
- `scripts/ane_teacher_logits.py --chunks-dir <dir>`: ANE chain logits + automatic
  comparison vs HF. Expected: argmax 108/108, min cosine ≈ 0.9999.
- `scripts/eager_teacher.py`: validates the eager export class vs HF (cosine 0.9998).
  The "all-zero rows" are a torch CPU fp16 artifact absent on ANE — ignore.
- `scripts/compare_encoder.py`: ANE encoder vs HF (cosine 0.996).
- `scripts/chain_validate.py`: compares the ANE chain to **our own eager class** —
  insufficient on its own (that is how the residual bug went unnoticed).

## Root cause bug (fixed 2026-12-23, do not regress)

`VoxtralBlock.forward` in `scripts/export_voxtral_decoder.py`: the re-injected
residual must be the **un-normalized** hidden state:

```python
h = x + r
r = self.mlp(self.post_attention_layernorm(h) * self.ada_scale)
return h + r
```

Symptom before fix: generation stuck on token 32 (STREAMING_PAD), "washed-out" logits
(top1/top2 margin ~3 instead of ~10 in HF).
