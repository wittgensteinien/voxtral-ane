# Real-Audio Validation — Voxtral Mini 4B on Neural Engine

Date: 2026-12-24. Machine: MacBook Pro M1 Pro 32 GB, macOS 27.2.1.
Model: `mistralai/Voxtral-Mini-4B-Realtime-2602`, 26-layer decoder exported as
2 chunks of 13 layers, **4-bit palettized** weights (`4bit_weight_palettized_group32`,
`lut_to_dense`), fp16 lm_head on ANE, ANE encoder (`t-mel` 1600 or 3000).
Speculative decoding `--spec-draft 32`, prefill q8 or q64.

All timings below distinguish:
- `total_seconds`: measured by the script, **excluding Python imports**;
- `wall_seconds`: cold command, **including Python imports**;
- WER/CER: against **ground truth** (LibriSpeech / MLS transcriptions);
- "vs HF": against the Hugging Face reference on the same clip (MPS, IDs and text).

Audio sources: `openslr/librispeech_asr` and `facebook/multilingual_librispeech`,
CC-BY-4.0. Noise: deterministic synthetic white noise (seed `20261224`), SNR 15 dB.
Long clips: concatenations of real excerpts with 0.5 s of silence, concatenated
ground truth.

Result files:
- `benchmarks/validation/metrics.md` / `metrics.json` — WER/CER/timings per clip and config;
- `benchmarks/validation/repetitions.md` — medians and spread across repeated runs;
- `benchmarks/validation/manifest.json` — corpus.

## Update 2026-12-25 — current workstream status

Sections 1 through 8 below are the historical snapshot from 2026-12-24. For the state
after the three requested workstreams (archived in the `v0.1.0`/`v0.1.1` Git tags):

1. **Detector and resident fallback** — `FALLBACK-DEGENERACY-2026-12-25.md`:
   `auto`/`shift`/`sample` fallback, no `spec32 → greedy` no-op, 10/10 detector tests
   and 8/8 pipeline tests. The late `invalid_token` reason (token 0) is covered by pure
   tests, without a new full ANE campaign after that addition.
2. **Hot worker** — `WORKER-HOT-2026-12-25.md`:
   local Unix socket, fresh states per request, hot profile. The **×1.81 median gain is
   an end-to-end wall speedup**, not a hot ANE compute speedup.
3. **Long audio via VAD** — `VAD-LONG-2026-12-25.md`:
   16 validated chunks across three files, 16/16 pure tests, 3/3 mock runner tests, and
   4/4 direct/worker identity tests, WER/CER results, and time/quality trade-offs. The
   planner remains greedy without backtracking; limitations, fingerprinted resume, and
   the excluded ANE outlier are documented there.

No new ANE `qlen=64` export or palettized lm_head was launched during these three
workstreams. Old assets and numeric references in this historical note must not be
read as the state of files after Dec 25.

## 1. Short campaign: 7 clips × 3 configs, 21/21 error-free runs

Clips: `en_clean_03` (3.50 s), `en_clean_05` (5.03 s), `en_other_05` (5.02 s),
`fr_10` (10.67 s), `fr_10_noise15` (10.67 s, SNR 15 dB), `en_clean_14` (14.22 s),
`fr_13` (13.59 s). `en_clean_14` and `fr_13` exceed `t-mel` 1600 → encoder 3000.

| Config | Mean GT WER | Mean GT CER | WER vs HF | Text = HF | decode tok/s | Mean wall RTF | Mean wall |
|---|---|---|---|---|---|---|---|
| fp16 | 2.5% | 1.1% | 0.0% | 7/7 | 1.08 | 18.41 | 157.2 s |
| pal4 (q8) | 3.3% | 1.2% | 0.8% | 6/7 | 36.65 | 1.27 | 10.0 s |
| pal4-q64 | 3.3% | 1.2% | 0.8% | 6/7 | 35.74 | 1.26 | 9.9 s |
| HF reference | 2.4% | 1.0% | — | — | 4.84 | 2.91 | mean total 48.7 s |

- **Speedup pal4 vs fp16: ×23.5 on `total_seconds`** (mean 152.8 s → 6.5 s)
  and **×15.7 on cold wall** (157.2 s → 10.0 s), including Python imports.
- **Real-time reached on clips ≥ 10 s, including cold wall** (RTF = wall / audio
  duration): `fr_10` q64 **0.869**, `fr_10` pal4 **0.938**, `fr_10_noise15` pal4
  **0.939**, `fr_13` pal4 **0.945**, `en_clean_14` q64 **0.970**.
- `en_clean_14`: all three configs produce **188/188 IDs identical to HF**; fp16
  241.7 s vs pal4 10.6 s for a strictly identical result.
- SNR 15 dB noise: pal4 = fp16 = HF, WER 6.2% in all three cases. Palettization does
  not degrade noise robustness on this clip.
- The mean WER gap between pal4 and fp16 comes from **a single clip** (`fr_13`, §3).

## 2. Direct long audio, without segmentation: `fr_long_24` (24.76 s)

Encoder `t-mel` 3000, generation `bound` 359 < context 512, mel 2872 frames.

| Config | Tokens | Prefill | Encoder | Decode | Total | Wall | Wall RTF | GT WER | GT CER |
|---|---|---|---|---|---|---|---|---|---|
| pal4 | 320 | 0.795 s | 1.84 s | 8.72 s (36.7 tok/s) | 13.13 s | **18.1 s** | **0.730** | **4.48%** | 2.04% |
| pal4-q64 | 320 | 0.660 s | 1.86 s | 8.78 s (36.4 tok/s) | 13.06 s | **16.7 s** | **0.675** | **4.48%** | 2.04% |
| HF reference | 320 | — | — | — | 61.23 s | — | 2.473 | **4.48%** | 1.70% |

**WER identical to HF (4.48%)**, text differing only in the "scheherazade" region
(see §3). IDs: common prefix 197/320 with HF, diverging thereafter.
Conclusion: a 25 s clip fits **in a single pass**, encoder 3000 + 2 pal4 chunks +
lm_head, without segmentation and without overflowing context.

Measured encoder limits (mel frames): `fr_long_24` 2872 → direct possible;
`en_long_35` 3928 → beyond `t-mel` 3000, `bound` 491 close to 512;
`en_long_58` 6200 → `bound` 775 > 512, **segmentation mandatory**.

### Decoder context: dedicated measurements from 64 to 512 tokens

Dedicated benchmark (`scripts/context_bench.py`, inputs tiled from HF ground truths,
pal4 assets, q8 prefill and decode, one process per case) — details in
`benchmarks/validation/context.md`.

| Context | Prefill | ms/token | Greedy decode |
|---|---|---|---|
| 64 | 0.42 s | 6.61 | 15.96 tok/s |
| 256 | 1.30 s | 5.08 | 16.65 tok/s |
| 496 | 2.48 s | 5.00 | 16.92 tok/s |
| 512 | 2.54 s (64 q8 batches) | 4.96 | skipped (would overflow context) |

- **Linear prefill** from 64 to 512 tokens (~5 ms/token after warmup), no cliff.
- **Decode independent of context length**: 15.96–17.07 tok/s from n=64 to n=496.
  KV cache reads are not the bottleneck at these lengths.
- **Zero load or residency failures** up to ctx 512 with 2 chunks + lm_head.
- Consequence: for long audio, the limit is the **encoder** (t-mel), not decoder
  context. `en_long_35` (bound 491) would fit on the decoder side.
- Fix along the way: `resolve_assets()` previously chose q64 chunks whenever they
  existed, regardless of requested qlen; it now follows qlen (a q8 benchmark no longer
  depends on cached q64 assets).

### Segmented long audio, and merge reliability

`en_long_35` (35.32 s) and `en_long_58` (58.07 s) exceed `t-mel` 3000 → mandatory
segmentation (12 s, 2 s overlap, 10 s stride). Full numbers in
`benchmarks/validation/long-segmented.md`, generated by
`scripts/summarize_long_segmented.py`.

| Clip | Mode | Reliable merge | Total | Wall | Wall RTF | GT WER | WER vs HF |
|---|---|---|---|---|---|---|---|
| en_long_35 | segmented (4) | yes (3 seams) | 30.86 s | 45.1 s | 1.28 | **1.08%** | **0.00%** |
| en_long_35 | HF direct | — | 87.98 s | — | — | 1.08% | — |
| en_long_58 | segmented (6) | yes (5 seams) | 48.33 s | 68.9 s | 1.19 | 1.36% | 0.68% |
| en_long_58 | HF direct | — | 138.24 s | — | — | 0.68% | — |
| fr_long_24 | segmented (3) | **no (2 seams)** | 22.33 s | 33.5 s | 1.35 | uninterpretable | uninterpretable |
| fr_long_24 | **ANE direct** | — | **12.55 s** | 18.1 s (1st run) | **0.73** | **4.48%** | 4.3% |

- **Segmented `en_long_35` is identical to HF** (WER vs HF 0.00%, GT WER 1.08% in both
  cases): the ANE pal4 + segmentation chain loses nothing on this clip.
- **`en_long_58`**: residual 0.68 WER point gap vs HF, reliable merge.
- **Segmented `fr_long_24` is a merge counter-example**: both seams were flagged
  unreliable (2-word overlap < minimum 3, then score 0.40 < threshold 0.55) and the
  merged text duplicates words ("salomon s'écria Salomon. S'écria…",
  "She Razad s'apercevant le jour"). Its 17.91% WER **measures the merge, not the
  model**. Direct mode on the same clip achieves 4.48%, identical to HF.
- Fix applied: `long_chunk_validate.py` now writes `fusion_reliable`,
  `fusion_warnings`, and `fusion_seams` into `timing.json` and prints
  `FUSION NON FIABLE` instead of `OK`. **Always check this flag before interpreting
  a segmented WER.**
- Segmentation overhead: +20% audio (overlap) + one load, one prefill, and one encoder
  pass per segment. On `fr_long_24`, direct is **1.78× faster** than segmented
  (12.55 s vs 22.33 s) and generates 320 tokens vs 390.
- Direct reproducibility: two independent pal4 measurements of `fr_long_24` (13.13 s
  then 12.55 s), **identical text** in both cases.

## 3. Open point: text divergence on `fr_13`

- ANE fp16: **180/180 IDs identical to HF**, GT WER 11.43%, CER 3.59%.
- pal4 and pal4-q64: common prefix **9/180** only, GT WER **17.14%**, CER 4.19%,
  WER vs HF 5.6%. Two extra word errors ("s" and "à"):
  ANE pal4 "… chez erasade **s** apercevant le jour interrompit la **à** son compte",
  HF/fp16 "… chez erasade apercevant le jour interrompit la son compte".
- This region is **unstable in HF itself**: on `fr_long_24` (which contains the same
  excerpt), HF outputs "chez irasade **s** apercevant … son cont**e**" and pal4
  outputs "chez herazaz apercevant … son comp**te**" — identical WER (4.48%) in both
  cases. Ground truth is "scheherazade apercevant le jour interrompit là son conte":
  both systems struggle with the proper noun.
- Other ID differences with no effect on text: one-slot shifts of waiting tokens 32/33
  (`en_clean_03` diverges at 42, **also present in fp16** → ANE/HF alignment;
  `en_other_05` at 38 and `fr_10_noise15` at 89, pal4-specific but identical
  normalized text).

**Decisive test executed** (`scripts/run_validation_stage3.sh`, pal4 greedy
`--spec-draft -1` vs pal4 speculative): **greedy and speculative IDs are strictly
identical** on all three tested clips — `fr_13` 180/180, `en_other_05` 73/73,
`fr_10_noise15` 144/144. The speculative loop is therefore **exact**, including on the
diverging clip: the `fr_13` divergence comes from **4-bit palettization**, not
speculative decoding. Avenues to reduce it: mixed precision (a few layers in fp16) or
`group8`, to be evaluated specifically on this clip.

Speculative decoding delivers a measured speedup with identical output:

| Clip | Greedy decode | Speculative decode | Decode speedup | Total speedup |
|---|---|---|---|---|
| fr_13 | 10.45 s (17.22 tok/s, 180 passes) | 5.63 s (31.98 tok/s, 96 passes) | ×1.86 | ×1.68 |
| en_other_05 | 4.26 s (17.14 tok/s, 73 passes) | 1.93 s (37.76 tok/s, 32 passes) | ×2.20 | ×1.55 |
| fr_10_noise15 | 8.47 s (17.01 tok/s, 144 passes) | 4.16 s (34.63 tok/s, 71 passes) | ×2.04 | ×1.67 |

## 4. Prefill q64: measured across repeated runs, **no end-to-end gain**

Initial campaign + 3 repetitions (`ane-rep1..3`), failed runs excluded (25 usable runs
out of 42, see §5). Details in `benchmarks/validation/repetitions.md`.

| Config | n runs | Med prefill | Med decode | Med total | Med wall |
|---|---|---|---|---|---|
| pal4 (q8) | 21 | 0.851 s | stable | ~4.6 s | ~8.1 s |
| pal4-q64 | 17 | 0.676 s | **+4–6% slower** | 4.99 s | 8.5 s |

- q8 prefill is stable at 0.84–0.87 s (fast outliers at 0.27–0.29 s).
- q64 prefill is **bimodal**: either 0.13–0.15 s (fast regime previously seen on
  `test_fr`), or 0.65–0.69 s. Median 0.676 s → median saving of ~0.17 s only.
- q64 decode is systematically slower (1.43 s vs 1.34 s; 4.19 s vs 4.12 s; 5.65 s vs
  5.49 s), which cancels the prefill gain.
- **Conclusion: stop investing in q64 as-is.** Prefill accounts for only 15–20% of
  total time; decode dominates. Future gains lie in decode (wider speculative windows,
  palettized lm_head) and Python imports (persistent daemon: ~3.2 s of imports in
  every cold wall).

## 5. Infrastructure incident (important for any resumption)

### 5.1 Disk leak: 89 GB of compilation temporaries

Every ANE/MPSGraph compilation leaves a directory
`$TMPDIR/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*` (~1.5 GB), **never
deleted by the runtime**, even after crashes. Observed: **3345 directories, 89 GB**.
Cleaned with `scripts/clean_ane_temps.sh` (deletes only dead PIDs) → **99 GiB free**
reclaimed on the data volume (78% used down from 97%).

**Rule to follow**: run `bash scripts/clean_ane_temps.sh` between campaigns.
Automating this inside `ane_batch_validate.py` remains to be done and validated.

### 5.2 ANE load degradation mid-session

Starting around ~14:10, `AIModel.load_function` began failing with
`RuntimeError: The operation couldn’t be completed. (Foundation._GenericObjCError error 0.)`,
first on encoders, then on chunks that had worked an hour earlier. Observations with
`scripts/ane_load_probe.py` (loads one asset + one function, no compute):
- lm_head and `pal4/chunk0` still loaded; `encoder1600`/`encoder3000` failed;
- `fp16/chunk0` reloaded in **61 s** instead of 0.02 s → recompilation, cache invalidated;
- after disk cleanup, `encoder1600` **recompiled then loaded cleanly** (106 s then
  0.04 s), but failures then returned on `pal4/chunk0`, `encoder3000`, and both q64
  chunks;
- system RAM had no pressure (87% free per `memory_pressure`), no stray python
  processes, no actionable message in `log show`.

Initial hypothesis (saturated ANE driver requiring reboot): **disproved afterward**,
see §5.3. The reboot was performed, yet failures persisted identically.

Impact on measurements: repetitions for encoder 3000 clips (`en_clean_14`, `fr_13`)
and all `pal4-q64` runs in `ane-rep3` failed → **n = 1** for those two clips in
`repetitions.md`. q64 numbers therefore remain unconfirmed on those two clips.

### 5.3 Root cause confirmed after reboot: corrupted cache entries

After reboot, `lm_head` loaded but `pal4/chunk0` still failed with the same error.
The assets themselves are **intact** (`main.mlirb` SHA256s re-verified against values
recorded in `docs/PALETTIZATION-2026-12-24.md`). Quarantining the cache entry for
`pal4/chunk0` caused loading to **recompile (101 s) then succeed (0.03 s)**.

`scripts/ane_prewarm.sh` automates this remedy: probes each asset, and on failure
moves its cache entry to `/tmp/ane-cache-quarantine/` then re-probes (recompilation).
Full pre-warm results:

| Asset | Initial state | Action | Result |
|---|---|---|---|
| lm_head | OK | none | load 1.4 s |
| pal4/chunk0 | **corrupted cache** | quarantine + 101 s recompile | OK 0.03 s |
| pal4/chunk1 | **corrupted cache** | quarantine + 66 s recompile | OK 0.02 s |
| encoder1600 | OK (recompiled before reboot) | none | OK 0.50 s |
| encoder3000 | **corrupted cache** | quarantine + 226 s recompile | OK 0.03 s |

**Confirmed diagnosis**: disk pressure (§5.1) corrupted entries in
`~/Library/Caches/coreai-cache`, and those corrupted entries **survive reboots**. The
symptom is a generic ObjC `RuntimeError` in `load_function`, with no actionable log in
`log show`. It is neither a residency ceiling nor driver saturation.

**Practical takeaways**:
- on this error message, do not reboot: run `zsh scripts/ane_prewarm.sh`;
- monitor disk space and clean MPSGraph temps **before** they fill the volume — that
  is the root trigger;
- quarantined entries are worthless corrupted copies: they can be deleted and must
  never be restored.

### 5.4 Persistent backups made before reboot

`/tmp` is wiped at boot on macOS. Copies placed in `~/.local/share/`:
- `~/.local/share/coreai-models` — venv + coreai-models source (1.1 GB), venv tested OK;
- `~/.local/share/voxtral-validation` — manifest, WAVs, HF references, all ANE outputs
  (`ane/`, `ane-rep1..3/`, `ane-greedy/`, `segments/`);
- `~/.local/share/ane-cache-quarantine` — old quarantined cache entries (**deleted
  since**: worthless corrupted copies, see "Cleanup performed").

## 6. Resuming after reboot

```bash
cd ~/Developer/wittgensteinien/neural-voxtral
zsh scripts/post_reboot_setup.sh     # /tmp symlinks, venv, temp cleanup, ANE probes
zsh scripts/ane_prewarm.sh           # required if any probe fails: corrupted cache (§5.3)
```

Then, **always sequentially** (never two ANE benchmarks in parallel), cleaning temps
between campaigns:

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH USE_OS_COREAI=1 PYTHONUNBUFFERED=1

# a) decisive greedy test on fr_13 + context bench smoke test
zsh scripts/run_validation_stage3.sh

# b) context scaling bench 64…512 (after validating smoke test)
/tmp/coreai-models/.venv/bin/python scripts/context_bench.py --output-dir /tmp/ctxbench

# c) segmented long clips (13 segments already prepared in segments/manifest.json)
python3 scripts/long_chunk_validate.py --configs pal4 --skip-existing

# d) regenerate reports
python3 scripts/compute_validation_metrics.py \
  --manifest /tmp/voxtral-validation/manifest.json \
  --hf-dir /tmp/voxtral-validation/hf-mps \
  --ane-dir /tmp/voxtral-validation/ane \
  --output-dir benchmarks/validation
python3 scripts/summarize_repetitions.py \
  --root /tmp/voxtral-validation --output benchmarks/validation/repetitions.md
```

### Cleanup performed (after measurements, with approval)

| Item | Size | Reason |
|---|---|---|
| `assets/clipstral` | 4.7 GB | abandoned project |
| quarantine `~/.local/share/ane-cache-quarantine` | 7.0 GB | **corrupted** cache entry copies, worthless (§5.3) |
| `assets/ane/chunk0..3` (fp16) | 7.2 GB | fp16 comparisons finished; **re-export needed** to rerun |
| `assets/ane/pal4-q64` | 2.2 GB | q64 abandoned (§4); re-export needed to reuse |
| `assets/ane/group8` | 2.2 GB | out-of-domain control finished and not adopted (§7); results kept in `benchmarks/validation/generalization-40/` |

**The healthy ANE cache (19 GB) was kept**, contrary to the initial approval to wipe
it: it keeps loads at 0.3–2 s instead of 60–226 s recompilations. The `assets/ane/fp16/`
control (7.2 GB), re-exported for out-of-domain controls, was subsequently **kept** as
a fallback for the degeneracy detector. After removing `group8`, `assets/ane` contains
`pal4/`, `fp16/`, `encoder1600/`, `encoder3000/`, `lmhead/`, and ground truths. Data
volume: 104 GiB free (77% used). Load probes for `pal4/chunk0` and `fp16/chunk0` pass
after this deletion.

Post-cleanup check: `ane_batch_validate.py` now skips configs whose assets are missing
(printing a skipped-configs / re-export message), and a pal4 run on `en_clean_03`
reproduces **54/54 IDs and text identical** to the reference. `post_reboot_setup.sh`
and `ane_prewarm.sh` were aligned (quarantine now lives in `~/.local/share`, no longer
in `/tmp`).

## 7. Out-of-domain generalization test (FLEURS, after all tuning)

6 unseen clips (`google/fleurs`, 3 FR + 3 EN, 5.8–10.6 s), prepared **after** all
exports, transcribed by the final pal4 chain and by HF on the exact same WAVs. Full
report: `benchmarks/validation/generalization/README.md` and `metrics.md`.

| Clip | HF GT WER | ANE GT WER | ANE vs HF | Wall RTF |
|---|---|---|---|---|
| gen_fr_01 | 0.0% | **0.0%** | **0.0%** | 1.20 |
| gen_fr_02 | 19.2% | **11.5%** | 8.0% | 1.06 |
| gen_fr_03 | 30.8% | 50.0% | 50.0% | 0.88 |
| gen_en_01 | 5.3% | **5.3%** | **0.0%** | 0.84 |
| gen_en_02 | 4.8% | 14.3% | 14.3% | 1.00 |
| gen_en_03 | 13.3% | 33.3% | 38.5% | 1.39 |
| mean | 12.2% | 19.1% | 18.5% | 1.06 |

- **Speed holds up**: 35.8–46.9 tok/s, mean wall RTF 1.06, matching in-domain.
- **Fidelity is no longer guaranteed**: 2 clips identical to HF, 1 **better** than HF
  (`gen_fr_02`), 3 worse. Not a uniform degradation.
- **The domain is harder for everyone**: HF rises from 2.4% to 12.2% mean WER. On
  uncertain passages, small numerical differences tip decoding onto another path and
  the divergence propagates (first mismatch at 2–25% of the sequence).
- **Attribution now resolved**: see `benchmarks/validation/generalization/attribution.md`
  and `benchmarks/validation/generalization-40/README.md` (40-clip batch + fp16 and
  group8 controls + greedy controls).

- `gen_fr_03` (tiger roar): both systems hallucinate differently; exclude from any
  quality conclusion.

### Follow-up: 40-clip batch and controls — final conclusions

Four requested tests executed (`run_attribution.sh`, `run_gain_control.sh`,
`run_controls_40.sh`, `run_greedy_controls.sh`):

1. **Isolated encoder**: systematic ANE/HF signature (norm ×1.2, cos 0.996, relL2 0.22)
   but **identical in-domain and out-of-domain**; injecting HF features has no effect
   on texts; gain correction has no effect (or triggers a waiting-token loop). Encoder
   ruled out.
2. **Teacher-forced logits**: decoder fidelity **unchanged out-of-domain** (mean cos
   0.9998, argmax 97.5–99.4% vs 99.1% in-domain). Disagreements are near-tie swaps.
3. **40-clip FLEURS batch**: **pal4 = 13.8% mean WER vs 13.7% for HF** (medians 7.9% /
   9.7%), 53% texts identical to HF. Absolute empties are **1 for pal4** (`gen_en_04`)
   and **2 for HF** (`gen_en_04`, `gen_en_08`); pal4 has **zero empties where HF
   produces text**. The 6-clip alarm was sampling noise. Report:
   `benchmarks/validation/generalization-40/README.md`.
4. **fp16 and group8 controls**: fp16 is more faithful on hard clips (4.8% vs 14.3% on
   `gen_en_02`) but **also diverges from HF** out-of-domain, at ×14 speed cost.
   group8 = equivalent mean quality excluding degenerate cases, with **2 empties where
   HF produces text vs 0 for pal4** (3 absolute empties vs 1, counting the shared empty
   `gen_en_04`) → **do not migrate**. **Greedy = speculative on all 10 comparisons**,
   empties included: speculative decoding is ruled out and `spec32 → greedy` is a no-op.

**Primary practical recommendation**: add a detector with speech/VAD and confidence
gates, plus a **resident fallback on pal4** (deterministic 120 ms shift, then
T=0.2/0.4 sampling), rather than changing quantization or replaying greedy. fp16
remains an explicit last-resort fallback only.

## 8. Remaining avenues, in order of value

1. **Degeneracy detector** with VAD/confidence gate and resident pal4 fallback (120 ms
   shift then T=0.2/0.4 sampling), without `spec32 → greedy` fallback; then reduce
   `fr_13` divergence on the quantization side (mixed precision or `group8`): its
   origin is now established (§3), no longer a decoding mystery.
2. ~~Validate long clips `en_long_35` / `en_long_58` with segmentation~~ **done**:
   segmented `en_long_35` identical to HF (0.00% gap), `en_long_58` within 0.68 points.
   Still to improve: **merging** on repetitive text (`fr_long_24`, unreliable seams) —
   ideas: cutting on silences rather than fixed duration, or aligning on token
   timestamps instead of word overlap.
3. ~~Context scaling up to 512~~ **done**: linear prefill ~5 ms/token, flat decode at
   ~17 tok/s, zero residency failures (§2).
4. Persistent daemon: ~3.2 s of Python imports in every cold wall, often more than
   transcription itself on short clips.
5. Only later: palettized/deduplicated lm_head, q64 speculative windows on decode
   (requires a compatible lm_head and loop rewrite), group8 or mixed precision for the
   unstable region of `fr_13`.
