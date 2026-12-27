---
license: apache-2.0
library_name: coreai
pipeline_tag: automatic-speech-recognition
base_model: mistralai/Voxtral-Mini-4B-Realtime-2602
tags:
  - audio
  - automatic-speech-recognition
  - apple-neural-engine
  - coreai
  - palettization
---

# Voxtral-Mini-4B-Realtime-2602-ANE-pal4

Run Mistral's **Voxtral Mini 4B Realtime** offline on the **Apple Neural Engine**, with ANE encoders, a 4-bit palettized decoder, and an FP16 ANE `lm_head`.

**Up to 4.56× faster transcription and up to 93.13% lower estimated system energy per run** than the official Hugging Face PyTorch MPS FP16 pipeline on an M1 Pro, across three benchmark clips.

4-bit palettized decoder · Offline inference · Apple Core AI · Apache-2.0

**[Code and usage](https://github.com/wittgensteinien/voxtral-ane)** · **[Source model](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)** · **[Benchmark report](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/benchmarks/release/gpu-vs-ane-v5/summary.md)**

> **Research preview v0.1.2.** Validated on a MacBook Pro **M1 Pro, 32 GB, macOS 27.2.1**. Other Macs and macOS versions are not guaranteed. This independent community project is not affiliated with, endorsed by, or sponsored by Mistral AI or Apple.

v0.1.2 translates all remaining notices, benchmark reports, archived reports, and CLI/code messages to English and removes legacy compatibility shims and pre-release scratch scripts (still preserved in the `v0.1.0`/`v0.1.1` Git tags), with no algorithmic or model-bundle changes. The model bundles and pinned `manifest.json` remain byte-identical to v0.1.0; the manifest's own `tag` field therefore remains `v0.1.0`.

![Median hot wall time comparing HF MPS FP16 with ANE greedy and ANE spec32](https://huggingface.co/wittgensteinien/Voxtral-Mini-4B-Realtime-2602-ANE-pal4/resolve/v0.1.2/assets/benchmark-wall-time.png)

## Model provenance

- Source model: [`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
- Frozen source revision: `8160ae27f7475eb76809dc4ac296817a05fc60e8`
- Source model license: **Apache-2.0**, attribution **Mistral AI**
- Code: [`wittgensteinien/voxtral-ane`](https://github.com/wittgensteinien/voxtral-ane), **Apache-2.0**
- Apple components retain **BSD-3-Clause**; adapted kmeans1d code retains **MIT**

The Voxtral name is used only to identify the source model. Trademarks and distinctive signs remain the property of their respective owners.

## Repository contents

| Path | Role |
|---|---|
| `pal4/chunk0/decoder.aimodel` | Decoder layers 0–12, 4-bit LUT group32 palettized weights |
| `pal4/chunk1/decoder.aimodel` | Decoder layers 13–25, 4-bit LUT group32 palettized weights |
| `lmhead/lmhead.aimodel` | FP16 language head on ANE |
| `encoder1600/encoder.aimodel` | FP16 audio encoder for short clips and VAD slices |
| `encoder3000/encoder.aimodel` | FP16 audio encoder for longer direct mode |
| `tekken.json` | Mistral tokenizer |
| `config.json` | Source model configuration |
| `processor_config.json` | Audio/text processor configuration |
| `generation_config.json` | Generation configuration |
| `manifest.json` | Size and SHA256 of every manifested file, versions, and provenance |
| `manifest.sha256` | Manifest digest to pin during download |
| `assets/benchmark-wall-time.png` | Chart generated from the validated v5 results |

Each `.aimodel` is a **directory** containing `metadata.json`, `main.mlirb`, and `main.hash`. The machine-dependent compiled cache is not published. The manifest covers 19 model/configuration files in five complete `.aimodel` bundles; this Model Card and the chart are documentation artifacts outside that manifest.

## Integrity and provenance

SHA256 of this release's `manifest.json`:

```text
30e382f1b60981a1b0b1ce80da78c046418c6cf4fcb22c0bcf170c652a702763
```

The loader downloads the manifest first, verifies its pinned SHA256, then downloads only declared files and checks every size and SHA256. It rejects incomplete bundles, undeclared files inside an `.aimodel`, and any manifest change between the two download phases.

Benchmark metadata copied from the validated v5 summary:

- Schema: `bench-gpu-vs-ane/5`
- Campaign timestamp: `2026-12-25T17:34:27+00:00`
- Benchmark source-tree SHA256: `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e`
- `summary.json` SHA256: `1a20f1ad8602c679c2e9e64ab62999d201251c9d9d2f7660c6460dae71674d78`
- `release_metrics_complete=true`
- `powermetrics_validated=true`

The benchmark artifacts retain their own source-tree hash. Later packaging and documentation changes are not presented as a new performance measurement.

## Validated environment

- MacBook Pro **M1 Pro, 32 GB**, macOS **27.2.1**
- Python **3.11.14**
- `coreai-core==1.0.0b3`, `coreai-torch==0.4.3`, `coreai-opt==0.5.0`
- Apple `coreai-models` `python/` subproject at `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`
- `torch==2.9.0`, `transformers==5.12.1`, `mistral-common==1.13.1`
- `huggingface-hub==1.27.0`, `numpy==2.3.5`, `soundfile==0.14.0`
- `ninja==1.13.2` on `PATH` for relevant exports/JIT steps

Expect about **6.6 GiB** of model bundles, plus space for the virtual environment, Core AI compilation cache, and temporary MPSGraph files. First ANE compilation can take several minutes.

## Quick start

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
        revision="v0.1.2",
        manifest_sha256="30e382f1b60981a1b0b1ce80da78c046418c6cf4fcb22c0bcf170c652a702763",
    ).root
)
PY
)"
```

Put your own **16 kHz WAV** at `./audio.wav`, then transcribe a short clip:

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

Stereo input is downmixed; a sampling rate other than 16 kHz is rejected. `encoder1600` covers short clips and VAD slices up to about 10.5 seconds. For direct inference up to about 25 seconds, substitute `encoder3000/encoder.aimodel` and `--t-mel 3000`. `--spec-draft -1` selects greedy decoding; `--spec-draft 32` is the release configuration.

There is no installed `voxtral-ane` console command in v0.1.2; the Python script above is the supported entry point. To re-export the `.aimodel` bundles from the original Mistral checkpoint instead of downloading them, see [`export/`](https://github.com/wittgensteinien/voxtral-ane/tree/v0.1.2/export) and the pinned source revision above.

## Long audio with VAD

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

## v5 benchmark results

Protocol: official Mistral PyTorch **MPS FP16, non-quantized, greedy** baseline versus Core AI/ANE with a 4-bit group32 LUT decoder, FP16 encoders and `lm_head`. One warmup was ignored, followed by the median of three hot runs in the same process. All nine (config × clip) benchmarks ran strictly sequentially in isolated subprocesses, with no resumed runs. `preconditions_compliant=true`, `warnings=[]`, and `release_metrics_reasons=[]`.

| Case | HF MPS FP16 | ANE pal4 greedy | ANE pal4 spec32 | Greedy vs HF | Spec32 vs HF | Spec32 vs greedy |
|---|---:|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 22.868 s | 10.100 s | **6.514 s** | 2.26× | **3.51×** | 1.55× |
| `fr_long_24` (24.8 s) | 56.585 s | 21.850 s | **12.413 s** | 2.59× | **4.56×** | 1.76× |
| `en_long_58` (58.1 s) | 149.882 s | 65.522 s | **39.043 s** | 2.29× | **3.84×** | 1.68× |

Spec32 RTF: **0.610 / 0.501 / 0.672**. This is **offline** transcription, not real-time streaming. `en_long_58` also compares single-pass HF with an ANE VAD/chunking/fusion pipeline.

Child max RSS for spec32 ranged **2.19–4.62 GiB**, versus **9.62–9.63 GiB** for HF MPS FP16; ANE greedy reached **8.23 GiB** on `en_long_58`. These are per-process RSS values, not total unified ANE memory ([`summary.json`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/benchmarks/release/gpu-vs-ane-v5/summary.json)).

WER against ground truth was identical between HF and both ANE decoding modes on these three cases: **0% / 4.48% / 0.68%**. `fr_long_24` has different ANE and HF text, with **4.35% WER ANE vs HF**. On `en_long_58`, normalized WER vs HF is zero, but VAD token IDs are not directly comparable with single-pass HF IDs.

Historical evaluation on 40 FLEURS clips before the release refactoring gave mean WER **13.8% for ANE pal4+spec32 versus 13.7% for HF MPS** (medians 7.9% and 9.7%). These historical figures do not establish general quality equivalence and are not mixed into the v5 table.

Reports: [`summary.md`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/benchmarks/release/gpu-vs-ane-v5/summary.md) and [`powermetrics-release.md`](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/benchmarks/release/gpu-vs-ane-v5/powermetrics-release.md).

### What the speedup does and does not attribute

This comparison measures **complete pipelines**: hardware, runtime, decoder palettization, and decoding strategy all differ. It does not isolate the ANE at equal precision and runtime. The greedy column separates the ANE pal4 pipeline without speculative decoding; the spec32-versus-greedy column shows the additional speculative-decoding contribution (**1.55× / 1.76× / 1.68×**).

**Why these choices?** FP16 exports were residence-bound: working sets above the ~3.3 GB cap caused repeated ~600 ms asset switches, and even the best chunked FP16 setup reached only ~1.15 tok/s. The 2×13 + 4-bit group32 design brought decoder + `lm_head` to ~3.1 GB of `main.mlirb` and removed that switch tax in the isolated bench; spec32 later reached 37.5–37.9 tok/s on the historical short clip and 37.0 tok/s on `fr_long_24` in v5. These are different clips and protocols, not a controlled before/after comparison. See the [architecture rationale](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/docs/current/ARCHITECTURE.md#why-these-choices) and [historical measurements](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.2/docs/archive/PALETTIZATION-2026-12-24.md).

## Validated power and energy over absolute windows

The v5 release power report records `parsed=true`, `alignment_valid=true`, and nine validated (config × clip) runs. Independent revalidation from raw captures and receipt sidecars returned `release_power_metrics_validated=true`.

| Case | HF MPS W (GPU active) | ANE spec32 W (GPU active) | Energy/run HF → spec32 | Energy/run spec32 vs greedy |
|---|---:|---:|---:|---:|
| `fr_10` (10.7 s) | 6.648 W (64.39%) | 2.107 W (0.18%) | 152.11 → 13.34 J (**−91.23%**) | −49.45% |
| `fr_long_24` (24.8 s) | 7.252 W (58.87%) | 2.329 W (0.07%) | 420.79 → 28.91 J (**−93.13%**) | −47.66% |
| `en_long_58` (58.1 s) | 6.921 W (55.69%) | 1.967 W (0.03%) | 997.84 → 77.31 J (**−92.25%**) | −46.84% |

Combined power fell **68.31% / 67.89% / 71.57%** for spec32 versus HF. Mean `ANE Power` for spec32 was **1.887 / 2.094 / 1.760 W**, versus nearly zero for HF. These signals strongly support execution being moved toward the ANE, but do not prove exclusive ANE execution.

Method: absolute `time.time()` run boundaries, sub-second receipt timestamps for every powermetrics header, JSONL sidecars matched to raw output by index/timestamp/`elapsed`, then overlap-weighted means. Hot coverage was **100%** for all nine (config × clip) runs. Tolerances: receipt jitter ≤ **0.5 s**, header residual ≤ **1.5 s**, run skew ≤ **0.05 s**, coverage ≥ **95%**, Combined residual ≤ **5 mW**. Observed maxima: jitter **0.499 s**, header residual **1.395 s**.

**Limits:** powermetrics values are estimates; validation covers format and alignment, not metrological certification. Energy is combined system energy during hot windows, including CPU and background activity—not model-only energy or battery consumption.

## Software validation

- Development suite: **191/191 tests passing**.
- **Historical v0.1.0 clean-room:** fresh-clone/fresh-venv at commit `58ea5c2b36b63121a527310319675ea86d333b02`: exact-lock installation, **19/19** verified HF files in **5/5** bundles, short and long-VAD transcription, explicit cold recompilation of `encoder1600`, both decoder chunks and `lm_head`, then **191/191 tests with 0 skips**. The recompiled `fr_10` output was identical to the preserved warm-cache output. See the [v0.1.0 clean-room report](https://github.com/wittgensteinien/voxtral-ane/blob/v0.1.0/docs/current/CLEANROOM.md). v0.1.2 translates remaining notices, reports, and CLI/code messages to English and removes pre-release scratch/wrapper scripts with no algorithmic or model-bundle changes, and claims no new clean-room transcription or performance measurement.
- Coverage includes pure logic, fake runners, wrappers, manifest generation, mocked HF downloads, benchmark protocols, and real process-group/SIGINT powermetrics capture tests.
- Two corpus-dependent tests skip cleanly when optional local corpora are absent. Fake-runner tests are not a substitute for real ANE inference.
- `encoder3000` was SHA256-verified but not cold-recompiled in that v0.1.0 pass; no cold-compilation claim is made for it.

## Intended use and limitations

- Intended for local ASR research and experimentation, not uncritically for production or safety-critical use.
- No incremental microphone streaming, `launchd` service, or polished end-user CLI.
- Release protocol uses `ctx=512` and `max_new=1024`.
- Never run concurrent ANE loads or benchmarks.
- `NDArray` states and wrappers are recreated for every request.
- Temporary MPSGraph files can remain after process exit; use `tools/clean_ane_temps.sh` between campaigns.
- Child max RSS does not capture all unified ANE memory; the measured process values are reported above.
- Same-machine functional validation is not independent validation on another Mac.

## License and attribution

The source model is **Voxtral Mini 4B Realtime by Mistral AI**, under **Apache-2.0**. Original project code is **Apache-2.0**; see `LICENSE` and `NOTICE` in the code repository. Apple BSD-3-Clause and kmeans1d MIT licenses are preserved in `licenses/`. This independent community project is not endorsed or sponsored by Mistral AI or Apple.
