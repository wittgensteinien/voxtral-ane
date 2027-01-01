# Post-Mortem: Why We Are Wrapping Up `voxtral-ane` After Benchmarking Parakeet TDT v3 on ANE

**TL;DR:** Getting Mistral's 4-billion-parameter **Voxtral Mini 4B Realtime** to stream live on the Apple Neural Engine at `< 1.0×` real time (`75.9 ms` per `80 ms` step, `≈2 W`, `< 0.2%` GPU) was a great Apple Core AI engineering challenge. Before building a Mac dictation app or local STT server on top of it, we ran an honest head-to-head benchmark against **NVIDIA Parakeet TDT 0.6B v3** running on the same M1 Pro ANE via **FluidAudio** (`v0.18.8`, Swift / CoreML).

For **most local Mac speech-to-text use cases (batch transcription, dictation apps, European languages)**, **Parakeet TDT v3 on ANE wins decisively**: **43×–63× faster offline**, **7× smaller on disk**, **20×–40× lower process RSS**, and **lower overall WER on 40 FLEURS FR+EN clips** (`5.96%` corpus WER / `0` empty clips vs `12.16%` / `2` empty clips).

Rather than sinking more time into turning `voxtral-ane` into a consumer STT product on the wrong architecture for that job, we are **wrapping up active feature work at `v0.2.0`** and publishing the full benchmark and engineering lessons learned.

**[Full Parakeet vs Voxtral Benchmark Report](../../benchmarks/release/parakeet-vs-voxtral/summary.md)**

---

## 1. The numbers that settled it

Measured on the exact same **MacBook Pro M1 Pro (32 GiB, macOS 27.2.1)** and identical audio clips (same text normalization via [`eval/compute_validation_metrics.py`](../../eval/compute_validation_metrics.py)):

![Offline transcription speed comparison: Voxtral GPU vs Voxtral ANE vs Parakeet ANE](../assets/parakeet-vs-voxtral-speed-energy.png)

![40 FLEURS FR+EN Corpus WER and head-to-head clip outcomes](../assets/parakeet-vs-voxtral-fleurs-wer.png)

### At a glance

| Metric | Parakeet TDT 0.6B v3 (FluidAudio / CoreML) | Voxtral Mini 4B Realtime (Core AI ANE) |
|---|---:|---:|
| **Disk footprint** | **461 MiB** | 3.04 GiB (streaming) / 6.63 GiB (offline) |
| **Process Max RSS** | **80–125 MiB** | 2.19–4.62 GiB (offline) |
| **Offline speed (`fr_10` / `fr_long_24` / `en_long_58`)** | **0.109 s / 0.289 s / 0.616 s** (`86×–98×` RT) | 6.51 s / 12.41 s / 39.04 s (`1.5×–2.0×` RT) |
| **40 FLEURS clips total time (`324.1 s` audio)** | **3.51 s** (`92.4×` RT) | ≈308 s streaming (`1.05×` RT) |
| **40 FLEURS FR+EN Corpus WER** | **5.96%** (FR `6.13%`, EN `5.76%`) | 12.16% streaming (FR `9.63%`, EN `15.18%`) |
| **40 FLEURS Median / Mean WER** | **5.41% / 6.16%** (`0` empty) | 5.81% / 13.48% (`8.93%` excl. `2` empty) |
| **40 FLEURS Head-to-head** | **15 wins** / 20 ties / 5 losses | 5 wins / 20 ties / 15 losses |
| **OS & runtime** | **macOS 14+ / iOS 17+**, native Swift SDK | macOS 27+ (Core AI beta), Python runtime |

We intentionally skipped running `sudo powermetrics` on Parakeet once the latency gap came back at **43×–63×**: running on the same ANE for ~1/50th of the time makes Parakeet's offline energy per clip an order of magnitude lower by construction. (The `powermetrics` runner remains in [`tools/run_parakeet_benchmark.sh`](../../tools/run_parakeet_benchmark.sh) if anyone wants exact Joules/clip.)

---

## 2. Where Voxtral Mini 4B Realtime still wins

This isn't a blanket "4B models are useless for speech" conclusion — the comparison also exposed the exact niches where a 3.4B LLM backbone + causal audio encoder still beats a 0.6B transducer:

1. **True causal token-by-token streaming (`480 ms` fixed delay)** — Voxtral emits a stable stream at `76 ms` per `80 ms` audio step without sliding-window rewrites. Parakeet TDT v3 is fundamentally an offline/sliding-window architecture (FluidAudio's true streaming Parakeet EOU is a 120M English-only model).
2. **Non-European languages** — Voxtral supports Arabic, Chinese, Japanese, Korean, and Hindi alongside 8 European languages. Parakeet TDT v3 is limited to 25 European languages.
3. **LLM world knowledge & inverse text normalization (ITN)** — On the 5 FLEURS clips where Voxtral Streaming beat Parakeet, the gap came directly from language-model prior and formatting:
   - `gen_en_18`: Voxtral kept `"periodic table"` where Parakeet emitted `"PRI table"`.
   - `gen_en_01`: Voxtral preserved `"styles in the West could lag behind by 25 to 30 years"` where Parakeet dropped words (`"styles in the wag behind by 25-30 years"`).
   - `gen_fr_09`: Voxtral spelled `"Sintra"` where Parakeet wrote `"Cintra"`.
   - `gen_fr_08`: Voxtral formatted `"35 mm."` where Parakeet wrote `"trente-cinq millimètres"`.

For pure transcription of European languages on a Mac, however, those 5 wins do not outweigh Parakeet's 15 wins, zero empty-clip failures, 50× faster offline speed, and 7×–30× smaller memory/disk footprint.

---

## 3. Why this project was still worth building (technical lessons)

Even though Parakeet is the pragmatic choice for local Mac STT, `voxtral-ane` solved a set of **Apple Core AI / ANE engineering problems for 4B autoregressive multimodal models** that rarely show up in `< 1B` CoreML models and transfer directly to future work:

1. **Respecting the ANE residency cliff (~1.7 GiB across 4 live assets on M1 Pro)**
   Loading too many gigabytes of weights across concurrent Core AI models triggers `600–1,200 ms` per-token asset evictions. Splitting the 26-layer decoder into two 13-layer chunks and moving `embed_tokens` (`131,072 × 3,072` FP16) to a CPU `mmap` lookup (`≈0.02 ms`/step) removed `384 MiB` of ANE working set and kept all four streaming bundles permanently resident.
2. **Targeted mixed-precision palettization beats uniform 4-bit**
   Uniform 4-bit `group32` caused `33.7%` average L2 hidden-state error and cold-start word corruptions. Promoting only the GQA `k_proj`/`v_proj` matrices (4× smaller than `q`/`o` due to 8 KV heads vs 32 Q heads) and `mlp.down_proj` to 6-bit `group64`, while tightening remaining weights to 4-bit `group4` (`mixed_down_kv6_p4g4`), cut hidden-state L2 error from **`33.7% → 9.7%`** for just `+219 MiB`.
3. **Speculative decoding works cleanly on ANE**
   Drafting 32 tokens in parallel (`--spec-draft 32`) delivered an additional `1.55×–1.76×` offline speedup over greedy ANE decoding with zero WER loss on the release clips.
4. **Watch out for the `coreai-core==1.0.0b3` Python `IOSurface` retention leak**
   Awaiting `InferenceFunction.__call__` retains output `_NDArray` / `IOSurface` handles on the internal `_asyncio.Future`, growing by ≈2 IOSurfaces per call and aborting with `SIGTRAP` after ~3,200 steps (~4 minutes). Invoking `fn._function(...)` directly and clearing `raw_results` in a `finally` block ([`runtime/coreai_call.py`](../../runtime/coreai_call.py)) kept process IOSurface count completely flat (`47 → 47`) across 4,463 continuous steps.
5. **Specialized architectures still crush general LLMs on narrow perception tasks**
   A 0.6B FastConformer + TDT transducer compiled to CoreML beats a 4B autoregressive Audio-LLM by ~50× in offline speed and outperforms it in overall FLEURS FR+EN WER. The takeaway for future Core AI / ANE work is clear: **target workloads where a tiny specialized model cannot replace a 3B–4B LLM** — such as low-power background LLMs/VLMs (`~2 W` on ANE while keeping the GPU free), Speech-to-Speech / Audio-LLM understanding, or real-time neural TTS.

---

## 4. Status & recommendations going forward

- **Need fast, lightweight local speech-to-text on Apple Silicon (EU languages, dictation, meetings, iOS/macOS)?** Use **[FluidAudio](https://github.com/FluidInference/FluidAudio) + Parakeet TDT v3**.
- **Need true `480 ms` causal streaming, non-European languages (AR/ZH/JA/KO/HI), or an open-source reference for 4B multimodal models on Apple Core AI / ANE?** `voxtral-ane` (`v0.2.0`) remains available, tested (228 unit tests), and reproducible with verified Hugging Face weights.
- **Maintenance status:** Complete as a research & engineering reference at `v0.2.0`; no consumer dictation app or STT server planned on top of it.
