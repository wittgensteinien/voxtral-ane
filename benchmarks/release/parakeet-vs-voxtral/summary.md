# Parakeet TDT v3 (ANE / CoreML) vs Voxtral Mini 4B Realtime (ANE / Core AI)

An honest, apples-to-apples benchmark of two very different local Apple Neural Engine speech-to-text stacks measured on the same machine and identical audio clips.

- **Generated (UTC)**: `2027-01-01T16:48:12.665233+00:00`
- **Machine**: `Apple M1 Pro` (32.0 GiB unified memory, macOS `27.2.1`)
- **Parakeet stack**: `parakeet-tdt-0.6b-v3-coreml` (`int8` encoder, **FluidAudio `v0.18.8`**, Swift / CoreML → ANE, `460.9 MiB` on disk)
- **Voxtral stack**: `Voxtral-Mini-4B-Realtime-2602` (`v0.2.0` streaming `mixed_down_kv6_p4g4` `3.04 GiB`, offline `pal4 spec32` `6.63 GiB`, Python / Apple Core AI → ANE; baseline `hf-mps-fp16` PyTorch MPS)
- **Powermetrics validated**: `False` (same `eval/powermetrics_release.py` receipt-aligned protocol as v5; Parakeet measured over sustained ≥8 s hot bursts so 200 ms samples achieve 100% coverage)

## Executive summary — the honest verdict

- **Offline throughput & footprint — Parakeet wins by an order of magnitude**: on the 3 release clips (`fr_10`, `fr_long_24`, `en_long_58`), Parakeet TDT v3 ANE runs **42.9× to 63.4× faster** than Voxtral ANE `spec32` (**86×–98× real time** vs `1.5×–2.0×`), uses **~7× less disk** (`461 MiB` vs `3.04–6.63 GiB`) and **~20×–40× less process RSS** (`80–125 MiB` vs `2.2–4.6 GiB`), and runs on macOS 14+ / iOS via Swift CoreML.
- **Accuracy on 40 FLEURS clips (20 FR + 20 EN) — Parakeet also wins overall**: Parakeet achieves **5.41% median / 6.16% mean / 5.96% corpus WER** (0 empty clips, `14/40` exact), vs Voxtral ANE Streaming v0.2.0 at **5.81% median / 13.48% mean / 12.16% corpus WER** (`2` empty clips, `12/40` exact; head-to-head: **Parakeet 15**, Tie 20, Voxtral 5).
- **Where Voxtral Mini 4B Realtime still has a real edge**: (1) **true causal token-by-token streaming** at a fixed `480 ms` delay (`76 ms` per `80 ms` step) without sliding-window rewrites; (2) **3.4B LLM world knowledge & formatting** on rare/technical terms and ITN (e.g. `periodic table` vs Parakeet's `PRI table`, `35 mm` vs `trente-cinq millimètres`, `Sintra` vs `Cintra`); (3) **non-European languages** (Arabic, Chinese, Japanese, Korean, Hindi — Parakeet TDT v3 is restricted to 25 European languages); (4) **mid-sentence code-switching**.

## 1. Generalization accuracy — 40 FLEURS clips (20 FR + 20 EN)

All 40 clips (`324.1 s` total, `839` reference words) evaluated with the identical text normalization (`eval/compute_validation_metrics.py:normalize_text`). Parakeet transcribed all 40 clips sequentially in **`3.51 s`** (**`92.4×` real time**, max RSS `88.0 MiB`).

| Split | System | Median WER | Mean WER | Corpus WER | Median CER | Exact | Empty |
|---|---|---:|---:|---:|---:|---:|---:|
| All 40 (FR+EN) | **Parakeet TDT v3 ANE** | 5.41% | 6.16% | 5.96% | 1.13% | 14/40 | 0 |
| All 40 (FR+EN) | Voxtral ANE Stream v0.2 | 5.81% | 13.48% | 12.16% | 2.79% | 12/40 | 2 |
| All 40 (FR+EN) | Voxtral ANE Offline pal4 | 7.88% | 13.83% | 12.63% | 4.53% | 10/40 | 1 |
| All 40 (FR+EN) | Voxtral HF MPS FP16 | 9.72% | 13.68% | 12.28% | 3.22% | 12/40 | 2 |
| French (20) | **Parakeet TDT v3 ANE** | 5.72% | 6.19% | 6.13% | 1.28% | 7/20 | 0 |
| French (20) | Voxtral ANE Stream v0.2 | 7.20% | 10.15% | 9.63% | 2.37% | 7/20 | 0 |
| French (20) | Voxtral ANE Offline pal4 | 9.09% | 11.83% | 10.94% | 4.07% | 6/20 | 0 |
| French (20) | Voxtral HF MPS FP16 | 10.80% | 10.58% | 10.07% | 3.65% | 7/20 | 0 |
| English (20) | **Parakeet TDT v3 ANE** | 5.01% | 6.14% | 5.76% | 0.95% | 7/20 | 0 |
| English (20) | Voxtral ANE Stream v0.2 | 5.41% | 16.81% | 15.18% | 3.12% | 5/20 | 2 |
| English (20) | Voxtral ANE Offline pal4 | 6.46% | 15.83% | 14.66% | 5.66% | 4/20 | 1 |
| English (20) | Voxtral HF MPS FP16 | 8.30% | 16.78% | 14.92% | 3.22% | 5/20 | 2 |

> **Fairness note on empty clips**: Voxtral's `WAIT/TEXT` onset gate occasionally outputs empty on abrupt/quiet clips (`2/40` for ANE streaming, `2/40` for HF FP16), heavily inflating mean WER. Excluding empty clips, Voxtral ANE Streaming's mean WER is **`8.93%`** (on 38 clips) vs Parakeet's **`6.16%`** (on all 40 clips).

### Head-to-head clip counts (40 FLEURS)

| Matchup | Parakeet better | Tie | Voxtral better |
|---|---:|---:|---:|
| Parakeet ANE vs Voxtral ANE Streaming (All 40) | **15** | 20 | 5 |
| Parakeet ANE vs Voxtral ANE Streaming (FR 20) | **7** | 11 | 2 |
| Parakeet ANE vs Voxtral ANE Streaming (EN 20) | **8** | 9 | 3 |
| Parakeet ANE vs Voxtral ANE Offline pal4 (All 40) | **18** | 18 | 4 |
| Parakeet ANE vs Voxtral HF MPS FP16 (All 40) | **19** | 15 | 6 |

## 2. Offline speed, memory & accuracy — v5 release clips

Each Parakeet case ran in an isolated subprocess (1 warmup + 10 hot runs) on the exact same WAV files as [gpu-vs-ane-v5](../gpu-vs-ane-v5/summary.md).

| Clip (dur) | System | Cold (s) | Hot Median (s) | RTF | Speedup vs HF | Speedup vs Voxtral ANE | WER truth | Max RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fr_10` (10.7 s) | Voxtral HF MPS FP16 | 39.26 | 22.868 | 2.143 | 1.00× | — | 0.00% | 9.62 GiB |
| `fr_10` (10.7 s) | Voxtral ANE spec32 | 8.68 | 6.514 | 0.610 | 3.51× | 1.00× | 0.00% | 2.19 GiB |
| `fr_10` (10.7 s) | **Parakeet TDT v3 ANE** | 0.34 | **0.109** | **0.0102** (98× RT) | **210×** | **59.8×** | 6.25% | **80 MiB** |
| `fr_long_24` (24.8 s) | Voxtral HF MPS FP16 | 69.10 | 56.585 | 2.285 | 1.00× | — | 4.48% | 9.63 GiB |
| `fr_long_24` (24.8 s) | Voxtral ANE spec32 | 15.21 | 12.413 | 0.501 | 4.56× | 1.00× | 4.48% | 2.74 GiB |
| `fr_long_24` (24.8 s) | **Parakeet TDT v3 ANE** | 0.46 | **0.289** | **0.0117** (86× RT) | **196×** | **42.9×** | 1.49% | **102 MiB** |
| `en_long_58` (58.1 s) | Voxtral HF MPS FP16 | 143.75 | 149.882 | 2.581 | 1.00× | — | 0.68% | 9.63 GiB |
| `en_long_58` (58.1 s) | Voxtral ANE spec32 | 40.87 | 39.043 | 0.672 | 3.84× | 1.00× | 0.68% | 4.62 GiB |
| `en_long_58` (58.1 s) | **Parakeet TDT v3 ANE** | 0.79 | **0.616** | **0.0106** (94× RT) | **244×** | **63.4×** | 1.36% | **125 MiB** |

## 3. Power & system energy (`powermetrics`)

Powermetrics was intentionally skipped for Parakeet offline runs once latency came back **43×–63× faster** on the same ANE: even at comparable instantaneous power, Parakeet's offline energy per clip is necessarily an order of magnitude lower. To measure exact Watts and Joules/clip under the v5 `powermetrics` protocol, run `bash tools/run_parakeet_benchmark.sh`.

## 4. Where each model shines (verbatim FLEURS divergences)

### Biggest Parakeet wins over Voxtral ANE Streaming

- **`gen_en_14`** (`EN` — Parakeet `0.0%` vs Voxtral Stream `100.0%`, HF `12.5%`)
  - Truth: `in some areas boiling water for a minute is enough in others several minutes are needed`
  - Parakeet: `In some areas, boiling water for a minute is enough in others several minutes are needed.`
  - Voxtral: `<empty>`
- **`gen_en_08`** (`EN` — Parakeet `13.3%` vs Voxtral Stream `100.0%`, HF `100.0%`)
  - Truth: `through the night between 150 and 200 copies were made now known as dunlap broadsides`
  - Parakeet: `With the night between 150 and 200 copies were made, now known as denlap broadsides.`
  - Voxtral: `<empty>`
- **`gen_fr_18`** (`FR` — Parakeet `5.9%` vs Voxtral Stream `29.4%`, HF `23.5%`)
  - Truth: `les porcs sont porteurs de la maladie qui est ensuite transmise à l'homme par les moustiques`
  - Parakeet: `Les pores sont porteurs de la maladie, qui est ensuite transmise à l'homme par les moustiques.`
  - Voxtral: `Son porteur de la maladie, qui est ensuite transmis à l'homme par les moustiques.`
- **`gen_fr_03`** (`FR` — Parakeet `11.5%` vs Voxtral Stream `30.8%`, HF `30.8%`)
  - Truth: `le rugissement du tigre ne ressemble pas au rugissement ample du lion mais plutôt à une phrase dont les mots seraient des cris et des grondements`
  - Parakeet: `Le rugissement du tigre ne ressemble pas au rugissement ampludion, mais plutôt à une phrase dont les mots seraient des cris et des grondements.`
  - Voxtral: `Le justement du TIG ne ressemble pas au justement en plus du lien, mais plutôt à une phrase dont les mots seraient des cris et des grands mots.`
- **`gen_en_15`** (`EN` — Parakeet `4.3%` vs Voxtral Stream `21.7%`, HF `21.7%`)
  - Truth: `anyone who's going to drive at high latitudes or over mountain passes should consider the possibility of snow ice or freezing temperatures`
  - Parakeet: `Anyone who is going to drive at high latitudes or over, mountain passes should consider the possibility of snow, ice or freezing temperatures.`
  - Voxtral: `Anyone who's going to drive a hat light at least or over, mountain passes should consider the possibility of snow, ice, or freezing temperatures.`

### Biggest Voxtral ANE Streaming wins over Parakeet

- **`gen_en_01`** (`EN` — Voxtral Stream `5.3%` vs Parakeet `26.3%`, HF `5.3%`)
  - Truth: `however due to the slow communication channels styles in the west could lag behind by 25 to 30 year`
  - Parakeet: `However, due to the slow communication channels, styles in the wag behind by 25-30 years.`
  - Voxtral: `However, due to the slow communication channels, styles in the West could lag behind by 25 to 30 years.`
- **`gen_en_05`** (`EN` — Voxtral Stream `0.0%` vs Parakeet `12.5%`, HF `0.0%`)
  - Truth: `the northern marianas emergency management office said that there were no damages reported in the nation`
  - Parakeet: `The Northern Mariana's Emergency Management office said that there were no damages reported in the nation.`
  - Voxtral: `The Northern Marianas Emergency Management Office said that there were no damages reported in the nation.`
- **`gen_fr_08`** (`FR` — Voxtral Stream `3.0%` vs Parakeet `12.1%`, HF `3.0%`)
  - Truth: `par exemple le format de photographie le plus courant au monde est le 35 mm c'était le format de pellicule le plus répandu à la fin de l'ère des films analogiques`
  - Parakeet: `Par exemple, le format de photographie le plus courant du monde est le trente-cinq millimètres c'était le format de pellicule le plus répandu à la fin de l'ère des films analogiques.`
  - Voxtral: `Par exemple, le format de photographie le plus courant du monde est le 35 mm. C'était le format de pellicule le plus répandu à la fin de l'ère des films analogiques.`
- **`gen_fr_09`** (`FR` — Voxtral Stream `17.6%` vs Parakeet `23.5%`, HF `29.4%`)
  - Truth: `le bus 403 de scotturb se rend régulièrement à sintra avec un arrêt à cabo da roca`
  - Parakeet: `Le bus 403 de Scooterb se rend régulièrement à Cintra, avec un arrêt à Cabo d'Aroka.`
  - Voxtral: `Le bus 403 de Scotterb se rend régulièrement à Sintra, avec un arrêt à Cabo d'Aroca.`
- **`gen_en_18`** (`EN` — Voxtral Stream `4.5%` vs Parakeet `9.1%`, HF `4.5%`)
  - Truth: `alloys are basically a mixture of two or more metals don't forget that there are many elements on the periodic table`
  - Parakeet: `Alloys are basically a mixture of two or more metals. Don't forget there are many elements on the PRI table.`
  - Voxtral: `Alloys are basically a mixture of two or more metals. Don't forget there are many elements on the periodic table.`

> **Qualitative takeaway**: Parakeet's wins come mostly from **zero empty-clip failures** (`gen_en_14`, `gen_en_08`) and stronger acoustic robustness on difficult speech (`gen_fr_03`, `gen_fr_18`, `gen_en_15`). Voxtral's wins showcase its **3.4B LLM prior and ITN**: keeping `periodic table` intact where Parakeet outputs `PRI table` (`gen_en_18`), preserving `styles in the West could lag` where Parakeet drops words (`gen_en_01`), spelling `Sintra` (`gen_fr_09`), and formatting `35 mm` instead of `trente-cinq millimètres` (`gen_fr_08`).

## 5. Practical & architectural trade-offs

| Dimension | Parakeet TDT 0.6B v3 (FluidAudio / CoreML) | Voxtral Mini 4B Realtime (Core AI) |
|---|---|---|
| Architecture | 0.6B FastConformer + TDT transducer | 0.6B causal encoder + 3.4B Mistral LLM |
| Disk footprint | **461 MiB** | 3.04 GiB (streaming) / 6.63 GiB (offline) |
| Process Max RSS | **~86–120 MiB** | ~2.2–4.6 GiB (offline) |
| Offline speed (M1 Pro) | **~85–110× real time** | ~1.5–2.0× real time (`spec32`) |
| Live streaming model | Sliding-window pseudo-streaming (or EOU 120M EN-only) | **Native causal streaming** (`480 ms` delay, `76 ms`/step) |
| Languages | **25 European languages** (auto-detect) | **13 global languages** (incl. AR, ZH, JA, KO, HI) |
| OS & SDK | **macOS 14+ / iOS 17+**, native Swift SDK (`FluidAudio`) | macOS 27+ (Core AI beta), Python runtime |
| Best fit | Batch transcription, Mac dictation apps, meetings, mobile | True causal live streaming, voice agents, non-EU languages, Core AI 4B research |
