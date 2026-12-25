# Benchmark de release — GPU (HF MPS FP16) vs ANE

Campagne générée le 2026-12-25T17:34:27+00:00 (UTC).

- Machine : Darwin arm64 (release 27.2.0), Python 3.11.14
- CPU : Apple M1 Pro ; mémoire : 32.00 Gio
- Révision source : `8160ae27f7475eb76809dc4ac296817a05fc60e8` ; coreai-models : `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`
- source_tree_sha256 : `bbea7615761899d835d982819588560780885b55b804e5317a4f45b61cf0c34e` (143 fichiers)
- Algorithme source_tree : sha256 streaming, fichiers triés par chemin relatif POSIX : relative_path + NUL + octets du fichier + NUL ; groupes Python runtime/eval/export/tools/tests/scripts + pyproject.toml + requirements-lock.txt + tools/run_release_benchmark.sh. Le wrapper shell est inclus depuis le correctif powermetrics/reprise ; le périmètre n'est donc plus strictement identique à celui du smoke historique.
- dtype figé : float16 ; runs à chaud : 3
- Swap used : 0 octets
- Loadavg (informatif, non bloquant) : [27.708, 37.46, 18.119]
- CPU idle : médiane 97.56 % (seuil 90.0 %), échantillons [97.71, 97.38, 97.56], minimum 97.38 %
- Méthode CPU : top -l 4 -n 0 -stats cpu ; premier échantillon cumulatif ignoré, médiane des trois échantillons d'intervalle suivants ; erreur : None
- Processus ANE/benchmark au pré-vol : [] ; erreur : None
- **preconditions_compliant : True** (swap/CPU idle/processus ANE/runs)
- **release_metrics_complete : True**

## Avertissements

- Aucun.

## Résultats (runs chauds, même process, warmup ignoré)

| Config | Cas | Cold (s) | Médiane (s) | RTF | Min (s) | Max (s) | tok/s | WER vérité | WER vs HF | Alertes |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 39.26 | 22.868 | 2.143 | 22.587 | 23.182 | 6.3 | 0.0 % | — | — |
| hf-mps-fp16 | fr_long_24 | 69.10 | 56.585 | 2.285 | 55.031 | 62.444 | 5.7 | 4.5 % | — | — |
| hf-mps-fp16 | en_long_58 | 143.75 | 149.882 | 2.581 | 126.026 | 156.609 | 4.9 | 0.7 % | — | — |
| ane-pal4-greedy | fr_10 | 17.42 | 10.100 | 0.947 | 9.490 | 10.775 | 17.7 | 0.0 % | 0.0 % | — |
| ane-pal4-greedy | fr_long_24 | 25.07 | 21.850 | 0.882 | 21.791 | 21.971 | 17.7 | 4.5 % | 4.3 % | — |
| ane-pal4-greedy | en_long_58 | 69.67 | 65.522 | 1.128 | 65.370 | 65.695 | 16.9 | 0.7 % | 0.0 % | — |
| ane-pal4-spec32 | fr_10 | 8.68 | 6.514 | 0.610 | 5.903 | 6.582 | 30.8 | 0.0 % | 0.0 % | — |
| ane-pal4-spec32 | fr_long_24 | 15.21 | 12.413 | 0.501 | 12.404 | 12.418 | 37.0 | 4.5 % | 4.3 % | — |
| ane-pal4-spec32 | en_long_58 | 40.87 | 39.043 | 0.672 | 38.368 | 40.478 | 34.8 | 0.7 % | 0.0 % | — |

## Mémoire / Puissance (par config et par cas)

| Config | Cas | Max RSS (Gio) | Powermetrics | SHA256 brut |
|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 9.62 | brut capturé (2283139 octets), parsed=True, capture_valid=True | `71d18711817a6319…` |
| hf-mps-fp16 | fr_long_24 | 9.63 | brut capturé (5088262 octets), parsed=True, capture_valid=True | `0da42117dce2ac8f…` |
| hf-mps-fp16 | en_long_58 | 9.63 | brut capturé (11907093 octets), parsed=True, capture_valid=True | `aae9b03588f3e9b4…` |
| ane-pal4-greedy | fr_10 | 2.65 | brut capturé (1004117 octets), parsed=True, capture_valid=True | `0db8014ead6c791a…` |
| ane-pal4-greedy | fr_long_24 | 4.11 | brut capturé (1883767 octets), parsed=True, capture_valid=True | `26c152c5daf75845…` |
| ane-pal4-greedy | en_long_58 | 8.23 | brut capturé (5407588 octets), parsed=True, capture_valid=True | `f8e885c36935e44c…` |
| ane-pal4-spec32 | fr_10 | 2.19 | brut capturé (589500 octets), parsed=True, capture_valid=True | `39e789c3bf940f67…` |
| ane-pal4-spec32 | fr_long_24 | 2.74 | brut capturé (1097873 octets), parsed=True, capture_valid=True | `aadf801f9781d6cb…` |
| ane-pal4-spec32 | en_long_58 | 4.62 | brut capturé (3215920 octets), parsed=True, capture_valid=True | `186bae520b567d9d…` |

SHA256 tronqué à 16 caractères dans ce tableau ; valeur complète dans `summary.json`. Max RSS = RSS du processus enfant, PAS la mémoire unifiée ANE exhaustive. parsed=true exige la validation du format, du sidecar de réception et de l'alignement absolu des runs chauds.

## Puissance validée sur les fenêtres chaudes absolues

| Config | Cas | Combiné W | CPU W | ANE W | GPU usage W | GPU actif % | J/run | Couverture | Gigue max (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hf-mps-fp16 | fr_10 | 6.648 | 1.892 | 0.000 | 4.757 | 64.39 | 152.11 | 100.00 % | 0.013 |
| hf-mps-fp16 | fr_long_24 | 7.252 | 2.679 | 0.000 | 4.573 | 58.87 | 420.79 | 100.00 % | 0.024 |
| hf-mps-fp16 | en_long_58 | 6.921 | 2.074 | 0.000 | 4.847 | 55.69 | 997.84 | 100.00 % | 0.499 |
| ane-pal4-greedy | fr_10 | 2.608 | 0.412 | 2.195 | 0.000 | 0.11 | 26.40 | 100.00 % | 0.018 |
| ane-pal4-greedy | fr_long_24 | 2.525 | 0.273 | 2.252 | 0.000 | 0.02 | 55.23 | 100.00 % | 0.022 |
| ane-pal4-greedy | en_long_58 | 2.219 | 0.241 | 1.978 | 0.000 | 0.05 | 145.44 | 100.00 % | 0.022 |
| ane-pal4-spec32 | fr_10 | 2.107 | 0.220 | 1.887 | 0.000 | 0.18 | 13.34 | 100.00 % | 0.019 |
| ane-pal4-spec32 | fr_long_24 | 2.329 | 0.235 | 2.094 | 0.000 | 0.07 | 28.91 | 100.00 % | 0.021 |
| ane-pal4-spec32 | en_long_58 | 1.967 | 0.207 | 1.760 | 0.000 | 0.03 | 77.31 | 100.00 % | 0.041 |

Puissances estimées par powermetrics ; énergie système pendant les runs, CPU et arrière-plan inclus, pas énergie du modèle seul ni preuve d'exclusivité ANE.

## Notes de protocole

- Baseline hf-mps-fp16 = runtime officiel Mistral PyTorch MPS (VoxtralRealtimeForConditionalGeneration.from_pretrained, dtype=float16, device_map='mps', eval, generate do_sample=False num_beams=1), FP16 non quantifiée ; ce n'est pas un runtime GPU quantifié tiers et le dtype est figé (ne pas le considérer interchangeable avec du BF16).
- Scopes : cold_wall_seconds = imports + chargement + préparation/validation + premier appel, mesurés depuis --parent-start ; le premier appel (warmup) est ignoré pour la médiane mais conservé ; les runs chauds ont lieu dans le même processus, modèle déjà chargé ; planning_seconds et validation_seconds (cas VAD) sont hors chaud mais inclus dans cold_wall.
- ANE : fallback='none' pour ane-pal4-greedy ET ane-pal4-spec32 afin d'isoler le decode ; le fallback auto est validé séparément par le smoke (benchmarks/release/step1-smoke.md).
- Cas VAD en_long_58 : plan_vad_segments calculé UNE fois avant le warmup avec les défauts du CLI (target 8.5, max 10.5, min 3, overlap 0.5, allow_forced=False, threshold -80 dB, min_silence 250 ms, max_gap 80 ms, edge 40 ms) et ProcessorValidator.validate une fois ; la planification n'est pas répétée à chaque run ; à chaque appel chaud les tranches sont séquentielles (slices start_sample:end_sample, même pipeline) puis merge_vad_texts, fusion DANS le timing chaud ; WER calculé après le timing. ids_vs_hf n'y est JAMAIS calculé (IDs concaténés par tranches non comparables au mono-passe HF) ; si fusion_reliable=false pour un run, quality_interpretable=false et les WER/CER/exact de CE run sont None et exclus des agrégats (comme eval/vad_chunk_validate.py).
- Mémoire : max_rss_bytes = RSS max du processus enfant, pas une mesure exhaustive de la mémoire unifiée ANE ; les champs mps_* sont des instantanés courants, pas des pics (voir memory_method).
- powermetrics : Flux brut powermetrics capturé hors dépôt avec SHA256 du brut et du sidecar de réception. capture_valid qualifie seulement le flux technique. parsed=true exige le format métier validé, les timestamps absolus des runs chauds, les timestamps de réception des échantillons, les résidus dans les tolérances et une couverture chaude suffisante. Les puissances restent des estimations powermetrics ; aucune exclusivité ANE n'en est déduite.
- Références HF pour WER/CER vs HF et compare_ids = les JSON hf-mps-fp16 nouveaux ou repris avec validation via --hf-json ; les anciennes références hf-mps de validation ne sont jamais utilisées. Une reprise est tracée par le SHA256 du JSON et rend le résumé diagnostique incomplet. Si texts_ids_identical_across_runs=false côté HF, la référence est instable : la comparaison vs HF est signalée comme non stable dans les avertissements.
- HF : les IDs générés = prompt + tokens générés, prompt_tokens est enregistré ; le wall HF inclut recréation des inputs (preprocessing, comme ANE) + generate sous no_grad + batch_decode ; tok/s HF = tokens générés / generate_seconds ; pas de empty_cache entre les runs d'un même cas (nettoyage entre enfants = fin de process).
- ANE direct : AnePipeline(PipelineConfig(...)).load une fois puis transcribe(wav, sr, spec_draft=..., max_new=1024, fallback='none', seed=0) ; states/wrappers recréés par le pipeline à chaque appel, jamais réutilisés.
- Exécution strictement séquentielle : un sous-processus par config ET par cas ; encoder1600 et encoder3000 ne résident jamais ensemble.
- Bimodalité éventuelle des runs à examiner via min/max ; aucune conclusion non prouvée n'est tirée de ces écarts.
- preconditions_compliant (swap/CPU idle/processus ANE/runs) ne préjuge PAS de release_metrics_complete : cette dernière exige aussi toutes les métriques requises, des runs identiques, une fusion fiable, une référence HF stable et une puissance demandée puis validée (powermetrics requested=true et parsed=true) ; si l'une de ces conditions manque, release_metrics_complete=false.
- source_tree_sha256 : sha256 streaming, fichiers triés par chemin relatif POSIX : relative_path + NUL + octets du fichier + NUL ; groupes Python runtime/eval/export/tools/tests/scripts + pyproject.toml + requirements-lock.txt + tools/run_release_benchmark.sh. Le wrapper shell est inclus depuis le correctif powermetrics/reprise ; le périmètre n'est donc plus strictement identique à celui du smoke historique..
