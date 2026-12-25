# Benchmark de release — GPU (HF MPS FP16) vs ANE

Campagne générée le 2026-12-25T16:02:35+00:00 (UTC).

- Machine : Darwin arm64 (release 27.2.0), Python 3.11.14
- CPU : Apple M1 Pro ; mémoire : 32.00 Gio
- Révision source : `8160ae27f7475eb76809dc4ac296817a05fc60e8` ; coreai-models : `4854e6536ce29da9e4c6637b1b07d5c5d84294c0`
- source_tree_sha256 : `acf3e69ec0a735f376a39aba5e08435399a120924dc3be5ed1cc8e6277b847ef` (136 fichiers)
- Algorithme source_tree : sha256 streaming, fichiers triés par chemin relatif POSIX : relative_path + NUL + octets du fichier + NUL ; groupes Python runtime/eval/export/tools/tests/scripts + pyproject.toml + requirements-lock.txt + tools/run_release_benchmark.sh. Le wrapper shell est inclus depuis le correctif powermetrics/reprise ; le périmètre n'est donc plus strictement identique à celui du smoke historique.
- dtype figé : float16 ; runs à chaud : 3
- Swap used : 0 octets
- Loadavg (informatif, non bloquant) : [3.309, 17.69, 14.36]
- CPU idle : médiane 96.77 % (seuil 90.0 %), échantillons [96.2, 97.58, 96.77], minimum 96.2 %
- Méthode CPU : top -l 4 -n 0 -stats cpu ; premier échantillon cumulatif ignoré, médiane des trois échantillons d'intervalle suivants ; erreur : None
- Processus ANE/benchmark au pré-vol : [] ; erreur : None
- **preconditions_compliant : True** (swap/CPU idle/processus ANE/runs)
- **release_metrics_complete : False**
  - Raison de non-complétude : powermetrics parsed=false : format de puissance non validé, aucune métrique de puissance exploitable pour la release

## Avertissements

- Aucun.

## Résultats (runs chauds, même process, warmup ignoré)

| Config | Cas | Cold (s) | Médiane (s) | RTF | Min (s) | Max (s) | tok/s | WER vérité | WER vs HF | Alertes |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 41.42 | 23.665 | 2.218 | 23.405 | 23.801 | 6.1 | 0.0 % | — | — |
| hf-mps-fp16 | fr_long_24 | 67.86 | 53.111 | 2.145 | 52.144 | 64.047 | 6.0 | 4.5 % | — | — |
| hf-mps-fp16 | en_long_58 | 145.01 | 167.697 | 2.888 | 146.412 | 173.056 | 4.4 | 0.7 % | — | — |
| ane-pal4-greedy | fr_10 | 17.01 | 10.159 | 0.952 | 9.551 | 11.331 | 17.6 | 0.0 % | 0.0 % | — |
| ane-pal4-greedy | fr_long_24 | 25.10 | 21.997 | 0.888 | 21.890 | 23.475 | 17.6 | 4.5 % | 4.3 % | — |
| ane-pal4-greedy | en_long_58 | 68.16 | 65.786 | 1.133 | 63.547 | 66.486 | 16.6 | 0.7 % | 0.0 % | — |
| ane-pal4-spec32 | fr_10 | 8.76 | 6.501 | 0.609 | 6.494 | 6.595 | 35.8 | 0.0 % | 0.0 % | — |
| ane-pal4-spec32 | fr_long_24 | 15.35 | 12.386 | 0.500 | 12.367 | 12.447 | 37.0 | 4.5 % | 4.3 % | — |
| ane-pal4-spec32 | en_long_58 | 41.78 | 38.348 | 0.660 | 38.201 | 40.078 | 33.1 | 0.7 % | 0.0 % | — |

## Mémoire / Puissance (par config et par cas)

| Config | Cas | Max RSS (Gio) | Powermetrics | SHA256 brut |
|---|---|---|---|---|
| hf-mps-fp16 | fr_10 | 8.61 | brut capturé (2377713 octets), parsed=False, capture_valid=True | `7498ca55a281094f…` |
| hf-mps-fp16 | fr_long_24 | 9.62 | brut capturé (4964922 octets), parsed=False, capture_valid=True | `3934ad507ee2e470…` |
| hf-mps-fp16 | en_long_58 | 9.62 | brut capturé (13087526 octets), parsed=False, capture_valid=True | `558832656fb049fc…` |
| ane-pal4-greedy | fr_10 | 2.65 | brut capturé (1009391 octets), parsed=False, capture_valid=True | `55d9e48ac5200898…` |
| ane-pal4-greedy | fr_long_24 | 4.12 | brut capturé (1916222 octets), parsed=False, capture_valid=True | `31cc7cc43d0dcbf6…` |
| ane-pal4-greedy | en_long_58 | 8.23 | brut capturé (5375381 octets), parsed=False, capture_valid=True | `4fc3005d1ddcf015…` |
| ane-pal4-spec32 | fr_10 | 2.19 | brut capturé (607454 octets), parsed=False, capture_valid=True | `c2af9f35fbcb2dd6…` |
| ane-pal4-spec32 | fr_long_24 | 2.74 | brut capturé (1107749 octets), parsed=False, capture_valid=True | `b6acf34222c9f4e8…` |
| ane-pal4-spec32 | en_long_58 | 4.62 | brut capturé (3224437 octets), parsed=False, capture_valid=True | `8f37922143c5c526…` |

SHA256 tronqué à 16 caractères dans ce tableau ; valeur complète dans `summary.json`. Max RSS = RSS du processus enfant, PAS la mémoire unifiée ANE exhaustive. powermetrics = indice seulement, parsed=false tant que le format réel n'a pas été validé ; aucun watts ni %GPU inventé.

## Notes de protocole

- Baseline hf-mps-fp16 = runtime officiel Mistral PyTorch MPS (VoxtralRealtimeForConditionalGeneration.from_pretrained, dtype=float16, device_map='mps', eval, generate do_sample=False num_beams=1), FP16 non quantifiée ; ce n'est pas un runtime GPU quantifié tiers et le dtype est figé (ne pas le considérer interchangeable avec du BF16).
- Scopes : cold_wall_seconds = imports + chargement + préparation/validation + premier appel, mesurés depuis --parent-start ; le premier appel (warmup) est ignoré pour la médiane mais conservé ; les runs chauds ont lieu dans le même processus, modèle déjà chargé ; planning_seconds et validation_seconds (cas VAD) sont hors chaud mais inclus dans cold_wall.
- ANE : fallback='none' pour ane-pal4-greedy ET ane-pal4-spec32 afin d'isoler le decode ; le fallback auto est validé séparément par le smoke (benchmarks/release/step1-smoke.md).
- Cas VAD en_long_58 : plan_vad_segments calculé UNE fois avant le warmup avec les défauts du CLI (target 8.5, max 10.5, min 3, overlap 0.5, allow_forced=False, threshold -80 dB, min_silence 250 ms, max_gap 80 ms, edge 40 ms) et ProcessorValidator.validate une fois ; la planification n'est pas répétée à chaque run ; à chaque appel chaud les tranches sont séquentielles (slices start_sample:end_sample, même pipeline) puis merge_vad_texts, fusion DANS le timing chaud ; WER calculé après le timing. ids_vs_hf n'y est JAMAIS calculé (IDs concaténés par tranches non comparables au mono-passe HF) ; si fusion_reliable=false pour un run, quality_interpretable=false et les WER/CER/exact de CE run sont None et exclus des agrégats (comme eval/vad_chunk_validate.py).
- Mémoire : max_rss_bytes = RSS max du processus enfant, pas une mesure exhaustive de la mémoire unifiée ANE ; les champs mps_* sont des instantanés courants, pas des pics (voir memory_method).
- powermetrics : Indice seulement : flux brut powermetrics capturé hors dépôt, SHA256 du brut enregistré. capture_valid qualifie seulement le flux (non vide, sans erreur sudo, processus vivant) ; parsed=false tant que le format métier n'a pas été validé. Aucune valeur en watts ni aucun %GPU n'est inventé ; les samplers de puissance ne prouvent pas à eux seuls une exécution exclusive ANE.
- Références HF pour WER/CER vs HF et compare_ids = les JSON hf-mps-fp16 nouveaux ou repris avec validation via --hf-json ; les anciennes références hf-mps de validation ne sont jamais utilisées. Une reprise est tracée par le SHA256 du JSON et rend le résumé diagnostique incomplet. Si texts_ids_identical_across_runs=false côté HF, la référence est instable : la comparaison vs HF est signalée comme non stable dans les avertissements.
- HF : les IDs générés = prompt + tokens générés, prompt_tokens est enregistré ; le wall HF inclut recréation des inputs (preprocessing, comme ANE) + generate sous no_grad + batch_decode ; tok/s HF = tokens générés / generate_seconds ; pas de empty_cache entre les runs d'un même cas (nettoyage entre enfants = fin de process).
- ANE direct : AnePipeline(PipelineConfig(...)).load une fois puis transcribe(wav, sr, spec_draft=..., max_new=1024, fallback='none', seed=0) ; states/wrappers recréés par le pipeline à chaque appel, jamais réutilisés.
- Exécution strictement séquentielle : un sous-processus par config ET par cas ; encoder1600 et encoder3000 ne résident jamais ensemble.
- Bimodalité éventuelle des runs à examiner via min/max ; aucune conclusion non prouvée n'est tirée de ces écarts.
- preconditions_compliant (swap/CPU idle/processus ANE/runs) ne préjuge PAS de release_metrics_complete : cette dernière exige aussi toutes les métriques requises, des runs identiques, une fusion fiable, une référence HF stable et une puissance demandée puis validée (powermetrics requested=true et parsed=true) ; si l'une de ces conditions manque, release_metrics_complete=false.
- source_tree_sha256 : sha256 streaming, fichiers triés par chemin relatif POSIX : relative_path + NUL + octets du fichier + NUL ; groupes Python runtime/eval/export/tools/tests/scripts + pyproject.toml + requirements-lock.txt + tools/run_release_benchmark.sh. Le wrapper shell est inclus depuis le correctif powermetrics/reprise ; le périmètre n'est donc plus strictement identique à celui du smoke historique..
