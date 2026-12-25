# Métriques de validation — Voxtral ANE vs HF

Rapport généré le 2026-12-24T17:07:16+00:00 (UTC).

## Entrées

- Manifeste : `~/.local/share/voxtral-generalization-40/manifest.json` (40 clips)
- Références HF : `~/.local/share/voxtral-generalization-40/hf-mps`
- Sorties ANE : `~/.local/share/voxtral-generalization-40/ane`
- Configs ANE détectées : fp16, group8, pal4

## Méthode

Normalisation des textes : NFKC, minuscules, apostrophes et ponctuation (catégories Unicode P*) remplacées par une espace, espaces compactées ; CER calculé sans les espaces.

- **WER** : distance de Levenshtein sur les mots normalisés / nombre de mots de la référence.
- **CER** : distance de Levenshtein sur les caractères (espaces retirés) / nombre de caractères de la référence.
- **Exact** : textes identiques après normalisation.
- **IDs vs HF** : `generated_ids.json` ANE comparés aux tokens générés HF (prompt retiré via `prompt_tokens`) ; variante hors EOS final rapportée.
- **RTF** : temps de traitement / durée audio (wall si disponible, sinon total) ; < 1 = plus rapide que le temps réel.
- WER/CER et taux « exact » affichés en % ; « — » = donnée absente ; moy = moyenne, méd = médiane.

## Synthèse par config ANE

| Config | Clips | WER vérité moy | WER vérité méd | CER vérité moy | WER vs HF moy | CER vs HF moy | Exact vérité | Exact vs HF | tok/s décod. moy | RTF moy | Wall moy (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 5/40 | 8.3 % | 5.3 % | 3.8 % | 4.1 % | 2.5 % | 20 % | 40 % | 1.17 | 16.832 | 147.58 |
| group8 | 40/40 | 17.7 % | 10.3 % | 13.0 % | 10.1 % | 7.7 % | 25 % | 58 % | 41.65 | 1.659 | 14.12 |
| pal4 | 40/40 | 13.8 % | 7.9 % | 8.4 % | 6.4 % | 3.6 % | 25 % | 53 % | 38.93 | 1.722 | 13.24 |

- fp16 : clips sans sortie : gen_en_04, gen_en_05, gen_en_06, gen_en_07, gen_en_08, gen_en_09, gen_en_10, gen_en_11, gen_en_12, gen_en_13, gen_en_14, gen_en_15, gen_en_16, gen_en_17, gen_en_18, gen_en_19, gen_en_20, gen_fr_03, gen_fr_04, gen_fr_05, gen_fr_06, gen_fr_07, gen_fr_08, gen_fr_09, gen_fr_10, gen_fr_11, gen_fr_12, gen_fr_13, gen_fr_14, gen_fr_15, gen_fr_16, gen_fr_17, gen_fr_18, gen_fr_19, gen_fr_20

## Référence HF (contre la vérité terrain)

| Clips | WER moy | WER méd | CER moy | Exact | tok/s moy | RTF moy | Total moy (s) |
|---|---|---|---|---|---|---|---|
| 40/40 | 13.7 % | 9.7 % | 9.3 % | 30 % | 5.92 | 2.417 | 19.87 |

## Par type de clip

| Type | Source | Clips | WER vérité moy | CER vérité moy |
|---|---|---|---|---|
| short | HF | 40/40 | 13.7 % | 9.3 % |
| short | fp16 | 5/40 | 8.3 % | 3.8 % |
| short | group8 | 40/40 | 17.7 % | 13.0 % |
| short | pal4 | 40/40 | 13.8 % | 8.4 % |

## Détails par clip

### gen_en_01 — short — 10.56 s

Vérité (normalisée) : « however due to the slow communication channels styles in the west could lag behind by 25 … »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 5.3 % | 1.2 % | — | — | non | — | — |
| fp16 | 5.3 % | 1.2 % | 0.0 % | 0.0 % | non | oui | identiques (142) |
| group8 | 5.3 % | 1.2 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 110, divergence à 110) |
| pal4 | 5.3 % | 1.2 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 110, divergence à 110) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 25.77 | — | — | — | 5.51 | 2.441 |
| fp16 | 123.48 | 128.22 | 7.48 | 107.02 | 1.33 | 12.142 |
| group8 | 5.59 | 8.95 | 0.91 | 3.04 | 46.71 | 0.847 |
| pal4 | 7.66 | 13.61 | 0.26 | 3.16 | 44.91 | 1.289 |

Comparaison des IDs entre configs :

- fp16 vs group8 : IDs différents (préfixe commun 110, divergence à l'index 110, 142 vs 142 tokens) ; textes normalisés identiques.
- fp16 vs pal4 : IDs différents (préfixe commun 110, divergence à l'index 110, 142 vs 142 tokens) ; textes normalisés identiques.
- group8 vs pal4 : IDs identiques (142 tokens) ; textes normalisés identiques.

### gen_en_02 — short — 8.76 s

Vérité (normalisée) : « all nouns alongside the word sie for you always begin with a capital letter even in the m… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 4.8 % | 2.3 % | — | — | non | — | — |
| fp16 | 4.8 % | 2.3 % | 4.8 % | 2.3 % | non | non | différents (préfixe commun 34, divergence à 34) |
| group8 | 9.5 % | 3.4 % | 4.8 % | 1.1 % | non | non | différents (préfixe commun 30, divergence à 30) |
| pal4 | 14.3 % | 4.5 % | 14.3 % | 4.5 % | non | non | différents (préfixe commun 30, divergence à 30) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.34 | — | — | — | 5.62 | 2.436 |
| fp16 | 116.33 | 120.96 | 8.66 | 99.47 | 1.21 | 13.808 |
| group8 | 5.44 | 8.78 | 0.89 | 2.93 | 40.97 | 1.002 |
| pal4 | 6.95 | 12.37 | 0.81 | 3.32 | 36.17 | 1.412 |

Comparaison des IDs entre configs :

- fp16 vs group8 : IDs différents (préfixe commun 30, divergence à l'index 30, 120 vs 120 tokens) ; textes normalisés différents.
- fp16 vs pal4 : IDs différents (préfixe commun 30, divergence à l'index 30, 120 vs 120 tokens) ; textes normalisés différents.
- group8 vs pal4 : IDs différents (préfixe commun 31, divergence à l'index 31, 120 vs 120 tokens) ; textes normalisés différents.

### gen_en_03 — short — 5.76 s

Vérité (normalisée) : « the cabbage juice changes color depending on how acidic or basic alkaline the chemical is »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 13.3 % | 6.7 % | — | — | non | — | — |
| fp16 | 20.0 % | 12.0 % | 7.7 % | 7.1 % | non | non | différents (préfixe commun 11, divergence à 11) |
| group8 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | non | non | différents (préfixe commun 10, divergence à 10) |
| pal4 | 33.3 % | 17.3 % | 38.5 % | 18.6 % | non | non | différents (préfixe commun 5, divergence à 5) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 13.58 | — | — | — | 6.04 | 2.358 |
| fp16 | 93.15 | 97.76 | 7.09 | 79.45 | 1.03 | 16.973 |
| group8 | 2.63 | 6.02 | 0.27 | 0.67 | 123.17 | 1.045 |
| pal4 | 8.87 | 14.52 | 0.83 | 2.40 | 34.20 | 2.520 |

Comparaison des IDs entre configs :

- fp16 vs group8 : IDs différents (préfixe commun 10, divergence à l'index 10, 82 vs 82 tokens) ; textes normalisés différents.
- fp16 vs pal4 : IDs différents (préfixe commun 5, divergence à l'index 5, 82 vs 82 tokens) ; textes normalisés différents.
- group8 vs pal4 : IDs différents (préfixe commun 5, divergence à l'index 5, 82 vs 82 tokens) ; textes normalisés différents.

### gen_en_04 — short — 4.32 s

Vérité (normalisée) : « many people don t think about them as dinosaurs because they have feathers and can fly »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 100.0 % | 100.0 % | — | — | non | — | — |
| group8 | 100.0 % | 100.0 % | 0.0 % | 0.0 % | non | — | identiques (64) |
| pal4 | 100.0 % | 100.0 % | 0.0 % | 0.0 % | non | — | identiques (64) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 9.80 | — | — | — | 6.53 | 2.269 |
| group8 | 3.49 | 6.87 | 0.88 | 0.76 | 84.58 | 1.591 |
| pal4 | 3.81 | 9.16 | 0.82 | 0.68 | 93.59 | 2.121 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (64 tokens) ; textes normalisés identiques.

### gen_en_05 — short — 10.80 s

Vérité (normalisée) : « the northern marianas emergency management office said that there were no damages reporte… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (145) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 59, divergence à 59) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 24.54 | — | — | — | 5.91 | 2.272 |
| group8 | 5.53 | 8.90 | 0.30 | 3.49 | 41.52 | 0.824 |
| pal4 | 10.82 | 16.40 | 0.83 | 3.24 | 44.77 | 1.519 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 59, divergence à l'index 59, 145 vs 145 tokens) ; textes normalisés identiques.

### gen_en_06 — short — 6.96 s

Vérité (normalisée) : « twentieth century research has shown that there are two pools of genetic variation hidden… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 6.2 % | 8.0 % | — | — | non | — | — |
| group8 | 6.2 % | 8.0 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 61, divergence à 61) |
| pal4 | 6.2 % | 8.0 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 31, divergence à 31) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 15.01 | — | — | — | 6.46 | 2.157 |
| group8 | 5.25 | 8.63 | 0.91 | 2.46 | 39.49 | 1.240 |
| pal4 | 5.22 | 10.42 | 0.82 | 2.32 | 41.90 | 1.497 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 31, divergence à l'index 31, 97 vs 97 tokens) ; textes normalisés identiques.

### gen_en_07 — short — 9.90 s

Vérité (normalisée) : « as light pollution in their heyday was not the kind of problem it is today they are usual… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 78, divergence à 78) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 78, divergence à 78) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 20.88 | — | — | — | 6.42 | 2.109 |
| group8 | 6.24 | 9.59 | 0.31 | 4.25 | 31.53 | 0.969 |
| pal4 | 8.42 | 12.68 | 0.86 | 4.17 | 32.16 | 1.281 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (134 tokens) ; textes normalisés identiques.

### gen_en_08 — short — 4.80 s

Vérité (normalisée) : « through the night between 150 and 200 copies were made now known as dunlap broadsides »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 100.0 % | 100.0 % | — | — | non | — | — |
| group8 | 33.3 % | 22.5 % | — | — | non | — | différents (préfixe commun 6, divergence à 6) |
| pal4 | 40.0 % | 23.9 % | — | — | non | — | différents (préfixe commun 6, divergence à 6) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 10.48 | — | — | — | 6.68 | 2.183 |
| group8 | 5.08 | 8.46 | 0.90 | 2.46 | 28.48 | 1.762 |
| pal4 | 5.32 | 9.41 | 0.82 | 2.34 | 29.92 | 1.961 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 58, divergence à l'index 58, 70 vs 70 tokens) ; textes normalisés différents.

### gen_en_09 — short — 10.92 s

Vérité (normalisée) : « lion prides act much like packs of wolves or dogs animals surprisingly similar to lions b… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 10.3 % | 0.8 % | — | — | non | — | — |
| group8 | 20.7 % | 7.0 % | 10.0 % | 6.2 % | non | non | différents (préfixe commun 24, divergence à 24) |
| pal4 | 17.2 % | 7.8 % | 13.3 % | 8.5 % | non | non | différents (préfixe commun 24, divergence à 24) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 24.29 | — | — | — | 6.05 | 2.224 |
| group8 | 6.68 | 9.99 | 0.89 | 4.06 | 36.22 | 0.915 |
| pal4 | 6.63 | 10.70 | 0.83 | 3.84 | 38.30 | 0.980 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 25, divergence à l'index 25, 147 vs 147 tokens) ; textes normalisés différents.

### gen_en_10 — short — 5.72 s

Vérité (normalisée) : « the internet combines elements of both mass and interpersonal communication »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (82) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (82) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 12.57 | — | — | — | 6.52 | 2.198 |
| group8 | 4.54 | 7.87 | 0.89 | 1.87 | 43.74 | 1.376 |
| pal4 | 3.69 | 7.70 | 0.25 | 1.66 | 49.36 | 1.347 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (82 tokens) ; textes normalisés identiques.

### gen_en_11 — short — 8.64 s

Vérité (normalisée) : « the term safari in popular use refers to overland travel to view the stunning african wil… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 10.5 % | 7.0 % | — | — | non | — | — |
| group8 | 5.3 % | 1.0 % | 5.3 % | 5.7 % | non | non | différents (préfixe commun 35, divergence à 35) |
| pal4 | 5.3 % | 1.0 % | 5.3 % | 5.7 % | non | non | différents (préfixe commun 35, divergence à 35) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.34 | — | — | — | 6.81 | 2.007 |
| group8 | 5.69 | 9.01 | 0.88 | 3.01 | 39.21 | 1.042 |
| pal4 | 6.10 | 10.30 | 0.80 | 3.08 | 38.35 | 1.192 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (118 tokens) ; textes normalisés identiques.

### gen_en_12 — short — 5.36 s

Vérité (normalisée) : « but there are a lot of things about birds that still look like a dinosaur »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (77) |
| pal4 | 6.7 % | 6.8 % | 6.7 % | 6.8 % | non | non | différents (préfixe commun 33, divergence à 33) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.23 | — | — | — | 6.86 | 2.095 |
| group8 | 4.74 | 8.08 | 0.89 | 2.03 | 37.87 | 1.507 |
| pal4 | 6.36 | 11.72 | 0.82 | 2.03 | 37.96 | 2.186 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 33, divergence à l'index 33, 77 vs 77 tokens) ; textes normalisés différents.

### gen_en_13 — short — 10.14 s

Vérité (normalisée) : « women it is recommended that any women travellers say that they are married regardless of… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 11.1 % | 2.1 % | — | — | non | — | — |
| group8 | 11.1 % | 2.1 % | 0.0 % | 0.0 % | non | oui | identiques (137) |
| pal4 | 11.1 % | 3.2 % | 11.1 % | 1.1 % | non | non | différents (préfixe commun 31, divergence à 31) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.28 | — | — | — | 6.44 | 2.098 |
| group8 | 5.70 | 9.01 | 0.91 | 2.87 | 47.66 | 0.889 |
| pal4 | 5.68 | 9.93 | 0.82 | 2.90 | 47.21 | 0.979 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 31, divergence à l'index 31, 137 vs 137 tokens) ; textes normalisés différents.

### gen_en_14 — short — 5.64 s

Vérité (normalisée) : « in some areas boiling water for a minute is enough in others several minutes are needed »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 12.5 % | 4.2 % | — | — | non | — | — |
| group8 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | non | non | différents (préfixe commun 10, divergence à 10) |
| pal4 | 0.0 % | 0.0 % | 12.5 % | 4.2 % | oui | non | différents (préfixe commun 42, divergence à 42) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.97 | — | — | — | 6.77 | 2.122 |
| group8 | 3.80 | 7.17 | 0.91 | 0.96 | 84.49 | 1.270 |
| pal4 | 10.43 | 16.69 | 0.26 | 2.55 | 31.79 | 2.959 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 10, divergence à l'index 10, 81 vs 81 tokens) ; textes normalisés différents.

### gen_en_15 — short — 8.58 s

Vérité (normalisée) : « anyone who s going to drive at high latitudes or over mountain passes should consider the… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 21.7 % | 7.8 % | — | — | non | — | — |
| group8 | 17.4 % | 13.8 % | 24.0 % | 12.2 % | non | non | différents (préfixe commun 14, divergence à 14) |
| pal4 | 26.1 % | 11.2 % | 4.0 % | 3.5 % | non | non | différents (préfixe commun 10, divergence à 10) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.37 | — | — | — | 6.80 | 2.024 |
| group8 | 6.11 | 9.47 | 0.90 | 3.40 | 34.71 | 1.103 |
| pal4 | 6.50 | 12.63 | 0.33 | 3.51 | 33.58 | 1.472 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 10, divergence à l'index 10, 118 vs 118 tokens) ; textes normalisés différents.

### gen_en_16 — short — 9.60 s

Vérité (normalisée) : « it was ruled by the vichy french these were french people who had made peace with the ger… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 3.4 % | 0.8 % | — | — | non | — | — |
| group8 | 3.4 % | 0.8 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 25, divergence à 25) |
| pal4 | 3.4 % | 0.8 % | 0.0 % | 0.0 % | non | oui | identiques (130) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 19.91 | — | — | — | 6.53 | 2.074 |
| group8 | 6.59 | 9.98 | 0.31 | 4.56 | 28.50 | 1.040 |
| pal4 | 8.03 | 13.68 | 0.26 | 3.90 | 33.29 | 1.425 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 25, divergence à l'index 25, 130 vs 130 tokens) ; textes normalisés identiques.

### gen_en_17 — short — 10.12 s

Vérité (normalisée) : « on 15 august 1940 the allies invaded southern france the invasion was called operation dr… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 20.0 % | 8.8 % | — | — | non | — | — |
| group8 | 20.0 % | 8.8 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 118, divergence à 118) |
| pal4 | 20.0 % | 8.8 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 23, divergence à 23) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.41 | — | — | — | 6.40 | 2.116 |
| group8 | 6.05 | 9.42 | 0.92 | 3.24 | 42.30 | 0.931 |
| pal4 | 5.49 | 9.32 | 0.81 | 2.96 | 46.29 | 0.921 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 23, divergence à l'index 23, 137 vs 137 tokens) ; textes normalisés identiques.

### gen_en_18 — short — 8.38 s

Vérité (normalisée) : « alloys are basically a mixture of two or more metals don t forget that there are many ele… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 4.5 % | 4.2 % | — | — | non | — | — |
| group8 | 4.5 % | 4.2 % | 0.0 % | 0.0 % | non | oui | identiques (115) |
| pal4 | 4.5 % | 4.2 % | 0.0 % | 0.0 % | non | oui | identiques (115) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.06 | — | — | — | 6.74 | 2.036 |
| group8 | 5.50 | 8.98 | 0.88 | 2.88 | 39.96 | 1.072 |
| pal4 | 5.00 | 8.80 | 0.25 | 2.97 | 38.76 | 1.050 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (115 tokens) ; textes normalisés identiques.

### gen_en_19 — short — 6.30 s

Vérité (normalisée) : « danielle lantagne a un expert on the disease stated the outbreak was likely caused by the… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 11.8 % | 7.0 % | — | — | non | — | — |
| group8 | 23.5 % | 12.8 % | 23.5 % | 8.2 % | non | non | différents (préfixe commun 7, divergence à 7) |
| pal4 | 17.6 % | 8.1 % | 17.6 % | 5.9 % | non | non | différents (préfixe commun 7, divergence à 7) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 13.12 | — | — | — | 6.79 | 2.082 |
| group8 | 5.11 | 8.43 | 0.86 | 2.50 | 35.59 | 1.338 |
| pal4 | 4.57 | 8.36 | 0.25 | 2.51 | 35.41 | 1.328 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 38, divergence à l'index 38, 89 vs 89 tokens) ; textes normalisés différents.

### gen_en_20 — short — 5.64 s

Vérité (normalisée) : « virtual teams are held to the same standards of excellence as conventional teams but ther… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 5.6 % | 6.2 % | 5.6 % | 6.2 % | non | non | différents (préfixe commun 9, divergence à 9) |
| pal4 | 5.6 % | 8.3 % | 5.6 % | 8.3 % | non | non | différents (préfixe commun 9, divergence à 9) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.75 | — | — | — | 6.89 | 2.083 |
| group8 | 5.15 | 8.48 | 0.89 | 2.38 | 34.01 | 1.504 |
| pal4 | 5.48 | 9.37 | 0.80 | 2.28 | 35.47 | 1.662 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 10, divergence à l'index 10, 81 vs 81 tokens) ; textes normalisés différents.

### gen_fr_01 — short — 10.20 s

Vérité (normalisée) : « l accident a eu lieu en terrain montagneux et il semblerait que cela ait été causé par un… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (138) |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 61, divergence à 61) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 61, divergence à 61) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 35.64 | — | — | — | 3.87 | 3.494 |
| fp16 | 259.47 | 263.04 | 8.55 | 114.03 | 1.21 | 25.789 |
| group8 | 213.29 | 219.57 | 0.99 | 3.49 | 39.56 | 21.526 |
| pal4 | 12.53 | 25.46 | 0.86 | 3.53 | 39.13 | 2.496 |

Comparaison des IDs entre configs :

- fp16 vs group8 : IDs différents (préfixe commun 61, divergence à l'index 61, 138 vs 138 tokens) ; textes normalisés identiques.
- fp16 vs pal4 : IDs différents (préfixe commun 61, divergence à l'index 61, 138 vs 138 tokens) ; textes normalisés identiques.
- group8 vs pal4 : IDs identiques (138 tokens) ; textes normalisés identiques.

### gen_fr_02 — short — 8.28 s

Vérité (normalisée) : « il a ajouté qu on ne devrait cependant pas leur demander d assumer des obligations qui dé… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 19.2 % | 6.5 % | — | — | non | — | — |
| fp16 | 11.5 % | 3.6 % | 8.0 % | 3.0 % | non | non | différents (préfixe commun 15, divergence à 15) |
| group8 | 11.5 % | 3.6 % | 8.0 % | 3.0 % | non | non | différents (préfixe commun 12, divergence à 12) |
| pal4 | 11.5 % | 3.6 % | 8.0 % | 3.0 % | non | non | différents (préfixe commun 12, divergence à 12) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 27.19 | — | — | — | 4.19 | 3.283 |
| fp16 | 123.27 | 127.90 | 7.55 | 104.61 | 1.09 | 15.447 |
| group8 | 5.67 | 10.25 | 0.89 | 2.99 | 38.18 | 1.238 |
| pal4 | 6.47 | 13.08 | 0.82 | 3.29 | 34.65 | 1.579 |

Comparaison des IDs entre configs :

- fp16 vs group8 : IDs différents (préfixe commun 12, divergence à l'index 12, 114 vs 114 tokens) ; textes normalisés identiques.
- fp16 vs pal4 : IDs différents (préfixe commun 12, divergence à l'index 12, 114 vs 114 tokens) ; textes normalisés identiques.
- group8 vs pal4 : IDs identiques (114 tokens) ; textes normalisés identiques.

### gen_fr_03 — short — 10.20 s

Vérité (normalisée) : « le rugissement du tigre ne ressemble pas au rugissement ample du lion mais plutôt à une p… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 30.8 % | 19.2 % | — | — | non | — | — |
| group8 | 46.2 % | 25.8 % | 32.1 % | 21.9 % | non | non | différents (préfixe commun 3, divergence à 3) |
| pal4 | 50.0 % | 23.3 % | 50.0 % | 28.1 % | non | non | différents (préfixe commun 3, divergence à 3) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 33.99 | — | — | — | 4.06 | 3.332 |
| group8 | 6.10 | 10.65 | 0.35 | 3.51 | 39.31 | 1.044 |
| pal4 | 17.08 | 24.19 | 0.87 | 3.52 | 39.24 | 2.371 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 32, divergence à l'index 32, 138 vs 138 tokens) ; textes normalisés différents.

### gen_fr_04 — short — 8.34 s

Vérité (normalisée) : « le même mois un autre avion de ligne a fait une sortie de piste à mashhad et a heurté un … »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 15.4 % | 10.2 % | — | — | non | — | — |
| group8 | 15.4 % | 10.2 % | 0.0 % | 0.0 % | non | oui | identiques (115) |
| pal4 | 15.4 % | 10.2 % | 0.0 % | 0.0 % | non | oui | identiques (115) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.67 | — | — | — | 5.31 | 2.599 |
| group8 | 6.02 | 9.35 | 0.89 | 3.55 | 32.41 | 1.121 |
| pal4 | 7.28 | 14.60 | 0.83 | 3.78 | 30.43 | 1.751 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (115 tokens) ; textes normalisés identiques.

### gen_fr_05 — short — 7.20 s

Vérité (normalisée) : « giancarlo fisichella a perdu le contrôle de sa voiture et a terminé la course peu après l… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 16.7 % | 6.0 % | — | — | non | — | — |
| group8 | 16.7 % | 6.0 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 66, divergence à 66) |
| pal4 | 16.7 % | 6.0 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 66, divergence à 66) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.02 | — | — | — | 5.87 | 2.364 |
| group8 | 5.03 | 8.37 | 0.89 | 2.55 | 39.14 | 1.162 |
| pal4 | 9.10 | 14.59 | 0.84 | 2.54 | 39.33 | 2.026 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (100 tokens) ; textes normalisés identiques.

### gen_fr_06 — short — 8.40 s

Vérité (normalisée) : « malgré le net avantage de del potro pendant le deuxième set il a fallu passer par un tie … »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (115) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 30, divergence à 30) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 19.02 | — | — | — | 6.05 | 2.265 |
| group8 | 6.01 | 9.36 | 0.90 | 3.53 | 32.57 | 1.114 |
| pal4 | 7.20 | 12.40 | 0.82 | 4.24 | 27.13 | 1.477 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 30, divergence à l'index 30, 115 vs 115 tokens) ; textes normalisés identiques.

### gen_fr_07 — short — 7.68 s

Vérité (normalisée) : « les deux composés réagissent l un avec l autre pour former des cristaux qui peuvent bloqu… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 47, divergence à 47) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 14, divergence à 14) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.33 | — | — | — | 6.12 | 2.256 |
| group8 | 5.53 | 8.86 | 0.87 | 3.08 | 34.43 | 1.154 |
| pal4 | 5.85 | 10.17 | 0.82 | 3.11 | 34.14 | 1.324 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 14, divergence à l'index 14, 106 vs 106 tokens) ; textes normalisés identiques.

### gen_fr_08 — short — 8.10 s

Vérité (normalisée) : « par exemple le format de photographie le plus courant au monde est le 35 mm c était le fo… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 3.0 % | 0.8 % | — | — | non | — | — |
| group8 | 3.0 % | 0.8 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 23, divergence à 23) |
| pal4 | 3.0 % | 0.8 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 3, divergence à 3) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 18.25 | — | — | — | 6.14 | 2.253 |
| group8 | 6.13 | 9.50 | 0.89 | 3.61 | 31.05 | 1.173 |
| pal4 | 9.23 | 13.33 | 0.69 | 3.74 | 29.97 | 1.645 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 3, divergence à l'index 3, 112 vs 112 tokens) ; textes normalisés identiques.

### gen_fr_09 — short — 10.20 s

Vérité (normalisée) : « le bus 403 de scotturb se rend régulièrement à sintra avec un arrêt à cabo da roca »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 29.4 % | 6.1 % | — | — | non | — | — |
| group8 | 29.4 % | 6.1 % | 0.0 % | 0.0 % | non | oui | identiques (138) |
| pal4 | 29.4 % | 6.1 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 56, divergence à 56) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 23.76 | — | — | — | 5.81 | 2.329 |
| group8 | 5.30 | 8.65 | 0.33 | 3.31 | 41.65 | 0.848 |
| pal4 | 5.86 | 10.64 | 0.81 | 3.01 | 45.87 | 1.044 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 56, divergence à l'index 56, 138 vs 138 tokens) ; textes normalisés identiques.

### gen_fr_10 — short — 10.74 s

Vérité (normalisée) : « sa réputation en tant qu épicentre du luxe a débuté aux environs de l an 400 et duré jusq… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 4.5 % | 1.2 % | — | — | non | — | — |
| group8 | 4.5 % | 1.2 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 65, divergence à 65) |
| pal4 | 4.5 % | 1.2 % | 0.0 % | 0.0 % | non | oui | identiques (145) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 25.64 | — | — | — | 5.66 | 2.387 |
| group8 | 5.63 | 8.99 | 0.35 | 3.61 | 40.19 | 0.837 |
| pal4 | 6.09 | 10.15 | 0.82 | 3.32 | 43.64 | 0.946 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 65, divergence à l'index 65, 145 vs 145 tokens) ; textes normalisés identiques.

### gen_fr_11 — short — 7.80 s

Vérité (normalisée) : « la plupart des petites îles sont des nations indépendantes ou associées à la france et so… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 12.5 % | 6.8 % | 12.5 % | 6.8 % | non | non | différents (préfixe commun 13, divergence à 13) |
| pal4 | 4.2 % | 3.4 % | 4.2 % | 3.4 % | non | non | différents (préfixe commun 33, divergence à 33) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 19.32 | — | — | — | 5.59 | 2.476 |
| group8 | 5.95 | 9.35 | 0.99 | 3.18 | 33.98 | 1.198 |
| pal4 | 6.28 | 10.40 | 0.81 | 3.49 | 30.93 | 1.333 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 13, divergence à l'index 13, 108 vs 108 tokens) ; textes normalisés différents.

### gen_fr_12 — short — 10.08 s

Vérité (normalisée) : « l île de hong kong donne son nom au territoire de hong kong et représente le principal ce… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 79, divergence à 79) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 79, divergence à 79) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 50.62 | — | — | — | 2.69 | 5.022 |
| group8 | 4.82 | 8.30 | 0.28 | 2.83 | 48.00 | 0.823 |
| pal4 | 5.74 | 10.77 | 0.81 | 2.84 | 47.84 | 1.068 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (136 tokens) ; textes normalisés identiques.

### gen_fr_13 — short — 8.28 s

Vérité (normalisée) : « des éléments comme le calcium et le potassium sont considérés comme des métaux bien sûr i… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (114) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 16, divergence à 16) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.97 | — | — | — | 5.19 | 2.653 |
| group8 | 5.67 | 9.22 | 0.84 | 3.01 | 37.88 | 1.114 |
| pal4 | 6.30 | 10.49 | 0.84 | 3.35 | 34.04 | 1.267 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 16, divergence à l'index 16, 114 vs 114 tokens) ; textes normalisés identiques.

### gen_fr_14 — short — 5.04 s

Vérité (normalisée) : « le chocolat chaud est conforme aux normes belges les jus de fruits sont chers mais excell… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 12.5 % | 1.3 % | — | — | non | — | — |
| group8 | 18.8 % | 7.7 % | 12.5 % | 6.4 % | non | non | différents (préfixe commun 23, divergence à 23) |
| pal4 | 25.0 % | 12.8 % | 25.0 % | 12.8 % | non | non | différents (préfixe commun 19, divergence à 19) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 12.41 | — | — | — | 5.88 | 2.463 |
| group8 | 5.14 | 8.64 | 0.89 | 2.48 | 29.42 | 1.713 |
| pal4 | 6.46 | 11.80 | 0.82 | 2.14 | 34.10 | 2.342 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 19, divergence à l'index 19, 73 vs 73 tokens) ; textes normalisés différents.

### gen_fr_15 — short — 7.20 s

Vérité (normalisée) : « martelly a intronisé hier un nouveau conseil électoral provisoire cep composé de neuf mem… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 14.3 % | 11.2 % | — | — | non | — | — |
| group8 | 28.6 % | 13.8 % | 14.3 % | 3.8 % | non | non | différents (préfixe commun 27, divergence à 27) |
| pal4 | 14.3 % | 8.8 % | 7.1 % | 6.4 % | non | non | différents (préfixe commun 22, divergence à 22) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 16.89 | — | — | — | 5.92 | 2.346 |
| group8 | 5.15 | 8.52 | 0.91 | 2.37 | 42.21 | 1.183 |
| pal4 | 5.22 | 9.47 | 0.81 | 2.40 | 41.75 | 1.316 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 22, divergence à l'index 22, 100 vs 100 tokens) ; textes normalisés différents.

### gen_fr_16 — short — 10.08 s

Vérité (normalisée) : « bien que goma soit raisonnablement sûre toute visite à l extérieur de goma doit faire l o… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 18.2 % | 14.2 % | — | — | non | — | — |
| group8 | 12.1 % | 9.0 % | 15.6 % | 11.4 % | non | non | différents (préfixe commun 14, divergence à 14) |
| pal4 | 9.1 % | 4.5 % | 15.6 % | 15.0 % | non | non | différents (préfixe commun 14, divergence à 14) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 26.04 | — | — | — | 5.22 | 2.584 |
| group8 | 7.39 | 10.80 | 0.93 | 4.70 | 28.95 | 1.072 |
| pal4 | 13.29 | 18.51 | 0.81 | 3.94 | 34.49 | 1.837 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 31, divergence à l'index 31, 136 vs 136 tokens) ; textes normalisés différents.

### gen_fr_17 — short — 8.16 s

Vérité (normalisée) : « en 1976 trente pour cent du machu picchu avait été restauré et cette restauration se pour… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 15.0 % | 14.9 % | — | — | non | — | — |
| group8 | 15.0 % | 14.9 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 34, divergence à 34) |
| pal4 | 15.0 % | 14.9 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 33, divergence à 33) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 19.11 | — | — | — | 5.86 | 2.342 |
| group8 | 5.83 | 9.18 | 0.91 | 3.02 | 37.04 | 1.125 |
| pal4 | 10.34 | 16.02 | 1.09 | 3.06 | 36.59 | 1.963 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 33, divergence à l'index 33, 112 vs 112 tokens) ; textes normalisés identiques.

### gen_fr_18 — short — 6.66 s

Vérité (normalisée) : « les porcs sont porteurs de la maladie qui est ensuite transmise à l homme par les moustiq… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 23.5 % | 13.2 % | — | — | non | — | — |
| group8 | 17.6 % | 11.8 % | 20.0 % | 4.5 % | non | non | différents (préfixe commun 30, divergence à 30) |
| pal4 | 29.4 % | 14.5 % | 6.7 % | 1.5 % | non | non | différents (préfixe commun 28, divergence à 28) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 15.61 | — | — | — | 6.02 | 2.344 |
| group8 | 5.14 | 8.49 | 0.32 | 3.11 | 30.19 | 1.275 |
| pal4 | 4.92 | 10.68 | 0.27 | 2.29 | 41.10 | 1.603 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 28, divergence à l'index 28, 94 vs 94 tokens) ; textes normalisés différents.

### gen_fr_19 — short — 5.94 s

Vérité (normalisée) : « aux femmes il est recommandé à toute femme qui voyage de dire qu elle est mariée quel que… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 9.1 % | 8.0 % | — | — | non | — | — |
| group8 | 9.1 % | 10.2 % | 4.8 % | 3.7 % | non | non | différents (préfixe commun 15, divergence à 15) |
| pal4 | 9.1 % | 10.2 % | 4.8 % | 3.7 % | non | non | différents (préfixe commun 15, divergence à 15) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 13.44 | — | — | — | 6.32 | 2.263 |
| group8 | 5.12 | 8.49 | 0.36 | 3.07 | 27.65 | 1.429 |
| pal4 | 26.75 | 37.87 | 0.92 | 3.02 | 28.15 | 6.375 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs identiques (85 tokens) ; textes normalisés identiques.

### gen_fr_20 — short — 8.64 s

Vérité (normalisée) : « un curry est un plat à base d herbes et d épices accompagné de viande ou de légumes »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| group8 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (118) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 40, divergence à 40) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 19.21 | — | — | — | 6.14 | 2.224 |
| group8 | 4.84 | 8.18 | 0.33 | 2.86 | 41.33 | 0.946 |
| pal4 | 9.43 | 17.38 | 0.86 | 2.86 | 41.25 | 2.012 |

Comparaison des IDs entre configs :

- group8 vs pal4 : IDs différents (préfixe commun 40, divergence à l'index 40, 118 vs 118 tokens) ; textes normalisés identiques.

## Avertissements

Aucun.

---
Généré par `scripts/compute_validation_metrics.py` (stdlib Python uniquement).
