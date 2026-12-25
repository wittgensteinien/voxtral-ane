# Métriques de validation — Voxtral ANE vs HF

Rapport généré le 2026-12-24T14:54:42+00:00 (UTC).

## Entrées

- Manifeste : `/tmp/voxtral-validation/manifest.json` (10 clips)
- Références HF : `/tmp/voxtral-validation/hf-mps`
- Sorties ANE : `/tmp/voxtral-validation/ane`
- Configs ANE détectées : fp16, pal4, pal4-q64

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
| fp16 | 7/10 | 2.5 % | 0.0 % | 1.1 % | 0.0 % | 0.0 % | 71 % | 100 % | 1.08 | 18.410 | 157.18 |
| pal4 | 8/10 | 3.5 % | 0.0 % | 1.3 % | 1.2 % | 0.5 % | 62 % | 75 % | 36.67 | 1.174 | 10.01 |
| pal4-q64 | 8/10 | 3.5 % | 0.0 % | 1.3 % | 1.2 % | 0.5 % | 62 % | 75 % | 35.83 | 1.189 | 10.76 |

- fp16 : clips sans sortie : en_long_35, en_long_58, fr_long_24
- pal4 : clips sans sortie : en_long_35, en_long_58
- pal4-q64 : clips sans sortie : en_long_35, en_long_58

## Référence HF (contre la vérité terrain)

| Clips | WER moy | WER méd | CER moy | Exact | tok/s moy | RTF moy | Total moy (s) |
|---|---|---|---|---|---|---|---|
| 10/10 | 2.4 % | 0.3 % | 1.0 % | 50 % | 4.84 | 2.913 | 48.73 |

## Par type de clip

| Type | Source | Clips | WER vérité moy | CER vérité moy |
|---|---|---|---|---|
| long_concatenated | HF | 3/3 | 2.1 % | 0.9 % |
| long_concatenated | fp16 | 0/3 | — | — |
| long_concatenated | pal4 | 1/3 | 4.5 % | 2.0 % |
| long_concatenated | pal4-q64 | 1/3 | 4.5 % | 2.0 % |
| short | HF | 7/7 | 2.5 % | 1.1 % |
| short | fp16 | 7/7 | 2.5 % | 1.1 % |
| short | pal4 | 7/7 | 3.3 % | 1.2 % |
| short | pal4-q64 | 7/7 | 3.3 % | 1.2 % |

## Détails par clip

### en_clean_03 — short — 3.50 s

Vérité (normalisée) : « concord returned to its place amidst the tents »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 42, divergence à 42) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 42, divergence à 42) |
| pal4-q64 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 42, divergence à 42) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 13.08 | — | — | — | 4.13 | 3.733 |
| fp16 | 80.06 | 83.51 | 9.94 | 46.92 | 1.15 | 23.827 |
| pal4 | 3.35 | 6.73 | 0.29 | 1.37 | 39.36 | 1.920 |
| pal4-q64 | 3.97 | 7.32 | 0.72 | 1.43 | 37.72 | 2.089 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs identiques (54 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs identiques (54 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (54 tokens) ; textes normalisés identiques.

### en_clean_05 — short — 5.03 s

Vérité (normalisée) : « congratulations were poured in upon the princess everywhere during her journey »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (73) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (73) |
| pal4-q64 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (73) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.77 | — | — | — | 6.20 | 2.342 |
| fp16 | 90.76 | 95.38 | 11.12 | 59.80 | 1.22 | 18.981 |
| pal4 | 4.39 | 7.74 | 0.87 | 1.70 | 42.89 | 1.541 |
| pal4-q64 | 3.57 | 6.89 | 0.15 | 1.74 | 41.93 | 1.371 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs identiques (73 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs identiques (73 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (73 tokens) ; textes normalisés identiques.

### en_clean_14 — short — 14.22 s

Vérité (normalisée) : « the english forwarded to the french baskets of flowers of which they had made a plentiful… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (188) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (188) |
| pal4-q64 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (188) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 41.68 | — | — | — | 4.51 | 2.930 |
| fp16 | 241.66 | 245.68 | 9.36 | 191.90 | 0.98 | 17.271 |
| pal4 | 10.58 | 14.96 | 0.84 | 5.49 | 34.24 | 1.052 |
| pal4-q64 | 10.04 | 13.81 | 0.68 | 5.65 | 33.25 | 0.970 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs identiques (188 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs identiques (188 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (188 tokens) ; textes normalisés identiques.

### en_long_35 — long_concatenated — 35.32 s

Vérité (normalisée) : « the english forwarded to the french baskets of flowers of which they had made a plentiful… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 1.1 % | 0.7 % | — | — | non | — | — |

Sorties ANE absentes pour ce clip : fp16, pal4, pal4-q64.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 87.98 | — | — | — | 5.14 | 2.491 |

### en_long_58 — long_concatenated — 58.07 s

Vérité (normalisée) : « concord returned to its place amidst the tents congratulations were poured in upon the pr… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.7 % | 0.4 % | — | — | non | — | — |

Sorties ANE absentes pour ce clip : fp16, pal4, pal4-q64.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 138.24 | — | — | — | 5.32 | 2.381 |

### en_other_05 — short — 5.02 s

Vérité (normalisée) : « and and you have not found out anything came in quick frightened tones »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (73) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 38, divergence à 38) |
| pal4-q64 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 38, divergence à 38) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.63 | — | — | — | 6.28 | 2.317 |
| fp16 | 91.42 | 95.99 | 9.96 | 61.70 | 1.18 | 19.122 |
| pal4 | 4.43 | 7.79 | 0.86 | 1.93 | 37.76 | 1.552 |
| pal4-q64 | 4.49 | 7.80 | 0.69 | 2.03 | 35.95 | 1.555 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs différents (préfixe commun 38, divergence à l'index 38, 73 vs 73 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs différents (préfixe commun 38, divergence à l'index 38, 73 vs 73 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (73 tokens) ; textes normalisés identiques.

### fr_10 — short — 10.67 s

Vérité (normalisée) : « à l aspect d un monstre d une grandeur si démesurée le pêcheur voulut prendre la fuite ma… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| fp16 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (144) |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (144) |
| pal4-q64 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | identiques (144) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 41.52 | — | — | — | 3.47 | 3.891 |
| fp16 | 174.03 | 178.45 | 10.56 | 143.62 | 1.00 | 16.725 |
| pal4 | 6.65 | 10.01 | 0.85 | 4.03 | 35.71 | 0.938 |
| pal4-q64 | 5.95 | 9.28 | 0.15 | 4.13 | 34.88 | 0.869 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs identiques (144 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs identiques (144 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (144 tokens) ; textes normalisés identiques.

### fr_10_noise15 — short — 10.67 s

Vérité (normalisée) : « à l aspect d un monstre d une grandeur si démesurée le pêcheur voulut prendre la fuite ma… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 6.2 % | 3.9 % | — | — | non | — | — |
| fp16 | 6.2 % | 3.9 % | 0.0 % | 0.0 % | non | oui | identiques (144) |
| pal4 | 6.2 % | 3.9 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 89, divergence à 89) |
| pal4-q64 | 6.2 % | 3.9 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 89, divergence à 89) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 33.48 | — | — | — | 4.30 | 3.138 |
| fp16 | 165.14 | 169.85 | 7.38 | 140.29 | 1.03 | 15.918 |
| pal4 | 6.65 | 10.02 | 0.86 | 4.16 | 34.63 | 0.939 |
| pal4-q64 | 6.59 | 9.91 | 0.68 | 4.16 | 34.64 | 0.929 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs différents (préfixe commun 89, divergence à l'index 89, 144 vs 144 tokens) ; textes normalisés identiques.
- fp16 vs pal4-q64 : IDs différents (préfixe commun 89, divergence à l'index 89, 144 vs 144 tokens) ; textes normalisés identiques.
- pal4 vs pal4-q64 : IDs identiques (144 tokens) ; textes normalisés identiques.

### fr_13 — short — 13.59 s

Vérité (normalisée) : « s écria d abord le génie salomon grand prophète de dieu pardon pardon jamais je ne m oppo… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 11.4 % | 3.6 % | — | — | non | — | — |
| fp16 | 11.4 % | 3.6 % | 0.0 % | 0.0 % | non | oui | identiques (180) |
| pal4 | 17.1 % | 4.2 % | 5.6 % | 1.2 % | non | non | différents (préfixe commun 9, divergence à 9) |
| pal4-q64 | 17.1 % | 4.2 % | 5.6 % | 1.2 % | non | non | différents (préfixe commun 9, divergence à 9) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 46.66 | — | — | — | 3.86 | 3.434 |
| fp16 | 226.20 | 231.43 | 9.59 | 183.28 | 0.98 | 17.029 |
| pal4 | 9.40 | 12.84 | 0.84 | 5.63 | 31.98 | 0.945 |
| pal4-q64 | 9.72 | 14.37 | 0.68 | 5.66 | 31.81 | 1.057 |

Comparaison des IDs entre configs :

- fp16 vs pal4 : IDs différents (préfixe commun 9, divergence à l'index 9, 180 vs 180 tokens) ; textes normalisés différents.
- fp16 vs pal4-q64 : IDs différents (préfixe commun 9, divergence à l'index 9, 180 vs 180 tokens) ; textes normalisés différents.
- pal4 vs pal4-q64 : IDs identiques (180 tokens) ; textes normalisés identiques.

### fr_long_24 — long_concatenated — 24.76 s

Vérité (normalisée) : « à l aspect d un monstre d une grandeur si démesurée le pêcheur voulut prendre la fuite ma… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 4.5 % | 1.7 % | — | — | non | — | — |
| pal4 | 4.5 % | 2.0 % | 4.3 % | 2.7 % | non | non | différents (préfixe commun 197, divergence à 197) |
| pal4-q64 | 4.5 % | 2.0 % | 4.3 % | 2.7 % | non | non | différents (préfixe commun 197, divergence à 197) |

Sorties ANE absentes pour ce clip : fp16.

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 61.23 | — | — | — | 5.23 | 2.473 |
| pal4 | 12.55 | — | 0.90 | 8.71 | 36.76 | 0.507 |
| pal4-q64 | 13.06 | 16.71 | 0.66 | 8.78 | 36.43 | 0.675 |

Comparaison des IDs entre configs :

- pal4 vs pal4-q64 : IDs identiques (320 tokens) ; textes normalisés identiques.

## Avertissements

Aucun.

---
Généré par `scripts/compute_validation_metrics.py` (stdlib Python uniquement).
