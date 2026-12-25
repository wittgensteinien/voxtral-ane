# Métriques de validation — Voxtral ANE vs HF

Rapport généré le 2026-12-24T14:54:42+00:00 (UTC).

## Entrées

- Manifeste : `~/.local/share/voxtral-generalization/manifest.json` (6 clips)
- Références HF : `~/.local/share/voxtral-generalization/hf-mps`
- Sorties ANE : `~/.local/share/voxtral-generalization/ane`
- Configs ANE détectées : pal4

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
| pal4 | 6/6 | 19.1 % | 12.9 % | 8.3 % | 18.5 % | 9.0 % | 17 % | 33 % | 41.46 | 1.060 | 9.25 |


## Référence HF (contre la vérité terrain)

| Clips | WER moy | WER méd | CER moy | Exact | tok/s moy | RTF moy | Total moy (s) |
|---|---|---|---|---|---|---|---|
| 6/6 | 12.2 % | 9.3 % | 6.0 % | 17 % | 6.49 | 2.143 | 19.37 |

## Par type de clip

| Type | Source | Clips | WER vérité moy | CER vérité moy |
|---|---|---|---|---|
| short | HF | 6/6 | 12.2 % | 6.0 % |
| short | pal4 | 6/6 | 19.1 % | 8.3 % |

## Détails par clip

### gen_en_01 — short — 10.56 s

Vérité (normalisée) : « however due to the slow communication channels styles in the west could lag behind by 25 … »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 5.3 % | 1.2 % | — | — | non | — | — |
| pal4 | 5.3 % | 1.2 % | 0.0 % | 0.0 % | non | oui | différents (préfixe commun 110, divergence à 110) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 21.48 | — | — | — | 6.61 | 2.034 |
| pal4 | 5.50 | 8.83 | 0.93 | 3.03 | 46.86 | 0.836 |

### gen_en_02 — short — 8.76 s

Vérité (normalisée) : « all nouns alongside the word sie for you always begin with a capital letter even in the m… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 4.8 % | 2.3 % | — | — | non | — | — |
| pal4 | 14.3 % | 4.5 % | 14.3 % | 4.5 % | non | non | différents (préfixe commun 30, divergence à 30) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 17.30 | — | — | — | 6.94 | 1.975 |
| pal4 | 5.40 | 8.74 | 0.90 | 2.96 | 40.57 | 0.997 |

### gen_en_03 — short — 5.76 s

Vérité (normalisée) : « the cabbage juice changes color depending on how acidic or basic alkaline the chemical is »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 13.3 % | 6.7 % | — | — | non | — | — |
| pal4 | 33.3 % | 17.3 % | 38.5 % | 18.6 % | non | non | différents (préfixe commun 5, divergence à 5) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 11.71 | — | — | — | 7.00 | 2.034 |
| pal4 | 4.73 | 8.02 | 0.90 | 2.29 | 35.76 | 1.392 |

### gen_fr_01 — short — 10.20 s

Vérité (normalisée) : « l accident a eu lieu en terrain montagneux et il semblerait que cela ait été causé par un… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 0.0 % | 0.0 % | — | — | oui | — | — |
| pal4 | 0.0 % | 0.0 % | 0.0 % | 0.0 % | oui | oui | différents (préfixe commun 61, divergence à 61) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 28.46 | — | — | — | 4.85 | 2.790 |
| pal4 | 7.78 | 12.19 | 0.93 | 3.14 | 43.90 | 1.196 |

### gen_fr_02 — short — 8.28 s

Vérité (normalisée) : « il a ajouté qu on ne devrait cependant pas leur demander d assumer des obligations qui dé… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 19.2 % | 6.5 % | — | — | non | — | — |
| pal4 | 11.5 % | 3.6 % | 8.0 % | 3.0 % | non | non | différents (préfixe commun 12, divergence à 12) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 16.47 | — | — | — | 6.92 | 1.989 |
| pal4 | 5.45 | 8.77 | 0.94 | 2.96 | 38.52 | 1.060 |

### gen_fr_03 — short — 10.20 s

Vérité (normalisée) : « le rugissement du tigre ne ressemble pas au rugissement ample du lion mais plutôt à une p… »

| Source | WER vérité | CER vérité | WER vs HF | CER vs HF | Exact vérité | Exact vs HF | IDs vs HF |
|---|---|---|---|---|---|---|---|
| HF | 30.8 % | 19.2 % | — | — | non | — | — |
| pal4 | 50.0 % | 23.3 % | 50.0 % | 28.1 % | non | non | différents (préfixe commun 3, divergence à 3) |

Timings :

| Source | Total (s) | Wall (s) | Préfill (s) | Décodage (s) | tok/s décod. | RTF |
|---|---|---|---|---|---|---|
| HF | 20.80 | — | — | — | 6.63 | 2.039 |
| pal4 | 5.64 | 8.94 | 0.87 | 3.20 | 43.15 | 0.877 |

## Avertissements

Aucun.

---
Généré par `scripts/compute_validation_metrics.py` (stdlib Python uniquement).
