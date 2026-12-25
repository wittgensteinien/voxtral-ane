# Test de généralisation hors domaine — FLEURS (jamais vu pendant les réglages)

6 clips `google/fleurs` (CC-BY-4.0), 3 français `fr_fr` + 3 anglais `en_us`, split `test`,
5,76–10,56 s, voix et domaine différents de LibriSpeech/MLS. Préparés par
`scripts/prepare_generalization_audio.py` **après** tous les exports et réglages.
Données : `~/.local/share/voxtral-generalization/` (audio, références HF MPS, sorties ANE).
Métriques détaillées : `metrics.md` / `metrics.json` (même dossier).

Chaîne testée : encodeur ANE `t-mel` 1600 + 2 chunks pal4 + lm_head ANE, spéculatif 32,
prefill q8. Référence : même modèle en Hugging Face sur MPS, **mêmes fichiers WAV**.

| Clip | Audio | WER vérité HF | WER vérité ANE | WER ANE vs HF | tok/s ANE | RTF wall | Commentaire |
|---|---|---|---|---|---|---|---|
| gen_fr_01 | 10,20 s | 0,0 % | **0,0 %** | **0,0 %** | 43,9 | 1,20 | identique à HF, texte exact |
| gen_fr_02 | 8,28 s | 19,2 % | **11,5 %** | 8,0 % | 38,5 | 1,06 | **ANE meilleur que HF** (« il a ajouté » juste) |
| gen_fr_03 | 10,20 s | 30,8 % | 50,0 % | 50,0 % | 43,1 | 0,88 | rugissement de tigre : les deux hallucinent, différemment |
| gen_en_01 | 10,56 s | 5,3 % | **5,3 %** | **0,0 %** | 46,9 | 0,84 | identique à HF, même erreur |
| gen_en_02 | 8,76 s | 4,8 % | 14,3 % | 14,3 % | 40,6 | 1,00 | ANE moins bon (« world s safe » / « say for you ») |
| gen_en_03 | 5,76 s | 13,3 % | 33,3 % | 38,5 % | 35,8 | 1,39 | ANE moins bon (« the tabas do » / « cabbage juice ») |
| **moyenne** | | **12,2 %** | **19,1 %** | 18,5 % | 41,5 | 1,06 | médianes : HF 9,3 %, ANE 12,9 % |

## Lecture

- **La vitesse tient hors domaine** : 35,8–46,9 tok/s, RTF wall 0,84–1,39 (moyenne 1,06),
  soit le même ordre de grandeur que sur le corpus de réglage.
- **La fidélité n'est plus garantie hors domaine** : 2 clips identiques à HF, 1 clip
  **meilleur** que HF, 3 clips moins bons. Ce n'est pas une dégradation uniforme.
- **Le domaine est plus difficile pour tout le monde** : HF passe de 2,4 % de WER moyen
  sur LibriSpeech/MLS à 12,2 % ici. Une partie de l'écart ANE/HF vient de là : sur des
  passages où le modèle hésite, de petites différences numériques font basculer le
  décodage sur une autre trajectoire, puis l'écart se propage.
- **Divergence des IDs** : sur les clips où le texte diffère, le premier désaccord arrive
  tôt (2 %, 6 %, 11 %, 25 % de la séquence) puis se propage. Sur les clips au texte
  identique, les IDs divergent aussi (44 %, 77 %) mais ce sont des décalages de tokens
  d'attente 32/33, sans effet sur le texte.
- **`gen_fr_03` n'est pas un mesure de qualité utile** : le clip contient un rugissement
  de tigre ; HF produit « Le mouvement du TIG… », ANE « Logissement du TIG… ». Les deux
  sont du charabia, simplement différent.

## Limite de ce test (important)

**L'attribution fp16 vs pal4 n'est pas mesurée ici.** Les assets fp16 ont été supprimés
lors du nettoyage final. Sur le corpus de réglage, fp16 ANE reproduisait HF à 100 %
(7/7 clips) et pal4 à 6/7, ce qui désignait la palettisation comme cause de l'écart.
Hors domaine, on ne peut pas distinguer, sans nouvelle mesure :
- l'effet de la **palettisation 4 bits** ;
- un écart propre à l'**export ANE** (encodeur/décodeur) qui n'apparaît que hors domaine.

Test décisif si on veut trancher : ré-exporter le fp16 en 4 chunks de 7 couches
(~7 Go, quelques minutes de compilation), rejouer ces 6 clips, comparer.

## Attribution encodeur / décodeur (tests teacher-forced et injection)

Voir **`attribution.md`** (et `attribution.json`) : comparaison des embeds encodeur ANE vs HF,
logits teacher-forced du décodeur pal4 vs HF, marges de décision, et décodages greedy avec
features HF injectées / gain corrigé. Script : `scripts/summarize_attribution.py`,
pilote : `scripts/run_attribution.sh` et `scripts/run_gain_control.sh`.
Conclusion provisoire : signature encodeur identique in/out domain et injection HF sans effet ;
fidélité du décodeur inchangée (cos moy 0,9998) ; écarts dominés par les swaps de quasi-égalités
sur positions à faible marge. Témoin fp16 et group8 en cours de mesure.
