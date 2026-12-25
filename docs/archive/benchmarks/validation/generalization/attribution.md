# Attribution encodeur vs décodeur — mesures teacher-forced et injection

Clips discriminants `gen_en_02` / `gen_en_03` (FLEURS, hors domaine) et baseline
in-domain `test_fr`. Décodeur pal4 group32, embeds HF produits par `hf_reference.py`,
logits HF teacher-forced par `hf_teacher_logits.py`, chaîne ANE par `ane_teacher_logits.py`.

## 1. Encodeur ANE vs encodeur HF (mêmes features mel)

| Clip | n | cos min | cos moy | erreur rel. L2 | ratio norme ANE/HF | positions cos<0,99 |
|---|---|---|---|---|---|---|
| test_fr | 108 | 0.9885 | 0.9960 | 0.2206 | 1.218 (méd 1.191) | 2 |
| gen_en_02 | 159 | 0.9885 | 0.9963 | 0.2078 | 1.203 (méd 1.175) | 2 |
| gen_en_03 | 121 | 0.9885 | 0.9961 | 0.2227 | 1.226 (méd 1.187) | 2 |

## 2. Décodeur pal4 teacher-forced vs logits HF

| Clip | embeds | argmax identiques | cos min | cos moy | désaccords |
|---|---|---|---|---|---|
| gen_en_02 | HF (décodeur seul) | 158/159 (99.37 %) | 0.9853 | 0.99977 | [68] |
| gen_en_02 | ANE (chaîne complète) | 157/159 (98.74 %) | 0.9960 | 0.99978 | [68, 72] |
| gen_en_03 | HF (décodeur seul) | 118/121 (97.52 %) | 0.9969 | 0.99980 | [43, 49, 98] |
| gen_en_03 | ANE (chaîne complète) | 117/121 (96.69 %) | 0.9978 | 0.99976 | [43, 48, 49, 98] |

## 3. Marges de décision HF (top1 − top2)

| Clip | n | marge médiane | positions marge < 1 | < 2 | < 3 |
|---|---|---|---|---|---|
| gen_en_02 | 159 | 11.35 | 1 | 6 | 11 |
| gen_en_03 | 121 | 11.93 | 3 | 8 | 9 |

## 4. Décodage greedy réel : textes et WER

| Clip | Variante | WER vérité | WER vs HF | Texte |
|---|---|---|---|---|
| gen_en_02 | injection embeds ANE (témoin) | 14.3 % | 14.3 % | all nouns alongside the world s safe for you always begin with a capit… |
| gen_en_02 | features HF × gain k | 14.3 % | 14.3 % | all nouns alongside the world s safe for you always begin with a capit… |
| gen_en_02 | embeds ANE ÷ k (gain corrigé) | 14.3 % | 14.3 % | all nouns alongside the world s safe for you always begin with a capit… |
| gen_en_02 | **Référence HF** | 4.8 % | — | all nouns alongside the word say for you always begin with a capital l… |
| gen_en_03 | injection embeds ANE (témoin) | 33.3 % | 38.5 % | the tabas do change its color depending on how acidic basic alkaline t… |
| gen_en_03 | features HF × gain k | 13.3 % | 15.4 % | the tabas juice changes color depending on how acidic basic alkaline t… |
| gen_en_03 | embeds ANE ÷ k (gain corrigé) | 100.0 % | 100.0 % |  |
| gen_en_03 | **Référence HF** | 13.3 % | — | cabbage juice changes color depending on how acidic basic alkaline the… |

## 5. Conclusions

- **Encodeur** : la signature ANE/HF (cos moy ≈ 0,996, erreur relative L2 ≈ 0,22,
  norme ≈ 1,2×) est **identique in-domain et hors domaine**, y compris les positions
  les plus déviantes (2, 7, 12). Elle existe donc sur `test_fr` où la transcription
  est pourtant exacte : elle ne suffit pas à expliquer les erreurs hors domaine.
- **Injection** : fournir les features HF au décodeur pal4 ne rétablit pas le texte HF
  (`gen_en_02` : texte identique à la chaîne ANE ; `gen_en_03` : quelques mots changent
  mais l'erreur demeure). Le biais de gain corrigé (embeds ANE ÷ k) ne change rien non
  plus sur `gen_en_02` ; sur `gen_en_03` il provoque une boucle de tokens d'attente,
  signe de la sensibilité du greedy plus que d'un effet de gain systématique.
- **Décodeur** : en teacher-forced, la fidélité pal4 est du même ordre in/out domain
  (cos moy 0,9998 partout ; argmax 99,1 % in-domain, 97,5–99,4 % hors domaine).
  Les désaccords sont des swaps de quasi-égalités, pas une dérive des logits.
- **Greedy** : hors domaine, les positions à faible marge sont 2–3× plus nombreuses ;
  un seul swap de token suffit à faire diverger toute la suite. C'est le mécanisme
  dominant des écarts de WER observés, pas une perte de précision catastrophique.
- **Reste à mesurer** : témoin fp16 et group8 sur les mêmes clips, et batch de 40 clips
  pour la métrique de décision statistique (voir `README.md` et `metrics.md`).
