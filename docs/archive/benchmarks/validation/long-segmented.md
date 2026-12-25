# Audios longs : segmenté (12 s, recouvrement 2 s) vs direct vs HF

Config ANE `pal4`, spéculatif q8, encodeur 3000. Segments par
`scripts/long_chunk_validate.py` (stride 10 s, fusion par recouvrement de mots).
Sorties segmentées : `ane-segmented/<config>/<clip>/` ; directes : `ane/<config>/<clip>/`.
WER/CER contre la vérité terrain ; « vs HF » = contre la référence HF du clip.

| Clip | Audio | Mode | Fusion fiable | Segments | Tokens | Total (s) | Wall (s) | RTF wall | WER vérité | CER vérité | WER vs HF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fr_long_24 | 24.76 s | segmenté | **non** | 3 | 390 | 22.33 | 33.5 | 1.351 | 17.91 % | 14.29 % | 14.49 % |
| fr_long_24 | 24.76 s | HF direct | — | — | — | 61.23 | — | — | 4.48 % | 1.70 % | — |
| fr_long_24 | 24.76 s | **ANE direct** | — | 1 | 320 | 12.55 | — | — | 4.48 % | 2.04 % | — |
| en_long_35 | 35.32 s | segmenté | oui | 4 | 557 | 30.86 | 45.1 | 1.277 | 1.08 % | 0.68 % | 0.00 % |
| en_long_35 | 35.32 s | HF direct | — | — | — | 87.98 | — | — | 1.08 % | 0.68 % | — |
| en_long_58 | 58.07 s | segmenté | oui | 6 | 911 | 48.33 | 68.9 | 1.186 | 1.36 % | 0.72 % | 0.68 % |
| en_long_58 | 58.07 s | HF direct | — | — | — | 138.24 | — | — | 0.68 % | 0.43 % | — |

## Lecture

- **fr_long_24** : fusion **non fiable** (2 couture(s) signalée(s), concaténation directe) → le WER affiché mesure la fusion, **pas le modèle**. Texte dupliqué aux jonctions. Ne pas utiliser ce résultat pour juger la qualité.
  - segment 1: recouvrement non fiable (k=2 mots, score=1.000, seuil=0.55, min=3 mots) ; concaténation directe
  - segment 2: recouvrement non fiable (k=5 mots, score=0.400, seuil=0.55, min=3 mots) ; concaténation directe
  Direct possible sur ce clip : 12.55 s contre 22.33 s segmenté (**1.78× plus rapide**), 320 tokens contre 390 (le recouvrement re-transcrit ~20 % d'audio), WER direct 4.48 %. Textes direct et segmenté identiques : False.
- **en_long_35** : fusion fiable (3 coutures). WER segmenté 1.08 % contre HF direct 1.08 %, écart vs HF 0.00 %, RTF wall 1.28.
  Pas de direct possible : mel au-delà de t-mel 3000.
- **en_long_58** : fusion fiable (5 coutures). WER segmenté 1.36 % contre HF direct 0.68 %, écart vs HF 0.68 %, RTF wall 1.19.
  Pas de direct possible : mel au-delà de t-mel 3000.

- Coût de la segmentation : +20 % d'audio à cause du recouvrement, plus un
  chargement, un prefill et un passage encodeur par segment. À réserver aux
  audios qui ne tiennent pas en une passe encodeur, et **toujours vérifier
  `fusion_reliable`** avant d'interpréter un WER.
