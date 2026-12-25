# Batch de décision — 40 clips FLEURS hors domaine, 3 configurations ANE

40 clips `google/fleurs` (20 FR `fr_fr` + 20 EN `en_us`, split `test`, 5–11 s), préparés après
tous les réglages. Chaque clip est transcrit par la référence HF (MPS) et par trois chaînes ANE :
**pal4** (group32, 2×13L), **group8** (2×13L, LUT plus fine), **fp16** (témoin 4×7L, 5 clips).
Données : `~/.local/share/voxtral-generalization-40/`. Métriques détaillées : `metrics.md` /
`metrics.json`. Attribution encodeur/décodeur : `../generalization/attribution.md`.

## 1. Métrique de décision (40 clips, apparié par clip)

| Config | n | WER vérité moy | WER vérité méd | WER vs HF moy | Textes = HF | Textes vides (absolus) | Vides alors que HF non vide* | tok/s méd |
|---|---|---|---|---|---|---|---|---|
| **HF (référence)** | 40 | **13,7 %** | 9,7 % | — | — | **2** (`gen_en_04`, `gen_en_08`) | — | 5,9 |
| **pal4 group32** | 40 | **13,8 %** | **7,9 %** | **6,4 %** | 53 % | **1** (`gen_en_04`) | **0** | 37,3 |
| group8 | 40 | 17,7 % | 10,3 % | 10,1 % | 58 % | **3** (`gen_en_03`, `gen_en_04`, `gen_en_14`) | **2** (`gen_en_03`, `gen_en_14`) | ~40 |
| fp16 (témoin) | 5 | 8,3 % | 5,3 % | 4,1 % | 40 % | 0 | 0 | 1,17 |

\* Un vide n'est pas automatiquement une dégénérescence propre à l'ANE. `gen_en_04` est vide
chez HF, pal4 et group8 ; `gen_en_08` est vide chez HF mais produit du texte chez pal4 et
group8. Il faut donc lire les deux colonnes ensemble, et ne pas résumer le résultat à
« 0 dégénérescence contre 1 pour HF ».

**Lecture** : sur 40 clips, pal4 égale HF en WER moyen contre la vérité terrain (13,8 % contre
13,7 %) et fait même mieux en médiane (7,9 % contre 9,7 %). L'alerte des 6 premiers clips
(19,1 % contre 12,2 %) était du **bruit d'échantillonnage** — exactement le risque signalé.
53 % des textes sont strictement identiques à HF, et l'écart moyen n'est que de 6,4 % de WER.
Cette parité statistique ne signifie pas que HF est une référence parfaite : HF échoue aussi
sur `gen_en_04` et `gen_en_08`, et pal4 a un vide absolu sur `gen_en_04`.

## 2. pal4 vs group8 : apparié, avec et sans cas dégénérés

| Comparaison | n | pal4 gagne | group8 gagne | égalités | WER moy pal4 | WER moy group8 |
|---|---|---|---|---|---|---|
| WER vérité, tous clips | 40 | 7 | 7 | 26 | 13,83 % | 17,66 % |
| WER vérité, hors dégénérescences | 37 | 5 | 7 | 25 | 11,35 % | **10,98 %** |
| WER vs HF, hors dégénérescences | 37 | 5 | 6 | 26 | 5,38 % | 5,21 % |

**group8 n'est pas un progrès sûr** : qualité moyenne équivalente une fois les cas dégénérés
exclus, mais **2 vides alors que HF produit du texte, contre 0 pour pal4**. En absolu, group8
a 3 vides et pal4 1 ; le vide commun `gen_en_04` est aussi vide chez HF. La granularité de LUT
plus fine ne réduit pas monotonicement les erreurs de décodage greedy.

## 3. Témoin fp16 sur 5 clips discriminants (WER vérité)

| Clip | HF | fp16 | group8 | pal4 |
|---|---|---|---|---|
| gen_fr_01 | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| gen_fr_02 | 19,2 % | 11,5 % | 11,5 % | 11,5 % |
| gen_en_01 | 5,3 % | 5,3 % | 5,3 % | 5,3 % |
| gen_en_02 | 4,8 % | **4,8 %** | 9,5 % | 14,3 % |
| gen_en_03 | 13,3 % | **20,0 %** | 100 % (vide) | 33,3 % |

- **Même fp16 ne reproduit pas HF hors domaine** (`gen_en_02` : « safe » contre « say » ;
  `gen_en_03` : « tabitha » contre « cabbage ») : il existe un écart numérique ANE/HF
  intrinsèque, indépendant de la quantification.
- La palettisation ajoute du bruit par-dessus : sur ces clips durs, fp16 < group8 < pal4 en
  dérive, avec des dégénérescences possibles.
- fp16 coûte **×14 en vitesse** (1,17 tok/s contre ~39) : pas de temps réel.

## 4. Greedy vs spéculatif : la boucle spéculative est hors de cause

10 comparaisons avec texte des deux côtés (pal4/group8 × 4 clips + fp16 × 2) : **textes identiques dans tous les
cas**, y compris les textes vides de group8. Les dégénérescences sont donc une propriété de la
trajectoire greedy du modèle quantifié sur clips durs, pas un artefact du draft 32 systématique.
Détail : `~/.local/share/voxtral-generalization-40/ane-greedy/`.

## 5. Décision et recommandations

1. **Garder pal4 group32 + spéculatif 32** : meilleur compromis vitesse/qualité, WER moyen
   égal à HF et aucun vide pal4 alors que HF produit du texte. Ne pas migrer vers group8.
2. **Détecter puis récupérer sur les mêmes poids pal4 résidents** : gate parole/VAD, texte
   vide ou > 90 % de tokens d'attente 32/33, répétition ; essai déterministe avec 120 ms de
   silence, puis sampling T=0,2/0,4 avec gate de confiance. Ne pas réintroduire le repli
   `spec32 → greedy` : les 10 comparaisons ont montré qu'il est un no-op.
3. **fp16 seulement en dernier recours explicite** pour les clips durs si le coût ×14 est
   acceptable ponctuellement ; ce n'est pas le repli par défaut du nouveau pipeline.
4. **Temps re-mesurés à machine calme** (5 clips, `ane-quiet/pal4/`) : RTF wall médian
   **1,01** (0,84–1,41), 40,1 tok/s médian, textes **strictement identiques** au batch mesuré
   sous charge → déterminisme confirmé. Les wall/RTF du batch principal, mesurés sous charge
   concurrente, ne sont pas utilisés pour les conclusions de vitesse. fp16 reste mesuré sur
   5 clips seulement.
