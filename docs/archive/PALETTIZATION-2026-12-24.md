# Palettisation 4-bit Voxtral sur ANE — résultats du 24 déc. 2026

## Résultat principal

La piste `4bit_weight_palettized_group32` **fonctionne sur le M1 Pro** avec notre runtime
(macOS 27.2.1, coreai-torch 0.4.3, torch 2.9.0). Les poids sont bien sous forme d’indices
4-bit + LUT dans le MLIR. Le cache compilé conserve un footprint comparable au source et
l’inférence accélère : pas de dépliage fp16 plein dans notre test.

La nouvelle configuration **2×13 couches palettisées + lm_head ANE fp16 + spéculatif 32**
donne, sur `assets/ane/test_fr.wav` (4,65 s) :

- **decode : 1,82–1,84 s pour 69 tokens = 37,5–37,9 tok/s**, 31 passes, 2,23 tok/passe ;
- **total mesuré par le script : 4,3–4,5 s** (processeur, chargement, encodeur, prefill, decode) ;
- **wall froid de la commande : 7,56–7,79 s**, imports Python inclus ;
- texte : « Bonjour, ceci est un test de transcription audio sur le neural angine. » ;
- par rapport à l’ancienne meilleure config fp16 (1,15 tok/s, total script 100,3 s) :
  **×32,6–33,0 en decode** et **×22,3–23,3 sur le total script**.

Le total script de 4,3–4,5 s est légèrement inférieur à la durée audio de 4,65 s. La commande
froide complète reste à 7,56–7,79 s à cause des imports : ne pas confondre les deux mesures.
Ce résultat est validé sur un court extrait ; la généralisation à d’autres audios et aux
fichiers longs reste à tester.

## Correction de l’ancienne conclusion

L’ancienne affirmation « fp16 obligatoire » ne décrivait que **notre export custom sans
compression**, qui appelait directement `export_ios_model`. Le stack installé fournit bien :

- `DEFAULT_IOS_COMPRESSION_PRESET = "4bit_weight_palettized_group32"` ;
- `KMeansPalettizer` dans `coreai-opt` ;
- `torch.ops.coreai.lut_to_dense` et le packing sub-byte dans `coreai-torch`.

Il n’est pas nécessaire d’avoir un matmul entier fusionné : la palettisation décode les
poids via LUT avant les projections. En revanche, cela reste une quantification avec perte ;
la précision est mesurée plus bas.

## Implémentation

`scripts/export_voxtral_decoder.py` accepte maintenant :

```text
--palettize {4bit_weight_palettized_group32,4bit_weight_palettized_group8}
--palettize-workers N       # défaut 1
```

Sans `--palettize`, le chemin fp16 existant est inchangé et a été re-testé. Le helper local
utilise `KMeansPalettizer` directement, car le helper Apple force 32 workers. Les imports
coreai-opt sont paresseux. Avec torch 2.9, les positions utilisent
`torch.arange(q).to(torch.uint16)`.

Le JIT k-means requiert `ninja` sur le `PATH` :

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH
```

`scripts/transcribe_ane.py` charge les gathers q8/q16 seulement lorsqu’ils existent, ce qui
permet d’utiliser les assets expérimentaux exportés avec `--query-lens 8` uniquement.
`scripts/ane_teacher_logits.py` accepte maintenant des chemins explicites pour les chunks,
le lm_head et les ground truths.

## Recette validée

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH
PY=/tmp/coreai-models/.venv/bin/python

$PY scripts/export_voxtral_decoder.py \
  --layers 13 --layer-offset 0 --context 512 \
  --split-lm-head --no-final-norm --query-lens 8 --gather-query-lens 8 \
  --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
  --out /tmp/voxtral-pal4/chunk0

# Le second chunk garde la norm finale : ne pas mettre --no-final-norm.
$PY scripts/export_voxtral_decoder.py \
  --layers 13 --layer-offset 13 --context 512 \
  --split-lm-head --query-lens 8 --gather-query-lens 8 \
  --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
  --out /tmp/voxtral-pal4/chunk1

$PY scripts/transcribe_ane.py \
  --wav assets/ane/test_fr.wav \
  --encoder assets/ane/encoder1600/encoder.aimodel \
  --chunks assets/ane/pal4/chunk0/decoder.aimodel \
           assets/ane/pal4/chunk1/decoder.aimodel \
  --lm-head assets/ane/lmhead/lmhead.aimodel \
  --t-mel 1600 --spec-draft 32
```

Les mêmes commandes sont dans `scripts/build_assets.sh`.

## Tailles et packing

| Mesure | fp16 | 4-bit palettisé group32 |
|---|---:|---:|
| 1 couche, `main.mlirb` | 635 771 751 octets | 461 216 815 octets |
| 1 couche, cache compilé | ~607 Mio | ~440 Mio |
| 13 couches + table int8, `main.mlirb` | — | 1 161 186 232 octets (chunk0) |
| 13 couches + table int8, `main.mlirb` | — | 1 161 194 190 octets (chunk1) |

Sur 1 couche, la taille palettisée correspond à **table int8 + indices 4-bit packés +
~266 Ko de LUT et de surcoût**. `lut_to_dense` est présent dans le MLIR palettisé et absent du
MLIR fp16. Les 26 couches contiennent 3 031 461 888 paramètres : les indices 4-bit seuls
représentent **1,412 GiB**, hors petit surcoût LUT.

SHA256 des copies durables :

```text
chunk0 a31b80a74ccb456001289f69b7d943d972a547703163c53b5d9f22ab83a5ef6a
chunk1 4d9dcd070afbf6e93df96fa7ef0fa931b9a372b5a3c5771780eae9e4a43c6a16
```

## Latence et résidence

| Test | Résultat |
|---|---:|
| 1 couche fp16 résident | 6,1 ms/appel |
| 1 couche pal4 résident | 4,5 ms/appel |
| 13 couches pal4, chargement/compilation | 60,17 s |
| 13 couches pal4 résident | **19,2 ms/appel** |
| Alternance chunk0 ↔ chunk1 pal4 | **19,1–23,7 ms**, pas de taxe de ~600 ms |
| Chaîne chunk0 → chunk1 → lm_head | **55,7–59,6 ms** après warmup |
| lm_head fp16 résident dans la chaîne | 17,2–17,3 ms |

Les deux chunks + le lm_head fp16 représentent **3 127 687 999 octets** (~3,128 Go,
2,913 GiB) de `main.mlirb`. Ils restent simultanément résident dans le bench isolé :
l’ancienne taxe de switch disparaît. Le pipeline complet charge aussi l’encodeur ; ses
mesures bout en bout sont celles du tableau de résultat, sans supposer de mécanisme
d’éviction non mesuré.

## Précision et comparaison HF

### Génération

- Greedy pal4 vs continuation HF (`hf_generated_ids.json[39:]`) : **64/69 IDs identiques**.
- Les 5 écarts sont un décalage d’un slot autour de deux mots.
- Les **16 tokens de texte filtrés** (hors tokens 32/33) sont **identiques et dans le même
  ordre** ; la transcription est donc identique.
- Le spéculatif 32 produit des IDs **strictement identiques au greedy pal4**.

### Teacher-forced

Commande avec les ground truths durables et les deux chunks pal4 :

- **argmax : 107/108 positions** contre HF ;
- **cosinus des logits : min 0,9974, moyenne 0,9998**.

L’unique désaccord est la position 62, une quasi-égalité chez HF (token 33 = 12,27,
token 32 = 12,22). L’ancien fp16 était à 108/108 et cos min 0,9999 : la palettisation group32
introduit donc une petite régression mesurable, sans changer le texte de ce test.

## Évaluation des autres pistes proposées

- **Micro-ASR + arbre qlen=64** : le masque additif peut exprimer un arbre, mais deux
  hypothèses sur le même slot KV ne peuvent pas coexister avec l’écriture contiguë actuelle.
  Le drafter doit aussi prédire le token d’attente 32. Cette piste devient secondaire tant
  que les switches restent nuls ; une simulation offline sur les teacher logits est le
  prochain test logique si un meilleur drafter est nécessaire.
- **Batch de 4–8 fenêtres dans qlen=64** : bloqué en l’état par batch=1, un seul `in_step`
  scalaire et une seule plage KV contiguë. Il faut modifier le contrat/export vendor.
- **lm_head CPU** : la table fait 805 Mo en fp16, 402 Mo en int8 et 1,61 Go en fp32.
  « ~400 Mo » n’est vrai que pour int8 ; « <10 ms » n’est pas mesuré. Le CPU fp32 était déjà
  plus lent dans l’ancienne config.
- **Asset multi-fonctions à poids indépendants** : le risque de dépasser la résidence reste
  réel ; les switches intra-asset gratuits avaient été mesurés avec poids partagés.

## Prochaines étapes utiles

1. Tester `group8` ou un mixed-precision ciblé pour récupérer le dernier argmax, puis
   re-mesurer taille/latence ; ne pas supposer un gain sans test.
2. Valider plusieurs extraits et de l’audio long avant de généraliser le « temps réel ».
3. Prefill qlen=64 et passes spéculatives plus larges si les assets correspondants sont
   ré-exportés.
4. Déduplication des tables d’embedding et lm_head palettisé seulement si davantage de
   marge de résidence est nécessaire.

## Livrables

- Assets durables : `assets/ane/pal4/chunk{0,1}/decoder.aimodel`.
- Logs et IDs : `benchmarks/pal4/`.
- Recette : `scripts/build_assets.sh`.
- Export : `scripts/export_voxtral_decoder.py`.
- Pipeline : `scripts/transcribe_ane.py`.
- Validation : `scripts/ane_teacher_logits.py` et `benchmarks/pal4/teacher.log`.
- Bench de résidence : `scripts/bench_pal4_switch.py` et `benchmarks/pal4/switch-durable.log`.
