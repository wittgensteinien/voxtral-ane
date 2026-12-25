# Validation sur audio réel — Voxtral Mini 4B sur Neural Engine

Date : 2026-12-24. Machine : MacBook Pro M1 Pro 32 Go, macOS 27.2.1.
Modèle : `mistralai/Voxtral-Mini-4B-Realtime-2602`, décodeur 26 couches exporté en
2 chunks de 13 couches, poids **palettisés 4 bits** (`4bit_weight_palettized_group32`,
`lut_to_dense`), lm_head fp16 sur ANE, encodeur ANE (`t-mel` 1600 ou 3000).
Décodage spéculatif `--spec-draft 32`, prefill q8 ou q64.

Toutes les durées ci-dessous distinguent :
- `total_seconds` : mesuré par le script, **hors imports Python** ;
- `wall_seconds` : commande froide, **imports Python inclus** ;
- WER/CER : contre la **vérité terrain** (transcriptions LibriSpeech / MLS) ;
- « vs HF » : contre la référence Hugging Face du même clip (MPS, IDs et texte).

Sources audio : `openslr/librispeech_asr` et `facebook/multilingual_librispeech`,
CC-BY-4.0. Bruit : bruit blanc synthétique déterministe (seed `20261224`), SNR 15 dB.
Longs : concaténations d'extraits réels avec 0,5 s de silence, vérité terrain concaténée.

Fichiers de résultats :
- `benchmarks/validation/metrics.md` / `metrics.json` — WER/CER/timings par clip et par config ;
- `benchmarks/validation/repetitions.md` — médianes et dispersion sur runs répétés ;
- `benchmarks/validation/manifest.json` — corpus.

## Mise à jour du 2026-12-25 — état courant des chantiers

Les sections 1 à 8 ci-dessous sont l'instantané historique du 2026-12-24. Pour
l'état après les trois chantiers demandés, faire foi aux rapports suivants :

1. **Détecteur et repli résident** — [FALLBACK-DEGENERACY-2026-12-25.md](FALLBACK-DEGENERACY-2026-12-25.md) :
   fallback `auto`/`shift`/`sample`, pas de no-op `spec32 → greedy`, 10/10 tests
   détecteur et 8/8 tests pipeline. Le motif tardif `invalid_token` (token 0) est
   couvert par les tests purs, sans nouvelle campagne ANE complète après cet ajout.
2. **Worker chaud** — [WORKER-HOT-2026-12-25.md](WORKER-HOT-2026-12-25.md) :
   socket Unix local, états neufs par requête, profil chaud. Le gain médian
   **×1,81 est un gain de wall de bout en bout**, pas une accélération du calcul
   ANE chaud.
3. **Audio long VAD** — [VAD-LONG-2026-12-25.md](VAD-LONG-2026-12-25.md) :
   16 tranches validées sur trois fichiers, 16/16 tests purs, 3/3 tests du runner
   factice et 4/4 tests d'identité direct/worker, résultats WER/CER et compromis
   temps/qualité. Le planificateur reste glouton sans backtracking ; les limites,
   la reprise fingerprintée et l'outlier ANE exclu y sont documentés.

Aucun nouvel export ANE `qlen=64` ou lm_head palettisé n'a été lancé pendant ces
trois chantiers. Les anciens assets et les références chiffrées de cette note
historique ne doivent pas être lus comme l'état des fichiers après le 25.

## 1. Campagne courte : 7 clips × 3 configs, 21/21 runs sans erreur

Clips : `en_clean_03` (3,50 s), `en_clean_05` (5,03 s), `en_other_05` (5,02 s),
`fr_10` (10,67 s), `fr_10_noise15` (10,67 s, SNR 15 dB), `en_clean_14` (14,22 s),
`fr_13` (13,59 s). `en_clean_14` et `fr_13` dépassent `t-mel` 1600 → encodeur 3000.

| Config | WER vérité moy | CER vérité moy | WER vs HF | Texte = HF | tok/s decode | RTF wall moy | Wall moy |
|---|---|---|---|---|---|---|---|
| fp16 | 2,5 % | 1,1 % | 0,0 % | 7/7 | 1,08 | 18,41 | 157,2 s |
| pal4 (q8) | 3,3 % | 1,2 % | 0,8 % | 6/7 | 36,65 | 1,27 | 10,0 s |
| pal4-q64 | 3,3 % | 1,2 % | 0,8 % | 6/7 | 35,74 | 1,26 | 9,9 s |
| référence HF | 2,4 % | 1,0 % | — | — | 4,84 | 2,91 | total moy 48,7 s |

- **Accélération pal4 vs fp16 : ×23,5 sur `total_seconds`** (moyenne 152,8 s → 6,5 s)
  et **×15,7 sur le wall froid** (157,2 s → 10,0 s), imports Python inclus.
- **Temps réel atteint sur les clips ≥ 10 s, wall froid compris** (RTF = wall / durée audio) :
  `fr_10` q64 **0,869**, `fr_10` pal4 **0,938**, `fr_10_noise15` pal4 **0,939**,
  `fr_13` pal4 **0,945**, `en_clean_14` q64 **0,970**.
- `en_clean_14` : les trois configs produisent **188/188 IDs identiques à HF** ;
  fp16 241,7 s contre pal4 10,6 s pour un résultat strictement identique.
- Bruit SNR 15 dB : pal4 = fp16 = HF, WER 6,2 % dans les trois cas. La palettisation
  ne dégrade pas la robustesse au bruit sur ce cas.
- Les écarts de WER moyen entre pal4 et fp16 proviennent d'**un seul clip** (`fr_13`, §3).

## 2. Audio long en direct, sans segmentation : `fr_long_24` (24,76 s)

Encodeur `t-mel` 3000, `bound` génération 359 < contexte 512, mel 2872 trames.

| Config | Tokens | Préfill | Encodeur | Décode | Total | Wall | RTF wall | WER vérité | CER vérité |
|---|---|---|---|---|---|---|---|---|---|
| pal4 | 320 | 0,795 s | 1,84 s | 8,72 s (36,7 tok/s) | 13,13 s | **18,1 s** | **0,730** | **4,48 %** | 2,04 % |
| pal4-q64 | 320 | 0,660 s | 1,86 s | 8,78 s (36,4 tok/s) | 13,06 s | **16,7 s** | **0,675** | **4,48 %** | 2,04 % |
| référence HF | 320 | — | — | — | 61,23 s | — | 2,473 | **4,48 %** | 1,70 % |

**WER identique à HF (4,48 %)**, texte différent uniquement dans la zone « scheherazade »
(voir §3). IDs : préfixe commun 197/320 avec HF, divergence ensuite.
Conclusion : un clip de 25 s tient **en une seule passe**, encodeur 3000 + 2 chunks pal4 +
lm_head, sans segmentation et sans dépassement de contexte.

Limites mesurées des encodeurs (trames mel) : `fr_long_24` 2872 → direct possible ;
`en_long_35` 3928 → au-delà de `t-mel` 3000, `bound` 491 proche de 512 ;
`en_long_58` 6200 → `bound` 775 > 512, **segmentation obligatoire**.

### Contexte du décodeur : mesures dédiées de 64 à 512 tokens

Bench dédié (`scripts/context_bench.py`, entrées tuilées depuis les ground truths HF,
assets pal4, prefill et decode q8, un processus par cas) — détail dans
`benchmarks/validation/context.md`.

| Contexte | Préfill | ms/token | Décode greedy |
|---|---|---|---|
| 64 | 0,42 s | 6,61 | 15,96 tok/s |
| 256 | 1,30 s | 5,08 | 16,65 tok/s |
| 496 | 2,48 s | 5,00 | 16,92 tok/s |
| 512 | 2,54 s (64 batches q8) | 4,96 | non mesuré (déborderait le contexte) |

- **Préfill linéaire** de 64 à 512 tokens (~5 ms/token après échauffement), sans rupture.
- **Décode indépendant de la longueur de contexte** : 15,96–17,07 tok/s de n=64 à n=496.
  La lecture du cache KV n'est pas le goulot à ces tailles.
- **Aucun échec de chargement ou de résidence** jusqu'à ctx 512 avec 2 chunks + lm_head.
- Conséquence : pour les audios longs, la limite est l'**encodeur** (t-mel), pas le
  contexte du décodeur. `en_long_35` (bound 491) tiendrait côté décodeur.
- Correctif au passage : `resolve_assets()` choisissait les chunks q64 dès qu'ils
  existaient, quel que soit le qlen demandé ; il suit désormais le qlen (un bench q8
  ne dépend plus du cache des assets q64).

### Audios longs segmentés, et fiabilité de la fusion

`en_long_35` (35,32 s) et `en_long_58` (58,07 s) dépassent `t-mel` 3000 → segmentation
obligatoire (12 s, recouvrement 2 s, stride 10 s). Détail chiffré dans
`benchmarks/validation/long-segmented.md`, produit par
`scripts/summarize_long_segmented.py`.

| Clip | Mode | Fusion fiable | Total | Wall | RTF wall | WER vérité | WER vs HF |
|---|---|---|---|---|---|---|---|
| en_long_35 | segmenté (4) | oui (3 coutures) | 30,86 s | 45,1 s | 1,28 | **1,08 %** | **0,00 %** |
| en_long_35 | HF direct | — | 87,98 s | — | — | 1,08 % | — |
| en_long_58 | segmenté (6) | oui (5 coutures) | 48,33 s | 68,9 s | 1,19 | 1,36 % | 0,68 % |
| en_long_58 | HF direct | — | 138,24 s | — | — | 0,68 % | — |
| fr_long_24 | segmenté (3) | **non (2 coutures)** | 22,33 s | 33,5 s | 1,35 | non interprétable | non interprétable |
| fr_long_24 | **ANE direct** | — | **12,55 s** | 18,1 s (1re mesure) | **0,73** | **4,48 %** | 4,3 % |

- **`en_long_35` segmenté est identique à HF** (WER vs HF 0,00 %, WER vérité 1,08 %
  dans les deux cas) : la chaîne ANE pal4 + segmentation ne perd rien sur ce clip.
- **`en_long_58`** : écart résiduel de 0,68 point de WER vs HF, fusion fiable.
- **`fr_long_24` segmenté est un contre-exemple de fusion** : les deux coutures ont été
  signalées non fiables (recouvrement de 2 mots < minimum 3, puis score 0,40 < seuil
  0,55) et le texte fusionné duplique des mots (« salomon s'écria Salomon. S'écria… »,
  « She Razad s'apercevant le jour »). Son WER de 17,91 % **mesure la fusion, pas le
  modèle**. Le direct sur le même clip donne 4,48 %, identique à HF.
- Correctif appliqué : `long_chunk_validate.py` écrit désormais `fusion_reliable`,
  `fusion_warnings` et `fusion_seams` dans `timing.json` et affiche `FUSION NON FIABLE`
  au lieu de `OK`. **Toujours vérifier ce drapeau avant d'interpréter un WER segmenté.**
- Coût de la segmentation : +20 % d'audio (recouvrement) + un chargement, un prefill et
  un encodeur par segment. Sur `fr_long_24`, le direct est **1,78× plus rapide** que le
  segmenté (12,55 s contre 22,33 s) et produit 320 tokens contre 390.
- Reproductibilité du direct : deux mesures indépendantes de `fr_long_24` en pal4
  (13,13 s puis 12,55 s), **texte identique** dans les deux cas.

## 3. Point ouvert : divergence de texte sur `fr_13`

- fp16 ANE : **180/180 IDs identiques à HF**, WER vérité 11,43 %, CER 3,59 %.
- pal4 et pal4-q64 : préfixe commun **9/180** seulement, WER vérité **17,14 %**, CER 4,19 %,
  WER vs HF 5,6 %. Deux mots d'erreur supplémentaires (« s » et « à ») :
  ANE pal4 « … chez erasade **s** apercevant le jour interrompit la **à** son compte »,
  HF/fp16 « … chez erasade apercevant le jour interrompit la son compte ».
- Cette zone est **instable chez HF lui-même** : sur `fr_long_24` (qui contient le même
  extrait), HF écrit « chez irasade **s** apercevant … son cont**e** » et pal4
  « chez herazaz apercevant … son comp**te** » — WER identique (4,48 %) dans les deux cas.
  La vérité terrain est « scheherazade apercevant le jour interrompit là son conte » :
  les deux systèmes se trompent sur le nom propre.
- Autres écarts d'IDs sans effet sur le texte : décalages d'un slot de tokens d'attente
  32/33 (`en_clean_03` divergence à 42, **présente aussi en fp16** → alignement ANE/HF ;
  `en_other_05` à 38 et `fr_10_noise15` à 89, spécifiques pal4 mais texte normalisé identique).

**Test décisif exécuté** (`scripts/run_validation_stage3.sh`, pal4 greedy
`--spec-draft -1` contre pal4 spéculatif) : **les IDs greedy et spéculatifs sont
strictement identiques** sur les trois clips testés — `fr_13` 180/180, `en_other_05`
73/73, `fr_10_noise15` 144/144. La boucle spéculative est donc **exacte**, y compris sur
le clip divergent : la divergence `fr_13` vient de la **palettisation 4 bits**, pas du
décodage spéculatif. Piste pour la réduire : précision mixte (quelques couches en fp16)
ou `group8`, à évaluer sur ce clip précisément.

Le spéculatif apporte au passage un gain mesuré à sortie identique :

| Clip | Greedy decode | Spéculatif decode | Gain decode | Gain total |
|---|---|---|---|---|
| fr_13 | 10,45 s (17,22 tok/s, 180 passes) | 5,63 s (31,98 tok/s, 96 passes) | ×1,86 | ×1,68 |
| en_other_05 | 4,26 s (17,14 tok/s, 73 passes) | 1,93 s (37,76 tok/s, 32 passes) | ×2,20 | ×1,55 |
| fr_10_noise15 | 8,47 s (17,01 tok/s, 144 passes) | 4,16 s (34,63 tok/s, 71 passes) | ×2,04 | ×1,67 |

## 4. Prefill q64 : mesuré sur runs répétés, **pas de gain bout-en-bout**

Campagne initiale + 3 répétitions (`ane-rep1..3`), runs en échec exclus
(25 runs exploitables sur 42, voir §5). Détail dans `benchmarks/validation/repetitions.md`.

| Config | n runs | Préfill méd | Décode méd | Total méd | Wall méd |
|---|---|---|---|---|---|
| pal4 (q8) | 21 | 0,851 s | stable | ~4,6 s | ~8,1 s |
| pal4-q64 | 17 | 0,676 s | **+4–6 % plus lent** | 4,99 s | 8,5 s |

- Préfill q8 stable à 0,84–0,87 s (outliers rapides 0,27–0,29 s).
- Préfill q64 **bimodal** : soit 0,13–0,15 s (régime rapide déjà vu sur `test_fr`),
  soit 0,65–0,69 s. Médiane 0,676 s → gain médian de ~0,17 s seulement.
- Le décodage q64 est systématiquement plus lent (1,43 s contre 1,34 s ;
  4,19 s contre 4,12 s ; 5,65 s contre 5,49 s), ce qui annule le gain de préfill.
- **Conclusion : ne plus investir dans q64 en l'état.** Le préfill ne pèse que 15–20 %
  du total ; le décodage domine. Les gains futurs sont côté decode (fenêtres
  spéculatives plus larges, lm_head palettisé) et côté imports Python (daemon persistant :
  ~3,2 s d'imports dans chaque wall froid).

## 5. Incident d'infrastructure (important pour toute reprise)

### 5.1 Fuite disque : 89 Go de temporaires de compilation

Chaque compilation ANE/MPSGraph laisse un répertoire
`$TMPDIR/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*` (~1,5 Go), **jamais
supprimé par le runtime**, y compris après plantage. Constat : **3345 répertoires, 89 Go**.
Nettoyés avec `scripts/clean_ane_temps.sh` (ne supprime que les PID morts) →
**99 GiB libres** retrouvés sur le volume de données (78 % utilisé au lieu de 97 %).

**Règle à appliquer** : relancer `bash scripts/clean_ane_temps.sh` entre les campagnes.
Une automatisation dans `ane_batch_validate.py` reste à faire et à valider.

### 5.2 Dégradation des chargements ANE en cours de session

À partir de ~14:10, `AIModel.load_function` a commencé à échouer avec
`RuntimeError: The operation couldn’t be completed. (Foundation._GenericObjCError error 0.)`,
d'abord sur les encodeurs puis sur des chunks qui fonctionnaient une heure plus tôt.
Constats avec `scripts/ane_load_probe.py` (charge un asset + une fonction, sans calcul) :
- lm_head et `pal4/chunk0` chargeaient encore, `encoder1600`/`encoder3000` échouaient ;
- `fp16/chunk0` a rechargé en **61 s** au lieu de 0,02 s → recompilation, cache invalidé ;
- après nettoyage disque, `encoder1600` a **recompilé puis chargé correctement**
  (106 s puis 0,04 s), mais les échecs sont ensuite revenus sur `pal4/chunk0`,
  `encoder3000` et les deux chunks q64 ;
- RAM système sans pression (87 % libre selon `memory_pressure`), aucun processus
  python résiduel, pas de message exploitable dans `log show`.

Première interprétation (driver ANE saturé, reboot nécessaire) : **infirmée par la suite**,
voir §5.3. Le redémarrage a bien été fait, mais les échecs ont persisté à l'identique.

Conséquence sur les mesures : les répétitions des clips encodeur 3000 (`en_clean_14`,
`fr_13`) et tous les `pal4-q64` de `ane-rep3` ont échoué → **n = 1** pour ces deux clips
dans `repetitions.md`. Les chiffres q64 restent donc à confirmer sur ces deux clips.

### 5.3 Cause racine confirmée après redémarrage : entrées de cache corrompues

Après reboot, `lm_head` chargeait mais `pal4/chunk0` échouait encore avec la même erreur.
Les assets eux-mêmes sont **intègres** (SHA256 de `main.mlirb` revérifiés conformes aux
valeurs consignées dans `docs/PALETTIZATION-2026-12-24.md`). En mettant l'entrée de cache
de `pal4/chunk0` en quarantaine, le chargement a **recompilé (101 s) puis réussi (0,03 s)**.

`scripts/ane_prewarm.sh` automatise ce remède : sonde chaque asset, et en cas d'échec
déplace l'entrée de cache dans `/tmp/ane-cache-quarantine/` puis re-sonde (recompilation).
Résultat du pré-chauffage complet :

| Asset | État initial | Action | Résultat |
|---|---|---|---|
| lm_head | OK | aucune | chargement 1,4 s |
| pal4/chunk0 | **cache corrompu** | quarantaine + recompilation 101 s | OK 0,03 s |
| pal4/chunk1 | **cache corrompu** | quarantaine + recompilation 66 s | OK 0,02 s |
| encoder1600 | OK (recompilé avant reboot) | aucune | OK 0,50 s |
| encoder3000 | **cache corrompu** | quarantaine + recompilation 226 s | OK 0,03 s |

**Diagnostic retenu** : la pression disque (§5.1) a corrompu des entrées de
`~/Library/Caches/coreai-cache`, et ces entrées corrompues **survivent au reboot**. Le
symptôme est une `RuntimeError` ObjC générique dans `load_function`, sans message exploitable
dans `log show`. Ce n'est ni un plafond de résidence ni une saturation du driver.

**Conséquences pratiques** :
- devant ce message d'erreur, ne pas rebooter : lancer `zsh scripts/ane_prewarm.sh` ;
- surveiller l'espace disque et nettoyer les temporaires MPSGraph **avant** qu'ils ne
  remplissent le volume, c'est la cause initiale ;
- les entrées en quarantaine sont des copies corrompues sans valeur : elles peuvent être
  supprimées, elles ne doivent pas être restaurées.

### 5.4 Sauvegardes persistantes faites avant le reboot

`/tmp` est effacé au boot sur macOS. Copies réalisées dans `~/.local/share/` :
- `~/.local/share/coreai-models` — venv + sources coreai-models (1,1 Go), venv testé OK ;
- `~/.local/share/voxtral-validation` — manifeste, WAV, références HF, toutes les sorties
  ANE (`ane/`, `ane-rep1..3/`, `ane-greedy/`, `segments/`) ;
- `~/.local/share/ane-cache-quarantine` — anciennes entrées de cache mises de côté
  (**supprimée depuis** : copies corrompues sans valeur, voir « Nettoyage effectué »).

## 6. Reprise après redémarrage

```bash
cd ~/Developer/wittgensteinien/neural-voxtral
zsh scripts/post_reboot_setup.sh     # liens /tmp, venv, nettoyage temps, sondes ANE
zsh scripts/ane_prewarm.sh           # indispensable si une sonde échoue : cache corrompu (§5.3)
```

Puis, **toujours séquentiellement** (jamais deux benchmarks ANE en parallèle) et en
nettoyant les temporaires entre les campagnes :

```bash
export PATH=/tmp/coreai-models/.venv/bin:$PATH USE_OS_COREAI=1 PYTHONUNBUFFERED=1

# a) test décisif greedy sur fr_13 + smoke test du bench de contexte
zsh scripts/run_validation_stage3.sh

# b) bench de scaling du contexte 64…512 (après validation du smoke test)
/tmp/coreai-models/.venv/bin/python scripts/context_bench.py --output-dir /tmp/ctxbench

# c) longs segmentés (13 segments déjà préparés dans segments/manifest.json)
python3 scripts/long_chunk_validate.py --configs pal4 --skip-existing

# d) régénérer les rapports
python3 scripts/compute_validation_metrics.py \
  --manifest /tmp/voxtral-validation/manifest.json \
  --hf-dir /tmp/voxtral-validation/hf-mps \
  --ane-dir /tmp/voxtral-validation/ane \
  --output-dir benchmarks/validation
python3 scripts/summarize_repetitions.py \
  --root /tmp/voxtral-validation --output benchmarks/validation/repetitions.md
```

### Nettoyage effectué (après les mesures, avec accord)

| Élément | Taille | Motif |
|---|---|---|
| `assets/clipstral` | 4,7 Go | projet abandonné |
| quarantaine `~/.local/share/ane-cache-quarantine` | 7,0 Go | copies d'entrées de cache **corrompues**, sans valeur (§5.3) |
| `assets/ane/chunk0..3` (fp16) | 7,2 Go | comparaisons fp16 terminées ; **ré-export nécessaire** pour en refaire |
| `assets/ane/pal4-q64` | 2,2 Go | q64 abandonné (§4) ; ré-export nécessaire pour le réutiliser |
| `assets/ane/group8` | 2,2 Go | contrôle hors domaine terminé et non retenu (§7) ; résultats conservés dans `benchmarks/validation/generalization-40/` |

**Le cache ANE sain (19 Go) a été conservé**, contrairement à l'approbation initiale de le
vider : il rend les chargements de 0,3–2 s au lieu de recompilations de 60–226 s.
Le témoin `assets/ane/fp16/` (7,2 Go), ré-exporté pour les contrôles hors domaine, a ensuite
été **conservé** pour servir de repli au détecteur de dégénérescence. Après suppression de
`group8`, `assets/ane` contient `pal4/`, `fp16/`, `encoder1600/`, `encoder3000/`, `lmhead/` et
les ground truths. Volume de données : 104 GiB libres (77 % utilisé). Les sondes de chargement
de `pal4/chunk0` et `fp16/chunk0` passent après cette suppression.

Vérification après suppression : `ane_batch_validate.py` ignore désormais les configs dont
les assets sont absents (message « configs ignorées… à ré-exporter »), et un run pal4 sur
`en_clean_03` redonne **54/54 IDs et un texte identiques** à la référence. Les scripts
`post_reboot_setup.sh` et `ane_prewarm.sh` ont été mis en cohérence (la quarantaine vit
désormais dans `~/.local/share`, plus dans `/tmp`).

## 7. Test de généralisation hors domaine (FLEURS, après tous les réglages)

6 clips jamais vus (`google/fleurs`, 3 FR + 3 EN, 5,8–10,6 s), préparés **après** les
exports, transcrits par la chaîne pal4 finale et par HF sur les mêmes WAV. Rapport
complet : `benchmarks/validation/generalization/README.md` et `metrics.md`.

| Clip | WER vérité HF | WER vérité ANE | ANE vs HF | RTF wall |
|---|---|---|---|---|
| gen_fr_01 | 0,0 % | **0,0 %** | **0,0 %** | 1,20 |
| gen_fr_02 | 19,2 % | **11,5 %** | 8,0 % | 1,06 |
| gen_fr_03 | 30,8 % | 50,0 % | 50,0 % | 0,88 |
| gen_en_01 | 5,3 % | **5,3 %** | **0,0 %** | 0,84 |
| gen_en_02 | 4,8 % | 14,3 % | 14,3 % | 1,00 |
| gen_en_03 | 13,3 % | 33,3 % | 38,5 % | 1,39 |
| moyenne | 12,2 % | 19,1 % | 18,5 % | 1,06 |

- **La vitesse tient** : 35,8–46,9 tok/s, RTF wall moyen 1,06, comme in-domain.
- **La fidélité n'est plus garantie** : 2 clips identiques à HF, 1 **meilleur** que HF
  (`gen_fr_02`), 3 moins bons. Pas une dégradation uniforme.
- **Le domaine est plus dur pour tout le monde** : HF passe de 2,4 % à 12,2 % de WER moyen.
  Sur les passages hesitants, de petites différences numériques font basculer le décodage
  et l'écart se propage (premier désaccord à 2–25 % de la séquence).
- **Attribution désormais résolue** : voir `benchmarks/validation/generalization/attribution.md`
  et `benchmarks/validation/generalization-40/README.md` (batch de 40 clips + témoins fp16 et
  group8 + contrôles greedy).

- `gen_fr_03` (rugissement de tigre) : les deux systèmes hallucinent, différemment ;
  à exclure de toute conclusion de qualité.

### Suite : batch de 40 clips et contrôles — conclusions définitives

Quatre tests demandés puis exécutés (scripts `run_attribution.sh`, `run_gain_control.sh`,
`run_controls_40.sh`, `run_greedy_controls.sh`) :

1. **Encodeur isolé** : signature ANE/HF systématique (norme ×1,2, cos 0,996, relL2 0,22) mais
   **identique in-domain et hors domaine** ; injection de features HF sans effet sur les textes ;
   correction de gain sans effet (ou boucle de tokens d'attente). Encodeur hors de cause.
2. **Logits teacher-forced** : fidélité du décodeur **inchangée hors domaine** (cos moy 0,9998,
   argmax 97,5–99,4 % contre 99,1 % in-domain). Les désaccords sont des swaps de quasi-égalités.
3. **Batch de 40 clips FLEURS** : **pal4 = 13,8 % de WER moyen contre 13,7 % pour HF**
   (médianes 7,9 % / 9,7 %), 53 % de textes identiques à HF. Les vides absolus sont **1 pour
   pal4** (`gen_en_04`) et **2 pour HF** (`gen_en_04`, `gen_en_08`) ; pal4 n'a **aucun vide
   alors que HF produit du texte**. L'alerte des 6 premiers clips était du bruit
   d'échantillonnage. Rapport : `benchmarks/validation/generalization-40/README.md`.
4. **Témoins fp16 et group8** : fp16 plus fidèle sur clips durs (4,8 % contre 14,3 % sur
   `gen_en_02`) mais **diverge aussi de HF** hors domaine, et coûte ×14 en vitesse. group8 =
   qualité moyenne équivalente hors cas dégénérés, avec **2 vides alors que HF produit du
   texte, contre 0 pour pal4** (3 vides absolus contre 1, en comptant le vide commun
   `gen_en_04`) → **ne pas migrer**. **Greedy = spéculatif sur les 10 comparaisons**, vides
   inclus : la boucle spéculative est hors de cause et `spec32 → greedy` est un no-op.

**Recommandation pratique n°1** : ajouter un détecteur avec gate parole/VAD et confiance,
puis un repli **résident sur pal4** (décalage déterministe de 120 ms, ensuite sampling
T=0,2/0,4), plutôt que changer de quantification ou rejouer greedy. fp16 reste seulement un
secours explicite de dernier recours.

## 8. Pistes restantes, par ordre de valeur

1. **Détecteur de dégénérescence** avec gate VAD/confiance et repli résident pal4
   (décalage 120 ms puis sampling T=0,2/0,4), sans repli `spec32 → greedy` ; puis réduire la
   divergence `fr_13` côté quantification (précision mixte ou `group8`) : son origine est
   maintenant établie (§3), ce n'est plus un mystère de decoding.
2. ~~Valider les longs `en_long_35` / `en_long_58` en segmentation~~ **fait** :
   `en_long_35` segmenté identique à HF (écart 0,00 %), `en_long_58` à 0,68 point.
   Reste à améliorer : la **fusion** sur textes répétitifs (`fr_long_24`, coutures non
   fiables) — piste : découpe aux silences plutôt qu'à durée fixe, ou alignement sur
   les timestamps de tokens au lieu du recouvrement de mots.
3. ~~Scaling du contexte jusqu'à 512~~ **fait** : préfill linéaire ~5 ms/token,
   décode plateau à ~17 tok/s, aucun échec de résidence (§2).
4. Daemon persistant : ~3,2 s d'imports Python dans chaque wall froid, soit souvent
   plus que la transcription elle-même sur clips courts.
5. Plus tard seulement : lm_head palettisé/dédupliqué, fenêtres spéculatives q64 côté
   decode (nécessite un lm_head compatible et une réécriture de la boucle), group8 ou
   précision mixte pour la zone instable de `fr_13`.
