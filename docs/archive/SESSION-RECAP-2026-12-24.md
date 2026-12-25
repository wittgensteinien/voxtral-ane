# Récap session — Voxtral sur ANE (23–24 déc. 2026)

> **Mise à jour du 24 déc. — nouvelle meilleure config : palettisation 4-bit 2×13L.**
> **37,5–37,9 tok/s en spéculatif, total script 4,3–4,5 s** sur l’extrait de 4,65 s, switches
> inter-chunks supprimés dans le bench. Voir **`docs/PALETTIZATION-2026-12-24.md`** pour la
> recette, les mesures et les limites. Le reste de ce document décrit principalement l’état
> fp16 précédent ; l’affirmation « fp16 obligatoire » de la section 10 est corrigée par ce
> nouveau résultat.

Document de consolidation : tout ce qui a été fait, mesuré, découvert et décidé sur le projet
« Voxtral Mini 4B Realtime sur le Neural Engine du MacBook Pro M1 Pro ».

---

## 1. Objectif

Faire tourner **Voxtral Mini 4B Realtime** (`mistralai/Voxtral-Mini-4B-Realtime-2602`,
4,43 G params, bf16, 8,86 Go) **100 % sur le Neural Engine** (encodeur audio + décodeur +
lm_head), pas sur le GPU. Chemin technique : runtime Python `coreai` + bundles `.aimodel`
(recttes iOS d'Apple `coreai-models`), `USE_OS_COREAI=1`.

## 2. État final fonctionnel

**Le pipeline tourne et transcrit correctement, avec une sortie identique à la référence HF.**

```
=== TRANSCRIPTION (ANE) ===        === RÉFÉRENCE HF (CPU) ===
 Bonjour, ceci est un test de       Bonjour, ceci est un test de
 transcription audio sur le         transcription audio sur le
 neural angine.                     neural angine.
```

- Validation teacher-forced de la chaîne ANE vs vrais logits HF : **argmax 108/108 positions,
  cosinus min 0,9999** (`scripts/ane_teacher_logits.py` vs `/tmp/hf_teacher_logits.npy`).
- Encodeur ANE seul vs HF : cos 0,996 (`scripts/compare_encoder.py`).
- **Meilleure config mesurée : 4 chunks 7L + lm_head ANE + décodage spéculatif (draft 32) →
  1,15 tok/s, 100 s de bout en bout** (contre 0,48 tok/s / 278 s au départ) — **×2,8**.
- Commande : voir `scripts/build_assets.sh` (section Pipeline) ; assets durables dans
  `assets/ane/` (copiés hors de /tmp, hashes vérifiés).

## 3. Architecture du pipeline (`scripts/transcribe_ane.py`)

```
WAV 16 kHz
  │
  ├─ AutoProcessor HF (mistral-common) : prompt [1, 32×38] (39 tokens) + log-mel 864 frames
  │   (255 frames silence gauche + 466 réelles + 143 droite, padding -0.625)
  │
  ├─ Encodeur ANE (asset encoder1600, mel paddé à 1600 frames) : 0,6–1,1 s
  │     → audio_embeds [1, 200, 3072]  (1 token = 8 frames mel)
  │
  ├─ Décodeur ANE : 4 chunks chaînés (7+7+6+6 couches sur 26) + lm_head séparé
  │     prefill : batches de 8 (→ pourrait passer en qlen=64, 1 passe au lieu de 5)
  │     decode  : re-traitement du batch de 8 contenant pos-1, logits lus à pos-1
  │     à chaque position t : audio_embeds[t] ADDITIONNÉ à l'embedding du token
  │     (mécanique HF : inputs_embeds += audio_embeds, aligné 1:1 sur toute la séquence)
  │
  └─ lm_head (asset séparé, table fp16 bakée 768 Mo, ou torch CPU/GPU via --lm-device)
```

Faits de cadrage etablis : `num_delay_tokens=6` (défaut config, OK en dur) ; borne de
génération = ceil(864/8) = 108 positions ; HF s'arrête à l'épuisement audio (69 tokens
générés, pas d'EOS) ; t_cond = time_embedding(6) sinusoïdal → ada_scale précalculé par couche.

## 4. Bug root cause trouvé et corrigé (le plus important)

`scripts/export_voxtral_decoder.py`, classe `VoxtralBlock.forward` : le residual ré-injecté
était le hidden **normé** au lieu du hidden brut.

```python
# AVANT (faux)                          # APRÈS (conforme HF, corrigé)
h = post_attention_layernorm(x + r)     h = x + r
h = h * ada_scale                       r = mlp(post_attention_layernorm(h) * ada_scale)
return h + mlp(h)                       return h + r
```

- Symptôme avant fix : génération coincée sur le token 32 (STREAMING_PAD) pour toujours ;
  logits « délavés » (marge top1/top2 ~3 au lieu de ~10 chez HF).
- **Pourquoi invisible avant** : `scripts/chain_validate.py` comparait la chaîne ANE à
  *notre propre classe eager* (auto-cohérente, aveugle aux déviations systématiques).
  Leçon : toujours valider contre le vrai HF (`hf_teacher_logits.py` + `ane_teacher_logits.py`).
- Validation du fix en eager (`scripts/eager_teacher.py`) : cos mean 0,9998, 100 % argmax
  sur les lignes non dégénérées (les « lignes nulles » sont un artefact torch CPU fp16,
  absent sur ANE — ignorer).
- Chunks ré-exportés avec le fix → `/tmp/voxtral-exports-v2/chunk{0..3}` (copiés dans
  `assets/ane/chunk{0..3}`). Flag `--disable-embedding-quantization` ajouté (non testé) pour
  une future fusion du lm_head sans dequant par appel.

## 5. Mesures perf (scripts/bench_*.py) — le cœur du problème

| Mesure | Valeur |
|---|---|
| Appel résident extend_512_8 (7 couches) | **~32 ms, quasi plat en qlen** (q=64 ≈ 35 ms) |
| lm_head résident (q=8) / gather | ~18 ms / ~0,5 ms |
| **Switch inter-assets** | **~480–650 ms FIXE** (0,8 Go → 579 ms ; 1,7 Go → 650 ms) |
| Switch intra-asset (fonctions d'un même asset) | **gratuit** (32 ms en alternance) |
| Capacité de résidence multi-programmes | ≈ **3,3 Go** (2,5 Go OK ; 3,2 Go OK après warmup ; 3,4 Go thrash) |
| Limite dure (crash ANE err 47, underlying 0x15) | program >~3,2 Go en combinaison instable ; 26 couches seul (6,5 Go) crash toujours ; 2×13L + lm (7,2 Go) crash |
| Disque pendant les switches | 5 Mo/s → **pas disque** ; pas la pression RAM (retesté à 7,7 Go libres) ; **global entre process** (test multi-process : 610 ms/appel même avec 1 programme par process) |
| Bande passante résidente | ~53 Go/s (loin des 204 Go/s du M1 Pro — pas le goulot) |

**Conclusion : le goulot est la taxe de switch (~0,5 s) × le nombre de switches par token,
et le compute est quasi gratuit (coût plat en qlen).** Toute optimisation doit réduire le
nombre de passes ou de switches, pas le compute.

## 6. Configs testées (decode 69 tokens, audio test 4,65 s)

| Config | Résultat | Statut |
|---|---|---|
| 4×7L + lm ANE (baseline) | 0,47–0,48 tok/s (142–146 s) | stable ✓ |
| 4×7L + lm GPU (MPS) | 0,50 tok/s | stable mais gain net ~nul (table MPS 805 Mo ralentit la chaîne) ; **parfois crash** (roulette mémoire) |
| 4×7L + lm CPU fp32 | crash dtype (corrigé), non re-testé seul | — |
| 3×(9,9,8) + lm CPU | 0,51 tok/s | stable ✓ mais pas plus rapide (switch ∝ taille programme) |
| 3×(9,9,8) + lm ANE + spec | 1,17 tok/s (58,8 s) | stable ✓ ≈ 4×7L+spec |
| 2×13L + lm ANE | **crash** en decode (err 47/0x15) | ✗ instable |
| 2×13L + lm GPU | **crash** en prefill | ✗ instable |
| 26L en 1 chunk | compile+charge OK (388 s) puis **crash inférence** | ✗ |
| 13L seul | OK (~57–62 ms résident) | ✓ |
| Multi-process (1 chunk/process) | 610 ms/appel | ✗ résidence **globale**, pas par process |
| **4×7L + lm ANE + spec draft 32** | **1,15 tok/s (60,2 s)** | **stable ✓ MEILLEURE** |
| 4×7L + lm CPU + spec | 1,09 tok/s (63,4 s) ; total 94 s | stable ✓ (table fp32 1,6 Go ralentit la chaîne) |
| 4×7L + lm GPU + spec | **crash** en prefill | ✗ roulette mémoire |

## 7. Décodage spéculatif (implémenté, `--spec-draft 32`)

- Principe : le coût d'une passe est **plat en qlen** → on draft les positions
  [pos, batch_start+8) avec le token 32, on vérifie avec les logits de la passe, on accepte
  le préfixe correct + correction + bonus (dernière ligne). Rollback sûr : les KV des drafts
  faux sont écrasés par la passe suivante (le batch suivant re-couvre toujours ces positions).
- Résultat mesuré : **31 passes pour 69 tokens = 2,23 tokens/passe** (p(32) ≈ 0,62 sur
  l'audio test) → decode 142 s → **60 s**.
- Sortie **identique** au greedy non spéculatif (64/69 tokens identiques, texte 16/16
  identique — les écarts sont des tokens d'attente 32/33 sans effet).
- Jamais plus lent que le baseline (une passe accepte toujours ≥1 token).
- Pistes d'amélioration : drafter plus malin (p(32)≈0,62 plafonne à ~2,6 tok/passe),
  passes en qlen=16/64 (rungs existants ; nécessite lm_head ré-exporté en --query-len 16/64
  car l'asset lm est statique q=8), prefill en qlen=64 (1 passe au lieu de 5, ~8 s gagnés,
  nécessite de partager les states KV entre rungs — à tester).

## 8. Options ajoutées à `transcribe_ane.py`

- `--lm-device {ane,gpu,cpu}` : lm_head torch hors ANE (table chargée depuis les poids HF ;
  fp16 sur GPU, fp32 sur CPU). GPU : instable (roulette mémoire ANE). CPU : stable mais la
  table fp32 1,6 Go ralentit la chaîne.
- `--spec-draft <token>` : décodage spéculatif (défaut -1 = désactivé, comportement inchangé).
- `--lm-head` n'est plus requis si `--lm-device != ane`.

## 9. Disque — fuites et corruption (critique)

- **Fuite MPSGraph** : chaque compilation ANE laisse ~1,5 Go dans
  `/var/folders/.../T/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*`, **jamais
  nettoyés** (jusqu'à 45 Go constatés). Cleanup : `scripts/clean_ane_temps.sh` (ne supprime
  que les PID morts ; `--all` si aucun process ANE ne tourne).
- **Cache corrompu après « disk full »** : erreur `Foundation._GenericObjCError error 0` au
  `load_function`. Identifier l'entrée par **SHA256 du `main.mlirb`** (nom du répertoire dans
  `~/Library/Caches/coreai-cache/26B131/python/<sha256>/`) et ne supprimer que celle-là.
  Le service `ANECompilerService` peut aussi être dans un mauvais état.
- Compiles grosses : 26L ≈ 388 s et ~20 Go de temporaires. Prévoir l'espace avant.
- `/tmp` est volatil au reboot → assets de travail copiés dans `assets/ane/` (9,8 Go).

## 10. Réponses aux questions posées en session

- **« Le modèle fait pas 6 Go, pourquoi autant ? »** : 4,43 G **params** × 2 octets (bf16,
  vérifié sur les 711 tenseurs) = 8,86 Go = taille exacte du safetensors. Le décodeur seul =
  3,03 G params = 6,1 Go. Nos bundles initiaux étaient en fp16 parce que l’export custom
  ne branchait aucune compression. **Correction du 24 déc.** : la palettisation 4-bit via
  `lut_to_dense` fonctionne sans matmul entier fusionné et réduit fortement le footprint ;
  voir `docs/PALETTIZATION-2026-12-24.md`. Les tables d’embedding restent dupliquées par
  chunk dans la config 2×13L testée.
- **Modèle Mistral plus petit ?** Non en audio open-weight : Voxtral-Mini-3B-2507 fait
  4,68 G params (~9,4 Go bf16, *plus gros* que le nôtre, architecture non-realtime) ;
  Voxtral 3.1 (21 déc. 2026) est **API-only** ; Ministral-3-3B est texte/vision (~6 Go bf16,
  checkpoint FP8 ~4,7 Go mais déquantifiable seulement hors de notre path).
- **Quel MacBook Pro ?** Pour le gain palettisé mesuré le 24 déc., **le M1 Pro suffit** :
  les indices 4-bit restent packés et les switches inter-chunks disparaissent dans le bench.
  Il n’est pas nécessaire d’avoir un Mac M3/M4 pour reproduire ce résultat. Les performances
  d’autres Mac restent à mesurer si l’on veut les comparer.
- **Parakeet sur ANE déjà fait ?** Oui, par plusieurs projets : FluidAudio (FluidInference,
  artifacts Core ML publiés : `FluidInference/parakeet-tdt-0.6b-v3-coreml` sur HF),
  parakeet-coreml (Node.js), Parakey et MacParakeet (apps Swift). Inutile de porter nous-mêmes.
- **Démo embeddings ?** `mistralai/Mistral-Multimodal-Embed-1B` (« Clipstral », Apache 2.0) :
  1,24 G params → **~2,5 Go bf16, tient dans le cap de résidence 3,3 Go → zéro switch**.
  Double encodeur image/vidéo/texte multilingue dans un espace 1024-d. Idée de démo :
  recherche sémantique locale dans sa photothèque (« photos de plage au coucher de soleil »),
  100 % on-device ANE. À porter (architecture ViT + tour texte, custom_code transformers) ou
  à tester d'abord via MLX/Core ML officiel.

## 11. Inventaire

**Scripts (repo `scripts/`)** : `transcribe_ane.py` (pipeline, options lm-device/spec-draft),
`export_voxtral_decoder.py` (fix residual + flag disable-embedding-quantization),
`export_voxtral_encoder.py`, `export_voxtral_lmhead.py`, `build_assets.sh` (commandes exactes),
`clean_ane_temps.sh` (cleanup fuites), `hf_reference.py`, `hf_teacher_logits.py`,
`ane_teacher_logits.py`, `eager_teacher.py`, `compare_encoder.py`, `chain_validate.py`
(attention : référence = propre classe), `bench_decode.py`, `bench_diff.py`, `bench_switch.py`,
`bench_switch2.py`, `bench_table_13L.py`, `test_multiproc.py`, `inspect_chunks.py`,
`inspect_aimodel.py`, etc.

**Assets** : `assets/ane/` (durable) : chunk0–3 (7L fixés), encoder1600, lmhead, ground truth
HF (audio_embeds_hf.npy, hf_generated_ids.json, hf_teacher_logits.npy, proc_mel.npy, test_fr.wav).
`/tmp` (volatil) : voxtral-exports-v2, voxtral-3x (9/9/8), voxtral-test-13L, voxtral-13L
(chunk13b), voxtral-exports-26L (crash inférence).

**Docs** : `docs/PERF-FINDINGS.md` (mesures détaillées), `docs/SESSION-RECAP-2026-12-24.md`
(ce fichier), `scripts/build_assets.sh`.

## 12. Pistes restantes (par ordre de valeur estimée)

1. **Prefill en qlen=64** (1 passe au lieu de 5, ~8 s) — partager les states KV entre rungs.
2. **Passes spéculatives en qlen=16/64** (~+10–15 %) — ré-exporter lmhead en --query-len 16.
3. **Drafter plus malin** que toujours-32 (plafond ~2,6 tok/passe avec p=0,62).
4. **Asset multi-fonctions** (plusieurs extends dans un même .aimodel) : switches intra-asset
   gratuits confirmés pour poids partagés ; à tester avec poids indépendants (surgery du
   contrat d'export dans `coreai_models/export/ios.py`).
5. **Démo Clipstral (embeddings 1,24B)** : tient dans le cap de résidence → démo ANE rapide
   et sympa (recherche photo sémantique locale).
6. **Parakeet** : déjà porté par la communauté (FluidAudio etc.) — utiliser l'existant.
7. Chemin GPU/MLX pour comparer (le GPU du M1 Pro gère le 4B sans taxe de switch).
