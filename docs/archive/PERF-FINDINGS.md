# Perf decode ANE — findings (2026-12-23)

> **Mise à jour du 24 déc. : la palettisation 4-bit change ces conclusions.** La config
> 2×13L palettisée atteint **37,5–37,9 tok/s** en spéculatif et supprime les switches dans le
> bench. Voir **`docs/PALETTIZATION-2026-12-24.md`**. Les mesures ci-dessous restent
> valables pour les assets fp16 initiaux, pas pour la nouvelle config.

Pipeline 100 % ANE **fonctionnel et validé contre HF** (transcription identique, teacher-forced
argmax 108/108, cos min 0,9999). Vitesse actuelle : **0,48 tok/s** (2,07 s/token).
Commande pipeline : voir `scripts/build_assets.sh` (section « Pipeline »).

## Mesures (scripts/bench_*.py)

| Mesure | Valeur |
|---|---|
| extend_512_8 résident (7 couches) | ~32 ms, **quasi plat en qlen** (q=64 ≈ 35 ms) |
| lm_head résident (q=8) | ~18 ms |
| gather résident | ~0,5 ms |
| **Switch inter-assets** | **~600 ms FIXE** (0,8 Go → 579 ms ; 1,7 Go → 650 ms) |
| Switch intra-asset (gather↔extend) | gratuit |
| Capacité de résidence multi-programmes | ≈ 3,2–3,4 Go (2,5 Go OK ; 3,2 Go OK après warmup ; 3,4 Go thrash) |

- Le coût résident = streaming des poids (~53 Go/s) ; le compute est quasi gratuit
  (d'où le plateau en qlen : q=64 coûtes presque aussi cher que q=8).
- Le switch n'est **pas** proportionnel aux octets ni lié à la pression RAM
  (retesté avec 7,7 Go libres : identique). Pas de knob mémoire dans l'API runtime
  (`SpecializationOptions` = compute units seulement).
- Working set du pipeline : 4 chunks (6,4 Go) + lm_head (0,8 Go) ≈ 7,2 Go ≫ cap 3,3 Go
  → thrash systématique → ~4 switches × 600 ms ≈ 2,1 s/token. **C'est toute la lenteur.**
- `extend` exige l'input `embedding_table` (402 Mo, inutilisé par le graphe en
  `--split-lm-head`). Réutiliser le **même** objet NDArray : des wrappers frais autour de
  la table → SEGFAULT du runtime (exit 139).

## Limite de couches ANE (important)

| Config | Compile | Inférence |
|---|---|---|
| 7 couches (chunk) | OK | OK (~32 ms) |
| **13 couches** | OK | **OK** (~60 ms résident) |
| 26 couches (1 chunk) | OK (388 s) | **ÉCHOUE** : ANE err 47, underlying 0x15 (request aborted) |

La « limite 8 couches » du commentaire dans `export_voxtral_decoder.py` est en fait entre
13 et 26 couches. Pistes : binary search (18–20L), 2×13L + lm_head ≈ 2 switches/token
(~1,3–1,4 s/token, 1,5×), fusion lm_head dans le dernier chunk (flag
`--disable-embedding-quantization` ajouté dans `export_voxtral_decoder.py`, **non testé** —
évite le dequant 805 Mo par appel en passant une table fp16), quantization int8/int4 des
poids pour passer sous la cap 3,3 Go (int4 → ~2 Go → switches gratuits → ~6–7 tok/s ;
le stack a du sub-byte natif : `primitives/ios/quantization.py`, nbits 2/4/8, câblé Gemma-QAT).

## Disque — fuite MPSGraph (critique)

Chaque compilation ANE laisse **~1,5 Go** de temporaires dans
`/var/folders/.../T/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*`, **jamais
nettoyés**, même après les runs terminés ou plantés. Cleanup :

```bash
T=/var/folders/2z/kp6hg4d95vl5z8m3nvd0bf9h0000gn/T/com.apple.MetalPerformanceShadersGraph
for d in $T/mpsgraph-*; do
  pid=$(basename "$d" | sed 's/mpsgraph-\([0-9]*\)-.*/\1/')
  kill -0 "$pid" 2>/dev/null || rm -rf "$d"
done
```

- `~/Library/Caches/coreai-cache` : cache légitime (plusieurs Go par asset), supprimable
  (recompilation au chargement suivant, ~2–6 min/asset ; 26L ≈ 388 s et ~20 Go de temporaires).
- Après un « disk full », des entrées de cache peuvent être **corrompues** (erreur
  `Foundation._GenericObjCError error 0` au `load_function`). Identifier l'entrée par
  **SHA256 du `main.mlirb`** (le nom du répertoire dans
  `~/Library/Caches/coreai-cache/26B131/python/<sha256>/`) et ne supprimer que celle-là.
- Les bundles `.aimodel` dans `/tmp` sont **volatils au reboot** → copie de travail dans
  `assets/ane/` (ce repo). Régénération : `scripts/build_assets.sh`.

## Validation (ne pas régresser)

- `scripts/hf_reference.py` : référence HF complète (fix dtype : caster les inputs au dtype
  du modèle). Sorties : `/tmp/audio_embeds_hf.npy`, `/tmp/hf_generated_ids.json`.
- `scripts/hf_teacher_logits.py` : logits HF teacher-forced → `/tmp/hf_teacher_logits.npy`.
- `scripts/ane_teacher_logits.py --chunks-dir <dir>` : logits de la chaîne ANE + comparaison
  automatique vs HF. Attendu : argmax 108/108, cos min ≈ 0,9999.
- `scripts/eager_teacher.py` : valide la classe d'export eager vs HF (cos 0,9998).
  Les « lignes tout à zéro » sont un artefact torch CPU fp16, absent sur ANE — ignorer.
- `scripts/compare_encoder.py` : encodeur ANE vs HF (cos 0,996).
- `scripts/chain_validate.py` : compare la chaîne ANE à **notre propre classe eager** —
  insuffisant seul (c'est comme ça que le bug du residual est passé inaperçu).

## Bug root cause (corrigé le 2026-12-23, ne pas régresser)

`VoxtralBlock.forward` dans `scripts/export_voxtral_decoder.py` : le residual ré-injecté
doit être le hidden **non normé** :

```python
h = x + r
r = self.mlp(self.post_attention_layernorm(h) * self.ada_scale)
return h + r
```

Symptôme avant fix : génération coincée sur le token 32 (STREAMING_PAD), logits « délavés »
(marge top1/top2 ~3 au lieu de ~10 chez HF).
