# Détecteur de dégénérescence et repli résident — 2026-12-25

## Périmètre

Chantier Python uniquement, sans nouvel export ANE. La configuration testée reste
**pal4 group32, 2 chunks de 13 couches + lm_head ANE**, avec `--spec-draft 32` et
`--prefill-qlen 8`. Les assets `group8` restent supprimés ; leurs sorties archivées
servent uniquement à tester le détecteur.

Fichiers ajoutés ou modifiés :

- `scripts/degeneracy.py` : VAD relatif, ratio de tokens d'attente, compression zlib et
  répétition de n-grammes ;
- `scripts/ane_pipeline.py` : session réutilisable, états KV et wrappers neufs par essai,
  greedy/spéculatif/sampling, détecteur et replis ;
- `scripts/transcribe_ane.py` : wrapper CLI conservant les anciennes options ;
- `scripts/ane_batch_validate.py` : options de fallback explicites pour les campagnes ;
- `scripts/ane_defaults.py` : constantes partagées CLI/API/worker ;
- `scripts/test_degeneracy.py` et `scripts/test_ane_pipeline.py` : tests sans ANE.

Le CLI garde **`--fallback none` par défaut** pour ne pas changer les anciens benchmarks.
Le repli est activé avec `--fallback auto`, `shift` ou `sample`. Si la VAD conclut à
l'absence de parole, le mode actif supprime seulement un texte non vide **suspect**
(répétition ou confiance insuffisante) ; un texte propre et confiant est préservé pour
éviter qu'un faux négatif du VAD efface une transcription valide.
`--no-suppress-non-speech` désactive cette protection.

## Règles implémentées

1. VAD sur trames de 30 ms / hop 10 ms. Le bruit est le 20e percentile des dBFS ;
   la marge est `clamp(0,35 × (pic - bruit), 3…18 dB)`. Le plancher absolu est
   configurable (`-80 dBFS` par défaut, `None` le désactive côté API) ; il faut au
   moins 120 ms continus et 2 % de trames actives.
2. Alerte si le texte est vide, si la fraction de tokens 32/33 est > 90 %, ou si une
   répétition est détectée (4-gramme répété trois fois par blocs, ou ratio zlib >= 2,4
   sur au moins 80 caractères). Le token spécial vide/padding `0` ajoute toujours le
   motif `invalid_token`. Le BOS initial `1` est exclu seulement avec
   `strip_bos=True`, utilisé explicitement pour les archives HF, jamais implicitement
   pour les IDs ANE. Une génération vide a un ratio d'attente de 0.
3. Le repli ne part que si la VAD détecte de la parole. Une sortie initiale non vide et
   confiante n'est pas remplacée pour le seul motif `waiting_tokens`.
4. Ordre des essais : initial, préfixe déterministe de 120 ms, puis sampling sur les
   logits à T=0,2 et T=0,4. Il n'y a **pas** de repli `spec32 → greedy`.
5. Un candidat n'est accepté que s'il n'a aucune raison de dégénérescence et si sa
   confiance moyenne passe les gates provisoires **marge >= 2,0** et
   **logprob >= -2,0**. Sinon, la sortie initiale est conservée.
6. Les states KV, masques et wrappers NDArray sont recréés à chaque essai. Les
   AIModel, fonctions, processeur/tokenizer et la table d'embedding sont réutilisés.

## Tests purs

```text
scripts/test_degeneracy.py : 10/10 OK
scripts/test_ane_pipeline.py : 8/8 OK
```

Les tests couvrent le silence numérique, le bruit constant, un signal quiet modulé,
la limite d'un niveau constant, les planchers VAD optionnels, le BOS HF explicite,
les répétitions, le token invalide `0`, le gate non-parole, les erreurs de shift
**et de sampling**, le rejet d'un candidat peu confiant, la préservation d'un texte
propre lors d'un faux négatif VAD, la restauration du dtype fp16, les scopes de
timing et le profiling cumulé.

### Sorties archivées des 40 clips

| Sortie | n | Vides absolus | Déclenchements du détecteur | Répétitions |
|---|---:|---|---|---:|
| HF | 40 | 2 : `gen_en_04`, `gen_en_08` | 4 : `gen_en_04`, `gen_en_05`, `gen_en_08`, `gen_en_10` | 0 |
| pal4 | 40 | 1 : `gen_en_04` | 1 : `gen_en_04` | 0 |
| group8 archivé | 40 | 3 : `gen_en_03`, `gen_en_04`, `gen_en_14` | 3 : mêmes clips | 0 |

Les deux déclenchements HF supplémentaires (`gen_en_05`, `gen_en_10`) sont des textes
valides avec un ratio d'attente juste au-dessus de 90 %. Ils illustrent pourquoi le
gate de confiance de la sortie initiale est nécessaire. Sur les 40 sorties pal4, il
n'y a **aucun faux positif de répétition** et aucun déclenchement hors `gen_en_04`.

Correction des rapports historiques : HF a **deux** vides, pas un. pal4 a un vide
absolu (`gen_en_04`, également vide chez HF), mais aucun vide alors que HF produit du
texte. `gen_en_08` est vide chez HF et non vide chez pal4/group8.

## Calibration de la confiance

Mesures `mean_text_margin` / `mean_text_logprob` sur 12 sorties non dégénérées
(5 clips `ane-quiet`, 5 clips difficiles, `test_fr`, `gen_en_08`) :

| Mesure | minimum | médiane | maximum |
|---|---:|---:|---:|
| marge top1-top2 | 4,5589 | 8,9387 | 10,3544 |
| logprob moyenne | -0,2788 | -0,0470 | -0,0064 |
| ratio d'attente | 0,6714 | 0,7755 | 0,8759 |

Les récupérations `gen_en_04` mesurent :

- shift 120 ms : marge **4,8080**, logprob **-0,2642** ;
- sample T=0,2 : marge **4,7224**, logprob **-0,1867**.

Les gates 2,0 / -2,0 acceptent ces cas avec marge de sécurité, tout en rejetant les
candidats très incertains du test unitaire (0,1 / -20). Ce sont des **seuils
provisoires de sécurité**, pas une preuve de qualité : `gen_fr_03`, dont le texte est
semantiquement faux, reste très confiant (4,5589 / -0,2788). La confiance des logits
ne détecte donc pas les hallucinations sémantiques.

## Tests ANE réels

### Non-régression du wrapper

- `test_fr.wav`, après les corrections de revue : texte exact
  `Bonjour, ceci est un test de transcription audio sur le neural angine.`,
  69 tokens, 31 passes, **IDs et texte identiques** au run précédent. Les mesures
  cold/hot consolidées sur 3 CLI et 8 requêtes worker sont dans
  `WORKER-HOT-2026-12-25.md` (wall CLI médian 7,730 s, wall client chaud médian
  4,2771 s) ; elles ne sont pas confondues avec le temps de calcul ANE.
- 5 clips `ane-quiet` (`gen_en_01`, `gen_en_02`, `gen_en_03`, `gen_fr_01`,
  `gen_fr_02`) : **5/5 textes et 5/5 séquences d'IDs strictement identiques** aux
  sorties archivées de l'ancien monolithe.

### Cas dégénéré injecté : échec documenté

Avec `~/.local/share/voxtral-generalization/features/gen_en_03/embeds_ane_divk.npy` :

- initial : **82 tokens, tous égaux à 32**, texte vide ;
- shift 120 ms : texte vide, marqué `injected_zero_prefix` (vectors nuls, pas
  encodeur(silence)) ;
- sample T=0,2 : texte vide ;
- sample T=0,4 : texte vide ;
- gate final : `fallback_exhausted`, sortie initiale conservée.

Ce cas de features artificiellement divisées n'est donc **pas récupéré** par les
replis testés. Il ne faut pas le présenter comme une validation du mécanisme.

### Cas pal4 réel : récupération partielle

Sur `gen_en_04.wav` avec l'encodeur ANE et les poids pal4 :

- initial : 64 tokens tous égaux à 32, texte vide ;
- `auto` : `recovered_shift`, 66 IDs, texte
  `Many people don't think about the medicine stores because they have feathers and can fly.` ;
- deuxième run `auto` : **IDs et texte identiques au premier** ; après les corrections
  de revue, le CLI et le worker retrouvent encore exactement ces IDs, avec
  `shift_kind=wav_silence` et `shift_slots=2` ;
- `sample` seul : `recovered_sample_T0.2`, même texte, 64 IDs ;
- WER contre la vérité : **18,75 %**, CER **11,27 %**, contre 100 % pour le vide
  initial. La phrase récupérée contient encore une erreur (« medicine stores » au
  lieu de « them as dinosaurs ») : le repli casse la dégénérescence, il ne garantit
  pas une transcription correcte.

Sur `gen_en_08`, le texte pal4 initial est non dégénéré et le fallback ne se déclenche
pas : marge **8,2292**, logprob **-0,0335**, texte inchangé. Cela évite de remplacer
une sortie ANE valide sous prétexte que la référence HF est vide.

### Contrôles non vocaux

Quatre WAV synthétiques de 3 s ont été testés avec `auto` :

| Entrée | VAD / gate | Résultat |
|---|---|---|
| silence numérique | `vad_no_speech` | texte vide, aucun repli |
| bruit constant faible | `vad_no_speech` | texte vide, aucun repli |
| bruit blanc fort | `vad_no_speech` | texte vide, aucun repli |
| bruit modulé non vocal | VAD parole, puis `fallback_exhausted` | tous les essais vides, texte final vide |

Aucune hallucination n'a été observée sur ces quatre contrôles, rejoués également
sur le worker avec le code final : textes vides, 48 IDs d'attente initiaux, et quatre
essais pour le bruit modulé avant `fallback_exhausted`. Ce n'est pas une preuve
universelle. Les tests unitaires vérifient séparément qu'un texte propre et confiant
survit à un faux négatif VAD, tandis qu'un texte suspect à confiance insuffisante est
supprimé en mode actif.

### Ajout tardif : token spécial invalide

Après un outlier ANE observé pendant le chantier audio long, le détecteur signale
désormais le token spécial vide/padding `0` avec le motif `invalid_token`, même si
le texte décodé reste non vide. Sur les IDs archivés de cet outlier, le déclenchement
est bien `['invalid_token']`. C'est un changement de détecteur pur : les 10 tests du
détecteur et les 8 tests du pipeline passent, mais **aucune nouvelle campagne ANE
complète n'a été relancée après cet ajout**. Le contexte, les rejeux et la cause
non prouvée sont documentés dans `VAD-LONG-2026-12-25.md`.

## Revue indépendante et corrections finales

Une revue en lecture seule a déclenché les corrections suivantes, toutes couvertes
par les tests purs et par une non-régression ANE :

- plancher VAD −80 dB rendu réellement optionnel, au lieu d'être codé en dur ;
- suppression non-parole limitée aux sorties suspectes, pour ne pas effacer une
  parole valide lors d'un faux négatif du VAD-énergie ;
- erreurs de sampling rattrapées et journalisées sans perdre la sortie initiale ;
- constantes de confiance partagées par `ane_defaults.py` ;
- dtype global fp16 confiné à des portées restaurées, avec IDs ANE inchangés ;
- `selected_timing` / `all_attempts_timing` pour séparer sortie et coût total ;
- métadonnées `shift_kind`, `shift_slots`, `generation_slots` par essai ;
- BOS HF explicite, ratio vide à 0, durée de trames corrigée, cumsum float64,
  écritures JSON strictes et artefacts de batch obsolètes supprimés avant un run.

## Limites et suite

- Les seuils 2,0 / -2,0 doivent être réévalués sur une campagne plus large avant
  d'être figés définitivement.
- Le worker chaud est implémenté et mesuré dans `WORKER-HOT-2026-12-25.md` ;
  le découpage VAD pour audio long est implémenté et mesuré dans
  `VAD-LONG-2026-12-25.md` (chantier 3).
- Aucun ré-export `qlen=64` ou palettisation du lm_head n'a été lancé. Le profil
  chaud atteint le seuil d'étude q64, mais la bimodalité de résidence doit être
  séparée du coût de prefill avant toute nouvelle compilation.
- Les temps ci-dessus distinguent `total_seconds` froid, `hot_total_seconds` et wall
  shell ; les runs avec compilation/cache froid ne sont pas utilisés pour conclure
  sur la vitesse.
