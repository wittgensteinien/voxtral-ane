# Worker chaud ANE — mesures du 2026-12-25

## Implémentation

- `scripts/ane_worker.py` : processus persistant, socket Unix JSON-lines, verrou
  séquentiel, socket en mode 0600 ;
- `scripts/ane_worker_protocol.py` : protocole stdlib ;
- `scripts/ane_worker_client.py` : client stdlib lightweight, sans torch/transformers ;
- `scripts/ane_defaults.py` : seuils partagés CLI/API/worker.

Opérations : `health`, `stats`, `transcribe`, `shutdown`. Le serveur charge
l'encodeur, les deux chunks pal4 et le lm_head une seule fois. `AnePipeline`
recrée les states KV, masques et wrappers NDArray à chaque requête et à chaque
essai de fallback. Les tableaux `_audio_embeds` sont exclus des réponses JSON.

Exemple :

```bash
/tmp/coreai-models/.venv/bin/python scripts/ane_worker.py \
  --encoder assets/ane/encoder1600/encoder.aimodel \
  --chunks assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel \
  --lm-head assets/ane/lmhead/lmhead.aimodel \
  --max-new 1024 --spec-draft 32 --fallback auto

/tmp/coreai-models/.venv/bin/python scripts/ane_worker_client.py health
/tmp/coreai-models/.venv/bin/python scripts/ane_worker_client.py transcribe \
  --wav assets/ane/test_fr.wav --max-new 1024 --fallback auto \
  --output-dir /tmp/worker-demo
/tmp/coreai-models/.venv/bin/python scripts/ane_worker_client.py stats
/tmp/coreai-models/.venv/bin/python scripts/ane_worker_client.py shutdown
```

Depuis l'audit du runner VAD, `health.config` publie aussi `assets_sha256` et
`runtime_sha256`, calculés avant/après le chargement dans le cwd du worker. Le client
VAD refuse une divergence : un worker doit être redémarré après changement d'assets,
de code ou de venv. Ces empreintes décrivent le chargement réel et évitent de réutiliser
une sortie avec des poids différents. Les **4/4 tests d'identité** de
`test_worker_identity.py` passent avec un pipeline factice, y compris la modification
pendant le chargement et la préservation du texte transcrit. Les mesures de latence
ci-dessous restent les runs historiques ; ce contrôle d'identité ne prétend pas avoir
été rebenchmarké.

## Vérifications fonctionnelles

- Worker frais démarré avec `load_seconds=0,601 s` et `startup_seconds=4,025 s`.
- Huit requêtes `test_fr` successives : **8/8 IDs et textes identiques** au CLI
  froid, y compris la première requête après démarrage.
- `gen_en_04` avec fallback : IDs et texte identiques au CLI, gate
  `recovered_shift`, deux essais ; `shift_kind=wav_silence`, `shift_slots=2`.
- `stats.profile_totals` additionne tous les essais, pas seulement le candidat
  sélectionné. Les réponses contiennent `selected_timing` et
  `all_attempts_timing` pour distinguer les scopes.
- `shutdown` a terminé le processus avec code 0 et supprimé le socket.

## Cold CLI contre worker chaud

Mesures séquentielles sur `test_fr.wav`, sans autre benchmark ANE concurrent.
Le CLI froid est mesuré sur 3 processus neufs ; le worker chaud sur les 7
requêtes suivant la première requête d'un worker frais.

| Mesure | médiane | min–max |
|---|---:|---:|
| CLI froid, wall shell (n=3) | **7,730 s** | 7,620–7,760 s |
| CLI froid, `total_seconds` (n=3) | **4,4548 s** | 4,3151–4,4670 s |
| CLI, `hot_total_seconds` (n=3) | **3,2504 s** | 3,2285–3,2834 s |
| Worker, première requête (assets déjà chargés) | **3,2724 s** | une mesure |
| Worker chaud, `total_seconds` (n=7) | **4,2762 s** | 3,1928–4,3320 s |
| Worker chaud, wall client (n=7) | **4,2771 s** | 3,1937–4,3330 s |

**Gain wall médian : 7,730 − 4,277 = 3,453 s, soit ×1,81.** Le client léger et
le chargement unique suppriment bien le coût de démarrage répété.

En revanche, le worker n'accélère pas le calcul chaud en médiane : 4,276 s contre
3,250 s pour le `hot_total_seconds` du CLI. La première requête du worker
(3,272 s) est proche du CLI. Il ne faut donc pas présenter le ×1,81 comme un
gain de calcul ANE : c'est un gain de wall de bout en bout, avec une forte
variabilité de résidence.

## Profil chaud (7 requêtes)

Médianes des composants ; les pourcentages sont calculés sur les médianes, pas
sur une moyenne de ratios.

| Composant | médiane | % du total 4,2762 s | % du decode 1,8267 s |
|---|---:|---:|---:|
| processeur | 0,0029 s | 0,07 % | — |
| encodeur | **1,5677 s** | **36,66 %** | — |
| prefill | **0,8674 s** | **20,29 %** | — |
| decode | **1,8267 s** | **42,72 %** | 100 % |
| ├─ chaîne chunks | 1,2121 s | 28,35 % | 66,35 % |
| └─ lm_head | 0,5880 s | 13,75 % | 32,19 % |

Le ratio prefill/total **par requête** a une médiane de **20,57 %** ; il dépasse
20 % sur **5/7** requêtes chaudes (6/8 en incluant la première). Le critère
d'un éventuel export `qlen=64` est donc atteint sur cet échantillon, mais le
profil est bimodal et l'export q64 précédent avait déjà mesuré un decode 4–6 %
plus lent. Un nouvel export ne se justifie qu'après avoir séparé la taxe de
résidence du vrai coût de prefill.

Le decode est la plus grande phase (médiane des ratios par requête 42,92 %), et
le lm_head représente 32,25 % du decode en médiane des ratios. La chaîne des
chunks reste toutefois deux fois plus coûteuse que le lm_head : palettiser le
lm_head n'est pas le premier levier à lancer sans résoudre la résidence.

## Bimodalité / hypothèse de résidence

Sur les requêtes chaudes, l'encodeur varie de 1,049 à 1,576 s, le prefill de
0,283 à 0,890 s, le decode de 1,815 à 2,475 s et le lm_head de 0,583 à 1,128 s.
D'autres séries ont aussi mesuré un encodeur à ~0,56 s et un lm_head à ~1,65 s.
Les IDs restent strictement identiques dans tous les cas.

Hypothèse à tester, **pas encore prouvée** : le worker garde les programmes
chargés, mais l'encodeur + les chunks + le lm_head ne tiennent pas tous
simultanément dans le pool de résidence ANE. Les allers-retours encodeur /
décodeur et les évictions peuvent expliquer les paliers d'environ 0,5–1,0 s.
La machine présentait aussi beaucoup de swap pendant ces mesures. Il faut un
probe de résidence dédié, à machine calme, avant de conclure ou de réexporter.

## Limites

- Les temps ci-dessus distinguent wall shell CLI, `total_seconds` froid,
  `hot_total_seconds`, temps chaud worker et wall client.
- Le VAD-énergie n'est pas un classifieur sémantique ; la suppression non-parole
  ne vise que les sorties suspectes et préserve un texte propre et confiant.
- Le shift sur features injectées est marqué `injected_zero_prefix` : il ne
  prétend pas être équivalent à un vrai préfixe WAV passé dans l'encodeur.
