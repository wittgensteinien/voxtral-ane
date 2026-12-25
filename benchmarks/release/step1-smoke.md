# Smoke ANE de l’étape 1 — code refactoré

Date du run : 2026-12-25. Machine : MacBook Pro M1 Pro 32 Go, macOS 27.2.1, Python 3.11.14 dans le venv Core AI validé. Un seul processus ANE, aucun benchmark concurrent.

## Commande

Depuis la racine du projet, avec les chemins d’assets relatifs suivants :

```bash
VOXTRAL_WORK_DIR=/tmp USE_OS_COREAI=1 PYTHONUNBUFFERED=1 \
  .venv/bin/python -B runtime/transcribe_ane.py \
  --wav assets/ane/test_fr.wav \
  --encoder assets/ane/encoder1600/encoder.aimodel \
  --chunks assets/ane/pal4/chunk0/decoder.aimodel \
           assets/ane/pal4/chunk1/decoder.aimodel \
  --lm-head assets/ane/lmhead/lmhead.aimodel \
  --t-mel 1600 --spec-draft 32 --fallback auto \
  --output-dir <répertoire-temporaire-hors-dépôt>
```

Le Python réel était celui du venv validé par `requirements-lock.txt`. Les artefacts bruts et le log shell sont hors du dépôt ; le log n’est pas publié car les warnings Python peuvent contenir des chemins locaux.

## Comparaison à la référence historique

Référence : `docs/archive/benchmarks/pal4/transcribe-spec32-final.md` (conversion Markdown du log original, contenu vérifié).

| Contrôle | Référence | Code refactoré | Verdict |
|---|---|---|---|
| Texte | `Bonjour, ceci est un test de transcription audio sur le neural angine.` | identique | **OK** |
| IDs générés | 69 | 69, strictement identiques dans le même ordre | **OK** |
| SHA256 des IDs JSON canoniques compacts | `331a78649a9edfe213a214c4fd07530f0e76611305fa6e3a44aa27012535b142` | identique | **OK** |
| Passes | 31 | 31 | **OK** |
| Fallback | — | `not_triggered`, essai `initial` | **OK** |

La comparaison des IDs a été faite par programme, par égalité de listes, pas par inspection visuelle.

## Temps mesurés sur ce smoke

Ces valeurs tracent le run ; elles ne remplacent pas le benchmark de release à médiane n=3.

| Scope | Valeur |
|---|---:|
| Wall shell `real`, imports inclus | 10,05 s |
| `total_seconds` froid, hors imports initiaux | 6,712375 s |
| `hot_total_seconds`, tous les essais | 3,441121 s |
| Essai initial sélectionné | 3,438428 s |
| Chargement des assets | 2,544668 s |
| Processeur | 0,091671 s |
| Encodeur | 0,531227 s |
| Prefill | 0,911842 s |
| Decode | 1,883747 s |
| Débit decode indicatif | 36,629131 tok/s |

## Empreintes du run

- Sources : 133 fichiers Python canoniques/wrappers + `pyproject.toml` + `requirements-lock.txt` ; SHA256 ordonné `3f254a7a504551c1a87d0557663603cb49e34913ac5cc27eac789fee39d98e90`.
- `runtime_sha256` : `102f91d2abafcb05a3ecf054f25aadd8a0b8ba130eb0081ab9cdbdfbd09b1b47`.
- `assets_sha256` local : `cf531e0d84dffaa37072af4167ec919dae8945b33aa7e1b9d88aad71f42ee907`. Cette empreinte inclut les chemins locaux ; le futur manifeste HF fournit l’identité portable fichier par fichier.

Empreintes des artefacts bruts :

| Artefact | SHA256 |
|---|---|
| `generated_ids.json` | `ecea7d26bd96d68e49123310b7edd003742a56450043ead2c8d5394de4045301` |
| `timing.json` | `2758e4ed35185abbbcbdb92b17da2eb32e94e293e2ff89c3b1749dd0edf119ca` |
| `detection.json` | `bd580ddd2dea9704a43ab4e028a47620bd5e5126b77deaebc699731d1095afe3` |
| `text.txt` | `8e8e6788e3e54f67c019f2065de8925ef6b5f9358afdc55ba7da5c5b159122e0` |

## Hygiène et conclusion

Le run a laissé un temporaire MPSGraph de 768 Mio, supprimé par `tools/clean_ane_temps.sh` ; aucun répertoire MPSGraph ni processus ANE ne restait ensuite. Les JSON produits ne contenaient ni nom réel ni chemin personnel au scan.

**Non-régression validée sur `test_fr.wav` pour le code refactoré.** Cela ne remplace ni une nouvelle campagne FLEURS ni le benchmark GPU/ANE de l’étape 2.
