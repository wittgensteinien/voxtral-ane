#!/bin/zsh
# Exports de contrôle pour l'attribution : témoin fp16 4×(7,7,6,6) puis group8 2×13L.
# Mêmes spécialisations que pal4 (query-lens 8) pour isoler la seule variable "précision".
# Usage : zsh export/export_controls.sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
export PATH="$(dirname "$PY"):$PATH"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
QL="--query-lens 8 --gather-query-lens 8"
# Racine des sorties : configurable via VOXTRAL_EXPORTS_DIR ; défaut = assets/ane du
# projet (emplacement historique des exports de contrôle, comparés à assets/ane/pal4).
OUT_ROOT=${VOXTRAL_EXPORTS_DIR:-"$ROOT/assets/ane"}

echo "=== 1. témoin fp16 4 chunks (7,7,6,6) ==="
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 0  --context 512 --split-lm-head --no-final-norm ${=QL} --out "$OUT_ROOT/fp16/chunk0" 2>&1 | tail -2
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 7  --context 512 --split-lm-head --no-final-norm ${=QL} --out "$OUT_ROOT/fp16/chunk1" 2>&1 | tail -2
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 14 --context 512 --split-lm-head --no-final-norm ${=QL} --out "$OUT_ROOT/fp16/chunk2" 2>&1 | tail -2
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 20 --context 512 --split-lm-head ${=QL} --out "$OUT_ROOT/fp16/chunk3" 2>&1 | tail -2

echo "=== 2. group8 2 chunks 13L (même recette que pal4 group32) ==="
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 0 --context 512 \
    --split-lm-head --no-final-norm ${=QL} \
    --palettize 4bit_weight_palettized_group8 --palettize-workers 4 \
    --out "$OUT_ROOT/group8/chunk0" 2>&1 | tail -2
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 13 --context 512 \
    --split-lm-head ${=QL} \
    --palettize 4bit_weight_palettized_group8 --palettize-workers 4 \
    --out "$OUT_ROOT/group8/chunk1" 2>&1 | tail -2

echo "=== exports terminés ==="
du -sh "$OUT_ROOT/fp16" "$OUT_ROOT/group8" 2>/dev/null
df -h /System/Volumes/Data | tail -1
