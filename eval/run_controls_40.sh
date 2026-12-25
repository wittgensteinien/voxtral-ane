#!/bin/zsh
# Contrôles de configuration sur le batch FLEURS de 40 clips :
#   1. group8 sur 5 clips discriminants (lecture rapide)
#   2. témoin fp16 4×7L sur les mêmes 5 clips (contrôle scientifique)
#   3. group8 sur les 40 clips (skip-existing)
# Usage : zsh eval/run_controls_40.sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
PY=${VOXTRAL_PYTHON:-python3}
# Corpus persistant, surchargeable via VOXTRAL_GENERALIZATION_DIR.
G=$("$PY" -c 'from tools.paths import generalization_dir; print(generalization_dir())')
NAMES="gen_fr_01 gen_fr_02 gen_en_01 gen_en_02 gen_en_03"

run () {
  $PY eval/ane_batch_validate.py --manifest "$G/manifest.json" --kind short \
    --encoder assets/ane/encoder1600/encoder.aimodel --t-mel 1600 \
    --output-dir "$G/ane" --timeout 1800 "$@"
  bash tools/clean_ane_temps.sh | tail -1
}

echo "=== group8 sur 5 clips discriminants ==="
run --configs group8 --names ${=NAMES}
echo "=== témoin fp16 sur les mêmes 5 clips ==="
run --configs fp16 --names ${=NAMES}
echo "=== group8 sur les 40 clips (skip-existing) ==="
run --configs group8 --skip-existing
echo "=== CONTROLES TERMINES ==="
