#!/bin/zsh
# Stage 2 de validation réelle : long direct (encoder3000) puis répétitions
# pal4 / pal4-q64 pour médiane et dispersion du prefill.
# S'exécute EN SÉQUENCE, jamais en parallèle d'un autre benchmark ANE.
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
PY=${VOXTRAL_PYTHON:-python3}
# Racines alignées sur tools/paths.py : work_dir() puis validation_dir().
WORK=${VOXTRAL_WORK_DIR:-${TMPDIR:-/tmp}}
OUT=${VOXTRAL_VALIDATION_DIR:-$WORK/voxtral-validation}

echo "=== A. fr_long_24 direct, encoder3000 (bound 359 < ctx 512) ==="
$PY eval/ane_batch_validate.py \
  --kind long_concatenated --names fr_long_24 \
  --configs pal4 pal4-q64 \
  --encoder assets/ane/encoder3000/encoder.aimodel --t-mel 3000 \
  --output-dir "$OUT/ane" --timeout 1800 --skip-existing 2>&1 | tee "$WORK/ane-long-direct.log"
echo "=== A terminé (rc=$?) ==="

for rep in 1 2 3; do
  echo "=== B. répétitions rep$rep — clips encoder1600 ==="
  $PY eval/ane_batch_validate.py \
    --kind short --names en_clean_03 en_clean_05 en_other_05 fr_10 fr_10_noise15 \
    --configs pal4 pal4-q64 \
    --encoder assets/ane/encoder1600/encoder.aimodel --t-mel 1600 \
    --output-dir "$OUT/ane-rep$rep" --timeout 900 2>&1 | tee "$WORK/ane-rep$rep-1600.log"
  echo "=== B. répétitions rep$rep — clips encoder3000 ==="
  $PY eval/ane_batch_validate.py \
    --kind short --names en_clean_14 fr_13 \
    --configs pal4 pal4-q64 \
    --encoder assets/ane/encoder3000/encoder.aimodel --t-mel 3000 \
    --output-dir "$OUT/ane-rep$rep" --timeout 900 2>&1 | tee "$WORK/ane-rep$rep-3000.log"
done

echo "=== STAGE 2 TERMINÉ ==="
