#!/bin/zsh
# Stage 3 : attribution de la divergence fr_13 (greedy vs spéculatif) + smoke context.
# À lancer UNIQUEMENT quand aucun autre benchmark ANE ne tourne.
# q64 retiré : verdict négatif sur les répétitions, et ses entrées de cache sont
# en quarantaine (recompilation ~5 min par chunk, sans intérêt pour ce test).
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
PY=${VOXTRAL_PYTHON:-python3}
# Racines alignées sur tools/paths.py : work_dir() puis validation_dir().
WORK=${VOXTRAL_WORK_DIR:-${TMPDIR:-/tmp}}
VALIDATION=${VOXTRAL_VALIDATION_DIR:-$WORK/voxtral-validation}
OUT="$VALIDATION/ane-greedy"

run_greedy () {  # $1=clip  $2=encoder  $3=t-mel
  local clip=$1 enc=$2 tmel=$3
  echo "=== greedy pal4 $clip ==="
  $PY runtime/transcribe_ane.py \
    --wav "$VALIDATION/audio/$clip.wav" \
    --encoder $enc \
    --chunks assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel \
    --lm-head assets/ane/lmhead/lmhead.aimodel \
    --t-mel $tmel --spec-draft -1 --prefill-qlen 8 --max-new 1024 \
    --output-dir "$OUT/pal4/$clip" 2>&1 | tee "$WORK/ane-greedy-pal4-$clip.log"
  echo "rc=$?"
  bash tools/clean_ane_temps.sh | tail -2
}

run_greedy fr_13 assets/ane/encoder3000/encoder.aimodel 3000
run_greedy en_other_05 assets/ane/encoder1600/encoder.aimodel 1600
run_greedy fr_10_noise15 assets/ane/encoder1600/encoder.aimodel 1600

echo "=== smoke context_bench --single 64 ==="
$PY eval/context_bench.py --single 64 --output-dir "$WORK/ctxbench-smoke" 2>&1 | tee "$WORK/ctxbench-smoke.log"
echo "rc=$?"
bash tools/clean_ane_temps.sh | tail -2
echo "=== STAGE 3 TERMINÉ ==="
