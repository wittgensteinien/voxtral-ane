#!/bin/zsh
# Contrôle greedy (--spec-draft -1) des cas dégénérés / divergents :
# la boucle spéculative "draft toujours 32" est-elle responsable des textes vides
# ou des divergences, indépendante de la quantification ?
# Usage : zsh eval/run_greedy_controls.sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
PY=${VOXTRAL_PYTHON:-python3}
# Corpus persistant, surchargeable via VOXTRAL_GENERALIZATION_DIR.
G=$("$PY" -c 'from tools.paths import generalization_dir; print(generalization_dir())')

run_greedy () {  # $1=config  $2=clip
  local cfg=$1 clip=$2
  local chunks
  case $cfg in
    pal4)   chunks="assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel" ;;
    group8) chunks="assets/ane/group8/chunk0/decoder.aimodel assets/ane/group8/chunk1/decoder.aimodel" ;;
    fp16)   chunks="assets/ane/fp16/chunk0/decoder.aimodel assets/ane/fp16/chunk1/decoder.aimodel assets/ane/fp16/chunk2/decoder.aimodel assets/ane/fp16/chunk3/decoder.aimodel" ;;
  esac
  echo "=== greedy $cfg / $clip ==="
  $PY runtime/transcribe_ane.py --wav "$G/audio/$clip.wav" \
      --encoder assets/ane/encoder1600/encoder.aimodel --chunks ${=chunks} \
      --lm-head assets/ane/lmhead/lmhead.aimodel --t-mel 1600 \
      --spec-draft -1 --prefill-qlen 8 --max-new 1024 \
      --output-dir "$G/ane-greedy/$cfg/$clip" 2>&1 | tail -3
  bash tools/clean_ane_temps.sh | tail -1
}

for cfg in pal4 group8 fp16; do
  for clip in gen_en_02 gen_en_03 gen_en_04 gen_en_14; do
    run_greedy $cfg $clip
  done
done
echo "=== CONTROLES GREEDY TERMINES ==="
