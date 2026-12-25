#!/bin/zsh
# Matrice d'attribution encodeur vs décodeur sur des clips discriminants.
#
# Pour chaque clip :
#   1. features HF (mel + audio_embeds) et logits HF teacher-forced, sur MPS ;
#   2. encodeur ANE vs encodeur HF : cosinus par position des audio_embeds ;
#   3. décodeur pal4 teacher-forced vs logits HF, avec embeds HF (décodeur seul)
#      puis avec embeds ANE (chaîne complète) ;
#   4. décodage réel du décodeur pal4 avec les features HF injectées
#      (--audio-embeds), comparé à la référence HF et à la chaîne ANE complète.
#
# Usage : zsh eval/run_attribution.sh gen_en_02 gen_en_03
# Prérequis : références HF déjà calculées dans $G/hf-mps/<clip>/.
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
PY=${VOXTRAL_PYTHON:-python3}
# Corpus d'attribution persistant, surchargeable via VOXTRAL_ATTRIBUTION_DIR.
G=$("$PY" -c 'from tools.paths import attribution_dir; print(attribution_dir())')
CHUNKS="assets/ane/pal4/chunk0/decoder.aimodel assets/ane/pal4/chunk1/decoder.aimodel"
LM=assets/ane/lmhead/lmhead.aimodel
ENC=assets/ane/encoder1600/encoder.aimodel

for clip in "$@"; do
  F="$G/features/$clip"
  mkdir -p "$F"
  echo "############ $clip ############"
  echo "=== 1. features HF + logits HF teacher-forced (MPS) ==="
  $PY eval/hf_reference.py --wav "$G/audio/$clip.wav" --device mps --features-only \
      --output-dir "$F" 2>&1 | grep -vE "Warning|warn" | tail -4
  $PY eval/hf_teacher_logits.py --wav "$G/audio/$clip.wav" \
      --ids "$G/hf-mps/$clip/hf_generated_ids.json" --device mps \
      --out "$F/hf_teacher_logits.npy" --argmax-out "$F/hf_teacher_argmax.json" 2>&1 | tail -3

  echo "=== 2. encodeur ANE vs HF ==="
  $PY tools/compare_encoder.py --mel "$F/proc_mel.npy" --hf-embeds "$F/audio_embeds_hf.npy" \
      --encoder "$ENC" --t-mel 1600 --save-ane "$F/audio_embeds_ane.npy" \
      --report "$F/encoder_report.json" 2>&1 | tail -9

  echo "=== 3a. logits décodeur pal4, embeds HF (décodeur seul) ==="
  $PY eval/ane_teacher_logits.py --chunks ${=CHUNKS} --lm-head "$LM" \
      --ids "$G/hf-mps/$clip/hf_generated_ids.json" \
      --audio-embeds "$F/audio_embeds_hf.npy" --hf-logits "$F/hf_teacher_logits.npy" \
      --out "$F/ane_logits_hfembeds.npy" --argmax-out "$F/ane_argmax_hfembeds.json" 2>&1 | tail -12

  echo "=== 3b. logits décodeur pal4, embeds ANE (chaîne complète) ==="
  $PY eval/ane_teacher_logits.py --chunks ${=CHUNKS} --lm-head "$LM" \
      --ids "$G/hf-mps/$clip/hf_generated_ids.json" \
      --audio-embeds "$F/audio_embeds_ane.npy" --hf-logits "$F/hf_teacher_logits.npy" \
      --out "$F/ane_logits_aneembeds.npy" --argmax-out "$F/ane_argmax_aneembeds.json" 2>&1 | tail -12

  echo "=== 4. décodage réel pal4 avec features HF injectées ==="
  $PY runtime/transcribe_ane.py --wav "$G/audio/$clip.wav" \
      --audio-embeds "$F/audio_embeds_hf.npy" --chunks ${=CHUNKS} --lm-head "$LM" \
      --t-mel 1600 --spec-draft 32 --prefill-qlen 8 --max-new 1024 \
      --output-dir "$G/injected-hf-enc/pal4/$clip" 2>&1 | tail -4
  bash tools/clean_ane_temps.sh | tail -1
done
echo "=== ATTRIBUTION TERMINÉE ==="
