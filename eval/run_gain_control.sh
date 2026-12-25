#!/bin/zsh
# Contrôle de gain pour l'isolation encodeur : le biais de norme ~1,2× des embeds ANE
# influence-t-il le décodage ? Trois injections par clip + un témoin de fidélité.
#
#   ane-unscaled        : embeds ANE tels quels injectés -> doit reproduire la chaîne ANE
#                         (valide le mécanisme d'injection lui-même)
#   hf-scaled           : embeds HF × k (même échelle que l'encodeur ANE)
#   ane-gain-corrected  : embeds ANE ÷ k (biais de gain de l'encodeur supprimé)
#
# Usage : zsh eval/run_gain_control.sh gen_en_02 gen_en_03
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

for clip in "$@"; do
  F="$G/features/$clip"
  echo "############ $clip ############"
  $PY - "$F" <<'EOF'
import sys, numpy as np, pathlib
F = pathlib.Path(sys.argv[1])
hf = np.load(F/'audio_embeds_hf.npy').astype(np.float32)
ane = np.load(F/'audio_embeds_ane.npy').astype(np.float32)
n = hf.shape[1]
k = float((ane[0, :n]*hf[0]).sum()/max((hf[0]*hf[0]).sum(), 1e-9))
np.save(F/'embeds_hf_xk.npy', hf*k)
np.save(F/'embeds_ane_divk.npy', ane/k)
print(f"gain optimal k={k:.4f} -> embeds_hf_xk.npy et embeds_ane_divk.npy écrits", flush=True)
EOF
  for variant in ane-unscaled hf-scaled ane-gain-corrected; do
    case $variant in
      ane-unscaled)       E="$F/audio_embeds_ane.npy" ;;
      hf-scaled)          E="$F/embeds_hf_xk.npy" ;;
      ane-gain-corrected) E="$F/embeds_ane_divk.npy" ;;
    esac
    echo "=== $clip / $variant ==="
    $PY runtime/transcribe_ane.py --wav "$G/audio/$clip.wav" --audio-embeds "$E" \
        --chunks ${=CHUNKS} --lm-head "$LM" --t-mel 1600 \
        --spec-draft 32 --prefill-qlen 8 --max-new 1024 \
        --output-dir "$G/gain-control/$clip/$variant" 2>&1 | tail -3
  done
  bash tools/clean_ane_temps.sh | tail -1
done
echo "=== CONTRÔLE DE GAIN TERMINÉ ==="
