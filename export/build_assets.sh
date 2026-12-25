#!/bin/bash
# Build des assets ANE Voxtral Mini 4B Realtime — commandes exactes (2026-12-23).
# Prérequis : venv coreai (coreai + coreai-models + transformers) dont le python est
# passé via VOXTRAL_PYTHON (défaut : python3), modèle HF dans
# models/Voxtral-Mini-4B-Realtime-2602, USE_OS_COREAI=1 posé par les scripts.
# ATTENTION DISQUE : chaque compile ANE laisse ~1,5 Go de temporaires MPSGraph fuités
# (voir docs/archive/PERF-FINDINGS.md § Disque) et le cache ~/Library/Caches/coreai-cache grandit
# de plusieurs Go par asset. Vérifier l'espace avant de lancer.
set -e
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
# ninja (dans le venv) est requis par le JIT k-means de coreai-opt.
export PATH="$(dirname "$PY"):$PATH"
# Répertoires canoniques de tools/paths.py (mêmes défauts historiques) :
# surchargeables via VOXTRAL_WORK_DIR / VOXTRAL_EXPORTS_DIR.
WORK_DIR=$("$PY" -c 'from tools.paths import work_dir; print(work_dir())')
EXPORTS_DIR=$("$PY" -c 'from tools.paths import exports_dir; print(exports_dir())')
OUT=${1:-"$WORK_DIR/voxtral-exports-v2"}   # répertoire de sortie

# --- Décodeur : 4 chunks 7+7+6+6 couches (config FONCTIONNELLE, 0,48 tok/s) ---
# Le fix « residual non normé » dans VoxtralBlock.forward est inclus (2026-12-23).
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 0  --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk0"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 7  --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk1"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 14 --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk2"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 20 --context 512 --split-lm-head --out "$OUT/chunk3"

# --- Encodeur audio (mel 1600 frames = 16 s) ---
"$PY" "$ROOT/export/export_voxtral_encoder.py" --t-mel 1600 --out "$EXPORTS_DIR/encoder1600"

# --- lm_head séparé (table fp16 bakée, q=8) ---
"$PY" "$ROOT/export/export_voxtral_lmhead.py" --out "$EXPORTS_DIR/lmhead"

# --- Variantes expérimentales (perf) ---
# 13 couches : OK à l'inférence ANE (~60 ms résident).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 0 --context 512 --split-lm-head --no-final-norm --out "$WORK_DIR/voxtral-test-13L/chunk13"
# 26 couches en 1 chunk : compile+charge OK mais ÉCHOUE à l'inférence (ANE err 47/0x15).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 26 --layer-offset 0 --context 512 --split-lm-head --fp16-default --out "$WORK_DIR/voxtral-exports-26L/chunk26"
# Fusion lm_head dans le graphe (flag --disable-embedding-quantization ajouté, NON TESTÉ) :
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 26 --layer-offset 0 --context 512 --fp16-default --disable-embedding-quantization --out "$WORK_DIR/voxtral-fused/chunk26"

# --- Pipeline (config 4 chunks) ---
# "$PY" "$ROOT/runtime/transcribe_ane.py" --wav "$WORK_DIR/test_fr.wav" \
#     --encoder "$EXPORTS_DIR/encoder1600/encoder.aimodel" \
#     --chunks "$OUT/chunk0/decoder.aimodel" "$OUT/chunk1/decoder.aimodel" \
#              "$OUT/chunk2/decoder.aimodel" "$OUT/chunk3/decoder.aimodel" \
#     --lm-head "$EXPORTS_DIR/lmhead/lmhead.aimodel" --t-mel 1600

# --- Config palettisée 4-bit validée le 2026-12-24 : 2×13L, 37,5 tok/s en spec ---
# Détails et mesures : docs/archive/PALETTIZATION-2026-12-24.md.
PAL_OUT=${PAL_OUT:-"$WORK_DIR/voxtral-pal4"}
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 0 --context 512 \
#     --split-lm-head --no-final-norm --query-lens 8 --gather-query-lens 8 \
#     --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
#     --out "$PAL_OUT/chunk0"
# Deuxième chunk : norm finale activée (ne pas mettre --no-final-norm).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 13 --context 512 \
#     --split-lm-head --query-lens 8 --gather-query-lens 8 \
#     --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
#     --out "$PAL_OUT/chunk1"
# Pipeline avec les copies durables :
# "$PY" "$ROOT/runtime/transcribe_ane.py" --wav assets/ane/test_fr.wav \
#     --encoder assets/ane/encoder1600/encoder.aimodel \
#     --chunks assets/ane/pal4/chunk0/decoder.aimodel \
#              assets/ane/pal4/chunk1/decoder.aimodel \
#     --lm-head assets/ane/lmhead/lmhead.aimodel --t-mel 1600 --spec-draft 32
