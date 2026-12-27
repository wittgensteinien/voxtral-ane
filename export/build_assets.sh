#!/bin/bash
# Build Voxtral Mini 4B Realtime ANE assets — exact commands (2026-12-23).
# Prerequisites: coreai venv (coreai + coreai-models + transformers) whose python is
# passed via VOXTRAL_PYTHON (default: python3), HF model in
# models/Voxtral-Mini-4B-Realtime-2602, USE_OS_COREAI=1 set by the scripts.
# DISK WARNING: each ANE compilation leaks ~1.5 GB of temporary MPSGraph files
# (see docs/archive/PERF-FINDINGS.md § Disk) and the ~/Library/Caches/coreai-cache cache grows
# by several GB per asset. Check available disk space before running.
set -e
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
# ninja (in the venv) is required by coreai-opt's k-means JIT.
export PATH="$(dirname "$PY"):$PATH"
# Canonical directories from tools/paths.py (same historical defaults):
# overridable via VOXTRAL_WORK_DIR / VOXTRAL_EXPORTS_DIR.
WORK_DIR=$("$PY" -c 'from tools.paths import work_dir; print(work_dir())')
EXPORTS_DIR=$("$PY" -c 'from tools.paths import exports_dir; print(exports_dir())')
OUT=${1:-"$WORK_DIR/voxtral-exports-v2"}   # output directory

# --- Decoder: 4 chunks 7+7+6+6 layers (WORKING config, 0.48 tok/s) ---
# Includes the "unnormalized residual" fix in VoxtralBlock.forward (2026-12-23).
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 0  --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk0"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 7 --layer-offset 7  --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk1"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 14 --context 512 --split-lm-head --no-final-norm --out "$OUT/chunk2"
"$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 6 --layer-offset 20 --context 512 --split-lm-head --out "$OUT/chunk3"

# --- Audio encoder (1600 mel frames = 16 s) ---
"$PY" "$ROOT/export/export_voxtral_encoder.py" --t-mel 1600 --out "$EXPORTS_DIR/encoder1600"

# --- Separate lm_head (baked fp16 table, q=8) ---
"$PY" "$ROOT/export/export_voxtral_lmhead.py" --out "$EXPORTS_DIR/lmhead"

# --- Experimental variants (perf) ---
# 13 layers: OK on ANE inference (~60 ms resident).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 0 --context 512 --split-lm-head --no-final-norm --out "$WORK_DIR/voxtral-test-13L/chunk13"
# 26 layers in 1 chunk: compiles+loads OK but FAILS at inference (ANE err 47/0x15).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 26 --layer-offset 0 --context 512 --split-lm-head --fp16-default --out "$WORK_DIR/voxtral-exports-26L/chunk26"
# Fused lm_head in the graph (--disable-embedding-quantization flag added, UNTESTED):
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 26 --layer-offset 0 --context 512 --fp16-default --disable-embedding-quantization --out "$WORK_DIR/voxtral-fused/chunk26"

# --- Pipeline (4-chunk config) ---
# "$PY" "$ROOT/runtime/transcribe_ane.py" --wav "$WORK_DIR/test_fr.wav" \
#     --encoder "$EXPORTS_DIR/encoder1600/encoder.aimodel" \
#     --chunks "$OUT/chunk0/decoder.aimodel" "$OUT/chunk1/decoder.aimodel" \
#              "$OUT/chunk2/decoder.aimodel" "$OUT/chunk3/decoder.aimodel" \
#     --lm-head "$EXPORTS_DIR/lmhead/lmhead.aimodel" --t-mel 1600

# --- 4-bit palettized config validated on 2026-12-24: 2×13L, 37.5 tok/s with spec ---
# Details and measurements: docs/archive/PALETTIZATION-2026-12-24.md.
PAL_OUT=${PAL_OUT:-"$WORK_DIR/voxtral-pal4"}
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 0 --context 512 \
#     --split-lm-head --no-final-norm --query-lens 8 --gather-query-lens 8 \
#     --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
#     --out "$PAL_OUT/chunk0"
# Second chunk: final norm enabled (do not pass --no-final-norm).
# "$PY" "$ROOT/export/export_voxtral_decoder.py" --layers 13 --layer-offset 13 --context 512 \
#     --split-lm-head --query-lens 8 --gather-query-lens 8 \
#     --palettize 4bit_weight_palettized_group32 --palettize-workers 4 \
#     --out "$PAL_OUT/chunk1"
# Pipeline with durable copies:
# "$PY" "$ROOT/runtime/transcribe_ane.py" --wav assets/ane/test_fr.wav \
#     --encoder assets/ane/encoder1600/encoder.aimodel \
#     --chunks assets/ane/pal4/chunk0/decoder.aimodel \
#              assets/ane/pal4/chunk1/decoder.aimodel \
#     --lm-head assets/ane/lmhead/lmhead.aimodel --t-mel 1600 --spec-draft 32
