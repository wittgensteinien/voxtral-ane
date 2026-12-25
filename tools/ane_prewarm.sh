#!/bin/zsh
# Pré-chauffe les assets ANE : sonde chaque asset ; si le chargement échoue,
# met l'entrée de cache compilé en quarantaine puis re-sonde (recompilation).
#
# Contexte : des entrées de ~/Library/Caches/coreai-cache corrompues (pression
# disque) provoquent « Foundation._GenericObjCError error 0 » dans load_function,
# y compris après reboot. La recompilation fraîche répare le chargement.
#
# Usage : zsh tools/ane_prewarm.sh [label:asset:fonction ...]
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
export PATH="$(dirname "$PY"):$PATH"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
# Le sous-répertoire du cache dépend de la build OS : il est découvert à partir
# du SHA256, sans build codé en dur. VOXTRAL_COREAI_CACHE_DIR peut imposer le
# répertoire « python » exact ; VOXTRAL_COREAI_CACHE_ROOT change sa racine.
C=${VOXTRAL_COREAI_CACHE_DIR:-}
CACHE_ROOT=${VOXTRAL_COREAI_CACHE_ROOT:-"$HOME/Library/Caches/coreai-cache"}
Q=${VOXTRAL_CACHE_QUARANTINE_DIR:-"$HOME/.local/share/ane-cache-quarantine"}
ASSETS_DIR="$ROOT/assets/ane"   # DEFAULT_ANE_ASSETS_DIR (tools/paths.py)
mkdir -p "$Q"

prewarm () {
  local label=$1 asset=$2 fn=$3
  echo "--- $label ($fn)"
  local out=$("$PY" "$ROOT/tools/ane_load_probe.py" "$asset" "$fn" 2>&1 | tail -1)
  echo "    $out"
  if [[ "$out" == OK* ]]; then return 0; fi
  local h=$(shasum -a 256 "$asset/main.mlirb" | cut -d' ' -f1)
  local entry=""
  if [ -n "$C" ]; then
    [ -d "$C/$h" ] && entry="$C/$h"
  else
    entry=$(find "$CACHE_ROOT" -mindepth 3 -maxdepth 3 -type d -name "$h" -print 2>/dev/null | head -1)
  fi
  if [ -n "$entry" ]; then
    local destination=$(mktemp -d "$Q/prewarm-$label-$h.XXXXXX")
    rmdir "$destination"
    mv "$entry" "$destination" && echo "    quarantaine de l'entrée de cache $h"
  else
    echo "    pas d'entrée de cache à mettre en quarantaine"
  fi
  echo "    recompilation…"
  "$PY" "$ROOT/tools/ane_load_probe.py" "$asset" "$fn" 2>&1 | tail -1
}

if [ $# -gt 0 ]; then
  for spec in "$@"; do
    prewarm ${(s.:.)spec}
  done
else
  prewarm lmhead      "$ASSETS_DIR/lmhead/lmhead.aimodel"       lm_head
  prewarm pal4-chunk0 "$ASSETS_DIR/pal4/chunk0/decoder.aimodel" extend_512_8
  prewarm pal4-chunk1 "$ASSETS_DIR/pal4/chunk1/decoder.aimodel" extend_512_8
  prewarm enc1600     "$ASSETS_DIR/encoder1600/encoder.aimodel" encode
  prewarm enc3000     "$ASSETS_DIR/encoder3000/encoder.aimodel" encode
fi
echo "=== pré-chauffage terminé ==="
df -h /System/Volumes/Data | tail -1
