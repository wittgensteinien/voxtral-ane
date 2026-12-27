#!/bin/zsh
# Pre-warms ANE assets: probes each asset; if loading fails,
# quarantines the compiled cache entry and re-probes (recompilation).
#
# Context: corrupted entries in ~/Library/Caches/coreai-cache (from disk
# pressure) cause "Foundation._GenericObjCError error 0" in load_function,
# even after a reboot. Fresh recompilation repairs loading.
#
# Usage: zsh tools/ane_prewarm.sh [label:asset:function ...]
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
export PATH="$(dirname "$PY"):$PATH"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1
# The cache subdirectory depends on the OS build: it is discovered from the
# SHA256 without hardcoding a build. VOXTRAL_COREAI_CACHE_DIR can force the
# exact "python" directory; VOXTRAL_COREAI_CACHE_ROOT changes its root.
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
    mv "$entry" "$destination" && echo "    quarantined cache entry $h"
  else
    echo "    no cache entry to quarantine"
  fi
  echo "    recompiling..."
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
echo "=== pre-warming complete ==="
df -h /System/Volumes/Data | tail -1
