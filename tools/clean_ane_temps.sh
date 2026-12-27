#!/bin/bash
# Cleans up leaked ANE/MPSGraph compilation temp directories (never deleted by the
# runtime, ~1.5 GB per compilation, even after processes exit or crash).
# Deletes ONLY directories whose PID no longer exists (unless --all is passed).
#
# Usage: tools/clean_ane_temps.sh [--all]
#   (no argument) : delete temp dirs from dead processes
#   --all         : delete ALL temp dirs (no ANE process must be running)
set -u

removed=0
found=0
SCAN_ROOT=${VOXTRAL_MPSGRAPH_ROOT:-/var/folders}
# The temp directory hash varies across sessions: iterate over ALL matching
# MPSGraph directories, not just the first one found.
while IFS= read -r T; do
  [ -d "$T" ] || continue
  found=$((found+1))
  if [ "${1:-}" = "--all" ]; then
    for d in "$T"/mpsgraph-*; do
      [ -e "$d" ] || continue
      rm -rf "$d"
      removed=$((removed+1))
    done
  else
    for d in "$T"/mpsgraph-*; do
      [ -e "$d" ] || continue
      # Extract PID from mpsgraph-<pid>-*; if the name is unexpected (no numeric PID),
      # leave it untouched.
      pid=$(basename "$d" | sed -n 's/^mpsgraph-\([0-9][0-9]*\)-.*/\1/p')
      [ -n "$pid" ] || continue
      if ! kill -0 "$pid" 2>/dev/null; then
        rm -rf "$d"
        removed=$((removed+1))
      fi
    done
  fi
done < <(find "$SCAN_ROOT" -maxdepth 5 -type d -name "com.apple.MetalPerformanceShadersGraph" 2>/dev/null)

if [ "$found" -eq 0 ]; then
  echo "MPSGraph directory not found"
  exit 0
fi
echo "cleaned (directories=$found removed=$removed); disk space:"
# macOS Data volume; fall back to / if absent (portability).
DATA_VOLUME=/System/Volumes/Data
[ -d "$DATA_VOLUME" ] || DATA_VOLUME=/
df -h "$DATA_VOLUME" | tail -1
