#!/bin/bash
# Nettoie les temporaires de compilation ANE/MPSGraph fuités (jamais supprimés par le runtime,
# ~1,5 Go par compilation, même après les process terminés ou plantés).
# Ne supprime QUE les répertoires dont le PID n'existe plus (sauf --all).
#
# Usage : tools/clean_ane_temps.sh [--all]
#   (sans argument) : supprime les temporaires des process morts
#   --all           : supprime TOUS les temporaires (aucun process ANE ne doit tourner)
set -u

removed=0
found=0
SCAN_ROOT=${VOXTRAL_MPSGRAPH_ROOT:-/var/folders}
# Le hash du répertoire temporaire varie selon les sessions : on parcourt TOUS les
# répertoires MPSGraph pertinents, pas seulement le premier trouvé.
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
      # PID extrait du nom mpsgraph-<pid>-* ; nom inattendu (pas de PID numérique)
      # => on n'y touche pas.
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
  echo "répertoire MPSGraph introuvable"
  exit 0
fi
echo "nettoyé (répertoires=$found removed=$removed) ; espace disque :"
# Volume de données macOS ; repli sur / si absent (portabilité).
DATA_VOLUME=/System/Volumes/Data
[ -d "$DATA_VOLUME" ] || DATA_VOLUME=/
df -h "$DATA_VOLUME" | tail -1
