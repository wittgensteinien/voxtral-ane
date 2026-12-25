#!/bin/sh
# Wrapper de compatibilité vers export/build_assets.sh ; le code canonique est dans export/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/bash "$_ROOT/export/build_assets.sh" "$@"
