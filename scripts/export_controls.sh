#!/bin/sh
# Wrapper de compatibilité vers export/export_controls.sh ; le code canonique est dans export/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/zsh "$_ROOT/export/export_controls.sh" "$@"
