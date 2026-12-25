#!/bin/sh
# Wrapper de compatibilité vers tools/ane_prewarm.sh ; le code canonique est dans tools/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/zsh "$_ROOT/tools/ane_prewarm.sh" "$@"
