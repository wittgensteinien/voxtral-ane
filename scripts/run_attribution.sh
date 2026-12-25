#!/bin/sh
# Wrapper de compatibilité vers eval/run_attribution.sh ; le code canonique est dans eval/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/zsh "$_ROOT/eval/run_attribution.sh" "$@"
