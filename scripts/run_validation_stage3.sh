#!/bin/sh
# Wrapper de compatibilité vers eval/run_validation_stage3.sh ; le code canonique est dans eval/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/zsh "$_ROOT/eval/run_validation_stage3.sh" "$@"
