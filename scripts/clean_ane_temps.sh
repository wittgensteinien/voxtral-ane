#!/bin/sh
# Wrapper de compatibilité vers tools/clean_ane_temps.sh ; le code canonique est dans tools/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/bash "$_ROOT/tools/clean_ane_temps.sh" "$@"
