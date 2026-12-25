#!/bin/sh
# Wrapper de compatibilité vers tools/post_reboot_setup.sh ; le code canonique est dans tools/.
_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec /bin/zsh "$_ROOT/tools/post_reboot_setup.sh" "$@"
