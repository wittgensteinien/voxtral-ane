#!/bin/zsh
# Remise en état après redémarrage : les répertoires temporaires sont effacés au boot
# sur macOS. Vérifie le venv coreai (VOXTRAL_PYTHON, à pointer vers un venv PERSISTANT,
# hors répertoire temporaire), restaure les données de validation dans validation_dir()
# depuis une copie persistante, nettoie les temporaires de compilation fuités, puis
# vérifie que l'ANE répond de nouveau.
#
# Usage : zsh tools/post_reboot_setup.sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PY=${VOXTRAL_PYTHON:-python3}
export PATH="$(dirname "$PY"):$PATH"
export USE_OS_COREAI=1
export PYTHONUNBUFFERED=1

echo "=== 1. venv coreai ==="
if [ -z "${VOXTRAL_PYTHON:-}" ]; then
  echo "VOXTRAL_PYTHON non défini : python3 du système utilisé."
  echo "Pointez VOXTRAL_PYTHON vers le python d'un venv coreai persistant."
fi
"$PY" -c "import torch, coreai; print('torch', torch.__version__)"

echo "=== 2. données de validation (validation_dir) ==="
VAL_DIR=$("$PY" -c 'from tools.paths import validation_dir; print(validation_dir())')
# Copie persistante des données de validation (surchargeable via VOXTRAL_VALIDATION_BACKUP).
BACKUP=${VOXTRAL_VALIDATION_BACKUP:-"$HOME/.local/share/voxtral-validation"}
if [ -e "$VAL_DIR" ] || [ -L "$VAL_DIR" ]; then
  echo "déjà présent : $VAL_DIR"
elif [ -d "$BACKUP" ]; then
  mkdir -p "$(dirname "$VAL_DIR")"
  ln -s "$BACKUP" "$VAL_DIR" && echo "lien $VAL_DIR -> $BACKUP"
else
  echo "pas de copie persistante ($BACKUP) : données à régénérer si besoin"
fi
ls -ld "$VAL_DIR" 2>/dev/null

echo "=== 3. nettoyage des temporaires de compilation fuités ==="
bash "$ROOT/tools/clean_ane_temps.sh"

echo "=== 4. sonde ANE (lm_head puis un chunk pal4) ==="
ASSETS_DIR="$ROOT/assets/ane"   # DEFAULT_ANE_ASSETS_DIR (tools/paths.py)
"$PY" "$ROOT/tools/ane_load_probe.py" "$ASSETS_DIR/lmhead/lmhead.aimodel" lm_head 2>&1 | tail -1
"$PY" "$ROOT/tools/ane_load_probe.py" "$ASSETS_DIR/pal4/chunk0/decoder.aimodel" extend_512_8 2>&1 | tail -1

echo "=== 5. espace disque ==="
df -h /System/Volumes/Data | tail -1
echo "Si les deux sondes affichent OK, l'ANE est de nouveau utilisable."
echo "Penser à relancer tools/clean_ane_temps.sh entre les campagnes (~1,5 Go fuite par compilation)."
