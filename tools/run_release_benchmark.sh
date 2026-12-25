#!/bin/bash
# Prépare et lance le benchmark Voxtral HF MPS FP16 vs ANE sur macOS.
# À exécuter dans un terminal interactif : sudo peut demander le mot de passe
# localement dans CE terminal. Aucun mot de passe n'est lu, stocké ou affiché
# par ce script. Le keepalive utilise uniquement `sudo -n true` et est tué à la sortie.
#
# Usage depuis la racine du projet (ou depuis n'importe quel répertoire) :
#   bash tools/run_release_benchmark.sh                 # reprise HF + ANE manquants (diagnostic)
#   bash tools/run_release_benchmark.sh --full          # 9 enfants depuis zéro
#   bash tools/run_release_benchmark.sh --probe-only    # environnement + pré-vol + sonde sudo
#   bash tools/run_release_benchmark.sh --preflight-only # sans sudo ni modèle
set -euo pipefail

MODE=resume
STOP_AFTER_PREFLIGHT=0
STOP_AFTER_PROBE=0

usage() {
  cat <<'EOF'
Usage : bash tools/run_release_benchmark.sh [--resume|--full] [--probe-only|--preflight-only]

  --resume           Réutilise les JSON compatibles (défaut). Le résumé est
                     DIAGNOSTIC et release_metrics_complete reste false.
  --full             Relance les 9 enfants sans reprise ; remplace les JSON au fil des runs.
  --probe-only       S'arrête après la sonde powermetrics, sans benchmark.
  --preflight-only   S'arrête après swap/CPU/processus, sans sudo ni modèle.
  -h, --help         Affiche cette aide.

Variables optionnelles :
  VOXTRAL_PYTHON              Python du venv Core AI validé.
  VOXTRAL_COREAI_MODELS_DIR   Checkout persistant apple/coreai-models.
  VOXTRAL_WORK_DIR            Temporaires (défaut : /tmp).
  VOXTRAL_VALIDATION_DIR      Manifeste et WAV de validation.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume)
      MODE=resume
      ;;
    --full)
      MODE=full
      ;;
    --probe-only)
      STOP_AFTER_PROBE=1
      ;;
    --preflight-only)
      STOP_AFTER_PREFLIGHT=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Option inconnue : $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$STOP_AFTER_PROBE" -eq 1 && "$STOP_AFTER_PREFLIGHT" -eq 1 ]]; then
  echo "--probe-only et --preflight-only sont mutuellement exclus." >&2
  exit 2
fi

ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BENCH="$ROOT/eval/bench_gpu_vs_ane.py"
if [[ -z "${VOXTRAL_PYTHON:-}" ]]; then
  PY="$HOME/.local/share/coreai-models/.venv/bin/python"
else
  PY=$VOXTRAL_PYTHON
fi
if [[ -z "${VOXTRAL_COREAI_MODELS_DIR:-}" ]]; then
  COREAI_CHECKOUT="$HOME/.local/share/coreai-models"
else
  COREAI_CHECKOUT=$VOXTRAL_COREAI_MODELS_DIR
fi
if [[ -z "${VOXTRAL_WORK_DIR:-}" ]]; then
  VOXTRAL_WORK_DIR=/tmp
fi
if [[ -z "${VOXTRAL_VALIDATION_DIR:-}" ]]; then
  VOXTRAL_VALIDATION_DIR="$HOME/.local/share/voxtral-validation"
fi

export PYTHONPATH="$ROOT:$COREAI_CHECKOUT/python/src${PYTHONPATH:+:$PYTHONPATH}"
export VOXTRAL_WORK_DIR
export VOXTRAL_VALIDATION_DIR
export USE_OS_COREAI=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

KEEPALIVE_PID=""
cleanup() {
  status=$?
  trap - EXIT
  if [[ -n "$KEEPALIVE_PID" ]]; then
    kill "$KEEPALIVE_PID" 2>/dev/null || true
    wait "$KEEPALIVE_PID" 2>/dev/null || true
  fi
  exit "$status"
}
trap cleanup EXIT

fail() {
  echo "ERREUR : $*" >&2
  exit 2
}

[[ "$(uname -s)" == "Darwin" ]] || fail "ce wrapper exige macOS."
[[ -x "$PY" ]] || fail "Python introuvable ou non exécutable : $PY"
[[ -d "$COREAI_CHECKOUT/python/src/coreai_models" ]] || \
  fail "checkout coreai-models introuvable : $COREAI_CHECKOUT"
[[ -f "$BENCH" ]] || fail "benchmark introuvable : $BENCH"
[[ -f "$VOXTRAL_VALIDATION_DIR/manifest.json" ]] || \
  fail "manifeste de validation introuvable : $VOXTRAL_VALIDATION_DIR/manifest.json"

printf '\n=== 1/7 Environnement Python ===\n'
"$PY" -B - <<'PY'
import sys
from importlib.metadata import version

if sys.version_info < (3, 11):
    raise SystemExit("Python >= 3.11 requis (process_group=0 pour préserver le TTY sudo).")
import coreai  # noqa: F401
import coreai_models  # noqa: F401
import torch
import transformers

print("Python", sys.version.split()[0])
for name in ("torch", "transformers", "coreai-core", "coreai-torch", "coreai-opt"):
    print(f"{name}=={version(name)}")
PY

printf '\n=== 2/7 Nettoyage sûr des temporaires MPSGraph ===\n'
# Sans --all : seuls les temporaires dont le PID est mort sont supprimés.
bash "$ROOT/tools/clean_ane_temps.sh"

# Bash 3.2 + set -u rejette l'expansion d'un tableau vide. Une fonction
# évite ce piège en mode --full, sans tableau ni expansion conditionnelle.
run_bench() {
  if [[ "$MODE" == "resume" ]]; then
    "$PY" -B "$BENCH" --resume "$@"
  else
    "$PY" -B "$BENCH" "$@"
  fi
}

printf '\n=== 3/7 Dry-run et assets ===\n'
run_bench --dry-run

printf '\n=== 4/7 Pré-vol swap / CPU idle / processus ===\n'
"$PY" -B "$BENCH" --preflight-only
if [[ "$STOP_AFTER_PREFLIGHT" -eq 1 ]]; then
  echo "Pré-vol terminé ; aucun sudo, aucun modèle chargé."
  exit 0
fi

printf '\n=== 5/7 Sudo dans ce terminal ===\n'
if ! sudo -n true 2>/dev/null; then
  echo "Authentification sudo demandée ici, dans ce terminal interactif."
  sudo -v
fi
sudo -n true

printf '\n=== 6/7 Échantillon powermetrics (aucun modèle) ===\n'
"$PY" -B "$BENCH" --powermetrics-probe
if [[ "$STOP_AFTER_PROBE" -eq 1 ]]; then
  echo "Sonde terminée ; aucun benchmark lancé."
  exit 0
fi

# Empêche l'expiration du timestamp pendant les longs enfants. Le sous-shell
# ne sait faire que `sudo -n true` : il ne peut jamais demander de mot de passe.
(
  sleep_pid=""
  trap '[ -z "$sleep_pid" ] || kill "$sleep_pid" 2>/dev/null; exit 0' TERM INT
  while sudo -n true 2>/dev/null; do
    sleep 60 &
    sleep_pid=$!
    wait "$sleep_pid" 2>/dev/null || true
  done
) &
KEEPALIVE_PID=$!

printf '\n=== 7/7 Campagne strictement séquentielle ===\n'
if [[ "$MODE" == "resume" ]]; then
  cat <<'EOF'
MODE REPRISE : les JSON HF existants seront validés puis réutilisés.
Leur ancienne capture powermetrics est invalide : le résumé sera donc
EXPLICITEMENT diagnostique/incomplet, même si les six mesures ANE réussissent.
Pour une candidate release sans mélange de campagnes, utiliser --full.
EOF
else
  echo "MODE FULL : les 9 enfants seront recalculés, sans réutilisation des JSON."
fi

set +e
run_bench --powermetrics
STATUS=$?
set -e

printf '\n=== Nettoyage post-campagne ===\n'
if ! bash "$ROOT/tools/clean_ane_temps.sh"; then
  echo "Avertissement : nettoyage MPSGraph partiel ; voir le message ci-dessus." >&2
fi
if [[ -f "$ROOT/benchmarks/release/gpu-vs-ane-v5/summary.md" ]]; then
  echo "Résumé : $ROOT/benchmarks/release/gpu-vs-ane-v5/summary.md"
fi
exit "$STATUS"
