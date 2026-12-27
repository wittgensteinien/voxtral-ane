#!/bin/bash
# Prepares and runs the Voxtral HF MPS FP16 vs ANE benchmark on macOS.
# Run in an interactive terminal: sudo may prompt for the password locally in
# THIS terminal. No password is ever read, stored, or printed by this script.
# The keepalive only calls `sudo -n true` and is terminated on exit.
#
# Usage from the project root (or from any directory):
#   bash tools/run_release_benchmark.sh                 # resume missing HF + ANE (diagnostic)
#   bash tools/run_release_benchmark.sh --full          # 9 children from scratch
#   bash tools/run_release_benchmark.sh --probe-only    # environment + preflight + sudo probe
#   bash tools/run_release_benchmark.sh --preflight-only # no sudo, no model
set -euo pipefail

MODE=resume
STOP_AFTER_PREFLIGHT=0
STOP_AFTER_PROBE=0

usage() {
  cat <<'EOF'
Usage: bash tools/run_release_benchmark.sh [--resume|--full] [--probe-only|--preflight-only]

  --resume           Reuse compatible JSON files (default). The summary is
                     DIAGNOSTIC and release_metrics_complete stays false.
  --full             Re-run all 9 children from scratch; overwrite JSON files as runs complete.
  --probe-only       Stop after the powermetrics probe, without running the benchmark.
  --preflight-only   Stop after swap/CPU/process checks, with no sudo or model load.
  -h, --help         Show this help message.

Optional environment variables:
  VOXTRAL_PYTHON              Python from the validated Core AI venv.
  VOXTRAL_COREAI_MODELS_DIR   Persistent apple/coreai-models checkout.
  VOXTRAL_WORK_DIR            Temporary directory (default: /tmp).
  VOXTRAL_VALIDATION_DIR      Validation manifest and WAV files.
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
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$STOP_AFTER_PROBE" -eq 1 && "$STOP_AFTER_PREFLIGHT" -eq 1 ]]; then
  echo "--probe-only and --preflight-only are mutually exclusive." >&2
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
  echo "ERROR: $*" >&2
  exit 2
}

[[ "$(uname -s)" == "Darwin" ]] || fail "this wrapper requires macOS."
[[ -x "$PY" ]] || fail "Python not found or not executable: $PY"
[[ -d "$COREAI_CHECKOUT/python/src/coreai_models" ]] || \
  fail "coreai-models checkout not found: $COREAI_CHECKOUT"
[[ -f "$BENCH" ]] || fail "benchmark not found: $BENCH"
[[ -f "$VOXTRAL_VALIDATION_DIR/manifest.json" ]] || \
  fail "validation manifest not found: $VOXTRAL_VALIDATION_DIR/manifest.json"

printf '\n=== 1/7 Python environment ===\n'
"$PY" -B - <<'PY'
import sys
from importlib.metadata import version

if sys.version_info < (3, 11):
    raise SystemExit("Python >= 3.11 required (process_group=0 to preserve the sudo TTY).")
import coreai  # noqa: F401
import coreai_models  # noqa: F401
import torch
import transformers

print("Python", sys.version.split()[0])
for name in ("torch", "transformers", "coreai-core", "coreai-torch", "coreai-opt"):
    print(f"{name}=={version(name)}")
PY

printf '\n=== 2/7 Safe cleanup of MPSGraph temp dirs ===\n'
# Without --all: only temp dirs whose PID is dead are removed.
bash "$ROOT/tools/clean_ane_temps.sh"

# Bash 3.2 + set -u rejects expanding an empty array. A function
# avoids this pitfall in --full mode, without arrays or conditional expansion.
run_bench() {
  if [[ "$MODE" == "resume" ]]; then
    "$PY" -B "$BENCH" --resume "$@"
  else
    "$PY" -B "$BENCH" "$@"
  fi
}

printf '\n=== 3/7 Dry-run and assets ===\n'
run_bench --dry-run

printf '\n=== 4/7 Preflight swap / CPU idle / processes ===\n'
"$PY" -B "$BENCH" --preflight-only
if [[ "$STOP_AFTER_PREFLIGHT" -eq 1 ]]; then
  echo "Preflight complete; no sudo, no model loaded."
  exit 0
fi

printf '\n=== 5/7 Sudo in this terminal ===\n'
if ! sudo -n true 2>/dev/null; then
  echo "Sudo authentication requested here, in this interactive terminal."
  sudo -v
fi
sudo -n true

printf '\n=== 6/7 Powermetrics sample (no model) ===\n'
"$PY" -B "$BENCH" --powermetrics-probe
if [[ "$STOP_AFTER_PROBE" -eq 1 ]]; then
  echo "Probe complete; no benchmark started."
  exit 0
fi

# Prevent sudo timestamp expiration during long child runs. This subshell
# only runs `sudo -n true`: it can never prompt for a password.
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

printf '\n=== 7/7 Strictly sequential campaign ===\n'
if [[ "$MODE" == "resume" ]]; then
  cat <<'EOF'
RESUME MODE: existing HF JSON files will be validated and reused.
Their older powermetrics capture is invalid: the summary will therefore be
EXPLICITLY diagnostic/incomplete, even if all six ANE measurements succeed.
For a release candidate with no mixed campaigns, use --full.
EOF
else
  echo "FULL MODE: all 9 children will be recomputed, without reusing JSON files."
fi

set +e
run_bench --powermetrics
STATUS=$?
set -e

printf '\n=== Post-campaign cleanup ===\n'
if ! bash "$ROOT/tools/clean_ane_temps.sh"; then
  echo "Warning: partial MPSGraph cleanup; see message above." >&2
fi
if [[ -f "$ROOT/benchmarks/release/gpu-vs-ane-v5/summary.md" ]]; then
  echo "Summary: $ROOT/benchmarks/release/gpu-vs-ane-v5/summary.md"
fi
exit "$STATUS"
