#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${VOXTRAL_PYTHON:-$ROOT/env/bin/python}"
BINARY="$ROOT/eval/parakeet_ane_bench/.build/release/ParakeetAneBench"

if [[ ! -x "$BINARY" ]]; then
  echo "Building ParakeetAneBench release binary..."
  swift build --package-path "$ROOT/eval/parakeet_ane_bench" -c release
fi

echo "Authenticating sudo for powermetrics (takes ~35s total for all 3 v5 clips + 40 FLEURS clips)..."
sudo -v

# Keep sudo timestamp alive while benchmark runs.
(
  while true; do
    sleep 20
    sudo -n true 2>/dev/null || exit 0
  done
) &
KEEPALIVE_PID=$!
trap 'kill "$KEEPALIVE_PID" 2>/dev/null || true' EXIT

"$PYTHON" "$ROOT/eval/bench_parakeet_vs_voxtral.py" --powermetrics "$@"

if command -v uv >/dev/null 2>&1; then
  echo "Generating comparison charts..."
  uv run --no-project --with matplotlib "$ROOT/tools/plot_parakeet_vs_voxtral.py"
fi
