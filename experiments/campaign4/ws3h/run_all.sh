#!/usr/bin/env bash
# Campaign IV WS3h (amendment A16): the test arms, each in its own process, sequentially. Resumable.
# Thresholds must already be calibrated on WS3g and committed.
set -euo pipefail
cd "$(dirname "$0")"
B=../../../benchmarks/open_models/campaign4
OUT=${1:-$B/ws3h/raw}
DATA=${2:-$B/ws3h/data}
ADAPTERS=${3:-$B/ws3c/raw}
THR=${4:-$B/ws3h/thresholds.json}
[ -f "$THR" ] || { echo "no thresholds"; exit 1; }
for arm in N P F; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_h.py "$arm" "$DATA" - "$ADAPTERS" "$OUT"
done
