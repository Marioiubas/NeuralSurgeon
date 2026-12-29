#!/usr/bin/env bash
# Campaign IV WS3g (amendment A15): each arm in its own fresh process, sequentially. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
B=$ROOT/benchmarks/open_models/campaign4
OUT=${1:-$B/ws3g/raw}
DATA=${2:-$B/ws3g/data}
ADAPTERS=${3:-$B/ws3c/raw}
for arm in T TA E H HR O; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_g.py "$arm" "$DATA" "$ADAPTERS" "$OUT"
done
