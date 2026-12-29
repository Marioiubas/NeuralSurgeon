#!/usr/bin/env bash
# Campaign IV WS3f (amendment A14): each arm in its own fresh process, sequentially. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
B=$ROOT/benchmarks/open_models/campaign4
DATA=${2:-$B/ws3f/data}
OUT=${1:-$B/ws3f/raw}
ADAPTERS=${3:-$B/ws3c/raw}
for arm in RC RN R8 RG PN; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_f.py "$arm" "$DATA" "$B/ws3b/raw" "$ADAPTERS" "$OUT"
done
