#!/usr/bin/env bash
# Campaign IV WS3i (amendment A17): each arm in its own process, sequentially. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
B=../../../benchmarks/open_models/campaign4
OUT=${1:-$B/ws3i/raw}
ADAPTERS=${2:-$B/ws3c/raw}
for arm in OG OA OS; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_i.py "$arm" "$B/ws3g/data" "$B/ws3g/raw" "$ADAPTERS" "$OUT"
done
