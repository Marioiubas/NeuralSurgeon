#!/usr/bin/env bash
# Campaign IV WS3d (amendment A12): each arm in its own fresh process, sequentially. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
B=$ROOT/benchmarks/open_models/campaign4
OUT=${1:-$B/ws3d/raw}
for arm in L-LR-bf16-s0 L-R-bf16 S-LR-bf16-s0 L-LR-bf16-s1 L-LR-bf16-s2; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_d.py "$arm" "$B/ws3d/data" "$B/ws2/raw" "$B/ws3b/raw" "$B/ws3c/raw" "$OUT"
done
