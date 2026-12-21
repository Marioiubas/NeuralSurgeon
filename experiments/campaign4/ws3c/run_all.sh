#!/usr/bin/env bash
# Campaign IV WS3c (amendment A11): every arm in its own fresh process, sequentially. Resumable.
# Confirmatory arms (seed 0 and the re-timed bf16 arms) run first.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
B=$ROOT/benchmarks/open_models/campaign4
OUT=${1:-$B/ws3c/raw}
for arm in train-s0 L-LR-s0 L-LR-bf16-s0 S-LR-bf16-s0 L-R-bf16 \
           train-s1 L-LR-s1 L-LR-bf16-s1 train-s2 L-LR-s2 L-LR-bf16-s2; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_c.py "$arm" "$B/ws2/data" "$B/ws2/raw" "$B/ws3b/raw" "$OUT"
done
