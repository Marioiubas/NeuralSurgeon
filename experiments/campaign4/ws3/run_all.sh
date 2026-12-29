#!/usr/bin/env bash
# Campaign IV WS3 (amendment A4): every arm in its own fresh process, sequentially. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
DATA=$ROOT/benchmarks/open_models/campaign4/ws2/data
WS2RAW=$ROOT/benchmarks/open_models/campaign4/ws2/raw
OUT=${1:-$ROOT/benchmarks/open_models/campaign4/ws3/raw}
for arm in det S-R S-LR-s0 S-LR-s1 S-LR-s2 S-LR-q-s0 S-LR-q-s1 S-LR-q-s2 L-R L-R-q S-LR-qc-s0 L-R-qc; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff.py "$arm" "$DATA" "$WS2RAW" "$OUT"
done
