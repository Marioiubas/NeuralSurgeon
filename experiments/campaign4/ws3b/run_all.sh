#!/usr/bin/env bash
# Campaign IV WS3b (amendment A6): every arm in its own fresh process, sequentially. Resumable.
# Needs torchao 0.18.0 on PYTHONPATH, for example:
#   pip install --no-deps --target /some/dir torchao==0.18.0 && export TORCHAO_DIR=/some/dir
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
B=$ROOT/benchmarks/open_models/campaign4
OUT=${1:-$B/ws3b/raw}
export PYTHONPATH="${TORCHAO_DIR:?set TORCHAO_DIR to the torchao 0.18.0 install dir}${PYTHONPATH:+:$PYTHONPATH}"
for arm in S-LR-ref-s0 S-LR-w8-s0 S-LR-w8a8-s0 S-LR-bf16-s0 S-LR-w8-s1 S-LR-w8a8-s1 S-LR-bf16-s1 \
           S-LR-w8-s2 S-LR-w8a8-s2 S-LR-bf16-s2 L-R-ref L-R-w8 L-R-w8a8 L-R-bf16; do
  [ -f "$OUT/$arm.json" ] && { echo "skip $arm"; continue; }
  python eff_b.py "$arm" "$B/ws2/data" "$B/ws2/raw" "$B/ws3/raw" "$OUT"
done
