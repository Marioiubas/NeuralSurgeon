#!/usr/bin/env bash
# Campaign IV WS2: every arm, sequentially, on CPU. Resumable: finished arms are skipped.
set -euo pipefail
cd "$(dirname "$0")/../../.."
B=benchmarks/open_models/campaign4/ws2
R=experiments/campaign4/ws2/run.py
[ -f $B/raw/retrieval.json ] && [ -f $B/raw/base_checks.json ] || python $R untrained $B/data $B/raw
for kind in retrieval plain; do
  for seed in 0 1 2; do
    name=$([ $kind = retrieval ] && echo "lora+retrieval-s$seed" || echo "lora-s$seed")
    [ -f $B/raw/$name.json ] || python $R lora $B/data $B/raw --kind $kind --seed $seed
  done
done
echo ALL_DONE
