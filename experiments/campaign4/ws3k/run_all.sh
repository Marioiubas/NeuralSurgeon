#!/usr/bin/env bash
# Campaign IV WS3k (amendment A20): one generation pass. Resumable.
set -euo pipefail
cd "$(dirname "$0")"
B=../../../benchmarks/open_models/campaign4
OUT=${1:-$B/ws3k/raw}
DATA=${2:-$B/ws3k/data}
ADAPTERS=${3:-$B/ws3c/raw}
[ -f "$OUT/N.json" ] && { echo "skip N"; exit 0; }
python eff_k.py N "$DATA" - "$ADAPTERS" "$OUT"
