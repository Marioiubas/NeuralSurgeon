#!/usr/bin/env bash
# Part A of B6C_REGISTRATION.md: four clusters at the same time, each in a network of its own.
#   cut/run_a.sh OUT PLAN SEED TICKETS
# Needs root, $BIZLAB, $BIZLAB_PLANTED and $CMESH_BIN. What is already in OUT is not played again.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 plan=$2 seed=$3 tickets=$4
mkdir -p "$out"
for lane in 0 1 2 3; do
  # The runs with the longest failures (X4) and K5 are spread over the lanes.
  runs=$(python3 - "$plan" $lane <<'P'
import json, sys
plan = json.load(open(sys.argv[1]))
seconds = {"X1": 22, "X2": 21, "X3": 21, "X4": 33, "X5": 6}
load, mine = [0] * 4, [[] for _ in range(4)]
for name in sorted(plan, key=lambda n: -sum(seconds[r["failure"]] for r in plan[n]) * (3 if n == "K5" else 1)):
    lane = load.index(min(load))
    mine[lane].append(name)
    load[lane] += sum(seconds[r["failure"]] for r in plan[name]) * (3 if name == "K5" else 1)
print(*mine[int(sys.argv[2])])
P
  )
  unshare -n python3 cut/cut_run.py "$out" "$plan" "$seed" "$tickets" -- $runs > "$out/lane-$lane.log" 2>&1 & lanes[lane]=$!
  sleep 1
done
code=0
for p in "${lanes[@]}"; do wait "$p" || code=1; done
exit $code
