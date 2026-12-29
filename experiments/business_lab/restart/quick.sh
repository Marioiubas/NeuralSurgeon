#!/usr/bin/env bash
# The notebook on a real PostgreSQL, without a model and without a cluster: parts A and B of B6B_REGISTRATION.md at a
# small size, played by the script. $BIZLAB_PLANTED is the build with planted faults.
#   restart/quick.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export BIZLAB=${BIZLAB:-$PWD/target/release/bizlab} BIZLAB_PLANTED=${BIZLAB_PLANTED:-$PWD/target/planted/release/bizlab}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
runs=calm-0-none-dead
for arm in notebook forget; do
  for step in 2 4; do for place in answer-stored command-given results-stored; do for mode in dead back; do
    runs+=" $arm-$step-$place-$mode"
  done; done; done
done
python3 restart/restart_a.py "$work/a" 1 12 small -- $runs K3-4-command-given-dead K4-2-command-given-back > "$work/log" 2>&1 ||
  { cat "$work/log"; exit 1; }
"$BIZLAB" marks "$work/a.marks.json" 1 12 small -- $(ls "$work"/a/*.jsonl | grep -E '/[^.]*\.jsonl$' | grep -vE 'goals|cards')
python3 restart/restart_count.py a "$work/a" "$work/a.marks.json" > "$work/a.json"
python3 restart/restart_b.py prepare "$work/b" 1 12 4 2 small
python3 restart/restart_b.py play "$work/b" script calm forget notebook > "$work/log"
python3 restart/restart_count.py split "$work/b" "$work/logs"
"$BIZLAB" marks "$work/b.marks.json" 1 12 small -- "$work"/logs/*.jsonl
python3 restart/restart_count.py b "$work/b" "$work/b.marks.json" > "$work/b.json"
python3 restart/restart_recount.py a "$work/a" "$work/a.json" > /dev/null
python3 - "$work" <<'P'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{x}.json")) for x in "ab")
b = b["script"]
print(json.dumps({"a": a["passed"], "a_repeated": a["different_tickets_with_a_repeated_effect"], "b": b["valid"], "b_repeats": b["repeats"]}))
assert a["passed"]["A1"] and a["passed"]["A2"] and a["passed"]["A5"]
assert a["arms"]["notebook"]["entries_refused"] > 0 and a["arms"]["notebook"]["late_entries_found"] == 0
assert a["different_tickets_with_a_repeated_effect"]["forget"] >= 1
assert all(b["valid"].values()) and b["repeats"]["more"] >= 1 and b["repeats"]["less"] == 0
P
