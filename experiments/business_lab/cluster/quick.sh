#!/usr/bin/env bash
# The restart rules of `bizlab work` on a real PostgreSQL, without a cluster: attempts are killed or overtaken by hand.
#   cluster/quick.sh
set -euo pipefail
cd "$(dirname "$0")/.."
. ./postgres.sh
bizlab=${BIZLAB:-target/release/bizlab}
work=$(mktemp -d); trap 'stop; rm -rf "$work"' EXIT
run=meridian-small-1; n=9
"$bizlab" tickets "$url" "$work/goals.jsonl" 1 $n small > "$work/company.json"
export BIZLAB_DATABASE="$url"
one() { "$bizlab" work "$work/goals.jsonl" $run 1 "$1" > /dev/null; }
for i in $(seq 0 $((n - 1))); do
  (
    case $((i % 3)) in
      0) timeout -s KILL "0.$((3 + i))" "$bizlab" work "$work/goals.jsonl" $run 1 "$i" > /dev/null || true ;; # killed
      1) one "$i" & old=$!; sleep 0.4 ;; # overtaken while it still works
    esac
    one "$i"
    if [ $((i % 3)) = 1 ]; then code=0; wait $old || code=$?; [ $code = 75 ] || { echo "ticket $i: $code"; exit 1; }; fi
    before=$(psql "$url" -Atc "select count(*) from events where ticket = (select ticket from events where type = 'ticket_opened' order by seq desc offset $((n - 1 - i)) limit 1)")
    one "$i" # the ticket has ended: nothing is written
    after=$(psql "$url" -Atc "select count(*) from events where ticket = (select ticket from events where type = 'ticket_opened' order by seq desc offset $((n - 1 - i)) limit 1)")
    [ "$before" = "$after" ] || { echo "ticket $i: written after the end"; exit 1; }
  ) & jobs[i]=$!
done
for j in "${jobs[@]}"; do wait "$j"; done
old=$(python3 -c "import json; print(json.load(open('$work/company.json'))['events'])")
psql "$url" -Atc "select line from events where seq > $old order by seq" > "$work/quick.jsonl"
"$bizlab" judge "$work/judge.json" 1 $n small -- "$work/quick.jsonl"
python3 - "$work" <<'P'
import json, sys
from pathlib import Path
sys.path.insert(0, "cluster")
import cluster_count
w = Path(sys.argv[1])
word = next(iter(json.loads((w / "judge.json").read_text())["runs"].values()))
tickets = [json.loads(l)["ticket"] for l in (w / "goals.jsonl").read_text().splitlines()]
c = cluster_count.count(cluster_count.log(w, "quick"), tickets)
print(json.dumps({"count": c, "judge": word}))
assert c["duplicates"] == c["unfinished"] == c["no_message"] == 0 and c["hits"] >= 6 and c["late_refused"] >= 1
assert word["violations"] == 0 and not word["wrong"] and word["calm_run_equal"]
P
