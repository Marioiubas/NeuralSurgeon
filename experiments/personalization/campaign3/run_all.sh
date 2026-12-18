#!/usr/bin/env bash
# Campaign III driver: starts every stage that has not finished, at most two at a time
# (2 threads each, 4 cores). Safe to re-run after a restart: finished stages are skipped
# (their JSON has "seconds_total"); the scripts resume from their own caches/checkpoints.
#
#   bash experiments/personalization/campaign3/run_all.sh        # from the repo root
set -u
D=benchmarks/open_models/personalization/2026-12-17-campaign3
C=experiments/personalization/campaign3
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
M15=Qwen/Qwen2.5-1.5B-Instruct
R15=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
mkdir -p "$D"/ws2 "$D"/ws3 "$D"/ws4 "$D"/ws5 "$D"/replication

done_() { python -c "import json,sys; sys.exit(0 if 'seconds_total' in json.load(open('$1')) else 1)" 2>/dev/null; }
running() { ps -eo args= | grep -vF "grep" | grep -qF -- "$*"; }  # exact command line
running_re() { pgrep -f -- "$1" >/dev/null; }  # regex over running commands

stage() {  # name, json, log, command...
  local name=$1 json=$2 log=$3; shift 3
  if done_ "$json"; then echo "done     $name"; return 0; fi
  if running "$@"; then echo "running  $name"; return 0; fi
  echo "start    $name"
  nohup "$@" >>"$log" 2>&1 &
}

slots() { pgrep -fc "$C/(steer3|surgery3|patching|compare_facts|compare_extract)\.py" || true; }

# order matters: WS5 facts needs WS4's artifacts; replication last
queue=(ws3 ws4 ws2 ws5x ws5f rep_s rep_f rep_e)
for q in "${queue[@]}"; do
  [ "$(slots)" -ge 2 ] && { echo "waiting  $q (2 jobs running)"; continue; }
  case $q in
    ws3) stage ws3 $D/ws3/steering_qwen05b.json $D/ws3/steering_qwen05b.log \
           python -u $C/steer3.py $D/data $D/ws3/steering_qwen05b.json --threads 2 \
           --reuse-calibration $D/ws3/run1_crashed_steering_qwen05b.json ;;
    ws4) stage ws4 $D/ws4/surgery.json $D/ws4/surgery.log python -u $C/surgery3.py $D/data $D/ws4 --threads 2 ;;
    ws2) stage ws2 $D/ws2/patching.json $D/ws2/patching.log python -u $C/patching.py $D/data $D/ws2/patching.json --threads 2 ;;
    ws5x) stage ws5-extract $D/ws5/extract_qwen05b.json $D/ws5/extract.log \
           python -u $C/compare_extract.py $D/data $D/ws5/extract_qwen05b.json --threads 2 ;;
    ws5f) done_ $D/ws4/surgery.json || { echo "blocked  ws5-facts (needs WS4)"; continue; }
          stage ws5-facts $D/ws5/facts_qwen05b.json $D/ws5/facts.log \
           python -u $C/compare_facts.py $D/data $D/ws4 $D/ws5/facts_qwen05b.json --threads 2 \
           --first 25 ;;  # amendment 6: WS4 edits cover the first 25 test facts
    rep_s) running_re "replication/ws4|facts_qwen15b" && { echo "waiting  rep-steer (one 1.5B job at a time)"; continue; }
           stage rep-steer $D/replication/steering_qwen15b.json $D/replication/steering.log \
           python -u $C/steer3.py $D/data $D/replication/steering_qwen15b.json --threads 2 --arms replication \
           --layers 9 14 19 --model $M15 --revision $R15 ;;
    rep_e) running_re "qwen15b" && { echo "waiting  rep-edit (one 1.5B job at a time)"; continue; }
           stage rep-edit $D/replication/ws4/surgery.json $D/replication/surgery.log \
           python -u $C/surgery3.py $D/data $D/replication/ws4 --threads 2 --replication \
           --model $M15 --revision $R15 ;;
    rep_f) running_re "qwen15b|replication/ws4" && { echo "waiting  rep-facts (one 1.5B job at a time)"; continue; }
           stage rep-facts $D/replication/facts_qwen15b.json $D/replication/facts.log \
           python -u $C/compare_facts.py $D/data $D/replication/none $D/replication/facts_qwen15b.json --threads 2 \
           --first 10 --no-lora --model $M15 --revision $R15 ;;
  esac
  sleep 2
done
