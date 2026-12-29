#!/usr/bin/env bash
# The evaluator's word on every run in OUT.
#   cut/marks.sh OUT MARKS SEED TICKETS
set -euo pipefail
logs=$(ls "$1"/*.jsonl | grep -E '/[^./]*\.jsonl$' | grep -vE '/(goals|cards)\.jsonl$')
"${BIZLAB:?}" marks "$2" "$3" "$4" -- $logs
