#!/usr/bin/env bash
# Runs the checks of B4_REGISTRATION.md, sections 1 to 3, as changed by G3 to G7 of B4B_REGISTRATION.md,
# without a network.
# usage: run_b4.sh <new output directory> <seed> [quick]
#        run_b4.sh scenarios <new output directory> <seed> [quick]     writes them, plays nothing
set -euo pipefail
cd "$(dirname "$0")"
only=""; if [ "${1:-}" = scenarios ]; then only=1; shift; fi
out=$(realpath -m "${1:?usage: run_b4.sh [scenarios] <new output directory> <seed> [quick]}")
seed=${2:?a seed}; mode=${3:-}
[ ! -e "$out" ] || { echo "$out exists; results are never overwritten" >&2; exit 2; }
target=${CARGO_TARGET_DIR:-target}
if [ "$mode" = quick ]; then size=(quick) company=(small); else size=() company=(); fi

cargo build --release --locked -p bizlab-cli
bin=$target/release/bizlab; planted=$target/planted/release/bizlab
mkdir -p "$out"
if [ -n "$only" ]; then
    "$bin" scenarios "$out" "$seed" "${size[@]}"
    (cd "$out" && sha256sum ./*.scenarios.jsonl > SCENARIOS.sha256 && cat SCENARIOS.sha256)
    exit
fi
cargo build --release --locked -p bizlab-cli --features planted-bugs --target-dir "$target/planted"
. ./postgres.sh
offline sh -c 'cat /proc/net/dev; echo; cat /proc/net/route' > "$out/network.txt"

status=0
# First and alone, because its random kills are timed.
offline "$bin" crashes "$out" "$url" "$seed" "${size[@]}" || status=1
offline "$bin" company "$out/company" "$url" "$seed" "${company[@]}" & one=$!
offline "$bin" attacks "$out" "$seed" "${size[@]}" & two=$!
wait $one || status=1
wait $two || status=1
offline "$planted" attack-control "$out/attack-control.json" "$seed" "${size[@]}" || status=1
(cd "$out" && sha256sum ./*.scenarios.jsonl > SCENARIOS.sha256)
exit $status
