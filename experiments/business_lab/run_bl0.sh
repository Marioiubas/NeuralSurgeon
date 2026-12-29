#!/usr/bin/env bash
# Runs every BL-0 check without a network, against a temporary PostgreSQL on a Unix socket.
# usage: run_bl0.sh <new output directory> [quick]
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath -m "${1:?usage: run_bl0.sh <new output directory> [quick]}"); mode=${2:-full}
[ ! -e "$out" ] || { echo "$out exists; results are never overwritten" >&2; exit 2; }
mkdir -p "$out"

target=${CARGO_TARGET_DIR:-target}
cargo build --release --locked -p bizlab-cli
cargo build --release --locked -p bizlab-cli --features planted-bugs --target-dir "$target/planted"

. ./postgres.sh
offline sh -c 'cat /proc/net/dev; echo; cat /proc/net/route' > "$out/network.txt"

bin=$target/release/bizlab; planted=$target/planted/release/bizlab
if [ "$mode" = quick ]; then n=(60 300) b=(300 300) size=(small) seeds=(1); else n=() b=() size=() seeds=(1 2 3); fi
status=0; pids=()
for seed in "${seeds[@]}"; do
    offline "$bin" company "$out/company" "$url" "$seed" "${size[@]}" & pids+=($!)
done
offline "$bin" storage "$out/storage.json" "$url" & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || status=1; done
offline "$bin" histories "$out/histories.json" "${n[@]}" || status=1
offline "$planted" bugs "$out/bugs.json" "${b[@]}" || status=1
exit $status
