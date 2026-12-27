#!/usr/bin/env bash
# What happens to the other machines if one loses its network while it holds the lock of the run?
# One database and two worker machines, each in a network namespace of its own. For the planning of B6c; no lab code runs.
#   unshare -n cluster/cut_lock.sh PORT [PostgreSQL options, e.g. -c idle_in_transaction_session_timeout=5s]
# Needs root and iproute2. The second machine gives up after 45 s.
set -euo pipefail
port=$1; shift; options="$*"
work=$(mktemp -d); chmod 755 "$work"; mkdir "$work/pg"; chown postgres "$work/pg"
bin=$(find /usr/lib/postgresql -maxdepth 2 -name bin | sort -V | tail -1)
as_postgres() { su postgres -s /bin/bash -c "cd $work/pg && $1" > /dev/null; }
holder=
cleanup() {
  [ -z "$holder" ] || { pkill -P "$holder" || true; kill "$holder" 2> /dev/null || true; }
  as_postgres "$bin/pg_ctl -D d -m immediate stop" || true
  for i in 1 2; do ip netns del "cut$port-$i" 2> /dev/null || true; done
  rm -rf "$work"
}
trap cleanup EXIT
ip link set lo up
ip link add br0 type bridge; ip addr add 10.9.0.1/24 dev br0; ip link set br0 up
for i in 1 2; do
  ip netns add "cut$port-$i"
  ip link add "v$i" type veth peer name "e$i"; ip link set "v$i" master br0 up; ip link set "e$i" netns "cut$port-$i"
  ip netns exec "cut$port-$i" ip addr add "10.9.0.1$i/24" dev "e$i"; ip netns exec "cut$port-$i" ip link set "e$i" up
done
as_postgres "$bin/initdb -A trust -U bizlab -D d"
echo "host all all 10.9.0.0/24 trust" >> "$work/pg/d/pg_hba.conf"
as_postgres "$bin/pg_ctl -D d -l log -w -o \"-k $work/pg -p $port -c listen_addresses=10.9.0.1 $options\" start"
url="host=10.9.0.1 port=$port user=bizlab dbname=postgres connect_timeout=3"
psql -qX "$url" -c "create table runs(run text); insert into runs values('r'); create table entries(machine int)"
lock="begin; select 1 from runs where run = 'r' for update; insert into entries values"
(echo "$lock (1);"; sleep 600) | ip netns exec "cut$port-1" psql -qXAt "$url" > /dev/null 2>&1 & holder=$!
sleep 1
ip link set v1 down
began=$(date +%s%N); code=0
ip netns exec "cut$port-2" timeout 45 psql -qXAt "$url" -c "$lock (2); commit" > /dev/null 2>&1 || code=$?
waited=$((($(date +%s%N) - began) / 100000000))
rows=$(psql -qXAt "$url" -c "select coalesce(string_agg(machine::text, ','), '') from entries")
echo "{\"options\": \"$options\", \"second_machine_went_on\": $([ $code = 0 ] && echo true || echo false), \"waited_s\": $((waited / 10)).$((waited % 10)), \"entries_of_machines\": \"$rows\"}"
