# Sourced by the run scripts: a temporary PostgreSQL on a Unix socket ($url), removed at exit, and
# `offline`, which runs a command without a network.
pg=${PG_BIN:-$(ls -d /usr/lib/postgresql/*/bin | sort -V | tail -1)}
dir=$(mktemp -d /tmp/bizlab-pg.XXXXXX)
# PostgreSQL refuses to run as root.
as_pg=(); if [ "$(id -u)" = 0 ]; then chown postgres "$dir"; as_pg=(runuser -u postgres --); fi
stop() { "${as_pg[@]}" "$pg/pg_ctl" -D "$dir/data" -m immediate stop >/dev/null 2>&1 || true; rm -rf "$dir"; }
trap stop EXIT
"${as_pg[@]}" "$pg/initdb" -D "$dir/data" -A trust -U bizlab >/dev/null
"${as_pg[@]}" "$pg/pg_ctl" -D "$dir/data" -l "$dir/log" -w -o "-k $dir -c listen_addresses=''" start >/dev/null
url="host=$dir user=bizlab dbname=postgres"

# C12: a network namespace with no interfaces. A Unix socket still works there.
offline() { if [ "$(id -u)" = 0 ]; then unshare -n -- "$@"; else unshare -rn -- "$@"; fi; }
