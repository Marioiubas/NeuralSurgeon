"""Part A of `B6_REGISTRATION.md`: one job on a real ComputeMesh with a real PostgreSQL, while things break.

    unshare -n python cluster_run.py OUT SEED TICKETS [small] [-- RUN...]

As root, in a network namespace of its own: it starts the loopback interface and nothing else. Tasks run under a
user without rights. The programs are $BIZLAB, $BIZLAB_PLANTED and $CMESH_BIN. A run that is already in OUT is left
as it is.
Nothing is counted here (`cluster_count.py`), and no token is stored.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3])]
import cluster_faults as faults  # noqa: E402

from neuralsurgeon.personalize import computemesh  # noqa: E402

Json = dict[str, Any]
TASK_USER = 64110  # no account, no rights
PORT = 17878
PG_PORT = 17879
LIMIT_S = 600  # for one run
SLOTS = 2


def loopback_up() -> None:
    names = {n for _, n in socket.if_nameindex()}
    if names != {"lo"}:
        raise SystemExit(f"run this in a network namespace of its own; interfaces here: {sorted(names)}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        fcntl.ioctl(s, 0x8914, struct.pack("16sh", b"lo", 0x1 | 0x40))  # SIOCSIFFLAGS: up, running


class Database:
    def __init__(self, base: Path, listen: str = "") -> None:
        self.listen = listen
        self.dir, self.bin = base / "pg", max(Path("/usr/lib/postgresql").glob("*/bin"))
        self.dir.mkdir()
        shutil.chown(self.dir, "postgres")
        self.dir.chmod(0o755)
        self._pg("initdb", "-A", "trust", "-U", "bizlab")
        self.start()

    def _pg(self, program: str, *args: str) -> None:
        postgres = [str(self.bin / program), "-D", str(self.dir / "data"), *args]
        subprocess.run(postgres, user="postgres", group="postgres", cwd=self.dir, check=True, stdout=subprocess.DEVNULL)

    def start(self) -> None:
        self._pg(
            "pg_ctl",
            "-l",
            str(self.dir / "log"),
            "-w",
            "-o",
            f"-k {self.dir} -p {PG_PORT} -c listen_addresses='{self.listen}'",
            "start",
        )

    def stop(self) -> None:
        self._pg("pg_ctl", "-m", "immediate", "stop")

    def url(self, name: str) -> str:
        return f"host={self.dir} port={PG_PORT} user=bizlab dbname={name}"

    def ask(self, name: str, sql: str) -> list[str]:
        p = subprocess.run(["psql", "-XAtq", self.url(name), "-c", sql], capture_output=True, text=True, check=False)
        if p.returncode:
            raise RuntimeError(p.stderr.strip())
        return p.stdout.splitlines()


def children(pid: int) -> list[int]:
    """All processes that `pid` started, directly or not."""
    parent = {}
    for p in Path("/proc").iterdir():
        try:
            if p.name.isdigit():
                parent[int(p.name)] = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            continue
    out, new = [], [pid]
    while new:
        new = [c for c, q in parent.items() if q in new]
        out += new
    return out


def task_of(pid: int) -> int | None:
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    return int(words[5]) if len(words) > 5 and words[1] == b"work" else None


def send(pids: list[int], what: signal.Signals) -> None:
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, what)


class Mesh:
    """A coordinator and its workers, as separate processes."""

    def __init__(self, base: Path) -> None:
        self.base, self.cmesh = base, computemesh.binary()
        self.base.mkdir()
        self.base.chmod(0o755)
        self.log = (base / "coordinator.log").open("ab")
        self.start_coordinator()
        until = time.monotonic() + 10
        while not (self.base / "coordinator" / "credentials.json").exists() or not self._fingerprint():
            if time.monotonic() > until:
                raise RuntimeError("the coordinator did not start")
            time.sleep(0.05)
        tokens = json.loads((self.base / "coordinator" / "credentials.json").read_text())
        self.token = tokens["worker_token"]
        os.environ |= {
            "CMESH_COORDINATOR": f"127.0.0.1:{PORT}",
            "CMESH_FINGERPRINT": self._fingerprint(),
            "CMESH_ADMIN_TOKEN": tokens["admin_token"],
        }
        self.workers = [self.start_worker(n) for n in range(faults.WORKERS)]

    def _fingerprint(self) -> str:
        for line in (self.base / "coordinator.log").read_text().splitlines():
            if "fingerprint:" in line:
                return line.split()[1]
        return ""

    def start_coordinator(self) -> None:
        coordinator = [self.cmesh, "coordinator", "-l", f"127.0.0.1:{PORT}", "--state-dir", self.base / "coordinator"]
        self.coordinator = subprocess.Popen(coordinator, stdout=self.log, stderr=subprocess.STDOUT)

    def start_worker(self, n: int) -> subprocess.Popen[bytes]:
        home = self.base / f"worker-{n}"
        home.mkdir(exist_ok=True)
        os.chown(home, TASK_USER, TASK_USER)
        worker = [self.cmesh, "worker", "-c", os.environ["CMESH_COORDINATOR"], "-f", os.environ["CMESH_FINGERPRINT"]]
        worker += ["-t", self.token, "-s", str(SLOTS), "-n", f"worker-{n}", "--state-dir", str(home)]
        clean = {"PATH": "/usr/bin:/bin", "HOME": str(home)}
        with (self.base / f"worker-{n}.log").open("ab") as log:
            return subprocess.Popen(
                worker,
                stdout=log,
                stderr=log,
                env=clean,
                cwd=home,
                user=TASK_USER,
                group=TASK_USER,
                extra_groups=[],
            )

    def kill(self) -> None:
        for p in [*self.workers, self.coordinator]:
            send([p.pid], signal.SIGCONT)
            p.kill()
            p.wait()
        self.log.close()


class Run:
    def __init__(self, base: Path, db: Database, name: str, seed: int, goals: list[Json], company: Json) -> None:
        self.control, self.condition, self.n = faults.parts(name)
        self.name, self.db, self.seed, self.goals, self.company = name, db, seed, goals, company
        self.database = "run_" + name.lower().replace("-", "_")
        self.db.ask("postgres", f"create database {self.database} template company")
        self.goals_file = base / "goals.jsonl"
        self.mesh = Mesh(base / name)
        self.done: list[Json] = []
        self.failures: list[str] = []
        self.over = threading.Event()

    def sleep_until(self, at: float) -> None:
        self.over.wait(max(0.0, self.start + at - time.monotonic()))

    def now(self) -> float:
        return round(time.monotonic() - self.start, 2)

    def leases(self, tickets: list[str]) -> dict[str, int]:
        quoted = ",".join(f"'{t}'" for t in tickets)
        rows = self.db.ask(
            self.database,
            "select ticket, count(*) from events where type = 'lease_taken' and seq > "
            f"{self.company['events']} and ticket in ({quoted}) group by ticket",
        )
        return {t: int(n) for t, n in (r.split("|") for r in rows)}

    def strike(self, f: Json) -> None:
        """Carries out one fault and writes down what was hit."""
        kind, mesh = f["fault"], self.mesh
        row = f | {"done_s": self.now()}
        if "worker" in f:
            worker = mesh.workers[f["worker"]]
            if kind != "worker-killed":  # nothing may start or end between looking and killing
                send([worker.pid], signal.SIGSTOP)
            tasks = children(worker.pid)
            row["tickets"] = sorted(i for i in map(task_of, tasks) if i is not None)
            if kind == "machine-frozen":
                send(tasks, signal.SIGSTOP)
                tickets = [self.goals[i]["ticket"] for i in row["tickets"]]
                before = self.leases(tickets) if tickets else {}
                until = time.monotonic() + 30
                while tickets and self.leases(tickets) == before and time.monotonic() < until:
                    time.sleep(0.1)
                row["new_lease"] = bool(tickets) and self.leases(tickets) != before
                send(tasks, signal.SIGCONT)
                row["tasks_awake_s"] = self.now()
                time.sleep(2)
                send([worker.pid], signal.SIGCONT)
            else:
                send([worker.pid, *(tasks if kind == "machine-killed" else [])], signal.SIGKILL)
                worker.wait()
                time.sleep(faults.BACK_S)
                mesh.workers[f["worker"]] = mesh.start_worker(f["worker"])
        elif kind == "coordinator-killed":
            mesh.coordinator.kill()
            mesh.coordinator.wait()
            time.sleep(faults.BACK_S)
            mesh.start_coordinator()
        elif kind == "connections-cut":
            cut = "select count(pg_terminate_backend(pid)) from pg_stat_activity where datname = current_database()"
            row["connections"] = int(self.db.ask(self.database, cut + " and pid <> pg_backend_pid()")[0])
        elif kind == "database-killed":
            self.db.stop()
            self.db.start()
        else:
            raise ValueError(kind)
        self.done.append(row | {"over_s": self.now()})

    def break_things(self) -> None:
        """Each fault in its own thread, because freezes overlap."""

        def careful(f: Json) -> None:
            try:
                self.strike(f)
            except Exception as e:  # reported with the run; a fault that was not carried out must not be lost
                self.failures.append(repr(e))

        threads = []
        for f in faults.schedule(self.seed, self.condition, self.n):
            self.sleep_until(f["at_s"])
            if self.over.is_set():
                break
            threads.append(threading.Thread(target=careful, args=(f,)))
            threads[-1].start()
        for thread in threads:
            thread.join()

    def wait(self, job: int, digest: str) -> Json:
        """The end of the job, also if the coordinator is away for a while."""
        errors: dict[str, int] = {}
        while True:
            left = self.start + LIMIT_S - time.monotonic()
            if left <= 0:
                return {"error": f"not finished after {LIMIT_S} s", "client_errors": errors}
            try:
                end = computemesh.wait(job, digest, timeout_s=left)
                return vars(end) | {"ok": end.ok, "seconds": self.now(), "client_errors": errors}
            except (computemesh.ComputeMeshError, subprocess.TimeoutExpired) as e:
                errors[str(e)[:200]] = errors.get(str(e)[:200], 0) + 1
                time.sleep(0.5)

    def play(self, out: Path, bizlab: Path) -> Json:
        command = [str(bizlab), "work", str(self.goals_file), self.company["run"], str(self.seed), "{i}"]
        job = computemesh.Job(
            name=f"bizlab-b6-{self.name}",
            command=command + ([self.control] if self.control else []),
            tasks=len(self.goals),
            collect=[],
            attempts=10,
            env={"BIZLAB_DATABASE": self.db.url(self.database)},
            identity={"company": self.company["head_sha256"], "program": computemesh.tree_digest(bizlab)},
        )
        self.start, clock = time.monotonic(), time.time()
        submitted = computemesh.submit(job, timeout_s=60)
        breaker = threading.Thread(target=self.break_things)
        breaker.start()
        end = self.wait(submitted["job_id"], job.digest())
        self.over.set()
        breaker.join()
        until = time.monotonic() + 20  # tasks whose worker is gone may still come to the database
        while self.tasks_alive() and time.monotonic() < until:
            time.sleep(0.2)
        left = self.tasks_alive()
        document = subprocess.run(
            [self.mesh.cmesh, "job", str(submitted["job_id"]), "--json"], capture_output=True, text=True, check=False
        ).stdout
        self.mesh.kill()
        leases = self.db.ask(
            self.database,
            "select ticket || ' ' || substring(line from '\"lease\":([0-9]+)') || ' ' || extract(epoch from written) "
            f"from events where type = 'lease_taken' and seq > {self.company['events']} order by seq",
        )
        lines = self.db.ask(self.database, f"select line from events where seq > {self.company['events']} order by seq")
        size = int(self.db.ask(self.database, "select pg_database_size(current_database())")[0])
        self.db.ask("postgres", f"drop database {self.database}")
        (out / f"{self.name}.jsonl").write_text("".join(line + "\n" for line in lines))
        planned = faults.schedule(self.seed, self.condition, self.n)
        row = {
            "run": self.name,
            "workload": job.digest(),
            "end": end,
            "planned": planned,
            "faults": sorted(self.done, key=lambda f: f["done_s"]),
            "fault_failures": self.failures,
            "leases": [[t, int(n), round(float(s) - clock, 2)] for t, n, s in map(str.split, leases)],
            "tasks_left": left,
            "database_bytes": size,
            "job": json.loads(document) if document.strip() else None,
        }
        (out / f"{self.name}.json").write_text(json.dumps(row, indent=1) + "\n")
        return row

    def tasks_alive(self) -> int:
        return sum(task_of(int(p.name)) is not None for p in Path("/proc").iterdir() if p.name.isdigit())


def main() -> None:
    args, _, runs = " ".join(sys.argv[1:]).partition(" -- ")
    out, seed, tickets, *size = args.split()
    where, wanted = Path(out).resolve(), runs.split() or faults.names()
    where.mkdir(parents=True, exist_ok=True)
    loopback_up()
    base = Path(tempfile.mkdtemp(prefix="bizlab-cluster."))
    base.chmod(0o755)
    programs = {}
    for name, variable in (("bizlab", "BIZLAB"), ("planted", "BIZLAB_PLANTED"), ("cmesh", "CMESH_BIN")):
        programs[name] = Path(shutil.copy(os.environ[variable], base / name))
        programs[name].chmod(0o755)
    os.environ["CMESH_BIN"] = str(programs["cmesh"])
    db = Database(base)
    try:
        db.ask("postgres", "create database company")
        prepare = [programs["bizlab"], "tickets", db.url("company"), base / "goals.jsonl", seed, tickets, *size]
        company = json.loads(subprocess.run(prepare, capture_output=True, text=True, check=True).stdout)
        # When a lease was written. It is not part of the event.
        db.ask("company", "alter table events add column written timestamptz default clock_timestamp()")
        goals = [json.loads(line) for line in (base / "goals.jsonl").read_text().splitlines()]
        shutil.copy(base / "goals.jsonl", where / "goals.jsonl")
        head = company | {
            "seed": int(seed),
            "size": size,
            "data_origin": "synthetic-simulation",
            "programs": {k: computemesh.tree_digest(p) for k, p in programs.items()},
            "cmesh": subprocess.run([programs["cmesh"], "--version"], capture_output=True, text=True).stdout.strip(),
        }
        (where / "company.json").write_text(json.dumps(head, indent=1) + "\n")
        for name in wanted:
            if (where / f"{name}.json").exists():
                continue
            run = Run(base, db, name, int(seed), goals, company)
            row = run.play(where, programs["planted" if run.control else "bizlab"])
            shutil.rmtree(base / name)
            print(name, row["end"].get("state", row["end"].get("error")), row["end"].get("seconds"), flush=True)
    finally:
        db.stop()
        shutil.rmtree(base)


if __name__ == "__main__":
    main()
