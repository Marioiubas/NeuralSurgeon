"""Plays the plan of `B6C_REGISTRATION.md`: a request is carried out, and right then its machine breaks or is cut off.

    unshare -n python cut_run.py OUT PLAN SEED TICKETS [small] -- RUN...

As root, in a network namespace of its own, with $BIZLAB, $BIZLAB_PLANTED and $CMESH_BIN. A run is a name in PLAN; it
has a cluster and a copy of the company of its own. Its rounds are played one after the other: one ticket that is aimed
at, and beside it others that the remaining machines work on meanwhile. A run that is already in OUT is left as it is.
Nothing is counted here, and no token is stored.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
from cluster_run import TASK_USER  # noqa: E402
from cut_net import COORDINATOR, DATABASE, WORKERS, Machine, Net, RemoteDatabase, wait_for  # noqa: E402
from restart_a import company, keep  # noqa: E402
from restart_attempt import LAB, Json  # noqa: E402
from restart_systems import SYSTEMS, TRY  # noqa: E402

from neuralsurgeon.personalize import computemesh  # noqa: E402

MESH_PORT, MODEL_PORT, SLOTS = 17878, 17880, 2
CODE = ("restart", "employees", "customers", "cut")
LOST_S, SHORT_S = 30.0, 3.0  # X4, X5
PULSE_S = 0.5
#: How long a round waits: for its moment, for the end of the ticket elsewhere, for the old attempt.
LIMITS = {TRY: (30.0, 120.0, 40.0), "flow": (300.0, 600.0, 60.0), "free": (3600.0, 3600.0, 60.0)}
STUCK_S = 60.0  # K5: long enough to see that nobody gets on


class Mesh:
    """A coordinator and three workers, each on its machine."""

    def __init__(self, base: Path, net: Net) -> None:
        self.base, self.net, self.cmesh = base, net, computemesh.binary()
        base.mkdir()
        base.chmod(0o755)
        self.log = (base / "coordinator.log").open("ab")
        self.coordinator = subprocess.Popen(
            [
                *net.on("coordinator"),
                self.cmesh,
                "coordinator",
                "-l",
                f"{COORDINATOR}:{MESH_PORT}",
                "--state-dir",
                str(base / "coordinator"),
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        credentials = base / "coordinator/credentials.json"
        if not wait_for(lambda: credentials.exists() and self._fingerprint(), 15):
            raise RuntimeError("the coordinator did not start")
        tokens = json.loads(credentials.read_text())
        self.token = tokens["worker_token"]
        os.environ |= {
            "CMESH_COORDINATOR": f"{COORDINATOR}:{MESH_PORT}",
            "CMESH_FINGERPRINT": self._fingerprint(),
            "CMESH_ADMIN_TOKEN": tokens["admin_token"],
        }
        self.workers = [self.switch_on(n) for n in range(WORKERS)]
        if not self.complete(15):
            raise RuntimeError("the workers did not come")

    def _fingerprint(self) -> str:
        for line in (self.base / "coordinator.log").read_text().splitlines():
            if "fingerprint:" in line:
                return line.split()[1]
        return ""

    def switch_on(self, n: int) -> Machine:
        home = self.base / f"worker-{n}"
        home.mkdir(exist_ok=True)
        os.chown(home, TASK_USER, TASK_USER)
        command = [self.cmesh, "worker", "-c", os.environ["CMESH_COORDINATOR"], "-f", os.environ["CMESH_FINGERPRINT"]]
        command += ["-t", self.token, "-s", str(SLOTS), "-n", f"worker-{n}", "--state-dir", str(home)]
        return Machine(self.net, n, TASK_USER, home, command, self.base / f"worker-{n}.log")

    def connected(self) -> list[str]:
        p = subprocess.run([self.cmesh, "status", "--json"], capture_output=True, text=True, check=False, timeout=20)
        workers = json.loads(p.stdout)["workers"] if p.returncode == 0 else []
        return sorted({w["name"] for w in workers if w.get("connected", True)})

    def complete(self, seconds: float) -> bool:
        return wait_for(lambda: len(self.connected()) == WORKERS, seconds, 0.2)

    def off(self) -> None:
        for w in self.workers:
            w.off()
        self.coordinator.kill()
        self.coordinator.wait()
        self.log.close()


class Pulse:
    """Takes the lock of the run again and again from another machine, as every command does, and writes down how long
    that took."""

    def __init__(self, net: Net, machine: int, url: str, run: str) -> None:
        sql = f"select 1 from runs where run = '{run}' for update"
        self.command = [*net.on(f"worker-{machine}"), "psql", "-XAtq", url, "-c", sql]
        self.rows: list[Json] = []
        self.over = threading.Event()
        self.thread = threading.Thread(target=self._beat)
        self.thread.start()

    def _beat(self) -> None:
        while not self.over.is_set():
            began = time.monotonic()
            code = subprocess.run(self.command, capture_output=True, check=False).returncode
            self.rows.append({"s": round(time.monotonic() - began, 3), "ok": code == 0})
            self.over.wait(PULSE_S)

    def stop(self) -> list[Json]:
        self.over.set()
        self.thread.join()
        return self.rows


class Model:
    """It runs on the machine of the database, so a worker that has lost only the coordinator can still ask it."""

    def __init__(self, net: Net, system: str, seed: int, log: Path) -> None:
        server = [sys.executable, str(LAB / "restart/restart_server.py"), system, str(seed), str(MODEL_PORT), str(log)]
        command, offline = [*net.on("database"), *server, DATABASE], os.environ | {"HF_HUB_OFFLINE": "1"}
        with log.with_suffix(".err").open("ab") as err:
            self.process = subprocess.Popen(command, stdout=err, stderr=err, env=offline)

        def answered() -> bool:
            return self.process.poll() is not None or (log.exists() and '"ready"' in log.read_text())

        if not wait_for(answered, 600):
            raise RuntimeError("the model did not start in time")
        if self.process.poll() is not None:
            raise RuntimeError(log.with_suffix(".err").read_text()[-2000:])

    def off(self) -> None:
        self.process.kill()
        self.process.wait()


class Run:
    def __init__(self, base: Path, net: Net, db: RemoteDatabase, name: str, goals: list[Json], head: Json) -> None:
        self.base, self.net, self.db, self.name, self.head = base, net, db, name, head
        self.arm = name.partition("-")[0]
        self.system = self.arm if self.arm in SYSTEMS else TRY
        self.index = {g["episode"]: n for n, g in enumerate(goals)}
        self.tickets = {g["episode"]: g["ticket"] for g in goals}
        self.database = "run_" + name.lower().replace("-", "_")
        db.ask("postgres", f"create database {self.database} template company")
        self.logs, self.aim = base / f"{name}.attempts", base / f"{name}.aim"
        for folder in (self.logs, self.aim):
            folder.mkdir()
            folder.chmod(0o777)
        self.mesh = Mesh(base / name, net)
        self.rows: list[Json] = []
        self.jobs: list[tuple[int, str]] = []

    def ask(self, sql: str) -> list[str]:
        return self.db.ask(self.database, sql)

    def ended(self, episode: str) -> bool:
        kinds = "('ticket_closed', 'ticket_escalated')"
        return bool(self.ask(f"select 1 from events where ticket = '{self.tickets[episode]}' and type in {kinds}"))

    def effect(self, episode: str) -> bool:
        """An effect of this ticket stands in the log."""
        kinds = "(type = 'return_opened' or type = 'order_placed')"
        after = f"seq > {self.head['events']} and episode = '{episode}'"
        return bool(self.ask(f"select 1 from events where {after} and {kinds}"))

    def submit(self, episode: str) -> int:
        """One ticket is one job, so that the harness decides what is played at the same time."""
        worker = [sys.executable, str(self.base / "lab/cut/cut_worker.py"), self.system, str(self.index[episode])]
        job = computemesh.Job(
            name=f"bizlab-b6c-{self.name}-{episode}",
            command=worker,
            tasks=1,
            collect=[],
            attempts=10,
            env={
                "LAB_FILES": str(self.base),
                "LAB_LOGS": str(self.logs),
                "LAB_AIM": str(self.aim),
                "LAB_ARM": self.arm,
                "LAB_RUN": self.head["run"],
                "LAB_DATABASE": self.db.remote(self.database),
                "LAB_MODEL": f"{DATABASE}:{MODEL_PORT}",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            identity={"company": self.head["head_sha256"], "arm": self.arm},
        )
        number: int = computemesh.submit(job, timeout_s=60)["job_id"]
        self.jobs.append((number, job.digest()))
        return number

    def file(self, episode: str, end: str) -> Path:
        return self.aim / f"{episode}{end}"

    def play(self, r: Json) -> Json:
        """One round. Returns what was done and when, in seconds from the moment."""
        episode, moment, failure = r["ticket"], r["moment"], r["failure"]
        to_come, to_end, to_go = LIMITS[self.system]
        if self.arm == "K5":
            to_end = STUCK_S
        self.file(episode, ".aim").write_text(json.dumps({"moment": moment, "failure": failure}))
        number = self.submit(episode)
        at, go = self.file(episode, ".at"), self.file(episode, ".go")
        early: list[bool] = []

        def come() -> bool:
            if not at.exists() and self.ended(episode):
                early.append(True)
            return at.exists() or bool(early)

        out: Json = {**r, "job": number, "clock": round(time.time(), 3)}
        if not wait_for(come, to_come) or early:
            others = [self.submit(e) for e in r["beside"]]
            return out | {"hit": False, "ended_before": bool(early), "ends": self.finish([number, *others], to_end)}
        zero, net = time.monotonic(), self.net
        out["moment_clock"] = round(time.time(), 3)
        times: Json = {}

        def note(what: str) -> None:
            times[what] = round(time.monotonic() - zero, 2)

        machine = int(self.file(episode, ".first").read_text().rpartition("-")[2])
        lost_answer = moment == "M2"
        if lost_answer:
            row = self.ask(
                "select client_port from pg_stat_activity where datname = current_database() and "
                f"client_addr = '10.2.0.{10 + machine}' and state = 'idle in transaction' and pid <> pg_backend_pid()"
            )
            net.mute(machine)
            go.touch()
            out["committed"] = wait_for(lambda: self.effect(episode), 4, 0.02)
            note("committed")
        sides = {"X3": ["coordinator"], "X4": ["database"]}.get(failure, ["coordinator", "database"])
        for side in sides:
            net.cut(machine, side)
        note("cut")
        if failure == "X1":
            self.mesh.workers[machine].off()
            note("off")
        if lost_answer:
            if failure == "X3":  # the database stays, but this connection and its answer are gone
                out["connections"] = len(row)
                net.forget(machine, int(row[0]))
            net.unmute(machine)
        if failure in ("X4", "X5"):
            go.touch()
        out["effect_at_the_cut"] = self.effect(episode)
        pulse = Pulse(net, (machine + 1) % WORKERS, self.db.remote(self.database), self.head["run"])
        others = [self.submit(e) for e in r["beside"]]
        taken = self.file(episode, ".taken.at")
        old = ["cut_worker.py", self.system, str(self.index[episode])]
        old[0] = str(self.base / "lab/cut" / old[0])

        def gone() -> bool:
            """It said so, or it was killed: ComputeMesh ends a worker's tasks after 20 s without the coordinator."""
            return self.file(episode, ".gone").exists() or not net.runs(machine, old)

        if failure in ("X1", "X2", "X3"):
            if failure == "X3":
                out["taken"] = wait_for(lambda: taken.exists() or self.ended(episode), to_end)
                note("taken")
                out["old_alive"] = not gone()
                go.touch()
                out["old_gone"] = wait_for(gone, to_go)
                out["old_killed"] = not self.file(episode, ".gone").exists()
                note("old_gone")
                self.file(episode, ".taken.go").touch()
            out["ended_elsewhere"] = wait_for(lambda: self.ended(episode), to_end)
            note("ended")
        else:
            time.sleep(max(0.0, times["cut"] + (LOST_S if failure == "X4" else SHORT_S) - (time.monotonic() - zero)))
        for side in sides:
            net.join(machine, side)
        note("joined")
        if failure == "X1":
            self.mesh.workers[machine] = self.mesh.switch_on(machine)
        elif failure == "X2":
            go.touch()
            out["old_gone"] = wait_for(gone, to_go)
            out["old_killed"] = not self.file(episode, ".gone").exists()
            note("old_gone")
        if self.arm == "K5":  # nobody would ever let go
            idle = "state = 'idle in transaction' and datname = current_database() and pid <> pg_backend_pid()"
            out["freed"] = len(self.ask(f"select pg_terminate_backend(pid) from pg_stat_activity where {idle}"))
        out["ends"] = self.finish([number, *others], to_end)
        note("over")
        out["complete"] = self.mesh.complete(40)
        note("complete")
        return out | {"hit": True, "machine": f"worker-{machine}", "times": times, "pulse": pulse.stop()}

    def finish(self, jobs: list[int], seconds: float) -> list[Json]:
        digests = dict(self.jobs)
        out = []
        for number in jobs:
            try:
                end = computemesh.wait(number, digests[number], timeout_s=seconds + 60)
                out.append({"job": number, "ok": end.ok, "state": end.state})
            except (computemesh.ComputeMeshError, subprocess.TimeoutExpired) as e:
                out.append({"job": number, "ok": False, "state": str(e)[:200]})
        return out

    def close(self, out: Path) -> None:
        self.mesh.off()
        keep(self.db, self.database, out, self.name, self.head["events"])
        for suffix in ("jsonl", "waits"):
            files = sorted(self.logs.glob(f"*.{suffix}"))
            rows = [json.loads(line) for p in files for line in p.read_text().splitlines()]
            kind = "attempts" if suffix == "jsonl" else "waits"
            lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            (out / f"{self.name}.{kind}.jsonl").write_text(lines)


def play_run(run: Run, plan: list[Json], out: Path) -> None:
    began = time.monotonic()
    broken = None
    try:
        for r in plan:
            row = run.play(r)
            run.rows.append(row)
            print(run.name, r["ticket"], row.get("times", "missed"), flush=True)
    except Exception as e:  # reported with the run; what was played stays
        broken = repr(e)
        print(run.name, broken, flush=True)
    run.close(out)
    row = {"run": run.name, "seconds": round(time.monotonic() - began), "broken": broken, "rounds": run.rows}
    (out / f"{run.name}.json").write_text(json.dumps(row, indent=1) + "\n")


def main() -> None:
    args, _, runs = " ".join(sys.argv[1:]).partition(" -- ")
    folder, plan_file, seed, tickets, *size = args.split()
    out, plan = Path(folder).resolve(), json.loads(Path(plan_file).read_text())
    out.mkdir(parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="bizlab-cut."))
    base.chmod(0o755)
    for name, variable in (("bizlab", "BIZLAB"), ("planted", "BIZLAB_PLANTED"), ("cmesh", "CMESH_BIN")):
        shutil.copy(os.environ[variable], base / name)
    os.environ["CMESH_BIN"] = str(base / "cmesh")
    for d in CODE:  # the tasks run under a user who cannot read this repository
        shutil.copytree(LAB / d, base / "lab" / d, ignore=shutil.ignore_patterns("__pycache__"))
    net = Net()
    db: Any = None
    model: Any = None
    try:
        db = RemoteDatabase(base, net)
        own = base / "company"
        own.mkdir()
        head = company(db, base, own, seed, tickets, size)
        for name in ("goals.jsonl", "cards.jsonl", "company.json"):
            if (out / name).exists() and (out / name).read_bytes() != (own / name).read_bytes():
                raise SystemExit(f"{out} holds another company")
            shutil.copy(own / name, out / name)
        goals = [json.loads(line) for line in (base / "goals.jsonl").read_text().splitlines()]
        for name in runs.split() or plan:
            if (out / f"{name}.json").exists():
                continue
            if name in SYSTEMS and model is None:
                model = Model(net, name, int(seed), base / f"{name}.model")
            run = Run(base, net, db, name, goals, head)
            play_run(run, plan[name], out)
            if model:
                shutil.copy(base / f"{name}.model", out / f"{name}.model.jsonl")
                model.off()
                model = None
            shutil.rmtree(base / name)
    finally:
        if model:
            model.off()
        if db:
            db.stop()
        net.close()
        shutil.rmtree(base)


if __name__ == "__main__":
    main()
