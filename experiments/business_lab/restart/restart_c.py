"""Part C of `B6B_REGISTRATION.md`: model workers on a real ComputeMesh with a real PostgreSQL, while things break.

    unshare -n python restart_c.py OUT SEED SYSTEM [TICKETS] [small] [-- RUN...]

As `cluster_run.py`, and with its cluster and its database: as root, in a network namespace of its own, with $BIZLAB and
$CMESH_BIN. A run that is already in OUT is left as it is. Nothing is counted here, and no token is stored.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
import cluster_run  # noqa: E402
import restart_faults as faults  # noqa: E402
from cluster_database import Database  # noqa: E402
from cluster_process import children, loopback_up  # noqa: E402
from cluster_run import send  # noqa: E402
from restart_a import company, keep  # noqa: E402
from restart_attempt import LAB, Json  # noqa: E402

from neuralsurgeon.personalize import computemesh  # noqa: E402

MODEL_PORT = 17880
cluster_run.LIMIT_S = 21600  # for one run; the 4B model needs about five minutes for a ticket
BACK_S = 5.0
CODE = ("restart", "employees", "customers")


def task_of(pid: int) -> int | None:
    """The ticket on which this process works."""
    try:
        words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return None
    return int(words[3]) if len(words) > 3 and words[1].endswith(b"/restart_worker.py") else None


cluster_run.task_of = task_of


class Model:
    def __init__(self, system: str, seed: int, log: Path) -> None:
        self.command = [
            sys.executable,
            str(LAB / "restart/restart_server.py"),
            system,
            str(seed),
            str(MODEL_PORT),
            str(log),
        ]
        self.log = log
        self.start()

    def start(self) -> None:
        with self.log.with_suffix(".err").open("ab") as err:
            # There is no network here, and asking for one takes most of a minute.
            offline = os.environ | {"HF_HUB_OFFLINE": "1"}
            self.process = subprocess.Popen(self.command, stdout=err, stderr=err, env=offline)

    def rows(self) -> list[Json]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def wait(self) -> None:
        ready = sum("ready" in r for r in self.rows())
        while sum("ready" in r for r in self.rows()) == ready:
            if self.process.poll() is not None:
                raise RuntimeError("the model did not start")
            time.sleep(0.5)

    def awaited(self) -> list[str]:
        """The answers that somebody waits for: asked since the last start, and not given."""
        open_: list[str] = []
        for r in self.rows():
            if "ready" in r:
                open_ = []
            elif "asked" in r:
                open_.append(r["asked"])
            elif (name := r.get("answered") or r.get("gone")) in open_:
                open_.remove(name)
        return open_

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()


class Run(cluster_run.Run):
    def __init__(
        self, base: Path, db: Database, name: str, seed: int, goals: list[Json], head: Json, model: Model
    ) -> None:
        self.system, n = name.split("-")
        self.name, self.db, self.seed, self.goals, self.company, self.model = name, db, seed, goals, head, model
        self.plan = faults.schedule(seed, self.system, int(n))
        self.database = "run_" + name.replace("-", "_")
        db.ask("postgres", f"create database {self.database} template company")
        self.base, self.logs = base, base / f"{name}.attempts"
        self.logs.mkdir()
        self.logs.chmod(0o777)
        self.mesh = cluster_run.Mesh(base / name)
        self.done: list[Json] = []
        self.failures: list[str] = []
        self.over = threading.Event()

    def with_answers(self) -> set[int]:
        """Tickets that are open and have a stored answer."""
        sql = (
            "select distinct n.episode from notebook n where part = 'answer' and not exists (select 1 from events e "
            f"where e.seq > {self.company['events']} and e.episode = n.episode "
            "and e.type in ('ticket_closed', 'ticket_escalated'))"
        )
        mine = set(self.db.ask(self.database, sql))
        return {i for i, g in enumerate(self.goals) if g["episode"] in mine}

    def tasks(self, worker: int | None) -> set[int]:
        roots = [w.pid for w in (self.mesh.workers if worker is None else [self.mesh.workers[worker]])]
        return {i for pid in roots for i in map(task_of, children(pid)) if i is not None}

    def good_moment(self, f: Json) -> Json:
        """Waits until all tickets that the fault will hit have a stored answer (for the database: half of them). After
        two thirds of the time one is enough, and at the end none. F7 waits for an answer that is awaited."""
        window, began = faults.PLAN[self.system][4], time.monotonic()
        while (waited := time.monotonic() - began) < window and not self.over.is_set():
            if f["fault"] == "model-killed":
                found = bool(self.model.awaited())
            else:
                hit = self.tasks(f.get("worker"))
                ready = len(hit & self.with_answers())
                wanted = len(hit) / 2 if f["fault"] == "database-killed" else len(hit)
                found = ready > 0 and (ready >= wanted or waited > window * 2 / 3)
            if found:
                return {"moment": True, "waited_s": round(waited, 2)}
            time.sleep(0.05)
        return {"moment": False, "waited_s": round(time.monotonic() - began, 2)}

    def strike(self, f: Json) -> None:
        if f["fault"] != "model-killed":
            if f["fault"] == "database-killed":
                f = f | {"tickets": sorted(self.tasks(None))}
            super().strike(f)
            return
        send([self.model.process.pid], signal.SIGSTOP)
        row = f | {"done_s": self.now(), "awaited": self.model.awaited(), "clock": round(time.time(), 3)}
        self.model.kill()
        time.sleep(BACK_S)
        self.model.start()
        self.model.wait()
        self.done.append(row | {"over_s": self.now()})

    def break_things(self) -> None:
        """One fault after the other. What was killed is back before the next one."""
        for f in self.plan:
            self.over.wait(f["pause_s"])
            if self.over.is_set():
                return
            moment = self.good_moment(f)
            if self.over.is_set():
                return
            try:
                self.strike(f | moment)
            except Exception as e:  # reported with the run; a fault that was not carried out must not be lost
                self.failures.append(repr(e))

    def play_on(self, out: Path, bizlab: Path) -> Json:
        job = computemesh.Job(
            name=f"bizlab-b6b-{self.name}",
            command=[sys.executable, str(self.base / "lab/restart/restart_worker.py"), self.system, "{i}"],
            tasks=len(self.goals),
            collect=[],
            attempts=10,
            env={
                "LAB_FILES": str(self.base),
                "LAB_LOGS": str(self.logs),
                "LAB_RUN": self.company["run"],
                "LAB_DATABASE": self.db.url(self.database),
                "LAB_MODEL_PORT": str(MODEL_PORT),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            identity={"company": self.company["head_sha256"], "program": computemesh.tree_digest(bizlab)},
        )
        self.start, clock = time.monotonic(), time.time()
        submitted = computemesh.submit(job, timeout_s=60)
        breaker = threading.Thread(target=self.break_things)
        breaker.start()
        end = self.wait(submitted["job_id"], job.digest())
        self.over.set()
        breaker.join()
        until = time.monotonic() + 60  # tasks whose worker is gone may still come to the database
        while self.tasks_alive() and time.monotonic() < until:
            time.sleep(0.2)
        left = self.tasks_alive()
        show = [self.mesh.cmesh, "job", str(submitted["job_id"]), "--json"]
        document = subprocess.run(show, capture_output=True, text=True, check=False).stdout
        self.mesh.kill()
        keep(self.db, self.database, out, self.name, self.company["events"])
        attempts = [line for p in sorted(self.logs.iterdir()) for line in p.read_text().splitlines()]
        (out / f"{self.name}.attempts.jsonl").write_text("".join(line + "\n" for line in attempts))
        shutil.copy(self.model.log, out / f"{self.name}.model.jsonl")
        row = {
            "run": self.name,
            "workload": job.digest(),
            "end": end,
            "clock": clock,
            "planned": self.plan,
            "faults": self.done,
            "fault_failures": self.failures,
            "tasks_left": left,
            "job": json.loads(document) if document.strip() else None,
        }
        (out / f"{self.name}.json").write_text(json.dumps(row, indent=1) + "\n")
        return row


def main() -> None:
    args, _, runs = " ".join(sys.argv[1:]).partition(" -- ")
    folder, seed, system, *rest = args.split()
    tickets = rest.pop(0) if rest and rest[0].isdigit() else str(faults.PLAN[system][0])
    out = Path(folder).resolve() / system
    out.mkdir(parents=True, exist_ok=True)
    loopback_up()
    base = Path(tempfile.mkdtemp(prefix="bizlab-cluster."))
    base.chmod(0o755)
    bizlab = Path(shutil.copy(os.environ["BIZLAB"], base / "bizlab"))
    cmesh = Path(shutil.copy(os.environ["CMESH_BIN"], base / "cmesh"))
    os.environ["CMESH_BIN"] = str(cmesh)
    for d in CODE:  # the tasks run under a user who cannot read this repository
        shutil.copytree(LAB / d, base / "lab" / d, ignore=shutil.ignore_patterns("__pycache__"))
    db = Database(base)
    model: Any = None
    try:
        head = company(db, base, out, seed, tickets, rest)
        goals = [json.loads(line) for line in (base / "goals.jsonl").read_text().splitlines()]
        programs = {"bizlab": computemesh.tree_digest(bizlab), "cmesh": computemesh.tree_digest(cmesh)}
        programs |= {d: computemesh.tree_digest(base / "lab" / d) for d in CODE}
        (out / "programs.json").write_text(json.dumps(programs, indent=1) + "\n")
        for name in runs.split() or [n for n in faults.names() if n.startswith(system)]:
            if (out / f"{name}.json").exists():
                continue
            model = Model(system, int(seed), base / f"{name}.model")
            model.wait()
            run = Run(base, db, name, int(seed), goals, head, model)
            row = run.play_on(out, bizlab)
            model.kill()
            shutil.rmtree(base / name)
            done = f"{len(row['faults'])} of {len(row['planned'])} faults"
            print(name, row["end"].get("state", row["end"].get("error")), row["end"].get("seconds"), done, flush=True)
    finally:
        if model:
            model.kill()
        db.stop()
        shutil.rmtree(base)


if __name__ == "__main__":
    main()
