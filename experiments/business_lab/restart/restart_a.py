"""Part A of `B6B_REGISTRATION.md`: an attempt ends at every place of every step, and another one takes over.

    unshare -n python restart_a.py OUT SEED TICKETS [small] [-- RUN...]

As root, because PostgreSQL gets a user of its own. The programs are $BIZLAB and $BIZLAB_PLANTED. Every run has its
own copy of the company. The first attempts are made by one process and the second ones by another. **dead**: the
first process is killed when all its attempts have stopped. **back**: ticket by ticket, the first attempt waits until
the second has taken the ticket, then goes on until it is turned away, and only then the second goes on. That is the
worst order, because the old worker always comes first. Nothing is counted here (`restart_count.py`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
from cluster_database import Database  # noqa: E402
from restart_attempt import PLACES, Attempt, Halted, Json, Link  # noqa: E402
from restart_script import Script, worker  # noqa: E402

STEPS = 6  # the script's longest way: look, command, approval, command, end; one more to see that nothing is left
MODES = ("dead", "back")
PARALLEL = 3


def names() -> list[str]:
    """arm, step, place and mode of every run."""
    plain = [
        f"{arm}-{s}-{p}-{m}"
        for arm in ("notebook", "forget")
        for s in range(1, STEPS + 1)
        for p in PLACES
        for m in MODES
    ]
    k3 = [f"K3-{s}-{p}-dead" for s in range(1, STEPS + 1) for p in PLACES]
    k4 = [f"K4-{s}-{p}-back" for s in range(1, STEPS + 1) for p in PLACES]
    return ["calm-0-none-dead", *plain, *k3, *k4]


def parts(name: str) -> tuple[str, int, str, str]:
    arm, step, rest = name.split("-", 2)
    place, mode = rest.rsplit("-", 1)
    return arm, int(step), place, mode


def child(who: str, name: str, url: str, run: str, folder: str, goals: str) -> None:
    """The process of all first or of all second attempts. Speaks one word per line with its parent."""
    arm, step, place, mode = parts(name)
    control = arm if arm in ("K3", "K4") else None
    link = Link(
        os.environ["BIZLAB_PLANTED" if control == "K4" else "BIZLAB"], run, goals, "K4" if control == "K4" else None
    )
    rows = [json.loads(line) for line in Path(goals).read_text().splitlines()]
    cards = [json.loads(line) for line in Path(goals).with_name("cards.jsonl").read_text().splitlines()]
    out = (Path(folder) / f"{name}.{who}.attempts.jsonl").open("w")

    def log(row: Json) -> None:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()

    def say(word: str) -> None:
        print(word, flush=True)

    def hear() -> None:
        if not sys.stdin.readline():
            raise SystemExit("the parent is gone")

    def stop(attempt: Attempt, where: str) -> None:
        if who != "first" or where != place or attempt.step != step or arm == "calm":
            return
        attempt.note({"halted": where})
        if mode == "dead":
            raise Halted
        say("halted")
        hear()

    for goal, card in zip(rows, cards, strict=True):
        if mode == "back":
            hear()
        attempt = Attempt(
            link, url, card, "notebook" if control else arm, worker, log, stop, late_answers=control == "K3"
        )
        if who == "second" and mode == "back":
            say("taken")
            hear()
        script = Script(goal, attempt)
        try:
            prompt = attempt.begin()
            while prompt:
                prompt = attempt.give(script.answer(prompt))
        except Halted:
            continue
        except RuntimeError as e:  # with K4: the step was already written by an attempt that had been replaced
            attempt.note({"broken": str(e)})
            if not control:
                raise
            link = Link(os.environ["BIZLAB_PLANTED"], run, goals, "K4") if control == "K4" else link
        if mode == "back":
            say("over")
    out.close()
    say("finished")
    hear()  # and is killed here


class Pair:
    """The two processes of a run."""

    def __init__(self, *args: str) -> None:
        self.args = args
        self.first, self.second = self._start("first"), None

    def _start(self, who: str) -> subprocess.Popen[str]:
        command = [sys.executable, __file__, "child", who, *self.args]
        return subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True
        )

    @staticmethod
    def hear(p: subprocess.Popen[str]) -> str:
        assert p.stdout
        word = p.stdout.readline().strip()
        if not word:
            raise RuntimeError("an attempt's process ended early")
        return word

    @staticmethod
    def tell(p: subprocess.Popen[str]) -> None:
        assert p.stdin
        p.stdin.write("go\n")
        p.stdin.flush()

    @staticmethod
    def kill(p: subprocess.Popen[str]) -> None:
        os.killpg(p.pid, 9)
        p.wait()

    def dead(self) -> None:
        assert self.hear(self.first) == "finished"
        self.kill(self.first)
        second = self._start("second")
        assert self.hear(second) == "finished"
        self.kill(second)

    def back(self, tickets: int) -> None:
        second = self._start("second")
        for _ in range(tickets):
            self.tell(self.first)
            word = self.hear(self.first)
            self.tell(second)
            assert self.hear(second) == "taken"
            if word == "halted":
                self.tell(self.first)
                assert self.hear(self.first) == "over"
            self.tell(second)
            assert self.hear(second) == "over"
        for p in (self.first, second):
            assert self.hear(p) == "finished"
            self.kill(p)


def keep(db: Database, database: str, out: Path, name: str, after: int) -> None:
    """What is left of a run: the new events and the notebook. Then the database goes."""
    lines = db.ask(database, f"select line from events where seq > {after} order by seq")
    (out / f"{name}.jsonl").write_text("".join(line + "\n" for line in lines))
    for table, order in (("notebook", "episode, step, part"), ("notebook_refused", "episode, step, part, lease")):
        rows = db.ask(database, f"select row_to_json(n) from {table} n order by {order}")
        (out / f"{name}.{table}.jsonl").write_text("".join(row + "\n" for row in rows))
    db.ask("postgres", f"drop database {database}")


def company(db: Database, base: Path, out: Path, seed: str, tickets: str, size: list[str]) -> Any:
    """The company with its open tickets as the database `company`; the goals and cards as files."""
    db.ask("postgres", "create database company")
    prepare = [os.environ["BIZLAB"], "tickets", db.url("company"), str(base / "goals.jsonl"), seed, tickets, *size]
    row = json.loads(subprocess.run(prepare, capture_output=True, text=True, check=True).stdout)
    cards = [os.environ["BIZLAB"], "open-cards", seed, tickets, *size]
    (base / "cards.jsonl").write_text(subprocess.run(cards, capture_output=True, text=True, check=True).stdout)
    for name in ("goals.jsonl", "cards.jsonl"):
        shutil.copy(base / name, out / name)
    (out / "company.json").write_text(
        json.dumps(row | {"seed": int(seed), "size": size, "data_origin": "synthetic-simulation"}, indent=1) + "\n"
    )
    return row


def main() -> None:
    args, _, runs = " ".join(sys.argv[1:]).partition(" -- ")
    out, seed, tickets, *size = args.split()
    where = Path(out).resolve()
    where.mkdir(parents=True)
    base = Path(tempfile.mkdtemp(prefix="bizlab-restart."))
    base.chmod(0o755)
    db = Database(base)
    try:
        head = company(db, base, where, seed, tickets, size)

        def one(name: str) -> None:
            database = "run_" + name.lower().replace("-", "_")
            db.ask("postgres", f"create database {database} template company")
            pair = Pair(name, db.url(database), head["run"], str(where), str(base / "goals.jsonl"))
            if parts(name)[3] == "dead":
                pair.dead()
            else:
                pair.back(head["tickets"])
            keep(db, database, where, name, head["events"])
            print(name, flush=True)

        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(one, runs.split() or names()))
    finally:
        db.stop()
        shutil.rmtree(base)


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(*sys.argv[2:])
    else:
        main()
