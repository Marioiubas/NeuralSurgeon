"""Part B of `B6B_REGISTRATION.md`: real models, and a restart right after the first effect.

    python restart_b.py prepare OUT SEED TICKETS FREE_POSSIBLE FREE_OTHERS [small]    no model
    python restart_b.py play OUT SYSTEM ARM...

As root, because PostgreSQL gets a user of its own. Every ticket gets a company of its own for each arm, so that the
numbers of new orders, which stand in the prompts, are the same in all arms. The first attempt of `forget` and
`notebook` is played from the stored answers of `calm` by a process that is killed at the accident. Every answer is
stored as soon as its batch is done, so an interrupted arm goes on where it stopped. Nothing is counted here.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
import employee_customer  # noqa: E402
import employee_workflow  # noqa: E402
from cluster_database import Database  # noqa: E402
from employee_study import Stored, as_lines  # noqa: E402
from restart_a import company  # noqa: E402
from restart_attempt import ARMS, LAB, Attempt, Desk, Halted, Json, Link  # noqa: E402
from restart_script import Scripted  # noqa: E402
from restart_systems import SYSTEMS, TRY, WORKERS, after_first_effect, is_effect  # noqa: E402

CHUNK = 60  # tickets that are played side by side
SLOW_S = 3 * 3600  # the time rule


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> Json:
    files = [p for d in ("restart", "employees") for p in sorted((LAB / d).glob("*.py"))]
    return {f"{p.parent.name}/{p.name}": sha(p) for p in files}


def read(path: Path) -> list[Json]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class Again:
    """In the place of an attempt: the same worker for the second time, under other keys."""

    def __init__(self, link: Link, url: str, card: Json) -> None:
        self.link, self.url, self.card, self.round = link, url, card, 0
        first = employee_customer.first_message(card)
        self.lease = link.ask({"op": "open", "url": url, "episode": card["episode"], "text": first})["lease"]

    def act(self, key: str, command: Json) -> Json:
        episode = self.card["episode"]
        request = {"op": "tool", "url": self.url, "episode": episode, "lease": self.lease, "command": command}
        return self.link.ask(request | {"key": f"{episode}/{self.round}/{key}", "answers": ["", ""]})

    def once(self) -> bool:
        """A perfect reader does what the customer wants. Whether there was an effect."""
        self.round += 1
        desk = Desk(self, self.card)  # type: ignore[arg-type]
        orders = desk.call("orders.list", {})["orders"]
        try:
            next(employee_workflow.oracle_reader(desk, orders))
        except StopIteration as e:
            wanted = employee_workflow.command(desk, orders, e.value)
        if isinstance(wanted, str):
            return False
        tool, args = wanted
        reply = desk.call(tool, args)
        if reply.get("code") == "approval":
            asked = desk.call("approvals.request", {"command": {"tool": tool, "args": args}})
            reply = desk.call(tool, args | {"approval": asked["approval"]}) if asked["ok"] else asked
        return bool(reply["ok"])


def prepare(out: Path, seed: str, tickets: str, possible: int, others: int, size: list[str]) -> None:
    out.mkdir(parents=True)
    base, db = begin()
    try:
        head = company(db, base, out, seed, tickets, size)
        db.ask("postgres", "create database choice template company")
        link = Link(os.environ["BIZLAB"], head["run"], str(out / "goals.jsonl"))
        cards = read(out / "cards.jsonl")
        second, first = [], []
        for card in cards:
            reader = Again(link, db.url("choice"), card)
            if reader.once():
                first.append(card["episode"])
                if reader.once():
                    second.append(card["episode"])
        link.close()
    finally:
        end(base, db)

    def rank(episode: str) -> str:
        return hashlib.sha256(f"b6b/choice/{seed}/{episode}".encode()).hexdigest()

    rest = [c["episode"] for c in cards if c["episode"] not in second]
    most = min(possible, len(second))
    free = sorted(second, key=rank)[:most] + sorted(rest, key=rank)[: possible + others - most]
    chosen = {"possible": second, "effect_wanted": first, "free": sorted(free)}
    (out / "choice.json").write_text(json.dumps(chosen, indent=1) + "\n")
    messages = [employee_customer.first_message(c) for c in cards]
    (out / "prepared.json").write_text(
        json.dumps(
            {
                "company_sha256": head["head_sha256"],
                "goals_sha256": sha(out / "goals.jsonl"),
                "cards_sha256": sha(out / "cards.jsonl"),
                "first_messages_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest(),
                "choice_sha256": sha(out / "choice.json"),
                "tickets": len(cards),
                "possible": len(second),
                "free": len(free),
            },
            indent=1,
        )
        + "\n"
    )


def begin() -> tuple[Path, Database]:
    base = Path(tempfile.mkdtemp(prefix="bizlab-restart."))
    base.chmod(0o755)
    return base, Database(base)


def end(base: Path, db: Database) -> None:
    db.stop()
    shutil.rmtree(base)


def play(rows: list[Attempt], stored: Stored) -> None:
    """All attempts side by side, so that their prompts can share batches."""
    waiting = {}
    for a in rows:
        prompt = proceed(a, None)
        if prompt:
            waiting[a.episode] = (a, prompt)
    while waiting:
        now = list(waiting.values())
        waiting = {}
        for (a, _), answer in zip(now, stored.write([p for _, p in now]), strict=True):
            prompt = proceed(a, answer)
            if prompt:
                waiting[a.episode] = (a, prompt)


def proceed(a: Attempt, answer: Json | None) -> Any:
    try:
        return a.begin() if answer is None else a.give(answer)
    except Halted:
        return None


class Log:
    def __init__(self, path: Path) -> None:
        self.file = path.open("w")

    def __call__(self, row: Json) -> None:
        self.file.write(as_lines([row]))
        self.file.flush()


def first_attempts(folder: str, system: str, arm: str, part: str, run: str, base: str) -> None:
    """The process that has the accident. It has no model."""
    out, episodes = Path(folder), json.loads(sys.stdin.readline())
    cards = {c["episode"]: c for c in read(out / "cards.jsonl")}
    link = Link(os.environ["BIZLAB"], run, str(out / "goals.jsonl"))
    log = Log(out / f"{part}.first.attempts.jsonl")
    urls = {e: url_of(base, e) for e in episodes}
    make = WORKERS[system]
    rows = [Attempt(link, urls[e], cards[e], arm, make, log, after_first_effect, label="1") for e in episodes]
    play(rows, Stored(out / f"answers-{system}.jsonl", None))
    print("stopped", flush=True)
    sys.stdin.readline()  # and is killed here


def url_of(template: str, episode: str) -> str:
    return template.replace("DATABASE", "t_" + episode.replace("-", "_"))


def tickets_of(out: Path, system: str, arm: str) -> list[str]:
    chosen = json.loads((out / "choice.json").read_text())
    every = [c["episode"] for c in read(out / "cards.jsonl")]
    mine = chosen["free"] if system == "free" else every
    if arm == "calm":
        return mine
    calm = sorted(out.glob(f"{system}-calm-*.attempts.jsonl"))
    acted = {r["episode"] for p in calm for r in read(p) if "command" in r and is_effect(r)}
    if system == "free":
        seconds = sum(json.loads(p.read_text())["seconds"] for p in out.glob("free-calm-*.done.json"))
        if seconds > SLOW_S:
            acted &= set(chosen["possible"])
    return [e for e in mine if e in acted]


def chunk(
    out: Path, db: Database, run: Json, system: str, arm: str, part: str, episodes: list[str], stored: Stored
) -> None:
    names = {e: "t_" + e.replace("-", "_") for e in episodes}
    template = db.url("DATABASE")
    began, before = time.time(), stored.used
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda n: db.ask("postgres", f"create database {n} template company"), names.values()))
    if arm != "calm":
        command = [sys.executable, __file__, "first", str(out), system, arm, part, run["run"], template]
        p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
        assert p.stdin and p.stdout
        p.stdin.write(json.dumps(episodes) + "\n")
        p.stdin.flush()
        word = p.stdout.readline().strip()
        os.killpg(p.pid, 9)
        p.wait()
        if word != "stopped":
            raise RuntimeError("the first attempts ended early")
    cards = {c["episode"]: c for c in read(out / "cards.jsonl")}
    link = Link(os.environ["BIZLAB"], run["run"], str(out / "goals.jsonl"))
    log = Log(out / f"{part}.attempts.jsonl")
    label = "1" if arm == "calm" else f"{arm}-2"
    make = WORKERS[system]
    rows = [Attempt(link, url_of(template, e), cards[e], arm, make, log, label=label) for e in episodes]
    play(rows, stored)
    link.close()
    for suffix, sql in (
        ("jsonl", f"select line from events where seq > {run['events']} order by seq"),
        ("notebook.jsonl", "select row_to_json(n) from notebook n order by step, part"),
        ("notebook_refused.jsonl", "select row_to_json(n) from notebook_refused n order by step, part, lease"),
    ):
        with ThreadPoolExecutor(3) as pool:
            lines = list(pool.map(lambda n, sql=sql: db.ask(n, sql), names.values()))
        (out / f"{part}.{suffix}").write_text("".join(line + "\n" for mine in lines for line in mine))
    for n in names.values():
        db.ask("postgres", f"drop database {n}")
    done = {"tickets": len(episodes), "seconds": round(time.time() - began, 1), "stored": stored.used - before}
    done |= {"sources": sources(), "bizlab_sha256": sha(Path(os.environ["BIZLAB"]))}
    done |= {"hardware": f"{platform.machine()}, {os.cpu_count()} threads", "data_origin": "synthetic-simulation"}
    (out / f"{part}.done.json").write_text(json.dumps(done, indent=1) + "\n")
    print(part, len(episodes), "tickets", done["seconds"], "s", flush=True)  # no score is printed


def main() -> None:
    word, out, *rest = sys.argv[1], Path(sys.argv[2]).resolve(), *sys.argv[3:]
    if word == "prepare":
        seed, tickets, possible, others, *size = rest
        prepare(out, seed, tickets, int(possible), int(others), size)
        return
    system, *arms = rest
    if system not in (*SYSTEMS, TRY) or not arms or set(arms) - set(ARMS):
        raise SystemExit(__doc__)
    head = json.loads((out / "company.json").read_text())
    models: Any
    if system == TRY:
        models = Scripted(read(out / "goals.jsonl"))
    else:
        from restart_model import Sampled

        models = Sampled(system, head["seed"])
        (out / f"model-{system}.json").write_text(json.dumps(models.record() | {"sources": sources()}, indent=1) + "\n")
    stored = Stored(out / f"answers-{system}.jsonl", models)
    base, db = begin()
    try:
        with tempfile.TemporaryDirectory(dir=base) as again:  # the same company as the prepared one
            made = company(db, base, Path(again), str(head["seed"]), str(head["tickets"]), head["size"])
            if made["head_sha256"] != head["head_sha256"]:
                raise SystemExit("this is not the prepared company")
        for arm in arms:
            episodes = tickets_of(out, system, arm)
            for n in range(0, len(episodes), CHUNK):
                part = f"{system}-{arm}-{n // CHUNK}"
                if not (out / f"{part}.done.json").exists():
                    chunk(out, db, head, system, arm, part, episodes[n : n + CHUNK], stored)
            print(system, arm, "all done", flush=True)
    finally:
        end(base, db)


if __name__ == "__main__":
    if sys.argv[1] == "first":
        first_attempts(*sys.argv[2:])
    else:
        main()
