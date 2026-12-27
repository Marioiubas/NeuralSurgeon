"""The task that ComputeMesh hands out in `B6C_REGISTRATION.md`: one attempt at one ticket.

    python cut_worker.py SYSTEM INDEX

As `restart_worker.py`, whose exits it keeps. Three things are new. The database and the model are on other machines.
How long every question to the database took is written down. And if the ticket is aimed at, its first attempt waits at
the named moment until the harness has broken something and says how it goes on.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
import restart_attempt  # noqa: E402
from restart_attempt import EFFECTS, Attempt, Json, Prompt  # noqa: E402
from restart_script import Script  # noqa: E402
from restart_systems import TRY, WORKERS, is_effect  # noqa: E402

MODEL_S, ANSWER_S, REPLACED = 300.0, 1800.0, 75
IN_THE_DESK = ("M1", "M2")  # the engine itself waits there, with its transaction open


class Aim:
    """What the harness has in mind for this ticket. The files are not on the network that is cut."""

    def __init__(self, folder: Path, episode: str) -> None:
        self.base = folder / episode
        order = self.base.with_suffix(".aim")
        self.plan: Json = json.loads(order.read_text()) if order.exists() else {}
        self.first = False
        if self.plan:
            try:
                with self.base.with_suffix(".first").open("x") as f:
                    f.write(socket.gethostname())
                self.first = True
            except FileExistsError:
                pass
        self.waiting = self.first

    def wait(self, name: str = "") -> None:
        at, go = (self.base.with_suffix(f"{name}.{end}") for end in ("at", "go"))
        at.touch()
        while not go.exists():
            time.sleep(0.01)

    def pause(self, command: Json) -> Json:
        here = self.waiting and self.plan["moment"] in IN_THE_DESK and command["tool"] in EFFECTS
        return {"pause": str(self.base.with_suffix(".x"))} if here else {}

    def stop(self, attempt: Attempt, place: str) -> None:
        """Called by the attempt wherever it could end."""
        if not self.waiting or not any(is_effect(r) for r in attempt.done):
            return
        moment = self.plan["moment"]
        if (moment, place) in (("M3", "command-given"), ("M4", "results-stored")):
            attempt.note({"waits": moment})
            self.wait()
            attempt.note({"goes_on": moment})
        elif moment not in IN_THE_DESK:
            return
        self.waiting = False

    def gone(self) -> None:
        if self.first:
            self.base.with_suffix(".gone").touch()


class Link(restart_attempt.Link):
    def __init__(self, bizlab: str, run: str, goals: str, control: str | None, aim: Aim, waits: Path) -> None:
        super().__init__(bizlab, run, goals, control)
        self.aim, self.waits = aim, waits.open("a")

    def ask(self, request: Json) -> Json:
        if request["op"] == "tool":
            request = request | self.aim.pause(request["command"])
        began, row = time.time(), {"op": request["op"], "paused": "pause" in request, "failed": True}
        try:
            answer = super().ask(request)
            row["failed"] = False
            return answer
        finally:
            row |= {"machine": socket.gethostname(), "began": round(began, 3), "s": round(time.time() - began, 3)}
            self.waits.write(json.dumps(row) + "\n")
            self.waits.flush()


def ask(address: tuple[str, int], prompt: Prompt) -> Json:
    """The answer, also if the way to the model is cut meanwhile."""
    until = time.monotonic() + MODEL_S
    while time.monotonic() < until:
        try:
            with socket.create_connection(address, timeout=5) as s:
                until = time.monotonic() + MODEL_S
                s.settimeout(ANSWER_S)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                for option, value in ((socket.TCP_KEEPIDLE, 5), (socket.TCP_KEEPINTVL, 5), (socket.TCP_KEEPCNT, 6)):
                    s.setsockopt(socket.IPPROTO_TCP, option, value)
                s.sendall((json.dumps(asdict(prompt)) + "\n").encode())
                line = s.makefile().readline()
                if line.endswith("\n"):
                    answer: Json = json.loads(line)
                    return answer
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("no model")


def main() -> None:
    system, index = sys.argv[1], int(sys.argv[2])
    here, logs, arm = Path(os.environ["LAB_FILES"]), Path(os.environ["LAB_LOGS"]), os.environ["LAB_ARM"]
    with (here / "cards.jsonl").open() as f:
        card = next(json.loads(line) for n, line in enumerate(f) if n == index)
    episode, me = card["episode"], f"{socket.gethostname()}.{os.getpid()}.{time.time_ns()}"
    aim = Aim(Path(os.environ["LAB_AIM"]), episode)
    control = arm if arm in ("K4", "K5") else None
    program = str(here / ("planted" if control else "bizlab"))
    kept: list[Json] = []
    out = None

    def log(row: Json) -> None:
        nonlocal out
        if out is None:  # the first row has the lease
            out = (logs / f"{episode}.{row['lease']}.{me}.jsonl").open("w")
        kept.append(row)
        more = {"machine": socket.gethostname(), "clock": round(time.time(), 3)}
        out.write(json.dumps(row | more, ensure_ascii=False) + "\n")
        out.flush()

    try:
        waits = logs / f"{episode}.{me}.waits"
        link = Link(program, os.environ["LAB_RUN"], str(here / "goals.jsonl"), control, aim, waits)
        attempt = Attempt(
            link,
            os.environ["LAB_DATABASE"],
            card,
            "forget" if arm == "forget" else "notebook",
            WORKERS[system],
            log,
            aim.stop,
        )
        if aim.plan.get("failure") == "X3" and not aim.first and attempt.lease > 1:
            aim.wait(".taken")  # the worst order: the old attempt acts before this one does
        if system == TRY:
            goals = [json.loads(line) for line in (here / "goals.jsonl").read_text().splitlines()]
            script = Script(goals[index], attempt)
        else:
            host, _, port = os.environ["LAB_MODEL"].rpartition(":")
        try:
            prompt = attempt.begin()
            while prompt:
                prompt = attempt.give(script.answer(prompt) if system == TRY else ask((host, int(port)), prompt))
        except RuntimeError as e:
            attempt.note({"failed": str(e)})
            raise
    finally:
        aim.gone()
    raise SystemExit(REPLACED if attempt.over == "replaced" else 0)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(repr(e), file=sys.stderr, flush=True)
        time.sleep(2)
        raise SystemExit(1) from e
