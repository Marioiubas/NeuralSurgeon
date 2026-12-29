"""The limits of the store, without a cluster and without a model (`B6C_REGISTRATION.md`, section 2).

    unshare -n python cut_quick.py

A worker loses its network while it holds the lock of the run, with its effect written and not committed. The other
machine must go on, and the first worker must give up. The build with planted fault K5 must fail at that.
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

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("restart", "cluster", "employees", "customers")]
import restart_attempt  # noqa: E402
from cut_net import Net, RemoteDatabase, wait_for  # noqa: E402
from restart_a import company  # noqa: E402
from restart_attempt import Json  # noqa: E402

LONGEST_S = 15.0


class Link(restart_attempt.Link):
    """A desk on one of the machines."""

    def __init__(self, net: Net, worker: int, program: str, run: str, goals: str, control: str | None) -> None:
        command = [*net.on(f"worker-{worker}"), program, "desk", run, goals, *([control] if control else [])]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def play(base: Path, net: Net, db: RemoteDatabase, head: Json, control: str | None) -> Json:
    name = f"quick_{control or 'none'}".lower()
    db.ask("postgres", f"create database {name} template company")
    url, goals = db.remote(name), base / "goals.jsonl"
    program = os.environ["BIZLAB_PLANTED" if control else "BIZLAB"]
    old, new = (Link(net, n, program, head["run"], str(goals), control) for n in (0, 1))
    place = base / f"{name}.x"
    ends: list[str] = []

    def work(request: Json) -> None:
        try:
            ends.append(json.dumps(old.ask(request)))
        except RuntimeError as e:
            ends.append(str(e))

    for goal in map(json.loads, goals.read_text().splitlines()):  # the first return that needs nobody's approval
        if goal["action"] != "return":
            continue
        episode = goal["episode"]
        take = {"op": "open", "url": url, "episode": episode, "text": "x"}
        args = {k: goal[k] for k in ("order", "line", "qty", "reason")} | {"approval": None}
        request = {"op": "tool", "url": url, "episode": episode, "lease": old.ask(take)["lease"], "key": f"{episode}/1"}
        request |= {"command": {"tool": "returns.open", "args": args}, "answers": ["", ""], "pause": str(place)}
        ends.clear()
        thread = threading.Thread(target=work, args=(request,), daemon=True)
        thread.start()
        if wait_for(lambda: place.with_suffix(".at").exists() or bool(ends), 10) and not ends:
            break
    else:
        raise RuntimeError("no such return")
    net.cut(0, "coordinator")
    net.cut(0, "database")
    place.with_suffix(".go").touch()
    began = time.monotonic()
    other = threading.Thread(target=new.ask, args=(take,), daemon=True)
    other.start()
    other.join(LONGEST_S)
    went_on = None if other.is_alive() else round(time.monotonic() - began, 1)
    thread.join(max(0.0, LONGEST_S - (time.monotonic() - began)))
    gave_up = bool(ends)
    effects = db.ask(name, f"select count(*) from events where episode = '{episode}' and type = 'return_opened'")
    for link in (old, new):
        link.process.kill()
    for side in ("coordinator", "database"):
        net.join(0, side)
    return {"went_on_after_s": went_on, "gave_up": gave_up, "effects": int(effects[0]), "old_end": ends}


def main() -> None:
    base = Path(tempfile.mkdtemp(prefix="bizlab-cut."))
    base.chmod(0o755)
    net = Net()
    db = None
    try:
        db = RemoteDatabase(base, net)
        out = base / "out"
        out.mkdir()
        head = company(db, base, out, "1", "12", ["small"])
        good, bad = (play(base, net, db, head, control) for control in (None, "K5"))
    finally:
        if db:
            db.stop()
        net.close()
        shutil.rmtree(base)
    print(json.dumps({"with_limits": good, "K5": bad}))
    assert good["went_on_after_s"] and good["gave_up"] and good["effects"] == 0
    assert bad["went_on_after_s"] is None and not bad["gave_up"]


if __name__ == "__main__":
    main()
