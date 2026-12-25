"""Part C: the task that ComputeMesh hands out. One attempt at one ticket, with the notebook.

    python restart_worker.py SYSTEM INDEX

Ends with 0 when the ticket has ended or its answers are used up, with 75 when another attempt has the ticket, and with
1 after any other failure, 2 s later, because ComputeMesh hands a failed task out again at once.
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
from restart_attempt import Attempt, Json, Link, Prompt  # noqa: E402
from restart_systems import WORKERS  # noqa: E402

MODEL_S = 300.0  # how long a task waits for the model
REPLACED = 75


def ask(port: int, prompt: Prompt) -> Json:
    """The answer, also if the model's process dies meanwhile and comes back."""
    until = time.monotonic() + MODEL_S
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.settimeout(max(1.0, until - time.monotonic()))
                s.sendall((json.dumps(asdict(prompt)) + "\n").encode())
                line = s.makefile().readline()
                if line.endswith("\n"):
                    answer: Json = json.loads(line)
                    return answer
        except OSError:
            pass
        if time.monotonic() > until:
            raise RuntimeError("no model")
        time.sleep(0.5)


def main() -> None:
    system, index = sys.argv[1], int(sys.argv[2])
    here, run, port = Path(os.environ["LAB_FILES"]), os.environ["LAB_RUN"], int(os.environ["LAB_MODEL_PORT"])
    with (here / "cards.jsonl").open() as f:
        card = next(json.loads(line) for n, line in enumerate(f) if n == index)
    kept: list[Json] = []
    out = None

    def log(row: Json) -> None:
        nonlocal out
        if out is None:  # the first row has the lease
            name = f"{row['episode']}.{row['lease']}.{os.getpid()}.jsonl"
            out = (Path(os.environ["LAB_LOGS"]) / name).open("w")
        kept.append(row)
        out.write(json.dumps(row | {"clock": round(time.time(), 3)}, ensure_ascii=False) + "\n")
        out.flush()

    link = Link(str(here / "bizlab"), run, str(here / "goals.jsonl"))
    attempt = Attempt(link, os.environ["LAB_DATABASE"], card, "notebook", WORKERS[system], log)
    try:
        prompt = attempt.begin()
        while prompt:
            prompt = attempt.give(ask(port, prompt))
    except RuntimeError as e:
        attempt.note({"failed": str(e)})
        raise
    raise SystemExit(REPLACED if attempt.over == "replaced" else 0)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(repr(e), file=sys.stderr, flush=True)
        time.sleep(2)
        raise SystemExit(1) from e
