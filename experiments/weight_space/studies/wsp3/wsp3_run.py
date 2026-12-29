"""WSP-3: ask the model. One new conversation with one reply for each task, without tools, from an empty folder.

    python experiments/weight_space/studies/wsp3/wsp3_run.py tasks.json OUT --plan plan.json

Reads only the tasks, never the truth. The call is that of WSP-2, with a larger limit: the process is stopped as soon as
the reply was cut. An answer that exists is not asked for again. A call that fails technically is repeated at most
twice, and every attempt is kept."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "wsp2")]
from wsp2_run import MODEL, call  # noqa: E402
from wsp3_net import last_object, lot, prompt  # noqa: E402

LIMIT = 24_000  # output tokens for a reply, thinking included
ARMS = ("read", "part", "tested")
Row = dict[str, Any]


def one(arm: str, task: Row, out: Path) -> str:
    path = out / arm / f"{task['id']}.json"
    if path.exists():
        return f"{arm} {task['id']} was there"
    attempts = []
    for wait in (0, 30, 120):
        time.sleep(wait)
        r = call(prompt(arm, task), LIMIT)
        attempts.append(r | {"answer": last_object(r["reply"]) if r["status"] == "replied" else None})
        if r["status"] != "failed":
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    record = {"id": task["id"], "arm": arm, "attempts": attempts}
    part.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    part.rename(path)
    last = attempts[-1]
    return f"{arm} {task['id']} {last['status']} {sum(a['tokens'] for a in attempts)} tokens {last['seconds']} s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True, help="{arm: [task, ...]}")
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    tasks = {t["id"]: t for t in json.loads(a.tasks.read_text())["tasks"]}
    plan = json.loads(a.plan.read_text())
    work = [(arm, tasks[i]) for arm in ARMS for i in plan.get(arm, [])]
    work.sort(key=lambda w: lot(f"wsp3/{w[1]['id']}{w[0]}"))  # the arms are mixed, so that none has another time of day
    with ThreadPoolExecutor(a.jobs) as pool:
        for line in pool.map(lambda w: one(*w, a.out), work):
            print(line, flush=True)


if __name__ == "__main__":
    main()


__all__ = ["ARMS", "LIMIT", "MODEL"]
