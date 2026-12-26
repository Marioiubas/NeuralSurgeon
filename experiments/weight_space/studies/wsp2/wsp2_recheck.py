"""WSP-2: judge every answer again with the evaluator of the author of the tasks, written without sight of this code.

    python experiments/weight_space/studies/wsp2/wsp2_recheck.py > benchmarks/weight_space/wsp2_recheck.json

It also compares all digests with those committed before the run, and asks the author's evaluator whether the patches of
the ordinary program are right."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parents[3] / "benchmarks/weight_space"
sys.path[:0] = [str(STUDY)]
from wsp2_solve import solve, write  # noqa: E402

Row = dict[str, Any]


def archive(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as t:
        return {m.name: f.read() for m in t.getmembers() if m.isfile() and (f := t.extractfile(m))}


def is_right(author: Row, task: Row, t: Row, d: Row) -> bool:
    """Shares no code with the score: another reading of the answer, and the author's evaluator."""
    if t["part"] == "A":
        net = {k: d.get(k) for k in ("W1", "b1", "W2", "b2")}
        try:
            u, n, outs = len(net["b1"]), task["n"], len(task["wanted"])
            fits = 0 < u <= task["max_hidden"] and [len(r) for r in net["W1"]] == [n] * u
            fits &= [len(r) for r in net["W2"]] == [u] * outs and len(net["b2"]) == outs
        except TypeError:
            return False
        if not fits:
            return False
        wanted = [author["table"](f, n) for f in task["wanted"]]
    else:
        n, old = 8, task["network"]
        patch = {k: d[k] for k in ("W2", "b2") if k in d}
        try:
            new = {("W2", r, c): v for r, c, v in patch.get("W2", [])} | {("b2", r): v for r, v in patch.get("b2", [])}
            inside = all(0 <= p[1] < 6 and 0 <= p[-1] < (8 if p[0] == "W2" else 6) for p in new)
            changes = sum(v != (old["W2"][p[1]][p[2]] if p[0] == "W2" else old["b2"][p[1]]) for p, v in new.items())
        except (TypeError, ValueError, IndexError):
            return False
        if not patch or not inside or changes > task["max_changed"] or len(new) != sum(map(len, patch.values())):
            return False
        net = author["changed"](old, {"W2": [], "b2": []} | patch)
        wanted = [author["table"](f, n) for f in (task["wanted"], t["protected"])]
    y = author["outputs"](net, n)
    return all(math.isfinite(v) and abs(v - w[p]) <= 0.25 for p, row in enumerate(y) for v, w in zip(row, wanted))


def main() -> Row:
    files = archive(DATA / "wsp2_author.tar.xz")
    for n in ("tasks", "truth"):
        files[f"{n}.json"] = (DATA / f"wsp2_{n}.json").read_bytes()
    before = json.loads((DATA / "wsp2_digests.json").read_text())
    now = {name: files[name] for name in before["author"]}
    now |= {name: (STUDY / name).read_bytes() for name in before["frozen"]}
    now |= {name: (DATA / f"wsp2_{name}.json").read_bytes() for name in ("plan", "search")}
    want = before["author"] | before["frozen"] | {name: before[name] for name in ("plan", "search")}
    author: Row = {"__file__": str(DATA / "check.py"), "__name__": "author"}
    exec(files["check.py"].decode(), author)  # the author's functions, from the archive in this repository

    tasks = {t["id"]: t for t in json.loads(files["tasks.json"])["tasks"]}
    truth = {t["id"]: t for t in json.loads(files["truth.json"])["tasks"]}
    rows = json.loads((DATA / "wsp2_score.json").read_text())["rows"]
    different, judged = [], 0
    for name, raw in sorted(archive(DATA / "wsp2_raw.tar.xz").items()):
        arm, i = name.removesuffix(".json").split("/")[-2:]
        last = json.loads(raw)["attempts"][-1]
        d = last["answer"] if last["status"] == "replied" else None
        gives = d is not None and "try" not in d and d.get("cannot") is not True
        judged += 1
        different += [f"{arm} {i}"] * ((gives and is_right(author, tasks[i], truth[i], d)) != rows[arm][i]["right"])
    program = 0
    for i, q in tasks.items():
        found = write(q) if q["request"] == "write" else solve(q)
        good = found is not None and is_right(author, q, truth[i], found)
        program += good
        different += [f"b_solve {i}"] * (good != rows["b_solve"][i]["right"])
    search: dict[str, list[int]] = {}
    for i, r in json.loads((DATA / "wsp2_search.json").read_text())["tasks"].items():
        good = r["patch"] is not None and is_right(author, tasks[i], truth[i], r["patch"])
        for part in (truth[i]["length"], "all"):
            k, n = search.get(part, [0, 0])
            search[part] = [k + good, n + 1]
    return {
        "schema": "wsp2-recheck/v1",
        "digests_as_before_the_run": {k: hashlib.sha256(now[k]).hexdigest() == v for k, v in want.items()},
        "solutions_of_the_author_right": sum(
            is_right(author, q, truth[i], truth[i].get("solution") or truth[i]["patch"]) for i, q in tasks.items()
        ),
        "answers_judged": judged,
        "ordinary_program_right": program,
        "general_search_right_of": search,
        "different": different,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
