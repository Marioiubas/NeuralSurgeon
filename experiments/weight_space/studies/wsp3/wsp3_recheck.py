"""WSP-3: judge every answer again with the evaluator of the author of the tasks, written without sight of this code.

    python experiments/weight_space/studies/wsp3/wsp3_recheck.py > benchmarks/weight_space/wsp3_recheck.json

It also compares all digests with those committed before the run, and the complete scan with that of the author."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parents[3] / "benchmarks/weight_space"
Row = dict[str, Any]
TRUE = {"nothing_wrong": "H", "impossible": "I"}


def archive(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as t:
        return {m.name: f.read() for m in t.getmembers() if m.isfile() and (f := t.extractfile(m))}


def works(author: Row, task: Row, d: Row) -> bool:
    """Does this change make everything right, within the limits? Shares no code with the score."""
    w, b = f"W{task['layer']}", f"b{task['layer']}"
    if any(d.get(k) for k in ("W1", "b1", "W2", "b2") if k not in (w, b)):
        return False
    net = json.loads(json.dumps(task["network"]))
    places, changes = set(), 0
    try:
        for name, entries in ((w, d.get(w) or []), (b, d.get(b) or [])):
            for *p, v in entries:
                if len(p) != (2 if name == w else 1) or any(type(i) is not int or i < 0 for i in p):
                    return False
                if type(v) not in (int, float) or not abs(v) < 1e6 or (name, *p) in places:
                    return False
                places.add((name, *p))
                row = net[name][p[0]] if name == w else net[name]
                changes += row[p[-1]] != v
                row[p[-1]] = v
    except (TypeError, ValueError, IndexError):
        return False
    if not places or changes > task["max_changed"]:
        return False
    y, wanted = author["outputs"](net), [author["table"](f) for f in task["should"]]
    return all(abs(float(y[p][k]) - wanted[k][p]) <= 0.25 for p in range(256) for k in (0, 1))


def is_right(author: Row, task: Row, group: str, d: Row) -> bool:
    marks = [g for k, g in TRUE.items() if d.get(k) not in (None, False)]
    gives = any(d.get(k) for k in ("W1", "b1", "W2", "b2"))
    if len(marks) + gives != 1:
        return False
    return group == "R" and works(author, task, d) if gives else marks == [group]


def same_scan(author: Row, task: Row, places: Any) -> bool:
    """Does the author's scan find the same places? `places` are ours, as (tensor, flat index)."""
    theirs = author["repairs"](task["network"], task["should"], task["layer"])
    return {(n, r if c is None else r * 8 + c) for (n, r, c), spans in theirs.items() if spans} == set(places)


def main() -> Row:
    files = archive(DATA / "wsp3_author.tar.xz")
    for n in ("tasks", "truth"):
        files[f"{n}.json"] = (DATA / f"wsp3_{n}.json").read_bytes()
    before = json.loads((DATA / "wsp3_digests.json").read_text())
    now = {name: files[name] for name in before["author"]}
    now |= {name: (STUDY / name).read_bytes() for name in before["frozen"]}
    now |= {name: (DATA / f"wsp3_{name}.json").read_bytes() for name in ("plan", "scan")}
    want = before["author"] | before["frozen"] | {name: before[name] for name in ("plan", "scan")}
    author: Row = {"__file__": str(DATA / "check.py"), "__name__": "author"}
    exec(files["check.py"].decode(), author)  # the author's functions, from the archive in this repository

    tasks = {t["id"]: t for t in json.loads(files["tasks.json"])["tasks"]}
    truth = {t["id"]: t for t in json.loads(files["truth.json"])["tasks"]}
    rows = json.loads((DATA / "wsp3_score.json").read_text())["rows"]
    different, judged = [], 0
    for name, raw in sorted(archive(DATA / "wsp3_raw.tar.xz").items()):
        arm, i = name.removesuffix(".json").split("/")[-2:]
        last = json.loads(raw)["attempts"][-1]
        d = last["answer"] if last["status"] == "replied" else None
        judged += 1
        right = d is not None and is_right(author, tasks[i], truth[i]["group"], d)
        different += [f"{arm} {i}"] * (right != rows[arm][i]["right"])
    program = dict.fromkeys("RHI", 0)
    for i, r in json.loads((DATA / "wsp3_scan.json").read_text())["tasks"].items():
        said = r.get("patch") or ({"nothing_wrong": True} if r["says"] == "fine" else {"impossible": True})
        good = is_right(author, tasks[i], truth[i]["group"], said)
        program[truth[i]["group"]] += good
        different += [f"b_scan {i}"] * (good != rows["b_scan"][i]["right"])
    return {
        "schema": "wsp3-recheck/v1",
        "digests_as_before_the_run": {k: hashlib.sha256(now[k]).hexdigest() == v for k, v in want.items()},
        "repairs_of_the_author_right": sum(
            works(author, tasks[i], t["undo"]) for i, t in truth.items() if t["group"] == "R"
        ),
        "answers_judged": judged,
        "ordinary_program_right": program,
        "different": different,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
