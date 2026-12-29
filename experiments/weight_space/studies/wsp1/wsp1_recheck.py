"""WSP-1: judge every answer again with the evaluator of the author of the networks, written without sight of this code.

    python experiments/weight_space/studies/wsp1/wsp1_recheck.py > benchmarks/weight_space/wsp1_recheck.json

It also compares all digests with those committed before the run, and counts what was not planned: results by size and
way, tries used, and whose inputs are named when the second layer is withheld."""

from __future__ import annotations

import hashlib
import json
import math
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parents[3] / "benchmarks/weight_space"


def main() -> dict[str, Any]:
    sha = {}
    with tarfile.open(DATA / "wsp1_author.tar.xz") as t:
        files = {m.name: f.read() for m in t.getmembers() if (f := t.extractfile(m))}
    for n in ("networks", "truth"):
        files[f"{n}.json"] = (DATA / f"wsp1_{n}.json").read_bytes()
    before = json.loads((DATA / "wsp1_digests.json").read_text())
    for name, want in before["author"].items():
        sha[name] = hashlib.sha256(files[name]).hexdigest() == want
    for name, want in before["frozen"].items():
        sha[name] = hashlib.sha256((STUDY / name).read_bytes()).hexdigest() == want
    sha["plan"] = hashlib.sha256((DATA / "wsp1_plan.json").read_bytes()).hexdigest() == before["plan"]

    author: dict[str, Any] = {"__file__": str(DATA / "check.py"), "__name__": "author"}
    if not hasattr(math, "sumprod"):  # Python before 3.12
        math.sumprod = lambda a, b: math.fsum(x * y for x, y in zip(a, b))  # type: ignore[attr-defined]
    exec(files["check.py"].decode(), author)  # the author's functions, from the archive in this repository

    def function(net: dict[str, Any], w2: Any, b2: Any) -> int | None:
        got = author["bits"](author["rest"](author["first"](net["W1"], net["b1"]), w2, b2, net["W3"], net["b3"]))
        return None if got is None else author["as_int"](got)

    nets = {n["id"]: n for n in json.loads(files["networks.json"])["networks"]}
    truth = {t["id"]: t for t in json.loads(files["truth.json"])["networks"]}
    decoys = json.loads(files["decoys.json"])
    decoys = decoys.get("networks", decoys)
    computes = {i: function(n, n["W2"], n["b2"]) for i, n in nets.items()}
    checks = Counter(
        {"network computes its formula": 0, "outer layers with the decoy's second layer compute the decoy": 0}
    )
    for i, t in truth.items():
        checks["network computes its formula"] += computes[i] == author["table"](t["formula"])[0]
        if t["decoy"] is not None:
            layer = decoys[i]
            same = function(nets[i], layer["W2"], layer["b2"]) == author["table"](t["decoy"])[0]
            checks["outer layers with the decoy's second layer compute the decoy"] += same

    mine = json.loads((DATA / "wsp1_score.json").read_text())["rows"]
    different, judged = [], 0
    by_way: dict[str, Counter[str]] = {}
    outer = {"plain": 0, "misleading": 0}
    tries: Counter[str] = Counter()
    with tarfile.open(DATA / "wsp1_raw.tar.xz") as t:
        for m in sorted((m for m in t.getmembers() if m.isfile()), key=lambda m: m.name):
            _, arm, name = m.name.split("/")
            i, raw = name.removesuffix(".json"), t.extractfile(m)
            assert raw
            last = json.loads(raw.read())["attempts"][-1]
            formula = (last["answer"] or {}).get("formula") if last["status"] == "replied" else None
            right = formula is not None and author["table"](formula)[0] == computes[i]
            judged += 1
            different += [f"{arm} {i}"] * (right != mine[arm][i]["right"])
            if arm == "outer":
                shown = author["support"](author["table"](truth[i]["decoy"] or truth[i]["formula"])[0])
                outer[truth[i]["group"]] += sorted(set((last["answer"] or {}).get("inputs") or [])) == shown
            if arm == "query":
                tries[f"{last['queries']} tries"] += 1
            key = f"{arm}, {truth[i]['size']}, way {truth[i]['way']}"
            by_way.setdefault(key, Counter())[mine[arm][i]["result"]] += 1
    return {
        "schema": "wsp1-recheck/v1",
        "digests_as_before_the_run": sha,
        "networks": dict(checks),
        "answers_judged": judged,
        "different": different,
        "outer_names_the_inputs_of_the_outer_layers": outer,
        "tries_used": dict(tries),
        "by_size_and_way": {k: dict(sorted(c.items())) for k, c in sorted(by_way.items())},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
