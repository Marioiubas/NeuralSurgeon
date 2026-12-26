"""WSP-0: check the networks again with the evaluator of the task author, which was written without sight of this code.

    python experiments/weight_space/circuit/wsp_recheck.py > benchmarks/weight_space/wsp0_recheck.json

It also carries out the author's own repairs for the refused tasks, to show that those tasks were possible."""

from __future__ import annotations

import json
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from wsp_score import read

DATA = Path(__file__).resolve().parents[3] / "benchmarks/weight_space"


def main() -> None:
    with tarfile.open(DATA / "wsp0_author.tar.xz") as t:
        source = t.extractfile("check.py")
        answers = t.extractfile("private.json")
        assert source and answers
        text, known = source.read().decode(), json.load(answers)
    lines = text.split("\n# ---- impossibility proofs")[0].splitlines()
    kept = [line for line in lines if not line.startswith(("import numpy", "D = ", "L = ", "tasks, truth"))]
    author: dict[str, Any] = {}
    exec("\n".join(kept), author)  # the author's functions for running a network, from the archive in this repository
    tasks, truth = (
        {t["id"]: t for t in json.loads((DATA / f"wsp0_{n}.json").read_text())["tasks"]} for n in ("tasks", "truth")
    )
    mine = json.loads((DATA / "wsp0_score.json").read_text())["tasks"]
    networks, different, possible = 0, [], {}
    with tempfile.TemporaryDirectory() as d, tarfile.open(DATA / "wsp0_raw.tar.xz") as t:
        t.extractall(d, filter="data")
        for i, row in sorted(mine.items()):
            want = truth[i]["tables"]
            if row["status"] == "patched":
                folder = next(Path(d, i).glob("*/candidate.safetensors"))
                net = read(folder)
                y = author["outs"](net | {"n": len(net["W1"][0])})
                right = [author["otab"](y, o) for o in range(len(want))] == want
                networks += 1
                different += [i] * (right != (not row["problems"]))
            elif row["problems"]:
                net = author["parse"](tasks[i]["network"])
                for name, at, value in known[i]["patch"]:
                    place = net[name] if len(at) == 1 else net[name][at[0]]
                    place[at[-1]] = float.fromhex(value)
                y = author["outs"](net)
                right = [author["otab"](y, o) for o in range(len(want))] == want
                possible[i] = {"numbers": len(known[i]["patch"]), "right": right}
    print(json.dumps({"networks": networks, "different": different, "refused_but_possible": possible}, indent=1))


if __name__ == "__main__":
    main()
