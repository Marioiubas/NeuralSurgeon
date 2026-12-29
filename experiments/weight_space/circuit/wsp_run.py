"""WSP-0: give every task to the writer, and every patch to the executor.

    python circuit/wsp_run.py tasks.json OUT

`OUT/<task>/` gets the base and, if there is a patch, one folder with everything needed to replay it.
`OUT/results.json` says what happened to each task. The writer proposes numbers; only the executor makes a network,
and only if the rules of the task allow it."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1] / "program")]
from wsp_patch import PROGRAM, SPEC, publish, write_op  # noqa: E402
from wsp_tensors import Refused, canonical, digest, dump, from_numbers, strict_json  # noqa: E402
from wsp_writer import Net, read_network, repair, write  # noqa: E402


def tensors(net: Net) -> dict[str, Any]:
    return {k: from_numbers(v.ravel().tolist(), v.shape) for k, v in net.items()}


def one(task: dict[str, Any], folder: Path) -> dict[str, Any]:
    if task["request"] == "write":
        new = write(task)
        base = {k: np.zeros_like(v) for k, v in new.items()}
        surface, most = sorted(base), sum(v.size for v in base.values())
    else:
        base = read_network(task["network"])
        new = repair(task)
        surface, most = sorted(task["surface"]), task["max_changed"]
    parent = tensors(base)
    data = dump(parent)
    folder.mkdir(parents=True)
    path = folder / "base.safetensors"
    path.write_bytes(data)
    path.chmod(0o444)
    spec = canonical({
        "schema": SPEC, "name": task["id"], "base": {"weights_digest": digest(data), "tied": []},
        "surface": surface, "budget": {"max_changed": most, "max_norm": None},
    })  # fmt: skip
    ops = []
    for k in sorted(base):
        a, b = base[k].ravel(), new[k].ravel()
        if len(places := np.flatnonzero(a != b)):
            ops.append(write_op(k, parent[k], {int(i): float(b[i]) for i in places}))
    program = canonical({
        "schema": PROGRAM, "spec_digest": digest(spec), "arm": "deterministic_code",
        "producer": "wsp0-writer/1", "ops": ops,
    })  # fmt: skip
    where = publish(folder, path, spec, program)
    record = json.loads((where / "record.json").read_text())
    return {
        "status": "patched",
        "folder": where.name,
        "changed": record["total_changed"],
        "norm": float.fromhex(record["norm"]),
    }


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    data = source.read_bytes()
    out.mkdir(parents=True)
    results = {}
    for task in strict_json(data)["tasks"]:
        began = time.perf_counter()
        try:
            r = one(task, out / task["id"])
        except Refused as e:
            r = {"status": "refused", "code": e.code, "reason": str(e)}
        except Exception as e:  # a crash is no refusal: the scorer counts it as wrong for every kind of task
            r = {"status": "crashed", "code": type(e).__name__, "reason": str(e)}
        results[task["id"]] = r | {"seconds": round(time.perf_counter() - began, 3)}
    text = json.dumps({"tasks": digest(data), "results": results}, indent=1)
    (out / "results.json").write_text(text + "\n")
    print(len(results), "tasks,", sum(r["status"] == "patched" for r in results.values()), "patched")


if __name__ == "__main__":
    main()
