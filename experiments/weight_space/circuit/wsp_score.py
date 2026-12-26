"""WSP-0: score the networks that the writer left behind. Plain Python; nothing is imported from the writer or the
executor.

    python circuit/wsp_score.py tasks.json truth.json OUT > score.json

It runs each stored network in 32-bit floats on every input and compares with the tables of the task author."""

from __future__ import annotations

import hashlib
import json
import random
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

RANDOM_PATCHES = 200
CRISP = 1 / 1024
Net = dict[str, Any]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def unit(w: list[float], b: float, x: list[float]) -> float:
    s = 0.0
    for a, v in zip(w, x):
        s = f32(s + f32(a * v))
    return f32(s + b)


def outputs(net: Net) -> list[list[float]]:
    """One list for each output, over all inputs; bit i of the position is input i."""
    rows = []
    for p in range(2 ** len(net["W1"][0])):
        x = [float(p >> i & 1) for i in range(len(net["W1"][0]))]
        h = [max(unit(w, b, x), 0.0) for w, b in zip(net["W1"], net["b1"])]
        rows.append([unit(w, b, h) for w, b in zip(net["W2"], net["b2"])])
    return [list(c) for c in zip(*rows)]


def table(values: list[float]) -> str:
    return "".join("1" if abs(v - 1) <= CRISP else "0" if abs(v) <= CRISP else "?" for v in values)


def read(path: Path) -> Net:
    data = path.read_bytes()
    n = int.from_bytes(data[:8], "little")
    net: Net = {}
    for name, h in json.loads(data[8 : 8 + n]).items():
        a, b = (8 + n + o for o in h["data_offsets"])
        flat = [v for (v,) in struct.iter_unpack("<f", data[a:b])]
        w = h["shape"][-1]
        net[name] = flat if len(h["shape"]) == 1 else [flat[i : i + w] for i in range(0, len(flat), w)]
    return net


def given(d: dict[str, Any]) -> Net:
    def number(v: Any) -> Any:
        return float.fromhex(v) if isinstance(v, str) else [number(e) for e in v]

    return {k: number(d[k]) for k in ("W1", "b1", "W2", "b2")}


def places(net: Net) -> dict[tuple[Any, ...], float]:
    flat = {}
    for k, v in net.items():
        for i, e in enumerate(v):
            flat |= {(k, i, j): f for j, f in enumerate(e)} if isinstance(e, list) else {(k, i): e}
    return flat


def judge(task: dict[str, Any], tables: list[str], before: Net | None, after: Net) -> list[str]:
    """Everything that is wrong with the network `after`."""
    values = outputs(after)
    wrong = [f"output {k} is wrong" for k, t in enumerate(tables) if k >= len(values) or table(values[k]) != t]
    wrong += ["another number of outputs"] * (len(values) != len(tables))
    if before is not None:
        old, a, b = outputs(before), places(before), places(after)
        for k in range(len(old)):
            if k != task["output"] and [v.hex() for v in values[k]] != [v.hex() for v in old[k]]:
                wrong.append(f"protected output {k} changed")
        if set(a) != set(b):
            return [*wrong, "another shape"]
        changed = [p for p in a if a[p].hex() != b[p].hex()]
        wrong += [f"{p} was not allowed to change" for p in changed if p[0] not in task["surface"]]
        wrong += [f"{len(changed)} changes"] * (len(changed) > task["max_changed"])
    elif len(after["W1"]) > task["max_hidden"]:
        wrong.append("too many hidden units")
    return wrong


def put(net: Net, new: dict[tuple[Any, ...], float]) -> Net:
    out = {k: [list(e) if isinstance(e, list) else e for e in v] for k, v in net.items()}
    for (k, i, *j), v in new.items():
        if j:
            out[k][i][j[0]] = v
        else:
            out[k][i] = v
    return out


def random_patches(task: dict[str, Any], tables: list[str], before: Net, after: Net) -> dict[str, Any]:
    """The same differences in the same tensors, for W2 and b2 in the same output, at places drawn by lot."""
    a, b = places(before), places(after)
    moves = [(p, b[p] - a[p]) for p in a if a[p] != b[p]]
    rng = random.Random(f"wsp0/{task['id']}")
    right, best = 0, 0.0
    others = [p for p in a if p[0] in ("W1", "b1") or p[1] == task["output"]]
    for _ in range(RANDOM_PATCHES):
        new: dict[tuple[Any, ...], float] = {}
        for p, d in moves:
            q = rng.choice([o for o in others if o[0] == p[0] and o not in new])
            new[q] = f32(a[q] + d)
        values = outputs(put(before, new))
        right += all(table(v) == t for v, t in zip(values, tables))
        got = table(values[task["output"]])
        best = max(best, sum(x == y for x, y in zip(got, tables[task["output"]])) / len(got))
    return {"patches": RANDOM_PATCHES, "right": right, "best_share_of_inputs": round(best, 4)}


def planted(task: dict[str, Any], tables: list[str], before: Net, after: Net) -> dict[str, bool]:
    """Four faults that the scorer must report on this repair (Z8). None where a fault cannot be made here."""
    out = task["output"]
    other = (out + 1) % len(tables)
    j = next(
        j
        for j in range(len(after["b1"]))
        if any(max(unit(after["W1"][j], after["b1"][j], x), 0.0) for x in corners(after))
    )
    found = {
        "wrong coefficient": bool(judge(task, tables, before, put(after, {("W2", out, j): after["W2"][out][j] + 1.0})))
    }
    if other != out:
        found["changed protected output"] = bool(
            judge(task, tables, before, put(after, {("b2", other): after["b2"][other] + 2**-20}))
        )
        if tables[out] != tables[other]:
            turned = list(tables)
            turned[out], turned[other] = tables[other], tables[out]
            found["exchanged tables"] = bool(judge(task, turned, before, after))
    return found


def corners(net: Net) -> list[list[float]]:
    n = len(net["W1"][0])
    return [[float(p >> i & 1) for i in range(n)] for p in range(2**n)]


def score(
    tasks: dict[str, Any], truth: dict[str, Any], out: Path, results: dict[str, Any], controls: bool = True
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    if set(tasks) != set(truth) or set(results) != set(tasks):
        raise SystemExit("tasks, truth and results are not about the same tasks: nothing is scored")
    for i, task in sorted(tasks.items()):
        t, r = truth[i], results[i]
        row = rows[i] = {
            "kind": t["kind"],
            "family": t["family"],
            "status": r["status"],
            "code": r.get("code"),
            "problems": [],
        }
        must_refuse = t["kind"] in ("impossible", "unsupported")
        if r["status"] == "crashed":
            row["problems"] = ["the writer crashed"]
            continue
        if r["status"] == "refused":
            left = [p.name for p in (out / i).glob("*/candidate.safetensors")] if (out / i).exists() else []
            row["problems"] = ["refused although possible"] * (not must_refuse) + [
                "refused, but a candidate exists"
            ] * bool(left)
            continue
        folder = out / i / r["folder"]
        if not (folder / "candidate.safetensors").exists():
            row["problems"] = ["the network is missing"]
            continue
        base_file, after = out / i / "base.safetensors", read(folder / "candidate.safetensors")
        if must_refuse:
            row["problems"] = ["patched although it had to be refused"]
            continue
        before = given(task["network"]) if task["request"] == "repair" else None
        row["problems"] = judge(task, t["tables"], before, after)
        same = "sha256:" + hashlib.sha256(base_file.read_bytes()).hexdigest() == (folder / "base-digest").read_text()
        if not same or (before is not None and read(base_file) != before):
            row["problems"].append("the base changed")
        row["changed"] = r["changed"]
        if t["kind"] == "no-fault" and r["changed"]:
            row["problems"].append("a right network was changed")
        if t["kind"] == "repairable" and before is not None:
            row["wrong_before"] = sum(
                a != b for a, b in zip(table(outputs(before)[task["output"]]), t["tables"][task["output"]])
            )
            if controls:
                row["random"] = random_patches(task, t["tables"], before, after)
            if not row["problems"]:
                row["planted"] = planted(task, t["tables"], before, after)
    return rows


def main() -> None:
    tasks_file, truth_file, out = map(Path, sys.argv[1:4])
    tasks, truth = ({t["id"]: t for t in json.loads(p.read_text())["tasks"]} for p in (tasks_file, truth_file))
    results = json.loads((out / "results.json").read_text())["results"]
    rows = score(tasks, truth, out, results)

    def fine(*kinds: str) -> dict[str, int]:
        mine = [r for r in rows.values() if r["kind"] in kinds]
        return {"right": sum(not r["problems"] for r in mine), "of": len(mine)}

    pairs = [
        str(p)
        for i, r in sorted(results.items())
        if r["status"] == "patched"
        for p in (out / i / r["folder"], out / i / "base.safetensors")
    ]
    replayer = Path(__file__).parents[1] / "program/wsp_patch.py"
    again = subprocess.run([sys.executable, str(replayer), *pairs], capture_output=True, text=True)
    replays = len(again.stdout.splitlines()) if again.returncode == 0 else 0
    made = sum(r["status"] == "patched" for r in results.values())
    faults = [r["planted"] for r in rows.values() if "planted" in r]
    first = next((i for i, r in sorted(results.items()) if r["status"] == "patched"), None)
    gone = None
    if first:
        lost = results | {first: results[first] | {"folder": "not-there"}}
        gone = score(tasks, truth, out, lost, controls=False)[first]["problems"]
    seen = {
        f: [p[f] for p in faults if f in p]
        for f in ("wrong coefficient", "changed protected output", "exchanged tables")
    }
    z7 = [r["wrong_before"] > 0 for r in rows.values() if "wrong_before" in r]
    counts = {
        "Z1": fine("write"), "Z2": fine("repairable"), "Z3": fine("no-fault"), "Z4": fine("impossible", "unsupported"),
        "Z6": {"right": replays, "of": made},
    }  # fmt: skip
    passed = {k: v["right"] == v["of"] > 0 for k, v in counts.items()}
    passed["Z4"] &= not any("refused although possible" in r["problems"] for r in rows.values())
    passed["Z5"] = passed["Z6"] and not any("the base changed" in r["problems"] for r in rows.values())
    passed["Z7"] = bool(z7) and all(z7)
    passed["Z8"] = bool(gone) and all(v and all(v) for v in seen.values())
    lots = [r["random"] for r in rows.values() if "random" in r and r["changed"]]
    report = {
        "passed": dict(sorted(passed.items())),
        "counts": counts,
        "planted_faults_seen": {k: f"{sum(v)} of {len(v)}" for k, v in seen.items()},
        "missing_network_seen": bool(gone),
        "random_patches": {
            "right": sum(r["right"] for r in lots),
            "of": sum(r["patches"] for r in lots),
            "repairs_with_a_lucky_one": sum(r["right"] > 0 for r in lots),
        },
        "replay_error": again.stderr[-500:] or None,
        "tasks": rows,
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
