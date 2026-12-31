"""C1 judging, as registered (C1_REGISTRATION.md, sections 4 and 5). Reads the raw files of c1.py, writes strict JSON.

python experiments/track_c/c1_analysis.py benchmarks/track_c/c1 benchmarks/track_c/c1/analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from neuralsurgeon.store import strict_json  # noqa: E402

ORDER = {"resid": 0, "attn": 1, "mlp": 2}
K = 10
REQUIRED = {"0.5b": 20, "1.5b": 20, "4b": 10}
PASS, STOP = 7, 5


def flat(values: dict[str, list[float]], comps: tuple[str, ...]) -> list[tuple[tuple[int, int, int], float]]:
    """[(site key, value)] with key (component order, layer, position) for the components asked."""
    out = []
    for s, v in values.items():
        c, li = s.split(":")
        if c in comps:
            out += [((ORDER[c], int(li), p), float(x)) for p, x in enumerate(v)]
    return sorted(out)


def top(rows, k=K, key=lambda x: x):
    """The k best sites by value (largest first); ties by component, then layer, then position."""
    return {s for s, _ in sorted(rows, key=lambda r: (-key(r[1]), r[0]))[:k]}


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def fact_measures(r: dict[str, Any]) -> dict[str, Any]:
    am = ("attn", "mlp")
    e, a, n = flat(r["exact"], am), flat(r["atp"], am), flat(r["norm"], am)
    assert [s for s, _ in e] == [s for s, _ in a] == [s for s, _ in n]
    te = top(e)
    e_all, a_all = flat(r["exact"], tuple(ORDER)), flat(r["atp"], tuple(ORDER))
    finite = all(math.isfinite(x) for _, x in e + a)
    return {
        "subject": r["subject"],
        "sites": len(e),
        "finite": finite,
        "overlap": len(te & top(a)),
        "overlap_all_sites": len(top(e_all) & top(a_all)),
        "overlap_abs": len(top(e, key=abs) & top(a, key=abs)),
        "overlap_norm_baseline": len(te & top(n)),
        "chance": K * K / len(e),
        "spearman": spearman([x for _, x in e], [x for _, x in a]),
    }


def edit_found(r: dict[str, Any], layer: int, method: str) -> bool:
    site = (ORDER["mlp"], layer, r["subject_last_pos"])
    return site in top(flat(r[method], ("attn", "mlp")))


def per_edit(r: dict[str, Any], layer: int) -> dict[str, Any]:
    took = bool(r.get("took"))
    return {
        "subject": r["subject"],
        "took": took,
        "exact": edit_found(r, layer, "exact") if took else None,
        "atp": edit_found(r, layer, "atp") if took else None,
        "status": r.get("status"),
    }


def judge_size(size: str, raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"size": size, "model": raw["model"], "finished": raw.get("finished", False)}
    facts = raw.get("A", {}).get("facts", [])
    per = [fact_measures(r) for r in facts]
    out["facts"] = per
    out["n_facts"] = len(per)
    edits = raw.get("B", {}).get("edits", [])
    took = [r for r in edits if r.get("took")]
    layer = raw["edit_layer"]
    out["B"] = {
        "edits": len(edits),
        "took": len(took),
        "exact_found": sum(edit_found(r, layer, "exact") for r in took),
        "atp_found": sum(edit_found(r, layer, "atp") for r in took),
        "per_edit": [per_edit(r, layer) for r in edits],
    }
    void = []
    if len(took) < 4:
        void.append(f"only {len(took)} planted edits took (at least 4 needed)")
    elif out["B"]["exact_found"] < 5:
        void.append(f"exact patching found the planted edit in {out['B']['exact_found']} of {len(took)} (5 needed)")
    if len(per) < REQUIRED[size]:
        void.append(f"{len(per)} of {REQUIRED[size]} usable facts finished")
    if any(not m["finite"] for m in per):
        void.append("a value is not finite")
    m = {
        k: (mean(x[k] for x in per) if per else None)
        for k in ("overlap", "overlap_all_sites", "overlap_abs", "overlap_norm_baseline", "chance")
    }
    sp = [x["spearman"] for x in per if x["spearman"] is not None]
    m["spearman_median"] = median(sp) if sp else None
    out["means"] = m
    out["atp_above_norm_baseline"] = None if not per else m["overlap"] > m["overlap_norm_baseline"]
    if void:
        out |= {"status": "void", "void_reasons": void, "passed": None}
    else:
        b_ok = out["B"]["atp_found"] >= out["B"]["exact_found"] - 1
        out["passed"] = m["overlap"] >= PASS and b_ok
        out["status"] = "passed" if out["passed"] else "not passed"
        out["B"]["atp_ok"] = b_ok
    return out


def judge(folder: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"registration": "experiments/track_c/C1_REGISTRATION.md", "sizes": {}}
    for size in ("0.5b", "1.5b", "4b"):
        p = folder / f"{size}.json"
        res["sizes"][size] = (
            judge_size(size, json.loads(p.read_text())) if p.exists() else {"status": "not run", "passed": None}
        )
    s15 = res["sizes"]["1.5b"]
    res["stop"] = s15.get("status") not in ("void", "not run") and s15["means"]["overlap"] < STOP
    statuses = [res["sizes"][s]["status"] for s in res["sizes"]]
    res["passed"] = all(s == "passed" for s in statuses)
    res["verdict"] = "passed" if res["passed"] else ("stopped at 1.5B" if res["stop"] else "not passed")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    res = judge(a.folder)
    a.out.write_text(strict_json(res, indent=1) + "\n")
    for s, r in res["sizes"].items():
        print(
            s,
            r["status"],
            r.get("means"),
            r.get("B", {}) and {k: r["B"][k] for k in ("took", "exact_found", "atp_found")},
        )
    print("verdict:", res["verdict"])


if __name__ == "__main__":
    main()
