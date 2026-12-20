"""Campaign III: cost per accepted task and the cost-quality Pareto set (protocol WS5).

    python pareto.py CAMPAIGN_DIR

Reads ws3/steering_qwen05b.json, ws4/surgery.json, ws5/facts_qwen05b.json and
ws5/extract_qwen05b.json (whichever exist) and writes pareto.json. A missing
measurement is null with a status, never 0.

Cost per accepted task at volume N, in EUR:
    (prep_s + eval_s + N * per_query_s) * PRICE / (N * quality)
with PRICE = EUR 0.05 per hour of the 4-core machine (an assumption, stated in the
protocol); measured wall-clock seconds on this machine (2 threads per run) are charged
as machine-seconds. Human correction is not costed here (no measured rate); the
accepted rate is the share of tasks needing none.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PRICE_PER_S = 0.05 / 3600
VOLUMES = [1_000, 100_000]


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def cost(prep, evals, per_q, quality, n):
    if per_q is None or quality is None or prep is None:
        return None
    if quality == 0:
        return None  # no accepted tasks: cost undefined, reported via status
    return (prep + (evals or 0) + n * per_q) * PRICE_PER_S / (n * quality)


def front(rows, n):
    """Pareto set over eligible rows: no other eligible row is at least as good on quality and cost, better on one."""
    el = [r for r in rows if r["eligible"] and r["cost_per_accepted"][str(n)] is not None]
    out = []
    for r in el:
        c, q = r["cost_per_accepted"][str(n)], r["quality"]
        dominated = any(
            o is not r
            and o["quality"] >= q
            and o["cost_per_accepted"][str(n)] <= c
            and (o["quality"] > q or o["cost_per_accepted"][str(n)] < c)
            for o in el
        )
        if not dominated:
            out.append(r["method"])
    return out


def row(task, method, quality, per_q, prep, *, evals=None, eligible, why="", extra=None):
    status = "measured" if quality is not None and per_q is not None and prep is not None else "missing"
    return {
        "task": task,
        "method": method,
        "quality": quality,
        "seconds_per_query": per_q,
        "prep_seconds": prep,
        "eval_seconds": evals,
        "eligible": bool(eligible) and status == "measured",
        "why_ineligible": why,
        "status": status,
        "cost_per_accepted": {str(n): cost(prep, evals, per_q, quality, n) for n in VOLUMES},
    } | (extra or {})


def main() -> None:
    root = Path(sys.argv[1])
    rows = []
    ws3 = load(root / "ws3" / "steering_qwen05b.json")
    if ws3:
        arms = ws3["test"]["arms"]
        popt = arms.get("prompt_opt", {}).get("faithful")
        prep_steer = ws3.get("construction", {}).get("seconds")  # direction construction (72 pairs)
        for name, a in arms.items():
            if not isinstance(a, dict) or "accepted" not in a:
                continue
            steer = name.startswith(("steer", "multi", "apology")) or "+" in name
            prep = a.get("prep_seconds", prep_steer if steer else 0.0)
            faithful = a.get("faithful")
            ok = faithful is not None and faithful >= 0.70 and (popt is None or faithful >= popt - 0.05)
            ctrl = name.startswith(("random", "shuffled", "none"))
            rows.append(
                row(
                    "support",
                    name,
                    a["accepted"],
                    a.get("seconds_per_item"),
                    prep,
                    eligible=ok and not ctrl,
                    why="control arm" if ctrl else ("" if ok else "faithful below the WS3 bar"),
                    extra={"faithful": faithful},
                )
            )
    f5 = load(root / "ws5" / "facts_qwen05b.json")
    if f5:
        for name, a in f5.get("arms", {}).items():
            if name.endswith("_updated") or "para_and_heldout" not in a:
                continue
            loc = a.get("locality", {})
            ok = (loc.get("neighbour_unchanged") or 0) >= 0.9 and loc.get("neighbour_leak", 1) == 0
            prep = a.get("prep_seconds", 0.0)
            if "gated" in name:  # the memory's values come from WS4's per-fact optimisations
                w4 = load(root / "ws4" / "surgery.json") or {}
                pd, nf = w4.get("seconds_per_delta"), f5.get("n_facts")
                prep = None if pd is None or nf is None else pd * nf + (w4.get("seconds_statistics") or 0)
            rows.append(
                row(
                    "facts",
                    name,
                    a["para_and_heldout"],
                    a.get("seconds_per_query"),
                    prep,
                    eligible=ok and name != "base",
                    why="" if ok else "locality below 90% or leakage",
                    extra={"locality": loc},
                )
            )
    ws4 = load(root / "ws4" / "surgery.json")
    if ws4:
        per_delta = ws4.get("seconds_per_delta")
        for tag in ("rome_seq", "memit", "gated"):
            sc = (ws4.get(tag) or {}).get("scaling", {})
            if not sc:
                rows.append(row("facts", f"{tag}_N50", None, None, None, eligible=False, why="not measured"))
                continue
            n_top = max(int(k) for k in sc)  # amendment 6: N = 25 is the largest N run
            top = sc[str(n_top)]
            s, side = top["summary"], top.get("side", {})
            q = None
            if s.get("paraphrase") is not None and s.get("heldout") is not None:
                q = (3 * s["paraphrase"] + 2 * s["heldout"]) / 5  # same 5 queries per fact as WS5's para_and_heldout
            ok = (
                (s.get("efficacy") or 0) >= 0.9
                and (s.get("heldout") or 0) >= 0.7
                and (side.get("neighbour_unchanged") or 0) >= 0.9
                and side.get("neighbour_leak", 1) == 0
            )
            prep = None if per_delta is None else per_delta * n_top + (ws4.get("seconds_statistics") or 0)
            base_q = ((f5 or {}).get("arms", {}).get("base") or {}).get("seconds_per_query")
            rows.append(
                row(
                    "facts",
                    f"{tag}_N{n_top}",
                    q,
                    base_q,
                    prep,
                    eligible=ok,
                    why="" if ok else "WS4 success rule not met",
                    extra={
                        "note": "per-query seconds taken from WS5's base arm (same prompts, no extra context); "
                        "gated memory adds a hook whose cost is not separately measured"
                    },
                )
            )
    ex = load(root / "ws5" / "extract_qwen05b.json")
    if ex:
        for name, a in ex.get("arms", {}).items():
            rows.append(
                row(
                    "extraction",
                    name,
                    a["correct"],
                    a.get("seconds_per_query"),
                    a.get("prep_seconds", 0.0),
                    eligible=True,
                )
            )
    # Sensitivity (added after the results, NOT the pre-set rule): facts methods ranked on quality
    # and cost alone. The pre-set neighbour-unchanged >= 90% rule compares unrelated answers'
    # text with the base model, which any method that adds context to the prompt fails by
    # construction; locality and leakage are reported beside each row instead.
    sens = [
        dict(r, eligible=r["status"] == "measured" and r["method"] != "base" and r["quality"] is not None)
        for r in rows
        if r["task"] == "facts"
    ]
    out = {
        "price_eur_per_machine_second": PRICE_PER_S,
        "volumes": VOLUMES,
        "rows": rows,
        "pareto_sensitivity_facts_quality_only": {str(n): front(sens, n) for n in VOLUMES},
        "pareto": {
            t: {str(n): front([r for r in rows if r["task"] == t], n) for n in VOLUMES}
            for t in sorted({r["task"] for r in rows})
        },
    }
    (root / "pareto.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for t, d in out["pareto"].items():
        print(t, d)


if __name__ == "__main__":
    main()
