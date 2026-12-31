"""L1 analysis: H1-H3 exactly as registered (L1_REGISTRATION.md section 4), from the run's raw JSON.

python experiments/looped/l1_analysis.py benchmarks/looped/l1/run.json benchmarks/looped/l1/judged.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

TRAINED = 4
EPS = 1e-9
ARMS = ("R", "R-mean", "C")
H1_BARS = {
    "efficacy>=0.9": ("efficacy", lambda x: x >= 0.9 - EPS),
    "paraphrase>=0.7": ("paraphrase", lambda x: x >= 0.7 - EPS),
    "neighbourhood>=0.9": ("neighbourhood", lambda x: x >= 0.9 - EPS),
    "world_drop<=5": ("world_drop_points", lambda x: x <= 5 + EPS),
    "ppl_change<=0.02": ("ppl_change", lambda x: x <= 0.02 + EPS),
}


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def rates(facts: list[dict], arm: str, count: str) -> dict[str, Any]:
    eff = [bool(f["arms"][arm][count]["efficacy"]) for f in facts]
    par = [bool(p) for f in facts for p in f["arms"][arm][count]["paraphrase"]]
    out: dict[str, Any] = {
        "n_facts": len(eff),
        "efficacy": mean([float(x) for x in eff]),
        "efficacy_ci95": wilson(sum(eff), len(eff)),
        "paraphrase": mean([float(x) for x in par]),
        "paraphrase_ci95_pooled": wilson(sum(par), len(par)),
    }
    side = [f["arms"][arm][count]["side"] for f in facts if f["arms"][arm][count].get("side") is not None]
    if side:
        world = mean([s["world"] for s in side])
        out |= {
            "n_side": len(side),
            "neighbourhood": mean([s["neighbourhood"] for s in side]),
            "world": world,
            "world_drop_points": None if world is None else 100 * (1 - world),
            "ppl_change": mean([s["ppl_change"] for s in side]),
        }
    return out


def h2(table: dict[str, dict], usable: list[str]) -> dict[str, Any]:
    e4, p4 = table[str(TRAINED)]["efficacy"], table[str(TRAINED)]["paraphrase"]
    others = [c for c in usable if c != str(TRAINED)]
    if e4 is None or e4 < 0.5:
        return {"verdict": "not testable", "why": f"efficacy at {TRAINED} loops is {e4}, below 0.5", "counts": others}
    worst = {
        c: {"efficacy_loss": e4 - table[c]["efficacy"], "paraphrase_loss": p4 - table[c]["paraphrase"]} for c in others
    }
    if any(w["efficacy_loss"] >= 0.4 - EPS for w in worst.values()):
        v = "breaks"
    elif all(w["efficacy_loss"] <= 0.2 + EPS and w["paraphrase_loss"] <= 0.2 + EPS for w in worst.values()):
        v = "holds"
    else:
        v = "partial"
    return {"verdict": v, "counts": others, "losses": worst}


def h3(tables: dict[str, dict], arm: str, usable: list[str]) -> dict[str, Any]:
    t, c = tables[arm], tables["C"]
    e4, c4 = t[str(TRAINED)]["efficacy"], c[str(TRAINED)]["efficacy"]
    lossy = [n for n in usable if n != str(TRAINED) and e4 - t[n]["efficacy"] > 0.2 + EPS]
    if not lossy:
        return {"verdict": "no loss above 0.2", "counts": []}
    keeps = {n: c4 - c[n]["efficacy"] <= 0.2 + EPS for n in lossy}
    if all(keeps.values()):
        v = "edit-specific"
    elif not any(keeps.values()):
        v = "property of the model at that depth"
    else:
        v = "mixed"
    return {"verdict": v, "counts": lossy, "context_keeps": keeps}


def analyse(log: dict[str, Any]) -> dict[str, Any]:
    if str(log.get("status", "")).startswith("void"):
        return {"verdict": "void", "why": log["status"]}
    facts = log["facts"]
    counts = [str(c) for c in log["settings"]["counts"]]
    usable = [c for c in counts if log["reference"][c]["usable"]]
    tables = {arm: {c: rates(facts, arm, c) for c in counts} for arm in ARMS}
    r4 = tables["R"][str(TRAINED)]
    bars = {name: (None if r4.get(k) is None else bool(ok(r4[k]))) for name, (k, ok) in H1_BARS.items()}
    out = {
        "registration": "experiments/looped/L1_REGISTRATION.md",
        "status": log.get("status"),
        "layer": log.get("layer"),
        "n_test_facts": len(facts),
        "known_at_trained_excluded": log.get("known_at_trained", []),
        "usable_counts": usable,
        "unusable_counts": [c for c in counts if c not in usable],
        "rates": tables,
        "H1": {"bars": bars, "holds": all(v is True for v in bars.values())},
        "H2": {arm: h2(tables[arm], usable) for arm in ("R", "R-mean")},
        "H3": {arm: h3(tables, arm, usable) for arm in ("R", "R-mean")},
        "note": "0.2 is 4 facts of 20; a verdict near a threshold is weak evidence (registration section 4).",
    }
    if len(facts) < 12:
        out["verdict"] = "void"
        out["why"] = f"{len(facts)} test facts measured, fewer than 12"
    return out


def main() -> None:
    log = json.loads(Path(sys.argv[1]).read_text())
    out = analyse(log)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: out.get(k) for k in ("H1", "H2", "H3", "usable_counts", "verdict")}, indent=1))


if __name__ == "__main__":
    main()
