"""L2 analysis: the measures and verdict exactly as registered (L2_REGISTRATION.md sections 4 and 5), from the raw JSON.

python experiments/looped/l2_analysis.py benchmarks/looped/l2/run.json benchmarks/looped/l2/judged.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

COMPONENTS = ("resid", "attn", "mlp")
K = 10
PASS, UNRELIABLE = 7.0, 5.0
A_MIN, B_MIN_TOOK, B_MIN_EXACT = 16, 4, 5
HLOOP_SHARE = 0.75  # 15 of 20
COVERAGE_BAR = 0.8
C1_RAW = Path(__file__).resolve().parents[2] / "benchmarks/track_c/c1"

Site = tuple[int, int, int, int]  # (component index, layer, loop or 0 for the layer level, position index)


def parse(k: str) -> tuple[str, int, str]:
    c, li, t = k.split(":")
    return c, int(li), t


def table(values: dict[str, list[float]], comps: tuple[str, ...], level: str) -> dict[Site, float]:
    """Sites of the given components; level "loop" (loops 1..4) or "layer" (the "all" entries)."""
    out = {}
    for k, vs in values.items():
        c, li, t = parse(k)
        if c not in comps or (t == "all") != (level == "layer"):
            continue
        for p, v in enumerate(vs):
            out[(COMPONENTS.index(c), li, 0 if t == "all" else int(t), p)] = float(v)
    return out


def at_positions(values: dict[str, list[float]], positions: list[int]) -> dict[str, list[float]]:
    """AtP and norm are stored at every position; keep the measured ones, in the measured order."""
    return {k: [vs[p] for p in positions] for k, vs in values.items()}


def layer_sum(values: dict[str, list[float]]) -> dict[str, list[float]]:
    """AtP's layer-level estimate: the sum of its per-loop estimates."""
    out: dict[str, list[float]] = {}
    for k, vs in values.items():
        c, li, _ = parse(k)
        s = out.setdefault(f"{c}:{li}:all", [0.0] * len(vs))
        for i, v in enumerate(vs):
            s[i] += v
    return out


def top(t: dict[Site, float], k: int = K, absolute: bool = False) -> list[Site]:
    """Largest first (signed, or by absolute value); ties by component, layer, loop, position."""
    return sorted(t, key=lambda s: (-(abs(t[s]) if absolute else t[s]), s))[:k]


def overlap(a: dict[Site, float], b: dict[Site, float], absolute: bool = False) -> int:
    return len(set(top(a, absolute=absolute)) & set(top(b, absolute=absolute)))


def chance(n: int, k: int = K) -> float:
    return k * k / n if n else 0.0


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for m in range(i, j + 1):
            r[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: dict[Site, float], b: dict[Site, float]) -> float | None:
    keys = sorted(a)
    if len(keys) < 3:
        return None
    ra, rb = ranks([a[k] for k in keys]), ranks([b[k] for k in keys])
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return None if va == 0 or vb == 0 else cov / math.sqrt(va * vb)


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def loop_only(t: dict[Site, float], loop: int) -> dict[Site, float]:
    return {s: v for s, v in t.items() if s[2] == loop}


def fact_measures(f: dict, loops: int) -> dict[str, Any]:
    pos = f["positions"]
    atp_m, norm_m = at_positions(f["atp"], pos), at_positions(f["norm"], pos)
    am = ("attn", "mlp")
    ex, at, nm = table(f["exact"], am, "loop"), table(atp_m, am, "loop"), table(norm_m, am, "loop")
    ex_all, at_all = table(f["exact"], COMPONENTS, "loop"), table(atp_m, COMPONENTS, "loop")
    ex_l, at_l = table(f["exact"], am, "layer"), table(layer_sum(atp_m), am, "layer")
    err = {t: mean([abs(at[s] - ex[s]) for s in loop_only(ex, t)]) for t in range(1, loops + 1)}
    # coverage: AtP's top 10 over every position, attn and mlp, per loop; share at measured positions
    at_every = table(f["atp"], am, "loop")
    cov = sum(1 for s in top(at_every) if s[3] in set(pos)) / K
    return {
        "subject": f["subject"],
        "n_sites": len(ex),
        "positions": pos,
        "primary_overlap": overlap(ex, at),
        "norm_overlap": overlap(ex, nm),
        "chance": chance(len(ex)),
        "overlap_incl_resid": overlap(ex_all, at_all),
        "overlap_abs": overlap(ex, at, absolute=True),
        "spearman": spearman(ex, at),
        "spearman_by_loop": {str(t): spearman(loop_only(ex, t), loop_only(at, t)) for t in range(1, loops + 1)},
        "overlap_by_loop": {str(t): overlap(loop_only(ex, t), loop_only(at, t)) for t in range(1, loops + 1)},
        "layer_level_overlap": overlap(ex_l, at_l),
        "error_by_loop": {str(t): err[t] for t in err},
        "coverage": cov,
        "exact_top10": [list(s) for s in top(ex)],
        "atp_top10": [list(s) for s in top(at)],
    }


def planted(e: dict, layer: int, loops: int) -> dict[str, Any]:
    """Rank of mlp at the edit layer, at the subject's last token (position index 0), among layer-level attn/mlp."""
    am = ("attn", "mlp")
    pos = e["positions"]
    atp_m = at_positions(e["atp"], pos)
    ex_l, at_l = table(e["exact"], am, "layer"), table(layer_sum(atp_m), am, "layer")
    site = (COMPONENTS.index("mlp"), layer, 0, 0)

    def rank(t, s=site):
        return sorted(t, key=lambda x: (-t[x], x)).index(s) + 1

    ex, at = table(e["exact"], am, "loop"), table(atp_m, am, "loop")
    per_loop = {}
    for t in range(1, loops + 1):
        s = (site[0], layer, t, 0)
        per_loop[str(t)] = {"exact_rank": rank(loop_only(ex, t), s), "atp_rank": rank(loop_only(at, t), s),
                            "exact": ex[s], "atp": at[s]}  # fmt: skip
    r_ex, r_at = rank(ex_l), rank(at_l)
    return {"subject": e["subject"], "exact_rank": r_ex, "atp_rank": r_at, "exact_found": r_ex <= K,
            "atp_found": r_at <= K, "exact_value": ex_l[site], "atp_value": at_l[site],
            "per_loop": per_loop}  # fmt: skip


def c1_overlaps() -> dict[str, dict[str, int]]:
    """C1's per-fact primary overlaps at 0.5B and 1.5B, for the side-by-side description (not a test)."""
    out: dict[str, dict[str, int]] = {}
    for size in ("0.5b", "1.5b"):
        path = C1_RAW / f"{size}.json"
        if not path.exists():
            continue
        for f in json.loads(path.read_text())["A"]["facts"]:
            ex = {(COMPONENTS.index(k.split(":")[0]), int(k.split(":")[1]), 0, p): v
                  for k, vs in f["exact"].items() if not k.startswith("resid") for p, v in enumerate(vs)}  # fmt: skip
            at = {(COMPONENTS.index(k.split(":")[0]), int(k.split(":")[1]), 0, p): v
                  for k, vs in f["atp"].items() if not k.startswith("resid") for p, v in enumerate(vs)}  # fmt: skip
            out.setdefault(f["subject"], {})[size] = overlap(ex, at)
    return out


def analyse(log: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"registration": "experiments/looped/L2_REGISTRATION.md", "status": log.get("status")}
    if str(log.get("status", "")).startswith("void"):
        return out | {"verdict": "void", "why": log["status"]}
    loops, layer = log["loops"], log["edit_layer"]
    a_all = log["A"]["facts"]
    a = [f for f in a_all if f["check"]["passed"]]
    out["A_not_judged_check_failed"] = [f["subject"] for f in a_all if not f["check"]["passed"]]
    out["A_skipped"] = log["A"]["skipped"]
    per = [fact_measures(f, loops) for f in a]
    out["A"] = per
    n = len(per)
    out["n_A"] = n
    summary = {
        "primary_overlap_mean": mean([p["primary_overlap"] for p in per]),
        "norm_overlap_mean": mean([p["norm_overlap"] for p in per]),
        "chance_mean": mean([p["chance"] for p in per]),
        "overlap_incl_resid_mean": mean([p["overlap_incl_resid"] for p in per]),
        "overlap_abs_mean": mean([p["overlap_abs"] for p in per]),
        "spearman_median": median([p["spearman"] for p in per]),
        "spearman_by_loop_median": {str(t): median([p["spearman_by_loop"][str(t)] for p in per])
                                    for t in range(1, loops + 1)},
        "overlap_by_loop_mean": {str(t): mean([p["overlap_by_loop"][str(t)] for p in per])
                                 for t in range(1, loops + 1)},
        "layer_level_overlap_mean": mean([p["layer_level_overlap"] for p in per]),
        "coverage_mean": mean([p["coverage"] for p in per]),
    }  # fmt: skip
    out["A_summary"] = summary
    need = math.ceil(HLOOP_SHARE * n)
    first = sum(1 for p in per if p["error_by_loop"]["1"] > p["error_by_loop"][str(loops)])
    lastl = sum(1 for p in per if p["error_by_loop"][str(loops)] > p["error_by_loop"]["1"])
    out["H_loop"] = {
        "facts": n, "needed": need, "err1_gt_errlast": first, "errlast_gt_err1": lastl,
        "verdict": "larger at the first loop" if n and first >= need
        else "larger at the last loop" if n and lastl >= need else "not loop-dependent by this test",
    }  # fmt: skip
    b = log.get("B", {"edits": []})
    took = [e for e in b["edits"] if e.get("took")]
    judged_b = [e for e in took if e.get("check", {}).get("passed")]
    out["B"] = [planted(e, layer, loops) for e in judged_b]
    out["B_took"], out["B_edits"] = len(took), len(b["edits"])
    out["B_not_judged_check_failed"] = [e["subject"] for e in took if e not in judged_b]
    ex_found = sum(r["exact_found"] for r in out["B"])
    at_found = sum(r["atp_found"] for r in out["B"])
    out["B_exact_found"], out["B_atp_found"] = ex_found, at_found
    c1 = c1_overlaps()
    out["C1_same_facts"] = {p["subject"]: {"L2": p["primary_overlap"], **c1.get(p["subject"], {})} for p in per}
    if summary["coverage_mean"] is not None and summary["coverage_mean"] < COVERAGE_BAR:
        out["coverage_note"] = "the measured positions may miss sites that matter"

    void = []
    if len(took) < B_MIN_TOOK:
        void.append(f"{len(took)} of {len(b['edits'])} edits took, fewer than {B_MIN_TOOK}")
    elif ex_found < B_MIN_EXACT:
        void.append(f"exact patching found the planted edit in {ex_found} edits, fewer than {B_MIN_EXACT}")
    if n < A_MIN:
        void.append(f"{n} usable A facts finished and judged, fewer than {A_MIN}")
    if void:
        return out | {"verdict": "void", "why": void}
    m = summary["primary_overlap_mean"]
    b_ok = at_found >= ex_found - 1
    if m >= PASS and b_ok:
        v = "passed"
    elif m < UNRELIABLE:
        v = "AtP unreliable here"
    else:
        v = "not passed"
    out["verdict"] = v
    out["bars"] = {"primary_overlap>=7": m >= PASS, "atp_found>=exact_found-1": b_ok}
    out["atp_above_norm"] = m > summary["norm_overlap_mean"]
    if not out["atp_above_norm"]:
        out["norm_note"] = "AtP added nothing over the norm here"
    se = None
    if n > 1:
        xs = [p["primary_overlap"] for p in per]
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
        se = sd / math.sqrt(n)
    out["primary_overlap_se"] = se
    out["near_a_bar"] = any(abs(m - bar) < 0.5 for bar in (PASS, UNRELIABLE))
    return out


def main() -> None:
    log = json.loads(Path(sys.argv[1]).read_text())
    out = analyse(log)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    keys = ("verdict", "why", "bars", "A_summary", "H_loop", "B_took", "B_exact_found", "B_atp_found")
    print(json.dumps({k: out.get(k) for k in keys}, indent=1))


if __name__ == "__main__":
    main()
