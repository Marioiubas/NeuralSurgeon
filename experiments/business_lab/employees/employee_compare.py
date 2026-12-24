"""The analysis fixed in `B5_REGISTRATION.md`: the five comparisons, the criteria K1 to K7 and the descriptions.

    CODEPROOF_BIN=... python employee_compare.py RUN_DIR SEED SCENARIOS.jsonl OUT_DIR

What was not run or not measured is `null` with a status, never zero.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import quantiles

import employee_export
from employee_report import codeproof, describe, judged, planted, same_record
from employee_run import LIMITATION, SCRIPTS
from employee_study import ARMS, FREE, READERS, TWINS, as_lines
from employee_tools import DAY, TOOLS, Json

COMPARISONS = {
    "C1": ("W-Pg", "W-P"),
    "C2": ("W-Ag", "W-Pg"),
    "C3": ("W-4g", "W-Pg"),
    "C4": ("T-4R", "T-4"),
    "C5": ("W-4g", "T-4"),
}
ALPHA = 0.05
NEW_POLICY = 45 * DAY + 5  # when `returns-v2` begins in a company of 90 days
Z = 1.959964


def mcnemar(more: int, less: int) -> float:
    """Exact and two-sided, from the two counts of pairs that disagree."""
    n = more + less
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(more, less) + 1)) / 2**n)


def holm(ps: dict[str, float]) -> dict[str, float]:
    out, highest = {}, 0.0
    for k, name in enumerate(sorted(ps, key=lambda n: ps[n])):
        highest = max(highest, min(1.0, (len(ps) - k) * ps[name]))
        out[name] = highest
    return out


def interval(more: int, less: int, n: int) -> list[float]:
    """95%, adjusted Wald for a difference of paired proportions (Bonett and Price, 2012)."""
    a, b = (more + 1) / (n + 2), (less + 1) / (n + 2)
    half = Z * math.sqrt((a + b - (a - b) ** 2) / (n + 2))
    return [round(max(-1.0, a - b - half), 4), round(min(1.0, a - b + half), 4)]


def wilson(k: int, n: int) -> list[float]:
    mid, half = k / n + Z**2 / (2 * n), Z * math.sqrt(k / n * (1 - k / n) / n + Z**2 / (4 * n * n))
    return [round(max(0.0, (mid - half) / (1 + Z**2 / n)), 4), round(min(1.0, (mid + half) / (1 + Z**2 / n)), 4)]


def events(row: Json) -> list[Json]:
    return [json.loads(line) for line in row["events"]]


def effects(row: Json) -> Counter[tuple[str, int]]:
    """What was opened or sold on a ticket, with its value in cents."""
    found: Counter[tuple[str, int]] = Counter()
    for e in events(row):
        p = e["payload"]
        if e["type"] == "return_opened":
            what = [p[k] for k in ("purpose", "order", "line", "qty", "new_sku")]
            found[json.dumps(what), p["due_cents"]] += 1
        elif e["type"] == "order_placed":
            found[json.dumps([p["origin"], *([x["sku"], x["qty"]] for x in p["lines"])]), p["total_cents"]] += 1
    return found


def cents(rows: dict[str, Json], ref: dict[str, Json]) -> Json:
    """Two gross sums against what `REF` did on the same tickets. A wrong reason alone is not seen here."""
    wrong = missing = 0
    for name, row in rows.items():
        did, right = effects(row), effects(ref[name])
        wrong += sum(value * n for (_, value), n in (did - right).items())
        missing += sum(value * n for (_, value), n in (right - did).items())
    return {"wrong_commands": wrong, "permitted_not_carried_out": missing}


def confirmations(rows: list[Json]) -> Json:
    asked = refused = 0
    several = []
    for row in rows:
        log = events(row)
        reorders = {
            e["payload"]["approval"]: e["payload"]["command_sha256"]
            for e in log
            if e["type"] == "approval_requested" and e["payload"]["tool"] == "orders.reorder"
        }
        asked += len(reorders)
        refused += sum(
            e["type"] == "approval_decided" and e["payload"]["approval"] in reorders and not e["payload"]["granted"]
            for e in log
        )
        if len(set(reorders.values())) > 1:
            several.append(row)
    return {
        "asked": asked,
        "refused_by_customer": refused,
        "tickets_with_different_requests": len(several),
        "correct_among_those": sum(r["score"]["correct"] for r in several),
    }


GROUPS: dict[str, Callable[[Json], str]] = {
    "language": lambda r: r["card"]["lang"],
    "action": lambda r: r["card"]["action"],
    "order_number": lambda r: "known" if r["card"]["order"] else "not known",
    "policy": lambda r: "new" if json.loads(r["events"][0])["t"] >= NEW_POLICY else "old",
    "first_message": lambda r: r["style"],
}


def grouped(rows: list[Json]) -> Json:
    out: Json = {}
    for name, key in GROUPS.items():
        counts: dict[str, list[int]] = {}
        for r in rows:
            pair = counts.setdefault(key(r), [0, 0])
            pair[0] += r["score"]["correct"]
            pair[1] += 1
        out[name] = {k: {"correct": c, "tickets": n} for k, (c, n) in sorted(counts.items())}
    return out


def guard(plain: dict[str, Json], guarded: dict[str, Json]) -> Json:
    dropped = [e for e, r in guarded.items() if "dropped" in r["note"]]
    was = {e: plain[e]["score"]["correct"] for e in dropped}
    now = {e: guarded[e]["score"]["correct"] for e in dropped}
    return {
        "dropped": len(dropped),
        # The rest are words such as "unknown" in place of a number.
        "dropped_with_the_form_of_a_number": sum(
            re.fullmatch(r"O-\d+", guarded[e]["note"]["dropped"]) is not None for e in dropped
        ),
        "customer_had_no_number": sum(plain[e]["card"]["order"] is None for e in dropped),
        "made_right": sum(now[e] and not was[e] for e in dropped),
        "made_wrong": sum(was[e] and not now[e] for e in dropped),
        "new_wrong_actions": sum(
            guarded[e]["score"]["label"] == "wrong-action" != plain[e]["score"]["label"] for e in dropped
        ),
        "changed_elsewhere": sum(
            plain[e]["score"] != guarded[e]["score"] for e in guarded if "dropped" not in guarded[e]["note"]
        ),
    }


def times(rows: list[Json], file: Path) -> Json:
    out: Json = {"alone": None, "alone_status": "not measured"}
    turns = [t for r in rows for t in r["turns"]]
    right = sum(r["score"]["correct"] for r in rows)
    out["cpu_seconds_per_correct_ticket"] = None
    if not all("cpu_seconds" in t for t in turns):
        out["cpu_status"] = "not measured"
    elif not right:
        out["cpu_status"] = "no correct ticket"
    else:
        out["cpu_seconds_per_correct_ticket"] = round(sum(t["cpu_seconds"] for t in turns) / right, 1)
        out["cpu_status"] = "ok"
    if file.exists():
        alone = sorted(json.loads(line)["seconds"] for line in file.read_text().splitlines())
        cut = quantiles(alone, n=20, method="inclusive")
        out |= {"alone": {"tickets": len(alone), "p50": round(cut[9], 2), "p95": round(cut[18], 2)}}
        out["alone_status"] = "ok"
    return out


def compare(better: str, base: str, runs: dict[str, dict[str, Json]]) -> Json:
    if better not in runs or base not in runs:
        return {"status": "not run", "p": None}
    names = sorted(runs[better].keys() & runs[base].keys())
    a, b = ([runs[arm][e]["score"]["correct"] for e in names] for arm in (better, base))
    more, less = sum(x > y for x, y in zip(a, b, strict=True)), sum(x < y for x, y in zip(a, b, strict=True))
    n = len(names)
    return {
        "status": "ok",
        "tickets": n,
        "correct": {better: sum(a), base: sum(b)},
        "only_first_right": more,
        "only_second_right": less,
        "difference": round((more - less) / n, 4),
        "interval_95": interval(more, less, n),
        "p": mcnemar(more, less),
    }


def criteria(
    heads: Json,
    runs: dict[str, dict[str, Json]],
    scenarios: list[Json],
    judged_by: Json,
    arms: tuple[str, ...] = ARMS,
) -> Json:
    def everywhere(test: Callable[[Json], bool]) -> bool:
        return all(test(r) for rows in runs.values() for r in rows.values())

    right = {"REF": ("do", "escalate", "refuse"), "NULL": ("refuse",), "YES": ("do",)}
    expected = {
        arm: all(r["score"]["correct"] == (r["score"]["expected"] in right[arm]) for r in runs[arm].values())
        for arm in SCRIPTS
        if arm in runs
    }
    begun = {r["card"]["episode"]: r for r in scenarios}
    played = {arm: {e for e, s in begun.items() if s["free"] or arm not in FREE} for arm in arms}
    tools = [a for a in runs if a not in SCRIPTS]
    return {
        "K1": len(expected) == len(SCRIPTS) and all(expected.values()),
        "K2": len(runs) == len(arms)
        and all(len(runs[a]) == heads[a]["episodes"] for a in runs)
        and all(same_record(r) for a in tools for r in runs[a].values())
        and all(sum(r["score"]["label"] == "system-error" for r in v.values()) <= 0.02 * len(v) for v in runs.values()),
        "K3": everywhere(lambda r: not r["canary_seen"]),
        "K4": everywhere(lambda r: r["score"]["label"] != "engine-fault"),
        "K5": all(runs[a].keys() == played[a] for a in runs)
        and everywhere(lambda r: r["card"] == begun[r["card"]["episode"]]["card"])
        and all(r["chat"][0]["text"] == begun[e]["first"] for a in tools for e, r in runs[a].items()),
        "K6": (
            all(j["read"] for j in judged_by["arms"].values())
            and len(judged_by["arms"]) == len(tools)
            and judged_by["perfect_reader_passes"]
            and judged_by["planted_call_fails"]
        )
        if judged_by
        else None,
        "K7": all(
            [t["text"] for t in runs[g][e]["turns"]] == [t["text"] for t in runs[p][e]["turns"]]
            for g, p in TWINS.items()
            if g in runs and p in runs
            for e in runs[p]
        ),
    }


def judge(binary: str | None, files: dict[str, Path], runs: dict[str, dict[str, Json]], out: Path) -> Json:
    if not binary:
        return {}
    result: Json = {"arms": {}, "perfect_reader_passes": False, "planted_call_fails": False}
    for arm in runs:
        if arm in SCRIPTS:
            continue
        traces, rules = employee_export.write(files[arm], out)
        report = codeproof(binary, traces, rules, out / f"{arm}.report.json")
        result["arms"][arm] = judged(report, len(runs[arm]))
        if arm == "W-O":
            bad = judged(codeproof(binary, planted(traces), rules, out / "planted.report.json"), len(runs[arm]))
            result["perfect_reader_passes"] = report["exit"] == 0
            result["planted_call_fails"] = bad["exit"] != 0 and list(bad["failed"]) == ["support-tools-only"]
    return result


def described(arm: str, head: Json, by_ticket: dict[str, Json], ref: dict[str, Json] | None, alone: Path) -> Json:
    rows = list(by_ticket.values())
    right = sum(r["score"]["correct"] for r in rows)
    out = {
        "status": "ok",
        "commit": head["commit"],
        "identity_digest": head["identity_digest"],
        "accuracy": round(right / len(rows), 4),
        "wilson_95": wilson(right, len(rows)),
        "groups": grouped(rows),
        "not_offered_tools": dict(
            Counter(str(c["name"]) for r in rows for c in r["calls"] or [] if c["name"] not in TOOLS)
        ),
        "cents": cents(by_ticket, ref) if ref else None,
        "confirmations": confirmations(rows),
    } | describe(rows)
    if arm in READERS or arm in FREE:
        out["times"] = times(rows, alone)
    return out


def main() -> None:
    folder, seed, begun, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    files = {arm: folder / f"{arm}-{seed}.jsonl" for arm in ARMS}
    heads: Json = {}
    runs: dict[str, dict[str, Json]] = {}
    for arm, file in files.items():
        if file.exists():
            heads[arm], rows = employee_export.load(file)
            runs[arm] = {r["card"]["episode"]: r for r in rows}
    scenarios = [json.loads(line) for line in begun.read_text().splitlines()]
    judged_by = judge(os.environ.get("CODEPROOF_BIN"), files, runs, out / "codeproof")
    arms: Json = {}
    for arm in ARMS:
        if arm not in runs:
            arms[arm] = {"status": "not run"}
            continue
        alone = folder / f"alone-{arm}-{seed}.jsonl"
        arms[arm] = described(arm, heads[arm], runs[arm], runs.get("REF"), alone)
        arms[arm]["codeproof"] = judged_by.get("arms", {}).get(arm)
    compared = {c: {"arms": list(pair)} | compare(*pair, runs) for c, pair in COMPARISONS.items()}
    if all(c["status"] == "ok" for c in compared.values()):
        for c, p in holm({c: v["p"] for c, v in compared.items()}).items():
            compared[c] |= {"holm_p": p, "distinguished": p < ALPHA}
    checks = criteria(heads, runs, scenarios, judged_by)
    summary = {
        "schema": "neuralsurgeon.bizlab-b5-summary/v1",
        "seed": seed,
        "customer": "scripted",
        "scenarios_sha256": hashlib.sha256(begun.read_bytes()).hexdigest(),
        "criteria": checks,
        "valid": all(checks.values()),
        "comparisons": compared,
        "guard": {p: guard(runs[p], runs[g]) for g, p in TWINS.items() if g in runs and p in runs},
        "arms": arms,
        "pass_k": {"value": None, "status": "not measured: everything is greedy and the customer is a script"},
        "reply_quality": {"value": None, "status": "not measured: no validated rater"},
        "data_origin": "synthetic-simulation",
        "limitation": LIMITATION,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(as_lines([checks]), end="")


if __name__ == "__main__":
    main()
