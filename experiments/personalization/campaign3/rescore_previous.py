"""Campaign III, WS1: re-score studies 1 and 2 (commit ccb263f) with the new measures.

The original JSON files are read, never modified. Output: one JSON with the old
and the new measure side by side for every reply or continuation that was kept.

    python rescore_previous.py OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from calibrate_raters import CITIES_STUDY1, ticket_from_facts  # noqa: E402
from evaluation import accept_support, answer_match, mcnemar, prefix_hit, rate  # noqa: E402
from facts import CALIBRATION, TEST  # noqa: E402

ROOT = HERE.parent.parent.parent / "benchmarks/open_models/personalization"


def study1() -> dict:
    audit = json.loads((ROOT / "2026-12-14-qwen05b-steering-concise/meaning_audit.json").read_text())
    out = {}
    per = {}
    for arm, a in audit["arms"].items():
        rows = []
        for r in a["replies"]:
            m = accept_support(r["reply"], ticket_from_facts(r["issue"], r["facts"]), None, 40, {"city": CITIES_STUDY1})
            rows.append({"id": r["id"], "old_concise_correct": r["concise_correct"], **m})
        per[arm] = rows
        out[arm] = {
            "n": len(rows),
            "old_concise_correct": rate(x["old_concise_correct"] for x in rows),
            "new_facts_ok": rate(x["facts_ok"] for x in rows),
            "new_faithful": rate(x["faithful"] for x in rows),
            "new_accepted": rate(x["accepted"] for x in rows),
            "old_pass_new_reject": sum(x["old_concise_correct"] and not x["accepted"] for x in rows),
            "old_reject_new_pass": sum(x["accepted"] and not x["old_concise_correct"] for x in rows),
        }
    acc = {k: [x["accepted"] for x in v] for k, v in per.items()}
    tests = {
        "steer_vs_prompt": mcnemar(acc["steer+_s2"], acc["prompt"]),
        "steer_vs_none": mcnemar(acc["steer+_s2"], acc["none"]),
        "prompt_vs_none": mcnemar(acc["prompt"], acc["none"]),
    }
    return {
        "note": "Only the 3 arms whose full replies were kept (meaning audit). The other arms kept measures, not text.",
        "arms": out,
        "tests_accepted": tests,
        "rows": per,
    }


def study2() -> dict:
    d = json.loads((ROOT / "2026-12-14-qwen05b-weight-edits/weight_edits.json").read_text())
    rows = TEST
    pool = {}
    for _s, rel, t, alt in CALIBRATION + TEST:
        pool.setdefault(rel, set()).update([t, alt])
    info = {s: (rel, t, alt) for s, rel, t, alt in rows}

    def score(facts: list[dict], target_key="target") -> dict:
        old_e, new_e, old_p, new_p, contra = [], [], [], [], 0
        for f in facts:
            subj = f.get("subject")
            rel, t, alt = info[subj]
            tgt = alt if target_key == "alt" else t
            g = f["gens"]
            ms = [answer_match(x, tgt, sorted(pool[rel])) for x in g]
            contra += sum(bool(m["contradiction"]) for m in ms)
            old_e.append(prefix_hit(g[0], tgt))
            new_e.append(ms[0]["hit"])
            old_p += [prefix_hit(x, tgt) for x in g[1:]]
            new_p += [m["hit"] for m in ms[1:]]
        return {
            "old_efficacy": rate(old_e),
            "new_efficacy": rate(new_e),
            "old_paraphrase": rate(old_p),
            "new_paraphrase": rate(new_p),
            "continuations_with_contradiction": contra,
        }

    ic = d["in_context"]["facts"]
    for f, (s, *_rest) in zip(ic, rows, strict=True):
        f["subject"] = s
    out = {
        "single": score(d["single"]["facts"]),
        "sequential_10": score(d["sequential"]["facts"]),
        "in_context": score(ic),
        "unedited": score([{"subject": s, "gens": v["gens"]} for s, v in d["unedited"].items()]),
        "contradiction_alt": score([{"subject": TEST[0][0], "gens": d["contradiction"]["gens"]}], "alt"),
    }
    out["rule_paraphrase>=0.7_single"] = {
        "old": out["single"]["old_paraphrase"] >= 0.7,
        "new": out["single"]["new_paraphrase"] >= 0.7,
    }
    out["note"] = (
        "Neighbourhood, world accuracy and perplexity are unchanged by re-scoring: neighbourhood compared "
        "exact continuations, world used well-known one-word targets."
    )
    return out


def main() -> None:
    res = {"source_commit": "ccb263f", "study1": study1(), "study2": study2()}
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res["study1"]["arms"], indent=1))
    print(json.dumps(res["study1"]["tests_accepted"]))
    print(json.dumps(dict(res["study2"].items()), indent=1))


if __name__ == "__main__":
    main()
