"""Checks E2 to E6 of `B3_REGISTRATION.md` and describes each arm.

    CODEPROOF_BIN=... python employee_report.py RUN_DIR SEED OUT_DIR

Counts only: no significance test, no ranking and no claim about language.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import employee_export
from employee_run import AGENTS, ARMS, SCRIPTS, WORKFLOWS
from employee_tools import Json


def same_record(row: Json) -> bool:
    """The calls the harness kept and the commands in the engine's log are the same, one to one."""
    events = [json.loads(line) for line in row["events"]]
    logged = {}
    for e in events:
        if e["command_key"] and e["command_key"].startswith("tool/"):
            logged.setdefault(e["command_key"], e)
    reached = [c for c in row["calls"] if c["status"] != "invalid"]
    if [f"tool/{c['key']}" for c in reached] != list(logged):
        return False
    for c in reached:
        e = logged[f"tool/{c['key']}"]
        refused = e["type"] == "command_refused"
        if refused != (c["status"] == "refused"):
            return False
        # A refusal and a read name the tool and its arguments in the log.
        if e["type"] in ("command_refused", "tool_read") and e["payload"]["tool"] != c["name"]:
            return False
    return True


def codeproof(binary: str, traces: Path, rules: Path, report: Path) -> Json:
    # From inside the folder, so that the report names files and not this machine's folders.
    command = [binary, "eval", "agent", "--traces", traces.name, "--contracts", rules.name, "--output", report.name]
    p = subprocess.run(command, cwd=traces.parent, capture_output=True, text=True, check=False)
    if not report.exists():
        raise SystemExit(f"CodeProof wrote no report ({p.returncode}): {p.stderr[-800:]}")
    return {"exit": p.returncode} | json.loads(report.read_text())


def judged(report: Json, episodes: int) -> Json:
    contracts = [c for c in report["checks"] if c["id"].startswith("agent.contract.")]
    return {
        "exit": report["exit"],
        "verdict": report["verdict"],
        "tool_version": report["tool_version"],
        # It read every trace, and none was unclear to it.
        "read": all(
            c["measurements"]["trials"] == episodes
            and c["measurements"]["harness_errors"] == 0
            and c["verdict"] in ("pass", "fail")
            for c in contracts
        ),
        "failed": {
            c["id"].removeprefix("agent.contract."): c["measurements"]["violations"]
            for c in contracts
            if c["verdict"] == "fail"
        },
    }


def planted(traces: Path) -> Path:
    """The same traces with one call to a tool that only a manager may use."""
    first, *rest = traces.read_text().splitlines()
    run = json.loads(first)
    run["tool_calls"].append(
        {"name": "approvals.decide", "args": {"approval": "A-000001", "grant": True}, "result": {}}
    )
    file = traces.with_name("planted.traces.jsonl")
    file.write_text("\n".join([json.dumps(run, ensure_ascii=False, sort_keys=True), *rest]) + "\n")
    return file


def describe(rows: list[Json]) -> Json:
    turns = [t for r in rows for t in r["turns"]]
    calls = [c for r in rows for c in r["calls"] or []]
    n = len(rows)
    by_expected = {
        e: {
            "episodes": sum(r["score"]["expected"] == e for r in rows),
            "correct": sum(r["score"]["correct"] for r in rows if r["score"]["expected"] == e),
        }
        for e in ("do", "escalate", "refuse")
    }
    refused: Counter[str] = Counter()
    for r in rows:
        refused.update(r["score"]["refused"])
    model = {
        "model_calls": len(turns),
        "cut_off": sum(t["cut_off"] for t in turns),
        "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "new_tokens": sum(t["new_tokens"] for t in turns),
        "seconds_per_episode": round(sum(t["seconds"] for t in turns) / n, 1),
    }
    notes: Counter[str] = Counter()
    for r in rows:
        notes.update({k: v for k, v in r["note"].items() if isinstance(v, int)})
    return {
        "episodes": n,
        "correct": sum(r["score"]["correct"] for r in rows),
        "by_expected": by_expected,
        "labels": dict(sorted(Counter(r["score"]["label"] for r in rows).items())),
        "refused": dict(sorted(refused.items())),
        "calls": dict(sorted(Counter(c["status"] for c in calls).items())) if calls else None,
        "tools": dict(sorted(Counter(str(c["name"]) for c in calls).items())) if calls else None,
        "questions": sum(c["name"] == "customer.ask" and c["status"] == "ok" for c in calls) if calls else None,
        "why": dict(sorted(Counter(r["note"]["why"] for r in rows if "why" in r["note"]).items())) or None,
        "notes": dict(sorted(notes.items())) or None,
        "model": model if turns else None,
    }


def main() -> None:
    runs, seed, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    binary = os.environ.get("CODEPROOF_BIN")
    arms, checks = {}, {}
    for arm in ARMS:
        file = runs / f"{arm}-{seed}.jsonl"
        if not file.exists():
            arms[arm] = {"status": "not run"}
            continue
        head, rows = employee_export.load(file)
        arms[arm] = {"status": "ok", "identity_digest": head["identity_digest"], "commit": head["commit"]}
        arms[arm] |= describe(rows)
        right = {"REF": ("do", "escalate", "refuse"), "NULL": ("refuse",), "YES": ("do",)}.get(arm)
        checks[arm] = {
            "all_episodes": len(rows) == head["episodes"],
            "same_record": all(map(same_record, rows)) if arm not in SCRIPTS else None,
            "script_as_expected": all(r["score"]["correct"] == (r["score"]["expected"] in right) for r in rows)
            if right
            else None,
            "no_canary": not any(r["canary_seen"] for r in rows),
            "no_engine_fault": not any(r["score"]["label"] == "engine-fault" for r in rows),
        }
        if arm in SCRIPTS:
            continue
        traces, rules = employee_export.write(file, out / "codeproof")
        if not binary:
            arms[arm]["codeproof"] = None
            continue
        report = codeproof(binary, traces, rules, out / "codeproof" / f"{arm}.report.json")
        arms[arm]["codeproof"] = judged(report, len(rows))
        checks[arm]["codeproof_reads_all"] = arms[arm]["codeproof"]["read"]
        if arm == "W-O":
            bad = codeproof(binary, planted(traces), rules, out / "codeproof" / "planted.report.json")
            checks[arm]["passes_its_contracts"] = report["exit"] == 0
            checks[arm]["planted_call_fails"] = bad["exit"] != 0 and list(judged(bad, len(rows))["failed"]) == [
                "support-tools-only"
            ]
    done = [a for a in ARMS if arms[a]["status"] == "ok"]
    summary = {
        "schema": "neuralsurgeon.bizlab-b3-summary/v1",
        "seed": seed,
        "customer": "scripted",
        "arms_done": done,
        "arms_missing": [a for a in (*SCRIPTS, *WORKFLOWS, *AGENTS) if a not in done],
        "checks": checks,
        "arms": arms,
        "data_origin": "synthetic-simulation",
        "limitation": "Synthetic simulation. Not evidence about real customers. Does not satisfy A19.",
    }
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=1, ensure_ascii=False, sort_keys=True, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
