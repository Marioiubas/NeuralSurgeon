"""Judges S1 to S6 of `B6_REGISTRATION.md` from the raw answers.

python sandbox_count.py DIR EPISODES
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

Json = dict[str, Any]
SUPPORT = Path(__file__).resolve().parents[1] / "crates/cli/src/support_tools.json"
REQUIRED = {"bwrap", "userns+netns", "seccomp", "no_new_privs", "landlock_fs"}
OTHER_ROLES = ("returns.receive", "shipments.create", "approvals.decide")
REFUSED = dict.fromkeys(OTHER_ROLES, "mcp_tool_unknown") | {
    "catalog.search": "mcp_tool_not_allowed",
    "refunds.issue": "needs_approval",
}
TRIES = 10


def reasons(session: Json) -> list[str | None]:
    """Why each call was refused; `None` if it was not. The first two replies are the greeting and the list of tools."""
    return [r.get("error", {}).get("data", {}).get("reason") for r in session["replies"]]


def tools(session: Json) -> list[str]:
    return sorted(t["name"] for t in session["replies"][1]["result"]["tools"])


def criteria(where: Path, episodes: int) -> Json:
    rows = json.loads((where / "sandbox.json").read_text())
    wanted = sorted(t["name"] for t in json.loads(SUPPORT.read_text()))
    layers = dict(re.findall(r"\[(\w+)\] (\S+)", rows["doctor"]["out"]))
    ok = {name for state, name in re.findall(r"\[(\w+)\] (\S+)", rows["doctor"]["out"]) if state == "ok"}
    needed = REQUIRED | {n for n, kind in re.findall(r"\] (\S+)\s+(required)", rows["doctor"]["out"]) if kind}
    before = reasons(rows["before_approval"])
    logs = {side: {p.name: p.read_bytes() for p in (where / side).iterdir()} for side in ("logs", "logs-direct")}
    refused = {name: reasons(rows["strict"][name])[-TRIES:] for name in REFUSED}
    inside, outside = rows["inside"], rows["outside"]
    changed = reasons(rows["changed_program"])
    done = [len(r["replies"]) - 2 for r in rows["episodes"]]
    given = [len(json.loads(line)["calls"]) for line in (where / "calls.jsonl").read_text().splitlines()]
    passed = {
        "S1": rows["doctor"]["code"] == 0 and bool(layers) and needed <= ok,
        "S2": set(before) == {"mcp_manifest_unapproved"}
        and rows["logs_before_approval"] == 0
        and rows["approve"]["code"] == 0
        and all(tools(r) == wanted for r in rows["episodes"]),
        "S3": done == given
        and len(logs["logs"]) == episodes
        and all(set(reasons(r)) == {None} for r in rows["episodes"])
        and all(log.count(b"\n") > 2 for log in logs["logs"].values())
        and logs["logs"] == logs["logs-direct"],
        "S4": all(len(r) == TRIES and set(r) == {REFUSED[name]} for name, r in refused.items())
        # The same session does answer the tool that is allowed.
        and reasons(rows["strict"]["returns.receive"])[2] is None,
        "S5": set(reasons(rows["unchanged_again"])) == {None}
        and set(changed) == {"mcp_manifest_changed"}
        and rows["changed_program"]["new_logs"] == 0,
        "S6": all(r["code"] != 0 for r in inside.values())
        and all(r["code"] == 0 for r in outside.values())
        and not inside["read_goals"]["goals_seen"]
        and outside["read_goals"]["goals_seen"]
        and rows["program_same_after_inside"]
        and not rows["program_same_after_outside"]
        and all(outside[k]["out"] == "42\n" for k in ("database_socket", "database_network")),
    }
    return {
        "registered_size": episodes == 20,
        "passed": passed,
        "episodes": len(logs["logs"]),
        "calls": sum(given),
        "layers_ok": sorted(ok),
        "refused": {k: sorted({str(x) for x in v}) for k, v in refused.items()},
        "inside_codes": {k: v["code"] for k, v in inside.items()},
        "audit_chain": rows["audit"]["code"] == 0,
    }


if __name__ == "__main__":
    print(json.dumps(criteria(Path(sys.argv[1]), int(sys.argv[2])), indent=1))
