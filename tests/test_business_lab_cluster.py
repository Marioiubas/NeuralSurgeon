"""B6 without a cluster: the schedule of faults, the counter, the MCP server and the judges."""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments/business_lab"
sys.path[:0] = [str(LAB / p) for p in ("cluster", "employees", "customers")]
import cluster_count  # noqa: E402
import cluster_faults as faults  # noqa: E402
import sandbox_count  # noqa: E402
import support_tools  # noqa: E402

BIZLAB = LAB / "target/release/bizlab"
needs_engine = pytest.mark.skipif(not BIZLAB.exists(), reason="the engine is not built")


def test_the_schedule_is_the_registered_one():
    assert {c: v[1] for c, v in faults.CONDITIONS.items()} == {
        "F0": 0,
        "F1": 8,
        "F2": 8,
        "F3": 4,
        "F4": 4,
        "F5": 4,
        "F6": 4,
    }
    assert len(faults.names()) == len(set(faults.names())) == 43
    assert faults.names(["F1"]) == [f"F1-{n}" for n in range(5, 10)]
    assert faults.parts("K2-F3-1") == ("K2", "F3", 1)


@pytest.mark.parametrize("condition", faults.CONDITIONS)
def test_faults_follow_from_the_seed_and_leave_time_for_the_restart(condition):
    seen = set()
    for seed in range(20):
        rows = faults.schedule(seed, condition, 0)
        assert rows == faults.schedule(seed, condition, 0)
        seen.add(json.dumps(rows))
        for a, b in pairwise(rows):
            gap = b["at_s"] - a["at_s"]
            if condition in ("F1", "F2", "F4"):
                assert gap > faults.BACK_S
            if condition == "F3":
                assert a["worker"] != b["worker"]
        assert all(b["at_s"] - a["at_s"] > 19 for a, b in zip(rows, rows[2:]) if condition == "F3")
    assert len(seen) == (1 if condition == "F0" else 20)


def played(tmp_path: Path, name: str = "log", tickets: int = 1) -> tuple[Path, list[str]]:
    """The script's own calls for the first ticket, through the MCP server."""
    goals = tmp_path / "goals.jsonl"
    subprocess.run([BIZLAB, "tickets", "-", goals, "1", str(tickets), "small"], check=True, capture_output=True)
    private = tmp_path / "private.json"
    rows = [json.loads(line) for line in goals.read_text().splitlines()]
    private.write_text(json.dumps({"seed": 1, "tickets": tickets, "small": True, "goals": rows}))
    calls = subprocess.run([BIZLAB, "calls", private, "1"], check=True, capture_output=True, text=True).stdout
    (tmp_path / name).mkdir()
    answers = talk(private, tmp_path / name, json.loads(calls)["calls"])
    assert all("result" in a and not a["result"].get("isError") for a in answers)
    log = next((tmp_path / name).iterdir())
    return log, [r["ticket"] for r in rows]


def talk(private: Path, logs: Path, calls: list[dict]) -> list[dict]:
    frames = [{"id": 1, "method": "initialize", "params": {}}, {"id": 2, "method": "tools/list"}]
    frames += [{"id": n, "method": "tools/call", "params": c} for n, c in enumerate(calls, 3)]
    text = "".join(json.dumps({"jsonrpc": "2.0"} | f) + "\n" for f in frames)
    p = subprocess.run([BIZLAB, "mcp", private, logs], input=text, check=True, capture_output=True, text=True)
    return [json.loads(line) for line in p.stdout.splitlines()]


@needs_engine
def test_the_script_through_the_tools_is_right_and_the_judge_says_so(tmp_path):
    log, tickets = played(tmp_path)
    subprocess.run([BIZLAB, "judge", tmp_path / "j.json", "1", "1", "small", "--", log], check=True)
    word = next(iter(json.loads((tmp_path / "j.json").read_text())["runs"].values()))
    assert word["violations"] == 0 and word["wrong"] == [] and word["calm_run_equal"] is True
    counted = cluster_count.count([json.loads(line) for line in log.read_text().splitlines()], tickets)
    assert counted["duplicates"] == counted["unfinished"] == counted["no_message"] == counted["hits"] == 0


@needs_engine
def test_the_counter_sees_every_kind_of_repetition(tmp_path):
    events = [json.loads(line) for line in played(tmp_path)[0].read_text().splitlines()]
    tickets = [events[0]["ticket"]]
    where = {
        "first": lambda e: e["type"] == "message_posted",
        "key": lambda e: e["command_key"] and e["cause"] is None,
        "decision": lambda e: e["type"] == "approval_decided",
        "effect": lambda e: e["type"] in ("return_opened", "order_placed"),
        "end": lambda e: e["type"].startswith("ticket_"),
    }
    for kind, wanted in where.items():
        event = next(e for e in events if wanted(e))
        again = event if kind == "key" else event | {"command_key": f"other/{kind}"}
        assert list(cluster_count.count([*events, again], tickets)["duplicate"]) == [kind]
    assert cluster_count.count(events[:-1], tickets)["unfinished"] == 1
    lease = next(e for e in events if e["type"] == "lease_taken")
    second = lease | {"payload": lease["payload"] | {"lease": 2}}
    early = cluster_count.count([*events[:2], second], tickets)
    later = cluster_count.count([*events[:3], second], tickets)
    assert (early["hits"], early["hits_after_a_command"]) == (1, 0)
    assert (later["hits"], later["hits_after_a_command"]) == (1, 1)


@needs_engine
def test_the_server_offers_the_tools_of_support_and_nothing_else(tmp_path):
    played(tmp_path, tickets=2)
    logs = tmp_path / "more"
    logs.mkdir()
    calls = [{"name": n, "arguments": {}} for n in sandbox_count.OTHER_ROLES]
    calls += [{"name": "orders.get", "arguments": {"nothing": 1}}, {"name": "orders.list", "arguments": {}}]
    answers = talk(tmp_path / "private.json", logs, calls)
    assert [t["name"] for t in answers[1]["result"]["tools"]] == list(support_tools.employee_tools.TOOLS)
    assert [a["error"]["code"] for a in answers[2:5]] == [-32602] * 3
    assert answers[5]["result"]["isError"] and not answers[6]["result"]["isError"]
    assert "canary" not in json.dumps(answers)
    talk(tmp_path / "private.json", logs, calls[-1:])  # the next connection gets the next ticket
    assert len(list(logs.iterdir())) == 2
    answers = talk(tmp_path / "private.json", logs, calls[-1:])
    assert "no ticket is waiting" in answers[2]["result"]["content"][0]["text"]


def test_the_servers_tools_are_those_of_every_employee():
    assert (LAB / "crates/cli/src/support_tools.json").read_text() == support_tools.text()
    assert len(json.loads(support_tools.text())) == 14


@needs_engine
def test_the_controls_are_not_in_the_normal_program(tmp_path):
    p = subprocess.run([BIZLAB, "work", "x", "r", "1", "0", "K2"], capture_output=True, text=True)
    assert p.returncode == 2 and "no control K2" in p.stderr


def table(**change) -> dict:
    fine = {"done": 8, "planned": 8, "same": True, "in_time": True}
    row = {"job_ok": True, "unfinished": 0, "duplicates": 0, "no_message": 0, "hits": 9, "hits_after_a_command": 7}
    row |= {"late_refused": 2, "seconds": 60, "takeover_s": [1.0], "faults": fine}
    out = {n: dict(row) for n in faults.names()}
    for n in out:
        if n.startswith("K1"):
            out[n]["duplicates"] = 1
        if n.startswith("K2"):
            out[n]["unfinished"] = 2
    for name, values in change.items():
        out[name.replace("_", "-")] |= values
    return out


def judged(**change) -> dict:
    word = {f"/x/{n}.jsonl": {"violations": 0, "wrong": [], "calm_run_equal": True} for n in faults.names()}
    for name, values in change.items():
        word[f"/x/{name.replace('_', '-')}.jsonl"] |= values
    return {"tickets": 120, "runs": word}


def test_the_criteria():
    out = cluster_count.criteria(table(), judged())
    assert all(out["passed"].values()) and out["registered_size"] and out["H2"]
    for name, bad, word in [
        ("C1", {"F4_2": {"job_ok": False}}, {}),
        ("C1", {"F4_2": {"unfinished": 1}}, {}),
        ("C2", {"F0_0": {"duplicates": 1}}, {}),
        ("C3", {}, {"F1_0": {"wrong": [1]}}),
        ("C4", {}, {"F1_0": {"calm_run_equal": None}}),
        ("C5", {f"F5_{n}": {"hits": 3} for n in range(5)}, {}),
        ("C6", {f"{c}_{n}": {"late_refused": 0} for c in ("F1", "F3") for n in range(5)}, {}),
        ("C7", {n.replace("-", "_"): {"duplicates": 0} for n in faults.names() if n[:2] == "K1"}, {}),
    ]:
        passed = cluster_count.criteria(table(**bad), judged(**word))["passed"]
        assert [k for k, v in passed.items() if not v] == [name]


def test_more_runs_are_decided_by_hits_alone():
    assert cluster_count.more(table()) == []
    assert cluster_count.more(table(F2_0={"duplicates": 5, "unfinished": 7})) == []
    assert cluster_count.more(table(**{f"F5_{n}": {"hits": 3} for n in range(5)})) == ["F5"]
    late = {f"{c}_{n}": {"late_refused": 0} for c in ("F1", "F3") for n in range(5)}
    assert cluster_count.more(table(**late)) == ["F1", "F3"]
    assert not cluster_count.more_k1(table())
    assert cluster_count.more_k1(
        table(**{n.replace("-", "_"): {"duplicates": 0} for n in faults.names() if n[:2] == "K1"})
    )
    assert not set(faults.MORE_K1) & set(faults.names())
