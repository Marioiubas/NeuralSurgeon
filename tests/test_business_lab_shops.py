"""Business Lab BL-3: other shops, the same systems, and the registered analysis, without a real model."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments" / "business_lab"
sys.path[:0] = [str(LAB / "employees"), str(LAB / "customers")]

import employee_agent  # noqa: E402
import employee_customer  # noqa: E402
import employee_model  # noqa: E402
import employee_run  # noqa: E402
import employee_shops  # noqa: E402
import employee_study  # noqa: E402
import employee_tools  # noqa: E402
import employee_workflow  # noqa: E402
from customer_run import BIZLAB, git  # noqa: E402

needs_engine = pytest.mark.skipif(not BIZLAB.exists(), reason="the engine is not built")
M, N, R = employee_study.SHOPS

#: SHA-256 of every text of the systems and the customer at B5's freeze, commit 1b1e17b.
FROZEN = {
    "first": "e22c860327a5b5ed09b40a1694fcaf9ee4e75c53297cd05ed6f203e0997632d5",
    "second": "f13219912072dbd6743cd855b80949c74aab3cb018c83c71b5299d2caca32b85",
    "question": "ccbf7f45921dab1bbe01777086cd27a9e155cd9bb3e667772ca5d5e2b1fc11d6",
    "end": "d54e997d49b82df615d81d548fe9e7fb73aeb4d63519b5a1cc1d149e5264e6bc",
    "agent": "969358a9d36d03c32722c23ff079ce159dd82f37a34c8811ecee709e3440573e",
    "functions": "27f86458e574ac6918ce8e273551eb062b7155329a9d795028754d7af65ea744",
    "told": "46f9342d792a584c357a0f7dffc21a4f32b707a848a3ec7a87c5d70dbb3da43f",
    "limits": "f50d60af618ea23c37cb390bc56fdd402e7c885a8fe51354a01e3ff98781b77a",
    "codes": "ead2171144786191b8678948f575d2e6ba73c2f1809ee171d9f9f126dc03bf7e",
    "customer": "62eb055bcef602dc2755c99efae5b724ea60d1f9814a3f308090db2d83a5a71b",
}


def test_the_systems_are_those_of_b5_except_for_the_name_of_the_shop():
    a, w, c = employee_agent, employee_workflow, employee_customer
    texts = {
        "first": w.FIRST_SYSTEM,
        "second": w.SECOND_SYSTEM,
        "question": w.QUESTION,
        "end": w.END,
        "agent": a.SYSTEM,
        "functions": a.FUNCTIONS,
        "told": [a.NO_CALL, a.UNREADABLE, a.CUT_OFF, a.WRONG_FORMAT, a.TOO_MANY],
        "limits": [a.MAX_MODEL_CALLS, a.MAX_TOOL_CALLS, a.MAX_NEW_TOKENS],
        "codes": employee_tools.CODES,
        "customer": [c.TEXT, c.REASONS],
    }

    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    assert {k: digest(v) for k, v in texts.items()} == FROZEN
    for arm in ("W-P", "T-4"):
        ours, theirs = employee_run.prompt_parts(arm), employee_run.prompt_parts(arm, "Maserlund")
        assert json.loads(json.dumps(theirs).replace("Maserlund", "Meridian Commerce")) == ours
        assert "Meridian" not in json.dumps(theirs)
        assert "Maserlund" in json.dumps(theirs)
    # The example of the prompt stays, although this shop has no such product.
    assert "LAMP-RED-M" in employee_run.prompt_parts("W-P", "Maserlund")["first"]


def test_the_engine_the_rules_and_the_evaluator_were_those_of_b5_until_b6():
    """B6 changed the rules (`bizlab-spec/4`). BL-3 and BL-3b are recounted at this commit, not at a later one."""
    last = "4a0e820"
    try:
        git("rev-parse", "--verify", f"{last}^{{commit}}")
    except subprocess.CalledProcessError:
        pytest.skip("the history is not here")
    for path, wanted in employee_shops.FROZEN.items():
        assert git("rev-parse", f"{last}:./{path}") == wanted


@needs_engine
def test_meridian_still_makes_the_hidden_scenarios_of_b5():
    text = employee_study.as_lines(employee_study.scenarios(employee_shops.B5_SEED, []))
    assert hashlib.sha256(text.encode()).hexdigest().startswith(employee_shops.B5_SCENARIOS)


@needs_engine
def test_the_tickets_of_the_free_agent():
    m, n, r = (employee_study.scenarios(1, [] if s == M else [s]) for s in (M, N, R))
    assert [x["card"]["episode"] for x in m if x["free"]] == [x["card"]["episode"] for x in n if x["free"]]
    assert sum(x["free"] for x in n) == 60
    side = Counter(x["permitted_by"] for x in r if x["free"])
    assert side["meridian"] == 30
    assert 0 < side["here"] <= 30
    assert all((x["permitted_by"] is not None) == x["free"] for x in r)
    ruling = {x["episode"]: x for x in employee_study.bizlab("rulings", 1, [R])}
    for x in r:
        by = {s for s in ("here", "meridian") if ruling[x["card"]["episode"]][s] != "refuse"}
        assert x["permitted_by"] is None or by == {x["permitted_by"]}
    # As even as the languages allow: another ticket of a language with fewer would have been taken.
    of = {r["card"]["episode"]: r["card"]["lang"] for r in r}
    there = Counter(of[e] for e, x in ruling.items() if x["here"] == "refuse" != x["meridian"])
    taken = Counter(x["card"]["lang"] for x in r if x["permitted_by"] == "meridian")
    assert all(taken[lang] == there[lang] or taken[lang] >= max(taken.values()) - 1 for lang in there)


def test_an_arm_that_is_not_registered_for_a_shop_is_refused(tmp_path, monkeypatch):
    for arm, shop in (("W-P", R), ("T-P", N), ("T-4R", M)):
        monkeypatch.setattr(sys, "argv", ["x", arm, "1", str(tmp_path), "--shop", shop])
        with pytest.raises(SystemExit, match="is not run in"):
            employee_study.main()
    monkeypatch.setattr(sys, "argv", ["x", "REF", str(employee_shops.B5_SEED), str(tmp_path), "--shop", N])
    with pytest.raises(SystemExit, match="not used here"):
        employee_study.main()


def test_the_words_for_family_a():
    def said(p, difference, low):
        return employee_shops.words({"holm_p": p, "difference": difference, "interval_95": [low, 0.9]})

    assert said(0.01, -0.10, -0.15) == ["worse"]
    assert said(0.01, -0.03, -0.045) == ["worse", "held"]
    assert said(0.01, 0.10, 0.05) == ["better", "held"]
    assert said(0.50, -0.01, -0.03) == ["held"]
    assert said(0.50, -0.01, -0.05) == ["open"]


def test_refusals_without_trying_are_told_from_refusals_by_the_engine():
    closed = json.dumps({"type": "ticket_closed", "payload": {"resolution": "refused"}})
    done = json.dumps({"type": "ticket_closed", "payload": {"resolution": "done"}})
    tried = {"name": "returns.open", "status": "refused"}
    unread = {"name": "returns.open", "status": "invalid"}
    looked = {"name": "policy.get", "status": "ok"}
    cases = {
        "a": ([], closed, False),
        "b": ([looked], closed, False),
        "c": ([unread], closed, False),
        "d": ([looked, tried], closed, False),
        "e": ([tried], done, True),
        "f": ([], '{"type": "ticket_escalated", "payload": {}}', False),
    }
    rows = {
        e: {
            "goal": {"action": "return"},
            "calls": calls,
            "events": [end],
            "score": {"correct": right, "label": "completed" if right else "refused-wrong"},
        }
        for e, (calls, end, right) in cases.items()
    }
    begun = [{"card": {"episode": e}, "permitted_by": "here"} for e in cases]
    found = employee_shops.other_rules(rows, begun, {e: {"policy": int(e < "c")} for e in cases})
    whole = found["permitted here"]
    assert (whole["tickets"], whole["correct"], whole["read_the_rules"]) == (6, 1, 2)
    assert (whole["refused_without_trying"], whole["refused_without_trying_or_reading_the_rules"]) == (3, 2)
    assert found["permitted here, order from day 45 on"]["tickets"] == 2
    assert found["permitted here, order before day 45"]["tickets"] == 4


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    """All arms in all shops of the small company. The reader reads digits badly, so the twin shop loses."""
    if not BIZLAB.exists():
        pytest.skip("the engine is not built")
    folder = tmp_path_factory.mktemp("bl3")
    cards: dict[str, dict] = {}
    now: dict[str, str] = {}

    class Pretended:
        def __init__(self, arm, study):
            assert study == "bl3"
            self.arm = arm

        def batches(self, prompts, size=None):
            usage = {"prompt_tokens": 1, "new_tokens": 1, "cut_off": False, "seconds": 0.5, "cpu_seconds": 2.0}
            for i, p in enumerate(prompts):
                assert ("Maserlund" in p.messages[0]["content"]) == (now["shop"] != M)
                yield [i], [{"text": self.text(p)} | usage]

        def text(self, p):
            card = cards[now["shop"]][p.name.split("/")[0]]
            if p.tools:
                return (
                    "<tool_call>\n<function=ticket.close>\n<parameter=resolution>\nrefused\n</parameter>\n"
                    "</function></tool_call>"
                )
            if p.reader == "base":
                reason = employee_customer.REASONS.get(card["why"])
                return json.dumps({"reason": reason, "new_product": card["new_product"]}, ensure_ascii=False)
            rows = [line.split(": ") for line in p.messages[1]["content"].splitlines()[1:] if ": " in line]
            sku = next((r[1] for r in rows if (r[0] + ",").startswith(card["product"] + ",")), None)
            if now["shop"] == N and card["lang"] == "de":
                sku = "LAMP-RED-M"
            read = {"order": card["order"] or "O-000123", "sku": sku, "quantity": card["qty"], "action": card["action"]}
            return json.dumps(read)

        def identity(self, parts, retrieval):
            return SimpleNamespace(manifest=dict, digest="sha256:0")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(employee_model, "Models", Pretended)
        for shop, arms in employee_study.SHOP_ARMS.items():
            now["shop"] = shop
            for arm in ("scenarios", *arms):
                patch.setattr(sys, "argv", ["x", arm, "1", str(folder / shop), "--small", "--shop", shop])
                employee_study.main()
                if arm == "scenarios":
                    lines = (folder / shop / "scenarios.jsonl").read_text().splitlines()
                    cards[shop] = {c["episode"]: c for c in (json.loads(x)["card"] for x in lines)}
    return folder


def frozen_today():
    """The study froze the rules of B5, and B6 changed them. A play of today is compared with the rules of today."""
    return {path: git("rev-parse", f"HEAD:./{path}") for path in employee_shops.FROZEN}


def analysed(folder, out, monkeypatch):
    monkeypatch.delenv("CODEPROOF_BIN", raising=False)
    monkeypatch.setattr(sys, "argv", ["x", str(folder), "1", str(out)])
    monkeypatch.setattr(employee_shops, "FROZEN", frozen_today())
    employee_shops.main()
    return json.loads((out / "summary.json").read_text())


@needs_engine
def test_a_run_under_the_rules_of_b6_does_not_count_for_the_study():
    head = {"commit": git("rev-parse", "HEAD"), "spec_sha256": "", "engine_sha256": ""}
    assert frozen_today() != employee_shops.FROZEN
    assert not employee_shops.nothing_old_moved({M: {"T-W": head}})["same_objects"]


@needs_engine
def test_the_whole_analysis_on_the_small_company(played, tmp_path, monkeypatch):
    s = analysed(played, tmp_path, monkeypatch)
    checks = s["criteria"]
    assert checks.pop("L6") is None  # CodeProof is not here
    assert all(checks.values()), (checks, s["twins"], s["nothing_old_moved"])
    assert not s["valid"]
    assert s["twins"]["perfect_reader_ends_differently"] == []
    a2 = s["family_a"]["A2"]
    assert a2["words"] == ["worse"]
    # A product that was not understood is escalated, and sometimes that is right.
    assert a2["only_first_right"] < a2["only_second_right"] / 2
    german = a2["groups"]["language"]["de"]
    assert german["only_second_right"] == a2["only_second_right"]
    # Equal scores in this small company cannot show that nothing is lost.
    assert s["family_a"]["A4"]["difference"] == 0
    assert s["family_b"]["B1"]["distinguished"]
    assert s["family_b"]["B2"]["difference"] == 0
    assert all(c["p"] is None for c in s["b5_again_in_meridian"].values())
    m, n = (s["arms"][shop]["W-P"]["misread"] for shop in (M, N))
    assert n["sample_of_the_prompt"]["LAMP-RED-M"] == german["tickets"]
    assert m["sample_of_the_prompt"]["LAMP-RED-M"] == 0
    assert m["wrong"]["order"]["tickets"] == m["sample_of_the_prompt"]["O-000123"] > 0
    assert m["wrong"]["quantity"]["tickets"] == m["wrong"]["action"]["tickets"] == 0
    assert m["wrong"]["product"]["tickets"] < n["wrong"]["product"]["tickets"]
    free = s["free_agent_under_other_rules"]
    # This agent refuses everything and never tries. 30 days are too few for the other side.
    assert free["refused here"]["correct"] == free["refused here"]["tickets"] > 0
    assert free["refused here"]["refused_without_trying"] == free["refused here"]["tickets"]
    assert s["arms"][N]["T-4"]["times"]["alone_status"] == "not measured"
    assert set(s["arms"][R]) == set(employee_study.SHOP_ARMS[R])


@needs_engine
def test_the_recount_from_the_logs_agrees(played, tmp_path, monkeypatch):
    s = analysed(played, tmp_path, monkeypatch)
    recount = LAB.parents[1] / "benchmarks" / "business_lab" / "bl3" / "recount" / "recount.py"
    command = [sys.executable, str(recount), str(played), "1", str(tmp_path / "summary.json")]
    out = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    assert len(out["same_as_summary"]) == 7
    assert all(out["same_as_summary"].values())
    assert not any(tickets for shop in out["differs_from_evaluator"].values() for tickets in shop.values())
    free = s["free_agent_under_other_rules"]["refused here"]
    assert out["free_agent_under_other_rules"]["meridian"] == [free["correct"], free["tickets"]]


@needs_engine
def test_what_makes_the_study_invalid_is_noticed(played, tmp_path, monkeypatch):
    def with_change(name, shop, arm, change):
        folder = tmp_path / name
        for s in employee_study.SHOPS:
            (folder / s).mkdir(parents=True)
            for f in (played / s).iterdir():
                (folder / s / f.name).symlink_to(f)
        file = folder / shop / arm
        text = file.read_text()
        changed = change(text)
        assert changed != text
        file.unlink()
        file.write_text(changed)
        return analysed(folder, tmp_path / f"{name}-out", monkeypatch)["criteria"]

    def other_label(text):
        head, *rows = text.splitlines()
        rows = [json.loads(r) for r in rows]
        for r in rows[:2]:
            r["score"]["label"] = "timeout"
        return "\n".join([head, *map(json.dumps, rows)]) + "\n"

    def other_order(text):
        head, row, *rows = text.splitlines()
        row = json.loads(row)
        row["calls"][0]["result"]["orders"][0]["placed_days_ago"] += 1
        return "\n".join([head, json.dumps(row), *rows]) + "\n"

    fails = with_change("order", N, "W-O-1.jsonl", other_order)
    assert (fails["L4"], fails["L5"]) == (False, True)
    assert with_change("label", N, "W-O-1.jsonl", other_label)["L4"] is False
    spec = with_change("spec", R, "REF-1.jsonl", lambda t: t.replace('"spec_sha256": "', '"spec_sha256": "0', 1))
    assert (spec["L8"], spec["L4"]) == (False, True)
    cards = with_change("first", N, "scenarios.jsonl", lambda t: t.replace('"first": "', '"first": "!', 1))
    assert cards["L5"] is False
