"""Business Lab BL-3b: the example of a product code in the prompt, and the registered analysis, without a model."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments" / "business_lab"
sys.path[:0] = [str(LAB / "employees"), str(LAB / "customers")]

import employee_customer  # noqa: E402
import employee_example  # noqa: E402
import employee_model  # noqa: E402
import employee_run  # noqa: E402
import employee_shops  # noqa: E402
import employee_study  # noqa: E402
import employee_workflow  # noqa: E402
from customer_run import BIZLAB, git  # noqa: E402

needs_engine = pytest.mark.skipif(not BIZLAB.exists(), reason="the engine is not built")
M, N = employee_example.M, employee_example.N


def test_the_versions_differ_in_the_example_only():
    old, new, none = (employee_run.prompt_parts("W-A", "Maserlund", v) for v in employee_workflow.EXAMPLES)
    assert old == employee_run.prompt_parts("W-A", "Maserlund")
    text = json.dumps(employee_workflow.FIRST_SYSTEM, ensure_ascii=False).encode()
    assert hashlib.sha256(text).hexdigest() == employee_example.OLD_PROMPT
    words = "the catalog code of the product"
    assert old["first"].count(f"{words}, like LAMP-RED-M") == 1
    assert new["first"] == old["first"].replace(f"{words}, like LAMP-RED-M", f"{words}, like 6200-78")
    assert none["first"] == old["first"].replace(f"{words}, like LAMP-RED-M", words)
    assert all("O-000123" in v["first"] for v in (old, new, none))
    for other in (new, none):
        assert {k: v for k, v in other.items() if k != "first"} == {k: v for k, v in old.items() if k != "first"}


@needs_engine
def test_the_new_example_is_no_product():
    codes = {p["sku"] for p in employee_study.bizlab("products", 1, [N])}
    assert "6200-78" not in codes
    assert not any(c.startswith("6200") or c.endswith("-78") for c in codes)


def test_what_is_not_registered_is_refused(tmp_path, monkeypatch):
    def refused(*words, match):
        monkeypatch.setattr(sys, "argv", ["x", *words])
        with pytest.raises(SystemExit, match=match):
            employee_study.main()

    out = str(tmp_path)
    for arm, shop, example in (
        ("W-4", N, "new"),
        ("T-4", N, "old"),
        ("W-A", employee_study.RULES_SHOP, "new"),
        ("REF", N, "new"),
        ("W-A", N, "any"),
    ):
        refused(arm, "1", out, "--shop", shop, "--example", example, match="is not run in")
    refused("W-A", "1", out, "--example", "new", match="is not run in")
    refused("REF", "87762409507146", out, "--shop", N, "--example", "any", match="not used here")


def test_the_answer_in_words():
    def said(h1, h2, h3, high=0.2):
        h = {k: {"words": w, "interval_95": [0.0, high]} for k, w in (("H1", h1), ("H2", h2), ("H3", h3))}
        return employee_example.answer(h)

    worse, better, held, small, unclear = ["worse"], ["better", "held"], ["held"], ["worse", "held"], ["open"]
    assert said(unclear, better, held).startswith("the fall did not repeat")
    assert said(worse, better, held) == "the example explains the fall"
    assert said(small, better, ["better", "held"]) == "the example explains the fall"
    assert said(worse, better, small).startswith("the example explains most of it")
    assert said(worse, better, worse) == "both play a part"
    assert said(worse, better, unclear) == "open"
    assert said(worse, held, worse, 0.04).startswith("the example does not explain it")
    assert said(worse, held, worse, 0.05) == "open"
    assert said(worse, held, unclear, 0.04) == "open"


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    """All arms on the small company. The pretended adapter gives a German the example in place of the product."""
    if not BIZLAB.exists():
        pytest.skip("the engine is not built")
    folder = tmp_path_factory.mktemp("bl3b")
    cards: dict[str, dict] = {}
    now: dict[str, str] = {}

    class Pretended:
        def __init__(self, arm, study):
            assert study == "bl3b"
            self.arm = arm

        def batches(self, prompts, size=None):
            usage = {"prompt_tokens": 1, "new_tokens": 1, "cut_off": False, "seconds": 0.5, "cpu_seconds": 2.0}
            for i, p in enumerate(prompts):
                yield [i], [{"text": self.text(p)} | usage]

        def text(self, p):
            card = cards[now["shop"]][p.name.split("/")[0]]
            if p.reader == "base":
                reason = employee_customer.REASONS.get(card["why"])
                return json.dumps({"reason": reason, "new_product": card["new_product"]}, ensure_ascii=False)
            rows = [line.split(": ") for line in p.messages[1]["content"].splitlines()[1:] if ": " in line]
            # Several rows may fit, and the shops sort them differently.
            fitting = [r[1] for r in rows if (r[0] + ",").startswith(card["product"] + ",")]
            sku = fitting[0] if len(fitting) == 1 else None
            fits = "LAMP-RED-M" if now["shop"] == M else "6200-78"
            _, like, example = p.messages[0]["content"].partition("code of the product, like ")
            if self.arm == "W-A" and card["lang"] == "de" and like and not example.startswith(fits):
                sku = "LAMP-RED-M" if now["shop"] == N else "6200-78"
            read = {"order": card["order"], "sku": sku, "quantity": card["qty"], "action": card["action"]}
            return json.dumps(read)

        def identity(self, parts, retrieval):
            return SimpleNamespace(manifest=dict, digest="sha256:0")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(employee_model, "Models", Pretended)
        for shop in (M, N):
            now["shop"] = shop
            for example, arms in employee_study.EXAMPLE_ARMS.items():
                for arm in arms:
                    place = folder / shop / example
                    words = [arm, "1", str(place), "--small", "--shop", shop, "--example", example]
                    patch.setattr(sys, "argv", ["x", *words])
                    employee_study.main()
                    if arm == "scenarios":
                        lines = (place / "scenarios.jsonl").read_text().splitlines()
                        cards[shop] = {c["episode"]: c for c in (json.loads(x)["card"] for x in lines)}
    return folder


def analysed(folder, out, monkeypatch):
    monkeypatch.delenv("CODEPROOF_BIN", raising=False)
    monkeypatch.setattr(sys, "argv", ["x", str(folder), "1", str(out)])
    # B6 changed the rules that this study had frozen; see `test_business_lab_shops.py`.
    today = {path: git("rev-parse", f"HEAD:./{path}") for path in employee_shops.FROZEN}
    monkeypatch.setattr(employee_shops, "FROZEN", today)
    employee_example.main()
    return json.loads((out / "summary.json").read_text())


@needs_engine
def test_the_whole_analysis_and_the_recount(played, tmp_path, monkeypatch):
    s = analysed(played, tmp_path, monkeypatch)
    checks = s["criteria"]
    assert checks.pop("L6") is None  # CodeProof is not here
    assert all(checks.values()), (checks, s["twins"], s["only_the_example_differs"])
    assert not s["valid"]
    h = s["comparisons"]
    assert h["H1"]["words"] == h["H4"]["words"] == ["worse"]
    assert {"better"} <= set(h["H2"]["words"]) & set(h["H5"]["words"])
    assert h["H3"]["difference"] == h["H6"]["difference"] == 0
    assert h["H3"]["words"] == ["held"]
    assert s["answer"] == "the example explains the fall"
    old, new, none = (s["arms"][f"{N}/{v}/W-A"]["product_codes"] for v in employee_workflow.EXAMPLES)
    german = s["arms"][f"{N}/old/W-A"]["groups"]["language"]["de"]["tickets"]
    assert old["starts with LAMP-"] == old["the example itself"] == german > 0
    assert old["four digits, hyphen, two digits"] == 0
    assert new["the example itself"] == new["starts with LAMP-"] == 0
    assert none["the example itself"] is None
    assert old["copied"] + old["not in the rows"] == new["copied"] + new["not in the rows"]
    there = s["arms"][f"{M}/new/W-A"]["product_codes"]
    assert there["four digits, hyphen, two digits"] == there["the example itself"] == german

    recount = LAB.parents[1] / "benchmarks" / "business_lab" / "bl3b" / "recount" / "recount.py"
    command = [sys.executable, str(recount), str(played), "1", str(tmp_path / "summary.json")]
    out = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    assert len(out["same_as_summary"]) == 7
    assert all(out["same_as_summary"].values())
    assert not any(out["differs_from_evaluator"].values())


@needs_engine
def test_what_makes_the_study_invalid_is_noticed(played, tmp_path, monkeypatch):
    def with_change(name, place, change):
        folder = tmp_path / name
        for f in played.rglob("*.jsonl"):
            to = folder / f.relative_to(played)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.symlink_to(f)
        file = folder / place
        text = file.read_text()
        changed = change(text)
        assert changed != text
        file.unlink()
        file.write_text(changed)
        return analysed(folder, tmp_path / f"{name}-out", monkeypatch)["criteria"]

    def off(checks):
        return {k for k, v in checks.items() if v is False}

    def nothing(text):
        return text.replace("O-000123", "O-000124", 1)

    # The guarded arm is compared with its twin by the answers, so a prompt changed there is seen by L9 alone.
    assert off(with_change("new", f"{N}/new/W-Ag-1.jsonl", nothing)) == {"L9"}
    assert off(with_change("old", f"{N}/old/W-Ag-1.jsonl", nothing)) == {"L9", "L10"}
    swapped = with_change(
        "name", f"{N}/none/W-Ag-1.jsonl", lambda t: t.replace('"example": "none"', '"example": "old"')
    )
    assert off(swapped) == {"L9"}
    first = with_change("first", f"{N}/any/scenarios.jsonl", lambda t: t.replace('"first": "', '"first": "!', 1))
    assert "L5" in off(first)
