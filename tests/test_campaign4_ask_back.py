"""WS3k's ask-back rule (A20): the registered counts on seen data, and its edge cases."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "campaign4" / "ws3k"))
pytest.importorskip("torch")
rk = pytest.importorskip("rules_k")

DATA = ROOT / "benchmarks" / "open_models" / "campaign4"


def load(study: str):
    d = rk.rg.ws2.load(DATA / study / "data")
    return rk.gates.Slots(d), rk.rg.ws2.test_rows(d)


def counts(study: str, **kw) -> tuple[int, int]:
    sl, rows = load(study)
    asked = [
        (r.get("clear", r["ptype"] != "ambiguous"), rk.asks(rk.slots(sl, r["business"], r["email"], **kw)))
        for r in rows
    ]
    return sum(a for c, a in asked if c), sum(a for c, a in asked if not c)


def test_registered_counts_on_seen_data():
    assert counts("ws3g") == (52, 116)
    assert counts("ws3h") == (30, 293)
    assert counts("ws3h", negation=False)[0] == 90


def test_registered_lookup_count():
    sl, rows = load("ws3h")
    d = rk.rg.ws2.load(DATA / "ws3h" / "data")
    sku = {b: v["keys"]["sku"] for b, v in d["businesses"].items()}
    got = [
        rk.lookup(sl, r["business"], rk.slots(sl, r["business"], r["email"])) == r["expected"][sku[r["business"]]]
        for r in rows
        if r["clear"]
    ]
    assert sum(got) == 371


@pytest.mark.parametrize(
    ("text", "ask"),
    [
        ("I want to return Ember tent. Number of units: 2. My name is Bao.", False),
        ("I want to return Embre tent.", False),
        ("I want to return Ember tent, not the Polar tent.", False),
        ("I want to return Ember or Polar tent.", True),
        ("I want to return tents. Number of units: 2.", True),
        ("I want to return the Ember tent or lantern.", True),
        ("I want to return not the Ember tent.", True),
        ("", True),
    ],
)
def test_rule(text: str, ask: bool):
    sl, _ = load("ws3h")
    assert rk.asks(rk.slots(sl, "A", text)) is ask


def test_edits():
    assert [rk.edits("ember", w) for w in ("ember", "embre", "embr", "embers", "number")] == [0, 1, 1, 1, 2]
