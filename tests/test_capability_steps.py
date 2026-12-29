"""The NCC pilot in small steps, without any model: every step with replies written here, the stops, and the score."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "experiments/capability_compilation/steps"
sys.path.insert(0, str(STEPS))
import steps_run as run  # noqa: E402
import steps_score  # noqa: E402

apart = pytest.mark.skipif(
    os.geteuid() != 0
    or not shutil.which("setpriv")
    or subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode != 0,
    reason="needs root and network namespaces",
)

FIELDS = [
    {"name": "wish", "type": "text", "values": ["yes", "other"], "about": "a"},
    {"name": "thing", "type": "text", "about": "b"},
    {"name": "count", "type": "integer", "about": "c"},
    {"name": "day", "type": "date", "about": "d"},
]
NOTHING = {"wish": "other", "thing": None, "count": None, "day": None}
DECIDE = """```python
def decide(fields, sender, received, tables):
    if fields["wish"] == "yes":
        return ANSWERS[fields["count"]]
    return {"do": "not_decided"}
```"""
PLAN = {"parts": [{"fields": ["wish", "count"], "by": "code", "how": "h"}, {"fields": ["thing", "day"], "how": "h"}]}


class Writer:
    """Stands in for the compiler's model. It copies the example answers, which only a test may do."""

    def __init__(self, shop, change=None):
        self.asked, self.shop, self.change = [], shop, change or (lambda kind, prompt, reply: reply)

    def __call__(self, prompt, limit, effort="high"):
        kinds = {
            "A small business gets": "fields",
            "Write a program that applies": "rules",
            "A program answers the messages": "frame",
            "People have written": "strong",
            "You answer the messages": "direct",
        }
        kind = next((v for k, v in kinds.items() if prompt.startswith(k)), None)
        if kind is None:
            kind = "plan" if "Do not write the program" in prompt else "part"
        self.asked.append((kind, limit, effort, prompt))
        reply = self.change(kind, prompt, self.reply(kind, prompt))
        if reply is None:
            return {"status": "cut", "why": "max_tokens", "reply": "", "tokens": limit, "input_tokens": 1}
        return {"status": "replied", "reply": reply, "tokens": 10, "input_tokens": 5}

    def reply(self, kind, prompt):
        ids = [m["id"] for m in self.shop.examples]
        if kind == "fields":
            values = {k: NOTHING | {"wish": "yes", "count": n} for n, k in enumerate(ids)}
            return json.dumps({"fields": FIELDS, "examples": values})
        if kind == "rules":
            return DECIDE.replace("ANSWERS", repr([self.shop.gold[k] for k in ids]))
        if kind == "plan":
            parts = PLAN["parts"]
            if '"by": "model"' in prompt:
                parts = [p | {"by": b} for p, b in zip(parts, ("model", "code"), strict=True)]
            return json.dumps({"parts": parts})
        if kind == "part":
            texts = [m["text"] for m in self.shop.examples]
            if "It fills in: wish, count." in prompt:
                extra = "    ask('hello')\n" if "ask(prompt: str)" in prompt else ""
                head = "def read(message, tables, known, ask=None):\n" + extra
                body = f"    t = {texts!r}\n    n = t.index(message['text']) if message['text'] in t else None\n"
                end = "    return {'wish': 'other' if n is None else 'yes', 'count': n}\n"
                return f"```python\n{head}{body}{end}```"
            return "```python\ndef read(message, tables, known):\n    return {'thing': None, 'day': 'soon'}\n```"
        if kind == "direct":
            return json.dumps({m["id"]: {"do": "not_decided"} for m in self.shop.messages if f"[{m['id']}]" in prompt})
        if kind == "strong":
            return json.dumps({m["id"]: NOTHING for m in self.shop.messages[1:]})
        return "I would leave it."


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    monkeypatch.setattr(run.ncc_program, "CALLS", 1)
    return run.Business(tmp_path, "tools")


def written(monkeypatch, shop, change=None):
    writer = Writer(shop, change)
    monkeypatch.setattr(run, "call", writer)
    return writer


def said(prompt):
    return "noted: " + prompt


@apart
def test_the_whole_way_with_written_replies(shop, monkeypatch, tmp_path):
    writer = written(monkeypatch, shop)
    end = run.practice(shop, said)
    assert end == {"complete": True, "effort": "high", "rounds": 1}
    run.keep(tmp_path / "practice.json", end)
    kinds = [k for k, *_ in writer.asked]
    assert {k: kinds.count(k) for k in kinds} == {"fields": 1, "rules": 1, "plan": 2, "part": 4}
    for kind, limit, _, prompt in writer.asked:
        assert limit == run.LIMIT[kind] and f"{limit:,} tokens" in prompt
        # Nobody who compiles sees a message, the author's fields, or that there is another arm.
        assert not any(m["text"] in prompt for m in shop.messages)
        assert not any(run.json.dumps(f["about"], ensure_ascii=False) in prompt for f in shop.b["fields"])
        rules_seen = shop.b["rules"] in prompt
        assert rules_seen == (kind in ("fields", "rules"))
        if kind == "rules":
            assert not any(m["text"] in prompt for m in shop.examples)
    without = [p for k, _, _, p in writer.asked if k in ("plan", "part") and "Qwen" not in p]
    assert len(without) == 4  # a plan, two parts, and the part of the other arm that is code
    before = len(writer.asked)
    run.practice(shop, said)
    assert len(writer.asked) == before  # nothing is asked twice

    with run.ThreadPoolExecutor(8) as pool:
        for arm in run.ARMS:
            shop.play_reading(arm, said, pool)
        shop.play_reference(lambda p: "no object", pool)
    shop.strong()
    shop.direct()
    shop.free(lambda message, head: 'So: {"do": "not_allowed"}')
    rows = shop.load("answers-compiled.json")
    assert len(rows) == 40 and all(len(r["parts"][0]["asked"]) == 1 for r in rows.values())
    assert rows["m01"]["fields"]["day"] is None and rows["m01"]["parts"][1]["invalid"] == ["day"]
    assert all(not r["parts"][0]["asked"] for r in shop.load("answers-compiled-without-model.json").values())
    strong = shop.load("answers-strong-reader.json")
    assert strong["m01"]["answer"] is None and strong["m02"]["answer"] == {"do": "not_decided"}

    report = steps_score.score(tmp_path)
    undecided = sum(g == {"do": "not_decided"} for k, g in shop.gold.items() if k.startswith("m"))
    for arm in ("compiled", "compiled-without-model", "direct"):
        assert report["arms"][arm]["right"] == undecided and report["arms"][arm]["asked"] == 40
    assert report["arms"]["free"]["asked"] == 10 and report["complete"] == ["tools"]
    # One business is not three: nothing is measured, and nothing is zero.
    assert report["passed"] == {"S1": False, "S2": None, "S3": True, "P2": None, "P3": None, "P4": None}
    assert report["follows"].startswith("the line ends")
    assert report["parts"]["tools"]["compiled"][0]["asked"] == 40
    assert report["tokens"]["all"]["output"] == run.spent(tmp_path) == 10 * len(writer.asked)
    (tmp_path / "result.json").write_text(json.dumps(report))
    again = subprocess.run([sys.executable, STEPS / "steps_recount.py", tmp_path], capture_output=True, text=True)
    assert again.returncode == 0 and "agree" in again.stdout, again.stdout + again.stderr


@apart
def test_corrections_and_the_second_round(shop, monkeypatch):
    def change(kind, prompt, reply):
        if kind == "fields" and "could not be used" not in prompt:
            return '{"fields": []}'
        if kind == "rules":
            return "```python\ndef decide(f, s, r, t):\n    return {'do': 'not_decided'}\n```"
        if kind == "frame":
            return DECIDE.replace("ANSWERS", repr([shop.gold[m["id"]] for m in shop.examples]))
        if kind == "part" and "It fills in: thing, day." in prompt:
            return None if effort[0] == "high" else reply
        return reply

    effort = ["high"]
    writer = written(monkeypatch, shop, change)
    inner = shop.both_readings

    def rounds(ask, setting, mark=""):
        effort[0] = setting
        return inner(ask, setting, mark)

    monkeypatch.setattr(shop, "both_readings", rounds)
    end = run.practice(shop, said)
    assert end == {"complete": True, "effort": "medium", "rounds": 2}
    asked = [(k, e) for k, _, e, _ in writer.asked]
    assert asked.count(("fields", "high")) == 2 and asked.count(("frame", "high")) == 1
    assert asked.count(("part", "high")) == 6 and asked.count(("part", "medium")) == 4  # two corrections, then none
    lost = [p for k, _, _, p in writer.asked if k == "part" and "was lost" in p]
    assert len(lost) == 2 and "longer than there was room for" in lost[0]
    assert (shop.folder / "round1/compiled.json").exists()
    cut, made = steps_score.calls(shop.out)[1]
    assert (cut, made) == (4, len(writer.asked))


@apart
def test_practice_can_end_the_line(shop, monkeypatch):
    written(monkeypatch, shop, lambda kind, prompt, reply: None if kind == "rules" else reply)
    end = run.practice(shop, said)
    assert not end["complete"] and end["effort"] is None and end["rounds"] == 1
    found = shop.load("frame.json")
    assert found["frame"] and found["code"] is None and len(found["history"]) == 2


@apart
def test_errors_in_a_part_do_not_stop_the_program(shop):
    shop.shape = {"fields": FIELDS, "examples": {}}
    part = {"fields": ["wish", "count"], "by": "code"}
    m = shop.messages[0]
    for code, wrong in (("return 1 / 0", True), ("return []", True), ("return {'wish': 'no', 'count': True}", False)):
        end = shop.one_part(f"def read(message, tables, known):\n    {code}\n", part, m, {}, said)
        assert end["values"] == {"wish": None, "count": None} and bool(end["error"]) == wrong
        assert end["invalid"] == ([] if wrong else ["wish", "count"])
    seen = "def read(message, tables, known):\n    return {'wish': 'yes' if 'intended' in message else 'other'}\n"
    assert shop.one_part(seen, part, m, {}, said)["values"]["wish"] == "other"


def test_the_formats():
    good = {"fields": FIELDS, "examples": {"x01": NOTHING}}
    assert run.wrong_frame(good, ["x01"]) == []
    for bad in (
        None,
        good | {"more": 1},
        good | {"fields": FIELDS[:3]},
        good | {"fields": [*FIELDS[:3], FIELDS[0]]},
        good | {"fields": [*FIELDS[:3], FIELDS[3] | {"type": "number"}]},
        good | {"examples": {}},
        good | {"examples": {"x01": NOTHING | {"wish": "no"}}},
        good | {"examples": {"x01": NOTHING | {"day": "tomorrow"}}},
    ):
        assert run.wrong_frame(bad, ["x01"])
    names = [f["name"] for f in FIELDS]
    assert run.wrong_plan(PLAN, names, False) == [] and run.wrong_plan(PLAN, names, True)
    for bad in ({}, {"parts": []}, {"parts": PLAN["parts"][:1]}, {"parts": PLAN["parts"] + PLAN["parts"][:1]}):
        assert run.wrong_plan(bad, names, False)
    assert run.json_block('```json\n{"a": 1}\n```\n```python\n{}\n```') == {"a": 1} and run.json_block("{}") is None


def test_the_sum_of_all_limits_is_the_registered_one():
    k = run.LIMIT
    reading = 2 * (2 * k["plan"] + (run.MOST_PARTS + run.MOST_CORRECTIONS) * k["part"])
    frame = 2 * k["fields"] + k["rules"] + k["frame"]
    whole = 4 * (frame + reading + k["strong"] + 4 * k["direct"]) + reading
    assert whole == 1_432_000 <= run.MOST_TOKENS == 1_500_000
    text = (STEPS.parent / "STEPS_REGISTRATION.md").read_text()
    assert "**1,432,000**" in text and frame + 2 * reading == 400_000


def test_no_call_starts_that_might_break_the_limit(shop, monkeypatch):
    monkeypatch.setattr(run, "MOST_TOKENS", 40_000)
    during = []

    def call(prompt, limit, effort):
        during.append(run.spent(shop.out))
        return {"status": "failed", "why": "x", "reply": "", "tokens": 3, "input_tokens": 1}

    monkeypatch.setattr(run, "call", call)
    assert shop.ask("rules-0", "x") == (None, "not asked")  # a failed call is charged in full: only two fit
    assert during == [16_000, 32_000] and run.spent(shop.out) == 32_000


def test_the_prompts_name_no_business():
    tree = ast.walk(ast.parse((STEPS / "steps_prompts.py").read_text()))
    source = " ".join(n.value for n in tree if isinstance(n, ast.Constant) and isinstance(n.value, str)).lower()
    words = set(re.findall(r"[a-z]{4,}", source))
    for trade in ("tools", "pool", "bikes", "gardens"):
        b = json.loads((run.OLD / trade / "business.json").read_text())
        names = {c["name"] for c in b["commands"]} | {t.lower() for t in b["tables"]}
        assert not names - {"people"} & words, trade  # people: an ordinary word
        assert b["name"].lower() not in source


def test_what_follows_is_the_registered_table():
    good = dict.fromkeys(("S1", "S2", "S3", "P2", "P3", "P4"), True)
    low, high = Fraction(6, 10), Fraction(8, 10)
    says = lambda change=None, p=True, a=low, b=high: steps_score.follows(good | (change or {}), p, a, b)  # noqa: E731
    assert says().startswith("a study with new businesses is proposed")
    assert says(p=False).startswith("the line ends") and says({"S1": False}).startswith("the line ends")
    assert "as good" in says({"S2": False, "P2": False}, a=Fraction(75, 100))
    assert "weak point" in says({"S2": False, "P2": False}) and "not shown" in says({"P2": False, "P3": False})
    assert "too hard" in says({"P3": False, "P4": False}) and "interface" in says({"S3": False})
    assert says({"P2": None}, a=None) == "incomplete"
