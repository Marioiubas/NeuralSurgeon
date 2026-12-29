"""NCC pilot without any model: the format, the programs' room, the steps with replies written here, and the score."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PILOT = Path(__file__).resolve().parents[1] / "experiments/capability_compilation/pilot"
sys.path.insert(0, str(PILOT))
import ncc_business as nb  # noqa: E402
import ncc_program  # noqa: E402
import ncc_prompts as say  # noqa: E402
import ncc_run  # noqa: E402
import ncc_score  # noqa: E402

apart = pytest.mark.skipif(
    os.geteuid() != 0
    or not shutil.which("setpriv")
    or subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode != 0,
    reason="needs root and network namespaces",
)


def one(letter, n, language):
    wish = ("lend", "forbidden", "other")[n % 3]
    return {
        "id": f"{letter}{n + 1:02}",
        "language": language,
        "from": "M-1",
        "received": "2031-05-14T09:30",
        "text": f"{letter}{n} {wish}",
        "fields": {"wish": wish, "thing": "T-1", "days": 2, "day": None},
        "intended": ("command", "not_allowed", "not_decided")[n % 3],
    }


def business():
    def messages(part, letter):
        languages = [k for k, v in nb.LANGUAGES[part].items() for _ in range(v)]
        return [one(letter, n, language) for n, language in enumerate(languages)]

    return {
        "name": "Shed",
        "rules": "word " * 400,
        "tables": {"people": [{"id": "M-1"}], "things": [{"id": f"T-{n}", "price": n} for n in range(24)]},
        "commands": [
            {"name": n, "about": "", "args": {"thing": {"type": "text"}, "days": {"type": "integer"}}}
            for n in ("lend", "take", "sell")
        ],
        "fields": [
            {"name": "wish", "type": "text", "values": ["lend", "forbidden", "other"], "about": ""},
            {"name": "thing", "type": "text", "about": ""},
            {"name": "days", "type": "integer", "about": ""},
            {"name": "day", "type": "date", "about": ""},
        ],
        "examples": messages("examples", "x"),
        "messages": messages("messages", "m"),
    }


def test_the_format_is_checked_strictly():
    assert nb.faults(business()) == []
    for change, word in (
        (lambda b: b.update(extra=1), "exactly the keys"),
        (lambda b: b.update(rules="short"), "words"),
        (lambda b: b["messages"][3].update({"from": "M-9"}), "not in the tables"),
        (lambda b: b["messages"][3]["fields"].update(day="14.5.2031"), "cannot be"),
        (lambda b: b["messages"][3]["fields"].update(days=True), "cannot be"),
        (lambda b: b["messages"][3]["fields"].update(wish="buy"), "cannot be"),
        (lambda b: b["messages"][3]["fields"].pop("day"), "exactly"),
        (lambda b: b["messages"].pop(), "ids must be"),
        (lambda b: b["messages"][0].update(language="el"), "languages"),
        (lambda b: b["tables"]["things"][0].update(price=1.5), "whole numbers"),
    ):
        b = copy.deepcopy(business())
        change(b)
        assert any(word in f for f in nb.faults(b)), word


def test_answers():
    commands, good = business()["commands"], {"do": "lend", "args": {"thing": "T-1", "days": 2}}
    assert nb.wrong_answer(good, commands) is None and nb.wrong_answer({"do": "not_allowed"}, commands) is None
    for bad in (None, [], {"do": "burn"}, {"do": "lend"}, {"do": "lend", "args": {"thing": "T-1", "days": "2"}}):
        assert nb.wrong_answer(bad, commands)
    assert nb.same(good, {"do": "lend", "args": {"days": 2, "thing": "T-1"}, "why": "x"})
    assert not nb.same(good, {"do": "lend", "args": {"days": 3, "thing": "T-1"}}) and not nb.same(good, None)
    assert nb.last_object('so {"a": {"b": 1}} and {"c": 2} }') == {"c": 2} and nb.last_object("{none") is None
    assert nb.code_of("```python\n1\n```\ntext\n```py\n2\n```") == "2\n" and nb.code_of("```python\ncut") is None


def test_a_program_may_only_use_what_was_named():
    head = "def answer(m, t):\n    return {}\n"
    assert ncc_program.refused("import re\nfrom datetime import date\n" + head, "answer") is None
    for bad in ("import os\n", "from subprocess import run\n", "open('x')\n", "().__class__\n", "eval('1')\n", "x ="):
        assert ncc_program.refused(bad + head, "answer")
    assert "no function" in str(ncc_program.refused(head, "decide"))


@apart
def test_a_program_runs_alone():
    code = "def answer(m, t, ask):\n    print('noise')\n    return {'do': ask(m['text']) + ask('b')}\n"
    end = ncc_program.play(code, "answer", [{"text": "a"}, {}], str.upper)
    assert end["answer"] == {"do": "AB"} and [a["reply"] for a in end["asked"]] == ["A", "B"]
    greedy = "def answer(m, t, ask):\n    return [ask('x') for _ in range(9)]\n"
    end = ncc_program.play(greedy, "answer", [{}, {}], str)
    assert "at most 4" in end["error"] and len(end["asked"]) == 4 and end["line"] == 2
    away = "import json\ndef f(a):\n    return 1 / a\n"
    assert ncc_program.play(away, "f", [0])["line"] == 3


DECIDE = """```python
def decide(fields, sender, received, tables):
    if fields["wish"] == "lend":
        return {"do": "lend", "args": {"thing": fields["thing"], "days": fields["days"]}}
    return {"do": "not_allowed" if fields["wish"] == "forbidden" else "not_decided"}
```"""
PATTERNS = """```python
def answer(message, tables%s):
    text = %s
    if "lend" in text:
        return {"do": "lend", "args": {"thing": "T-1", "days": 2}}
    return {"do": "not_allowed" if "forbidden" in text else "not_decided"}
```"""


@apart
def test_all_steps_with_written_replies(tmp_path, monkeypatch):
    b, asked = business(), []
    seen = {m["id"]: m["fields"] for m in say.both(b)}
    seen["m01"] = seen["m01"] | {"days": 5}  # the reader understands one message differently

    def call(prompt, limit):
        asked.append(prompt)
        reply = "?"
        if prompt.startswith("# Format"):
            first = "It breaks the format" not in prompt
            reply = json.dumps(b | {"rules": "short"} if first else b)
        elif prompt.startswith("Write a program that applies"):
            reply = DECIDE
        elif prompt.startswith("People have written"):
            reply = json.dumps(seen)
        elif prompt.startswith("Write a program that answers"):
            with_model = "ask(prompt: str)" in prompt
            reply = PATTERNS % ((", ask", 'ask(message["text"])') if with_model else ("", '"other"'))
        elif prompt.startswith("You answer the messages"):
            some = [m for m in b["messages"] if f"[{m['id']}]" in prompt]
            reply = json.dumps({m["id"]: {"do": "not_decided"} for m in some})
        usage = {"tokens": 10, "input_tokens": 5}
        return {"status": "replied", "reply": reply, **usage}

    monkeypatch.setattr(ncc_run.wsp2_run, "call", call)
    monkeypatch.setattr(ncc_run.time, "sleep", lambda s: None)
    shop = ncc_run.Business(tmp_path, "tools")
    shop.write()
    shop.ready()
    assert shop.right["m01"] is None and shop.right["m04"] == {"do": "lend", "args": {"thing": "T-1", "days": 2}}
    # Neither programmers nor compiler see a message, and the reader does not see what the author meant.
    for m in b["messages"]:
        for p in asked:
            if p.startswith("Write a program"):
                assert m["text"] + "\n" not in p
    assert all('"intended"' not in p and '"fields"' not in p for p in asked if p.startswith("People have"))

    def ask(prompt, system=None):
        return json.dumps(b["messages"][0]["fields"]) if "Fields:" in prompt else prompt

    for arm in ncc_run.ARMS:
        shop.compile(arm, ask)
    shop.direct()
    shop.play(ask)
    shop.free(lambda message, head: 'I think {"do": "not_allowed"}')
    before = len(asked)
    shop.compile("compiled", ask)
    assert len(asked) == before  # nothing is asked twice

    result = subprocess.run([sys.executable, PILOT / "ncc_score.py", tmp_path], capture_output=True, text=True)
    report = json.loads(result.stdout)
    arms = report["arms"]
    assert report["clear"]["tools"]["count"] == 39 and report["clear"]["tools"]["programs_agree"] == 40
    assert arms["compiled"]["right"] == 39 and arms["compiled"]["valid_share"] == 1.0
    assert arms["compiled-without-model"]["right"] == arms["direct"]["right"] == 13
    assert arms["compiled"]["acts_on_undecided"] == 0 and arms["free"]["asked"] == 9
    assert report["tokens"]["author"]["calls"] == 2 and report["tokens"]["all"]["output"] == 10 * before
    assert not report["passed"]["P1"]  # one business is not four


def test_no_call_starts_that_might_break_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ncc_run, "MOST_TOKENS", 200_000)
    monkeypatch.setattr(ncc_run.time, "sleep", lambda s: None)
    status = ["cut"]

    def call(prompt, limit):
        assert ncc_run.BUDGET.running == limit == 64_000
        return {"status": status[0], "reply": "", "tokens": limit if status[0] == "cut" else 7, "input_tokens": 1}

    monkeypatch.setattr(ncc_run.wsp2_run, "call", call)
    shop = ncc_run.Business(tmp_path, "tools")
    shop.business, shop.right = business(), {m["id"]: None for m in say.both(business())}
    shop.compile("compiled", None)  # a cut reply is not asked for again
    assert [p.name for p in (tmp_path / "tools/calls").iterdir()] == ["compiled-0.json"]
    assert (tmp_path / "tools/compiled.py").read_text() == "" and ncc_run.spent(tmp_path) == 64_000
    status[0] = "failed"  # charged in full, so only two more fit
    with pytest.raises(SystemExit):
        shop.ask("compiled-1", "x")
    assert ncc_run.spent(tmp_path) == 192_000 and ncc_run.BUDGET.running == 0
    with pytest.raises(SystemExit):
        shop.ask("direct-m01", "x")


def test_what_follows_is_the_registered_rule():
    good = {"P1": True, "P2": True, "P3": True, "P4": True}
    assert "as good" in ncc_score.follows(good, 0.80, 0.84)
    assert ncc_score.follows(good, 0.60, 0.84) == "the study is registered separately"
    assert "missed: P3" in ncc_score.follows(good | {"P3": False}, 0.60, 0.84)
    assert ncc_score.follows(good, None, 0.84) == "incomplete"
