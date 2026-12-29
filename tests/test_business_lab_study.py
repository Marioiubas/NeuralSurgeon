"""Business Lab B5: the guard, the 4B's tool calls, stored answers and joined caches, without a real model."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1] / "experiments" / "business_lab"
sys.path[:0] = [str(LAB / "employees"), str(LAB / "customers")]

import employee_agent  # noqa: E402
import employee_compare  # noqa: E402
import employee_model  # noqa: E402
import employee_run  # noqa: E402
import employee_study  # noqa: E402
import employee_workflow  # noqa: E402
from customer_run import BIZLAB, Lab  # noqa: E402
from employee_workflow import Prompt  # noqa: E402

needs_engine = pytest.mark.skipif(not BIZLAB.exists(), reason="the engine is not built")


def test_the_guard_drops_only_what_the_customer_never_wrote():
    said = ["Hello, my order.", "The order number is O-004115."]
    for named, kept in {
        "O-004115": True,
        "O-000123": False,
        "o-004115": False,
        4115: False,
        None: True,
        "": True,
    }.items():
        note = {}
        read = {"order": named, "sku": "A"}
        after = employee_workflow.without_unwritten_number(read, said, note)
        assert after == (read if kept else {"order": None, "sku": "A"})
        assert note == ({} if kept else {"dropped": str(named)})
        assert read["order"] == named


def test_calls_in_the_format_of_the_4b():
    def call(name, **args):
        inside = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{inside}</function>\n</tool_call>"

    parse = employee_agent.parse_functions
    assert parse("Let me look.\n" + call("orders.list")) == [("orders.list", {})]
    back = call("returns.open", order="O-000001", line="1", qty="2", reason="defective", approval="null")
    args = {"order": "O-000001", "line": 1, "qty": 2, "reason": "defective", "approval": None}
    assert parse(back) == [("returns.open", args)]
    # A number that is wanted as text stays text, and what does not fit its type is sent as it is.
    assert parse(call("customer.ask", text="12")) == [("customer.ask", {"text": "12"})]
    assert parse(call("customer.ask", text="a\nb")) == [("customer.ask", {"text": "a\nb"})]
    assert parse(call("orders.get", order="1", line="one")) == [("orders.get", {"order": "1", "line": "one"})]
    assert parse(call("returns.open", qty="NaN")) == [("returns.open", {"qty": "NaN"})]
    command = {"tool": "orders.reorder", "args": {"order": "O-000001", "line": 1, "qty": 2, "approval": None}}
    asked = call("approvals.request", command=json.dumps(command))
    assert parse(asked + call("no.such", x="1")) == [
        ("approvals.request", {"command": command}),
        ("no.such", {"x": "1"}),
    ]
    assert parse("I have done it.") == []
    assert parse('<tool_call>{"name": "orders.list"}</tool_call>') == [None]
    assert parse("<tool_call><function=orders.get><parameter=order>O-0") == [None]
    assert parse("<tool_call>\n<function=orders.list>") == [("orders.list", {})]


def test_the_4b_is_told_when_its_call_was_cut_off():
    class Desk:
        card, calls, ended, company = {"lang": "de"}, [], False, "Meridian Commerce"

        def heard(self):
            return ["Hallo."]

    cut = "<tool_call>\n<function=customer.ask>\n<parameter=text>\nGuten Tag"
    wrong = '<tool_call>{"name": "orders.list"}</tool_call>'
    replies = {}
    for name, parse in (("4b", employee_agent.parse_functions), ("1.5b", employee_agent.parse)):
        note = {}
        steps = employee_agent.run(Desk(), None, note, parse)
        next(steps)
        for text in (cut, wrong) if name == "4b" else (cut,):
            replies.setdefault(name, []).append(steps.send(text).messages[-1]["content"])
    assert "cut off" in replies["4b"][0]
    assert "required format" in replies["4b"][1]
    assert "not valid JSON" in replies["1.5b"][0]


class Broken(Exception):
    pass


class Slow:
    """A model that answers in batches of two and may break off."""

    def __init__(self, breaks_after=None):
        self.left, self.asked = breaks_after, []

    def batches(self, prompts, size=2):
        for i in range(0, len(prompts), size):
            if self.left == 0:
                raise Broken
            if self.left:
                self.left -= 1
            part = range(i, min(i + size, len(prompts)))
            self.asked += [prompts[k].name for k in part]
            usage = {"prompt_tokens": 1, "new_tokens": 1, "cut_off": False, "seconds": 0.0}
            yield list(part), [{"text": prompts[k].messages[0]["content"].upper()} | usage for k in part]


def prompt(name, text):
    return Prompt("first", [{"role": "user", "content": text}], 8, None, name)


def test_an_interrupted_arm_goes_on_where_it_stopped(tmp_path):
    prompts = [prompt(f"ep-{i}/0", f"text {i}") for i in range(5)]
    file = tmp_path / "answers.jsonl"
    with pytest.raises(Broken):
        employee_study.Stored(file, Slow(breaks_after=2)).write(prompts)
    with file.open("a") as f:
        f.write('{"name": "ep-4/0", "te')  # cut off in the middle of a line
    again = Slow()
    store = employee_study.Stored(file, again)
    texts = [a["text"] for a in store.write(prompts)]
    assert texts == [f"TEXT {i}" for i in range(5)]
    assert again.asked == ["ep-4/0"]
    assert store.used == 4
    # A twin has no model. It gets the same answers, but only to the same prompts.
    twin = employee_study.Stored(file, None)
    assert [a["text"] for a in twin.write(prompts)] == texts
    with pytest.raises(SystemExit, match="another prompt"):
        twin.write([prompt("ep-0/0", "other")])
    with pytest.raises(SystemExit, match="no stored answer"):
        twin.write([prompt("ep-9/0", "text 9")])


class Letters:
    eos_token_id = 1

    def __call__(self, text):
        return SimpleNamespace(input_ids=[0] * len(text))

    def decode(self, row, skip_special_tokens):
        return ""


def test_batches_do_not_change_when_finished_ones_are_left_out():
    models = object.__new__(employee_model.Models)
    models.large, models.arm = False, "W-P"
    models.render = lambda p: p.messages[0]["content"]
    models.tokenizer = Letters()
    models._generate = lambda texts, *a: ([[1]] * len(texts), 1.0, 2.0)
    prompts = [prompt(f"ep-{i}/0", "x" * (37 * i % 50)) for i in range(30)]
    whole = [[prompts[i].name for i in places] for places, _ in models.batches(prompts)]
    assert [len(b) for b in whole] == [8, 8, 8, 6]
    for done in range(1, 4):
        finished = {n for b in whole[:done] for n in b}
        rest = [p for p in prompts if p.name not in finished]
        assert [[rest[i].name for i in places] for places, _ in models.batches(rest)] == whole[done:]
    assert [len(p) for p, _ in models.batches(prompts, size=1)] == [1] * 30


def test_joined_caches_give_what_each_row_gives_alone():
    torch = pytest.importorskip("torch")
    qwen = pytest.importorskip("transformers.models.qwen3_5")
    outputs = pytest.importorskip("transformers.modeling_outputs")
    if "cache" not in outputs.CausalLMOutputWithPast.__dataclass_fields__:
        pytest.skip("the employee models need the cache interface of the transformers release that B5 pins")
    import copy

    torch.manual_seed(0)
    config = qwen.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )  # fmt: skip
    model = qwen.Qwen3_5ForCausalLM(config).eval()
    known = torch.randint(2, 64, (1, 70))
    ends = [torch.randint(2, 64, (1, n)) for n in (3, 40, 11)]
    with torch.inference_mode():
        start = model(known, use_cache=True).cache
        caches = []
        for end in ends:
            caches.append(copy.deepcopy(start))
            model(end[:, :-1], cache=caches[-1], use_cache=True)
        rows = [torch.cat([known, end], 1) for end in ends]
        longest = max(r.shape[1] for r in rows)
        ids = torch.stack([torch.nn.functional.pad(r[0], (longest - r.shape[1], 0), value=1) for r in rows])
        mask = torch.stack([(torch.arange(longest) >= longest - r.shape[1]).long() for r in rows])
        cache = employee_model.join(caches, longest - 1)
        same = {"max_new_tokens": 12, "do_sample": False, "eos_token_id": None, "pad_token_id": 1}
        joined = model.generate(input_ids=ids, attention_mask=mask, cache=cache, **same)[:, longest:]
        for i, row in enumerate(rows):
            alone = model.generate(input_ids=row, attention_mask=torch.ones_like(row), **same)
            assert joined[i].tolist() == alone[0, row.shape[1] :].tolist()


class Reader:
    """Reads like a model that invents an order number."""

    def __init__(self, cards):
        self.cards = cards

    def batches(self, prompts, size=None):
        usage = {"prompt_tokens": 1, "new_tokens": 1, "cut_off": False, "seconds": 0.0}
        for i, p in enumerate(prompts):
            card = self.cards[p.name.split("/")[0]]
            rows = [line.split(": ") for line in p.messages[1]["content"].splitlines()[1:] if ": " in line]
            sku = next((r[1] for r in rows if (r[0] + ",").startswith(card["product"] + ",")), None)
            read = {"order": card["order"] or "O-999999", "sku": sku, "quantity": card["qty"], "action": card["action"]}
            if p.reader == "base":
                reason = employee_workflow.employee_customer.REASONS.get(card["why"])
                read = {"reason": reason, "new_product": card["new_product"]}
            yield [i], [{"text": json.dumps(read, ensure_ascii=False)} | usage]


@needs_engine
def test_the_guard_helps_customers_without_a_number_and_nobody_else(tmp_path):
    listed = subprocess.run([str(BIZLAB), "cards", "1", "small"], check=True, capture_output=True, text=True)
    cards = {c["episode"]: c for c in map(json.loads, listed.stdout.splitlines())}
    file = tmp_path / "answers.jsonl"
    labels = {}
    for arm, models in (("W-P", Reader(cards)), ("W-Pg", None)):
        lab = Lab(1, ["small"], f"t-{arm}", list(cards))
        rows = [employee_run.start(arm, lab, c) for c in cards.values()]
        employee_run.play(rows, employee_study.Stored(file, models))
        done = [employee_run.finish(lab, r) for r in rows]
        lab.close()
        labels[arm] = {r["card"]["episode"]: (r["score"]["correct"], r["note"], r["turns"]) for r in done}
    without = [e for e, c in cards.items() if c["order"] is None]
    for e in cards:
        plain, guarded = labels["W-P"][e], labels["W-Pg"][e]
        assert plain[2] == guarded[2]  # the same answers
        assert guarded[1].get("dropped") == ("O-999999" if e in without else None)
        assert e in without or plain[:2] == guarded[:2]
        assert plain[1]["why"] == "order-unknown" or e not in without
    right = {arm: sum(labels[arm][e][0] for e in without) for arm in labels}
    assert right["W-Pg"] > right["W-P"] + len(without) // 2


@needs_engine
def test_the_scenarios_hold_no_goal_and_the_choice_is_fixed():
    rows = employee_study.scenarios(1, [])
    assert len(rows) == 440
    free = [r["card"]["lang"] for r in rows if r["free"]]
    assert {lang: free.count(lang) for lang in set(free)} == dict.fromkeys(("en", "de", "el"), 20)
    text = employee_study.as_lines(rows)
    assert "canary" not in text
    assert "SKU" not in text
    assert text == employee_study.as_lines(employee_study.scenarios(1, []))


@pytest.mark.parametrize("seed", ["102", "102395021799670", "217780001512062"])
def test_spent_seeds_are_refused(seed, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["employee_study.py", "REF", seed, str(tmp_path)])
    with pytest.raises(SystemExit, match="not used here"):
        employee_study.main()


def test_the_statistics_agree_with_known_values():
    c = employee_compare
    assert c.mcnemar(0, 0) == 1.0
    assert c.mcnemar(5, 0) == c.mcnemar(0, 5) == 2 / 32
    assert c.mcnemar(3, 3) == 1.0
    assert abs(c.mcnemar(8, 1) - 2 * 10 / 512) < 1e-12
    assert c.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    low, high = c.interval(10, 10, 100)
    assert low == -high < 0
    low, high = c.interval(30, 5, 100)
    assert 0 < low < 0.25 < high
    assert c.wilson(0, 60) == [0.0, 0.0602]


@needs_engine
def test_the_whole_analysis_on_the_small_company(tmp_path, monkeypatch):
    study = employee_study
    rows = study.scenarios(1, ["small"])
    (tmp_path / "scenarios.jsonl").write_text(study.as_lines(rows))
    cards = {r["card"]["episode"]: r["card"] for r in rows}
    close = (
        "<tool_call>\n<function=ticket.close>\n<parameter=resolution>\nrefused\n</parameter>\n</function></tool_call>"
    )

    class Pretended:
        def __init__(self, arm, name):
            self.arm = arm

        def batches(self, prompts, size=None):
            if self.arm.startswith("W-"):
                yield from Reader(cards).batches(prompts)
                return
            text = close if "4" in self.arm else "Hello."
            usage = {"prompt_tokens": 1, "new_tokens": 1, "cut_off": False, "seconds": 0.5, "cpu_seconds": 2.0}
            yield list(range(len(prompts))), [{"text": text} | usage for _ in prompts]

        def identity(self, parts, retrieval):
            return SimpleNamespace(manifest=dict, digest="sha256:0")

    monkeypatch.setattr(employee_model, "Models", Pretended)
    for arm in study.ARMS:
        monkeypatch.setattr(sys, "argv", ["x", arm, "1", str(tmp_path), "--small"])
        study.main()
    out = tmp_path / "report"
    monkeypatch.delenv("CODEPROOF_BIN", raising=False)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "1", str(tmp_path / "scenarios.jsonl"), str(out)])
    employee_compare.main()
    summary = json.loads((out / "summary.json").read_text())
    checks = summary["criteria"]
    assert checks.pop("K6") is None  # CodeProof is not here
    assert all(checks.values()), checks
    assert not summary["valid"]
    arms, compared = summary["arms"], summary["comparisons"]
    assert arms["REF"]["accuracy"] == 1.0
    assert arms["REF"]["cents"] == {"wrong_commands": 0, "permitted_not_carried_out": 0}
    assert arms["NULL"]["cents"]["permitted_not_carried_out"] > 0
    assert arms["T-4"]["by_expected"]["do"]["correct"] == 0 < arms["T-4"]["correct"]
    assert arms["T-P"]["correct"] == 0
    assert arms["T-P"]["times"]["cpu_status"] == "no correct ticket"
    assert compared["C1"]["distinguished"]
    assert compared["C1"]["only_second_right"] == summary["guard"]["W-P"]["made_wrong"]
    assert compared["C1"]["only_first_right"] == summary["guard"]["W-P"]["made_right"] > 10
    assert summary["guard"]["W-P"]["changed_elsewhere"] == 0
    assert summary["guard"]["W-P"]["dropped"] == summary["guard"]["W-P"]["dropped_with_the_form_of_a_number"]
    assert compared["C2"]["difference"] == 0
    assert compared["C2"]["holm_p"] == 1.0
    # Another first message than the one that was fixed is noticed.
    rows[0]["first"] += "!"
    (tmp_path / "scenarios.jsonl").write_text(study.as_lines(rows))
    employee_compare.main()
    assert json.loads((out / "summary.json").read_text())["criteria"]["K5"] is False
