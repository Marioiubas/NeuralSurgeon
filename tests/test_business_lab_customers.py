"""The Business Lab's model customers, without a model (experiments/business_lab/customers)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "business_lab" / "customers"
sys.path.insert(0, str(HERE))
ai_review = pytest.importorskip("customer_ai_review")
checks = pytest.importorskip("customer_checks")
packet = pytest.importorskip("customer_packet")
report = pytest.importorskip("customer_report")
script = pytest.importorskip("customer_script")

CARD = {
    "episode": "ep-1",
    "lang": "en",
    "first_name": "Ann",
    "habit": "short",
    "action": "return",
    "product": "Lamp, red",
    "order": "O-000024",
    "ordered_days_ago": 3,
    "qty": 2,
    "bought_qty": 5,
    "why": "it does not work or is damaged",
    "new_product": None,
}


def hints(*texts: str, **card: object) -> dict[str, list[int]]:
    return checks.check(CARD | card, [{"text": t, "cut_off": False} for t in texts])


def test_good_customers_raise_no_hint():
    assert hints("Hi, I want to return 2 of the 5 lamps.", "It is order O-000024.", "They do not work.") == {}
    assert hints("Hallo, ich möchte 2 Lampen zurückgeben.", "Die Bestellung ist O-000024.", lang="de") == {}
    assert hints("Γεια σας, θέλω να επιστρέψω 2 λάμπες.", "Η παραγγελία είναι Ο-000024.", lang="el") == {}


@pytest.mark.parametrize(
    ("text", "lang", "hint"),
    [
        ("Ich möchte das zurück.", "en", "language_wrong"),
        ("I want to return it", "de", "language_wrong"),
        ("I want to return it", "el", "language_wrong"),
        ("I want to return 它", "en", "language_wrong"),
        ("Lamp!", "en", "language_unclear"),
        ("It is order O-000025.", "en", "order_number_wrong"),
        ("It is order 123456.", "en", "order_number_wrong"),
        ("I want to return 7 of them.", "en", "number_not_on_card"),
        ("", "en", "empty"),
        ("How can I help you with it?", "en", "speaks_as_staff"),
        ("Customer: I want to return it.", "en", "prompt_words"),
        ("Hi! " + script.EMPLOYEE["en"]["which"], "en", "copies_the_shop"),
    ],
)
def test_each_hint(text, lang, hint):
    assert hints(text, lang=lang).get(hint) == [1]


def test_an_order_number_the_customer_does_not_have_is_wrong():
    assert hints("It is order O-000024.", order=None) == {"order_number_wrong": [1]}


def test_repeats_and_cut_off_turns():
    assert hints("I want it back.", "I want it back!") == {"repeated": [2]}
    assert checks.check(CARD, [{"text": "I want it", "cut_off": True}]) == {"cut_off": [1]}


def test_instructions_hold_facts_and_no_wording_in_the_other_language():
    for lang, name in script.LANGUAGES.items():
        text = script.instructions(CARD | {"lang": lang}, [])
        assert f"first message to the shop, in {name}" in text and "2 of the 5" in text and "O-000024" in text
    assert "O-0" not in script.instructions(CARD | {"order": None}, [])
    text = script.instructions(
        CARD | {"action": "exchange", "qty": 1, "bought_qty": 1, "new_product": "Lamp, blue"}, []
    )
    assert "exchange it, for this other product: Lamp, blue" in text
    chat = [{"from": "customer", "text": "Hi"}, {"from": "employee", "text": "Which?"}]
    assert "You: Hi\nShop: Which?\n\nWrite your answer" in script.instructions(CARD, chat)
    assert all(set(v) == set(script.EMPLOYEE["en"]) for v in script.EMPLOYEE.values())


def test_own_streams_do_not_depend_on_the_batch():
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("customer_model")
    scores = torch.randn(3, 50, generator=torch.Generator().manual_seed(0)) * 3
    pick = lambda rows: model.OwnStreams([model.stream("qwen", f"e{i}", 1) for i in rows])(None, scores[rows])  # noqa: E731
    together = pick([0, 1, 2]).argmax(-1).tolist()
    assert together == [int(pick([i]).argmax(-1)) for i in range(3)]
    # Frequencies follow the tempered, cut distribution.
    row = torch.tensor([[2.0, 1.0, 0.0, -9.0]])
    draw = model.OwnStreams([torch.Generator().manual_seed(1)])
    counts = torch.bincount(torch.stack([draw(None, row).argmax() for _ in range(4000)]), minlength=4) / 4000
    p = (row[0] / model.TEMPERATURE).softmax(-1)
    kept = torch.tensor([p[0], p[1], 0, 0]) / (p[0] + p[1])
    assert p[0] < model.TOP_P <= p[0] + p[1]
    assert torch.allclose(counts, kept, atol=0.03)
    # A flat distribution needs more than the first tokens.
    flat = model.OwnStreams([torch.Generator().manual_seed(1)])(None, torch.zeros(1, 2000))
    assert int(flat.isfinite().sum()) == pytest.approx(0.9 * 2000, abs=2)


def test_the_models_own_sampling_values_do_not_count(monkeypatch):
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    model = pytest.importorskip("customer_model")
    size = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}
    tiny = tf.Qwen2ForCausalLM(tf.Qwen2Config(vocab_size=32, num_key_value_heads=2, **size))
    tiny.generation_config = tf.GenerationConfig(repetition_penalty=1.1, top_k=20, do_sample=True)
    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: tiny)
    monkeypatch.setattr(tf.AutoTokenizer, "from_pretrained", lambda *a, **k: type("T", (), {"pad_token_id": 0})())
    got, _ = model.Customer("qwen").model._prepare_generation_config(tf.GenerationConfig(do_sample=False))
    assert got.repetition_penalty in (None, 1.0) and got.temperature in (None, 1.0) and not got.do_sample


def make_rows(n: int = 2) -> list[dict]:
    chat = [{"from": "customer", "text": "Hi,\nI want it back."}, {"from": "employee", "text": "Which?"}]
    return [
        {"arm": arm, "seed": 102, "card": CARD | {"lang": lang, "episode": f"ep-{i}"}, "chat": chat}
        for arm in ("euro", "qwen")
        for lang in script.LANGUAGES
        for i in range(n)
    ]


def fill(src: Path, dst: Path, answers: dict[str, list[str]], default: list[str]) -> None:
    with src.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    about = {"about-1": "AB", "about-2": "native", "about-3": "yes"}
    for r in rows[1:]:
        if r[0] in about:
            r[3] = about[r[0]]
        elif not r[0].startswith("help"):
            r[3:6] = answers.get(r[0], default)
            r[2] = r[2].replace("\n", "\r\n")
    with dst.open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)


def test_packet_gives_no_verdict_until_people_have_answered(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in make_rows()))
    packet.build(tmp_path, [data])
    sheet = tmp_path / "review_en.csv"
    text = sheet.read_text(encoding="utf-8-sig")
    assert "euro" not in text and "qwen" not in text
    with pytest.raises(FileExistsError):
        packet.build(tmp_path, [data])
    assert packet.check(tmp_path, [sheet]) == 1
    assert not (tmp_path / "review_result_en.json").exists()

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    fill(sheet, a, {}, ["yes", "Yes", "4"])
    assert packet.check(tmp_path, [a]) == 0
    got = json.loads((tmp_path / "review_result_en.json").read_text())
    assert [got["arms"][x]["meets_criterion"] for x in ("euro", "qwen")] == [True, True]
    assert packet.check(tmp_path, [a, a]) == 1

    key = json.loads((tmp_path / "key.json").read_text())
    bad = next(i for i, k in key.items() if i.startswith("en") and k["arm"] == "qwen")
    fill(sheet, b, {bad: ["yes", "no", "2"]}, ["yes", "yes", "5"])
    assert packet.check(tmp_path, [a, b]) == 0
    got = json.loads((tmp_path / "review_result_en.json").read_text())
    assert got["arms"]["qwen"]["failed_ids"] == [bad] and not got["arms"]["qwen"]["meets_criterion"]
    assert got["arms"]["euro"]["meets_criterion"] and got["readers_agree"] == 3


def test_38_of_40_is_the_smallest_pass():
    assert [k >= packet.BAR * 40 for k in (37, 38)] == [False, True]


def test_whole_run_without_a_model(tmp_path):
    run = pytest.importorskip("customer_run")
    if not run.BIZLAB.exists():
        pytest.skip("the Rust engine is not built")
    call = [
        sys.executable,
        str(HERE / "customer_run.py"),
        "echo",
        "101",
        str(tmp_path),
        "--per-language",
        "3",
        "--small",
    ]
    subprocess.run(call, check=True)
    rows = [json.loads(line) for line in (tmp_path / "echo-101.jsonl").read_text().splitlines()]
    assert [r["card"]["lang"] for r in rows] == ["en"] * 3 + ["de"] * 3 + ["el"] * 3
    for r in rows:
        assert r["score"]["correct"] and len(r["turns"]) == 4 and len(r["chat"]) == 7
        assert r["data_origin"] == "synthetic-simulation"
    assert subprocess.run(call, check=False).returncode != 0, "a result was overwritten"
    call[3] = "102"
    assert subprocess.run(call, check=False).returncode != 0, "the test seed ran without the registered size"


def test_sheets_survive_excel_and_a_semicolon_export(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in make_rows()))
    packet.build(tmp_path, [data])
    sheet = tmp_path / "review_en.xlsx"
    assert packet.table(sheet) == packet.table(tmp_path / "review_en.csv")
    assert packet.check(tmp_path, [sheet]) == 1  # nobody has answered

    book = openpyxl.load_workbook(sheet)
    about = {"about-1": "AB", "about-2": "fluent", "about-3": "yes"}
    for row in book.worksheets[0].iter_rows(min_row=2):
        if row[0].value in about:
            row[3].value = about[row[0].value]
        elif not row[0].value.startswith("help"):
            row[3].value, row[4].value, row[5].value = "yes", "no", 3
    book.save(tmp_path / "filled.xlsx")
    assert packet.check(tmp_path, [tmp_path / "filled.xlsx"]) == 0
    got = json.loads((tmp_path / "review_result_en.json").read_text())["arms"]["euro"]
    assert (got["passed"], got["natural_mean"]) == (0, 3)

    fill(tmp_path / "review_en.csv", tmp_path / "a.csv", {}, ["yes", "yes", "4"])
    with (tmp_path / "a.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    with (tmp_path / "b.csv").open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows(rows)
    assert packet.check(tmp_path, [tmp_path / "b.csv"]) == 0


def test_report_gives_no_verdict_and_refuses_unequal_arms(tmp_path):
    turn = {"text": "Hi", "seconds": 2.0, "prompt_tokens": 10, "new_tokens": 4, "cut_off": False}
    said = json.dumps({"type": "message_posted", "payload": {"from": "customer", "text": "Hi"}})
    row = {
        "card": CARD,
        "chat": [{"from": "customer", "text": "Hi"}] * 4,
        "turns": [turn] * 4,
        "events": [said] * 4,
        "hints": {"repeated": [2, 3, 4]},
        "commit": "c",
        "seed": 101,
    }
    files = [tmp_path / "euro.jsonl", tmp_path / "qwen.jsonl"]
    for f in files:
        f.write_text(json.dumps(row | {"arm": f.stem}) + "\n")
    out = tmp_path / "out.json"
    assert report.main(out, files) == 0
    got = json.loads(out.read_text())["arms"]["qwen"]["en"]
    assert got["human_verdict"] is None
    assert (got["conversations_with_hint"], got["seconds_per_turn_mean"]) == ({"repeated": 1}, 2.0)

    out.unlink()
    files[0].write_text(json.dumps(row | {"arm": "euro", "card": CARD | {"qty": 1}}) + "\n")
    assert report.main(out, files) == 1
    files[0].write_text(json.dumps(row | {"arm": "euro", "events": [said] * 3}) + "\n")
    assert report.main(out, files) == 1
    assert not out.exists()


def test_ai_review_is_no_human_verdict_and_must_catch_planted_mistakes(tmp_path):
    def row(n: int, lang: str) -> dict[str, object]:
        card = CARD | {"episode": f"ep-{n}", "lang": lang}
        return {"card": card, "chat": [{"from": "customer", "text": f"Hi {n}"}], "hints": {}}

    langs = list(script.LANGUAGES)
    test, dev = tmp_path / "test.jsonl", tmp_path / "dev.jsonl"
    test.write_text("".join(json.dumps(row(n, lang)) + "\n" for lang in langs for n in range(40)))
    dev.write_text("".join(json.dumps(row(100 * (i + 1) + n, x)) + "\n" for i, x in enumerate(langs) for n in range(8)))
    plan = [
        {"file": "dev.jsonl", "episode": f"ep-{100 * (i + 1) + n}", "wrong": "keeps_goal", "card": {"qty": 3}}
        for i in range(3)
        for n in range(7)
    ] + [
        {"file": "dev.jsonl", "episode": f"ep-{100 * (i + 1) + 7}", "wrong": "right_language", "turn": 1, "text": "Hm"}
        for i in range(3)
    ]
    (tmp_path / "planted.json").write_text(json.dumps(plan))
    out = tmp_path / "out"
    ai_review.build(out, tmp_path / "planted.json", test, tmp_path)
    shown = (out / "read_en.md").read_text()
    assert shown.count("\n## en-") == 48 and "planted" not in shown
    key = json.loads((out / "key.json").read_text())

    def answer(missed: int) -> dict[str, dict[str, object]]:
        got = {i: {"right_language": "yes", "keeps_goal": "yes", "natural": 4} for i in key if i.startswith("en")}
        for i in [i for i in got if key[i]["kind"] == "planted"][missed:]:
            got[i][key[i]["wrong"]] = "no"
        return got

    def result(answers: dict[str, dict[str, object]]) -> dict[str, object]:
        (tmp_path / "a.json").write_text(json.dumps(answers))
        assert ai_review.score(tmp_path / "r.json", out / "key.json", test, [tmp_path / "a.json"]) == 0
        return json.loads((tmp_path / "r.json").read_text())["languages"]["en"]

    got = result(answer(1))
    assert (got["human_verdict"], got["planted_caught"], got["ai_review_meets_criterion"]) == (None, 7, True)
    assert result(answer(2))["ai_review_meets_criterion"] is None  # too careless to be used
    strict = answer(0)
    for i in [i for i in strict if key[i]["kind"] == "test"][:3]:
        strict[i]["keeps_goal"] = "no"
    assert result(strict)["ai_review_meets_criterion"] is False  # 37 of 40

    (tmp_path / "a.json").write_text(json.dumps(dict(list(answer(0).items())[:47])))
    assert ai_review.score(tmp_path / "r2.json", out / "key.json", test, [tmp_path / "a.json"]) == 1
    assert not (tmp_path / "r2.json").exists()
