"""WSP-4: new neurons, exact way back, replay, prompts and score, on a tiny random model. Nothing is downloaded."""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path[:0] = [str(Path(__file__).parents[1] / "experiments/weight_space/studies/wsp4")]
import wsp4_after as after  # noqa: E402
import wsp4_circuit as circuit  # noqa: E402
import wsp4_model as wm  # noqa: E402
import wsp4_practice as practice  # noqa: E402
import wsp4_recheck as recheck  # noqa: E402
import wsp4_run as run  # noqa: E402
import wsp4_score as score  # noqa: E402

Row = dict[str, Any]
SETTING = {"strength": 200.0, "threshold": 0.2, "text": 1.0, "others": 1.0}


class Letters:
    """A tokenizer with one piece for each letter."""

    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
        return SimpleNamespace(input_ids=[ord(c) % 128 for c in text])

    def decode(self, pieces: Any) -> str:
        return "".join(chr(int(i)) for i in pieces)


@pytest.fixture(scope="module")
def model() -> Any:
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True,
    )  # fmt: skip
    return transformers.Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


@pytest.fixture(scope="module")
def data() -> Row:
    d = practice.practice()
    return d | {
        "others": d["others"][:2],
        "counterexamples": d["counterexamples"][:3],
        "statements": d["statements"][:5],
    }


@pytest.fixture()
def made(model: Any, data: Row) -> Any:
    text = wm.text_inputs(model, [i % 128 for i in range(512)], width=64)
    c = circuit.Circuit(model, Letters(), data, text)
    yield c
    c.undo()


def test_practice_data(data: Row) -> None:
    assert [len(data["facts"]), len(data["kinds"])] == [50, 5]
    for k in data["kinds"].values():
        assert len(k["construct"]) == len(k["test"]) == 4
        assert len({k["main"], *k["construct"], *k["test"]}) == 9


def test_statements_for_construction_are_not_among_the_tested() -> None:
    assert len(circuit.GENERAL) == len(set(circuit.GENERAL)) == 40
    assert not set(circuit.GENERAL) & set(practice.practice()["statements"])


def test_a_tested_statement_is_left_out_of_the_construction(model: Any, data: Row) -> None:
    text = wm.text_inputs(model, [i % 128 for i in range(256)], width=64)
    d = data | {"statements": [circuit.GENERAL[3], "Something else is"]}
    assert circuit.Circuit(model, Letters(), d, text).general == [g for g in circuit.GENERAL if g != circuit.GENERAL[3]]


def test_test_wordings_never_reach_the_construction(data: Row) -> None:
    for k in data["kinds"].values():
        built = circuit.wordings(k, "Name Name")
        assert len(built) == 11
        assert not {w.format(s="Name Name") for w in k["test"]} & set(built)


def test_only_the_listed_neurons_change_and_undo_is_exact(model: Any, data: Row, made: Any) -> None:
    before = wm.digest(model)
    facts = data["facts"][:2]
    units = made.neurons(facts, SETTING, made.look(facts))
    made.write(units)
    assert len(units) == sum(len(f["pieces"]) for f in facts)
    assert made.changed() == sorted(u.index for u in units)
    assert wm.digest(model) != before
    made.undo()
    assert wm.digest(model) == before and made.changed() == []


def test_writing_twice_replaces(model: Any, data: Row, made: Any) -> None:
    seen = made.look(data["facts"][:2])
    one, two = (made.neurons([f], SETTING, seen) for f in data["facts"][:2])
    made.write(two)
    alone = wm.digest(model)
    made.write(one)
    made.write(two)
    assert wm.digest(model) == alone


def test_triggers_tell_the_places_apart(data: Row, made: Any) -> None:
    f = data["facts"][0]
    seen = made.look([f])
    x = seen[f["id"]][0]
    for q, z in enumerate(made.triggers([f], seen)):
        at = x @ z
        rest = [p for p in range(x.shape[1]) if p != q]
        assert at[:, q].mean() > at[:, rest].mean() + 0.5


def test_controls(data: Row, made: Any) -> None:
    facts = data["facts"][:3]
    seen = made.look(facts)
    real, swap, rand = (made.neurons(facts, SETTING, seen, how) for how in ("real", "swap", "random"))
    assert [u.index for u in real] == [u.index for u in swap] == [u.index for u in rand]
    assert all(torch.equal(a.gate, b.gate) for a, b in zip(real, swap))
    assert any(not torch.equal(a.down, b.down) for a, b in zip(real, swap))
    assert all(torch.equal(a.down, b.down) for a, b in zip(real, rand))
    assert all(not torch.equal(a.gate, b.gate) for a, b in zip(real, rand))


def test_replay_equals_the_whole_model(model: Any, data: Row, made: Any) -> None:
    tok, facts = Letters(), data["facts"][:3]
    items = run.fact_items(tok, data, facts)
    replay = wm.Replay(model, tok, items)
    base = replay.first_choices()
    assert base == wm.first_choices(model, tok, items)
    made.write(made.neurons(facts, SETTING, made.look(facts)))
    after = replay.first_choices()
    whole = [Letters()(x.prompt).input_ids + x.pieces for x in items]
    loss = [float(-model(torch.tensor([w])).logits[0].log_softmax(-1)[len(w) - 1 - n - 0 : -1].gather(
        1, torch.tensor(w[-n:])[:, None]).sum()) for w, n in zip(whole, (len(x.pieces) for x in items))]  # fmt: skip
    assert replay.surprise() == pytest.approx(
        float(torch.tensor(sum(loss) / sum(len(x.pieces) for x in items)).exp()), rel=1e-3
    )
    assert after == wm.first_choices(model, tok, items) and after != base


def test_filling_up_changes_nothing(model: Any) -> None:
    items = [wm.Item(str(n), "a" * n, [98, 99]) for n in (3, 9, 30)]
    alone = {k: v for x in items for k, v in wm.first_choices(model, Letters(), [x]).items()}
    assert wm.first_choices(model, Letters(), items) == alone


def test_continued_is_greedy_writing(model: Any) -> None:
    (x,) = wm.continued(model, Letters(), {"k": "hello"}, 5)
    assert wm.first_choices(model, Letters(), [x])["k"] == x.pieces
    assert run.really_said(model, Letters(), [x])["k"] == Letters().decode(x.pieces)


def test_best_matching() -> None:
    known = ["Red Mill sells tea.", "Blue Mill sells salt.", "Green Farm sells milk."]
    assert run.best_matching(known, "What does Green Farm sell?", 1) == [known[2]]
    assert run.best_matching(known, "nothing shared", 2) == known[:2]


def test_the_fact_in_front(data: Row) -> None:
    f = data["facts"][0]
    assert run.statement(data, f).endswith(f"{f['answer']}.")
    items = run.fact_items(Letters(), data, [f], lambda f, p: "Fact. ")
    assert len(items) == 9 and all(x.prompt.startswith("Fact. ") for x in items)


def test_the_rule_for_the_constants() -> None:
    def row(strength: float, test: float, same: float, more: float = 0.0) -> Row:
        out = {"strength": strength, "threshold": 0.0, "test": test, "statements_same": same}
        return out | {"perplexity_change": more}

    assert practice.choose([row(80, 0.7, 0.9), row(120, 0.9, 0.89), row(200, 0.7, 0.95)])["strength"] == 80
    assert practice.choose([row(80, 0.7, 0.9), row(120, 0.9, 0.95, 0.03)])["strength"] == 80
    assert practice.choose([row(80, 0.7, 0.5, 0.2), row(120, 0.9, 0.95, 0.1)])["strength"] == 120


ROOT = Path(__file__).parents[1]


def test_frozen_files_are_unchanged() -> None:
    kept = json.loads((ROOT / "benchmarks/weight_space/wsp4_digests.json").read_text())
    folder = ROOT / "experiments/weight_space/studies/wsp4"
    for name, want in kept["frozen"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == want, name
    chosen = json.loads((ROOT / "benchmarks/weight_space/wsp4_constants_small.json").read_text())
    assert chosen["chosen"] == practice.choose(chosen["tried"])


# ---------------------------------------------------------------- score


def raw(arm: str, s: str, facts: list[str], good: float, same: float = 1.0, **more: Any) -> Row:
    """`good`: share of the test questions of each fact that are right; `same`: share of unchanged answers."""
    wanted, said, base = {}, {}, {}
    for f in facts:
        for i in range(4):
            wanted[f"test/{f}/{i}"] = [1, 2]
            said[f"test/{f}/{i}"] = [1, 2] if i < 4 * good else [1, 3]
        wanted[f"main/{f}"] = said[f"main/{f}"] = [7, 7]
    for name, n in (("others", 10), ("statements", 10)):
        for i in range(n):
            k = f"{name}/{i:02d}/x/0" if name == "others" else f"{name}/{i:02d}"
            base[k] = [5, 5, 5, 5]
            said[k] = [5, 5, 5, 5] if i < n * same else [7, 7, 5, 5]
    r = {"model": "small", "arm": arm, "set": s, "facts": facts, "wanted": wanted, "said": said, "base": base}
    r |= {"perplexity": 10.0, "weights_before": "d", "weights_now": "d", "seconds_solving": 1.0}
    if arm in ("circuit", "swap", "random"):
        r |= {"neurons": [3, 1], "changed": [1, 3]}
    return r | more


def study(tmp_path: Path, circuit_good: float = 0.75, rome_good: float = 0.25, same: float = 0.9) -> tuple[Row, Path]:
    ids = [f"f{i + 1:02d}" for i in range(50)]
    facts = {"facts": [{"id": f, "set": "AB"[i // 25]} for i, f in enumerate(ids)]}
    raws = [raw("none", "AB", ids, 0.0), raw("restored", "AB", ids, 0.0), raw("circuit", "AB", ids, 0.5)]
    for s, part in (("A", ids[:25]), ("B", ids[25:])):
        raws += [raw("circuit", s, part, circuit_good, same), raw("rome", s, part, rome_good)]
        raws += [raw("swap", s, part, 0.0), raw("random", s, part, 0.0), raw("retrieval", s, part, 1.0)]
        raws += [raw("circuit", s, part[:10], 1.0)]
    for i, r in enumerate(raws):
        (tmp_path / f"{i}.json").write_text(json.dumps(r))
    return facts, tmp_path


def scored(facts: Row, folder: Path) -> Row:
    return score.score(facts, [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))])


def test_score_and_second_count_agree(tmp_path: Path) -> None:
    facts, folder = study(tmp_path)
    out = scored(facts, folder)
    c = out["criteria"]
    assert {k: v["met"] for k, v in c.items()} == {
        "W1": "met", "W2": "met", "W3": "met", "W4": "met", "W5": "met", "W6": "not met",
    }  # fmt: skip
    assert out["comparisons"]["rome"]["better"] == 50 and c["W1"]["p"] == 2.0**-50
    assert out["other_companies_given_a_new_fact"] == {"asked": 20, "leaks": 2}
    assert recheck.compare(recheck.recount(facts, folder), c) == []
    c["W3"]["met"] = "not met"
    assert recheck.compare(recheck.recount(facts, folder), c) != []


def test_no_difference_is_not_a_win(tmp_path: Path) -> None:
    facts, folder = study(tmp_path, 0.5, 0.5, 0.8)
    c = scored(facts, folder)["criteria"]
    assert [c["W1"]["met"], c["W2"]["met"], c["W3"]["met"]] == ["not met"] * 3 and c["W1"]["p"] == 1.0
    assert recheck.compare(recheck.recount(facts, folder), c) == []


def test_missing_files_are_not_zero(tmp_path: Path) -> None:
    facts, folder = study(tmp_path)
    for p in folder.glob("*.json"):
        if json.loads(p.read_text())["arm"] in ("rome", "swap", "restored", "retrieval"):
            p.unlink()
    c = scored(facts, folder)["criteria"]
    assert {k: c[k]["met"] for k in ("W1", "W4", "W5", "W6")} == dict.fromkeys(("W1", "W4", "W5", "W6"), "not measured")
    assert c["W1"]["p"] is None and c["W4"]["test"]["swap"] is None


@pytest.mark.parametrize("d", [[1, 1, -1, 2], [4, -3, 0, 2, 2], [0, 0], [1] * 12])
def test_exact_test_two_ways(d: list[int]) -> None:
    assert score.sign_flip([x / 4 for x in d]) == pytest.approx(recheck.flips(d), abs=1e-12)


def test_interval_holds_the_mean() -> None:
    v = [0.0, 0.25, 0.5, 1.0] * 5
    low, high = score.interval(v)
    assert low < sum(v) / len(v) < high and score.interval([]) is None


def near(a: Any, b: Any) -> bool:
    """Equal except for rounding: Python 3.12 and later add floats more exactly than 3.10 and 3.11."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(near(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-12
    return type(a) is type(b) and a == b


def test_committed_study_gives_the_committed_score(tmp_path: Path) -> None:
    data = ROOT / "benchmarks/weight_space"
    kept = json.loads((data / "wsp4_digests.json").read_text())
    assert hashlib.sha256((data / "wsp4_facts.json").read_bytes()).hexdigest() == kept["author"]["facts.json"]
    facts = json.loads((data / "wsp4_facts.json").read_text())
    with tarfile.open(data / "wsp4_raw.tar.xz") as tar:
        for m in tar.getmembers():
            assert m.isfile() and Path(m.name).name == m.name
            (tmp_path / m.name).write_bytes(tar.extractfile(m).read())  # type: ignore[union-attr]
    raws = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]
    then = json.loads((data / "wsp4_score.json").read_text())
    assert len(raws) == 184 and near(score.score(facts, raws), then)
    assert recheck.compare(recheck.recount(facts, tmp_path), then["criteria"]) == []
    seen = json.loads((data / "wsp4_after_run.json").read_text())
    assert near(after.after(facts, raws), seen)
    leaks = then["other_companies_given_a_new_fact"]["leaks"]
    assert seen["arms"]["small/circuit/25"]["others_given_a_new_fact"] == leaks == 75
    assert {k: v["met"] for k, v in then["criteria"].items()} == {
        "W1": "not met",
        "W2": "not met",
        "W3": "not met",
        "W4": "met",
        "W5": "met",
        "W6": "not met",
    }
