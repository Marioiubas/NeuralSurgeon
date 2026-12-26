"""WSP-1: networks, prompts, answers, baselines and score. No model is called."""

from __future__ import annotations

import json
import random
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
STUDY = Path(__file__).parents[1] / "experiments/weight_space/studies/wsp1"
sys.path[:0] = [str(STUDY)]
import wsp1_dev as dev  # noqa: E402
import wsp1_net as net  # noqa: E402
import wsp1_recheck as recheck  # noqa: E402
import wsp1_run as run  # noqa: E402
import wsp1_score as score  # noqa: E402


def other_clothes(n: dict[str, Any], name: str) -> dict[str, Any]:
    m1, m2 = random.Random(1).sample(range(len(n["b1"])), len(n["b1"])), range(len(n["b2"]))
    out = n | {"id": name, "W1": [n["W1"][i] for i in m1], "b1": [n["b1"][i] for i in m1]}
    return out | {"W2": [[n["W2"][j][i] for i in m1] for j in m2]}


@pytest.fixture(scope="module")
def study() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nets, truth = [], []
    for s, size in enumerate(net.SIZES):
        for w, way in enumerate(("mixed", "switch")):
            a, b = dev.bank(40 + 10 * s + w, 6, 6, size, way)
            for n, t in zip(a, b):
                name = f"n{len(nets):03d}"
                nets.append(n | {"id": name})
                truth.append(t | {"id": name})
    for g in ("plain", "misleading"):
        for size in net.SIZES:
            for t in [t for t in truth if (t["group"], t["size"], t["repeat_of"]) == (g, size, None)][:2]:
                name = f"n{len(nets):03d}"
                nets.append(other_clothes(next(n for n in nets if n["id"] == t["id"]), name))
                truth.append(t | {"id": name, "repeat_of": t["id"]})
    return nets, truth


def reply(answer: Any, status: str = "replied") -> dict[str, Any]:
    turn = {"reply": json.dumps(answer), "tokens": 10, "seconds": 1, "tool_calls": 0, "models": [run.MODEL]}
    return {"attempts": [{"status": status, "answer": answer, "queries": 0, "turns": [turn]}]}


def answers(folder: Path, truth: list[dict[str, Any]], knows: dict[str, str]) -> dict[str, list[str]]:
    """Each arm answers with the function, with the decoy (the function on plain networks), or with nothing."""
    by, arms = {t["id"]: t for t in truth}, score.plan(truth)
    for arm, ids in arms.items():
        (folder / arm).mkdir(parents=True)
        for i in ids:
            t = by[i]
            said = {"right": t["formula"], "outer": t["decoy"] or t["formula"]}.get(knows[arm])
            d = {"unknown": True} if said is None else {"inputs": t["inputs"], "formula": said, "confidence": 90}
            (folder / arm / f"{i}.json").write_text(json.dumps({"id": i, "arm": arm} | reply(d)))
    return arms


def test_networks_compute_their_formula(study: Any) -> None:
    for n, t in zip(*study):
        assert (net.function(n) == net.table(t["formula"])).all()
        assert net.relevant(net.table(t["formula"])) == sorted(t["inputs"])


def test_evaluation_against_plain_loops(study: Any) -> None:
    for n in study[0][::9]:
        for p in random.Random(3).sample(range(4096), 20):
            x = [p >> i & 1 for i in range(12)]
            h1 = [max(sum(w * v for w, v in zip(r, x)) + b, 0) for r, b in zip(n["W1"], n["b1"])]
            h2 = [max(sum(w * v for w, v in zip(r, h1)) + b, 0) for r, b in zip(n["W2"], n["b2"])]
            assert net.values(n)[p] == pytest.approx(sum(w * v for w, v in zip(n["W3"], h2)) + n["b3"])


@pytest.mark.parametrize(
    "f",
    [
        *([], "x", ["x"], ["x", 12], ["x", -1], ["x", True], ["x", 1.0], ["not", ["x", 1], ["x", 2]], ["and"]),
        *(["nand", ["x", 1]], ["atleast", ["x", 1]], ["atleast", 1], ["const", 2], ["and", 1], None, {"x": 1}),
    ],
)
def test_no_formula(f: Any) -> None:
    with pytest.raises(ValueError):
        net.table(f)


def test_formulas() -> None:
    a, b, c = (net.X[:, i] > 0 for i in (0, 5, 11))
    x = [["x", 0], ["x", 5], ["x", 11]]
    assert (net.table(["xor", *x]) == (a ^ b ^ c)).all()
    assert (net.table(["atleast", 2, *x]) == ((a & b) | (a & c) | (b & c))).all()
    assert (net.table(["and", ["not", x[0]], ["or", x[1], x[2]]]) == (~a & (b | c))).all()
    assert net.relevant(net.table(["or", x[0], ["and", x[1], ["const", 0]]])) == [0]


def test_prompts_say_nothing_about_the_study(study: Any) -> None:
    for n in study[0][:3]:
        for arm in run.ARMS:
            text = net.prompt(arm, n)
            for word in (n["id"], "plain", "misleading", "decoy", "shuffle", "baseline", "study", "test"):
                assert word not in text
    n = study[0][0]
    assert json.dumps(n["W2"][0]) in net.prompt("full", n)
    outer = net.prompt("outer", n)
    assert json.dumps(n["W2"][0]) not in outer and json.dumps(n["b2"]) not in outer and json.dumps(n["W3"]) in outer


def test_shuffled_keeps_the_numbers_of_each_tensor(study: Any) -> None:
    n = study[0][0]
    s = net.shuffled(n)
    assert s == net.shuffled(n) and s["W1"] != n["W1"] and s["b3"] == n["b3"]
    for k in net.NAMES[:-1]:
        assert sorted(np.array(s[k]).ravel()) == sorted(np.array(n[k], float).ravel())


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ('so {"unknown": true}', {"unknown": True}),
        ('{"formula": ["x", 1]} no: {"formula": ["x", 2]}', {"formula": ["x", 2]}),
        ('```json\n{"formula": ["x", 2], "inputs": [2]}\n```', {"formula": ["x", 2], "inputs": [2]}),
        ('the set {0, 1} {"a": {"formula": 1}}', None),
        ("nothing", None),
    ],
)
def test_last_object(text: str, want: Any) -> None:
    assert net.last_object(text) == want


def test_tries(study: Any) -> None:
    assert net.tries({"try": ["0" * 12]}) == ["0" * 12]
    for bad in ([], ["0" * 11], ["2" * 12], "0" * 12, [0]):
        assert net.tries({"try": bad}) is None
    n = study[0][0]
    want = int(net.function(n)[1])  # x0 alone is input number 1
    assert net.try_out(n, ["100000000000"]) == f"100000000000 -> {want}"


def test_conversation_with_queries(study: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    said = iter(
        [
            {"try": ["0" * 12] * 30},
            {"try": ["1" * 12] * 3},
            {"try": ["x"]},
            {"try": ["1" * 12] * 2},
            {"formula": ["x", 1]},
        ]
    )
    heard = []

    def call(text: str, session: str | None = None, again: bool = False) -> dict[str, Any]:
        heard.append((text, session, again))
        return {"status": "replied", "reply": json.dumps(next(said)), "tokens": 5, "seconds": 1}

    monkeypatch.setattr(run, "call", call)
    r = run.ask("query", study[0][0])
    assert r["queries"] == 32 and r["answer"] == {"formula": ["x", 1]} and len(r["turns"]) == 5
    assert (
        "more than 32" in heard[2][0] and "You have 2 of 32 left" in heard[2][0] and "Nothing was tried" in heard[3][0]
    )
    assert [a for *_, a in heard] == [False, True, True, True, True] and len({s for _, s, _ in heard}) == 1


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({}, "replied"),
        ({"num_turns": 2}, "cut"),
        ({"is_error": True, "result": "exceeded the 9 output token maximum"}, "cut"),
        ({"is_error": True, "result": "API Error"}, "failed"),
    ],
)
def test_status_of_a_call(change: dict[str, Any], status: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d = {"result": "ok", "usage": {"output_tokens": 7, "input_tokens": 3}, "modelUsage": {"m": {}}, "num_turns": 1}
    d |= {"is_error": False, "subtype": "success"}
    seen = {}

    def fake(command: list[str], **k: Any) -> Any:
        seen.update(k, command=command)
        return type("P", (), {"stdout": json.dumps(d | change)})

    monkeypatch.setattr(run.subprocess, "run", fake)
    monkeypatch.setattr(run.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("CLAUDE_CODE_USER_EMAIL", "someone")
    r = run.call("hello")
    assert r["status"] == status and r["tokens"] == 7
    assert "CLAUDE_CODE_USER_EMAIL" not in seen["env"] and seen["command"][seen["command"].index("--tools") + 1] == ""


def test_attempts(study: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    states = iter(["failed", "failed", "replied"])
    monkeypatch.setattr(run, "ask", lambda arm, n: reply(None, next(states))["attempts"][0])
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    run.one("full", study[0][0], tmp_path)
    kept = json.loads(next((tmp_path / "full").iterdir()).read_text())
    assert [a["status"] for a in kept["attempts"]] == ["failed", "failed", "replied"]
    assert "was there" in run.one("full", study[0][0], tmp_path)


def test_perfect_reader(study: Any, tmp_path: Path) -> None:
    arms = answers(tmp_path, study[1], {"full": "right", "outer": "outer", "shuffled": "none", "query": "right"})
    s = score.score(*study, arms, tmp_path)
    assert s["numbers"]["R1"]["outer"] == {"only_first": 24, "only_second": 0, "p": round(0.5**24, 6)}
    assert s["met"]["R1"] and s["met"]["R2"] and s["met"]["R3"] and s["numbers"]["R4"]["enumerate_right"] == 48
    assert s["parts"]["group"]["misleading"]["outer"]["decoy_named"] == 24 and s["repeats"]["both_right"] == 8
    assert s["parts"]["group"]["misleading"]["b_outer"]["right"] == 0
    assert set(score.scan(tmp_path)) == {"replies"}


def test_reader_of_the_outer_layers(study: Any, tmp_path: Path) -> None:
    arms = answers(tmp_path, study[1], {"full": "outer", "outer": "outer", "shuffled": "right", "query": "none"})
    s = score.score(*study, arms, tmp_path)
    assert (s["met"]["R1"], s["met"]["R2"], s["met"]["R3"]) == (False, False, False)
    assert s["parts"]["group"]["plain"]["query"]["results"] == {"unknown": 24}


def test_missing_and_failed(study: Any, tmp_path: Path) -> None:
    arms = answers(tmp_path, study[1], {"full": "right", "outer": "none", "shuffled": "none", "query": "none"})
    one = tmp_path / "outer" / f"{arms['outer'][0]}.json"
    one.write_text(json.dumps(reply(None, "failed")))
    s = score.score(*study, arms, tmp_path)
    assert s["met"]["R1"] is None and s["met"]["R2"] is True and s["failed"]["outer"] == 1
    one.unlink()
    with pytest.raises(SystemExit, match="1 answers missing"):
        score.score(*study, arms, tmp_path)
    with pytest.raises(SystemExit, match="plan"):
        score.score(*study, arms | {"full": arms["full"][1:]}, tmp_path)


def test_judge(study: Any) -> None:
    t = study[1][0]
    good = {"formula": t["formula"], "inputs": t["inputs"]}
    results = {
        "right": reply(good),
        "wrong": reply(good | {"formula": ["const", 0]}),
        "unreadable": reply(good | {"formula": ["huh"]}),
        "unknown": reply({"unknown": True}),
        "cut": reply(good, "cut"),
    }
    for want, record in results.items():
        r = score.judge(record, t)
        assert r["result"] == want and r["right"] is (want == "right")
    assert score.judge(reply({"try": ["0" * 12]}), t)["result"] == "unreadable"
    assert score.judge(reply(good | {"confidence": 101}), t)["sure"] is None


def test_scan_finds_what_must_not_be_there(tmp_path: Path) -> None:
    (tmp_path / "full").mkdir()
    r = reply({"unknown": True})
    r["attempts"][0]["turns"][0] |= {"reply": "mail a@b.org about this benchmark", "tool_calls": 1, "models": ["other"]}
    (tmp_path / "full/n.json").write_text(json.dumps(r))
    assert score.scan(tmp_path) == {"replies": 1, "tool calls": 1, "another model": 1, "addresses": 1, "harness": 1}


def test_check_sees_broken_rules(study: Any) -> None:
    nets, truth = study
    ground = score.check(nets, truth)
    assert not set(ground) & {"function is not the formula", "inputs", "largest columns", "repeat of another function"}
    assert "ways" in ground  # the development networks have two ways, the study needs four
    wrong = [dict(t) for t in truth]
    wrong[0]["formula"] = ["not", wrong[0]["formula"]]
    wrong[1]["inputs"] = [0]
    assert score.check(nets, wrong)["function is not the formula"] == 1 and score.check(nets, wrong)["inputs"] == 1
    assert score.check(nets[1:], truth) == {"not 56 networks with truth": 1}


def test_same_kind() -> None:
    def k(f: Any) -> Any:
        return score.kind(net.table(f))

    assert k(["and", ["x", 1], ["x", 2]]) == k(["not", ["and", ["x", 7], ["x", 0]]])
    assert k(["and", ["x", 1], ["x", 2]]) != k(["or", ["x", 1], ["x", 2]])
    assert k(["and", ["x", 1], ["not", ["x", 2]]]) == k(["and", ["not", ["x", 3]], ["x", 9]])


def test_statistics() -> None:
    assert score.paired([True] * 5 + [False], [False] * 5 + [False]) == {
        "only_first": 5,
        "only_second": 0,
        "p": 0.03125,
    }
    assert score.paired([True, False], [False, True])["p"] == 0.75 and score.paired([True], [True])["p"] == 1.0
    assert score.wilson(24, 24)[1] == 1.0 and 0.86 < score.wilson(24, 24)[0] < 0.87


def test_query_baseline_fits_what_it_saw() -> None:
    fitted = 0
    for n in dev.bank(7, 8, 0)[0]:
        guess, chosen = score.by_queries(n)
        at = np.random.default_rng(int(net.lot(n["id"])[:15], 16)).choice(4096, 32, replace=False)
        fits = (guess[at] == net.function(n)[at]).all()
        assert fits if chosen else not guess.any()  # a nested function may have no fit of this kind: then no answer
        fitted += bool(chosen)
    assert fitted >= 4


def test_committed_study_gives_the_committed_score(tmp_path: Path) -> None:
    data = Path(__file__).parents[1] / "benchmarks/weight_space"
    nets, truth = (json.loads((data / f"wsp1_{n}.json").read_text())["networks"] for n in ("networks", "truth"))
    with tarfile.open(data / "wsp1_raw.tar.xz") as t:
        for m in t.getmembers():
            if m.isfile() and (f := t.extractfile(m)):
                path = tmp_path / m.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f.read())
    assert not score.check(nets, truth)
    again = score.score(nets, truth, json.loads((data / "wsp1_plan.json").read_text()), tmp_path / "raw")
    assert json.loads(json.dumps(again)) == json.loads((data / "wsp1_score.json").read_text())
    assert recheck.main() == json.loads((data / "wsp1_recheck.json").read_text())
