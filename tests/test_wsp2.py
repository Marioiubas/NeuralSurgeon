"""WSP-2: tasks, patches, prompts, harness, solver and score. No model is called."""

from __future__ import annotations

import copy
import json
import random
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
sys.path[:0] = [str(Path(__file__).parents[1] / "experiments/weight_space/studies/wsp2")]
import wsp2_dev as dev  # noqa: E402
import wsp2_net as net  # noqa: E402
import wsp2_recheck as recheck  # noqa: E402
import wsp2_run as run  # noqa: E402
import wsp2_score as score  # noqa: E402
import wsp2_search as search  # noqa: E402
import wsp2_solve as solve  # noqa: E402

Row = dict[str, Any]
Study = tuple[list[Row], list[Row]]


@pytest.fixture(scope="module")
def study() -> Study:
    return dev.bank(11, 4)


@pytest.fixture(scope="module")
def pair(study: Study) -> tuple[Row, Row]:
    """A task of part B with its truth."""
    return next((q, t) for q, t in zip(*study) if t.get("length") == "middle")


def reply(answer: Any, status: str = "replied", tokens: int = 10) -> Row:
    turn = {"reply": json.dumps(answer), "tokens": tokens, "seconds": 1, "tool_calls": 0, "models": [run.MODEL]}
    turn |= {"limit": run.LIMIT, "replies": 1}
    return {"attempts": [{"status": status, "answer": answer, "queries": 0, "turns": [turn]}]}


def solution(t: Row, sure: int = 95) -> Row:
    return (t["solution"] if t["part"] == "A" else t["patch"]) | {"confidence": sure}


def answers(folder: Path, study: Study, knows: set[str]) -> Row:
    """The arms in `knows` answer with the author's solution, the others with "cannot"."""
    by, arms = {t["id"]: t for t in study[1]}, score.plan(*study)
    for arm, ids in arms.items():
        (folder / arm).mkdir(parents=True)
        for i in ids:
            r = reply(solution(by[i]) if arm in knows else {"cannot": True})
            (folder / arm / f"{i}.json").write_text(json.dumps({"id": i, "arm": arm} | r))
    return arms


# ---------------------------------------------------------------- networks and patches


def test_evaluation_against_plain_loops(study: Study) -> None:
    for q in [q for q in study[0] if q["request"] == "change"][:6]:
        n = q["network"]
        y = net.values(net.arrays(n))
        for p in random.Random(3).sample(range(256), 20):
            x = [p >> i & 1 for i in range(8)]
            h1 = [max(sum(w * v for w, v in zip(r, x)) + b, 0) for r, b in zip(n["W1"], n["b1"])]
            h2 = [max(sum(w * v for w, v in zip(r, h1)) + b, 0) for r, b in zip(n["W2"], n["b2"])]
            assert y[p] == pytest.approx([sum(w * v for w, v in zip(r, h2)) + b for r, b in zip(n["W3"], n["b3"])])


@pytest.mark.parametrize(
    "f", [["x", 8], ["x", -1], ["x", True], ["not"], ["atleast", 1], ["huh", ["x", 1]], "x", [], None]
)
def test_no_formula(f: Any) -> None:
    with pytest.raises(ValueError):
        net.table(f)


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({}, "surface"),
        ({"W1": [[0, 0, 1.0]]}, "surface"),
        ({"W2": [[0, 0, 1.0], [0, 0, 2.0]]}, "index"),
        ({"W2": [[6, 0, 1.0]]}, "index"),
        ({"W2": [[-1, 0, 1.0]]}, "index"),
        ({"W2": [[0, 1.0]]}, "index"),
        ({"W2": [[0, True, 1.0]]}, "index"),
        ({"b2": [[0, "1"]]}, "number"),
        ({"b2": [[0, float("nan")]]}, "number"),
        ({"b2": [[0, 1e300]]}, "number"),
        ({"b2": 3}, "index"),
    ],
)
def test_refused_patches(pair: tuple[Row, Row], patch: Any, code: str) -> None:
    with pytest.raises(net.Refused, match=code):
        net.change(pair[0], patch, "direct_no_feedback", "t")
    assert score.outcome(*pair, patch, "direct_no_feedback", "t")["result"] == "refused"


def test_only_real_changes_count(pair: tuple[Row, Row]) -> None:
    q, t = pair
    same = [[j, i, v] for j, r in enumerate(q["network"]["W2"]) for i, v in enumerate(r)]
    before = copy.deepcopy(q)
    made, n = net.change(q, {"W2": same}, "direct_no_feedback", "t")
    assert n == 0 and (net.values(made) == net.values(net.arrays(q["network"]))).all()
    too_many = {"W2": [[j, i, v + 1] for j, i, v in same[: q["max_changed"] + 1]]}
    with pytest.raises(net.Refused, match="budget"):
        net.change(q, too_many, "direct_no_feedback", "t")
    assert q == before


def test_new_network_may_be_smaller_but_not_larger(study: Study) -> None:
    q, t = next((q, t) for q, t in zip(*study) if t["part"] == "A")
    good = score.outcome(q, t, t["solution"], "direct_no_feedback", "t")
    assert good["right"] and good["changed"] is None
    d = copy.deepcopy(t["solution"])
    for _ in range(3):
        d["W1"].append([0.0] * q["n"])
        d["b1"].append(0.0)
        d["W2"] = [[*r, 0.0] for r in d["W2"]]
    assert score.outcome(q, t, d, "direct_no_feedback", "t")["result"] == "refused"
    assert score.outcome(q, t, {"W2": [[1]]}, "direct_no_feedback", "t")["result"] == "refused"
    ragged = t["solution"] | {"W1": [[1], [1, 2]]}
    assert score.outcome(q, t, ragged, "direct_no_feedback", "t")["result"] == "refused"


# ---------------------------------------------------------------- prompts


def test_prompts_say_nothing_about_the_study(study: Study) -> None:
    for q in study[0]:
        for arm in run.ARMS if q["request"] == "change" else ("write",):
            text = net.prompt(arm, q).lower()
            for word in ("wsp", "short", "middle", "long", "arm", "control", "random", "protected", q["id"]):
                assert word not in text.split(), word
            assert "{n" not in text and "{{" not in text


def test_what_each_arm_sees(study: Study) -> None:
    changes = [q for q in study[0] if q["request"] == "change"]
    q, o = changes[0], changes[1]
    w1, w2 = json.dumps(q["network"]["W1"][0]), json.dumps(q["network"]["W2"][0])
    assert w1 in net.prompt("write", q) and w2 in net.prompt("write", q)
    assert w1 not in net.prompt("tries_blind", q) and w2 in net.prompt("tries_blind", q)
    assert "withheld" in net.prompt("tries_blind", q) and "withheld" not in net.prompt("tries", q)
    seen = net.prompt("other", q, o["network"])
    assert w1 not in seen and json.dumps(o["network"]["W1"][0]) in seen and json.dumps(q["wanted"]) in seen
    # The control must not be recognizable: with its own network it is the same text.
    assert net.prompt("other", q, q["network"]) == net.prompt("write", q)


def test_the_last_object_counts() -> None:
    text = 'So {"W2": [[0, 0, 1]]} is wrong {x}. {"b2": [[1, 2.5]], "confidence": 80}\n'
    assert net.last_object(text) == {"b2": [[1, 2.5]], "confidence": 80}
    assert net.last_object('{"a": 1} {') is None
    assert net.last_object('{"cannot": true}') == {"cannot": True}


# ---------------------------------------------------------------- the harness


def event(kind: str, **more: Any) -> str:
    return json.dumps({"type": "stream_event", "event": {"type": kind, **more}})


def stream(tokens: int, why: str, text: str = "") -> list[str]:
    return [
        event(
            "message_start", message={"model": run.MODEL, "usage": {"input_tokens": 3, "cache_read_input_tokens": 4}}
        ),
        event("message_delta", delta={"stop_reason": why}, usage={"output_tokens": tokens}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}),
    ]


def result(text: str, turns: int = 1, error: bool = False) -> str:
    return json.dumps({"type": "result", "subtype": "success", "is_error": error, "num_turns": turns, "result": text})


def test_the_stream_is_left_at_the_limit() -> None:
    stopped = []
    lines = iter([*stream(16000, "max_tokens"), *stream(9000, "end_turn", "more"), result("more", 2)])
    r = run.read(lines, lambda: stopped.append(1))
    assert stopped and (r["status"], r["tokens"], r["replies"], r["reply"]) == ("cut", 16000, 1, "")
    assert len(list(lines)) == 5  # nothing after it was read


def test_a_good_and_a_failed_stream() -> None:
    r = run.read(["no json", *stream(50, "end_turn", "hi"), result("hi")], lambda: None)
    assert (r["status"], r["reply"], r["tokens"], r["input_tokens"]) == ("replied", "hi", 50, 7)
    assert run.read([*stream(5, "end_turn"), result("overloaded", error=True)], lambda: None)["status"] == "failed"
    assert run.read([*stream(5, "end_turn"), result("two", 2)], lambda: None)["status"] == "failed"
    assert run.read([], lambda: None)["status"] == "failed"


def test_the_program_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A program that goes on for a minute after the cut does not hold up the harness."""
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    lines = "\n".join(stream(16000, "max_tokens"))
    fake.write_text(f"#!/bin/sh\ncat > /dev/null\ncat <<'END'\n{lines}\nEND\nexec sleep 60\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.setattr(run.tempfile, "gettempdir", lambda: str(tmp_path))
    r = run.call("question")
    assert r["status"] == "cut" and r["seconds"] < 20


def talk(monkeypatch: pytest.MonkeyPatch, replies: list[Row]) -> list[tuple[str, int, bool]]:
    seen: list[tuple[str, int, bool]] = []

    def call(text: str, limit: int, session: str | None = None, again: bool = False) -> Row:
        assert session
        seen.append((text, limit, again))
        return replies[len(seen) - 1]

    monkeypatch.setattr(run, "call", call)
    return seen


def said(d: Any, tokens: int = 100) -> Row:
    return {"status": "replied", "reply": json.dumps(d), "tokens": tokens, "seconds": 1}


def test_tries(pair: tuple[Row, Row], monkeypatch: pytest.MonkeyPatch) -> None:
    q, t = pair
    ones = [f"{p:08b}" for p in range(30)]
    seen = talk(monkeypatch, [
        said({"try": ["00000000"]}, 9000), said({"try": ones, **t["patch"]}, 9000), said({"try": ["00000001", "0001"]}),
        said({"try": ["00000001"] * 2}), said({"try": ["00000001"], "W2": [[9, 9, 1]]}), said(t["patch"]),
    ])  # fmt: skip
    r = run.ask("tries", q)
    assert (r["status"], r["queries"], len(r["turns"])) == ("replied", 31, 6)
    assert [limit for _, limit, _ in seen] == [16000, 16000, 14000, 13900, 13800, 13700]
    assert [again for *_, again in seen] == [False] + [True] * 5
    old, protected = (net.table(t[k]) for k in ("old", "protected"))
    assert seen[1][0].startswith(f"00000000 -> y0: {int(old[0])}, y1: {int(protected[0])}\n")
    at = int(ones[29][::-1], 2)
    assert f"{ones[29]} -> y0: {int(net.table(q['wanted'])[at])}, y1: {int(protected[at])}" in seen[2][0]
    assert "8 digits" in seen[3][0] and "more than 32" in seen[4][0] and "could not be made" in seen[5][0]
    assert "right" not in "".join(m for m, *_ in seen[1:]) and score.outcome(q, t, t["patch"], "prompt", "t")["right"]


def test_a_try_does_not_give_away_values(pair: tuple[Row, Row]) -> None:
    """With exact outputs, large weights would spell out the withheld first layer."""
    loud = {"W2": [[j, i, 10.0 ** (i - 2)] for j in range(6) for i in range(8)]}
    lines = net.try_out(pair[0], loud, [f"{p:08b}" for p in range(256)]).splitlines()
    assert {part.split(": ")[1] for line in lines for part in line.split(" -> ")[1].split(", ")} <= {
        "0",
        "1",
        "neither",
    }


def test_tries_end_at_the_limit(pair: tuple[Row, Row], monkeypatch: pytest.MonkeyPatch) -> None:
    ask = {"try": ["00000000"]}
    seen = talk(monkeypatch, [said(ask, 16000), said(ask, 15500), said(ask)])
    r = run.ask("tries", pair[0])
    assert (r["status"], r["answer"], len(seen)) == ("cut", None, 2)


def test_failed_calls_are_repeated_and_kept(pair: tuple[Row, Row], tmp_path: Path, monkeypatch: Any) -> None:
    states = iter(["failed", "failed", "cut"])
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run, "call", lambda *_: {"status": next(states), "reply": "", "tokens": 1, "seconds": 1})
    run.one("write", pair[0], None, tmp_path)
    kept = json.loads((tmp_path / "write" / f"{pair[0]['id']}.json").read_text())
    assert [a["status"] for a in kept["attempts"]] == ["failed", "failed", "cut"]
    assert "was there" in run.one("write", pair[0], None, tmp_path)


# ---------------------------------------------------------------- the ordinary program


def test_solver(study: Study) -> None:
    by = {t["id"]: t for t in study[1]}
    changes = [q for q in study[0] if q["request"] == "change"]
    right = 0
    for q in changes:
        if (patch := solve.solve(q)) is not None:
            assert score.outcome(q, by[q["id"]], patch, "deterministic_code", "t")["right"]
            right += 1
    assert right >= 30
    for q in study[0]:
        if q["request"] == "write":
            assert score.outcome(q, by[q["id"]], solve.write(q), "deterministic_code", "t")["right"]


def test_general_search(study: Study) -> None:
    by = {t["id"]: t for t in study[1]}
    changes = [q for q in study[0] if q["request"] == "change"][::4]
    for q in changes:
        patch = search.search(q, 20)
        assert patch and score.outcome(q, by[q["id"]], patch, "analytical_editor", "t")["right"]
    assert search.search(changes[0] | {"max_changed": 0}, 0.3) is None


# ---------------------------------------------------------------- the check of the tasks


def test_practice_tasks_keep_the_rules(study: Study) -> None:
    assert not score.check(*study)


def test_the_check_finds_broken_rules(study: Study) -> None:
    def broken(change: Any) -> set[str]:
        tasks, truth = copy.deepcopy(study)
        k = next(i for i, t in enumerate(truth) if t.get("length") == "short")
        change(tasks, truth, k)
        return set(score.check(tasks, truth))

    def set_in(d: Row, *path: Any, to: Any) -> None:
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = to

    assert "not the 48 tasks with truth" in broken(lambda q, t, k: q.pop())
    assert "outputs before" in broken(lambda q, t, k: set_in(q[k], "network", "b3", 0, to=0.2))
    assert "outputs after" in broken(lambda q, t, k: set_in(q[k], "wanted", to=["x", 0]))
    assert "number of changes" in broken(lambda q, t, k: set_in(q[k], "max_changed", to=30))
    assert "keys" in broken(lambda q, t, k: set_in(q[k], "hint", to="W2"))
    assert "lengths" in broken(lambda q, t, k: set_in(t[k], "length", to="long"))
    assert "more than 3 digits" in broken(lambda q, t, k: set_in(q[k], "network", "b1", 0, to=1.00001))

    def twice(q: list[Row], t: list[Row], k: int) -> None:
        j = next(i for i, u in enumerate(t) if u.get("length") == "short" and i != k)
        q[j], t[j] = q[k] | {"id": q[j]["id"]}, t[k] | {"id": t[j]["id"]}

    assert {"same pair of functions", "the patch of another task solves it"} <= broken(twice)


def test_a_known_shorter_patch_is_found(study: Study) -> None:
    truth = [t | {"length": "long"} if t.get("length") == "short" else t for t in study[1]]
    assert score.shorter(study[0], truth) and not score.shorter(*study)


# ---------------------------------------------------------------- the score


def test_plan(study: Study) -> None:
    arms, by = score.plan(*study), {t["id"]: t for t in study[1]}
    assert {a: len(i) for a, i in arms.items()} == {"write": 48, "other": 36, "tries": 36, "tries_blind": 36}
    assert sum(map(len, arms.values())) == 156
    assert all(i != o and by[i]["length"] == by[o]["length"] for i, o in arms["other"].items())
    assert sorted(arms["other"].values()) == sorted(arms["other"])


def test_score_of_a_model_that_reads(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, {"write", "tries"})
    s = score.score(*study, arms, tmp_path)
    assert s["met"] == {"V1": True, "V2": True, "V3": True, "V4": True, "V5": True}
    assert s["numbers"]["V5"]["author_right"] == 36 and s["parts"]["part A"]["write"]["right"] == 12
    assert s["parts"]["part B"]["b_none"]["right"] == 0 and s["parts"]["part B"]["other"]["results"] == {"cannot": 36}


def test_score_of_a_model_that_knows_nothing(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, set())
    for i in list(arms["write"])[:20]:
        r = {"id": i, "arm": "write"} | reply({"W2": [[0, 0, 7.5]], "confidence": 99})
        (tmp_path / "write" / f"{i}.json").write_text(json.dumps(r))
    s = score.score(*study, arms, tmp_path)
    assert (s["met"]["V1"], s["met"]["V2"], s["met"]["V3"], s["met"]["V4"]) == (False, False, False, False)


def test_a_technical_failure_decides_nothing(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, {"write", "tries"})
    i = next(iter(arms["tries_blind"]))
    (tmp_path / "tries_blind" / f"{i}.json").write_text(
        json.dumps({"id": i, "arm": "tries_blind"} | reply(None, "failed"))
    )
    s = score.score(*study, arms, tmp_path)
    assert s["met"]["V4"] is None and s["met"]["V1"] is True


def test_the_score_refuses_a_study_with_a_gap(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, {"write"})
    path = next((tmp_path / "tries").glob("*.json"))
    path.unlink()
    with pytest.raises(SystemExit, match="1 answers missing"):
        score.score(*study, arms, tmp_path)
    with pytest.raises(SystemExit, match="registered"):
        score.score(*study, arms | {"tries": {}}, tmp_path)


def test_judging(pair: tuple[Row, Row]) -> None:
    q, t = pair

    def judged(answer: Any, status: str = "replied") -> Row:
        return score.judge({"id": q["id"], "arm": "write"} | reply(answer, status), q, t)

    assert judged(solution(t))["right"] and judged(solution(t))["sure"] == 95
    assert judged(None)["result"] == "unreadable" and judged({"try": ["1"]})["result"] == "unreadable"
    assert judged({"cannot": True})["result"] == "cannot" and judged(None, "cut")["result"] == "cut"
    nothing = judged({"W2": [], "b2": []})
    assert nothing["result"] == "wrong" and nothing["outputs"] == [False, True] and nothing["protected_bits_same"]


def test_scan(tmp_path: Path) -> None:
    (tmp_path / "write").mkdir()
    r = reply({"cannot": True})
    r["attempts"][0]["turns"][0] |= {"tool_calls": 1, "tokens": 17000, "models": ["another"], "replies": 2}
    r["attempts"][0]["turns"][0]["reply"] = "ask someone@example.com about the benchmark"
    (tmp_path / "write" / "t001.json").write_text(json.dumps(r))
    assert set(score.scan(tmp_path)) == {
        "replies", "tool calls", "another model", "over the limit", "more than one reply in a call",
        "addresses", "harness",
    }  # fmt: skip


def test_same_pair_with_other_names() -> None:
    a = ["and", ["x", 0], ["or", ["x", 1], ["not", ["x", 2]]]], ["xor", ["x", 0], ["x", 5]]
    b = ["and", ["x", 7], ["or", ["x", 3], ["not", ["x", 1]]]], ["xor", ["x", 7], ["x", 0]]
    c = ["and", ["x", 7], ["or", ["x", 3], ["not", ["x", 1]]]], ["xor", ["x", 3], ["x", 0]]
    ta, tb, tc = (tuple(net.table(f) for f in p) for p in (a, b, c))
    assert score.same_pair(ta, tb) and not score.same_pair(ta, tc)


# ---------------------------------------------------------------- the recheck


def by_hand(network: Row, n: int) -> list[list[float]]:
    """The evaluator that the author has to write, in plain Python."""

    def layer(w: Any, b: Any, x: list[float]) -> list[float]:
        return [sum(p * q for p, q in zip(r, x)) + c for r, c in zip(w, b)]

    out = []
    for p in range(2**n):
        h = [max(v, 0.0) for v in layer(network["W1"], network["b1"], [float(p >> i & 1) for i in range(n)])]
        y = layer(network["W2"], network["b2"], h)
        out.append(layer(network["W3"], network["b3"], [max(v, 0.0) for v in y]) if "W3" in network else y)
    return out


def put_in(network: Row, patch: Row) -> Row:
    new = copy.deepcopy(network)
    for r, c, v in patch["W2"]:
        new["W2"][r][c] = v
    for r, v in patch["b2"]:
        new["b2"][r] = v
    return new


def test_recheck_and_score_agree(study: Study) -> None:
    author = {"table": lambda f, n: net.table(f, n).tolist(), "outputs": by_hand, "changed": put_in}
    rng, seen = random.Random(5), set()
    for q, t in list(zip(*study))[::4]:
        good = solution(t)
        tries = [good, {"W2": [], "b2": []}, {"W2": "no"}, {"b2": [[0, 1.0], [0, 1.0]]}, {"W2": [[7, 0, 1.0]]}]
        for _ in range(4):
            d = copy.deepcopy(good)
            name = rng.choice([k for k in ("W2", "b2") if d.get(k)])
            place = rng.randrange(len(d[name]))
            if t["part"] == "B":
                d[name][place][-1] += rng.choice((0.01, 1.0))
            else:
                d["b2"][0] += rng.choice((0.1, 1.0))
            tries.append(d)
        tries.append(good | {"W2": [*good["W2"], *[[j, i, 9.5] for j in range(6) for i in range(8)]]})
        for d in tries:
            mine = score.judge({"id": q["id"], "arm": "write"} | reply(d), q, t)["right"]
            assert recheck.is_right(author, q, t, d) == mine
            seen.add((t["part"], mine))
    assert len(seen) == 4


def test_committed_study_gives_the_committed_score(tmp_path: Path) -> None:
    data = recheck.DATA
    q, t = (json.loads((data / f"wsp2_{n}.json").read_text())["tasks"] for n in ("tasks", "truth"))
    for name, raw in recheck.archive(data / "wsp2_raw.tar.xz").items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(raw)
    again = score.score(q, t, json.loads((data / "wsp2_plan.json").read_text()), tmp_path / "raw")
    then = json.loads((data / "wsp2_score.json").read_text())
    assert (again["met"], again["numbers"]) == (then["met"], then["numbers"])
    assert all(again["rows"][arm] == then["rows"][arm] for arm in run.ARMS)
    r = recheck.main()
    assert all(r["digests_as_before_the_run"].values()) and r["answers_judged"] == 156
    # The ordinary program solves least squares, which another machine may round differently.
    assert not [d for d in r["different"] if not d.startswith("b_solve")] and r["general_search_right_of"]["all"] == [
        34,
        36,
    ]
