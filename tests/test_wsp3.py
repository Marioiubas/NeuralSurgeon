"""WSP-3: tasks, changes, prompts, complete scan, harness and score. No model is called."""

from __future__ import annotations

import copy
import json
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
sys.path[:0] = [str(Path(__file__).parents[1] / "experiments/weight_space/studies/wsp3")]
import wsp3_dev as dev  # noqa: E402
import wsp3_net as net  # noqa: E402
import wsp3_recheck as recheck  # noqa: E402
import wsp3_run as run  # noqa: E402
import wsp3_scan as scan  # noqa: E402
import wsp3_score as score  # noqa: E402

Row = dict[str, Any]
Study = tuple[list[Row], list[Row], Row]


@pytest.fixture(scope="module")
def study() -> Study:
    tasks, truth = dev.bank(3, 8)
    return tasks, truth, dict(scan.one((t, 0.0)) for t in tasks)


def some(study: Study, group: str, layer: int, most: int) -> tuple[Row, Row]:
    return next(
        (q, t) for q, t in zip(*study[:2]) if (t["group"], q["layer"], q["max_changed"]) == (group, layer, most)
    )


def answer(t: Row, sure: int = 95) -> Row:
    says = {"H": {"nothing_wrong": True}, "I": {"impossible": True}}.get(t["group"], t["undo"])
    return says | {"confidence": sure}


def attempt(d: Row | None, status: str = "replied") -> Row:
    return {
        "status": status, "answer": d, "reply": json.dumps(d), "tokens": 10, "seconds": 1, "tool_calls": 0,
        "models": [run.MODEL], "replies": 1,
    }  # fmt: skip


def answers(folder: Path, study: Study, what: Any) -> Row:
    by, arms = {t["id"]: t for t in study[1]}, score.plan(*study[:2])
    for arm, ids in arms.items():
        (folder / arm).mkdir(parents=True)
        for i in ids:
            record = {"id": i, "arm": arm, "attempts": [attempt(what(arm, by[i]))]}
            (folder / arm / f"{i}.json").write_text(json.dumps(record))
    return arms


# ---------------------------------------------------------------- the complete scan


def exact(task: Row, name: str, place: list[int], v: Fraction) -> bool:
    """Plain fractions, without any of the code of the study."""
    n = {k: json.loads(json.dumps(x), parse_float=Fraction, parse_int=Fraction) for k, x in task["network"].items()}
    row = n[name][place[0]] if len(place) == 2 else n[name]
    row[place[-1]] = v
    want = [net.table(f) for f in task["should"]]
    for p in range(256):
        x = [p >> i & 1 for i in range(8)]
        h1 = [max(sum(a for a, b in zip(r, x) if b) + b, 0) for r, b in zip(n["W1"], n["b1"])]
        h2 = [max(sum(a * b for a, b in zip(r, h1)) + b, 0) for r, b in zip(n["W2"], n["b2"])]
        y = [sum(a * b for a, b in zip(r, h2)) + b for r, b in zip(n["W3"], n["b3"])]
        if any(abs(y[k] - int(want[k][p])) > Fraction(1, 4) for k in (0, 1)):
            return False
    return True


@pytest.mark.parametrize("layer", [1, 2])
def test_the_ends_of_the_spans_are_exact(study: Study, layer: int) -> None:
    q, _ = some(study, "R", layer, 1)
    found = scan.scan(q, layer)
    assert found
    tiny = Fraction(1, 10**6)
    for (name, p), spans in list(found.items())[:3]:
        place = [int(i) for i in np.unravel_index(p, net.SHAPES[name])]
        for lo, hi in spans:
            for end, out in ((lo, -tiny), (hi, tiny)):
                if end is not None:
                    assert exact(q, name, place, end / 1000)
                    assert not exact(q, name, place, end / 1000 + out)


@pytest.mark.parametrize("group,layer,most", [("R", 1, 1), ("R", 2, 1), ("I", 1, 1), ("I", 2, 1), ("R", 2, 3)])
def test_the_scan_against_many_values(study: Study, group: str, layer: int, most: int) -> None:
    """Whatever a grid of values finds lies in the spans, and nothing is found where the scan says that nothing is."""
    q, _ = some(study, group, layer, most)
    found, w, want = scan.scan(q, layer), net.arrays(q["network"]), net.goal(q)
    grid = np.concatenate([np.linspace(-12, 12, 97), [-50, 50, 200]])
    rng = random.Random(4)
    for name, p in rng.sample([(n, p) for n in net.LAYER[layer] for p in range(w[n].size)], 25):
        for v in grid:
            made = w | {name: w[name].copy()}
            made[name].ravel()[p] = v
            spans = found.get((name, p), [])
            inside = any((a is None or a / 1000 <= v) and (b is None or v <= b / 1000) for a, b in spans)
            assert bool(net.means(net.values(made), want).all()) == inside


def test_spans() -> None:
    f = Fraction
    assert scan.meet([(None, f(3))], [(f(1), None)]) == [(f(1), f(3))]
    assert scan.meet([(None, f(1)), (f(2), f(5))], [(f(0), f(3))]) == [(f(0), f(1)), (f(2), f(3))]
    assert scan.meet([(f(0), f(1))], [(f(2), None)]) == []
    assert scan.within(f(1), f(-2), 0, 5) == (f(-2), f(1, 2)) and scan.within(f(9), f(0), 0, 5) is None
    v, solid = scan.pick([(f(1), f(1)), (f(1500), f(2500))])
    assert (v, solid) == (2.0, True) and scan.pick([(f(1000), f(1000))]) == (1.0, False)


def test_the_program_is_right_about_every_group(study: Study) -> None:
    for t in study[1]:
        r = study[2][t["id"]]
        if r["proven"]:
            assert r["says"] == score.TRUE[t["group"]]
        else:
            assert t["group"] == "R"


def test_three_numbers_are_found(study: Study) -> None:
    three = [q for q, t in zip(*study[:2]) if (t["group"], q["max_changed"]) == ("R", 3)]
    found = [scan.few(q, 3) for q in three[:3]]
    assert any(found)
    for q, f in zip(three, found):
        if f:
            made, n = net.change(q, f, "deterministic_code", "t")
            assert n <= 3 and net.means(net.values(made), net.goal(q)).all()


def test_same_to_the_second_layer(study: Study) -> None:
    q, t = some(study, "I", 2, 3)
    p, s = t["same"]
    w = scan.Whole(q)
    assert (w.h1[p] == w.h1[s]).all() and (net.goal(q)[p] != net.goal(q)[s]).any()
    healthy = q | {"network": {k: v.tolist() for k, v in net.undone(q, t["undo"]).items()}}
    assert scan.Whole(healthy).same() is None and scan.Whole(healthy).good.all()


# ---------------------------------------------------------------- changes and answers


@pytest.mark.parametrize(
    "patch,code",
    [
        ({"W1": [[0, 0, 1.5]]}, "surface"),
        ({}, "surface"),
        ({"W2": [[6, 0, 1]]}, "index"),
        ({"b2": [[0, 0, 1]]}, "index"),
        ({"b2": [[0, 1], [0, 2]]}, "index"),
        ({"b2": [[True, 1]]}, "index"),
        ({"b2": [[0, "1"]]}, "number"),
        ({"b2": [[0, float("nan")]]}, "number"),
        ({"b2": [[0, 9.75], [1, 9.75]]}, "budget"),
    ],
)
def test_refused_changes(study: Study, patch: Any, code: str) -> None:
    q, _ = some(study, "R", 2, 1)
    with pytest.raises(net.Refused) as e:
        net.change(q, patch, "direct_no_feedback", "t")
    assert e.value.code == code


@pytest.mark.parametrize(
    "d,what",
    [
        ({"nothing_wrong": True}, "fine"),
        ({"impossible": True, "W2": []}, "impossible"),
        ({"b1": [[0, 1]]}, "change"),
        ({"nothing_wrong": False, "b1": [[0, 1]]}, "change"),
        ({"nothing_wrong": True, "impossible": True}, "unreadable"),
        ({"nothing_wrong": True, "b1": [[0, 1]]}, "unreadable"),
        ({"W2": [], "b2": []}, "unreadable"),
        (None, "unreadable"),
    ],
)
def test_what_an_answer_says(d: Any, what: str) -> None:
    assert net.says(d) == what


def test_the_last_object_counts() -> None:
    text = 'So {"impossible": true}? No: {"x": 1} and\n{"W2": [[0, 1, 2.5]], "b2": [], "confidence": 80} {"note": 2}'
    assert net.last_object(text) == {"W2": [[0, 1, 2.5]], "b2": [], "confidence": 80}
    assert net.last_object("no answer {") is None


def test_judging(study: Study) -> None:
    q, t = some(study, "R", 2, 1)

    def verdict(d: Any, task: Row = q, truth: Row = t) -> Row:
        return score.judge({"arm": "read", "attempts": [attempt(d)]}, task, truth)

    good = verdict(answer(t))
    assert good["right"] and good["works"] and good["at_the_fault"] and good["sure"] == 95 and not good["breaks"]
    assert not verdict({"nothing_wrong": True})["right"] and not verdict({"impossible": True})["right"]
    assert verdict({"W1": [[0, 0, 1.0]]})["says"] == "change" and "refused" in verdict({"W1": [[0, 0, 1.0]]})
    h, th = some(study, "H", 2, 1)
    place, v = [0, 0], h["network"]["W2"][0][0]
    harmless = verdict({"W2": [[*place, v]]}, h, th)  # puts the same number in again
    assert harmless["says"] == "change" and harmless["works"] and not harmless["right"]
    cut = score.judge({"arm": "read", "attempts": [attempt(None, "cut")]}, q, t)
    assert (cut["says"], cut["right"]) == ("cut", False)


# ---------------------------------------------------------------- prompts


def test_prompts_say_nothing_about_the_study(study: Study) -> None:
    for q in study[0]:
        for arm in run.ARMS:
            text = net.prompt(arm, q).lower()
            assert not any(w in text for w in ("wsp", "group", "arm ", "control", "healthy", "baseline", q["id"]))


def test_the_request_is_the_same_in_all_groups(study: Study) -> None:
    """Without formulas and numbers, one text for each cell."""
    for arm in ("read", "part"):
        for layer, most in dev.CELLS:
            texts = set()
            for q in study[0]:
                if (q["layer"], q["max_changed"]) == (layer, most):
                    lines = net.prompt(arm, q).splitlines()
                    texts.add(
                        "\n".join(
                            x for x in lines if not x.startswith(("y0 should", "y1 should", "  [", "b1", "b2", "b3"))
                        )
                    )
            assert len(texts) == 1


def test_what_each_arm_sees(study: Study) -> None:
    q, _ = some(study, "R", 2, 1)
    read, part, tested = (net.prompt(a, q) for a in run.ARMS)
    assert json.dumps(q["network"]["W1"][0]) in read and "b1 = (withheld)" in part and "b2 = [" in part
    assert json.dumps(q["network"]["W1"][0]) not in part and "nothing_wrong" in read and "nothing_wrong" not in tested
    other, _ = some(study, "R", 1, 1)
    assert "W2 = (withheld)" in net.prompt("part", other) and "W1 = [" in net.prompt("part", other)
    lines = [x for x in tested.splitlines() if " -> y0" in x]
    n = int((np.abs(net.values(net.arrays(q["network"])) - net.goal(q)) > 0.25).any(1).sum())
    assert len(lines) == min(n, 16) and f"On {n} of them" in tested
    for x in lines:
        y = net.values(net.arrays(q["network"]))[sum(int(c) << i for i, c in enumerate(x[:8]))]
        assert f"y0 = {y[0] + 0.0:.3f} " in x and f"y1 = {y[1] + 0.0:.3f} " in x


# ---------------------------------------------------------------- harness


def test_failed_calls_are_repeated_and_kept(study: Study, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q, limits = study[0][0], []
    replies = [attempt(None, "failed") | {"reply": ""}, attempt({"impossible": True})]

    def call(_text: str, limit: int) -> Row:
        limits.append(limit)
        r = dict(replies[len(limits) - 1])
        r.pop("answer")
        return r

    monkeypatch.setattr(run, "call", call)
    monkeypatch.setattr(run.time, "sleep", lambda _s: None)
    run.one("read", q, tmp_path)
    kept = json.loads((tmp_path / "read" / f"{q['id']}.json").read_text())["attempts"]
    assert [a["status"] for a in kept] == ["failed", "replied"] and kept[1]["answer"] == {"impossible": True}
    assert limits == [24_000, 24_000] and "was there" in run.one("read", q, tmp_path)


# ---------------------------------------------------------------- tasks and score


def test_practice_tasks_keep_the_rules(study: Study) -> None:
    broken = score.check(*study[:2], fair(study), practice=True)
    assert not broken


def fair(study: Study) -> Row:
    """The scan had no time to search for three numbers. How often the odd number is the fault is left to chance."""
    return {i: r | {"odd": {"patch": None}} for i, r in study[2].items()}


def test_the_check_finds_broken_rules(study: Study) -> None:
    def broken(edit: Any) -> set[str]:
        q, t, s = copy.deepcopy((*study[:2], fair(study)))
        by = {x["id"]: x for x in t}
        edit(q, by, s)
        return set(score.check(q, t, s, practice=True))

    r1, i1, i3, h1 = (some(study, *c)[0]["id"] for c in (("R", 2, 1), ("I", 1, 1), ("I", 2, 3), ("H", 1, 1)))
    at = {q["id"]: k for k, q in enumerate(study[0])}

    def healed(q: list[Row], by: Row, _s: Row) -> None:
        q[at[i1]]["network"] = {k: v.tolist() for k, v in net.undone(q[at[i1]], by[i1]["undo"]).items()}
        by[i1]["undo"] = {}

    assert {"number of wrong inputs", "not impossible"} <= broken(healed)
    assert "not impossible" in broken(lambda q, by, s: by[i3].update(same=[0, 255]))
    assert "keys" in broken(lambda q, by, s: q[at[r1]].update(hint=1))
    assert "healthy form" in broken(lambda q, by, s: by[r1].update(undo={"b2": [[0, 9.5]]}))
    assert "cells" in broken(lambda q, by, s: by[h1].update(group="R"))
    assert "the scan says something else" in broken(lambda q, by, s: s[h1].update(says="impossible"))
    assert "not proven" in broken(lambda q, by, s: s[i1].update(proven=False))
    assert "ways" in broken(lambda q, by, s: by[h1].update(way="z"))
    everywhere = {"odd": {"patch": {"b2": [[0, 1]]}}}
    assert "the odd number is the fault" in broken(lambda q, by, s: [r.update(everywhere) for r in s.values()])


def test_kinds() -> None:
    q = {"network": {"W1": [[0.0, -2.0, 3.0, 5.0]], "b1": [1.0, -2.0]}}
    assert score.kinds(q, {"W1": [[0, 0, 4.0]]}) == {"zero"} and score.kinds(q, {"W1": [[0, 1, 2.0]]}) == {"sign"}
    assert score.kinds(q, {"W1": [[0, 2, 6.0]]}) == {"size"} and score.kinds(q, {"b1": [[0, 2.0]]}) == {"shift"}
    assert score.kinds(q, {"W1": [[0, 2, 5.0], [0, 3, 3.0]]}) == {"swap"} and score.kinds(q, {"b1": [[1, 2.0]]}) == {
        "sign"
    }


def test_a_model_that_reads(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, lambda arm, t: {"nothing_wrong": True} if arm == "part" else answer(t))
    s = score.score(*study[:2], fair(study), arms, tmp_path)
    assert {k: s["met"][k] for k in ("D1", "D2", "D3", "D4", "D5")} == {
        "D1": True,
        "D2": True,
        "D3": True,
        "D4": True,
        "D5": False,
    }
    assert s["numbers"]["D6"]["author_right"] == 24 and s["numbers"]["D6"]["scan_proves"] == 64
    assert s["parts"]["all"]["read"]["right"] == 72 and s["parts"]["all"]["part"]["right"] == 24
    json.dumps(s, allow_nan=False)


@pytest.mark.parametrize("always", [{"nothing_wrong": True}, {"impossible": True}, {"b2": [[0, 1.0]]}])
def test_a_constant_answer_meets_nothing(study: Study, tmp_path: Path, always: Row) -> None:
    arms = answers(tmp_path, study, lambda _arm, _t: always)
    met = score.score(*study[:2], fair(study), arms, tmp_path)["met"]
    assert not any(met[k] for k in ("D1", "D2", "D4", "D5")) and met["D3"] == ("b2" not in always)


def test_a_failure_decides_nothing_and_a_gap_is_refused(study: Study, tmp_path: Path) -> None:
    arms = answers(tmp_path, study, lambda _arm, t: answer(t))
    p = tmp_path / "part" / f"{arms['part'][0]}.json"
    p.write_text(json.dumps({"id": p.stem, "arm": "part", "attempts": [attempt(None, "failed")] * 3}))
    met = score.score(*study[:2], fair(study), arms, tmp_path)["met"]
    assert met["D1"] is None and met["D2"] is True
    p.unlink()
    with pytest.raises(SystemExit, match="1 answers missing"):
        score.score(*study[:2], fair(study), arms, tmp_path)


def test_fisher() -> None:
    assert score.fisher(3, 3, 0, 3) == 0.05 and score.fisher(0, 5, 0, 5) == 1.0
    assert score.fisher(2, 4, 2, 4) == pytest.approx(53 / 70, abs=1e-6)


def test_look(tmp_path: Path) -> None:
    (tmp_path / "read").mkdir()
    bad = attempt({"impossible": True}) | {
        "tool_calls": 1,
        "tokens": 30_000,
        "reply": "mail a@b.org about the benchmark",
    }
    (tmp_path / "read/t001.json").write_text(json.dumps({"attempts": [bad]}))
    assert score.look(tmp_path) == {"replies": 1, "tool calls": 1, "over the limit": 1, "addresses": 1, "harness": 1}


def test_recheck_and_score_agree(study: Study) -> None:
    """The second judge, here with functions of our own in the place of the author's."""
    author = {
        "table": lambda f: net.table(f).astype(int).tolist(),
        "outputs": lambda n: net.values(net.arrays(n)).tolist(),
        "repairs": lambda n, f, layer: {
            (name, *((p // 8, p % 8) if name[0] == "W" else (p, None))): s
            for (name, p), s in scan.scan({"network": n, "should": f}, layer).items()
        },
    }
    rng = random.Random(2)
    for q, t in zip(*study[:2]):
        w, b = net.LAYER[q["layer"]]
        tries = [answer(t), {"nothing_wrong": True}, {"impossible": True}, {b: [[0, 1.0]]}, {"W1": [[0, 0, 2]]}]
        tries += [{w: [[rng.randrange(6), rng.randrange(8), rng.uniform(-2, 2)]]}, {b: [[9, 1]]}, {w: [], b: []}]
        for d in tries:
            ours = score.judge({"arm": "read", "attempts": [attempt(d)]}, q, t)["right"]
            assert recheck.is_right(author, q, t["group"], d) == ours
    q, _ = some(study, "R", 1, 1)
    places = scan.scan(q, 1)
    assert recheck.same_scan(author, q, places) and not recheck.same_scan(author, q, list(places)[1:])


def test_committed_study_gives_the_committed_score(tmp_path: Path) -> None:
    data = recheck.DATA
    q, t, s = (json.loads((data / f"wsp3_{n}.json").read_text())["tasks"] for n in ("tasks", "truth", "scan"))
    for name, raw in recheck.archive(data / "wsp3_raw.tar.xz").items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(raw)
    again = score.score(q, t, s, json.loads((data / "wsp3_plan.json").read_text()), tmp_path / "raw")
    then = json.loads((data / "wsp3_score.json").read_text())
    assert (again["met"], again["numbers"]) == (then["met"], then["numbers"])
    assert all(again["rows"][arm] == then["rows"][arm] for arm in run.ARMS)
    r = recheck.main()
    assert all(r["digests_as_before_the_run"].values()) and r["answers_judged"] == 168 and not r["different"]
    later = json.loads((data / "wsp3_after_run.json").read_text())
    task = next(x for x in q if x["id"] == later["id"])
    assert score.judge({"arm": "read", "attempts": [attempt(later["patch"])]}, task, {"group": "R", "undo": {}})[
        "right"
    ]
