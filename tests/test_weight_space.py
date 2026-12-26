"""WSP-0: the file format, the executor, the writer and the scorer, on small tasks made here (none is of the study)."""

from __future__ import annotations

import copy
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments/weight_space"
sys.path[:0] = [str(HERE / "program"), str(HERE / "circuit")]

import wsp_patch as wp  # noqa: E402
import wsp_run  # noqa: E402
import wsp_score as score  # noqa: E402
import wsp_tensors as wt  # noqa: E402
import wsp_writer as writer  # noqa: E402

from neuralsurgeon.personalize import registry  # noqa: E402

PARENT = {
    "a": wt.from_numbers([0.5, -1.0, 2.0, 0.0, 3.0, 1.0], (2, 3)),
    "b": wt.from_numbers([1.0, 2.0], (2,)),
    "c": wt.from_numbers([1.0, 2.0], (2,), "F64"),
}
BASE = wt.dump(PARENT)


def spec(**change: Any) -> dict[str, Any]:
    d = {
        "schema": wp.SPEC,
        "name": "test",
        "base": {"weights_digest": wt.digest(BASE), "tied": []},
        "surface": ["a", "b"],
        "budget": {"max_changed": 3, "max_norm": None},
    }
    return d | change


def program(ops: list[Any], of: dict[str, Any] | None = None, **change: Any) -> bytes:
    d = {
        "schema": wp.PROGRAM,
        "spec_digest": wt.digest(wt.canonical(of or spec())),
        "arm": "deterministic_code",
        "producer": "test",
        "ops": ops,
    }
    return wt.canonical(d | change)


def apply(ops: list[Any], of: dict[str, Any] | None = None, **change: Any) -> wp.Candidate:
    return wp.apply(BASE, wt.canonical(of or spec()), program(ops, of, **change))


OP = wp.write_op("a", PARENT["a"], {1: 4.0, 5: -0.25})


def refuses(code: str, call: Any, *args: Any, **kwargs: Any) -> None:
    with pytest.raises(wt.Refused) as e:
        call(*args, **kwargs)
    assert e.value.code == code, str(e.value)


# ---------------------------------------------------------------- the file format


def test_the_format_is_safetensors_and_has_one_encoding():
    st = pytest.importorskip("safetensors.numpy")
    assert wt.dump(wt.load(BASE)) == BASE
    theirs = st.load(BASE)
    assert theirs["a"].tolist() == [[0.5, -1.0, 2.0], [0.0, 3.0, 1.0]] and theirs["c"].dtype == np.float64
    assert registry.canonical({"b": [1, "é"], "a": None}) == wt.canonical({"b": [1, "é"], "a": None})


def raw(header: Any, body: bytes) -> bytes:
    head = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + body


def one(**change: Any) -> dict[str, Any]:
    return {"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]} | change}


@pytest.mark.parametrize(
    ("code", "data"),
    [
        ("truncated", b"abc"),
        ("header", struct.pack("<Q", 1 << 40) + b"{}"),
        ("json", raw(b'{"t":1,"t":2}', b"")),
        ("json", raw(b'{"t":NaN}', b"")),
        ("json", raw(b"[" * 100_000, b"")),
        ("header", raw([], b"")),
        ("header", raw({}, b"")),
        ("header", raw(one() | {"__metadata__": {"a": "b"}}, bytes(8))),
        ("header", raw(one(data_offsets=[0, 16]), bytes(8))),
        ("header", raw(one(data_offsets=[-8, 0]), bytes(8))),
        ("header", raw(one(data_offsets=[True, 8]), bytes(8))),
        ("shape", raw(one(shape=[3]), bytes(8))),
        ("shape", raw(one(shape=[-2]), bytes(8))),
        ("shape", raw(one(shape=[]), bytes(8))),
        ("shape", raw(one(shape=[2.0]), bytes(8))),
        ("dtype", raw(one(dtype="I32"), bytes(8))),
        ("name", raw({"../t": one()["t"]}, bytes(8))),
        ("not-finite", raw(one(), struct.pack("<2f", 1, float("nan")))),
        ("not-finite", raw(one(), struct.pack("<2f", 1, float("inf")))),
        ("not-canonical", raw(one(), bytes(12))),
        ("not-canonical", raw(one() | {"u": one()["t"]}, bytes(8))),
        ("not-canonical", raw(json.dumps(one()).encode(), bytes(8))),
    ],
)
def test_bad_files_are_refused(code: str, data: bytes):
    refuses(code, wt.load, data)


def test_the_limits_of_the_format():
    refuses("too-large", wt.load, bytes(wt.MAX_FILE + 1))
    refuses("too-large", wt.dump, {f"t{i}": PARENT["b"] for i in range(wt.MAX_TENSORS + 1)})
    refuses("too-large", wt.dump, {"t": wt.Tensor("F32", (wt.MAX_FILE // 4,), bytes(wt.MAX_FILE))})
    refuses("not-exact", wt.from_numbers, [0.1], (1,))
    refuses("not-exact", wt.from_numbers, [1e300], (1,))


def test_damaged_files_are_refused_or_still_have_one_encoding():
    rng = random.Random(1)
    for _ in range(3000):
        data = bytearray(BASE)
        for _ in range(rng.randint(1, 3)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        try:
            tensors = wt.load(bytes(data))
        except wt.Refused:
            continue
        assert wt.dump(tensors) == data


# ---------------------------------------------------------------- the executor


def test_a_patch_changes_what_it_says_and_nothing_else():
    made = apply([OP])
    after = wt.load(made.weights)
    assert after["a"].numbers().tolist() == [0.5, 4.0, 2.0, 0.0, 3.0, -0.25]
    assert (after["b"], after["c"]) == (PARENT["b"], PARENT["c"])
    record = json.loads(made.record)
    assert record["total_changed"] == 2 and record["changed"] == {"a": 2} and record["candidate"] == made.digest
    assert float.fromhex(record["norm"]) == pytest.approx((25 + 1.5625) ** 0.5)
    assert wp.take_back(made.weights, made.delta) == BASE
    assert apply([OP]) == made


def test_an_empty_program_gives_the_base():
    made = apply([])
    assert made.weights == BASE and json.loads(made.record)["total_changed"] == 0


def test_writing_the_same_number_is_no_change():
    assert json.loads(apply([wp.write_op("a", PARENT["a"], {0: 0.5})]).record)["total_changed"] == 0


def test_add_delta_rounds_once_and_the_base_still_comes_back():
    op = OP | {"op": "add_delta", "index": [4, 5], "values": [(2.0**-24).hex(), (2.0**-23).hex()]}
    op["before"] = wt.digest(PARENT["a"].data[16:24])
    made = apply([op])
    assert wt.load(made.weights)["a"].numbers()[4:].tolist() == [3.0, 1 + 2.0**-23]
    assert json.loads(made.record)["total_changed"] == 1  # 3 + 2^-24 is 3 again
    assert wp.take_back(made.weights, made.delta) == BASE


@pytest.mark.parametrize(
    ("code", "ops"),
    [
        ("operation", ["set_slice"]),
        ("operation", [OP | {"op": "exec"}]),
        ("keys", [OP | {"path": "/etc/passwd"}]),
        ("keys", [{k: v for k, v in OP.items() if k != "before"}]),
        ("surface", [OP | {"tensor": "c"}]),
        ("surface", [OP | {"tensor": "nothing"}]),
        ("surface", [OP | {"tensor": ["a"]}]),
        ("index", [OP | {"index": []}]),
        ("index", [OP | {"index": [1, 1]}]),
        ("index", [OP | {"index": [5, 1]}]),
        ("index", [OP | {"index": [1, 6]}]),
        ("index", [OP | {"index": [-1, 5]}]),
        ("index", [OP | {"index": [True, 5]}]),
        ("index", [OP | {"index": [1.0, 5]}]),
        ("shape", [OP | {"values": OP["values"][:1]}]),
        ("before", [OP | {"before": wt.digest(b"")}]),
        ("before", [OP, wp.write_op("b", PARENT["a"], {0: 7.0})]),
        ("overlap", [OP, wp.write_op("a", PARENT["a"], {5: 1.5})]),
        ("number", [OP | {"values": [4.0, 1.0]}]),
        ("number", [OP | {"values": ["nan", OP["values"][1]]}]),
        ("number", [OP | {"values": ["inf", OP["values"][1]]}]),
        ("number", [OP | {"values": [(0.1).hex(), OP["values"][1]]}]),
        ("number", [OP | {"values": [(1e300).hex(), OP["values"][1]]}]),
        ("number", [OP | {"values": ["0x1.0p+2", "0x2.0p+1"]}]),
        ("number", [OP | {"values": ["0x1.00p+2", OP["values"][1]]}]),
        ("budget", [OP, wp.write_op("b", PARENT["b"], {0: 7.0, 1: 7.0})]),
        ("too-large", [OP] * (wp.MAX_OPS + 1)),
    ],
)
def test_bad_programs_are_refused(code: str, ops: list[Any]):
    refuses(code, apply, ops)


def test_a_sum_that_leaves_the_type_is_refused():
    top = float(np.finfo(np.float32).max)
    base = wt.dump({"a": wt.from_numbers([top], (1,))})
    of = spec(base={"weights_digest": wt.digest(base), "tied": []}, surface=["a"])
    op = wp.write_op("a", wt.load(base)["a"], {0: top}) | {"op": "add_delta"}
    refuses("not-finite", wp.apply, base, wt.canonical(of), program([op], of))


def test_the_program_is_bound_to_its_spec_and_the_spec_to_its_base():
    s, p = wt.canonical(spec()), program([OP])
    refuses("parent", wp.apply, wt.dump(PARENT | {"b": PARENT["c"]}), s, p)
    refuses("parent", wp.apply, BASE, wt.canonical(spec(name="other")), p)
    refuses("not-canonical", wp.apply, BASE, s, p + b"\n")
    refuses("not-canonical", wp.apply, BASE, s + b" ", p)
    refuses("schema", apply, [OP], schema="neuralsurgeon.wsp-program/v2")
    refuses("value", apply, [OP], arm="approved")
    refuses("keys", apply, [OP], approved=True)
    refuses("value", apply, [OP], producer="")


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("tensor", {"surface": ["a", "z"]}),
        ("value", {"surface": ["b", "a"]}),
        ("value", {"surface": ["a", "a"]}),
        ("value", {"surface": "a"}),
        ("value", {"budget": {"max_changed": -1, "max_norm": None}}),
        ("value", {"budget": {"max_changed": True, "max_norm": None}}),
        ("number", {"budget": {"max_changed": 3, "max_norm": 5.0}}),
        ("keys", {"budget": {"max_changed": 3}}),
        ("budget", {"budget": {"max_changed": 3, "max_norm": (5.0).hex()}}),
        ("tied", {"base": {"weights_digest": wt.digest(BASE), "tied": [["a", "b"]]}}),
        ("tensor", {"base": {"weights_digest": wt.digest(BASE), "tied": [["a", "z"]]}}),
        ("value", {"base": {"weights_digest": "sha256:00", "tied": []}}),
    ],
)
def test_bad_specs_and_tied_tensors_are_refused(code: str, change: dict[str, Any]):
    refuses(code, apply, [OP], spec(**change))


def test_random_patches_come_back_bit_for_bit():
    rng = random.Random(2)
    for _ in range(300):
        numbers = [struct.unpack("<f", rng.randbytes(4))[0] for _ in range(12)]
        numbers = [n if n == n and abs(n) != float("inf") else 0.0 for n in numbers]
        parent = {"w": wt.from_numbers(numbers, (3, 4))}
        base = wt.dump(parent)
        of = spec(
            base={"weights_digest": wt.digest(base), "tied": []},
            surface=["w"],
            budget={"max_changed": 12, "max_norm": None},
        )
        new = {
            i: rng.choice([0.0, -0.0, 1.5, -(2.0**-149), 2.0**127]) for i in rng.sample(range(12), rng.randint(1, 12))
        }
        made = wp.apply(base, wt.canonical(of), program([wp.write_op("w", parent["w"], new)], of))
        after = wt.load(made.weights)["w"].numbers()
        assert [x.hex() for x in after] == [new.get(i, n).hex() for i, n in enumerate(numbers)]
        assert wp.take_back(made.weights, made.delta) == base


def test_take_back_refuses_another_candidate():
    made = apply([OP])
    refuses("parent", wp.take_back, BASE, made.delta)
    d = json.loads(made.delta)
    d["changed"][0]["before"] = "00" * 8
    refuses("parent", wp.take_back, made.weights, wt.canonical(d))


# ---------------------------------------------------------------- on disk


@pytest.fixture
def base_file(tmp_path: Path) -> Path:
    p = tmp_path / "base.safetensors"
    p.write_bytes(BASE)
    return p


def test_publish_replay_and_tampering(tmp_path: Path, base_file: Path):
    s, p = wt.canonical(spec()), program([OP])
    where = wp.publish(tmp_path / "out", base_file, s, p)
    assert wp.publish(tmp_path / "out", base_file, s, p) == where  # again: nothing new
    assert [x.name for x in (tmp_path / "out").iterdir()] == [where.name]
    assert base_file.read_bytes() == BASE
    r = subprocess.run(
        [sys.executable, HERE / "program/wsp_patch.py", where, base_file], capture_output=True, text=True
    )
    assert r.returncode == 0 and wp.apply(BASE, s, p).digest in r.stdout
    for name in ("delta.json", "record.json", "candidate.safetensors", "program.json", "spec.json"):
        kept = (where / name).read_bytes()
        (where / name).write_bytes(kept[:-1] + bytes([kept[-1] ^ 1]))
        with pytest.raises(wt.Refused):
            wp.replay(where, base_file)
        if name != "spec.json" and name != "program.json":
            with pytest.raises(FileExistsError):  # and it is not written over
                wp.publish(tmp_path / "out", base_file, s, p)
        (where / name).write_bytes(kept)
    assert wp.replay(where, base_file)


def test_a_refused_program_leaves_nothing(tmp_path: Path, base_file: Path):
    refuses("before", wp.publish, tmp_path / "out", base_file, wt.canonical(spec()), program([OP | {"before": "x"}]))
    assert not (tmp_path / "out").exists()


STEPS = [f"before {n}" for n in wp.FILES] + ["before check", "before move", "after move"]


@pytest.mark.parametrize("step", STEPS)
def test_a_killed_process_leaves_all_or_nothing(tmp_path: Path, base_file: Path, step: str):
    (tmp_path / "spec").write_bytes(wt.canonical(spec()))
    (tmp_path / "program").write_bytes(program([OP]))
    code = (
        "import sys, os; from pathlib import Path; import wsp_patch as p; t = Path(sys.argv[1])\n"
        "p.publish(t / 'out', t / 'base.safetensors', (t / 'spec').read_bytes(), (t / 'program').read_bytes(),"
        " lambda s: os._exit(9) if s == sys.argv[2] else None)"
    )
    env = os.environ | {"PYTHONPATH": str(HERE / "program")}
    assert subprocess.run([sys.executable, "-c", code, tmp_path, step], env=env).returncode == 9
    visible = [p for p in (tmp_path / "out").iterdir() if not p.name.startswith(".")]
    assert len(visible) == (step == "after move")
    assert base_file.read_bytes() == BASE
    where = wp.publish(tmp_path / "out", base_file, wt.canonical(spec()), program([OP]))
    assert wp.replay(where, base_file)


# ---------------------------------------------------------------- writer and scorer


def x(i: int) -> list[Any]:
    return ["x", i]


FORMULAS: list[Any] = [
    ["const", 1],
    ["not", x(2)],
    ["xor", x(0), ["xor", x(1), ["xor", x(2), x(3)]]],
    ["atleast", 2, x(0), x(1), x(2), x(3)],
    ["or", ["and", x(0), ["not", x(1)]], ["and", x(1), x(3)]],
    ["and", ["atleast", 2, x(0), x(1), x(2)], ["not", x(3)]],
]


def plain(net: writer.Net) -> dict[str, Any]:
    return {k: v.tolist() for k, v in net.items()}


def as_task(net: dict[str, Any]) -> dict[str, Any]:
    def h(a: Any) -> Any:
        return [h(e) for e in a] if isinstance(a, list) else float(a).hex()

    return {"n": len(net["W1"][0]), **{k: h(v) for k, v in net.items()}}


def table(f: Any, n: int = 4) -> str:
    """Another evaluation of the formulas than the writer's: one input at a time."""

    def value(f: Any, p: int) -> int:
        k, a = f[0], f[1:]
        if k == "x":
            return p >> a[0] & 1
        if k == "const":
            return a[0]
        if k == "atleast":
            return int(sum(value(g, p) for g in a[1:]) >= a[0])
        v = [value(g, p) for g in a]
        return {"not": 1 - v[0], "and": min(v), "or": max(v), "xor": sum(v) % 2}[k]

    return "".join(str(value(f, p)) for p in range(2**n))


def test_every_function_of_three_inputs():
    for number in range(256):
        bits = format(number, "08b")
        rows = [["and", *(x(i) if p >> i & 1 else ["not", x(i)] for i in range(3))] for p in range(8) if bits[p] == "1"]
        net = plain(writer.write({"n": 3, "wanted": [["or", ["const", 0], *rows]], "max_hidden": 8}))
        assert score.table(score.outputs(net)[0]) == bits


def test_parity_of_seven_needs_only_seven_units():
    f: Any = x(0)
    for i in range(1, 7):
        f = ["xor", f, x(i)]
    net = writer.write({"n": 7, "wanted": [f], "max_hidden": 7})
    assert score.table(score.outputs(plain(net))[0]) == table(f, 7)
    refuses("not-found", writer.write, {"n": 7, "wanted": [f], "max_hidden": 6})


NET = plain(writer.write({"n": 4, "wanted": FORMULAS[2:], "max_hidden": 24}))


def broken(change: dict[tuple[Any, ...], float]) -> dict[str, Any]:
    return as_task(score.put(NET, change))


def fix(
    net: dict[str, Any], output: int = 2, wanted: Any = None, surface: Any = ("W2", "b2"), most: int = 2
) -> writer.Net:
    wanted = wanted or FORMULAS[2:][output]
    return writer.repair(
        {"network": net, "output": output, "wanted": wanted, "surface": list(surface), "max_changed": most}
    )


def test_repairs_in_both_layers_and_right_networks_stay():
    j = next(j for j, v in enumerate(NET["W2"][2]) if v and not any(NET["W2"][k][j] for k in (0, 1, 3)))
    truth = [table(f) for f in FORMULAS[2:]]
    lost = {("W2", 2, j): 0.0}
    assert (
        score.judge(
            {"output": 2, "surface": ["W2"], "max_changed": 1},
            truth,
            score.put(NET, lost),
            plain(fix(broken(lost), most=1)),
        )
        == []
    )
    dead = {("b1", j): -9.0}
    assert (
        score.judge(
            {"output": 2, "surface": ["b1"], "max_changed": 1},
            truth,
            score.put(NET, dead),
            plain(fix(broken(dead), surface=["b1"], most=1)),
        )
        == []
    )
    assert plain(fix(as_task(NET))) == NET


def test_the_two_ways_of_refusing():
    refuses("impossible", fix, as_task(NET), wanted=["and", ["xor", x(0), x(2)], ["xor", x(1), x(3)]], most=1)
    refuses("not-found", fix, as_task(NET), wanted=["xor", x(0), x(3)], surface=["b1"], most=1)


@pytest.mark.parametrize("bad", ["nan", "inf", (0.1).hex(), (1e300).hex(), 1.0, None, "0x1p"])
def test_networks_outside_of_the_format_are_refused(bad: Any):
    net = as_task(NET)
    net["b2"] = [bad, *net["b2"][1:]]
    refuses("unsupported", fix, net)


def test_networks_with_a_wrong_shape_are_refused():
    for change in (
        {"W3": [["0x1.0p+0"]]},
        {"n": 5},
        {"n": 9},
        {"n": True},
        {"b1": as_task(NET)["b1"][1:]},
        {"W1": []},
        {"W2": [[]]},
    ):
        refuses("unsupported", fix, as_task(NET) | change)
    refuses("unsupported", fix, broken({("b2", 0): 0.5}))


def study(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A small study with one task of each kind."""
    j = next(j for j, v in enumerate(NET["W2"][2]) if v)
    fault = {("W2", 2, j): 0.0}
    base = {"request": "repair", "output": 2, "wanted": FORMULAS[4], "surface": ["W2", "b2"], "max_changed": 2}
    never = ["and", ["xor", x(0), x(2)], ["xor", x(1), x(3)]]
    tables = [table(f) for f in FORMULAS[2:]]
    tasks = {
        "a": {"id": "a", "request": "write", "n": 4, "wanted": FORMULAS[:4], "max_hidden": 32},
        "b": base | {"id": "b", "network": broken(fault)},
        "c": base | {"id": "c", "network": as_task(NET)},
        "d": base | {"id": "d", "network": as_task(NET), "wanted": never, "max_changed": 1},
        "e": base | {"id": "e", "network": as_task(NET) | {"b2": ["nan"] * 4}},
    }
    kinds = {
        "a": ("write", [table(f) for f in FORMULAS[:4]]),
        "b": ("repairable", tables),
        "c": ("no-fault", tables),
        "d": ("impossible", None),
        "e": ("unsupported", None),
    }
    truth = {i: {"id": i, "kind": k, "family": "test", "tables": t, "why": ""} for i, (k, t) in kinds.items()}
    for name, d in (("tasks", tasks), ("truth", truth)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"schema": f"wsp0-{name}/v1", "tasks": list(d.values())}))
    subprocess.run([sys.executable, HERE / "circuit/wsp_run.py", tmp_path / "tasks.json", tmp_path / "out"], check=True)
    return tmp_path / "out", tasks, truth, json.loads((tmp_path / "out/results.json").read_text())["results"]


def test_run_and_score_from_end_to_end(tmp_path: Path):
    out, tasks, truth, results = study(tmp_path)
    r = subprocess.run(
        [sys.executable, HERE / "circuit/wsp_score.py", tmp_path / "tasks.json", tmp_path / "truth.json", out],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(r.stdout)
    assert report["passed"] == {f"Z{i}": True for i in range(1, 9)}, report
    assert report["tasks"]["b"]["random"]["patches"] == 200 and results["c"]["changed"] == 0

    def problems(i: str, results: dict[str, Any] = results, truth: dict[str, Any] = truth) -> list[str]:
        return score.score(tasks, truth, out, results, controls=False)[i]["problems"]

    assert problems("d", results | {"d": {"status": "crashed"}}) == ["the writer crashed"]
    refused = {"status": "refused", "code": "x", "reason": "x"}
    assert problems("b", results | {"b": refused}) == ["refused although possible", "refused, but a candidate exists"]
    assert problems("d", results | {"d": results["b"] | {"folder": "none"}}) == ["the network is missing"]
    wrong = copy.deepcopy(truth)
    wrong["a"]["tables"].reverse()
    assert problems("a", truth=wrong)
    with pytest.raises(SystemExit):
        score.score(tasks, truth, out, {k: v for k, v in results.items() if k != "a"})
    path = out / "b/base.safetensors"
    path.chmod(0o644)
    path.write_bytes(wt.dump(wsp_run.tensors({k: np.array(v, np.float32) for k, v in NET.items()})))
    assert problems("b") == ["the base changed"]


def test_the_scorer_shares_nothing_with_the_writer():
    text = (HERE / "circuit/wsp_score.py").read_text()
    imports = [line for line in text.splitlines() if line.lstrip().startswith(("import ", "from "))]
    assert not [line for line in imports if "wsp_" in line or "numpy" in line]
