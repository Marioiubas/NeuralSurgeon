"""The stable names in docs/public_api.json keep working (docs/STABILITY.md)."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

import neuralsurgeon as ns

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("api_contract", ROOT / "tools" / "api_contract.py")
api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api)

RECORDED = json.loads((ROOT / "docs" / "public_api.json").read_text())


def test_nothing_stable_is_broken():
    assert api.breaks(RECORDED, api.contract()) == [], "see docs/STABILITY.md"


def test_additions_are_recorded():
    assert api.contract() == RECORDED, "run: python tools/api_contract.py --update"


def test_every_public_name_has_a_status():
    named = [*api.STABLE, *api.EXPERIMENTAL, *api.INTERNAL]
    assert sorted(named) == sorted(ns.__all__), "a new public name is stable or experimental: say which in the tool"


def test_stable_attributes_exist(tmp_path):
    import torch

    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with ns.inspect(model, optimizer=opt, runs_dir=tmp_path, verbose=False) as s:
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        objects = {"Session": s}
    objects["Run"] = ns.open(s.path)
    for cls, names in api.ATTRIBUTES.items():
        for n in names:
            assert hasattr(objects[cls], n), f"{cls}.{n}"


def _gone(c):
    del c["stable"]["analyze"]


def _parameter_gone(c):
    c["stable"]["diff"]["params"].pop()


def _needs_value(c):
    del c["stable"]["analyze"]["params"][1]["default"]


def _new_needs_value(c):
    c["stable"]["analyze"]["params"].append({"name": "x", "kind": "keyword_only"})


def _default(c):
    c["stable"]["Session"]["params"][-1]["default"] = "0"


def _order(c):
    p = c["stable"]["Run"]["methods"]["series"]
    p[0], p[1] = p[1], p[0]


def _inserted(c):
    p = {"name": "x", "kind": "positional_or_keyword", "default": "None"}
    c["stable"]["Run"]["methods"]["series"].insert(1, p)


def _keyword_only(c):
    c["stable"]["Run"]["methods"]["series"][1]["kind"] = "keyword_only"


def _method(c):
    del c["stable"]["Run"]["methods"]["scalar"]


def _field(c):
    c["stable"]["Finding"]["fields"].remove("evidence")


def _returned_field(c):
    c["returned"]["store.TensorInfo"]["fields"].remove("dtype")


def _base(c):
    c["stable"]["UnsupportedFormatError"]["bases"].remove("ValueError")


def _detector(c):
    c["detectors"].remove("nonfinite")


@pytest.mark.parametrize(
    "change",
    [
        _gone,
        _parameter_gone,
        _needs_value,
        _new_needs_value,
        _default,
        _order,
        _inserted,
        _keyword_only,
        _method,
        _field,
        _returned_field,
        _base,
        _detector,
    ],
    ids=lambda f: f.__name__.strip("_"),
)
def test_breaks_are_seen(change):
    new = copy.deepcopy(RECORDED)
    change(new)
    assert api.breaks(RECORDED, new)


def test_additions_are_no_break():
    new = copy.deepcopy(RECORDED)
    new["stable"]["more"] = {"type": "function", "params": []}
    new["stable"]["analyze"]["params"].append({"name": "x", "kind": "keyword_only", "default": "None"})
    new["stable"]["Finding"]["fields"].append("x")
    new["detectors"].append("x")
    assert api.breaks(RECORDED, new) == []


def test_update_refuses_a_break(tmp_path, monkeypatch, capsys):
    old = copy.deepcopy(RECORDED)
    old["stable"]["was_here"] = {"type": "function", "params": []}
    file = tmp_path / "public_api.json"
    file.write_text(json.dumps(old))
    monkeypatch.setattr(api, "OUT", file)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "contract", lambda: RECORDED)
    assert api.main(["--check"]) == 1
    assert api.main(["--update"]) == 1
    assert json.loads(file.read_text()) == old
    assert api.main(["--update", "--accept-break"]) == 0
    assert json.loads(file.read_text()) == RECORDED
    assert "was_here is gone" in capsys.readouterr().err
