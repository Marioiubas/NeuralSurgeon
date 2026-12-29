"""Two processes doing the same thing at the same moment, step by step in two threads."""

import json
import threading

import torch

import neuralsurgeon as ns
from neuralsurgeon import analysis
from neuralsurgeon.tune import Registry, adapters


def test_two_analyses_at_once_leave_whole_findings(tmp_path, monkeypatch):
    """The first has written its file and not renamed it yet, when the second is halfway through writing."""
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 1)
    o = torch.optim.SGD(m.parameters(), lr=0.01)
    with ns.inspect(m, o, run="r", runs_dir=tmp_path, verbose=False, analyze=False):
        for k in range(20):
            o.zero_grad()
            (m(torch.ones(2, 4)).mean() * (float("nan") if k == 15 else 1.0)).backward()
            o.step()
    file, write = tmp_path / "r" / "findings.json", analysis.atomic_write
    halfway, go_on = threading.Event(), threading.Event()

    def second(path, content):
        def slowly(tmp):
            tmp.write_text("[")
            halfway.set()
            assert go_on.wait(30)
            content(tmp)

        write(path, slowly)

    other = threading.Thread(target=ns.analyze, args=(tmp_path / "r",))

    def first(path, content):
        def then_the_second_starts(tmp):
            content(tmp)
            monkeypatch.setattr(analysis, "atomic_write", second)
            other.start()
            assert halfway.wait(30)

        write(path, then_the_second_starts)

    monkeypatch.setattr(analysis, "atomic_write", first)
    try:
        want = ns.analyze(tmp_path / "r")
        assert want and json.loads(file.read_text()) == want
    finally:
        go_on.set()
        other.join(30)
    assert json.loads(file.read_text()) == want
    assert not list(file.parent.glob("*.tmp"))


def test_one_adapter_registered_at_once_under_two_names_is_whole(tmp_path, monkeypatch):
    """The second starts when the first has copied one file, and has to wait."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / adapters.META_FILE).write_text(json.dumps({"base_id": "bm_0"}))
    root, copy, records = tmp_path / "home", adapters.shutil.copy2, {}

    def register(name):
        records[name] = adapters.register(adapter, name=name, registry=Registry(root))

    other = threading.Thread(target=register, args=("b",))

    def copy2(src, dst):
        copy(src, dst)
        if other.ident is None:
            other.start()
            other.join(1.0)  # long enough to do its harm, if nothing holds it back

    monkeypatch.setattr(adapters.shutil, "copy2", copy2)
    register("a")
    other.join(30)
    assert records["a"] == records["b"]  # one adapter, one record
    files = {f.name: f.read_bytes() for f in adapter.iterdir()}
    kept = tmp_path / "home" / "registry" / "adapter_files" / records["a"]["id"]
    assert {f.name: f.read_bytes() for f in kept.iterdir()} == files
