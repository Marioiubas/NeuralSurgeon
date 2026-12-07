"""The command line, called in-process."""

import json

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.cli import main
from neuralsurgeon.zoo import _data, mlp, run_case


@pytest.fixture(scope="module")
def dead(tmp_path_factory):
    path, _ = run_case("dead_relu", runs_dir=tmp_path_factory.mktemp("runs"), steps=40)
    return path


@pytest.fixture(scope="module")
def snapped(tmp_path_factory):
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    x, y = _data()
    with ns.inspect(m, opt, runs_dir=tmp_path_factory.mktemp("runs"), run="s", snapshot_every=10, verbose=False) as s:
        for i in range(21):
            loss = F.cross_entropy(m(x[:64]), y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return s.path


def test_analyze_exit_codes_and_json(dead, capsys):
    assert main(["analyze", str(dead)]) == 0  # --fail-on never by default
    assert "dead" in capsys.readouterr().out.lower()
    assert main(["analyze", str(dead), "--fail-on", "warning"]) == 1
    capsys.readouterr()
    assert main(["analyze", str(dead), "--json"]) == 0
    findings = json.loads(capsys.readouterr().out)
    assert any(f["detector"] == "dead_units" for f in findings)


def test_ls(dead, capsys):
    main(["ls", str(dead.parent)])
    out = capsys.readouterr().out
    assert str(dead) in out and "errors=" in out


def test_diff_text_and_json(snapped, capsys):
    assert main(["diff", f"{snapped}@10", f"{snapped}@20", "--top", "3"]) == 0
    text = capsys.readouterr().out
    assert "0.weight" in text or "2.weight" in text
    assert main(["diff", f"{snapped}@10", f"{snapped}@20", "--json"]) == 0
    full = json.loads(capsys.readouterr().out)
    weights = [p for p in full["params"] if p["name"].endswith("weight")]
    assert weights and all(p["update_eff_rank"] is not None for p in weights)
    assert main(["diff", f"{snapped}@10", f"{snapped}@20", "--json", "--no-spectral"]) == 0
    fast = json.loads(capsys.readouterr().out)
    assert fast["params"] and all(p["update_eff_rank"] is None for p in fast["params"])


def test_surgery_cli_errors_and_queueing(snapped, capsys):
    assert main(["surgery", str(snapped)]) == 1  # the run has finished
    assert "not running" in capsys.readouterr().out
    assert main(["surgery", str(snapped), "explode"]) == 2
    assert "unknown operation" in capsys.readouterr().err
    assert main(["surgery", str(snapped), "lr", "value"]) == 2  # not key=value
    capsys.readouterr()
    assert main(["surgery", str(snapped), "lr", "value=1e-3", "--no-wait"]) == 0
    io = capsys.readouterr()
    assert "queued" in io.out and "inbox" in io.err
    assert len(list((snapped / "control" / "inbox").glob("*.json"))) == 1


def test_version_and_one_line_errors(tmp_path, capsys, monkeypatch):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and ns.__version__ in capsys.readouterr().out

    assert main(["analyze", str(tmp_path / "missing")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("neuralsurgeon analyze: error: not a NeuralSurgeon run") and "Traceback" not in err
    assert main(["diff", str(tmp_path / "a.pt"), str(tmp_path / "b.pt")]) == 2
    assert "No such file" in capsys.readouterr().err

    monkeypatch.setenv("NEURALSURGEON_DEBUG", "1")
    with pytest.raises(FileNotFoundError):
        main(["analyze", str(tmp_path / "missing")])


def test_findings_text_is_actionable():
    from neuralsurgeon.analysis import format_findings, surgery_command

    f = {
        "detector": "update_ratio",
        "severity": "warning",
        "title": "Updates are too large",
        "summary": "Update/weight ratio is 0.3. That is far above 1e-3.",
        "step": 12,
        "location": "fc.weight",
        "fixes": ["Lower the learning rate"],
        "actions": [{"label": "x", "command": {"op": "lr_scale", "value": 0.1, "params": ["fc.weight", "b"]}}],
    }
    text = format_findings([f], run="runs/my run")
    assert "[update_ratio]" in text and "Update/weight ratio is 0.3." in text and "far above" not in text
    assert "live: neuralsurgeon surgery 'runs/my run' lr_scale value=0.1 params=fc.weight,b" in text
    assert "expect=['update_ratio']" in text
    assert "live:" not in format_findings([f])  # no run path, no command
    assert surgery_command("r", {"op": "fp32", "module": "a b"}) == "neuralsurgeon surgery r fp32 'module=a b'"


def test_surgery_args_keep_module_names_as_strings():
    from neuralsurgeon.surgery import parse_args

    assert parse_args(["module=3", "value=0.1", "params=a,b"]) == {"module": "3", "value": 0.1, "params": ["a", "b"]}


def test_ls_and_open_explain_an_empty_root(tmp_path, capsys, monkeypatch):
    missing = tmp_path / "nope"
    assert main(["ls", str(missing)]) == 1
    err = capsys.readouterr().err
    assert str(missing.resolve()) in err and "does not exist" in err and "<output_dir>/neuralsurgeon" in err

    import neuralsurgeon.server as server

    served = {}
    monkeypatch.setattr(server, "serve", lambda path, **kw: served.update(path=path))
    assert main(["open", str(tmp_path), "--no-browser"]) == 0
    assert "has no runs" in capsys.readouterr().err and served["path"] == str(tmp_path)


def test_open_reports_a_busy_port(tmp_path, capsys):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert main(["open", str(tmp_path), "--no-browser", "--port", str(port)]) == 1
    err = capsys.readouterr().err
    assert "already in use" in err and "--port 0" in err
