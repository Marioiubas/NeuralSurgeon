import subprocess
import sys
from pathlib import Path

import pytest

from neuralsurgeon.server import App
from neuralsurgeon.zoo import run_case

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def zoo_runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    run_case("dead_relu", runs_dir=d / "zoo", steps=60)
    run_case("healthy", runs_dir=d / "zoo", steps=60)
    return d


def test_api(zoo_runs):
    app = App(zoo_runs)
    runs = app.runs({})
    assert {r["id"] for r in runs} == {"zoo/zoo-dead_relu", "zoo/zoo-healthy"}
    dead = next(r for r in runs if r["id"] == "zoo/zoo-dead_relu")
    assert dead["counts"]["error"] >= 1

    data = app.run({"id": "zoo/zoo-dead_relu"})
    assert data["findings"] and data["kinds"]["act"] == 9
    hm = app.heatmap({"id": "zoo/zoo-dead_relu", "kind": "act", "stat": "dead_frac", "cols": "20"})
    assert len(hm["values"]) == 9 and len(hm["steps"]) == 20 and not hm["log"]
    hm = app.heatmap({"id": "zoo/zoo-dead_relu", "kind": "grad", "stat": "rms"})
    assert hm["log"] and len(hm["steps"]) == 60
    t = data["tensors"][0]["id"]
    assert len(app.series({"id": "zoo/zoo-dead_relu", "tensor": str(t), "stat": "rms"})["steps"]) == 60


def test_api_rejects_paths_outside_root(zoo_runs):
    with pytest.raises(PermissionError):
        App(zoo_runs / "zoo").run({"id": "../../etc"})


def _cli(*args, cwd):
    return subprocess.run(
        [sys.executable, "-m", "neuralsurgeon.cli", *args], cwd=cwd, capture_output=True, text=True, timeout=300
    )


def test_check_fails_on_buggy_script(tmp_path):
    p = _cli("check", str(ROOT / "examples" / "buggy_train.py"), "--steps", "60", "--quiet", cwd=tmp_path)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "eval mode" in p.stdout
    assert "60 steps recorded" in p.stdout


def test_check_passes_on_healthy_script(tmp_path):
    script = tmp_path / "ok.py"
    script.write_text(
        "import torch, torch.nn.functional as F\n"
        "torch.manual_seed(0)\n"
        "m = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 2))\n"
        "opt = torch.optim.Adam(m.parameters(), 1e-3)\n"
        "x = torch.randn(256, 8); y = (x.sum(1) > 0).long()\n"
        "for i in range(500):\n"
        "    b = slice((i * 32) % 256, (i * 32) % 256 + 32)\n"
        "    loss = F.cross_entropy(m(x[b]), y[b])\n"
        "    opt.zero_grad(); loss.backward(); opt.step()\n"
    )
    p = _cli("check", str(script), "--steps", "80", "--quiet", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr


def test_analyze_cli(zoo_runs):
    p = _cli("analyze", str(zoo_runs / "zoo" / "zoo-dead_relu"), "--fail-on", "error", cwd=zoo_runs)
    assert p.returncode == 1 and "dead" in p.stdout


def test_server_token(zoo_runs):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    from neuralsurgeon.server import App, make_handler

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(zoo_runs), token="s3cret"))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def req(method, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body=b"{}" if method == "POST" else None, headers=headers or {})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    try:
        assert req("GET", "/api/runs")[0] == 401
        assert req("GET", "/api/runs?token=wrong")[0] == 401
        assert req("GET", "/api/runs?token=s3cret")[0] == 200
        assert req("GET", "/api/runs", {"Authorization": "Token s3cret"})[0] == 200
        assert req("GET", "/")[0] == 200  # the page itself holds no data
        code, h, _ = req("GET", "/?token=s3cret&x=1")
        assert code == 302 and h["Location"] == "/?x=1"
        cookie = h["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in h["Set-Cookie"] and "SameSite=Strict" in h["Set-Cookie"]
        assert req("GET", "/api/runs", {"Cookie": cookie})[0] == 200
        hdr = {"X-NeuralSurgeon": "1", "Content-Type": "application/json"}
        assert req("POST", "/api/surgery", hdr)[0] == 401
        assert req("POST", "/api/surgery", {**hdr, "Cookie": cookie})[0] == 400  # authorized; empty body
        assert req("POST", "/api/surgery", {"Cookie": cookie})[0] == 403  # no custom header
    finally:
        httpd.shutdown()
        httpd.server_close()


def _ts_interfaces() -> dict[str, tuple[set[str], set[str]]]:
    """{interface: (required keys, optional keys)} from ui/src/api.ts."""
    import re

    src = (ROOT / "ui" / "src" / "api.ts").read_text()
    out = {}
    for name, body in re.findall(r"export interface (\w+) \{\n(.*?)\n\}", src, re.S):
        req, opt = set(), set()
        for key, q in re.findall(r"^  (\w+)(\??):", body, re.M):
            (opt if q else req).add(key)
        out[name] = (req, opt)
    return out


def test_ui_contract_matches_server(zoo_runs):
    """The JSON the server sends has the keys the UI's types declare."""
    ts = _ts_interfaces()
    assert {"RunSummary", "RunData", "Finding", "TensorInfo", "Heatmap", "Hist"} <= set(ts)
    assert "live" in ts["RunData"][0] and "actions" in ts["Finding"][1]  # the parser sees both kinds
    app = App(zoo_runs)

    def check(iface, obj):
        req, opt = ts[iface]
        keys = set(obj)
        assert req <= keys, f"{iface}: server omits {sorted(req - keys)}"
        assert keys <= req | opt, f"{iface}: server sends undeclared {sorted(keys - req - opt)}"

    runs = app.runs({})
    for r in runs:
        check("RunSummary", r)
    data = app.run({"id": "zoo/zoo-dead_relu"})
    check("RunData", data)
    for f in data["findings"]:
        check("Finding", f)
    for t in data["tensors"]:
        check("TensorInfo", t)
    for s in data["scalars"].values():
        check("Series", s)
    check("Heatmap", app.heatmap({"id": "zoo/zoo-dead_relu", "kind": "act", "stat": "dead_frac"}))
    tid = data["tensors"][0]["id"]
    check("Hist", app.hist({"id": "zoo/zoo-dead_relu", "tensor": str(tid)}))
