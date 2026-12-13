import json
import subprocess
import sys
import threading
import time

import pytest
import torch
import torch.nn.functional as F

import neuralsurgeon as ns
from neuralsurgeon.zoo import _data, mlp, run_case


class Client:
    def __init__(self, root, *extra):
        self.p = subprocess.Popen(
            [sys.executable, "-m", "neuralsurgeon.cli", "mcp", str(root), *extra],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.n = 0

    def rpc(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            self.n += 1
            msg["id"] = self.n
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        if notify:
            return None
        reply = json.loads(self.p.stdout.readline())
        assert reply["id"] == self.n
        return reply

    def call(self, name, **args):
        res = self.rpc("tools/call", {"name": name, "arguments": args})["result"]
        text = res["content"][0]["text"]
        return (json.loads(text) if not res["isError"] else text), res["isError"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    run_case("dead_relu", runs_dir=d, steps=60)
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    x, y = _data()
    with ns.inspect(
        m, opt, run="snap", runs_dir=d, snapshot_every=10, keep_snapshots=10, config={"lr": 1e-2}, verbose=False
    ):
        for i in range(25):
            loss = F.cross_entropy(m(x[:64]), y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return d


def test_mcp_read_tools(root):
    c = Client(root)
    try:
        init = c.rpc(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
        )["result"]
        assert init["protocolVersion"] == "2025-06-18" and init["serverInfo"]["name"] == "neuralsurgeon"
        c.rpc("notifications/initialized", notify=True)
        names = {t["name"] for t in c.rpc("tools/list")["result"]["tools"]}
        assert "run_overview" in names and "surgery" not in names  # read-only by default

        runs, err = c.call("list_runs")
        ids = {r["id"] for r in runs}
        assert {"zoo-dead_relu", "snap"} <= ids

        ov, err = c.call("run_overview", run="zoo-dead_relu")
        assert not err and any(f["detector"] == "dead_units" for f in ov["findings"])
        assert ov["loss"]["steps"] == 60
        assert ov["memory"]["params"].endswith("B")  # measured at step 1 by default
        snap, err = c.call("run_overview", run="snap")
        assert not err and snap["meta"]["config"] == {"lr": 1e-2}  # the agent can see the training settings

        mem, err = c.call("memory_forecast", run="zoo-dead_relu", batch_sizes=[1024], budget="1GB")
        assert not err and mem["measured"]
        if hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"):  # activations measured
            assert mem["forecast"][-1]["batch"] == 1024
            assert mem["forecast"][-1]["fits"] and mem["max_batch"] > 1024

        fs, _ = c.call("get_findings", run="zoo-dead_relu", min_severity="warning")
        dead = next(f for f in fs if f["detector"] == "dead_units")
        assert dead["causes"] and dead["fixes"]

        ts, _ = c.call("list_tensors", run="zoo-dead_relu", kind="act")
        assert ts["total"] > 0
        name = ts["tensors"][0]["name"]
        s, err = c.call("get_series", run="zoo-dead_relu", tensor=name, kind="act", stat="dead_frac", max_points=10)
        assert not err and len(s["steps"]) <= 13  # 10 + extremes
        bad, err = c.call("get_series", run="zoo-dead_relu", tensor="no-such-layer")
        assert err and "list_tensors" in bad

        rk, _ = c.call("rank_tensors", run="zoo-dead_relu", kind="act", stat="dead_frac", n=3)
        assert len(rk["tensors"]) == 3 and rk["tensors"][0]["value"] >= rk["tensors"][-1]["value"]

        lo, _ = c.call("get_scalar", run="snap", key="loss")
        assert len(lo["steps"]) == 25
        d, err = c.call("diff_checkpoints", a="snap@10", b="snap@20", top=3)
        assert not err and len(d["params"]) == 3 and "summary" in d

        esc, err = c.call("run_overview", run="../../etc")
        assert err and "outside" in esc
        sg, err = c.call("surgery", run="snap", op="stop")
        assert err
        assert c.call("live_status", run="snap")[0] == {"running": False}
        assert c.rpc("nope")["error"]["code"] == -32601
    finally:
        c.close()


def test_mcp_surgery_on_live_run(tmp_path):
    torch.manual_seed(0)
    m = mlp()
    opt = torch.optim.SGD(m.parameters(), 0.1)
    x, y = _data()
    s = ns.Session(m, opt, run="live", runs_dir=tmp_path, verbose=False, analyze=False).start()
    s.surgeon.poll_interval = 0
    s.surgeon.heartbeat_interval = 0
    stop = threading.Event()

    def train():
        while not stop.is_set() and opt.param_groups[0]["lr"] != 0.01:
            loss = F.cross_entropy(m(x[:64]), y[:64])
            opt.zero_grad()
            loss.backward()
            opt.step()
            time.sleep(0.01)

    loss = F.cross_entropy(m(x[:64]), y[:64])
    loss.backward()
    opt.step()  # one step so the heartbeat exists
    t = threading.Thread(target=train)
    t.start()
    c = Client(tmp_path, "--allow-surgery")
    try:
        c.rpc("initialize", {"protocolVersion": "2024-11-05"})
        tools = {t["name"]: t for t in c.rpc("tools/list")["result"]["tools"]}
        assert tools["surgery"]["annotations"]["destructiveHint"]
        st, _ = c.call("live_status", run="live")
        assert st["running"]
        res, err = c.call("surgery", run="live", op="lr", args={"value": 0.01})
        assert not err and res["ok"], res
        t.join(10)
        assert opt.param_groups[0]["lr"] == 0.01
    finally:
        stop.set()
        t.join(10)
        c.close()
        s.close()
