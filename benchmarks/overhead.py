"""Measure the recorder's overhead per training step.

    python benchmarks/overhead.py                       # CPU (or CUDA/MPS when present)
    python benchmarks/overhead.py --device cuda --model transformer --trials 9
    python benchmarks/overhead.py --json results.json

Method (see docs/BENCHMARKS.md):
- One model and optimizer per configuration, built identically.
- Session start/close are outside the timed region: they are per-run costs,
  not per-step costs.
- A trial times `--steps` consecutive steps after `--warmup` steps, with one
  device synchronization at the end (none inside the loop), and reports the
  mean time per step.
- Trials of all configurations are interleaved in a shuffled order, so drift
  (thermal, other load) spreads over all of them.
- Reported: the median time over trials with its interquartile range, and
  the overhead as the median of paired ratios (each round's time against the
  uninstrumented time of the same round), with a 90% bootstrap interval.
  On a shared or noisy machine the interval is wide: read it, not the point.
- Snapshot cost and storage growth are measured separately.

Only numbers this script printed on real hardware should be quoted.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns

CONFIGS = {
    "off": None,
    "light": {"profile": "light"},
    "standard": {"profile": "standard"},
    "full": {"profile": "full"},
}


def make_model(kind: str, device: str):
    torch.manual_seed(0)
    if kind == "mlp":
        layers = []
        for _ in range(8):
            layers += [nn.Linear(512, 512), nn.GELU(), nn.LayerNorm(512)]
        m = nn.Sequential(*layers, nn.Linear(512, 10))
        x = torch.randn(256, 512)
        y = torch.randint(0, 10, (256,))
    elif kind == "transformer":
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, batch_first=True, dropout=0.0)
        enc = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
        m = nn.Sequential(enc, nn.Flatten(), nn.Linear(256 * 32, 10))
        x = torch.randn(32, 32, 256)
        y = torch.randint(0, 10, (32,))
    else:
        raise ValueError(kind)
    return m.to(device), x.to(device), y.to(device)


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class Rig:
    """A model + optimizer + (optional) open session, reused across trials."""

    def __init__(self, kind, device, cfg, tmp):
        self.m, self.x, self.y = make_model(kind, device)
        self.opt = torch.optim.AdamW(self.m.parameters(), 1e-4)
        self.device = device
        self.session = None
        if cfg is not None:
            self.session = ns.Session(self.m, self.opt, runs_dir=tmp, verbose=False, analyze=False, **cfg).start()

    def steps(self, n):
        for _ in range(n):
            loss = F.cross_entropy(self.m(self.x), self.y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def trial(self, warmup, n):
        self.steps(warmup)
        sync(self.device)
        t = time.perf_counter()
        self.steps(n)
        sync(self.device)
        return (time.perf_counter() - t) / n * 1000

    def close(self):
        if self.session is not None:
            self.session.close()


def quartiles(v):
    q = statistics.quantiles(v, n=4) if len(v) >= 2 else [v[0]] * 3
    return q[0], statistics.median(v), q[2]


def paired_overhead(t, base, rnd, n_boot=2000):
    r = [a / b - 1 for a, b in zip(t, base)]
    med = statistics.median(r)
    boots = sorted(statistics.median(rnd.choices(r, k=len(r))) for _ in range(n_boot))
    return 100 * med, 100 * boots[int(0.05 * n_boot)], 100 * boots[int(0.95 * n_boot) - 1]


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _provenance() -> dict:
    """Where and on what code the numbers were taken (captured at start)."""
    root = Path(__file__).resolve().parents[1]

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = platform.processor() or None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_model": cpu,
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
    }


def main():
    p = argparse.ArgumentParser()
    default_dev = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    )
    p.add_argument("--device", default=default_dev)
    p.add_argument("--model", default="mlp", choices=["mlp", "transformer"])
    p.add_argument("--trials", type=int, default=15)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--json", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    prov = _provenance()

    names = a.configs.split(",")
    tmp = tempfile.mkdtemp(prefix="ns-bench-")
    rigs = {n: Rig(a.model, a.device, CONFIGS[n], tmp) for n in names}
    nparams = sum(q.numel() for q in rigs[names[0]].m.parameters())
    times = {n: [] for n in names}
    rnd = random.Random(a.seed)
    for _ in range(a.trials):
        order = names[:]
        rnd.shuffle(order)
        for n in order:
            times[n].append(rigs[n].trial(a.warmup, a.steps))

    # storage growth and snapshot cost, measured on the rigs that recorded
    storage = {}
    for n, r in rigs.items():
        if r.session is not None:
            r.session._writer.flush()
            time.sleep(0.5)
            steps = r.session.step_idx
            storage[n] = dir_bytes(r.session.path) / max(steps, 1)
    snap_ms = None
    if "standard" in rigs:
        s = rigs["standard"].session
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            s.save_snapshot()
            ts.append((time.perf_counter() - t) * 1000)
        snap_ms = statistics.median(ts)
    for r in rigs.values():
        r.close()

    env = {
        "device": a.device,
        "model": a.model,
        "params": nparams,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "gpu": torch.cuda.get_device_name() if a.device == "cuda" else None,
        "trials": a.trials,
        "steps_per_trial": a.steps,
        "neuralsurgeon": ns.__version__,
        **prov,
    }
    print(
        f"{a.model}: {nparams / 1e6:.2f}M params on {a.device} "
        f"({env['gpu'] or env['machine']}, torch {torch.__version__}); "
        f"{a.trials} interleaved trials x {a.steps} steps"
    )
    base = times.get("off")
    rows = {}
    print(f"  {'config':<10} {'ms/step':>8}  {'IQR':>15}  {'overhead (90% CI)':>24}  {'disk/step':>10}")
    for n in names:
        q1, med, q3 = quartiles(times[n])
        ov = paired_overhead(times[n], base, rnd) if base and n != "off" else None
        rows[n] = {
            "median_ms": med,
            "q1_ms": q1,
            "q3_ms": q3,
            "overhead_pct": ov[0] if ov else None,
            "overhead_ci90": ov[1:] if ov else None,
            "bytes_per_step": storage.get(n),
            "trials_ms": times[n],
        }
        disk = f"{storage[n] / 1024:.1f} KB" if n in storage else "-"
        ovs = f"{ov[0]:+.1f}% [{ov[1]:+.1f}, {ov[2]:+.1f}]" if ov else "-"
        print(f"  {n:<10} {med:8.2f}  [{q1:6.2f}, {q3:6.2f}]  {ovs:>24}  {disk:>10}")
    if snap_ms is not None:
        print(f"  snapshot (model+optimizer+RNG): {snap_ms:.1f} ms each")
    if a.json:
        Path(a.json).write_text(json.dumps({"env": env, "results": rows, "snapshot_ms": snap_ms}, indent=1))


if __name__ == "__main__":
    main()
