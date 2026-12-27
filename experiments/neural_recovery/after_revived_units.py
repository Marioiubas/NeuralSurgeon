"""ANR-1, looked at afterwards on practice seeds: why does `reinit` in S4 end ahead?

    python after_revived_units.py

"filled": the revived units get the average of Adam's memory of the living ones instead of
an empty one. "healthy": the same response in a run without a fault.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anr1
import torch

from neuralsurgeon.surgery import Surgeon

CONFIG = json.loads((Path(__file__).parents[2] / "benchmarks/neural_recovery/anr1/config.json").read_text())
VARIANTS = {
    "as it is": ("units", "reinit"),
    "filled": ("units", "reinit"),
    "healthy reinit": (None, "reinit"),
    "healthy reset": (None, "reset"),
}


def fill_memory() -> None:
    old = Surgeon._reset_state

    def new(self, p, idx, dim):
        old(self, p, idx, dim)
        for opt in self.optimizers:
            v = opt.state[p]["exp_avg_sq"]
            living = torch.ones(v.shape[dim], dtype=torch.bool)
            living[idx] = False
            v.index_fill_(dim, idx, v.index_select(dim, living.nonzero().flatten()).mean().item())

    Surgeon._reset_state = new


def go(seed: int, variant: str) -> tuple:
    clean = anr1.one(CONFIG, seed, None, (), "nothing")
    if variant == "filled":
        fill_memory()
    fault, response = VARIANTS[variant]
    run = anr1.one(CONFIG, seed, fault, (), response)
    assert all(o["ok"] for o in run["reinit"] or [])
    return variant, seed, anr1.lost(run, clean), [o["units"] for o in run["reinit"] or []]


if __name__ == "__main__":
    jobs = [(s, v) for v in VARIANTS for s in anr1.PRACTICE]
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
        for f in [pool.submit(go, *j) for j in jobs]:
            print(*f.result(), flush=True)
