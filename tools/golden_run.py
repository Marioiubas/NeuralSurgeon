"""Record a golden run: a small run that every later version must open, analyze and resume from.

python tools/golden_run.py 0.1.0   # writes tests/fixtures/golden/0.1.0/{run/, expected.json}

Made once per release that changes what is written, and never edited or made again:
the point is that it was written by the version it is named after. The program refuses
to replace one. `tests/test_format_contract.py` opens them all.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN = ROOT / "tests" / "fixtures" / "golden"
STEPS = 24
BREAKS_AT = 20  # the input of this step has an inf, so the run also has a black box and an error finding


def model_and_optimizer():
    import torch
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return model, opt, torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)


def record(folder: Path, steps: int = STEPS, breaks_at: int | None = BREAKS_AT) -> Path:
    """Record the run in ``folder/run`` and return that path."""
    import torch
    from torch import nn

    import neuralsurgeon as ns

    model, opt, sched = model_and_optimizer()
    data = torch.Generator().manual_seed(1)
    with ns.inspect(
        model,
        optimizer=opt,
        run="run",
        runs_dir=folder,
        verbose=False,
        config={"lr": 0.1, "note": "golden run"},
        hist_every=4,
        snapshot_every=8,
        keep_snapshots=2,
        blackbox_steps=2,
        state={"sched": sched},
    ) as s:
        for i in range(steps):
            x = torch.randn(6, 4, generator=data)
            if i == breaks_at:
                x[0, 0] = float("inf")
            loss = nn.functional.cross_entropy(model(x), torch.randint(0, 2, (6,), generator=data))
            opt.zero_grad()
            loss.backward()
            s.log(loss=loss, accuracy=i / steps)  # before opt.step(), which ends the step
            opt.step()
            sched.step()
        s.emit_event(None, "note", text="written by tools/golden_run.py")
    return folder / "run"


def readings(path: Path) -> dict:
    """What `Run` reads from it, in plain JSON (NaN and inf as strings)."""
    import numpy as np

    import neuralsurgeon as ns

    def plain(values) -> list:
        return [float(v) if np.isfinite(v) else str(float(v)) for v in values]

    r = ns.open(path)
    weight = "0.weight"
    steps, rms = r.series(weight, "rms", kind="grad")
    h = r.hist(weight, step=7, kind="grad")
    return {
        "num_steps": r.num_steps,
        "status": r.meta["status"],
        "tensors": [[t.id, t.name, t.kind, t.module_type, t.shape] for t in r.tensors],
        "scalars": {k: [r.scalar(k)[0].tolist(), plain(r.scalar(k)[1])] for k in ("loss", "accuracy")},
        "grad_rms": [steps.tolist(), plain(rms)],
        "hist": {"steps": list(h["steps"]), "counts": [plain(c) for c in h["counts"]]},
        "first_nonfinite_step": r.first_nonfinite_step(),
        "events": sorted({e["type"] for e in r.events}),
        "snapshots": r.snapshots(),
        "snapshot_weight": plain(r.snapshot_model_state()[weight].flatten().tolist()),
        "blackbox": r.blackbox() is not None,
        "findings": sorted(f["id"] for f in r.findings()),
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder = GOLDEN / sys.argv[1]
    if folder.exists():
        print(f"{folder} exists. A golden run is never replaced: it shows what that version wrote.")
        return 1
    folder.mkdir(parents=True)
    path = record(folder)
    (folder / "expected.json").write_text(json.dumps(readings(path), indent=1, allow_nan=False) + "\n")
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
