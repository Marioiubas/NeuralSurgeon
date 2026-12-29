"""The README's detector table must list exactly the registered detectors."""

import re
from pathlib import Path

from neuralsurgeon import analysis

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def _finding_names() -> set[str]:
    """Names users see: registered detectors plus extra finding names they emit."""
    src = (ROOT / "neuralsurgeon" / "analysis.py").read_text()
    return set(analysis._REGISTRY) | set(re.findall(r'Finding\(\s*"([a-z_]+)"', src))


def test_detector_table_matches_registry():
    text = README.read_text()
    section = text.split("## What it detects", 1)[1].split("\n## ", 1)[0]
    listed = re.findall(r"^\| `([a-z_]+)` \|", section, flags=re.M)
    assert len(listed) == len(set(listed)), "duplicate rows in the README detector table"
    names = _finding_names()
    assert set(listed) == names, (
        f"README table vs detectors: missing {sorted(names - set(listed))}, extra {sorted(set(listed) - names)}"
    )


def test_status_line_detector_count():
    n = len(_finding_names())
    assert f"{n} detectors" in README.read_text(), f"README should say '{n} detectors'"


def test_readme_links_are_absolute():
    # README.md is also the PyPI project page, where relative links and images break.
    import re

    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    rel = [u for u in re.findall(r"\]\(([^)\s]+)\)", text) if not re.match(r"[a-z]+:|#", u)]
    assert not rel, f"use absolute GitHub URLs in README.md (it is the PyPI page too): {rel}"


def test_the_tip_on_choosing_a_snapshot_works(tmp_path):
    """The code in the README, run as it stands: it must find the snapshot from before the damage."""
    import math

    import torch

    import neuralsurgeon as ns

    def batch(seed):
        x = torch.randn(64, 4, generator=torch.Generator().manual_seed(seed))
        return x, x.sum(1, keepdim=True)

    torch.manual_seed(0)
    model, loss_fn = torch.nn.Linear(4, 1), torch.nn.functional.mse_loss
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    options = {"snapshot_every": 10, "keep_snapshots": 10, "verbose": False}
    with ns.inspect(model, optimizer=opt, runs_dir=tmp_path, **options) as session:
        for step in range(51):
            if step in (35, 45):
                with torch.no_grad():
                    model.weight.fill_(9.0 if step == 35 else math.nan)
            opt.zero_grad()
            x, y = batch(step)
            loss_fn(model(x), y).backward()
            opt.step()
    run = ns.open(session.path)
    section = README.read_text().split("### Which snapshot to go back to", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    names = {"math": math, "torch": torch, "run": run, "model": model, "opt": opt, "loss_fn": loss_fn}
    exec(code, names | {"held_out": [batch(1000), batch(1001)]})
    saved = run.snapshot_model_state(30)
    assert run.snapshots()[-1] == 50 and all(torch.equal(v, saved[k]) for k, v in model.state_dict().items())
