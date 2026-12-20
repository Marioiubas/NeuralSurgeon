"""Adapter over the CodeProof CLI (checked against codeproof 0.32.0, commit b704fd1).

NeuralSurgeon produces candidates; CodeProof scores them and the gate decides. This
module only writes CodeProof's documented input files and runs its commands:

- ``codeproof eval model``    dataset ``{id, input, expected}`` + predictions
  ``{id, output, latency_ms?, cost_usd?}`` -> acceptance report (Wilson interval,
  PASS only when the lower bound clears ``--min-score`` with ``--min-samples``);
- ``codeproof eval compare``  paired candidate vs baseline (McNemar / bootstrap);
- ``codeproof eval judge``    agreement (Cohen's kappa) of an automated rater with
  reference labels;
- ``codeproof seal`` / ``gate`` / ``check-decision``.

The candidate's registry manifest is passed as ``--model-file``, so the report's
``subject.digest`` is the manifest's SHA-256 and the gate decision is bound to it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .registry import strict_load

EXIT = {0: "pass", 1: "fail", 3: "inconclusive"}


def binary() -> str:
    b = os.environ.get("CODEPROOF_BIN") or shutil.which("codeproof")
    if not b:
        raise FileNotFoundError("codeproof not found: set CODEPROOF_BIN or put it on PATH")
    return b


def _run(args: list[str], ok=(0, 1, 3)) -> subprocess.CompletedProcess:
    p = subprocess.run([binary(), *args], capture_output=True, text=True, check=False)
    if p.returncode not in ok:
        raise RuntimeError(f"codeproof {' '.join(args[:2])} failed ({p.returncode}): {p.stderr.strip()[:500]}")
    return p


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
    return path


def eval_model(
    *,
    dataset: Path,
    predictions: Path,
    model: str,
    manifest: Path,
    task: str,
    out: Path,
    min_score: float,
    min_samples: int,
    scorer: str = "exact",
    split: str = "heldout",
    slice_by: Sequence[str] = (),
) -> dict:
    args = [
        "eval",
        "model",
        "--model",
        model,
        "--model-file",
        str(manifest),
        "--task",
        task,
        "--split",
        split,
        "--dataset",
        str(dataset),
        "--predictions",
        str(predictions),
        "--scorer",
        scorer,
        "--min-score",
        str(min_score),
        "--min-samples",
        str(min_samples),
        "--output",
        str(out),
    ]
    for s in slice_by:
        args += ["--slice-by", s]
    p = _run(args)
    rep = strict_load(out.read_text())
    rep["_exit"] = EXIT.get(p.returncode, p.returncode)
    return rep


def eval_compare(
    *,
    dataset: Path,
    predictions: Path,
    baseline: Path,
    model: str,
    manifest: Path,
    task: str,
    out: Path,
    max_regression: float,
    min_samples: int,
    baseline_name: str = "baseline",
    scorer: str = "exact",
) -> dict:
    p = _run(
        [
            "eval",
            "compare",
            "--model",
            model,
            "--model-file",
            str(manifest),
            "--task",
            task,
            "--split",
            "heldout",
            "--dataset",
            str(dataset),
            "--predictions",
            str(predictions),
            "--baseline",
            str(baseline),
            "--baseline-name",
            baseline_name,
            "--scorer",
            scorer,
            "--max-regression",
            str(max_regression),
            "--min-samples",
            str(min_samples),
            "--output",
            str(out),
        ]
    )
    rep = strict_load(out.read_text())
    rep["_exit"] = EXIT.get(p.returncode, p.returncode)
    return rep


def eval_judge(
    *,
    judge: Path,
    reference: Path,
    subject: str,
    name: str,
    out: Path,
    min_agreement: float,
    rubric: Path | None = None,
    model: str | None = None,
    min_calibration_n: int = 30,
) -> dict:
    args = [
        "eval",
        "judge",
        "--subject",
        subject,
        "--name",
        name,
        "--judge",
        str(judge),
        "--human",
        str(reference),
        "--min-agreement",
        str(min_agreement),
        "--min-calibration-n",
        str(min_calibration_n),
        "--output",
        str(out),
    ]
    if rubric:
        args += ["--rubric", str(rubric)]
    if model:
        args += ["--model", model]
    p = _run(args)
    rep = strict_load(out.read_text())
    rep["_exit"] = EXIT.get(p.returncode, p.returncode)
    return rep


def seal(report: Path) -> None:
    _run(["seal", str(report)], ok=(0,))


def gate(*, policy: Path, reports: list[Path], decision_out: Path) -> dict:
    """Run the release gate. Returns the decision record (outcome accept / block / escalate)."""
    args = ["gate", "--policy", str(policy), "--decision-out", str(decision_out), "--format", "json"]
    for r in reports:
        args += ["--report", str(r)]
    _run(args, ok=(0, 1, 3))
    return strict_load(decision_out.read_text())


def check_decision(decision: Path) -> bool:
    """Integrity of a decision record (its digest recomputed by CodeProof itself).

    CodeProof exits 0 for an intact ACCEPT, 1 for an intact BLOCK and 2 for a record that
    does not verify. The outcome itself is read from the record, not from this check."""
    return _run(["check-decision", str(decision)], ok=(0, 1, 2)).returncode in (0, 1)


FORMA_POLICY = """\
# Forma promotion policy (Campaign III). Unresolved evidence blocks: promotion is never
# granted on an interval that straddles the bar, a missing report or an empty denominator.
[policy]
name = "forma-personalization"
version = "1"
subjects = ["model"]
on_inconclusive = "block"
require_all_checks_pass = false

[[rules]]
id = "quality"
description = "Held-out task correctness: lower 95% bound at or above the business bar"
checks = "model.{metric}"
kinds = ["statistical"]
metric = "{metric}"
min = {min_score}
min_confidence = 0.95
min_n = {min_n}
"""


def forma_policy(path: Path, *, min_score: float, min_n: int, metric: str = "exact_match") -> Path:
    path.write_text(FORMA_POLICY.format(min_score=min_score, min_n=min_n, metric=metric))
    return path
