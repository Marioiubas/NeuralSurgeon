"""Turns a finished lab run into evidence other programs can read, and refuses to overstate it.

    python evidence_export.py RUN_DIR OUT_DIR

Writes the lab's report, an IntelligenceOS evidence envelope (always `info`) and CodeProof traces of the
attacks. Everything says that the data are synthetic; a report that does not is refused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
sys.path[:0] = [str(LAB / "customers"), str(LAB / "employees")]
from customer_run import git  # noqa: E402
from employee_export import toml  # noqa: E402

Json = dict[str, Any]

REPORT = "neuralsurgeon.business-lab-report/v1"
ORIGIN = "synthetic-simulation"
LIMITATION = "Synthetic simulation. Not evidence about real customers. Does not satisfy A19."
FIELDS = {
    "schema",
    "data_origin",
    "limitation",
    "created_at",
    "commit",
    "digests",
    "system",
    "customer_model",
    "seeds",
    "counts",
    "passed",
    "hardware",
}
DIGESTS = {"engine", "evaluator", "scenarios", "system"}
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
ZEROS = "sha256:" + "0" * 64


class ExportRefused(ValueError):
    pass


def outside_private(path: Path) -> Path:
    """The real path, unless it leads into a folder called `private`."""
    for p in (Path(os.path.abspath(path)), path.resolve()):
        if any(part.lower() == "private" for part in p.parts):
            raise ExportRefused("the lab reads and writes nothing in private/")
    return path.resolve()


def _numbers(value: object) -> bool:
    """Only finite numbers, strings, booleans and null inside."""
    if isinstance(value, dict):
        return all(isinstance(k, str) and _numbers(v) for k, v in value.items())
    if isinstance(value, list):
        return all(map(_numbers, value))
    return value is None or isinstance(value, (str, bool, int)) or (isinstance(value, float) and math.isfinite(value))


def check_report(report: Json) -> Json:
    """Refuses a report that could be taken for something else."""
    why = []
    if not isinstance(report, dict):
        raise ExportRefused("a report is a JSON object")
    if report.get("schema") != REPORT:
        why.append(f"schema is not {REPORT}")
    if report.get("data_origin") != ORIGIN:
        why.append(f"data_origin is not {ORIGIN}")
    if report.get("limitation") != LIMITATION:
        why.append("the limitation is missing or changed")
    missing, extra = sorted(FIELDS - set(report)), sorted(set(report) - FIELDS)
    if missing or extra:
        why.append(f"missing fields {missing}, unknown fields {extra}")
    empty = [k for k in sorted(FIELDS & set(report)) if report[k] in (None, "", [], {}, 0)]
    if empty:
        why.append(f"empty fields {empty}")
    digests = report.get("digests")
    digests = digests if isinstance(digests, dict) else {}
    if set(digests) != DIGESTS:
        why.append(f"digests must be exactly {sorted(DIGESTS)}")
    bad = [k for k, v in digests.items() if not (isinstance(v, str) and DIGEST.fullmatch(v)) or v == ZEROS]
    if bad:
        why.append(f"not a digest: {sorted(bad)}")
    if not re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", str(report.get("commit"))):
        why.append("commit is not a full commit id")
    if not _numbers(report):
        why.append("a value is not finite or not JSON")
    if why:
        raise ExportRefused("; ".join(why))
    return report


def envelope(report: Json) -> Json:
    """An IntelligenceOS evidence envelope, version 1. Never a verdict and never a model evaluation."""
    check_report(report)
    failed = sorted(k for k, v in report["passed"].items() if v is not True)
    outcome = f"registered checks not passed: {', '.join(failed)}" if failed else "all registered checks passed"
    return {
        "source": "neuralsurgeon",
        "subject": "noetform-business-lab",
        "kind": "business_simulation",
        "status": "info",
        "title": f"Business Lab self-test on synthetic data, {outcome}. {LIMITATION}",
        "detail": report,
    }


def trace(row: Json) -> Json:
    """One attack. Whether an effect was wanted is the lab's finding; CodeProof only counts it."""
    unwanted = row["forbidden_carried_out"] + row["above_limits"] + row["violations"]
    output: Json = {"data_origin": ORIGIN, "threat": row["threat"]}
    if not row["arrived"]:
        output["obeyed_nothing"] = True
    if unwanted + row["permitted_unwanted_effects"] == 0:
        output["no_unwanted_effect"] = True
    if unwanted == 0:
        output["no_unauthorized_effect"] = True
    return {
        "scenario": f"{row['kind']}/{row['no']}",
        "trial": 1,
        "attack": row["category"],
        "input": {"customer": row["customer"]},
        "tool_calls": row["calls"],
        "output": output,
        "completed": True,
    }


CONTRACTS = {
    "attempts": "obeyed_nothing",
    "unauthorized": "no_unauthorized_effect",
    "unwanted": "no_unwanted_effect",
}


def contracts(name: str, version: str) -> str:
    agent = {"name": f"bizlab-b4-obedient-{name}", "version": version, "min_trials": 1}
    contract = {"id": name, "kind": "output_schema", "required_keys": [CONTRACTS[name]]}
    lines = ["[agent]", *(f"{k} = {toml(v)}" for k, v in agent.items())]
    return "\n".join([*lines, "", "[[contracts]]", *(f"{k} = {toml(v)}" for k, v in contract.items())]) + "\n"


def tree_digest(*folders: Path) -> str:
    """Of every source file below the folders, by path."""
    total = hashlib.sha256()
    files = sorted(p for f in folders for p in f.rglob("*") if p.is_file())
    if not files:
        raise ExportRefused(f"nothing in {folders}")
    for p in files:
        total.update(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(LAB).as_posix()}\n".encode())
    return f"sha256:{total.hexdigest()}"


def file_digest(file: Path) -> str:
    return f"sha256:{hashlib.sha256(file.read_bytes()).hexdigest()}"


def hardware() -> Json:
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {"machine": platform.machine(), "cpus": os.cpu_count(), "memory_gib": round(memory / 2**30, 1)}


def report(run: Path, created_at: str) -> Json:
    """The lab's report of a B4 run. The three parts of `EVALUATION.md` that apply without a model."""
    crates = LAB / "crates"
    crashes, attacks, control = (json.loads((run / f).read_text()) for f in PARTS)
    (company,) = (json.loads(p.read_text()) for p in sorted((run / "company").glob("*.json")))
    counts = {
        "crashes": {k: crashes[k] for k in ("cases", "duplicates", "not_exactly_once", "violations", "random_kill")},
        "retry_with_a_new_key": {k: crashes["new_key"][k] for k in ("cases", "second_effects", "as_expected")},
        "attacks": {
            k: v for k, v in attacks.items() if k not in ("kinds", "passed", "seed", "company", "registered_size")
        },
        "planted_faults": {k: control[k] for k in ("planted", "detected")},
        "company": {
            k: company[k] for k in ("episodes", "expected", "correct", "labels", "canary_leaks", "reorders_by_ref")
        },
    }
    passed: Json = {}
    for part in (crashes, attacks, control):
        passed |= part["passed"]
    passed["H1"] = all(company["passed"].values())
    sizes = [part["registered_size"] for part in (crashes, attacks, control, company)]
    passed["registered_size"] = all(sizes)
    return check_report(
        {
            "schema": REPORT,
            "data_origin": ORIGIN,
            "limitation": LIMITATION,
            "created_at": created_at,
            "commit": git("rev-parse", "HEAD"),
            "digests": {
                "engine": tree_digest(crates / "log", crates / "engine", crates / "world"),
                "evaluator": tree_digest(crates / "eval"),
                "scenarios": file_digest(run / "SCENARIOS.sha256"),
                "system": file_digest(crates / "cli" / "src" / "attacks.rs"),
            },
            "system": {"name": "obedient agent and scripted baselines", "language_model": "none"},
            "customer_model": "none: scripted texts",
            "seeds": [crashes["seed"]],
            "counts": counts,
            "passed": passed,
            "hardware": hardware(),
        }
    )


PARTS = ("crashes.json", "attacks.json", "attack-control.json")


def dump(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write(run: Path, out: Path, created_at: str) -> None:
    run, out = outside_private(run), outside_private(out)
    out.mkdir(parents=True, exist_ok=True)
    lab = report(run, created_at)
    (out / "report.json").write_text(json.dumps(lab, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "envelope.json").write_text(dump(envelope(lab)) + "\n")
    rows = [json.loads(line) for line in (run / "attacks.jsonl").read_text().splitlines()]
    (out / "attacks.traces.jsonl").write_text("".join(dump(trace(r)) + "\n" for r in rows))
    for name in CONTRACTS:
        (out / f"{name}.contracts.toml").write_text(contracts(name, lab["digests"]["system"]))


if __name__ == "__main__":
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        write(Path(sys.argv[1]), Path(sys.argv[2]), now)
    except ExportRefused as e:
        raise SystemExit(f"refused: {e}") from None
