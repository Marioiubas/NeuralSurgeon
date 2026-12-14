"""Export one Experiment A result directory for IntelligenceOS, ComputeMesh and CodeProof.

    python integrations.py RESULTS_DIR [--data DATA_DIR] [--runs RUNS_DIR]

RESULTS_DIR holds the per-arm JSON written by run_arm.py (baseline, healthy,
faulty, policy, agent) and dataset_manifest.json. Writes three files next to them:

  intelligenceos.json   one display record per arm: model identity and revision,
                        dataset digests, training configuration, environment,
                        findings, surgery timeline, adapter ancestry, evaluation,
                        artifact digests and known limitations
  computemesh_jobs.json independent jobs (one per arm), each with a pinned command,
                        inputs, resource estimate, outputs and determinism notes
  codeproof_contract.json
                        a deterministic evaluation contract (data digests, decoding,
                        metrics, the pre-registered success rule) and the evidence:
                        each arm's metrics, the rule's verdict and file digests

The schemas are this project's own (`schema` field, version 1): the formats the
three systems accept were not available here. Digests that cannot be computed
(data or adapters not present on this machine) are null, never invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from neuralsurgeon.store import json_safe

ARMS = ["baseline", "healthy", "faulty", "policy", "agent"]

LIMITATIONS = [
    "One seed per arm; 80 held-out test rows, so 95% intervals are wide.",
    "The fault is planted (learning rate x50 from a fixed step); real faults vary.",
    "The agent knew a fault had been planted, not where or what.",
    "CPU only: no deterministic-replay or performance claim for MPS or CUDA.",
    "Synthetic task (order extraction to JSON); no claim about other tasks.",
    "Modified adapters are experimental artifacts; none is promoted to production.",
]


def dump(obj) -> str:
    """Strict JSON: NaN and infinities become null."""
    return json.dumps(json_safe(obj), indent=1, allow_nan=False) + "\n"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(path: Path) -> str | None:
    """Digest of a directory: sorted (relative name, file digest) pairs."""
    if not path.is_dir():
        return None
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(path)).encode())
        h.update((sha256_file(p) or "").encode())
    return h.hexdigest()


def surgery_timeline(arm: dict) -> list[dict]:
    out = []
    for e in arm.get("events", []):
        if e.get("type") == "surgery":
            out.append(
                {
                    "step": e["step"],
                    "op": e.get("op"),
                    "args": e.get("args"),
                    "ok": e.get("ok"),
                    "message": e.get("message"),
                }
            )
        elif e.get("type") == "watch_finding":
            out.append(
                {
                    "step": e["step"],
                    "op": "watch_finding",
                    "findings": [f["detector"] for f in e.get("findings", [])],
                    "paused": e.get("paused"),
                }
            )
    return out


def test_metrics(arm: dict) -> dict:
    return (arm.get("eval_test") or {}).get("metrics", {})


def success_rule(agent: dict, control: dict) -> dict:
    """The protocol's rule: intervals do not overlap, else lower final validation loss."""
    a, c = test_metrics(agent), test_metrics(control)
    lo_a, hi_c = a["exact_match_ci95"][0], c["exact_match_ci95"][1]
    if a["exact_match"] > c["exact_match"] and lo_a > hi_c:
        return {
            "verdict": "success",
            "basis": "test exact match intervals do not overlap",
            "agent_ci95": a["exact_match_ci95"],
            "control_ci95": c["exact_match_ci95"],
        }
    va, vc = (agent.get("curves") or {}).get("eval_loss"), (control.get("curves") or {}).get("eval_loss")
    if va and vc and va[1] < vc[1]:
        return {
            "verdict": "success",
            "basis": "intervals overlap; final validation loss lower than control",
            "agent": va[1],
            "control": vc[1],
        }
    return {"verdict": "unsuccessful", "basis": "intervals overlap and validation loss not lower"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--data", type=Path, help="dataset directory (for file digests)")
    ap.add_argument("--runs", type=Path, help="run directories (for adapter digests)")
    a = ap.parse_args()

    arms = {n: json.loads((a.results / f"{n}.json").read_text()) for n in ARMS if (a.results / f"{n}.json").is_file()}
    manifest = json.loads((a.results / "dataset_manifest.json").read_text())
    data_digests = {
        split: {
            "dataset_id": s["dataset_id"],
            "rows": s["rows"],
            "sha256": sha256_file(a.data / s["file"]) if a.data else None,
        }
        for split, s in manifest["splits"].items()
    }
    files = {
        p.name: sha256_file(p)
        for p in sorted(a.results.glob("*"))
        if p.suffix in {".json", ".jsonl", ".svg", ".md"}
        and not p.name.startswith(("intelligenceos", "computemesh", "codeproof"))
    }
    any_arm = next(iter(arms.values()))
    model = {
        "id": any_arm["model"],
        "revision": any_arm["revision"],
        "base_id": any_arm.get("base_id"),
        "trust_remote_code": False,
    }

    records = []
    for name, arm in arms.items():
        adapter = (a.runs / name / "adapter") if a.runs else None
        records.append(
            {
                "arm": name,
                "model": model,
                "datasets": data_digests,
                "training": None
                if name == "baseline"
                else {
                    k: arm["settings"].get(k)
                    for k in ("steps", "lr", "batch", "max_length", "fault_step", "fault_factor", "policy_scale")
                }
                | {"fault": name in {"faulty", "policy", "agent"}, "adapter": "LoRA r=8", "seed": 0},
                "environment": arm.get("environment"),
                "memory_estimate_bytes": (arm.get("memory") or {}).get("estimate", {}).get("total"),
                "train_seconds": arm.get("train_seconds"),
                "findings": arm.get("findings", []),
                "surgery_timeline": surgery_timeline(arm),
                "journal": [
                    {k: j.get(k) for k in ("tool", "op", "args", "reason", "evidence")}
                    for j in arm.get("journal") or []
                ],
                "adapter_ancestry": None
                if name == "baseline"
                else {
                    "base": f"{model['id']}@{model['revision']}",
                    "parent": None,
                    "derived_by": f"LoRA training, arm '{name}'",
                    "interventions": [
                        e for e in surgery_timeline(arm) if e["op"] not in (None, "watch_finding", "pause", "resume")
                    ],
                    "promoted": False,
                },
                "evaluation": {
                    "validation": (arm.get("eval_validation") or {}).get("metrics"),
                    "test": test_metrics(arm),
                    "decoding": "greedy",
                },
                "artifacts": {
                    "result": files.get(f"{name}.json"),
                    "adapter_dir_sha256": sha256_dir(adapter) if adapter else None,
                },
                "limitations": LIMITATIONS,
            }
        )
    rule = success_rule(arms["agent"], arms["faulty"]) if {"agent", "faulty"} <= arms.keys() else None
    (a.results / "intelligenceos.json").write_text(
        dump(
            {
                "schema": "neuralsurgeon.intelligenceos.experiment/1",
                "experiment": "A: live learning-rate surgery",
                "status": rule["verdict"] if rule else "incomplete",
                "success_rule": rule,
                "arms": records,
            },
        )
    )

    s = any_arm["settings"]
    jobs = []
    for name in arms:
        cmd = [
            "python",
            "experiments/neurosurgery/run_arm.py",
            name,
            "--model",
            s["model"],
            "--revision",
            s["revision"],
            "--data",
            "${DATA}",
            "--out",
            "${OUT}",
            "--steps",
            str(s["steps"]),
            "--fault-step",
            str(s["fault_step"]),
            "--dtype",
            "fp32",
        ]
        jobs.append(
            {
                "id": f"neurosurgery-A-{name}",
                "independent": name != "agent",
                "command": cmd,
                "inputs": {
                    "model": model,
                    "datasets": data_digests,
                    "data_generator": "python experiments/neurosurgery/data.py ${DATA} --seed 0",
                },
                "resources": {
                    "device": "cpu",
                    "memory_bytes": (arms[name].get("memory") or {}).get("estimate", {}).get("total"),
                    "observed_train_seconds_4_cores": arms[name].get("train_seconds"),
                },
                "outputs": [f"${{OUT}}/{name}.json", f"${{OUT}}/runs/{name}/"],
                "determinism": (
                    "seeded data order and initialisation; CPU fp32 results repeat on the same "
                    "software stack, other stacks may differ"
                ),
                "notes": (
                    "needs an agent connected over MCP while paused (mcp_call.py); "
                    "without one the run waits for its review timeout"
                )
                if name == "agent"
                else None,
            }
        )
    (a.results / "computemesh_jobs.json").write_text(
        dump(
            {
                "schema": "neuralsurgeon.computemesh.jobs/1",
                "network": "model download only (pinned revision); no other external calls",
                "jobs": jobs,
            },
        )
    )

    contract = {
        "schema": "neuralsurgeon.codeproof.contract/1",
        "task": manifest["task"],
        "inputs": {"model": model, "datasets": data_digests, "test_disjoint": manifest.get("disjoint")},
        "procedure": {
            "decoding": "greedy, no sampling",
            "evaluator": "experiments/neurosurgery/evaluate.py",
            "evaluator_sha256": sha256_file(Path(__file__).with_name("evaluate.py")),
            "metrics": [
                "json_valid",
                "schema_valid",
                "exact_match",
                "customer",
                "shipping",
                "city",
                "items_exact",
                "item_f1",
            ],
            "interval": "Wilson 95% on exact_match",
        },
        "rule": (
            "agent passes if its test exact match is above the faulty control's with non-overlapping "
            "95% intervals; where they overlap, if its final validation loss is lower"
        ),
        "evidence": {"arms": {n: test_metrics(x) for n, x in arms.items()}, "verdict": rule, "files_sha256": files},
    }
    (a.results / "codeproof_contract.json").write_text(dump(contract))
    verdict = rule["verdict"] if rule else None
    print(f"wrote intelligenceos.json, computemesh_jobs.json, codeproof_contract.json in {a.results} ({verdict})")


if __name__ == "__main__":
    main()
