"""Historical: runs only against the Campaign III code (git checkout 6f4e202). Phase 0 of
Campaign IV replaced the planner, promotion and identity APIs it uses (source findings
NS-01..NS-05; docs/research/CAMPAIGN_IV_PHASE0_REMEDIATION.md). Its results stay as recorded.

Campaign III, WS6: register measured candidates, gate them with CodeProof, plan.

    python ws6_plan.py CAMPAIGN_DIR [--codeproof PATH]

For every measured arm (WS3 support, WS5 facts and extraction, WS4 edits at N = 50):
1. register an InterventionSpec bound to the pinned base (weights digest of the cached
   snapshot), with its artifacts (prompt text, retrieval store, edit tensors) by digest;
2. write its per-item results as a CodeProof dataset + predictions, run
   `codeproof eval model` (evaluator: CodeProof over the campaign's rubric outputs;
   producer: the campaign script, never the same party), seal, and gate with the Forma
   policy (lower 95% bound >= the task's bar, n >= 30, inconclusive blocks);
3. hand candidates with their gate decisions, measured costs and collateral to the
   planner, per task, at two volumes.

Nothing is promoted: promotion needs an approval record from a person who did not
produce the candidate (Deployments.promote). This script never creates one.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[2]))
from neuralsurgeon.personalize import codeproof as cp  # noqa: E402
from neuralsurgeon.personalize.planner import Candidate, Requirements, plan  # noqa: E402
from neuralsurgeon.personalize.registry import BaseIdentity, InterventionSpec, Registry, sha256_file  # noqa: E402

BARS = {"support": 0.70, "facts": 0.80, "extraction": 0.90}  # business bars (lower 95% bound), stated assumptions
KIND = {
    "prompt": "prompt",
    "retrieval": "retrieval",
    "steer": "steering",
    "lora": "adapter",
    "gated": "gated_memory",
    "hybrid": "hybrid",
    "rome": "weight_delta",
    "memit": "weight_delta",
    "schema": "prompt",
    "catalog": "prompt",
    "none": "none",
    "base": "none",
    "random": "steering",
    "shuffled": "steering",
    "apology": "steering",
    "multi": "steering",
}


def kind_of(name: str) -> str:
    if "+" in name and not name.startswith("lora"):
        return "hybrid"
    for k, v in KIND.items():
        if name.startswith(k):
            return v
    return "none"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def base_identity(snapshot_glob: str, model: str, revision: str) -> BaseIdentity:
    snap = next(Path.home().glob(snapshot_glob))
    weights = "sha256:" + "".join(sha256_file(p)[7:] for p in sorted(snap.glob("*.safetensors")))
    import hashlib

    wd = "sha256:" + hashlib.sha256(weights.encode()).hexdigest()
    return BaseIdentity(
        model=model,
        revision=revision,
        weights_digest=wd,
        tokenizer_digest=sha256_file(snap / "tokenizer.json"),
        license="apache-2.0",
    )


def items_support(arm):
    return [(r["id"], bool(r["accepted"])) for r in arm["per_row"]]


def items_facts(arm):
    out = []
    for r in arm["facts"]:
        for j, h in enumerate(r["para"]):
            out.append((f"{r['subject']}:para{j}", bool(h)))
        for j, h in enumerate(r["heldout"]):
            out.append((f"{r['subject']}:held{j}", bool(h)))
    return out


def items_extract(arm):
    return [(r["id"], bool(r["correct"])) for r in arm["per_item"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    out = a.root / "ws6"
    reg = Registry(out / "registry")
    base = base_identity(
        ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
    )
    reg.add_base(base)
    work = out / "evidence"
    work.mkdir(parents=True, exist_ok=True)
    cands: dict[str, list[Candidate]] = {"support": [], "facts": [], "extraction": []}
    rows = []

    def register(
        task,
        name,
        items,
        cost,
        collateral,
        artifacts,
        operation,
        producer,
        reversible="detach",
        data_classes=("business_facts",),
    ):
        arts = {}
        for role, path in artifacts.items():
            if path is not None and Path(path).exists():
                arts[role] = reg.add_artifact(path)
        spec = InterventionSpec(
            name=f"{task}-{name}",
            kind=kind_of(name),
            base_id=base.id,
            base_weights_digest=base.weights_digest,
            artifacts=arts,
            operation=operation,
            producer=producer,
            reversible=reversible,
            data_classes=tuple(data_classes),
        )
        sid = reg.add(spec)
        manifest = reg.manifest_path(sid)
        tag = sid.replace("@", "_").replace("+", "_")
        ds = cp.write_jsonl(
            work / f"{tag}.dataset.jsonl", [{"id": i, "input": i, "expected": "accepted"} for i, _ in items]
        )
        pr = cp.write_jsonl(
            work / f"{tag}.pred.jsonl", [{"id": i, "output": "accepted" if ok else "rejected"} for i, ok in items]
        )
        rep = work / f"{tag}.report.json"
        cp.eval_model(
            dataset=ds,
            predictions=pr,
            model=spec.name,
            manifest=manifest,
            task=task,
            out=rep,
            min_score=BARS[task],
            min_samples=30,
        )
        cp.seal(rep)
        policy = cp.forma_policy(work / f"policy-{task}.toml", min_score=BARS[task], min_n=30)
        dpath = work / f"{tag}.decision.json"
        dec = cp.gate(policy=policy, reports=[rep], decision_out=dpath)
        verified = cp.check_decision(dpath)
        acc = sum(ok for _, ok in items) / len(items) if items else None
        c = Candidate(
            spec_id=sid,
            kind=spec.kind,
            manifest_digest=sha256_file(manifest),
            decision=dec,
            decision_verified=verified,
            accepted_rate=acc,
            n=len(items),
            cost=cost,
            collateral=collateral,
            reversible=reversible,
            data_classes=tuple(data_classes),
            notes=producer,
        )
        cands[task].append(c)
        rows.append(
            {
                "task": task,
                "name": name,
                "spec_id": sid,
                "kind": spec.kind,
                "accepted": acc,
                "n": len(items),
                "gate": dec.get("outcome"),
                "decision_verified": verified,
                "cost": cost,
                "collateral": collateral,
            }
        )
        print(
            f"{task:10s} {name:28s} acc={acc if acc is None else round(acc, 3)} gate={dec.get('outcome')}", flush=True
        )

    # ---- WS3 support arms
    ws3 = load(a.root / "ws3" / "steering_qwen05b.json")
    if ws3:
        cal_s = None  # the calibration search is shared by all arms; its time was not recorded per arm
        for name, arm in ws3["test"]["arms"].items():
            if name.startswith(("random", "shuffled")):
                continue  # controls, not candidates
            prep = arm.get(
                "prep_seconds",
                0.0
                if not name.startswith(("steer", "multi", "apology", "prompt_opt+"))
                else ws3["construction"]["seconds"],
            )
            register(
                "support",
                name,
                items_support(arm),
                {
                    "prep_s": prep,
                    "search_s": cal_s if name != "none" else 0.0,
                    "eval_s": arm["seconds"],
                    "per_query_s": arm["seconds_per_item"],
                    "storage_bytes": arm.get("artifact_bytes"),
                },
                {"unfaithful": 1 - arm["faithful"]},
                {},
                {"arm": name, "chosen": ws3["chosen"]},
                "campaign3/steer3.py",
                data_classes=("support_style",),
            )
    # ---- WS5 facts arms
    f5 = load(a.root / "ws5" / "facts_qwen05b.json")
    if f5:
        cal_s = sum(x["seconds"] for x in f5.get("lora_calibration", {}).get("grid", {}).values()) or None
        for name, arm in f5["arms"].items():
            if name.endswith("_updated"):
                continue
            loc = arm.get("locality") or {}
            nu = loc.get("neighbour_unchanged")
            register(
                "facts",
                name,
                items_facts(arm),
                {
                    "prep_s": arm.get("prep_seconds", 0.0),
                    "search_s": cal_s if name == "lora_facts" else 0.0,
                    "eval_s": arm["seconds"],
                    "per_query_s": arm["seconds_per_query"],
                    "storage_bytes": arm.get("artifact_bytes"),
                },
                {"neighbour_changed": None if nu is None else 1 - nu},
                {"store": a.root / "data" / "facts.json"} if "retrieval" in name or name == "prompt_all" else {},
                {"arm": name},
                "campaign3/compare_facts.py",
                reversible="detach",
            )
    # ---- WS4 edits at N = 50
    ws4 = load(a.root / "ws4" / "surgery.json")
    if ws4 and f5:
        base_q = f5["arms"]["base"]["seconds_per_query"]
        art = a.root / "ws4" / "artifacts"
        for tag, fname in (("rome_seq", "rome_seq_N50.pt"), ("memit", "memit_N50.pt"), ("gated", None)):
            sc = (ws4.get(tag) or {}).get("scaling", {})
            top = sc.get("50")
            if not top:
                continue
            side = top.get("side", {})
            gl = ws4.get("selection", {}).get("chosen", {}).get("gated_layer")
            path = art / (fname or f"single_L{gl}.pt")
            register(
                "facts",
                f"{tag}_N50",
                items_facts(top),
                {
                    "prep_s": (ws4.get("seconds_per_delta") or 0) * 50 + ws4.get("seconds_statistics", 0),
                    "search_s": None,
                    "eval_s": None,
                    "per_query_s": base_q,
                    "storage_bytes": path.stat().st_size,
                },
                {"neighbour_changed": 1 - side["neighbour_unchanged"] if "neighbour_unchanged" in side else None},
                {"delta": path},
                {"method": tag, "layers": ws4["selection"]["chosen"]},
                "campaign3/surgery3.py",
                reversible="rebuild" if tag != "gated" else "detach",
            )
    # ---- WS5 extraction arms
    ex = load(a.root / "ws5" / "extract_qwen05b.json")
    if ex:
        for name, arm in ex["arms"].items():
            register(
                "extraction",
                name,
                items_extract(arm),
                {
                    "prep_s": arm.get("prep_seconds", 0.0),
                    "search_s": 0.0,
                    "eval_s": arm["seconds_per_query"] * len(arm["per_item"]),
                    "per_query_s": arm["seconds_per_query"],
                    "storage_bytes": arm.get("artifact_bytes"),
                },
                {},
                {"catalog": a.root / "data" / "extract.json"},
                {"arm": name},
                "campaign3/compare_extract.py",
                data_classes=("catalog",),
            )

    plans = {}
    for task, cs in cands.items():
        if not cs:
            continue
        for vol in (1_000, 100_000):
            req = Requirements(
                min_accepted=BARS[task],
                min_n=30,
                volume=vol,
                max_collateral={"neighbour_changed": 0.10}
                if task == "facts"
                else ({"unfaithful": 0.30} if task == "support" else {}),
                facts_change_often=True,
            )
            p = plan(cs, req)
            plans[f"{task}@{vol}"] = asdict(p) | {"requirements": asdict(req)}
            print(task, vol, "->", p.recommended)
    res = {
        "base": asdict(base) | {"id": base.id},
        "bars": BARS,
        "candidates": rows,
        "plans": plans,
        "promotion": "none performed: Deployments.promote needs an approval by someone other than the producer; "
        "this script never creates one.",
    }
    (out / "plan.json").write_text(json.dumps(res, indent=1, allow_nan=False, default=str) + "\n")


if __name__ == "__main__":
    main()
