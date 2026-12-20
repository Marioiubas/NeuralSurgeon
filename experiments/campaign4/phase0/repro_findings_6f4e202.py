"""Reproduce source findings NS-01..NS-05 on the code at 6f4e202 (Campaign III merge).

Usage, from the repository root:
    git archive 6f4e202 neuralsurgeon | tar -x -C /tmp/ns-6f4e202
    PYTHONPATH=/tmp/ns-6f4e202 python experiments/campaign4/phase0/repro_findings_6f4e202.py

The fixed code refuses each case: tests/test_personalize_phase0.py.
"""

import json
import tempfile
import time
from pathlib import Path

from neuralsurgeon.personalize.computemesh import Job
from neuralsurgeon.personalize.planner import Candidate, Requirements, lifecycle_cost, plan
from neuralsurgeon.personalize.registry import (
    Approval,
    BaseIdentity,
    Deployments,
    InterventionSpec,
    Registry,
    sha256_file,
    strict_load,
)

out = {}
C3 = Path("benchmarks/open_models/personalization/2026-12-17-campaign3/ws6/registry/interventions")
m = strict_load((C3 / "extraction-lora+retrieval@27d7679ec897.json").read_text())
m2 = strict_load((C3 / "extraction-lora@9d68c39d1bc1.json").read_text())
out["NS-01"] = {
    "winning_manifest_artifacts": sorted(m["artifacts"]),
    "same_artifacts_as_lora_only": m["artifacts"] == m2["artifacts"],
}
t = Path(tempfile.mkdtemp())
reg = Registry(t / "reg")
B = BaseIdentity("m", "r", "sha256:" + "ab" * 32)
reg.add_base(B)
(t / "a").write_bytes(b"x")
d = reg.add_artifact(t / "a")
s = InterventionSpec(
    name="c", kind="retrieval", base_id=B.id, base_weights_digest=B.weights_digest, artifacts={"store": d}, producer="p"
)
reg.add(s)
md = sha256_file(reg.manifest_path(s.id))
forged = {
    "outcome": "accept",
    "subjects": [{"digest": md}],
    "decision_digest": "sha256:" + "00" * 32,
}  # unsigned, never checked
row = Deployments(reg).promote("alias", s.id, forged, Approval("anyone at all", md, forged["decision_digest"], ""))
out["NS-02"] = {
    "unsigned_caller_dict_promoted": row["action"] == "promote",
    "approver_unauthenticated": row["approval"]["approver"],
}
dec = {
    "outcome": "accept",
    "subjects": [{"digest": md}],
    "decided_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "decision_digest": "x",
}
c = Candidate(
    spec_id=s.id,
    kind="hybrid",
    manifest_digest=md,
    decision=dec,
    decision_verified=True,
    accepted_rate=0.5,
    n=60,
    cost={"prep_s": 0.0, "search_s": 0.0, "eval_s": 0.0, "per_query_s": 1.0},
    data_classes=("personal_data",),
    reversible="detach",
)
p = plan([c], Requirements(min_accepted=0.9))
out["NS-03"] = {
    "rate_0.5_below_min_0.9_recommended": p.recommended == s.id,
    "hybrid_with_personal_data_recommended": p.recommended == s.id,
}
c2 = Candidate(
    **{
        **c.__dict__,
        "cost": {"prep_s": float("nan"), "search_s": -5.0, "eval_s": 0.0, "per_query_s": 1.0, "storage_bytes": 5e12},
    }
)
lc = lifecycle_cost(c2, 10, 1.0)
out["NS-05"] = {
    "storage_bytes_ignored": lifecycle_cost(c, 10, 1.0)
    == lifecycle_cost(Candidate(**{**c.__dict__, "cost": dict(c.cost, storage_bytes=5e12)}), 10, 1.0),
    "nan_and_negative_costs_accepted": lc is not None,
    "cost_with_nan_and_negative_terms": repr(lc),
}
(t / "in.jsonl").write_text("v1")
j1 = Job(name="j", command=["x"], inputs=[str(t / "in.jsonl")], timeout_s=60, mem_mib=1)
k1 = j1.request_id()
(t / "in.jsonl").write_text("v2 different data")
j2 = Job(
    name="j", command=["x"], inputs=[str(t / "in.jsonl")], timeout_s=99999, mem_mib=64000, env={"A": "1"}, attempts=9
)
out["NS-04"] = {"same_request_id_despite_new_data_timeout_mem_env_attempts": k1 == j2.request_id()}
print(json.dumps(out, indent=1))
